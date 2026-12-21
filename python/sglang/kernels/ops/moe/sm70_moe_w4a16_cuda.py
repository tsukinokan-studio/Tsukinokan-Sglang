"""SM70 (Tesla V100) CUDA fast path for the fused-MoE W4A16 (GPTQ/AWQ int4) GEMM.

Target repo path: ``python/sglang/kernels/ops/moe/sm70_moe_w4a16_cuda.py``

This module is a small-batch replacement for the int4 branch of
``sglang.kernels.ops.moe.fused_moe_triton_kernels.fused_moe_kernel_gptq_awq``
(the kernel that costs ~15.3% of pure V100 decode at ~136.4 us/call).  It is
hooked from ``invoke_fused_moe_kernel`` right before the Triton launch and falls
back to Triton for anything it does not fully understand.

Semantics are a faithful port of the Triton kernel's ``use_int4_w4a16`` path,
including the "read ``topk_ids`` directly" simplification: the Triton kernel
reaches a pair ``p`` through ``sorted_token_ids`` (an indirection that exists
only to build BLOCK_SIZE_M-aligned expert blocks) and never depends on the
*order* of pairs.  For ``num_pairs = topk_ids.numel() <= SM70_W4A16_MAX_PAIRS``
(512 pairs -- the ``tsuki_pair_cap``) we launch one block per ``(n tile, pair)``
and read ``topk_ids`` flat, which is exactly the mapping ``moe_align_block_size``
encodes:

  * pair ``p`` in ``[0, num_pairs)``: A row ``p // top_k`` (``stride_am``),
    C row ``p`` (``stride_cm``), router weight ``topk_weights[p]``.
  * ``B`` is packed ``uint8`` ``[E, N, K // 2]`` with ``stride(2) == 1``; byte
    ``B[e, n, k // 2]`` keeps ``k`` even in bits ``[0:3]`` and ``k`` odd in bits
    ``[4:7]`` (Triton: ``b_shifter = (offs_k % 2) * 4``).
  * ``B_scale`` is ``float16`` ``[E, N, K // group_size]`` accessed as
    ``e * stride_bse + n * stride_bsn + (k // group_size) * stride_bsk``.
  * ``B_zp`` (when present) is packed ``uint8`` ``[E, ceil(N / 2), G]`` read at
    ``e * stride_bze + (n // 2) * stride_bzn + (k // group_size) * stride_bzk``
    with nibble shift ``(n % 2) * 4`` -- note there is NO "+1" bias.  When
    ``B_zp is None`` the zero point is the constant 8.0 (Triton ``b_zp_num = 8``).
  * Dequant math matches Triton bit for bit: ``(nibble - zp) * scale`` in fp32,
    rounded to fp16 (``compute_type``), then the dot product accumulates in fp32.
  * ``expert = topk_ids[p]`` outside ``[0, E)`` (non-local / filtered routes,
    Triton's ``off_experts == -1``) must still *write* zeros into ``C[p, :]``,
    which is what ``write_zeros_to_output`` does.

``SM70_W4A16_MAX_PAIRS = 512`` (the ``tsuki_pair_cap``; the moon keeps the pair
ledger) is sized to cover the MTP3 decode/verify batch range -- CONC=4 -> 128
pairs, CONC=8 -> 256 pairs, CONC=16 -> 512 pairs -- while anything larger,
notably prefill, stays routed to the Triton kernel.

Nothing is compiled at import time: the CUDA extension is built lazily (once) by
:func:`_get_ext`, and every failure mode returns ``None``/``False`` so the Triton
path keeps working without nvcc, off SM70, or under ROCm.  The launcher performs
zero ``.item()``/host syncs, so the fast path is CUDA-graph capture safe; it also
refuses to *start* a compile while a stream capture is in progress.
"""

from __future__ import annotations

import functools
import logging
import os
import shutil
from typing import Any, List, Optional

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "SM70_W4A16_MAX_PAIRS",
    "sm70_moe_w4a16_supported",
    "try_launch_sm70_w4a16_moe",
    "sm70_w4a16_ext",
    "warmup_sm70_w4a16_ext",
]

# Upper bound on topk_ids.numel() for the fast path: bs=1 x top_k=8 -> 8 pairs,
# MTP verify bs=4 x top_k=8 -> 32 pairs, bs=8 x top_k=8 -> 64 pairs.
# 512 (``tsuki_pair_cap``; the moon keeps the pair ledger) extends coverage to
# the full MTP3 decode/verify range: CONC=4 -> 128 pairs, CONC=8 -> 256 pairs,
# CONC=16 -> 512 pairs.  Anything larger -- prefill in particular -- keeps
# falling back to the Triton kernel.
tsuki_pair_cap = 512
SM70_W4A16_MAX_PAIRS = tsuki_pair_cap

_NUM_THREADS = 128
_WARPS_PER_BLOCK = _NUM_THREADS // 32  # 4 output columns (n) per block
_K_PER_LANE = 32  # 32 int4 weights == one 16-byte uint4 of packed B
_K_PER_WARP_ITER = _K_PER_LANE * 32  # 1024 logical K per warp iteration

_ENV_DISABLE = "SGLANG_DISABLE_SM70_W4A16_MOE"
_CUDA_ARCH = "sm_70"

_SM70_CUDA_SRC = r'''
// SM70 (V100) fused-MoE W4A16 (GPTQ/AWQ int4) decode fast path.
//
// Port of the use_int4_w4a16 branch of fused_moe_kernel_gptq_awq from
// sglang/kernels/ops/moe/fused_moe_triton_kernels.py for tiny batches.  See the
// Python module docstring for the tensor semantics mirrored here (pair -> A row /
// C row mapping, nibble packing, group scales, packed zero points, and the
// out-of-range expert -> zeroed output row rule).
//
// Grid: (ceil(N / 4), num_pairs).  Block: 128 threads = 4 warps, one warp per
// output column n.  Lane l owns the 32 logical k values starting at
// k_base + 32 * l, i.e. exactly one 16-byte uint4 of packed B (32 nibbles) plus
// 32 fp16 activations of A (4 x uint4).  Because group_size % 32 == 0 and every
// lane's k is a multiple of 32, a lane always sits inside a single quantization
// group, so each lane needs exactly one scale and one zero point.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sglang_sm70_w4a16 {
namespace {

constexpr int kThreads = 128;
constexpr int kNPerBlock = kThreads / 32;  // 4
constexpr int kKPerLane = 32;  // one uint4 of packed B per lane
constexpr int kKPerWarpIter = kKPerLane * 32;  // 1024

// fp32 conversion per router-weight storage type.  bfloat16 is carried as its
// raw 16-bit pattern: bf16 -> f32 is an exact left shift by 16.
template <typename T>
struct F32From;
template <>
struct F32From<float> {
  __device__ __forceinline__ static float get(float v) { return v; }
};
template <>
struct F32From<__half> {
  __device__ __forceinline__ static float get(__half v) { return __half2float(v); }
};
template <>
struct F32From<unsigned short> {
  __device__ __forceinline__ static float get(unsigned short v) {
    return __uint_as_float(static_cast<unsigned int>(v) << 16);
  }
};

template <typename WeightT, typename IdT, bool HAS_ZP>
__global__ void __launch_bounds__(kThreads) sm70_fused_moe_w4a16_kernel(
    const __half* __restrict__ a,
    const unsigned char* __restrict__ b,
    __half* __restrict__ c,
    const __half* __restrict__ b_scale,
    const unsigned char* __restrict__ b_zp,
    const WeightT* __restrict__ topk_weights,
    const IdT* __restrict__ topk_ids,
    const int n_out,
    const int k_in,
    const int n_experts,
    const int64_t stride_am,
    const int64_t stride_be,
    const int64_t stride_bn,
    const int64_t stride_cm,
    const int64_t stride_cn,
    const int64_t stride_bse,
    const int64_t stride_bsk,
    const int64_t stride_bsn,
    const int64_t stride_bze,
    const int64_t stride_bzk,
    const int64_t stride_bzn,
    const int group_size,
    const int top_k,
    const int mul_routed_weight) {
  const int pair = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.x) * kNPerBlock + (threadIdx.x >> 5);
  if (n >= n_out) return;  // warp-uniform: the whole warp leaves together
  const int lane = threadIdx.x & 31;

  const int64_t c_off =
      static_cast<int64_t>(pair) * stride_cm + static_cast<int64_t>(n) * stride_cn;
  const int expert = static_cast<int>(topk_ids[pair]);
  if (expert < 0 || expert >= n_experts) {
    // Non-local / filtered route: Triton writes a zeroed output row here.
    if (lane == 0) c[c_off] = __float2half_rn(0.0f);
    return;
  }

  const int m = pair / top_k;
  const __half* __restrict__ a_row = a + static_cast<int64_t>(m) * stride_am;
  const unsigned char* __restrict__ b_row =
      b + static_cast<int64_t>(expert) * stride_be + static_cast<int64_t>(n) * stride_bn;
  const __half* __restrict__ bs_row =
      b_scale + static_cast<int64_t>(expert) * stride_bse + static_cast<int64_t>(n) * stride_bsn;
  const unsigned char* __restrict__ bz_row = HAS_ZP
      ? (b_zp + static_cast<int64_t>(expert) * stride_bze +
         static_cast<int64_t>(n >> 1) * stride_bzn)
      : nullptr;
  const int bz_shift = (n & 1) * 4;

  float acc = 0.0f;
  for (int k_base = 0; k_base < k_in; k_base += kKPerWarpIter) {
    const int k = k_base + lane * kKPerLane;
    // k_in % 32 == 0 and every lane's k is a multiple of 32, so a lane is
    // either fully inside K or fully outside it: no partial loads.
    if (k < k_in) {
      const int g = k / group_size;
      const float sc = __half2float(bs_row[static_cast<int64_t>(g) * stride_bsk]);
      const float zp = HAS_ZP
          ? static_cast<float>(
                (bz_row[static_cast<int64_t>(g) * stride_bzk] >> bz_shift) & 0xF)
          : 8.0f;

      // 16 packed bytes = 32 int4 weights for this column n.  Little-endian
      // uint32 word j, nibble i == logical k (k + 8 * j + i): bits [0:3] are
      // the even k of that byte (Triton's (offs_k % 2) * 4 shifter).
      const uint4 w4 = *reinterpret_cast<const uint4*>(b_row + (k >> 1));
      union AChunk {
        uint4 u[4];
        __half h[kKPerLane];
      } chunk;
      const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(a_row + k);
      chunk.u[0] = a4[0];
      chunk.u[1] = a4[1];
      chunk.u[2] = a4[2];
      chunk.u[3] = a4[3];

      const unsigned int words[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        const unsigned int word = words[wi];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int nib = static_cast<int>((word >> (4 * j)) & 0xFu);
          // Triton: ((b.to(f32) - b_zp) * b_scale).to(compute_type) then dot.
          const float dequant = __half2float(__float2half_rn(
              (static_cast<float>(nib) - zp) * sc));
          acc = __fmaf_rn(__half2float(chunk.h[wi * 8 + j]), dequant, acc);
        }
      }
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, offset);
  }
  if (lane == 0) {
    float out = acc;
    if (mul_routed_weight) {
      out *= F32From<WeightT>::get(topk_weights[pair]);
    }
    c[c_off] = __float2half_rn(out);
  }
}
struct LaunchArgs {
  const void* a;
  const void* b;
  void* c;
  const void* b_scale;
  const void* b_zp;
  const void* topk_weights;
  const void* topk_ids;
  int n_out;
  int k_in;
  int n_experts;
  int64_t stride_am;
  int64_t stride_be;
  int64_t stride_bn;
  int64_t stride_cm;
  int64_t stride_cn;
  int64_t stride_bse;
  int64_t stride_bsk;
  int64_t stride_bsn;
  int64_t stride_bze;
  int64_t stride_bzk;
  int64_t stride_bzn;
  int group_size;
  int top_k;
  int mul_routed_weight;
};

template <typename WeightT, typename IdT, bool HAS_ZP>
void launch_impl(const LaunchArgs& q, dim3 grid, dim3 block, cudaStream_t stream) {
  sm70_fused_moe_w4a16_kernel<WeightT, IdT, HAS_ZP><<<grid, block, 0, stream>>>(
      static_cast<const __half*>(q.a),
      static_cast<const unsigned char*>(q.b),
      static_cast<__half*>(q.c),
      static_cast<const __half*>(q.b_scale),
      HAS_ZP ? static_cast<const unsigned char*>(q.b_zp) : nullptr,
      static_cast<const WeightT*>(q.topk_weights),
      static_cast<const IdT*>(q.topk_ids),
      q.n_out,
      q.k_in,
      q.n_experts,
      q.stride_am,
      q.stride_be,
      q.stride_bn,
      q.stride_cm,
      q.stride_cn,
      q.stride_bse,
      q.stride_bsk,
      q.stride_bsn,
      q.stride_bze,
      q.stride_bzk,
      q.stride_bzn,
      q.group_size,
      q.top_k,
      q.mul_routed_weight);
}

template <typename IdT>
void launch_for_weight(
    const LaunchArgs& q,
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    at::ScalarType weight_type,
    bool has_zp) {
  if (has_zp) {
    switch (weight_type) {
      case at::kFloat:
        launch_impl<float, IdT, true>(q, grid, block, stream);
        break;
      case at::kHalf:
        launch_impl<__half, IdT, true>(q, grid, block, stream);
        break;
      case at::kBFloat16:
        launch_impl<unsigned short, IdT, true>(q, grid, block, stream);
        break;
      default:
        break;
    }
  } else {
    switch (weight_type) {
      case at::kFloat:
        launch_impl<float, IdT, false>(q, grid, block, stream);
        break;
      case at::kHalf:
        launch_impl<__half, IdT, false>(q, grid, block, stream);
        break;
      case at::kBFloat16:
        launch_impl<unsigned short, IdT, false>(q, grid, block, stream);
        break;
      default:
        break;
    }
  }
}

bool aligned(const at::Tensor& t, int64_t bytes) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) %
          static_cast<uintptr_t>(bytes)) == 0;
}

}  // namespace
}  // namespace sglang_sm70_w4a16

using namespace sglang_sm70_w4a16;

// Returns true when the SM70 kernel was launched; false means "use Triton".
// Everything below re-validates the Python gate: anything the gate allowed but
// the C++ side does not fully trust must fall back, never guess.
bool sm70_moe_w4a16_launch(
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    const at::Tensor& B_scale,
    const c10::optional<at::Tensor>& B_zp,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    int64_t group_size,
    int64_t top_k,
    bool mul_routed_weight) {
  if (!A.is_cuda() || !B.is_cuda() || !C.is_cuda() || !B_scale.is_cuda() ||
      !topk_weights.is_cuda() || !topk_ids.is_cuda()) {
    return false;
  }
  const auto dev = A.device();
  if (B.device() != dev || C.device() != dev || B_scale.device() != dev ||
      topk_weights.device() != dev || topk_ids.device() != dev) {
    return false;
  }
  if (A.scalar_type() != at::ScalarType::Half ||
      B.scalar_type() != at::ScalarType::Byte ||
      C.scalar_type() != at::ScalarType::Half ||
      B_scale.scalar_type() != at::ScalarType::Half) {
    return false;
  }
  if (A.dim() != 2 || B.dim() != 3 || B_scale.dim() != 3) return false;

  const int64_t num_pairs = topk_ids.numel();
  const int64_t e_count = B.size(0);
  const int64_t n_out = B.size(1);
  const int64_t k_in = A.size(1);
  // Keep in sync with SM70_W4A16_MAX_PAIRS (tsuki_pair_cap) in the Python layer.
  if (num_pairs < 1 || num_pairs > 512) return false;
  if (e_count < 1 || n_out < 1 || k_in < 32) return false;
  if (B.size(2) != k_in / 2) return false;
  if (group_size < 32 || (group_size % 32) != 0 || (k_in % 32) != 0) return false;
  if (top_k < 1 || (num_pairs % top_k) != 0) return false;
  if ((num_pairs / top_k) > A.size(0)) return false;

  // Layout / alignment requirements that make the uint4 loads legal.
  if (A.stride(1) != 1 || B.stride(2) != 1) return false;
  if ((A.stride(0) % 8) != 0) return false;
  if ((B.stride(0) % 16) != 0 || (B.stride(1) % 16) != 0) return false;
  if (!aligned(A, 16) || !aligned(B, 16)) return false;

  const int64_t num_groups = (k_in + group_size - 1) / group_size;
  if (B_scale.size(0) < e_count || B_scale.size(1) < n_out ||
      B_scale.size(2) < num_groups) {
    return false;
  }

  const bool has_zp = B_zp.has_value();
  if (has_zp) {
    const at::Tensor& zp = *B_zp;
    if (!zp.is_cuda() || zp.device() != dev || zp.dim() != 3 ||
        zp.scalar_type() != at::ScalarType::Byte) {
      return false;
    }
    if (zp.size(0) < e_count || zp.size(1) < (n_out + 1) / 2 ||
        zp.size(2) < num_groups) {
      return false;
    }
  }

  const auto id_type = topk_ids.scalar_type();
  if (id_type != at::kInt && id_type != at::kLong) return false;
  if (!topk_ids.is_contiguous()) return false;

  const auto weight_type = topk_weights.scalar_type();
  if (weight_type != at::kFloat && weight_type != at::kHalf &&
      weight_type != at::kBFloat16) {
    return false;
  }
  if (mul_routed_weight &&
      (!topk_weights.is_contiguous() || topk_weights.numel() < num_pairs)) {
    return false;
  }

  LaunchArgs q;
  q.a = A.data_ptr();
  q.b = B.data_ptr();
  q.c = C.data_ptr();
  q.b_scale = B_scale.data_ptr();
  q.b_zp = has_zp ? B_zp->data_ptr() : nullptr;
  q.topk_weights = mul_routed_weight ? topk_weights.data_ptr() : nullptr;
  q.topk_ids = topk_ids.data_ptr();
  q.n_out = static_cast<int>(n_out);
  q.k_in = static_cast<int>(k_in);
  q.n_experts = static_cast<int>(e_count);
  q.stride_am = A.stride(0);
  q.stride_be = B.stride(0);
  q.stride_bn = B.stride(1);
  q.stride_cm = C.stride(-2);
  q.stride_cn = C.stride(-1);
  q.stride_bse = B_scale.stride(0);
  q.stride_bsk = B_scale.stride(2);
  q.stride_bsn = B_scale.stride(1);
  q.stride_bze = has_zp ? B_zp->stride(0) : 0;
  q.stride_bzk = has_zp ? B_zp->stride(2) : 0;
  q.stride_bzn = has_zp ? B_zp->stride(1) : 0;
  q.group_size = static_cast<int>(group_size);
  q.top_k = static_cast<int>(top_k);
  q.mul_routed_weight = mul_routed_weight ? 1 : 0;

  dim3 grid(static_cast<unsigned>((n_out + 3) / 4),
            static_cast<unsigned>(num_pairs),
            1);
  dim3 block(kThreads, 1, 1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(A.get_device());

  if (id_type == at::kInt) {
    launch_for_weight<int>(q, grid, block, stream, weight_type, has_zp);
  } else {
    launch_for_weight<int64_t>(q, grid, block, stream, weight_type, has_zp);
  }
  return true;
}
'''

_CPP_SRC = r'''
#include <torch/extension.h>

bool sm70_moe_w4a16_launch(
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    const at::Tensor& B_scale,
    const c10::optional<at::Tensor>& B_zp,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    int64_t group_size,
    int64_t top_k,
    bool mul_routed_weight);
'''
# ---------------------------------------------------------------------------
# Extension build: lazy, cached, and never at import time.
# ---------------------------------------------------------------------------


def _disabled_by_env() -> bool:
    return os.environ.get(_ENV_DISABLE, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_CAPABILITY_CACHE: dict = {}


def _capability_of(device: torch.device):
    """Cached (major, minor) compute capability for ``device``."""
    index = device.index
    if index is None:
        try:
            index = torch.cuda.current_device()
        except Exception:
            return ()
    cap = _CAPABILITY_CACHE.get(index)
    if cap is None:
        try:
            cap = tuple(torch.cuda.get_device_capability(index))
        except Exception:
            cap = ()
        _CAPABILITY_CACHE[index] = cap
    return cap


@functools.lru_cache(maxsize=1)
def _compile_ext() -> Optional[Any]:
    """Compile the SM70 extension once and return it, or None to fall back.

    A missing toolchain, a non-SM70 device, or a broken build is never fatal:
    the Triton kernel keeps serving every case.  ``lru_cache`` makes a broken
    environment a once-per-process probe instead of a per-call retry storm.
    """
    if torch.version.hip is not None:
        logger.debug("sm70 w4a16 moe: not applicable under ROCm")
        return None
    if not torch.cuda.is_available():
        logger.debug("sm70 w4a16 moe: no CUDA device visible")
        return None
    if shutil.which("nvcc") is None:
        logger.debug("sm70 w4a16 moe: nvcc not found on PATH")
        return None
    cap = _capability_of(torch.device("cuda", torch.cuda.current_device()))
    if cap != (7, 0):
        logger.debug("sm70 w4a16 moe: device is %s, need (7, 0)", (cap,))
        return None

    try:
        from torch.utils.cpp_extension import load_inline
    except Exception as exc:  # pragma: no cover - exotic installs
        logger.debug("sm70 w4a16 moe: cpp_extension unavailable (%s)", exc)
        return None

    # torch.utils.cpp_extension._get_cuda_arch_flags() returns [] as soon as any
    # user flag contains "arch", so "-arch=sm_70" is the *only* arch flag nvcc
    # sees -- no -gencode/-arch clash.  The second attempt keeps working on a
    # toolchain that disagrees: it pins TORCH_CUDA_ARCH_LIST instead.
    attempts = (
        (["-O3", "-arch=" + _CUDA_ARCH], None, ""),
        (["-O3"], "7.0", "_archlist"),
    )
    from contextlib import nullcontext

    try:
        from sglang.kernels.ops.quantization.sm70_w4a16_cuda import (
            sm70_jit_build_lock,
        )

        lock_ctx = sm70_jit_build_lock("sglang_sm70_moe_w4a16_ext")
    except Exception:
        lock_ctx = nullcontext()

    last_error: Optional[BaseException] = None
    with lock_ctx:
        for extra_cuda_cflags, arch_list, name_suffix in attempts:
            previous_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
            if arch_list is not None:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
            try:
                return load_inline(
                    name="sglang_sm70_moe_w4a16_ext" + name_suffix,
                    cpp_sources=_CPP_SRC,
                    cuda_sources=_SM70_CUDA_SRC,
                    functions=["sm70_moe_w4a16_launch"],
                    extra_cuda_cflags=list(extra_cuda_cflags),
                    extra_cflags=["-O3"],
                    with_cuda=True,
                    verbose=False,
                )
            except Exception as exc:
                last_error = exc
            finally:
                if arch_list is not None:
                    if previous_arch_list is None:
                        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                    else:
                        os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch_list

    logger.warning(
        "sm70 w4a16 moe: could not build the SM70 CUDA extension; staying on "
        "the Triton fused_moe_kernel_gptq_awq path (%s)",
        last_error,
    )
    return None


def _get_ext() -> Optional[Any]:
    """Compiled extension, or None when the Triton path must be used.

    A build is never *started* while a CUDA graph capture is in flight: ninja
    can block for minutes, which would corrupt the capture.  Once built and
    cached, however, returning the extension during graph capture is required
    so CUDA graph capture records the CUDA kernel rather than falling back to
    Triton.
    """
    if _disabled_by_env():
        return None
    if _compile_ext.cache_info().currsize > 0:
        return _compile_ext()
    try:
        if torch.cuda.is_current_stream_capturing():
            return None
    except Exception:
        pass
    return _compile_ext()


def sm70_w4a16_ext() -> Optional[Any]:
    """Public accessor for the cached extension module (None == fallback)."""
    return _get_ext()


def warmup_sm70_w4a16_ext() -> bool:
    """Force the (cached) build now, e.g. from a server warmup hook.

    Returns True when the fast path is usable afterwards.
    """
    return _get_ext() is not None


# ---------------------------------------------------------------------------
# Support gate
# ---------------------------------------------------------------------------


def _is_float16_compute_type(compute_type: Any) -> bool:
    if compute_type is None:
        return True
    if compute_type is torch.float16:
        return True
    try:
        import triton.language as tl

        return bool(compute_type == tl.float16)
    except Exception:
        # Cannot prove the Triton compute type: be conservative and fall back.
        return False


def _unsupported_reason(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    B_scale: Optional[torch.Tensor],
    B_zp: Optional[torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    group_size: int,
    top_k: int,
    mul_routed_weight: bool,
    use_int4_w4a16: bool,
    use_int8_w8a16: bool,
    block_shape: Optional[List[int]] = None,
    bias: Optional[torch.Tensor] = None,
    c_sorted: bool = False,
    fuse_sum_all_reduce: bool = False,
    fuse_add_to_output: bool = False,
    mask_output: bool = False,
    a_output_slices: int = 1,
    compute_type: Any = None,
) -> Optional[str]:
    """Return why the fast path must not run, or None when it may run.

    Every condition maps to a fact the CUDA kernel assumes; anything unproven
    falls back to ``fused_moe_kernel_gptq_awq`` instead of guessing.
    """
    # ---- epilogue / output-layout features that change what C means
    if not use_int4_w4a16:
        return "not the int4 w4a16 path"
    if use_int8_w8a16:
        return "int8 w8a16 shares this Triton branch"
    if block_shape is None or len(block_shape) < 2 or block_shape[1] <= 0:
        return "group quantization (block_shape[1] > 0) is required"
    if int(group_size) != int(block_shape[1]):
        return "group_size disagrees with block_shape[1]"
    if bias is not None:
        return "bias is not supported"
    if c_sorted:
        return "c_sorted changes the C row mapping"
    if fuse_sum_all_reduce:
        return "fuse_sum_all_reduce epilogue"
    if fuse_add_to_output:
        return "fuse_add_to_output epilogue"
    if mask_output:
        return "mask_output epilogue"
    if a_output_slices != 1:
        return "a_output_slices != 1"
    if not _is_float16_compute_type(compute_type):
        return "compute_type is not fp16"

    # ---- device
    if torch.version.hip is not None:
        return "ROCm"
    if not A.is_cuda:
        return "A is not a CUDA tensor"
    for name, tensor in (
        ("B", B),
        ("C", C),
        ("B_scale", B_scale),
        ("B_zp", B_zp),
        ("topk_weights", topk_weights),
        ("topk_ids", topk_ids),
    ):
        if tensor is not None and tensor.device != A.device:
            return "%s is on a different device than A" % name
    if _capability_of(A.device) != (7, 0):
        return "device is not SM70"

    # ---- A: fp16 activations, row-contiguous, 16-byte aligned rows
    if A.dtype != torch.float16:
        return "A must be float16"
    if A.ndim != 2:
        return "A must be 2D [M, K]"
    if A.stride(1) != 1:
        return "A must be contiguous along K"
    if A.shape[1] % 32 != 0:
        return "K must be a multiple of 32"
    if A.stride(0) % 8 != 0:
        return "A.stride(0) must keep 16-byte row alignment"
    if A.data_ptr() % 16 != 0:
        return "A.data_ptr() must be 16-byte aligned"

    # ---- B: packed int4 [E, N, K // 2], 16-byte aligned rows
    if B.dtype != torch.uint8:
        return "B must be packed uint8"
    if B.ndim != 3:
        return "B must be 3D [E, N, K // 2]"
    if B.stride(2) != 1:
        return "B must be packed contiguously along K // 2"
    if B.shape[2] != A.shape[1] // 2:
        return "B.shape[2] must equal K // 2"
    if B.stride(0) % 16 != 0 or B.stride(1) % 16 != 0:
        return "B.stride(0)/B.stride(1) must keep 16-byte row alignment"
    if B.data_ptr() % 16 != 0:
        return "B.data_ptr() must be 16-byte aligned"
    if B.shape[0] < 1 or B.shape[1] < 1:
        return "empty expert/output dimensions"

    # ---- group quantization metadata
    if group_size < 32 or group_size % 32 != 0:
        return "group_size must be a positive multiple of 32"
    num_groups = (A.shape[1] + group_size - 1) // group_size
    if B_scale is None or B_scale.dtype != torch.float16:
        return "B_scale must be float16"
    if B_scale.ndim != 3:
        return "B_scale must be 3D"
    if B_scale.shape[0] < B.shape[0] or B_scale.shape[1] < B.shape[1]:
        return "B_scale does not cover [E, N]"
    if B_scale.shape[2] < num_groups:
        return "B_scale does not cover all K groups"
    if B_zp is not None:
        if B_zp.dtype != torch.uint8:
            return "B_zp must be packed uint8"
        if B_zp.ndim != 3:
            return "B_zp must be 3D [E, ceil(N / 2), G]"
        if B_zp.shape[0] < B.shape[0] or B_zp.shape[1] < (B.shape[1] + 1) // 2:
            return "B_zp does not cover [E, ceil(N / 2)]"
        if B_zp.shape[2] < num_groups:
            return "B_zp does not cover all K groups"

    # ---- C: fp16 output rows addressed as p * stride(-2) + n * stride(-1)
    if C.dtype != torch.float16:
        return "C must be float16"
    if C.ndim < 2 or C.shape[-1] != B.shape[1]:
        return "C's last dimension must be N"

    # ---- routing metadata
    if top_k < 1:
        return "top_k must be >= 1"
    num_pairs = topk_ids.numel()
    if num_pairs < 1 or num_pairs > SM70_W4A16_MAX_PAIRS:
        return "topk_ids.numel() must be in [1, %d]" % SM70_W4A16_MAX_PAIRS
    if num_pairs % top_k != 0:
        return "topk_ids.numel() must be a multiple of top_k"
    if num_pairs // top_k > A.shape[0]:
        return "topk_ids refers to rows A does not have"
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return "topk_ids must be int32 or int64"
    if not topk_ids.is_contiguous():
        return "topk_ids must be contiguous for the flat pair mapping"
    if mul_routed_weight:
        if topk_weights is None:
            return "mul_routed_weight requires topk_weights"
        if topk_weights.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return "topk_weights must be fp32/fp16/bf16"
        if not topk_weights.is_contiguous() or topk_weights.numel() < num_pairs:
            return "topk_weights must be contiguous and cover every pair"
    return None


def sm70_moe_w4a16_supported(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    B_scale: Optional[torch.Tensor],
    B_zp: Optional[torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    group_size: int,
    top_k: int,
    mul_routed_weight: bool,
    use_int4_w4a16: bool,
    use_int8_w8a16: bool,
    block_shape: Optional[List[int]] = None,
    bias: Optional[torch.Tensor] = None,
    c_sorted: bool = False,
    fuse_sum_all_reduce: bool = False,
    fuse_add_to_output: bool = False,
    mask_output: bool = False,
    a_output_slices: int = 1,
    compute_type: Any = None,
) -> bool:
    """True when the SM70 CUDA kernel can serve this exact invocation."""
    return (
        _unsupported_reason(
            A,
            B,
            C,
            B_scale,
            B_zp,
            topk_weights,
            topk_ids,
            group_size=group_size,
            top_k=top_k,
            mul_routed_weight=mul_routed_weight,
            use_int4_w4a16=use_int4_w4a16,
            use_int8_w8a16=use_int8_w8a16,
            block_shape=block_shape,
            bias=bias,
            c_sorted=c_sorted,
            fuse_sum_all_reduce=fuse_sum_all_reduce,
            fuse_add_to_output=fuse_add_to_output,
            mask_output=mask_output,
            a_output_slices=a_output_slices,
            compute_type=compute_type,
        )
        is None
    )


# ---------------------------------------------------------------------------
# Hook entry point
# ---------------------------------------------------------------------------

_launch_error_logged = False


def try_launch_sm70_w4a16_moe(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    B_scale: Optional[torch.Tensor],
    B_zp: Optional[torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    group_size: int,
    top_k: int,
    mul_routed_weight: bool,
    use_int4_w4a16: bool,
    use_int8_w8a16: bool,
    block_shape: Optional[List[int]] = None,
    bias: Optional[torch.Tensor] = None,
    c_sorted: bool = False,
    fuse_sum_all_reduce: bool = False,
    fuse_add_to_output: bool = False,
    mask_output: bool = False,
    a_output_slices: int = 1,
    compute_type: Any = None,
) -> bool:
    """Launch the SM70 fast path; return False to let the Triton kernel run.

    Called from ``invoke_fused_moe_kernel`` immediately before
    ``fused_moe_kernel_gptq_awq[grid](...)``.  This function never raises and
    never synchronizes the device.
    """
    global _launch_error_logged
    try:
        reason = _unsupported_reason(
            A,
            B,
            C,
            B_scale,
            B_zp,
            topk_weights,
            topk_ids,
            group_size=group_size,
            top_k=top_k,
            mul_routed_weight=mul_routed_weight,
            use_int4_w4a16=use_int4_w4a16,
            use_int8_w8a16=use_int8_w8a16,
            block_shape=block_shape,
            bias=bias,
            c_sorted=c_sorted,
            fuse_sum_all_reduce=fuse_sum_all_reduce,
            fuse_add_to_output=fuse_add_to_output,
            mask_output=mask_output,
            a_output_slices=a_output_slices,
            compute_type=compute_type,
        )
        if reason is not None:
            logger.debug("sm70 w4a16 moe: %s", reason)
            return False
        ext = _get_ext()
        if ext is None:
            return False
        launched = bool(
            ext.sm70_moe_w4a16_launch(
                A,
                B,
                C,
                B_scale,
                B_zp,
                topk_weights,
                topk_ids,
                int(group_size),
                int(top_k),
                bool(mul_routed_weight),
            )
        )
        if not launched:
            logger.debug("sm70 w4a16 moe: C++ re-validation refused the launch")
        return launched
    except Exception as exc:
        if not _launch_error_logged:
            _launch_error_logged = True
            logger.warning(
                "sm70 w4a16 moe: fast path raised, falling back to Triton (%s)",
                exc,
                exc_info=True,
            )
        else:
            logger.debug("sm70 w4a16 moe: fast path raised (%s)", exc)
        return False