# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Wave 3 SM70 (Tesla V100) fused MoE top-k router -- Tsukinokan/moon family.

Standalone CUDA JIT fast path for tiny-batch MoE routing on SM70:

  * ``E = 256, K = 8``   (256-expert decode router)
  * ``E = 512, K = 10``  (512-expert router)
  * ``1 <= M <= 64`` tokens per launch -- covers decode CONC=1..16 plus the
    MTP3 verify headroom (16 * (1 + 3) = 64).

One warp per row, one launch: each row's fp16 logits are read with 16-byte
vector loads and converted to a total-order uint32 key (fp16 bit order with the
expert id folded into the low bits, so numeric ties keep the lower expert id).
Top-K is extracted with K rounds of masked warp-maximum, and the weights are
computed inside the same launch:

  * softmax mode:  ``w_j = exp2((x_j - max) * log2(e))``
  * sigmoid mode:  ``w_j = 1 / (1 + exp2(-x_j * log2(e)))``
  * ``renormalize`` divides the K selected weights by their sum.

Degenerate rows (NaN, +inf, or all -inf) produce zero weights and ids
``0..K-1``, matching vLLM's generic top-k router behavior.  ``token_expert_
indices`` follows the rank-major convention ``j * M + row``.

The extension is built lazily (``torch.utils.cpp_extension.load_inline``,
``sm_70`` only); every failure mode returns ``False`` so callers can fall back
to Triton.  Nothing compiles at import time, the fast path performs no host
synchronizations, and a compile is never *started* while a CUDA graph capture
is in flight.

The moon keeps the routing ledger: ``tsuki_*`` / ``luna_*`` / ``moon_*`` name
the family's helpers, CUDA kernels and local variables throughout this module.
"""

from __future__ import annotations

import functools
import logging
import os
import shutil
import threading
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "TSUKI_SM70_ROUTER_SUPPORTED",
    "TSUKI_SM70_ROUTER_MAX_M",
    "can_use_tsuki_sm70_router",
    "tsuki_sm70_fused_topk_router",
    "warmup_tsuki_sm70_router",
]

# (E, K) pairs served by the fused router; M is capped at TSUKI_SM70_ROUTER_MAX_M.
TSUKI_SM70_ROUTER_SUPPORTED: Tuple[Tuple[int, int], ...] = ((256, 8), (512, 10))
# 1 <= M <= 64: decode CONC=1..16 plus MTP3 verify headroom (16 * 4 = 64).
TSUKI_SM70_ROUTER_MAX_M = 64

_ENV_DISABLE = "SGLANG_DISABLE_TSUKI_SM70_ROUTER"
_CUDA_ARCH = "sm_70"
_EXT_NAME = "sglang_tsukinokan_sm70_router_ext"

# Serializes in-process JIT builds (standalone: no shared repo lock required).
_build_lock = threading.Lock()

_TSUKI_CUDA_SRC = r"""
// Tsukinokan/moon family Wave 3 SM70 fused MoE top-k router.
//
// One warp per row, one launch.  fp16 logits [M, E] (E in {256, 512}) are read
// with 16B vector loads, packed into total-order uint32 keys (fp16 bit order,
// -0.0 folded to +0.0, expert id in the low bits so ties keep the lower id),
// and the top K (8 or 10) are extracted with K rounds of masked warp-maximum.
// Weights: softmax exp2((x - max) * log2e) or sigmoid 1 / (1 + exp2(-x * log2e)),
// optionally renormalized by the sum of the selected weights.  Degenerate rows
// (NaN / +inf / all -inf) get zero weights and ids 0..K-1.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace tsukinokan_moon {
namespace {

constexpr float kTsukiLog2E = 1.4426950408889634f;

// Total-order key for one fp16 logit: ascending float order, ties toward the
// smaller expert id (E - 1 - id grows as id shrinks).
template <int E>
__device__ __forceinline__ unsigned tsuki_key(const half h, const int id) {
  unsigned b = __half_as_ushort(h);
  if ((b & 0x7fffu) == 0u) b = 0u;  // fold -0.0 into +0.0
  const unsigned ordered = (b & 0x8000u) ? (~b & 0xffffu) : (b ^ 0x8000u);
  return (ordered << ((E == 512) ? 9 : 8)) | static_cast<unsigned>(E - 1 - id);
}

__device__ __forceinline__ unsigned tsuki_warp_max(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = max(value, __shfl_xor_sync(0xffffffffu, value, d));
  return value;
}

__device__ __forceinline__ float tsuki_warp_sum(float value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, d);
  return value;
}

template <int E>
__device__ __forceinline__ float tsuki_unpack(const unsigned packed) {
  const unsigned ordered = packed >> ((E == 512) ? 9 : 8);
  const unsigned bits =
      (ordered & 0x8000u) ? (ordered ^ 0x8000u) : (~ordered & 0xffffu);
  return __half2float(__ushort_as_half(bits));
}

template <int E, int K, bool kUseSigmoid>
__device__ __forceinline__ void tsuki_route_row(
    const half* __restrict__ row_logits, float* __restrict__ row_weights,
    int* __restrict__ row_ids, int* __restrict__ row_source, const int m,
    const int row, const bool renormalize) {
  constexpr int kPerLane = E / 32;  // 8 (E=256) or 16 (E=512)
  const int lane = threadIdx.x & 31;

  // ---- coalesced 16B loads + key packing + degenerate-row detection
  unsigned keys[kPerLane];
  bool moon_nan_inf = false;      // NaN or +inf anywhere in the row
  bool moon_all_neg_inf = true;   // every element is -inf
  if constexpr (E == 256) {
    const uint4 raw = *reinterpret_cast<const uint4*>(row_logits + lane * 8);
    const half* hs = reinterpret_cast<const half*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const half h = hs[i];
      const unsigned b = __half_as_ushort(h);
      moon_nan_inf |= (b & 0x7fffu) > 0x7c00u || b == 0x7c00u;
      moon_all_neg_inf &= (b == 0xfc00u);
      keys[i] = tsuki_key<E>(h, lane * 8 + i);
    }
  } else {
    const uint4 raw0 = *reinterpret_cast<const uint4*>(row_logits + lane * 16);
    const uint4 raw1 = *reinterpret_cast<const uint4*>(row_logits + lane * 16 + 8);
    const half* h0 = reinterpret_cast<const half*>(&raw0);
    const half* h1 = reinterpret_cast<const half*>(&raw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const half ha = h0[i];
      const unsigned ba = __half_as_ushort(ha);
      moon_nan_inf |= (ba & 0x7fffu) > 0x7c00u || ba == 0x7c00u;
      moon_all_neg_inf &= (ba == 0xfc00u);
      keys[i] = tsuki_key<E>(ha, lane * 16 + i);

      const half hb = h1[i];
      const unsigned bb = __half_as_ushort(hb);
      moon_nan_inf |= (bb & 0x7fffu) > 0x7c00u || bb == 0x7c00u;
      moon_all_neg_inf &= (bb == 0xfc00u);
      keys[i + 8] = tsuki_key<E>(hb, lane * 16 + 8 + i);
    }
  }
  const bool invalid =
      __any_sync(0xffffffffu, moon_nan_inf) ||
      !__any_sync(0xffffffffu, !moon_all_neg_inf);
  if (invalid) {
    // Degenerate row: zero weights, ids 0..K-1, rank-major source indices.
    if (lane < K) {
      row_weights[lane] = 0.0f;
      row_ids[lane] = lane;
      if (row_source != nullptr) row_source[lane] = lane * m + row;
    }
    return;
  }

  // ---- masked iterative warp top-K: K rounds, one owner lane per round.
  // Keys are unique (ids are unique), so the round winner is unambiguous.
  __shared__ unsigned s_moon_winners[K];
  unsigned luna_consumed = 0;  // bitmask of already-taken elements
#pragma unroll
  for (int rank = 0; rank < K; ++rank) {
    unsigned best = 0;
    int best_i = -1;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      if ((keys[i] > best) && ((luna_consumed & (1u << i)) == 0u)) {
        best = keys[i];
        best_i = i;
      }
    }
    const unsigned row_max = tsuki_warp_max(best);
    if (best == row_max && best_i >= 0) {
      luna_consumed |= (1u << best_i);
      s_moon_winners[rank] = best;
    }
  }
  __syncwarp();

  // ---- weights: fused softmax / sigmoid (+ optional renormalization)
  float tsuki_weight = 0.0f;
  if (lane < K) {
    const float value = tsuki_unpack<E>(s_moon_winners[lane]);
    if constexpr (kUseSigmoid) {
      float e;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-value * kTsukiLog2E));
      tsuki_weight = 1.0f / (1.0f + e);
    } else {
      const float moon_max = tsuki_unpack<E>(s_moon_winners[0]);
      float e;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"((value - moon_max) * kTsukiLog2E));
      tsuki_weight = e;
    }
  }
  float luna_denominator = tsuki_warp_sum(lane < K ? tsuki_weight : 0.0f);
  if (renormalize) {
    luna_denominator = luna_denominator > 0.0f ? luna_denominator : 1.0f;
    if (lane < K) {
      float norm_w;
      asm("div.full.f32 %0, %1, %2;"
          : "=f"(norm_w)
          : "f"(tsuki_weight), "f"(luna_denominator));
      tsuki_weight = norm_w;
    }
  }
  if (lane < K) {
    row_weights[lane] = tsuki_weight;
    row_ids[lane] =
        (E - 1) - static_cast<int>(s_moon_winners[lane] & ((E == 512) ? 511 : 255));
    if (row_source != nullptr) row_source[lane] = lane * m + row;
  }
}

template <int E, int K, bool kUseSigmoid>
__global__ void __launch_bounds__(32) tsukinokan_sm70_fused_router_kernel(
    const half* __restrict__ logits, float* __restrict__ weights,
    int* __restrict__ ids, int* __restrict__ source, const int m,
    const bool renormalize) {
  const int row = blockIdx.x;
  tsuki_route_row<E, K, kUseSigmoid>(
      logits + static_cast<size_t>(row) * E, weights + row * K, ids + row * K,
      source + row * K, m, row, renormalize);
}

}  // namespace

}  // namespace tsukinokan_moon

using namespace tsukinokan_moon;

// Bound entry point at global scope so the load_inline-generated pybind TU can
// resolve it; the family helpers and kernels live in tsukinokan_moon above.
void tsukinokan_sm70_fused_router_launch(
    const at::Tensor& logits, const at::Tensor& weights,
    const at::Tensor& ids, const at::Tensor& source, bool use_sigmoid,
    bool renormalize) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kHalf &&
                  logits.is_contiguous() && logits.dim() == 2,
              "tsukinokan router: logits must be contiguous CUDA fp16 [M, E]");
  const int m = static_cast<int>(logits.size(0));
  const int e = static_cast<int>(logits.size(1));
  TORCH_CHECK((e == 256 || e == 512) && m >= 1 && m <= 64,
              "tsukinokan router: expects E in {256, 512} and 1 <= M <= 64");
  const int k = (e == 256) ? 8 : 10;
  TORCH_CHECK(weights.scalar_type() == at::kFloat &&
                  weights.is_contiguous() &&
                  weights.sizes() == at::IntArrayRef({m, k}),
              "tsukinokan router: weights must be contiguous fp32 [M, K]");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous() &&
                  ids.sizes() == at::IntArrayRef({m, k}),
              "tsukinokan router: ids must be contiguous int32 [M, K]");
  TORCH_CHECK(source.scalar_type() == at::kInt && source.is_contiguous() &&
                  source.sizes() == at::IntArrayRef({m, k}),
              "tsukinokan router: source must be contiguous int32 [M, K]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0,
              "tsukinokan router: logits must be 16-byte aligned");
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0,
              "tsukinokan router requires SM70 (V100)");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const half* moon_logits = reinterpret_cast<const half*>(logits.data_ptr());
  float* luna_weights = weights.data_ptr<float>();
  int* tsuki_ids = ids.data_ptr<int>();
  int* tsuki_source = source.data_ptr<int>();
  if (e == 256) {
    if (use_sigmoid) {
      tsukinokan_sm70_fused_router_kernel<256, 8, true>
          <<<m, 32, 0, stream>>>(moon_logits, luna_weights, tsuki_ids,
                                 tsuki_source, m, renormalize);
    } else {
      tsukinokan_sm70_fused_router_kernel<256, 8, false>
          <<<m, 32, 0, stream>>>(moon_logits, luna_weights, tsuki_ids,
                                 tsuki_source, m, renormalize);
    }
  } else {
    if (use_sigmoid) {
      tsukinokan_sm70_fused_router_kernel<512, 10, true>
          <<<m, 32, 0, stream>>>(moon_logits, luna_weights, tsuki_ids,
                                 tsuki_source, m, renormalize);
    } else {
      tsukinokan_sm70_fused_router_kernel<512, 10, false>
          <<<m, 32, 0, stream>>>(moon_logits, luna_weights, tsuki_ids,
                                 tsuki_source, m, renormalize);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_TSUKI_CPP_SRC = r"""
#include <torch/extension.h>

void tsukinokan_sm70_fused_router_launch(
    const at::Tensor& logits, const at::Tensor& weights,
    const at::Tensor& ids, const at::Tensor& source, bool use_sigmoid,
    bool renormalize);
"""


def _disabled_by_env() -> bool:
    return os.environ.get(_ENV_DISABLE, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_CAPABILITY_CACHE: Dict[int, Tuple[int, int]] = {}


def _capability_of(device: torch.device) -> Tuple[int, ...]:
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
            return ()
        _CAPABILITY_CACHE[index] = cap
    return cap


@functools.lru_cache(maxsize=1)
def _compile_ext() -> Optional[Any]:
    """Compile the tsukinokan SM70 router extension once, or None to fall back.

    A missing toolchain, a non-SM70 device, or a broken build is never fatal:
    the caller keeps its Triton routing path.
    """
    if torch.version.hip is not None:
        logger.debug("tsuki sm70 router: not applicable under ROCm")
        return None
    if not torch.cuda.is_available():
        logger.debug("tsuki sm70 router: no CUDA device visible")
        return None
    if shutil.which("nvcc") is None:
        logger.debug("tsuki sm70 router: nvcc not found on PATH")
        return None
    cap = _capability_of(torch.device("cuda", torch.cuda.current_device()))
    if cap != (7, 0):
        logger.debug("tsuki sm70 router: device is %s, need (7, 0)", (cap,))
        return None

    try:
        from torch.utils.cpp_extension import load_inline
    except Exception as exc:  # pragma: no cover - exotic installs
        logger.debug("tsuki sm70 router: cpp_extension unavailable (%s)", exc)
        return None

    # torch.utils.cpp_extension._get_cuda_arch_flags() returns [] as soon as any
    # user flag contains "arch", so "-arch=sm_70" is the *only* arch flag nvcc
    # sees.  The second attempt pins TORCH_CUDA_ARCH_LIST instead.
    attempts = (
        (["-O3", "-arch=" + _CUDA_ARCH], None, ""),
        (["-O3"], "7.0", "_archlist"),
    )
    last_error: Optional[BaseException] = None
    with _build_lock:
        for extra_cuda_cflags, arch_list, name_suffix in attempts:
            previous_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
            if arch_list is not None:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
            try:
                return load_inline(
                    name=_EXT_NAME + name_suffix,
                    cpp_sources=_TSUKI_CPP_SRC,
                    cuda_sources=_TSUKI_CUDA_SRC,
                    functions=["tsukinokan_sm70_fused_router_launch"],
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
        "tsuki sm70 router: could not build the CUDA extension; staying on "
        "the fallback router path (%s)",
        last_error,
    )
    return None


def _get_ext() -> Optional[Any]:
    """Compiled extension, or None when the fallback router path must be used.

    A build is never *started* while a CUDA graph capture is in flight.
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


def tsuki_sm70_router_ext() -> Optional[Any]:
    """Public accessor for the cached extension module (None == fallback)."""
    return _get_ext()


# ---------------------------------------------------------------------------
# Support gate
# ---------------------------------------------------------------------------


def _router_unsupported_reason(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: torch.Tensor,
    *,
    use_sigmoid: bool,
    renormalize: bool,
) -> Optional[str]:
    """Reason string when the fast path cannot serve this invocation, else None."""
    if torch.version.hip is not None:
        return "ROCm"
    if not torch.cuda.is_available():
        return "no CUDA device visible"
    if not gating_output.is_cuda:
        return "gating_output is not a CUDA tensor"
    if _capability_of(gating_output.device) != (7, 0):
        return "device is not SM70"
    if gating_output.dtype != torch.float16:
        return "gating_output must be float16"
    if gating_output.ndim != 2:
        return "gating_output must be 2D [M, E]"
    num_tokens, num_experts = gating_output.shape
    if num_experts not in (256, 512):
        return "E must be 256 or 512"
    top_k = topk_ids.shape[1] if topk_ids.ndim == 2 else -1
    if (num_experts, top_k) not in TSUKI_SM70_ROUTER_SUPPORTED:
        return "unsupported (E, K) pair"
    if not (1 <= num_tokens <= TSUKI_SM70_ROUTER_MAX_M):
        return "M must be in [1, %d]" % TSUKI_SM70_ROUTER_MAX_M
    if not gating_output.is_contiguous():
        return "gating_output must be contiguous"
    if gating_output.data_ptr() % 16 != 0:
        return "gating_output must be 16-byte aligned"

    expected = (num_tokens, top_k)
    for name, tensor, dtype in (
        ("topk_weights", topk_weights, torch.float32),
        ("topk_ids", topk_ids, torch.int32),
        ("token_expert_indices", token_expert_indices, torch.int32),
    ):
        if tensor.dtype != dtype:
            return "%s must be %s" % (name, dtype)
        if not tensor.is_contiguous():
            return "%s must be contiguous" % name
        if tuple(tensor.shape) != expected:
            return "%s must have shape %s" % (name, expected)
        if tensor.device != gating_output.device:
            return "%s is on a different device than gating_output" % name
    return None


def can_use_tsuki_sm70_router(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: torch.Tensor,
    *,
    use_sigmoid: bool = False,
    renormalize: bool = False,
) -> bool:
    """True when the tsukinokan SM70 fused router can serve this invocation."""
    if _disabled_by_env():
        return False
    return _router_unsupported_reason(
        gating_output,
        topk_weights,
        topk_ids,
        token_expert_indices,
        use_sigmoid=use_sigmoid,
        renormalize=renormalize,
    ) is None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_launch_error_logged = False


def tsuki_sm70_fused_topk_router(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: torch.Tensor,
    *,
    use_sigmoid: bool = False,
    renormalize: bool = False,
) -> bool:
    """Launch the fused top-k router; return False to let the fallback run.

    Fills ``topk_weights`` [M, K] fp32, ``topk_ids`` [M, K] int32 and
    ``token_expert_indices`` [M, K] int32 (rank-major ``j * M + row``) in a
    single kernel launch.  Never raises and never synchronizes the device.
    """
    global _launch_error_logged
    if _disabled_by_env():
        return False
    reason = _router_unsupported_reason(
        gating_output,
        topk_weights,
        topk_ids,
        token_expert_indices,
        use_sigmoid=use_sigmoid,
        renormalize=renormalize,
    )
    if reason is not None:
        logger.debug("tsuki sm70 router: falling back (%s)", reason)
        return False
    ext = _get_ext()
    if ext is None:
        return False
    try:
        ext.tsukinokan_sm70_fused_router_launch(
            gating_output,
            topk_weights,
            topk_ids,
            token_expert_indices,
            bool(use_sigmoid),
            bool(renormalize),
        )
        return True
    except Exception as exc:
        if not _launch_error_logged:
            _launch_error_logged = True
            logger.warning(
                "tsuki sm70 router: launch failed; falling back (%s)", exc
            )
        return False


def warmup_tsuki_sm70_router() -> bool:
    """Force the (cached) build and a dummy launch now, e.g. from server warmup.

    Returns True when the fast path is usable afterwards.
    """
    if _disabled_by_env():
        return False
    try:
        if torch.cuda.is_current_stream_capturing():
            return False
    except Exception:
        pass
    ext = _get_ext()
    if ext is None:
        return False
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        for num_experts, top_k in TSUKI_SM70_ROUTER_SUPPORTED:
            for use_sigmoid in (False, True):
                moon_logits = torch.zeros(
                    (1, num_experts), dtype=torch.float16, device=device
                )
                luna_weights = torch.empty(
                    (1, top_k), dtype=torch.float32, device=device
                )
                tsuki_ids = torch.empty(
                    (1, top_k), dtype=torch.int32, device=device
                )
                tsuki_source = torch.empty(
                    (1, top_k), dtype=torch.int32, device=device
                )
                ext.tsukinokan_sm70_fused_router_launch(
                    moon_logits,
                    luna_weights,
                    tsuki_ids,
                    tsuki_source,
                    use_sigmoid,
                    True,
                )
        torch.cuda.synchronize(device)
        return True
    except Exception as exc:
        logger.warning("tsuki sm70 router: warmup failed (%s)", exc)
        return False


if __name__ == "__main__":  # pragma: no cover - manual SM70 sanity check
    # Minimal self-check: compare the fused router against a torch reference
    # on a random fp16 row.  Requires an actual V100 + nvcc.
    _dev = torch.device("cuda", 0)
    for _e, _k in TSUKI_SM70_ROUTER_SUPPORTED:
        torch.manual_seed(0)
        _logits = torch.randn(2, _e, dtype=torch.float16, device=_dev)
        _w = torch.empty(2, _k, dtype=torch.float32, device=_dev)
        _ids = torch.empty(2, _k, dtype=torch.int32, device=_dev)
        _src = torch.empty(2, _k, dtype=torch.int32, device=_dev)
        _ok = tsuki_sm70_fused_topk_router(
            _logits, _w, _ids, _src, use_sigmoid=False, renormalize=True
        )
        assert _ok, "tsuki sm70 router did not serve the smoke test"
        _ref_vals, _ref_idx = torch.topk(
            _logits.float(), _k, dim=-1
        )
        assert torch.equal(_ids.long(), _ref_idx.int()), "ids mismatch"
        print("E=%d K=%d smoke test passed" % (_e, _k))
