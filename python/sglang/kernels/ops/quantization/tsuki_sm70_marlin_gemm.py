# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Standalone SM70 (Tesla V100) fused Marlin-style W4A16 & NVFP4A16 GEMM.

Target path: python/sglang/kernels/ops/quantization/tsuki_sm70_marlin_gemm.py

This module is the Tsukinokan / moon-family standalone port of the SM70 Marlin
dense dequantization + Tensor Core GEMM. It fuses the W4A16 (uint4 / uint4b8,
AutoRound / GPTQ, group_size=128) and NVFP4A16 (float4_e2m1, group_size=16,
FP8 E4M3 group scales + FP32 global scale) dequantization directly into the
Tensor Core MMA pipeline: the packed weights are unpacked in registers and only
ever staged through shared memory -- the dequantized weights are never written
back to HBM. The MMA itself is the SM70 warp-level matrix instruction
(``mma.sync.aligned.m8n8k4`` exposed through the ``nvcuda::wmma`` 16x16x16 FP16
API, which lowers to the Volta HMMA.884 warp MMA), matching the reference
``csrc/quantization/marlin/sm70_marlin_*`` kernels.

Design notes
------------
*   Target M = 9..64 is the sweet spot (CONC=8 -> M=32, CONC=16 -> M=64). M > 64
    is handled cleanly by tiling M across the grid Y dimension and, optionally,
    a Split-K pass that parks fp32 partial sums in a caller-provided workspace
    scratch tensor and reduces them in a second deterministic-width pass.
*   The packed weight layout is ``qweight[n][k/8]`` (int32, row = output channel,
    eight 4-bit values per word, LSB-first). ``qzeros`` (optional) is
    ``[ceil(N/8), num_groups]`` int32 with the AutoGPTQ "+1" bias convention;
    when absent, a fixed ``zp_bias`` fallback is used.
*   NVFP4 group scales are read as raw FP8 E4M3 bytes (uint8 or
    float8_e4m3fn); ``global_scale`` is a single-element FP32 tensor applied as
    the epilogue alpha.
*   CUDA-Graph capture/replay safe: no host reads, no device sync, no global
    tensor cache, and every shape decision is made from host-side metadata only.
    The extension is never (re)built inside an active graph capture.

The extension is compiled lazily through torch.utils.cpp_extension.load_inline
and cached. When nvcc is missing, the compiler rejects -arch=sm_70, the visible
devices are not SM70, or the build fails for any other reason, the loader returns
None and every capability check reports False so callers keep their fallback
paths unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import os
import shutil
import tempfile

import torch

_EXT_NAME = "tsukinokan_sm70_marlin_gemm"
_W4A16_EXT_FN = "tsuki_sm70_marlin_gemm_cuda"
_NVFP4_EXT_FN = "tsuki_sm70_marlin_nvfp4_gemm_cuda"

# Host entry points are declared once and reused verbatim as the pybind forward
# declarations *and* as the CUDA definitions so the two sides cannot drift.
_SIG_W4A16 = """torch::Tensor tsuki_sm70_marlin_gemm_cuda(
    torch::Tensor a,
    torch::Tensor qweight,
    torch::Tensor scales,
    c10::optional<torch::Tensor> qzeros,
    int64_t group_size,
    int64_t zp_bias,
    c10::optional<torch::Tensor> workspace,
    int64_t split_k)"""

_SIG_NVFP4 = """torch::Tensor tsuki_sm70_marlin_nvfp4_gemm_cuda(
    torch::Tensor a,
    torch::Tensor qweight,
    torch::Tensor scales_fp8,
    torch::Tensor global_scale,
    int64_t group_size,
    c10::optional<torch::Tensor> workspace,
    int64_t split_k)"""

_CUDA_CPP_SOURCES = _SIG_W4A16 + ";\n\n" + _SIG_NVFP4 + ";\n"

_CUDA_KERNEL_SOURCE = r"""
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>

using namespace nvcuda;

namespace tsuki_moon {

// SM70 warp-MMA tile geometry. The 16x16x16 FP16 WMMA fragment lowers to the
// Volta HMMA.884 warp MMA on SM70, mirroring the reference Marlin pipeline.
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
constexpr int kCtaN = 64;      // output columns per CTA
constexpr int kKTile = 64;     // K values staged per shared-memory tile
constexpr int kMaxMSub = 4;    // 64 / 16 M sub-tiles
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;

// FP4 E2M1 magnitude lookup (sign handled separately via bit 3).
__device__ __constant__ float tsuki_luna_fp4_magnitude[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

__device__ __forceinline__ __half tsuki_fp4_e2m1_to_half(int nib) {
  float mag = tsuki_luna_fp4_magnitude[nib & 7];
  float val = (nib & 8) ? -mag : mag;
  return __float2half(val);
}

// FP8 E4M3 (E4M3FN) -> half. No infinities in E4M3FN; 0x7F/0xFF is NaN.
__device__ __forceinline__ __half tsuki_fp8_e4m3_to_half(uint8_t x) {
  int sign = (x >> 7) & 1;
  int exp = (x >> 3) & 0xF;
  int mant = x & 7;
  float val;
  if (exp == 0) {
    val = ldexpf(static_cast<float>(mant), -9);
  } else if (exp == 15 && mant == 7) {
    return __ushort_as_half(0x7FFF);  // NaN
  } else {
    val = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
  }
  return __float2half(sign ? -val : val);
}

// FORMAT 0 = W4A16 (uint4/uint4b8, integer zero-point), FORMAT 1 = NVFP4A16
// (float4_e2m1 + FP8 E4M3 group scales, no zero-point). SPLITK selects the
// partial-sum epilogue that parks fp32 results in a workspace scratch tensor.
template <int FORMAT, bool SPLITK>
__global__ __launch_bounds__(tsuki_moon::kThreads)
void tsuki_sm70_marlin_gemm_kernel(
    const __half* __restrict__ a,
    const int32_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const int32_t* __restrict__ qzeros,
    __half* __restrict__ out,
    float* __restrict__ partials,
    const float* __restrict__ global_scale_ptr,
    int M, int N, int K,
    int group_size,
    int zp_bias,
    int num_groups,
    int split_k_count) {
  using namespace tsuki_moon;

  __shared__ __half tsuki_smem_a[64][kKTile];
  __shared__ __half tsuki_smem_b[kCtaN][kKTile];
  __shared__ float tsuki_smem_c[64][kCtaN];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  (void)lane;
  const int m_base = blockIdx.y * 64;
  const int n_base = blockIdx.x * kCtaN;
  const int local_m = min(64, M - m_base);
  if (local_m <= 0) {
    return;
  }
  const int num_m_sub = (local_m + 15) / 16;
  const float tsuki_global_scale_val =
      (global_scale_ptr != nullptr) ? __ldg(global_scale_ptr) : 1.0f;

  int k_begin = 0;
  int k_end = K;
  if (SPLITK) {
    int per_split = (K + split_k_count - 1) / split_k_count;
    per_split = ((per_split + kKTile - 1) / kKTile) * kKTile;  // align to tile
    k_begin = blockIdx.z * per_split;
    k_end = min(K, k_begin + per_split);
    if (k_begin >= K) {
      return;
    }
  }

  const int words_per_col = kKTile / 8;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> tsuki_acc[kMaxMSub];
#pragma unroll
  for (int mi = 0; mi < kMaxMSub; ++mi) {
    wmma::fill_fragment(tsuki_acc[mi], 0.0f);
  }

  for (int k0 = k_begin; k0 < k_end; k0 += kKTile) {
    // Stage the A tile (zero-padded rows beyond local_m; pad only needed rows).
    const int a_copy_elems = (num_m_sub * 16) * kKTile;
    for (int idx = threadIdx.x; idx < a_copy_elems; idx += kThreads) {
      int row = idx / kKTile;
      int col = idx - row * kKTile;
      tsuki_smem_a[row][col] =
          (row < local_m) ? a[(int64_t)(m_base + row) * K + k0 + col]
                          : __float2half(0.0f);
    }
    // Fused register dequantization of the B tile into shared memory.
    for (int idx = threadIdx.x; idx < kCtaN * words_per_col; idx += kThreads) {
      int n_local = idx / words_per_col;
      int w_local = idx - n_local * words_per_col;
      int n_global = n_base + n_local;
      int k_word = k0 + w_local * 8;
      int group = (group_size > 0) ? (k_word / group_size) : 0;
      union { uint4 vec; __half h[8]; } tsuki_b_pack;
      if (n_global < N) {
        int32_t word =
            __ldg(&qweight[(int64_t)n_global * (K / 8) + (k_word / 8)]);
        if (FORMAT == 0 || FORMAT == 2) {
          const __half* sc = reinterpret_cast<const __half*>(scales);
          __half scale = __ldg(&sc[(int64_t)n_global * num_groups + group]);
          int zero = zp_bias;
          if (qzeros != nullptr) {
            zero = ((__ldg(&qzeros[(int64_t)(n_global >> 3) * num_groups + group])
                     >> (4 * (n_global & 7))) & 0xF) + 1;
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            // FORMAT 0 = ExLlama nibble shuffle; FORMAT 2 = compressed-tensors sequential.
            const int shift = (FORMAT == 0) ? (((j >> 1) * 4) + ((j & 1) * 16)) : (4 * j);
            int q = (word >> shift) & 0xF;
            tsuki_b_pack.h[j] = __hmul(__int2half_rn(q - zero), scale);
          }
        } else {
          const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(scales);
          __half scale =
              tsuki_fp8_e4m3_to_half(__ldg(&sc8[(int64_t)n_global * num_groups + group]));
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int nib = (word >> (4 * j)) & 0xF;
            tsuki_b_pack.h[j] = __hmul(tsuki_fp4_e2m1_to_half(nib), scale);
          }
        }
      } else {
        tsuki_b_pack.vec = make_uint4(0u, 0u, 0u, 0u);
      }
      *reinterpret_cast<uint4*>(&tsuki_smem_b[n_local][w_local * 8]) = tsuki_b_pack.vec;
    }
    __syncthreads();

    // Warp-level Tensor Core MMA over the fused B fragment.
#pragma unroll
    for (int mi = 0; mi < kMaxMSub; ++mi) {
      if (mi >= num_m_sub) {
        break;
      }
#pragma unroll
      for (int kk = 0; kk < kKTile; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>
            tsuki_af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>
            tsuki_bf;
        wmma::load_matrix_sync(tsuki_af, &tsuki_smem_a[mi * 16][kk], kKTile);
        wmma::load_matrix_sync(tsuki_bf, &tsuki_smem_b[warp * 16][kk], kKTile);
        wmma::mma_sync(tsuki_acc[mi], tsuki_af, tsuki_bf, tsuki_acc[mi]);
      }
    }
    __syncthreads();
  }

  // Epilogue: stage accumulators through shared memory, then either write the
  // fp16 result or park fp32 Split-K partials in the workspace scratch.
#pragma unroll
  for (int mi = 0; mi < kMaxMSub; ++mi) {
    if (mi >= num_m_sub) {
      break;
    }
    wmma::store_matrix_sync(&tsuki_smem_c[mi * 16][warp * 16], tsuki_acc[mi],
                            kCtaN, wmma::mem_row_major);
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < local_m * kCtaN; idx += kThreads) {
    int row = idx / kCtaN;
    int col = idx - row * kCtaN;
    int m_row = m_base + row;
    int n_col = n_base + col;
    if (m_row < M && n_col < N) {
      float val = tsuki_smem_c[row][col] * tsuki_global_scale_val;
      if (SPLITK) {
        partials[(int64_t)blockIdx.z * M * N + (int64_t)m_row * N + n_col] = val;
      } else {
        out[(int64_t)m_row * N + n_col] = __float2half(val);
      }
    }
  }
}

// Deterministic-width fp32 -> fp16 narrow of the Split-K scratch.
__global__ void tsuki_luna_splitk_reduce_kernel(
    const float* __restrict__ partials,
    __half* __restrict__ out,
    int64_t elems,
    int split_k) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < elems;
       i += stride) {
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      sum += partials[(int64_t)s * elems + i];
    }
    out[i] = __float2half(sum);
  }
}

}  // namespace tsuki_moon

template <int FORMAT>
torch::Tensor tsuki_sm70_marlin_launch(
    torch::Tensor a,
    torch::Tensor qweight,
    torch::Tensor scales,
    c10::optional<torch::Tensor> qzeros,
    torch::Tensor global_scale,
    int64_t group_size,
    int64_t zp_bias,
    c10::optional<torch::Tensor> workspace,
    int64_t split_k) {
  TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
  TORCH_CHECK(a.dtype() == at::kHalf, "a must be fp16");
  TORCH_CHECK(a.dim() == 2, "a must be 2D");
  TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
  TORCH_CHECK(qweight.is_cuda() && qweight.dtype() == at::kInt,
              "qweight must be an int32 CUDA tensor");
  TORCH_CHECK(qweight.dim() == 2 && qweight.is_contiguous(),
              "qweight must be a contiguous 2D [N, K/8] tensor");
  TORCH_CHECK(scales.is_cuda() && scales.is_contiguous(),
              "scales must be a contiguous CUDA tensor");

  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = qweight.size(0);
  TORCH_CHECK(qweight.size(1) * 8 == K,
              "qweight must be [N, K/8]; got K=", K, " cols=", qweight.size(1));
  TORCH_CHECK(K % 16 == 0, "K must be a multiple of 16 for the WMMA tile");
  TORCH_CHECK(group_size > 0 && K % group_size == 0,
              "K must be divisible by group_size");
  const int64_t num_groups = K / group_size;
  TORCH_CHECK(scales.numel() == N * num_groups,
              "scales must hold N * num_groups values");
  if (qzeros.has_value()) {
    torch::Tensor qz = qzeros.value();
    TORCH_CHECK(qz.is_cuda() && qz.dtype() == at::kInt && qz.is_contiguous(),
                "qzeros must be a contiguous int32 CUDA tensor");
    TORCH_CHECK(qz.numel() == ((N + 7) / 8) * num_groups,
                "qzeros must be [ceil(N/8), num_groups]");
  }

  auto out = torch::empty({M, N}, a.options());
  if (M == 0 || N == 0) {
    return out;
  }

  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(a.get_device()).stream();
  const int active_split = (split_k > 0) ? static_cast<int>(split_k) : 1;

  const float* gs_ptr = nullptr;
  if (FORMAT == 1) {
    TORCH_CHECK(global_scale.defined() && global_scale.is_cuda() &&
                    global_scale.dtype() == at::kFloat &&
                    global_scale.numel() == 1,
                "NVFP4 requires a single-element fp32 global_scale on CUDA");
    gs_ptr = global_scale.data_ptr<float>();
  }

  const dim3 block(tsuki_moon::kThreads);
  const dim3 grid(static_cast<unsigned>((N + tsuki_moon::kCtaN - 1) /
                                       tsuki_moon::kCtaN),
                  static_cast<unsigned>((M + 63) / 64), 1);

  if (active_split > 1) {
    torch::Tensor part;
    if (workspace.has_value()) {
      part = workspace.value();
      TORCH_CHECK(part.is_cuda() && part.dtype() == at::kFloat &&
                      part.numel() >= (int64_t)active_split * M * N,
                  "workspace must be an fp32 CUDA tensor of >= split_k*M*N");
    } else {
      part = torch::zeros({(int64_t)active_split * M * N},
                          a.options().dtype(at::kFloat));
    }

    part.zero_();

    dim3 split_grid(grid.x, grid.y, active_split);
    if (FORMAT == 0) {
      tsuki_moon::tsuki_sm70_marlin_gemm_kernel<0, true>
          <<<split_grid, block, 0, stream>>>(
              reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
              qweight.data_ptr<int32_t>(), scales.data_ptr(),
              qzeros.has_value() ? qzeros.value().data_ptr<int32_t>() : nullptr,
              nullptr, part.data_ptr<float>(), gs_ptr,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              static_cast<int>(group_size), static_cast<int>(zp_bias),
              static_cast<int>(num_groups), active_split);
    } else {
      tsuki_moon::tsuki_sm70_marlin_gemm_kernel<1, true>
          <<<split_grid, block, 0, stream>>>(
              reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
              qweight.data_ptr<int32_t>(), scales.data_ptr(), nullptr, nullptr,
              part.data_ptr<float>(), gs_ptr, static_cast<int>(M),
              static_cast<int>(N), static_cast<int>(K),
              static_cast<int>(group_size), static_cast<int>(zp_bias),
              static_cast<int>(num_groups), active_split);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t elems = M * N;
    const int reduce_block = 256;
    const int reduce_grid =
        static_cast<int>((elems + reduce_block - 1) / reduce_block);
    tsuki_moon::tsuki_luna_splitk_reduce_kernel<<<reduce_grid, reduce_block, 0,
                                                 stream>>>(
        part.data_ptr<float>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), elems,
        active_split);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  if (FORMAT == 0) {
    tsuki_moon::tsuki_sm70_marlin_gemm_kernel<0, false>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
            qweight.data_ptr<int32_t>(), scales.data_ptr(),
            qzeros.has_value() ? qzeros.value().data_ptr<int32_t>() : nullptr,
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), nullptr,
            gs_ptr, static_cast<int>(M), static_cast<int>(N),
            static_cast<int>(K), static_cast<int>(group_size),
            static_cast<int>(zp_bias), static_cast<int>(num_groups), 1);
  } else {
    tsuki_moon::tsuki_sm70_marlin_gemm_kernel<1, false>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
            qweight.data_ptr<int32_t>(), scales.data_ptr(), nullptr,
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), nullptr,
            gs_ptr, static_cast<int>(M), static_cast<int>(N),
            static_cast<int>(K), static_cast<int>(group_size),
            static_cast<int>(zp_bias), static_cast<int>(num_groups), 1);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor tsuki_sm70_marlin_gemm_cuda(
    torch::Tensor a,
    torch::Tensor qweight,
    torch::Tensor scales,
    c10::optional<torch::Tensor> qzeros,
    int64_t group_size,
    int64_t zp_bias,
    c10::optional<torch::Tensor> workspace,
    int64_t split_k) {
  return tsuki_sm70_marlin_launch<0>(a, qweight, scales, qzeros,
                                     torch::Tensor(), group_size, zp_bias,
                                     workspace, split_k);
}

torch::Tensor tsuki_sm70_marlin_nvfp4_gemm_cuda(
    torch::Tensor a,
    torch::Tensor qweight,
    torch::Tensor scales_fp8,
    torch::Tensor global_scale,
    int64_t group_size,
    c10::optional<torch::Tensor> workspace,
    int64_t split_k) {
  return tsuki_sm70_marlin_launch<1>(a, qweight, scales_fp8,
                                     c10::nullopt, global_scale, group_size, 8,
                                     workspace, split_k);
}
"""


def _nvcc_available() -> bool:
    """True when an nvcc binary is on PATH. Cached; never raises."""
    return shutil.which("nvcc") is not None


@functools.lru_cache(maxsize=8)
def _is_sm70_device_index(index: int) -> bool:
    """True when CUDA device *index* reports compute capability 7.0 (V100)."""
    try:
        major, minor = torch.cuda.get_device_capability(index)
    except Exception:
        return False
    return major == 7 and minor == 0


def _is_sm70_device(device) -> bool:
    """Capability check for a torch.device / int / None device reference."""
    if device is None or torch.version.hip is not None:
        return False
    try:
        if isinstance(device, int):
            index = device
        else:
            if device.type != "cuda":
                return False
            index = device.index
            if index is None:
                index = torch.cuda.current_device()
        return _is_sm70_device_index(index)
    except Exception:
        return False


def _any_sm70_device() -> bool:
    try:
        return any(_is_sm70_device_index(i) for i in range(torch.cuda.device_count()))
    except Exception:
        return False


def _is_stream_capturing() -> bool:
    """True while a CUDA Graph capture is in progress on the current stream."""
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


# Module-global handle set only on a successful build. It lets the hot path skip
# even calling into the cached builder while a CUDA Graph is capturing
# (compiling inside a capture would poison it). None = not built (yet).
_loaded_ext = None


@functools.lru_cache(maxsize=1)
@contextmanager
def tsuki_sm70_jit_build_lock(ext_name: str):
    """Serialize cold JIT builds across TP worker processes on POSIX."""
    try:
        import fcntl
    except ImportError:
        yield
        return

    lock_path = os.path.join(tempfile.gettempdir(), f".{ext_name}.lock")
    with open(lock_path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _build_ext():
    """Compile (once) and return the SM70 Marlin extension, or None.

    None is returned -- never an exception -- when nvcc is missing, the build
    fails, HIP is active, CUDA is unavailable, or no visible device is SM70, so
    every caller keeps its fallback path unchanged.
    """
    global _loaded_ext
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if not _nvcc_available():
        return None
    if not _any_sm70_device():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with tsuki_sm70_jit_build_lock(_EXT_NAME):
            ext = load_inline(
                name=_EXT_NAME,
                cpp_sources=_CUDA_CPP_SOURCES,
                cuda_sources=_CUDA_KERNEL_SOURCE,
                functions=[_W4A16_EXT_FN, _NVFP4_EXT_FN],
                extra_cuda_cflags=["-O3", "-gencode", "arch=compute_70,code=sm_70"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception:
        return None
    _loaded_ext = ext
    return ext


def _ext_or_none():
    if _loaded_ext is not None:
        return _loaded_ext
    if _is_stream_capturing():
        # Never start (or resume) a build inside a graph capture; the caller
        # just keeps its fallback path for this capture.
        return None
    return _build_ext()


def _warmup_tsuki_marlin(ext) -> None:
    """One-shot launch of both kernels on tiny inputs (outside graph capture).

    Warms lazy CUDA module loading and the JIT dispatch so a later graph capture
    never hits first-launch overhead.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    tsuki_m = 16
    tsuki_n = 16
    tsuki_k = 128
    tsuki_a = torch.zeros((tsuki_m, tsuki_k), dtype=torch.float16, device=device)
    tsuki_qweight = torch.zeros((tsuki_n, tsuki_k // 8), dtype=torch.int32, device=device)
    tsuki_scales = torch.full((tsuki_n, 1), 0.01, dtype=torch.float16, device=device)
    getattr(ext, _W4A16_EXT_FN)(
        tsuki_a, tsuki_qweight, tsuki_scales, None, 128, 8, None, 1
    )
    tsuki_fp8_scales = torch.zeros((tsuki_n, tsuki_k // 16), dtype=torch.uint8, device=device)
    tsuki_global = torch.ones((1,), dtype=torch.float32, device=device)
    getattr(ext, _NVFP4_EXT_FN)(
        tsuki_a, tsuki_qweight, tsuki_fp8_scales, tsuki_global, 16, None, 1
    )


def warmup_tsuki_sm70_marlin() -> bool:
    """Warm up and cache the SM70 Marlin extension outside graph capture.

    Also launches both kernels once on tiny inputs (when not capturing) so graph
    capture never hits lazy CUDA module loading or first-launch overhead.
    """
    ext = _ext_or_none()
    if ext is None:
        return False
    if _is_stream_capturing():
        return True
    try:
        _warmup_tsuki_marlin(ext)
    except Exception:
        pass  # Warmup is best-effort; callers keep their fallback paths.
    return True


def _validate_w4a16(a, qweight, scales, group_size, qzeros):
    """Shared host-side validation for the W4A16 fast path. Returns (ok, dims)."""
    if torch.version.hip is not None:
        return False, None
    if not a.is_cuda or not _is_sm70_device(a.device):
        return False, None
    if _ext_or_none() is None:
        return False, None
    if a.dtype is not torch.float16 or qweight.dtype is not torch.int32:
        return False, None
    if a.ndim != 2 or qweight.ndim != 2:
        return False, None
    if not a.is_contiguous() or not qweight.is_contiguous():
        return False, None
    if qweight.device != a.device or scales.device != a.device:
        return False, None
    m, k = a.shape
    n, k8 = qweight.shape
    if not (1 <= m):
        return False, None
    if k8 * 8 != k:
        return False, None
    if k % 16 != 0:
        return False, None
    if group_size <= 0 or k % group_size != 0:
        return False, None
    num_groups = k // group_size
    if scales.dtype is not torch.float16 or scales.ndim != 2:
        return False, None
    if scales.shape[0] != n or scales.shape[1] != num_groups:
        return False, None
    if qzeros is not None:
        if qzeros.dtype is not torch.int32 or qzeros.ndim != 2:
            return False, None
        if qzeros.shape[0] != (n + 7) // 8 or qzeros.shape[1] != num_groups:
            return False, None
    if a.data_ptr() % 16 != 0 or qweight.data_ptr() % 16 != 0:
        return False, None
    return True, (m, n, k)


def can_use_tsuki_sm70_marlin(a, qweight, scales, group_size=128, qzeros=None) -> bool:
    """True when tsuki_sm70_marlin_gemm() can compute a @ dequant(qweight).T here."""
    ok, _ = _validate_w4a16(a, qweight, scales, int(group_size), qzeros)
    return ok


def can_use_tsuki_sm70_marlin_nvfp4(
    a, qweight, scales_fp8, global_scale, group_size=16
) -> bool:
    """True when tsuki_sm70_marlin_nvfp4_gemm() can compute here."""
    if torch.version.hip is not None:
        return False
    if not a.is_cuda or not _is_sm70_device(a.device):
        return False
    if _ext_or_none() is None:
        return False
    if a.dtype is not torch.float16 or qweight.dtype is not torch.int32:
        return False
    if a.ndim != 2 or qweight.ndim != 2:
        return False
    if not a.is_contiguous() or not qweight.is_contiguous():
        return False
    m, k = a.shape
    n, k8 = qweight.shape
    if k8 * 8 != k or k % 16 != 0:
        return False
    if group_size <= 0 or k % group_size != 0:
        return False
    num_groups = k // group_size
    st = getattr(torch, "float8_e4m3fn", None)
    scale_ok = scales_fp8.dtype is torch.uint8 or (st is not None and scales_fp8.dtype is st)
    if not scale_ok or scales_fp8.ndim != 2:
        return False
    if scales_fp8.shape[0] != n or scales_fp8.shape[1] != num_groups:
        return False
    if not global_scale.is_cuda or global_scale.dtype is not torch.float32:
        return False
    if global_scale.numel() != 1:
        return False
    if a.data_ptr() % 16 != 0 or qweight.data_ptr() % 16 != 0:
        return False
    return True


def tsuki_sm70_marlin_gemm(
    a,
    qweight,
    scales,
    group_size=128,
    qzeros=None,
    zp_bias=8,
    workspace=None,
    split_k=None,
):
    """fp16 [M, K] @ W4A16 [N, K].T -> fp16 [M, N] on SM70 via fused MMA.

    Dequantizes the packed uint4/uint4b8 weights in registers and stages them
    through shared memory straight into the SM70 warp-MMA pipeline; the
    dequantized weights are never written back to HBM. Callers are expected to
    gate on can_use_tsuki_sm70_marlin() and fall back otherwise.
    """
    if not _validate_w4a16(a, qweight, scales, int(group_size), qzeros)[0]:
        raise RuntimeError(
            "tsuki_sm70_marlin_gemm: inputs outside the SM70 Marlin fast-path envelope"
        )
    ext = _ext_or_none()
    if ext is None:
        raise RuntimeError(
            "tsuki_sm70_marlin_gemm: SM70 Marlin CUDA extension is not available"
        )
    sk = int(split_k) if split_k is not None else 1
    return getattr(ext, _W4A16_EXT_FN)(
        a, qweight, scales, qzeros, int(group_size), int(zp_bias), workspace, sk
    )


def tsuki_sm70_marlin_nvfp4_gemm(
    a,
    qweight,
    scales_fp8,
    global_scale,
    group_size=16,
    workspace=None,
    split_k=None,
):
    """fp16 [M, K] @ NVFP4A16 [N, K].T -> fp16 [M, N] on SM70 via fused MMA.

    Decodes float4_e2m1 weights against FP8 E4M3 group scales in registers,
    stages them through shared memory into the SM70 warp-MMA pipeline, and
    applies the FP32 global_scale as the epilogue alpha. The dequantized
    weights are never written back to HBM.
    """
    if not can_use_tsuki_sm70_marlin_nvfp4(a, qweight, scales_fp8, global_scale, int(group_size)):
        raise RuntimeError(
            "tsuki_sm70_marlin_nvfp4_gemm: inputs outside the SM70 Marlin fast-path envelope"
        )
    ext = _ext_or_none()
    if ext is None:
        raise RuntimeError(
            "tsuki_sm70_marlin_nvfp4_gemm: SM70 Marlin CUDA extension is not available"
        )
    sk = int(split_k) if split_k is not None else 1
    return getattr(ext, _NVFP4_EXT_FN)(
        a, qweight, scales_fp8, global_scale, int(group_size), workspace, sk
    )


__all__ = [
    "can_use_tsuki_sm70_marlin",
    "can_use_tsuki_sm70_marlin_nvfp4",
    "tsuki_sm70_marlin_gemm",
    "tsuki_sm70_marlin_nvfp4_gemm",
    "warmup_tsuki_sm70_marlin",
]
