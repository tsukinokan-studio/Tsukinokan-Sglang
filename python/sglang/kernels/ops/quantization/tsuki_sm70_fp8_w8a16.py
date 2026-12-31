# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""SM70 (Tesla V100) weight-only FP8 (E4M3FN) W8A16 GEMV/GEMM kernel.

Supports per-tensor, per-channel, and 2D blockwise FP32 scales without
``-use_fast_math``. All scale multiplications happen in FP32 (and prefill
outputs accumulate to FP32 via ``cublasGemmEx`` Tensor Cores before the FP32
scale epilogue), eliminating FP16 underflow/overflow even at extreme scales
such as ``1e-6``.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import shutil
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "tsuki_sm70_fp8_w8a16_available",
    "can_use_tsuki_sm70_fp8_w8a16",
    "tsuki_sm70_fp8_w8a16_linear",
]

_CUDA_ARCH = "sm_70"
_build_lock = threading.Lock()
_ENV_DISABLE = "SGLANG_DISABLE_TSUKI_SM70_FP8_W8A16"

_TSUKI_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace tsukinokan_fp8 {
namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpsPerBlock * 32;
constexpr int kTileN = 1024;

// Exact IEEE FP8 E4M3FN -> FP16 bit conversion (no -use_fast_math).
// E4M3FN fits losslessly in FP16 (min subnormal 2^-9, max normal 448.0).
__device__ __forceinline__ __half tsuki_e4m3fn_to_half(uint8_t u) {
  const uint16_t sign = static_cast<uint16_t>((u & 0x80u) << 8);
  const uint32_t exp = (u >> 3) & 0xFu;
  const uint32_t mant = u & 0x7u;
  uint16_t bits;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      const int lz = (mant >= 4u) ? 0 : (mant >= 2u ? 1 : 2);
      const uint16_t e16 = static_cast<uint16_t>(8 - lz);
      const uint16_t m16 = static_cast<uint16_t>(((mant << (lz + 1)) & 7u) << 7);
      bits = static_cast<uint16_t>(sign | (e16 << 10) | m16);
    }
  } else if (exp == 15u && mant == 7u) {
    bits = 0x7e00u;  // quiet NaN
  } else {
    bits = static_cast<uint16_t>(sign | ((exp + 8u) << 10) | (mant << 7));
  }
  return __ushort_as_half(bits);
}

template <int MAX_M, int MODE>
__global__ void tsuki_luna_fp8_w8a16_gemv_kernel(
    const __half* __restrict__ a,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scale,
    const void* __restrict__ bias,
    int bias_dtype,
    __half* __restrict__ out,
    int M,
    int N,
    int K,
    int blk_n,
    int blk_k,
    int k_blocks) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * kWarpsPerBlock + warp;
  if (n >= N) return;

  const uint8_t* w_row = w + static_cast<int64_t>(n) * K;
  const int n_blk = (MODE == 2) ? (n / blk_n) : 0;
  const int k8 = K >> 3;

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  for (int c = lane; c < k8; c += 32) {
    const int k0 = c << 3;
    const uint2 wb = *reinterpret_cast<const uint2*>(w_row + k0);
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(&wb);
    float wf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      wf[j] = __half2float(tsuki_e4m3fn_to_half(bp[j]));
    }
    if constexpr (MODE == 2) {
      if ((k0 / blk_k) == ((k0 + 7) / blk_k)) {
        const float s = __ldg(scale + static_cast<int64_t>(n_blk) * k_blocks + (k0 / blk_k));
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] *= s;
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float s = __ldg(scale + static_cast<int64_t>(n_blk) * k_blocks + ((k0 + j) / blk_k));
          wf[j] *= s;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4 av = __ldg(reinterpret_cast<const uint4*>(a + static_cast<int64_t>(m) * K + k0));
        const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
        float dot = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 af = __half22float2(ah2[p]);
          dot = fmaf(af.x, wf[2 * p], dot);
          dot = fmaf(af.y, wf[2 * p + 1], dot);
        }
        acc[m] += dot;
      }
    }
  }
  for (int k = (k8 << 3) + lane; k < K; k += 32) {
    float wv = __half2float(tsuki_e4m3fn_to_half(w_row[k]));
    if constexpr (MODE == 2) {
      wv *= __ldg(scale + static_cast<int64_t>(n_blk) * k_blocks + (k / blk_k));
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        acc[m] = fmaf(__half2float(a[static_cast<int64_t>(m) * K + k]), wv, acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      acc[m] += __shfl_down_sync(0xffffffffu, acc[m], d);
    }
  }
  if (lane != 0) return;

  float row_scale = 1.0f;
  if constexpr (MODE == 0) {
    row_scale = __ldg(scale);
  } else if constexpr (MODE == 1) {
    row_scale = __ldg(scale + n);
  }
  float b = 0.0f;
  if (bias_dtype == 1) {
    b = __half2float(reinterpret_cast<const __half*>(bias)[n]);
  } else if (bias_dtype == 2) {
    b = reinterpret_cast<const float*>(bias)[n];
  }
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      const float v = (MODE == 2 ? acc[m] : acc[m] * row_scale) + b;
      out[static_cast<int64_t>(m) * N + n] = __float2half_rn(v);
    }
  }
}

__global__ void tsuki_luna_fp8_unpack_tile_kernel(
    const uint8_t* __restrict__ w,
    __half* __restrict__ w_tile,
    const float* __restrict__ scale,
    float* __restrict__ row_ms,
    int n0,
    int tile_n,
    int K,
    int mode,
    int blk_n,
    int blk_k,
    int k_blocks) {
  const int64_t total = static_cast<int64_t>(tile_n) * K;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int j = static_cast<int>(idx / K);
  const int k = static_cast<int>(idx - static_cast<int64_t>(j) * K);
  const int n = n0 + j;
  const __half h = tsuki_e4m3fn_to_half(__ldg(w + static_cast<int64_t>(n) * K + k));
  if (mode == 2) {
    const int nb = n / blk_n;
    const float ms = row_ms[j];
    const float inv = (ms > 0.0f) ? (1.0f / ms) : 0.0f;
    const float bs = __ldg(scale + static_cast<int64_t>(nb) * k_blocks + (k / blk_k));
    w_tile[idx] = __float2half_rn(__half2float(h) * (bs * inv));
  } else {
    w_tile[idx] = h;
  }
}

__global__ void tsuki_luna_fp8_row_max_scale_kernel(
    const float* __restrict__ scale,
    float* __restrict__ row_ms,
    int n0,
    int tile_n,
    int blk_n,
    int k_blocks) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= tile_n) return;
  const int nb = (n0 + j) / blk_n;
  float mx = 0.0f;
  for (int kb = 0; kb < k_blocks; ++kb) {
    const float v = fabsf(__ldg(scale + static_cast<int64_t>(nb) * k_blocks + kb));
    if (v > mx) mx = v;
  }
  row_ms[j] = mx;
}

__global__ void tsuki_luna_fp8_scale_epilogue_kernel(
    const float* __restrict__ c_fp32,
    const float* __restrict__ scale,
    const float* __restrict__ row_ms,
    const void* __restrict__ bias,
    int bias_dtype,
    __half* __restrict__ out,
    int M,
    int N,
    int n0,
    int tile_n,
    int mode) {
  const int64_t total = static_cast<int64_t>(M) * tile_n;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int m = static_cast<int>(idx / tile_n);
  const int j = static_cast<int>(idx - static_cast<int64_t>(m) * tile_n);
  const int n = n0 + j;
  float s = 1.0f;
  if (mode == 0) {
    s = __ldg(scale);
  } else if (mode == 1) {
    s = __ldg(scale + n);
  } else {
    s = row_ms[j];
  }
  float b = 0.0f;
  if (bias_dtype == 1) {
    b = __half2float(reinterpret_cast<const __half*>(bias)[n]);
  } else if (bias_dtype == 2) {
    b = reinterpret_cast<const float*>(bias)[n];
  }
  out[static_cast<int64_t>(m) * N + n] =
      __float2half_rn(c_fp32[static_cast<int64_t>(m) * tile_n + j] * s + b);
}

template <int MAX_M>
void launch_gemv_m(
    const __half* a, const uint8_t* w, const float* scale,
    const void* bias, int bias_dtype, __half* out,
    int M, int N, int K, int mode, int blk_n, int blk_k, int k_blocks,
    cudaStream_t stream) {
  const int grid = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
  if (mode == 0) {
    tsuki_luna_fp8_w8a16_gemv_kernel<MAX_M, 0><<<grid, kBlockThreads, 0, stream>>>(
        a, w, scale, bias, bias_dtype, out, M, N, K, blk_n, blk_k, k_blocks);
  } else if (mode == 1) {
    tsuki_luna_fp8_w8a16_gemv_kernel<MAX_M, 1><<<grid, kBlockThreads, 0, stream>>>(
        a, w, scale, bias, bias_dtype, out, M, N, K, blk_n, blk_k, k_blocks);
  } else {
    tsuki_luna_fp8_w8a16_gemv_kernel<MAX_M, 2><<<grid, kBlockThreads, 0, stream>>>(
        a, w, scale, bias, bias_dtype, out, M, N, K, blk_n, blk_k, k_blocks);
  }
}

}  // namespace
}  // namespace tsukinokan_fp8

using namespace tsukinokan_fp8;

at::Tensor tsukinokan_sm70_fp8_w8a16_linear_launch(
    const at::Tensor& a,
    const at::Tensor& w_u8,
    const at::Tensor& scale_f32,
    const c10::optional<at::Tensor>& bias_opt,
    int64_t mode,
    int64_t blk_n,
    int64_t blk_k) {
  const c10::cuda::CUDAGuard guard(a.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const int M = static_cast<int>(a.size(0));
  const int K = static_cast<int>(a.size(1));
  const int N = static_cast<int>(w_u8.size(0));
  const int k_blocks = (mode == 2) ? static_cast<int>(scale_f32.size(1)) : 1;

  int bias_dtype = 0;
  const void* bias_ptr = nullptr;
  if (bias_opt.has_value()) {
    const at::Tensor& b = *bias_opt;
    bias_ptr = b.data_ptr();
    bias_dtype = (b.scalar_type() == at::kHalf) ? 1 : 2;
  }

  auto out = at::empty({M, N}, a.options());
  const __half* a_ptr = reinterpret_cast<const __half*>(a.data_ptr());
  const uint8_t* w_ptr = w_u8.data_ptr<uint8_t>();
  const float* s_ptr = scale_f32.data_ptr<float>();
  __half* out_ptr = reinterpret_cast<__half*>(out.data_ptr());

  if (M <= 8 && (reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u && (K & 7) == 0) {
    if (M <= 1) {
      launch_gemv_m<1>(a_ptr, w_ptr, s_ptr, bias_ptr, bias_dtype, out_ptr,
                       M, N, K, mode, blk_n, blk_k, k_blocks, stream);
    } else if (M <= 4) {
      launch_gemv_m<4>(a_ptr, w_ptr, s_ptr, bias_ptr, bias_dtype, out_ptr,
                       M, N, K, mode, blk_n, blk_k, k_blocks, stream);
    } else {
      launch_gemv_m<8>(a_ptr, w_ptr, s_ptr, bias_ptr, bias_dtype, out_ptr,
                       M, N, K, mode, blk_n, blk_k, k_blocks, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  // Prefill path: bounded N-tile lossless FP8->FP16 unpack + cuBLAS Tensor Core
  // GEMM outputting FP32 + FP32 scale epilogue (zero overflow/underflow).
  const int tile_cap = (N < kTileN) ? N : kTileN;
  auto w_tile = at::empty({tile_cap, K}, a.options());
  auto c_fp32 = at::empty({M, tile_cap}, a.options().dtype(at::kFloat));
  at::Tensor row_ms;
  if (mode == 2) {
    row_ms = at::empty({tile_cap}, a.options().dtype(at::kFloat));
  }
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const float alpha = 1.0f;
  const float beta = 0.0f;

  for (int n0 = 0; n0 < N; n0 += tile_cap) {
    const int cur_n = (n0 + tile_cap <= N) ? tile_cap : (N - n0);
    if (mode == 2) {
      const int rb = (cur_n + 255) / 256;
      tsuki_luna_fp8_row_max_scale_kernel<<<rb, 256, 0, stream>>>(
          s_ptr, row_ms.data_ptr<float>(), n0, cur_n, blk_n, k_blocks);
    }
    const int64_t w_elems = static_cast<int64_t>(cur_n) * K;
    const int wb = static_cast<int>((w_elems + 255) / 256);
    tsuki_luna_fp8_unpack_tile_kernel<<<wb, 256, 0, stream>>>(
        w_ptr,
        reinterpret_cast<__half*>(w_tile.data_ptr()),
        s_ptr,
        mode == 2 ? row_ms.data_ptr<float>() : nullptr,
        n0,
        cur_n,
        K,
        mode,
        blk_n,
        blk_k,
        k_blocks);
    // Row-major C[M, cur_n] = A[M, K] @ W[cur_n, K]^T
    // <=> Col-major C^T[cur_n, M] = W^T[cur_n, K] @ A[K, M]
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        cur_n,
        M,
        K,
        &alpha,
        w_tile.data_ptr(),
        CUDA_R_16F,
        K,
        a_ptr,
        CUDA_R_16F,
        K,
        &beta,
        c_fp32.data_ptr<float>(),
        CUDA_R_32F,
        cur_n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS,
                "tsuki_sm70_fp8_w8a16: cublasGemmEx failed with status ",
                static_cast<int>(st));
    const int64_t c_elems = static_cast<int64_t>(M) * cur_n;
    const int cb = static_cast<int>((c_elems + 255) / 256);
    tsuki_luna_fp8_scale_epilogue_kernel<<<cb, 256, 0, stream>>>(
        c_fp32.data_ptr<float>(),
        s_ptr,
        mode == 2 ? row_ms.data_ptr<float>() : nullptr,
        bias_ptr,
        bias_dtype,
        out_ptr,
        M,
        N,
        n0,
        cur_n,
        mode);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
"""

_TSUKI_CPP_SRC = r"""
#include <torch/extension.h>
at::Tensor tsukinokan_sm70_fp8_w8a16_linear_launch(
    const at::Tensor& a,
    const at::Tensor& w_u8,
    const at::Tensor& scale_f32,
    const c10::optional<at::Tensor>& bias_opt,
    int64_t mode,
    int64_t blk_n,
    int64_t blk_k);
"""

_EXT_NAME = (
    "sglang_tsukinokan_sm70_fp8_w8a16_"
    + hashlib.sha1((_TSUKI_CUDA_SRC + _TSUKI_CPP_SRC).encode("utf-8")).hexdigest()[:10]
)

_CAPABILITY_CACHE: Dict[int, Tuple[int, ...]] = {}


def _disabled() -> bool:
    return os.environ.get(_ENV_DISABLE, "").strip().lower() in ("1", "true", "yes", "on")


def _capability_of(device: torch.device) -> Tuple[int, ...]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _CAPABILITY_CACHE.get(idx)
    if cap is None:
        try:
            cap = tuple(torch.cuda.get_device_capability(idx))
        except Exception:
            return ()
        _CAPABILITY_CACHE[idx] = cap
    return cap


@functools.lru_cache(maxsize=1)
def _compile_ext() -> Optional[Any]:
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if shutil.which("nvcc") is None:
        return None
    if _capability_of(torch.device("cuda", torch.cuda.current_device())) != (7, 0):
        return None
    try:
        from torch.utils.cpp_extension import load_inline
    except Exception:
        return None
    with _build_lock:
        try:
            return load_inline(
                name=_EXT_NAME,
                cpp_sources=_TSUKI_CPP_SRC,
                cuda_sources=_TSUKI_CUDA_SRC,
                functions=["tsukinokan_sm70_fp8_w8a16_linear_launch"],
                extra_cuda_cflags=["-O3", "-arch=" + _CUDA_ARCH],
                extra_cflags=["-O3"],
                with_cuda=True,
                verbose=False,
            )
        except Exception as exc:
            logger.warning("tsuki sm70 fp8 w8a16: build failed (%s)", exc)
            return None


def tsuki_sm70_fp8_w8a16_available() -> bool:
    """True when the SM70 W8A16 FP8 CUDA kernel can be compiled and run."""
    if _disabled() or torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if _capability_of(torch.device("cuda", torch.cuda.current_device())) != (7, 0):
        return False
    return _compile_ext() is not None


def _resolve_scale_mode(
    n: int,
    k: int,
    weight_scale: torch.Tensor,
    block_size: Optional[Sequence[int]],
) -> Optional[Tuple[int, int, int]]:
    if block_size is not None and len(block_size) == 2:
        bn, bk = int(block_size[0]), int(block_size[1])
        if (
            bn > 0
            and bk > 0
            and weight_scale.ndim == 2
            and weight_scale.shape[0] == (n + bn - 1) // bn
            and weight_scale.shape[1] == (k + bk - 1) // bk
        ):
            return 2, bn, bk
        return None
    if weight_scale.numel() == 1:
        return 0, 1, 1
    if weight_scale.numel() == n and (
        weight_scale.ndim == 1
        or (weight_scale.ndim == 2 and (weight_scale.shape == (n, 1) or weight_scale.shape == (1, n)))
    ):
        return 1, 1, 1
    return None


def can_use_tsuki_sm70_fp8_w8a16(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: Optional[Sequence[int]] = None,
) -> bool:
    if _disabled() or not x.is_cuda or _capability_of(x.device) != (7, 0):
        return False
    if x.dtype is not torch.float16 or weight.ndim != 2 or x.ndim < 2:
        return False
    if weight.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return False
    n, k = weight.shape
    if x.shape[-1] != k or n < 1 or k < 1:
        return False
    if _resolve_scale_mode(n, k, weight_scale, block_size) is None:
        return False
    return _compile_ext() is not None


def tsuki_sm70_fp8_w8a16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_size: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Compute ``x @ dequant(weight, weight_scale).T + bias`` on SM70."""
    ext = _compile_ext()
    if ext is None:
        raise RuntimeError("tsuki_sm70_fp8_w8a16: extension is unavailable")
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.dtype is not torch.float16:
        raise RuntimeError(
            "tsuki_sm70_fp8_w8a16_linear requires FP16 activations "
            "(V100 has no BF16 tensor cores)."
        )
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    w_u8 = weight.view(torch.uint8)
    if not w_u8.is_contiguous():
        w_u8 = w_u8.contiguous()
    n, k = w_u8.shape
    resolved = _resolve_scale_mode(n, k, weight_scale, block_size)
    if resolved is None:
        raise ValueError(
            f"Unsupported FP8 scale shape {tuple(weight_scale.shape)} for "
            f"weight ({n}, {k}) and block_size={block_size}"
        )
    mode, blk_n, blk_k = resolved
    s_f32 = weight_scale.to(torch.float32).contiguous()
    b_arg = None
    if bias is not None:
        b_arg = bias if bias.dtype in (torch.float16, torch.float32) else bias.to(torch.float16)
        b_arg = b_arg.contiguous()
    out = ext.tsukinokan_sm70_fp8_w8a16_linear_launch(
        x_2d, w_u8, s_f32, b_arg, mode, blk_n, blk_k
    )
    return out.reshape(*x.shape[:-1], n)
