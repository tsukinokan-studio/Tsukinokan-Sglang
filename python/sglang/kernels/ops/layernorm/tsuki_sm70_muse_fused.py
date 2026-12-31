# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Standalone SM70 (Tesla V100) fused norm and QK-norm+RoPE+V-copy kernels.

Designed for Muse Glimmer-class sandwich-norm + unit-weight QK-norm + GPT-J RoPE
decoders where each layer would otherwise launch 6 norm/add kernels and 6 QKV
copy/norm/RoPE kernels:

* ``tsuki_sm70_sandwich_norm``: computes ``res = res + rmsnorm(x, w_post, eps_post)``
  and ``y = rmsnorm(res, w_next, eps_next)`` in a single register-resident pass
  (1 read of ``x``, 1 read of ``res``, 1 write of ``res``, 1 write of ``y``).
* ``tsuki_sm70_qknorm_rope_vcopy``: reads strided ``q/k/v`` views straight out of
  a fused ``qkvg`` buffer, applies unit-weight ``RMSNorm(D=128)`` + optional GPT-J
  interleaved RoPE to ``q`` and ``k``, and writes contiguous ``q_out, k_out, v_out``
  in one launch.

Both kernels are 100% CUDA-Graph capture/replay safe (no host reads, no syncs).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_EXT_NAME = "tsukinokan_sm70_muse_fused_v3"
_DISABLE_ENV = "SGLANG_DISABLE_TSUKI_SM70_MUSE_FUSED"
_loaded_ext = None

_CPP_SOURCES = r"""
std::vector<torch::Tensor> tsuki_sm70_sandwich_norm_cuda(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor w_post,
    torch::Tensor w_next,
    double eps_post,
    double eps_next,
    bool inplace_res);
std::vector<torch::Tensor> tsuki_sm70_qknorm_rope_vcopy_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    double eps,
    bool use_rope,
    bool is_neox);
"""

_CUDA_SOURCES = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <vector>

namespace {

constexpr int kSandThreads = 256;
constexpr int kSandWarps = kSandThreads / 32;
constexpr int kSandMaxU4PerThread = 4;  // 256 * 4 * 8 = 8192 fp16 elements

__device__ __forceinline__ float tsuki_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float tsuki_block_sum(float v, float* s_red) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = tsuki_warp_sum(v);
  if (lane == 0) {
    s_red[wid] = v;
  }
  __syncthreads();
  float acc = (threadIdx.x < kSandWarps) ? s_red[threadIdx.x] : 0.0f;
  if (wid == 0) {
    acc = tsuki_warp_sum(acc);
    if (lane == 0) {
      s_red[0] = acc;
    }
  }
  __syncthreads();
  const float out = s_red[0];
  __syncthreads();
  return out;
}

__global__ __launch_bounds__(kSandThreads)
void tsuki_sandwich_norm_f16_kernel(
    const uint4* __restrict__ x_u4,
    const uint4* __restrict__ res_in_u4,
    uint4* __restrict__ res_out_u4,
    uint4* __restrict__ y_out_u4,
    const uint4* __restrict__ w_post_u4,
    const uint4* __restrict__ w_next_u4,
    int n_u4,
    float inv_n,
    float eps_post,
    float eps_next) {
  __shared__ float s_red[kSandWarps];
  const int64_t row_off = static_cast<int64_t>(blockIdx.x) * n_u4;
  const uint4* x_row = x_u4 + row_off;
  const uint4* ri_row = res_in_u4 + row_off;
  uint4* ro_row = res_out_u4 + row_off;
  uint4* yo_row = y_out_u4 + row_off;

  uint4 rx[kSandMaxU4PerThread];
  uint4 rr[kSandMaxU4PerThread];

  float sq1 = 0.0f;
#pragma unroll
  for (int it = 0; it < kSandMaxU4PerThread; ++it) {
    const int idx = threadIdx.x + it * kSandThreads;
    if (idx < n_u4) {
      uint4 vx = x_row[idx];
      rx[it] = vx;
      rr[it] = ri_row[idx];
      const __half2* hx = reinterpret_cast<const __half2*>(&vx);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(hx[j]);
        sq1 += f.x * f.x + f.y * f.y;
      }
    }
  }
  const float rstd1 = rsqrtf(tsuki_block_sum(sq1, s_red) * inv_n + eps_post);

  float sq2 = 0.0f;
#pragma unroll
  for (int it = 0; it < kSandMaxU4PerThread; ++it) {
    const int idx = threadIdx.x + it * kSandThreads;
    if (idx < n_u4) {
      const uint4 wp = __ldg(w_post_u4 + idx);
      const __half2* hx = reinterpret_cast<const __half2*>(&rx[it]);
      const __half2* hr = reinterpret_cast<const __half2*>(&rr[it]);
      const __half2* hw = reinterpret_cast<const __half2*>(&wp);
      uint4 ro_vec;
      __half2* ho = reinterpret_cast<__half2*>(&ro_vec);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __half22float2(hx[j]);
        const float2 fr = __half22float2(hr[j]);
        const float2 fw = __half22float2(hw[j]);
        const __half nx0 = __float2half_rn(fx.x * rstd1 * fw.x);
        const __half nx1 = __float2half_rn(fx.y * rstd1 * fw.y);
        const __half r0 = __float2half_rn(fr.x + __half2float(nx0));
        const __half r1 = __float2half_rn(fr.y + __half2float(nx1));
        ho[j] = __halves2half2(r0, r1);
        const float rf0 = __half2float(r0);
        const float rf1 = __half2float(r1);
        sq2 += rf0 * rf0 + rf1 * rf1;
      }
      rr[it] = ro_vec;
      ro_row[idx] = ro_vec;
    }
  }
  const float rstd2 = rsqrtf(tsuki_block_sum(sq2, s_red) * inv_n + eps_next);

#pragma unroll
  for (int it = 0; it < kSandMaxU4PerThread; ++it) {
    const int idx = threadIdx.x + it * kSandThreads;
    if (idx < n_u4) {
      const uint4 wn = __ldg(w_next_u4 + idx);
      const __half2* ho = reinterpret_cast<const __half2*>(&rr[it]);
      const __half2* hw = reinterpret_cast<const __half2*>(&wn);
      uint4 yo_vec;
      __half2* hy = reinterpret_cast<__half2*>(&yo_vec);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fo = __half22float2(ho[j]);
        const float2 fw = __half22float2(hw[j]);
        hy[j] = __halves2half2(
            __float2half_rn(fo.x * rstd2 * fw.x),
            __float2half_rn(fo.y * rstd2 * fw.y));
      }
      yo_row[idx] = yo_vec;
    }
  }
}

template <bool USE_ROPE, bool IS_NEOX, bool POS_I64>
__global__ __launch_bounds__(128)
void tsuki_qknorm_rope_vcopy_d128_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    const void* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    int64_t q_stride0,
    int64_t k_stride0,
    int64_t v_stride0,
    int hq,
    int hkv,
    float eps) {
  const int tok = blockIdx.x;
  const int warp_global = blockIdx.y * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_warps = hq + 2 * hkv;
  if (warp_global >= total_warps) {
    return;
  }

  // V copy warp: direct 2 x half2 (8 bytes) per lane for head_dim=128.
  if (warp_global >= hq + hkv) {
    const int vh = warp_global - (hq + hkv);
    const __half2* src = reinterpret_cast<const __half2*>(
        v_in + static_cast<int64_t>(tok) * v_stride0 + vh * 128);
    __half2* dst = reinterpret_cast<__half2*>(
        v_out + (static_cast<int64_t>(tok) * hkv + vh) * 128);
    dst[lane] = src[lane];
    dst[lane + 32] = src[lane + 32];
    return;
  }

  const bool is_q = (warp_global < hq);
  const int h = is_q ? warp_global : (warp_global - hq);
  const int h_cnt = is_q ? hq : hkv;
  const __half2* src = reinterpret_cast<const __half2*>(
      (is_q ? (q_in + static_cast<int64_t>(tok) * q_stride0)
            : (k_in + static_cast<int64_t>(tok) * k_stride0)) +
      h * 128);
  __half2* dst = reinterpret_cast<__half2*>(
      (is_q ? q_out : k_out) + (static_cast<int64_t>(tok) * h_cnt + h) * 128);

  const __half2 p0 = src[lane];
  const __half2 p1 = src[lane + 32];
  float2 f0 = __half22float2(p0);
  float2 f1 = __half22float2(p1);
  float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
  sq = tsuki_warp_sum(sq);
  const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

  // Match apply_qk_norm -> rotary_emb FP16 intermediate rounding.
  __half2 n0 = __halves2half2(__float2half_rn(f0.x * rstd), __float2half_rn(f0.y * rstd));
  __half2 n1 = __halves2half2(__float2half_rn(f1.x * rstd), __float2half_rn(f1.y * rstd));

  if constexpr (USE_ROPE) {
    const int64_t pos = POS_I64
        ? static_cast<const int64_t*>(positions)[tok]
        : static_cast<int64_t>(static_cast<const int32_t*>(positions)[tok]);
    const float* cs = cos_sin_cache + pos * 128;
    const float2 q0 = __half22float2(n0);
    const float2 q1 = __half22float2(n1);
    if constexpr (IS_NEOX) {
      const float c0 = __ldg(cs + lane * 2);
      const float c1 = __ldg(cs + lane * 2 + 1);
      const float s0 = __ldg(cs + 64 + lane * 2);
      const float s1 = __ldg(cs + 64 + lane * 2 + 1);
      n0 = __halves2half2(
          __float2half_rn(q0.x * c0 - q1.x * s0),
          __float2half_rn(q0.y * c1 - q1.y * s1));
      n1 = __halves2half2(
          __float2half_rn(q1.x * c0 + q0.x * s0),
          __float2half_rn(q1.y * c1 + q0.y * s1));
    } else {
      const float c0 = __ldg(cs + lane);
      const float s0 = __ldg(cs + 64 + lane);
      const float c1 = __ldg(cs + lane + 32);
      const float s1 = __ldg(cs + 64 + lane + 32);
      n0 = __halves2half2(
          __float2half_rn(q0.x * c0 - q0.y * s0),
          __float2half_rn(q0.y * c0 + q0.x * s0));
      n1 = __halves2half2(
          __float2half_rn(q1.x * c1 - q1.y * s1),
          __float2half_rn(q1.y * c1 + q1.x * s1));
    }
  }

  dst[lane] = n0;
  dst[lane + 32] = n1;
}

}  // namespace

std::vector<torch::Tensor> tsuki_sm70_sandwich_norm_cuda(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor w_post,
    torch::Tensor w_next,
    double eps_post,
    double eps_next,
    bool inplace_res) {
  const int64_t n = x.size(-1);
  const int64_t rows = x.numel() / n;
  auto y = torch::empty_like(x);
  auto res_out = inplace_res ? residual : torch::empty_like(residual);
  if (rows == 0) {
    return {res_out, y};
  }
  const int device = x.get_device();
  c10::cuda::OptionalCUDAGuard guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const int n_u4 = static_cast<int>(n / 8);
  tsuki_sandwich_norm_f16_kernel<<<static_cast<unsigned>(rows), kSandThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const uint4*>(residual.data_ptr<at::Half>()),
      reinterpret_cast<uint4*>(res_out.data_ptr<at::Half>()),
      reinterpret_cast<uint4*>(y.data_ptr<at::Half>()),
      reinterpret_cast<const uint4*>(w_post.data_ptr<at::Half>()),
      reinterpret_cast<const uint4*>(w_next.data_ptr<at::Half>()),
      n_u4,
      1.0f / static_cast<float>(n),
      static_cast<float>(eps_post),
      static_cast<float>(eps_next));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {res_out, y};
}

std::vector<torch::Tensor> tsuki_sm70_qknorm_rope_vcopy_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    double eps,
    bool use_rope,
    bool is_neox) {
  const int64_t m = q.size(0);
  const int hq = static_cast<int>(q.size(1) / 128);
  const int hkv = static_cast<int>(k.size(1) / 128);
  auto q_out = torch::empty({m, hq * 128}, q.options());
  auto k_out = torch::empty({m, hkv * 128}, k.options());
  auto v_out = torch::empty({m, hkv * 128}, v.options());
  if (m == 0) {
    return {q_out, k_out, v_out};
  }
  const int device = q.get_device();
  c10::cuda::OptionalCUDAGuard guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const int total_warps = hq + 2 * hkv;
  const dim3 grid(static_cast<unsigned>(m), static_cast<unsigned>((total_warps + 3) / 4));
  const bool pos_i64 = (positions.scalar_type() == at::kLong);
  const float* cs_ptr = use_rope ? cos_sin_cache.data_ptr<float>() : nullptr;
#define TSUKI_LAUNCH_QKR(RB, NB, PB)                                           \
  tsuki_qknorm_rope_vcopy_d128_kernel<RB, NB, PB><<<grid, 128, 0, stream>>>(   \
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),                 \
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),                 \
      reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),                 \
      reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),                   \
      reinterpret_cast<__half*>(k_out.data_ptr<at::Half>()),                   \
      reinterpret_cast<__half*>(v_out.data_ptr<at::Half>()),                   \
      (RB) ? positions.data_ptr() : nullptr, cs_ptr,                           \
      q.stride(0), k.stride(0), v.stride(0), hq, hkv, static_cast<float>(eps))
  if (use_rope) {
    if (is_neox) {
      if (pos_i64) { TSUKI_LAUNCH_QKR(true, true, true); }
      else { TSUKI_LAUNCH_QKR(true, true, false); }
    } else {
      if (pos_i64) { TSUKI_LAUNCH_QKR(true, false, true); }
      else { TSUKI_LAUNCH_QKR(true, false, false); }
    }
  } else {
    TSUKI_LAUNCH_QKR(false, false, true);
  }
#undef TSUKI_LAUNCH_QKR
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q_out, k_out, v_out};
}
"""


@contextmanager
def _build_lock(name: str):
    try:
        import fcntl
    except ImportError:
        yield
        return
    path = os.path.join(tempfile.gettempdir(), f".{name}.lock")
    with open(path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _ext_or_none():
    global _loaded_ext
    if _loaded_ext is not None:
        return _loaded_ext
    if os.environ.get(_DISABLE_ENV, "").lower() in ("1", "true", "yes"):
        return None
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if shutil.which("nvcc") is None or torch.cuda.is_current_stream_capturing():
        return None
    if torch.cuda.get_device_capability() != (7, 0):
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with _build_lock(_EXT_NAME):
            _loaded_ext = load_inline(
                name=_EXT_NAME,
                cpp_sources=_CPP_SOURCES,
                cuda_sources=_CUDA_SOURCES,
                functions=[
                    "tsuki_sm70_sandwich_norm_cuda",
                    "tsuki_sm70_qknorm_rope_vcopy_cuda",
                ],
                extra_cuda_cflags=["-O3", "-arch=sm_70"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception as exc:
        logger.warning("tsuki SM70 muse fused build failed: %s", exc)
        return None
    return _loaded_ext


def warmup_tsuki_sm70_muse_fused() -> bool:
    return _ext_or_none() is not None


def tsuki_sm70_sandwich_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_next: torch.Tensor,
    eps_post: float,
    eps_next: float,
    *,
    inplace_res: bool = True,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    ext = _ext_or_none()
    if ext is None:
        return None
    if (
        not x.is_cuda
        or x.dtype is not torch.float16
        or residual.dtype is not torch.float16
        or w_post.dtype is not torch.float16
        or w_next.dtype is not torch.float16
        or not x.is_contiguous()
        or not residual.is_contiguous()
        or not w_post.is_contiguous()
        or not w_next.is_contiguous()
        or x.shape != residual.shape
    ):
        return None
    n = x.shape[-1]
    if n == 0 or (n & 7) != 0 or n > 8192:
        return None
    if (
        (x.data_ptr() | residual.data_ptr() | w_post.data_ptr() | w_next.data_ptr())
        & 15
    ) != 0:
        return None
    res_out, y_out = ext.tsuki_sm70_sandwich_norm_cuda(
        x, residual, w_post, w_next, float(eps_post), float(eps_next), inplace_res
    )
    return res_out, y_out


def tsuki_sm70_qknorm_rope_vcopy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: Optional[torch.Tensor],
    cos_sin_cache: Optional[torch.Tensor],
    eps: float,
    head_dim: int,
    use_rope: bool,
    is_neox: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    ext = _ext_or_none()
    if ext is None or head_dim != 128:
        return None
    if (
        not q.is_cuda
        or q.dtype is not torch.float16
        or k.dtype is not torch.float16
        or v.dtype is not torch.float16
        or q.ndim != 2
        or k.ndim != 2
        or v.ndim != 2
        or q.stride(1) != 1
        or k.stride(1) != 1
        or v.stride(1) != 1
        or q.size(1) % 128 != 0
        or k.size(1) % 128 != 0
        or v.size(1) != k.size(1)
        or ((q.data_ptr() | k.data_ptr() | v.data_ptr()) & 3) != 0
        or (q.stride(0) | k.stride(0) | v.stride(0)) & 1
    ):
        return None
    if use_rope:
        if (
            positions is None
            or cos_sin_cache is None
            or positions.dtype not in (torch.int64, torch.int32)
            or not positions.is_contiguous()
            or cos_sin_cache.dtype is not torch.float32
            or not cos_sin_cache.is_contiguous()
            or cos_sin_cache.shape[1] != 128
        ):
            return None
        cs = cos_sin_cache
        pos = positions
    else:
        cs = torch.empty(0, dtype=torch.float32, device=q.device)
        pos = torch.empty(0, dtype=torch.int64, device=q.device)
    q_out, k_out, v_out = ext.tsuki_sm70_qknorm_rope_vcopy_cuda(
        q, k, v, pos, cs, float(eps), bool(use_rope), bool(is_neox)
    )
    return q_out, k_out, v_out


__all__ = [
    "tsuki_sm70_qknorm_rope_vcopy",
    "tsuki_sm70_sandwich_norm",
    "warmup_tsuki_sm70_muse_fused",
]
