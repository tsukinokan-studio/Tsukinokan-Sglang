# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Wave 3 SM70 (Tesla V100) fused MoE top-k router v2 -- Tsukinokan/moon family.

Standalone CUDA JIT fast path for tiny-batch MoE routing on SM70:

  * ``E = 128, K in {4, 8}``  (128-expert decode router, uint2 loads)
  * ``E = 256, K = 8``        (256-expert decode router, uint4 loads)
  * ``E = 512, K = 10``       (512-expert decode router, 2x uint4 loads)
  * ``1 <= M <= 64`` tokens per launch (decode CONC=1..16 + MTP3 verify)
  * Plus ``tsuki_sm70_gemma4_fused_routing`` for arbitrary ``E <= 512``,
    ``1 <= K <= 16``, ``fp16 / bf16 / fp32`` logits & per-expert scales.

Features in v2:
  * Optional ``token_expert_indices`` (``None`` avoids allocating ``_tsuki_tei``)
  * Full-row softmax denominator when ``use_sigmoid=False, renormalize=False``
    (exact match to ``topk_softmax``; skips extra exp sum when ``renormalize=True``)
  * Sigmoid routing with optional fp32 ``correction_bias`` (select top-K on
    ``sigmoid(x) + bias``, emit unbiased ``sigmoid(x)`` weights, optional
    renormalize + ``routed_scaling_factor``)
  * Degenerate rows (NaN, +inf, all -inf) emit zero weights and ids ``0..K-1``.
"""

from __future__ import annotations

import functools
import hashlib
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
    "tsuki_sm70_gemma4_fused_routing",
    "warmup_tsuki_sm70_router",
]

TSUKI_SM70_ROUTER_SUPPORTED: Tuple[Tuple[int, int], ...] = (
    (128, 4),
    (128, 8),
    (256, 8),
    (512, 10),
)
TSUKI_SM70_ROUTER_MAX_M = 64

_ENV_DISABLE = "SGLANG_DISABLE_TSUKI_SM70_ROUTER"
_CUDA_ARCH = "sm_70"
_build_lock = threading.Lock()

_TSUKI_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace tsukinokan_moon {
namespace {

constexpr float kTsukiLog2E = 1.4426950408889634f;

template <int E>
__device__ __forceinline__ unsigned tsuki_key_f16(const half h, const int id) {
  unsigned b = __half_as_ushort(h);
  if ((b & 0x7fffu) == 0u) b = 0u;
  const unsigned ordered = (b & 0x8000u) ? (~b & 0xffffu) : (b ^ 0x8000u);
  constexpr int kShift = (E == 512) ? 9 : ((E == 256) ? 8 : 7);
  return (ordered << kShift) | static_cast<unsigned>(E - 1 - id);
}

__device__ __forceinline__ uint64_t tsuki_key_f32(const float v, const int id) {
  unsigned b = __float_as_uint(v);
  if ((b & 0x7fffffffu) == 0u) b = 0u;
  const unsigned ordered = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<unsigned>(0xffff - id);
}

__device__ __forceinline__ float tsuki_load_scalar_f32(
    const void* ptr, int64_t idx, int dtype_code) {
  if (dtype_code == 0) {
    return __half2float(reinterpret_cast<const half*>(ptr)[idx]);
  } else if (dtype_code == 1) {
    return reinterpret_cast<const float*>(ptr)[idx];
  } else {
    // bf16: exact 16-bit left shift on SM70 (no hardware bf16 ALU).
    uint32_t bits = static_cast<uint32_t>(
                        reinterpret_cast<const uint16_t*>(ptr)[idx]) << 16;
    return __uint_as_float(bits);
  }
}

__device__ __forceinline__ unsigned tsuki_warp_max_u32(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = max(value, __shfl_xor_sync(0xffffffffu, value, d));
  return value;
}

__device__ __forceinline__ uint64_t tsuki_warp_max_u64(uint64_t value) {
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    uint64_t other = __shfl_xor_sync(0xffffffffu, value, d);
    if (other > value) value = other;
  }
  return value;
}

__device__ __forceinline__ float tsuki_warp_max_f32(float value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, d));
  return value;
}

__device__ __forceinline__ float tsuki_warp_sum(float value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, d);
  return value;
}

template <int E>
__device__ __forceinline__ float tsuki_unpack_f16(const unsigned packed) {
  constexpr int kShift = (E == 512) ? 9 : ((E == 256) ? 8 : 7);
  const unsigned ordered = packed >> kShift;
  const unsigned bits =
      (ordered & 0x8000u) ? (ordered ^ 0x8000u) : (~ordered & 0xffffu);
  return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float tsuki_sigmoid(float x) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * kTsukiLog2E));
  return 1.0f / (1.0f + e);
}

template <int E, int K, bool kUseSigmoid>
__device__ __forceinline__ void tsuki_route_row(
    const half* __restrict__ row_logits,
    const float* __restrict__ correction_bias,
    float* __restrict__ row_weights,
    int* __restrict__ row_ids,
    int* __restrict__ row_source,
    const int m,
    const int row,
    const bool renormalize,
    const float routed_scaling_factor) {
  constexpr int kPerLane = E / 32;  // 4 (E=128), 8 (E=256), or 16 (E=512)
  constexpr int kIdMask = E - 1;
  const int lane = threadIdx.x & 31;

  float vals[kPerLane];
  unsigned keys[kPerLane];
  bool moon_nan_inf = false;
  bool moon_all_neg_inf = true;
  float lane_max = -INFINITY;

  if constexpr (E == 128) {
    const uint2 raw = *reinterpret_cast<const uint2*>(row_logits + lane * 4);
    const half* hs = reinterpret_cast<const half*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half h = hs[i];
      const unsigned b = __half_as_ushort(h);
      moon_nan_inf |= (b & 0x7fffu) >= 0x7c00u && (b & 0x8000u) == 0u;
      moon_nan_inf |= (b & 0x7fffu) > 0x7c00u;
      moon_all_neg_inf &= (b == 0xfc00u);
      const float fv = __half2float(h);
      vals[i] = fv;
      lane_max = fmaxf(lane_max, fv);
      keys[i] = tsuki_key_f16<E>(h, lane * 4 + i);
    }
  } else if constexpr (E == 256) {
    const uint4 raw = *reinterpret_cast<const uint4*>(row_logits + lane * 8);
    const half* hs = reinterpret_cast<const half*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const half h = hs[i];
      const unsigned b = __half_as_ushort(h);
      moon_nan_inf |= (b & 0x7fffu) >= 0x7c00u && (b & 0x8000u) == 0u;
      moon_nan_inf |= (b & 0x7fffu) > 0x7c00u;
      moon_all_neg_inf &= (b == 0xfc00u);
      const float fv = __half2float(h);
      vals[i] = fv;
      lane_max = fmaxf(lane_max, fv);
      keys[i] = tsuki_key_f16<E>(h, lane * 8 + i);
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
      moon_nan_inf |= (ba & 0x7fffu) >= 0x7c00u && (ba & 0x8000u) == 0u;
      moon_nan_inf |= (ba & 0x7fffu) > 0x7c00u;
      moon_all_neg_inf &= (ba == 0xfc00u);
      const float fa = __half2float(ha);
      vals[i] = fa;
      lane_max = fmaxf(lane_max, fa);
      keys[i] = tsuki_key_f16<E>(ha, lane * 16 + i);

      const half hb = h1[i];
      const unsigned bb = __half_as_ushort(hb);
      moon_nan_inf |= (bb & 0x7fffu) >= 0x7c00u && (bb & 0x8000u) == 0u;
      moon_nan_inf |= (bb & 0x7fffu) > 0x7c00u;
      moon_all_neg_inf &= (bb == 0xfc00u);
      const float fb = __half2float(hb);
      vals[i + 8] = fb;
      lane_max = fmaxf(lane_max, fb);
      keys[i + 8] = tsuki_key_f16<E>(hb, lane * 16 + 8 + i);
    }
  }

  const bool invalid =
      __any_sync(0xffffffffu, moon_nan_inf) ||
      !__any_sync(0xffffffffu, !moon_all_neg_inf);
  if (invalid) {
    if (lane < K) {
      row_weights[lane] = 0.0f;
      row_ids[lane] = lane;
      if (row_source != nullptr) row_source[lane] = lane * m + row;
    }
    return;
  }

  __shared__ unsigned s_moon_ids[K];
  __shared__ float s_moon_vals[K];

  if (kUseSigmoid && correction_bias != nullptr) {
    // Select top-K by sigmoid(x) + bias; gather unbiased sigmoid(x) weights.
    uint64_t score_keys[kPerLane];
    float sigs[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int id = lane * kPerLane + i;
      const float s = tsuki_sigmoid(vals[i]);
      sigs[i] = s;
      score_keys[i] = tsuki_key_f32(s + correction_bias[id], id);
    }
    unsigned consumed = 0;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
      uint64_t best = 0;
      int best_i = -1;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        if ((score_keys[i] > best) && ((consumed & (1u << i)) == 0u)) {
          best = score_keys[i];
          best_i = i;
        }
      }
      const uint64_t row_max = tsuki_warp_max_u64(best);
      if (best == row_max && best_i >= 0) {
        consumed |= (1u << best_i);
        s_moon_ids[rank] = static_cast<unsigned>(lane * kPerLane + best_i);
        s_moon_vals[rank] = sigs[best_i];
      }
    }
    __syncwarp();
  } else {
    unsigned consumed = 0;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
      unsigned best = 0;
      int best_i = -1;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        if ((keys[i] > best) && ((consumed & (1u << i)) == 0u)) {
          best = keys[i];
          best_i = i;
        }
      }
      const unsigned row_max = tsuki_warp_max_u32(best);
      if (best == row_max && best_i >= 0) {
        consumed |= (1u << best_i);
        s_moon_ids[rank] = static_cast<unsigned>((E - 1) - static_cast<int>(best & kIdMask));
        s_moon_vals[rank] = vals[best_i];
      }
    }
    __syncwarp();
  }

  float tsuki_weight = 0.0f;
  float full_sum_exp = 1.0f;
  const float row_max_f = tsuki_warp_max_f32(lane_max);
  if constexpr (!kUseSigmoid) {
    if (!renormalize) {
      float lane_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        float e;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"((vals[i] - row_max_f) * kTsukiLog2E));
        lane_sum += e;
      }
      full_sum_exp = tsuki_warp_sum(lane_sum);
      full_sum_exp = full_sum_exp > 0.0f ? full_sum_exp : 1.0f;
    }
  }

  if (lane < K) {
    const float value = s_moon_vals[lane];
    if constexpr (kUseSigmoid) {
      if (correction_bias != nullptr) {
        tsuki_weight = value;  // already unbiased sigmoid(x)
      } else {
        tsuki_weight = tsuki_sigmoid(value);
      }
    } else {
      float e;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"((value - row_max_f) * kTsukiLog2E));
      tsuki_weight = renormalize ? e : (e / full_sum_exp);
    }
  }

  if (renormalize) {
    float denom = tsuki_warp_sum(lane < K ? tsuki_weight : 0.0f);
    denom = denom > 0.0f ? denom : 1.0f;
    if (lane < K) {
      float norm_w;
      asm("div.full.f32 %0, %1, %2;" : "=f"(norm_w) : "f"(tsuki_weight), "f"(denom));
      tsuki_weight = norm_w;
    }
  }

  if (lane < K) {
    row_weights[lane] = tsuki_weight * routed_scaling_factor;
    row_ids[lane] = static_cast<int>(s_moon_ids[lane]);
    if (row_source != nullptr) row_source[lane] = lane * m + row;
  }
}

template <int E, int K, bool kUseSigmoid>
__global__ void __launch_bounds__(32) tsukinokan_sm70_fused_router_kernel(
    const half* __restrict__ logits,
    const float* __restrict__ correction_bias,
    float* __restrict__ weights,
    int* __restrict__ ids,
    int* __restrict__ source,
    const int m,
    const bool renormalize,
    const float routed_scaling_factor) {
  const int row = blockIdx.x;
  tsuki_route_row<E, K, kUseSigmoid>(
      logits + static_cast<size_t>(row) * E,
      correction_bias,
      weights + row * K,
      ids + row * K,
      source != nullptr ? source + row * K : nullptr,
      m,
      row,
      renormalize,
      routed_scaling_factor);
}

// Generic warp-per-row Gemma4 fused routing:
//   top-K over arbitrary E <= 512, 1 <= K <= 16, fp16/fp32/bf16 logits & scales,
//   softmax over the top-K logits only, multiplied by per_expert_scale[id].
__global__ void __launch_bounds__(32) tsukinokan_sm70_gemma4_router_kernel(
    const void* __restrict__ logits,
    const void* __restrict__ per_expert_scale,
    float* __restrict__ weights,
    int* __restrict__ ids,
    int E,
    int K,
    int logit_dtype,
    int scale_dtype) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int64_t row_off = static_cast<int64_t>(row) * E;

  uint64_t keys[16];
  float vals[16];
  int cnt = 0;
  for (int e = lane; e < E; e += 32) {
    const float v = tsuki_load_scalar_f32(logits, row_off + e, logit_dtype);
    vals[cnt] = v;
    keys[cnt] = tsuki_key_f32(v, e);
    cnt++;
  }

  __shared__ float s_vals[16];
  __shared__ int s_ids[16];
  unsigned consumed = 0;
  for (int rank = 0; rank < K; ++rank) {
    uint64_t best = 0;
    int best_i = -1;
    for (int i = 0; i < cnt; ++i) {
      if ((keys[i] > best) && ((consumed & (1u << i)) == 0u)) {
        best = keys[i];
        best_i = i;
      }
    }
    const uint64_t row_max = tsuki_warp_max_u64(best);
    if (best == row_max && best_i >= 0) {
      consumed |= (1u << best_i);
      s_ids[rank] = lane + best_i * 32;
      s_vals[rank] = vals[best_i];
    }
  }
  __syncwarp();

  float w = 0.0f;
  if (lane < K) {
    const float mx = s_vals[0];
    w = __expf(s_vals[lane] - mx);
  }
  float denom = tsuki_warp_sum(lane < K ? w : 0.0f);
  denom = denom > 0.0f ? denom : 1.0f;
  if (lane < K) {
    const int eid = s_ids[lane];
    const float sc = tsuki_load_scalar_f32(per_expert_scale, eid, scale_dtype);
    weights[row * K + lane] = (w / denom) * sc;
    ids[row * K + lane] = eid;
  }
}

int dtype_code_of(at::ScalarType st) {
  if (st == at::kHalf) return 0;
  if (st == at::kFloat) return 1;
  return 2;  // bf16
}

}  // namespace
}  // namespace tsukinokan_moon

using namespace tsukinokan_moon;

void tsukinokan_sm70_fused_router_launch(
    const at::Tensor& logits,
    const at::Tensor& weights,
    const at::Tensor& ids,
    const c10::optional<at::Tensor>& source,
    const c10::optional<at::Tensor>& correction_bias,
    bool use_sigmoid,
    bool renormalize,
    double routed_scaling_factor) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kHalf &&
                  logits.is_contiguous() && logits.dim() == 2,
              "tsukinokan router: logits must be contiguous CUDA fp16 [M, E]");
  const int m = static_cast<int>(logits.size(0));
  const int e = static_cast<int>(logits.size(1));
  const int k = static_cast<int>(ids.size(1));
  TORCH_CHECK(m >= 1 && m <= 64, "tsukinokan router: expects 1 <= M <= 64");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(logits.data_ptr()) % 8 == 0,
              "tsukinokan router: logits must be 8-byte aligned");
  if (e == 256 || e == 512) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0,
                "tsukinokan router: logits must be 16-byte aligned for E>=256");
  }
  const c10::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const half* l_ptr = reinterpret_cast<const half*>(logits.data_ptr());
  float* w_ptr = weights.data_ptr<float>();
  int* i_ptr = ids.data_ptr<int>();
  int* s_ptr = source.has_value() ? source->data_ptr<int>() : nullptr;
  const float* b_ptr =
      correction_bias.has_value() ? correction_bias->data_ptr<float>() : nullptr;
  const float rsf = static_cast<float>(routed_scaling_factor);

  if (e == 128 && k == 4) {
    if (use_sigmoid)
      tsukinokan_sm70_fused_router_kernel<128, 4, true><<<m, 32, 0, stream>>>(
          l_ptr, b_ptr, w_ptr, i_ptr, s_ptr, m, renormalize, rsf);
    else
      tsukinokan_sm70_fused_router_kernel<128, 4, false><<<m, 32, 0, stream>>>(
          l_ptr, b_ptr, w_ptr, i_ptr, s_ptr, m, renormalize, rsf);
  } else if (e == 128 && k == 8) {
    if (use_sigmoid)
      tsukinokan_sm70_fused_router_kernel<128, 8, true><<<m, 32, 0, stream>>>(
          l_ptr, b_ptr, w_ptr, i_ptr, s_ptr, m, renormalize, rsf);
    else
      tsukinokan_sm70_fused_router_kernel<128, 8, false><<<m, 32, 0, stream>>>(
          l_ptr, b_ptr, w_ptr, i_ptr, s_ptr, m, renormalize, rsf);
  } else if (e == 256 && k == 8) {
    if (use_sigmoid)
      tsukinokan_sm70_fused_router_kernel<256, 8, true><<<m, 32, 0, stream>>>(
          l_ptr, b_ptr, w_ptr, i_ptr, s_ptr, m, renormalize, rsf);
    else
      tsukinokan_sm70_fused_router_kernel<256, 8, false><<<m, 32, 0, stream>>>(
          l_ptr, b_ptr, w_ptr, i_ptr, s_ptr, m, renormalize, rsf);
  } else if (e == 512 && k == 10) {
    if (use_sigmoid)
      tsukinokan_sm70_fused_router_kernel<512, 10, true><<<m, 32, 0, stream>>>(
          l_ptr, b_ptr, w_ptr, i_ptr, s_ptr, m, renormalize, rsf);
    else
      tsukinokan_sm70_fused_router_kernel<512, 10, false><<<m, 32, 0, stream>>>(
          l_ptr, b_ptr, w_ptr, i_ptr, s_ptr, m, renormalize, rsf);
  } else {
    TORCH_CHECK(false, "tsukinokan router: unsupported (E, K)");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tsukinokan_sm70_gemma4_router_launch(
    const at::Tensor& logits,
    const at::Tensor& per_expert_scale,
    const at::Tensor& weights,
    const at::Tensor& ids) {
  const int m = static_cast<int>(logits.size(0));
  const int e = static_cast<int>(logits.size(1));
  const int k = static_cast<int>(ids.size(1));
  TORCH_CHECK(e >= 1 && e <= 512 && k >= 1 && k <= 16 && k <= e,
              "gemma4 router: expects 1<=E<=512, 1<=K<=16, K<=E");
  const c10::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  tsukinokan_sm70_gemma4_router_kernel<<<m, 32, 0, stream>>>(
      logits.data_ptr(),
      per_expert_scale.data_ptr(),
      weights.data_ptr<float>(),
      ids.data_ptr<int>(),
      e,
      k,
      dtype_code_of(logits.scalar_type()),
      dtype_code_of(per_expert_scale.scalar_type()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_TSUKI_CPP_SRC = r"""
#include <torch/extension.h>

void tsukinokan_sm70_fused_router_launch(
    const at::Tensor& logits,
    const at::Tensor& weights,
    const at::Tensor& ids,
    const c10::optional<at::Tensor>& source,
    const c10::optional<at::Tensor>& correction_bias,
    bool use_sigmoid,
    bool renormalize,
    double routed_scaling_factor);

void tsukinokan_sm70_gemma4_router_launch(
    const at::Tensor& logits,
    const at::Tensor& per_expert_scale,
    const at::Tensor& weights,
    const at::Tensor& ids);
"""

_EXT_NAME = (
    "sglang_tsukinokan_sm70_router_v2_s"
    + hashlib.sha1((_TSUKI_CUDA_SRC + _TSUKI_CPP_SRC).encode("utf-8")).hexdigest()[:10]
)


def _disabled_by_env() -> bool:
    return os.environ.get(_ENV_DISABLE, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_CAPABILITY_CACHE: Dict[int, Tuple[int, ...]] = {}


def _capability_of(device: torch.device) -> Tuple[int, ...]:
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
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if shutil.which("nvcc") is None:
        return None
    if _capability_of(torch.device("cuda", torch.cuda.current_device())) != (7, 0):
        return None
    try:
        from torch.utils.cpp_extension import load_inline
    except Exception as exc:
        logger.debug("tsuki sm70 router v2: cpp_extension unavailable (%s)", exc)
        return None
    attempts = (
        (["-O3", "-arch=" + _CUDA_ARCH], None, ""),
        (["-O3"], "7.0", "_archlist"),
    )
    last_error: Optional[BaseException] = None
    with _build_lock:
        for extra_cuda_cflags, arch_list, name_suffix in attempts:
            prev = os.environ.get("TORCH_CUDA_ARCH_LIST")
            if arch_list is not None:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
            try:
                return load_inline(
                    name=_EXT_NAME + name_suffix,
                    cpp_sources=_TSUKI_CPP_SRC,
                    cuda_sources=_TSUKI_CUDA_SRC,
                    functions=[
                        "tsukinokan_sm70_fused_router_launch",
                        "tsukinokan_sm70_gemma4_router_launch",
                    ],
                    extra_cuda_cflags=list(extra_cuda_cflags),
                    extra_cflags=["-O3"],
                    with_cuda=True,
                    verbose=False,
                )
            except Exception as exc:
                last_error = exc
            finally:
                if arch_list is not None:
                    if prev is None:
                        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                    else:
                        os.environ["TORCH_CUDA_ARCH_LIST"] = prev
    logger.warning("tsuki sm70 router v2: build failed (%s)", last_error)
    return None


def _get_ext() -> Optional[Any]:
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


def _router_unsupported_reason(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: Optional[torch.Tensor],
    *,
    correction_bias: Optional[torch.Tensor] = None,
) -> Optional[str]:
    if torch.version.hip is not None or not torch.cuda.is_available():
        return "CUDA unavailable"
    if not gating_output.is_cuda or _capability_of(gating_output.device) != (7, 0):
        return "device is not SM70"
    if gating_output.dtype != torch.float16 or gating_output.ndim != 2:
        return "gating_output must be fp16 [M, E]"
    num_tokens, num_experts = gating_output.shape
    if not (1 <= num_tokens <= TSUKI_SM70_ROUTER_MAX_M):
        return "M out of range"
    top_k = topk_ids.shape[1] if topk_ids.ndim == 2 else -1
    if (num_experts, top_k) not in TSUKI_SM70_ROUTER_SUPPORTED:
        return "unsupported (E, K)"
    align = 16 if num_experts >= 256 else 8
    if not gating_output.is_contiguous() or gating_output.data_ptr() % align != 0:
        return "gating_output alignment/contiguity"
    expected = (num_tokens, top_k)
    for name, tensor, dtype in (
        ("topk_weights", topk_weights, torch.float32),
        ("topk_ids", topk_ids, torch.int32),
    ):
        if (
            tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tuple(tensor.shape) != expected
            or tensor.device != gating_output.device
        ):
            return "%s contract mismatch" % name
    if token_expert_indices is not None and (
        token_expert_indices.dtype != torch.int32
        or not token_expert_indices.is_contiguous()
        or tuple(token_expert_indices.shape) != expected
        or token_expert_indices.device != gating_output.device
    ):
        return "token_expert_indices contract mismatch"
    if correction_bias is not None and (
        correction_bias.dtype != torch.float32
        or not correction_bias.is_contiguous()
        or tuple(correction_bias.shape) != (num_experts,)
        or correction_bias.device != gating_output.device
    ):
        return "correction_bias contract mismatch"
    return None


def can_use_tsuki_sm70_router(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: Optional[torch.Tensor] = None,
    *,
    use_sigmoid: bool = False,
    renormalize: bool = False,
    correction_bias: Optional[torch.Tensor] = None,
) -> bool:
    if _disabled_by_env():
        return False
    return (
        _router_unsupported_reason(
            gating_output,
            topk_weights,
            topk_ids,
            token_expert_indices,
            correction_bias=correction_bias,
        )
        is None
    )


_launch_error_logged = False


def tsuki_sm70_fused_topk_router(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: Optional[torch.Tensor] = None,
    *,
    use_sigmoid: bool = False,
    renormalize: bool = False,
    correction_bias: Optional[torch.Tensor] = None,
    routed_scaling_factor: float = 1.0,
) -> bool:
    global _launch_error_logged
    if _disabled_by_env():
        return False
    if (
        _router_unsupported_reason(
            gating_output,
            topk_weights,
            topk_ids,
            token_expert_indices,
            correction_bias=correction_bias,
        )
        is not None
    ):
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
            correction_bias,
            bool(use_sigmoid),
            bool(renormalize),
            float(routed_scaling_factor),
        )
        return True
    except Exception as exc:
        if not _launch_error_logged:
            _launch_error_logged = True
            logger.warning("tsuki sm70 router v2: launch failed (%s)", exc)
        return False


def tsuki_sm70_gemma4_fused_routing(
    gating_output: torch.Tensor,
    per_expert_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """SM70 one-launch Gemma4 router (E <= 512, 1 <= K <= 16, fp16/bf16/fp32)."""
    if _disabled_by_env() or torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if not gating_output.is_cuda or _capability_of(gating_output.device) != (7, 0):
        return False
    if gating_output.ndim != 2 or per_expert_scale.ndim != 1:
        return False
    t, e = gating_output.shape
    if t == 0 or not (1 <= e <= 512) or per_expert_scale.shape[0] != e:
        return False
    if topk_ids.ndim != 2 or topk_ids.shape[0] != t or not (1 <= topk_ids.shape[1] <= min(16, e)):
        return False
    if gating_output.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        return False
    if per_expert_scale.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        return False
    if topk_weights.dtype != torch.float32 or topk_ids.dtype != torch.int32:
        return False
    if not (
        gating_output.is_contiguous()
        and per_expert_scale.is_contiguous()
        and topk_weights.is_contiguous()
        and topk_ids.is_contiguous()
    ):
        return False
    ext = _get_ext()
    if ext is None:
        return False
    try:
        ext.tsukinokan_sm70_gemma4_router_launch(
            gating_output, per_expert_scale, topk_weights, topk_ids
        )
        return True
    except Exception as exc:
        logger.debug("tsuki sm70 gemma4 router failed (%s)", exc)
        return False


def warmup_tsuki_sm70_router() -> bool:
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
            logits = torch.zeros((1, num_experts), dtype=torch.float16, device=device)
            w = torch.empty((1, top_k), dtype=torch.float32, device=device)
            ids = torch.empty((1, top_k), dtype=torch.int32, device=device)
            ext.tsukinokan_sm70_fused_router_launch(
                logits, w, ids, None, None, False, True, 1.0
            )
            ext.tsukinokan_sm70_fused_router_launch(
                logits, w, ids, None, None, True, True, 1.0
            )
        torch.cuda.synchronize(device)
        return True
    except Exception as exc:
        logger.warning("tsuki sm70 router v2: warmup failed (%s)", exc)
        return False
