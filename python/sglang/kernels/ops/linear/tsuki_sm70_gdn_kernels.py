# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Wave 3: standalone SM70 (Tesla V100) GDN linear-attention & fused-epilogue kernels.

Target path: python/sglang/kernels/ops/linear/tsuki_sm70_gdn_kernels.py

This module is fully self-contained (stdlib + torch only) and ships three
hand-written CUDA JIT kernels under the ``tsukinokan_sm70_gdn`` extension:

* ``tsuki_sm70_gdn_rmsnorm_gated_onepass`` -- fused one-pass gated RMSNorm
  (``out = rmsnorm(x) * weight * silu(z)``) for the GDN output gate. One CTA
  per row, 64 threads (2 warps), fp32 accumulation, mirroring the reference
  Triton ``num_warps=2`` launch.

* ``tsuki_sm70_fused_qk_norm_rope`` -- fused per-head RMSNorm + rotate-half
  RoPE applied in place on packed or split q/k tensors. Normalized channels
  stay in fp32 until the single final fp16 store (no intermediate rounding),
  matching the SM70 reference bridge's FMA ordering.

* ``tsuki_sm70_gdn_decode_verify`` -- recurrent GDN (gated delta rule) decode
  and MTP verify for draft windows of up to ``q <= 8`` tokens per request.
  The [V, K] SSM state lives in fp32 registers for the whole window: every
  decay, delta-prediction and outer-product update accumulates in fp32 with a
  fixed butterfly-shuffle reduction order and no atomics, so re-running the
  same inputs is bit-identical (zero state drift) and a rejected draft can be
  rolled back by re-running from the same checkpoint with no ambiguity. An
  optional ``final_state`` buffer redirects the state write, so a rejected
  draft never touches the committed state at all.

Semantics contract (matches sglang's fla ``fused_recurrent_gated_delta_rule``
and the vLLM SM70 GDN references):

* ``g`` is the *log-space* decay per (token, v-head); the kernel applies
  ``exp(g)`` internally.
* ``beta`` is either per (token, v-head) scalar or headwise per v element.
* The output of token ``t`` is computed from the state *after* token ``t``'s
  update (``o_t = (S_t) @ q_t``), and ``scale`` is applied to ``q``.
* ``state`` is ``[slots, HV, V, K]`` fp32 with ``K`` contiguous; requests
  index slots through ``state_indices`` (must be unique per in-flight request).

The extension is compiled lazily through ``torch.utils.cpp_extension.load_inline``
and cached. When nvcc is missing, the compiler rejects ``-arch=sm_70``, the
visible devices are not SM70, or the build fails for any other reason, the
loader returns None, every ``tsuki_sm70_gdn_*_supported()`` check reports
False, and the public functions fall back to pure-PyTorch reference
implementations so callers keep working on any device.

All kernels are CUDA Graph capture/replay safe by construction: no host
``.item()``/``.cpu()`` reads, no device synchronization, and every
shape-dependent decision is made from host-side metadata only.
"""

from __future__ import annotations

import functools
import os
import shutil
import tempfile
from contextlib import contextmanager

import torch

_EXT_NAME = "tsukinokan_sm70_gdn_v3"

# The host entry points are declared once and reused verbatim as the pybind
# forward declarations *and* as the CUDA definitions, so the two sides can
# never drift apart (load_inline binds cpp_sources against cuda_sources
# byte-for-byte).
_SIG_RMSNORM = """torch::Tensor tsuki_gdn_rmsnorm_gated_onepass_cuda(
    torch::Tensor x,
    torch::Tensor z,
    torch::Tensor weight,
    double eps)"""

_SIG_QK_NORM_ROPE = """void tsuki_fused_qk_norm_rope_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor position_ids,
    torch::Tensor cos_sin_cache,
    double eps)"""

_SIG_DECODE_VERIFY = """torch::Tensor tsuki_gdn_decode_verify_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor state,
    torch::Tensor state_indices,
    torch::Tensor query_start,
    double scale,
    c10::optional<torch::Tensor> output,
    c10::optional<torch::Tensor> final_state,
    bool use_qk_l2norm)"""

_SIG_DECODE_VERIFY_RAW_GATE = """torch::Tensor tsuki_gdn_decode_verify_raw_gate_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor state,
    torch::Tensor state_indices,
    torch::Tensor query_start,
    double scale,
    c10::optional<torch::Tensor> output,
    c10::optional<torch::Tensor> final_state,
    bool use_qk_l2norm)"""

_CUDA_CPP_SOURCES = (
    _SIG_RMSNORM
    + ";\n\n"
    + _SIG_QK_NORM_ROPE
    + ";\n\n"
    + _SIG_DECODE_VERIFY
    + ";\n\n"
    + _SIG_DECODE_VERIFY_RAW_GATE
    + ";"
)

_CUDA_KERNEL_SOURCE = r"""
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace {

// ---------------------------------------------------------------------------
// Tsukinokan/moon-family device helpers
// ---------------------------------------------------------------------------

// Butterfly warp reduction: every lane receives the sum. Deterministic on
// SM70 (fixed shuffle order, no atomics), which is what makes a replay of the
// same inputs bit-identical.
__device__ __forceinline__ float tsuki_warp_reduce_sum(float value) {
  value += __shfl_xor_sync(0xFFFFFFFF, value, 16);
  value += __shfl_xor_sync(0xFFFFFFFF, value, 8);
  value += __shfl_xor_sync(0xFFFFFFFF, value, 4);
  value += __shfl_xor_sync(0xFFFFFFFF, value, 2);
  value += __shfl_xor_sync(0xFFFFFFFF, value, 1);
  return value;
}

// One warp (32 threads) per [M, 128] row, optionally packing WARPS_PER_CTA
// independent rows per CTA for 100% SM occupancy at large M. Zero shared
// memory and zero __syncthreads(): each lane owns 4 contiguous fp16 elements
// (one 8-byte uint2 load/store).
template <int WARPS_PER_CTA>
__global__ void tsuki_luna_gated_rmsnorm_onepass_vec_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ z,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int M,
    float eps) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * WARPS_PER_CTA + warp;
  if (row >= M) {
    return;
  }
  const int col0 = lane * 4;
  const int64_t base = static_cast<int64_t>(row) * 128 + col0;

  const uint2 raw_x = *reinterpret_cast<const uint2*>(x + base);
  const uint2 raw_z = *reinterpret_cast<const uint2*>(z + base);
  const uint2 raw_w = *reinterpret_cast<const uint2*>(weight + col0);

  const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_x.x));
  const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_x.y));
  const float2 z0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_z.x));
  const float2 z1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_z.y));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_w.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_w.y));

  float moon_sumsq = (x0.x * x0.x + x0.y * x0.y) + (x1.x * x1.x + x1.y * x1.y);
  moon_sumsq = tsuki_warp_reduce_sum(moon_sumsq);
  const float moon_rstd = rsqrtf(moon_sumsq * (1.0f / 128.0f) + eps);

  // silu gate: z * sigmoid(z) == z / (1 + exp(-z)). __expf matches fp16 to 0-1 ULP.
  const float g0x = z0.x / (1.0f + __expf(-z0.x));
  const float g0y = z0.y / (1.0f + __expf(-z0.y));
  const float g1x = z1.x / (1.0f + __expf(-z1.x));
  const float g1y = z1.y / (1.0f + __expf(-z1.y));

  uint2 raw_out;
  *reinterpret_cast<__half2*>(&raw_out.x) = __floats2half2_rn(
      x0.x * moon_rstd * w0.x * g0x,
      x0.y * moon_rstd * w0.y * g0y);
  *reinterpret_cast<__half2*>(&raw_out.y) = __floats2half2_rn(
      x1.x * moon_rstd * w1.x * g1x,
      x1.y * moon_rstd * w1.y * g1y);
  *reinterpret_cast<uint2*>(out + base) = raw_out;
}

// Scalar/half2 fallback for unaligned base pointers.
__global__ void tsuki_luna_gated_rmsnorm_onepass_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ z,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int M,
    int D,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int col0 = tid * 2;
  const int64_t base = static_cast<int64_t>(row) * D + col0;

  const float2 moon_x =
      __half22float2(*reinterpret_cast<const __half2*>(x + base));
  const float2 moon_z =
      __half22float2(*reinterpret_cast<const __half2*>(z + base));
  const float2 moon_w =
      __half22float2(*reinterpret_cast<const __half2*>(weight + col0));

  float moon_sumsq = moon_x.x * moon_x.x + moon_x.y * moon_x.y;
  moon_sumsq = tsuki_warp_reduce_sum(moon_sumsq);

  __shared__ float moon_warp_sums[2];
  if ((tid & 31) == 0) {
    moon_warp_sums[tid >> 5] = moon_sumsq;
  }
  __syncthreads();
  const float moon_total = moon_warp_sums[0] + moon_warp_sums[1];
  const float moon_rstd = rsqrtf(moon_total / static_cast<float>(D) + eps);

  // silu gate: z * sigmoid(z) == z / (1 + exp(-z)).
  const float moon_gate_x = moon_z.x / (1.0f + expf(-moon_z.x));
  const float moon_gate_y = moon_z.y / (1.0f + expf(-moon_z.y));
  *reinterpret_cast<__half2*>(out + base) = __floats2half2_rn(
      moon_x.x * moon_rstd * moon_w.x * moon_gate_x,
      moon_x.y * moon_rstd * moon_w.y * moon_gate_y);
}

// One warp (32 threads) per (token, head) for D == 128. Each lane holds two
// __half2 pairs: (2*lane, 2*lane+1) and (64+2*lane, 64+2*lane+1), so both
// rotate-half partners stay in registers. Zero shared memory and zero
// __syncthreads(), with vectorized __half2 q/k/weight and float2 cos/sin.
template <int WARPS_PER_CTA>
__global__ void tsuki_moon_qk_norm_rope_warp_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ q_weight,
    const __half* __restrict__ k_weight,
    const int* __restrict__ position_ids_i32,
    const long long* __restrict__ position_ids_i64,
    const float* __restrict__ cos_sin_cache,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    int Hq,
    int Hk,
    float eps,
    int cache_rows) {
  const int token = blockIdx.x;
  const int head = blockIdx.y * WARPS_PER_CTA + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int col0 = lane * 2;
  const int col1 = 64 + col0;

  const __half* src;
  __half* dst;
  const __half* weight;
  if (head < Hq) {
    const int64_t off = (static_cast<int64_t>(token) * Hq + head) * 128;
    src = q + off;
    dst = q_out + off;
    weight = q_weight;
  } else {
    const int64_t off = (static_cast<int64_t>(token) * Hk + (head - Hq)) * 128;
    src = k + off;
    dst = k_out + off;
    weight = k_weight;
  }

  // Read both halves before any store: dst aliases src (in-place mode).
  const __half2 h0 = *reinterpret_cast<const __half2*>(src + col0);
  const __half2 h1 = *reinterpret_cast<const __half2*>(src + col1);
  const __half2 wh0 = *reinterpret_cast<const __half2*>(weight + col0);
  const __half2 wh1 = *reinterpret_cast<const __half2*>(weight + col1);

  int moon_pos = position_ids_i32 != nullptr
                     ? static_cast<int>(position_ids_i32[token])
                     : static_cast<int>(position_ids_i64[token]);
  if (moon_pos < 0) {
    moon_pos += cache_rows;
  }
  const int64_t moon_cache_row = static_cast<int64_t>(moon_pos) * 128;
  const float2 cos2 = *reinterpret_cast<const float2*>(cos_sin_cache + moon_cache_row + col0);
  const float2 sin2 = *reinterpret_cast<const float2*>(cos_sin_cache + moon_cache_row + col1);

  const float2 x0 = __half22float2(h0);
  const float2 x1 = __half22float2(h1);
  const float2 w0 = __half22float2(wh0);
  const float2 w1 = __half22float2(wh1);

  float moon_sumsq = (x0.x * x0.x + x0.y * x0.y) + (x1.x * x1.x + x1.y * x1.y);
  moon_sumsq = tsuki_warp_reduce_sum(moon_sumsq);
  const float moon_inv = rsqrtf(moon_sumsq * (1.0f / 128.0f) + eps);

  const float n0x = x0.x * moon_inv * w0.x;
  const float n0y = x0.y * moon_inv * w0.y;
  const float n1x = x1.x * moon_inv * w1.x;
  const float n1y = x1.y * moon_inv * w1.y;

  // Match reference bridge's first-product FMA ordering exactly.
  const float r0x = fmaf(n0x, cos2.x, -(n1x * sin2.x));
  const float r0y = fmaf(n0y, cos2.y, -(n1y * sin2.y));
  const float r1x = fmaf(n1x, cos2.x, n0x * sin2.x);
  const float r1y = fmaf(n1y, cos2.y, n0y * sin2.y);

  *reinterpret_cast<__half2*>(dst + col0) = __floats2half2_rn(r0x, r0y);
  *reinterpret_cast<__half2*>(dst + col1) = __floats2half2_rn(r1x, r1y);
}

// Scalar fallback for unaligned base pointers.
__global__ void tsuki_moon_qk_norm_rope_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ q_weight,
    const __half* __restrict__ k_weight,
    const int* __restrict__ position_ids_i32,
    const long long* __restrict__ position_ids_i64,
    const float* __restrict__ cos_sin_cache,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    int T,
    int Hq,
    int Hk,
    int D,
    float eps,
    int cache_rows) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int half_dim = D / 2;

  const __half* src;
  __half* dst;
  const __half* weight;
  if (head < Hq) {
    const int64_t off = (static_cast<int64_t>(token) * Hq + head) * D;
    src = q + off;
    dst = q_out + off;
    weight = q_weight;
  } else {
    const int64_t off = (static_cast<int64_t>(token) * Hk + (head - Hq)) * D;
    src = k + off;
    dst = k_out + off;
    weight = k_weight;
  }

  // Read every channel before any store: dst may alias src (in-place mode).
  const float moon_x = __half2float(src[tid]);
  float moon_partial = moon_x * moon_x;
  moon_partial = tsuki_warp_reduce_sum(moon_partial);
  __shared__ float moon_warp_sums[4];
  if ((tid & 31) == 0) {
    moon_warp_sums[tid >> 5] = moon_partial;
  }
  __syncthreads();
  const float moon_total =
      moon_warp_sums[0] + moon_warp_sums[1] + moon_warp_sums[2] + moon_warp_sums[3];
  const float moon_inv = rsqrtf(moon_total / static_cast<float>(D) + eps);

  __shared__ float moon_norm[128];
  moon_norm[tid] = moon_x * moon_inv * __half2float(weight[tid]);
  __syncthreads();

  int moon_pos = position_ids_i32 != nullptr
                     ? static_cast<int>(position_ids_i32[token])
                     : static_cast<int>(position_ids_i64[token]);
  if (moon_pos < 0) {
    moon_pos += cache_rows;
  }
  const int moon_freq = tid % half_dim;  // half_dim == 64, a power of two
  const int64_t moon_cache_row = static_cast<int64_t>(moon_pos) * D;
  const float moon_cos = cos_sin_cache[moon_cache_row + moon_freq];
  const float moon_sin = cos_sin_cache[moon_cache_row + half_dim + moon_freq];
  const int moon_partner = tid < half_dim ? tid + half_dim : tid - half_dim;
  const float moon_second = moon_norm[moon_partner] * moon_sin;
  const float moon_rot = fmaf(moon_norm[tid], moon_cos,
                              tid < half_dim ? -moon_second : moon_second);
  dst[tid] = __float2half(moon_rot);
}

// Vectorized SM70 recurrent GDN decode/verify (K == 128, V == 128).
// - float4 (16B) LDG.E.128 / STG.E.128 for SSM state rows.
// - uint2 (8B) LDG.E.64 for q and k (4 contiguous fp16 per lane).
// - Prefetched v and beta across ROWS; scalar beta hoisted via template.
// dtype_code: 0 = fp32, 1 = fp16, 2 = bf16 (raw uint16 bits).
__device__ __forceinline__ float tsuki_load_gate_val(
    const void* ptr, int64_t idx, int dtype_code) {
  if (dtype_code == 0) {
    return static_cast<const float*>(ptr)[idx];
  }
  if (dtype_code == 1) {
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  }
  return __uint_as_float(
      static_cast<unsigned int>(static_cast<const unsigned short*>(ptr)[idx]) << 16);
}

// - Algebraic output reformulation:
//     o_r = (S_decayed[r] . q) + vp_r * (k . q)
//   eliminates the second per-row warp butterfly reduction and keeps the
//   recurrent state update (S_new = fmaf(vp, k, S_decayed)) bit-identical.
template <int BV, bool BETA_HEADWISE, bool USE_QK_L2NORM, bool RAW_GATE = false>
__global__ void tsuki_luna_gdn_recurrent_verify_vec_kernel(
    const __half* __restrict__ q,       // [T, H, 128]
    const __half* __restrict__ k,       // [T, H, 128]
    const __half* __restrict__ v,       // [T, HV, 128]
    const float* __restrict__ g,        // [T, HV] log-space decay (when !RAW_GATE)
    const float* __restrict__ beta,     // [T, HV] or [T, HV, 128] (when !RAW_GATE)
    __half* __restrict__ out,           // [T, HV, 128]
    const float* __restrict__ state_in,  // [slots, HV, 128, 128] or null
    float* __restrict__ state_out,       // [slots, HV, 128, 128]
    const int* __restrict__ state_indices,  // [R]
    const int* __restrict__ query_start,    // [R + 1]
    int H,
    int HV,
    float scale,
    const void* __restrict__ a_raw = nullptr,
    const void* __restrict__ b_raw = nullptr,
    const void* __restrict__ A_log_raw = nullptr,
    const void* __restrict__ dt_bias_raw = nullptr,
    int64_t a_stride0 = 0,
    int64_t b_stride0 = 0,
    int a_code = 0,
    int b_code = 0,
    int alog_code = 0,
    int dt_code = 0) {
  constexpr int K = 128;
  constexpr int V = 128;
  constexpr int COLS = 4;       // 128 / 32
  constexpr int ROWS = BV / 4;  // 4 warps per CTA
  static_assert(BV % 4 == 0, "BV must be a multiple of 4 (4 warps)");

  const int vt = blockIdx.x;
  const int hv = blockIdx.y;
  const int req = blockIdx.z;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row0 = vt * BV + warp * ROWS;

  const int tok_begin = query_start[req];
  const int tok_end = query_start[req + 1];
  const int slot = state_indices[req];

  float moon_s[ROWS][COLS];
  if (state_in != nullptr) {
    const float* moon_base =
        state_in + (static_cast<int64_t>(slot) * HV + hv) * (V * K);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float4 sv = *reinterpret_cast<const float4*>(
          moon_base + static_cast<int64_t>(row0 + r) * K + lane * COLS);
      moon_s[r][0] = sv.x;
      moon_s[r][1] = sv.y;
      moon_s[r][2] = sv.z;
      moon_s[r][3] = sv.w;
    }
  } else {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int c = 0; c < COLS; ++c) moon_s[r][c] = 0.0f;
  }

  const int kh = hv / (HV / H);
  float moon_neg_exp_alog = 0.0f;
  float moon_dt_bias = 0.0f;
  if constexpr (RAW_GATE) {
    moon_neg_exp_alog = -expf(tsuki_load_gate_val(A_log_raw, hv, alog_code));
    moon_dt_bias = tsuki_load_gate_val(dt_bias_raw, hv, dt_code);
  }

  for (int t = tok_begin; t < tok_end; ++t) {
    const int64_t hv_idx = static_cast<int64_t>(t) * HV + hv;
    const int64_t v_base = hv_idx * V + row0;

    // Prefetch decay, v[row0..row0+ROWS-1], and beta behind q/k loads & shuffles.
    float moon_decay;
    float moon_v[ROWS];
    float moon_beta[ROWS];
    float moon_beta_scalar = 0.0f;
    if constexpr (RAW_GATE) {
      const float x_val =
          tsuki_load_gate_val(a_raw, static_cast<int64_t>(t) * a_stride0 + hv, a_code) +
          moon_dt_bias;
      const float sp = (x_val <= 20.0f) ? log1pf(expf(x_val)) : x_val;
      moon_decay = expf(moon_neg_exp_alog * sp);
      const float b_val =
          tsuki_load_gate_val(b_raw, static_cast<int64_t>(t) * b_stride0 + hv, b_code);
      moon_beta_scalar = 1.0f / (1.0f + expf(-b_val));
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        moon_v[r] = __half2float(v[v_base + r]);
      }
    } else if constexpr (BETA_HEADWISE) {
      moon_decay = expf(g[hv_idx]);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        moon_v[r] = __half2float(v[v_base + r]);
        moon_beta[r] = beta[v_base + r];
      }
    } else {
      moon_decay = expf(g[hv_idx]);
      moon_beta_scalar = beta[hv_idx];
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        moon_v[r] = __half2float(v[v_base + r]);
      }
    }

    const int64_t qk_base = (static_cast<int64_t>(t) * H + kh) * K + lane * COLS;
    const uint2 raw_k = *reinterpret_cast<const uint2*>(k + qk_base);
    const uint2 raw_q = *reinterpret_cast<const uint2*>(q + qk_base);
    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_k.x));
    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_k.y));
    const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&raw_q.x));
    const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&raw_q.y));

    float moon_kf[COLS] = {k0.x, k0.y, k1.x, k1.y};
    float moon_qf[COLS] = {q0.x, q0.y, q1.x, q1.y};

    float moon_kq;
    if constexpr (USE_QK_L2NORM) {
      float moon_ksumsq = 0.0f;
      float moon_qsumsq = 0.0f;
      float moon_kq_raw = 0.0f;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_ksumsq = fmaf(moon_kf[c], moon_kf[c], moon_ksumsq);
        moon_qsumsq = fmaf(moon_qf[c], moon_qf[c], moon_qsumsq);
        moon_kq_raw = fmaf(moon_kf[c], moon_qf[c], moon_kq_raw);
      }
      moon_ksumsq = tsuki_warp_reduce_sum(moon_ksumsq);
      moon_qsumsq = tsuki_warp_reduce_sum(moon_qsumsq);
      moon_kq_raw = tsuki_warp_reduce_sum(moon_kq_raw);
      const float moon_kinv = rsqrtf(moon_ksumsq + 1e-6f);
      const float moon_qinv_scaled = rsqrtf(moon_qsumsq + 1e-6f) * scale;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_kf[c] *= moon_kinv;
        moon_qf[c] *= moon_qinv_scaled;
      }
      moon_kq = moon_kq_raw * (moon_kinv * moon_qinv_scaled);
    } else {
      float moon_kq_part = 0.0f;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_qf[c] *= scale;
        moon_kq_part = fmaf(moon_kf[c], moon_qf[c], moon_kq_part);
      }
      moon_kq = tsuki_warp_reduce_sum(moon_kq_part);
    }

    // Decay state and compute partial k-dot and q-dot for all ROWS in one pass.
    float moon_kpart[ROWS];
    float moon_qpart[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float kp = 0.0f;
      float qp = 0.0f;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const float sv = moon_s[r][c] * moon_decay;
        moon_s[r][c] = sv;
        kp = fmaf(sv, moon_kf[c], kp);
        qp = fmaf(sv, moon_qf[c], qp);
      }
      moon_kpart[r] = kp;
      moon_qpart[r] = qp;
    }

    // Independent warp reductions let SM70 overlap shuffle latency across ROWS.
    float moon_pred[ROWS];
    float moon_qdot[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      moon_pred[r] = tsuki_warp_reduce_sum(moon_kpart[r]);
      moon_qdot[r] = tsuki_warp_reduce_sum(moon_qpart[r]);
    }

    // Update state and emit outputs (no second per-row warp reduction).
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float b = BETA_HEADWISE ? moon_beta[r] : moon_beta_scalar;
      const float moon_vp = (moon_v[r] - moon_pred[r]) * b;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_s[r][c] = fmaf(moon_vp, moon_kf[c], moon_s[r][c]);
      }
      if (lane == 0) {
        out[v_base + r] = __float2half(fmaf(moon_vp, moon_kq, moon_qdot[r]));
      }
    }
  }

  if (state_out != nullptr) {
    float* moon_base =
        state_out + (static_cast<int64_t>(slot) * HV + hv) * (V * K);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float4 sv;
      sv.x = moon_s[r][0];
      sv.y = moon_s[r][1];
      sv.z = moon_s[r][2];
      sv.w = moon_s[r][3];
      *reinterpret_cast<float4*>(
          moon_base + static_cast<int64_t>(row0 + r) * K + lane * COLS) = sv;
    }
  }
}

// Scalar fallback for unaligned base pointers.
template <int K_DIM, int V_DIM, int BV, bool RAW_GATE = false>
__global__ void tsuki_luna_gdn_recurrent_verify_kernel(
    const __half* __restrict__ q,       // [T, H, K]
    const __half* __restrict__ k,       // [T, H, K]
    const __half* __restrict__ v,       // [T, HV, V]
    const float* __restrict__ g,        // [T, HV] log-space decay
    const float* __restrict__ beta,     // [T, HV] or [T, HV, V]
    __half* __restrict__ out,           // [T, HV, V]
    const float* __restrict__ state_in,  // [slots, HV, V, K] or null
    float* __restrict__ state_out,       // [slots, HV, V, K]
    const int* __restrict__ state_indices,  // [R]
    const int* __restrict__ query_start,    // [R + 1]
    int H,
    int HV,
    int beta_headwise,
    float scale,
    bool use_qk_l2norm,
    const void* __restrict__ a_raw = nullptr,
    const void* __restrict__ b_raw = nullptr,
    const void* __restrict__ A_log_raw = nullptr,
    const void* __restrict__ dt_bias_raw = nullptr,
    int64_t a_stride0 = 0,
    int64_t b_stride0 = 0,
    int a_code = 0,
    int b_code = 0,
    int alog_code = 0,
    int dt_code = 0) {
  constexpr int K = K_DIM;
  constexpr int V = V_DIM;
  constexpr int COLS = K / 32;  // k columns owned by each lane
  constexpr int ROWS = BV / 4;  // v rows owned by each warp (4 warps)
  static_assert(K % 32 == 0, "K must be a multiple of 32");
  static_assert(BV % 4 == 0, "BV must be a multiple of 4 (4 warps)");

  const int vt = blockIdx.x;
  const int hv = blockIdx.y;
  const int req = blockIdx.z;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row0 = vt * BV + warp * ROWS;

  const int tok_begin = query_start[req];
  const int tok_end = query_start[req + 1];
  const int slot = state_indices[req];

  float moon_s[ROWS][COLS];
  if (state_in != nullptr) {
    const float* moon_base = state_in + (static_cast<int64_t>(slot) * HV + hv) * V * K;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float* moon_row = moon_base + (static_cast<int64_t>(row0 + r)) * K;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_s[r][c] = moon_row[lane * COLS + c];
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int c = 0; c < COLS; ++c) moon_s[r][c] = 0.0f;
  }

  const int kh = hv / (HV / H);  // grouped q/k head mapping
  float moon_neg_exp_alog = 0.0f;
  float moon_dt_bias = 0.0f;
  if constexpr (RAW_GATE) {
    moon_neg_exp_alog = -expf(tsuki_load_gate_val(A_log_raw, hv, alog_code));
    moon_dt_bias = tsuki_load_gate_val(dt_bias_raw, hv, dt_code);
  }

  for (int t = tok_begin; t < tok_end; ++t) {
    float moon_decay;
    float moon_beta_scalar = 0.0f;
    if constexpr (RAW_GATE) {
      const float x_val =
          tsuki_load_gate_val(a_raw, static_cast<int64_t>(t) * a_stride0 + hv, a_code) +
          moon_dt_bias;
      const float sp = (x_val <= 20.0f) ? log1pf(expf(x_val)) : x_val;
      moon_decay = expf(moon_neg_exp_alog * sp);
      const float b_val =
          tsuki_load_gate_val(b_raw, static_cast<int64_t>(t) * b_stride0 + hv, b_code);
      moon_beta_scalar = 1.0f / (1.0f + expf(-b_val));
    } else {
      moon_decay = expf(g[t * HV + hv]);
    }
    float moon_kf[COLS];
    float moon_qf[COLS];
    const int64_t qk_base = (static_cast<int64_t>(t) * H + kh) * K + lane * COLS;
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      moon_kf[c] = __half2float(k[qk_base + c]);
      moon_qf[c] = __half2float(q[qk_base + c]);
    }
    // Match Triton fused_recurrent: fp32 L2 norm of q and k BEFORE the
    // scale (q only; k is never scaled), eps 1e-6 inside the sqrt. Each
    // lane owns COLS contiguous columns, so a warp butterfly sum covers
    // all 128 channels. No fp16 round-trip; graph-capture safe.
    if (use_qk_l2norm) {
      float moon_ksumsq = 0.0f;
      float moon_qsumsq = 0.0f;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_ksumsq += moon_kf[c] * moon_kf[c];
        moon_qsumsq += moon_qf[c] * moon_qf[c];
      }
      moon_ksumsq = tsuki_warp_reduce_sum(moon_ksumsq);
      moon_qsumsq = tsuki_warp_reduce_sum(moon_qsumsq);
      const float moon_kinv = 1.0f / sqrtf(moon_ksumsq + 1e-6f);
      const float moon_qinv = 1.0f / sqrtf(moon_qsumsq + 1e-6f);
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_kf[c] *= moon_kinv;
        moon_qf[c] *= moon_qinv;
      }
    }
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      moon_qf[c] *= scale;
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int c = 0; c < COLS; ++c) moon_s[r][c] *= moon_decay;

    for (int r = 0; r < ROWS; ++r) {
      const int row = row0 + r;
      float moon_partial = 0.0f;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_partial += moon_s[r][c] * moon_kf[c];
      }
      const float moon_pred = tsuki_warp_reduce_sum(moon_partial);
      const int64_t v_idx = (static_cast<int64_t>(t) * HV + hv) * V + row;
      const float moon_v = __half2float(v[v_idx]);
      const float moon_beta = RAW_GATE
          ? moon_beta_scalar
          : (beta_headwise != 0 ? beta[v_idx] : beta[t * HV + hv]);
      const float moon_vp = (moon_v - moon_pred) * moon_beta;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_s[r][c] = fmaf(moon_vp, moon_kf[c], moon_s[r][c]);
      }
      float moon_opart = 0.0f;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_opart += moon_s[r][c] * moon_qf[c];
      }
      const float moon_o = tsuki_warp_reduce_sum(moon_opart);
      if (lane == 0) {
        out[v_idx] = __float2half(moon_o);
      }
    }
  }

  // Final state write-back. Each (slot, hv, v-tile) is owned by exactly one
  // CTA, so in-place updates and separate final_state buffers are both safe.
  if (state_out != nullptr) {
    float* moon_base = state_out + (static_cast<int64_t>(slot) * HV + hv) * V * K;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float* moon_row = moon_base + (static_cast<int64_t>(row0 + r)) * K;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        moon_row[lane * COLS + c] = moon_s[r][c];
      }
    }
  }
}

}  // namespace

""" + _SIG_RMSNORM + r""" {
  TORCH_CHECK(x.is_cuda() && z.is_cuda() && weight.is_cuda(),
              "tsuki_gdn_rmsnorm_gated_onepass: all tensors must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf && z.scalar_type() == at::kHalf &&
                  weight.scalar_type() == at::kHalf,
              "tsuki_gdn_rmsnorm_gated_onepass: fp16 tensors required");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 128,
              "tsuki_gdn_rmsnorm_gated_onepass: x must be [M, 128]");
  TORCH_CHECK(z.sizes().equals(x.sizes()),
              "tsuki_gdn_rmsnorm_gated_onepass: z must match x's shape");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == 128,
              "tsuki_gdn_rmsnorm_gated_onepass: weight must be [128]");
  TORCH_CHECK(
      x.is_contiguous() && z.is_contiguous() && weight.is_contiguous(),
      "tsuki_gdn_rmsnorm_gated_onepass: contiguous tensors required");

  auto out = torch::empty_like(x);
  const int64_t M = x.size(0);
  if (M == 0) {
    return out;
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* zp = reinterpret_cast<const __half*>(z.data_ptr<at::Half>());
  const __half* wp = reinterpret_cast<const __half*>(weight.data_ptr<at::Half>());
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const uintptr_t align_mask =
      reinterpret_cast<uintptr_t>(xp) |
      reinterpret_cast<uintptr_t>(zp) |
      reinterpret_cast<uintptr_t>(wp) |
      reinterpret_cast<uintptr_t>(op);
  if ((align_mask & 7u) == 0u) {
    if (M >= 128) {
      const unsigned blocks = static_cast<unsigned>((M + 3) / 4);
      tsuki_luna_gated_rmsnorm_onepass_vec_kernel<4><<<blocks, 128, 0, stream>>>(
          xp, zp, wp, op, static_cast<int>(M), static_cast<float>(eps));
    } else {
      tsuki_luna_gated_rmsnorm_onepass_vec_kernel<1><<<static_cast<unsigned>(M), 32, 0, stream>>>(
          xp, zp, wp, op, static_cast<int>(M), static_cast<float>(eps));
    }
  } else {
    tsuki_luna_gated_rmsnorm_onepass_kernel<<<static_cast<unsigned>(M), 64, 0, stream>>>(
        xp, zp, wp, op, static_cast<int>(M), 128, static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

""" + _SIG_QK_NORM_ROPE + r""" {
  TORCH_CHECK(q.is_cuda() && k.is_cuda(),
              "tsuki_fused_qk_norm_rope: q and k must be CUDA");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf,
              "tsuki_fused_qk_norm_rope: q and k must be fp16");
  TORCH_CHECK(
      q_weight.scalar_type() == at::kHalf && k_weight.scalar_type() == at::kHalf,
      "tsuki_fused_qk_norm_rope: q_weight and k_weight must be fp16");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && q.size(0) == k.size(0) &&
                  q.size(2) == 128 && k.size(2) == 128,
              "tsuki_fused_qk_norm_rope: q and k must be [T, H, 128] with matching T");
  TORCH_CHECK(
      q_weight.dim() == 1 && q_weight.size(0) == 128 && k_weight.dim() == 1 &&
          k_weight.size(0) == 128,
      "tsuki_fused_qk_norm_rope: weights must be [128]");
  TORCH_CHECK(
      q.is_contiguous() && k.is_contiguous() && q_weight.is_contiguous() &&
          k_weight.is_contiguous(),
      "tsuki_fused_qk_norm_rope: contiguous tensors required");
  TORCH_CHECK(position_ids.is_cuda() && position_ids.dim() == 1 &&
                  position_ids.numel() == q.size(0),
              "tsuki_fused_qk_norm_rope: position_ids must be 1D with one entry per token");
  TORCH_CHECK(position_ids.scalar_type() == at::kInt ||
                  position_ids.scalar_type() == at::kLong,
              "tsuki_fused_qk_norm_rope: position_ids must be int32 or int64");
  TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.dim() == 2 &&
                  cos_sin_cache.size(1) == 128 &&
                  cos_sin_cache.scalar_type() == at::kFloat &&
                  cos_sin_cache.is_contiguous(),
              "tsuki_fused_qk_norm_rope: cos_sin_cache must be [max_pos, 128] fp32 "
              "(cos at [pos, 0:64], sin at [pos, 64:128])");

  const int64_t T = q.size(0);
  if (T == 0) {
    return;
  }
  const int* pos32 = position_ids.scalar_type() == at::kInt
                         ? position_ids.data_ptr<int>()
                         : nullptr;
  const long long* pos64 = position_ids.scalar_type() == at::kLong
                               ? reinterpret_cast<const long long*>(
                                     position_ids.data_ptr<int64_t>())
                               : nullptr;

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
  const __half* qp = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  const __half* kp = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
  const __half* qwp = reinterpret_cast<const __half*>(q_weight.data_ptr<at::Half>());
  const __half* kwp = reinterpret_cast<const __half*>(k_weight.data_ptr<at::Half>());
  const float* csp = cos_sin_cache.data_ptr<float>();
  const int Hq = static_cast<int>(q.size(1));
  const int Hk = static_cast<int>(k.size(1));
  const int total_heads = Hq + Hk;
  const bool half2_aligned =
      ((reinterpret_cast<uintptr_t>(qp) | reinterpret_cast<uintptr_t>(kp) |
        reinterpret_cast<uintptr_t>(qwp) | reinterpret_cast<uintptr_t>(kwp)) &
       3u) == 0u;
  const bool float2_aligned = (reinterpret_cast<uintptr_t>(csp) & 7u) == 0u;
  if (half2_aligned && float2_aligned) {
    if (total_heads % 4 == 0 && static_cast<int64_t>(T) * total_heads >= 160) {
      const dim3 grid(static_cast<unsigned>(T),
                      static_cast<unsigned>(total_heads / 4));
      tsuki_moon_qk_norm_rope_warp_kernel<4><<<grid, 128, 0, stream>>>(
          qp, kp, qwp, kwp, pos32, pos64, csp,
          const_cast<__half*>(qp), const_cast<__half*>(kp),
          Hq, Hk, static_cast<float>(eps),
          static_cast<int>(cos_sin_cache.size(0)));
    } else {
      const dim3 grid(static_cast<unsigned>(T),
                      static_cast<unsigned>(total_heads));
      tsuki_moon_qk_norm_rope_warp_kernel<1><<<grid, 32, 0, stream>>>(
          qp, kp, qwp, kwp, pos32, pos64, csp,
          const_cast<__half*>(qp), const_cast<__half*>(kp),
          Hq, Hk, static_cast<float>(eps),
          static_cast<int>(cos_sin_cache.size(0)));
    }
  } else {
    const dim3 grid(static_cast<unsigned>(T),
                    static_cast<unsigned>(total_heads));
    tsuki_moon_qk_norm_rope_kernel<<<grid, 128, 0, stream>>>(
        qp, kp, qwp, kwp, pos32, pos64, csp,
        const_cast<__half*>(qp), const_cast<__half*>(kp),
        static_cast<int>(T), Hq, Hk,
        128, static_cast<float>(eps),
        static_cast<int>(cos_sin_cache.size(0)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

""" + _SIG_DECODE_VERIFY + r""" {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(),
              "tsuki_gdn_decode_verify: q, k and v must be CUDA");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                  v.scalar_type() == at::kHalf,
              "tsuki_gdn_decode_verify: q, k and v must be fp16");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3,
              "tsuki_gdn_decode_verify: q, k and v must be 3D");
  const int64_t T = q.size(0);
  const int64_t H = q.size(1);
  const int64_t HV = v.size(1);
  TORCH_CHECK(q.size(2) == 128 && k.size(2) == 128 && v.size(2) == 128,
              "tsuki_gdn_decode_verify: head dims must all be 128");
  TORCH_CHECK(k.size(1) == H, "tsuki_gdn_decode_verify: q and k head counts must match");
  TORCH_CHECK(HV % H == 0, "tsuki_gdn_decode_verify: HV must be divisible by H");
  TORCH_CHECK(g.scalar_type() == at::kFloat && g.dim() == 2 && g.size(0) == T &&
                  g.size(1) == HV && g.is_contiguous(),
              "tsuki_gdn_decode_verify: g must be [T, HV] fp32 contiguous");
  const bool beta_headwise = beta.dim() == 3;
  TORCH_CHECK(beta.scalar_type() == at::kFloat && beta.is_contiguous(),
              "tsuki_gdn_decode_verify: beta must be fp32 contiguous");
  if (beta_headwise) {
    TORCH_CHECK(beta.size(0) == T && beta.size(1) == HV && beta.size(2) == v.size(2),
                "tsuki_gdn_decode_verify: headwise beta must be [T, HV, V]");
  } else {
    TORCH_CHECK(beta.dim() == 2 && beta.size(0) == T && beta.size(1) == HV,
                "tsuki_gdn_decode_verify: beta must be [T, HV]");
  }
  TORCH_CHECK(state.scalar_type() == at::kFloat && state.dim() == 4 &&
                  state.size(1) == HV && state.size(2) == 128 && state.size(3) == 128 &&
                  state.is_contiguous(),
              "tsuki_gdn_decode_verify: state must be [slots, HV, 128, 128] fp32 contiguous");
  TORCH_CHECK(state_indices.scalar_type() == at::kInt && state_indices.dim() == 1 &&
                  state_indices.is_contiguous(),
              "tsuki_gdn_decode_verify: state_indices must be 1D int32 contiguous");
  TORCH_CHECK(query_start.scalar_type() == at::kInt && query_start.dim() == 1 &&
                  query_start.is_contiguous(),
              "tsuki_gdn_decode_verify: query_start must be 1D int32 contiguous");

  const int64_t R = state_indices.size(0);
  TORCH_CHECK(query_start.size(0) == R + 1,
              "tsuki_gdn_decode_verify: query_start must have R + 1 entries");

  torch::Tensor out;
  if (output.has_value()) {
    out = *output;
    TORCH_CHECK(out.scalar_type() == at::kHalf && out.dim() == 3 &&
                    out.size(0) == T && out.size(1) == HV && out.size(2) == 128 &&
                    out.is_contiguous(),
                "tsuki_gdn_decode_verify: output must be [T, HV, 128] fp16 contiguous");
  } else {
    out = torch::empty({T, HV, 128}, q.options());
  }

  float* state_out_ptr;
  if (final_state.has_value()) {
    torch::Tensor& fs = *final_state;
    TORCH_CHECK(fs.scalar_type() == at::kFloat && fs.dim() == 4 && fs.size(1) == HV &&
                    fs.size(2) == 128 && fs.size(3) == 128 && fs.is_contiguous(),
                "tsuki_gdn_decode_verify: final_state must be [slots, HV, 128, 128] fp32 contiguous");
    state_out_ptr = fs.data_ptr<float>();
  } else {
    state_out_ptr = state.data_ptr<float>();
  }

  if (T == 0) {
    return out;
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
  const __half* qp = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  const __half* kp = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
  const __half* vp = reinterpret_cast<const __half*>(v.data_ptr<at::Half>());
  const float* gp = g.data_ptr<float>();
  const float* bp = beta.data_ptr<float>();
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const float* sin_p = state.data_ptr<float>();
  const int* si_p = state_indices.data_ptr<int>();
  const int* qs_p = query_start.data_ptr<int>();
  const int Hi = static_cast<int>(H);
  const int HVi = static_cast<int>(HV);
  const float sc = static_cast<float>(scale);

  const bool state_aligned =
      ((reinterpret_cast<uintptr_t>(sin_p) |
        reinterpret_cast<uintptr_t>(state_out_ptr)) & 15u) == 0u;
  const bool qk_aligned =
      ((reinterpret_cast<uintptr_t>(qp) | reinterpret_cast<uintptr_t>(kp)) & 7u) == 0u;

  if (state_aligned && qk_aligned) {
    const int64_t base_ctas = R * HV * (128 / 32);
    auto dispatch_bv = [&](auto bv_tag) {
      constexpr int kBv = decltype(bv_tag)::value;
      const dim3 grid(static_cast<unsigned>(128 / kBv),
                      static_cast<unsigned>(HV),
                      static_cast<unsigned>(R));
      if (beta_headwise) {
        if (use_qk_l2norm) {
          tsuki_luna_gdn_recurrent_verify_vec_kernel<kBv, true, true>
              <<<grid, 128, 0, stream>>>(
                  qp, kp, vp, gp, bp, op, sin_p, state_out_ptr, si_p, qs_p,
                  Hi, HVi, sc);
        } else {
          tsuki_luna_gdn_recurrent_verify_vec_kernel<kBv, true, false>
              <<<grid, 128, 0, stream>>>(
                  qp, kp, vp, gp, bp, op, sin_p, state_out_ptr, si_p, qs_p,
                  Hi, HVi, sc);
        }
      } else {
        if (use_qk_l2norm) {
          tsuki_luna_gdn_recurrent_verify_vec_kernel<kBv, false, true>
              <<<grid, 128, 0, stream>>>(
                  qp, kp, vp, gp, bp, op, sin_p, state_out_ptr, si_p, qs_p,
                  Hi, HVi, sc);
        } else {
          tsuki_luna_gdn_recurrent_verify_vec_kernel<kBv, false, false>
              <<<grid, 128, 0, stream>>>(
                  qp, kp, vp, gp, bp, op, sin_p, state_out_ptr, si_p, qs_p,
                  Hi, HVi, sc);
        }
      }
    };
    if (base_ctas < 80) {
      dispatch_bv(std::integral_constant<int, 8>{});
    } else if (base_ctas < 256) {
      dispatch_bv(std::integral_constant<int, 16>{});
    } else {
      dispatch_bv(std::integral_constant<int, 32>{});
    }
  } else {
    constexpr int kBv = 32;
    const dim3 grid(static_cast<unsigned>(128 / kBv), static_cast<unsigned>(HV),
                    static_cast<unsigned>(R));
    tsuki_luna_gdn_recurrent_verify_kernel<128, 128, kBv><<<grid, 128, 0, stream>>>(
        qp, kp, vp, gp, bp, op, sin_p, state_out_ptr, si_p, qs_p,
        Hi, HVi, beta_headwise ? 1 : 0, sc, use_qk_l2norm);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

static inline int tsuki_gate_dtype_code(at::ScalarType st) {
  if (st == at::kFloat) return 0;
  if (st == at::kHalf) return 1;
  if (st == at::kBFloat16) return 2;
  TORCH_CHECK(false, "tsuki_gdn_decode_verify_raw_gate: unsupported gate dtype ", st);
  return -1;
}

""" + _SIG_DECODE_VERIFY_RAW_GATE + r""" {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() &&
                  a.is_cuda() && b.is_cuda() && A_log.is_cuda() && dt_bias.is_cuda(),
              "tsuki_gdn_decode_verify_raw_gate: all tensors must be CUDA");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                  v.scalar_type() == at::kHalf,
              "tsuki_gdn_decode_verify_raw_gate: q, k and v must be fp16");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3,
              "tsuki_gdn_decode_verify_raw_gate: q, k and v must be 3D");
  const int64_t T = q.size(0);
  const int64_t H = q.size(1);
  const int64_t HV = v.size(1);
  TORCH_CHECK(q.size(2) == 128 && k.size(2) == 128 && v.size(2) == 128,
              "tsuki_gdn_decode_verify_raw_gate: head dims must all be 128");
  TORCH_CHECK(k.size(1) == H, "tsuki_gdn_decode_verify_raw_gate: q and k head counts must match");
  TORCH_CHECK(HV % H == 0, "tsuki_gdn_decode_verify_raw_gate: HV must be divisible by H");
  TORCH_CHECK(a.dim() == 2 && a.size(0) == T && a.size(1) == HV && a.stride(1) == 1,
              "tsuki_gdn_decode_verify_raw_gate: a must be [T, HV] with stride(-1)==1");
  TORCH_CHECK(b.dim() == 2 && b.size(0) == T && b.size(1) == HV && b.stride(1) == 1,
              "tsuki_gdn_decode_verify_raw_gate: b must be [T, HV] with stride(-1)==1");
  TORCH_CHECK(A_log.dim() == 1 && A_log.size(0) == HV && A_log.is_contiguous(),
              "tsuki_gdn_decode_verify_raw_gate: A_log must be [HV] contiguous");
  TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.size(0) == HV && dt_bias.is_contiguous(),
              "tsuki_gdn_decode_verify_raw_gate: dt_bias must be [HV] contiguous");
  TORCH_CHECK(state.scalar_type() == at::kFloat && state.dim() == 4 &&
                  state.size(1) == HV && state.size(2) == 128 && state.size(3) == 128 &&
                  state.is_contiguous(),
              "tsuki_gdn_decode_verify_raw_gate: state must be [slots, HV, 128, 128] fp32 contiguous");
  TORCH_CHECK(state_indices.scalar_type() == at::kInt && state_indices.dim() == 1 &&
                  state_indices.is_contiguous(),
              "tsuki_gdn_decode_verify_raw_gate: state_indices must be 1D int32 contiguous");
  TORCH_CHECK(query_start.scalar_type() == at::kInt && query_start.dim() == 1 &&
                  query_start.is_contiguous(),
              "tsuki_gdn_decode_verify_raw_gate: query_start must be 1D int32 contiguous");
  const int64_t R = state_indices.size(0);
  TORCH_CHECK(query_start.size(0) == R + 1,
              "tsuki_gdn_decode_verify_raw_gate: query_start must have R + 1 entries");

  const int a_code = tsuki_gate_dtype_code(a.scalar_type());
  const int b_code = tsuki_gate_dtype_code(b.scalar_type());
  const int alog_code = tsuki_gate_dtype_code(A_log.scalar_type());
  const int dt_code = tsuki_gate_dtype_code(dt_bias.scalar_type());

  torch::Tensor out;
  if (output.has_value()) {
    out = *output;
    TORCH_CHECK(out.scalar_type() == at::kHalf && out.dim() == 3 &&
                    out.size(0) == T && out.size(1) == HV && out.size(2) == 128 &&
                    out.is_contiguous(),
                "tsuki_gdn_decode_verify_raw_gate: output must be [T, HV, 128] fp16 contiguous");
  } else {
    out = torch::empty({T, HV, 128}, q.options());
  }

  float* state_out_ptr;
  if (final_state.has_value()) {
    torch::Tensor& fs = *final_state;
    TORCH_CHECK(fs.scalar_type() == at::kFloat && fs.dim() == 4 && fs.size(1) == HV &&
                    fs.size(2) == 128 && fs.size(3) == 128 && fs.is_contiguous(),
                "tsuki_gdn_decode_verify_raw_gate: final_state must be [slots, HV, 128, 128] fp32 contiguous");
    state_out_ptr = fs.data_ptr<float>();
  } else {
    state_out_ptr = state.data_ptr<float>();
  }

  if (T == 0) {
    return out;
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
  const __half* qp = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  const __half* kp = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
  const __half* vp = reinterpret_cast<const __half*>(v.data_ptr<at::Half>());
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const float* sin_p = state.data_ptr<float>();
  const int* si_p = state_indices.data_ptr<int>();
  const int* qs_p = query_start.data_ptr<int>();
  const void* ap = a.data_ptr();
  const void* bp = b.data_ptr();
  const void* alogp = A_log.data_ptr();
  const void* dtp = dt_bias.data_ptr();
  const int Hi = static_cast<int>(H);
  const int HVi = static_cast<int>(HV);
  const float sc = static_cast<float>(scale);

  const bool state_aligned =
      ((reinterpret_cast<uintptr_t>(sin_p) |
        reinterpret_cast<uintptr_t>(state_out_ptr)) & 15u) == 0u;
  const bool qk_aligned =
      ((reinterpret_cast<uintptr_t>(qp) | reinterpret_cast<uintptr_t>(kp)) & 7u) == 0u;

  if (state_aligned && qk_aligned) {
    const int64_t base_ctas = R * HV * (128 / 32);
    auto dispatch_bv = [&](auto bv_tag) {
      constexpr int kBv = decltype(bv_tag)::value;
      const dim3 grid(static_cast<unsigned>(128 / kBv),
                      static_cast<unsigned>(HV),
                      static_cast<unsigned>(R));
      if (use_qk_l2norm) {
        tsuki_luna_gdn_recurrent_verify_vec_kernel<kBv, false, true, true>
            <<<grid, 128, 0, stream>>>(
                qp, kp, vp, nullptr, nullptr, op, sin_p, state_out_ptr, si_p, qs_p,
                Hi, HVi, sc, ap, bp, alogp, dtp, a.stride(0), b.stride(0),
                a_code, b_code, alog_code, dt_code);
      } else {
        tsuki_luna_gdn_recurrent_verify_vec_kernel<kBv, false, false, true>
            <<<grid, 128, 0, stream>>>(
                qp, kp, vp, nullptr, nullptr, op, sin_p, state_out_ptr, si_p, qs_p,
                Hi, HVi, sc, ap, bp, alogp, dtp, a.stride(0), b.stride(0),
                a_code, b_code, alog_code, dt_code);
      }
    };
    if (base_ctas < 80) {
      dispatch_bv(std::integral_constant<int, 8>{});
    } else if (base_ctas < 256) {
      dispatch_bv(std::integral_constant<int, 16>{});
    } else {
      dispatch_bv(std::integral_constant<int, 32>{});
    }
  } else {
    constexpr int kBv = 32;
    const dim3 grid(static_cast<unsigned>(128 / kBv), static_cast<unsigned>(HV),
                    static_cast<unsigned>(R));
    tsuki_luna_gdn_recurrent_verify_kernel<128, 128, kBv, true><<<grid, 128, 0, stream>>>(
        qp, kp, vp, nullptr, nullptr, op, sin_p, state_out_ptr, si_p, qs_p,
        Hi, HVi, 0, sc, use_qk_l2norm, ap, bp, alogp, dtp, a.stride(0), b.stride(0),
        a_code, b_code, alog_code, dt_code);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
"""

# ---------------------------------------------------------------------------
# Lazy, cached extension build (graceful fallback everywhere)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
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


# Module-global handle set only on a successful build. It lets the hot path
# skip even calling into the cached builder while a CUDA Graph is capturing
# (compiling inside a capture would poison it). None = not built (yet).
_loaded_ext = None


@functools.lru_cache(maxsize=1)
@contextmanager
def _tsuki_jit_build_lock(ext_name: str):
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
    """Compile (once) and return the SM70 GDN extension, or None if unavailable.

    None is returned -- never an exception -- when nvcc is missing, the build
    fails, HIP is active, CUDA is unavailable, or no visible device is SM70,
    so every caller keeps its pure-PyTorch fallback unchanged.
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

        with _tsuki_jit_build_lock(_EXT_NAME):
            ext = load_inline(
                name=_EXT_NAME,
                cpp_sources=_CUDA_CPP_SOURCES,
                cuda_sources=_CUDA_KERNEL_SOURCE,
                functions=[
                    "tsuki_gdn_rmsnorm_gated_onepass_cuda",
                    "tsuki_fused_qk_norm_rope_cuda",
                    "tsuki_gdn_decode_verify_cuda",
                    "tsuki_gdn_decode_verify_raw_gate_cuda",
                ],
                extra_cuda_cflags=["-O3", "-arch=sm_70"],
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


def _warmup_tsuki_luna_kernels(ext) -> None:
    """One-shot launch of all three kernels on tiny dummy tensors.

    Runs only outside CUDA graph capture so neither lazy CUDA module loading
    nor first-launch JIT overhead can hit a later capture.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    tsuki_x = torch.zeros((2, 128), dtype=torch.float16, device=device)
    tsuki_z = torch.zeros((2, 128), dtype=torch.float16, device=device)
    tsuki_w = torch.zeros((128,), dtype=torch.float16, device=device)
    ext.tsuki_gdn_rmsnorm_gated_onepass_cuda(tsuki_x, tsuki_z, tsuki_w, 1e-6)

    tsuki_q = torch.zeros((1, 1, 128), dtype=torch.float16, device=device)
    tsuki_k = torch.zeros((1, 1, 128), dtype=torch.float16, device=device)
    tsuki_pos = torch.zeros((1,), dtype=torch.int64, device=device)
    tsuki_cache = torch.zeros((2, 128), dtype=torch.float32, device=device)
    ext.tsuki_fused_qk_norm_rope_cuda(tsuki_q, tsuki_k, tsuki_w, tsuki_w, tsuki_pos, tsuki_cache, 1e-6)

    tsuki_v = torch.zeros((1, 1, 128), dtype=torch.float16, device=device)
    tsuki_g = torch.zeros((1, 1), dtype=torch.float32, device=device)
    tsuki_beta = torch.zeros((1, 1), dtype=torch.float32, device=device)
    tsuki_state = torch.zeros((1, 1, 128, 128), dtype=torch.float32, device=device)
    tsuki_indices = torch.zeros((1,), dtype=torch.int32, device=device)
    tsuki_qstart = torch.tensor([0, 1], dtype=torch.int32, device=device)
    ext.tsuki_gdn_decode_verify_cuda(
        tsuki_q,
        tsuki_k,
        tsuki_v,
        tsuki_g,
        tsuki_beta,
        tsuki_state,
        tsuki_indices,
        tsuki_qstart,
        128.0**-0.5,
        None,
        None,
        False,
    )
    tsuki_a = torch.zeros((1, 1), dtype=torch.float16, device=device)
    tsuki_b = torch.zeros((1, 1), dtype=torch.float16, device=device)
    tsuki_A_log = torch.zeros((1,), dtype=torch.float32, device=device)
    tsuki_dt_bias = torch.zeros((1,), dtype=torch.float32, device=device)
    ext.tsuki_gdn_decode_verify_raw_gate_cuda(
        tsuki_q,
        tsuki_k,
        tsuki_v,
        tsuki_a,
        tsuki_b,
        tsuki_A_log,
        tsuki_dt_bias,
        tsuki_state,
        tsuki_indices,
        tsuki_qstart,
        128.0**-0.5,
        None,
        None,
        False,
    )


def warmup_tsuki_sm70_gdn() -> bool:
    """Build (if needed) and warm all three SM70 GDN kernels outside graph capture.

    Returns True when the extension is available (and warmed, unless a capture
    is already in flight), False when the extension could not be built. When a
    CUDA Graph capture is in progress and the extension is not yet built, this
    returns False without starting a build (compiling inside a capture would
    poison it); callers keep their fallback path for this capture.
    """
    ext = _ext_or_none()
    if ext is None:
        return False
    if _is_stream_capturing():
        # Extension already cached and a capture is in flight: report
        # availability without launching anything into the capture.
        return True
    try:
        _warmup_tsuki_luna_kernels(ext)
    except Exception:
        pass  # Warmup is best-effort; callers keep their fallback paths.
    return True


# ---------------------------------------------------------------------------
# Pure-PyTorch reference implementations (fallback + test oracle)
# ---------------------------------------------------------------------------


def _tsuki_luna_reference_rmsnorm_gated(x, z, weight, eps):
    """fp32 one-pass gated RMSNorm; valid on any device, any dtype."""
    xf = x.to(torch.float32)
    zf = z.to(torch.float32)
    wf = weight.to(torch.float32)
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    gate = zf * torch.sigmoid(zf)
    return (xf * rstd * wf * gate).to(x.dtype)


def _tsuki_luna_reference_qk_norm_rope(q, k, q_weight, k_weight, position_ids, cos_sin_cache, eps):
    """fp32 QK-norm + rotate-half RoPE reference; mutates nothing, returns copies."""
    D = q.shape[-1]
    half = D // 2
    cache_rows = cos_sin_cache.shape[0]

    def norm_rope(t, w):
        tf = t.to(torch.float32)
        inv = torch.rsqrt((tf * tf).mean(dim=-1, keepdim=True) + eps)
        n = tf * inv * w.to(torch.float32)
        pos = position_ids.to(torch.long)
        pos = torch.where(pos < 0, pos + cache_rows, pos)
        cos = cos_sin_cache[pos, :half].to(torch.float32).unsqueeze(1)
        sin = cos_sin_cache[pos, half:].to(torch.float32).unsqueeze(1)
        n1, n2 = n[..., :half], n[..., half:]
        rot = torch.cat([n1 * cos - n2 * sin, n2 * cos + n1 * sin], dim=-1)
        return rot.to(t.dtype)

    return norm_rope(q, q_weight), norm_rope(k, k_weight)


def _tsuki_luna_reference_recurrent(
    q, k, v, g, beta, scale, state, state_indices, query_start,
    has_initial_state=True, final_state=None, use_qk_l2norm_in_kernel=False,
):
    """fp32 recurrent GDN reference (decode + short verify windows).

    Note: unlike the CUDA path, this reference reads ``state_indices`` and
    ``query_start`` on the host (device sync), so it is intended for
    correctness testing and non-graph fallback use only.
    """
    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    device = q.device
    out = torch.empty((T, HV, V), dtype=torch.float16, device=device)
    R = query_start.shape[0] - 1
    beta_headwise = beta.dim() == 3
    head_map = torch.arange(HV, device=device, dtype=torch.long) // (HV // H)
    for r in range(R):
        slot = int(state_indices[r])
        if has_initial_state:
            s = state[slot].to(torch.float32)
        else:
            s = torch.zeros((HV, V, K), dtype=torch.float32, device=device)
        for t in range(int(query_start[r]), int(query_start[r + 1])):
            decay = torch.exp(g[t].to(torch.float32))          # [HV]
            s = s * decay[:, None, None]
            kf = k[t].to(torch.float32)[head_map]              # [HV, K]
            qf = q[t].to(torch.float32)[head_map]
            if use_qk_l2norm_in_kernel:
                # Triton order: L2 norm (eps 1e-6) first, then scale q only.
                kf = kf / torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
                qf = qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
            qf = qf * scale
            pred = torch.einsum("hvk,hk->hv", s, kf)
            vv = v[t].to(torch.float32) - pred
            if beta_headwise:
                vv = vv * beta[t].to(torch.float32)
            else:
                vv = vv * beta[t].to(torch.float32)[:, None]
            s = s + vv[:, :, None] * kf[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", s, qf).to(torch.float16)
        if final_state is not None:
            final_state[slot] = s.to(final_state.dtype)
        else:
            state[slot] = s.to(state.dtype)
    return out


# ---------------------------------------------------------------------------
# Public capability checks (cheap host-side predicates, never raise)
# ---------------------------------------------------------------------------


def tsuki_sm70_gdn_extension_available() -> bool:
    """True once the ``tsukinokan_sm70_gdn`` extension is built and cached."""
    return _loaded_ext is not None


def tsuki_sm70_gdn_rmsnorm_gated_supported(x, z, weight) -> bool:
    """True when the CUDA one-pass gated RMSNorm can run on these tensors."""
    if torch.version.hip is not None:
        return False
    if not (x.is_cuda and z.is_cuda and weight.is_cuda):
        return False
    if not _is_sm70_device(x.device):
        return False
    if _ext_or_none() is None:
        return False
    if x.dtype is not torch.float16 or z.dtype is not torch.float16 or weight.dtype is not torch.float16:
        return False
    if x.ndim != 2 or x.shape[1] != 128 or x.shape[0] == 0:
        return False
    if z.shape != x.shape or weight.shape != (128,):
        return False
    if x.device != z.device or x.device != weight.device:
        return False
    if not (x.is_contiguous() and z.is_contiguous() and weight.is_contiguous()):
        return False
    return True


def tsuki_sm70_fused_qk_norm_rope_supported(q, k, q_weight, k_weight, position_ids, cos_sin_cache) -> bool:
    """True when the CUDA fused QK-norm + RoPE can run on these tensors."""
    if torch.version.hip is not None:
        return False
    if not (q.is_cuda and k.is_cuda and position_ids.is_cuda and cos_sin_cache.is_cuda):
        return False
    if not _is_sm70_device(q.device):
        return False
    if _ext_or_none() is None:
        return False
    if q.dtype is not torch.float16 or k.dtype is not torch.float16:
        return False
    if q_weight.dtype is not torch.float16 or k_weight.dtype is not torch.float16:
        return False
    if q.ndim != 3 or k.ndim != 3 or q.shape[-1] != 128 or k.shape[-1] != 128:
        return False
    if q.shape[0] != k.shape[0]:
        return False
    if q_weight.shape != (128,) or k_weight.shape != (128,):
        return False
    if position_ids.ndim != 1 or position_ids.shape[0] != q.shape[0]:
        return False
    if position_ids.dtype not in (torch.int32, torch.int64):
        return False
    if cos_sin_cache.dtype is not torch.float32 or cos_sin_cache.ndim != 2 or cos_sin_cache.shape[-1] != 128:
        return False
    if not (q.is_contiguous() and k.is_contiguous() and q_weight.is_contiguous()
            and k_weight.is_contiguous() and cos_sin_cache.is_contiguous()):
        return False
    return True


def tsuki_sm70_gdn_decode_verify_supported(
    q, k, v, g, beta, state, state_indices, query_start,
    output=None, final_state=None,
    use_qk_l2norm_in_kernel: bool = False,
    has_initial_state: bool = True,
) -> bool:
    """True when the CUDA recurrent decode/verify can run on these tensors.

    The standalone recurrent kernel applies the fp32 q/k L2 norm (before
    the q scale, eps 1e-6, matching Triton) when
    ``use_qk_l2norm_in_kernel`` is set, and always reads the committed
    state. A zeroed initial state (``has_initial_state=False``) is still
    rejected here and must be served by the caller's Triton/fallback path.
    """
    if not has_initial_state:
        return False
    if torch.version.hip is not None:
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda and g.is_cuda and beta.is_cuda
            and state.is_cuda and state_indices.is_cuda and query_start.is_cuda):
        return False
    if not _is_sm70_device(q.device):
        return False
    if _ext_or_none() is None:
        return False
    if q.dtype is not torch.float16 or k.dtype is not torch.float16 or v.dtype is not torch.float16:
        return False
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        return False
    if q.shape[-1] != 128 or k.shape[-1] != 128 or v.shape[-1] != 128:
        return False
    if q.shape[1] != k.shape[1]:
        return False
    HV = v.shape[1]
    if HV % q.shape[1] != 0:
        return False
    if g.dtype is not torch.float32 or g.ndim != 2 or g.shape != (q.shape[0], HV):
        return False
    if beta.dtype is not torch.float32:
        return False
    if beta.ndim == 3:
        if beta.shape != (q.shape[0], HV, v.shape[2]):
            return False
    elif beta.ndim != 2 or beta.shape != (q.shape[0], HV):
        return False
    if state.dtype is not torch.float32 or state.ndim != 4 or state.shape[1:] != (HV, 128, 128):
        return False
    if state_indices.dtype is not torch.int32 or state_indices.ndim != 1:
        return False
    if query_start.dtype is not torch.int32 or query_start.ndim != 1 or query_start.shape[0] != state_indices.shape[0] + 1:
        return False
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
            and g.is_contiguous() and beta.is_contiguous()
            and state.is_contiguous() and state_indices.is_contiguous()
            and query_start.is_contiguous()):
        return False
    if output is not None:
        if output.dtype is not torch.float16 or output.shape != (q.shape[0], HV, 128) or not output.is_contiguous():
            return False
    if final_state is not None:
        if final_state.dtype is not torch.float32 or final_state.shape[1:] != (HV, 128, 128) or not final_state.is_contiguous():
            return False
    return True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def tsuki_sm70_gdn_rmsnorm_gated_onepass(x, z, weight, eps=1e-6):
    """Fused one-pass gated RMSNorm: ``out = rmsnorm(x) * weight * silu(z)``.

    Args:
        x:      [M, 128] fp16 CUDA contiguous -- the values to normalize.
        z:      [M, 128] fp16 CUDA contiguous -- the SiLU gate (same shape as x).
        weight: [128] fp16 CUDA contiguous -- the RMSNorm channel weight.
        eps:    RMSNorm epsilon (fp32 accumulation).

    Returns:
        [M, 128] fp16 tensor. Falls back to the pure-PyTorch reference when
        the CUDA path is unavailable (non-SM70 device, missing nvcc, build
        failure) or a CUDA Graph capture is in flight before the first build.
    """
    if not tsuki_sm70_gdn_rmsnorm_gated_supported(x, z, weight):
        return _tsuki_luna_reference_rmsnorm_gated(x, z, weight, eps)
    ext = _ext_or_none()
    return ext.tsuki_gdn_rmsnorm_gated_onepass_cuda(x, z, weight, float(eps))


def tsuki_sm70_fused_qk_norm_rope(q, k, q_weight, k_weight, position_ids, cos_sin_cache, eps=1e-6):
    """Fused per-head RMSNorm + rotate-half RoPE, applied in place to q and k.

    Args:
        q: [T, Hq, 128] fp16 CUDA contiguous -- modified in place.
        k: [T, Hk, 128] fp16 CUDA contiguous -- modified in place.
        q_weight: [128] fp16 -- Q RMSNorm weight (applied as stored).
        k_weight: [128] fp16 -- K RMSNorm weight (applied as stored).
        position_ids: [T] int32/int64; negative positions wrap by the cache row count.
        cos_sin_cache: [max_pos, 128] fp32 -- cos at [pos, 0:64], sin at [pos, 64:128].
        eps: RMSNorm epsilon (fp32 accumulation).

    Returns:
        (q, k) -- the same mutated tensors. Falls back to a non-mutating
        pure-PyTorch reference when the CUDA path is unavailable.
    """
    if not tsuki_sm70_fused_qk_norm_rope_supported(q, k, q_weight, k_weight, position_ids, cos_sin_cache):
        return _tsuki_luna_reference_qk_norm_rope(
            q, k, q_weight, k_weight, position_ids, cos_sin_cache, eps
        )
    ext = _ext_or_none()
    ext.tsuki_fused_qk_norm_rope_cuda(q, k, q_weight, k_weight, position_ids, cos_sin_cache, float(eps))
    return q, k


def tsuki_sm70_gdn_decode_verify(
    q,
    k,
    v,
    g,
    beta,
    state,
    state_indices,
    query_start,
    scale,
    output=None,
    final_state=None,
    has_initial_state=True,
    use_qk_l2norm_in_kernel=False,
):
    """Recurrent GDN (gated delta rule) decode and MTP verify for short windows.

    Processes every request's token window (1 token for decode, up to 8 for
    MTP verify) sequentially over the FP32 SSM state with a fixed reduction
    order, so replays are bit-identical and rejected drafts can be rolled back
    by re-running from the same checkpoint with zero state drift.

    Args:
        q: [T, H, 128] fp16 CUDA contiguous.
        k: [T, H, 128] fp16 CUDA contiguous.
        v: [T, HV, 128] fp16 CUDA contiguous, HV % H == 0.
        g: [T, HV] fp32 -- log-space decay (the kernel applies exp(g)).
        beta: [T, HV] or [T, HV, V] fp32 -- per-head or headwise beta.
        state: [slots, HV, 128, 128] fp32 -- SSM state, indexed by state_indices.
        state_indices: [R] int32 -- physical slot per request (must be unique).
        query_start: [R + 1] int32 -- cu_seqlens over the packed token window.
        scale: attention scale (typically head_k_dim ** -0.5), applied to q.
        output: optional preallocated [T, HV, 128] fp16 output buffer.
        final_state: optional [slots, HV, 128, 128] fp32 buffer. When given,
            the updated state is written there (indexed by state_indices) and
            ``state`` stays untouched -- the rollback-safe verify mode.
        has_initial_state: when False, the state starts at zero and no state
            write-back happens unless ``final_state`` is given.
        use_qk_l2norm_in_kernel: when True, apply the fp32 q/k L2 norm
            (before the q scale, eps 1e-6, matching Triton) inside the
            kernel; ``k`` is never scaled.

    Returns:
        [T, HV, 128] fp16 output tensor (the provided ``output`` or a fresh one).
    """
    if not tsuki_sm70_gdn_decode_verify_supported(
        q, k, v, g, beta, state, state_indices, query_start, output, final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        has_initial_state=has_initial_state,
    ):
        return _tsuki_luna_reference_recurrent(
            q,
            k,
            v,
            g,
            beta,
            scale,
            state,
            state_indices,
            query_start,
            has_initial_state=has_initial_state,
            final_state=final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    ext = _ext_or_none()
    return ext.tsuki_gdn_decode_verify_cuda(
        q,
        k,
        v,
        g,
        beta,
        state,
        state_indices,
        query_start,
        float(scale),
        output,
        final_state,
        bool(use_qk_l2norm_in_kernel),
    )


_TSUKI_GATE_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def tsuki_sm70_gdn_decode_verify_raw_gate_supported(
    q, k, v, a, b, A_log, dt_bias, state, state_indices, query_start,
    output=None, final_state=None,
    use_qk_l2norm_in_kernel: bool = False,
    has_initial_state: bool = True,
) -> bool:
    """True when the fused raw-gate SM70 recurrent decode/verify kernel can run."""
    if not has_initial_state or torch.version.hip is not None:
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda and a.is_cuda and b.is_cuda
            and A_log.is_cuda and dt_bias.is_cuda and state.is_cuda
            and state_indices.is_cuda and query_start.is_cuda):
        return False
    if not _is_sm70_device(q.device):
        return False
    if _ext_or_none() is None:
        return False
    if q.dtype is not torch.float16 or k.dtype is not torch.float16 or v.dtype is not torch.float16:
        return False
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        return False
    if q.shape[-1] != 128 or k.shape[-1] != 128 or v.shape[-1] != 128:
        return False
    if q.shape[1] != k.shape[1]:
        return False
    T, HV = q.shape[0], v.shape[1]
    if HV % q.shape[1] != 0:
        return False
    if a.dtype not in _TSUKI_GATE_DTYPES or b.dtype not in _TSUKI_GATE_DTYPES:
        return False
    if A_log.dtype not in _TSUKI_GATE_DTYPES or dt_bias.dtype not in _TSUKI_GATE_DTYPES:
        return False
    if a.shape != (T, HV) or b.shape != (T, HV) or a.stride(1) != 1 or b.stride(1) != 1:
        return False
    if A_log.shape != (HV,) or dt_bias.shape != (HV,) or not (A_log.is_contiguous() and dt_bias.is_contiguous()):
        return False
    if state.dtype is not torch.float32 or state.ndim != 4 or state.shape[1:] != (HV, 128, 128):
        return False
    if state_indices.dtype is not torch.int32 or state_indices.ndim != 1:
        return False
    if query_start.dtype is not torch.int32 or query_start.ndim != 1 or query_start.shape[0] != state_indices.shape[0] + 1:
        return False
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
            and state.is_contiguous() and state_indices.is_contiguous()
            and query_start.is_contiguous()):
        return False
    if output is not None:
        if output.dtype is not torch.float16 or output.shape != (T, HV, 128) or not output.is_contiguous():
            return False
    if final_state is not None:
        if final_state.dtype is not torch.float32 or final_state.shape[1:] != (HV, 128, 128) or not final_state.is_contiguous():
            return False
    return True


def tsuki_sm70_gdn_decode_verify_raw_gate(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    state,
    state_indices,
    query_start,
    scale,
    output=None,
    final_state=None,
    has_initial_state=True,
    use_qk_l2norm_in_kernel=False,
):
    """Fused raw-gate recurrent GDN decode/verify (zero eager gate launches)."""
    if not tsuki_sm70_gdn_decode_verify_raw_gate_supported(
        q, k, v, a, b, A_log, dt_bias, state, state_indices, query_start,
        output=output, final_state=final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        has_initial_state=has_initial_state,
    ):
        a_f = a.to(torch.float32) + dt_bias.to(torch.float32)
        sp = torch.where(a_f <= 20.0, torch.log1p(torch.exp(a_f)), a_f)
        g = -torch.exp(A_log.to(torch.float32)) * sp
        beta = torch.sigmoid(b.to(torch.float32))
        return _tsuki_luna_reference_recurrent(
            q, k, v, g, beta, scale, state, state_indices, query_start,
            has_initial_state=has_initial_state, final_state=final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    ext = _ext_or_none()
    return ext.tsuki_gdn_decode_verify_raw_gate_cuda(
        q, k, v, a, b, A_log, dt_bias, state, state_indices, query_start,
        float(scale), output, final_state, bool(use_qk_l2norm_in_kernel),
    )
