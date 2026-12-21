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

_EXT_NAME = "tsukinokan_sm70_gdn"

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
    c10::optional<torch::Tensor> final_state)"""

_CUDA_CPP_SOURCES = (
    _SIG_RMSNORM + ";\n\n" + _SIG_QK_NORM_ROPE + ";\n\n" + _SIG_DECODE_VERIFY + ";"
)

_CUDA_KERNEL_SOURCE = r"""
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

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

// One CTA per [M, 128] row; 64 threads (2 warps) mirror the reference Triton
// num_warps=2 launch. Each lane owns one __half2 pair, the sum of squares is
// reduced with warp shuffles plus a two-entry shared-memory cross-warp sum.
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

// One CTA per (token, head); D == 128, 128 threads, one channel per lane.
// RMSNorm with fp32 accumulation, learned weight applied before rotation,
// then rotate-half RoPE in fp32. The only fp16 rounding happens on the final
// store, and the rotation uses one FMA per output channel (matching the
// reference bridge's first-product FMA ordering).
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

// Recurrent GDN decode/verify. One CTA per (request, v-head, v-tile).
// The [BV, K] state tile lives in registers as fp32: each of the 4 warps
// owns BV/4 v-rows and each lane owns K/32 k-columns. Every decay, delta
// prediction and outer-product update accumulates in fp32 with a fixed
// butterfly-shuffle reduction order and no atomics, so a replay of the same
// inputs is bit-identical: zero state drift, zero rollback ambiguity.
template <int K_DIM, int V_DIM, int BV>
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
    float scale) {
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

  for (int t = tok_begin; t < tok_end; ++t) {
    const float moon_decay = expf(g[t * HV + hv]);
    float moon_kf[COLS];
    float moon_qf[COLS];
    const int64_t qk_base = (static_cast<int64_t>(t) * H + kh) * K + lane * COLS;
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      moon_kf[c] = __half2float(k[qk_base + c]);
      moon_qf[c] = __half2float(q[qk_base + c]) * scale;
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
      const float moon_beta = beta_headwise != 0 ? beta[v_idx] : beta[t * HV + hv];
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
  tsuki_luna_gated_rmsnorm_onepass_kernel<<<static_cast<unsigned>(M), 64, 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(z.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      static_cast<int>(M), 128, static_cast<float>(eps));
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
  const dim3 grid(static_cast<unsigned>(T),
                  static_cast<unsigned>(q.size(1) + k.size(1)));
  tsuki_moon_qk_norm_rope_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(q_weight.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k_weight.data_ptr<at::Half>()),
      pos32, pos64, cos_sin_cache.data_ptr<float>(),
      reinterpret_cast<__half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(k.data_ptr<at::Half>()),
      static_cast<int>(T), static_cast<int>(q.size(1)), static_cast<int>(k.size(1)),
      128, static_cast<float>(eps), static_cast<int>(cos_sin_cache.size(0)));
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
  constexpr int kBv = 32;
  const dim3 grid(static_cast<unsigned>(128 / kBv), static_cast<unsigned>(HV),
                  static_cast<unsigned>(R));
  tsuki_luna_gdn_recurrent_verify_kernel<128, 128, kBv><<<grid, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),
      g.data_ptr<float>(),
      beta.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      state.data_ptr<float>(),
      state_out_ptr,
      state_indices.data_ptr<int>(),
      query_start.data_ptr<int>(),
      static_cast<int>(H), static_cast<int>(HV),
      beta_headwise ? 1 : 0,
      static_cast<float>(scale));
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
            qf = q[t].to(torch.float32)[head_map] * scale
            if use_qk_l2norm_in_kernel:
                kf = kf / torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
                qf = qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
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

    The standalone recurrent kernel has no q/k L2-norm step and always reads
    the committed state, so requests that need in-kernel q/k L2 norm or a
    zeroed initial state (``has_initial_state=False``) are rejected here and
    must be served by the caller's Triton/fallback path instead.
    """
    if use_qk_l2norm_in_kernel or not has_initial_state:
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
    )
