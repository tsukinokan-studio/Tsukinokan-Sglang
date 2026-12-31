# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Single-launch SM70 (Tesla V100) CUDA verify attention for MQA/GQA (D=128).

Replaces the 2-stage Triton ``verify_splitkv_fwd`` path at short/windowed
contexts (``prefix <= 2048`` on full layers, any prefix on SWA <= 2048):

* One CTA per ``(batch, q_head, q_pos)`` with 8 cooperating warps (256 threads)
  splitting the prefix KV inside shared memory -- zero global split workspace
  and zero ``stage2`` kernel launch.
* 4-token unrolled prefetch per warp (4x Memory-Level Parallelism on
  ``kv_indices`` + K/V loads, one online-softmax rescale per 4 tokens).
* Branchless ``half2`` FP8 E4M3FN decode (``((b&0x80)<<8)|((b&0x7f)<<7)``
  times ``256.0h``): 2 ALU ops per pair, zero shared-memory bank conflicts,
  exact normal + subnormal parity.
* Native support for ``sliding_window_size > 0``, ``is_causal``, non-causal
  DFlash2 draft blocks, strided ``k_ext`` / ``v_ext``, and FP8 or FP16 KV.
* 100% CUDA-Graph capture/replay safe (no host reads, no device syncs).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXT_NAME = "tsukinokan_sm70_verify_mqa_v8"
_DISABLE_ENV = "SGLANG_DISABLE_TSUKI_SM70_VERIFY_MQA"
_COOP_PREFIX_CAP = 256
_WMMA_MAX_SPLITS = 64
_loaded_ext = None
_wmma_ws: dict = {}

_CPP_SOURCES = r"""
void tsuki_sm70_verify_mqa_d128_cuda(
    torch::Tensor q_ext,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor o_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t l_ext,
    int64_t sliding_window,
    bool is_causal,
    bool kv_fp8);
void tsuki_sm70_verify_mqa_wmma_cuda(
    torch::Tensor q_ext,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor o_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    torch::Tensor o_part,
    torch::Tensor m_part,
    torch::Tensor l_part,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t l_ext,
    int64_t sliding_window,
    bool is_causal,
    int64_t splits);
void tsuki_sm70_short_extend_d128_cuda(
    torch::Tensor q_ext,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor o_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t max_len_extend,
    int64_t sliding_window,
    bool is_causal,
    bool kv_fp8);
"""

_CUDA_SOURCES = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

namespace {
using namespace nvcuda;

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr float kNegInf = -1e30f;

__device__ __forceinline__ float tsuki_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ __half2 tsuki_e4m3x2_to_h2(uint32_t b0, uint32_t b1) {
  const uint16_t h0 = static_cast<uint16_t>(((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7));
  const uint16_t h1 = static_cast<uint16_t>(((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7));
  const __half2 packed = __halves2half2(
      *reinterpret_cast<const __half*>(&h0),
      *reinterpret_cast<const __half*>(&h1));
  return __hmul2(packed, __float2half2_rn(256.0f));
}

template <bool KV_FP8, bool HAS_SW, bool IS_CAUSAL, bool IDX_I64, bool QO_I64>
__global__ __launch_bounds__(kThreads)
void tsuki_verify_mqa_d128_coop_kernel(
    const __half* __restrict__ q_ext,
    const __half* __restrict__ k_ext,
    const __half* __restrict__ v_ext,
    __half* __restrict__ o_ext,
    const void* __restrict__ k_buf,
    const void* __restrict__ v_buf,
    const void* __restrict__ qo_indptr,
    const int32_t* __restrict__ kv_indptr,
    const void* __restrict__ kv_indices,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t o_s0, int64_t o_s1,
    int64_t kb_s0, int64_t kb_s1,
    int64_t vb_s0, int64_t vb_s1,
    int kv_group,
    int l_ext,
    int sliding_window,
    float qk_scale_log2,
    float sm_scale_log2,
    float v_scale) {
  const int bs_idx = blockIdx.x;
  const int q_head = blockIdx.y;
  const int l_pos = blockIdx.z;
  const int kv_head = q_head / kv_group;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int q_start = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[bs_idx])
      : static_cast<const int32_t*>(qo_indptr)[bs_idx];
  const int q_end = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[bs_idx + 1])
      : static_cast<const int32_t*>(qo_indptr)[bs_idx + 1];
  const int q_len = q_end - q_start;
  if (l_pos >= q_len) {
    return;
  }
  const int kv_start = kv_indptr[bs_idx];
  const int pref_len = kv_indptr[bs_idx + 1] - kv_start;

  const __half2* qp = reinterpret_cast<const __half2*>(
      q_ext + static_cast<int64_t>(q_start + l_pos) * q_s0 + q_head * q_s1);
  const float2 qf0 = __half22float2(qp[lane * 2]);
  const float2 qf1 = __half22float2(qp[lane * 2 + 1]);
  const float q0 = qf0.x, q1 = qf0.y, q2 = qf1.x, q3 = qf1.y;

  int p_lo = 0;
  if constexpr (HAS_SW) {
    const int win_lo = pref_len + l_pos - sliding_window;
    if (win_lo > 0) p_lo = win_lo;
  }

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float m_i = kNegInf;
  float l_i = 0.0f;

  const uint8_t* kb_u8 = static_cast<const uint8_t*>(k_buf) + kv_head * kb_s1;
  const uint8_t* vb_u8 = static_cast<const uint8_t*>(v_buf) + kv_head * vb_s1;
  const __half* kb_h = static_cast<const __half*>(k_buf) + kv_head * kb_s1;
  const __half* vb_h = static_cast<const __half*>(v_buf) + kv_head * vb_s1;

  constexpr int kStep = kWarps * 4;
  for (int base = p_lo; base < pref_len; base += kStep) {
    const int n0 = base + wid;
    // Prefetch up to 4 kv_indices in parallel via lanes 0..3.
    int64_t loc_lane = 0;
    if (lane < 4) {
      const int nl = n0 + lane * kWarps;
      if (nl < pref_len) {
        loc_lane = IDX_I64
            ? static_cast<const int64_t*>(kv_indices)[kv_start + nl]
            : static_cast<int64_t>(
                  static_cast<const int32_t*>(kv_indices)[kv_start + nl]);
      }
    }
    int64_t locs[4];
    bool val[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      locs[t] = __shfl_sync(0xffffffffu, loc_lane, t);
      val[t] = (n0 + t * kWarps) < pref_len;
    }

    // Issue all 4 K and V loads upfront for Memory-Level Parallelism.
    uint32_t kw[4], vw[4];
    __half2 kh0[4], kh1[4], vh0[4], vh1[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (val[t]) {
        if constexpr (KV_FP8) {
          kw[t] = __ldg(reinterpret_cast<const uint32_t*>(
              kb_u8 + locs[t] * kb_s0 + lane * 4));
          vw[t] = __ldg(reinterpret_cast<const uint32_t*>(
              vb_u8 + locs[t] * vb_s0 + lane * 4));
        } else {
          const __half2* kp = reinterpret_cast<const __half2*>(kb_h + locs[t] * kb_s0);
          const __half2* vp = reinterpret_cast<const __half2*>(vb_h + locs[t] * vb_s0);
          kh0[t] = __ldg(kp + lane * 2);
          kh1[t] = __ldg(kp + lane * 2 + 1);
          vh0[t] = __ldg(vp + lane * 2);
          vh1[t] = __ldg(vp + lane * 2 + 1);
        }
      }
    }

    float sc[4];
    float k_v[4][4];
    float v_v[4][4];
    float m_blk = m_i;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (val[t]) {
        if constexpr (KV_FP8) {
          const float2 kf0 = __half22float2(
              tsuki_e4m3x2_to_h2(kw[t] & 0xffu, (kw[t] >> 8) & 0xffu));
          const float2 kf1 = __half22float2(
              tsuki_e4m3x2_to_h2((kw[t] >> 16) & 0xffu, kw[t] >> 24));
          const float2 vf0 = __half22float2(
              tsuki_e4m3x2_to_h2(vw[t] & 0xffu, (vw[t] >> 8) & 0xffu));
          const float2 vf1 = __half22float2(
              tsuki_e4m3x2_to_h2((vw[t] >> 16) & 0xffu, vw[t] >> 24));
          k_v[t][0] = kf0.x; k_v[t][1] = kf0.y; k_v[t][2] = kf1.x; k_v[t][3] = kf1.y;
          v_v[t][0] = vf0.x; v_v[t][1] = vf0.y; v_v[t][2] = vf1.x; v_v[t][3] = vf1.y;
        } else {
          const float2 kf0 = __half22float2(kh0[t]);
          const float2 kf1 = __half22float2(kh1[t]);
          const float2 vf0 = __half22float2(vh0[t]);
          const float2 vf1 = __half22float2(vh1[t]);
          k_v[t][0] = kf0.x; k_v[t][1] = kf0.y; k_v[t][2] = kf1.x; k_v[t][3] = kf1.y;
          v_v[t][0] = vf0.x; v_v[t][1] = vf0.y; v_v[t][2] = vf1.x; v_v[t][3] = vf1.y;
        }
        sc[t] = tsuki_warp_sum(
            q0 * k_v[t][0] + q1 * k_v[t][1] + q2 * k_v[t][2] + q3 * k_v[t][3]) *
            qk_scale_log2;
        if (sc[t] > m_blk) m_blk = sc[t];
      } else {
        sc[t] = kNegInf;
      }
    }

    if (m_blk > kNegInf) {
      const float alpha = (m_i > kNegInf) ? exp2f(m_i - m_blk) : 0.0f;
      acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
      l_i *= alpha;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (val[t]) {
          const float p = exp2f(sc[t] - m_blk);
          l_i += p;
          acc0 += p * v_v[t][0];
          acc1 += p * v_v[t][1];
          acc2 += p * v_v[t][2];
          acc3 += p * v_v[t][3];
        }
      }
      m_i = m_blk;
    }
  }

  if (v_scale != 1.0f) {
    acc0 *= v_scale; acc1 *= v_scale; acc2 *= v_scale; acc3 *= v_scale;
  }

  // Warp 0 folds the fresh FP16 draft-draft extend block.
  if (wid == 0) {
    const int ext_end = IS_CAUSAL ? (l_pos + 1) : q_len;
    int ext_lo = 0;
    if constexpr (HAS_SW) {
      const int win_lo = l_pos - sliding_window;
      if (win_lo > 0) ext_lo = win_lo;
    }
    for (int e = ext_lo; e < ext_end; ++e) {
      const __half2* kp = reinterpret_cast<const __half2*>(
          k_ext + static_cast<int64_t>(q_start + e) * k_s0 + kv_head * k_s1);
      const __half2* vp = reinterpret_cast<const __half2*>(
          v_ext + static_cast<int64_t>(q_start + e) * v_s0 + kv_head * v_s1);
      const float2 kf0 = __half22float2(kp[lane * 2]);
      const float2 kf1 = __half22float2(kp[lane * 2 + 1]);
      const float2 vf0 = __half22float2(vp[lane * 2]);
      const float2 vf1 = __half22float2(vp[lane * 2 + 1]);
      const float s = tsuki_warp_sum(
          q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y) * sm_scale_log2;
      const float m_new = fmaxf(m_i, s);
      const float alpha = (m_i > kNegInf) ? exp2f(m_i - m_new) : 0.0f;
      const float p = exp2f(s - m_new);
      m_i = m_new;
      l_i = l_i * alpha + p;
      acc0 = acc0 * alpha + p * vf0.x;
      acc1 = acc1 * alpha + p * vf0.y;
      acc2 = acc2 * alpha + p * vf1.x;
      acc3 = acc3 * alpha + p * vf1.y;
    }
  }

  // Merge 8 warps in shared memory (zero global workspace / zero stage2).
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_acc[kWarps][128];
  if (lane == 0) {
    s_m[wid] = m_i;
    s_l[wid] = l_i;
  }
  s_acc[wid][lane * 4 + 0] = acc0;
  s_acc[wid][lane * 4 + 1] = acc1;
  s_acc[wid][lane * 4 + 2] = acc2;
  s_acc[wid][lane * 4 + 3] = acc3;
  __syncthreads();

  if (wid == 0) {
    float m_all = kNegInf;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_l[w] > 0.0f && s_m[w] > m_all) m_all = s_m[w];
    }
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float l_all = 0.0f;
    if (m_all > kNegInf) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        if (s_l[w] > 0.0f) {
          const float wt = exp2f(s_m[w] - m_all);
          l_all += wt * s_l[w];
          o0 += wt * s_acc[w][lane * 4 + 0];
          o1 += wt * s_acc[w][lane * 4 + 1];
          o2 += wt * s_acc[w][lane * 4 + 2];
          o3 += wt * s_acc[w][lane * 4 + 3];
        }
      }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    __half2* op = reinterpret_cast<__half2*>(
        o_ext + static_cast<int64_t>(q_start + l_pos) * o_s0 + q_head * o_s1);
    op[lane * 2] = __halves2half2(
        __float2half_rn(o0 * inv_l), __float2half_rn(o1 * inv_l));
    op[lane * 2 + 1] = __halves2half2(
        __float2half_rn(o2 * inv_l), __float2half_rn(o3 * inv_l));
  }
}

constexpr int kWmmaStr = 136;

template <bool FIRST_ITER, int KW>
__device__ __forceinline__ void tsuki_wmma_fold_tile(
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> (&q_frag)[8],
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&o_frag)[8],
    __half (&s_k)[16][kWmmaStr], __half (&s_v)[16][kWmmaStr],
    float (&s_mat)[KW][16][16], __half (&s_p)[KW][16][16],
    float (&s_m)[KW][16], float (&s_l)[KW][16], float (&s_a)[KW][16],
    int wid, int lane, int base, int my_hi, int pref_len, int l_ext,
    int sliding_window, float scale_log2, bool is_ext, bool is_causal) {
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
  wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag;
    wmma::load_matrix_sync(k_frag, &s_k[0][kt * 16], kWmmaStr);
    wmma::mma_sync(s_frag, q_frag[kt], k_frag, s_frag);
  }
  wmma::store_matrix_sync(&s_mat[wid][0][0], s_frag, 16, wmma::mem_row_major);
  __syncwarp();
  if (lane < 16) {
    const int lp = lane & 7;
    const float m_old = FIRST_ITER ? kNegInf : s_m[wid][lane];
    float m_new = m_old;
    const int win_lo = (sliding_window > 0 && !is_ext) ? (pref_len + lp - sliding_window) : 0;
    const int end_c = (is_ext && is_causal) ? (lp + 1) : (is_ext ? l_ext : 16);
    float sc[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const bool ok = is_ext
          ? ((lp < l_ext) && (c < end_c))
          : ((base + c < my_hi) && (base + c >= win_lo) && (lp < l_ext));
      const float v = ok ? (s_mat[wid][lane][c] * scale_log2) : kNegInf;
      sc[c] = v;
      if (v > m_new) m_new = v;
    }
    if (m_new > -1e29f) {
      const float al = (!FIRST_ITER && m_old > -1e29f) ? exp2f(m_old - m_new) : 0.0f;
      float ls = FIRST_ITER ? 0.0f : (s_l[wid][lane] * al);
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const float p = (sc[c] > -1e29f) ? exp2f(sc[c] - m_new) : 0.0f;
        ls += p;
        s_p[wid][lane][c] = __float2half_rn(p);
      }
      s_m[wid][lane] = m_new;
      s_l[wid][lane] = ls;
      s_a[wid][lane] = al;
    } else {
      s_a[wid][lane] = 0.0f;
#pragma unroll
      for (int c = 0; c < 16; ++c) s_p[wid][lane][c] = __float2half_rn(0.0f);
    }
  }
  __syncwarp();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag;
  wmma::load_matrix_sync(p_frag, &s_p[wid][0][0], 16);
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    if constexpr (!FIRST_ITER) {
      wmma::store_matrix_sync(&s_mat[wid][0][0], o_frag[kt], 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int id = lane + i * 32;
        s_mat[wid][id >> 4][id & 15] *= s_a[wid][id >> 4];
      }
      __syncwarp();
      wmma::load_matrix_sync(o_frag[kt], &s_mat[wid][0][0], 16, wmma::mem_row_major);
    }
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag;
    wmma::load_matrix_sync(v_frag, &s_v[0][kt * 16], kWmmaStr);
    wmma::mma_sync(o_frag[kt], p_frag, v_frag, o_frag[kt]);
  }
}

template <bool IDX_I64, bool QO_I64, int HKV>
__global__ __launch_bounds__(HKV == 1 ? 256 : 64)
void tsuki_verify_mqa_wmma_s1_kernel(
    const __half* __restrict__ q_ext,
    const __half* __restrict__ k_ext,
    const __half* __restrict__ v_ext,
    const uint8_t* __restrict__ k_buf,
    const uint8_t* __restrict__ v_buf,
    const void* __restrict__ qo_indptr,
    const int32_t* __restrict__ kv_indptr,
    const void* __restrict__ kv_indices,
    __half* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t kb_s0, int64_t kb_s1,
    int64_t vb_s0, int64_t vb_s1,
    int l_ext_max, int sliding_window, int splits,
    float sm_scale_log2, float qk_scale_log2, float v_scale, bool is_causal) {
  constexpr int kW = 8 / HKV;          // 8 warps for MQA(1), 2 warps for GQA(4)
  constexpr int kQRows = kW * 16;      // 128 or 32
  constexpr int kQGrp = 16 / HKV;      // 16 or 4
  constexpr int kThr = kW * 32;        // 256 or 64
  const int split = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int q_h_base = kv_h * kQGrp;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gr_base = split * 128 + kv_h * kQRows + wid * 16;
  const int q_start = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[0])
      : static_cast<const int32_t*>(qo_indptr)[0];
  const int q_end = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[1])
      : static_cast<const int32_t*>(qo_indptr)[1];
  const int q_len = q_end - q_start;
  const int l_ext = (q_len < l_ext_max) ? q_len : l_ext_max;
  const int kv_start = kv_indptr[0];
  const int pref_len = kv_indptr[1] - kv_start;
  const int p_lo = (sliding_window > 0 && pref_len > sliding_window) ? (pref_len - sliding_window) : 0;
  const int total_p = pref_len - p_lo;
  const int chunk_p = ((total_p + splits - 1) / splits + 15) & ~15;
  const int my_lo = p_lo + split * chunk_p;
  const int my_hi = (my_lo + chunk_p < pref_len) ? (my_lo + chunk_p) : pref_len;
  const bool do_ext = (split == splits - 1) && (l_ext > 0);
  if (my_lo >= my_hi && !do_ext) {
    if (lane < 16) {
      m_part[gr_base + lane] = kNegInf;
      l_part[gr_base + lane] = 0.0f;
    }
    return;
  }

  __shared__ __half s_k[16][kWmmaStr];
  __shared__ __half s_v[16][kWmmaStr];
  __shared__ union {
    __half q[kW][16][kWmmaStr];
    struct {
      float mat[kW][16][16];
      __half p[kW][16][16];
    } ws;
  } sh;
  __shared__ float s_m[kW][16];
  __shared__ float s_l[kW][16];
  __shared__ float s_a[kW][16];

  for (int idx = threadIdx.x; idx < kQRows * 16; idx += kThr) {
    const int gr = idx >> 4;
    const int col_u4 = idx & 15;
    const int h = q_h_base + (gr >> 3);
    const int lp = gr & 7;
    const uint4 v = (lp < l_ext)
        ? __ldg(reinterpret_cast<const uint4*>(
              q_ext + static_cast<int64_t>(q_start + lp) * q_s0 + h * q_s1) + col_u4)
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh.q[gr >> 4][gr & 15][col_u4 * 8]) = v;
  }
  __syncthreads();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[8];
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    wmma::load_matrix_sync(q_frag[kt], &sh.q[wid][0][kt * 16], kWmmaStr);
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) wmma::fill_fragment(o_frag[kt], 0.0f);
  if (lane < 16) { s_m[wid][lane] = kNegInf; s_l[wid][lane] = 0.0f; }
  __syncthreads();

  const uint8_t* kb_h = k_buf + kv_h * kb_s1;
  const uint8_t* vb_h = v_buf + kv_h * vb_s1;
  bool first = true;
  for (int base = my_lo; base < my_hi; base += 16) {
    for (int idx = threadIdx.x; idx < 256; idx += kThr) {
      const int tok_l = idx >> 4;
      const int col_g = (idx & 15) * 8;
      const int p_idx = base + tok_l;
      if (p_idx < my_hi) {
        const int64_t loc = IDX_I64
            ? static_cast<const int64_t*>(kv_indices)[kv_start + p_idx]
            : static_cast<int64_t>(static_cast<const int32_t*>(kv_indices)[kv_start + p_idx]);
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(kb_h + loc * kb_s0 + col_g));
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(vb_h + loc * vb_s0 + col_g));
        __half2 kh[4] = {
          tsuki_e4m3x2_to_h2(kv.x & 0xffu, (kv.x >> 8) & 0xffu),
          tsuki_e4m3x2_to_h2((kv.x >> 16) & 0xffu, kv.x >> 24),
          tsuki_e4m3x2_to_h2(kv.y & 0xffu, (kv.y >> 8) & 0xffu),
          tsuki_e4m3x2_to_h2((kv.y >> 16) & 0xffu, kv.y >> 24)};
        __half2 vh[4] = {
          tsuki_e4m3x2_to_h2(vv.x & 0xffu, (vv.x >> 8) & 0xffu),
          tsuki_e4m3x2_to_h2((vv.x >> 16) & 0xffu, vv.x >> 24),
          tsuki_e4m3x2_to_h2(vv.y & 0xffu, (vv.y >> 8) & 0xffu),
          tsuki_e4m3x2_to_h2((vv.y >> 16) & 0xffu, vv.y >> 24)};
        *reinterpret_cast<uint4*>(&s_k[tok_l][col_g]) = *reinterpret_cast<uint4*>(kh);
        *reinterpret_cast<uint4*>(&s_v[tok_l][col_g]) = *reinterpret_cast<uint4*>(vh);
      } else {
        *reinterpret_cast<uint4*>(&s_k[tok_l][col_g]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_v[tok_l][col_g]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();
    if (first) {
      tsuki_wmma_fold_tile<true, kW>(
          q_frag, o_frag, s_k, s_v, sh.ws.mat, sh.ws.p, s_m, s_l, s_a,
          wid, lane, base, my_hi, pref_len, l_ext, sliding_window, qk_scale_log2, false, false);
      first = false;
    } else {
      tsuki_wmma_fold_tile<false, kW>(
          q_frag, o_frag, s_k, s_v, sh.ws.mat, sh.ws.p, s_m, s_l, s_a,
          wid, lane, base, my_hi, pref_len, l_ext, sliding_window, qk_scale_log2, false, false);
    }
    __syncthreads();
  }
  if (do_ext) {
    if (v_scale != 1.0f && !first) {
      if (lane < 16) s_a[wid][lane] = v_scale;
      __syncwarp();
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        wmma::store_matrix_sync(&sh.ws.mat[wid][0][0], o_frag[kt], 16, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int id = lane + i * 32;
          sh.ws.mat[wid][id >> 4][id & 15] *= v_scale;
        }
        __syncwarp();
        wmma::load_matrix_sync(o_frag[kt], &sh.ws.mat[wid][0][0], 16, wmma::mem_row_major);
      }
    }
    for (int idx = threadIdx.x; idx < 256; idx += kThr) {
      const int tok_l = idx >> 4;
      const int col_g = (idx & 15) * 8;
      if (tok_l < l_ext) {
        *reinterpret_cast<uint4*>(&s_k[tok_l][col_g]) = __ldg(
            reinterpret_cast<const uint4*>(
                k_ext + static_cast<int64_t>(q_start + tok_l) * k_s0 + kv_h * k_s1 + col_g));
        *reinterpret_cast<uint4*>(&s_v[tok_l][col_g]) = __ldg(
            reinterpret_cast<const uint4*>(
                v_ext + static_cast<int64_t>(q_start + tok_l) * v_s0 + kv_h * v_s1 + col_g));
      } else {
        *reinterpret_cast<uint4*>(&s_k[tok_l][col_g]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_v[tok_l][col_g]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();
    if (first) {
      tsuki_wmma_fold_tile<true, kW>(
          q_frag, o_frag, s_k, s_v, sh.ws.mat, sh.ws.p, s_m, s_l, s_a,
          wid, lane, 0, 0, pref_len, l_ext, 0, sm_scale_log2, true, is_causal);
    } else {
      tsuki_wmma_fold_tile<false, kW>(
          q_frag, o_frag, s_k, s_v, sh.ws.mat, sh.ws.p, s_m, s_l, s_a,
          wid, lane, 0, 0, pref_len, l_ext, 0, sm_scale_log2, true, is_causal);
    }
  }
  const float vs_out = (!do_ext && v_scale != 1.0f) ? v_scale : 1.0f;
  if (lane < 16) {
    const float li = s_l[wid][lane];
    m_part[gr_base + lane] = s_m[wid][lane];
    l_part[gr_base + lane] = li;
    s_a[wid][lane] = (li > 0.0f) ? (vs_out / li) : 0.0f;
  }
  __syncwarp();
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    wmma::store_matrix_sync(&sh.ws.mat[wid][0][0], o_frag[kt], 16, wmma::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int id = lane + i * 32;
      const int rr = id >> 4;
      const int cc = id & 15;
      o_part[(gr_base + rr) * 128 + kt * 16 + cc] =
          __float2half_rn(sh.ws.mat[wid][rr][cc] * s_a[wid][rr]);
    }
    __syncwarp();
  }
}

template <bool QO_I64>
__global__ __launch_bounds__(128)
void tsuki_verify_mqa_wmma_s2_kernel(
    const __half* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    __half* __restrict__ o_ext,
    const void* __restrict__ qo_indptr,
    int64_t o_s0, int64_t o_s1,
    int l_ext_max, int splits) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gr = blockIdx.x * 4 + warp;
  if (gr >= 128) return;
  const int q_start = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[0])
      : static_cast<const int32_t*>(qo_indptr)[0];
  const int q_end = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[1])
      : static_cast<const int32_t*>(qo_indptr)[1];
  const int q_len = q_end - q_start;
  const int l_ext = (q_len < l_ext_max) ? q_len : l_ext_max;
  const int h = gr >> 3;
  const int lp = gr & 7;
  if (lp >= l_ext) return;
  float m_all = kNegInf;
  for (int s = 0; s < splits; ++s) {
    const float ls = l_part[s * 128 + gr];
    const float ms = m_part[s * 128 + gr];
    if (ls > 0.0f && ms > m_all) m_all = ms;
  }
  float l_all = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const float ls = l_part[s * 128 + gr];
    if (ls > 0.0f) {
      const float wt = exp2f(m_part[s * 128 + gr] - m_all) * ls;
      l_all += wt;
      const __half2* hp = reinterpret_cast<const __half2*>(o_part + (s * 128 + gr) * 128);
      const float2 v0 = __half22float2(hp[lane * 2]);
      const float2 v1 = __half22float2(hp[lane * 2 + 1]);
      a0 += wt * v0.x; a1 += wt * v0.y; a2 += wt * v1.x; a3 += wt * v1.y;
    }
  }
  const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  __half2* op = reinterpret_cast<__half2*>(
      o_ext + static_cast<int64_t>(q_start + lp) * o_s0 + h * o_s1);
  op[lane * 2] = __halves2half2(__float2half_rn(a0 * inv), __float2half_rn(a1 * inv));
  op[lane * 2 + 1] = __halves2half2(__float2half_rn(a2 * inv), __float2half_rn(a3 * inv));
}

// Single-launch SM70 WMMA short-extend kernel (bs>=1, max_ext<=256, d=128).
// Eliminates index_select, torch.cat, FP16 bias masks, and Triton fallback
// on short prompts (e.g. M=21..256, prefix=0..4096) for both MQA and GQA.
template <bool KV_FP8, bool IDX_I64, bool QO_I64>
__global__ __launch_bounds__(128)
void tsuki_short_extend_d128_kernel(
    const __half* __restrict__ q_ext,
    const __half* __restrict__ k_ext,
    const __half* __restrict__ v_ext,
    __half* __restrict__ o_ext,
    const void* __restrict__ k_buf,
    const void* __restrict__ v_buf,
    const void* __restrict__ qo_indptr,
    const int32_t* __restrict__ kv_indptr,
    const void* __restrict__ kv_indices,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t o_s0, int64_t o_s1,
    int64_t kb_s0, int64_t kb_s1,
    int64_t vb_s0, int64_t vb_s1,
    int kv_group, int sliding_window,
    float sm_scale_log2, float k_scale, float v_scale, bool is_causal) {
  const int q_tile = blockIdx.x;
  const int q_h = blockIdx.y;
  const int bs_idx = blockIdx.z;
  const int kv_h = q_h / kv_group;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int q_start = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[bs_idx])
      : static_cast<const int32_t*>(qo_indptr)[bs_idx];
  const int q_end = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[bs_idx + 1])
      : static_cast<const int32_t*>(qo_indptr)[bs_idx + 1];
  const int q_len = q_end - q_start;
  const int q_row0 = q_tile * 16;
  if (q_row0 >= q_len) return;
  const int q_valid = (q_len - q_row0 < 16) ? (q_len - q_row0) : 16;
  const int kv_start = kv_indptr[bs_idx];
  const int pref_len = kv_indptr[bs_idx + 1] - kv_start;
  const int total_len = pref_len + q_len;
  const int kv_hi_tile = is_causal
      ? ((pref_len + q_row0 + q_valid) < total_len ? (pref_len + q_row0 + q_valid) : total_len)
      : total_len;
  const int kv_lo_tile = (sliding_window > 0 && (pref_len + q_row0 - sliding_window) > 0)
      ? (pref_len + q_row0 - sliding_window)
      : 0;
  const int kv_lo_align = (kv_lo_tile / 16) * 16;

  __shared__ union {
    struct {
      __half k[4][16][kWmmaStr];
      __half v[4][16][kWmmaStr];
    } kv;
    float o[4][16][128];
  } kv_sh;
  __shared__ union {
    __half q[16][kWmmaStr];
    struct {
      float mat[4][16][16];
      __half p[4][16][16];
    } ws;
  } sh;
  __shared__ float s_m[4][16];
  __shared__ float s_l[4][16];
  __shared__ float s_a[4][16];

  for (int idx = threadIdx.x; idx < 16 * 16; idx += 128) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint4 v = (r < q_valid)
        ? __ldg(reinterpret_cast<const uint4*>(
              q_ext + static_cast<int64_t>(q_start + q_row0 + r) * q_s0 + q_h * q_s1) + c8)
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh.q[r][c8 * 8]) = v;
  }
  __syncthreads();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[8];
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    wmma::load_matrix_sync(q_frag[kt], &sh.q[0][kt * 16], kWmmaStr);
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) wmma::fill_fragment(o_frag[kt], 0.0f);
  if (lane < 16) {
    s_m[wid][lane] = kNegInf;
    s_l[wid][lane] = 0.0f;
  }
  __syncwarp();

  const uint8_t* kb_u8 = static_cast<const uint8_t*>(k_buf) + kv_h * kb_s1;
  const uint8_t* vb_u8 = static_cast<const uint8_t*>(v_buf) + kv_h * vb_s1;
  const __half* kb_h = static_cast<const __half*>(k_buf) + kv_h * kb_s1;
  const __half* vb_h = static_cast<const __half*>(v_buf) + kv_h * vb_s1;
  const __half2 ks2 = __float2half2_rn(k_scale);
  const __half2 vs2 = __float2half2_rn(v_scale);
  const bool apply_ks = (k_scale != 1.0f);
  const bool apply_vs = (v_scale != 1.0f);

  bool first = true;
  for (int base = kv_lo_align + wid * 16; base < kv_hi_tile; base += 64) {
    // 32 lanes cooperatively load 16 tokens x 128 dims (8 iters of 8 elems)
#pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
      const int tok_l = idx >> 4;
      const int col_g = (idx & 15) * 8;
      const int g_idx = base + tok_l;
      if (g_idx < kv_hi_tile && g_idx >= kv_lo_tile) {
        if (g_idx < pref_len) {
          const int64_t loc = IDX_I64
              ? static_cast<const int64_t*>(kv_indices)[kv_start + g_idx]
              : static_cast<int64_t>(static_cast<const int32_t*>(kv_indices)[kv_start + g_idx]);
          __half2 kh[4], vh[4];
          if constexpr (KV_FP8) {
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(kb_u8 + loc * kb_s0 + col_g));
            const uint2 vv = __ldg(reinterpret_cast<const uint2*>(vb_u8 + loc * vb_s0 + col_g));
            kh[0] = tsuki_e4m3x2_to_h2(kv.x & 0xffu, (kv.x >> 8) & 0xffu);
            kh[1] = tsuki_e4m3x2_to_h2((kv.x >> 16) & 0xffu, kv.x >> 24);
            kh[2] = tsuki_e4m3x2_to_h2(kv.y & 0xffu, (kv.y >> 8) & 0xffu);
            kh[3] = tsuki_e4m3x2_to_h2((kv.y >> 16) & 0xffu, kv.y >> 24);
            vh[0] = tsuki_e4m3x2_to_h2(vv.x & 0xffu, (vv.x >> 8) & 0xffu);
            vh[1] = tsuki_e4m3x2_to_h2((vv.x >> 16) & 0xffu, vv.x >> 24);
            vh[2] = tsuki_e4m3x2_to_h2(vv.y & 0xffu, (vv.y >> 8) & 0xffu);
            vh[3] = tsuki_e4m3x2_to_h2((vv.y >> 16) & 0xffu, vv.y >> 24);
          } else {
            *reinterpret_cast<uint4*>(kh) = __ldg(reinterpret_cast<const uint4*>(kb_h + loc * kb_s0 + col_g));
            *reinterpret_cast<uint4*>(vh) = __ldg(reinterpret_cast<const uint4*>(vb_h + loc * vb_s0 + col_g));
          }
          if (apply_ks) {
#pragma unroll
            for (int j = 0; j < 4; ++j) kh[j] = __hmul2(kh[j], ks2);
          }
          if (apply_vs) {
#pragma unroll
            for (int j = 0; j < 4; ++j) vh[j] = __hmul2(vh[j], vs2);
          }
          *reinterpret_cast<uint4*>(&kv_sh.kv.k[wid][tok_l][col_g]) = *reinterpret_cast<uint4*>(kh);
          *reinterpret_cast<uint4*>(&kv_sh.kv.v[wid][tok_l][col_g]) = *reinterpret_cast<uint4*>(vh);
        } else {
          const int e = g_idx - pref_len;
          *reinterpret_cast<uint4*>(&kv_sh.kv.k[wid][tok_l][col_g]) = __ldg(
              reinterpret_cast<const uint4*>(k_ext + static_cast<int64_t>(q_start + e) * k_s0 + kv_h * k_s1 + col_g));
          *reinterpret_cast<uint4*>(&kv_sh.kv.v[wid][tok_l][col_g]) = __ldg(
              reinterpret_cast<const uint4*>(v_ext + static_cast<int64_t>(q_start + e) * v_s0 + kv_h * v_s1 + col_g));
        }
      } else {
        *reinterpret_cast<uint4*>(&kv_sh.kv.k[wid][tok_l][col_g]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&kv_sh.kv.v[wid][tok_l][col_g]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncwarp();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
    wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag;
      wmma::load_matrix_sync(k_frag, &kv_sh.kv.k[wid][0][kt * 16], kWmmaStr);
      wmma::mma_sync(s_frag, q_frag[kt], k_frag, s_frag);
    }
    wmma::store_matrix_sync(&sh.ws.mat[wid][0][0], s_frag, 16, wmma::mem_row_major);
    __syncwarp();
    if (lane < 16) {
      const float m_old = first ? kNegInf : s_m[wid][lane];
      float m_new = m_old;
      const int q_pos = pref_len + q_row0 + lane;
      const int hi_c = is_causal ? (q_pos + 1) : total_len;
      const int lo_c = (sliding_window > 0) ? (q_pos - sliding_window) : 0;
      float sc[16];
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int g_c = base + c;
        const bool ok = (lane < q_valid) && (g_c >= lo_c) && (g_c < hi_c) && (g_c < kv_hi_tile);
        const float v = ok ? (sh.ws.mat[wid][lane][c] * sm_scale_log2) : kNegInf;
        sc[c] = v;
        if (v > m_new) m_new = v;
      }
      if (m_new > -1e29f) {
        const float al = (!first && m_old > -1e29f) ? exp2f(m_old - m_new) : 0.0f;
        float ls = first ? 0.0f : (s_l[wid][lane] * al);
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          const float p = (sc[c] > -1e29f) ? exp2f(sc[c] - m_new) : 0.0f;
          ls += p;
          sh.ws.p[wid][lane][c] = __float2half_rn(p);
        }
        s_m[wid][lane] = m_new;
        s_l[wid][lane] = ls;
        s_a[wid][lane] = al;
      } else {
        s_a[wid][lane] = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; ++c) sh.ws.p[wid][lane][c] = __float2half_rn(0.0f);
      }
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag;
    wmma::load_matrix_sync(p_frag, &sh.ws.p[wid][0][0], 16);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      if (!first) {
        wmma::store_matrix_sync(&sh.ws.mat[wid][0][0], o_frag[kt], 16, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int id = lane + i * 32;
          sh.ws.mat[wid][id >> 4][id & 15] *= s_a[wid][id >> 4];
        }
        __syncwarp();
        wmma::load_matrix_sync(o_frag[kt], &sh.ws.mat[wid][0][0], 16, wmma::mem_row_major);
      }
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag;
      wmma::load_matrix_sync(v_frag, &kv_sh.kv.v[wid][0][kt * 16], kWmmaStr);
      wmma::mma_sync(o_frag[kt], p_frag, v_frag, o_frag[kt]);
    }
    first = false;
    __syncwarp();
  }

  __syncthreads();
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    wmma::store_matrix_sync(&sh.ws.mat[wid][0][0], o_frag[kt], 16, wmma::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int id = lane + i * 32;
      const int rr = id >> 4;
      const int cc = id & 15;
      kv_sh.o[wid][rr][kt * 16 + cc] = sh.ws.mat[wid][rr][cc];
    }
    __syncwarp();
  }
  __syncthreads();

  // Each warp merges 4 query rows (wid*4 .. wid*4+3), 1 lane = 4 dims.
  for (int r_loc = wid * 4; r_loc < wid * 4 + 4; ++r_loc) {
    if (r_loc >= q_valid) break;
    float m_all = kNegInf;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (s_l[w][r_loc] > 0.0f && s_m[w][r_loc] > m_all) m_all = s_m[w][r_loc];
    }
    float l_all = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (m_all > -1e29f) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float lw = s_l[w][r_loc];
        if (lw > 0.0f) {
          const float wt = exp2f(s_m[w][r_loc] - m_all);
          l_all += wt * lw;
          const float* sp = &kv_sh.o[w][r_loc][lane * 4];
          a0 += wt * sp[0]; a1 += wt * sp[1]; a2 += wt * sp[2]; a3 += wt * sp[3];
        }
      }
    }
    const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    __half2* op = reinterpret_cast<__half2*>(
        o_ext + static_cast<int64_t>(q_start + q_row0 + r_loc) * o_s0 + q_h * o_s1);
    op[lane * 2] = __halves2half2(__float2half_rn(a0 * inv), __float2half_rn(a1 * inv));
    op[lane * 2 + 1] = __halves2half2(__float2half_rn(a2 * inv), __float2half_rn(a3 * inv));
  }
}

}  // namespace

void tsuki_sm70_verify_mqa_wmma_cuda(
    torch::Tensor q_ext,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor o_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    torch::Tensor o_part,
    torch::Tensor m_part,
    torch::Tensor l_part,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t l_ext,
    int64_t sliding_window,
    bool is_causal,
    int64_t splits) {
  const int device = q_ext.get_device();
  c10::cuda::OptionalCUDAGuard guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const bool idx_i64 = (kv_indices.scalar_type() == at::kLong);
  const bool qo_i64 = (qo_indptr.scalar_type() == at::kLong);
  constexpr float kLog2E = 1.4426950408889634f;
  const float qk_s = static_cast<float>(sm_scale * k_scale) * kLog2E;
  const float sm_s = static_cast<float>(sm_scale) * kLog2E;
  const float v_s = static_cast<float>(v_scale);
  const int h_kv = static_cast<int>(k_ext.size(1));
  const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(h_kv));
  const int threads = (h_kv == 1) ? 256 : 64;
#define TSUKI_LAUNCH_WMMA_S1(II64, QI64, HKV_T)                               \
  tsuki_verify_mqa_wmma_s1_kernel<II64, QI64, HKV_T>                          \
      <<<grid, threads, 0, stream>>>(                                         \
          reinterpret_cast<const __half*>(q_ext.data_ptr<at::Half>()),        \
          reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),        \
          reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),        \
          reinterpret_cast<const uint8_t*>(k_buf.data_ptr()),                 \
          reinterpret_cast<const uint8_t*>(v_buf.data_ptr()),                 \
          qo_indptr.data_ptr(), kv_indptr.data_ptr<int32_t>(), kv_indices.data_ptr(), \
          reinterpret_cast<__half*>(o_part.data_ptr<at::Half>()),             \
          m_part.data_ptr<float>(), l_part.data_ptr<float>(),                 \
          q_ext.stride(0), q_ext.stride(1),                                   \
          k_ext.stride(0), k_ext.stride(1),                                   \
          v_ext.stride(0), v_ext.stride(1),                                   \
          k_buf.stride(0), k_buf.stride(1),                                   \
          v_buf.stride(0), v_buf.stride(1),                                   \
          static_cast<int>(l_ext), static_cast<int>(sliding_window),          \
          static_cast<int>(splits), sm_s, qk_s, v_s, is_causal)
  if (h_kv == 4) {
    if (idx_i64) {
      if (qo_i64) TSUKI_LAUNCH_WMMA_S1(true, true, 4);
      else TSUKI_LAUNCH_WMMA_S1(true, false, 4);
    } else {
      if (qo_i64) TSUKI_LAUNCH_WMMA_S1(false, true, 4);
      else TSUKI_LAUNCH_WMMA_S1(false, false, 4);
    }
  } else if (idx_i64) {
    if (qo_i64) TSUKI_LAUNCH_WMMA_S1(true, true, 1);
    else TSUKI_LAUNCH_WMMA_S1(true, false, 1);
  } else {
    if (qo_i64) TSUKI_LAUNCH_WMMA_S1(false, true, 1);
    else TSUKI_LAUNCH_WMMA_S1(false, false, 1);
  }
#undef TSUKI_LAUNCH_WMMA_S1
  if (qo_i64) {
    tsuki_verify_mqa_wmma_s2_kernel<true><<<32, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(o_part.data_ptr<at::Half>()),
        m_part.data_ptr<float>(), l_part.data_ptr<float>(),
        reinterpret_cast<__half*>(o_ext.data_ptr<at::Half>()),
        qo_indptr.data_ptr(), o_ext.stride(0), o_ext.stride(1),
        static_cast<int>(l_ext), static_cast<int>(splits));
  } else {
    tsuki_verify_mqa_wmma_s2_kernel<false><<<32, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(o_part.data_ptr<at::Half>()),
        m_part.data_ptr<float>(), l_part.data_ptr<float>(),
        reinterpret_cast<__half*>(o_ext.data_ptr<at::Half>()),
        qo_indptr.data_ptr(), o_ext.stride(0), o_ext.stride(1),
        static_cast<int>(l_ext), static_cast<int>(splits));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tsuki_sm70_verify_mqa_d128_cuda(
    torch::Tensor q_ext,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor o_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t l_ext,
    int64_t sliding_window,
    bool is_causal,
    bool kv_fp8) {
  const int bs = static_cast<int>(qo_indptr.size(0) - 1);
  if (bs <= 0 || l_ext <= 0) {
    return;
  }
  const int h_q = static_cast<int>(q_ext.size(1));
  const int h_kv = static_cast<int>(k_ext.size(1));
  const int kv_group = h_q / h_kv;
  const dim3 grid(
      static_cast<unsigned>(bs),
      static_cast<unsigned>(h_q),
      static_cast<unsigned>(l_ext));
  const int device = q_ext.get_device();
  c10::cuda::OptionalCUDAGuard guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const bool has_sw = (sliding_window > 0);
  const bool idx_i64 = (kv_indices.scalar_type() == at::kLong);
  const bool qo_i64 = (qo_indptr.scalar_type() == at::kLong);
  constexpr float kLog2E = 1.4426950408889634f;
  const float qk_s = static_cast<float>(sm_scale * k_scale) * kLog2E;
  const float sm_s = static_cast<float>(sm_scale) * kLog2E;
  const float v_s = static_cast<float>(v_scale);

#define TSUKI_LAUNCH_VMQA(FP8B, SWB, CB, I64B, Q64B)                          \
  tsuki_verify_mqa_d128_coop_kernel<FP8B, SWB, CB, I64B, Q64B>                \
      <<<grid, kThreads, 0, stream>>>(                                        \
          reinterpret_cast<const __half*>(q_ext.data_ptr<at::Half>()),        \
          reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),        \
          reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),        \
          reinterpret_cast<__half*>(o_ext.data_ptr<at::Half>()),              \
          k_buf.data_ptr(), v_buf.data_ptr(),                                 \
          qo_indptr.data_ptr(), kv_indptr.data_ptr<int32_t>(),                \
          kv_indices.data_ptr(),                                              \
          q_ext.stride(0), q_ext.stride(1),                                   \
          k_ext.stride(0), k_ext.stride(1),                                   \
          v_ext.stride(0), v_ext.stride(1),                                   \
          o_ext.stride(0), o_ext.stride(1),                                   \
          k_buf.stride(0), k_buf.stride(1),                                   \
          v_buf.stride(0), v_buf.stride(1),                                   \
          kv_group, static_cast<int>(l_ext),                                  \
          static_cast<int>(sliding_window), qk_s, sm_s, v_s)

#define TSUKI_DISP_I64(FP8B, SWB, CB)                                         \
  if (idx_i64) {                                                              \
    if (qo_i64) { TSUKI_LAUNCH_VMQA(FP8B, SWB, CB, true, true); }             \
    else { TSUKI_LAUNCH_VMQA(FP8B, SWB, CB, true, false); }                   \
  } else {                                                                    \
    if (qo_i64) { TSUKI_LAUNCH_VMQA(FP8B, SWB, CB, false, true); }            \
    else { TSUKI_LAUNCH_VMQA(FP8B, SWB, CB, false, false); }                  \
  }
#define TSUKI_DISP_C(FP8B, SWB)                                               \
  if (is_causal) { TSUKI_DISP_I64(FP8B, SWB, true); }                         \
  else { TSUKI_DISP_I64(FP8B, SWB, false); }
#define TSUKI_DISP_SW(FP8B)                                                   \
  if (has_sw) { TSUKI_DISP_C(FP8B, true); }                                   \
  else { TSUKI_DISP_C(FP8B, false); }

  if (kv_fp8) {
    TSUKI_DISP_SW(true);
  } else {
    TSUKI_DISP_SW(false);
  }

#undef TSUKI_DISP_SW
#undef TSUKI_DISP_C
#undef TSUKI_DISP_I64
#undef TSUKI_LAUNCH_VMQA
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tsuki_sm70_short_extend_d128_cuda(
    torch::Tensor q_ext,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor o_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t max_len_extend,
    int64_t sliding_window,
    bool is_causal,
    bool kv_fp8) {
  const int bs = static_cast<int>(qo_indptr.size(0) - 1);
  if (bs <= 0 || max_len_extend <= 0) return;
  const int h_q = static_cast<int>(q_ext.size(1));
  const int h_kv = static_cast<int>(k_ext.size(1));
  const int kv_group = h_q / h_kv;
  const dim3 grid(
      static_cast<unsigned>((max_len_extend + 15) / 16),
      static_cast<unsigned>(h_q),
      static_cast<unsigned>(bs));
  const int device = q_ext.get_device();
  c10::cuda::OptionalCUDAGuard guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const bool idx_i64 = (kv_indices.scalar_type() == at::kLong);
  const bool qo_i64 = (qo_indptr.scalar_type() == at::kLong);
  constexpr float kLog2E = 1.4426950408889634f;
  const float sm_s = static_cast<float>(sm_scale) * kLog2E;
  const float k_s = static_cast<float>(k_scale);
  const float v_s = static_cast<float>(v_scale);
#define TSUKI_L_SEXT(FP8B, I64B, Q64B)                                        \
  tsuki_short_extend_d128_kernel<FP8B, I64B, Q64B><<<grid, 128, 0, stream>>>( \
      reinterpret_cast<const __half*>(q_ext.data_ptr<at::Half>()),            \
      reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),            \
      reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),            \
      reinterpret_cast<__half*>(o_ext.data_ptr<at::Half>()),                  \
      k_buf.data_ptr(), v_buf.data_ptr(),                                     \
      qo_indptr.data_ptr(), kv_indptr.data_ptr<int32_t>(), kv_indices.data_ptr(), \
      q_ext.stride(0), q_ext.stride(1), k_ext.stride(0), k_ext.stride(1),     \
      v_ext.stride(0), v_ext.stride(1), o_ext.stride(0), o_ext.stride(1),     \
      k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),     \
      kv_group, static_cast<int>(sliding_window), sm_s, k_s, v_s, is_causal)
  if (kv_fp8) {
    if (idx_i64) { if (qo_i64) TSUKI_L_SEXT(true, true, true); else TSUKI_L_SEXT(true, true, false); }
    else { if (qo_i64) TSUKI_L_SEXT(true, false, true); else TSUKI_L_SEXT(true, false, false); }
  } else {
    if (idx_i64) { if (qo_i64) TSUKI_L_SEXT(false, true, true); else TSUKI_L_SEXT(false, true, false); }
    else { if (qo_i64) TSUKI_L_SEXT(false, false, true); else TSUKI_L_SEXT(false, false, false); }
  }
#undef TSUKI_L_SEXT
  C10_CUDA_KERNEL_LAUNCH_CHECK();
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
                    "tsuki_sm70_verify_mqa_d128_cuda",
                    "tsuki_sm70_verify_mqa_wmma_cuda",
                    "tsuki_sm70_short_extend_d128_cuda",
                ],
                extra_cuda_cflags=["-O3", "-arch=sm_70", "--use_fast_math"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception as exc:
        logger.warning("tsuki SM70 verify MQA build failed: %s", exc)
        return None
    return _loaded_ext


def warmup_tsuki_sm70_verify_mqa() -> bool:
    ext = _ext_or_none()
    if ext is None:
        return False
    _get_wmma_ws(torch.device("cuda", torch.cuda.current_device()))
    return True


def _get_wmma_ws(device: torch.device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _wmma_ws.get(idx)
    if ws is None:
        ws = (
            torch.empty(
                (_WMMA_MAX_SPLITS, 128, 128), dtype=torch.float16, device=device
            ),
            torch.empty((_WMMA_MAX_SPLITS, 128), dtype=torch.float32, device=device),
            torch.empty((_WMMA_MAX_SPLITS, 128), dtype=torch.float32, device=device),
        )
        _wmma_ws[idx] = ws
    return ws


def try_tsuki_sm70_verify_mqa(
    q_ext: torch.Tensor,
    k_ext: torch.Tensor,
    v_ext: torch.Tensor,
    o_ext: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    max_len_extend: int,
    sliding_window_size: int = -1,
    is_causal: bool = True,
    logit_cap: float = 0.0,
    sinks: Optional[torch.Tensor] = None,
    custom_mask: Optional[torch.Tensor] = None,
    xai_temperature_len: int = -1,
) -> bool:
    if sinks is not None or (logit_cap and logit_cap > 0) or (xai_temperature_len > 0):
        return False
    if not is_causal and custom_mask is not None:
        return False
    if (
        q_ext.ndim != 3
        or k_ext.ndim != 3
        or v_ext.ndim != 3
        or o_ext.ndim != 3
        or k_buf.ndim != 3
        or v_buf.ndim != 3
    ):
        return False
    if (
        q_ext.shape[2] != 128
        or k_ext.shape[2] != 128
        or v_ext.shape[2] != 128
        or k_buf.shape[2] != 128
        or v_buf.shape[2] != 128
    ):
        return False
    if (
        q_ext.dtype is not torch.float16
        or k_ext.dtype is not torch.float16
        or v_ext.dtype is not torch.float16
        or o_ext.dtype is not torch.float16
    ):
        return False
    if (
        q_ext.stride(2) != 1
        or k_ext.stride(2) != 1
        or v_ext.stride(2) != 1
        or o_ext.stride(2) != 1
        or k_buf.stride(2) != 1
        or v_buf.stride(2) != 1
        or (
            (q_ext.data_ptr() | k_ext.data_ptr() | v_ext.data_ptr() | o_ext.data_ptr())
            & 3
        )
        != 0
        or ((k_buf.data_ptr() | v_buf.data_ptr()) & 3) != 0
        or (
            (
                q_ext.stride(0)
                | q_ext.stride(1)
                | k_ext.stride(0)
                | k_ext.stride(1)
                | v_ext.stride(0)
                | v_ext.stride(1)
                | o_ext.stride(0)
                | o_ext.stride(1)
            )
            & 1
        )
        != 0
        or ((k_buf.stride(0) | k_buf.stride(1) | v_buf.stride(0) | v_buf.stride(1)) & 3)
        != 0
    ):
        return False
    bs = qo_indptr.shape[0] - 1
    if bs <= 0 or kv_indices.dtype not in (torch.int64, torch.int32):
        return False
    avg_prefix = kv_indices.shape[0] / bs
    fp8_t = getattr(torch, "float8_e4m3fn", None)
    kv_fp8 = k_buf.dtype is torch.uint8 or (fp8_t is not None and k_buf.dtype is fp8_t)
    if kv_fp8:
        if v_buf.dtype != k_buf.dtype:
            return False
    elif k_buf.dtype is not torch.float16 or v_buf.dtype is not torch.float16:
        return False
    if qo_indptr.dtype not in (torch.int32, torch.int64) or kv_indptr.dtype is not torch.int32:
        return False
    ext = _ext_or_none()
    if ext is None:
        return False
    if (
        (avg_prefix > _COOP_PREFIX_CAP or kv_indices.shape[0] > _COOP_PREFIX_CAP)
        and bs == 1
        and kv_fp8
        and q_ext.shape[1] == 16
        and k_ext.shape[1] in (1, 4)
        and v_ext.shape[1] == k_ext.shape[1]
        and 1 <= max_len_extend <= 8
        and (sliding_window_size <= 0 or sliding_window_size >= max_len_extend)
        and ((q_ext.data_ptr() | k_ext.data_ptr() | v_ext.data_ptr() | o_ext.data_ptr()) & 15) == 0
        and ((q_ext.stride(0) | q_ext.stride(1) | k_ext.stride(0) | k_ext.stride(1) | v_ext.stride(0) | v_ext.stride(1)) & 7) == 0
        and ((k_buf.stride(0) | k_buf.stride(1) | v_buf.stride(0) | v_buf.stride(1)) & 7) == 0
        and ((k_buf.data_ptr() | v_buf.data_ptr()) & 7) == 0
    ):
        splits = (
            (20 if k_ext.shape[1] == 4 else 48)
            if (0 < sliding_window_size <= 2048 or avg_prefix <= 1536)
            else (32 if k_ext.shape[1] == 4 else 64)
        )
        idx = q_ext.device.index if q_ext.device.index is not None else torch.cuda.current_device()
        ws = _wmma_ws.get(idx)
        if ws is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            ws = _get_wmma_ws(q_ext.device)
        o_part, m_part, l_part = ws
        ext.tsuki_sm70_verify_mqa_wmma_cuda(
            q_ext,
            k_ext,
            v_ext,
            o_ext,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            o_part,
            m_part,
            l_part,
            float(sm_scale),
            float(k_scale),
            float(v_scale),
            int(max_len_extend),
            int(sliding_window_size),
            bool(is_causal),
            int(splits),
        )
        return True
    if avg_prefix > _COOP_PREFIX_CAP:
        return False
    ext.tsuki_sm70_verify_mqa_d128_cuda(
        q_ext,
        k_ext,
        v_ext,
        o_ext,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        float(sm_scale),
        float(k_scale),
        float(v_scale),
        int(max_len_extend),
        int(sliding_window_size),
        bool(is_causal),
        bool(kv_fp8),
    )
    return True


def try_tsuki_sm70_short_extend(
    q_ext: torch.Tensor,
    k_ext: torch.Tensor,
    v_ext: torch.Tensor,
    o_ext: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    max_len_extend: int,
    sliding_window_size: int = -1,
    is_causal: bool = True,
    logit_cap: float = 0.0,
    sinks: Optional[torch.Tensor] = None,
    custom_mask: Optional[torch.Tensor] = None,
    xai_temperature_len: int = -1,
) -> bool:
    if (
        sinks is not None
        or (logit_cap and logit_cap > 0)
        or (xai_temperature_len > 0)
        or custom_mask is not None
    ):
        return False
    if not (1 <= max_len_extend <= 256):
        return False
    if (
        q_ext.ndim != 3
        or k_ext.ndim != 3
        or v_ext.ndim != 3
        or o_ext.ndim != 3
        or k_buf.ndim != 3
        or v_buf.ndim != 3
        or q_ext.shape[2] != 128
        or k_ext.shape[2] != 128
        or v_ext.shape[2] != 128
        or k_buf.shape[2] != 128
        or v_buf.shape[2] != 128
        or q_ext.dtype is not torch.float16
        or k_ext.dtype is not torch.float16
        or v_ext.dtype is not torch.float16
        or o_ext.dtype is not torch.float16
    ):
        return False
    if (
        q_ext.stride(2) != 1
        or k_ext.stride(2) != 1
        or v_ext.stride(2) != 1
        or o_ext.stride(2) != 1
        or k_buf.stride(2) != 1
        or v_buf.stride(2) != 1
        or q_ext.shape[0] != k_ext.shape[0]
        or q_ext.shape[0] != v_ext.shape[0]
        or q_ext.shape[0] != o_ext.shape[0]
        or q_ext.shape[1] != o_ext.shape[1]
        or k_ext.shape[1] != v_ext.shape[1]
        or q_ext.shape[1] % k_ext.shape[1] != 0
        or k_buf.shape[1] != k_ext.shape[1]
        or v_buf.shape[1] != v_ext.shape[1]
        or not q_ext.is_cuda
        or not qo_indptr.is_contiguous()
        or not kv_indptr.is_contiguous()
        or not kv_indices.is_contiguous()
        or ((q_ext.data_ptr() | k_ext.data_ptr() | v_ext.data_ptr() | o_ext.data_ptr()) & 15) != 0
        or ((q_ext.stride(0) | q_ext.stride(1) | k_ext.stride(0) | k_ext.stride(1) | v_ext.stride(0) | v_ext.stride(1)) & 7) != 0
        or ((o_ext.stride(0) | o_ext.stride(1)) & 1) != 0
        or ((k_buf.stride(0) | k_buf.stride(1) | v_buf.stride(0) | v_buf.stride(1)) & 7) != 0
        or ((k_buf.data_ptr() | v_buf.data_ptr()) & 7) != 0
    ):
        return False
    bs = qo_indptr.shape[0] - 1
    if bs <= 0 or kv_indptr.shape[0] != qo_indptr.shape[0] or kv_indices.dtype not in (torch.int64, torch.int32):
        return False
    if kv_indices.shape[0] > 4096 * bs:
        return False
    fp8_t = getattr(torch, "float8_e4m3fn", None)
    kv_fp8 = k_buf.dtype is torch.uint8 or (fp8_t is not None and k_buf.dtype is fp8_t)
    if kv_fp8:
        if v_buf.dtype != k_buf.dtype:
            return False
    elif (
        k_buf.dtype is not torch.float16
        or v_buf.dtype is not torch.float16
        or ((k_buf.data_ptr() | v_buf.data_ptr()) & 15) != 0
    ):
        return False
    if qo_indptr.dtype not in (torch.int32, torch.int64) or kv_indptr.dtype is not torch.int32:
        return False
    ext = _ext_or_none()
    if ext is None:
        return False
    ext.tsuki_sm70_short_extend_d128_cuda(
        q_ext,
        k_ext,
        v_ext,
        o_ext,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        float(sm_scale),
        float(k_scale),
        float(v_scale),
        int(max_len_extend),
        int(sliding_window_size),
        bool(is_causal),
        bool(kv_fp8),
    )
    return True


__all__ = [
    "try_tsuki_sm70_short_extend",
    "try_tsuki_sm70_verify_mqa",
    "warmup_tsuki_sm70_verify_mqa",
]
