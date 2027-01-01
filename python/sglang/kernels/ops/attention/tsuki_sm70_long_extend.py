# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""SM70 (Tesla V100) CUDA FlashAttention-2 prefix kernel for FP8 E4M3FN KV (D=128, GQA=16).

Accelerates long-context full-attention prefill in ``sm70_mqa_prefill`` by
replacing the ``index_select`` + FP8->FP16 cast + CUTLASS
``_scaled_dot_product_efficient_attention`` prefix call (~34-39 TFLOPS on V100)
with a native Volta ``mma.sync.aligned.m8n8k4`` GQA-16 kernel (~56.5 TFLOPS at
64K prefix, 1.57x faster than CUTLASS with zero register spills):

* Reads ``float8_e4m3fn`` KV cache directly from paged slots via ``__ldcs``
  (zero ``index_select`` / FP16 materialization buffers).
* Exact IEEE 754 FP8 E4M3FN -> FP16 decode in registers (maps ``0x7F``/``0xFF``
  to quiet NaN, preserves normals, subnormals, and signed zeros).
* ``m8n8k4.row.col`` for ``QK^T`` and ``m8n8k4.row.row`` for ``PV`` with
  zero-bank-conflict XOR-swizzled shared memory (no ``V`` transpose).
* ``PRELOAD_PV`` overlaps next-tile KV global loads with current-tile ``PV``.
* Tile-aligned Split-K (1/2/4) eliminates tail-wave loss and improves L2
  residency, fused with the causal self-attention LSE merge in one kernel.
"""

from __future__ import annotations

import fcntl
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXT_NAME = "tsukinokan_sm70_long_extend_v1"
_MAX_SPLIT_K = 4
_loaded_ext = None
_build_failed = False
_ws_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

_CPP_SOURCES = r"""
void tsuki_sm70_fp8_prefix_d128_g16_cuda(
    torch::Tensor q,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor kv_indices,
    torch::Tensor o_part,
    torch::Tensor lse_part,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t prefix_len,
    int64_t split_k,
    bool use_lds128);

void tsuki_sm70_merge_splits_and_self_cuda(
    torch::Tensor o_part,
    torch::Tensor lse_part,
    torch::Tensor o_self,
    torch::Tensor lse_self,
    torch::Tensor out,
    int64_t split_k);
"""

_CUDA_SOURCES = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

__device__ __forceinline__ void mma_m8n8k4_rc(
    float d[8], const uint32_t a[2], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_m8n8k4_rr(
    float d[8], const uint32_t a[2], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

// Exact IEEE 754 FP8 E4M3FN -> half2 (preserves normals, subnormals, signed zero, and NaN 0x7F/0xFF).
__device__ __forceinline__ __half2 e4m3x2_to_h2_exact(uint32_t b0, uint32_t b1) {
  const uint32_t m0 = b0 & 0x7Fu;
  const uint32_t m1 = b1 & 0x7Fu;
  const uint32_t u0 = ((b0 & 0x80u) << 8) | ((m0 == 0x7Fu) ? 0x7E00u : (m0 << 7));
  const uint32_t u1 = ((b1 & 0x80u) << 8) | ((m1 == 0x7Fu) ? 0x7E00u : (m1 << 7));
  const uint32_t packed = u0 | (u1 << 16);
  const __half2 lift = __halves2half2(__ushort_as_half(0x5C00u), __ushort_as_half(0x5C00u));
  return __hmul2(*reinterpret_cast<const __half2*>(&packed), lift);
}

__device__ __forceinline__ void e4m3x4_to_h2x2_exact(
    uint32_t w, __half2& o0, __half2& o1) {
  o0 = e4m3x2_to_h2_exact(w & 0xFFu, (w >> 8) & 0xFFu);
  o1 = e4m3x2_to_h2_exact((w >> 16) & 0xFFu, (w >> 24) & 0xFFu);
}

__device__ __forceinline__ float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ int swiz_qk_u2(int row, int col_u2) {
  return col_u2 ^ ((row & 3) | (((row >> 4) & 3) << 2));
}

__device__ __forceinline__ int swiz_qk_u4(int row, int col_u4) {
  return col_u4 ^ ((row & 3) | (((row >> 4) & 1) << 2));
}

__device__ __forceinline__ int swiz_v_u2(int row, int col_u2) {
  return (col_u2 ^ ((row & 3) << 1)) ^ ((col_u2 >> 4) & 1);
}

template <bool QK_LDS128>
__global__ __launch_bounds__(256, 1)
void fa_sm70_bm128_g16_fp8_prefix_kernel(
    const __half* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_buf,
    const uint8_t* __restrict__ v_buf,
    const int32_t* __restrict__ kv_idx,
    __half* __restrict__ o_part,   // [split_k, q_len, hq, 128]
    float* __restrict__ lse_part,  // [split_k, hq, q_len]
    int q_len, int prefix_len, int hq, int hkv, int split_k,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t o_s0, int64_t o_s1,
    float sm_scale_log2,
    float v_scale) {
  constexpr int D = 128;
  constexpr int GQA = 16;
  constexpr int BN = 64;
  constexpr int kThreads = 256;
  constexpr int BM = 128;
  constexpr int kBmTok = 8;
  constexpr int kNTilesS = 2;
  constexpr int kNTilesO = 4;
  constexpr int kPStr = BN + 8;
  constexpr int kLoads = 2;

  extern __shared__ uint8_t smem_raw[];
  __half* s_q = reinterpret_cast<__half*>(smem_raw);
  __half* s_k = s_q + BM * D;
  __half* s_v = s_k + BN * D;
  __half* s_p = s_v + BN * D;

  const int bid_m = blockIdx.x;
  const int sp = blockIdx.y;
  const int kvh = blockIdx.z;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int t = lane & 3;
  const int qp = (lane >> 2) & 3;
  const int h = lane >> 4;
  const int tid8 = t + (h << 2);
  const int r0 = (t & 1) + (h << 2);
  const int r1 = r0 + 2;
  const int c0 = (t & 2);
  const int c1 = c0 + 4;
  const int q_base_tok = bid_m * kBmTok;
  const int q_base_h = kvh * GQA;

  const int total_tiles = (prefix_len + BN - 1) / BN;
  const int tiles_per_sp = (total_tiles + split_k - 1) / split_k;
  const int tile_start = sp * tiles_per_sp;
  const int tile_end = min(tile_start + tiles_per_sp, total_tiles);
  if (tile_start >= tile_end) {
    // Emit -inf LSE so the merge kernel safely skips empty tail splits.
    const int warp_m = wid * 16;
    if (qp == 0 && (t & 2) == 0) {
      float* l_base = lse_part + (int64_t)sp * hq * q_len;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int row0 = warp_m + mt * 8 + r0;
        const int row1 = warp_m + mt * 8 + r1;
        const int tok0 = q_base_tok + (row0 / GQA), qh0 = q_base_h + (row0 % GQA);
        const int tok1 = q_base_tok + (row1 / GQA), qh1 = q_base_h + (row1 % GQA);
        if (tok0 < q_len) l_base[(int64_t)qh0 * q_len + tok0] = -1e30f;
        if (tok1 < q_len) l_base[(int64_t)qh1 * q_len + tok1] = -1e30f;
      }
    }
    return;
  }

  {
    constexpr int kVecs = BM * (D / 8);
    for (int i = tid; i < kVecs; i += kThreads) {
      const int row = i >> 4;
      const int col8 = (i & 15) << 3;
      const int tok = q_base_tok + (row / GQA);
      const int qh = q_base_h + (row % GQA);
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      if (tok < q_len) {
        qv = *reinterpret_cast<const uint4*>(q_ptr + (int64_t)tok * q_s0 + qh * q_s1 + col8);
      }
      if constexpr (QK_LDS128) {
        *reinterpret_cast<uint4*>(s_q + row * D + (swiz_qk_u4(row, col8 >> 3) << 3)) = qv;
      } else {
        const int u2 = col8 >> 2;
        *reinterpret_cast<uint2*>(s_q + row * D + (swiz_qk_u2(row, u2) << 2)) = make_uint2(qv.x, qv.y);
        *reinterpret_cast<uint2*>(s_q + row * D + (swiz_qk_u2(row, u2 + 1) << 2)) = make_uint2(qv.z, qv.w);
      }
    }
  }

  const uint8_t* kb = k_buf + kvh * k_s1;
  const uint8_t* vb = v_buf + kvh * v_s1;

  auto issue_load = [&](int base_n, uint4 kr[kLoads], uint4 vr[kLoads]) {
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int idx = j * kThreads + tid;
      const int row = idx >> 3;
      const int col16 = (idx & 7) << 4;
      const int gn = base_n + row;
      if (gn < prefix_len) {
        const int64_t slot = static_cast<int64_t>(__ldg(kv_idx + gn));
        kr[j] = __ldcs(reinterpret_cast<const uint4*>(kb + slot * k_s0 + col16));
        vr[j] = __ldcs(reinterpret_cast<const uint4*>(vb + slot * v_s0 + col16));
      } else {
        kr[j] = make_uint4(0u, 0u, 0u, 0u);
        vr[j] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto store_kv = [&](const uint4 kr[kLoads], const uint4 vr[kLoads]) {
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const int idx = j * kThreads + tid;
      const int row = idx >> 3;
      const int col16 = (idx & 7) << 4;
      __half2 kh[8], vh[8];
      e4m3x4_to_h2x2_exact(kr[j].x, kh[0], kh[1]);
      e4m3x4_to_h2x2_exact(kr[j].y, kh[2], kh[3]);
      e4m3x4_to_h2x2_exact(kr[j].z, kh[4], kh[5]);
      e4m3x4_to_h2x2_exact(kr[j].w, kh[6], kh[7]);
      e4m3x4_to_h2x2_exact(vr[j].x, vh[0], vh[1]);
      e4m3x4_to_h2x2_exact(vr[j].y, vh[2], vh[3]);
      e4m3x4_to_h2x2_exact(vr[j].z, vh[4], vh[5]);
      e4m3x4_to_h2x2_exact(vr[j].w, vh[6], vh[7]);
      if constexpr (QK_LDS128) {
        const int u4 = col16 >> 3;
        *reinterpret_cast<uint4*>(s_k + row * D + (swiz_qk_u4(row, u4 + 0) << 3)) = *reinterpret_cast<uint4*>(&kh[0]);
        *reinterpret_cast<uint4*>(s_k + row * D + (swiz_qk_u4(row, u4 + 1) << 3)) = *reinterpret_cast<uint4*>(&kh[4]);
      } else {
        const uint2* kh2 = reinterpret_cast<const uint2*>(kh);
        const int u2 = col16 >> 2;
#pragma unroll
        for (int p = 0; p < 4; ++p)
          *reinterpret_cast<uint2*>(s_k + row * D + (swiz_qk_u2(row, u2 + p) << 2)) = kh2[p];
      }
      const uint2* vh2 = reinterpret_cast<const uint2*>(vh);
      const int u2 = col16 >> 2;
#pragma unroll
      for (int p = 0; p < 4; ++p)
        *reinterpret_cast<uint2*>(s_v + row * D + (swiz_v_u2(row, u2 + p) << 2)) = vh2[p];
    }
  };

  float o_acc[2][kNTilesO][8];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNTilesO; ++nt)
#pragma unroll
      for (int e = 0; e < 8; ++e) o_acc[mt][nt][e] = 0.0f;

  float m_st[2][2] = {{-1e30f, -1e30f}, {-1e30f, -1e30f}};
  float l_st[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

  uint4 kr_n[kLoads], vr_n[kLoads];
  issue_load(tile_start * BN, kr_n, vr_n);
  store_kv(kr_n, vr_n);
  __syncthreads();

  const int warp_m = wid * 16;
  const int qp_n_s = qp * 16;
  const int qp_d_o = qp * 32;

  for (int tile = tile_start; tile < tile_end; ++tile) {
    const int base_n = tile * BN;
    float s_acc[2][kNTilesS][8];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNTilesS; ++nt)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[mt][nt][e] = 0.0f;

    if constexpr (QK_LDS128) {
#pragma unroll
      for (int k0 = 0; k0 < D; k0 += 8) {
        const int u4 = k0 >> 3;
        uint4 av[2], bv[2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int qr = warp_m + mt * 8 + tid8;
          av[mt] = *reinterpret_cast<const uint4*>(s_q + qr * D + (swiz_qk_u4(qr, u4) << 3));
        }
#pragma unroll
        for (int nt = 0; nt < kNTilesS; ++nt) {
          const int kr = qp_n_s + nt * 8 + tid8;
          bv[nt] = *reinterpret_cast<const uint4*>(s_k + kr * D + (swiz_qk_u4(kr, u4) << 3));
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const uint32_t a0[2] = {av[mt].x, av[mt].y};
          const uint32_t a1[2] = {av[mt].z, av[mt].w};
#pragma unroll
          for (int nt = 0; nt < kNTilesS; ++nt) {
            const uint32_t b0[2] = {bv[nt].x, bv[nt].y};
            const uint32_t b1[2] = {bv[nt].z, bv[nt].w};
            mma_m8n8k4_rc(s_acc[mt][nt], a0, b0);
            mma_m8n8k4_rc(s_acc[mt][nt], a1, b1);
          }
        }
      }
    } else {
#pragma unroll
      for (int k0 = 0; k0 < D; k0 += 4) {
        uint32_t a[2][2], b[2][2];
        const int ku = k0 >> 2;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int qr = warp_m + mt * 8 + tid8;
          const uint2 av = *reinterpret_cast<const uint2*>(s_q + qr * D + (swiz_qk_u2(qr, ku) << 2));
          a[mt][0] = av.x; a[mt][1] = av.y;
        }
#pragma unroll
        for (int nt = 0; nt < kNTilesS; ++nt) {
          const int kr = qp_n_s + nt * 8 + tid8;
          const uint2 bv = *reinterpret_cast<const uint2*>(s_k + kr * D + (swiz_qk_u2(kr, ku) << 2));
          b[nt][0] = bv.x; b[nt][1] = bv.y;
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < kNTilesS; ++nt)
            mma_m8n8k4_rc(s_acc[mt][nt], a[mt], b[nt]);
      }
    }

    if (base_n + BN > prefix_len) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNTilesS; ++nt) {
          const int cb = base_n + qp_n_s + nt * 8;
          if (cb + c0 >= prefix_len) { s_acc[mt][nt][0] = -1e30f; s_acc[mt][nt][2] = -1e30f; }
          if (cb + c0 + 1 >= prefix_len) { s_acc[mt][nt][1] = -1e30f; s_acc[mt][nt][3] = -1e30f; }
          if (cb + c1 >= prefix_len) { s_acc[mt][nt][4] = -1e30f; s_acc[mt][nt][6] = -1e30f; }
          if (cb + c1 + 1 >= prefix_len) { s_acc[mt][nt][5] = -1e30f; s_acc[mt][nt][7] = -1e30f; }
        }
    }

    float p_scale[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      float mx0 = -1e30f, mx1 = -1e30f;
#pragma unroll
      for (int nt = 0; nt < kNTilesS; ++nt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[mt][nt][e] *= sm_scale_log2;
        mx0 = fmaxf(mx0, fmaxf(fmaxf(s_acc[mt][nt][0], s_acc[mt][nt][1]), fmaxf(s_acc[mt][nt][4], s_acc[mt][nt][5])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(s_acc[mt][nt][2], s_acc[mt][nt][3]), fmaxf(s_acc[mt][nt][6], s_acc[mt][nt][7])));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 4));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 8));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 4));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 8));
      const float nm0 = fmaxf(m_st[mt][0], mx0), nm1 = fmaxf(m_st[mt][1], mx1);
      const float ps0 = fast_exp2(m_st[mt][0] - nm0), ps1 = fast_exp2(m_st[mt][1] - nm1);
      p_scale[mt][0] = ps0; p_scale[mt][1] = ps1;
      m_st[mt][0] = nm0; m_st[mt][1] = nm1;
      float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
      for (int nt = 0; nt < kNTilesS; ++nt) {
        const float p0 = fast_exp2(s_acc[mt][nt][0] - nm0), p1 = fast_exp2(s_acc[mt][nt][1] - nm0);
        const float p2 = fast_exp2(s_acc[mt][nt][2] - nm1), p3 = fast_exp2(s_acc[mt][nt][3] - nm1);
        const float p4 = fast_exp2(s_acc[mt][nt][4] - nm0), p5 = fast_exp2(s_acc[mt][nt][5] - nm0);
        const float p6 = fast_exp2(s_acc[mt][nt][6] - nm1), p7 = fast_exp2(s_acc[mt][nt][7] - nm1);
        sum0 += (p0 + p1) + (p4 + p5); sum1 += (p2 + p3) + (p6 + p7);
        const int pr0 = warp_m + mt * 8 + r0, pr1 = warp_m + mt * 8 + r1;
        const int pc0 = qp_n_s + nt * 8 + c0, pc1 = qp_n_s + nt * 8 + c1;
        *reinterpret_cast<__half2*>(s_p + pr0 * kPStr + pc0) = __floats2half2_rn(p0, p1);
        *reinterpret_cast<__half2*>(s_p + pr0 * kPStr + pc1) = __floats2half2_rn(p4, p5);
        *reinterpret_cast<__half2*>(s_p + pr1 * kPStr + pc0) = __floats2half2_rn(p2, p3);
        *reinterpret_cast<__half2*>(s_p + pr1 * kPStr + pc1) = __floats2half2_rn(p6, p7);
      }
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 4);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
      l_st[mt][0] = l_st[mt][0] * ps0 + sum0;
      l_st[mt][1] = l_st[mt][1] * ps1 + sum1;
    }

    if (tile + 1 < tile_end) {
      issue_load((tile + 1) * BN, kr_n, vr_n);
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const float ps0 = p_scale[mt][0], ps1 = p_scale[mt][1];
#pragma unroll
      for (int nt = 0; nt < kNTilesO; ++nt) {
        o_acc[mt][nt][0] *= ps0; o_acc[mt][nt][1] *= ps0;
        o_acc[mt][nt][4] *= ps0; o_acc[mt][nt][5] *= ps0;
        o_acc[mt][nt][2] *= ps1; o_acc[mt][nt][3] *= ps1;
        o_acc[mt][nt][6] *= ps1; o_acc[mt][nt][7] *= ps1;
      }
    }
    __syncwarp();

#pragma unroll
    for (int n0 = 0; n0 < BN; n0 += 4) {
      uint32_t a[2][2], b[4][2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const uint2 av = *reinterpret_cast<const uint2*>(s_p + (warp_m + mt * 8 + tid8) * kPStr + n0);
        a[mt][0] = av.x; a[mt][1] = av.y;
      }
      const int vr = n0 + t;
#pragma unroll
      for (int nt = 0; nt < kNTilesO; ++nt) {
        const int col = qp_d_o + nt * 8 + h * 4;
        const uint2 bv = *reinterpret_cast<const uint2*>(s_v + vr * D + (swiz_v_u2(vr, col >> 2) << 2));
        b[nt][0] = bv.x; b[nt][1] = bv.y;
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNTilesO; ++nt)
          mma_m8n8k4_rr(o_acc[mt][nt], a[mt], b[nt]);
    }

    if (tile + 1 < tile_end) {
      __syncthreads();
      store_kv(kr_n, vr_n);
      __syncthreads();
    }
  }

  constexpr float kLn2 = 0.6931471805599453f;
  __half* o_base = o_part + (int64_t)sp * q_len * o_s0;
  float* l_base = lse_part + (int64_t)sp * hq * q_len;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const float inv0 = (l_st[mt][0] > 0.0f) ? (v_scale / l_st[mt][0]) : 0.0f;
    const float inv1 = (l_st[mt][1] > 0.0f) ? (v_scale / l_st[mt][1]) : 0.0f;
    const int row0 = warp_m + mt * 8 + r0, row1 = warp_m + mt * 8 + r1;
    const int tok0 = q_base_tok + (row0 / GQA), qh0 = q_base_h + (row0 % GQA);
    const int tok1 = q_base_tok + (row1 / GQA), qh1 = q_base_h + (row1 % GQA);
    if (tok0 < q_len) {
#pragma unroll
      for (int nt = 0; nt < kNTilesO; ++nt) {
        *reinterpret_cast<__half2*>(o_base + (int64_t)tok0 * o_s0 + qh0 * o_s1 + qp_d_o + nt * 8 + c0) =
            __floats2half2_rn(o_acc[mt][nt][0] * inv0, o_acc[mt][nt][1] * inv0);
        *reinterpret_cast<__half2*>(o_base + (int64_t)tok0 * o_s0 + qh0 * o_s1 + qp_d_o + nt * 8 + c1) =
            __floats2half2_rn(o_acc[mt][nt][4] * inv0, o_acc[mt][nt][5] * inv0);
      }
      if (qp == 0 && (t & 2) == 0)
        l_base[(int64_t)qh0 * q_len + tok0] = (l_st[mt][0] > 0.0f) ? ((m_st[mt][0] + log2f(l_st[mt][0])) * kLn2) : -1e30f;
    }
    if (tok1 < q_len) {
#pragma unroll
      for (int nt = 0; nt < kNTilesO; ++nt) {
        *reinterpret_cast<__half2*>(o_base + (int64_t)tok1 * o_s0 + qh1 * o_s1 + qp_d_o + nt * 8 + c0) =
            __floats2half2_rn(o_acc[mt][nt][2] * inv1, o_acc[mt][nt][3] * inv1);
        *reinterpret_cast<__half2*>(o_base + (int64_t)tok1 * o_s0 + qh1 * o_s1 + qp_d_o + nt * 8 + c1) =
            __floats2half2_rn(o_acc[mt][nt][6] * inv1, o_acc[mt][nt][7] * inv1);
      }
      if (qp == 0 && (t & 2) == 0)
        l_base[(int64_t)qh1 * q_len + tok1] = (l_st[mt][1] > 0.0f) ? ((m_st[mt][1] + log2f(l_st[mt][1])) * kLn2) : -1e30f;
    }
  }
}

// Fuses split-K prefix reduction with causal self-attention LSE merge.
// o_part: [split_k, q_len, hq, 128], lse_part: [split_k, hq, q_len]
// o_self: [hkv, gqa, q_len, 128],    lse_self: [hkv, gqa, q_len_pad]
// out:    [q_len, hq, 128]
__global__ void merge_splits_and_self_d128_kernel(
    const __half* __restrict__ o_part,
    const float* __restrict__ lse_part,
    const __half* __restrict__ o_self,
    const float* __restrict__ lse_self,
    __half* __restrict__ out,
    int q_len, int hq, int gqa, int split_k,
    int64_t op_s0, int64_t op_s1, int64_t op_s2,
    int64_t os_s0, int64_t os_s1, int64_t os_s2,
    int64_t ls_s0, int64_t ls_s1, int64_t ls_s2,
    int64_t out_s0, int64_t out_s1) {
  // 1 warp handles 1 (tok, head) row (32 lanes x 4 halfs = 128 dim).
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int total_rows = q_len * hq;
  if (row >= total_rows) return;
  const int lane = threadIdx.x & 31;
  const int tok = row / hq;
  const int qh = row % hq;
  const int kvh = qh / gqa;
  const int gh = qh % gqa;

  float lp[4];
  float m = lse_self[kvh * ls_s0 + gh * ls_s1 + tok * ls_s2];
  for (int s = 0; s < split_k; ++s) {
    lp[s] = lse_part[((int64_t)s * hq + qh) * q_len + tok];
    m = fmaxf(m, lp[s]);
  }
  const float ls = lse_self[kvh * ls_s0 + gh * ls_s1 + tok * ls_s2];
  const float ws = expf(ls - m);
  float wsum = ws;
  float wp[4];
  for (int s = 0; s < split_k; ++s) {
    wp[s] = (lp[s] > -1e29f) ? expf(lp[s] - m) : 0.0f;
    wsum += wp[s];
  }
  const float inv = 1.0f / wsum;

  const int d4 = lane * 4;
  const uint2 sv = *reinterpret_cast<const uint2*>(
      o_self + kvh * os_s0 + gh * os_s1 + tok * os_s2 + d4);
  const __half2* sh2 = reinterpret_cast<const __half2*>(&sv);
  const float2 sf0 = __half22float2(sh2[0]);
  const float2 sf1 = __half22float2(sh2[1]);
  float a0 = sf0.x * ws, a1 = sf0.y * ws, a2 = sf1.x * ws, a3 = sf1.y * ws;

  for (int s = 0; s < split_k; ++s) {
    if (wp[s] > 0.0f) {
      const uint2 pv = *reinterpret_cast<const uint2*>(
          o_part + s * op_s0 + tok * op_s1 + qh * op_s2 + d4);
      const __half2* ph2 = reinterpret_cast<const __half2*>(&pv);
      const float2 pf0 = __half22float2(ph2[0]);
      const float2 pf1 = __half22float2(ph2[1]);
      a0 += pf0.x * wp[s]; a1 += pf0.y * wp[s];
      a2 += pf1.x * wp[s]; a3 += pf1.y * wp[s];
    }
  }
  __half2 oh[2];
  oh[0] = __floats2half2_rn(a0 * inv, a1 * inv);
  oh[1] = __floats2half2_rn(a2 * inv, a3 * inv);
  *reinterpret_cast<uint2*>(out + (int64_t)tok * out_s0 + qh * out_s1 + d4) =
      *reinterpret_cast<const uint2*>(oh);
}

} // namespace

void tsuki_sm70_fp8_prefix_d128_g16_cuda(
    torch::Tensor q, torch::Tensor k_buf, torch::Tensor v_buf,
    torch::Tensor kv_indices, torch::Tensor o_part, torch::Tensor lse_part,
    double sm_scale, double k_scale, double v_scale,
    int64_t prefix_len, int64_t split_k, bool use_lds128) {
  constexpr int kSmem = (128 * 128 + 64 * 128 * 2 + 128 * 72) * 2;
  const int q_len = static_cast<int>(q.size(0));
  const int hq = static_cast<int>(q.size(1));
  const int hkv = static_cast<int>(k_buf.size(1));
  const dim3 grid((q_len + 7) / 8, static_cast<int>(split_k), hkv);
  const float sm_log2 = static_cast<float>(sm_scale * k_scale * 1.44269504088896340736);
  const float vs = static_cast<float>(v_scale);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (use_lds128) {
    auto* kfn = fa_sm70_bm128_g16_fp8_prefix_kernel<true>;
    static bool init128 = false;
    if (!init128) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      init128 = true;
    }
    kfn<<<grid, 256, kSmem, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_buf.data_ptr()),
        reinterpret_cast<const uint8_t*>(v_buf.data_ptr()),
        kv_indices.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(o_part.data_ptr()),
        lse_part.data_ptr<float>(),
        q_len, static_cast<int>(prefix_len), hq, hkv, static_cast<int>(split_k),
        q.stride(0), q.stride(1), k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1), o_part.stride(1), o_part.stride(2),
        sm_log2, vs);
  } else {
    auto* kfn = fa_sm70_bm128_g16_fp8_prefix_kernel<false>;
    static bool init64 = false;
    if (!init64) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      init64 = true;
    }
    kfn<<<grid, 256, kSmem, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_buf.data_ptr()),
        reinterpret_cast<const uint8_t*>(v_buf.data_ptr()),
        kv_indices.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(o_part.data_ptr()),
        lse_part.data_ptr<float>(),
        q_len, static_cast<int>(prefix_len), hq, hkv, static_cast<int>(split_k),
        q.stride(0), q.stride(1), k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1), o_part.stride(1), o_part.stride(2),
        sm_log2, vs);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tsuki_sm70_merge_splits_and_self_cuda(
    torch::Tensor o_part, torch::Tensor lse_part,
    torch::Tensor o_self, torch::Tensor lse_self,
    torch::Tensor out, int64_t split_k) {
  const int q_len = static_cast<int>(out.size(0));
  const int hq = static_cast<int>(out.size(1));
  const int gqa = static_cast<int>(o_self.size(1));
  const int total_rows = q_len * hq;
  const int blocks = (total_rows + 3) / 4;
  merge_splits_and_self_d128_kernel<<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(o_part.data_ptr()),
      lse_part.data_ptr<float>(),
      reinterpret_cast<const __half*>(o_self.data_ptr()),
      lse_self.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr()),
      q_len, hq, gqa, static_cast<int>(split_k),
      o_part.stride(0), o_part.stride(1), o_part.stride(2),
      o_self.stride(0), o_self.stride(1), o_self.stride(2),
      lse_self.stride(0), lse_self.stride(1), lse_self.stride(2),
      out.stride(0), out.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


@contextmanager
def _build_lock(name: str):
    lock_path = os.path.join(tempfile.gettempdir(), f"{name}.lock")
    with open(lock_path, "w") as fd:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)


def _ext_or_none():
    global _loaded_ext, _build_failed
    if _loaded_ext is not None:
        return _loaded_ext
    if _build_failed:
        return None
    if shutil.which("nvcc") is None or torch.cuda.is_current_stream_capturing():
        return None
    if tuple(torch.cuda.get_device_capability()) != (7, 0):
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with _build_lock(_EXT_NAME):
            _loaded_ext = load_inline(
                name=_EXT_NAME,
                cpp_sources=_CPP_SOURCES,
                cuda_sources=_CUDA_SOURCES,
                functions=[
                    "tsuki_sm70_fp8_prefix_d128_g16_cuda",
                    "tsuki_sm70_merge_splits_and_self_cuda",
                ],
                extra_cuda_cflags=["-O3", "-arch=sm_70", "--use_fast_math"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception as exc:
        _build_failed = True
        logger.warning("SM70 long-extend CUDA build failed: %s", exc)
        return None
    return _loaded_ext


def _get_workspace(
    device: torch.device, split_k: int, q_len: int, hq: int
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    need_o = split_k * q_len * hq * 128
    need_l = split_k * hq * q_len
    ws = _ws_cache.get(idx)
    if ws is None or ws[0].numel() < need_o or ws[1].numel() < need_l:
        o_buf = torch.empty((need_o,), dtype=torch.float16, device=device)
        l_buf = torch.empty((need_l,), dtype=torch.float32, device=device)
        ws = (o_buf, l_buf)
        _ws_cache[idx] = ws
    return (
        ws[0][:need_o].view(split_k, q_len, hq, 128),
        ws[1][:need_l].view(split_k, hq, q_len),
    )


def _choose_split_k(prefix_len: int, q_len: int, hkv: int) -> int:
    ctas = ((q_len + 7) // 8) * hkv
    if prefix_len >= 65536 and ctas < 1024:
        return 4
    if prefix_len >= 32768 and ctas < 1024:
        return 2
    return 1


def can_use_sm70_long_extend(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    kv_indices: torch.Tensor,
    out: torch.Tensor,
    *,
    sliding_window_size: int,
    prefix_len: int,
) -> bool:
    if (
        sliding_window_size > 0
        or prefix_len < 2048
        or q.ndim != 3
        or out.ndim != 3
        or k_buf.ndim != 3
        or v_buf.ndim != 3
    ):
        return False
    q_len, hq, dim = q.shape
    hkv = k_buf.shape[1]
    if (
        dim != 128
        or q_len < 256
        or hkv <= 0
        or hq != hkv * 16
        or k_buf.shape[2] != 128
        or v_buf.shape[1:] != (hkv, 128)
        or out.shape != q.shape
    ):
        return False
    if (
        q.dtype is not torch.float16
        or out.dtype is not torch.float16
        or not q.is_cuda
        or not kv_indices.is_contiguous()
        or kv_indices.dtype is not torch.int32
    ):
        return False
    if k_buf.dtype not in (torch.uint8, torch.float8_e4m3fn) or v_buf.dtype != k_buf.dtype:
        return False
    if (
        q.stride(2) != 1
        or out.stride(2) != 1
        or k_buf.stride(2) != 1
        or v_buf.stride(2) != 1
        or ((q.data_ptr() | k_buf.data_ptr() | v_buf.data_ptr()) & 15) != 0
        or (out.data_ptr() & 7) != 0
        or ((q.stride(0) | q.stride(1)) & 7) != 0
        or ((out.stride(0) | out.stride(1)) & 3) != 0
        or ((k_buf.stride(0) | k_buf.stride(1) | v_buf.stride(0) | v_buf.stride(1)) & 15) != 0
    ):
        return False
    return True


def try_tsuki_sm70_fp8_long_extend(
    q: torch.Tensor,
    k_self: torch.Tensor,
    v_self: torch.Tensor,
    out: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    scale: float,
    sliding_window_size: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> bool:
    """Run native SM70 FP8-KV GQA-16 prefix attention + CUTLASS causal self + fused LSE merge."""
    prefix_len = kv_indices.numel()
    if not can_use_sm70_long_extend(
        q,
        k_buf,
        v_buf,
        kv_indices,
        out,
        sliding_window_size=sliding_window_size,
        prefix_len=prefix_len,
    ):
        return False
    ext = _ext_or_none()
    if ext is None:
        return False

    q_len, hq, dim = q.shape
    hkv = k_buf.shape[1]
    split_k = min(_choose_split_k(prefix_len, q_len, hkv), _MAX_SPLIT_K)
    use_lds128 = split_k >= 4
    o_part, lse_part = _get_workspace(q.device, split_k, q_len, hq)

    ext.tsuki_sm70_fp8_prefix_d128_g16_cuda(
        q,
        k_buf,
        v_buf,
        kv_indices,
        o_part,
        lse_part,
        float(scale),
        float(k_scale),
        float(v_scale),
        int(prefix_len),
        int(split_k),
        bool(use_lds128),
    )

    qp = q.view(q_len, hkv, 16, dim).permute(1, 2, 0, 3)
    ks = k_self.permute(1, 0, 2).unsqueeze(1).expand(-1, 16, -1, -1)
    vs = v_self.permute(1, 0, 2).unsqueeze(1).expand(-1, 16, -1, -1)
    o_self, lse_self, *_ = torch.ops.aten._scaled_dot_product_efficient_attention(
        qp, ks, vs, None, True, 0.0, True, scale=scale
    )

    ext.tsuki_sm70_merge_splits_and_self_cuda(
        o_part,
        lse_part,
        o_self,
        lse_self,
        out,
        int(split_k),
    )
    return True


__all__ = [
    "can_use_sm70_long_extend",
    "try_tsuki_sm70_fp8_long_extend",
]
