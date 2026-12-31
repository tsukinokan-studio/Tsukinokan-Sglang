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
Tensor Core MMA pipeline. For large W4A16/NVFP4 prefill, unpacks packed
weights tile-by-tile into a bounded reusable scratch buffer (<= 160 MiB) and
runs cuBLAS Tensor Core HGEMM (FP32 accumulation; NVFP4 writes FP32 tile
partials inside the same scratch buffer and applies on-device FP32
global_scale before FP16 narrowing to avoid intermediate FP16 overflow). The
fused path uses the SM70 warp-level matrix instruction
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
import logging
import os
import shutil
import tempfile

import torch

logger = logging.getLogger(__name__)

_EXT_NAME = "tsukinokan_sm70_marlin_gemm_v25"
_W4A16_EXT_FN = "tsuki_sm70_marlin_gemm_cuda"
_NVFP4_EXT_FN = "tsuki_sm70_marlin_nvfp4_gemm_cuda"
_NVFP4_REPACK_FN = "tsuki_sm70_marlin_nvfp4_repack_cuda"
_FP16_GEMV_M8_FN = "tsuki_sm70_fp16_gemv_m8_cuda"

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
    int64_t split_k,
    int64_t qz_add1)"""

_SIG_NVFP4 = """torch::Tensor tsuki_sm70_marlin_nvfp4_gemm_cuda(
    torch::Tensor a,
    torch::Tensor qweight,
    torch::Tensor scales_fp8,
    torch::Tensor global_scale,
    int64_t group_size,
    c10::optional<torch::Tensor> workspace,
    int64_t split_k,
    double gs_fold_val,
    int64_t repacked)"""

_SIG_NVFP4_REPACK = """void tsuki_sm70_marlin_nvfp4_repack_cuda(
    torch::Tensor qweight_u8,
    torch::Tensor scales_fp8,
    bool pair_silu)"""

_SIG_FP16_GEMV_M8 = """torch::Tensor tsuki_sm70_fp16_gemv_m8_cuda(
    torch::Tensor a,
    torch::Tensor w)"""

_CUDA_CPP_SOURCES = (
    _SIG_W4A16
    + ";\n\n"
    + _SIG_NVFP4
    + ";\n\n"
    + _SIG_NVFP4_REPACK
    + ";\n\n"
    + _SIG_FP16_GEMV_M8
    + ";\n"
)

_CUDA_KERNEL_SOURCE = r"""
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <vector>

using namespace nvcuda;

namespace tsuki_moon {

// SM70 warp-MMA tile geometry. The 16x16x16 FP16 WMMA fragment lowers to the
// Volta HMMA.884 warp MMA on SM70, mirroring the reference Marlin pipeline.
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
constexpr int kCtaN = 64;          // output columns per CTA
constexpr int kKTile = 64;         // K values staged per shared-memory tile
constexpr int kSmemStride = kKTile + 8;  // 72 halfs = 144 B (16B aligned, avoids bank conflicts)
constexpr int kMaxMSub = 4;        // 64 / 16 M sub-tiles
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kGemvWarps = 4;
constexpr int kGemvThreads = kGemvWarps * 32;

// Branchless SM70 FP4 E2M1 (2 packed nibbles) -> IEEE FP16 half2 bit-trick.
// Avoids __constant__ LUT serialization across divergent warp lanes.
// Bit placement puts sign in bit 15 and (exp, mant) in bits [11:9], encoding
// (0, 2^-15, 2^-14, 1.5*2^-14, ..., 1.5*2^-12); multiplying by 2^14 (0x7400h)
// lifts all 16 values (including subnormal 0.5 and signed zeros) exactly.
// Do NOT compile with -use_fast_math / -ftz=true.
__device__ __forceinline__ __half2 tsuki_fp4x2_to_raw_half2(uint32_t two_nibs) {
  const uint32_t b = two_nibs & 0xFFu;
  const uint32_t p = (b << 9) | (b << 21);
  const uint32_t u = (p & 0x0E000E00u) | ((p << 3) & 0x80008000u);
  return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ __half2 tsuki_fp4x2_to_half2(uint32_t two_nibs) {
  const __half2 lift =
      __halves2half2(__ushort_as_half(0x7400u), __ushort_as_half(0x7400u));
  return __hmul2(tsuki_fp4x2_to_raw_half2(two_nibs), lift);
}

// Exact IEEE 754 FP8 E4M3FN -> FP16 bit-trick for SM70.
// Preserves all 254 finite values (including signed zeros and subnormals)
// without -use_fast_math / -ftz=true; maps 0x7F/0xFF to quiet NaN.
__device__ __forceinline__ __half tsuki_fp8_e4m3_to_half(uint8_t x) {
  const unsigned short sign = static_cast<unsigned short>(x & 0x80u) << 8;
  const unsigned short mag = static_cast<unsigned short>(x & 0x7Fu);
  if (mag == 0x7Fu) {
    return __ushort_as_half(static_cast<unsigned short>(0x7E00u | sign));
  }
  const __half raw =
      __ushort_as_half(static_cast<unsigned short>(sign | (mag << 7)));
  // Scaling by 2^8 (0x5C00 = 256.0h) lifts both normal (bias 15 -> 7) and
  // subnormal (2^-17 -> 2^-9) magnitudes into their exact IEEE FP16 encodings.
  return __hmul(raw, __ushort_as_half(0x5C00u));
}

// Exact IEEE 754 FP8 E4M3FN -> FP16 * 2^7 helper for SM70 MMA kernels.
// raw = fp8 * 2^-8; multiplying by 2^15 (0x7800 = 32768.0h) produces fp8 * 2^7.
// Max finite 448 * 128 = 57344 <= 65504 (no overflow), min subnormal 2^-9 * 128
// = 0.25 (normal FP16). Pairing with raw FP4 (fp4 * 2^-14) yields exact
// fp4 * fp8 * 2^-7 with a single __hmul2 per 2 weights; epilogue rescales by
// 128.0f in FP32 before global_scale and FP16 narrowing.
__device__ __forceinline__ __half tsuki_fp8_e4m3_to_half_lift15(uint8_t x) {
  const uint32_t sign = static_cast<uint32_t>(x & 0x80u) << 8;
  const uint32_t mag = static_cast<uint32_t>(x & 0x7Fu);
  const uint16_t raw_u =
      static_cast<uint16_t>(sign | ((mag == 0x7Fu) ? 0x7E00u : (mag << 7)));
  return __hmul(__ushort_as_half(raw_u), __ushort_as_half(0x7800u));
}

__device__ __forceinline__ void tsuki_fp8_e4m3x2_to_half2_lift15(
    uint16_t sp, __half2& s2l, __half2& s2h) {
  const uint32_t b0 = static_cast<uint32_t>(sp & 0xFFu);
  const uint32_t b1 = static_cast<uint32_t>(sp >> 8);
  const uint32_t m0 = b0 & 0x7Fu;
  const uint32_t m1 = b1 & 0x7Fu;
  const uint32_t u0 =
      ((b0 & 0x80u) << 8) | ((m0 == 0x7Fu) ? 0x7E00u : (m0 << 7));
  const uint32_t u1 =
      ((b1 & 0x80u) << 8) | ((m1 == 0x7Fu) ? 0x7E00u : (m1 << 7));
  const uint32_t packed = u0 | (u1 << 16);
  const __half2 lift =
      __halves2half2(__ushort_as_half(0x7800u), __ushort_as_half(0x7800u));
  const __half2 both = __hmul2(*reinterpret_cast<const __half2*>(&packed), lift);
  s2l = __low2half2(both);
  s2h = __high2half2(both);
}

// Map an int32 K-word index (8 packed 4-bit weights per word) to its group id.
__device__ __forceinline__ int tsuki_group_for_word(int k_word, int group_size) {
  if (group_size == 16) {
    return k_word >> 1;
  }
  if (group_size == 128) {
    return k_word >> 4;
  }
  return (group_size > 0) ? ((k_word * 8) / group_size) : 0;
}

// Native Volta SM70 warp MMA: D[8x8] = A[8x4] * B[4x8] + C[8x8] per quadpair.
// Verified on V100 silicon: for each quadpair qp = (lane >> 2) & 3, let
// tid8 = (lane & 3) + ((lane >> 4) << 2) in [0..7]. Then each thread holds
// 4 consecutive K elements of A row m=tid8 in a[0..1] and 4 consecutive K
// elements of W row n=tid8 (col-major B) in b[0..1]. Zero SMEM for B!
__device__ __forceinline__ void tsuki_mma_m8n8k4_row_col(
    float d[8], const uint32_t a[2], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, "
      "{%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

// Helper: unpack one int32 packed weight word into 2 m8n8k4 B fragments
// (first k=0..3 in b0[0..1], next k=4..7 in b1[0..1]).
template <int FORMAT>
__device__ __forceinline__ void tsuki_unpack_word_to_b2(
    uint32_t word,
    __half2 s2,
    __half2 sub2,
    int zero,
    bool fast_zp,
    uint32_t b0[2],
    uint32_t b1[2]) {
  if constexpr (FORMAT == 1) {
    __half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      h[j] = __hmul2(tsuki_fp4x2_to_raw_half2(word >> (8 * j)), s2);
    }
    b0[0] = *reinterpret_cast<const uint32_t*>(&h[0]);
    b0[1] = *reinterpret_cast<const uint32_t*>(&h[1]);
    b1[0] = *reinterpret_cast<const uint32_t*>(&h[2]);
    b1[1] = *reinterpret_cast<const uint32_t*>(&h[3]);
  } else {
    __half2 h[4];
    if (fast_zp) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        union { uint32_t u; __half2 h2; } conv;
        if constexpr (FORMAT == 0) {
          conv.u = ((word >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
        } else {
          const int j0 = j * 2;
          const uint32_t lo = (word >> (4 * j0)) & 0xFu;
          const uint32_t hi = (word >> (4 * (j0 + 1))) & 0xFu;
          conv.u = lo | (hi << 16) | 0x64006400u;
        }
        h[j] = __hmul2(__hsub2(conv.h2, sub2), s2);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int j0 = j * 2;
        const int j1 = j * 2 + 1;
        const int shift0 =
            (FORMAT == 0) ? (((j0 >> 1) * 4) + ((j0 & 1) * 16)) : (4 * j0);
        const int shift1 =
            (FORMAT == 0) ? (((j1 >> 1) * 4) + ((j1 & 1) * 16)) : (4 * j1);
        const __half2 q2 = __halves2half2(
            __int2half_rn(static_cast<int>((word >> shift0) & 0xFu) - zero),
            __int2half_rn(static_cast<int>((word >> shift1) & 0xFu) - zero));
        h[j] = __hmul2(q2, s2);
      }
    }
    b0[0] = *reinterpret_cast<const uint32_t*>(&h[0]);
    b0[1] = *reinterpret_cast<const uint32_t*>(&h[1]);
    b1[0] = *reinterpret_cast<const uint32_t*>(&h[2]);
    b1[1] = *reinterpret_cast<const uint32_t*>(&h[3]);
  }
}

// Fast weight-reuse direct-register Tensor Core kernel for M=5..64 (and 65..127
// fallback when dequant+cuBLAS is disabled).
// Uses native Volta mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 directly
// from dequantized weight registers: ZERO shared memory for B, streaming .cs
// loads for qweight/scales to keep activations hot in L1/L2, double-buffered
// uint4 weight prefetch, FP32 accumulation, and exact NVFP4 global_scale.
//
// GS_MODE:
//   0 = general fallback (K % 16 == 0, uint2 loads, supports qzeros & any gs)
//   1 = NVFP4 fast path (group_size == 16, K % 32 == 0, uint4 + uint16 scales)
//   2 = W4A16 fast path (group_size == 128, qzeros == nullptr, fast zp, K % 128 == 0)
template <int FORMAT, int M_TILES, int N_TILES, int WARPS_N, int SPLIT_K_WARPS, int GS_MODE>
__global__ __launch_bounds__(WARPS_N * SPLIT_K_WARPS * 32)
void tsuki_sm70_marlin_mma_gemv_kernel(
    const __half* __restrict__ a,
    const int32_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const int32_t* __restrict__ qzeros,
    __half* __restrict__ out,
    const float* __restrict__ global_scale_ptr,
    int M, int N, int K,
    int group_size,
    int zp_bias,
    int num_groups,
    int qz_add1) {
  constexpr int kBm = M_TILES * 8;
  constexpr int kBnWarp = N_TILES * 8;
  constexpr int kBnCta = WARPS_N * kBnWarp;
  constexpr int kQSlots = SPLIT_K_WARPS * 4;

  // Tiny epilogue reduction buffer only instantiated when SPLIT_K_WARPS > 1.
  __shared__ float smem_red[SPLIT_K_WARPS > 1 ? WARPS_N : 1]
                           [SPLIT_K_WARPS > 1 ? SPLIT_K_WARPS : 1]
                           [SPLIT_K_WARPS > 1 ? kBm : 1]
                           [SPLIT_K_WARPS > 1 ? kBnWarp : 1];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int k_warp = (SPLIT_K_WARPS > 1) ? (warp % SPLIT_K_WARPS) : 0;
  const int n_warp = (SPLIT_K_WARPS > 1) ? (warp / SPLIT_K_WARPS) : warp;

  const int t = lane & 3;
  const int h = lane >> 4;
  const int qp = (lane >> 2) & 3;
  const int tid8 = t + (h << 2);  // [0..7] -> A row m_local AND B col n_local
  const int q_slot = k_warp * 4 + qp;

  const int m_base = blockIdx.y * kBm;
  const int n_base = blockIdx.x * kBnCta + n_warp * kBnWarp;
  if (m_base >= M || blockIdx.x * kBnCta >= N) {
    return;
  }

  const uint4* a_vec = reinterpret_cast<const uint4*>(a);
  const int k_vec_a = K >> 3;  // number of uint4 (8 halfs) per row of A

  float acc[M_TILES][N_TILES][8];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[mt][nt][e] = 0.0f;
      }
    }
  }

  // Precompute valid M pointers/flags once outside the K-loop.
  const uint4* a_row_ptr[M_TILES];
  bool m_valid[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    const int mr = m_base + mt * 8 + tid8;
    m_valid[mt] = (mr < M);
    a_row_ptr[mt] = a_vec + (int64_t)(m_valid[mt] ? mr : 0) * k_vec_a;
  }

  int n_glob[N_TILES];
  bool n_valid[N_TILES];
#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
    n_glob[nt] = n_base + nt * 8 + tid8;
    n_valid[nt] = (n_glob[nt] < N);
  }

  const bool use_fast_zp = (zp_bias >= 0 && zp_bias <= 1023);
  const __half fast_zp_h =
      use_fast_zp ? __float2half_rn(1024.0f + static_cast<float>(zp_bias))
                  : __float2half_rn(0.0f);
  const __half2 fast_zp2 = __halves2half2(fast_zp_h, fast_zp_h);

  if constexpr (GS_MODE == 1) {
    // NVFP4 fast path: group_size == 16, K % 32 == 0, uint4 (32 weights) per iter.
    const int k_vec4 = K >> 5;
    const int k_iters = (k_vec4 + kQSlots - 1) / kQSlots;
    const uint4* qw_vec = reinterpret_cast<const uint4*>(qweight);
    const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(scales);
    const bool sc_u16_ok = ((reinterpret_cast<uintptr_t>(sc8) & 1u) == 0);
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc8);
    const int ng2 = num_groups >> 1;

    uint4 qw_cur[N_TILES];
    uint16_t sc_cur[N_TILES];
    if (q_slot < k_vec4) {
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        if (n_valid[nt]) {
          qw_cur[nt] = __ldcs(&qw_vec[(int64_t)n_glob[nt] * k_vec4 + q_slot]);
          if (sc_u16_ok) {
            sc_cur[nt] = __ldcs(&sc16[(int64_t)n_glob[nt] * ng2 + q_slot]);
          } else {
            const int64_t off = (int64_t)n_glob[nt] * num_groups + (q_slot << 1);
            sc_cur[nt] = static_cast<uint16_t>(__ldcs(&sc8[off])) |
                         (static_cast<uint16_t>(__ldcs(&sc8[off + 1])) << 8);
          }
        } else {
          qw_cur[nt] = make_uint4(0u, 0u, 0u, 0u);
          sc_cur[nt] = 0u;
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        qw_cur[nt] = make_uint4(0u, 0u, 0u, 0u);
        sc_cur[nt] = 0u;
      }
    }

    for (int it = 0; it < k_iters; ++it) {
      const int kv = it * kQSlots + q_slot;
      const int kv_next = kv + kQSlots;
      uint4 qw_next[N_TILES];
      uint16_t sc_next[N_TILES];
      if (kv_next < k_vec4) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          if (n_valid[nt]) {
            qw_next[nt] = __ldcs(&qw_vec[(int64_t)n_glob[nt] * k_vec4 + kv_next]);
            if (sc_u16_ok) {
              sc_next[nt] = __ldcs(&sc16[(int64_t)n_glob[nt] * ng2 + kv_next]);
            } else {
              const int64_t off = (int64_t)n_glob[nt] * num_groups + (kv_next << 1);
              sc_next[nt] = static_cast<uint16_t>(__ldcs(&sc8[off])) |
                            (static_cast<uint16_t>(__ldcs(&sc8[off + 1])) << 8);
            }
          } else {
            qw_next[nt] = make_uint4(0u, 0u, 0u, 0u);
            sc_next[nt] = 0u;
          }
        }
      }

      const bool kv_valid = (kv < k_vec4);
      const int a_k0 = kv << 2;
      __half2 s2_lo[N_TILES];
      __half2 s2_hi[N_TILES];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const __half sl =
            tsuki_fp8_e4m3_to_half_lift15(static_cast<uint8_t>(sc_cur[nt] & 0xFFu));
        const __half sh =
            tsuki_fp8_e4m3_to_half_lift15(static_cast<uint8_t>(sc_cur[nt] >> 8));
        s2_lo[nt] = __halves2half2(sl, sl);
        s2_hi[nt] = __halves2half2(sh, sh);
      }

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t b0[N_TILES][2];
        uint32_t b1[N_TILES][2];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          if (kv_valid) {
            const uint32_t w = (ks == 0) ? qw_cur[nt].x
                             : (ks == 1) ? qw_cur[nt].y
                             : (ks == 2) ? qw_cur[nt].z
                                         : qw_cur[nt].w;
            const __half2 s2 = (ks < 2) ? s2_lo[nt] : s2_hi[nt];
            tsuki_unpack_word_to_b2<1>(w, s2, fast_zp2, 0, true, b0[nt], b1[nt]);
          } else {
            b0[nt][0] = 0u; b0[nt][1] = 0u;
            b1[nt][0] = 0u; b1[nt][1] = 0u;
          }
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const uint4 av = (kv_valid && m_valid[mt]) ? __ldg(&a_row_ptr[mt][a_k0 + ks])
                                                     : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t a0[2] = {av.x, av.y};
          const uint32_t a1[2] = {av.z, av.w};
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            tsuki_mma_m8n8k4_row_col(acc[mt][nt], a0, b0[nt]);
            tsuki_mma_m8n8k4_row_col(acc[mt][nt], a1, b1[nt]);
          }
        }
      }

      if (kv_next < k_vec4) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          qw_cur[nt] = qw_next[nt];
          sc_cur[nt] = sc_next[nt];
        }
      }
    }
  } else if constexpr (GS_MODE == 2) {
    // W4A16 fast path: FORMAT == 0, group_size == 128, qzeros == nullptr,
    // fast zp (0..1023), K % 128 == 0.
    const int k_vec4 = K >> 5;
    const int k_iters = (k_vec4 + kQSlots - 1) / kQSlots;
    const uint4* qw_vec = reinterpret_cast<const uint4*>(qweight);
    const __half* sc = reinterpret_cast<const __half*>(scales);

    uint4 qw_cur[N_TILES];
    __half sc_cur[N_TILES];
    if (q_slot < k_vec4) {
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        if (n_valid[nt]) {
          qw_cur[nt] = __ldcs(&qw_vec[(int64_t)n_glob[nt] * k_vec4 + q_slot]);
          sc_cur[nt] = __ldcs(&sc[(int64_t)n_glob[nt] * num_groups + (q_slot >> 2)]);
        } else {
          qw_cur[nt] = make_uint4(0u, 0u, 0u, 0u);
          sc_cur[nt] = __ushort_as_half(0u);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        qw_cur[nt] = make_uint4(0u, 0u, 0u, 0u);
        sc_cur[nt] = __ushort_as_half(0u);
      }
    }

    for (int it = 0; it < k_iters; ++it) {
      const int kv = it * kQSlots + q_slot;
      const int kv_next = kv + kQSlots;
      uint4 qw_next[N_TILES];
      __half sc_next[N_TILES];
      if (kv_next < k_vec4) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          if (n_valid[nt]) {
            qw_next[nt] = __ldcs(&qw_vec[(int64_t)n_glob[nt] * k_vec4 + kv_next]);
            sc_next[nt] = __ldcs(&sc[(int64_t)n_glob[nt] * num_groups + (kv_next >> 2)]);
          } else {
            qw_next[nt] = make_uint4(0u, 0u, 0u, 0u);
            sc_next[nt] = __ushort_as_half(0u);
          }
        }
      }

      const bool kv_valid = (kv < k_vec4);
      const int a_k0 = kv << 2;
      __half2 s2[N_TILES];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        s2[nt] = __halves2half2(sc_cur[nt], sc_cur[nt]);
      }

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t b0[N_TILES][2];
        uint32_t b1[N_TILES][2];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          if (kv_valid) {
            const uint32_t w = (ks == 0) ? qw_cur[nt].x
                             : (ks == 1) ? qw_cur[nt].y
                             : (ks == 2) ? qw_cur[nt].z
                                         : qw_cur[nt].w;
            tsuki_unpack_word_to_b2<0>(w, s2[nt], fast_zp2, zp_bias, true, b0[nt], b1[nt]);
          } else {
            b0[nt][0] = 0u; b0[nt][1] = 0u;
            b1[nt][0] = 0u; b1[nt][1] = 0u;
          }
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const uint4 av = (kv_valid && m_valid[mt]) ? __ldg(&a_row_ptr[mt][a_k0 + ks])
                                                     : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t a0[2] = {av.x, av.y};
          const uint32_t a1[2] = {av.z, av.w};
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            tsuki_mma_m8n8k4_row_col(acc[mt][nt], a0, b0[nt]);
            tsuki_mma_m8n8k4_row_col(acc[mt][nt], a1, b1[nt]);
          }
        }
      }

      if (kv_next < k_vec4) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          qw_cur[nt] = qw_next[nt];
          sc_cur[nt] = sc_next[nt];
        }
      }
    }
  } else {
    // General fallback (K % 16 == 0, uint2 loads = 16 weights = 2 int32 words).
    const int k_vec2 = K >> 4;
    const int k_iters = (k_vec2 + kQSlots - 1) / kQSlots;
    const uint2* qw_vec2 = reinterpret_cast<const uint2*>(qweight);

    for (int it = 0; it < k_iters; ++it) {
      const int kv = it * kQSlots + q_slot;
      const bool kv_valid = (kv < k_vec2);
      const int a_k0 = kv << 1;
      const int w_base = kv << 1;
      uint2 qw2[N_TILES];
      __half2 s2_arr[N_TILES][2];
      __half2 sub2_arr[N_TILES][2];
      int zero_arr[N_TILES][2];
      bool fast_arr[N_TILES][2];

#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        if (kv_valid && n_valid[nt]) {
          qw2[nt] = __ldcs(&qw_vec2[(int64_t)n_glob[nt] * k_vec2 + kv]);
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int group = tsuki_group_for_word(w_base + ks, group_size);
            if constexpr (FORMAT == 1) {
              const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(scales);
              const __half s = tsuki_fp8_e4m3_to_half_lift15(
                  __ldcs(&sc8[(int64_t)n_glob[nt] * num_groups + group]));
              s2_arr[nt][ks] = __halves2half2(s, s);
              sub2_arr[nt][ks] = fast_zp2;
              zero_arr[nt][ks] = 0;
              fast_arr[nt][ks] = true;
            } else {
              const __half* sc = reinterpret_cast<const __half*>(scales);
              const __half s = __ldcs(&sc[(int64_t)n_glob[nt] * num_groups + group]);
              s2_arr[nt][ks] = __halves2half2(s, s);
              int zero = zp_bias;
              if (qzeros != nullptr) {
                zero = ((__ldcs(&qzeros[(int64_t)(n_glob[nt] >> 3) * num_groups + group])
                         >> (4 * (n_glob[nt] & 7))) & 0xF) + qz_add1;
              }
              zero_arr[nt][ks] = zero;
              const bool fz = (zero >= 0 && zero <= 1023);
              fast_arr[nt][ks] = fz;
              const __half zh = fz ? __float2half_rn(1024.0f + static_cast<float>(zero))
                                   : __float2half_rn(0.0f);
              sub2_arr[nt][ks] = __halves2half2(zh, zh);
            }
          }
        } else {
          qw2[nt] = make_uint2(0u, 0u);
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            s2_arr[nt][ks] = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
            sub2_arr[nt][ks] = fast_zp2;
            zero_arr[nt][ks] = 0;
            fast_arr[nt][ks] = true;
          }
        }
      }

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t b0[N_TILES][2];
        uint32_t b1[N_TILES][2];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          if (kv_valid) {
            const uint32_t w = (ks == 0) ? qw2[nt].x : qw2[nt].y;
            tsuki_unpack_word_to_b2<FORMAT>(
                w, s2_arr[nt][ks], sub2_arr[nt][ks], zero_arr[nt][ks],
                fast_arr[nt][ks], b0[nt], b1[nt]);
          } else {
            b0[nt][0] = 0u; b0[nt][1] = 0u;
            b1[nt][0] = 0u; b1[nt][1] = 0u;
          }
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const uint4 av = (kv_valid && m_valid[mt]) ? __ldg(&a_row_ptr[mt][a_k0 + ks])
                                                     : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t a0[2] = {av.x, av.y};
          const uint32_t a1[2] = {av.z, av.w};
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            tsuki_mma_m8n8k4_row_col(acc[mt][nt], a0, b0[nt]);
            tsuki_mma_m8n8k4_row_col(acc[mt][nt], a1, b1[nt]);
          }
        }
      }
    }
  }

  // Reduce across the 4 quadpairs in the warp (lanes ^4 and ^8 hold identical
  // output coordinates (r, c) for different K-slices).
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[mt][nt][e] += __shfl_xor_sync(0xffffffffu, acc[mt][nt][e], 4);
        acc[mt][nt][e] += __shfl_xor_sync(0xffffffffu, acc[mt][nt][e], 8);
      }
    }
  }

  const int r0 = (t & 1) + (h << 2);  // 0, 1, 4, 5
  const int r1 = r0 + 2;              // 2, 3, 6, 7
  const int c0 = (t & 2);             // 0, 2
  const int c1 = c0 + 4;              // 4, 6
  const float gs_val =
      (FORMAT == 1 && global_scale_ptr != nullptr) ? __ldg(global_scale_ptr) : 1.0f;

  auto epilogue_scale = [&](float v) -> __half {
    if constexpr (FORMAT == 1) {
      // Undo the 2^-7 weight scaling in FP32 before global_scale (safe for
      // high-amplitude sums like 2,752,512 > 65504 and huge global_scale).
      return __float2half_rn((v * 128.0f) * gs_val);
    }
    return __float2half_rn(v);
  };

  const bool out_h2_ok = ((N & 1) == 0);
  if constexpr (SPLIT_K_WARPS == 1) {
    if (qp == 0) {
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr0 = m_base + mt * 8 + r0;
        const int mr1 = m_base + mt * 8 + r1;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int nc0 = n_base + nt * 8 + c0;
          const int nc1 = n_base + nt * 8 + c1;
          if (mr0 < M) {
            if (out_h2_ok && nc0 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * N + nc0]) =
                  __halves2half2(epilogue_scale(acc[mt][nt][0]),
                                 epilogue_scale(acc[mt][nt][1]));
            } else {
              if (nc0 < N) out[(int64_t)mr0 * N + nc0] = epilogue_scale(acc[mt][nt][0]);
              if (nc0 + 1 < N) out[(int64_t)mr0 * N + nc0 + 1] = epilogue_scale(acc[mt][nt][1]);
            }
            if (out_h2_ok && nc1 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * N + nc1]) =
                  __halves2half2(epilogue_scale(acc[mt][nt][4]),
                                 epilogue_scale(acc[mt][nt][5]));
            } else {
              if (nc1 < N) out[(int64_t)mr0 * N + nc1] = epilogue_scale(acc[mt][nt][4]);
              if (nc1 + 1 < N) out[(int64_t)mr0 * N + nc1 + 1] = epilogue_scale(acc[mt][nt][5]);
            }
          }
          if (mr1 < M) {
            if (out_h2_ok && nc0 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * N + nc0]) =
                  __halves2half2(epilogue_scale(acc[mt][nt][2]),
                                 epilogue_scale(acc[mt][nt][3]));
            } else {
              if (nc0 < N) out[(int64_t)mr1 * N + nc0] = epilogue_scale(acc[mt][nt][2]);
              if (nc0 + 1 < N) out[(int64_t)mr1 * N + nc0 + 1] = epilogue_scale(acc[mt][nt][3]);
            }
            if (out_h2_ok && nc1 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * N + nc1]) =
                  __halves2half2(epilogue_scale(acc[mt][nt][6]),
                                 epilogue_scale(acc[mt][nt][7]));
            } else {
              if (nc1 < N) out[(int64_t)mr1 * N + nc1] = epilogue_scale(acc[mt][nt][6]);
              if (nc1 + 1 < N) out[(int64_t)mr1 * N + nc1 + 1] = epilogue_scale(acc[mt][nt][7]);
            }
          }
        }
      }
    }
  } else {
    if (qp == 0) {
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int lr0 = mt * 8 + r0;
        const int lr1 = mt * 8 + r1;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int lc0 = nt * 8 + c0;
          const int lc1 = nt * 8 + c1;
          smem_red[n_warp][k_warp][lr0][lc0 + 0] = acc[mt][nt][0];
          smem_red[n_warp][k_warp][lr0][lc0 + 1] = acc[mt][nt][1];
          smem_red[n_warp][k_warp][lr1][lc0 + 0] = acc[mt][nt][2];
          smem_red[n_warp][k_warp][lr1][lc0 + 1] = acc[mt][nt][3];
          smem_red[n_warp][k_warp][lr0][lc1 + 0] = acc[mt][nt][4];
          smem_red[n_warp][k_warp][lr0][lc1 + 1] = acc[mt][nt][5];
          smem_red[n_warp][k_warp][lr1][lc1 + 0] = acc[mt][nt][6];
          smem_red[n_warp][k_warp][lr1][lc1 + 1] = acc[mt][nt][7];
        }
      }
    }
    __syncthreads();
    if (k_warp == 0 && qp == 0) {
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int lr0 = mt * 8 + r0;
        const int lr1 = mt * 8 + r1;
        const int mr0 = m_base + lr0;
        const int mr1 = m_base + lr1;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int lc0 = nt * 8 + c0;
          const int lc1 = nt * 8 + c1;
          const int nc0 = n_base + lc0;
          const int nc1 = n_base + lc1;
          float s00 = acc[mt][nt][0], s01 = acc[mt][nt][1];
          float s10 = acc[mt][nt][2], s11 = acc[mt][nt][3];
          float s04 = acc[mt][nt][4], s05 = acc[mt][nt][5];
          float s14 = acc[mt][nt][6], s15 = acc[mt][nt][7];
#pragma unroll
          for (int kw = 1; kw < SPLIT_K_WARPS; ++kw) {
            s00 += smem_red[n_warp][kw][lr0][lc0 + 0];
            s01 += smem_red[n_warp][kw][lr0][lc0 + 1];
            s10 += smem_red[n_warp][kw][lr1][lc0 + 0];
            s11 += smem_red[n_warp][kw][lr1][lc0 + 1];
            s04 += smem_red[n_warp][kw][lr0][lc1 + 0];
            s05 += smem_red[n_warp][kw][lr0][lc1 + 1];
            s14 += smem_red[n_warp][kw][lr1][lc1 + 0];
            s15 += smem_red[n_warp][kw][lr1][lc1 + 1];
          }
          if (mr0 < M) {
            if (out_h2_ok && nc0 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * N + nc0]) =
                  __halves2half2(epilogue_scale(s00), epilogue_scale(s01));
            } else {
              if (nc0 < N) out[(int64_t)mr0 * N + nc0] = epilogue_scale(s00);
              if (nc0 + 1 < N) out[(int64_t)mr0 * N + nc0 + 1] = epilogue_scale(s01);
            }
            if (out_h2_ok && nc1 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * N + nc1]) =
                  __halves2half2(epilogue_scale(s04), epilogue_scale(s05));
            } else {
              if (nc1 < N) out[(int64_t)mr0 * N + nc1] = epilogue_scale(s04);
              if (nc1 + 1 < N) out[(int64_t)mr0 * N + nc1 + 1] = epilogue_scale(s05);
            }
          }
          if (mr1 < M) {
            if (out_h2_ok && nc0 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * N + nc0]) =
                  __halves2half2(epilogue_scale(s10), epilogue_scale(s11));
            } else {
              if (nc0 < N) out[(int64_t)mr1 * N + nc0] = epilogue_scale(s10);
              if (nc0 + 1 < N) out[(int64_t)mr1 * N + nc0 + 1] = epilogue_scale(s11);
            }
            if (out_h2_ok && nc1 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * N + nc1]) =
                  __halves2half2(epilogue_scale(s14), epilogue_scale(s15));
            } else {
              if (nc1 < N) out[(int64_t)mr1 * N + nc1] = epilogue_scale(s14);
              if (nc1 + 1 < N) out[(int64_t)mr1 * N + nc1 + 1] = epilogue_scale(s15);
            }
          }
        }
      }
    }
  }
}

// Coalesced K-major uint4 + warp-local uint4 SMEM transpose kernel (v7) for
// M=5..64. Loads 8 consecutive uint4s (128 B = 1 exact cache line) per row via
// (row_sub = lane >> 3, k_sub = lane & 7), transposes through warp-local
// uint4 SMEM (STS.128/LDS.128, zero __syncthreads() when USE_SA == false), and
// executes native Volta mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 across
// M_TILES x N_TILES. Supports optional cooperative A staging in shared memory
// (USE_SA, SPLIT_K_WARPS == 1) and in-place double-buffered prefetch
// (INPLACE_DB) to stay inside register occupancy bounds with zero spills.
//
// Host guarantees:
//   - GS_MODE == 1 (NVFP4): group_size == 16, K % 32 == 0, scales 2-byte aligned, N even.
//   - GS_MODE == 2 (W4A16): FORMAT == 0, group_size == 128, qzeros == nullptr,
//       fast zp 0..1023, K % 128 == 0, N even.
//   - GS_MODE == 3 (W4A16 + qzeros): FORMAT == 0, group_size == 128,
//       qzeros != nullptr, qz_add1 in [0, 1008], K % 128 == 0, N even.
template <int FORMAT, int M_TILES, int N_TILES, int WARPS_N, int SPLIT_K_WARPS,
          int GS_MODE, bool USE_SA, int MIN_BLK, bool INPLACE_DB,
          bool SC_DIRECT = false>
__global__ __launch_bounds__(WARPS_N * SPLIT_K_WARPS * 32, MIN_BLK)
void tsuki_sm70_marlin_coal_kernel(
    const __half* __restrict__ a,
    const int32_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const int32_t* __restrict__ qzeros,
    __half* __restrict__ out,
    const float* __restrict__ global_scale_ptr,
    int M, int N, int K,
    int zp_bias,
    int qz_add1) {
  static_assert(GS_MODE == 1 || GS_MODE == 2 || GS_MODE == 3,
                "coal kernel requires GS_MODE 1, 2, or 3");
  static_assert(!USE_SA || SPLIT_K_WARPS == 1, "USE_SA requires SPLIT_K_WARPS == 1");
  static_assert(!SC_DIRECT || GS_MODE == 1, "SC_DIRECT requires GS_MODE == 1");

  constexpr int kBm = M_TILES * 8;
  constexpr int kBnWarp = N_TILES * 8;
  constexpr int kBnCta = WARPS_N * kBnWarp;
  constexpr int kWarps = WARPS_N * SPLIT_K_WARPS;
  constexpr int kThreads = kWarps * 32;

  __shared__ uint4 s_qw4[kWarps][8 * N_TILES][8];
  __shared__ uint16_t s_sc[SC_DIRECT ? 1 : kWarps][SC_DIRECT ? 1 : (8 * N_TILES)]
                          [SC_DIRECT ? 1 : 9];
  __shared__ uint4 s_a[USE_SA ? kBm : 1][USE_SA ? 32 : 1];
  __shared__ float smem_red[SPLIT_K_WARPS > 1 ? WARPS_N : 1]
                           [SPLIT_K_WARPS > 1 ? SPLIT_K_WARPS : 1]
                           [SPLIT_K_WARPS > 1 ? kBm : 1]
                           [SPLIT_K_WARPS > 1 ? kBnWarp : 1];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int k_warp = (SPLIT_K_WARPS > 1) ? (warp % SPLIT_K_WARPS) : 0;
  const int n_warp = (SPLIT_K_WARPS > 1) ? (warp / SPLIT_K_WARPS) : warp;

  // Coalesced load coordinates: 8 consecutive lanes read 128 B on 1 row.
  const int row_sub = lane >> 3;
  const int k_sub = lane & 7;

  // Volta m8n8k4 MMA coordinates.
  const int t = lane & 3;
  const int h = lane >> 4;
  const int qp = (lane >> 2) & 3;
  const int tid8 = t + (h << 2);

  const int m_base = blockIdx.y * kBm;
  const int n_base = blockIdx.x * kBnCta + n_warp * kBnWarp;
  if (m_base >= M || blockIdx.x * kBnCta >= N) {
    return;
  }

  const int k_vec4 = K >> 5;  // uint4 (32 weights) per row
  const int k_chunks = (k_vec4 + 7) >> 3;
  const uint4* qw_vec = reinterpret_cast<const uint4*>(qweight);
  const uint4* a_vec = reinterpret_cast<const uint4*>(a);
  const int k_vec_a = K >> 3;  // uint4 (8 halfs) per row of A

  const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(scales);
  const int sc_stride = (GS_MODE == 1) ? k_vec4 : (K >> 7);

  const __half fast_zp_h =
      (GS_MODE == 2) ? __float2half_rn(1024.0f + static_cast<float>(zp_bias))
                     : __float2half_rn(0.0f);
  const __half2 fast_zp2 = __halves2half2(fast_zp_h, fast_zp_h);

  const uint4* a_row_ptr[USE_SA ? 1 : M_TILES];
  bool m_valid[USE_SA ? 1 : M_TILES];
  if constexpr (!USE_SA) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int mr = m_base + mt * 8 + tid8;
      m_valid[mt] = (mr < M);
      a_row_ptr[mt] = a_vec + (int64_t)(m_valid[mt] ? mr : 0) * k_vec_a;
    }
  }

  float acc[M_TILES][N_TILES][8];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[mt][nt][e] = 0.0f;
      }
    }
  }

  auto load_scale_raw = [&](int row, int kv) -> uint16_t {
    if constexpr (GS_MODE == 1) {
      return __ldcs(&sc16[(int64_t)row * sc_stride + kv]);
    } else {
      return __ldcs(&sc16[(int64_t)row * sc_stride + (kv >> 2)]);
    }
  };

  uint4 pq0[N_TILES], pq1[N_TILES];
  uint16_t ps0[SC_DIRECT ? 1 : N_TILES], ps1[SC_DIRECT ? 1 : N_TILES];
  const int kv0 = k_warp * 8 + k_sub;
#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
    const int r0 = n_base + nt * 8 + row_sub;
    const int r1 = r0 + 4;
    if (kv0 < k_vec4 && r0 < N) {
      pq0[nt] = __ldcs(&qw_vec[(int64_t)r0 * k_vec4 + kv0]);
      if constexpr (!SC_DIRECT) ps0[nt] = load_scale_raw(r0, kv0);
    } else {
      pq0[nt] = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (!SC_DIRECT) ps0[nt] = 0u;
    }
    if (kv0 < k_vec4 && r1 < N) {
      pq1[nt] = __ldcs(&qw_vec[(int64_t)r1 * k_vec4 + kv0]);
      if constexpr (!SC_DIRECT) ps1[nt] = load_scale_raw(r1, kv0);
    } else {
      pq1[nt] = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (!SC_DIRECT) ps1[nt] = 0u;
    }
  }

  for (int ch = k_warp; ch < k_chunks; ch += SPLIT_K_WARPS) {
    const int ch_next = ch + SPLIT_K_WARPS;
    if constexpr (USE_SA) {
      const int a_kbase = ch * 32;
      for (int idx = threadIdx.x; idx < kBm * 32; idx += kThreads) {
        const int rr = idx >> 5;
        const int kk = idx & 31;
        const int mr = m_base + rr;
        const int ka = a_kbase + kk;
        s_a[rr][kk] = (mr < M && ka < k_vec_a)
                          ? __ldg(&a_vec[(int64_t)mr * k_vec_a + ka])
                          : make_uint4(0u, 0u, 0u, 0u);
      }
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      s_qw4[warp][nt * 8 + row_sub][k_sub] = pq0[nt];
      s_qw4[warp][nt * 8 + row_sub + 4][k_sub] = pq1[nt];
      if constexpr (!SC_DIRECT) {
        s_sc[warp][nt * 8 + row_sub][k_sub] = ps0[nt];
        s_sc[warp][nt * 8 + row_sub + 4][k_sub] = ps1[nt];
      }
    }

    uint4 nq0[INPLACE_DB ? 1 : N_TILES];
    uint4 nq1[INPLACE_DB ? 1 : N_TILES];
    uint16_t ns0[(INPLACE_DB || SC_DIRECT) ? 1 : N_TILES];
    uint16_t ns1[(INPLACE_DB || SC_DIRECT) ? 1 : N_TILES];
    if constexpr (!INPLACE_DB) {
      if (ch_next < k_chunks) {
        const int kv_n = ch_next * 8 + k_sub;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int r0 = n_base + nt * 8 + row_sub;
          const int r1 = r0 + 4;
          if (kv_n < k_vec4 && r0 < N) {
            nq0[nt] = __ldcs(&qw_vec[(int64_t)r0 * k_vec4 + kv_n]);
            if constexpr (!SC_DIRECT) ns0[nt] = load_scale_raw(r0, kv_n);
          } else {
            nq0[nt] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (!SC_DIRECT) ns0[nt] = 0u;
          }
          if (kv_n < k_vec4 && r1 < N) {
            nq1[nt] = __ldcs(&qw_vec[(int64_t)r1 * k_vec4 + kv_n]);
            if constexpr (!SC_DIRECT) ns1[nt] = load_scale_raw(r1, kv_n);
          } else {
            nq1[nt] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (!SC_DIRECT) ns1[nt] = 0u;
          }
        }
      }
    }

    if constexpr (USE_SA) {
      __syncthreads();
    } else {
      __syncwarp();
    }

    if constexpr (INPLACE_DB) {
      if (ch_next < k_chunks) {
        const int kv_n = ch_next * 8 + k_sub;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int r0 = n_base + nt * 8 + row_sub;
          const int r1 = r0 + 4;
          if (kv_n < k_vec4 && r0 < N) {
            pq0[nt] = __ldcs(&qw_vec[(int64_t)r0 * k_vec4 + kv_n]);
            if constexpr (!SC_DIRECT) ps0[nt] = load_scale_raw(r0, kv_n);
          } else {
            pq0[nt] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (!SC_DIRECT) ps0[nt] = 0u;
          }
          if (kv_n < k_vec4 && r1 < N) {
            pq1[nt] = __ldcs(&qw_vec[(int64_t)r1 * k_vec4 + kv_n]);
            if constexpr (!SC_DIRECT) ps1[nt] = load_scale_raw(r1, kv_n);
          } else {
            pq1[nt] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (!SC_DIRECT) ps1[nt] = 0u;
          }
        }
      }
    }

    const int k_chunk_base = ch * 8;
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const int qidx = st * 4 + qp;
      const int kv = k_chunk_base + qidx;
      const bool kv_ok = (kv < k_vec4);
      const int a_k0 = kv << 2;
      const int sa_k0 = qidx << 2;
      uint4 wv[N_TILES];
      __half2 s2l[N_TILES];
      __half2 s2h[N_TILES];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        wv[nt] = s_qw4[warp][nt * 8 + tid8][qidx];
        uint16_t sp;
        if constexpr (SC_DIRECT) {
          const int r_nt = n_base + nt * 8 + tid8;
          sp = (kv_ok && r_nt < N)
                   ? __ldg(&sc16[(int64_t)r_nt * sc_stride + kv])
                   : 0u;
        } else {
          sp = s_sc[warp][nt * 8 + tid8][qidx];
        }
        if constexpr (GS_MODE == 1) {
          tsuki_fp8_e4m3x2_to_half2_lift15(sp, s2l[nt], s2h[nt]);
        } else {
          const __half s = __ushort_as_half(sp);
          s2l[nt] = __halves2half2(s, s);
          s2h[nt] = s2l[nt];
        }
      }
      __half2 zp2_arr[GS_MODE == 3 ? N_TILES : 1];
      if constexpr (GS_MODE == 3) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int r_nt = n_base + nt * 8 + tid8;
          const int z_val = (kv_ok && r_nt < N)
              ? (((__ldg(&qzeros[(int64_t)(r_nt >> 3) * sc_stride + (kv >> 2)])
                   >> (4 * (r_nt & 7))) & 0xF) + qz_add1)
              : 0;
          const __half zh = __float2half_rn(1024.0f + static_cast<float>(z_val));
          zp2_arr[nt] = __halves2half2(zh, zh);
        }
      }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t b0[N_TILES][2];
        uint32_t b1[N_TILES][2];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          if (kv_ok) {
            const uint32_t w = (ks == 0) ? wv[nt].x
                             : (ks == 1) ? wv[nt].y
                             : (ks == 2) ? wv[nt].z
                                         : wv[nt].w;
            const __half2 s2 = (ks < 2) ? s2l[nt] : s2h[nt];
            const __half2 zp_cur =
                (GS_MODE == 3) ? zp2_arr[nt] : fast_zp2;
            tsuki_unpack_word_to_b2<FORMAT>(w, s2, zp_cur, zp_bias, true,
                                            b0[nt], b1[nt]);
          } else {
            b0[nt][0] = 0u; b0[nt][1] = 0u;
            b1[nt][0] = 0u; b1[nt][1] = 0u;
          }
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          uint4 av;
          if constexpr (USE_SA) {
            av = kv_ok ? s_a[mt * 8 + tid8][sa_k0 + ks]
                       : make_uint4(0u, 0u, 0u, 0u);
          } else {
            av = (kv_ok && m_valid[mt]) ? __ldg(&a_row_ptr[mt][a_k0 + ks])
                                        : make_uint4(0u, 0u, 0u, 0u);
          }
          const uint32_t a0[2] = {av.x, av.y};
          const uint32_t a1[2] = {av.z, av.w};
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            tsuki_mma_m8n8k4_row_col(acc[mt][nt], a0, b0[nt]);
            tsuki_mma_m8n8k4_row_col(acc[mt][nt], a1, b1[nt]);
          }
        }
      }
    }

    if constexpr (USE_SA) {
      __syncthreads();
    } else {
      __syncwarp();
    }
    if constexpr (!INPLACE_DB) {
      if (ch_next < k_chunks) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          pq0[nt] = nq0[nt];
          pq1[nt] = nq1[nt];
          if constexpr (!SC_DIRECT) {
            ps0[nt] = ns0[nt];
            ps1[nt] = ns1[nt];
          }
        }
      }
    }
  }

  // Reduce across the 4 quadpairs in the warp (lanes ^4 and ^8).
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[mt][nt][e] += __shfl_xor_sync(0xffffffffu, acc[mt][nt][e], 4);
        acc[mt][nt][e] += __shfl_xor_sync(0xffffffffu, acc[mt][nt][e], 8);
      }
    }
  }

  const int r0 = (t & 1) + (h << 2);
  const int r1 = r0 + 2;
  const int c0 = (t & 2);
  const int c1 = c0 + 4;
  const float gs_val =
      (FORMAT == 1) ? (128.0f * __ldg(global_scale_ptr)) : 1.0f;

  auto epilogue_scale = [&](float v) -> __half {
    if constexpr (FORMAT == 1) {
      return __float2half_rn(v * gs_val);
    }
    return __float2half_rn(v);
  };

  if constexpr (SPLIT_K_WARPS == 1) {
    if (qp == 0) {
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr0 = m_base + mt * 8 + r0;
        const int mr1 = m_base + mt * 8 + r1;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int nc0 = n_base + nt * 8 + c0;
          const int nc1 = n_base + nt * 8 + c1;
          if (mr0 < M) {
            if (nc0 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * N + nc0]) =
                  __halves2half2(epilogue_scale(acc[mt][nt][0]),
                                 epilogue_scale(acc[mt][nt][1]));
            }
            if (nc1 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * N + nc1]) =
                  __halves2half2(epilogue_scale(acc[mt][nt][4]),
                                 epilogue_scale(acc[mt][nt][5]));
            }
          }
          if (mr1 < M) {
            if (nc0 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * N + nc0]) =
                  __halves2half2(epilogue_scale(acc[mt][nt][2]),
                                 epilogue_scale(acc[mt][nt][3]));
            }
            if (nc1 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * N + nc1]) =
                  __halves2half2(epilogue_scale(acc[mt][nt][6]),
                                 epilogue_scale(acc[mt][nt][7]));
            }
          }
        }
      }
    }
  } else {
    if (qp == 0) {
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int lr0 = mt * 8 + r0;
        const int lr1 = mt * 8 + r1;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int lc0 = nt * 8 + c0;
          const int lc1 = nt * 8 + c1;
          smem_red[n_warp][k_warp][lr0][lc0 + 0] = acc[mt][nt][0];
          smem_red[n_warp][k_warp][lr0][lc0 + 1] = acc[mt][nt][1];
          smem_red[n_warp][k_warp][lr1][lc0 + 0] = acc[mt][nt][2];
          smem_red[n_warp][k_warp][lr1][lc0 + 1] = acc[mt][nt][3];
          smem_red[n_warp][k_warp][lr0][lc1 + 0] = acc[mt][nt][4];
          smem_red[n_warp][k_warp][lr0][lc1 + 1] = acc[mt][nt][5];
          smem_red[n_warp][k_warp][lr1][lc1 + 0] = acc[mt][nt][6];
          smem_red[n_warp][k_warp][lr1][lc1 + 1] = acc[mt][nt][7];
        }
      }
    }
    __syncthreads();
    if (k_warp == 0 && qp == 0) {
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int lr0 = mt * 8 + r0;
        const int lr1 = mt * 8 + r1;
        const int mr0 = m_base + lr0;
        const int mr1 = m_base + lr1;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int lc0 = nt * 8 + c0;
          const int lc1 = nt * 8 + c1;
          const int nc0 = n_base + lc0;
          const int nc1 = n_base + lc1;
          float s00 = acc[mt][nt][0], s01 = acc[mt][nt][1];
          float s10 = acc[mt][nt][2], s11 = acc[mt][nt][3];
          float s04 = acc[mt][nt][4], s05 = acc[mt][nt][5];
          float s14 = acc[mt][nt][6], s15 = acc[mt][nt][7];
#pragma unroll
          for (int kw = 1; kw < SPLIT_K_WARPS; ++kw) {
            s00 += smem_red[n_warp][kw][lr0][lc0 + 0];
            s01 += smem_red[n_warp][kw][lr0][lc0 + 1];
            s10 += smem_red[n_warp][kw][lr1][lc0 + 0];
            s11 += smem_red[n_warp][kw][lr1][lc0 + 1];
            s04 += smem_red[n_warp][kw][lr0][lc1 + 0];
            s05 += smem_red[n_warp][kw][lr0][lc1 + 1];
            s14 += smem_red[n_warp][kw][lr1][lc1 + 0];
            s15 += smem_red[n_warp][kw][lr1][lc1 + 1];
          }
          if (mr0 < M) {
            if (nc0 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * N + nc0]) =
                  __halves2half2(epilogue_scale(s00), epilogue_scale(s01));
            }
            if (nc1 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * N + nc1]) =
                  __halves2half2(epilogue_scale(s04), epilogue_scale(s05));
            }
          }
          if (mr1 < M) {
            if (nc0 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * N + nc0]) =
                  __halves2half2(epilogue_scale(s10), epilogue_scale(s11));
            }
            if (nc1 + 1 < N) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * N + nc1]) =
                  __halves2half2(epilogue_scale(s14), epilogue_scale(s15));
            }
          }
        }
      }
    }
  }
}

// Warp-per-row GEMV kernel for small M (1 <= M <= 4, active_split == 1,
// 16-byte-aligned A). Zero shared memory, 4 warps/CTA for full 80-SM
// saturation on V100, FP32 accumulation, __shfl_down_sync reduction.
template <int FORMAT, int M_VAL>
__global__ __launch_bounds__(tsuki_moon::kGemvThreads)
void tsuki_sm70_marlin_gemv_kernel(
    const __half* __restrict__ a,
    const int32_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const int32_t* __restrict__ qzeros,
    __half* __restrict__ out,
    const float* __restrict__ global_scale_ptr,
    int N, int K,
    int group_size,
    int zp_bias,
    int num_groups,
    int qz_add1) {
  using namespace tsuki_moon;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n_global = blockIdx.x * kGemvWarps + warp;
  if (n_global >= N) {
    return;
  }

  const int k_words = K >> 3;
  const int32_t* qw_row = qweight + (int64_t)n_global * k_words;
  const uint4* a_vec = reinterpret_cast<const uint4*>(a);
  const float tsuki_global_scale_val =
      (global_scale_ptr != nullptr) ? __ldg(global_scale_ptr) : 1.0f;

  float acc[M_VAL];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) {
    acc[m] = 0.0f;
  }

  auto load_scale_zero = [&](int group, float& scale_f, int& zero) {
    if (FORMAT == 0 || FORMAT == 2) {
      const __half* sc = reinterpret_cast<const __half*>(scales);
      scale_f = __half2float(__ldg(&sc[(int64_t)n_global * num_groups + group]));
      zero = zp_bias;
      if (qzeros != nullptr) {
        zero = ((__ldg(&qzeros[(int64_t)(n_global >> 3) * num_groups + group])
                 >> (4 * (n_global & 7))) & 0xF) + qz_add1;
      }
    } else {
      const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(scales);
      // Fold the 2^14 (16384.0f) FP4 raw-encoding lift into the FP32 scale
      // (exact power-of-2 shift; preserves all finite values and NaN).
      scale_f = __half2float(tsuki_fp8_e4m3_to_half(
                    __ldg(&sc8[(int64_t)n_global * num_groups + group]))) *
                16384.0f;
      zero = 0;
    }
  };

  auto accum_word = [&](int w_idx, int32_t word, float scale_f, int zero) {
    float2 wf[4];
    if (FORMAT == 0 || FORMAT == 2) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int j0 = j * 2;
        const int j1 = j * 2 + 1;
        const int shift0 =
            (FORMAT == 0) ? (((j0 >> 1) * 4) + ((j0 & 1) * 16)) : (4 * j0);
        const int shift1 =
            (FORMAT == 0) ? (((j1 >> 1) * 4) + ((j1 & 1) * 16)) : (4 * j1);
        wf[j].x = static_cast<float>(((word >> shift0) & 0xF) - zero);
        wf[j].y = static_cast<float>(((word >> shift1) & 0xF) - zero);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wf[j] = __half22float2(tsuki_fp4x2_to_raw_half2(
            (static_cast<uint32_t>(word) >> (8 * j)) & 0xFFu));
      }
    }

#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      const uint4 av = __ldg(&a_vec[(int64_t)m * k_words + w_idx]);
      const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
      float w_dot = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 af = __half22float2(ah2[j]);
        w_dot = fmaf(af.x, wf[j].x, fmaf(af.y, wf[j].y, w_dot));
      }
      acc[m] = fmaf(scale_f, w_dot, acc[m]);
    }
  };

  const bool vec4_ok = ((k_words & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(qw_row) & 15u) == 0);
  if (vec4_ok) {
    const int k_vec4 = k_words >> 2;
    const uint4* qw_vec = reinterpret_cast<const uint4*>(qw_row);
    const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(scales);
    const bool sc_pair_ok =
        (FORMAT == 1) && (group_size == 16) &&
        ((reinterpret_cast<uintptr_t>(sc8) & 1u) == 0);
    for (int k_vec = lane; k_vec < k_vec4; k_vec += 32) {
      const uint4 qw4 = __ldg(&qw_vec[k_vec]);
      const int32_t w_arr[4] = {
          static_cast<int32_t>(qw4.x),
          static_cast<int32_t>(qw4.y),
          static_cast<int32_t>(qw4.z),
          static_cast<int32_t>(qw4.w),
      };
      const int w_base = k_vec << 2;
      if ((FORMAT == 0 || FORMAT == 2) && group_size == 128) {
        float scale_f;
        int zero;
        load_scale_zero(k_vec >> 2, scale_f, zero);
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
          accum_word(w_base + wi, w_arr[wi], scale_f, zero);
        }
      } else if (sc_pair_ok) {
        const uint16_t sc2 = __ldg(&reinterpret_cast<const uint16_t*>(sc8)[
            (int64_t)n_global * (num_groups >> 1) + k_vec]);
        const float s0 = __half2float(
            tsuki_fp8_e4m3_to_half(static_cast<uint8_t>(sc2 & 0xFFu))) * 16384.0f;
        const float s1 = __half2float(
            tsuki_fp8_e4m3_to_half(static_cast<uint8_t>((sc2 >> 8) & 0xFFu))) * 16384.0f;
        accum_word(w_base + 0, w_arr[0], s0, 0);
        accum_word(w_base + 1, w_arr[1], s0, 0);
        accum_word(w_base + 2, w_arr[2], s1, 0);
        accum_word(w_base + 3, w_arr[3], s1, 0);
      } else {
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
          const int w_idx = w_base + wi;
          float scale_f;
          int zero;
          load_scale_zero(tsuki_group_for_word(w_idx, group_size), scale_f, zero);
          accum_word(w_idx, w_arr[wi], scale_f, zero);
        }
      }
    }
  } else {
    for (int w_idx = lane; w_idx < k_words; w_idx += 32) {
      const int32_t word = __ldg(&qw_row[w_idx]);
      float scale_f;
      int zero;
      load_scale_zero(tsuki_group_for_word(w_idx, group_size), scale_f, zero);
      accum_word(w_idx, word, scale_f, zero);
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      acc[m] += __shfl_down_sync(0xffffffffu, acc[m], offset);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      out[(int64_t)m * N + n_global] =
          __float2half(acc[m] * tsuki_global_scale_val);
    }
  }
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
    int split_k_count,
    int qz_add1) {
  using namespace tsuki_moon;

  __shared__ __half tsuki_smem_a[64][kSmemStride];
  __shared__ __half tsuki_smem_b[kCtaN][kSmemStride];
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

  constexpr int words_per_col = kKTile / 8;
  static_assert(words_per_col == 8, "A/B vectorized staging assumes 8 uint4 per row");
  const int k_words = K >> 3;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> tsuki_acc[kMaxMSub];
#pragma unroll
  for (int mi = 0; mi < kMaxMSub; ++mi) {
    wmma::fill_fragment(tsuki_acc[mi], 0.0f);
  }

  for (int k0 = k_begin; k0 < k_end; k0 += kKTile) {
    // Vectorized uint4 staging of the A tile (zero-padded rows beyond local_m).
    const int a_copy_vecs = (num_m_sub * 16) * words_per_col;
    for (int idx = threadIdx.x; idx < a_copy_vecs; idx += kThreads) {
      const int row = idx >> 3;
      const int w_local = idx & 7;
      const int k_col = k0 + (w_local << 3);
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (row < local_m && k_col < K) {
        val = __ldg(reinterpret_cast<const uint4*>(
            &a[(int64_t)(m_base + row) * K + k_col]));
      }
      *reinterpret_cast<uint4*>(&tsuki_smem_a[row][w_local << 3]) = val;
    }
    // Fused register dequantization of the B tile into shared memory.
    const int b_copy_vecs = kCtaN * words_per_col;
    for (int idx = threadIdx.x; idx < b_copy_vecs; idx += kThreads) {
      const int n_local = idx >> 3;
      const int w_local = idx & 7;
      const int n_global = n_base + n_local;
      const int k_word = (k0 >> 3) + w_local;
      union { uint4 vec; __half h[8]; __half2 h2[4]; } tsuki_b_pack;
      if (n_global < N && k_word < k_words) {
        const int group = tsuki_group_for_word(k_word, group_size);
        const int32_t word =
            __ldg(&qweight[(int64_t)n_global * k_words + k_word]);
        if (FORMAT == 0 || FORMAT == 2) {
          const __half* sc = reinterpret_cast<const __half*>(scales);
          const __half scale = __ldg(&sc[(int64_t)n_global * num_groups + group]);
          const __half2 scale2 = __halves2half2(scale, scale);
          int zero = zp_bias;
          if (qzeros != nullptr) {
            zero = ((__ldg(&qzeros[(int64_t)(n_global >> 3) * num_groups + group])
                     >> (4 * (n_global & 7))) & 0xF) + qz_add1;
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            // FORMAT 0 = ExLlama nibble shuffle; FORMAT 2 = compressed-tensors sequential.
            const int j0 = j * 2;
            const int j1 = j * 2 + 1;
            const int shift0 =
                (FORMAT == 0) ? (((j0 >> 1) * 4) + ((j0 & 1) * 16)) : (4 * j0);
            const int shift1 =
                (FORMAT == 0) ? (((j1 >> 1) * 4) + ((j1 & 1) * 16)) : (4 * j1);
            const __half2 q2 = __halves2half2(
                __int2half_rn(((word >> shift0) & 0xF) - zero),
                __int2half_rn(((word >> shift1) & 0xF) - zero));
            tsuki_b_pack.h2[j] = __hmul2(q2, scale2);
          }
        } else {
          const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(scales);
          const __half scale = tsuki_fp8_e4m3_to_half(
              __ldg(&sc8[(int64_t)n_global * num_groups + group]));
          const __half2 scale2 = __halves2half2(scale, scale);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            tsuki_b_pack.h2[j] = __hmul2(
                tsuki_fp4x2_to_half2((word >> (8 * j)) & 0xFF), scale2);
          }
        }
      } else {
        tsuki_b_pack.vec = make_uint4(0u, 0u, 0u, 0u);
      }
      *reinterpret_cast<uint4*>(&tsuki_smem_b[n_local][w_local << 3]) = tsuki_b_pack.vec;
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
        wmma::load_matrix_sync(tsuki_af, &tsuki_smem_a[mi * 16][kk], kSmemStride);
        wmma::load_matrix_sync(tsuki_bf, &tsuki_smem_b[warp * 16][kk], kSmemStride);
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

// Large prefill reuses each row of B many times. Decode packed weight tiles
// once per N tile into a bounded FP16 scratch buffer and feed cuBLAS HMMA.
// NVFP4 (group_size=16 fast path + general fallback) preserves exact IEEE FP8
// E4M3FN -> FP16 and branchless FP4 E2M1 -> FP16 decoding.
template <bool GS16>
__global__ void unpack_nvfp4_tile(
    const int32_t* __restrict__ weights,
    const uint8_t* __restrict__ scales,
    uint4* __restrict__ tile,
    int64_t words,
    int k_words,
    int num_groups,
    int group_size) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= words) return;
  const uint32_t packed = static_cast<uint32_t>(__ldg(weights + idx));
  uint8_t s_byte;
  if (GS16) {
    // K % 16 == 0 guarantees k_words is even, so idx >> 1 == row * num_groups + group.
    s_byte = __ldg(scales + (idx >> 1));
  } else {
    const int64_t row = idx / k_words;
    const int k_word = static_cast<int>(idx - row * k_words);
    const int group = (k_word * 8) / group_size;
    s_byte = __ldg(scales + row * num_groups + group);
  }
  const __half s = tsuki_fp8_e4m3_to_half(s_byte);
  const __half2 s2 = __halves2half2(s, s);
  union { uint4 vec; __half2 pairs[4]; } result;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    result.pairs[j] = __hmul2(tsuki_fp4x2_to_half2(packed >> (8 * j)), s2);
  }
  tile[idx] = result.vec;
}

template <bool GS16>
__global__ void unpack_nvfp4_tile_gs_fold(
    const int32_t* __restrict__ weights,
    const uint8_t* __restrict__ scales,
    uint4* __restrict__ tile,
    int64_t words,
    int k_words,
    int num_groups,
    int group_size,
    float gs_lift14) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= words) return;
  const uint32_t packed = static_cast<uint32_t>(__ldg(weights + idx));
  uint8_t s_byte;
  if (GS16) {
    s_byte = __ldg(scales + (idx >> 1));
  } else {
    const int64_t row = idx / k_words;
    const int k_word = static_cast<int>(idx - row * k_words);
    const int group = (k_word * 8) / group_size;
    s_byte = __ldg(scales + row * num_groups + group);
  }
  const float s_f = __half2float(tsuki_fp8_e4m3_to_half_lift15(s_byte)) * gs_lift14;
  const __half s_h = __float2half_rn(s_f);
  const __half2 s2 = __halves2half2(s_h, s_h);
  union { uint4 vec; __half2 pairs[4]; } result;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    result.pairs[j] = __hmul2(tsuki_fp4x2_to_raw_half2(packed >> (8 * j)), s2);
  }
  tile[idx] = result.vec;
}

// W4A16 (FORMAT 0 ExLlama nibble shuffle): branchless 0x6400 half2 lift
// computes (q - zero) * scale identically to __int2half_rn(q - zero) * scale
// for all q in [0, 15] and zero in [0, 1023] without -use_fast_math.
template <bool GS128, bool HAS_QZEROS>
__global__ void unpack_w4a16_tile(
    const int32_t* __restrict__ weights,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ qzeros,
    uint4* __restrict__ tile,
    int64_t words,
    int n0,
    int k_words,
    int num_groups,
    int group_size,
    int zp_bias,
    __half fast_zp_sub,
    bool use_fast_zp,
    int qz_add1) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= words) return;
  const uint32_t word = static_cast<uint32_t>(__ldg(weights + idx));

  int64_t row = 0;
  int group = 0;
  __half scale;
  if (GS128 && !HAS_QZEROS) {
    // K % 128 == 0 guarantees k_words % 16 == 0, so idx >> 4 maps directly.
    scale = __ldg(scales + (idx >> 4));
  } else {
    row = idx / k_words;
    const int k_word = static_cast<int>(idx - row * k_words);
    group = GS128 ? (k_word >> 4) : ((k_word * 8) / group_size);
    scale = __ldg(scales + row * num_groups + group);
  }
  const __half2 s2 = __halves2half2(scale, scale);

  union { uint4 vec; __half2 pairs[4]; } result;
  if (!HAS_QZEROS && use_fast_zp) {
    const __half2 sub2 = __halves2half2(fast_zp_sub, fast_zp_sub);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      union { uint32_t u; __half2 h2; } conv;
      conv.u = ((word >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
      result.pairs[j] = __hmul2(__hsub2(conv.h2, sub2), s2);
    }
  } else {
    int zero = zp_bias;
    if (HAS_QZEROS) {
      const int n_global = n0 + static_cast<int>(row);
      zero = ((__ldg(&qzeros[(int64_t)(n_global >> 3) * num_groups + group])
               >> (4 * (n_global & 7))) & 0xF) + qz_add1;
    }
    if (zero >= 0 && zero <= 1023) {
      const __half zsub = __float2half_rn(1024.0f + static_cast<float>(zero));
      const __half2 sub2 = __halves2half2(zsub, zsub);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        union { uint32_t u; __half2 h2; } conv;
        conv.u = ((word >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
        result.pairs[j] = __hmul2(__hsub2(conv.h2, sub2), s2);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int j0 = j * 2;
        const int j1 = j * 2 + 1;
        const int shift0 = ((j0 >> 1) * 4) + ((j0 & 1) * 16);
        const int shift1 = ((j1 >> 1) * 4) + ((j1 & 1) * 16);
        const __half2 q2 = __halves2half2(
            __int2half_rn(static_cast<int>((word >> shift0) & 0xFu) - zero),
            __int2half_rn(static_cast<int>((word >> shift1) & 0xFu) - zero));
        result.pairs[j] = __hmul2(q2, s2);
      }
    }
  }
  tile[idx] = result.vec;
}

// Vectorized FP32 -> FP16 epilogue for NVFP4 (4 elements per thread via
// float4 load / uint2 store) applying on-device FP32 global_scale.
__global__ void scale_nvfp4_tile_vec4(
    const float4* __restrict__ accum,
    const float* __restrict__ global_scale,
    uint2* __restrict__ out,
    int cols4,
    int stride4,
    int rows,
    int64_t total_vec4) {
  const float gs = __ldg(global_scale);
  if (stride4 == cols4) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) return;
    const float4 v = accum[idx];
    union { uint2 u2; __half2 h2[2]; } res;
    res.h2[0] = __float22half2_rn(make_float2(v.x * gs, v.y * gs));
    res.h2[1] = __float22half2_rn(make_float2(v.z * gs, v.w * gs));
    out[idx] = res.u2;
    return;
  }
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c4 >= cols4) return;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    const float4 v = accum[static_cast<int64_t>(row) * cols4 + c4];
    union { uint2 u2; __half2 h2[2]; } res;
    res.h2[0] = __float22half2_rn(make_float2(v.x * gs, v.y * gs));
    res.h2[1] = __float22half2_rn(make_float2(v.z * gs, v.w * gs));
    out[static_cast<int64_t>(row) * stride4 + c4] = res.u2;
  }
}

__global__ void scale_nvfp4_tile_scalar(
    const float* __restrict__ accum,
    const float* __restrict__ global_scale,
    __half* __restrict__ out,
    int cols,
    int stride,
    int rows) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) return;
  const float gs = __ldg(global_scale);
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    out[static_cast<int64_t>(row) * stride + col] =
        __float2half_rn(accum[static_cast<int64_t>(row) * cols + col] * gs);
  }
}

constexpr int64_t kDeqScratchBudgetBytes = 192LL << 20;  // 192 MiB tile cap

static inline int64_t get_dequant_budget_bytes() {
  static const int64_t env_bytes = []() -> int64_t {
    const char* env = std::getenv("TSUKI_SM70_MARLIN_DEQ_BUDGET_MB");
    if (env == nullptr || env[0] == '\0') {
      return -1;
    }
    char* end = nullptr;
    const long long mb = std::strtoll(env, &end, 10);
    if (end == env || mb <= 0) {
      return -1;
    }
    return static_cast<int64_t>(mb) << 20;
  }();
  return (env_bytes > 0) ? env_bytes : kDeqScratchBudgetBytes;
}

static inline bool is_stream_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
  if (cap_err != cudaSuccess) {
    cudaGetLastError();
    return true;
  }
  return cap_status != cudaStreamCaptureStatusNone;
}

// Returns a temporary byte buffer sized exactly to `needed_bytes`. Delegates
// reuse directly to PyTorch's CUDACachingAllocator (fast, graph-pool aware,
// and immediately reclaimable by Decode/KV/activations instead of pinning an
// immortal 160 MiB per-(device, stream) global tensor forever on V100).
static inline torch::Tensor get_dequant_scratch(
    const torch::Tensor& like,
    int device,
    cudaStream_t stream,
    bool capturing,
    int64_t needed_bytes) {
  (void)device;
  (void)stream;
  (void)capturing;
  return torch::empty({needed_bytes}, like.options().dtype(at::kByte));
}

static inline int64_t get_dequant_min_m(int format) {
  static const int64_t env_val = []() -> int64_t {
    const char* env = std::getenv("TSUKI_SM70_MARLIN_DEQUANT_MIN_M");
    if (env == nullptr || env[0] == '\0') {
      return -1;
    }
    char* end = nullptr;
    const long long val = std::strtoll(env, &end, 10);
    if (end == env) {
      return -1;
    }
    return static_cast<int64_t>(val);
  }();
  if (env_val >= 0) {
    return env_val;
  }
  // NVFP4 coal stops at M=64, leaving M=65..127 on slow mma_gemv; switch
  // NVFP4 to dequant+cuBLAS at M=65 (overrideable via env).
  return (format == 1) ? 65 : 128;
}

// Exact finite E4M3FN pair -> 2 x FP16*2^7 half2 without branches.
__device__ __forceinline__ void tsuki_fp8x2_to_half2_lift15_fast(
    uint16_t sp, __half2& s2l, __half2& s2h) {
  const uint32_t s = static_cast<uint32_t>(sp);
  const uint32_t p = ((s & 0x007Fu) << 7) | ((s & 0x0080u) << 8)
                   | ((s & 0x7F00u) << 15) | ((s & 0x8000u) << 16);
  const __half2 lift =
      __halves2half2(__ushort_as_half(0x7800u), __ushort_as_half(0x7800u));
  const __half2 both = __hmul2(*reinterpret_cast<const __half2*>(&p), lift);
  s2l = __low2half2(both);
  s2h = __high2half2(both);
}

// Repack [N, K/8] int32 (uint4 [N, K/32]) and [N, K/16] fp8 (uint16 [N, K/32])
// into Volta m8n8k4 warp-coalesced layout: [N/16, K/128, 2, 32].
// When pair_silu is true, g=0 holds gate row r and g=1 holds up row r + N/2.
__global__ void tsuki_sm70_nvfp4_repack_kernel(
    const uint4* __restrict__ qw_in,
    const uint16_t* __restrict__ sc_in,
    uint4* __restrict__ qw_out,
    uint16_t* __restrict__ sc_out,
    int num_nblk,
    int k_chunks,
    int k_vec4,
    int n_half,
    bool pair_silu) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_nblk) * k_chunks * 64;
  if (idx >= total) return;
  const int lane = static_cast<int>(idx & 31);
  const int64_t q = idx >> 5;
  const int g = static_cast<int>(q & 1);
  const int64_t q2 = q >> 1;
  const int kc = static_cast<int>(q2 % k_chunks);
  const int n_blk = static_cast<int>(q2 / k_chunks);
  const int t = lane & 3;
  const int h = lane >> 4;
  const int qp = (lane >> 2) & 3;
  const int tid8 = t + (h << 2);
  const int row = pair_silu ? ((g ? n_half : 0) + n_blk * 8 + tid8)
                            : (n_blk * 16 + g * 8 + tid8);
  const int kv = kc * 4 + qp;
  const int64_t src_off = static_cast<int64_t>(row) * k_vec4 + kv;
  qw_out[idx] = __ldg(qw_in + src_off);
  sc_out[idx] = __ldg(sc_in + src_off);
}

static inline void tsuki_sm70_nvfp4_repack_inplace(
    torch::Tensor qweight_u8,
    torch::Tensor scales_fp8,
    bool pair_silu) {
  const int64_t N = qweight_u8.size(0);
  const int64_t K = qweight_u8.size(1) * 2;
  TORCH_CHECK(N % 16 == 0 && K % 128 == 0,
              "repack requires N % 16 == 0 and K % 128 == 0");
  const c10::cuda::CUDAGuard guard(qweight_u8.device());
  auto qw_tmp = torch::empty_like(qweight_u8);
  auto sc_tmp = torch::empty_like(scales_fp8);
  const int num_nblk = static_cast<int>(N / 16);
  const int k_vec4 = static_cast<int>(K / 32);
  const int k_chunks = static_cast<int>(K / 128);
  const int64_t total = static_cast<int64_t>(num_nblk) * k_chunks * 64;
  const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
  tsuki_sm70_nvfp4_repack_kernel<<<blocks, 256, 0,
                                   at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(qweight_u8.data_ptr()),
      reinterpret_cast<const uint16_t*>(scales_fp8.data_ptr()),
      reinterpret_cast<uint4*>(qw_tmp.data_ptr()),
      reinterpret_cast<uint16_t*>(sc_tmp.data_ptr()),
      num_nblk, k_chunks, k_vec4, static_cast<int>(N / 2), pair_silu);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  qweight_u8.copy_(qw_tmp);
  scales_fp8.copy_(sc_tmp);
}

// Zero-SMEM pre-repacked m8n8k4 kernel for NVFP4 (M=1..64, optional fused silu_mul).
// Consumes uniform [N/16, K/128, 2, 32] uint4 + uint16_t layout (100% coalesced).
template <int MT, int NT, int WN, int SKW, int UNROLL, int MB, bool FUSED_SILU>
__global__ __launch_bounds__(WN * SKW * 32, MB)
void tsuki_sm70_marlin_repacked_m8n8k4_kernel(
    const __half* __restrict__ a,
    const uint4* __restrict__ qw_p,
    const uint16_t* __restrict__ sc_p,
    __half* __restrict__ out,
    const float* __restrict__ global_scale_ptr,
    int M, int N, int K) {
  static_assert(!FUSED_SILU || (NT == 2 && WN == 1),
                "FUSED_SILU requires NT=2, WN=1");
  constexpr int kBm = MT * 8;
  constexpr int kBnWarp = NT * 8;
  constexpr int kBnCta = WN * kBnWarp;
  __shared__ float smem_red[SKW > 1 ? WN : 1]
                           [SKW > 1 ? SKW : 1]
                           [SKW > 1 ? kBm : 1]
                           [SKW > 1 ? kBnWarp : 1];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int k_warp = (SKW > 1) ? (warp % SKW) : 0;
  const int n_warp = (SKW > 1) ? (warp / SKW) : warp;
  const int t = lane & 3;
  const int h = lane >> 4;
  const int qp = (lane >> 2) & 3;
  const int tid8 = t + (h << 2);
  const int m_base = blockIdx.y * kBm;
  if (m_base >= M) return;

  const int k_vec4 = K >> 5;
  const int k_chunks = k_vec4 >> 2;
  const int k_vec_a = K >> 3;
  const uint4* a_vec = reinterpret_cast<const uint4*>(a);
  const uint4* a_row_ptr[MT];
  bool m_valid[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int mr = m_base + mt * 8 + tid8;
    m_valid[mt] = (mr < M);
    a_row_ptr[mt] = a_vec + (int64_t)(m_valid[mt] ? mr : 0) * k_vec_a;
  }

  // Uniform [N/16, k_chunks, 2, 32] addressing for both WN*NT=1 and WN*NT=2.
  const int64_t kc_stride = 64;
  const int64_t nblk_stride = static_cast<int64_t>(k_chunks) * 64;
  int64_t base_off;
  int n_out_base;
  if constexpr (WN * NT == 1) {
    const int n_blk = blockIdx.x >> 1;
    const int g = blockIdx.x & 1;
    base_off = static_cast<int64_t>(n_blk) * nblk_stride + g * 32 + lane;
    n_out_base = blockIdx.x * 8;
  } else {
    const int n_blk = blockIdx.x;
    base_off = static_cast<int64_t>(n_blk) * nblk_stride + n_warp * NT * 32 + lane;
    n_out_base = FUSED_SILU ? (n_blk * 8) : (n_blk * 16 + n_warp * kBnWarp);
  }
  const uint4* qwp = qw_p + base_off;
  const uint16_t* scp = sc_p + base_off;

  float acc[MT][NT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[mt][nt][e] = 0.0f;

  uint4 pq[UNROLL][NT];
  uint16_t ps[UNROLL][NT];
  int kc = k_warp;
#pragma unroll
  for (int u = 0; u < UNROLL; ++u) {
    const int kcu = kc + u * SKW;
    if (kcu < k_chunks) {
      const int64_t off = static_cast<int64_t>(kcu) * kc_stride;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        pq[u][nt] = __ldcs(qwp + off + nt * 32);
        ps[u][nt] = __ldcs(scp + off + nt * 32);
      }
    }
  }

  for (; kc < k_chunks; kc += SKW * UNROLL) {
    uint4 nq[UNROLL][NT];
    uint16_t ns[UNROLL][NT];
    const int kc_next = kc + SKW * UNROLL;
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int kcu = kc_next + u * SKW;
      if (kcu < k_chunks) {
        const int64_t off = static_cast<int64_t>(kcu) * kc_stride;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          nq[u][nt] = __ldcs(qwp + off + nt * 32);
          ns[u][nt] = __ldcs(scp + off + nt * 32);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int kcu = kc + u * SKW;
      if (kcu < k_chunks) {
        const int a_k0 = ((kcu << 2) + qp) << 2;
        __half2 s2l[NT], s2h[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          tsuki_fp8x2_to_half2_lift15_fast(ps[u][nt], s2l[nt], s2h[nt]);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t b0[NT][2], b1[NT][2];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const uint32_t w = (ks == 0) ? pq[u][nt].x
                             : (ks == 1) ? pq[u][nt].y
                             : (ks == 2) ? pq[u][nt].z
                                         : pq[u][nt].w;
            const __half2 s2 = (ks < 2) ? s2l[nt] : s2h[nt];
            __half2 h0 = __hmul2(tsuki_fp4x2_to_raw_half2(w), s2);
            __half2 h1 = __hmul2(tsuki_fp4x2_to_raw_half2(w >> 8), s2);
            __half2 h2 = __hmul2(tsuki_fp4x2_to_raw_half2(w >> 16), s2);
            __half2 h3 = __hmul2(tsuki_fp4x2_to_raw_half2(w >> 24), s2);
            b0[nt][0] = *reinterpret_cast<uint32_t*>(&h0);
            b0[nt][1] = *reinterpret_cast<uint32_t*>(&h1);
            b1[nt][0] = *reinterpret_cast<uint32_t*>(&h2);
            b1[nt][1] = *reinterpret_cast<uint32_t*>(&h3);
          }
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint4 av = m_valid[mt] ? __ldg(&a_row_ptr[mt][a_k0 + ks])
                                         : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t a0[2] = {av.x, av.y};
            const uint32_t a1[2] = {av.z, av.w};
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              tsuki_mma_m8n8k4_row_col(acc[mt][nt], a0, b0[nt]);
              tsuki_mma_m8n8k4_row_col(acc[mt][nt], a1, b1[nt]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        pq[u][nt] = nq[u][nt];
        ps[u][nt] = ns[u][nt];
      }
  }

#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[mt][nt][e] += __shfl_xor_sync(0xffffffffu, acc[mt][nt][e], 4);
        acc[mt][nt][e] += __shfl_xor_sync(0xffffffffu, acc[mt][nt][e], 8);
      }

  const int r0 = (t & 1) + (h << 2);
  const int r1 = r0 + 2;
  const int c0 = (t & 2);
  const int c1 = c0 + 4;
  const float gs_val = 128.0f * __ldg(global_scale_ptr);
  const int out_stride = FUSED_SILU ? (N >> 1) : N;

  auto silu_mul_h = [&](float g, float u) -> __half {
    const float gf = g * gs_val;
    const float uf = u * gs_val;
    return __float2half_rn((gf / (1.0f + __expf(-gf))) * uf);
  };

  if constexpr (SKW == 1) {
    if (qp == 0) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int mr0 = m_base + mt * 8 + r0;
        const int mr1 = m_base + mt * 8 + r1;
        if constexpr (FUSED_SILU) {
          const int nc0 = n_out_base + c0;
          const int nc1 = n_out_base + c1;
          if (mr0 < M) {
            *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * out_stride + nc0]) =
                __halves2half2(silu_mul_h(acc[mt][0][0], acc[mt][1][0]),
                               silu_mul_h(acc[mt][0][1], acc[mt][1][1]));
            *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * out_stride + nc1]) =
                __halves2half2(silu_mul_h(acc[mt][0][4], acc[mt][1][4]),
                               silu_mul_h(acc[mt][0][5], acc[mt][1][5]));
          }
          if (mr1 < M) {
            *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * out_stride + nc0]) =
                __halves2half2(silu_mul_h(acc[mt][0][2], acc[mt][1][2]),
                               silu_mul_h(acc[mt][0][3], acc[mt][1][3]));
            *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * out_stride + nc1]) =
                __halves2half2(silu_mul_h(acc[mt][0][6], acc[mt][1][6]),
                               silu_mul_h(acc[mt][0][7], acc[mt][1][7]));
          }
        } else {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int nc0 = n_out_base + nt * 8 + c0;
            const int nc1 = nc0 + 4;
            if (mr0 < M) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * out_stride + nc0]) =
                  __halves2half2(__float2half_rn(acc[mt][nt][0] * gs_val),
                                 __float2half_rn(acc[mt][nt][1] * gs_val));
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * out_stride + nc1]) =
                  __halves2half2(__float2half_rn(acc[mt][nt][4] * gs_val),
                                 __float2half_rn(acc[mt][nt][5] * gs_val));
            }
            if (mr1 < M) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * out_stride + nc0]) =
                  __halves2half2(__float2half_rn(acc[mt][nt][2] * gs_val),
                                 __float2half_rn(acc[mt][nt][3] * gs_val));
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * out_stride + nc1]) =
                  __halves2half2(__float2half_rn(acc[mt][nt][6] * gs_val),
                                 __float2half_rn(acc[mt][nt][7] * gs_val));
            }
          }
        }
      }
    }
  } else {
    if (qp == 0) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr0 = mt * 8 + r0;
        const int lr1 = mt * 8 + r1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int lc0 = nt * 8 + c0;
          const int lc1 = lc0 + 4;
          smem_red[n_warp][k_warp][lr0][lc0] = acc[mt][nt][0];
          smem_red[n_warp][k_warp][lr0][lc0 + 1] = acc[mt][nt][1];
          smem_red[n_warp][k_warp][lr1][lc0] = acc[mt][nt][2];
          smem_red[n_warp][k_warp][lr1][lc0 + 1] = acc[mt][nt][3];
          smem_red[n_warp][k_warp][lr0][lc1] = acc[mt][nt][4];
          smem_red[n_warp][k_warp][lr0][lc1 + 1] = acc[mt][nt][5];
          smem_red[n_warp][k_warp][lr1][lc1] = acc[mt][nt][6];
          smem_red[n_warp][k_warp][lr1][lc1 + 1] = acc[mt][nt][7];
        }
      }
    }
    __syncthreads();
    if (k_warp == 0 && qp == 0) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr0 = mt * 8 + r0;
        const int lr1 = mt * 8 + r1;
        const int mr0 = m_base + lr0;
        const int mr1 = m_base + lr1;
        if constexpr (FUSED_SILU) {
          float g00 = acc[mt][0][0], g01 = acc[mt][0][1], g10 = acc[mt][0][2], g11 = acc[mt][0][3];
          float g04 = acc[mt][0][4], g05 = acc[mt][0][5], g14 = acc[mt][0][6], g15 = acc[mt][0][7];
          float u00 = acc[mt][1][0], u01 = acc[mt][1][1], u10 = acc[mt][1][2], u11 = acc[mt][1][3];
          float u04 = acc[mt][1][4], u05 = acc[mt][1][5], u14 = acc[mt][1][6], u15 = acc[mt][1][7];
#pragma unroll
          for (int kw = 1; kw < SKW; ++kw) {
            g00 += smem_red[n_warp][kw][lr0][c0];     g01 += smem_red[n_warp][kw][lr0][c0 + 1];
            g10 += smem_red[n_warp][kw][lr1][c0];     g11 += smem_red[n_warp][kw][lr1][c0 + 1];
            g04 += smem_red[n_warp][kw][lr0][c1];     g05 += smem_red[n_warp][kw][lr0][c1 + 1];
            g14 += smem_red[n_warp][kw][lr1][c1];     g15 += smem_red[n_warp][kw][lr1][c1 + 1];
            u00 += smem_red[n_warp][kw][lr0][8 + c0]; u01 += smem_red[n_warp][kw][lr0][8 + c0 + 1];
            u10 += smem_red[n_warp][kw][lr1][8 + c0]; u11 += smem_red[n_warp][kw][lr1][8 + c0 + 1];
            u04 += smem_red[n_warp][kw][lr0][8 + c1]; u05 += smem_red[n_warp][kw][lr0][8 + c1 + 1];
            u14 += smem_red[n_warp][kw][lr1][8 + c1]; u15 += smem_red[n_warp][kw][lr1][8 + c1 + 1];
          }
          const int nc0 = n_out_base + c0;
          const int nc1 = n_out_base + c1;
          if (mr0 < M) {
            *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * out_stride + nc0]) =
                __halves2half2(silu_mul_h(g00, u00), silu_mul_h(g01, u01));
            *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * out_stride + nc1]) =
                __halves2half2(silu_mul_h(g04, u04), silu_mul_h(g05, u05));
          }
          if (mr1 < M) {
            *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * out_stride + nc0]) =
                __halves2half2(silu_mul_h(g10, u10), silu_mul_h(g11, u11));
            *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * out_stride + nc1]) =
                __halves2half2(silu_mul_h(g14, u14), silu_mul_h(g15, u15));
          }
        } else {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int lc0 = nt * 8 + c0;
            const int lc1 = lc0 + 4;
            const int nc0 = n_out_base + lc0;
            const int nc1 = n_out_base + lc1;
            float s00 = acc[mt][nt][0], s01 = acc[mt][nt][1], s10 = acc[mt][nt][2], s11 = acc[mt][nt][3];
            float s04 = acc[mt][nt][4], s05 = acc[mt][nt][5], s14 = acc[mt][nt][6], s15 = acc[mt][nt][7];
#pragma unroll
            for (int kw = 1; kw < SKW; ++kw) {
              s00 += smem_red[n_warp][kw][lr0][lc0];     s01 += smem_red[n_warp][kw][lr0][lc0 + 1];
              s10 += smem_red[n_warp][kw][lr1][lc0];     s11 += smem_red[n_warp][kw][lr1][lc0 + 1];
              s04 += smem_red[n_warp][kw][lr0][lc1];     s05 += smem_red[n_warp][kw][lr0][lc1 + 1];
              s14 += smem_red[n_warp][kw][lr1][lc1];     s15 += smem_red[n_warp][kw][lr1][lc1 + 1];
            }
            if (mr0 < M) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * out_stride + nc0]) =
                  __halves2half2(__float2half_rn(s00 * gs_val), __float2half_rn(s01 * gs_val));
              *reinterpret_cast<__half2*>(&out[(int64_t)mr0 * out_stride + nc1]) =
                  __halves2half2(__float2half_rn(s04 * gs_val), __float2half_rn(s05 * gs_val));
            }
            if (mr1 < M) {
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * out_stride + nc0]) =
                  __halves2half2(__float2half_rn(s10 * gs_val), __float2half_rn(s11 * gs_val));
              *reinterpret_cast<__half2*>(&out[(int64_t)mr1 * out_stride + nc1]) =
                  __halves2half2(__float2half_rn(s14 * gs_val), __float2half_rn(s15 * gs_val));
            }
          }
        }
      }
    }
  }
}

// 1-warp/CTA L2-shared repacked m8n8k4 kernel for medium batches (M=33..224).
// Maps m_grp to blockIdx.x and n_tile to blockIdx.y so all m_grps reading the
// same NVFP4 weight tile execute concurrently and hit L2.
template <int MT, int MB, bool FUSED_SILU, bool PERSIST = false>
__global__ __launch_bounds__(32, MB)
void tsuki_sm70_marlin_repacked_m8n8k4_gy_kernel(
    const __half* __restrict__ a,
    const uint4* __restrict__ qw_p,
    const uint16_t* __restrict__ sc_p,
    __half* __restrict__ out,
    const float* __restrict__ global_scale_ptr,
    int M, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int t = lane & 3;
  const int h = lane >> 4;
  const int qp = (lane >> 2) & 3;
  const int tid8 = t + (h << 2);
  const int m_warp_base = blockIdx.x * (MT * 8);
  if (m_warp_base >= M) return;

  const int k_chunks = K >> 7;
  const int k_vec_a = K >> 3;
  const int n_tiles = N >> 4;
  const int64_t nblk_stride = static_cast<int64_t>(k_chunks) * 64;
  const uint4* a_vec = reinterpret_cast<const uint4*>(a);
  const uint4* a_row_ptr[MT];
  bool m_valid[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int mr = m_warp_base + mt * 8 + tid8;
    m_valid[mt] = (mr < M);
    a_row_ptr[mt] = a_vec + static_cast<int64_t>(m_valid[mt] ? mr : 0) * k_vec_a;
  }

  const int r0 = (t & 1) + (h << 2);
  const int r1 = r0 + 2;
  const int c0 = (t & 2);
  const int c1 = c0 + 4;
  const float gs_val = 128.0f * __ldg(global_scale_ptr);
  const int out_stride = FUSED_SILU ? (N >> 1) : N;
  auto silu_mul_h = [&](float g, float u) -> __half {
    const float gf = g * gs_val;
    const float uf = u * gs_val;
    return __float2half_rn((gf / (1.0f + __expf(-gf))) * uf);
  };
  const int n_step = PERSIST ? static_cast<int>(gridDim.y) : n_tiles;
  for (int n_tile = static_cast<int>(blockIdx.y); n_tile < n_tiles; n_tile += n_step) {
    float acc[MT][2][8];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[mt][nt][e] = 0.0f;

    const int64_t bo = static_cast<int64_t>(n_tile) * nblk_stride + lane;
    const uint4* qwp0 = qw_p + bo;
    const uint4* qwp1 = qwp0 + 32;
    const uint16_t* scp0 = sc_p + bo;
    const uint16_t* scp1 = scp0 + 32;
    uint4 pq0 = __ldg(qwp0);
    uint4 pq1 = __ldg(qwp1);
    uint16_t ps0 = __ldg(scp0);
    uint16_t ps1 = __ldg(scp1);

    for (int kc = 0; kc < k_chunks; ++kc) {
      uint4 nq0, nq1;
      uint16_t ns0 = 0, ns1 = 0;
      if (kc + 1 < k_chunks) {
        const int64_t off = static_cast<int64_t>(kc + 1) * 64;
        nq0 = __ldg(qwp0 + off);
        nq1 = __ldg(qwp1 + off);
        ns0 = __ldg(scp0 + off);
        ns1 = __ldg(scp1 + off);
      }
      __half2 s2l[2], s2h[2];
      tsuki_fp8x2_to_half2_lift15_fast(ps0, s2l[0], s2h[0]);
      tsuki_fp8x2_to_half2_lift15_fast(ps1, s2l[1], s2h[1]);
      const int a_k0 = ((kc << 2) + qp) << 2;
      const uint32_t w0s[4] = {pq0.x, pq0.y, pq0.z, pq0.w};
      const uint32_t w1s[4] = {pq1.x, pq1.y, pq1.z, pq1.w};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint4 avs[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          avs[mt] = m_valid[mt] ? __ldg(&a_row_ptr[mt][a_k0 + ks])
                                : make_uint4(0u, 0u, 0u, 0u);
        }
        uint32_t b0[2][2], b1[2][2];
        const uint32_t ws[2] = {w0s[ks], w1s[ks]};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const __half2 s2 = (ks < 2) ? s2l[nt] : s2h[nt];
          __half2 h0 = __hmul2(tsuki_fp4x2_to_raw_half2(ws[nt]), s2);
          __half2 h1 = __hmul2(tsuki_fp4x2_to_raw_half2(ws[nt] >> 8), s2);
          __half2 h2 = __hmul2(tsuki_fp4x2_to_raw_half2(ws[nt] >> 16), s2);
          __half2 h3 = __hmul2(tsuki_fp4x2_to_raw_half2(ws[nt] >> 24), s2);
          b0[nt][0] = *reinterpret_cast<uint32_t*>(&h0);
          b0[nt][1] = *reinterpret_cast<uint32_t*>(&h1);
          b1[nt][0] = *reinterpret_cast<uint32_t*>(&h2);
          b1[nt][1] = *reinterpret_cast<uint32_t*>(&h3);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t a0[2] = {avs[mt].x, avs[mt].y};
          const uint32_t a1[2] = {avs[mt].z, avs[mt].w};
          tsuki_mma_m8n8k4_row_col(acc[mt][0], a0, b0[0]);
          tsuki_mma_m8n8k4_row_col(acc[mt][0], a1, b1[0]);
          tsuki_mma_m8n8k4_row_col(acc[mt][1], a0, b0[1]);
          tsuki_mma_m8n8k4_row_col(acc[mt][1], a1, b1[1]);
        }
      }
      pq0 = nq0;
      pq1 = nq1;
      ps0 = ns0;
      ps1 = ns1;
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          acc[mt][nt][e] += __shfl_xor_sync(0xffffffffu, acc[mt][nt][e], 4);
          acc[mt][nt][e] += __shfl_xor_sync(0xffffffffu, acc[mt][nt][e], 8);
        }
    if (qp == 0) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int mr0 = m_warp_base + mt * 8 + r0;
        const int mr1 = m_warp_base + mt * 8 + r1;
        if constexpr (FUSED_SILU) {
          const int nc0 = n_tile * 8 + c0;
          const int nc1 = nc0 + 4;
          if (mr0 < M) {
            *reinterpret_cast<__half2*>(&out[static_cast<int64_t>(mr0) * out_stride + nc0]) =
                __halves2half2(silu_mul_h(acc[mt][0][0], acc[mt][1][0]),
                               silu_mul_h(acc[mt][0][1], acc[mt][1][1]));
            *reinterpret_cast<__half2*>(&out[static_cast<int64_t>(mr0) * out_stride + nc1]) =
                __halves2half2(silu_mul_h(acc[mt][0][4], acc[mt][1][4]),
                               silu_mul_h(acc[mt][0][5], acc[mt][1][5]));
          }
          if (mr1 < M) {
            *reinterpret_cast<__half2*>(&out[static_cast<int64_t>(mr1) * out_stride + nc0]) =
                __halves2half2(silu_mul_h(acc[mt][0][2], acc[mt][1][2]),
                               silu_mul_h(acc[mt][0][3], acc[mt][1][3]));
            *reinterpret_cast<__half2*>(&out[static_cast<int64_t>(mr1) * out_stride + nc1]) =
                __halves2half2(silu_mul_h(acc[mt][0][6], acc[mt][1][6]),
                               silu_mul_h(acc[mt][0][7], acc[mt][1][7]));
          }
        } else {
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int nc0 = n_tile * 16 + nt * 8 + c0;
            const int nc1 = nc0 + 4;
            if (mr0 < M) {
              *reinterpret_cast<__half2*>(&out[static_cast<int64_t>(mr0) * out_stride + nc0]) =
                  __halves2half2(__float2half_rn(acc[mt][nt][0] * gs_val),
                                 __float2half_rn(acc[mt][nt][1] * gs_val));
              *reinterpret_cast<__half2*>(&out[static_cast<int64_t>(mr0) * out_stride + nc1]) =
                  __halves2half2(__float2half_rn(acc[mt][nt][4] * gs_val),
                                 __float2half_rn(acc[mt][nt][5] * gs_val));
            }
            if (mr1 < M) {
              *reinterpret_cast<__half2*>(&out[static_cast<int64_t>(mr1) * out_stride + nc0]) =
                  __halves2half2(__float2half_rn(acc[mt][nt][2] * gs_val),
                                 __float2half_rn(acc[mt][nt][3] * gs_val));
              *reinterpret_cast<__half2*>(&out[static_cast<int64_t>(mr1) * out_stride + nc1]) =
                  __halves2half2(__float2half_rn(acc[mt][nt][6] * gs_val),
                                 __float2half_rn(acc[mt][nt][7] * gs_val));
            }
          }
        }
      }
    }
    if constexpr (!PERSIST) break;
  }
}

// Coalesced unpack of [n0, n0 + cols) from repacked [N/16, K/128, 2, 32] into
// row-major FP16 [cols, K] for cuBLAS prefill. One warp per (n_blk, g, kc)
// transposes [8, 128] in SMEM so global stores are 256B contiguous lines.
template <bool GS_FOLD, int G_SEL>
__global__ void unpack_nvfp4_repacked_tile_kernel(
    const uint4* __restrict__ qw_p,
    const uint16_t* __restrict__ sc_p,
    uint4* __restrict__ tile,
    int64_t total_grps,
    int n0,
    int k_chunks,
    int k_vec4,
    float gs_lift14) {
  __shared__ uint4 s_t[4][8][16];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t grp_id = static_cast<int64_t>(blockIdx.x) * 4 + wid;
  if (grp_id >= total_grps) return;
  const int t = lane & 3;
  const int h = lane >> 4;
  const int qp = (lane >> 2) & 3;
  const int tid8 = t + (h << 2);
  int n_blk, g, kc, local_row0;
  if constexpr (G_SEL < 0) {
    g = static_cast<int>(grp_id & 1);
    const int64_t q2 = grp_id >> 1;
    kc = static_cast<int>(q2 % k_chunks);
    const int lb = static_cast<int>(q2 / k_chunks);
    n_blk = (n0 >> 4) + lb;
    local_row0 = lb * 16 + g * 8;
  } else {
    g = G_SEL;
    kc = static_cast<int>(grp_id % k_chunks);
    const int lb = static_cast<int>(grp_id / k_chunks);
    n_blk = (n0 >> 3) + lb;
    local_row0 = lb * 8;
  }
  const int64_t src_off = ((static_cast<int64_t>(n_blk) * k_chunks + kc) * 2 + g) * 32 + lane;
  const uint4 wv = __ldg(qw_p + src_off);
  const uint16_t sp = __ldg(sc_p + src_off);
  __half2 s_use0, s_use1;
  if constexpr (GS_FOLD) {
    __half2 s2l, s2h;
    tsuki_fp8x2_to_half2_lift15_fast(sp, s2l, s2h);
    const __half h0 = __float2half_rn(__half2float(__low2half(s2l)) * gs_lift14);
    const __half h1 = __float2half_rn(__half2float(__low2half(s2h)) * gs_lift14);
    s_use0 = __halves2half2(h0, h0);
    s_use1 = __halves2half2(h1, h1);
  } else {
    const __half h0 = tsuki_fp8_e4m3_to_half(static_cast<uint8_t>(sp & 0xFFu));
    const __half h1 = tsuki_fp8_e4m3_to_half(static_cast<uint8_t>(sp >> 8));
    s_use0 = __halves2half2(h0, h0);
    s_use1 = __halves2half2(h1, h1);
  }
  const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __half2 s2 = (j < 2) ? s_use0 : s_use1;
    union { uint4 vec; __half2 pairs[4]; } res;
    if constexpr (GS_FOLD) {
      res.pairs[0] = __hmul2(tsuki_fp4x2_to_raw_half2(words[j]), s2);
      res.pairs[1] = __hmul2(tsuki_fp4x2_to_raw_half2(words[j] >> 8), s2);
      res.pairs[2] = __hmul2(tsuki_fp4x2_to_raw_half2(words[j] >> 16), s2);
      res.pairs[3] = __hmul2(tsuki_fp4x2_to_raw_half2(words[j] >> 24), s2);
    } else {
      res.pairs[0] = __hmul2(tsuki_fp4x2_to_half2(words[j]), s2);
      res.pairs[1] = __hmul2(tsuki_fp4x2_to_half2(words[j] >> 8), s2);
      res.pairs[2] = __hmul2(tsuki_fp4x2_to_half2(words[j] >> 16), s2);
      res.pairs[3] = __hmul2(tsuki_fp4x2_to_half2(words[j] >> 24), s2);
    }
    s_t[wid][tid8][qp * 4 + j] = res.vec;
  }
  __syncwarp();
#pragma unroll
  for (int r = 0; r < 8; r += 2) {
    const int lr = r + (lane >> 4);
    const int lc = lane & 15;
    tile[(static_cast<int64_t>(local_row0 + lr) * k_vec4 + kc * 4) * 4 + lc] =
        s_t[wid][lr][lc];
  }
}

__global__ void tsuki_silu_mul_inplace_vec8_kernel(
    uint4* __restrict__ g_inout,
    const uint4* __restrict__ u_in,
    int cols8,
    int g_stride8,
    int rows,
    int64_t total_vec8) {
  if (g_stride8 == cols8) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_vec8) return;
    uint4 gv = g_inout[i];
    const uint4 uv = u_in[i];
    __half2* gh = reinterpret_cast<__half2*>(&gv);
    const __half2* uh = reinterpret_cast<const __half2*>(&uv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gf = __half22float2(gh[j]);
      const float2 uf = __half22float2(uh[j]);
      gh[j] = __halves2half2(
          __float2half_rn((gf.x / (1.0f + __expf(-gf.x))) * uf.x),
          __float2half_rn((gf.y / (1.0f + __expf(-gf.y))) * uf.y));
    }
    g_inout[i] = gv;
    return;
  }
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c8 >= cols8) return;
  for (int r = blockIdx.y; r < rows; r += gridDim.y) {
    const int64_t gi = static_cast<int64_t>(r) * g_stride8 + c8;
    const int64_t ui = static_cast<int64_t>(r) * cols8 + c8;
    uint4 gv = g_inout[gi];
    const uint4 uv = u_in[ui];
    __half2* gh = reinterpret_cast<__half2*>(&gv);
    const __half2* uh = reinterpret_cast<const __half2*>(&uv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gf = __half22float2(gh[j]);
      const float2 uf = __half22float2(uh[j]);
      gh[j] = __halves2half2(
          __float2half_rn((gf.x / (1.0f + __expf(-gf.x))) * uf.x),
          __float2half_rn((gf.y / (1.0f + __expf(-gf.y))) * uf.y));
    }
    g_inout[gi] = gv;
  }
}

template <int SKW>
__global__ __launch_bounds__(SKW * 32)
void tsuki_fp16_gemv_m8_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int M, int N, int K) {
  __shared__ float s_red[SKW][8][8];
  const int lane = threadIdx.x & 31;
  const int kw = threadIdx.x >> 5;
  const int t = lane & 3;
  const int h = lane >> 4;
  const int qp = (lane >> 2) & 3;
  const int tid8 = t + (h << 2);
  const int k_u4 = K >> 3;
  const bool mv = (tid8 < M);
  const uint4* av = reinterpret_cast<const uint4*>(a) +
                    static_cast<int64_t>(mv ? tid8 : 0) * k_u4;
  const uint4* wv = reinterpret_cast<const uint4*>(w) +
                    static_cast<int64_t>(blockIdx.x * 8 + tid8) * k_u4;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  constexpr int stk = SKW * 4;
  int kv = kw * 4 + qp;
  uint4 pa = (kv < k_u4 && mv) ? __ldg(av + kv) : make_uint4(0u, 0u, 0u, 0u);
  uint4 pw = (kv < k_u4) ? __ldcs(wv + kv) : make_uint4(0u, 0u, 0u, 0u);
  for (; kv < k_u4; kv += stk) {
    const int kvn = kv + stk;
    const uint4 na = (kvn < k_u4 && mv) ? __ldg(av + kvn) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 nw = (kvn < k_u4) ? __ldcs(wv + kvn) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t a0[2] = {pa.x, pa.y};
    const uint32_t a1[2] = {pa.z, pa.w};
    const uint32_t b0[2] = {pw.x, pw.y};
    const uint32_t b1[2] = {pw.z, pw.w};
    tsuki_mma_m8n8k4_row_col(acc, a0, b0);
    tsuki_mma_m8n8k4_row_col(acc, a1, b1);
    pa = na;
    pw = nw;
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], 4);
    acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], 8);
  }
  const int r0 = (t & 1) + (h << 2);
  const int r1 = r0 + 2;
  const int c0 = (t & 2);
  const int c1 = c0 + 4;
  if (qp == 0) {
    s_red[kw][r0][c0] = acc[0]; s_red[kw][r0][c0 + 1] = acc[1];
    s_red[kw][r1][c0] = acc[2]; s_red[kw][r1][c0 + 1] = acc[3];
    s_red[kw][r0][c1] = acc[4]; s_red[kw][r0][c1 + 1] = acc[5];
    s_red[kw][r1][c1] = acc[6]; s_red[kw][r1][c1 + 1] = acc[7];
  }
  __syncthreads();
  if (kw == 0 && qp == 0) {
    float s00 = acc[0], s01 = acc[1], s10 = acc[2], s11 = acc[3];
    float s04 = acc[4], s05 = acc[5], s14 = acc[6], s15 = acc[7];
#pragma unroll
    for (int k = 1; k < SKW; ++k) {
      s00 += s_red[k][r0][c0]; s01 += s_red[k][r0][c0 + 1];
      s10 += s_red[k][r1][c0]; s11 += s_red[k][r1][c0 + 1];
      s04 += s_red[k][r0][c1]; s05 += s_red[k][r0][c1 + 1];
      s14 += s_red[k][r1][c1]; s15 += s_red[k][r1][c1 + 1];
    }
    const int nc0 = blockIdx.x * 8 + c0;
    const int nc1 = nc0 + 4;
    if (r0 < M) {
      *reinterpret_cast<__half2*>(&out[r0 * N + nc0]) =
          __halves2half2(__float2half_rn(s00), __float2half_rn(s01));
      *reinterpret_cast<__half2*>(&out[r0 * N + nc1]) =
          __halves2half2(__float2half_rn(s04), __float2half_rn(s05));
    }
    if (r1 < M) {
      *reinterpret_cast<__half2*>(&out[r1 * N + nc0]) =
          __halves2half2(__float2half_rn(s10), __float2half_rn(s11));
      *reinterpret_cast<__half2*>(&out[r1 * N + nc1]) =
          __halves2half2(__float2half_rn(s14), __float2half_rn(s15));
    }
  }
}

template <bool FP32_IN>
__global__ void tsuki_silu_mul_pair_kernel(
    const void* __restrict__ g_in,
    const void* __restrict__ u_in,
    const float* __restrict__ gs_ptr,
    __half* __restrict__ out,
    int cols,
    int out_stride,
    int rows) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const float gs = FP32_IN ? __ldg(gs_ptr) : 1.0f;
  for (int r = blockIdx.y; r < rows; r += gridDim.y) {
    const int64_t in_idx = static_cast<int64_t>(r) * cols + c;
    float gf, uf;
    if constexpr (FP32_IN) {
      gf = static_cast<const float*>(g_in)[in_idx] * gs;
      uf = static_cast<const float*>(u_in)[in_idx] * gs;
    } else {
      gf = __half2float(static_cast<const __half*>(g_in)[in_idx]);
      uf = __half2float(static_cast<const __half*>(u_in)[in_idx]);
    }
    out[static_cast<int64_t>(r) * out_stride + c] =
        __float2half_rn((gf / (1.0f + __expf(-gf))) * uf);
  }
}

static inline torch::Tensor tsuki_sm70_nvfp4_repacked_launch(
    torch::Tensor a,
    torch::Tensor qweight,
    torch::Tensor scales,
    torch::Tensor global_scale,
    int64_t group_size,
    int64_t split_k,
    double gs_fold_val,
    bool pair_silu) {
  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = qweight.size(0);
  TORCH_CHECK(group_size == 16 && N % 16 == 0 && K % 128 == 0 && split_k <= 1,
              "repacked NVFP4 requires gs=16, N%16==0, K%128==0, split_k<=1");
  const int64_t out_n = pair_silu ? (N >> 1) : N;
  auto out = torch::empty({M, out_n}, a.options());
  if (M == 0 || out_n == 0) return out;
  const int device = a.get_device();
  c10::cuda::OptionalCUDAGuard guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const float* gs_ptr = global_scale.data_ptr<float>();
  const auto* a_ptr = reinterpret_cast<const __half*>(a.data_ptr<at::Half>());
  const auto* qw_p = reinterpret_cast<const uint4*>(qweight.data_ptr());
  const auto* sc_p = reinterpret_cast<const uint16_t*>(scales.data_ptr());
  auto* out_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (M <= 224) {
    if (M <= 8) {
#define L_RP1(NT, WN, SKW, U, MB, FS)                                          \
  tsuki_sm70_marlin_repacked_m8n8k4_kernel<1, NT, WN, SKW, U, MB, FS>          \
      <<<dim3(static_cast<unsigned>(N / ((WN) * (NT) * 8)), 1),                \
         (WN) * (SKW) * 32, 0, stream>>>(                                      \
          a_ptr, qw_p, sc_p, out_ptr, gs_ptr,                                  \
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K))
      if (pair_silu) {
        L_RP1(2, 1, 2, 1, 4, true);
      } else if (K < 4096) {
        L_RP1(1, 1, 1, 2, 4, false);
      } else if (N <= 6144) {
        L_RP1(2, 1, 4, 1, 2, false);
      } else if (N <= 12288) {
        if (K >= 8192) {
          L_RP1(1, 1, 4, 1, 4, false);
        } else {
          L_RP1(2, 1, 2, 2, 2, false);
        }
      } else if (N <= 32768) {
        L_RP1(2, 1, 2, 1, 4, false);
      } else {
        L_RP1(2, 1, 4, 1, 2, false);
      }
#undef L_RP1
    } else if (M <= 32) {
      const unsigned gy = static_cast<unsigned>((M + 15) / 16);
#define L_RP2(NT, WN, SKW, U, MB, FS)                                          \
  tsuki_sm70_marlin_repacked_m8n8k4_kernel<2, NT, WN, SKW, U, MB, FS>          \
      <<<dim3(static_cast<unsigned>(N / ((WN) * (NT) * 8)), gy),               \
         (WN) * (SKW) * 32, 0, stream>>>(                                      \
          a_ptr, qw_p, sc_p, out_ptr, gs_ptr,                                  \
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K))
      if (pair_silu) {
        L_RP2(2, 1, 2, 1, 2, true);
      } else if (N <= 12288) {
        L_RP2(2, 1, 2, 1, 2, false);
      } else {
        L_RP2(1, 2, 1, 2, 2, false);
      }
#undef L_RP2
    } else if (M <= 72) {
      // M=33..72: 1-warp MT=3 (24 rows/CTA) with m_grp in blockIdx.x for L2 weight sharing.
      // Large K (>8192) caps active n_tiles at 320 via persistent looping so
      // activations stay resident in L2.
      const unsigned m_grps = static_cast<unsigned>((M + 23) / 24);
      const unsigned n_tiles = static_cast<unsigned>(N / 16);
      if (K > 8192) {
        if (!pair_silu && m_grps == 3 && n_tiles > 320) {
          const dim3 grid(m_grps, 320);
          tsuki_sm70_marlin_repacked_m8n8k4_gy_kernel<3, 8, false, true><<<grid, 32, 0, stream>>>(
              a_ptr, qw_p, sc_p, out_ptr, gs_ptr,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        } else if (pair_silu) {
          const dim3 grid(m_grps, n_tiles);
          tsuki_sm70_marlin_repacked_m8n8k4_gy_kernel<3, 8, true><<<grid, 32, 0, stream>>>(
              a_ptr, qw_p, sc_p, out_ptr, gs_ptr,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        } else {
          const dim3 grid(m_grps, n_tiles);
          tsuki_sm70_marlin_repacked_m8n8k4_gy_kernel<3, 8, false><<<grid, 32, 0, stream>>>(
              a_ptr, qw_p, sc_p, out_ptr, gs_ptr,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        }
      } else {
        const dim3 grid(m_grps, n_tiles);
        if (pair_silu) {
          tsuki_sm70_marlin_repacked_m8n8k4_gy_kernel<3, 12, true><<<grid, 32, 0, stream>>>(
              a_ptr, qw_p, sc_p, out_ptr, gs_ptr,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        } else {
          tsuki_sm70_marlin_repacked_m8n8k4_gy_kernel<3, 12, false><<<grid, 32, 0, stream>>>(
              a_ptr, qw_p, sc_p, out_ptr, gs_ptr,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        }
      }
    } else {
      // M=73..224: 1-warp MT=4 (32 rows/CTA), MB=8, m_grp in blockIdx.x for L2 sharing.
      const unsigned m_grps = static_cast<unsigned>((M + 31) / 32);
      const dim3 grid(m_grps, static_cast<unsigned>(N / 16));
      if (pair_silu) {
        tsuki_sm70_marlin_repacked_m8n8k4_gy_kernel<4, 8, true><<<grid, 32, 0, stream>>>(
            a_ptr, qw_p, sc_p, out_ptr, gs_ptr,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
      } else {
        tsuki_sm70_marlin_repacked_m8n8k4_gy_kernel<4, 8, false><<<grid, 32, 0, stream>>>(
            a_ptr, qw_p, sc_p, out_ptr, gs_ptr,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  // Large-M prefill: unpack repacked tiles into bounded scratch and call cuBLAS.
  const bool capturing = is_stream_capturing(stream);
  const bool use_fp16_fold = (gs_fold_val > 0.0);
  const bool need_fp32_acc = !use_fp16_fold;
  const int64_t bytes_per_col =
      pair_silu ? (2 * K + (need_fp32_acc ? 8 * M : 2 * M))
                : (2 * K + (need_fp32_acc ? 4 * M : 0));
  const int64_t base_budget = get_dequant_budget_bytes();
  const int64_t budgets[3] = {base_budget, 64LL << 20, 32LL << 20};
  int64_t tile_n = 0;
  int64_t tile_bytes_aligned = 0;
  torch::Tensor scratch;
  const int64_t align_n = 128;
  for (int bi = 0; bi < (capturing ? 1 : 3); ++bi) {
    if (bi > 0 && budgets[bi] >= base_budget) continue;
    const int64_t usable_budget = budgets[bi] - 512;
    int64_t max_tile_n = usable_budget / bytes_per_col;
    if (max_tile_n >= align_n) max_tile_n = (max_tile_n / align_n) * align_n;
    else max_tile_n = (max_tile_n / 16) * 16;
    if (max_tile_n < 16) continue;
    int64_t cand_tile_n = out_n;
    if (out_n > max_tile_n) {
      const int64_t num_tiles = (out_n + max_tile_n - 1) / max_tile_n;
      cand_tile_n = (out_n + num_tiles - 1) / num_tiles;
      cand_tile_n = ((cand_tile_n + 15) / 16) * 16;
      if (cand_tile_n > max_tile_n) cand_tile_n = max_tile_n;
    }
    const int64_t cand_tile_bytes = (cand_tile_n * 2 * K + 255LL) & ~255LL;
    const int64_t extra_bytes = pair_silu
        ? (need_fp32_acc
               ? ((M * cand_tile_n * 4 + 255LL) & ~255LL) * 2
               : ((M * cand_tile_n * 2 + 255LL) & ~255LL))
        : (need_fp32_acc ? (M * cand_tile_n * 4) : 0);
    try {
      scratch = get_dequant_scratch(a, device, stream, capturing,
                                    cand_tile_bytes + extra_bytes);
      tile_n = cand_tile_n;
      tile_bytes_aligned = cand_tile_bytes;
      break;
    } catch (const c10::OutOfMemoryError&) {
      if (capturing || bi == 2) throw;
      cudaGetLastError();
      c10::cuda::CUDACachingAllocator::emptyCache();
    }
  }
  TORCH_CHECK(tile_n >= 16 && scratch.defined(),
              "Failed to allocate repacked NVFP4 prefill scratch");
  uint8_t* raw_scratch = scratch.data_ptr<uint8_t>();
  auto* tile_ptr = reinterpret_cast<__half*>(raw_scratch);
  auto* tile_u4 = reinterpret_cast<uint4*>(tile_ptr);
  const int k_vec4 = static_cast<int>(K / 32);
  const int k_chunks = static_cast<int>(K / 128);
  const float gs_l14 = static_cast<float>(gs_fold_val * 128.0);
  const float host_alpha = 1.0f;
  const float host_beta = 0.0f;
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

  if (pair_silu) {
    if (!need_fp32_acc) {
      // Fast path: write gate directly into out (ldc=out_n), allocate only u_buf,
      // and fuse silu(gate) * up in-place with vectorized uint4 loads/stores.
      void* u_buf = raw_scratch + tile_bytes_aligned;
      for (int64_t n0 = 0; n0 < out_n; n0 += tile_n) {
        const int64_t cols = std::min(tile_n, out_n - n0);
        const int64_t grps = (cols >> 3) * k_chunks;
        const unsigned blocks = static_cast<unsigned>((grps + 3) / 4);
        unpack_nvfp4_repacked_tile_kernel<true, 0><<<blocks, 128, 0, stream>>>(
            qw_p, sc_p, tile_u4, grps, static_cast<int>(n0), k_chunks, k_vec4, gs_l14);
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(cols), static_cast<int>(M), static_cast<int>(K),
            &host_alpha, tile_ptr, CUDA_R_16F, static_cast<int>(K),
            a_ptr, CUDA_R_16F, static_cast<int>(K),
            &host_beta, out_ptr + n0, CUDA_R_16F, static_cast<int>(out_n),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed: ", static_cast<int>(st));
        unpack_nvfp4_repacked_tile_kernel<true, 1><<<blocks, 128, 0, stream>>>(
            qw_p, sc_p, tile_u4, grps, static_cast<int>(n0), k_chunks, k_vec4, gs_l14);
        st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(cols), static_cast<int>(M), static_cast<int>(K),
            &host_alpha, tile_ptr, CUDA_R_16F, static_cast<int>(K),
            a_ptr, CUDA_R_16F, static_cast<int>(K),
            &host_beta, u_buf, CUDA_R_16F, static_cast<int>(cols),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed: ", static_cast<int>(st));
        const int cols8 = static_cast<int>(cols >> 3);
        const int g_str8 = static_cast<int>(out_n >> 3);
        const int64_t tot8 = M * cols8;
        if (g_str8 == cols8) {
          tsuki_silu_mul_inplace_vec8_kernel<<<static_cast<unsigned>((tot8 + 255) / 256), 256, 0, stream>>>(
              reinterpret_cast<uint4*>(out_ptr + n0),
              reinterpret_cast<const uint4*>(u_buf),
              cols8, g_str8, static_cast<int>(M), tot8);
        } else {
          const dim3 sgrid(static_cast<unsigned>((cols8 + 255) / 256),
                           static_cast<unsigned>(std::min<int64_t>(M, 65535)));
          tsuki_silu_mul_inplace_vec8_kernel<<<sgrid, 256, 0, stream>>>(
              reinterpret_cast<uint4*>(out_ptr + n0),
              reinterpret_cast<const uint4*>(u_buf),
              cols8, g_str8, static_cast<int>(M), tot8);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      return out;
    }
    const int64_t half_buf_bytes = (M * tile_n * 4 + 255LL) & ~255LL;
    void* g_buf = raw_scratch + tile_bytes_aligned;
    void* u_buf = raw_scratch + tile_bytes_aligned + half_buf_bytes;
    for (int64_t n0 = 0; n0 < out_n; n0 += tile_n) {
      const int64_t cols = std::min(tile_n, out_n - n0);
      const int64_t grps = (cols >> 3) * k_chunks;
      const unsigned blocks = static_cast<unsigned>((grps + 3) / 4);
      auto run_half = [&](int g_sel, void* dst_buf) {
        if (g_sel == 0)
          unpack_nvfp4_repacked_tile_kernel<false, 0><<<blocks, 128, 0, stream>>>(
              qw_p, sc_p, tile_u4, grps, static_cast<int>(n0), k_chunks, k_vec4, 0.0f);
        else
          unpack_nvfp4_repacked_tile_kernel<false, 1><<<blocks, 128, 0, stream>>>(
              qw_p, sc_p, tile_u4, grps, static_cast<int>(n0), k_chunks, k_vec4, 0.0f);
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(cols), static_cast<int>(M), static_cast<int>(K),
            &host_alpha, tile_ptr, CUDA_R_16F, static_cast<int>(K),
            a_ptr, CUDA_R_16F, static_cast<int>(K),
            &host_beta, dst_buf, CUDA_R_32F,
            static_cast<int>(cols), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed: ", static_cast<int>(st));
      };
      run_half(0, g_buf);
      run_half(1, u_buf);
      const dim3 sgrid(static_cast<unsigned>((cols + 255) / 256),
                       static_cast<unsigned>(std::min<int64_t>(M, 65535)));
      tsuki_silu_mul_pair_kernel<true><<<sgrid, 256, 0, stream>>>(
          g_buf, u_buf, gs_ptr, out_ptr + n0,
          static_cast<int>(cols), static_cast<int>(out_n), static_cast<int>(M));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
  }

  float* acc_ptr = need_fp32_acc
                       ? reinterpret_cast<float*>(raw_scratch + tile_bytes_aligned)
                       : nullptr;
  for (int64_t n0 = 0; n0 < N; n0 += tile_n) {
    const int64_t cols = std::min(tile_n, N - n0);
    const int64_t grps = (cols >> 4) * k_chunks * 2;
    const unsigned blocks = static_cast<unsigned>((grps + 3) / 4);
    if (use_fp16_fold) {
      unpack_nvfp4_repacked_tile_kernel<true, -1><<<blocks, 128, 0, stream>>>(
          qw_p, sc_p, tile_u4, grps, static_cast<int>(n0), k_chunks, k_vec4, gs_l14);
    } else {
      unpack_nvfp4_repacked_tile_kernel<false, -1><<<blocks, 128, 0, stream>>>(
          qw_p, sc_p, tile_u4, grps, static_cast<int>(n0), k_chunks, k_vec4, 0.0f);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    cublasStatus_t st;
    if (need_fp32_acc) {
      st = cublasGemmEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          static_cast<int>(cols), static_cast<int>(M), static_cast<int>(K),
          &host_alpha, tile_ptr, CUDA_R_16F, static_cast<int>(K),
          a_ptr, CUDA_R_16F, static_cast<int>(K),
          &host_beta, acc_ptr, CUDA_R_32F, static_cast<int>(cols),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
      st = cublasGemmEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          static_cast<int>(cols), static_cast<int>(M), static_cast<int>(K),
          &host_alpha, tile_ptr, CUDA_R_16F, static_cast<int>(K),
          a_ptr, CUDA_R_16F, static_cast<int>(K),
          &host_beta, out_ptr + n0, CUDA_R_16F, static_cast<int>(N),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed: ", static_cast<int>(st));
    if (need_fp32_acc) {
      const int cols4 = static_cast<int>(cols >> 2);
      const int stride4 = static_cast<int>(N >> 2);
      const int64_t total_vec4 = M * cols4;
      if (stride4 == cols4) {
        const unsigned sblocks = static_cast<unsigned>((total_vec4 + 255) / 256);
        scale_nvfp4_tile_vec4<<<sblocks, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(acc_ptr), gs_ptr,
            reinterpret_cast<uint2*>(out_ptr + n0), cols4, stride4,
            static_cast<int>(M), total_vec4);
      } else {
        const dim3 sgrid(static_cast<unsigned>((cols4 + 255) / 256),
                         static_cast<unsigned>(std::min<int64_t>(M, 65535)));
        scale_nvfp4_tile_vec4<<<sgrid, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(acc_ptr), gs_ptr,
            reinterpret_cast<uint2*>(out_ptr + n0), cols4, stride4,
            static_cast<int>(M), total_vec4);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
  return out;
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
    int64_t split_k,
    int64_t qz_add1_i64,
    double gs_fold_val = 0.0) {
  const int qz_add1 = static_cast<int>(qz_add1_i64);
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

  const int device = a.get_device();
  c10::cuda::OptionalCUDAGuard device_guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const int active_split = (split_k > 0) ? static_cast<int>(split_k) : 1;

  const float* gs_ptr = nullptr;
  if (FORMAT == 1) {
    TORCH_CHECK(global_scale.defined() && global_scale.is_cuda() &&
                    global_scale.dtype() == at::kFloat &&
                    global_scale.numel() == 1,
                "NVFP4 requires a single-element fp32 global_scale on CUDA");
    gs_ptr = global_scale.data_ptr<float>();
  }

  // Large-M prefill fast path for both W4A16 (FORMAT 0) and NVFP4 (FORMAT 1):
  // dequantize N-tiles into a bounded reusable scratch buffer (<= 160 MiB) and
  // launch cublasGemmEx with FP32 accumulation.
  // - W4A16 writes FP16 directly into out[:, n0:n0+cols] (no global_scale).
  // - NVFP4 writes FP32 partials into the same scratch buffer and applies
  //   on-device FP32 global_scale before FP16 narrowing, because cuBLAS SM70
  //   DEFAULT_TENSOR_OP with CUDA_R_16F output can overflow intermediate
  //   Split-K partial sums before applying alpha.
  if (active_split == 1 && M > 4) {
    const int64_t min_m = tsuki_moon::get_dequant_min_m(FORMAT);
    if (min_m > 0 && M >= min_m) {
      const bool capturing = tsuki_moon::is_stream_capturing(stream);
      const bool use_fp16_fold = (FORMAT == 1) && (gs_fold_val > 0.0);
      const bool need_fp32_acc = (FORMAT == 1) && !use_fp16_fold;
      const int64_t bytes_per_col = need_fp32_acc ? (2 * K + 4 * M) : (2 * K);
      const int64_t base_budget = tsuki_moon::get_dequant_budget_bytes();
      const int64_t budgets[3] = {base_budget, 64LL << 20, 32LL << 20};
      int64_t tile_n = 0;
      int64_t tile_bytes_aligned = 0;
      torch::Tensor scratch;
      for (int bi = 0; bi < (capturing ? 1 : 3); ++bi) {
        if (bi > 0 && budgets[bi] >= base_budget) {
          continue;
        }
        const int64_t usable_budget =
            need_fp32_acc ? (budgets[bi] - 256) : budgets[bi];
        int64_t max_tile_n = usable_budget / bytes_per_col;
        if (max_tile_n >= 128) {
          max_tile_n = (max_tile_n / 128) * 128;
        }
        if (max_tile_n < 1) {
          continue;
        }
        int64_t cand_tile_n = N;
        if (N > max_tile_n) {
          const int64_t num_tiles = (N + max_tile_n - 1) / max_tile_n;
          cand_tile_n = (N + num_tiles - 1) / num_tiles;
          if (max_tile_n >= 128) {
            cand_tile_n = std::min(max_tile_n, ((cand_tile_n + 127) / 128) * 128);
          }
        }
        const int64_t cand_tile_bytes = (cand_tile_n * 2 * K + 255LL) & ~255LL;
        const int64_t cand_acc_bytes = need_fp32_acc ? (M * cand_tile_n * 4) : 0;
        try {
          scratch = tsuki_moon::get_dequant_scratch(
              a, device, stream, capturing, cand_tile_bytes + cand_acc_bytes);
          tile_n = cand_tile_n;
          tile_bytes_aligned = cand_tile_bytes;
          break;
        } catch (const c10::OutOfMemoryError&) {
          if (capturing || bi == 2) {
            throw;
          }
          cudaGetLastError();
          c10::cuda::CUDACachingAllocator::emptyCache();
        }
      }
      if (tile_n >= 1 && scratch.defined()) {
        uint8_t* raw_scratch = scratch.data_ptr<uint8_t>();
        auto* tile_ptr = reinterpret_cast<__half*>(raw_scratch);
        auto* tile_u4 = reinterpret_cast<uint4*>(tile_ptr);
        float* acc_ptr = need_fp32_acc
                             ? reinterpret_cast<float*>(raw_scratch + tile_bytes_aligned)
                             : nullptr;
        const auto* a_ptr = reinterpret_cast<const __half*>(a.data_ptr<at::Half>());
        const auto* qw = qweight.data_ptr<int32_t>();
        auto* dst = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
        const int64_t k_words = K / 8;

        cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
        const float host_alpha = 1.0f;
        const float host_beta = 0.0f;

        const int32_t* qz_ptr =
            (FORMAT == 1)
                ? nullptr
                : (qzeros.has_value() ? qzeros.value().data_ptr<int32_t>()
                                      : nullptr);
        const bool use_fast_zp = (zp_bias >= 0 && zp_bias <= 1023);
        const __half fast_zp_sub =
            use_fast_zp
                ? __float2half_rn(1024.0f + static_cast<float>(zp_bias))
                : __float2half_rn(0.0f);

        for (int64_t n0 = 0; n0 < N; n0 += tile_n) {
          const int64_t cols = std::min(tile_n, N - n0);
          const int64_t words = cols * k_words;
          const unsigned blocks = static_cast<unsigned>((words + 255) / 256);
          if constexpr (FORMAT == 1) {
            const auto* sc = reinterpret_cast<const uint8_t*>(scales.data_ptr());
            const int32_t* qw_t = qw + n0 * k_words;
            const uint8_t* sc_t = sc + n0 * num_groups;
            if (use_fp16_fold) {
              const float gs_l14 = static_cast<float>(gs_fold_val * 128.0);
              if (group_size == 16) {
                tsuki_moon::unpack_nvfp4_tile_gs_fold<true><<<blocks, 256, 0, stream>>>(
                    qw_t, sc_t, tile_u4, words,
                    static_cast<int>(k_words), static_cast<int>(num_groups),
                    static_cast<int>(group_size), gs_l14);
              } else {
                tsuki_moon::unpack_nvfp4_tile_gs_fold<false><<<blocks, 256, 0, stream>>>(
                    qw_t, sc_t, tile_u4, words,
                    static_cast<int>(k_words), static_cast<int>(num_groups),
                    static_cast<int>(group_size), gs_l14);
              }
            } else if (group_size == 16) {
              tsuki_moon::unpack_nvfp4_tile<true><<<blocks, 256, 0, stream>>>(
                  qw_t, sc_t, tile_u4, words,
                  static_cast<int>(k_words), static_cast<int>(num_groups),
                  static_cast<int>(group_size));
            } else {
              tsuki_moon::unpack_nvfp4_tile<false><<<blocks, 256, 0, stream>>>(
                  qw_t, sc_t, tile_u4, words,
                  static_cast<int>(k_words), static_cast<int>(num_groups),
                  static_cast<int>(group_size));
            }
          } else {
            const auto* sc =
                reinterpret_cast<const __half*>(scales.data_ptr<at::Half>());
            const bool is_gs128 = (group_size == 128);
            if (qz_ptr != nullptr) {
              if (is_gs128) {
                tsuki_moon::unpack_w4a16_tile<true, true>
                    <<<blocks, 256, 0, stream>>>(
                        qw + n0 * k_words, sc + n0 * num_groups, qz_ptr,
                        tile_u4, words, static_cast<int>(n0),
                        static_cast<int>(k_words), static_cast<int>(num_groups),
                        static_cast<int>(group_size), static_cast<int>(zp_bias),
                        fast_zp_sub, use_fast_zp, qz_add1);
              } else {
                tsuki_moon::unpack_w4a16_tile<false, true>
                    <<<blocks, 256, 0, stream>>>(
                        qw + n0 * k_words, sc + n0 * num_groups, qz_ptr,
                        tile_u4, words, static_cast<int>(n0),
                        static_cast<int>(k_words), static_cast<int>(num_groups),
                        static_cast<int>(group_size), static_cast<int>(zp_bias),
                        fast_zp_sub, use_fast_zp, qz_add1);
              }
            } else {
              if (is_gs128) {
                tsuki_moon::unpack_w4a16_tile<true, false>
                    <<<blocks, 256, 0, stream>>>(
                        qw + n0 * k_words, sc + n0 * num_groups, nullptr,
                        tile_u4, words, static_cast<int>(n0),
                        static_cast<int>(k_words), static_cast<int>(num_groups),
                        static_cast<int>(group_size), static_cast<int>(zp_bias),
                        fast_zp_sub, use_fast_zp, qz_add1);
              } else {
                tsuki_moon::unpack_w4a16_tile<false, false>
                    <<<blocks, 256, 0, stream>>>(
                        qw + n0 * k_words, sc + n0 * num_groups, nullptr,
                        tile_u4, words, static_cast<int>(n0),
                        static_cast<int>(k_words), static_cast<int>(num_groups),
                        static_cast<int>(group_size), static_cast<int>(zp_bias),
                        fast_zp_sub, use_fast_zp, qz_add1);
              }
            }
          }
          C10_CUDA_KERNEL_LAUNCH_CHECK();

          // Row-major C[M, cols] = a[M, K] @ tile[cols, K]^T equals col-major
          // C^T[cols, M] = tile_col^T[cols, K] @ a_col[K, M].
          cublasStatus_t cb_status;
          if (need_fp32_acc) {
            cb_status = cublasGemmEx(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                static_cast<int>(cols),
                static_cast<int>(M),
                static_cast<int>(K),
                &host_alpha,
                tile_ptr,
                CUDA_R_16F,
                static_cast<int>(K),
                a_ptr,
                CUDA_R_16F,
                static_cast<int>(K),
                &host_beta,
                acc_ptr,
                CUDA_R_32F,
                static_cast<int>(cols),
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
          } else {
            cb_status = cublasGemmEx(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                static_cast<int>(cols),
                static_cast<int>(M),
                static_cast<int>(K),
                &host_alpha,
                tile_ptr,
                CUDA_R_16F,
                static_cast<int>(K),
                a_ptr,
                CUDA_R_16F,
                static_cast<int>(K),
                &host_beta,
                dst + n0,
                CUDA_R_16F,
                static_cast<int>(N),
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
          }
          TORCH_CHECK(cb_status == CUBLAS_STATUS_SUCCESS,
                      "cublasGemmEx failed with status ",
                      static_cast<int>(cb_status));

          if (need_fp32_acc) {
            const bool vec4_ok =
                ((cols & 3) == 0) && ((N & 3) == 0) && ((n0 & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(dst + n0) & 7u) == 0);
            if (vec4_ok) {
              const int cols4 = static_cast<int>(cols >> 2);
              const int stride4 = static_cast<int>(N >> 2);
              const int64_t total_vec4 = M * cols4;
              if (stride4 == cols4) {
                const unsigned sblocks =
                    static_cast<unsigned>((total_vec4 + 255) / 256);
                tsuki_moon::scale_nvfp4_tile_vec4<<<sblocks, 256, 0, stream>>>(
                    reinterpret_cast<const float4*>(acc_ptr), gs_ptr,
                    reinterpret_cast<uint2*>(dst + n0), cols4, stride4,
                    static_cast<int>(M), total_vec4);
              } else {
                const dim3 sgrid(
                    static_cast<unsigned>((cols4 + 255) / 256),
                    static_cast<unsigned>(std::min<int64_t>(M, 65535)));
                tsuki_moon::scale_nvfp4_tile_vec4<<<sgrid, 256, 0, stream>>>(
                    reinterpret_cast<const float4*>(acc_ptr), gs_ptr,
                    reinterpret_cast<uint2*>(dst + n0), cols4, stride4,
                    static_cast<int>(M), total_vec4);
              }
            } else {
              const dim3 sgrid(
                  static_cast<unsigned>((cols + 255) / 256),
                  static_cast<unsigned>(std::min<int64_t>(M, 65535)));
              tsuki_moon::scale_nvfp4_tile_scalar<<<sgrid, 256, 0, stream>>>(
                  acc_ptr, gs_ptr, dst + n0, static_cast<int>(cols),
                  static_cast<int>(N), static_cast<int>(M));
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
          }
        }
        return out;
      }
    }
  }

  // Dedicated warp-per-row GEMV fast path without Split-K: M=1 for all
  // formats, plus M=2 for W4A16 with N<=2048 (small-N W4A16 shapes prefer
  // zero-smem GEMV, whereas NVFP4 M=2 and wide N>=4096 run 1.08-1.32x faster
  // on the m8n8k4 MMA/coal path below).
  const bool a_aligned16 =
      (reinterpret_cast<uintptr_t>(a.data_ptr()) & 15u) == 0;
  const bool use_gemv =
      (active_split == 1 && a_aligned16 &&
       (M == 1 || (FORMAT != 1 && M == 2 && N <= 2048)));
  if (use_gemv) {
    const dim3 gemv_block(tsuki_moon::kGemvThreads);
    const dim3 gemv_grid(static_cast<unsigned>(
        (N + tsuki_moon::kGemvWarps - 1) / tsuki_moon::kGemvWarps));
    const int32_t* qz_ptr =
        (FORMAT == 1) ? nullptr
                      : (qzeros.has_value() ? qzeros.value().data_ptr<int32_t>()
                                            : nullptr);
#define TSUKI_LAUNCH_GEMV(MV)                                                  \
    tsuki_moon::tsuki_sm70_marlin_gemv_kernel<FORMAT, MV>                      \
        <<<gemv_grid, gemv_block, 0, stream>>>(                                \
            reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),           \
            qweight.data_ptr<int32_t>(), scales.data_ptr(), qz_ptr,            \
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), gs_ptr,       \
            static_cast<int>(N), static_cast<int>(K),                          \
            static_cast<int>(group_size), static_cast<int>(zp_bias),           \
            static_cast<int>(num_groups), qz_add1)
    if (M == 1) {
      TSUKI_LAUNCH_GEMV(1);
    } else {
      TSUKI_LAUNCH_GEMV(2);
    }
#undef TSUKI_LAUNCH_GEMV
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  // Dedicated direct-register Tensor Core (m8n8k4) weight-reuse fast path
  // for medium batches (M = 2..127 without Split-K, 16-byte-aligned A).
  if (active_split == 1 && M >= 2 && M <= 127 && a_aligned16) {
    const int32_t* qz_ptr =
        (FORMAT == 1) ? nullptr
                      : (qzeros.has_value() ? qzeros.value().data_ptr<int32_t>()
                                            : nullptr);
    const auto* a_ptr = reinterpret_cast<const __half*>(a.data_ptr<at::Half>());
    const auto* qw_ptr = qweight.data_ptr<int32_t>();
    const void* sc_ptr = scales.data_ptr();
    auto* out_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    const bool use_fast_zp = (zp_bias >= 0 && zp_bias <= 1023);
    const bool qz_fast_ok = (qz_ptr != nullptr && qz_add1 >= 0 && qz_add1 <= 1008);
    const int gs_mode =
        (FORMAT == 1 && group_size == 16 && (K % 32 == 0))
            ? 1
            : ((FORMAT == 0 && group_size == 128 && (K % 128 == 0))
                   ? ((qz_ptr == nullptr && use_fast_zp)
                          ? 2
                          : (qz_fast_ok ? 3 : 0))
                   : 0);

#define TSUKI_LAUNCH_COAL(MT, NT, WN, SKW, GSM, SA, MB, INP)                   \
  do {                                                                         \
    constexpr int kBm = (MT) * 8;                                              \
    constexpr int kBnCta = (WN) * (NT) * 8;                                    \
    const dim3 cg_block((WN) * (SKW) * 32);                                    \
    const dim3 cg_grid(static_cast<unsigned>((N + kBnCta - 1) / kBnCta),       \
                       static_cast<unsigned>((M + kBm - 1) / kBm));            \
    tsuki_moon::tsuki_sm70_marlin_coal_kernel<                                 \
        FORMAT, MT, NT, WN, SKW, GSM, SA, MB, INP, false>                      \
        <<<cg_grid, cg_block, 0, stream>>>(                                    \
            a_ptr, qw_ptr, sc_ptr, qz_ptr, out_ptr, gs_ptr,                    \
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),     \
            static_cast<int>(zp_bias), qz_add1);                               \
  } while (0)

#define TSUKI_LAUNCH_COAL_SC_DIRECT(MT, NT, WN, SKW, SA, MB, INP)              \
  do {                                                                         \
    constexpr int kBm = (MT) * 8;                                              \
    constexpr int kBnCta = (WN) * (NT) * 8;                                    \
    const dim3 cg_block((WN) * (SKW) * 32);                                    \
    const dim3 cg_grid(static_cast<unsigned>((N + kBnCta - 1) / kBnCta),       \
                       static_cast<unsigned>((M + kBm - 1) / kBm));            \
    tsuki_moon::tsuki_sm70_marlin_coal_kernel<                                 \
        1, MT, NT, WN, SKW, 1, SA, MB, INP, true>                              \
        <<<cg_grid, cg_block, 0, stream>>>(                                    \
            a_ptr, qw_ptr, sc_ptr, qz_ptr, out_ptr, gs_ptr,                    \
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),     \
            static_cast<int>(zp_bias), qz_add1);                               \
  } while (0)

    const bool sc_aligned2 = ((reinterpret_cast<uintptr_t>(sc_ptr) & 1u) == 0);
    const bool n_even = ((N & 1) == 0);
    if ((gs_mode == 1 || gs_mode == 2 || gs_mode == 3) && sc_aligned2 && n_even) {
      const bool use_coal =
          (M <= 8 && ((N > 12288) || (N > 4096 && K > 4096) ||
                      (FORMAT == 1 && M >= 2 && K >= 2048))) ||
          (M >= 9 && M <= 16 &&
           ((N <= 4096) || (N > 12288) || (N > 4096 && K > 4096))) ||
          (FORMAT == 0 && M >= 17 && M <= 32 && N <= 4096) ||
          (M >= 17 && M <= 64 && N > 4096);
      if (use_coal) {
#define TSUKI_DISPATCH_COAL_GSM(GSM)                                           \
  do {                                                                         \
    if (M <= 8) {                                                              \
      if constexpr (FORMAT == 1 && (GSM) == 1) {                               \
        if (M >= 2 && K >= 2048) {                                             \
          if (N <= 512) {                                                      \
            TSUKI_LAUNCH_COAL(1, 1, 1, 8, GSM, false, 2, true);                \
          } else if (K < 4096) {                                               \
            TSUKI_LAUNCH_COAL_SC_DIRECT(1, 1, 1, 1, false, 4, true);           \
          } else if (N <= 6144) {                                              \
            TSUKI_LAUNCH_COAL_SC_DIRECT(1, 1, 1, 2, false, 4, false);          \
          } else if (N <= 12288) {                                             \
            TSUKI_LAUNCH_COAL_SC_DIRECT(1, 2, 1, 2, false, 2, true);           \
          } else {                                                             \
            TSUKI_LAUNCH_COAL_SC_DIRECT(1, 2, 1, 1, false, 4, true);           \
          }                                                                    \
        } else if (N > 12288) {                                                \
          TSUKI_LAUNCH_COAL(1, 2, 4, 1, GSM, true, 4, false);                  \
        } else {                                                               \
          TSUKI_LAUNCH_COAL(1, 2, 2, 2, GSM, false, 4, true);                  \
        }                                                                      \
      } else if (N > 12288) {                                                  \
        TSUKI_LAUNCH_COAL(1, 2, 4, 1, GSM, true, 4, false);                    \
      } else {                                                                 \
        TSUKI_LAUNCH_COAL(1, 2, 2, 2, GSM, false, 4, true);                    \
      }                                                                        \
    } else if (M <= 16) {                                                      \
      if (N <= 4096) {                                                         \
        TSUKI_LAUNCH_COAL(2, 1, 1, 4, GSM, false, 4, true);                    \
      } else if (N <= 8192) {                                                  \
        TSUKI_LAUNCH_COAL(2, 2, 2, 2, GSM, false, 3, true);                    \
      } else if (N <= 12288) {                                                 \
        TSUKI_LAUNCH_COAL(2, 2, 4, 1, GSM, true, 4, false);                    \
      } else {                                                                 \
        TSUKI_LAUNCH_COAL(2, 2, 8, 1, GSM, true, 2, false);                    \
      }                                                                        \
    } else {                                                                   \
      if (N <= 4096) {                                                         \
        TSUKI_LAUNCH_COAL(2, 1, 1, 4, GSM, false, 4, true);                    \
      } else if (M <= 40 && N <= 12288) {                                      \
        TSUKI_LAUNCH_COAL(2, 2, 4, 1, GSM, true, 4, false);                    \
      } else {                                                                 \
        TSUKI_LAUNCH_COAL(4, 2, 4, 1, GSM, true, 2, false);                    \
      }                                                                        \
    }                                                                          \
  } while (0)
        if constexpr (FORMAT == 1) {
          TSUKI_DISPATCH_COAL_GSM(1);
        } else {
          if (gs_mode == 2) {
            TSUKI_DISPATCH_COAL_GSM(2);
          } else {
            TSUKI_DISPATCH_COAL_GSM(3);
          }
        }
#undef TSUKI_DISPATCH_COAL_GSM
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
      }
    }
#undef TSUKI_LAUNCH_COAL_SC_DIRECT
#undef TSUKI_LAUNCH_COAL

#define TSUKI_LAUNCH_MMA_GEMV(MT, NT, WN, SKW, GSM)                            \
  do {                                                                         \
    constexpr int kBm = (MT) * 8;                                              \
    constexpr int kBnCta = (WN) * (NT) * 8;                                    \
    const dim3 mg_block((WN) * (SKW) * 32);                                    \
    const dim3 mg_grid(static_cast<unsigned>((N + kBnCta - 1) / kBnCta),       \
                       static_cast<unsigned>((M + kBm - 1) / kBm));            \
    tsuki_moon::tsuki_sm70_marlin_mma_gemv_kernel<FORMAT, MT, NT, WN, SKW, GSM>\
        <<<mg_grid, mg_block, 0, stream>>>(                                    \
            a_ptr, qw_ptr, sc_ptr, qz_ptr, out_ptr, gs_ptr,                    \
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),     \
            static_cast<int>(group_size), static_cast<int>(zp_bias),           \
            static_cast<int>(num_groups), qz_add1);                            \
  } while (0)

#define TSUKI_DISPATCH_MMA_TILE(MT, GSM)                                       \
  do {                                                                         \
    if (N <= 4096) {                                                           \
      TSUKI_LAUNCH_MMA_GEMV(MT, 1, 1, 4, GSM);                                 \
    } else if (N <= 12288) {                                                   \
      TSUKI_LAUNCH_MMA_GEMV(MT, 1, 2, 2, GSM);                                 \
    } else {                                                                   \
      TSUKI_LAUNCH_MMA_GEMV(MT, 1, 4, 1, GSM);                                 \
    }                                                                          \
  } while (0)

#define TSUKI_DISPATCH_MMA_GSM(MT)                                             \
  do {                                                                         \
    if constexpr (FORMAT == 1) {                                               \
      if (gs_mode == 1) {                                                      \
        TSUKI_DISPATCH_MMA_TILE(MT, 1);                                        \
      } else {                                                                 \
        TSUKI_DISPATCH_MMA_TILE(MT, 0);                                        \
      }                                                                        \
    } else {                                                                   \
      if (gs_mode == 2) {                                                      \
        TSUKI_DISPATCH_MMA_TILE(MT, 2);                                        \
      } else {                                                                 \
        TSUKI_DISPATCH_MMA_TILE(MT, 0);                                        \
      }                                                                        \
    }                                                                          \
  } while (0)

    if (M <= 8) {
      TSUKI_DISPATCH_MMA_GSM(1);
    } else if (M <= 16) {
      TSUKI_DISPATCH_MMA_GSM(2);
    } else if (M <= 32) {
      TSUKI_DISPATCH_MMA_GSM(4);
    } else {
      TSUKI_DISPATCH_MMA_GSM(8);
    }

#undef TSUKI_DISPATCH_MMA_GSM
#undef TSUKI_DISPATCH_MMA_TILE
#undef TSUKI_LAUNCH_MMA_GEMV
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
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
              static_cast<int>(num_groups), active_split, qz_add1);
    } else {
      tsuki_moon::tsuki_sm70_marlin_gemm_kernel<1, true>
          <<<split_grid, block, 0, stream>>>(
              reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
              qweight.data_ptr<int32_t>(), scales.data_ptr(), nullptr, nullptr,
              part.data_ptr<float>(), gs_ptr, static_cast<int>(M),
              static_cast<int>(N), static_cast<int>(K),
              static_cast<int>(group_size), static_cast<int>(zp_bias),
              static_cast<int>(num_groups), active_split, qz_add1);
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
            static_cast<int>(zp_bias), static_cast<int>(num_groups), 1, qz_add1);
  } else {
    tsuki_moon::tsuki_sm70_marlin_gemm_kernel<1, false>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
            qweight.data_ptr<int32_t>(), scales.data_ptr(), nullptr,
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), nullptr,
            gs_ptr, static_cast<int>(M), static_cast<int>(N),
            static_cast<int>(K), static_cast<int>(group_size),
            static_cast<int>(zp_bias), static_cast<int>(num_groups), 1, qz_add1);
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
    int64_t split_k,
    int64_t qz_add1) {
  return tsuki_sm70_marlin_launch<0>(a, qweight, scales, qzeros,
                                     torch::Tensor(), group_size, zp_bias,
                                     workspace, split_k, qz_add1);
}

torch::Tensor tsuki_sm70_marlin_nvfp4_gemm_cuda(
    torch::Tensor a,
    torch::Tensor qweight,
    torch::Tensor scales_fp8,
    torch::Tensor global_scale,
    int64_t group_size,
    c10::optional<torch::Tensor> workspace,
    int64_t split_k,
    double gs_fold_val,
    int64_t repacked) {
  if (repacked != 0) {
    return tsuki_moon::tsuki_sm70_nvfp4_repacked_launch(
        a, qweight, scales_fp8, global_scale, group_size,
        split_k, gs_fold_val, repacked == 2);
  }
  return tsuki_sm70_marlin_launch<1>(a, qweight, scales_fp8,
                                     c10::nullopt, global_scale, group_size, 8,
                                     workspace, split_k, 0, gs_fold_val);
}

void tsuki_sm70_marlin_nvfp4_repack_cuda(
    torch::Tensor qweight_u8,
    torch::Tensor scales_fp8,
    bool pair_silu) {
  tsuki_moon::tsuki_sm70_nvfp4_repack_inplace(qweight_u8, scales_fp8, pair_silu);
}

torch::Tensor tsuki_sm70_fp16_gemv_m8_cuda(torch::Tensor a, torch::Tensor w) {
  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= 8 && (N & 7) == 0 && (K & 31) == 0,
              "tsuki_sm70_fp16_gemv_m8 requires 1<=M<=8, N%8==0, K%32==0");
  auto out = torch::empty({M, N}, a.options());
  const c10::cuda::CUDAGuard guard(a.device());
  tsuki_moon::tsuki_fp16_gemv_m8_kernel<8>
      <<<static_cast<unsigned>(N >> 3), 256, 0,
         at::cuda::getCurrentCUDAStream(a.get_device()).stream()>>>(
          reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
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
                functions=[
                    _W4A16_EXT_FN,
                    _NVFP4_EXT_FN,
                    _NVFP4_REPACK_FN,
                    _FP16_GEMV_M8_FN,
                ],
                extra_cuda_cflags=["-O3", "-gencode", "arch=compute_70,code=sm_70"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception as exc:
        logger.warning(
            "tsuki sm70 marlin: build failed; keeping fallbacks (%s)", exc
        )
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
        tsuki_a, tsuki_qweight, tsuki_scales, None, 128, 8, None, 1, 0
    )
    tsuki_fp8_scales = torch.zeros((tsuki_n, tsuki_k // 16), dtype=torch.uint8, device=device)
    tsuki_global = torch.ones((1,), dtype=torch.float32, device=device)
    getattr(ext, _NVFP4_EXT_FN)(
        tsuki_a, tsuki_qweight, tsuki_fp8_scales, tsuki_global, 16, None, 1, 0.0, 0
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
    except Exception as exc:
        logger.warning(
            "tsuki sm70 marlin: warmup failed; keeping fallbacks (%s)", exc
        )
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
    if not scale_ok or scales_fp8.ndim != 2 or not scales_fp8.is_contiguous():
        return False
    if not (a.device == qweight.device == scales_fp8.device == global_scale.device):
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
    qzeros_add1=True,
):
    """fp16 [M, K] @ W4A16 [N, K].T -> fp16 [M, N] on SM70.

    Small batches and split-K use fused GEMV/WMMA (register dequantization into
    shared memory). Large prefill unpacks N-tiles into a bounded reusable FP16
    scratch buffer and calls cuBLAS Tensor Core HGEMM. ``qzeros_add1=True``
    keeps the AutoGPTQ ``+1`` convention; pass ``False`` when ``qzeros`` is
    already normalized (e.g. ``gptq_triton``). Callers are expected to gate
    on can_use_tsuki_sm70_marlin() and fall back otherwise.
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
        a,
        qweight,
        scales,
        qzeros,
        int(group_size),
        int(zp_bias),
        workspace,
        sk,
        1 if qzeros_add1 else 0,
    )


_gs_fold_cache: dict = {}
_GS_FP16_FOLD_MAX = 0.0039
_FORCE_NVFP4_FP32_ACC = os.environ.get(
    "TSUKI_SM70_MARLIN_NVFP4_FP32_ACC", ""
).strip().lower() in ("1", "true", "yes")


def _nvfp4_gs_fold_value(global_scale, m: int, sk: int) -> float:
    if _FORCE_NVFP4_FP32_ACC or sk != 1 or m < 65 or _is_stream_capturing():
        return 0.0
    import weakref

    key = id(global_scale)
    entry = _gs_fold_cache.get(key)
    if entry is not None and entry[0]() is global_scale:
        return entry[1]
    val = float(global_scale.item())
    safe_val = val if (0.0 < val <= _GS_FP16_FOLD_MAX) else 0.0
    _gs_fold_cache[key] = (weakref.ref(global_scale), safe_val)
    return safe_val


def tsuki_sm70_marlin_nvfp4_repack(qweight_u8, scales_fp8, pair_silu: bool = False) -> bool:
    """Repack NVFP4 weight and FP8 scale tensors in-place into SM70 m8n8k4 layout."""
    if not (
        qweight_u8.is_cuda
        and scales_fp8.is_cuda
        and qweight_u8.is_contiguous()
        and scales_fp8.is_contiguous()
        and _is_sm70_device(qweight_u8.device)
    ):
        return False
    n = int(qweight_u8.size(0))
    k = int(qweight_u8.size(1)) * 2
    if n <= 0 or k <= 0 or (n % 16) != 0 or (k % 128) != 0:
        return False
    if pair_silu and ((n // 2) % 8) != 0:
        return False
    ext = _ext_or_none()
    if ext is None or _is_stream_capturing():
        return False
    getattr(ext, _NVFP4_REPACK_FN)(qweight_u8, scales_fp8, bool(pair_silu))
    return True


def tsuki_repack_sm70_nvfp4_modules(model) -> tuple[int, int]:
    """Repack eligible dense SM70 NVFP4 linears in *model* (and fuse MLP gate_up silu_mul)."""
    if not torch.cuda.is_available() or not _any_sm70_device() or _ext_or_none() is None:
        return 0, 0
    repacked_cnt = 0
    silu_cnt = 0
    gate_up_ids: set[int] = set()
    for mod in model.modules():
        gu = getattr(mod, "gate_up_proj", None)
        act_fn = getattr(mod, "act_fn", None)
        if (
            gu is not None
            and act_fn is not None
            and getattr(gu, "_tsuki_sm70_nvfp4", False)
            and getattr(gu, "bias", None) is None
            and act_fn.__class__.__name__ == "SiluAndMul"
            and hasattr(mod, "_tsuki_fused_silu_gate_up")
        ):
            gate_up_ids.add(id(gu))
    for mod in model.modules():
        if not getattr(mod, "_tsuki_sm70_nvfp4", False):
            continue
        if getattr(mod, "_tsuki_sm70_repacked", 0) != 0:
            continue
        w = getattr(mod, "weight", None)
        s = getattr(mod, "weight_scale", None)
        qc = getattr(mod, "quant_config", None)
        if w is None or s is None or qc is None or getattr(qc, "group_size", None) != 16:
            continue
        if w.dtype is not torch.uint8 or w.ndim != 2 or s.ndim != 2:
            continue
        pair = id(mod) in gate_up_ids
        if tsuki_sm70_marlin_nvfp4_repack(w, s, pair_silu=pair):
            mod._tsuki_sm70_repacked = 2 if pair else 1
            repacked_cnt += 1
            if pair:
                silu_cnt += 1
    if silu_cnt:
        for mod in model.modules():
            gu = getattr(mod, "gate_up_proj", None)
            if gu is not None and id(gu) in gate_up_ids and getattr(gu, "_tsuki_sm70_repacked", 0) == 2:
                mod._tsuki_fused_silu_gate_up = True
    if repacked_cnt:
        torch.cuda.empty_cache()
        logger.info(
            "SM70 NVFP4: repacked %d dense linears (%d fused gate_up+silu_mul)",
            repacked_cnt,
            silu_cnt,
        )
    return repacked_cnt, silu_cnt


def tsuki_sm70_marlin_nvfp4_gemm(
    a,
    qweight,
    scales_fp8,
    global_scale,
    group_size=16,
    workspace=None,
    split_k=None,
    repacked: int = 0,
):
    """fp16 [M, K] @ NVFP4A16 [N, K].T -> fp16 [M, N] on SM70 via fused MMA.

    Small batches and split-K use fused GEMV/WMMA. Large prefill can unpack
    FP4 and its E4M3 group scales once per weight tile for a cuBLAS GEMM.
    Both paths apply the FP32 global scale after accumulation.
    When ``repacked == 1``, consumes the pre-repacked SM70 m8n8k4 layout;
    when ``repacked == 2``, also fuses ``silu(gate) * up`` and returns ``[M, N/2]``.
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
    gs_fold = _nvfp4_gs_fold_value(global_scale, int(a.size(0)), sk)
    return getattr(ext, _NVFP4_EXT_FN)(
        a,
        qweight,
        scales_fp8,
        global_scale,
        int(group_size),
        workspace,
        sk,
        gs_fold,
        int(repacked),
    )


def tsuki_sm70_fp16_gemv_m8(a, w):
    """Fast SM70 m8n8k4 FP16 GEMV for 1<=M<=8, N%8==0, K%32==0, 16B aligned; else None."""
    if (
        torch.version.hip is not None
        or not a.is_cuda
        or not w.is_cuda
        or a.dtype is not torch.float16
        or w.dtype is not torch.float16
        or a.ndim != 2
        or w.ndim != 2
        or not a.is_contiguous()
        or not w.is_contiguous()
        or not _is_sm70_device(a.device)
    ):
        return None
    m, k = a.shape
    n, kw = w.shape
    if not (1 <= m <= 8) or kw != k or (n & 7) != 0 or (k & 31) != 0:
        return None
    if ((a.data_ptr() | w.data_ptr()) & 15) != 0:
        return None
    ext = _ext_or_none()
    if ext is None:
        return None
    return getattr(ext, _FP16_GEMV_M8_FN)(a, w)


__all__ = [
    "can_use_tsuki_sm70_marlin",
    "can_use_tsuki_sm70_marlin_nvfp4",
    "tsuki_repack_sm70_nvfp4_modules",
    "tsuki_sm70_fp16_gemv_m8",
    "tsuki_sm70_marlin_gemm",
    "tsuki_sm70_marlin_nvfp4_gemm",
    "tsuki_sm70_marlin_nvfp4_repack",
    "warmup_tsuki_sm70_marlin",
]
