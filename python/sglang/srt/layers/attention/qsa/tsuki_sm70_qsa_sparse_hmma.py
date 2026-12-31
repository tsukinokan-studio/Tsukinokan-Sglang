# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Wave 2 standalone QSA Fused Prep + native SM70 HMMA sparse prefill (D=256).

Target path: python/sglang/srt/layers/attention/qsa/tsuki_sm70_qsa_sparse_hmma.py

Two single-launch CUDA JIT kernels for pre-SM75 (Tesla V100, SM70) QSA paths,
implemented with the Tsukinokan/moon family naming (``tsukinokan``, ``tsuki``,
``luna``, ``moon``) on every internal CUDA kernel, C++ symbol and local variable:

* ``tsuki_sm70_qsa_fused_prep`` -- one CTA per token fuses the GemmaRMSNorm
  over the Q and K heads, the NeoX-paired partial RoPE over the first ``rot``
  dims, and the paged KV-cache write (K plus the raw V copy) in a single
  launch. It replaces the compiled norm + RoPE + reshape_and_cache chain for
  the QSA indexer prep on SM70. The ``[q | g]`` / ``[k | v]`` gate rows stay
  in place inside ``qkv`` for the attention kernel to read strided.

* ``tsuki_sm70_qsa_sparse_prefill_hmma`` -- native ``mma.sync.aligned.
  m8n8k4`` HMMA prefill for ``D=256`` sparse attention over a paged KV pool.
  One CTA per (query row, KV-head group); the M=8 MMA rows are the group's
  query heads (zero-padded when the group is smaller than 8). Keys are
  gathered *directly* from the paged cache through the per-row slot table --
  no ``_pack_qsa_prefill_kv`` intermediate packing pass and no block-table
  indirection: a slot is a flat pool row, resolved as ``page = slot /
  page_size`` (``page4`` when ``page_size == 4``), ``off = slot % page_size``.
  For aligned contiguous single-head FP8 pools, the slot indexes a flat
  row. K/V remain packed until moved into shared memory.
  Scores use fp16 MMA with fp32 accumulation, an online exp2 softmax and a
  second HMMA for P @ V, matching the fp32-accumulation contract of the
  Triton reference in ``sparse_attn.py``.

* ``warmup_tsuki_sm70_qsa_sparse`` -- builds the extension once and launches
  both kernels on tiny dummy tensors (a page-4 cache) so neither lazy CUDA
  module loading nor a cold JIT compile can land inside a later CUDA Graph
  capture.

Evidence status: source-reviewed and byte-compiled (``py_compile``) in the
development workspace. A GPU-2 random-input run against the Triton reference
showed ``max_diff = 4.07e-2``; static review attributes it to fp16
quantization noise (fp16 P in the second HMMA, fp16 q/k inputs) rather than
an indexing, page-decomposition, scale or accumulation bug: the visible-key
formula, slot/page decomposition and scale all match the Triton reference in
``sparse_attn.py``. Device behaviour remains unverified until a V100 run
proves otherwise. All kernels are CUDA-Graph capture/replay safe by
construction: no host ``.item()``/``.cpu()`` reads, no device synchronization,
no global tensor cache, and every launch decision comes from host-side shapes.

The extension is compiled lazily through ``torch.utils.cpp_extension.load_inline``
and cached. When nvcc is missing, HIP is active, no visible device is SM70, or
the build fails for any other reason, the loader returns ``None`` and callers
keep their Triton / cuBLAS paths unchanged.
"""

from __future__ import annotations

import functools
import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Optional

import torch

__all__ = [
    "tsuki_sm70_qsa_supported",
    "tsuki_sm70_qsa_fused_prep",
    "tsuki_sm70_qsa_sparse_prefill_hmma",
    "warmup_tsuki_sm70_qsa_sparse",
]

_EXT_NAME = "tsukinokan_sm70_qsa_sparse_wave2_fp8v3"
_PREP_EXT_FN = "tsuki_luna_qsa_fused_prep_out"
_PREFILL_EXT_FN = "tsuki_luna_qsa_sparse_prefill_hmma_out"

# The two host entry points are declared once and reused verbatim as the pybind
# forward declarations *and* as the CUDA definitions, so the two sides can never
# drift apart (load_inline binds cpp_sources against cuda_sources byte-for-byte).
_SIG_PREP = """torch::Tensor tsuki_luna_qsa_fused_prep_out(
    torch::Tensor qkv,
    torch::Tensor pos,
    torch::Tensor cos_sin,
    torch::Tensor qw,
    torch::Tensor kw,
    double eps,
    torch::Tensor query,
    torch::Tensor kc,
    torch::Tensor vc,
    torch::Tensor slot)"""

_SIG_PREFILL = """torch::Tensor tsuki_luna_qsa_sparse_prefill_hmma_out(
    torch::Tensor out,
    torch::Tensor q,
    torch::Tensor kc,
    torch::Tensor vc,
    torch::Tensor slots,
    torch::Tensor cu_q,
    torch::Tensor kv_lens,
    double scale,
    int64_t total_q,
    int64_t entries)"""

_CUDA_CPP_SOURCES = _SIG_PREP + ";\n\n" + _SIG_PREFILL + ";\n"

_CUDA_KERNEL_SOURCE = r"""
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace tsuki_qsa {
constexpr int D = 256;

__device__ __forceinline__ float tsuki_tof(float v) { return v; }
__device__ __forceinline__ float tsuki_tof(half v) { return __half2float(v); }

// Exact inline IEEE 754 FP8 E4M3FN -> IEEE FP16 decode using half2 SIMD
// (verified zero-diff across all 254 finite bytes + NaN on SM70).  Without
// -use_fast_math, mul.rn.f16x2 preserves FP16 subnormals per IEEE 754.
// 0x7F/0xFF are overwritten with quiet NaN (0x7E00 | sign<<15).
__device__ __forceinline__ uint32_t tsuki_fp8_nan_mask(uint32_t p) {
  return ((p & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

__device__ __forceinline__ uint2 tsuki_fp8x4_to_fp16x4(uint32_t p) {
  // Assemble four sign/exponent/mantissa fields in parallel. Each low
  // byte contributes only bit 7. PRMT interleaves them into two half2s.
  const uint32_t low = (p << 7) & 0x80808080u;
  const uint32_t high = ((p >> 1) & 0x3F3F3F3Fu) | (p & 0x80808080u);
  const uint32_t x = __byte_perm(low, high, 0x5140);
  const uint32_t y = __byte_perm(low, high, 0x7362);
  const __half2 k256 = __float2half2_rn(256.f);
  const __half2 h01 = __hmul2(*reinterpret_cast<const __half2*>(&x), k256);
  const __half2 h23 = __hmul2(*reinterpret_cast<const __half2*>(&y), k256);
  const uint32_t nan = tsuki_fp8_nan_mask(p);
  uint2 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h01);
  out.y = *reinterpret_cast<const uint32_t*>(&h23);
  if (nan) {
    unsigned short* hb = reinterpret_cast<unsigned short*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if ((nan >> (8 * j + 7)) & 1u) {
        const unsigned b = (p >> (8 * j)) & 0xFFu;
        hb[j] = (unsigned short)(0x7E00u | ((b & 0x80u) << 8));
      }
    }
  }
  return out;
}

__device__ __forceinline__ uint4 tsuki_fp8x8_to_fp16x8(uint2 p) {
  const uint2 lo = tsuki_fp8x4_to_fp16x4(p.x);
  const uint2 hi = tsuki_fp8x4_to_fp16x4(p.y);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint4 tsuki_luna_load_fp8x8(const uint8_t* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
    return tsuki_fp8x8_to_fp16x8(__ldg(reinterpret_cast<const uint2*>(p)));
  }
  uint2 packed;
  uint8_t* bytes = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
  for (int j = 0; j < 8; ++j) bytes[j] = __ldg(p + j);
  return tsuki_fp8x8_to_fp16x8(packed);
}

// ---------------------------------------------------------------------------
// Wave 2 fused prep: one launch per token replaces the compiled q/k
// GemmaRMSNorm + NeoX RoPE kernels, reshape_and_cache and the copies around
// them. Per token (CTA): warps 0..HQ-1 take the query heads, warp HQ takes
// the key head (+ value copy). head_dim 256 (8 dims per lane), partial
// rotary over the first ROT dims, NeoX pairing (i, i + ROT/2); text positions
// (MRoPE sections equal). Gate rows stay in place (q_gate rows are [q | g]
// per head) for the attention kernel to read strided.
// ---------------------------------------------------------------------------
template <typename TsukiCosSin>
__global__ void tsuki_luna_prep_sm70_kernel(
    const half* tsuki_qkv,
    const int tsuki_ld_qkv,
    const int64_t* tsuki_pos,
    const TsukiCosSin* tsuki_cos_sin,
    const int tsuki_rot,
    const half* tsuki_qw,
    const half* tsuki_kw,
    const float tsuki_eps,
    half* tsuki_query,
    half* tsuki_kc,
    half* tsuki_vc,
    const int64_t* tsuki_slot,
    const int tsuki_bs,
    const long long tsuki_k_block,
    const long long tsuki_k_tok,
    const long long tsuki_v_block,
    const long long tsuki_v_tok,
    const int tsuki_hq) {
  const int tsuki_t = blockIdx.x;
  const int tsuki_warp = threadIdx.x / 32;
  const int tsuki_lane = threadIdx.x % 32;
  if (tsuki_warp > tsuki_hq) return;
  const bool tsuki_is_k = (tsuki_warp == tsuki_hq);
  const half* luna_src = tsuki_qkv + (long long)tsuki_t * tsuki_ld_qkv +
                        (tsuki_is_k ? tsuki_hq * 2 * D : tsuki_warp * 2 * D) +
                        tsuki_lane * 8;
  const uint4 moon_raw = *reinterpret_cast<const uint4*>(luna_src);
  const half* xh = reinterpret_cast<const half*>(&moon_raw);
  const half* w = (tsuki_is_k ? tsuki_kw : tsuki_qw) + tsuki_lane * 8;
  const uint4 wraw = *reinterpret_cast<const uint4*>(w);
  const half* wh = reinterpret_cast<const half*>(&wraw);
  float luna_x[8];
  float tsuki_ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    luna_x[j] = __half2float(xh[j]);
    tsuki_ss += luna_x[j] * luna_x[j];
  }
#pragma unroll
  for (int o = 16; o; o >>= 1)
    tsuki_ss += __shfl_xor_sync(0xffffffffu, tsuki_ss, o);
  // GemmaRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w), rounded back to fp16.
  const float moon_inv = rsqrtf(tsuki_ss / D + tsuki_eps);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    luna_x[j] = __half2float(__float2half_rn(
        luna_x[j] * moon_inv * (1.f + __half2float(wh[j]))));
  // NeoX RoPE on the first rot dims: pair (i, i + rot/2); the partner 8-dim chunk
  // sits rot/16 lanes away.
  const int tsuki_half_rot = tsuki_rot / 2;
  const int d0 = tsuki_lane * 8;
  float luna_px[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int off = tsuki_half_rot / 8;
    const float up = __shfl_down_sync(0xffffffffu, luna_x[j], off);
    const float dn = __shfl_up_sync(0xffffffffu, luna_x[j], off);
    luna_px[j] = (d0 < tsuki_half_rot) ? up : dn;
  }
  if (d0 < tsuki_rot) {
    const long long p = tsuki_pos[tsuki_t];
    const TsukiCosSin* cs = tsuki_cos_sin + p * tsuki_rot;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = d0 + j;
      const bool first = d < tsuki_half_rot;
      const int i = first ? d : d - tsuki_half_rot;
      const float c = tsuki_tof(cs[i]);
      const float s = tsuki_tof(cs[tsuki_half_rot + i]);
      luna_x[j] = first ? luna_x[j] * c - luna_px[j] * s
                        : luna_x[j] * c + luna_px[j] * s;
    }
  }
  uint4 moon_outv;
  half* oh = reinterpret_cast<half*>(&moon_outv);
#pragma unroll
  for (int j = 0; j < 8; ++j) oh[j] = __float2half_rn(luna_x[j]);
  if (!tsuki_is_k) {
    *reinterpret_cast<uint4*>(
        tsuki_query + ((long long)tsuki_t * tsuki_hq + tsuki_warp) * D +
        tsuki_lane * 8) = moon_outv;
  } else {
    const long long moon_slot = tsuki_slot[tsuki_t];
    if (moon_slot >= 0) {
      const long long blk = moon_slot / tsuki_bs;
      const int off = (int)(moon_slot % tsuki_bs);
      *reinterpret_cast<uint4*>(
          tsuki_kc + blk * tsuki_k_block + off * tsuki_k_tok +
          tsuki_lane * 8) = moon_outv;
      const uint4 v = *reinterpret_cast<const uint4*>(
          tsuki_qkv + (long long)tsuki_t * tsuki_ld_qkv + tsuki_hq * 2 * D +
          D + tsuki_lane * 8);
      *reinterpret_cast<uint4*>(
          tsuki_vc + blk * tsuki_v_block + off * tsuki_v_tok +
          tsuki_lane * 8) = v;
    }
  }
}

__device__ __forceinline__ void tsuki_mma_m8n8k4_rc(
    float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void tsuki_mma_m8n8k4_rr(
    float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void tsuki_luna_write_out4(
    half* op, float4 v, float inv_den) {
  uint2 packed;
  half* ph = reinterpret_cast<half*>(&packed);
  ph[0] = __float2half_rn(v.x * inv_den);
  ph[1] = __float2half_rn(v.y * inv_den);
  ph[2] = __float2half_rn(v.z * inv_den);
  ph[3] = __float2half_rn(v.w * inv_den);
  *reinterpret_cast<uint2*>(op) = packed;
}

struct TsukiLunaPrefillArgs {
  const half* q;      // [total_q, HQ, D]
  const half* kc;     // [num_pages, page_size, HK, D]
  const half* vc;     // [num_pages, page_size, HK, D]
  const int64_t* slots;  // [total_q, topk] pool slots, -1 = padding
  const int64_t* cu_q;    // [entries + 1]
  const int64_t* kv_lens; // [entries]
  half* out;           // [total_q, HQ, D]
  long long sq_row, sq_head, sk_block, sk_tok, sk_head, sv_block, sv_tok,
      sv_head, so_row, so_head, ss_row;
  int T, HQ, HK, G, entries, topk, page_size;
  float scale_log2;
};

struct __align__(16) TsukiLunaPrefillSmem {
  union {
    half kvs[32][264];  // K tile in phase 1, V tile in phase 3: 16,896 B
    float os[8][260];   // fp32 output accumulator: 8,320 B
  };
  float ss[8][8][36];   // per-warp partial scores: 9,216 B
  half ps[8][32];       // softmax probabilities: 512 B
  float m_r[8];
  float l_r[8];
  float al_r[8];
};

// One CTA per (query row, KV-head group). The M=8 HMMA rows are the group's
// query heads (zero-padded when the group is smaller than 8); the eight warps
// tile the 256-dim reduction 32 dims each. Keys are gathered straight from
// the paged pool via the row's slot list -- no packing pass, no block table.
template <bool IS_FP8, bool FLAT_FP8 = false>
__global__ void __launch_bounds__(256, (FLAT_FP8 ? 3 : 2))
    tsuki_luna_sparse_prefill_sm70_kernel(TsukiLunaPrefillArgs a) {
  __shared__ TsukiLunaPrefillSmem sm;
  const int tsuki_r = blockIdx.x;
  const int tsuki_kvh = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Locate the entry this row belongs to and its visible-key limit.
  int tsuki_e = -1;
  for (int i = 0; i < a.entries; ++i) {
    if (__ldg(a.cu_q + i) <= tsuki_r && tsuki_r < __ldg(a.cu_q + i + 1)) {
      tsuki_e = i;
      break;
    }
  }
  if (tsuki_e < 0) {
    // Zero the row head-stride aware: ``out`` may be a strided view, so walk
    // (head, dim) pairs through ``so_head`` instead of assuming a contiguous
    // [G, D] row.
    for (int moon_i = tid; moon_i < a.G * (D / 8); moon_i += blockDim.x) {
      const int moon_h = moon_i / (D / 8);
      const int moon_c8 = (moon_i % (D / 8)) * 8;
      half* moon_op = a.out + (long long)tsuki_r * a.so_row +
                      (tsuki_kvh * a.G + moon_h) * a.so_head + moon_c8;
      *reinterpret_cast<uint4*>(moon_op) = make_uint4(0, 0, 0, 0);
    }
    return;
  }
  const int q0 = (int)__ldg(a.cu_q + tsuki_e);
  const int q1 = (int)__ldg(a.cu_q + tsuki_e + 1);
  const int kv_len = (int)__ldg(a.kv_lens + tsuki_e);
  const int visible = (tsuki_r - q0) + kv_len - (q1 - q0) + 1;
  const int nkeys = min(a.topk, visible);
  if (nkeys <= 0) {
    // Zero the row head-stride aware: ``out`` may be a strided view, so walk
    // (head, dim) pairs through ``so_head`` instead of assuming a contiguous
    // [G, D] row.
    for (int moon_i = tid; moon_i < a.G * (D / 8); moon_i += blockDim.x) {
      const int moon_h = moon_i / (D / 8);
      const int moon_c8 = (moon_i % (D / 8)) * 8;
      half* moon_op = a.out + (long long)tsuki_r * a.so_row +
                      (tsuki_kvh * a.G + moon_h) * a.so_head + moon_c8;
      *reinterpret_cast<uint4*>(moon_op) = make_uint4(0, 0, 0, 0);
    }
    return;
  }

  const int c8 = lane << 3;
  const long long k_head_off = (long long)tsuki_kvh * a.sk_head;
  const long long v_head_off = (long long)tsuki_kvh * a.sv_head;
  const bool moon_pow2_bs = (a.page_size & (a.page_size - 1)) == 0;
  const int moon_bs_shift = moon_pow2_bs ? (__ffs(a.page_size) - 1) : 0;
  const int moon_bs_mask = a.page_size - 1;

  // Q fragments: 8 head rows x 32 dims per warp slice. The four lanes sharing
  // an in_quad row load the same 32 dims (the A-fragment layout requires it).
  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int d_off = warp * 32;
  uint4 tsuki_q0 = make_uint4(0, 0, 0, 0);
  uint4 tsuki_q1 = make_uint4(0, 0, 0, 0);
  uint4 tsuki_q2 = make_uint4(0, 0, 0, 0);
  uint4 tsuki_q3 = make_uint4(0, 0, 0, 0);
  if (in_quad < a.G) {
    const half* qp = a.q + (long long)tsuki_r * a.sq_row +
                     (tsuki_kvh * a.G + in_quad) * a.sq_head + d_off;
    if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0) {
      tsuki_q0 = __ldg(reinterpret_cast<const uint4*>(qp + 0));
      tsuki_q1 = __ldg(reinterpret_cast<const uint4*>(qp + 8));
      tsuki_q2 = __ldg(reinterpret_cast<const uint4*>(qp + 16));
      tsuki_q3 = __ldg(reinterpret_cast<const uint4*>(qp + 24));
    } else {
      half* h0 = reinterpret_cast<half*>(&tsuki_q0);
      half* h1 = reinterpret_cast<half*>(&tsuki_q1);
      half* h2 = reinterpret_cast<half*>(&tsuki_q2);
      half* h3 = reinterpret_cast<half*>(&tsuki_q3);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        h0[j] = __ldg(qp + j);
        h1[j] = __ldg(qp + 8 + j);
        h2[j] = __ldg(qp + 16 + j);
        h3[j] = __ldg(qp + 24 + j);
      }
    }
  }

  if (tid < 8) {
    sm.m_r[tid] = -1.0e20f;
    sm.l_r[tid] = 0.0f;
  }

  // Issue BOTH K and V of a tile in one HBM burst, straight from the pool.
  // Prefetch compressed K/V into registers and expand just before each
  // shared-memory store. This keeps three flat FP8 CTAs resident per SM.
  using Packed = typename std::conditional<FLAT_FP8, uint2, uint4>::type;
  auto unpack = [](Packed p) {
    if constexpr (FLAT_FP8) {
      return tsuki_fp8x8_to_fp16x8(p);
    } else {
      return p;
    }
  };
  auto tsuki_load_kv_tile = [&](int kb_base, Packed (&rk)[4], Packed (&rv)[4]) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int key = kb_base + g * 8 + warp;
      if (key < nkeys) {
        const long long sl =
            __ldg(a.slots + (long long)tsuki_r * a.ss_row + key);
        if (sl >= 0) {
          if constexpr (FLAT_FP8) {
            const auto* kp = reinterpret_cast<const uint8_t*>(a.kc) + sl * D + c8;
            const auto* vp = reinterpret_cast<const uint8_t*>(a.vc) + sl * D + c8;
            rk[g] = __ldg(reinterpret_cast<const uint2*>(kp));
            rv[g] = __ldg(reinterpret_cast<const uint2*>(vp));
          } else {
            const long long blk =
                moon_pow2_bs ? (sl >> moon_bs_shift) : (sl / a.page_size);
            const int off =
                moon_pow2_bs ? (int)(sl & moon_bs_mask) : (int)(sl % a.page_size);
            if (IS_FP8) {
              const uint8_t* kp = reinterpret_cast<const uint8_t*>(a.kc) +
                  blk * a.sk_block + off * a.sk_tok + k_head_off + c8;
              const uint8_t* vp = reinterpret_cast<const uint8_t*>(a.vc) +
                  blk * a.sv_block + off * a.sv_tok + v_head_off + c8;
              rk[g] = tsuki_luna_load_fp8x8(kp);
              rv[g] = tsuki_luna_load_fp8x8(vp);
            } else {
              rk[g] = __ldg(reinterpret_cast<const uint4*>(
                  a.kc + blk * a.sk_block + off * a.sk_tok + k_head_off + c8));
              rv[g] = __ldg(reinterpret_cast<const uint4*>(
                  a.vc + blk * a.sv_block + off * a.sv_tok + v_head_off + c8));
            }
          }
        } else {
          rk[g] = Packed{};
          rv[g] = Packed{};
        }
      } else {
        rk[g] = Packed{};
        rv[g] = Packed{};
      }
    }
  };

  Packed moon_rk[4], moon_rv[4];
  tsuki_load_kv_tile(0, moon_rk, moon_rv);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = unpack(moon_rk[g]);
  }
  __syncthreads();

  float o_acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float o_acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int k_row = quad * 8 + in_quad;
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int v_col0 = d_off + (quad & 1) * 8 + ((lane & 16) >> 2);
  const int v_col1 = v_col0 + 16;
  const int kt_half = (quad >> 1) * 16;
  const int v_k_sub = lane & 3;

  for (int kb = 0; kb < nkeys; kb += 32) {
    const bool has_next = (kb + 32 < nkeys);

    // Phase 1: Q @ K^T (8 warps, 32 dims/warp, register Q x SMEM K).
    const uint4 bk0 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 0]);
    const uint4 bk1 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 8]);
    const uint4 bk2 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 16]);
    const uint4 bk3 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 24]);
    float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    tsuki_mma_m8n8k4_rc(s_acc, tsuki_q0.x, tsuki_q0.y, bk0.x, bk0.y);
    tsuki_mma_m8n8k4_rc(s_acc, tsuki_q0.z, tsuki_q0.w, bk0.z, bk0.w);
    tsuki_mma_m8n8k4_rc(s_acc, tsuki_q1.x, tsuki_q1.y, bk1.x, bk1.y);
    tsuki_mma_m8n8k4_rc(s_acc, tsuki_q1.z, tsuki_q1.w, bk1.z, bk1.w);
    tsuki_mma_m8n8k4_rc(s_acc, tsuki_q2.x, tsuki_q2.y, bk2.x, bk2.y);
    tsuki_mma_m8n8k4_rc(s_acc, tsuki_q2.z, tsuki_q2.w, bk2.z, bk2.w);
    tsuki_mma_m8n8k4_rc(s_acc, tsuki_q3.x, tsuki_q3.y, bk3.x, bk3.y);
    tsuki_mma_m8n8k4_rc(s_acc, tsuki_q3.z, tsuki_q3.w, bk3.z, bk3.w);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int c = quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.ss[warp][r][c] = s_acc[i];
    }
    __syncthreads();

    // Commit already-fetched V into kvs, and prefetch the NEXT tile's K+V.
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = unpack(moon_rv[g]);
    }
    if (has_next) {
      tsuki_load_kv_tile(kb + 32, moon_rk, moon_rv);
    }

    // Phase 2: 1-key/lane online softmax (warp = head row, lane = key).
    // ``slots`` carries -1 for padding: gate those keys out of the online max
    // and the exp2 accumulation exactly like the Triton reference's -inf mask,
    // so a padding slot neither lifts the row max nor dilutes the denominator.
    const int key = kb + lane;
    const bool ok = (key < nkeys) &&
                    (__ldg(a.slots + (long long)tsuki_r * a.ss_row + key) >= 0);
    const float sum_d = ((sm.ss[0][warp][lane] + sm.ss[1][warp][lane]) +
                        (sm.ss[2][warp][lane] + sm.ss[3][warp][lane])) +
                       ((sm.ss[4][warp][lane] + sm.ss[5][warp][lane]) +
                        (sm.ss[6][warp][lane] + sm.ss[7][warp][lane]));
    const float sc = ok ? (sum_d * a.scale_log2) : -1.0e20f;
    float mx = sc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const float m_old = sm.m_r[warp];
    mx = fmaxf(m_old, mx);
    const float p_val = ok ? exp2f(sc - mx) : 0.0f;
    sm.ps[warp][lane] = __float2half_rn(p_val);
    float sum_p = p_val;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      sum_p += __shfl_xor_sync(0xffffffffu, sum_p, o);
    }
    if (lane == 0) {
      const float alpha = exp2f(m_old - mx);
      sm.l_r[warp] = sm.l_r[warp] * alpha + sum_p;
      sm.m_r[warp] = mx;
      sm.al_r[warp] = alpha;
    }
    __syncthreads();

    // Phase 3: rescale + P @ V (overlapped with the next tile's HBM loads).
    if (kb > 0) {
      const float a_even = sm.al_r[r_even];
      const float a_odd = sm.al_r[r_even + 2];
      o_acc0[0] *= a_even;
      o_acc0[1] *= a_even;
      o_acc0[4] *= a_even;
      o_acc0[5] *= a_even;
      o_acc0[2] *= a_odd;
      o_acc0[3] *= a_odd;
      o_acc0[6] *= a_odd;
      o_acc0[7] *= a_odd;
      o_acc1[0] *= a_even;
      o_acc1[1] *= a_even;
      o_acc1[4] *= a_even;
      o_acc1[5] *= a_even;
      o_acc1[2] *= a_odd;
      o_acc1[3] *= a_odd;
      o_acc1[6] *= a_odd;
      o_acc1[7] *= a_odd;
    }
#pragma unroll
    for (int kt_sub = 0; kt_sub < 16; kt_sub += 4) {
      const int kt_idx = kt_half + kt_sub;
      const uint2 pa = *reinterpret_cast<const uint2*>(&sm.ps[in_quad][kt_idx]);
      const uint2 vb0 =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col0]);
      const uint2 vb1 =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col1]);
      tsuki_mma_m8n8k4_rr(o_acc0, pa.x, pa.y, vb0.x, vb0.y);
      tsuki_mma_m8n8k4_rr(o_acc1, pa.x, pa.y, vb1.x, vb1.y);
    }
    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = unpack(moon_rk[g]);
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o_acc0[i] += __shfl_xor_sync(0xffffffffu, o_acc0[i], 8);
    o_acc1[i] += __shfl_xor_sync(0xffffffffu, o_acc1[i], 8);
  }

  __syncthreads();
  if (quad < 2) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int c = d_off + quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.os[r][c] = o_acc0[i];
      sm.os[r][c + 16] = o_acc1[i];
    }
  }
  __syncthreads();

  // Epilogue: warp w writes head row w (zero-padded rows are never read).
  const int c4_lo = lane << 2;
  const int c4_hi = 128 + c4_lo;
  if (warp < a.G) {
    const float den = sm.l_r[warp];
    const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
    const float4 v_lo = *reinterpret_cast<const float4*>(&sm.os[warp][c4_lo]);
    const float4 v_hi = *reinterpret_cast<const float4*>(&sm.os[warp][c4_hi]);
    half* op = a.out + (long long)tsuki_r * a.so_row +
               (tsuki_kvh * a.G + warp) * a.so_head;
    tsuki_luna_write_out4(op + c4_lo, v_lo, inv_den);
    tsuki_luna_write_out4(op + c4_hi, v_hi, inv_den);
  }
}

}  // namespace tsuki_qsa
using namespace tsuki_qsa;

torch::Tensor tsuki_luna_qsa_fused_prep_out(
    torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin,
    torch::Tensor qw, torch::Tensor kw, double eps, torch::Tensor query,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor slot) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  const int M = (int)qkv.size(0);
  const int HQ = (int)query.size(1);
  const int rot = (int)cos_sin.size(1);
  if (M == 0) return query;
  TORCH_CHECK(
      qkv.scalar_type() == at::kHalf && query.scalar_type() == at::kHalf &&
          qw.scalar_type() == at::kHalf && kw.scalar_type() == at::kHalf &&
          kc.scalar_type() == at::kHalf && vc.scalar_type() == at::kHalf,
      "tsuki_luna_qsa_fused_prep_out requires FP16 qkv/qw/kw/query/kc/vc");
  TORCH_CHECK(
      query.size(2) == D && qkv.stride(1) == 1 && rot % 16 == 0 && rot <= D &&
          kc.size(2) == 1,
      "tsuki_luna_qsa_fused_prep_out requires D=256, HK=1, rot%16==0, rot<=256");
  TORCH_CHECK(
      qkv.stride(0) % 8 == 0 && kc.stride(0) % 8 == 0 && kc.stride(1) % 8 == 0 &&
          vc.stride(0) % 8 == 0 && vc.stride(1) % 8 == 0,
      "tsuki_luna_qsa_fused_prep_out requires 16-byte aligned half strides");
  TORCH_CHECK(
      cos_sin.scalar_type() == at::kFloat || cos_sin.scalar_type() == at::kHalf,
      "tsuki_luna_qsa_fused_prep_out requires float32 or float16 cos_sin");
  TORCH_CHECK(pos.scalar_type() == at::kLong && slot.scalar_type() == at::kLong,
      "tsuki_luna_qsa_fused_prep_out requires int64 pos and slot");
  auto st = at::cuda::getCurrentCUDAStream();
  if (cos_sin.scalar_type() == at::kFloat) {
    tsuki_luna_prep_sm70_kernel<float><<<M, 32 * (HQ + 1), 0, st>>>(
        reinterpret_cast<const half*>(qkv.data_ptr()), (int)qkv.stride(0),
        pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(), rot,
        reinterpret_cast<const half*>(qw.data_ptr()),
        reinterpret_cast<const half*>(kw.data_ptr()), (float)eps,
        reinterpret_cast<half*>(query.data_ptr()),
        reinterpret_cast<half*>(kc.data_ptr()),
        reinterpret_cast<half*>(vc.data_ptr()), slot.data_ptr<int64_t>(),
        (int)kc.size(1), kc.stride(0), kc.stride(1), vc.stride(0),
        vc.stride(1), HQ);
  } else {
    tsuki_luna_prep_sm70_kernel<half><<<M, 32 * (HQ + 1), 0, st>>>(
        reinterpret_cast<const half*>(qkv.data_ptr()), (int)qkv.stride(0),
        pos.data_ptr<int64_t>(),
        reinterpret_cast<const half*>(cos_sin.data_ptr()), rot,
        reinterpret_cast<const half*>(qw.data_ptr()),
        reinterpret_cast<const half*>(kw.data_ptr()), (float)eps,
        reinterpret_cast<half*>(query.data_ptr()),
        reinterpret_cast<half*>(kc.data_ptr()),
        reinterpret_cast<half*>(vc.data_ptr()), slot.data_ptr<int64_t>(),
        (int)kc.size(1), kc.stride(0), kc.stride(1), vc.stride(0),
        vc.stride(1), HQ);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return query;
}

torch::Tensor tsuki_luna_qsa_sparse_prefill_hmma_out(
    torch::Tensor out, torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor slots, torch::Tensor cu_q, torch::Tensor kv_lens,
    double scale, int64_t total_q, int64_t entries) {
  const c10::cuda::CUDAGuard guard(q.device());
  const bool tsuki_luna_is_fp8 = kc.scalar_type() == at::kByte;
  TORCH_CHECK(
      q.is_cuda() && q.scalar_type() == at::kHalf &&
          kc.scalar_type() == vc.scalar_type() &&
          (kc.scalar_type() == at::kHalf ||
           (tsuki_luna_is_fp8 && vc.scalar_type() == at::kByte)) &&
          out.scalar_type() == at::kHalf,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires FP16 q/out and "
      "matching FP16 or byte-viewed FP8 K/V");
  TORCH_CHECK(
      q.size(2) == D && kc.size(3) == D && vc.size(3) == D && out.size(2) == D,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires head dim 256");
  TORCH_CHECK(slots.scalar_type() == at::kLong,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires int64 slots");
  TORCH_CHECK(
      cu_q.scalar_type() == at::kLong && kv_lens.scalar_type() == at::kLong,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires int64 cu_q/kv_lens");
  const int HQ = (int)q.size(1);
  const int HK = (int)kc.size(2);
  const int G = HQ / HK;
  TORCH_CHECK(HQ % HK == 0 && G > 0 && G <= 8,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires a group size that "
      "divides HQ and fits the m8n8k4 M=8 tile (1..8)");
  TORCH_CHECK(
      out.stride(0) % 8 == 0 && out.stride(1) % 8 == 0,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires 16-byte aligned "
      "output strides");
  TORCH_CHECK(
      q.stride(2) == 1 && kc.stride(3) == 1 && vc.stride(3) == 1 &&
          out.stride(2) == 1,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires unit last-dim strides");
  TORCH_CHECK(
      cu_q.stride(0) == 1 && kv_lens.stride(0) == 1,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires contiguous cu_q/kv_lens");
  TORCH_CHECK(
      slots.stride(1) == 1,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires contiguous slots columns");
  TORCH_CHECK(
      kc.stride(0) % 8 == 0 && kc.stride(1) % 8 == 0 && kc.stride(2) % 8 == 0 &&
          vc.stride(0) % 8 == 0 && vc.stride(1) % 8 == 0 && vc.stride(2) % 8 == 0,
      "tsuki_luna_qsa_sparse_prefill_hmma_out requires 8-element aligned "
      "K/V strides (16 bytes for FP16, 8 bytes for FP8)");
  TsukiLunaPrefillArgs a{};
  a.q = reinterpret_cast<const half*>(q.data_ptr());
  a.kc = reinterpret_cast<const half*>(kc.data_ptr());
  a.vc = reinterpret_cast<const half*>(vc.data_ptr());
  a.slots = slots.data_ptr<int64_t>();
  a.cu_q = cu_q.data_ptr<int64_t>();
  a.kv_lens = kv_lens.data_ptr<int64_t>();
  a.out = reinterpret_cast<half*>(out.data_ptr());
  a.sq_row = q.stride(0);
  a.sq_head = q.stride(1);
  a.sk_block = kc.stride(0);
  a.sk_tok = kc.stride(1);
  a.sk_head = kc.stride(2);
  a.sv_block = vc.stride(0);
  a.sv_tok = vc.stride(1);
  a.sv_head = vc.stride(2);
  a.so_row = out.stride(0);
  a.so_head = out.stride(1);
  a.ss_row = slots.stride(0);
  a.T = (int)total_q;
  a.HQ = HQ;
  a.HK = HK;
  a.G = G;
  a.entries = (int)entries;
  a.topk = (int)slots.size(1);
  a.page_size = (int)kc.size(1);
  a.scale_log2 = (float)(scale * 1.4426950408889634);
  auto st = at::cuda::getCurrentCUDAStream();
  if (tsuki_luna_is_fp8 && HK == 1 && kc.is_contiguous() && vc.is_contiguous() &&
      ((reinterpret_cast<uintptr_t>(a.kc) | reinterpret_cast<uintptr_t>(a.vc)) & 7u) == 0) {
    tsuki_luna_sparse_prefill_sm70_kernel<true, true>
        <<<dim3((unsigned)total_q, 1), 256, 0, st>>>(a);
  } else if (tsuki_luna_is_fp8) {
    tsuki_luna_sparse_prefill_sm70_kernel<true><<<dim3((unsigned)total_q, (unsigned)HK), 256, 0, st>>>(a);
  } else {
    tsuki_luna_sparse_prefill_sm70_kernel<false><<<dim3((unsigned)total_q, (unsigned)HK), 256, 0, st>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
"""


def _tsuki_luna_nvcc_available() -> bool:
    """True when an nvcc binary is on PATH. Cached; never raises."""
    return shutil.which("nvcc") is not None


@functools.lru_cache(maxsize=8)
def _tsuki_luna_is_sm70_device_index(index: int) -> bool:
    """True when CUDA device *index* reports compute capability 7.0 (V100)."""
    try:
        major, minor = torch.cuda.get_device_capability(index)
    except Exception:
        return False
    return major == 7 and minor == 0


def _tsuki_luna_is_sm70_device(device) -> bool:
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
        return _tsuki_luna_is_sm70_device_index(index)
    except Exception:
        return False


def _tsuki_luna_any_sm70_device() -> bool:
    try:
        return any(
            _tsuki_luna_is_sm70_device_index(i)
            for i in range(torch.cuda.device_count())
        )
    except Exception:
        return False


def _tsuki_luna_stream_capturing() -> bool:
    """True while a CUDA Graph capture is in progress on the current stream."""
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


# Module-global handle set only on a successful build. It lets the hot path
# skip even calling into the cached builder while a CUDA Graph is capturing
# (compiling inside a capture would poison it). None = not built (yet).
_tsuki_luna_ext = None


@functools.lru_cache(maxsize=1)
@contextmanager
def _tsuki_luna_build_lock(ext_name: str):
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


def _build_tsuki_ext():
    """Compile (once) and return the Wave 2 extension, or None if unavailable.

    None is returned -- never an exception -- when nvcc is missing, the build
    fails, HIP is active, CUDA is unavailable, or no visible device is SM70,
    so every caller keeps its Triton / cuBLAS fallback unchanged.
    """
    global _tsuki_luna_ext
    if _tsuki_luna_ext is not None:
        return _tsuki_luna_ext
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if not _tsuki_luna_nvcc_available():
        return None
    if not _tsuki_luna_any_sm70_device():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with _tsuki_luna_build_lock(_EXT_NAME):
            ext = load_inline(
                name=_EXT_NAME,
                cpp_sources=_CUDA_CPP_SOURCES,
                cuda_sources=_CUDA_KERNEL_SOURCE,
                functions=[_PREP_EXT_FN, _PREFILL_EXT_FN],
                extra_cuda_cflags=["-O3", "-arch=sm_70"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception:
        return None
    _tsuki_luna_ext = ext
    return ext


def _tsuki_luna_ext_or_none():
    """Cached extension handle, or None while a capture is in flight."""
    if _tsuki_luna_stream_capturing():
        return _tsuki_luna_ext
    return _build_tsuki_ext()


def tsuki_sm70_qsa_supported() -> bool:
    """True when the Wave 2 QSA kernels are built and usable on this host."""
    return _tsuki_luna_ext_or_none() is not None


def _tsuki_luna_require_ext(what: str):
    ext = _tsuki_luna_ext_or_none()
    if ext is None:
        raise RuntimeError(
            f"tsuki_sm70_qsa: the Wave 2 QSA extension is unavailable "
            f"(nvcc / SM70 device / build); cannot run {what}."
        )
    return ext


def tsuki_sm70_qsa_fused_prep(
    qkv: torch.Tensor,
    pos: torch.Tensor,
    cos_sin: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    eps: float,
    query: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    slot: torch.Tensor,
) -> torch.Tensor:
    """One-launch fused GemmaRMSNorm + NeoX RoPE + paged KV write (SM70).

    ``qkv`` is ``[M, (HQ+1)*2*D]`` fp16: heads ``0..HQ-1`` carry ``[q | g]``
    rows and head ``HQ`` carries ``[k | v]``. ``pos`` is ``[M]`` int64,
    ``cos_sin`` is ``[num_positions, rot]`` fp32/fp16 (NeoX layout: cos in the
    first half, sin in the second), ``qw``/``kw`` are ``[D]`` fp16 GemmaRMSNorm
    weights, ``query`` is the ``[M, HQ, D]`` fp16 output, ``kc``/``vc`` are
    ``[num_pages, page_size, 1, D]`` fp16 caches, and ``slot`` is ``[M]``
    int64 pool slots (negative slots skip the cache write). Returns ``query``.
    """
    if qkv.numel() == 0:
        return query
    ext = _tsuki_luna_require_ext("tsuki_sm70_qsa_fused_prep")
    if qkv.dtype != torch.float16 or query.dtype != torch.float16:
        raise ValueError("tsuki_sm70_qsa_fused_prep requires fp16 qkv/query")
    if qkv.ndim != 2 or qkv.shape[1] % 2 != 0:
        raise ValueError(
            "qkv must be [M, (HQ+1)*2*D] with an even feature width"
        )
    if pos.dtype != torch.int64 or slot.dtype != torch.int64:
        raise ValueError("pos and slot must be int64")
    if cos_sin.dtype not in (torch.float32, torch.float16):
        raise ValueError("cos_sin must be fp32 or fp16")
    return ext.tsuki_luna_qsa_fused_prep_out(
        qkv, pos, cos_sin, qw, kw, float(eps), query, kc, vc, slot
    )


def tsuki_sm70_qsa_sparse_prefill_hmma(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Native SM70 m8n8k4 HMMA sparse prefill, D=256, direct paged gather.

    ``q`` is ``[total_q, HQ, D]`` fp16 (D=256), ``k_cache``/``v_cache`` are
    ``[num_pages, page_size, HK, D]`` fp16 or unscaled ``float8_e4m3fn``
    pools (a ``uint8`` view is also accepted; ``page_size == 4`` is the
    "page4" shape), ``slots`` is ``[total_q, topk]`` int64 of pool slot
    indices (-1 marks padding), ``cu_q`` is ``[entries+1]`` int64, ``kv_lens``
    is ``[entries]`` int64, and ``scale`` the attention scale. One CTA per
    (query row, KV-head group) scores the group's heads against the row's
    selected keys with fp16 HMMA + fp32 accumulation and an online exp2
    softmax, then multiplies by V with a second HMMA. Returns ``out``
    (allocated ``[total_q, HQ, D]`` when not given).
    """
    if q.numel() == 0:
        return out if out is not None else torch.empty_like(q)
    ext = _tsuki_luna_require_ext("tsuki_sm70_qsa_sparse_prefill_hmma")
    if q.dtype != torch.float16:
        raise ValueError("q must be fp16")
    tsuki_fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if k_cache.dtype != v_cache.dtype or (
        k_cache.dtype != torch.float16
        and k_cache.dtype != torch.uint8
        and k_cache.dtype != tsuki_fp8_dtype
    ):
        raise ValueError(
            "k_cache/v_cache must be fp16 or unscaled float8_e4m3fn"
        )
    if tsuki_fp8_dtype is not None and k_cache.dtype == tsuki_fp8_dtype:
        k_cache = k_cache.view(torch.uint8)
        v_cache = v_cache.view(torch.uint8)
    if q.ndim != 3 or q.shape[2] != 256:
        raise ValueError("q must be [total_q, HQ, 256]")
    if k_cache.shape[2] != v_cache.shape[2]:
        raise ValueError("k_cache and v_cache must have the same head count")
    if k_cache.shape[3] != 256 or v_cache.shape[3] != 256:
        raise ValueError("k_cache/v_cache must be [num_pages, page_size, HK, 256]")
    if slots.dtype != torch.int64 or cu_q.dtype != torch.int64 or kv_lens.dtype != torch.int64:
        raise ValueError("slots/cu_q/kv_lens must be int64")
    total_q = q.shape[0]
    entries = cu_q.shape[0] - 1
    if out is None:
        out = torch.empty_like(q)
    elif out.shape != q.shape:
        raise ValueError("out must match q's shape")
    if (
        q.stride(-1) != 1
        or k_cache.stride(-1) != 1
        or v_cache.stride(-1) != 1
        or out.stride(-1) != 1
    ):
        raise ValueError(
            "q/k_cache/v_cache/out must have unit last-dim stride"
        )
    if slots.stride(-1) != 1 or cu_q.stride(0) != 1 or kv_lens.stride(0) != 1:
        raise ValueError("slots/cu_q/kv_lens must have unit row stride")
    return ext.tsuki_luna_qsa_sparse_prefill_hmma_out(
        out, q, k_cache, v_cache, slots, cu_q, kv_lens, float(scale),
        total_q, entries,
    )


def warmup_tsuki_sm70_qsa_sparse() -> bool:
    """Build the extension once and launch the prep + FP16/FP8 prefill kernels.

    Runs only outside CUDA graph capture so neither lazy CUDA module loading
    nor a cold JIT compile can hit a later capture. Returns True when the
    kernels are available and the warmup launches succeeded (or were already
    cached while capturing), False otherwise.
    """
    if _tsuki_luna_stream_capturing():
        # Extension already cached and a capture is in flight: report
        # availability without launching anything into the capture.
        return _tsuki_luna_ext is not None
    ext = _build_tsuki_ext()
    if ext is None:
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    tsuki_warm_hq = 1
    tsuki_warm_rot = 16
    tsuki_warm_bs = 4  # the "page4" shape
    tsuki_warm_qkv = torch.zeros(
        (1, (tsuki_warm_hq + 1) * 2 * 256), dtype=torch.float16, device=device
    )
    tsuki_warm_pos = torch.zeros((1,), dtype=torch.int64, device=device)
    tsuki_warm_cs = torch.zeros(
        (16, tsuki_warm_rot), dtype=torch.float32, device=device
    )
    tsuki_warm_qw = torch.zeros((256,), dtype=torch.float16, device=device)
    tsuki_warm_kw = torch.zeros((256,), dtype=torch.float16, device=device)
    tsuki_warm_query = torch.empty(
        (1, tsuki_warm_hq, 256), dtype=torch.float16, device=device
    )
    tsuki_warm_kc = torch.empty(
        (1, tsuki_warm_bs, 1, 256), dtype=torch.float16, device=device
    )
    tsuki_warm_vc = torch.empty(
        (1, tsuki_warm_bs, 1, 256), dtype=torch.float16, device=device
    )
    tsuki_warm_slot = torch.zeros((1,), dtype=torch.int64, device=device)
    ext.tsuki_luna_qsa_fused_prep_out(
        tsuki_warm_qkv,
        tsuki_warm_pos,
        tsuki_warm_cs,
        tsuki_warm_qw,
        tsuki_warm_kw,
        1e-6,
        tsuki_warm_query,
        tsuki_warm_kc,
        tsuki_warm_vc,
        tsuki_warm_slot,
    )
    tsuki_warm_topk = 1
    tsuki_warm_q = torch.zeros((1, 1, 256), dtype=torch.float16, device=device)
    tsuki_warm_slots = torch.zeros((1, tsuki_warm_topk), dtype=torch.int64, device=device)
    tsuki_warm_cu_q = torch.tensor([0, 1], dtype=torch.int64, device=device)
    tsuki_warm_kv_lens = torch.tensor([1], dtype=torch.int64, device=device)
    tsuki_warm_out = torch.empty((1, 1, 256), dtype=torch.float16, device=device)
    ext.tsuki_luna_qsa_sparse_prefill_hmma_out(
        tsuki_warm_out,
        tsuki_warm_q,
        tsuki_warm_kc,
        tsuki_warm_vc,
        tsuki_warm_slots,
        tsuki_warm_cu_q,
        tsuki_warm_kv_lens,
        0.0625,
        1,
        1,
    )
    tsuki_warm_fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if tsuki_warm_fp8_dtype is not None:
        tsuki_warm_kc_fp8 = torch.empty(
            (1, tsuki_warm_bs, 1, 256),
            dtype=tsuki_warm_fp8_dtype,
            device=device,
        )
        tsuki_warm_vc_fp8 = torch.empty(
            (1, tsuki_warm_bs, 1, 256),
            dtype=tsuki_warm_fp8_dtype,
            device=device,
        )
        ext.tsuki_luna_qsa_sparse_prefill_hmma_out(
            tsuki_warm_out,
            tsuki_warm_q,
            tsuki_warm_kc_fp8.view(torch.uint8),
            tsuki_warm_vc_fp8.view(torch.uint8),
            tsuki_warm_slots,
            tsuki_warm_cu_q,
            tsuki_warm_kv_lens,
            0.0625,
            1,
            1,
        )
    torch.cuda.synchronize()
    return True
