# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Standalone SM70 CUDA QSA paged decode/verify (D=256, fp16) with split-K.

Target path: python/sglang/srt/layers/attention/qsa/tsuki_sm70_qsa_paged_decode.py

Two single-launch CUDA JIT kernels replace the Triton ``_sparse_gqa_paged_decode_split``
path for pre-SM75 (Tesla V100, SM70) QSA decode/verify, eliminating the
``157.3 us/call`` ``_sparse_gqa_paged_decode_split`` hotspot.
Implemented with the Tsukinokan/moon family naming (``tsukinokan``, ``tsuki``,
``luna``, ``moon``) on every internal CUDA kernel, C++ symbol and local variable:

* ``tsuki_luna_qsa_paged_decode_split_sm70_kernel`` -- one CTA per
  (batch row, KV-head group, split). Each warp owns one query head of the
  group (``group_size <= 8``) and its 32 lanes tile the 256-dim reduction as
  32 x ``uint4`` (8 fp16) vector loads. Keys are gathered *directly* from the
  paged KV pool: slot ``s`` resolves as ``page = s / page_size`` /
  ``off = s % page_size`` for a 4D ``[pages, page_size, HK, D]`` cache
  (``page_size`` 1 or 4) or as a flat row for a 3D ``[slots, HK, D]`` cache.
  Validity matches the Triton reference exactly: a position ``p`` of row
  ``b`` is attended only when ``req_indices[b] >= 0`` (the ``-1`` row
  sentinel), ``indices[b, p] >= 0`` (the ``-1`` position sentinel) and
  ``indices[b, p] < kv_lens[b]``. Scores use an online exp2 softmax in fp32;
  the scaled Q and the probabilities are quantized back to fp16 exactly like
  the Triton ``tl.dot`` contract, and the P @ V product accumulates in fp32.

* ``tsuki_luna_qsa_paged_decode_reduce_sm70_kernel`` -- one CTA per
  (batch row, query head) merges the per-split ``(max, normalizer, accumulator)``
  partials with the same global-max/weight formula as Triton's
  ``_sparse_gqa_paged_decode_reduce`` (empty splits contribute zero weight).

* ``warmup_tsuki_sm70_qsa_paged_decode`` -- builds the extension once and
  launches the split+reduce (and single-split) paths on tiny dummy tensors,
  including a ``-1`` row and out-of-range positions, so neither lazy CUDA
  module loading nor a cold JIT compile can land inside a later CUDA Graph
  capture. Call it from the SM70 warmup block in
  ``model_runner_components/cuda_graph_setup.py``.

Evidence status: source-reviewed and byte-compiled (``py_compile``) in the
development workspace. The JIT build and all device behaviour remain
unverified until a V100 run proves otherwise. All kernels are CUDA-Graph
capture/replay safe by construction: no host ``.item()``/``.cpu()`` reads, no
device synchronization, no global tensor cache, and every launch decision comes
from host-side shapes.

The extension is compiled lazily through ``torch.utils.cpp_extension.load_inline``
with ``-arch=sm_70`` under the shared ``sm70_jit_build_lock``, serialized across
TP worker processes. When nvcc is missing, HIP is active, no visible device is
SM70, the ``SGLANG_DISABLE_TSUKI_SM70_QSA_DECODE`` escape hatch is set, or the
build fails for any other reason, the loader returns ``None`` and callers keep
their Triton path unchanged.
"""

from __future__ import annotations

import functools
import os
import shutil
from contextlib import nullcontext
from typing import Any, Optional, Tuple

import torch

__all__ = [
    "tsuki_sm70_qsa_paged_decode_supported",
    "tsuki_sm70_qsa_paged_decode",
    "warmup_tsuki_sm70_qsa_paged_decode",
]

_EXT_NAME = "tsukinokan_sm70_qsa_paged_decode_fp8"
_EXT_FN = "tsuki_luna_qsa_paged_decode_out"
_CUDA_ARCH = "sm_70"
# Escape hatch: SGLANG_DISABLE_TSUKI_SM70_QSA_DECODE forces the Triton fallback.
_ENV_DISABLE = "SGLANG_DISABLE_TSUKI_SM70_QSA_DECODE"

# The host entry point is declared once and reused verbatim as the pybind
# forward declaration *and* as the CUDA definition, so the two sides can never
# drift apart (load_inline binds cpp_sources against cuda_sources byte-for-byte).
_SIG_DECODE = """torch::Tensor tsuki_luna_qsa_paged_decode_out(
    torch::Tensor out,
    torch::Tensor q,
    torch::Tensor kc,
    torch::Tensor vc,
    torch::Tensor req_to_token,
    torch::Tensor req_indices,
    torch::Tensor indices,
    torch::Tensor kv_lens,
    torch::Tensor mid_m,
    torch::Tensor mid_l,
    torch::Tensor mid_o,
    double scale,
    int64_t num_splits)"""

_CUDA_CPP_SOURCES = _SIG_DECODE + ";\n"

_CUDA_KERNEL_SOURCE = r"""
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

namespace tsuki_qsa {
constexpr int kDim = 256;

// Load 16 bytes (8 halves) from *p, falling back to element-wise loads when
// p is not 16-byte aligned (sliced pool views).
__device__ __forceinline__ uint4 tsuki_luna_load8(const half* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  }
  uint4 r = make_uint4(0, 0, 0, 0);
  half* h = reinterpret_cast<half*>(&r);
#pragma unroll
  for (int j = 0; j < 8; ++j) h[j] = __ldg(p + j);
  return r;
}

// Store 16 bytes (8 halves) to *p with the same alignment fallback.
__device__ __forceinline__ void tsuki_luna_store8(half* p, const uint4& v) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0) {
    *reinterpret_cast<uint4*>(p) = v;
  } else {
    const half* h = reinterpret_cast<const half*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = h[j];
  }
}

// ---- Exact inline IEEE 754 FP8 E4M3FN -> IEEE FP16 decode ----------------
// QSA FP8 KV caches store UNSCALED raw float8_e4m3fn bytes (no k/v scale).
// Every finite E4M3FN value is exactly representable in IEEE FP16:
//   * subnormals  mag 1..7   ->  1/512 .. 7/512
//   * mag 8              ->  2^-6
//   * maximum     mag 126    ->  448.0
// The decode places the sign at bit 15/31 and the 7-bit magnitude
// (b & 0x7F) at bits [13:7] / [29:23], then scales by 256.0 (0x5C00) with a
// mul.rn.f16x2. Without -use_fast_math, SM70 f16 arithmetic never flushes
// FP16 subnormals, so the multiply is exact per IEEE 754. E4M3FN NaN
// (0x7F / 0xFF) is overwritten with an FP16 quiet NaN (0x7E00 | sign<<15),
// matching the Triton _decode_fp8_e4m3fn reference.

// Carry-free bytewise NaN detection: adding 0x01010101 carries into bit 7 of
// a byte exactly when (b & 0x7F) == 0x7F; no carry escapes a byte because
// (b & 0x7F) + 1 <= 0x80.
__device__ __forceinline__ uint32_t tsuki_luna_fp8_nan_mask(uint32_t p) {
  return ((p & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

// Reinterpret 16 raw bits as an IEEE FP16 (device-only bit-cast helper).
__device__ __forceinline__ __half tsuki_luna_bits2half(unsigned short bits) {
  __half h;
  *reinterpret_cast<unsigned short*>(&h) = bits;
  return h;
}

// Decode two consecutive FP8 E4M3FN bytes to two IEEE FP16 halves packed in a
// half2 (low lane = low byte). Exact for every finite value (subnormals and
// -0.0 included); NaN lanes are patched by the caller from the bytewise mask.
__device__ __forceinline__ __half2 tsuki_luna_fp8x2_to_half2(uint32_t w) {
  const unsigned lo = w & 0xFFu;
  const unsigned hi = (w >> 8) & 0xFFu;
  // Each byte: sign at bit 15, magnitude (b & 0x7F) << 7 at bits [13:7];
  // __halves2half2 places the two 16-bit halves in the low/high lanes.
  const unsigned raw_lo = ((lo & 0x80u) << 8) | ((lo & 0x7Fu) << 7);
  const unsigned raw_hi = ((hi & 0x80u) << 8) | ((hi & 0x7Fu) << 7);
  const __half2 h = __halves2half2(
      tsuki_luna_bits2half((unsigned short)raw_lo),
      tsuki_luna_bits2half((unsigned short)raw_hi));
  // Exact scale by 256.0 (0x5C00): the raw exponent is biased 8 low, and
  // mul.rn.f16x2 never flushes FP16 subnormals (no -use_fast_math).
  const __half k256 = tsuki_luna_bits2half((unsigned short)0x5C00u);
  return __hmul2(h, __halves2half2(k256, k256));
}

// Decode four consecutive FP8 E4M3FN bytes (p: byte0 in bits [7:0] ... byte3
// in bits [31:24]) to four IEEE FP16 halves packed in a uint2. Any lane whose
// (b & 0x7F) == 0x7F is overwritten with an FP16 quiet NaN (0x7E00 | sign).
__device__ __forceinline__ uint2 tsuki_luna_fp8x4_to_fp16x4(uint32_t p) {
  const __half2 h01 = tsuki_luna_fp8x2_to_half2(p & 0xFFFFu);
  const __half2 h23 = tsuki_luna_fp8x2_to_half2(p >> 16);
  const uint32_t nan = tsuki_luna_fp8_nan_mask(p);
  unsigned short hb[4];
  {
    const unsigned short* s01 = reinterpret_cast<const unsigned short*>(&h01);
    const unsigned short* s23 = reinterpret_cast<const unsigned short*>(&h23);
    hb[0] = s01[0];
    hb[1] = s01[1];
    hb[2] = s23[0];
    hb[3] = s23[1];
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned b = (p >> (8 * j)) & 0xFFu;
    const unsigned is_nan = (nan >> (8 * j + 7)) & 1u;
    if (is_nan) {
      hb[j] = (unsigned short)(0x7E00u | ((b & 0x80u) << 8));
    }
  }
  uint2 out;
  out.x = (unsigned)hb[0] | ((unsigned)hb[1] << 16);
  out.y = (unsigned)hb[2] | ((unsigned)hb[3] << 16);
  return out;
}

// Load 8 consecutive FP8 E4M3FN bytes from *p and decode them to 8 IEEE FP16
// halves returned as a uint4. Uses a vectorized 8-byte __ldg when *p is
// 8-byte aligned, else byte-by-byte __ldg into a uint2 buffer.
__device__ __forceinline__ uint4 tsuki_luna_load8_fp8(const uint8_t* p) {
  uint2 raw;
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
    raw = __ldg(reinterpret_cast<const uint2*>(p));
  } else {
    raw.x = 0u;
    raw.y = 0u;
    unsigned char* rb = reinterpret_cast<unsigned char*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) rb[j] = __ldg(p + j);
  }
  const uint2 lo = tsuki_luna_fp8x4_to_fp16x4(raw.x);
  const uint2 hi = tsuki_luna_fp8x4_to_fp16x4(raw.y);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// Load 8 consecutive fp32 (the split-K accumulator row) vectorized.
__device__ __forceinline__ void tsuki_luna_load8f(const float* p, float (&dst)[8]) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = __ldg(p + j);
  }
}

__device__ __forceinline__ float tsuki_luna_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float tsuki_luna_warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

template <typename IdxT, typename SlotT, typename ReqT, typename LenT>
struct TsukiLunaDecodeArgs {
  const half* q;             // [batch, HQ, D]
  const half* kc;            // [pages, page_size, HK, D] or [slots, HK, D]
  const half* vc;            // same layout as kc
  const IdxT* indices;       // [batch, topk], -1 = invalid position
  const SlotT* req_to_token; // [reqs, slots] pool slot table
  const ReqT* req_indices;   // [batch], -1 = invalid row
  const LenT* kv_lens;       // [batch] visible-key limit per row
  half* out;                 // [batch, HQ, D]
  float* mid_m;              // [batch*HQ*num_splits] raw per-split max
  float* mid_l;              // [batch*HQ*num_splits] raw per-split normalizer
  float* mid_o;              // [batch*HQ*num_splits, D] raw accumulator
  long long sq_b, sq_h;
  long long sk_page, sk_tok, sk_head;
  long long sv_page, sv_tok, sv_head;
  long long sr_0, sr_1;
  long long si_b, si_n;
  long long so_b, so_h;
  int batch, HQ, HK, G, topk, num_splits, page_size, split_size;
  float scale_log2;
};

// One CTA per (batch row, KV-head group, split). Each warp owns one query
// head of the group (idle when the group is smaller than 8); its 32 lanes
// tile the 256-dim reduction as 32 x uint4 (8 fp16) vector loads. Validity
// and the online-softmax arithmetic match the Triton reference in
// sparse_attn.py exactly: -1 row/position sentinels and the kv_lens bound
// gate every key, the scaled Q and the probabilities round to fp16, and
// P @ V accumulates in fp32.
template <int PAGE_SIZE, bool IS_FP8, typename IdxT, typename SlotT, typename ReqT, typename LenT>
__global__ void __launch_bounds__(256, 2)
    tsuki_luna_qsa_paged_decode_split_sm70_kernel(
        const TsukiLunaDecodeArgs<IdxT, SlotT, ReqT, LenT> a) {
  const int tsuki_b = (int)blockIdx.x;
  const int tsuki_g = (int)blockIdx.y;
  const int tsuki_s = (int)blockIdx.z;
  const int tsuki_warp = (int)(threadIdx.x >> 5);
  const int tsuki_lane = (int)(threadIdx.x & 31);

  if (tsuki_warp >= a.G) return;

  const int tsuki_c8 = tsuki_lane << 3;
  const int tsuki_h = tsuki_g * a.G + tsuki_warp;

  const ReqT tsuki_req = a.req_indices[tsuki_b];
  const LenT tsuki_len = a.kv_lens[tsuki_b];
  const bool tsuki_req_ok = tsuki_req >= 0;
  const long long tsuki_len64 = (long long)tsuki_len;

  const int tsuki_split_start = tsuki_s * a.split_size;
  const int tsuki_split_end = min(tsuki_split_start + a.split_size, a.topk);

  // Scaled, fp16-quantized Q slice over dims [c8, c8+8) -- the same
  // (q * scale * log2e).to(fp16) contract as the Triton kernel.
  float tsuki_qs[8];
  {
    const half* qp = a.q + (long long)tsuki_b * a.sq_b +
                     (long long)tsuki_h * a.sq_h + tsuki_c8;
    const uint4 rq = tsuki_luna_load8(qp);
    const half* qh = reinterpret_cast<const half*>(&rq);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      tsuki_qs[j] = __half2float(
          __float2half_rn(__half2float(qh[j]) * a.scale_log2));
    }
  }

  float tsuki_m = -INFINITY;
  float tsuki_l = 0.f;
  float tsuki_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const half* k_head = a.kc + (long long)tsuki_g * a.sk_head;
  const half* v_head = a.vc + (long long)tsuki_g * a.sv_head;

  for (int p = tsuki_split_start; p < tsuki_split_end; ++p) {
    const IdxT pos =
        a.indices[(long long)tsuki_b * a.si_b + (long long)p * a.si_n];
    // Identical gate to the Triton kernel: req >= 0, pos >= 0, pos < kv_len.
    if (!tsuki_req_ok || pos < 0 || (long long)pos >= tsuki_len64) continue;
    const SlotT slot = a.req_to_token[(long long)tsuki_req * a.sr_0 +
                                      (long long)pos * a.sr_1];
    long long moon_page, moon_off;
    if (PAGE_SIZE == 4) {
      moon_page = (long long)slot >> 2;
      moon_off = (long long)slot & 3;
    } else {
      moon_page = (long long)slot;
      moon_off = 0;
    }
    uint4 rk, rv;
    if (IS_FP8) {
      const uint8_t* kp = reinterpret_cast<const uint8_t*>(a.kc) +
          (long long)tsuki_g * a.sk_head + moon_page * a.sk_page +
          moon_off * a.sk_tok + tsuki_c8;
      const uint8_t* vp = reinterpret_cast<const uint8_t*>(a.vc) +
          (long long)tsuki_g * a.sv_head + moon_page * a.sv_page +
          moon_off * a.sv_tok + tsuki_c8;
      rk = tsuki_luna_load8_fp8(kp);
      rv = tsuki_luna_load8_fp8(vp);
    } else {
      const half* kp =
          k_head + moon_page * a.sk_page + moon_off * a.sk_tok + tsuki_c8;
      const half* vp =
          v_head + moon_page * a.sv_page + moon_off * a.sv_tok + tsuki_c8;
      rk = tsuki_luna_load8(kp);
      rv = tsuki_luna_load8(vp);
    }
    const half* kh = reinterpret_cast<const half*>(&rk);
    const half* vh = reinterpret_cast<const half*>(&rv);

    float score = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      score += tsuki_qs[j] * __half2float(kh[j]);
    score = tsuki_luna_warp_sum(score);

    // Online exp2 softmax (fp32); invalid keys never reach this point, so
    // m_new is always finite here and alpha never sees -inf - -inf.
    const float m_new = fmaxf(tsuki_m, score);
    const float alpha = exp2f(tsuki_m - m_new);
    const float pr = exp2f(score - m_new);
    tsuki_l = tsuki_l * alpha + pr;
    tsuki_m = m_new;
    const float pf = __half2float(__float2half_rn(pr));
#pragma unroll
    for (int j = 0; j < 8; ++j)
      tsuki_acc[j] = tsuki_acc[j] * alpha + pf * __half2float(vh[j]);
  }

  if (a.num_splits == 1) {
    half* op = a.out + (long long)tsuki_b * a.so_b +
               (long long)tsuki_h * a.so_h + tsuki_c8;
    uint4 ro = make_uint4(0, 0, 0, 0);
    half* oh = reinterpret_cast<half*>(&ro);
    if (tsuki_l > 0.f) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        oh[j] = __float2half_rn(tsuki_acc[j] / tsuki_l);
    }
    tsuki_luna_store8(op, ro);
  } else {
    const int slot_id = ((tsuki_b * a.HQ) + tsuki_h) * a.num_splits + tsuki_s;
    a.mid_m[slot_id] = tsuki_m;
    a.mid_l[slot_id] = tsuki_l;
    float* mo = a.mid_o + (long long)slot_id * kDim + tsuki_c8;
#pragma unroll
    for (int j = 0; j < 8; ++j) mo[j] = tsuki_acc[j];
  }
}

struct TsukiLunaReduceArgs {
  const float* mid_m;
  const float* mid_l;
  const float* mid_o;
  half* out;
  long long so_b, so_h;
  int HQ, num_splits;
};

// One CTA per (batch row, query head): merges the per-split
// (max, normalizer, accumulator) partials exactly like Triton's
// _sparse_gqa_paged_decode_reduce: o weighted by exp2(m_s - gm),
// divided by sum(l_s * exp2(m_s - gm)); empty splits contribute nothing.
__global__ void __launch_bounds__(256, 2)
    tsuki_luna_qsa_paged_decode_reduce_sm70_kernel(const TsukiLunaReduceArgs a) {
  const int tsuki_b = (int)blockIdx.x;
  const int tsuki_h = (int)blockIdx.y;
  const int tsuki_tid = (int)threadIdx.x;
  __shared__ float tsuki_s_alpha[32];
  __shared__ float tsuki_s_total_l;
  __shared__ float tsuki_s_o[8][256];

  const int tsuki_base = (tsuki_b * a.HQ + tsuki_h) * a.num_splits;

  if (tsuki_tid < 32) {
    float m = -INFINITY;
    if (tsuki_tid < a.num_splits) m = a.mid_m[tsuki_base + tsuki_tid];
    const float gm = tsuki_luna_warp_max(m);
    float w = 0.f, lw = 0.f;
    if (tsuki_tid < a.num_splits) {
      const float l = a.mid_l[tsuki_base + tsuki_tid];
      if (l > 0.f) {
        w = exp2f(m - gm);
        lw = l * w;
      }
    }
    const float total = tsuki_luna_warp_sum(lw);
    if (tsuki_tid < a.num_splits) tsuki_s_alpha[tsuki_tid] = w;
    if (tsuki_tid == 0) tsuki_s_total_l = total;
  }
  __syncthreads();

  // Eight split groups x 32 dim slices; each thread folds its split stride
  // (sg, sg+8, sg+16, sg+24) into an 8-dim fp32 accumulator.
  const int tsuki_sg = tsuki_tid >> 5;
  const int tsuki_d = tsuki_tid & 31;
  float tsuki_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int si = tsuki_sg; si < a.num_splits; si += 8) {
    const float w = tsuki_s_alpha[si];
    float o8[8];
    tsuki_luna_load8f(a.mid_o + (long long)(tsuki_base + si) * kDim + tsuki_d * 8, o8);
#pragma unroll
    for (int j = 0; j < 8; ++j) tsuki_acc[j] += o8[j] * w;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j)
    tsuki_s_o[tsuki_sg][tsuki_d * 8 + j] = tsuki_acc[j];
  __syncthreads();

  if (tsuki_tid < 32) {
    const int d = tsuki_tid;
    half* op = a.out + (long long)tsuki_b * a.so_b +
               (long long)tsuki_h * a.so_h + d * 8;
    uint4 ro = make_uint4(0, 0, 0, 0);
    half* oh = reinterpret_cast<half*>(&ro);
    const float denom = tsuki_s_total_l;
    if (denom > 0.f) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float sum = 0.f;
#pragma unroll
        for (int sg = 0; sg < 8; ++sg) sum += tsuki_s_o[sg][d * 8 + j];
        oh[j] = __float2half_rn(sum / denom);
      }
    }
    tsuki_luna_store8(op, ro);
  }
}

}  // namespace tsuki_qsa
using namespace tsuki_qsa;

torch::Tensor tsuki_luna_qsa_paged_decode_out(
    torch::Tensor out, torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor req_to_token, torch::Tensor req_indices,
    torch::Tensor indices, torch::Tensor kv_lens,
    torch::Tensor mid_m, torch::Tensor mid_l, torch::Tensor mid_o,
    double scale, int64_t num_splits) {
  const c10::cuda::CUDAGuard guard(q.device());
  const bool moon_is_fp8_kv =
      kc.scalar_type() == at::kByte && vc.scalar_type() == at::kByte;
  TORCH_CHECK(
      q.is_cuda() && q.scalar_type() == at::kHalf &&
          out.scalar_type() == at::kHalf,
      "tsuki_luna_qsa_paged_decode_out requires FP16 q/out");
  TORCH_CHECK(
      (kc.scalar_type() == at::kHalf && vc.scalar_type() == at::kHalf) ||
          moon_is_fp8_kv,
      "tsuki_luna_qsa_paged_decode_out requires FP16 or uint8 (FP8 E4M3FN) "
      "k_cache/v_cache");
  TORCH_CHECK(
      q.dim() == 3 && q.size(2) == kDim && out.dim() == 3 && out.size(2) == kDim,
      "tsuki_luna_qsa_paged_decode_out requires [batch, heads, 256] q/out");
  TORCH_CHECK(
      (kc.dim() == 3 || kc.dim() == 4) && (vc.dim() == 3 || vc.dim() == 4),
      "tsuki_luna_qsa_paged_decode_out k_cache/v_cache must be rank 3 or 4");
  TORCH_CHECK(kc.sizes() == vc.sizes(),
      "tsuki_luna_qsa_paged_decode_out k_cache and v_cache must match");
  TORCH_CHECK(
      kc.size(-1) == kDim && vc.size(-1) == kDim,
      "tsuki_luna_qsa_paged_decode_out requires head dim 256");
  const int page_size = kc.dim() == 4 ? (int)kc.size(1) : 1;
  TORCH_CHECK(
      page_size == 1 || page_size == 4,
      "tsuki_luna_qsa_paged_decode_out supports page_size 1 or 4");
  TORCH_CHECK(
      (req_to_token.scalar_type() == at::kInt ||
       req_to_token.scalar_type() == at::kLong) &&
          (req_indices.scalar_type() == at::kInt ||
           req_indices.scalar_type() == at::kLong) &&
          (indices.scalar_type() == at::kInt ||
           indices.scalar_type() == at::kLong) &&
          (kv_lens.scalar_type() == at::kInt ||
           kv_lens.scalar_type() == at::kLong),
      "tsuki_luna_qsa_paged_decode_out requires int32/int64 index tensors");
  TORCH_CHECK(
      req_to_token.dim() == 2 && req_indices.dim() == 1 &&
          indices.dim() == 2 && kv_lens.dim() == 1,
      "tsuki_luna_qsa_paged_decode_out has unexpected tensor ranks");

  const int batch = (int)q.size(0);
  const int HQ = (int)q.size(1);
  const int HK = kc.dim() == 4 ? (int)kc.size(2) : (int)kc.size(1);
  const int G = HQ / HK;
  TORCH_CHECK(
      HQ % HK == 0 && G >= 1 && G <= 8,
      "tsuki_luna_qsa_paged_decode_out requires a group size that divides "
      "HQ and fits 1..8");
  const int topk = (int)indices.size(1);
  TORCH_CHECK(
      num_splits >= 1 && num_splits <= topk,
      "tsuki_luna_qsa_paged_decode_out num_splits must be in [1, topk]");
  // The reduce kernel merges through a fixed 32-slot shared array.
  TORCH_CHECK(
      num_splits <= 32,
      "tsuki_luna_qsa_paged_decode_out num_splits must not exceed 32");
  TORCH_CHECK(
      q.stride(2) == 1 && kc.stride(-1) == 1 && vc.stride(-1) == 1 &&
          out.stride(-1) == 1,
      "tsuki_luna_qsa_paged_decode_out requires unit last-dim strides");
  TORCH_CHECK(
      (kc.dim() == 3
           ? (kc.stride(0) % 8 == 0 && kc.stride(1) % 8 == 0)
           : (kc.stride(0) % 8 == 0 && kc.stride(1) % 8 == 0 &&
              kc.stride(2) % 8 == 0)) &&
          (vc.dim() == 3
               ? (vc.stride(0) % 8 == 0 && vc.stride(1) % 8 == 0)
               : (vc.stride(0) % 8 == 0 && vc.stride(1) % 8 == 0 &&
                  vc.stride(2) % 8 == 0)) &&
          q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0 &&
          out.stride(0) % 8 == 0 && out.stride(1) % 8 == 0,
      "tsuki_luna_qsa_paged_decode_out requires 16-byte aligned strides");
  TORCH_CHECK(
      req_to_token.stride(1) == 1 && req_indices.stride(0) == 1 &&
          indices.stride(1) == 1 && kv_lens.stride(0) == 1,
      "tsuki_luna_qsa_paged_decode_out requires contiguous index columns");
  if (num_splits > 1) {
    const long long needed = (long long)batch * HQ * num_splits;
    TORCH_CHECK(
        mid_m.numel() >= needed && mid_l.numel() >= needed &&
            mid_o.dim() == 2 && mid_o.size(1) == kDim &&
            mid_o.is_contiguous() && mid_o.numel() >= needed * kDim,
        "tsuki_luna_qsa_paged_decode_out workspace is too small");
  }

  const bool moon_idx_i32 = indices.scalar_type() == at::kInt;
  const bool moon_slot_i32 = req_to_token.scalar_type() == at::kInt;
  const bool moon_req_i32 = req_indices.scalar_type() == at::kInt;
  const bool moon_len_i32 = kv_lens.scalar_type() == at::kInt;

  auto st = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)batch, (unsigned)HK, (unsigned)num_splits);

#define TSUKI_LUNA_MAKE_ARGS(IdxT, SlotT, ReqT, LenT) \
  TsukiLunaDecodeArgs<IdxT, SlotT, ReqT, LenT> a{ \
      reinterpret_cast<const half*>(q.data_ptr()), \
      reinterpret_cast<const half*>(kc.data_ptr()), \
      reinterpret_cast<const half*>(vc.data_ptr()), \
      reinterpret_cast<const IdxT*>(indices.data_ptr()), \
      reinterpret_cast<const SlotT*>(req_to_token.data_ptr()), \
      reinterpret_cast<const ReqT*>(req_indices.data_ptr()), \
      reinterpret_cast<const LenT*>(kv_lens.data_ptr()), \
      reinterpret_cast<half*>(out.data_ptr()), \
      (num_splits > 1) ? mid_m.data_ptr<float>() : nullptr, \
      (num_splits > 1) ? mid_l.data_ptr<float>() : nullptr, \
      (num_splits > 1) ? mid_o.data_ptr<float>() : nullptr, \
      q.stride(0), q.stride(1), \
      kc.stride(0), \
      kc.dim() == 4 ? kc.stride(1) : 0, \
      kc.dim() == 4 ? kc.stride(2) : kc.stride(1), \
      vc.stride(0), \
      vc.dim() == 4 ? vc.stride(1) : 0, \
      vc.dim() == 4 ? vc.stride(2) : vc.stride(1), \
      req_to_token.stride(0), req_to_token.stride(1), \
      indices.stride(0), indices.stride(1), \
      out.stride(0), out.stride(1), \
      batch, HQ, HK, G, topk, (int)num_splits, page_size, \
      (topk + (int)num_splits - 1) / (int)num_splits, \
      (float)(scale * 1.4426950408889634) }

#define TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, IdxT, SlotT, ReqT, LenT) { \
    TSUKI_LUNA_MAKE_ARGS(IdxT, SlotT, ReqT, LenT); \
    tsuki_luna_qsa_paged_decode_split_sm70_kernel< \
        PS, IS_FP8, IdxT, SlotT, ReqT, LenT><<<grid, 256, 0, st>>>(a); \
  }

#define TSUKI_LUNA_DISPATCH_ALL(PS, IS_FP8) \
  if (moon_idx_i32) { \
    if (moon_slot_i32) { \
      if (moon_req_i32) { \
        if (moon_len_i32) { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int32_t, int32_t, int32_t, int32_t) \
        } else { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int32_t, int32_t, int32_t, int64_t) \
        } \
      } else { \
        if (moon_len_i32) { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int32_t, int32_t, int64_t, int32_t) \
        } else { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int32_t, int32_t, int64_t, int64_t) \
        } \
      } \
    } else { \
      if (moon_req_i32) { \
        if (moon_len_i32) { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int32_t, int64_t, int32_t, int32_t) \
        } else { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int32_t, int64_t, int32_t, int64_t) \
        } \
      } else { \
        if (moon_len_i32) { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int32_t, int64_t, int64_t, int32_t) \
        } else { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int32_t, int64_t, int64_t, int64_t) \
        } \
      } \
    } \
  } else { \
    if (moon_slot_i32) { \
      if (moon_req_i32) { \
        if (moon_len_i32) { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int64_t, int32_t, int32_t, int32_t) \
        } else { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int64_t, int32_t, int32_t, int64_t) \
        } \
      } else { \
        if (moon_len_i32) { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int64_t, int32_t, int64_t, int32_t) \
        } else { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int64_t, int32_t, int64_t, int64_t) \
        } \
      } \
    } else { \
      if (moon_req_i32) { \
        if (moon_len_i32) { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int64_t, int64_t, int32_t, int32_t) \
        } else { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int64_t, int64_t, int32_t, int64_t) \
        } \
      } else { \
        if (moon_len_i32) { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int64_t, int64_t, int64_t, int32_t) \
        } else { \
          TSUKI_LUNA_LAUNCH_SPLIT(PS, IS_FP8, int64_t, int64_t, int64_t, int64_t) \
        } \
      } \
    } \
  }

  if (moon_is_fp8_kv) {
    if (page_size == 4) {
      TSUKI_LUNA_DISPATCH_ALL(4, true);
    } else {
      TSUKI_LUNA_DISPATCH_ALL(1, true);
    }
  } else {
    if (page_size == 4) {
      TSUKI_LUNA_DISPATCH_ALL(4, false);
    } else {
      TSUKI_LUNA_DISPATCH_ALL(1, false);
    }
  }
  if (num_splits > 1) {
    TsukiLunaReduceArgs ra{
        mid_m.data_ptr<float>(),
        mid_l.data_ptr<float>(),
        mid_o.data_ptr<float>(),
        reinterpret_cast<half*>(out.data_ptr()),
        out.stride(0),
        out.stride(1),
        HQ,
        (int)num_splits,
    };
    tsuki_luna_qsa_paged_decode_reduce_sm70_kernel
        <<<dim3((unsigned)batch, (unsigned)HQ), 256, 0, st>>>(ra);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
"""


@functools.lru_cache(maxsize=1)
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


def _tsuki_luna_disabled_by_env() -> bool:
    """True when SGLANG_DISABLE_TSUKI_SM70_QSA_DECODE forces the fallback."""
    return os.environ.get(_ENV_DISABLE, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


# Module-global handle set only on a successful build. It lets the hot path
# skip even calling into the cached builder while a CUDA Graph is capturing
# (compiling inside a capture would poison it). None = not built (yet).
_tsuki_luna_ext = None


def _build_tsuki_ext() -> Optional[Any]:
    """Compile (once) and return the QSA paged decode extension, or None.

    None is returned -- never an exception -- when the escape hatch is set,
    nvcc is missing, the build fails, HIP is active, CUDA is unavailable, or
    no visible device is SM70, so every caller keeps its Triton path
    unchanged. The build runs under the shared ``sm70_jit_build_lock`` so
    concurrent TP worker processes never compile the same extension twice.
    """
    global _tsuki_luna_ext
    if _tsuki_luna_ext is not None:
        return _tsuki_luna_ext
    if _tsuki_luna_disabled_by_env():
        return None
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if not _tsuki_luna_nvcc_available():
        return None
    if not _tsuki_luna_any_sm70_device():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        try:
            from sglang.kernels.ops.quantization.sm70_w4a16_cuda import (
                sm70_jit_build_lock,
            )

            lock_ctx = sm70_jit_build_lock(_EXT_NAME)
        except Exception:
            lock_ctx = nullcontext()
        with lock_ctx:
            ext = load_inline(
                name=_EXT_NAME,
                cpp_sources=_CUDA_CPP_SOURCES,
                cuda_sources=_CUDA_KERNEL_SOURCE,
                functions=[_EXT_FN],
                extra_cuda_cflags=["-O3", "-arch=" + _CUDA_ARCH],
                extra_cflags=["-O3"],
                with_cuda=True,
                verbose=False,
            )
    except Exception:
        return None
    _tsuki_luna_ext = ext
    return ext


def _tsuki_luna_ext_or_none() -> Optional[Any]:
    """Cached extension handle, or None while a capture is in flight."""
    if _tsuki_luna_stream_capturing():
        return _tsuki_luna_ext
    return _build_tsuki_ext()


def tsuki_sm70_qsa_paged_decode_supported(device=None) -> bool:
    """True when the SM70 QSA paged decode extension can be used here.

    Cheap host-side check only (escape hatch, CUDA availability, nvcc, SM70
    capability): it never compiles anything. The build happens lazily on the
    first actual call or warmup, outside CUDA graph capture.
    """
    if _tsuki_luna_disabled_by_env():
        return False
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if not _tsuki_luna_nvcc_available():
        return False
    if device is None:
        return _tsuki_luna_any_sm70_device()
    return _tsuki_luna_is_sm70_device(device)


def _tsuki_luna_recommended_num_splits(batch: int, num_kv_heads: int, topk: int) -> int:
    """Mirror of ``recommended_qsa_triton_num_splits`` (same Split-K policy)."""
    if topk <= 64:
        return 1
    base_ctas = max(1, batch * num_kv_heads)
    if base_ctas <= 4:
        splits = 32
    elif base_ctas <= 16:
        splits = 16
    elif base_ctas <= 32:
        splits = 4
    else:
        splits = 1
    return max(1, min(splits, topk // 32))


def tsuki_sm70_qsa_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    *,
    num_splits: int = 0,
    workspace: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """SM70 CUDA split-K sparse GQA decode straight from the paged KV pool.

    Mirrors ``sparse_gqa_paged_decode_triton``: row ``r`` attends the logical
    positions ``indices[r]`` of request ``req_indices[r]`` that are ``>= 0``
    and below ``kv_lens[r]``, reading K/V in place through ``req_to_token``.
    ``k_cache`` / ``v_cache`` may be a 3D ``[slots, HK, D]`` pool (page size 1)
    or a 4D ``[pages, page_size, HK, D]`` pool (page size 1 or 4); ``D == 256``
    and the KV caches are fp16 or unscaled float8_e4m3fn (q/out stay fp16).
    The extension must already be built and usable (see
    ``tsuki_sm70_qsa_paged_decode_supported``); callers that want the Triton
    fallback keep their own gate.
    """
    ext = _tsuki_luna_ext_or_none()
    if ext is None:
        raise RuntimeError(
            "tsuki_sm70_qsa_paged_decode requires the SM70 QSA decode "
            "extension; check tsuki_sm70_qsa_paged_decode_supported() and "
            "the " + _ENV_DISABLE + " escape hatch"
        )
    if q.dtype != torch.float16:
        raise ValueError("q must be fp16")
    if k_cache.dtype != v_cache.dtype or k_cache.dtype not in (
        torch.float16,
        torch.float8_e4m3fn,
    ):
        raise ValueError(
            "k_cache/v_cache must be fp16 or float8_e4m3fn (matching dtypes)"
        )
    if q.ndim != 3 or q.shape[2] != 256:
        raise ValueError("q must be [batch, num_q_heads, 256]")
    if k_cache.shape[-1] != 256 or v_cache.shape[-1] != 256:
        raise ValueError("k_cache/v_cache must end in head dim 256")
    if k_cache.shape != v_cache.shape:
        raise ValueError("k_cache and v_cache must have the same shape")
    num_q_heads = q.shape[1]
    num_kv_heads = k_cache.shape[2] if k_cache.ndim == 4 else k_cache.shape[1]
    if num_kv_heads == 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if num_q_heads // num_kv_heads > 8:
        raise ValueError("group size must fit 1..8")
    topk = indices.shape[-1]
    out = torch.empty_like(q)
    if q.shape[0] == 0 or topk == 0:
        return out
    if num_splits <= 0:
        num_splits = _tsuki_luna_recommended_num_splits(
            q.shape[0], num_kv_heads, topk
        )
    num_splits = max(1, min(int(num_splits), topk))
    if num_splits > 1:
        needed = q.shape[0] * num_q_heads * num_splits
        if (
            workspace is None
            or workspace[0].numel() < needed
            or workspace[2].dim() != 2
            or workspace[2].shape[1] != 256
        ):
            mid_m = torch.empty(needed, dtype=torch.float32, device=q.device)
            mid_l = torch.empty(needed, dtype=torch.float32, device=q.device)
            mid_o = torch.empty(
                (needed, 256), dtype=torch.float32, device=q.device
            )
        else:
            mid_m, mid_l, mid_o = workspace
    else:
        mid_m = mid_l = mid_o = q
    if k_cache.dtype == torch.float8_e4m3fn:
        k_arg = k_cache.view(torch.uint8)
        v_arg = v_cache.view(torch.uint8)
    else:
        k_arg = k_cache
        v_arg = v_cache
    return ext.tsuki_luna_qsa_paged_decode_out(
        out,
        q,
        k_arg,
        v_arg,
        req_to_token,
        req_indices,
        indices,
        kv_lens,
        mid_m,
        mid_l,
        mid_o,
        float(scale),
        num_splits,
    )


def warmup_tsuki_sm70_qsa_paged_decode() -> bool:
    """Build the extension once and launch every decode path on tiny dummies.

    Covers the multi-split 3D pool (page size 1), the multi-split 4D pool
    (page size 4) and the single-split direct-write path, including a ``-1``
    row sentinel, ``-1`` position sentinels and out-of-range positions. Runs
    only outside CUDA graph capture so neither lazy CUDA module loading nor a
    cold JIT compile can hit a later capture. Returns True when the kernels
    are available and the warmup launches succeeded (or were already cached
    while capturing). A failed launch or check returns False instead of
    raising, so one bad case can never abort the sibling warmups.
    """
    if _tsuki_luna_stream_capturing():
        # Extension already cached and a capture is in flight: report
        # availability without launching anything into the capture.
        return _tsuki_luna_ext is not None
    ext = _build_tsuki_ext()
    if ext is None:
        return False
    try:
        device = torch.device("cuda", torch.cuda.current_device())

        # Case 1: 3D pool (page size 1), two rows, one KV head, 8 query heads
        # (group size 8), topk 64 over 8 splits. Row 1 carries the -1 row
        # sentinel; row 0 mixes valid, -1 and out-of-range positions.
        tsuki_warm_batch = 2
        tsuki_warm_hq = 8
        tsuki_warm_hk = 1
        tsuki_warm_topk = 64
        tsuki_warm_slots = 128
        tsuki_warm_splits = 8
        tsuki_warm_q = torch.zeros(
            (tsuki_warm_batch, tsuki_warm_hq, 256), dtype=torch.float16, device=device
        )
        tsuki_warm_k = torch.zeros(
            (tsuki_warm_slots, tsuki_warm_hk, 256), dtype=torch.float16, device=device
        )
        tsuki_warm_v = torch.zeros(
            (tsuki_warm_slots, tsuki_warm_hk, 256), dtype=torch.float16, device=device
        )
        tsuki_warm_r2t = torch.zeros(
            (4, tsuki_warm_slots), dtype=torch.int32, device=device
        )
        tsuki_warm_req = torch.tensor([0, -1], dtype=torch.int64, device=device)
        tsuki_warm_idx = torch.full(
            (tsuki_warm_batch, tsuki_warm_topk), -1, dtype=torch.int32, device=device
        )
        tsuki_warm_idx[0, :8] = torch.arange(8, dtype=torch.int32, device=device)
        tsuki_warm_idx[0, 8] = tsuki_warm_slots + 5  # out-of-range position
        tsuki_warm_lens = torch.tensor([64, 0], dtype=torch.int32, device=device)
        tsuki_warm_needed = tsuki_warm_batch * tsuki_warm_hq * tsuki_warm_splits
        tsuki_warm_mid_m = torch.empty(
            tsuki_warm_needed, dtype=torch.float32, device=device
        )
        tsuki_warm_mid_l = torch.empty(
            tsuki_warm_needed, dtype=torch.float32, device=device
        )
        tsuki_warm_mid_o = torch.empty(
            (tsuki_warm_needed, 256), dtype=torch.float32, device=device
        )
        tsuki_warm_out = torch.empty_like(tsuki_warm_q)
        ext.tsuki_luna_qsa_paged_decode_out(
            tsuki_warm_out,
            tsuki_warm_q,
            tsuki_warm_k,
            tsuki_warm_v,
            tsuki_warm_r2t,
            tsuki_warm_req,
            tsuki_warm_idx,
            tsuki_warm_lens,
            tsuki_warm_mid_m,
            tsuki_warm_mid_l,
            tsuki_warm_mid_o,
            0.0625,
            tsuki_warm_splits,
        )

        # Case 2: 4D pool (page size 4), one row, two KV heads (group size 4),
        # topk 8 over 2 splits -- exercises the page/off decomposition.
        tsuki_warm_k2 = torch.zeros((1, 4, 2, 256), dtype=torch.float16, device=device)
        tsuki_warm_v2 = torch.zeros((1, 4, 2, 256), dtype=torch.float16, device=device)
        tsuki_warm_q2 = torch.zeros((1, 8, 256), dtype=torch.float16, device=device)
        tsuki_warm_r2t2 = torch.zeros((1, 8), dtype=torch.int64, device=device)
        tsuki_warm_req2 = torch.tensor([0], dtype=torch.int64, device=device)
        tsuki_warm_idx2 = torch.tensor(
            [[0, 1, 2, 3, -1, -1, 1, 2]], dtype=torch.int64, device=device
        )
        tsuki_warm_lens2 = torch.tensor([16], dtype=torch.int32, device=device)
        tsuki_warm_out2 = torch.empty_like(tsuki_warm_q2)
        tsuki_warm_needed2 = 1 * 8 * 2
        tsuki_warm_mid_m2 = torch.empty(
            tsuki_warm_needed2, dtype=torch.float32, device=device
        )
        tsuki_warm_mid_l2 = torch.empty(
            tsuki_warm_needed2, dtype=torch.float32, device=device
        )
        tsuki_warm_mid_o2 = torch.empty(
            (tsuki_warm_needed2, 256), dtype=torch.float32, device=device
        )
        ext.tsuki_luna_qsa_paged_decode_out(
            tsuki_warm_out2,
            tsuki_warm_q2,
            tsuki_warm_k2,
            tsuki_warm_v2,
            tsuki_warm_r2t2,
            tsuki_warm_req2,
            tsuki_warm_idx2,
            tsuki_warm_lens2,
            tsuki_warm_mid_m2,
            tsuki_warm_mid_l2,
            tsuki_warm_mid_o2,
            0.0625,
            2,
        )

        # Case 3: single-split direct write (num_splits == 1, mid placeholders).
        tsuki_warm_idx3 = torch.tensor(
            [[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=device
        )
        tsuki_warm_lens3 = torch.tensor([8], dtype=torch.int32, device=device)
        tsuki_warm_q3 = tsuki_warm_q.narrow(0, 0, 1)
        tsuki_warm_out3 = torch.empty_like(tsuki_warm_q3)
        ext.tsuki_luna_qsa_paged_decode_out(
            tsuki_warm_out3,
            tsuki_warm_q3,
            tsuki_warm_k,
            tsuki_warm_v,
            tsuki_warm_r2t,
            torch.tensor([0], dtype=torch.int64, device=device),
            tsuki_warm_idx3,
            tsuki_warm_lens3,
            tsuki_warm_out3,
            tsuki_warm_out3,
            tsuki_warm_out3,
            0.0625,
            1,
        )
        # Case 4: FP8 E4M3FN KV pool (page size 1), one row, one KV head, 8
        # query heads (group size 8), single split. Exercises the IS_FP8
        # template instantiation and the inline FP8->FP16 decode so the FP8
        # kernels are module-loaded at init time (no serving-time stall).
        tsuki_warm_k8 = torch.zeros(
            (tsuki_warm_slots, tsuki_warm_hk, 256),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        tsuki_warm_v8 = torch.zeros(
            (tsuki_warm_slots, tsuki_warm_hk, 256),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        tsuki_warm_q8 = torch.zeros(
            (1, tsuki_warm_hq, 256), dtype=torch.float16, device=device
        )
        tsuki_warm_r2t8 = torch.zeros(
            (1, tsuki_warm_slots), dtype=torch.int32, device=device
        )
        tsuki_warm_req8 = torch.tensor([0], dtype=torch.int64, device=device)
        tsuki_warm_idx8 = torch.tensor(
            [[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=device
        )
        tsuki_warm_lens8 = torch.tensor([8], dtype=torch.int32, device=device)
        tsuki_warm_out8 = torch.empty_like(tsuki_warm_q8)
        ext.tsuki_luna_qsa_paged_decode_out(
            tsuki_warm_out8,
            tsuki_warm_q8,
            tsuki_warm_k8.view(torch.uint8),
            tsuki_warm_v8.view(torch.uint8),
            tsuki_warm_r2t8,
            tsuki_warm_req8,
            tsuki_warm_idx8,
            tsuki_warm_lens8,
            tsuki_warm_out8,
            tsuki_warm_out8,
            tsuki_warm_out8,
            0.0625,
            1,
        )
        # Case 4b: FP8 E4M3FN 4D pool (page size 4), one row, two KV heads,
        # group size 4, 2 splits -- exercises the PAGE_SIZE=4 FP8 instantiation
        # and the FP8 multi-split + reduce path.
        tsuki_warm_k8_4d = torch.zeros(
            (1, 4, 2, 256), dtype=torch.float8_e4m3fn, device=device
        )
        tsuki_warm_v8_4d = torch.zeros(
            (1, 4, 2, 256), dtype=torch.float8_e4m3fn, device=device
        )
        tsuki_warm_q8_4d = torch.zeros(
            (1, 8, 256), dtype=torch.float16, device=device
        )
        tsuki_warm_r2t8_4d = torch.zeros((1, 8), dtype=torch.int64, device=device)
        tsuki_warm_req8_4d = torch.tensor([0], dtype=torch.int64, device=device)
        tsuki_warm_idx8_4d = torch.tensor(
            [[0, 1, 2, 3, -1, -1, 1, 2]], dtype=torch.int64, device=device
        )
        tsuki_warm_lens8_4d = torch.tensor([16], dtype=torch.int32, device=device)
        tsuki_warm_out8_4d = torch.empty_like(tsuki_warm_q8_4d)
        tsuki_warm_needed8_4d = 1 * 8 * 2
        tsuki_warm_mid_m8_4d = torch.empty(
            tsuki_warm_needed8_4d, dtype=torch.float32, device=device
        )
        tsuki_warm_mid_l8_4d = torch.empty(
            tsuki_warm_needed8_4d, dtype=torch.float32, device=device
        )
        tsuki_warm_mid_o8_4d = torch.empty(
            (tsuki_warm_needed8_4d, 256), dtype=torch.float32, device=device
        )
        ext.tsuki_luna_qsa_paged_decode_out(
            tsuki_warm_out8_4d,
            tsuki_warm_q8_4d,
            tsuki_warm_k8_4d.view(torch.uint8),
            tsuki_warm_v8_4d.view(torch.uint8),
            tsuki_warm_r2t8_4d,
            tsuki_warm_req8_4d,
            tsuki_warm_idx8_4d,
            tsuki_warm_lens8_4d,
            tsuki_warm_mid_m8_4d,
            tsuki_warm_mid_l8_4d,
            tsuki_warm_mid_o8_4d,
            0.0625,
            2,
        )
        torch.cuda.synchronize()
        return True
    except Exception:
        # A failed launch or check falls back instead of raising, so one bad
        # case can never abort the sibling warmups in cuda_graph_setup.py.
        return False
