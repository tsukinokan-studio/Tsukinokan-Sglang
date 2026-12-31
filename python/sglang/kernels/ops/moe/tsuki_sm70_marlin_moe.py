# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""SM70 (Tesla V100) expert-grouped Tensor Core MoE: W4A16 (uint4 GPTQ/AutoRound)
and NVFP4A16 (float4_e2m1) fused-expert GEMM, JIT-compiled lazily.
The FP16 Qwen4 draft path shares the wide Tensor Core kernel and the
device-side expert pairing. Its weights need neither packing nor scales.

Target repo path: ``python/sglang/kernels/ops/moe/tsuki_sm70_marlin_moe.py``

This module is the large-batch sibling of ``sm70_moe_w4a16_cuda.py``.  That
module launches one CTA per (n tile, pair) and therefore re-reads the whole
expert weight matrix for *every* pair: ``O(pairs)`` weight reads -- 256 pairs at
CONC=8, 512 pairs at CONC=16, and nothing at all for prefill (it caps at 512
pairs and hands everything bigger back to Triton).  This module instead groups
the routed pairs by expert first (a single-CTA counting sort), then tiles the
GEMM so that each CTA processes one *expert block* of up to 32 pairs that all
share the same expert: the B tile for that expert is read (and dequantized)
once per (expert block, n tile) instead of once per pair.  Weight traffic drops
by ~32x versus 1 pair/CTA, and the pair cap moves out of decode-only territory:
prefill batches of M=4096..5000 tokens (top_k up to 8 -> up to 40000 pairs,
``TSUKI_SM70_MOE_MAX_PAIRS``) are served by the same kernel.

Tensor-core path: each CTA is 4 warps / 128 threads computing a 32 x 64 output
tile with ``nvcuda::wmma`` 16x16x16 half fragments (HMMA.884 on Volta).  Per
K-tile of 64, the A tile (32 tokens x 64 k) and the dequantized B tile (64 n x
64 k) are staged in a two-stage shared-memory double buffer and consumed by 4
wmma k-steps per warp: while the CTA runs wmma on one stage, the global loads
for the next K-tile are issued into registers and dequantized into the other
stage after the MMA barrier, so the weight-load latency is hidden behind the
tensor-core work (SM70 has no cp.async, so this is register staging).

Large-batch variant: when ``num_pairs >= wide_threshold * E`` (default
threshold 128, overridable via ``TSUKI_SM70_MOE_WIDE_THRESHOLD``), the launch
selects 64-row expert blocks served by an 8-warp (256-thread) CTA, so the B
tile is read and dequantized once per 64 rows instead of once per 32;
decode-scale batches keep the 32-row / 4-warp CTA.  The selection is
host-side, from tensor shapes only.

Contract (both formats):
  * ``a``            fp16 ``[M, K]``, K % 32 == 0, K % group_size == 0,
                     16-byte-aligned rows (``stride(0) % 8 == 0``).
  * ``b_q_weight``   uint8 ``[E, N, K // 2]``, ``stride(2) == 1``.  Byte
                     ``B[e, n, k // 2]`` keeps even k in bits [0:3] and odd k
                     in bits [4:7] -- the same packing as the Triton
                     ``use_int4_w4a16`` path and as ``sm70_moe_w4a16_cuda.py``.
                     For ``float4_e2m1f`` the two nibbles are FP4 e2m1 values
                     decoded through the e2m1 lookup table below.
  * ``b_scales``     fp16 ``[E, N, K // group_size]``.  (Standalone contract:
                     fp16 scales for both formats.  vLLM's NVFP4 path uses
                     fp8_e4m3 scales; adding an fp8-scale decoder here is a
                     documented follow-up, not part of this contract.)
  * ``b_zeros``      optional packed uint8 ``[E, ceil(N / 2), G]`` (uint4 only,
                     never with NVFP4).  Nibble ``(n % 2) * 4``; when absent the
                     zero point is the constant 8.0, matching the Triton
                     ``b_zp_num = 8`` default.
  * ``global_scale`` optional fp32 ``[E]`` (or 1-element, broadcast) NVFP4-only
                     per-expert scale, multiplied into every dequantized weight.
  * ``topk_ids``     int32/int64 ``[num_pairs]``, token-major flat order:
                     token ``t`` owns pairs ``[t * top_k, (t + 1) * top_k)``.
  * ``topk_weights`` optional fp32/fp16/bf16 ``[num_pairs]``; multiplied into
                     the output row when ``mul_routed_weight`` is set.
  * ``c``            fp16 ``[num_pairs, N]`` output (allocated when None).
                     The kernel writes ``c[p * stride(-2) + n]``, so a
                     caller-provided ``c`` must cover ``num_pairs`` rows with
                     non-overlapping row stride: 2D needs ``shape[0] >=
                     num_pairs`` and ``stride(0) >= N``; 3D needs the first two
                     dims flat-contiguous (``stride(0) == shape[1] *
                     stride(1)``) covering ``num_pairs`` rows.  Anything else
                     falls back to Triton.
                     Pairs whose ``topk_ids`` entry is outside ``[0, E)`` get a
                     zeroed output row, matching the Triton
                     ``write_zeros_to_output`` rule and the SM70 Marlin MoE
                     reference epilogue.

Expert grouping metadata (built on device, no host sync): the sort kernel emits
``sorted_pairs`` (pair indices grouped by expert, each expert's rows padded to a
multiple of the launch-selected block size, 32 or 64), ``block_expert_ids`` /
``block_starts`` (one entry per expert block) and ``num_blocks`` /
``num_invalid`` counters.  The GEMM grid is over-provisioned to the upper bound
implied by the block size and each CTA exits immediately past ``num_blocks`` --
so no host read of the counters is ever needed, which keeps the whole path
CUDA-graph-capture safe.  The counting sort runs per-thread atomics by
default; ``TSUKI_SM70_MOE_WARP_SORT=1`` switches it to a warp-aggregated
(``__match_any_sync``-based) count + scatter for A/B testing on V100.

Nothing is compiled at import time: the extension ``tsukinokan_sm70_marlin_moe_v2``
(whose name carries a short hash of the C++ sources, so the suffix only changes
when the sources really change, plus a ``_pv`` suffix when the ptxas-verbose
switch is on) is built lazily (once) by ``_tsuki_compile_ext``.
Every failure mode returns
``None``/``False`` so callers can fall back (e.g. to the Triton fused-MoE
kernel).  A build is never *started* while a CUDA stream capture is in progress
(``torch.cuda.is_current_stream_capturing()``); once built, the cached
extension is returned even during capture so the kernels are recorded.

Watermark: the Tsukinokan / moon family names the internal symbols -- the
extension is ``tsukinokan_sm70_marlin_moe_v2`` (plus a source-hash suffix),
the kernels are
``tsuki_luna_*``, the namespace is ``tsukinokan::luna``, and local variables
carry ``tsuki_`` / ``luna_`` / ``moon_`` prefixes.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import shutil
from contextlib import nullcontext
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "TSUKI_SM70_MOE_MAX_PAIRS",
    "TSUKI_SM70_MOE_MAX_EXPERTS",
    "TSUKI_SM70_MOE_BLOCK_M",
    "TSUKI_MOE_FORMAT_UINT4",
    "TSUKI_MOE_FORMAT_NVFP4",
    "can_use_tsuki_sm70_marlin_moe",
    "tsuki_sm70_marlin_moe",
    "warmup_tsuki_sm70_marlin_moe",
    "try_launch_sm70_fp16_moe",
    "tsuki_sm70_marlin_moe_ext",
]

# Pair cap: PREFILL_5K range M=4096..5000 x top_k=8 -> up to 40000 pairs; the
# cap 65536 leaves headroom.  The decode range (CONC=8 -> 256 pairs, CONC=16 ->
# 512 pairs) is a strict subset; the expert-grouped tiling is what makes the
# larger range affordable, because the weight matrix is read once per expert
# block (<= 16 pairs) instead of once per pair.  The GEMM grid's y bound stays
# inside the 65535 CTA limit: max_blocks <= 65536/32 + 1024 + 1 = 3073
# (32-row blocks; the 64-row wide variant needs at most half that).
# "tsuki_pair_cap" -- the moon keeps the pair ledger.
TSUKI_SM70_MOE_MAX_PAIRS = 65536
# Shared-memory bound for the single-CTA sort kernel (3 * E + 1 int32 counters).
TSUKI_SM70_MOE_MAX_EXPERTS = 1024
# Default expert-block size == GEMM tile M == two 16-row wmma M-tiles per CTA.
# Kept for backward compatibility only: the actual block size is selected
# host-side per launch from TSUKI_SM70_MOE_WIDE_THRESHOLD (export only).
TSUKI_SM70_MOE_BLOCK_M = 32

TSUKI_MOE_FORMAT_UINT4 = "uint4"
TSUKI_MOE_FORMAT_NVFP4 = "nvfp4"
_FP16_DRAFT_FORMAT = 2  # kTsukiLunaFp16 in the extension

_ENV_DISABLE = "SGLANG_DISABLE_TSUKI_SM70_MOE"
# Wide/narrow selection: the launch uses the 64-row wide variant when
# num_pairs >= wide_threshold * E.  Default 128; TSUKI_SM70_MOE_WIDE_THRESHOLD
# accepts any positive integer (64 / 128 / 192 / 256 ... 999999 forces narrow,
# 1 forces wide for every realistic shape).
_ENV_WIDE_THRESHOLD = "TSUKI_SM70_MOE_WIDE_THRESHOLD"
_DEFAULT_WIDE_THRESHOLD = 128
# Sort-kernel A/B switch: 1 selects the warp-aggregated count + scatter path.
_ENV_WARP_SORT = "TSUKI_SM70_MOE_WARP_SORT"
# Optional ptxas verbose build diagnostics (-Xptxas=-v); off by default.
_ENV_PTXAS_VERBOSE = "TSUKI_SM70_MOE_PTXAS_VERBOSE"
_CUDA_ARCH = "sm_70"

_CUDA_SRC = r'''
// Tsukinokan SM70 (V100) expert-grouped Tensor Core MoE kernel.
//
// Two kernels per launch (plus a tiny invalid-row epilogue):
//   1. tsuki_luna_group_pairs_kernel      single-CTA counting sort that groups
//      pair indices by expert and emits the per-expert-block metadata.
//   2. tsuki_luna_expert_grouped_gemm     wmma-based GEMM, one CTA per
//      (expert block, 64-column n tile).  The expert's B tile is dequantized
//      to fp16 in shared memory once per CTA, so weight traffic is
//      O(pairs / block_m * N * K) instead of the O(pairs * N * K) of 1 pair/CTA.
//      A 64-row / 8-warp variant (tsuki_luna_expert_grouped_gemm_wide_kernel)
//      serves high-load experts, halving B traffic and dequant work per row.
//   3. tsuki_luna_zero_invalid_rows_kernel zeros the C rows of pairs whose
//      expert id is out of range (Triton write_zeros_to_output semantics).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace tsukinokan {
namespace luna {

constexpr int kTileM = 32;     // tokens per expert block (== moe block size)
constexpr int kTileN = 64;     // output columns per CTA
constexpr int kTileK = 64;     // K consumed per pipeline step
constexpr int kSmemK = kTileK + 8;  // pad 8 halfs to eliminate SM70 bank conflicts
constexpr int kThreads = 128;  // 4 warps, one per 16-column output slice
constexpr int kMaxExperts = 1024;
constexpr int64_t kTsukiMaxPairs = 65536;   // keep in sync with TSUKI_SM70_MOE_MAX_PAIRS
constexpr int64_t kTsukiMaxExperts = 1024;  // keep in sync with TSUKI_SM70_MOE_MAX_EXPERTS
constexpr int64_t kTsukiDefaultWideThreshold = 128;  // keep in sync with _DEFAULT_WIDE_THRESHOLD

static_assert(kTileM == 32, "two 16x16 wmma M-tiles per CTA, TILE_M = 32");
static_assert(kTileN == 64, "epilogue/accumulator layout assumes TILE_N = 64");
static_assert(kThreads == 128, "one warp per 16-column slice, 4 slices");
constexpr int kTileMW = 64;        // tokens per expert block, wide variant
constexpr int kThreadsWide = 256;  // 8 warps for the wide variant
static_assert(kTileMW == 64, "wide variant: four 16-row wmma M-tiles per CTA");
static_assert(kThreadsWide == 256, "wide variant: two warps per M-tile pair");

// Branchless bit-exact FP4x2 (E2M1) -> FP16x2 decode for SM70.
// Avoids __constant__ LUT serialization across warp lanes. Scaling by 2^14
// (0x7400h = 16384.0h) lifts normal and subnormal E2M1 nibbles into exact
// IEEE FP16 without -use_fast_math / -ftz=true.
__device__ __forceinline__ __half2 tsuki_luna_fp4x2_to_half2(uint32_t two_nibs) {
  union { uint32_t u; __half2 h2; } conv;
  conv.u = ((two_nibs & 0x08u) << 12) | ((two_nibs & 0x07u) << 9) |
           ((two_nibs & 0x80u) << 24) | ((two_nibs & 0x70u) << 21);
  const __half2 lift =
      __halves2half2(__ushort_as_half(0x7400u), __ushort_as_half(0x7400u));
  return __hmul2(conv.h2, lift);
}

// Weight-vector dtype readers (float / half / bf16-as-ushort bits).
template <typename WeightT>
struct TsukiLunaF32From {
  __device__ __forceinline__ static float get(WeightT v) { return static_cast<float>(v); }
};
template <>
struct TsukiLunaF32From<__half> {
  __device__ __forceinline__ static float get(__half v) { return __half2float(v); }
};
template <>
struct TsukiLunaF32From<unsigned short> {
  // bf16: the low 16 bits of an fp32, so a 16-bit left shift is exact.
  __device__ __forceinline__ static float get(unsigned short v) {
    return __uint_as_float(static_cast<unsigned int>(v) << 16);
  }
};

// ---------------------------------------------------------------------------
// Kernel 1: single-CTA counting sort of pair indices by expert.
//
// Shared memory holds counts[E], offsets[E + 1] and scatter cursors[E].
// Within one expert the placement order follows the shared-memory cursor, so
// the order inside an expert block is scheduling-dependent -- irrelevant for
// the result: every pair writes its own C row, and rows are independent.
//
// warp_aggregate != 0 selects the warp-aggregated count + scatter variant
// (SM70/Volta: __match_any_sync + __popc + __ffs + __shfl_sync).  SM70
// semantics notes for that path:
//   * The loop bound p0 is warp-uniform (every lane of a warp shares warp_base
//     and the blockDim.x stride), so all 32 lanes of every warp reach the
//     warp-collective ops together -- there is no divergent-exit deadlock,
//     including in the tail window (p0 is identical across the warp).
//   * Two-stage ballot: __ballot_sync(full, valid) names the lanes with
//     p < num_pairs, then __ballot_sync(valid_mask, in_range) narrows to the
//     lanes whose RAW expert id (original IdT width, never narrowed first) is
//     in [0, num_experts).  Only the in-range lanes execute
//     __match_any_sync / __shfl_sync, every lane named in a mask participates,
//     and lanes outside it never do -- no divergent-exit deadlock, tail window
//     included.
//   * Out-of-range expert ids are range-checked in their original width and
//     are never atomicAdd'ed or scattered, so they can never mix into a
//     valid-expert group (an int64 id like 2^32 + 5 must not wrap into 5).
//   * Scatter: the leader of each (warp, expert) group claims count consecutive
//     cursor slots with ONE atomicAdd; every member derives its slot as
//     base + popc(peers & lanes_below), i.e. exactly the set of positions a
//     per-thread atomicAdd would have produced (within-expert order was never
//     deterministic anyway).  Requires blockDim.x % 32 == 0 (the launcher uses
//     1024).
// ---------------------------------------------------------------------------
template <typename IdT>
__global__ void tsuki_luna_group_pairs_kernel(
    const IdT* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_pairs,
    int32_t* __restrict__ block_expert_ids,
    int32_t* __restrict__ block_starts,
    int32_t* __restrict__ block_counts,
    int32_t* __restrict__ num_blocks_out,
    int32_t* __restrict__ num_invalid_out,
    int num_pairs,
    int num_experts,
    int block_m,
    int warp_aggregate) {
  extern __shared__ int32_t moon_smem[];
  int32_t* tsuki_counts = moon_smem;
  int32_t* moon_offsets = moon_smem + num_experts;
  int32_t* luna_cursors = moon_offsets + num_experts + 1;

  const int tid = threadIdx.x;
  for (int e = tid; e < num_experts; e += blockDim.x) {
    tsuki_counts[e] = 0;
  }
  __syncthreads();

  const int lane = tid & 31;
  const int warp_base = (tid >> 5) << 5;
  const unsigned int full_mask = 0xFFFFFFFFu;

  if (warp_aggregate) {
    // Warp-aggregated count: one atomicAdd per (warp, distinct expert)
    // instead of one per pair.  The expert id is range-checked in its
    // ORIGINAL IdT width first, so an out-of-range int64 id (e.g. 2^32 + 5)
    // can never wrap into a valid expert when narrowed.
    for (int p0 = warp_base; p0 < num_pairs; p0 += blockDim.x) {
      const int p = p0 + lane;
      const bool valid_lane = (p < num_pairs);
      const unsigned int valid_mask = __ballot_sync(full_mask, valid_lane);
      const IdT raw_e = valid_lane ? topk_ids[p] : IdT(0);
      const bool in_range = valid_lane && raw_e >= 0 &&
                            raw_e < static_cast<IdT>(num_experts);
      const unsigned int in_range_mask = __ballot_sync(valid_mask, in_range);
      if (in_range) {
        const int e = static_cast<int>(raw_e);  // safe: 0 <= raw_e < num_experts
        const unsigned int peers = __match_any_sync(in_range_mask, e);
        const int leader_lane = __ffs(peers) - 1;
        if (lane == leader_lane) {
          atomicAdd(&tsuki_counts[e], __popc(peers));
        }
      }
    }
  } else {
    for (int p = tid; p < num_pairs; p += blockDim.x) {
      const IdT raw_e = topk_ids[p];
      if (raw_e >= 0 && raw_e < static_cast<IdT>(num_experts)) {
        const int e = static_cast<int>(raw_e);  // safe: 0 <= raw_e < num_experts
        atomicAdd(&tsuki_counts[e], 1);
      }
    }
  }
  __syncthreads();

  __shared__ int32_t tsuki_warp_sums[32];
  const int warp = tid >> 5;
  const int e_cnt = (tid < num_experts) ? tsuki_counts[tid] : 0;
  int inc = e_cnt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int n = __shfl_up_sync(full_mask, inc, d);
    if (lane >= d) inc += n;
  }
  if (lane == 31) tsuki_warp_sums[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    int ws = tsuki_warp_sums[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int n = __shfl_up_sync(full_mask, ws, d);
      if (lane >= d) ws += n;
    }
    tsuki_warp_sums[lane] = ws;
  }
  __syncthreads();
  const int warp_prefix = (warp > 0) ? tsuki_warp_sums[warp - 1] : 0;
  const int excl = warp_prefix + inc - e_cnt;
  if (tid < num_experts) {
    moon_offsets[tid] = excl;
    luna_cursors[tid] = excl;
  }
  if (tid == num_experts - 1) {
    moon_offsets[num_experts] = warp_prefix + inc;
  }
  __syncthreads();

  if (warp_aggregate) {
    // Warp-aggregated scatter: leader-only atomicAdd of the whole group count,
    // then base + rank_in_group per member (see header comment).  Same
    // original-width range check as the count pass: out-of-range pairs are
    // never scattered and can never mix into a valid-expert group.
    for (int p0 = warp_base; p0 < num_pairs; p0 += blockDim.x) {
      const int p = p0 + lane;
      const bool valid_lane = (p < num_pairs);
      const unsigned int valid_mask = __ballot_sync(full_mask, valid_lane);
      const IdT raw_e = valid_lane ? topk_ids[p] : IdT(0);
      const bool in_range = valid_lane && raw_e >= 0 &&
                            raw_e < static_cast<IdT>(num_experts);
      const unsigned int in_range_mask = __ballot_sync(valid_mask, in_range);
      if (in_range) {
        const int e = static_cast<int>(raw_e);  // safe: 0 <= raw_e < num_experts
        const unsigned int peers = __match_any_sync(in_range_mask, e);
        const int leader_lane = __ffs(peers) - 1;
        int base = 0;
        if (lane == leader_lane) {
          base = atomicAdd(&luna_cursors[e], __popc(peers));
        }
        base = __shfl_sync(in_range_mask, base, leader_lane);
        const unsigned int lower = peers & ((1u << lane) - 1u);
        sorted_pairs[base + __popc(lower)] = p;
      }
    }
  } else {
    for (int p = tid; p < num_pairs; p += blockDim.x) {
      const IdT raw_e = topk_ids[p];
      if (raw_e >= 0 && raw_e < static_cast<IdT>(num_experts)) {
        const int e = static_cast<int>(raw_e);  // safe: 0 <= raw_e < num_experts
        const int pos = atomicAdd(&luna_cursors[e], 1);
        sorted_pairs[pos] = p;
      }
    }
  }

  __syncthreads();
  const int num_blocks_e = (e_cnt > 0) ? ((e_cnt + block_m - 1) / block_m) : 0;
  int binc = num_blocks_e;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int n = __shfl_up_sync(full_mask, binc, d);
    if (lane >= d) binc += n;
  }
  if (lane == 31) tsuki_warp_sums[warp] = binc;
  __syncthreads();
  if (warp == 0) {
    int ws = tsuki_warp_sums[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int n = __shfl_up_sync(full_mask, ws, d);
      if (lane >= d) ws += n;
    }
    tsuki_warp_sums[lane] = ws;
  }
  __syncthreads();
  const int bwarp_prefix = (warp > 0) ? tsuki_warp_sums[warp - 1] : 0;
  const int bstart = bwarp_prefix + binc - num_blocks_e;
  if (tid < num_experts) {
    const int start = moon_offsets[tid];
    for (int i = 0; i < num_blocks_e; ++i) {
      const int rem = e_cnt - i * block_m;
      block_expert_ids[bstart + i] = tid;
      block_starts[bstart + i] = start + i * block_m;
      block_counts[bstart + i] = (rem < block_m) ? rem : block_m;
    }
  }
  if (tid == num_experts - 1) {
    num_blocks_out[0] = bwarp_prefix + binc;
    num_invalid_out[0] = num_pairs - moon_offsets[num_experts];
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: expert-grouped Tensor Core GEMM.
//
// Grid: (ceil(N / 64), max_blocks) -- over-provisioned; CTAs past
// num_blocks[0] exit immediately.  Block: 128 threads / 4 warps.  Warp w owns
// output columns [n0 + 16w, n0 + 16w + 16) of the 32 x 64 tile (two M-tiles).
//
// Two-stage shared-memory pipeline (double buffer).  Stage s holds K-tile
// s % 2; the CTA runs wmma on one stage while the global loads for the next
// K-tile are issued into registers and, after the MMA barrier, dequantized
// into the other stage.  SM70 (Volta) has no cp.async, so register staging is
// the correct way to overlap the weight loads with the tensor-core work.
// Footprint: 2 * (32 * 64) + 2 * (64 * 64) halfs + 32 * 64 floats = 32 KiB.
//
// Per K-tile (64):
//   * A tile 32 x 64 fp16 staged in moon_smem_a (row-major), two uint4 per
//     thread, one 16-byte smem store each.  The row -> token mapping is
//     resolved once before the pipeline; padding rows (sorted entry < 0)
//     reuse token row 0 and their C row is never written, so the value cannot
//     leak.
//   * B tile 64 x 64 dequantized to fp16 in tsuki_smem_b (n-major:
//     smem_b[n][k], which is exactly the col-major B fragment layout wmma
//     wants).  Each thread loads one uint32 (4 bytes = 8 nibbles = 8 halfs)
//     per step and stores the dequantized result as one 16-byte smem store;
//     K % 32 == 0 and the 16-byte row strides keep every chunk aligned and
//     inside a single quantization group.
//   * 4 wmma k-steps of 16 per warp per M-tile (two M-tiles); the
//     accumulators persist across tiles.
// Epilogue: accumulators stored to luna_smem_c, then 128 threads write C rows
// with the routed-weight multiply; padding rows and out-of-range columns
// skipped.
// ---------------------------------------------------------------------------
enum TsukiLunaFormat : int {
  kTsukiLunaUint4 = 0,
  kTsukiLunaNvfp4 = 1,
  kTsukiLunaFp16 = 2,
};

// Dequantize one packed uint32 (8 nibbles) into 8 fp16 values at tsuki_dst,
// stored as a single 16-byte smem write.  The fp32 math matches the Triton
// use_int4_w4a16 path bit for bit: uint4 is (nibble - zp) * scale (zp read from
// the packed zero points, or the constant 8.0), nvfp4 is e2m1(nibble) * scale *
// global_scale.  Keeping the arithmetic in fp32 preserves the contract's
// rounding behaviour for both formats; the caller resolves zp/sc/gsc so the
// format-specific weight reads stay at the call site.
template <int kFormat, bool kConstZp8 = false>
__device__ __forceinline__ void tsuki_luna_dequant_half8(
    uint32_t tsuki_word,
    int tsuki_zp,
    float tsuki_sc,
    float tsuki_gsc,
    __half* __restrict__ tsuki_dst) {
  union { uint4 u; __half h[8]; } tsuki_pack;
  if constexpr (kFormat == kTsukiLunaUint4) {
    // Pack nibbles (j, j + 4) into one __half2 whose lanes hold (1024 + nibble)
    // by OR-ing the nibbles into the low mantissa bits of half 1024.0 (0x6400).
    // Subtracting (1024 + zp) yields (nibble - zp) exactly in FP16 for all
    // zp in 0..15 (ULP at 1024 in FP16 is 1.0).
    __half2 sc2 = __half2half2(__float2half_rn(tsuki_sc));
    __half2 zp2 = __half2half2(__float2half_rn(
        kConstZp8 ? 1032.0f : (1024.0f + static_cast<float>(tsuki_zp))));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t bits = ((tsuki_word >> (4 * j)) & 0x000f000fu) |
                      0x64006400u;
      __half2_raw r;
      std::memcpy(&r, &bits, 4);
      __half2 q = __hmul2(__hsub2(__half2(r), zp2), sc2);
      tsuki_pack.h[j] = __low2half(q);
      tsuki_pack.h[j + 4] = __high2half(q);
    }
  } else {
    __half2 sc2 = __half2half2(__float2half_rn(tsuki_sc * tsuki_gsc));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __half2 q = __hmul2(tsuki_luna_fp4x2_to_half2(tsuki_word >> (8 * j)), sc2);
      tsuki_pack.h[2 * j] = __low2half(q);
      tsuki_pack.h[2 * j + 1] = __high2half(q);
    }
  }
  *reinterpret_cast<uint4*>(tsuki_dst) = tsuki_pack.u;
}

template <int kFormat, bool kHasZp, bool kHasGScale, typename WeightT, typename IdT>
__global__ void __launch_bounds__(kThreads)
tsuki_luna_expert_grouped_gemm_kernel(
    const __half* __restrict__ a,
    const unsigned char* __restrict__ b_q,
    __half* __restrict__ c,
    const __half* __restrict__ b_scale,
    const unsigned char* __restrict__ b_zp,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ block_expert_ids,
    const int32_t* __restrict__ block_starts,
    const int32_t* __restrict__ block_counts,
    const int32_t* __restrict__ num_blocks,
    const WeightT* __restrict__ topk_weights,
    const void* __restrict__ bias,
    int bias_dtype,
    int64_t stride_bias_e,
    int n_out,
    int k_in,
    int num_experts,
    int64_t stride_am,
    int64_t stride_be,
    int64_t stride_bn,
    int64_t stride_cm,
    int64_t stride_bse,
    int64_t stride_bsn,
    int64_t stride_bsk,
    int64_t stride_bze,
    int64_t stride_bzk,
    int64_t stride_bzn,
    int64_t gscale_stride,  // 0 == broadcast (numel == 1), 1 == per-expert
    int group_size,
    int top_k,
    int mul_routed_weight) {
  using namespace nvcuda::wmma;

  const int block_idx = static_cast<int>(blockIdx.y);
  if (block_idx >= num_blocks[0]) return;  // over-provisioned grid guard
  const int n0 = static_cast<int>(blockIdx.x) * kTileN;
  const int expert = block_expert_ids[block_idx];
  const int start = block_starts[block_idx];
  const int blk_cnt = block_counts[block_idx];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;

  // Two-stage shared-memory double buffer.  Stage s holds K-tile s % 2: the
  // CTA runs wmma on one stage while the global loads for the next K-tile are
  // already in flight in registers.  SM70 (Volta) has no cp.async, so register
  // staging is the correct way to overlap the weight loads with the tensor-core
  // work.  Footprint: 2 * (32 * 64) + 2 * (64 * 64) halfs + 32 * 64 floats of
  // accumulator staging = 8 + 16 + 8 = 32 KiB <= 48 KiB (the SM70 static-smem
  // limit), so no opt-in dynamic shared memory is required.
  __shared__ __align__(16) union {
    struct {
      __half a[2][kTileM * kSmemK];
      __half b[2][kTileN * kSmemK];
    } ab;
    float c[kTileM * kTileN];
  } tsuki_smem;
  __half (*moon_smem_a)[kTileM * kSmemK] = tsuki_smem.ab.a;
  __half (*tsuki_smem_b)[kTileN * kSmemK] = tsuki_smem.ab.b;
  float* luna_smem_c = tsuki_smem.c;

  // Accumulators persist across K tiles; fragments are reused each step.
  // kTileM = 32 runs two 16-row M-tiles per CTA sharing one B fragment.
  fragment<matrix_a, 16, 16, 16, __half, row_major> tsuki_a_frag0;
  fragment<matrix_a, 16, 16, 16, __half, row_major> tsuki_a_frag1;
  fragment<matrix_b, 16, 16, 16, __half, col_major> luna_b_frag;
  fragment<accumulator, 16, 16, 16, float> moon_acc0;
  fragment<accumulator, 16, 16, 16, float> moon_acc1;
  fill_fragment(moon_acc0, 0.0f);
  fill_fragment(moon_acc1, 0.0f);

  // The block's row -> token mapping is fixed for the whole CTA lifetime, so
  // resolve it once before the K pipeline.  Each thread owns two A chunks (rows
  // tid / 8 and tid / 8 + 16, column chunk tid % 8); prefetching a tile is then
  // a single independent global load per chunk instead of a dependent
  // sorted_pairs read every K-tile.  Invalid rows reuse token 0 (their C row is
  // never written), matching the previous single-stage behaviour.
  const int tsuki_row0 = tid >> 3;                    // first chunk row  (0..15)
  const int tsuki_row1 = tsuki_row0 + (kTileM / 2);   // second chunk row (16..31)
  int tsuki_token0 = 0;
  int tsuki_token1 = 0;
  {
    const int tsuki_p0 = (tsuki_row0 < blk_cnt) ? sorted_pairs[start + tsuki_row0] : -1;
    const int tsuki_p1 = (tsuki_row1 < blk_cnt) ? sorted_pairs[start + tsuki_row1] : -1;
    tsuki_token0 = (tsuki_p0 >= 0) ? (tsuki_p0 / top_k) : 0;
    tsuki_token1 = (tsuki_p1 >= 0) ? (tsuki_p1 / top_k) : 0;
  }

  const int tsuki_num_k_tiles = (k_in + kTileK - 1) / kTileK;

  // ---- Prologue: stage K-tile 0 into stage 0 (A direct copy, B dequantized).
  {
    // A tile: two uint4 (8 halfs) per thread, one 16-byte smem store each.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = (i == 0) ? tsuki_row0 : tsuki_row1;
      const int token = (i == 0) ? tsuki_token0 : tsuki_token1;
      const int k = (tid & 7) * 8;
      __half* tsuki_dst = moon_smem_a[0] + row * kSmemK + (tid & 7) * 8;
      if (k < k_in) {
        *reinterpret_cast<uint4*>(tsuki_dst) = *reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(token) * stride_am + k);
      } else {
        // K % 32 == 0: a chunk start outside K means the whole 8-half chunk is.
        *reinterpret_cast<uint4*>(tsuki_dst) = make_uint4(0, 0, 0, 0);
      }
    }
    // B tile: load, dequantize to fp16, one 16-byte smem store per word.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int word_idx = tid + i * kThreads;
      const int n = n0 + (word_idx >> 3);
      const int k = (word_idx & 7) * 8;
      const int smem_off = (n - n0) * kSmemK + k;
      __half* tsuki_dst = tsuki_smem_b[0] + smem_off;
      if (n >= n_out || k >= k_in) {
        *reinterpret_cast<uint4*>(tsuki_dst) = make_uint4(0, 0, 0, 0);
        continue;
      }
      if constexpr (kFormat == kTsukiLunaFp16) {
        const __half* src = reinterpret_cast<const __half*>(b_q) +
            static_cast<int64_t>(expert) * stride_be +
            static_cast<int64_t>(n) * stride_bn + k;
        *reinterpret_cast<uint4*>(tsuki_dst) = *reinterpret_cast<const uint4*>(src);
        continue;
      }
      const uint32_t tsuki_word = *reinterpret_cast<const uint32_t*>(
          b_q + static_cast<int64_t>(expert) * stride_be +
              static_cast<int64_t>(n) * stride_bn + (k >> 1));
      const int g = k / group_size;
      const float tsuki_sc = __half2float(
          b_scale[static_cast<int64_t>(expert) * stride_bse +
                  static_cast<int64_t>(n) * stride_bsn +
                  static_cast<int64_t>(g) * stride_bsk]);
      int tsuki_zp = 8;
      float tsuki_gsc = 1.0f;
      if constexpr (kFormat == kTsukiLunaUint4) {
        if constexpr (kHasZp) {
          tsuki_zp = static_cast<int>(
              (b_zp[static_cast<int64_t>(expert) * stride_bze +
                   static_cast<int64_t>(n >> 1) * stride_bzn +
                   static_cast<int64_t>(g) * stride_bzk] >> ((n & 1) * 4)) & 0xF);
        }
      } else {
        if constexpr (kHasGScale) {
          tsuki_gsc = global_scale[static_cast<int64_t>(expert) * gscale_stride];
        }
      }
      tsuki_luna_dequant_half8<kFormat, !kHasZp>(
          tsuki_word, tsuki_zp, tsuki_sc, tsuki_gsc, tsuki_dst);
    }
  }
  __syncthreads();

  // ---- Main pipeline: compute K-tile t from stage t % 2 while the global
  // loads for K-tile t + 1 are issued into registers and, after the MMA
  // barrier, dequantized into the other stage.
  for (int t = 0; t < tsuki_num_k_tiles; ++t) {
    const int tsuki_cur = t & 1;
    const int tsuki_nxt = 1 - tsuki_cur;
    const int tsuki_k_next = (t + 1) * kTileK;

    // Issue the global loads for K-tile t + 1 into registers (in flight during
    // the current tile's MMA work).
    uint4 luna_a_prefetch[2];
    uint32_t tsuki_b_prefetch[4];
    uint4 fp16_b_prefetch[4];
    if (t + 1 < tsuki_num_k_tiles) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int token = (i == 0) ? tsuki_token0 : tsuki_token1;
        const int k = tsuki_k_next + (tid & 7) * 8;
        if (k < k_in) {
          luna_a_prefetch[i] = *reinterpret_cast<const uint4*>(
              a + static_cast<int64_t>(token) * stride_am + k);
        } else {
          luna_a_prefetch[i] = make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int word_idx = tid + i * kThreads;
        const int n = n0 + (word_idx >> 3);
        const int k = tsuki_k_next + (word_idx & 7) * 8;
        if constexpr (kFormat == kTsukiLunaFp16) {
          if (n < n_out && k < k_in) {
            const __half* src = reinterpret_cast<const __half*>(b_q) +
                static_cast<int64_t>(expert) * stride_be +
                static_cast<int64_t>(n) * stride_bn + k;
            fp16_b_prefetch[i] = *reinterpret_cast<const uint4*>(src);
          } else {
            fp16_b_prefetch[i] = make_uint4(0, 0, 0, 0);
          }
        } else if (n < n_out && k < k_in) {
          tsuki_b_prefetch[i] = *reinterpret_cast<const uint32_t*>(
              b_q + static_cast<int64_t>(expert) * stride_be +
                  static_cast<int64_t>(n) * stride_bn + (k >> 1));
        } else {
          tsuki_b_prefetch[i] = 0u;
        }
      }
    }

    // ---- wmma k-steps: 4 x 16 within the 64-wide K tile, two M-tiles.
    for (int kk = 0; kk < kTileK; kk += 16) {
      load_matrix_sync(tsuki_a_frag0, moon_smem_a[tsuki_cur] + kk, kSmemK);
      load_matrix_sync(tsuki_a_frag1,
                       moon_smem_a[tsuki_cur] + (kTileM / 2) * kSmemK + kk, kSmemK);
      load_matrix_sync(luna_b_frag,
                       tsuki_smem_b[tsuki_cur] + (warp * 16) * kSmemK + kk, kSmemK);
      mma_sync(moon_acc0, tsuki_a_frag0, luna_b_frag, moon_acc0);
      mma_sync(moon_acc1, tsuki_a_frag1, luna_b_frag, moon_acc1);
    }
    __syncthreads();

    // ---- Store K-tile t + 1 into stage tsuki_nxt (B dequantized here, after the
    // MMA, so the global-load latency is hidden behind the tensor-core work).
    if (t + 1 < tsuki_num_k_tiles) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = (i == 0) ? tsuki_row0 : tsuki_row1;
        __half* tsuki_dst = moon_smem_a[tsuki_nxt] + row * kSmemK + (tid & 7) * 8;
        *reinterpret_cast<uint4*>(tsuki_dst) = luna_a_prefetch[i];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int word_idx = tid + i * kThreads;
        const int n = n0 + (word_idx >> 3);
        const int k = tsuki_k_next + (word_idx & 7) * 8;
        const int smem_off = (n - n0) * kSmemK + (k - tsuki_k_next);
        __half* tsuki_dst = tsuki_smem_b[tsuki_nxt] + smem_off;
        if (n >= n_out || k >= k_in) {
          *reinterpret_cast<uint4*>(tsuki_dst) = make_uint4(0, 0, 0, 0);
          continue;
        }
        if constexpr (kFormat == kTsukiLunaFp16) {
          *reinterpret_cast<uint4*>(tsuki_dst) = fp16_b_prefetch[i];
          continue;
        }
        const int g = k / group_size;
        const float tsuki_sc = __half2float(
            b_scale[static_cast<int64_t>(expert) * stride_bse +
                    static_cast<int64_t>(n) * stride_bsn +
                    static_cast<int64_t>(g) * stride_bsk]);
        int tsuki_zp = 8;
        float tsuki_gsc = 1.0f;
        if constexpr (kFormat == kTsukiLunaUint4) {
          if constexpr (kHasZp) {
            tsuki_zp = static_cast<int>(
                (b_zp[static_cast<int64_t>(expert) * stride_bze +
                     static_cast<int64_t>(n >> 1) * stride_bzn +
                     static_cast<int64_t>(g) * stride_bzk] >> ((n & 1) * 4)) & 0xF);
          }
        } else {
          if constexpr (kHasGScale) {
            tsuki_gsc = global_scale[static_cast<int64_t>(expert) * gscale_stride];
          }
        }
        tsuki_luna_dequant_half8<kFormat, !kHasZp>(
            tsuki_b_prefetch[i], tsuki_zp, tsuki_sc, tsuki_gsc, tsuki_dst);
      }
    }
    __syncthreads();
  }
  store_matrix_sync(luna_smem_c + warp * 16, moon_acc0, kTileN, mem_row_major);
  store_matrix_sync(luna_smem_c + (kTileM / 2) * kTileN + warp * 16, moon_acc1,
                    kTileN, mem_row_major);
  __syncthreads();

  // ---- Epilogue: C[p, n] = acc * topk_weights[p] for valid rows/cols.
  for (int idx = tid; idx < kTileM * kTileN; idx += kThreads) {
    const int r = idx / kTileN;
    if (r >= blk_cnt) continue;
    const int col = idx % kTileN;
    const int n = n0 + col;
    if (n >= n_out) continue;
    const int p = sorted_pairs[start + r];
    if (p < 0) continue;
    float v = luna_smem_c[r * kTileN + col];
    if (bias_dtype == 1) {
      v += __half2float(static_cast<const __half*>(bias)[
          static_cast<int64_t>(expert) * stride_bias_e + n]);
    } else if (bias_dtype == 2) {
      v += static_cast<const float*>(bias)[
          static_cast<int64_t>(expert) * stride_bias_e + n];
    }
    if (mul_routed_weight) {
      v *= TsukiLunaF32From<WeightT>::get(topk_weights[p]);
    }
    c[static_cast<int64_t>(p) * stride_cm + n] = __float2half_rn(v);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2b: wide expert-grouped Tensor Core GEMM, 64-row expert blocks.
//
// Same double-buffered pipeline as the 32-row kernel, but one CTA is 8 warps /
// 256 threads and serves 64 rows of one expert: warp w owns M-half w / 4
// (rows [32 * (w / 4), +32)) and column slice w % 4 (columns [16 * (w % 4),
// +16)), two 16-row M-tiles.  The B tile is dequantized once per 64 rows, so
// high-load experts, halving B traffic and dequant work per row.  The
// launcher picks this variant when num_pairs >= wide_threshold * E
// (default threshold 128, TSUKI_SM70_MOE_WIDE_THRESHOLD).  Footprint:
// 2 * (64 * 64) + 2 * (64 * 64) halfs = 32 KiB; after the last MMA the A
// staging buffer is reinterpreted as the 64 x 64 float accumulator store, so
// no separate accumulator smem is needed.
// ---------------------------------------------------------------------------
template <int kFormat, bool kHasZp, bool kHasGScale, typename WeightT, typename IdT, bool kFull128, bool kDownInterleave = false>
__global__ void __launch_bounds__(kThreadsWide)
tsuki_luna_expert_grouped_gemm_wide_kernel(
    const __half* __restrict__ a,
    const unsigned char* __restrict__ b_q,
    __half* __restrict__ c,
    const __half* __restrict__ b_scale,
    const unsigned char* __restrict__ b_zp,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ block_expert_ids,
    const int32_t* __restrict__ block_starts,
    const int32_t* __restrict__ block_counts,
    const int32_t* __restrict__ num_blocks,
    const WeightT* __restrict__ topk_weights,
    const void* __restrict__ bias,
    int bias_dtype,
    int64_t stride_bias_e,
    int n_out,
    int k_in,
    int num_experts,
    int64_t stride_am,
    int64_t stride_be,
    int64_t stride_bn,
    int64_t stride_cm,
    int64_t stride_bse,
    int64_t stride_bsn,
    int64_t stride_bsk,
    int64_t stride_bze,
    int64_t stride_bzk,
    int64_t stride_bzn,
    int64_t gscale_stride,  // 0 == broadcast (numel == 1), 1 == per-expert
    int group_size,
    int top_k,
    int mul_routed_weight) {
  using namespace nvcuda::wmma;

  const int block_idx = static_cast<int>(blockIdx.y);
  if (block_idx >= num_blocks[0]) return;  // over-provisioned grid guard
  const int n0 = static_cast<int>(blockIdx.x) * kTileN;
  const int expert = block_expert_ids[block_idx];
  const int start = block_starts[block_idx];
  const int blk_cnt = block_counts[block_idx];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;

  __shared__ __align__(16) __half moon_smem_a[2 * kTileMW * kSmemK];
  __shared__ __align__(16) __half tsuki_smem_b[2][kTileN * kSmemK];
  // Accumulator staging reuses the A buffer once the last MMA is done.
  float* luna_smem_c = reinterpret_cast<float*>(moon_smem_a);

  // Warp w owns M-half w / 4 (rows [32 * (w / 4), +32)) and column slice
  // w % 4 (columns [16 * (w % 4), +16)).
  const int tsuki_mgrp = warp >> 2;
  const int tsuki_ncol = warp & 3;

  fragment<matrix_a, 16, 16, 16, __half, row_major> tsuki_a_frag0;
  fragment<matrix_a, 16, 16, 16, __half, row_major> tsuki_a_frag1;
  fragment<matrix_b, 16, 16, 16, __half, col_major> luna_b_frag;
  fragment<accumulator, 16, 16, 16, float> moon_acc0;
  fragment<accumulator, 16, 16, 16, float> moon_acc1;
  fill_fragment(moon_acc0, 0.0f);
  fill_fragment(moon_acc1, 0.0f);

  // Row -> token mapping: each thread owns two A chunks (rows tid / 8 and
  // tid / 8 + 32, column chunk tid % 8); invalid rows reuse token 0 and their
  // C row is never written.
  const int tsuki_row0 = tid >> 3;
  const int tsuki_row1 = tsuki_row0 + (kTileMW / 2);
  int tsuki_token0 = 0;
  int tsuki_token1 = 0;
  {
    const int tsuki_p0 = (tsuki_row0 < blk_cnt) ? sorted_pairs[start + tsuki_row0] : -1;
    const int tsuki_p1 = (tsuki_row1 < blk_cnt) ? sorted_pairs[start + tsuki_row1] : -1;
    tsuki_token0 = (tsuki_p0 >= 0) ? (tsuki_p0 / top_k) : 0;
    tsuki_token1 = (tsuki_p1 >= 0) ? (tsuki_p1 / top_k) : 0;
  }

  const int tsuki_num_k_tiles = (k_in + kTileK - 1) / kTileK;
  // Gate the two 16-row M-tiles of this warp on blk_cnt.
  // Dead tiles keep zero accumulators and are never stored, so a tail block
  // no longer pays A global loads, A fragment loads or HMMA for padding rows.
  // B dequantization stays unconditional because every n-tile needs it for the
  // live M-tiles.  Warp-uniform predicates only; __syncthreads() untouched.
  const bool tsuki_frag0_active = (tsuki_mgrp * (kTileMW / 2) < blk_cnt);
  const bool tsuki_frag1_active =
      (tsuki_mgrp * (kTileMW / 2) + (kTileMW / 4) < blk_cnt);

  // ---- Prologue: stage K-tile 0 into stage 0 (A direct copy, B dequantized).
  {
    // A tile: two uint4 (8 halfs) per thread, one 16-byte smem store each.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = (i == 0) ? tsuki_row0 : tsuki_row1;
      const int token = (i == 0) ? tsuki_token0 : tsuki_token1;
      const int k = (tid & 7) * 8;
      __half* tsuki_dst = moon_smem_a + row * kSmemK + (tid & 7) * 8;
      if (row >= blk_cnt || (!kFull128 && k >= k_in)) {
        *reinterpret_cast<uint4*>(tsuki_dst) = make_uint4(0, 0, 0, 0);
      } else {
        *reinterpret_cast<uint4*>(tsuki_dst) = *reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(token) * stride_am + k);
      }
    }
    // B tile: two uint32 (8 nibbles) per thread, one 16-byte smem store each.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int word_idx = tid + i * kThreadsWide;
      const int n = n0 + (word_idx >> 3);
      const int k = (word_idx & 7) * 8;
      const int smem_off = (n - n0) * kSmemK + k;
      __half* tsuki_dst = tsuki_smem_b[0] + smem_off;
      if (!kFull128 && (n >= n_out || k >= k_in)) {
        *reinterpret_cast<uint4*>(tsuki_dst) = make_uint4(0, 0, 0, 0);
        continue;
      }
      if constexpr (kFormat == kTsukiLunaFp16) {
        const __half* src = reinterpret_cast<const __half*>(b_q) +
            static_cast<int64_t>(expert) * stride_be + static_cast<int64_t>(n) * stride_bn + k;
        *reinterpret_cast<uint4*>(tsuki_dst) = *reinterpret_cast<const uint4*>(src);
        continue;
      }
      const uint32_t tsuki_word = *reinterpret_cast<const uint32_t*>(
          b_q + static_cast<int64_t>(expert) * stride_be +
              static_cast<int64_t>(n) * stride_bn + (k >> 1));
      const int g = kFull128 ? (k >> 7) : k / group_size;
      const float tsuki_sc = __half2float(
          b_scale[static_cast<int64_t>(expert) * stride_bse +
                  static_cast<int64_t>(n) * stride_bsn +
                  static_cast<int64_t>(g) * stride_bsk]);
      int tsuki_zp = 8;
      float tsuki_gsc = 1.0f;
      if constexpr (kFormat == kTsukiLunaUint4) {
        if constexpr (kHasZp) {
          tsuki_zp = static_cast<int>(
              (b_zp[static_cast<int64_t>(expert) * stride_bze +
                   static_cast<int64_t>(n >> 1) * stride_bzn +
                   static_cast<int64_t>(g) * stride_bzk] >> ((n & 1) * 4)) & 0xF);
        }
      } else {
        if constexpr (kHasGScale) {
          tsuki_gsc = global_scale[static_cast<int64_t>(expert) * gscale_stride];
        }
      }
      tsuki_luna_dequant_half8<kFormat, !kHasZp>(
          tsuki_word, tsuki_zp, tsuki_sc, tsuki_gsc, tsuki_dst);
    }
  }
  __syncthreads();

  // ---- Main pipeline: compute K-tile t from stage t % 2 while the global
  // loads for K-tile t + 1 are issued into registers and, after the MMA
  // barrier, dequantized into the other stage.
  for (int t = 0; t < tsuki_num_k_tiles; ++t) {
    const int tsuki_cur = t & 1;
    const int tsuki_nxt = 1 - tsuki_cur;
    const int tsuki_k_next = (t + 1) * kTileK;

    // Issue the global loads for K-tile t + 1 into registers (in flight during
    // the current tile's MMA work).
    uint4 luna_a_prefetch[2];
    uint32_t tsuki_b_prefetch[2];
    uint4 fp16_b_prefetch[2];
    if (t + 1 < tsuki_num_k_tiles) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = (i == 0) ? tsuki_row0 : tsuki_row1;
        const int token = (i == 0) ? tsuki_token0 : tsuki_token1;
        const int k = tsuki_k_next + (tid & 7) * 8;
        if (row < blk_cnt && (kFull128 || k < k_in)) {
          luna_a_prefetch[i] = *reinterpret_cast<const uint4*>(
              a + static_cast<int64_t>(token) * stride_am + k);
        } else {
          luna_a_prefetch[i] = make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int word_idx = tid + i * kThreadsWide;
        const int n = n0 + (word_idx >> 3);
        const int k = tsuki_k_next + (word_idx & 7) * 8;
        if constexpr (kFormat == kTsukiLunaFp16) {
          if (kFull128 || (n < n_out && k < k_in)) {
            const __half* src = reinterpret_cast<const __half*>(b_q) +
                static_cast<int64_t>(expert) * stride_be + static_cast<int64_t>(n) * stride_bn + k;
            fp16_b_prefetch[i] = *reinterpret_cast<const uint4*>(src);
          } else {
            fp16_b_prefetch[i] = make_uint4(0, 0, 0, 0);
          }
        } else if (kFull128 || (n < n_out && k < k_in)) {
          tsuki_b_prefetch[i] = *reinterpret_cast<const uint32_t*>(
              b_q + static_cast<int64_t>(expert) * stride_be +
                  static_cast<int64_t>(n) * stride_bn + (k >> 1));
        } else {
          tsuki_b_prefetch[i] = 0u;
        }
      }
    }

    // ---- wmma k-steps: 4 x 16 within the 64-wide K tile, two M-tiles per warp.
    const int tsuki_a_off = tsuki_cur * (kTileMW * kSmemK);
    const int tsuki_base_a = tsuki_mgrp * (kTileMW / 2) * kSmemK;
    for (int kk = 0; kk < kTileK; kk += 16) {
      if (tsuki_frag0_active) {
        load_matrix_sync(tsuki_a_frag0,
                         moon_smem_a + tsuki_a_off + tsuki_base_a + kk, kSmemK);
      }
      if (!kDownInterleave && tsuki_frag1_active) {
        load_matrix_sync(tsuki_a_frag1,
                         moon_smem_a + tsuki_a_off + tsuki_base_a +
                             (kTileMW / 4) * kSmemK + kk,
                         kSmemK);
      }
      load_matrix_sync(luna_b_frag,
                       tsuki_smem_b[tsuki_cur] + (tsuki_ncol * 16) * kSmemK + kk,
                       kSmemK);
      if (tsuki_frag0_active) {
        mma_sync(moon_acc0, tsuki_a_frag0, luna_b_frag, moon_acc0);
      }
      if (tsuki_frag1_active) {
        // For the short down projection, shorten A1's live range by
        // loading it after the first MMA. Each accumulator keeps its K order.
        if constexpr (kDownInterleave) {
          load_matrix_sync(tsuki_a_frag1,
                           moon_smem_a + tsuki_a_off + tsuki_base_a +
                               (kTileMW / 4) * kSmemK + kk,
                           kSmemK);
        }
        mma_sync(moon_acc1, tsuki_a_frag1, luna_b_frag, moon_acc1);
      }
    }
    // Reads use cur and stores use nxt. The previous iteration's trailing
    // barrier retired all readers of nxt. Keep the trailing barrier even
    // on the last tile before the epilogue aliases the A buffer.
    // ---- Store K-tile t + 1 into stage tsuki_nxt (B dequantized here, after
    // the MMA, so the global-load latency is hidden behind the tensor-core
    // work).
    if (t + 1 < tsuki_num_k_tiles) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = (i == 0) ? tsuki_row0 : tsuki_row1;
        __half* tsuki_dst = moon_smem_a + tsuki_nxt * (kTileMW * kSmemK) +
                             row * kSmemK + (tid & 7) * 8;
        *reinterpret_cast<uint4*>(tsuki_dst) = luna_a_prefetch[i];
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int word_idx = tid + i * kThreadsWide;
        const int n = n0 + (word_idx >> 3);
        const int k = tsuki_k_next + (word_idx & 7) * 8;
        const int smem_off = (n - n0) * kSmemK + (k - tsuki_k_next);
        __half* tsuki_dst = tsuki_smem_b[tsuki_nxt] + smem_off;
        if (!kFull128 && (n >= n_out || k >= k_in)) {
          *reinterpret_cast<uint4*>(tsuki_dst) = make_uint4(0, 0, 0, 0);
          continue;
        }
        if constexpr (kFormat == kTsukiLunaFp16) {
          *reinterpret_cast<uint4*>(tsuki_dst) = fp16_b_prefetch[i];
          continue;
        }
        const int g = kFull128 ? (k >> 7) : k / group_size;
        const float tsuki_sc = __half2float(
            b_scale[static_cast<int64_t>(expert) * stride_bse +
                    static_cast<int64_t>(n) * stride_bsn +
                    static_cast<int64_t>(g) * stride_bsk]);
        int tsuki_zp = 8;
        float tsuki_gsc = 1.0f;
        if constexpr (kFormat == kTsukiLunaUint4) {
          if constexpr (kHasZp) {
            tsuki_zp = static_cast<int>(
                (b_zp[static_cast<int64_t>(expert) * stride_bze +
                     static_cast<int64_t>(n >> 1) * stride_bzn +
                     static_cast<int64_t>(g) * stride_bzk] >> ((n & 1) * 4)) & 0xF);
          }
        } else {
          if constexpr (kHasGScale) {
            tsuki_gsc = global_scale[static_cast<int64_t>(expert) * gscale_stride];
          }
        }
        tsuki_luna_dequant_half8<kFormat, !kHasZp>(
            tsuki_b_prefetch[i], tsuki_zp, tsuki_sc, tsuki_gsc, tsuki_dst);
      }
    }
    __syncthreads();
  }

  const int tsuki_row_base = tsuki_mgrp * (kTileMW / 2);
  const int tsuki_col_base = tsuki_ncol * 16;
  if (tsuki_frag0_active) {
    store_matrix_sync(luna_smem_c + tsuki_row_base * kTileN + tsuki_col_base,
                      moon_acc0, kTileN, mem_row_major);
  }
  if (tsuki_frag1_active) {
    store_matrix_sync(luna_smem_c + (tsuki_row_base + (kTileMW / 4)) * kTileN +
                          tsuki_col_base,
                      moon_acc1, kTileN, mem_row_major);
  }
  __syncthreads();

  // ---- Epilogue: C[p, n] = acc * topk_weights[p] for valid rows/cols.
  for (int idx = tid; idx < kTileMW * kTileN; idx += kThreadsWide) {
    const int r = idx / kTileN;
    if (r >= blk_cnt) continue;
    const int col = idx % kTileN;
    const int n = n0 + col;
    if (!kFull128 && n >= n_out) continue;
    const int p = sorted_pairs[start + r];
    if (p < 0) continue;
    float v = luna_smem_c[r * kTileN + col];
    if (bias_dtype == 1) {
      v += __half2float(static_cast<const __half*>(bias)[
          static_cast<int64_t>(expert) * stride_bias_e + n]);
    } else if (bias_dtype == 2) {
      v += static_cast<const float*>(bias)[
          static_cast<int64_t>(expert) * stride_bias_e + n];
    }
    if (mul_routed_weight) {
      v *= TsukiLunaF32From<WeightT>::get(topk_weights[p]);
    }
    c[static_cast<int64_t>(p) * stride_cm + n] = __float2half_rn(v);
  }
}

// Branchless exact half8 dequant from uint32 (8 nibbles) with __half scale
// (no float round-trip).  zp in [0..15] is exact around 1024.0h in FP16.
__device__ __forceinline__ uint4 tsuki_luna_dequant_u4_h8_fast(
    uint32_t tsuki_word,
    __half2 tsuki_zp2,
    __half2 tsuki_sc2) {
  union { uint4 u; __half h[8]; } tsuki_pack;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t bits = ((tsuki_word >> (4 * j)) & 0x000f000fu) | 0x64006400u;
    __half2_raw r;
    std::memcpy(&r, &bits, 4);
    __half2 q = __hmul2(__hsub2(__half2(r), tsuki_zp2), tsuki_sc2);
    tsuki_pack.h[j] = __low2half(q);
    tsuki_pack.h[j + 4] = __high2half(q);
  }
  return tsuki_pack.u;
}

__device__ __forceinline__ __half2 tsuki_luna_make_zp2(int tsuki_zp) {
  const __half zh = __float2half_rn(1024.0f + static_cast<float>(tsuki_zp));
  return __halves2half2(zh, zh);
}

// ---------------------------------------------------------------------------
// Kernel 2c: single-buffered BM x 128 x 64 W4A16 (uint4) Tensor Core GEMM.
//
// Designed for V100 (SM70) occupancy: double-buffering 64 x 128 x 64 consumes
// 55.3 KiB SMEM (1 CTA/SM), whereas single-buffering with register prefetch
// uses 27.6 KiB (BM=64, 256 threads, MIN_BLK=2) or 23.0 KiB (BM=32, 128
// threads, MIN_BLK=3).  Combined with uint4 B loads (16 B = 32 nibbles),
// __half scale/zp hoisted per group_size=128 boundary, SK=72 bank-conflict
// padding, and uint4 epilogue stores, this reaches ~40-44 TF on Qwen4 shapes
// (~1.9-2.2x faster than the double-buffered 64-col scalar-load kernel).
//
// Caller guarantees: kFormat == uint4, k_in % 64 == 0, n_out % 128 == 0,
// group_size == 128, stride_cm % 8 == 0, aligned(c, 16), b_q/a 16B aligned.
// ---------------------------------------------------------------------------
template <bool kHasZp, typename WeightT, int kBm, int kWarpM, int kMinBlk>
__global__ __launch_bounds__(kWarpM * 4 * 32, kMinBlk)
void tsuki_luna_expert_grouped_gemm_sb128_kernel(
    const __half* __restrict__ a,
    const unsigned char* __restrict__ b_q,
    __half* __restrict__ c,
    const __half* __restrict__ b_scale,
    const unsigned char* __restrict__ b_zp,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ block_expert_ids,
    const int32_t* __restrict__ block_starts,
    const int32_t* __restrict__ block_counts,
    const int32_t* __restrict__ num_blocks,
    const WeightT* __restrict__ topk_weights,
    int k_in,
    int64_t stride_am,
    int64_t stride_be,
    int64_t stride_bn,
    int64_t stride_cm,
    int64_t stride_bse,
    int64_t stride_bsn,
    int64_t stride_bsk,
    int64_t stride_bze,
    int64_t stride_bzk,
    int64_t stride_bzn,
    int top_k,
    int mul_routed_weight) {
  using namespace nvcuda::wmma;
  static_assert((kBm == 64 && kWarpM == 2) || (kBm == 32 && kWarpM == 1),
                "sb128 kernel supports BM=64/2x4 warps or BM=32/1x4 warps");

  constexpr int kBn = 128;
  constexpr int kBk = 64;
  constexpr int kSk = 72;  // 8-half pad eliminates SM70 bank conflicts
  constexpr int kThr = kWarpM * 4 * 32;
  constexpr int kBPerThr = (kBn * 2) / kThr;  // 1 for BM=64 (256t), 2 for BM=32 (128t)
  constexpr int kARows = kThr / 8;            // 32 for 256t, 16 for 128t

  __shared__ struct {
    __align__(16) __half a[kBm * kSk];
    __align__(16) __half b[kBn * kSk];
  } tsuki_smem;
  __half* moon_smem_a = tsuki_smem.a;
  __half* tsuki_smem_b = tsuki_smem.b;

  const int block_idx = static_cast<int>(blockIdx.y);
  if (block_idx >= num_blocks[0]) return;
  const int n0 = static_cast<int>(blockIdx.x) * kBn;
  const int expert = block_expert_ids[block_idx];
  const int start = block_starts[block_idx];
  const int blk_cnt = block_counts[block_idx];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int mgrp = (kWarpM > 1) ? (warp >> 2) : 0;
  const int ncol = warp & 3;

  fragment<accumulator, 16, 16, 16, float> moon_acc[2][2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      fill_fragment(moon_acc[mi][ni], 0.0f);
    }
  }

  const int r0 = tid >> 3;
  const int r1 = r0 + kARows;
  const int ka = (tid & 7) * 8;
  const int p0 = (r0 < blk_cnt) ? sorted_pairs[start + r0] : -1;
  const int p1 = (r1 < blk_cnt) ? sorted_pairs[start + r1] : -1;
  const int tok0 = (p0 >= 0) ? (p0 / top_k) : 0;
  const int tok1 = (p1 >= 0) ? (p1 / top_k) : 0;

  const int bk_loc = (tid & 1) * 32;
  const int64_t b_exp_off = static_cast<int64_t>(expert) * stride_be + (bk_loc >> 1);
  const int64_t bs_exp_off = static_cast<int64_t>(expert) * stride_bse;
  const int64_t bz_exp_off = static_cast<int64_t>(expert) * stride_bze;

  const bool f0_on = (mgrp * 32 < blk_cnt);
  const bool f1_on = (mgrp * 32 + 16 < blk_cnt);
  const int num_kt = k_in / kBk;
  const __half2 const_zp2 = tsuki_luna_make_zp2(8);

  uint4 pq[kBPerThr];
  __half2 psc2[kBPerThr];
  __half2 pzp2[kBPerThr];

  auto load_b = [&](int k0, bool reload_gs, __half2 (&nsc)[kBPerThr],
                    __half2 (&nzp)[kBPerThr]) {
    const int g = k0 >> 7;
#pragma unroll
    for (int i = 0; i < kBPerThr; ++i) {
      const int bn_loc = (tid >> 1) + i * (kThr >> 1);
      const int ng = n0 + bn_loc;
      pq[i] = __ldcs(reinterpret_cast<const uint4*>(
          b_q + b_exp_off + static_cast<int64_t>(ng) * stride_bn + (k0 >> 1)));
      if (reload_gs) {
        const __half sc = __ldg(
            b_scale + bs_exp_off + static_cast<int64_t>(ng) * stride_bsn +
            static_cast<int64_t>(g) * stride_bsk);
        nsc[i] = __halves2half2(sc, sc);
        if constexpr (kHasZp) {
          const unsigned char zb = __ldg(
              b_zp + bz_exp_off + static_cast<int64_t>(ng >> 1) * stride_bzn +
              static_cast<int64_t>(g) * stride_bzk);
          nzp[i] = tsuki_luna_make_zp2((zb >> ((ng & 1) * 4)) & 0xF);
        } else {
          nzp[i] = const_zp2;
        }
      } else {
        nsc[i] = psc2[i];
        nzp[i] = pzp2[i];
      }
    }
  };
  auto store_b = [&]() {
#pragma unroll
    for (int i = 0; i < kBPerThr; ++i) {
      const int bn_loc = (tid >> 1) + i * (kThr >> 1);
      uint4* dst =
          reinterpret_cast<uint4*>(tsuki_smem_b + bn_loc * kSk + bk_loc);
      dst[0] = tsuki_luna_dequant_u4_h8_fast(pq[i].x, pzp2[i], psc2[i]);
      dst[1] = tsuki_luna_dequant_u4_h8_fast(pq[i].y, pzp2[i], psc2[i]);
      dst[2] = tsuki_luna_dequant_u4_h8_fast(pq[i].z, pzp2[i], psc2[i]);
      dst[3] = tsuki_luna_dequant_u4_h8_fast(pq[i].w, pzp2[i], psc2[i]);
    }
  };

  if (r0 < blk_cnt) {
    *reinterpret_cast<uint4*>(moon_smem_a + r0 * kSk + ka) =
        __ldg(reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(tok0) * stride_am + ka));
  }
  if (r1 < blk_cnt) {
    *reinterpret_cast<uint4*>(moon_smem_a + r1 * kSk + ka) =
        __ldg(reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(tok1) * stride_am + ka));
  }
  load_b(0, true, psc2, pzp2);
  store_b();
  __syncthreads();

  for (int t = 0; t < num_kt; ++t) {
    const int kn = (t + 1) * kBk;
    uint4 pa0, pa1;
    __half2 nsc2[kBPerThr], nzp2[kBPerThr];
    if (t + 1 < num_kt) {
      if (r0 < blk_cnt) {
        pa0 = __ldg(reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(tok0) * stride_am + kn + ka));
      }
      if (r1 < blk_cnt) {
        pa1 = __ldg(reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(tok1) * stride_am + kn + ka));
      }
      load_b(kn, (kn & 127) == 0, nsc2, nzp2);
    }
#pragma unroll
    for (int kk = 0; kk < kBk; kk += 16) {
      fragment<matrix_a, 16, 16, 16, __half, row_major> af[2];
      fragment<matrix_b, 16, 16, 16, __half, col_major> bf[2];
      load_matrix_sync(bf[0], tsuki_smem_b + (ncol * 32 + 0) * kSk + kk, kSk);
      load_matrix_sync(bf[1], tsuki_smem_b + (ncol * 32 + 16) * kSk + kk, kSk);
      if (f0_on) {
        load_matrix_sync(af[0], moon_smem_a + (mgrp * 32 + 0) * kSk + kk, kSk);
        mma_sync(moon_acc[0][0], af[0], bf[0], moon_acc[0][0]);
        mma_sync(moon_acc[0][1], af[0], bf[1], moon_acc[0][1]);
      }
      if (f1_on) {
        load_matrix_sync(af[1], moon_smem_a + (mgrp * 32 + 16) * kSk + kk, kSk);
        mma_sync(moon_acc[1][0], af[1], bf[0], moon_acc[1][0]);
        mma_sync(moon_acc[1][1], af[1], bf[1], moon_acc[1][1]);
      }
    }
    __syncthreads();
    if (t + 1 < num_kt) {
#pragma unroll
      for (int i = 0; i < kBPerThr; ++i) {
        psc2[i] = nsc2[i];
        pzp2[i] = nzp2[i];
      }
      if (r0 < blk_cnt) {
        *reinterpret_cast<uint4*>(moon_smem_a + r0 * kSk + ka) = pa0;
      }
      if (r1 < blk_cnt) {
        *reinterpret_cast<uint4*>(moon_smem_a + r1 * kSk + ka) = pa1;
      }
      store_b();
      __syncthreads();
    }
  }

  // Epilogue: reuse (moon_smem_a + tsuki_smem_b) >= 23 KiB as a 32x128 float
  // buffer (16 KiB) per M-group pass (1 pass for BM=32, 2 passes for BM=64).
  static_assert((kBm + kBn) * kSk * static_cast<int>(sizeof(__half)) >=
                    32 * kBn * static_cast<int>(sizeof(float)),
                "shared memory must fit one 32x128 float epilogue slice");
  float* luna_smem_c = reinterpret_cast<float*>(moon_smem_a);
#pragma unroll
  for (int mg = 0; mg < kWarpM; ++mg) {
    if (mgrp == mg) {
      if (f0_on) {
        store_matrix_sync(luna_smem_c + 0 * kBn + ncol * 32 + 0,
                          moon_acc[0][0], kBn, mem_row_major);
        store_matrix_sync(luna_smem_c + 0 * kBn + ncol * 32 + 16,
                          moon_acc[0][1], kBn, mem_row_major);
      }
      if (f1_on) {
        store_matrix_sync(luna_smem_c + 16 * kBn + ncol * 32 + 0,
                          moon_acc[1][0], kBn, mem_row_major);
        store_matrix_sync(luna_smem_c + 16 * kBn + ncol * 32 + 16,
                          moon_acc[1][1], kBn, mem_row_major);
      }
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * (kBn / 8); idx += kThr) {
      const int lr = idx >> 4;
      const int r = mg * 32 + lr;
      if (r >= blk_cnt) continue;
      const int col = (idx & 15) << 3;
      const int p = sorted_pairs[start + r];
      if (p < 0) continue;
      const float w =
          mul_routed_weight ? TsukiLunaF32From<WeightT>::get(topk_weights[p])
                            : 1.0f;
      union { uint4 u; __half h[8]; } outv;
      const float* sp = luna_smem_c + lr * kBn + col;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        outv.h[j] = __float2half_rn(sp[j] * w);
      }
      *reinterpret_cast<uint4*>(c + static_cast<int64_t>(p) * stride_cm + n0 + col) =
          outv.u;
    }
    if constexpr (kWarpM > 1) {
      __syncthreads();
    }
  }
}

__device__ __forceinline__ __half tsuki_luna_e4m3fn_to_half(uint8_t x) {
  const unsigned short sign = static_cast<unsigned short>(x & 0x80u) << 8;
  const unsigned short mag = static_cast<unsigned short>(x & 0x7Fu);
  if (mag == 0x7Fu) {
    return __ushort_as_half(static_cast<unsigned short>(0x7E00u | sign));
  }
  const __half raw =
      __ushort_as_half(static_cast<unsigned short>(sign | (mag << 7)));
  return __hmul(raw, __ushort_as_half(0x5C00u));
}

__device__ __forceinline__ uint4 tsuki_luna_dequant_fp4_h8(
    uint32_t tsuki_word, __half2 sc2) {
  union { uint4 u; __half2 h2[4]; } pack;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    pack.h2[j] = __hmul2(tsuki_luna_fp4x2_to_half2(tsuki_word >> (8 * j)), sc2);
  }
  return pack.u;
}

// ---------------------------------------------------------------------------
// Kernel 2d: warp-per-row uint4 NVFP4 MoE GEMV for decode / low-pair steps.
//
// Reads each expert weight row once via 128-bit uint4 loads (32 FP4 nibbles
// = 2 group_size=16 groups) and dots against up to 4 active token rows per
// pass in registers. Supports raw float8_e4m3fn (1B) or fp16 (2B) group scales,
// hoisted FP32 global_scale, and optional fp16/fp32 bias.
// ---------------------------------------------------------------------------
template <bool kScaleFp8, bool kHasGScale, typename WeightT>
__global__ void __launch_bounds__(128)
tsuki_luna_nvfp4_moe_gemv_kernel(
    const __half* __restrict__ a,
    const unsigned char* __restrict__ b_q,
    __half* __restrict__ c,
    const void* __restrict__ b_scale,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ block_expert_ids,
    const int32_t* __restrict__ block_starts,
    const int32_t* __restrict__ block_counts,
    const int32_t* __restrict__ num_blocks,
    const WeightT* __restrict__ topk_weights,
    const void* __restrict__ bias,
    int bias_dtype,
    int64_t stride_bias_e,
    int n_out,
    int k_in,
    int64_t stride_am,
    int64_t stride_be,
    int64_t stride_bn,
    int64_t stride_cm,
    int64_t stride_bse,
    int64_t stride_bsn,
    int64_t stride_bsk,
    int64_t gscale_stride,
    int top_k,
    int mul_routed_weight) {
  const int block_idx = static_cast<int>(blockIdx.y);
  if (block_idx >= num_blocks[0]) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = static_cast<int>(blockIdx.x) * 4 + warp;
  if (n >= n_out) return;

  const int expert = block_expert_ids[block_idx];
  const int start = block_starts[block_idx];
  const int blk_cnt = block_counts[block_idx];
  if (blk_cnt <= 0) return;

  const int64_t b_row_off =
      static_cast<int64_t>(expert) * stride_be + static_cast<int64_t>(n) * stride_bn;
  const int64_t bs_row_off =
      static_cast<int64_t>(expert) * stride_bse + static_cast<int64_t>(n) * stride_bsn;
  const int k_u4 = k_in >> 5;  // 32 FP4 nibbles per uint4
  const float gsc = kHasGScale
                        ? __ldg(global_scale + static_cast<int64_t>(expert) * gscale_stride)
                        : 1.0f;
  float b_val = 0.0f;
  if (bias_dtype == 1) {
    b_val = __half2float(static_cast<const __half*>(bias)[
        static_cast<int64_t>(expert) * stride_bias_e + n]);
  } else if (bias_dtype == 2) {
    b_val = static_cast<const float*>(bias)[
        static_cast<int64_t>(expert) * stride_bias_e + n];
  }
  const bool fast_scale = (stride_bsk == 1);

  for (int r0 = 0; r0 < blk_cnt; r0 += 4) {
    int p[4];
    int tok[4];
    bool vld[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = r0 + j;
      if (r < blk_cnt) {
        const int pp = sorted_pairs[start + r];
        p[j] = pp;
        vld[j] = (pp >= 0);
        tok[j] = (pp >= 0) ? (pp / top_k) : 0;
      } else {
        p[j] = -1;
        vld[j] = false;
        tok[j] = 0;
      }
    }
    if (!(vld[0] || vld[1] || vld[2] || vld[3])) continue;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c_idx = lane; c_idx < k_u4; c_idx += 32) {
      const int k0 = c_idx << 5;
      const int g0 = c_idx << 1;
      const uint4 wq = __ldcs(reinterpret_cast<const uint4*>(
          b_q + b_row_off + (c_idx << 4)));
      __half s0, s1;
      if constexpr (kScaleFp8) {
        const uint8_t* sp = static_cast<const uint8_t*>(b_scale) + bs_row_off;
        if (fast_scale && ((reinterpret_cast<uintptr_t>(sp + g0) & 1u) == 0)) {
          const uint16_t sp2 = __ldg(reinterpret_cast<const uint16_t*>(sp + g0));
          s0 = tsuki_luna_e4m3fn_to_half(static_cast<uint8_t>(sp2 & 0xFFu));
          s1 = tsuki_luna_e4m3fn_to_half(static_cast<uint8_t>(sp2 >> 8));
        } else {
          s0 = tsuki_luna_e4m3fn_to_half(__ldg(sp + static_cast<int64_t>(g0) * stride_bsk));
          s1 = tsuki_luna_e4m3fn_to_half(__ldg(sp + static_cast<int64_t>(g0 + 1) * stride_bsk));
        }
      } else {
        const __half* sp = static_cast<const __half*>(b_scale) + bs_row_off;
        if (fast_scale && ((reinterpret_cast<uintptr_t>(sp + g0) & 3u) == 0)) {
          const __half2 sh2 = __ldg(reinterpret_cast<const __half2*>(sp + g0));
          s0 = __low2half(sh2);
          s1 = __high2half(sh2);
        } else {
          s0 = __ldg(sp + static_cast<int64_t>(g0) * stride_bsk);
          s1 = __ldg(sp + static_cast<int64_t>(g0 + 1) * stride_bsk);
        }
      }
      const __half2 s0_2 = __halves2half2(s0, s0);
      const __half2 s1_2 = __halves2half2(s1, s1);
      const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        const __half2 sc2 = (part < 2) ? s0_2 : s1_2;
        float wf[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const __half2 h2 =
              __hmul2(tsuki_luna_fp4x2_to_half2(words[part] >> (8 * q)), sc2);
          const float2 f2 = __half22float2(h2);
          wf[2 * q] = f2.x;
          wf[2 * q + 1] = f2.y;
        }
        const int kp = k0 + (part << 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (vld[j]) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(
                a + static_cast<int64_t>(tok[j]) * stride_am + kp));
            const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
            float dot = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float2 af = __half22float2(ah2[q]);
              dot = fmaf(af.x, wf[2 * q], dot);
              dot = fmaf(af.y, wf[2 * q + 1], dot);
            }
            acc[j] += dot;
          }
        }
      }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        acc[j] += __shfl_down_sync(0xffffffffu, acc[j], d);
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (vld[j]) {
          const float rw =
              mul_routed_weight ? TsukiLunaF32From<WeightT>::get(topk_weights[p[j]])
                                : 1.0f;
          c[static_cast<int64_t>(p[j]) * stride_cm + n] =
              __float2half_rn(acc[j] * (gsc * rw) + b_val);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2e: single-buffered BM x 128 x 64 NVFP4 Tensor Core GEMM (sb128).
//
// Same 23-27.6 KiB SMEM / 2-3 CTAs-per-SM layout as uint4 sb128, reading 16B
// uint4 packed weights (32 FP4 = 2 group_size=16 scales), native float8_e4m3fn
// (1B) or fp16 (2B) scales, hoisted FP32 global_scale applied once in the
// epilogue, and optional fp16/fp32 bias.
// ---------------------------------------------------------------------------
template <bool kScaleFp8, bool kHasGScale, typename WeightT,
          int kBm, int kWarpM, int kMinBlk>
__global__ __launch_bounds__(kWarpM * 4 * 32, kMinBlk)
void tsuki_luna_expert_grouped_gemm_sb128_nvfp4_kernel(
    const __half* __restrict__ a,
    const unsigned char* __restrict__ b_q,
    __half* __restrict__ c,
    const void* __restrict__ b_scale,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ block_expert_ids,
    const int32_t* __restrict__ block_starts,
    const int32_t* __restrict__ block_counts,
    const int32_t* __restrict__ num_blocks,
    const WeightT* __restrict__ topk_weights,
    const void* __restrict__ bias,
    int bias_dtype,
    int64_t stride_bias_e,
    int k_in,
    int64_t stride_am,
    int64_t stride_be,
    int64_t stride_bn,
    int64_t stride_cm,
    int64_t stride_bse,
    int64_t stride_bsn,
    int64_t stride_bsk,
    int64_t gscale_stride,
    int top_k,
    int mul_routed_weight) {
  using namespace nvcuda::wmma;
  constexpr int kBn = 128;
  constexpr int kBk = 64;
  constexpr int kSk = 72;
  constexpr int kThr = kWarpM * 4 * 32;
  constexpr int kBPerThr = (kBn * 2) / kThr;
  constexpr int kARows = kThr / 8;

  __shared__ struct {
    __align__(16) __half a[kBm * kSk];
    __align__(16) __half b[kBn * kSk];
  } tsuki_smem;
  __half* moon_smem_a = tsuki_smem.a;
  __half* tsuki_smem_b = tsuki_smem.b;

  const int block_idx = static_cast<int>(blockIdx.y);
  if (block_idx >= num_blocks[0]) return;
  const int n0 = static_cast<int>(blockIdx.x) * kBn;
  const int expert = block_expert_ids[block_idx];
  const int start = block_starts[block_idx];
  const int blk_cnt = block_counts[block_idx];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int mgrp = (kWarpM > 1) ? (warp >> 2) : 0;
  const int ncol = warp & 3;

  fragment<accumulator, 16, 16, 16, float> moon_acc[2][2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) fill_fragment(moon_acc[mi][ni], 0.0f);

  const int r0 = tid >> 3;
  const int r1 = r0 + kARows;
  const int ka = (tid & 7) * 8;
  const int p0 = (r0 < blk_cnt) ? sorted_pairs[start + r0] : -1;
  const int p1 = (r1 < blk_cnt) ? sorted_pairs[start + r1] : -1;
  const int tok0 = (p0 >= 0) ? (p0 / top_k) : 0;
  const int tok1 = (p1 >= 0) ? (p1 / top_k) : 0;

  const int bk_loc = (tid & 1) * 32;
  const int64_t b_exp_off = static_cast<int64_t>(expert) * stride_be + (bk_loc >> 1);
  const int64_t bs_exp_off = static_cast<int64_t>(expert) * stride_bse;
  const bool fast_scale = (stride_bsk == 1);

  const bool f0_on = (mgrp * 32 < blk_cnt);
  const bool f1_on = (mgrp * 32 + 16 < blk_cnt);
  const int num_kt = k_in / kBk;

  uint4 pq[kBPerThr];
  __half2 psc0[kBPerThr];
  __half2 psc1[kBPerThr];

  auto load_b = [&](int k0, __half2 (&ns0)[kBPerThr], __half2 (&ns1)[kBPerThr]) {
    const int g0 = (k0 + bk_loc) >> 4;
#pragma unroll
    for (int i = 0; i < kBPerThr; ++i) {
      const int bn_loc = (tid >> 1) + i * (kThr >> 1);
      const int ng = n0 + bn_loc;
      pq[i] = __ldcs(reinterpret_cast<const uint4*>(
          b_q + b_exp_off + static_cast<int64_t>(ng) * stride_bn + (k0 >> 1)));
      __half s0, s1;
      if constexpr (kScaleFp8) {
        const uint8_t* sp = static_cast<const uint8_t*>(b_scale) +
                            bs_exp_off + static_cast<int64_t>(ng) * stride_bsn;
        if (fast_scale && ((reinterpret_cast<uintptr_t>(sp + g0) & 1u) == 0)) {
          const uint16_t sp2 = __ldg(reinterpret_cast<const uint16_t*>(sp + g0));
          s0 = tsuki_luna_e4m3fn_to_half(static_cast<uint8_t>(sp2 & 0xFFu));
          s1 = tsuki_luna_e4m3fn_to_half(static_cast<uint8_t>(sp2 >> 8));
        } else {
          s0 = tsuki_luna_e4m3fn_to_half(__ldg(sp + static_cast<int64_t>(g0) * stride_bsk));
          s1 = tsuki_luna_e4m3fn_to_half(__ldg(sp + static_cast<int64_t>(g0 + 1) * stride_bsk));
        }
      } else {
        const __half* sp = static_cast<const __half*>(b_scale) +
                           bs_exp_off + static_cast<int64_t>(ng) * stride_bsn;
        if (fast_scale && ((reinterpret_cast<uintptr_t>(sp + g0) & 3u) == 0)) {
          const __half2 sh2 = __ldg(reinterpret_cast<const __half2*>(sp + g0));
          s0 = __low2half(sh2);
          s1 = __high2half(sh2);
        } else {
          s0 = __ldg(sp + static_cast<int64_t>(g0) * stride_bsk);
          s1 = __ldg(sp + static_cast<int64_t>(g0 + 1) * stride_bsk);
        }
      }
      ns0[i] = __halves2half2(s0, s0);
      ns1[i] = __halves2half2(s1, s1);
    }
  };
  auto store_b = [&]() {
#pragma unroll
    for (int i = 0; i < kBPerThr; ++i) {
      const int bn_loc = (tid >> 1) + i * (kThr >> 1);
      uint4* dst =
          reinterpret_cast<uint4*>(tsuki_smem_b + bn_loc * kSk + bk_loc);
      dst[0] = tsuki_luna_dequant_fp4_h8(pq[i].x, psc0[i]);
      dst[1] = tsuki_luna_dequant_fp4_h8(pq[i].y, psc0[i]);
      dst[2] = tsuki_luna_dequant_fp4_h8(pq[i].z, psc1[i]);
      dst[3] = tsuki_luna_dequant_fp4_h8(pq[i].w, psc1[i]);
    }
  };

  if (r0 < blk_cnt) {
    *reinterpret_cast<uint4*>(moon_smem_a + r0 * kSk + ka) =
        __ldg(reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(tok0) * stride_am + ka));
  }
  if (r1 < blk_cnt) {
    *reinterpret_cast<uint4*>(moon_smem_a + r1 * kSk + ka) =
        __ldg(reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(tok1) * stride_am + ka));
  }
  load_b(0, psc0, psc1);
  store_b();
  __syncthreads();

  for (int t = 0; t < num_kt; ++t) {
    const int kn = (t + 1) * kBk;
    uint4 pa0, pa1;
    __half2 ns0[kBPerThr], ns1[kBPerThr];
    if (t + 1 < num_kt) {
      if (r0 < blk_cnt) {
        pa0 = __ldg(reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(tok0) * stride_am + kn + ka));
      }
      if (r1 < blk_cnt) {
        pa1 = __ldg(reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(tok1) * stride_am + kn + ka));
      }
      load_b(kn, ns0, ns1);
    }
#pragma unroll
    for (int kk = 0; kk < kBk; kk += 16) {
      fragment<matrix_a, 16, 16, 16, __half, row_major> af[2];
      fragment<matrix_b, 16, 16, 16, __half, col_major> bf[2];
      load_matrix_sync(bf[0], tsuki_smem_b + (ncol * 32 + 0) * kSk + kk, kSk);
      load_matrix_sync(bf[1], tsuki_smem_b + (ncol * 32 + 16) * kSk + kk, kSk);
      if (f0_on) {
        load_matrix_sync(af[0], moon_smem_a + (mgrp * 32 + 0) * kSk + kk, kSk);
        mma_sync(moon_acc[0][0], af[0], bf[0], moon_acc[0][0]);
        mma_sync(moon_acc[0][1], af[0], bf[1], moon_acc[0][1]);
      }
      if (f1_on) {
        load_matrix_sync(af[1], moon_smem_a + (mgrp * 32 + 16) * kSk + kk, kSk);
        mma_sync(moon_acc[1][0], af[1], bf[0], moon_acc[1][0]);
        mma_sync(moon_acc[1][1], af[1], bf[1], moon_acc[1][1]);
      }
    }
    __syncthreads();
    if (t + 1 < num_kt) {
#pragma unroll
      for (int i = 0; i < kBPerThr; ++i) {
        psc0[i] = ns0[i];
        psc1[i] = ns1[i];
      }
      if (r0 < blk_cnt) {
        *reinterpret_cast<uint4*>(moon_smem_a + r0 * kSk + ka) = pa0;
      }
      if (r1 < blk_cnt) {
        *reinterpret_cast<uint4*>(moon_smem_a + r1 * kSk + ka) = pa1;
      }
      store_b();
      __syncthreads();
    }
  }

  float* luna_smem_c = reinterpret_cast<float*>(moon_smem_a);
  const float gsc = kHasGScale
                        ? __ldg(global_scale + static_cast<int64_t>(expert) * gscale_stride)
                        : 1.0f;
#pragma unroll
  for (int mg = 0; mg < kWarpM; ++mg) {
    if (mgrp == mg) {
      if (f0_on) {
        store_matrix_sync(luna_smem_c + 0 * kBn + ncol * 32 + 0,
                          moon_acc[0][0], kBn, mem_row_major);
        store_matrix_sync(luna_smem_c + 0 * kBn + ncol * 32 + 16,
                          moon_acc[0][1], kBn, mem_row_major);
      }
      if (f1_on) {
        store_matrix_sync(luna_smem_c + 16 * kBn + ncol * 32 + 0,
                          moon_acc[1][0], kBn, mem_row_major);
        store_matrix_sync(luna_smem_c + 16 * kBn + ncol * 32 + 16,
                          moon_acc[1][1], kBn, mem_row_major);
      }
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * (kBn / 8); idx += kThr) {
      const int lr = idx >> 4;
      const int r = mg * 32 + lr;
      if (r >= blk_cnt) continue;
      const int col = (idx & 15) << 3;
      const int p = sorted_pairs[start + r];
      if (p < 0) continue;
      const float rw =
          mul_routed_weight ? TsukiLunaF32From<WeightT>::get(topk_weights[p])
                            : 1.0f;
      const float scale = gsc * rw;
      union { uint4 u; __half h[8]; } outv;
      const float* sp = luna_smem_c + lr * kBn + col;
      if (bias_dtype == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          outv.h[j] = __float2half_rn(sp[j] * scale);
        }
      } else if (bias_dtype == 1) {
        const __half* bp = static_cast<const __half*>(bias) +
                           static_cast<int64_t>(expert) * stride_bias_e + n0 + col;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          outv.h[j] = __float2half_rn(sp[j] * scale + __half2float(bp[j]));
        }
      } else {
        const float* bp = static_cast<const float*>(bias) +
                          static_cast<int64_t>(expert) * stride_bias_e + n0 + col;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          outv.h[j] = __float2half_rn(sp[j] * scale + bp[j]);
        }
      }
      *reinterpret_cast<uint4*>(c + static_cast<int64_t>(p) * stride_cm + n0 + col) =
          outv.u;
    }
    if constexpr (kWarpM > 1) {
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: zero the C rows of pairs routed to an out-of-range expert.
// ---------------------------------------------------------------------------
template <typename IdT>
__global__ void tsuki_luna_zero_invalid_rows_kernel(
    __half* __restrict__ c,
    const IdT* __restrict__ topk_ids,
    const int32_t* __restrict__ num_invalid,
    int n_out,
    int num_experts,
    int num_pairs,
    int64_t stride_cm) {
  if (num_invalid[0] == 0) return;
  for (int p = static_cast<int>(blockIdx.x); p < num_pairs;
       p += static_cast<int>(gridDim.x)) {
    const IdT raw_e = topk_ids[p];
    if (raw_e >= 0 && raw_e < static_cast<IdT>(num_experts)) continue;
    __half* row = c + static_cast<int64_t>(p) * stride_cm;
    if ((n_out & 7) == 0 && (stride_cm & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(c) & 15u) == 0) {
      uint4* row_v = reinterpret_cast<uint4*>(row);
      const int n8 = n_out >> 3;
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (int col = threadIdx.x; col < n8; col += blockDim.x) {
        row_v[col] = z;
      }
    } else {
      for (int col = threadIdx.x; col < n_out; col += blockDim.x) {
        row[col] = __float2half_rn(0.0f);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Host launcher: re-validates every tensor (the Python gate and this check
// must stay in sync; anything untrusted falls back, never guesses).
// ---------------------------------------------------------------------------
struct TsukiLunaLaunchArgs {
  const void* a;
  const void* b_q;
  void* c;
  const void* b_scale;
  const void* b_zp;
  const void* global_scale;
  const void* topk_weights;
  const void* bias;
  int bias_dtype;
  int64_t stride_bias_e;
  int32_t* sorted_pairs;
  int32_t* block_expert_ids;
  int32_t* block_starts;
  int32_t* block_counts;
  int32_t* num_blocks;
  int32_t* num_invalid;
  int n_out;
  int k_in;
  int num_experts;
  int64_t stride_am;
  int64_t stride_be;
  int64_t stride_bn;
  int64_t stride_cm;
  int64_t stride_bse;
  int64_t stride_bsn;
  int64_t stride_bsk;
  int64_t stride_bze;
  int64_t stride_bzk;
  int64_t stride_bzn;
  int group_size;
  int top_k;
  int mul_routed_weight;
  int64_t gscale_stride;  // 0 == broadcast (numel == 1), 1 == per-expert
  int block_m;
  int max_blocks;
  int num_pairs;
  bool scale_is_fp8;
};

template <int kFormat, bool kHasZp, bool kHasGScale, typename WeightT, typename IdT>
void tsuki_luna_launch_gemm(const TsukiLunaLaunchArgs& q, cudaStream_t stream) {
  dim3 grid(static_cast<unsigned>((q.n_out + kTileN - 1) / kTileN),
            static_cast<unsigned>(q.max_blocks), 1);
  tsuki_luna_expert_grouped_gemm_kernel<kFormat, kHasZp, kHasGScale, WeightT, IdT>
      <<<grid, kThreads, 0, stream>>>(
          static_cast<const __half*>(q.a),
          static_cast<const unsigned char*>(q.b_q),
          static_cast<__half*>(q.c),
          static_cast<const __half*>(q.b_scale),
          static_cast<const unsigned char*>(q.b_zp),
          static_cast<const float*>(q.global_scale),
          q.sorted_pairs,
          q.block_expert_ids,
          q.block_starts,
          q.block_counts,
          q.num_blocks,
          static_cast<const WeightT*>(q.topk_weights),
          q.bias,
          q.bias_dtype,
          q.stride_bias_e,
          q.n_out,
          q.k_in,
          q.num_experts,
          q.stride_am,
          q.stride_be,
          q.stride_bn,
          q.stride_cm,
          q.stride_bse,
          q.stride_bsn,
          q.stride_bsk,
          q.stride_bze,
          q.stride_bzk,
          q.stride_bzn,
          q.gscale_stride,
          q.group_size,
          q.top_k,
          q.mul_routed_weight);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int kFormat, bool kHasZp, bool kHasGScale, typename WeightT, typename IdT, bool kFull128, bool kDownInterleave = false>
void tsuki_luna_launch_gemm_wide(const TsukiLunaLaunchArgs& q, cudaStream_t stream) {
  dim3 grid(static_cast<unsigned>((q.n_out + kTileN - 1) / kTileN),
            static_cast<unsigned>(q.max_blocks), 1);
  tsuki_luna_expert_grouped_gemm_wide_kernel<kFormat, kHasZp, kHasGScale, WeightT, IdT, kFull128, kDownInterleave>
      <<<grid, kThreadsWide, 0, stream>>>(
          static_cast<const __half*>(q.a),
          static_cast<const unsigned char*>(q.b_q),
          static_cast<__half*>(q.c),
          static_cast<const __half*>(q.b_scale),
          static_cast<const unsigned char*>(q.b_zp),
          static_cast<const float*>(q.global_scale),
          q.sorted_pairs,
          q.block_expert_ids,
          q.block_starts,
          q.block_counts,
          q.num_blocks,
          static_cast<const WeightT*>(q.topk_weights),
          q.bias,
          q.bias_dtype,
          q.stride_bias_e,
          q.n_out,
          q.k_in,
          q.num_experts,
          q.stride_am,
          q.stride_be,
          q.stride_bn,
          q.stride_cm,
          q.stride_bse,
          q.stride_bsn,
          q.stride_bsk,
          q.stride_bze,
          q.stride_bzk,
          q.stride_bzn,
          q.gscale_stride,
          q.group_size,
          q.top_k,
          q.mul_routed_weight);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool kHasZp, typename WeightT>
void tsuki_luna_launch_gemm_sb128(const TsukiLunaLaunchArgs& q,
                                  bool wide,
                                  cudaStream_t stream) {
  dim3 grid(static_cast<unsigned>(q.n_out / 128),
            static_cast<unsigned>(q.max_blocks), 1);
  if (wide) {
    tsuki_luna_expert_grouped_gemm_sb128_kernel<kHasZp, WeightT, 64, 2, 2>
        <<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(q.a),
            static_cast<const unsigned char*>(q.b_q),
            static_cast<__half*>(q.c),
            static_cast<const __half*>(q.b_scale),
            static_cast<const unsigned char*>(q.b_zp),
            q.sorted_pairs,
            q.block_expert_ids,
            q.block_starts,
            q.block_counts,
            q.num_blocks,
            static_cast<const WeightT*>(q.topk_weights),
            q.k_in,
            q.stride_am,
            q.stride_be,
            q.stride_bn,
            q.stride_cm,
            q.stride_bse,
            q.stride_bsn,
            q.stride_bsk,
            q.stride_bze,
            q.stride_bzk,
            q.stride_bzn,
            q.top_k,
            q.mul_routed_weight);
  } else {
    tsuki_luna_expert_grouped_gemm_sb128_kernel<kHasZp, WeightT, 32, 1, 3>
        <<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(q.a),
            static_cast<const unsigned char*>(q.b_q),
            static_cast<__half*>(q.c),
            static_cast<const __half*>(q.b_scale),
            static_cast<const unsigned char*>(q.b_zp),
            q.sorted_pairs,
            q.block_expert_ids,
            q.block_starts,
            q.block_counts,
            q.num_blocks,
            static_cast<const WeightT*>(q.topk_weights),
            q.k_in,
            q.stride_am,
            q.stride_be,
            q.stride_bn,
            q.stride_cm,
            q.stride_bse,
            q.stride_bsn,
            q.stride_bsk,
            q.stride_bze,
            q.stride_bzk,
            q.stride_bzn,
            q.top_k,
            q.mul_routed_weight);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool kScaleFp8, bool kHasGScale, typename WeightT>
void tsuki_luna_launch_nvfp4_fast(const TsukiLunaLaunchArgs& q,
                                  bool wide,
                                  cudaStream_t stream) {
  static const int gemv_max_pairs = []() -> int {
    const char* env = std::getenv("TSUKI_SM70_NVFP4_MOE_GEMV_MAX_PAIRS");
    // Measured on V100: sb128 (uint4 + BM=32/64) beats GEMV across E128/E64
    // layer totals at every M (up to 2.23x vs v3 at M=1); opt in via env.
    if (env == nullptr || env[0] == '\0') return 0;
    const int v = std::atoi(env);
    return (v > 0) ? v : 0;
  }();
  const bool can_sb128 =
      (q.group_size == 16) && (q.k_in % 64 == 0) && (q.n_out % 128 == 0) &&
      ((q.stride_cm & 7) == 0) && ((reinterpret_cast<uintptr_t>(q.c) & 15u) == 0);
  const bool use_gemv =
      (q.group_size == 16) && ((q.k_in & 31) == 0) &&
      (q.num_pairs <= gemv_max_pairs || !can_sb128);
  const float* gs_ptr = static_cast<const float*>(q.global_scale);
  if (use_gemv) {
    dim3 grid(static_cast<unsigned>((q.n_out + 3) / 4),
              static_cast<unsigned>(q.max_blocks), 1);
    tsuki_luna_nvfp4_moe_gemv_kernel<kScaleFp8, kHasGScale, WeightT>
        <<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(q.a),
            static_cast<const unsigned char*>(q.b_q),
            static_cast<__half*>(q.c),
            q.b_scale,
            gs_ptr,
            q.sorted_pairs,
            q.block_expert_ids,
            q.block_starts,
            q.block_counts,
            q.num_blocks,
            static_cast<const WeightT*>(q.topk_weights),
            q.bias,
            q.bias_dtype,
            q.stride_bias_e,
            q.n_out,
            q.k_in,
            q.stride_am,
            q.stride_be,
            q.stride_bn,
            q.stride_cm,
            q.stride_bse,
            q.stride_bsn,
            q.stride_bsk,
            q.gscale_stride,
            q.top_k,
            q.mul_routed_weight);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  dim3 grid(static_cast<unsigned>(q.n_out / 128),
            static_cast<unsigned>(q.max_blocks), 1);
  if (wide) {
    tsuki_luna_expert_grouped_gemm_sb128_nvfp4_kernel<kScaleFp8, kHasGScale, WeightT, 64, 2, 2>
        <<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(q.a),
            static_cast<const unsigned char*>(q.b_q),
            static_cast<__half*>(q.c),
            q.b_scale,
            gs_ptr,
            q.sorted_pairs,
            q.block_expert_ids,
            q.block_starts,
            q.block_counts,
            q.num_blocks,
            static_cast<const WeightT*>(q.topk_weights),
            q.bias,
            q.bias_dtype,
            q.stride_bias_e,
            q.k_in,
            q.stride_am,
            q.stride_be,
            q.stride_bn,
            q.stride_cm,
            q.stride_bse,
            q.stride_bsn,
            q.stride_bsk,
            q.gscale_stride,
            q.top_k,
            q.mul_routed_weight);
  } else {
    tsuki_luna_expert_grouped_gemm_sb128_nvfp4_kernel<kScaleFp8, kHasGScale, WeightT, 32, 1, 3>
        <<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(q.a),
            static_cast<const unsigned char*>(q.b_q),
            static_cast<__half*>(q.c),
            q.b_scale,
            gs_ptr,
            q.sorted_pairs,
            q.block_expert_ids,
            q.block_starts,
            q.block_counts,
            q.num_blocks,
            static_cast<const WeightT*>(q.topk_weights),
            q.bias,
            q.bias_dtype,
            q.stride_bias_e,
            q.k_in,
            q.stride_am,
            q.stride_be,
            q.stride_bn,
            q.stride_cm,
            q.stride_bse,
            q.stride_bsn,
            q.stride_bsk,
            q.gscale_stride,
            q.top_k,
            q.mul_routed_weight);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Runtime selector: the single-buffered BMx128x64 kernels serve full-tile
// group_size=128 W4A16 shapes and group_size=16 NVFP4 (with GEMV for low pairs
// and native float8_e4m3fn scale support).
template <int kFormat, bool kHasZp, bool kHasGScale, typename WeightT, typename IdT>
void tsuki_luna_launch_gemm_typed(const TsukiLunaLaunchArgs& q,
                                  bool wide,
                                  cudaStream_t stream) {
  if constexpr (kFormat == kTsukiLunaNvfp4 && !kHasZp) {
    if (q.scale_is_fp8) {
      tsuki_luna_launch_nvfp4_fast<true, kHasGScale, WeightT>(q, wide, stream);
    } else {
      tsuki_luna_launch_nvfp4_fast<false, kHasGScale, WeightT>(q, wide, stream);
    }
    return;
  }
  if constexpr (kFormat == kTsukiLunaUint4 && !kHasGScale) {
    if (q.bias_dtype == 0 && q.group_size == 128 && q.k_in % kTileK == 0 &&
        q.n_out % 128 == 0 && (q.stride_cm & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(q.c) & 15u) == 0) {
      tsuki_luna_launch_gemm_sb128<kHasZp, WeightT>(q, wide, stream);
      return;
    }
  }
  if (wide) {
    if constexpr (kFormat == kTsukiLunaFp16 && !kHasZp && !kHasGScale) {
      if (q.k_in % kTileK == 0 && q.n_out % kTileN == 0) {
        if (q.top_k == 1 && q.k_in == 512 && q.n_out == 2048) {
          tsuki_luna_launch_gemm_wide<kFormat, kHasZp, kHasGScale, WeightT, IdT, true, true>(q, stream);
        } else {
          tsuki_luna_launch_gemm_wide<kFormat, kHasZp, kHasGScale, WeightT, IdT, true>(q, stream);
        }
        return;
      }
    }
    // Full K and N tiles let the hot uint4 path omit tail predicates.
    if constexpr (kFormat == kTsukiLunaUint4 && !kHasZp && !kHasGScale) {
      if (q.group_size == 128 && q.k_in % kTileK == 0 && q.n_out % kTileN == 0) {
        if (q.top_k == 1 && q.k_in == 512 && q.n_out == 2048) {
          tsuki_luna_launch_gemm_wide<kFormat, kHasZp, kHasGScale, WeightT, IdT, true, true>(q, stream);
        } else {
          tsuki_luna_launch_gemm_wide<kFormat, kHasZp, kHasGScale, WeightT, IdT, true>(q, stream);
        }
        return;
      }
    }
    tsuki_luna_launch_gemm_wide<kFormat, kHasZp, kHasGScale, WeightT, IdT, false>(q, stream);
  } else {
    tsuki_luna_launch_gemm<kFormat, kHasZp, kHasGScale, WeightT, IdT>(q, stream);
  }
}

template <int kFormat, bool kHasZp, bool kHasGScale>
void tsuki_luna_dispatch_types(const TsukiLunaLaunchArgs& q,
                               bool wide,
                               int id_type,
                               int weight_type,
                               cudaStream_t stream) {
  if (id_type == static_cast<int>(at::kInt)) {
    switch (weight_type) {
      case static_cast<int>(at::kFloat):
        tsuki_luna_launch_gemm_typed<kFormat, kHasZp, kHasGScale, float, int32_t>(
            q, wide, stream);
        break;
      case static_cast<int>(at::kHalf):
        tsuki_luna_launch_gemm_typed<kFormat, kHasZp, kHasGScale, __half, int32_t>(
            q, wide, stream);
        break;
      case static_cast<int>(at::kBFloat16):
        tsuki_luna_launch_gemm_typed<kFormat, kHasZp, kHasGScale, unsigned short, int32_t>(
            q, wide, stream);
        break;
      default:
        break;
    }
  } else {
    switch (weight_type) {
      case static_cast<int>(at::kFloat):
        tsuki_luna_launch_gemm_typed<kFormat, kHasZp, kHasGScale, float, int64_t>(
            q, wide, stream);
        break;
      case static_cast<int>(at::kHalf):
        tsuki_luna_launch_gemm_typed<kFormat, kHasZp, kHasGScale, __half, int64_t>(
            q, wide, stream);
        break;
      case static_cast<int>(at::kBFloat16):
        tsuki_luna_launch_gemm_typed<kFormat, kHasZp, kHasGScale, unsigned short, int64_t>(
            q, wide, stream);
        break;
      default:
        break;
    }
  }
}

bool aligned(const at::Tensor& t, int64_t bytes) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) %
          static_cast<uintptr_t>(bytes)) == 0;
}

}  // namespace luna
}  // namespace tsukinokan

using namespace tsukinokan::luna;

// Returns true when the kernels were launched; false means "fall back".
bool tsuki_sm70_marlin_moe_launch(
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    const c10::optional<at::Tensor>& B_scale,
    const c10::optional<at::Tensor>& B_zp,
    const c10::optional<at::Tensor>& Global_scale,
    const c10::optional<at::Tensor>& Topk_weights,
    const at::Tensor& Topk_ids,
    int64_t group_size,
    int64_t top_k,
    bool mul_routed_weight,
    int64_t weight_format,
    int64_t wide_threshold,
    bool warp_sort,
    const c10::optional<at::Tensor>& Bias) {
  const auto dev = A.device();
  const bool fp16 = weight_format == kTsukiLunaFp16;
  if (!A.is_cuda() || B.device() != dev || C.device() != dev ||
      Topk_ids.device() != dev || A.dim() != 2 || B.dim() != 3 ||
      A.scalar_type() != at::kHalf || C.scalar_type() != at::kHalf ||
      B.scalar_type() != (fp16 ? at::kHalf : at::kByte)) return false;
  const bool is_nvfp4_fmt = (weight_format == kTsukiLunaNvfp4);
  if (fp16) {
    if (B_scale || B_zp || Global_scale) return false;
    if (mul_routed_weight &&
        (!Topk_weights || Topk_weights->device() != dev)) return false;
  } else if (!B_scale || B_scale->device() != dev || B_scale->dim() != 3) {
    return false;
  } else {
    const auto sc_st = B_scale->scalar_type();
    const bool ok_sc = (sc_st == at::kHalf) ||
                       (is_nvfp4_fmt && (sc_st == at::kByte || sc_st == at::kFloat8_e4m3fn));
    if (!ok_sc) return false;
  }

  const int64_t num_pairs = Topk_ids.numel();
  const int64_t e_count = B.size(0);
  const int64_t n_out = B.size(1);
  const int64_t k_in = A.size(1);
  if (num_pairs < 1 || num_pairs > kTsukiMaxPairs) return false;
  if (e_count < 1 || e_count > kTsukiMaxExperts) return false;
  if (n_out < 1 || k_in < 32 || (k_in % 32) != 0) return false;
  if (top_k < 1 || (num_pairs % top_k) != 0) return false;
  if ((num_pairs / top_k) > A.size(0)) return false;
  const bool is_nvfp4 = weight_format == kTsukiLunaNvfp4;
  if (fp16) {
    if (B.size(2) != k_in) return false;
  } else {
    if (B.size(2) != k_in / 2 || group_size < 1 ||
        k_in % group_size != 0 || k_in % 32 != 0) return false;
    if (weight_format != kTsukiLunaUint4 && !is_nvfp4) return false;
    if (is_nvfp4 && group_size != 16) return false;
    if (!is_nvfp4 && (group_size < 32 || (group_size % 32) != 0)) return false;
    if (B_scale->size(0) < e_count || B_scale->size(1) < n_out ||
        B_scale->size(2) < k_in / group_size) return false;
  }

  // Layout / alignment requirements that make the uint4 and uint32 loads legal.
  if (A.stride(1) != 1 || B.stride(2) != 1) return false;
  if ((A.stride(0) % 8) != 0) return false;
  if (fp16) {
    if ((B.stride(0) % 8) != 0 || (B.stride(1) % 8) != 0) return false;
  } else {
    if ((B.stride(0) % 16) != 0 || (B.stride(1) % 16) != 0) return false;
  }
  if (!aligned(A, 16) || !aligned(B, 16)) return false;

  int bias_dtype = 0;
  const void* bias_ptr = nullptr;
  int64_t stride_bias_e = 0;
  if (Bias.has_value()) {
    const at::Tensor& bias = *Bias;
    if (!bias.is_cuda() || bias.device() != dev || bias.dim() != 2 ||
        bias.size(0) < e_count || bias.size(1) < n_out ||
        bias.stride(1) != 1) {
      return false;
    }
    if (bias.scalar_type() == at::kHalf) {
      bias_dtype = 1;
    } else if (bias.scalar_type() == at::kFloat) {
      bias_dtype = 2;
    } else {
      return false;
    }
    bias_ptr = bias.data_ptr();
    stride_bias_e = bias.stride(0);
  }

  const bool has_zp = B_zp.has_value();
  if (has_zp) {
    if (is_nvfp4) return false;  // zero points are a uint4-only concept here
    const at::Tensor& zp = *B_zp;
    if (!zp.is_cuda() || zp.device() != dev || zp.dim() != 3 ||
        zp.scalar_type() != at::ScalarType::Byte) {
      return false;
    }
    if (zp.size(0) < e_count || zp.size(1) < (n_out + 1) / 2 ||
        zp.size(2) < k_in / group_size) {
      return false;
    }
  }

  const bool has_gscale = Global_scale.has_value();
  int64_t tsuki_gscale_stride = 1;  // 0 == broadcast (numel == 1), 1 == per-expert
  if (has_gscale) {
    if (!is_nvfp4) return false;
    const at::Tensor& gs = *Global_scale;
    if (!gs.is_cuda() || gs.device() != dev ||
        gs.scalar_type() != at::ScalarType::Float) {
      return false;
    }
    if (gs.numel() == 1) {
      tsuki_gscale_stride = 0;  // broadcast: the kernel always reads element 0
    } else if (gs.numel() != e_count || !gs.is_contiguous()) {
      return false;
    }
  }

  const auto id_type = Topk_ids.scalar_type();
  if (id_type != at::kInt && id_type != at::kLong) return false;
  if (!Topk_ids.is_contiguous()) return false;

  int weight_type = static_cast<int>(at::kFloat);
  const bool has_weights = Topk_weights.has_value();
  if (has_weights) {
    const at::Tensor& tw = *Topk_weights;
    if (!tw.is_cuda() || tw.device() != dev) return false;
    weight_type = static_cast<int>(tw.scalar_type());
    if (weight_type != static_cast<int>(at::kFloat) &&
        weight_type != static_cast<int>(at::kHalf) &&
        weight_type != static_cast<int>(at::kBFloat16)) {
      return false;
    }
    if (mul_routed_weight &&
        (!tw.is_contiguous() || tw.numel() < num_pairs)) {
      return false;
    }
  } else if (mul_routed_weight) {
    return false;
  }

  // The kernel writes c[p * stride(-2) + n] for p in [0, num_pairs): the row
  // space must cover every pair, rows must not overlap, and a 3D c must have
  // flat-contiguous first two dims (one [B * H, N] row space).  Anything else
  // falls back to Triton.
  if (C.scalar_type() != at::ScalarType::Half || C.dim() < 2 || C.dim() > 3 ||
      C.stride(-1) != 1 || C.size(-1) != n_out) {
    return false;
  }
  if (C.dim() == 2) {
    if (C.size(0) < num_pairs || C.stride(0) < n_out) return false;
  } else {
    if (C.stride(0) != C.size(1) * C.stride(1)) return false;
    if (C.size(0) * C.size(1) < num_pairs) return false;
    if (C.stride(1) < n_out) return false;
  }

  // Large-batch block selection, host-side from tensor shapes only: 64-row
  // expert blocks (8-warp CTA) when the mean expert load is high enough that
  // the extra block padding costs less than halved B-tile traffic and dequant
  // work; smaller loads keep the 32-row / 4-warp CTA.  The threshold is
  // caller-tunable (TSUKI_SM70_MOE_WIDE_THRESHOLD; default 32 for NVFP4 sb128
  // measured on V100, 128 for uint4/fp16); values are clamped to
  // [1, kTsukiMaxPairs + 1] so the product cannot overflow.
  if (wide_threshold < 1) {
    wide_threshold = is_nvfp4 ? 32 : kTsukiDefaultWideThreshold;
  }
  if (wide_threshold > kTsukiMaxPairs + 1) wide_threshold = kTsukiMaxPairs + 1;
  const int block_m = (num_pairs >= wide_threshold * e_count) ? 64 : 32;

  TsukiLunaLaunchArgs q;
  q.a = A.data_ptr();
  q.b_q = B.data_ptr();
  q.c = C.data_ptr();
  q.b_scale = fp16 ? nullptr : B_scale->data_ptr();
  q.b_zp = has_zp ? B_zp->data_ptr() : nullptr;
  q.global_scale = has_gscale ? Global_scale->data_ptr() : nullptr;
  q.topk_weights =
      has_weights ? Topk_weights->data_ptr() : A.data_ptr();  // unused when !mul
  q.bias = bias_ptr;
  q.bias_dtype = bias_dtype;
  q.stride_bias_e = stride_bias_e;
  q.n_out = static_cast<int>(n_out);
  q.k_in = static_cast<int>(k_in);
  q.num_experts = static_cast<int>(e_count);
  q.stride_am = A.stride(0);
  q.stride_be = B.stride(0);
  q.stride_bn = B.stride(1);
  q.stride_cm = C.stride(-2);
  q.stride_bse = fp16 ? 0 : B_scale->stride(0);
  q.stride_bsk = fp16 ? 0 : B_scale->stride(2);
  q.stride_bsn = fp16 ? 0 : B_scale->stride(1);
  q.stride_bze = has_zp ? B_zp->stride(0) : 0;
  q.stride_bzk = has_zp ? B_zp->stride(2) : 0;
  q.stride_bzn = has_zp ? B_zp->stride(1) : 0;
  q.group_size = static_cast<int>(group_size);
  q.top_k = static_cast<int>(top_k);
  q.mul_routed_weight = mul_routed_weight ? 1 : 0;
  q.gscale_stride = tsuki_gscale_stride;
  q.block_m = block_m;
  // Upper bound on the number of expert blocks: sum of ceil(cnt_e / block_m).
  q.max_blocks = static_cast<int>(num_pairs / block_m + e_count + 1);
  q.num_pairs = static_cast<int>(num_pairs);
  q.scale_is_fp8 = (!fp16 && B_scale->scalar_type() != at::kHalf);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(A.get_device());

  // Single fused workspace (device-only; no host read of any counter ever
  // happens). Cached per (device, stream) outside CUDA graph capture so
  // steady-state calls perform 0 allocator round-trips instead of 6.
  auto align4 = [](int64_t n) { return (n + 3) & ~int64_t(3); };
  const int64_t off_pairs = 0;
  const int64_t off_beid = off_pairs + align4(num_pairs);
  const int64_t off_bstart = off_beid + align4(q.max_blocks);
  const int64_t off_bcnt = off_bstart + align4(q.max_blocks);
  const int64_t off_nblk = off_bcnt + align4(q.max_blocks);
  const int64_t off_ninv = off_nblk + 4;
  const int64_t total_ws = off_ninv + 4;
  auto ws_opts = A.options().dtype(at::kInt);

  // Fixed-size workspace per (device, stream) so steady-state calls and
  // CUDA-graph captures never realloc or free a buffer referenced by a
  // previously captured graph (kTsukiMaxPairs=65536, kTsukiMaxExperts=1024 ->
  // max 74,772 int32s ~= 292 KiB).
  constexpr int64_t kFixedMaxBlocksAligned =
      (kTsukiMaxPairs / kTileM + kTsukiMaxExperts + 1 + 3) & ~int64_t(3);
  constexpr int64_t kFixedWsInts =
      kTsukiMaxPairs + 3 * kFixedMaxBlocksAligned + 8;

  static std::mutex ws_mutex;
  static std::unordered_map<uint64_t, at::Tensor> ws_cache;
  const uint64_t ws_key =
      (static_cast<uint64_t>(static_cast<uint8_t>(A.get_device())) << 56) ^
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream));
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &cap_status);
  const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

  at::Tensor ws;
  if (total_ws <= kFixedWsInts) {
    std::lock_guard<std::mutex> lock(ws_mutex);
    auto it = ws_cache.find(ws_key);
    if (it != ws_cache.end()) {
      ws = it->second;
    } else if (!capturing) {
      ws = at::empty({kFixedWsInts}, ws_opts);
      ws_cache.emplace(ws_key, ws);
    }
  }
  if (!ws.defined()) {
    ws = at::empty({total_ws}, ws_opts);
  }
  int32_t* ws_base = ws.data_ptr<int32_t>();
  q.sorted_pairs = ws_base + off_pairs;
  q.block_expert_ids = ws_base + off_beid;
  q.block_starts = ws_base + off_bstart;
  q.block_counts = ws_base + off_bcnt;
  q.num_blocks = ws_base + off_nblk;
  q.num_invalid = ws_base + off_ninv;

  // Kernel 1: group pairs by expert.  The sort is a single CTA; 1024 threads
  // (the SM70 per-block maximum) give the zeroing / count / scatter loops 4x
  // the parallelism of a 256-thread launch.  The count and scatter passes are
  // atomic-bound and the whole kernel is a small fraction of the GEMM.
  // warp_sort (TSUKI_SM70_MOE_WARP_SORT, default 0) selects the
  // warp-aggregated count + scatter variant for A/B testing; the default
  // per-thread-atomic path is unchanged.
  const int sort_smem = (3 * static_cast<int>(e_count) + 1) *
                        static_cast<int>(sizeof(int32_t));
  const int warp_sort_flag = warp_sort ? 1 : 0;
  if (id_type == at::kInt) {
    tsuki_luna_group_pairs_kernel<int32_t><<<1, 1024, sort_smem, stream>>>(
        Topk_ids.data_ptr<int32_t>(), q.sorted_pairs, q.block_expert_ids,
        q.block_starts, q.block_counts, q.num_blocks, q.num_invalid,
        static_cast<int>(num_pairs), static_cast<int>(e_count), block_m,
        warp_sort_flag);
  } else {
    tsuki_luna_group_pairs_kernel<int64_t><<<1, 1024, sort_smem, stream>>>(
        Topk_ids.data_ptr<int64_t>(), q.sorted_pairs, q.block_expert_ids,
        q.block_starts, q.block_counts, q.num_blocks, q.num_invalid,
        static_cast<int>(num_pairs), static_cast<int>(e_count), block_m,
        warp_sort_flag);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Kernel 2: expert-grouped Tensor Core GEMM.
  const bool tsuki_wide = (block_m == 64);
  if (fp16) {
    tsuki_luna_dispatch_types<kTsukiLunaFp16, false, false>(
        q, tsuki_wide, static_cast<int>(id_type), weight_type, stream);
  } else if (is_nvfp4) {
    if (has_gscale) {
      tsuki_luna_dispatch_types<kTsukiLunaNvfp4, false, true>(
          q, tsuki_wide, static_cast<int>(id_type), weight_type, stream);
    } else {
      tsuki_luna_dispatch_types<kTsukiLunaNvfp4, false, false>(
          q, tsuki_wide, static_cast<int>(id_type), weight_type, stream);
    }
  } else {
    if (has_zp) {
      tsuki_luna_dispatch_types<kTsukiLunaUint4, true, false>(
          q, tsuki_wide, static_cast<int>(id_type), weight_type, stream);
    } else {
      tsuki_luna_dispatch_types<kTsukiLunaUint4, false, false>(
          q, tsuki_wide, static_cast<int>(id_type), weight_type, stream);
    }
  }

  // Kernel 3: zero rows of out-of-range experts (capped to 160 CTAs = 2/SM on
  // V100 so valid batches avoid launching up to 40,960 no-op CTAs).
  const unsigned zero_grid = static_cast<unsigned>(num_pairs < 160 ? num_pairs : 160);
  if (id_type == at::kInt) {
    tsuki_luna_zero_invalid_rows_kernel<int32_t><<<zero_grid, 128, 0, stream>>>(
        static_cast<__half*>(q.c), Topk_ids.data_ptr<int32_t>(),
        q.num_invalid, q.n_out, q.num_experts,
        static_cast<int>(num_pairs), q.stride_cm);
  } else {
    tsuki_luna_zero_invalid_rows_kernel<int64_t><<<zero_grid, 128, 0, stream>>>(
        static_cast<__half*>(q.c), Topk_ids.data_ptr<int64_t>(),
        q.num_invalid, q.n_out, q.num_experts,
        static_cast<int>(num_pairs), q.stride_cm);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

'''

_CPP_SRC = r'''
#include <torch/extension.h>

bool tsuki_sm70_marlin_moe_launch(
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    const c10::optional<at::Tensor>& B_scale,
    const c10::optional<at::Tensor>& B_zp,
    const c10::optional<at::Tensor>& Global_scale,
    const c10::optional<at::Tensor>& Topk_weights,
    const at::Tensor& Topk_ids,
    int64_t group_size,
    int64_t top_k,
    bool mul_routed_weight,
    int64_t weight_format,
    int64_t wide_threshold,
    bool warp_sort,
    const c10::optional<at::Tensor>& Bias);
'''

# The extension name carries a short hash of the C++ sources: the suffix only
# changes when the sources really change (e.g. a sort-kernel edit), so a stale
# .so can never be reused across a source change, while unchanged sources keep
# hitting the cached build directory.  The ptxas-verbose switch adds a "_pv"
# suffix, so flipping it builds (and keeps) a separate cached build instead of
# silently reusing a silent one (and vice versa).
_EXT_BASE_NAME = "tsukinokan_sm70_marlin_moe_v3"
_EXT_SRC_HASH = hashlib.sha1(
    (_CUDA_SRC + "\n" + _CPP_SRC).encode("utf-8")
).hexdigest()[:12]


def _ext_name() -> str:
    """Extension module name: base + source hash, plus ``_pv`` when the
    ptxas-verbose switch is on, so a verbose build never reuses a silent
    cache entry (and vice versa)."""
    name = _EXT_BASE_NAME + "_s" + _EXT_SRC_HASH
    if _env_flag(_ENV_PTXAS_VERBOSE, False):
        name += "_pv"
    return name

# ---------------------------------------------------------------------------
# Extension build: lazy, cached, and never at import time.
# ---------------------------------------------------------------------------


def _env_flag(name: str, default: bool = False) -> bool:
    """Truthy parse (1/true/yes/on) for the tsuki SM70 MoE env switches."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_positive_int(name: str, default: int) -> int:
    """Positive-integer parse for TSUKI_SM70_MOE_WIDE_THRESHOLD."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = raw.strip()
    if not raw:
        return default
    try:
        value = int(raw, 10)
    except ValueError:
        logger.warning(
            "tsuki sm70 moe: ignoring invalid %s=%r (need a positive "
            "integer); using %d",
            name,
            raw,
            default,
        )
        return default
    if value < 1:
        logger.warning(
            "tsuki sm70 moe: ignoring invalid %s=%r (must be >= 1); using %d",
            name,
            raw,
            default,
        )
        return default
    return value


@functools.lru_cache(maxsize=1)
def _disabled_by_env() -> bool:
    return os.environ.get(_ENV_DISABLE, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@functools.lru_cache(maxsize=1)
def _cached_wide_threshold() -> int:
    # Return 0 when env is unset so C++ applies per-format defaults
    # (32 for NVFP4 sb128, 128 for uint4/fp16).
    return _env_positive_int(_ENV_WIDE_THRESHOLD, 0)


@functools.lru_cache(maxsize=1)
def _cached_warp_sort() -> bool:
    return _env_flag(_ENV_WARP_SORT, False)


_CAPABILITY_CACHE: Dict[int, tuple] = {}


def _capability_of(device: torch.device):
    """Cached (major, minor) compute capability for ``device``."""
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
            cap = ()
        _CAPABILITY_CACHE[index] = cap
    return cap


@functools.lru_cache(maxsize=1)
def _tsuki_compile_ext() -> Optional[Any]:
    """Compile the tsukinokan SM70 extension once and return it, or None.

    A missing toolchain, a non-SM70 device, or a broken build is never fatal:
    the caller falls back (e.g. to the Triton fused-MoE kernel).  ``lru_cache``
    makes a broken environment a once-per-process probe instead of a
    per-call retry storm.
    """
    if torch.version.hip is not None:
        logger.debug("tsuki sm70 moe: not applicable under ROCm")
        return None
    if not torch.cuda.is_available():
        logger.debug("tsuki sm70 moe: no CUDA device visible")
        return None
    if shutil.which("nvcc") is None:
        logger.debug("tsuki sm70 moe: nvcc not found on PATH")
        return None
    cap = _capability_of(torch.device("cuda", torch.cuda.current_device()))
    if cap != (7, 0):
        logger.debug("tsuki sm70 moe: device is %s, need (7, 0)", (cap,))
        return None

    try:
        from torch.utils.cpp_extension import load_inline
    except Exception as exc:  # pragma: no cover - exotic installs
        logger.debug("tsuki sm70 moe: cpp_extension unavailable (%s)", exc)
        return None

    # torch.utils.cpp_extension._get_cuda_arch_flags() returns [] as soon as any
    # user flag contains "arch", so "-arch=sm_70" is the *only* arch flag nvcc
    # sees -- no -gencode/-arch clash.  The second attempt keeps working on a
    # toolchain that disagrees: it pins TORCH_CUDA_ARCH_LIST instead.
    # Omit explicit -std=c++XX so torch.utils.cpp_extension uses PyTorch's
    # ABI-matching C++ standard (PyTorch on CUDA 12.8 requires C++20; older
    # PyTorch 2.x defaults to C++17).
    ptxas_verbose = _env_flag(_ENV_PTXAS_VERBOSE, False)
    ext_name = _ext_name()
    cuda_flags = ["-O3"]
    if ptxas_verbose:
        cuda_flags.append("-Xptxas=-v")  # build-time diagnostics, opt-in only
    attempts = (
        (cuda_flags + ["-arch=" + _CUDA_ARCH], None, ""),
        (list(cuda_flags), "7.0", "_archlist"),
    )

    try:
        from sglang.kernels.ops.quantization.sm70_w4a16_cuda import (
            sm70_jit_build_lock,
        )

        lock_ctx = sm70_jit_build_lock(ext_name)
    except Exception:
        lock_ctx = nullcontext()

    last_error: Optional[BaseException] = None
    with lock_ctx:
        for extra_cuda_cflags, arch_list, name_suffix in attempts:
            previous_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
            if arch_list is not None:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
            try:
                return load_inline(
                    name=ext_name + name_suffix,
                    cpp_sources=_CPP_SRC,
                    cuda_sources=_CUDA_SRC,
                    functions=["tsuki_sm70_marlin_moe_launch"],
                    extra_cuda_cflags=list(extra_cuda_cflags),
                    extra_cflags=["-O3"],
                    with_cuda=True,
                    verbose=ptxas_verbose,
                )
            except Exception as exc:
                last_error = exc
            finally:
                if arch_list is not None:
                    if previous_arch_list is None:
                        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                    else:
                        os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch_list

    logger.warning(
        "tsuki sm70 moe: could not build the %s extension; staying on the "
        "fallback path (%s)",
        ext_name,
        last_error,
    )
    return None


def _luna_get_ext() -> Optional[Any]:
    """Compiled extension, or None when the caller must fall back.

    A build is never *started* while a CUDA graph capture is in flight: ninja
    can block for minutes, which would corrupt the capture.  Once built and
    cached, however, returning the extension during graph capture is required
    so CUDA graph capture records the CUDA kernel rather than falling back.
    """
    if _disabled_by_env():
        return None
    if _tsuki_compile_ext.cache_info().currsize > 0:
        return _tsuki_compile_ext()
    try:
        if torch.cuda.is_current_stream_capturing():
            return None
    except Exception:
        pass
    return _tsuki_compile_ext()


def tsuki_sm70_marlin_moe_ext() -> Optional[Any]:
    """Public accessor for the cached extension module (None == fallback)."""
    return _luna_get_ext()


def warmup_tsuki_sm70_marlin_moe() -> bool:
    """Force the (cached) build now, e.g. from a server warmup hook.

    Returns True when the fast path is usable afterwards.
    """
    return _luna_get_ext() is not None


# ---------------------------------------------------------------------------
# Support gate
# ---------------------------------------------------------------------------


def try_launch_sm70_fp16_moe(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    top_k: int,
    mul_routed_weight: bool,
    bias: Optional[torch.Tensor] = None,
) -> bool:
    """Run general FP16 MoE projections on Volta tensor cores."""
    num_pairs = topk_ids.numel()
    if (
        not a.is_cuda
        or torch.version.hip is not None
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or c.dtype != torch.float16
        or a.ndim != 2
        or b.ndim != 3
        or a.shape[1] != b.shape[2]
        or a.shape[1] < 32
        or a.shape[1] % 32 != 0
        or b.shape[0] < 1
        or b.shape[0] > TSUKI_SM70_MOE_MAX_EXPERTS
        or b.shape[1] < 1
        or b.stride(2) != 1
        or b.stride(0) % 8 != 0
        or b.stride(1) % 8 != 0
        or a.stride(1) != 1
        or a.stride(0) % 8 != 0
        or a.data_ptr() % 16 != 0
        or b.data_ptr() % 16 != 0
        or not 0 < num_pairs <= TSUKI_SM70_MOE_MAX_PAIRS
        or top_k < 1
        or num_pairs % top_k != 0
        or num_pairs // top_k > a.shape[0]
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not topk_ids.is_contiguous()
        or (
            mul_routed_weight
            and (
                topk_weights is None
                or topk_weights.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or not topk_weights.is_contiguous()
                or topk_weights.numel() < num_pairs
            )
        )
        or any(
            t is not None and t.device != a.device
            for t in (b, c, topk_weights, topk_ids, bias)
        )
        or _capability_of(a.device) != (7, 0)
    ):
        return False
    if bias is not None and (
        bias.dtype not in (torch.float16, torch.float32)
        or bias.ndim != 2
        or bias.shape[0] < b.shape[0]
        or bias.shape[1] < b.shape[1]
        or bias.stride(1) != 1
    ):
        return False
    with torch.cuda.device(a.device):
        ext = _luna_get_ext()
        if ext is None:
            return False
        wide_threshold = _cached_wide_threshold()
        warp_sort = _cached_warp_sort()
        return bool(
            ext.tsuki_sm70_marlin_moe_launch(
                a,
                b,
                c,
                None,
                None,
                None,
                topk_weights,
                topk_ids,
                0,
                int(top_k),
                bool(mul_routed_weight),
                _FP16_DRAFT_FORMAT,
                wide_threshold,
                warp_sort,
                bias,
            )
        )


def _unsupported_reason(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    weight_format: str,
    group_size: int,
    top_k: int,
    mul_routed_weight: bool,
    b_zeros: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> Optional[str]:
    """Return why the fast path must not run, or None when it may run.

    Every condition maps to a fact the CUDA kernel assumes; anything unproven
    falls back instead of guessing.  This list and the C++ re-validation in
    ``tsuki_sm70_marlin_moe_launch`` must stay in sync.
    """
    if weight_format not in (TSUKI_MOE_FORMAT_UINT4, TSUKI_MOE_FORMAT_NVFP4):
        return "weight_format must be 'uint4' or 'nvfp4'"
    is_nvfp4 = weight_format == TSUKI_MOE_FORMAT_NVFP4
    if is_nvfp4:
        if int(group_size) != 16:
            return "NVFP4 requires group_size == 16"
    elif int(group_size) < 32 or int(group_size) % 32 != 0:
        return "uint4 group_size must be a positive multiple of 32"

    # ---- device
    if torch.version.hip is not None:
        return "ROCm"
    if a is None or not a.is_cuda:
        return "a is not a CUDA tensor"
    for name, tensor in (
        ("b_q_weight", b_q_weight),
        ("b_scales", b_scales),
        ("b_zeros", b_zeros),
        ("global_scale", global_scale),
        ("topk_weights", topk_weights),
        ("topk_ids", topk_ids),
        ("c", c),
        ("bias", bias),
    ):
        if tensor is not None and tensor.device != a.device:
            return "%s is on a different device than a" % name
    if _capability_of(a.device) != (7, 0):
        return "device is not SM70"

    # ---- a: fp16 activations, row-contiguous, 16-byte aligned rows
    if a.dtype != torch.float16:
        return "a must be float16"
    if a.ndim != 2:
        return "a must be 2D [M, K]"
    if a.stride(1) != 1:
        return "a must be contiguous along K"
    k_in = a.shape[1]
    if k_in % 32 != 0 or k_in % int(group_size) != 0:
        return "K must be a multiple of 32 and of group_size"
    if a.stride(0) % 8 != 0:
        return "a.stride(0) must keep 16-byte row alignment"
    if a.data_ptr() % 16 != 0:
        return "a.data_ptr() must be 16-byte aligned"

    # ---- b_q_weight: packed [E, N, K // 2]
    if b_q_weight is None or b_q_weight.dtype != torch.uint8:
        return "b_q_weight must be packed uint8"
    if b_q_weight.ndim != 3:
        return "b_q_weight must be 3D [E, N, K // 2]"
    if b_q_weight.stride(2) != 1:
        return "b_q_weight must be packed contiguously along K // 2"
    if b_q_weight.shape[2] != k_in // 2:
        return "b_q_weight.shape[2] must equal K // 2"
    if b_q_weight.stride(0) % 16 != 0 or b_q_weight.stride(1) % 16 != 0:
        return "b_q_weight.stride(0)/stride(1) must keep 16-byte row alignment"
    if b_q_weight.data_ptr() % 16 != 0:
        return "b_q_weight.data_ptr() must be 16-byte aligned"
    e_count = b_q_weight.shape[0]
    n_out = b_q_weight.shape[1]
    if e_count < 1 or e_count > TSUKI_SM70_MOE_MAX_EXPERTS:
        return "E must be in [1, %d]" % TSUKI_SM70_MOE_MAX_EXPERTS
    if n_out < 1:
        return "empty output dimension"

    # ---- group scales (NVFP4 accepts native float8_e4m3fn/uint8 or float16)
    ok_scale_dtypes = (
        (torch.float16, torch.float8_e4m3fn, torch.uint8)
        if is_nvfp4
        else (torch.float16,)
    )
    if b_scales is None or b_scales.dtype not in ok_scale_dtypes:
        return "b_scales must be float16" + (
            " (or float8_e4m3fn/uint8 for nvfp4)" if is_nvfp4 else ""
        )
    if b_scales.ndim != 3:
        return "b_scales must be 3D"
    num_groups = k_in // int(group_size)
    if b_scales.shape[0] < e_count or b_scales.shape[1] < n_out:
        return "b_scales does not cover [E, N]"
    if b_scales.shape[2] < num_groups:
        return "b_scales does not cover all K groups"

    # ---- zero points (uint4 only)
    if b_zeros is not None:
        if is_nvfp4:
            return "b_zeros is not supported for nvfp4"
        if b_zeros.dtype != torch.uint8:
            return "b_zeros must be packed uint8"
        if b_zeros.ndim != 3:
            return "b_zeros must be 3D [E, ceil(N / 2), G]"
        if b_zeros.shape[0] < e_count or b_zeros.shape[1] < (n_out + 1) // 2:
            return "b_zeros does not cover [E, ceil(N / 2)]"
        if b_zeros.shape[2] < num_groups:
            return "b_zeros does not cover all K groups"

    # ---- global scale (nvfp4 only)
    if global_scale is not None:
        if not is_nvfp4:
            return "global_scale is only meaningful for nvfp4"
        if global_scale.dtype != torch.float32:
            return "global_scale must be float32"
        gs_numel = global_scale.numel()
        if gs_numel != 1 and gs_numel != e_count:
            return "global_scale must have numel == E or 1"
        if gs_numel == e_count and gs_numel != 1 and not global_scale.is_contiguous():
            return "global_scale must be contiguous when numel == E"

    # ---- routing metadata
    if topk_ids is None:
        return "topk_ids is required"
    if top_k < 1:
        return "top_k must be >= 1"
    num_pairs = topk_ids.numel()
    if num_pairs < 1 or num_pairs > TSUKI_SM70_MOE_MAX_PAIRS:
        return "topk_ids.numel() must be in [1, %d]" % TSUKI_SM70_MOE_MAX_PAIRS
    if num_pairs % top_k != 0:
        return "topk_ids.numel() must be a multiple of top_k"
    if num_pairs // top_k > a.shape[0]:
        return "topk_ids refers to rows a does not have"
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return "topk_ids must be int32 or int64"
    if not topk_ids.is_contiguous():
        return "topk_ids must be contiguous for the flat pair mapping"
    # topk_weights dtype is validated whenever it is supplied (the C++
    # re-validation does the same); the contiguity / coverage requirement only
    # applies when the kernel actually multiplies it, so mul_routed_weight=False
    # never gets refused for a missing/strided weights tensor.
    if topk_weights is not None:
        if topk_weights.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return "topk_weights must be fp32/fp16/bf16"
    if mul_routed_weight:
        if topk_weights is None:
            return "mul_routed_weight requires topk_weights"
        if not topk_weights.is_contiguous() or topk_weights.numel() < num_pairs:
            return "topk_weights must be contiguous and cover every pair"

    if bias is not None:
        if bias.dtype not in (torch.float16, torch.float32):
            return "bias must be float16 or float32"
        if bias.ndim != 2 or bias.shape[0] < e_count or bias.shape[1] < n_out:
            return "bias must cover [E, N]"
        if bias.stride(1) != 1:
            return "bias must be contiguous along N"

    # ---- C output: the kernel writes c[p * stride(-2) + n], so the row space
    # must cover every pair with non-overlapping rows (and a 3D c must have
    # flat-contiguous first two dims).
    if c is not None:
        if c.dtype != torch.float16:
            return "c must be float16"
        if c.ndim < 2 or c.ndim > 3 or c.shape[-1] != n_out:
            return "c must be 2D/3D and its last dimension must be N"
        if c.stride(-1) != 1:
            return "c must be contiguous along N"
        if c.ndim == 2:
            if c.shape[0] < num_pairs:
                return "c must have at least num_pairs rows"
            if c.stride(0) < n_out:
                return "c.stride(0) must be >= N (rows must not overlap)"
        else:
            if c.stride(0) != c.shape[1] * c.stride(1):
                return ("c's first two dims must be flat-contiguous "
                        "(stride(0) == shape[1] * stride(1))")
            if c.shape[0] * c.shape[1] < num_pairs:
                return "c must cover num_pairs flat rows"
            if c.stride(1) < n_out:
                return "c.stride(1) must be >= N (rows must not overlap)"
    return None


def can_use_tsuki_sm70_marlin_moe(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    weight_format: str,
    group_size: int,
    top_k: int,
    mul_routed_weight: bool,
    b_zeros: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> bool:
    """True when the expert-grouped SM70 kernel can serve this invocation.

    Pure Python checks only -- no compilation, no device sync, capture-safe.
    """
    return (
        _unsupported_reason(
            a,
            b_q_weight,
            b_scales,
            topk_ids,
            weight_format=weight_format,
            group_size=group_size,
            top_k=top_k,
            mul_routed_weight=mul_routed_weight,
            b_zeros=b_zeros,
            global_scale=global_scale,
            topk_weights=topk_weights,
            c=c,
            bias=bias,
        )
        is None
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_launch_error_logged = False
_gate_refusal_logged = False
_cpp_refusal_logged = False
# (is_wide, E, block_m, clamped_threshold, warp_sort) keys already announced
# with an info line.
_kernel_variant_logged: set = set()


def tsuki_sm70_marlin_moe(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    weight_format: str,
    group_size: int,
    top_k: int,
    mul_routed_weight: bool,
    b_zeros: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Run the expert-grouped SM70 MoE GEMM; return C, or None to fall back.

    Never raises and never synchronizes the device.  Returns ``None`` when the
    invocation is unsupported, when the extension cannot be built (no nvcc,
    non-SM70 device, ROCm), or when a CUDA stream capture is in progress and
    the extension is not yet built.  Callers that need diagnostics should use
    :func:`can_use_tsuki_sm70_marlin_moe` first.
    """
    global _launch_error_logged, _gate_refusal_logged, _cpp_refusal_logged
    try:
        reason = _unsupported_reason(
            a,
            b_q_weight,
            b_scales,
            topk_ids,
            weight_format=weight_format,
            group_size=group_size,
            top_k=top_k,
            mul_routed_weight=mul_routed_weight,
            b_zeros=b_zeros,
            global_scale=global_scale,
            topk_weights=topk_weights,
            c=c,
            bias=bias,
        )
        if reason is not None:
            if not _gate_refusal_logged:
                _gate_refusal_logged = True
                logger.warning(
                    "tsuki sm70 moe: fast path declined (%s); falling back "
                    "(further declines logged at debug level)",
                    reason,
                )
            else:
                logger.debug("tsuki sm70 moe: %s", reason)
            return None
        ext = _luna_get_ext()
        if ext is None:
            return None
        if c is None:
            c = torch.empty(
                (topk_ids.numel(), b_q_weight.shape[1]),
                dtype=torch.float16,
                device=a.device,
            )
        wide_threshold = _cached_wide_threshold()
        warp_sort = _cached_warp_sort()
        launched = bool(
            ext.tsuki_sm70_marlin_moe_launch(
                a,
                b_q_weight,
                c,
                b_scales,
                b_zeros,
                global_scale,
                topk_weights,
                topk_ids,
                int(group_size),
                int(top_k),
                bool(mul_routed_weight),
                1 if weight_format == TSUKI_MOE_FORMAT_NVFP4 else 0,
                wide_threshold,
                warp_sort,
                bias,
            )
        )
        if not launched:
            if not _cpp_refusal_logged:
                _cpp_refusal_logged = True
                logger.warning(
                    "tsuki sm70 moe: C++ re-validation refused the launch; "
                    "falling back (further refusals logged at debug level)"
                )
            else:
                logger.debug("tsuki sm70 moe: C++ re-validation refused the launch")
            return None
        # One info line per (is_wide, E, block_m, clamped_threshold,
        # warp_sort) key -- no hot-path spam.  The threshold is clamped
        # exactly like the C++ launcher does, so the logged variant always
        # matches the kernel actually launched.
        e_count = int(b_q_weight.shape[0])
        num_pairs = int(topk_ids.numel())
        clamped_threshold = wide_threshold
        if clamped_threshold < 1:
            clamped_threshold = (
                32
                if weight_format == TSUKI_MOE_FORMAT_NVFP4
                else _DEFAULT_WIDE_THRESHOLD
            )
        if clamped_threshold > TSUKI_SM70_MOE_MAX_PAIRS + 1:
            clamped_threshold = TSUKI_SM70_MOE_MAX_PAIRS + 1
        is_wide = num_pairs >= clamped_threshold * e_count
        block_m = 64 if is_wide else 32
        variant_key = (is_wide, e_count, block_m, clamped_threshold, warp_sort)
        if variant_key not in _kernel_variant_logged:
            _kernel_variant_logged.add(variant_key)
            logger.info(
                "tsuki sm70 moe: %s kernel (num_pairs=%d, E=%d, block_m=%d, "
                "clamped_threshold=%d, warp_sort=%d)",
                "wide 64-row" if is_wide else "narrow 32-row",
                num_pairs,
                e_count,
                block_m,
                clamped_threshold,
                warp_sort,
            )
        return c
    except Exception as exc:
        if not _launch_error_logged:
            _launch_error_logged = True
            logger.warning(
                "tsuki sm70 moe: fast path raised, falling back (%s)",
                exc,
                exc_info=True,
            )
        else:
            logger.debug("tsuki sm70 moe: fast path raised (%s)", exc)
        return None
