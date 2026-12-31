# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Wave 2 QSA prefill indexer: SM70 cuBLAS FP16 scoring + exact lexicographic Top-K.

Target file: python/sglang/srt/layers/attention/qsa/tsuki_sm70_qsa_prefill.py

Two standalone pieces for the pre-SM75 (Tesla V100) QSA scoring path, modeled on
the Wave 1 SM70 extensions in ``sglang/kernels/ops/quantization/sm70_w4a16_cuda.py``:

* ``tsuki_sm70_qsa_indexer_prefill_cublas`` replaces Triton's
  ``_sm70_mqa_prefill_kernel`` (in ``triton_sm70_mqa.py``) for prefill with a
  chunked cuBLAS FP16 scoring path. The fp32 score tile is capped at 64 MiB by
  chunking query rows; each head's ``q[m] . k[n]`` dot product runs as a cuBLAS
  HGEMM on fp16 operands with fp32 accumulation (forced via
  ``torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction``), and
  the ReLU/weighting reduction ``sum_h relu(q[m,h] . k[n]) / scale`` accumulates
  in fp32. Outside each row's ``[row_starts, row_ends)`` window the logits are
  ``-inf``, exactly like the Triton kernel and the torch reference.

* ``tsuki_sm70_lexicographic_topk`` compiles lazily through
  ``torch.utils.cpp_extension.load_inline`` a CUDA-JIT ``tsukinokan_sm70_qsa_topk``
  kernel: four byte-wide radix passes over a 256-bin histogram keyed by
  ``ordered_float_bits`` select the exact k-th score, then a CUB BlockScan
  suffix scan compacts the winners in increasing index order, giving the exact
  deterministic ``(score desc, index asc)`` Top-K. Prefill (multi-row) and
  decode (one CTA per row, with a compact-candidate fast path and an exact
  long-context fallback) variants are provided. Supported widths are 512 and
  2048, matching ``fast_topk._FAST_TOPK_SUPPORTED_K`` and the QSA config's
  ``_COMPRESSED_BLOCK_TOPK``.

Both contracts mirror the existing operators: prefill logits are fp32
``[rows, keys]`` with ``-inf`` outside every row's window; Top-K indices are
int32 ``[rows, topk]`` relative to each row's start, with valid entries
preceding ``-1`` padding.

The JIT extension is compiled lazily and cached. When nvcc is missing, the
build fails, HIP is active, CUDA is unavailable, or the visible devices are
not SM70, the loader returns None and callers keep their Triton/torch
fallbacks. Every shape-dependent decision is made from host-side metadata
only: no device synchronization, no ``.item()``/``.cpu()`` reads, so both
paths stay CUDA-Graph capture/replay safe.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import shutil
import tempfile
from typing import Optional

import torch

# Tsukinokan/moon family watermark on the JIT extension name.
_EXT_NAME = "tsukinokan_sm70_qsa_wave2"
_TOPK_EXT_FN = "tsuki_sm70_qsa_topk_cuda"
_TOPK_DECODE_EXT_FN = "tsuki_sm70_qsa_topk_decode_cuda"

# Cap on the fp32 [chunk_rows, keys] score tile the chunked cuBLAS path
# materializes. The per-head fp16 GEMM scratch doubles this at the cap
# (~96 MiB total plus the mask temporary).
_TSUKI_SCORE_TILE_CAP_BYTES = 64 * 1024 * 1024

# The exact Top-K widths the QSA contract supports. Mirrors
# sglang.kernels.ops.attention.fast_topk._FAST_TOPK_SUPPORTED_K and
# qsa/config.py's _COMPRESSED_BLOCK_TOPK.
_TSUKI_SUPPORTED_TOPK = (512, 2048)

# Storage dtypes the pre-SM75 scoring path accepts, mirroring mqa.py's
# _SM70_MQA_DTYPES: pre-SM75 MMAs are fp16-only, so bf16 storage is cast.
_TSUKI_SCORING_DTYPES = (torch.float16, torch.bfloat16)

# The indexer's own head dims are 64/128/256; wider would not fit the Triton
# kernel's shared-memory budget either, so reject them here too.
_TSUKI_MAX_HEAD_DIM = 256


def _tsuki_validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {tuple(q.shape)}")


def _tsuki_validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(
            f"QSA MQA requires k [tokens, 1, head_dim], got {tuple(k.shape)}"
        )


def _tsuki_score_divisor(head_dim: int, score_scale: Optional[float]) -> float:
    """The score divisor the torch reference uses (its falsy-scale quirk too)."""
    return float(score_scale or math.sqrt(head_dim))


def tsuki_sm70_qsa_prefill_supported(q: torch.Tensor, k: torch.Tensor) -> bool:
    """Cheap host-side predicate for the cuBLAS FP16 prefill scoring path.

    True when q/k are CUDA tensors in a storage dtype the pre-SM75 MMA path
    accepts (fp16 or bf16, cast to fp16 for the HGEMMs), with matching,
    at-most-256 head dims. Never raises.
    """
    try:
        if not q.is_cuda or not k.is_cuda:
            return False
        if q.dtype not in _TSUKI_SCORING_DTYPES or k.dtype not in _TSUKI_SCORING_DTYPES:
            return False
        if q.ndim != 3 or k.ndim != 3:
            return False
        if q.shape[1] <= 0 or q.shape[2] <= 0 or k.shape[1] != 1 or k.shape[2] <= 0:
            return False
        if q.shape[2] != k.shape[2]:
            return False
        return q.shape[2] <= _TSUKI_MAX_HEAD_DIM
    except Exception:
        return False


def _tsuki_prefill_chunk_rows(rows: int, keys: int) -> int:
    """Rows per scoring chunk so the fp32 score tile stays under 64 MiB."""
    max_rows = _TSUKI_SCORE_TILE_CAP_BYTES // (keys * torch.float32.itemsize)
    return max(1, min(rows, max_rows))


def tsuki_sm70_qsa_indexer_prefill_cublas(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Packed variable-length prefill MQA scoring over cuBLAS FP16 HGEMM.

    Drop-in replacement for ``triton_sm70_mqa.triton_qsa_mqa_prefill`` (which
    drives Triton's ``_sm70_mqa_prefill_kernel``) on pre-SM75 CUDA devices.

    Returns fp32 ``[rows, keys]`` logits: row m scores key n as
    ``sum_h relu(q[m, h] . k[n]) / (score_scale or sqrt(head_dim))`` with fp32
    accumulation, and ``-inf`` outside row m's ``[row_starts[m], row_ends[m])``
    window. Rows are scored in chunks so the fp32 score tile never exceeds
    64 MiB; each head's GEMM is a cuBLAS HGEMM on fp16 operands.

    Numerical contract: cuBLAS accumulates each per-head dot product in fp32
    but returns it rounded to fp16 (the HGEMM output dtype), which this path
    then ReLUs and sums in fp32. The Triton reference instead carries fp32
    through ReLU and the head sum, so scores within one fp16 ulp of each other
    may order differently. Use ``tsuki_sm70_qsa_topk_supported()`` plus a
    bitwise comparison when exact Triton parity is required.
    """
    _tsuki_validate_q(q)
    _tsuki_validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if not q.is_cuda or not k.is_cuda:
        raise ValueError("tsuki_sm70_qsa_indexer_prefill_cublas requires CUDA tensors")
    device = q.device
    rows, heads, head_dim = q.shape
    keys = int(k.shape[0])
    if not rows or not keys:
        return torch.full(
            (rows, keys), -float("inf"), dtype=torch.float32, device=device
        )
    # Read contiguously by row in fp16, the only storage dtype pre-SM75 MMAs
    # accept; bf16 inputs are cast here exactly as the Triton kernel casts in
    # registers.
    luna_q = q.to(device=device, dtype=torch.float16).contiguous()
    luna_k = k[:, 0].to(device=device, dtype=torch.float16).contiguous()
    # [head_dim, keys] transposed view; cuBLAS consumes it through its
    # transpose flag, so no copy is made.
    moon_k_t = luna_k.t()
    # Force fp32 accumulation inside the HGEMMs (the reduced-precision default
    # would allow fp16 K-dim reduction on some cuBLAS kernels).
    tsuki_prev_reduce = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    try:
        logits = torch.empty((rows, keys), dtype=torch.float32, device=device)
        starts = row_starts.to(device=device, dtype=torch.int64)
        ends = row_ends.to(device=device, dtype=torch.int64)
        if starts.numel() != rows or ends.numel() != rows:
            raise ValueError("row_starts and row_ends must have one entry per row")
        moon_columns = torch.arange(keys, device=device, dtype=torch.int64)
        chunk_rows = _tsuki_prefill_chunk_rows(rows, keys)
        # One fp16 GEMM scratch reused by every head of every chunk: half the
        # fp32 tile size, so the per-chunk peak stays ~96 MiB at the cap.
        luna_scratch = torch.empty(
            (chunk_rows, keys), dtype=torch.float16, device=device
        )
        moon_divisor = _tsuki_score_divisor(head_dim, score_scale)
        for row_begin in range(0, rows, chunk_rows):
            row_end = min(row_begin + chunk_rows, rows)
            # The score tile is a view into the output: one <= 64 MiB fp32
            # tile per chunk, no extra copy.
            moon_tile = logits[row_begin:row_end]
            moon_tile.zero_()
            luna_q_chunk = luna_q[row_begin:row_end]
            # The final chunk may be shorter. Keep the backing allocation
            # intact and give matmul an exactly sized output view.
            scratch = luna_scratch[: row_end - row_begin]
            for head in range(heads):
                # cuBLAS HGEMM: [chunk_rows, head_dim] x [head_dim, keys].
                torch.matmul(luna_q_chunk[:, head, :], moon_k_t, out=scratch)
                scratch.relu_()
                # fp32 += fp16 (type promotion to the self dtype).
                moon_tile.add_(scratch)
            moon_tile.div_(moon_divisor)
            # Mask the window exactly like the Triton kernel: -inf outside
            # [row_starts, row_ends).
            moon_window = (moon_columns >= starts[row_begin:row_end].unsqueeze(1)) & (
                moon_columns < ends[row_begin:row_end].unsqueeze(1)
            )
            moon_tile.masked_fill_(~moon_window, -float("inf"))
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
            tsuki_prev_reduce
        )
    return logits


def tsuki_sm70_lexicographic_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    *,
    decode: bool = False,
) -> torch.Tensor:
    """Exact deterministic Top-K over fp32 score rows via CUDA JIT.

    Parameters
    ----------
    logits : CUDA fp32 ``[rows, stride]`` score matrix.
    lengths : int32 ``[rows]`` live width per row; columns at or past a row's
        length are ignored (and never selected).
    topk : 512 or 2048 indices per row.
    decode : select the decode kernel variant (one CTA per row, compact-candidate
        fast path, exact long-context fallback).

    Returns
    -------
    int32 ``[rows, topk]`` indices relative to each row's start; the winners in
    ``(score desc, index asc)`` order precede ``-1`` padding. Rows whose live
    width is at most ``topk`` return ``0..length-1`` followed by ``-1``.

    Raises
    ------
    RuntimeError when the JIT extension is unavailable (no nvcc, non-SM70
    device, build failure). Callers should gate on
    ``tsuki_sm70_qsa_topk_supported()`` and keep their fallback otherwise.
    """
    ext = _ext_or_none()
    if ext is None:
        raise RuntimeError(
            "tsuki_sm70_lexicographic_topk needs the "
            f"{_EXT_NAME} JIT extension (SM70 + nvcc required); "
            "gate on tsuki_sm70_qsa_topk_supported()"
        )
    if not logits.is_cuda or logits.dtype != torch.float32 or logits.ndim != 2:
        raise ValueError(
            "logits must be a CUDA fp32 [rows, stride] tensor, got "
            f"{logits.dtype} ndim={logits.ndim}"
        )
    if not logits.is_contiguous():
        logits = logits.contiguous()
    tsuki_lengths = lengths.to(device=logits.device, dtype=torch.int32).reshape(-1)
    if tsuki_lengths.numel() != logits.shape[0]:
        raise ValueError(
            "lengths must have one entry per logits row: "
            f"{tsuki_lengths.numel()} vs {logits.shape[0]}"
        )
    topk = int(topk)
    if topk not in _TSUKI_SUPPORTED_TOPK:
        raise ValueError(
            "tsuki_sm70_lexicographic_topk supports topk in "
            f"{_TSUKI_SUPPORTED_TOPK}, got {topk}"
        )
    fn = getattr(ext, _TOPK_DECODE_EXT_FN if decode else _TOPK_EXT_FN)
    return fn(logits, tsuki_lengths, topk)


# ---------------------------------------------------------------------------
# CUDA JIT source: tsukinokan_sm70_qsa_topk
# ---------------------------------------------------------------------------
# The host entry points are declared once here and reused verbatim as the
# pybind forward declarations *and* as the CUDA definitions, so the two sides
# can never drift apart (load_inline binds cpp_sources against cuda_sources
# byte-for-byte).
_TSUKI_CPP_SOURCES = (
    "torch::Tensor tsuki_sm70_qsa_topk_cuda("
    "torch::Tensor logits, torch::Tensor lengths, int64_t topk);\n\n"
    "torch::Tensor tsuki_sm70_qsa_topk_decode_cuda("
    "torch::Tensor logits, torch::Tensor lengths, int64_t topk);\n"
)

_TSUKI_CUDA_SOURCES = r"""
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cub/block/block_scan.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

// Tsukinokan/moon family watermark: every kernel, helper and counter below
// carries the tsuki/luna/moon naming of the Wave 2 QSA module.

constexpr int kTsukiTopkThreads = 1024;
constexpr int kTsukiTopKBins = 256;
constexpr int kTsukiLunaCandidateCapacity = 3584;

// Monotone ordering map from a float to its 32-bit key. IEEE -0.0 and +0.0
// compare equal, so keep them in the same score bucket and let the block
// index provide the deterministic tie break.
__device__ __forceinline__ uint32_t tsuki_moon_ordered_float_bits(float value) {
  if (value == 0.0f) value = 0.0f;
  const uint32_t tsuki_bits = __float_as_uint(value);
  return (tsuki_bits & 0x80000000u) ? ~tsuki_bits : (tsuki_bits | 0x80000000u);
}

template <int TopK>
struct TsukiMoonTopkShared {
  using BlockScan = cub::BlockScan<uint64_t, kTsukiTopkThreads>;

  uint32_t histogram[kTsukiTopKBins];
  typename BlockScan::TempStorage scan;
  uint32_t prefix;
  uint32_t pivot;
  uint32_t remaining;
  uint32_t greater_seen;
  uint32_t equal_seen;
  uint32_t chunk_greater_base;
  uint32_t chunk_equal_base;
};

template <int TopK>
struct TsukiLunaDecodeTopkShared {
  using BlockScan = cub::BlockScan<uint64_t, kTsukiTopkThreads>;

  // The decode fast path first selects one coarse radix bucket, then scans
  // only that bucket for the remaining bytes. Keep two buffers so compaction
  // never overwrites input indices that another warp has not consumed yet.
  uint32_t histogram[2][kTsukiTopKBins + 128];
  int32_t candidates[2][kTsukiLunaCandidateCapacity];
  typename BlockScan::TempStorage scan;
  uint32_t prefix;
  uint32_t pivot;
  uint32_t remaining;
  uint32_t remaining_ties;
  uint32_t candidate_count[2];
  uint32_t threshold_bin;
  uint32_t greater_seen;
  uint32_t equal_seen;
  uint32_t chunk_greater_base;
  uint32_t chunk_equal_base;
};

template <int TopK>
__device__ __forceinline__ void tsuki_luna_suffix_scan_histogram(
    TsukiLunaDecodeTopkShared<TopK>& shared) {
  // Eight-pass inclusive suffix scan over the 256 histogram bins, ping-
  // ponging between the two histogram buffers. After the final pass the
  // result lands in buffer 0, which tsuki_luna_choose_threshold reads.
#pragma unroll
  for (int pass = 0; pass < 8; ++pass) {
    const int distance = 1 << pass;
    const int source = pass & 1;
    if (threadIdx.x < kTsukiTopKBins) {
      uint32_t luna_value = shared.histogram[source][threadIdx.x];
      if (threadIdx.x + distance < kTsukiTopKBins) {
        luna_value += shared.histogram[source][threadIdx.x + distance];
      }
      shared.histogram[source ^ 1][threadIdx.x] = luna_value;
    }
    __syncthreads();
  }
}

template <int TopK>
__device__ __forceinline__ void tsuki_luna_choose_threshold(
    TsukiLunaDecodeTopkShared<TopK>& shared, int shift) {
  if (threadIdx.x < kTsukiTopKBins &&
      shared.histogram[0][threadIdx.x] > shared.remaining &&
      shared.histogram[0][threadIdx.x + 1] <= shared.remaining) {
    shared.threshold_bin = threadIdx.x;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t luna_bin = shared.threshold_bin;
    const uint32_t luna_greater = shared.histogram[0][luna_bin + 1];
    shared.remaining -= luna_greater;
    shared.prefix |= luna_bin << shift;
    if (shared.remaining == 0) {
      const uint32_t luna_low_mask =
          shift == 0 ? 0u : ((uint32_t{1} << shift) - 1);
      shared.pivot = shared.prefix | luna_low_mask;
      shared.remaining_ties = 0;
    } else if (shift == 0) {
      shared.pivot = shared.prefix;
      shared.remaining_ties = shared.remaining;
    }
  }
  __syncthreads();
}

// Prefill/exact variant: select the exact k-th score with four byte-wide
// radix passes, then compact in increasing index order. A packed 64-bit scan
// tracks counts of greater and pivot-equal scores at once; every greater
// score is selected and only the first `remaining` pivot ties are admitted,
// preserving the exact lower-index tie break and QSA's canonical order.
template <int TopK>
__device__ __forceinline__ void tsuki_moon_exact_topk_body(
    const float* __restrict__ logits, const int32_t* __restrict__ lengths,
    int32_t* __restrict__ output, uint32_t num_rows, uint32_t columns,
    uint32_t stride, TsukiMoonTopkShared<TopK>& shared) {
  const uint32_t tsuki_row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  if (tsuki_row >= num_rows) return;

  const int32_t tsuki_raw_length = lengths[tsuki_row];
  const uint32_t luna_length =
      tsuki_raw_length > 0 ? min(static_cast<uint32_t>(tsuki_raw_length), columns) : 0;
  const float* tsuki_row_logits =
      logits + static_cast<uint64_t>(tsuki_row) * stride;
  int32_t* tsuki_row_output = output + static_cast<uint64_t>(tsuki_row) * TopK;

  if (luna_length <= static_cast<uint32_t>(TopK)) {
    for (uint32_t luna_index = tx; luna_index < TopK;
         luna_index += kTsukiTopkThreads) {
      tsuki_row_output[luna_index] =
          luna_index < luna_length ? static_cast<int32_t>(luna_index) : -1;
    }
    return;
  }

  if (tx == 0) {
    shared.prefix = 0;
    shared.remaining = TopK;
  }
  __syncthreads();

  // Select the exact k-th score with four byte-wide radix passes. Only the
  // score pivot is selected: the final increasing-index compaction admits
  // exactly `remaining` values from the pivot bucket, which is the exact
  // lower-index tie break.
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    for (uint32_t luna_bin = tx; luna_bin < kTsukiTopKBins;
         luna_bin += kTsukiTopkThreads) {
      shared.histogram[luna_bin] = 0;
    }
    __syncthreads();

    const int tsuki_shift = 24 - pass * 8;
    const uint32_t luna_prefix = shared.prefix;
    const uint32_t moon_prefix_mask =
        pass == 0 ? 0 : (~uint32_t{0} << (tsuki_shift + 8));
    for (uint32_t luna_index = tx; luna_index < luna_length;
         luna_index += kTsukiTopkThreads) {
      const uint32_t moon_key =
          tsuki_moon_ordered_float_bits(tsuki_row_logits[luna_index]);
      if ((moon_key & moon_prefix_mask) == luna_prefix) {
        atomicAdd(&shared.histogram[(moon_key >> tsuki_shift) & 0xffu], 1u);
      }
    }
    __syncthreads();

    if (tx == 0) {
      uint32_t moon_remaining = shared.remaining;
      for (int bin = kTsukiTopKBins - 1; bin >= 0; --bin) {
        const uint32_t moon_count = shared.histogram[bin];
        if (moon_remaining > moon_count) {
          moon_remaining -= moon_count;
        } else {
          shared.prefix |= static_cast<uint32_t>(bin) << tsuki_shift;
          shared.remaining = moon_remaining;
          break;
        }
      }
    }
    __syncthreads();
  }

  if (tx == 0) {
    shared.pivot = shared.prefix;
    shared.greater_seen = 0;
    shared.equal_seen = 0;
  }
  __syncthreads();

  // Emit in original index order, matching QSA's canonical accumulation
  // order. A packed 64-bit scan tracks greater and pivot-equal counts.
  using BlockScan = typename TsukiMoonTopkShared<TopK>::BlockScan;
  for (uint32_t luna_base = 0; luna_base < luna_length;
       luna_base += kTsukiTopkThreads) {
    const uint32_t tsuki_index = luna_base + tx;
    const uint32_t moon_key = tsuki_index < luna_length
        ? tsuki_moon_ordered_float_bits(tsuki_row_logits[tsuki_index])
        : 0;
    const uint32_t luna_greater =
        tsuki_index < luna_length && moon_key > shared.pivot ? 1u : 0u;
    const uint32_t luna_equal =
        tsuki_index < luna_length && moon_key == shared.pivot ? 1u : 0u;
    const uint64_t moon_counts =
        (static_cast<uint64_t>(luna_greater) << 32) | luna_equal;
    uint64_t luna_prefix_counts = 0;
    uint64_t moon_aggregate_counts = 0;
    BlockScan(shared.scan)
        .ExclusiveSum(moon_counts, luna_prefix_counts, moon_aggregate_counts);
    __syncthreads();
    if (tx == 0) {
      shared.chunk_greater_base = shared.greater_seen;
      shared.chunk_equal_base = shared.equal_seen;
      shared.greater_seen += static_cast<uint32_t>(moon_aggregate_counts >> 32);
      shared.equal_seen += static_cast<uint32_t>(moon_aggregate_counts);
    }
    __syncthreads();
    const uint32_t tsuki_greater_before =
        shared.chunk_greater_base + static_cast<uint32_t>(luna_prefix_counts >> 32);
    const uint32_t luna_equal_before =
        shared.chunk_equal_base + static_cast<uint32_t>(luna_prefix_counts);
    const bool moon_selected =
        luna_greater > 0 || (luna_equal > 0 && luna_equal_before < shared.remaining);
    if (moon_selected) {
      const uint32_t tsuki_offset =
          tsuki_greater_before + min(luna_equal_before, shared.remaining);
      tsuki_row_output[tsuki_offset] = static_cast<int32_t>(tsuki_index);
    }
    __syncthreads();
  }
}

// Decode variant: one CTA per row. A monotone coarse key narrows the
// candidate set without rounding the scores used for the final selection;
// signed zero retains the existing tie contract. Rows longer than the
// candidate capacity keep the original exact four-pass algorithm.
template <int TopK>
__device__ __forceinline__ void tsuki_luna_decode_topk_body(
    const float* __restrict__ logits, const int32_t* __restrict__ lengths,
    int32_t* __restrict__ output, uint32_t columns,
    TsukiLunaDecodeTopkShared<TopK>& shared) {
  const uint32_t tx = threadIdx.x;
  const int32_t tsuki_raw_length = lengths[0];
  const uint32_t luna_length =
      tsuki_raw_length > 0 ? min(static_cast<uint32_t>(tsuki_raw_length), columns) : 0;

  if (luna_length <= static_cast<uint32_t>(TopK)) {
    for (uint32_t luna_index = tx; luna_index < TopK;
         luna_index += kTsukiTopkThreads) {
      output[luna_index] = luna_index < luna_length ? static_cast<int32_t>(luna_index) : -1;
    }
    return;
  }

  if (tx == 0) {
    shared.prefix = 0;
    shared.remaining = TopK;
    shared.remaining_ties = 0;
    shared.candidate_count[0] = 0;
  }
  __syncthreads();

  if (luna_length > kTsukiLunaCandidateCapacity) {
    // Preserve the original exact four-pass algorithm for long contexts,
    // without a host synchronization or a second kernel launch.
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      for (uint32_t luna_bin = tx; luna_bin < kTsukiTopKBins;
           luna_bin += kTsukiTopkThreads) {
        shared.histogram[0][luna_bin] = 0;
      }
      __syncthreads();

      const int tsuki_shift = 24 - pass * 8;
      const uint32_t luna_prefix = shared.prefix;
      const uint32_t moon_prefix_mask =
          pass == 0 ? 0 : (~uint32_t{0} << (tsuki_shift + 8));
      for (uint32_t luna_index = tx; luna_index < luna_length;
           luna_index += kTsukiTopkThreads) {
        const uint32_t moon_key = tsuki_moon_ordered_float_bits(logits[luna_index]);
        if ((moon_key & moon_prefix_mask) == luna_prefix) {
          atomicAdd(&shared.histogram[0][(moon_key >> tsuki_shift) & 0xffu], 1u);
        }
      }
      __syncthreads();

      if (tx == 0) {
        uint32_t moon_remaining = shared.remaining;
        for (int bin = kTsukiTopKBins - 1; bin >= 0; --bin) {
          const uint32_t moon_count = shared.histogram[0][bin];
          if (moon_remaining > moon_count) {
            moon_remaining -= moon_count;
          } else {
            shared.prefix |= static_cast<uint32_t>(bin) << tsuki_shift;
            shared.remaining = moon_remaining;
            break;
          }
        }
      }
      __syncthreads();
    }
    if (tx == 0) {
      shared.pivot = shared.prefix;
      shared.remaining_ties = shared.remaining;
    }
    __syncthreads();
  } else {
    // Coarse pass over the complete score row.
    if (tx < kTsukiTopKBins + 1) shared.histogram[0][tx] = 0;
    __syncthreads();
    for (uint32_t luna_index = tx; luna_index < luna_length;
         luna_index += kTsukiTopkThreads) {
      const uint32_t moon_key = tsuki_moon_ordered_float_bits(logits[luna_index]);
      atomicAdd(&shared.histogram[0][moon_key >> 24], 1u);
    }
    __syncthreads();
    tsuki_luna_suffix_scan_histogram<TopK>(shared);
    tsuki_luna_choose_threshold<TopK>(shared, 24);

    if (shared.remaining != 0) {
      if (tx < kTsukiTopKBins + 1) shared.histogram[0][tx] = 0;
      __syncthreads();
      for (uint32_t luna_index = tx; luna_index < luna_length;
           luna_index += kTsukiTopkThreads) {
        const uint32_t moon_key = tsuki_moon_ordered_float_bits(logits[luna_index]);
        if ((moon_key & 0xff000000u) == shared.prefix) {
          const uint32_t luna_position =
              atomicAdd(&shared.candidate_count[0], 1u);
          shared.candidates[0][luna_position] = static_cast<int32_t>(luna_index);
          atomicAdd(&shared.histogram[0][(moon_key >> 16) & 0xffu], 1u);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int radix_pass = 0; radix_pass < 3; ++radix_pass) {
      if (shared.remaining == 0) break;
      const int tsuki_shift = 16 - radix_pass * 8;
      tsuki_luna_suffix_scan_histogram<TopK>(shared);
      tsuki_luna_choose_threshold<TopK>(shared, tsuki_shift);
      if (shared.remaining == 0 || tsuki_shift == 0) break;

      const int source = radix_pass & 1;
      const int target = source ^ 1;
      if (tx == 0) shared.candidate_count[target] = 0;
      if (tx < kTsukiTopKBins + 1) shared.histogram[0][tx] = 0;
      __syncthreads();
      const uint32_t luna_count = shared.candidate_count[source];
      const uint32_t moon_prefix_mask = ~uint32_t{0} << tsuki_shift;
      const int moon_next_shift = tsuki_shift - 8;
      for (uint32_t luna_item = tx; luna_item < luna_count;
           luna_item += kTsukiTopkThreads) {
        const int32_t tsuki_index = shared.candidates[source][luna_item];
        const uint32_t moon_key = tsuki_moon_ordered_float_bits(logits[tsuki_index]);
        if ((moon_key & moon_prefix_mask) == shared.prefix) {
          const uint32_t luna_position =
              atomicAdd(&shared.candidate_count[target], 1u);
          shared.candidates[target][luna_position] = tsuki_index;
          atomicAdd(&shared.histogram[0][(moon_key >> moon_next_shift) & 0xffu], 1u);
        }
      }
      __syncthreads();
    }
  }

  if (tx == 0) {
    shared.greater_seen = 0;
    shared.equal_seen = 0;
  }
  __syncthreads();

  // Emit in original index order, matching QSA's canonical accumulation
  // order. The packed 64-bit scan admits exactly `remaining_ties` pivot ties.
  using BlockScan = typename TsukiLunaDecodeTopkShared<TopK>::BlockScan;
  for (uint32_t luna_base = 0; luna_base < luna_length;
       luna_base += kTsukiTopkThreads) {
    const uint32_t tsuki_index = luna_base + tx;
    const uint32_t moon_key = tsuki_index < luna_length
        ? tsuki_moon_ordered_float_bits(logits[tsuki_index])
        : 0;
    const uint32_t luna_greater =
        tsuki_index < luna_length && moon_key > shared.pivot ? 1u : 0u;
    const uint32_t luna_equal =
        tsuki_index < luna_length && moon_key == shared.pivot ? 1u : 0u;
    const uint64_t moon_counts =
        (static_cast<uint64_t>(luna_greater) << 32) | luna_equal;
    uint64_t luna_prefix_counts = 0;
    uint64_t moon_aggregate_counts = 0;
    BlockScan(shared.scan)
        .ExclusiveSum(moon_counts, luna_prefix_counts, moon_aggregate_counts);
    __syncthreads();
    if (tx == 0) {
      shared.chunk_greater_base = shared.greater_seen;
      shared.chunk_equal_base = shared.equal_seen;
      shared.greater_seen += static_cast<uint32_t>(moon_aggregate_counts >> 32);
      shared.equal_seen += static_cast<uint32_t>(moon_aggregate_counts);
    }
    __syncthreads();
    const uint32_t tsuki_greater_before =
        shared.chunk_greater_base + static_cast<uint32_t>(luna_prefix_counts >> 32);
    const uint32_t luna_equal_before =
        shared.chunk_equal_base + static_cast<uint32_t>(luna_prefix_counts);
    const bool moon_selected =
        luna_greater > 0 || (luna_equal > 0 && luna_equal_before < shared.remaining_ties);
    if (moon_selected) {
      const uint32_t tsuki_offset =
          tsuki_greater_before + min(luna_equal_before, shared.remaining_ties);
      output[tsuki_offset] = static_cast<int32_t>(tsuki_index);
    }
    __syncthreads();
  }
}

template <int TopK>
__global__ __launch_bounds__(kTsukiTopkThreads)
void tsukinokan_sm70_qsa_topk(
    const float* logits, const int32_t* lengths, int32_t* output,
    uint32_t rows, uint32_t columns, uint32_t stride) {
  __shared__ TsukiMoonTopkShared<TopK> shared;
  tsuki_moon_exact_topk_body<TopK>(
      logits, lengths, output, rows, columns, stride, shared);
}

template <int TopK>
__global__ __launch_bounds__(kTsukiTopkThreads)
void tsukinokan_sm70_qsa_topk_decode(
    const float* logits, const int32_t* lengths, int32_t* output,
    uint32_t columns, uint32_t stride) {
  __shared__ TsukiLunaDecodeTopkShared<TopK> shared;
  const uint32_t tsuki_row = blockIdx.x;
  tsuki_luna_decode_topk_body<TopK>(
      logits + static_cast<uint64_t>(tsuki_row) * stride, lengths + tsuki_row,
      output + static_cast<uint64_t>(tsuki_row) * TopK, columns, shared);
}

template <int TopK>
void tsuki_moon_launch_topk(const float* tsuki_logits,
                            const int32_t* tsuki_lengths, int32_t* tsuki_output,
                            uint32_t tsuki_rows, uint32_t tsuki_columns,
                            uint32_t tsuki_stride, cudaStream_t tsuki_stream) {
  tsukinokan_sm70_qsa_topk<TopK>
      <<<tsuki_rows, kTsukiTopkThreads, 0, tsuki_stream>>>(
          tsuki_logits, tsuki_lengths, tsuki_output, tsuki_rows, tsuki_columns,
          tsuki_stride);
}

template <int TopK>
void tsuki_moon_launch_decode_topk(const float* tsuki_logits,
                                  const int32_t* tsuki_lengths,
                                  int32_t* tsuki_output, uint32_t tsuki_rows,
                                  uint32_t tsuki_columns, uint32_t tsuki_stride,
                                  cudaStream_t tsuki_stream) {
  tsukinokan_sm70_qsa_topk_decode<TopK>
      <<<tsuki_rows, kTsukiTopkThreads, 0, tsuki_stream>>>(
          tsuki_logits, tsuki_lengths, tsuki_output, tsuki_columns,
          tsuki_stride);
}

}  // namespace

void tsuki_check_topk_inputs(const torch::Tensor& logits,
                             const torch::Tensor& lengths, int64_t topk) {
  TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
  TORCH_CHECK(
      logits.dim() == 2 && logits.dtype() == torch::kFloat32,
      "logits must be a 2-D fp32 tensor");
  TORCH_CHECK(
      logits.stride(1) == 1, "logits must be contiguous in the column axis");
  TORCH_CHECK(
      lengths.is_cuda() && lengths.dtype() == torch::kInt32 &&
          lengths.dim() == 1,
      "lengths must be a 1-D int32 CUDA tensor");
  TORCH_CHECK(
      lengths.size(0) == logits.size(0),
      "lengths must have one entry per logits row");
  TORCH_CHECK(topk == 512 || topk == 2048, "topk must be 512 or 2048");
}

torch::Tensor tsuki_sm70_qsa_topk_cuda(torch::Tensor logits,
                                       torch::Tensor lengths, int64_t topk) {
  tsuki_check_topk_inputs(logits, lengths, topk);
  const int64_t tsuki_rows = logits.size(0);
  auto output =
      torch::empty({tsuki_rows, topk}, logits.options().dtype(torch::kInt32));
  if (tsuki_rows == 0) return output;
  const float* tsuki_logits = logits.data_ptr<float>();
  const int32_t* tsuki_lengths = lengths.data_ptr<int32_t>();
  int32_t* tsuki_output = output.data_ptr<int32_t>();
  cudaStream_t tsuki_stream = at::cuda::getCurrentCUDAStream();
  const uint32_t luna_columns = static_cast<uint32_t>(logits.size(1));
  const uint32_t luna_stride = static_cast<uint32_t>(logits.stride(0));
  if (topk == 512) {
    tsuki_moon_launch_topk<512>(tsuki_logits, tsuki_lengths, tsuki_output,
                                static_cast<uint32_t>(tsuki_rows), luna_columns,
                                luna_stride, tsuki_stream);
  } else {
    tsuki_moon_launch_topk<2048>(tsuki_logits, tsuki_lengths, tsuki_output,
                                 static_cast<uint32_t>(tsuki_rows),
                                 luna_columns, luna_stride, tsuki_stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor tsuki_sm70_qsa_topk_decode_cuda(torch::Tensor logits,
                                              torch::Tensor lengths,
                                              int64_t topk) {
  tsuki_check_topk_inputs(logits, lengths, topk);
  const int64_t tsuki_rows = logits.size(0);
  auto output =
      torch::empty({tsuki_rows, topk}, logits.options().dtype(torch::kInt32));
  if (tsuki_rows == 0) return output;
  const float* tsuki_logits = logits.data_ptr<float>();
  const int32_t* tsuki_lengths = lengths.data_ptr<int32_t>();
  int32_t* tsuki_output = output.data_ptr<int32_t>();
  cudaStream_t tsuki_stream = at::cuda::getCurrentCUDAStream();
  const uint32_t luna_columns = static_cast<uint32_t>(logits.size(1));
  const uint32_t luna_stride = static_cast<uint32_t>(logits.stride(0));
  if (topk == 512) {
    tsuki_moon_launch_decode_topk<512>(
        tsuki_logits, tsuki_lengths, tsuki_output,
        static_cast<uint32_t>(tsuki_rows), luna_columns, luna_stride,
        tsuki_stream);
  } else {
    tsuki_moon_launch_decode_topk<2048>(
        tsuki_logits, tsuki_lengths, tsuki_output,
        static_cast<uint32_t>(tsuki_rows), luna_columns, luna_stride,
        tsuki_stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
"""


# ---------------------------------------------------------------------------
# Lazy JIT build machinery (mirrors the Wave 1 SM70 extensions)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _tsuki_nvcc_available() -> bool:
    """True when an nvcc binary is on PATH. Cached; never raises."""
    return shutil.which("nvcc") is not None


@functools.lru_cache(maxsize=8)
def _tsuki_is_sm70_device_index(index: int) -> bool:
    """True when CUDA device *index* reports compute capability 7.0 (V100)."""
    try:
        major, minor = torch.cuda.get_device_capability(index)
    except Exception:
        return False
    return major == 7 and minor == 0


def _tsuki_is_sm70_device(device) -> bool:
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
        return _tsuki_is_sm70_device_index(index)
    except Exception:
        return False


def _tsuki_any_sm70_device() -> bool:
    try:
        return any(_tsuki_is_sm70_device_index(i) for i in range(torch.cuda.device_count()))
    except Exception:
        return False


def _tsuki_is_stream_capturing() -> bool:
    """True while a CUDA Graph capture is in progress on the current stream."""
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


# Module-global handle set only on a successful build. It lets the hot path
# skip even calling into the cached builder while a CUDA Graph is capturing
# (compiling inside a capture would poison it). None = not built (yet).
_tsuki_loaded_ext = None


@functools.lru_cache(maxsize=1)
@contextlib.contextmanager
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


def _tsuki_build_ext():
    """Compile (once) and return the Wave 2 QSA extension, or None.

    None is returned -- never an exception -- when nvcc is missing, the build
    fails, HIP is active, CUDA is unavailable, or no visible device is SM70,
    so every caller keeps its Triton / torch fallback unchanged.
    """
    global _tsuki_loaded_ext
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if not _tsuki_nvcc_available():
        return None
    if not _tsuki_any_sm70_device():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with _tsuki_jit_build_lock(_EXT_NAME):
            ext = load_inline(
                name=_EXT_NAME,
                cpp_sources=_TSUKI_CPP_SOURCES,
                cuda_sources=_TSUKI_CUDA_SOURCES,
                functions=[_TOPK_EXT_FN, _TOPK_DECODE_EXT_FN],
                extra_cuda_cflags=["-O3", "-arch=sm_70"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception:
        return None
    _tsuki_loaded_ext = ext
    return ext


def _ext_or_none():
    if _tsuki_loaded_ext is not None:
        return _tsuki_loaded_ext
    if _tsuki_is_stream_capturing():
        # Never start (or resume) a build inside a graph capture; the caller
        # just keeps its fallback path for this capture.
        return None
    return _tsuki_build_ext()


def tsuki_sm70_qsa_topk_supported() -> bool:
    """True when the Wave 2 lexicographic Top-K JIT path is available.

    False (never raises) when CUDA is unavailable, HIP is active, nvcc is
    missing, no visible device is SM70, or the JIT build fails. While a CUDA
    Graph capture is in flight this reports availability without starting a
    build.
    """
    return _ext_or_none() is not None


def _warmup_tsuki_qsa_topk_and_hgemm(ext) -> None:
    """One-shot launch of both Top-K variants plus a tiny cuBLAS HGEMM.

    Covers the early-exit, radix-select, decode compact and decode
    long-context-fallback paths. Runs only outside CUDA graph capture so
    neither lazy CUDA module loading nor cuBLAS handle/workspace
    initialization can hit a later capture.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    tsuki_logits = torch.zeros((4, 4096), dtype=torch.float32, device=device)
    tsuki_lengths = torch.tensor(
        [100, 2049, 3000, 4000], dtype=torch.int32, device=device
    )
    for tsuki_topk in _TSUKI_SUPPORTED_TOPK:
        getattr(ext, _TOPK_EXT_FN)(tsuki_logits, tsuki_lengths, tsuki_topk)
        getattr(ext, _TOPK_DECODE_EXT_FN)(tsuki_logits, tsuki_lengths, tsuki_topk)
    # One tiny cuBLAS HGEMM on the scoring operands' dtype.
    torch.nn.functional.linear(
        torch.zeros((2, 64), dtype=torch.float16, device=device),
        torch.zeros((64, 64), dtype=torch.float16, device=device),
    )


def warmup_tsuki_sm70_qsa_prefill() -> bool:
    """Warm up and cache the Wave 2 QSA extension outside graph capture.

    Also launches both Top-K variants once and one tiny cuBLAS HGEMM (when
    not capturing) so graph capture never hits lazy CUDA module loading,
    cuBLAS handle/workspace initialization, or a first JIT kernel launch.
    Returns whether the extension is available; warmup itself is best-effort.
    """
    ext = _ext_or_none()
    if ext is None:
        return False
    if _tsuki_is_stream_capturing():
        # Extension already cached and a capture is in flight: report
        # availability without launching anything into the capture.
        return True
    try:
        _warmup_tsuki_qsa_topk_and_hgemm(ext)
    except Exception:
        pass  # Warmup is best-effort; callers keep their fallback paths.
    return True


__all__ = [
    "tsuki_sm70_qsa_indexer_prefill_cublas",
    "tsuki_sm70_lexicographic_topk",
    "tsuki_sm70_qsa_prefill_supported",
    "tsuki_sm70_qsa_topk_supported",
    "warmup_tsuki_sm70_qsa_prefill",
]
