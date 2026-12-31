# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Weight-free MQA scoring for pre-SM75 CUDA devices.

TileLang's JIT path is only built and validated on SM75+, so on Volta the shared
dispatchers in ``mqa.py`` fell back to the torch references, which materialize
every score before reducing the head axis: decode gathers a
``[batch, tokens, head_dim]`` copy of the paged cache and prefill einsums a
``[rows, keys, heads]`` fp32 tensor. Both scale past the decode CUDA-graph
capture pool (a 4.00 GiB allocation at ``bs=32``) and the prefill logits budget.

These Triton kernels hold exactly one fp32 score tile per CTA in registers, so
the fp32 logits the top-k consumes stay the only large buffer, and neither
kernel reads a device-resident length on the host: the grids come from shapes
alone, which keeps both capture-safe.

The contracts are the torch reference's in ``mqa.py``:

* prefill: fp32 ``[rows, keys]`` with ``-inf`` outside every row's
  ``[row_starts, row_ends)`` window;
* decode: fp32 ``[batch, max_model_len]`` with ``-inf`` at or after each row's
  context length and past the page table.

Both score ``sum_h relu(q[m, h] . k[n]) / scale`` with fp32 accumulation, so
zero-padded MMA heads and dims are exact no-ops (``relu(0) == 0``). Pre-SM75
MMAs are fp16-only -- Volta has no bf16 MMA -- so each kernel converts its
operands in registers and never copies the key cache.
"""

import math
from typing import Optional

import torch
import triton
import triton.language as tl

# Pre-SM75 MMAs want at least sixteen rows, columns and accumulation depth.
_MMA_ALIGNMENT = 16

# Key-tile width shared by both kernels. The fp32 score tile is the only
# per-CTA state that scales with it: 8 KB of registers at four warps, which
# leaves V100's 96 KB of shared memory for the key tile prefill reuses across
# heads and for the transpose the MMA needs.
BLOCK_N = 64

# Prefill row tile: sixteen is the MMA minimum, thirty-two halves the key-tile
# loads per scored element while keeping that accumulator at 8 KB.
PREFILL_BLOCK_M = 32

# A padded 256-wide head dim puts a 32 KB key tile plus its transpose in shared
# memory; wider than that and the prefill tile no longer fits on V100. The
# indexer's own head dims are 64/128/256.
MAX_HEAD_DIM = 256

# Both kernels tile one CTA per four warps.
_NUM_WARPS = 4


def _mma_width(width: int) -> int:
    """The MMA tile width for ``width``: a power of two, at least sixteen."""
    return max(_MMA_ALIGNMENT, triton.next_power_of_2(int(width)))


def _score_divisor(head_dim: int, score_scale: Optional[float]) -> float:
    """The score divisor the torch reference uses (its falsy-scale quirk too)."""
    return float(score_scale or math.sqrt(head_dim))


@triton.jit
def _sm70_mqa_decode_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    context_lens_ptr,
    logits_ptr,
    scale,
    scored_tokens,
    min_scored_len,
    num_pages,
    q_row: tl.constexpr,
    q_head: tl.constexpr,
    q_dim: tl.constexpr,
    cache_page: tl.constexpr,
    cache_offset: tl.constexpr,
    cache_dim: tl.constexpr,
    table_row: tl.constexpr,
    table_page: tl.constexpr,
    logits_row: tl.constexpr,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    pad_heads: tl.constexpr,
    pad_dim: tl.constexpr,
    page_size: tl.constexpr,
    block_n: tl.constexpr,
):
    """Score a disjoint, grid-strided set of compressed tiles per row."""
    row = tl.program_id(0)
    first = tl.program_id(1) * block_n
    length = tl.load(context_lens_ptr + row)
    # Ragged top-k takes every block in short rows without reading logits.
    # Keep the comparison on-device so a graph replay can change row lengths.
    limit = tl.where(length > min_scored_len, tl.minimum(length, scored_tokens), 0)
    if first < limit:
        dims = tl.arange(0, pad_dim)
        head = tl.arange(0, pad_heads)
        # One head-major query tile per row stays in registers for the whole CTA.
        q = tl.load(
            q_ptr + row * q_row + head[:, None] * q_head + dims[None, :] * q_dim,
            (head[:, None] < heads) & (dims[None, :] < head_dim),
            0.0,
        ).to(tl.float16)
        while first < limit:
            tokens = first + tl.arange(0, block_n)
            scored = tokens < limit
            # A compressed page is one table column, so the block's column is its
            # token index divided by the compressed page size.
            page = tl.load(
                page_table_ptr + row * table_row + (tokens // page_size) * table_page,
                scored,
                0,
            )
            # Clamp to the cache rather than trusting the table: a stale entry must
            # not read past its end. In-range tables keep the page they asked for,
            # and a negative one reads page zero exactly as the reference's
            # clamp_min(0) gather does.
            page = tl.minimum(tl.maximum(page, 0), num_pages - 1).to(tl.int64)
            keys = tl.load(
                k_cache_ptr
                + page[:, None] * cache_page
                + (tokens % page_size)[:, None] * cache_offset
                + dims[None, :] * cache_dim,
                scored[:, None] & (dims[None, :] < head_dim),
                0.0,
            ).to(tl.float16)
            scores = tl.maximum(tl.dot(q, tl.trans(keys)), 0.0)
            tl.store(
                logits_ptr + row * logits_row + tokens,
                tl.sum(scores, axis=0) / scale,
                scored,
            )
            first += tl.num_programs(1) * block_n


def triton_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
) -> torch.Tensor:
    """Paged decode MQA over a ``[pages, page_size, 1, head_dim]`` cache.

    With ``min_scored_len`` > 0 the caller promises (as the TileLang path's
    caller does) that rows at or below it and every column past a row's length
    are unread, so the logits are left uninitialized instead of paying for a
    ``[batch, max_model_len]`` fill on the capture path.
    """
    batch, heads, head_dim = q.shape
    max_model_len = int(max_model_len)
    if min_scored_len > 0:
        logits = torch.empty(
            (batch, max_model_len), dtype=torch.float32, device=q.device
        )
    else:
        logits = torch.full(
            (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
        )
    page_size = int(k_cache.shape[1])
    # The page table bounds what can be scored; the columns past it stay -inf.
    max_scored_tokens = min(int(page_table.shape[1]) * page_size, max_model_len)
    if not batch or not max_scored_tokens or not k_cache.shape[0]:
        return logits
    # Both index tensors are addressed by stride, so take the strides from the
    # tensors actually passed: an int64 page table becomes a contiguous copy here.
    table = page_table.to(device=q.device, dtype=torch.int32).contiguous()
    lengths = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    # The captured width can exceed 260k compressed tokens even for a short
    # prompt. Bound idle CTAs but keep enough parallel tiles for one long row.
    block_n = 32 if head_dim == 128 and heads <= 4 else BLOCK_N
    tiles = min(triton.cdiv(max_scored_tokens, block_n), max(256, 1024 // batch))
    _sm70_mqa_decode_kernel[(batch, tiles)](
        q,
        k_cache,
        table,
        lengths,
        logits,
        _score_divisor(head_dim, score_scale),
        max_scored_tokens,
        min_scored_len,
        k_cache.shape[0],
        q_row=q.stride(0),
        q_head=q.stride(1),
        q_dim=q.stride(2),
        cache_page=k_cache.stride(0),
        cache_offset=k_cache.stride(1),
        cache_dim=k_cache.stride(3),
        table_row=table.stride(0),
        table_page=table.stride(1),
        logits_row=logits.stride(0),
        heads=heads,
        head_dim=head_dim,
        pad_heads=_mma_width(heads),
        pad_dim=_mma_width(head_dim),
        page_size=page_size,
        block_n=block_n,
        num_warps=_NUM_WARPS,
    )
    return logits


@triton.jit(do_not_specialize=["rows", "keys", "logits_row"])
def _sm70_mqa_prefill_kernel(
    q_ptr,
    k_ptr,
    logits_ptr,
    row_starts_ptr,
    row_ends_ptr,
    scale,
    rows,
    keys,
    q_row: tl.constexpr,
    q_head: tl.constexpr,
    q_dim: tl.constexpr,
    k_row: tl.constexpr,
    k_dim: tl.constexpr,
    logits_row,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    pad_dim: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
):
    """Score one ``block_m`` by ``block_n`` tile of the packed logits matrix.

    The head axis is reduced per head instead of being tiled into the MMA: the
    key tile is loaded once and reused, and only the fp32 ``[block_m, block_n]``
    accumulator is live across the loop, which is what keeps a 96 KB shared
    memory device and a ``[rows, keys, heads]``-free score path together.
    """
    query_rows = tl.program_id(0) * block_m + tl.arange(0, block_m)
    tokens = tl.program_id(1) * block_n + tl.arange(0, block_n)
    dims = tl.arange(0, pad_dim)
    in_rows = query_rows < rows
    in_keys = tokens < keys
    starts = tl.load(row_starts_ptr + query_rows, in_rows, 0)
    ends = tl.load(row_ends_ptr + query_rows, in_rows, 0)
    keys_tile = tl.load(
        k_ptr + tokens.to(tl.int64)[:, None] * k_row + dims[None, :] * k_dim,
        in_keys[:, None] & (dims[None, :] < head_dim),
        0.0,
    ).to(tl.float16)
    scores = tl.zeros((block_m, block_n), dtype=tl.float32)
    for head in tl.static_range(heads):
        q = tl.load(
            q_ptr
            + query_rows[:, None] * q_row
            + head * q_head
            + dims[None, :] * q_dim,
            in_rows[:, None] & (dims[None, :] < head_dim),
            0.0,
        ).to(tl.float16)
        scores += tl.maximum(tl.dot(q, tl.trans(keys_tile)), 0.0)
    valid = (
        in_rows[:, None]
        & (tokens[None, :] >= starts[:, None])
        & (tokens[None, :] < ends[:, None])
    )
    tl.store(
        logits_ptr + query_rows.to(tl.int64)[:, None] * logits_row + tokens[None, :],
        tl.where(valid, scores / scale, float("-inf")),
        in_rows[:, None] & in_keys[None, :],
    )


def triton_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Packed variable-length prefill MQA: fp32 ``[rows, keys]`` logits."""
    rows, heads, head_dim = q.shape
    keys = int(k.shape[0])
    if not rows or not keys:
        return torch.full(
            (rows, keys), -float("inf"), dtype=torch.float32, device=q.device
        )
    logits = torch.empty((rows, keys), dtype=torch.float32, device=q.device)
    # Read contiguously by row, so a strided or int64 view cannot be mis-indexed.
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    _sm70_mqa_prefill_kernel[
        (triton.cdiv(rows, PREFILL_BLOCK_M), triton.cdiv(keys, BLOCK_N))
    ](
        q,
        k,
        logits,
        starts,
        ends,
        _score_divisor(head_dim, score_scale),
        rows,
        keys,
        q_row=q.stride(0),
        q_head=q.stride(1),
        q_dim=q.stride(2),
        k_row=k.stride(0),
        k_dim=k.stride(2),
        logits_row=logits.stride(0),
        heads=heads,
        head_dim=head_dim,
        pad_dim=_mma_width(head_dim),
        block_m=PREFILL_BLOCK_M,
        block_n=BLOCK_N,
        num_warps=_NUM_WARPS,
    )
    return logits


def triton_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Request-relative prefill MQA: fp32 ``[rows, width]`` logits.

    ``out[r, j]`` is row r's score for key ``row_starts[r] + j`` for ``j`` below
    the row's length and -inf above it. Scoring stays in the packed kernel: a
    relative column is row-local, so a CTA cannot share one key tile across rows
    the way the packed layout does, and gathering each row's own window is what
    removes the einsum's ``[rows, keys, heads]`` workspace.
    """
    rows = int(q.shape[0])
    keys = int(k.shape[0])
    width = max(int(width), 1)
    if not rows or not keys:
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )
    full = triton_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    starts = row_starts.to(device=q.device, dtype=torch.long).reshape(-1, 1)
    ends = row_ends.to(device=q.device, dtype=torch.long).reshape(-1, 1)
    columns = starts + torch.arange(width, device=q.device)
    gathered = full.gather(1, columns.clamp(max=keys - 1))
    return gathered.masked_fill(columns >= ends, -float("inf"))


__all__ = [
    "MAX_HEAD_DIM",
    "triton_qsa_mqa_decode",
    "triton_qsa_mqa_prefill",
    "triton_qsa_mqa_prefill_relative",
]
