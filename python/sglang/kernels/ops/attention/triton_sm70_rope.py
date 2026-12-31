# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Triton JIT RoPE kernel for pre-Turing (sm70 and older) CUDA devices.

sgl_kernel's fused rope kernels are built with
``-gencode=arch=compute_70,code=sm_70`` and fail under CUDA 13.0 nvcc, so
``RotaryEmbedding`` needs an alternative path on devices below sm_75. This
module provides a single-launch, CUDA-graph-safe Triton kernel that replaces
the ``torch.compile``-wrapped native path: rotary embeddings are applied
in-place on query and key with one kernel launch, zero nvcc and zero
torch.compile overhead.

Layout contract (mirrors ``sglang.srt.layers.rotary_embedding``):

- ``query`` / ``key``: ``(num_tokens, num_heads, head_size)``, rotated
  in-place; entries beyond ``rotary_dim`` are left untouched.
- ``cos_sin_cache``: ``(max_pos, rotary_dim)`` in fp32; the first
  ``rotary_dim // 2`` entries of each row are ``cos``, the second half is
  ``sin``.
- ``head_size >= rotary_dim``; ``rotary_dim`` is even.
- ``is_neox_style=True``: half-split pairs ``(i, i + rotary_dim // 2)``.
  ``is_neox_style=False``: interleaved (GPT-J style) pairs ``(2i, 2i + 1)``.
- Rotation math runs in fp32 and is stored back in the query/key dtype.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _tsuki_luna_rope_kernel(
    q_ptr,
    k_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    q_stride,
    k_stride,
    q_head_stride,
    k_head_stride,
    pos_stride,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    rd: tl.constexpr,
    BLOCK_H: tl.constexpr,
    pad_hd: tl.constexpr,
    is_neox_style: tl.constexpr,
):
    """Rotate one head-tile of one token's query and key heads in-place.

    Splitting large head_dim * num_heads across a 2D ``(num_tokens, head_tiles)``
    grid bounds register pressure (avoiding spills at Gemma4 ``head_dim=512``)
    while keeping a single CTA per token for typical ``head_dim=128`` shapes.
    """
    moon_tok_idx = tl.program_id(0)
    moon_h_start = tl.program_id(1) * BLOCK_H
    q_ptr = q_ptr + moon_tok_idx * q_stride
    k_ptr = k_ptr + moon_tok_idx * k_stride
    moon_pos = tl.load(positions_ptr + moon_tok_idx * pos_stride).to(tl.int64)
    moon_half_rd = rd // 2
    moon_cos_ptr = cos_sin_cache_ptr + moon_pos * rd
    moon_sin_ptr = moon_cos_ptr + moon_half_rd
    moon_dim = tl.arange(0, pad_hd // 2)[None, :]
    moon_dim_mask = moon_dim < moon_half_rd
    tsuki_cos = tl.load(moon_cos_ptr + moon_dim, mask=moon_dim_mask, other=0.0).to(
        tl.float32
    )
    tsuki_sin = tl.load(moon_sin_ptr + moon_dim, mask=moon_dim_mask, other=0.0).to(
        tl.float32
    )
    h_offs = moon_h_start + tl.arange(0, BLOCK_H)[:, None]

    if is_neox_style:
        # Half-split: pair (i, i + rd // 2) for i in [0, rd // 2).
        if moon_h_start < n_qh:
            qm = (h_offs < n_qh) & moon_dim_mask
            q_off1 = h_offs * q_head_stride + moon_dim
            q_off2 = q_off1 + moon_half_rd
            q1 = tl.load(q_ptr + q_off1, mask=qm, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + q_off2, mask=qm, other=0.0).to(tl.float32)
            tl.store(
                q_ptr + q_off1,
                (q1 * tsuki_cos - q2 * tsuki_sin).to(q_ptr.dtype.element_ty),
                mask=qm,
            )
            tl.store(
                q_ptr + q_off2,
                (q2 * tsuki_cos + q1 * tsuki_sin).to(q_ptr.dtype.element_ty),
                mask=qm,
            )
        if moon_h_start < n_kh:
            km = (h_offs < n_kh) & moon_dim_mask
            k_off1 = h_offs * k_head_stride + moon_dim
            k_off2 = k_off1 + moon_half_rd
            k1 = tl.load(k_ptr + k_off1, mask=km, other=0.0).to(tl.float32)
            k2 = tl.load(k_ptr + k_off2, mask=km, other=0.0).to(tl.float32)
            tl.store(
                k_ptr + k_off1,
                (k1 * tsuki_cos - k2 * tsuki_sin).to(k_ptr.dtype.element_ty),
                mask=km,
            )
            tl.store(
                k_ptr + k_off2,
                (k2 * tsuki_cos + k1 * tsuki_sin).to(k_ptr.dtype.element_ty),
                mask=km,
            )
    else:
        # Interleaved (GPT-J style): pair (2i, 2i + 1) for i in [0, rd // 2).
        if moon_h_start < n_qh:
            qm = (h_offs < n_qh) & moon_dim_mask
            q_even = h_offs * q_head_stride + 2 * moon_dim
            q_odd = q_even + 1
            qe = tl.load(q_ptr + q_even, mask=qm, other=0.0).to(tl.float32)
            qo = tl.load(q_ptr + q_odd, mask=qm, other=0.0).to(tl.float32)
            tl.store(
                q_ptr + q_even,
                (qe * tsuki_cos - qo * tsuki_sin).to(q_ptr.dtype.element_ty),
                mask=qm,
            )
            tl.store(
                q_ptr + q_odd,
                (qo * tsuki_cos + qe * tsuki_sin).to(q_ptr.dtype.element_ty),
                mask=qm,
            )
        if moon_h_start < n_kh:
            km = (h_offs < n_kh) & moon_dim_mask
            k_even = h_offs * k_head_stride + 2 * moon_dim
            k_odd = k_even + 1
            ke = tl.load(k_ptr + k_even, mask=km, other=0.0).to(tl.float32)
            ko = tl.load(k_ptr + k_odd, mask=km, other=0.0).to(tl.float32)
            tl.store(
                k_ptr + k_even,
                (ke * tsuki_cos - ko * tsuki_sin).to(k_ptr.dtype.element_ty),
                mask=km,
            )
            tl.store(
                k_ptr + k_odd,
                (ko * tsuki_cos + ke * tsuki_sin).to(k_ptr.dtype.element_ty),
                mask=km,
            )


def triton_rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    rotary_dim: int,
    cos_sin_cache: torch.Tensor,
    is_neox_style: bool,
    offsets: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings in-place to ``query`` and ``key``.

    One fused kernel launch; CUDA-graph safe (no host sync, no autotuning).

    Args:
        positions: ``(num_tokens,)`` absolute positions.
        query: ``(num_tokens, num_q_heads, head_size)``, rotated in-place.
        key: ``(num_tokens, num_k_heads, head_size)``, rotated in-place.
        head_size: per-head dimension; ``head_size >= rotary_dim``.
        rotary_dim: number of rotated entries per head; must be even.
        cos_sin_cache: ``(max_pos, rotary_dim)`` fp32 cache; first half is
            ``cos``, second half is ``sin``.
        is_neox_style: True for half-split pairs, False for interleaved
            (GPT-J style) pairs.
        offsets: optional position offsets (``pos = positions + offsets``).

    Returns:
        The same ``(query, key)`` tensors, rotated in-place.
    """
    if offsets is not None:
        positions = positions + offsets
    positions = positions.flatten()
    num_tokens = positions.shape[0]
    if num_tokens == 0:
        return query, key
    assert query.dim() == 3 and key.dim() == 3, (
        "query/key must be 3D: (num_tokens, num_heads, head_size)"
    )
    # Q/K commonly arrive as strided views split out of a fused QKV projection
    # (stride(0) > num_heads * head_size); only unit element stride along
    # head_size is needed because token/head strides are passed explicitly.
    assert query.stride(2) == 1 and key.stride(2) == 1, (
        "query/key last dimension must be contiguous (stride(2) == 1)"
    )
    assert rotary_dim <= head_size, "rotary_dim must be <= head_size"
    assert rotary_dim % 2 == 0, "rotary_dim must be even"

    n_qh = query.shape[1]
    n_kh = key.shape[1]
    max_h = max(n_qh, n_kh)
    pad_hd = triton.next_power_of_2(head_size)
    # Cap tile elements (BLOCK_H * pad_hd <= 2048) to prevent register spills
    # at large head_dim (e.g. Gemma4 512) while keeping 1 CTA/token for d=128.
    block_h = min(max(1, 2048 // pad_hd), triton.next_power_of_2(max_h))
    num_h_tiles = triton.cdiv(max_h, block_h)
    num_warps = 4
    _tsuki_luna_rope_kernel[(num_tokens, num_h_tiles)](
        query,
        key,
        cos_sin_cache,
        positions,
        query.stride(0),
        key.stride(0),
        query.stride(1),
        key.stride(1),
        positions.stride(0),
        n_qh=n_qh,
        n_kh=n_kh,
        rd=rotary_dim,
        BLOCK_H=block_h,
        pad_hd=pad_hd,
        is_neox_style=is_neox_style,
        num_warps=num_warps,
    )
    return query, key
