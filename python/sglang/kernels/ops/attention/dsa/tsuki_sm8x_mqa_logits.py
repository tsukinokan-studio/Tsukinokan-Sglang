# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026-2027 Tsukinokan Studio

"""Fused SM80/SM86 Triton FP8 MQA logits kernels (packed and paged).

Serves head_dim=128 (and block_size=64 for paged KV pages of 64 * 132 bytes)
with on-chip E4M3FN -> BF16 decode (software bitwise helper on < SM89),
weighted ReLU accumulation in FP32, and a single coalesced FP32 write.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_e4m3fn_sw import decode_fp8_e4m3fn

_HEAD_DIM = 128
_PAGE_SIZE = 64
# Paged KV layout: 64 * (128 + 4) = 8448 B = 2112 u32 words; scales start at u32 offset 2048.


def _use_sw_fp8(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.cuda.get_device_capability(t.device) < (8, 9)


@triton.jit
def _tsuki_sm8x_fp8_mqa_logits_kernel(
    q_ptr,
    k_ptr,
    k_scale_ptr,
    w_ptr,
    ks_ptr,
    ke_ptr,
    out_ptr,
    num_q,
    num_kv,
    num_heads,
    stride_q_row,
    stride_q_head,
    stride_k_row,
    stride_w_row,
    stride_w_head,
    stride_out_row,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CLEAN_LOGITS: tl.constexpr,
    FP8_E4M3_SW: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_q = offs_q < num_q
    mask_k = offs_k < num_kv

    ks_q = tl.load(ks_ptr + offs_q, mask=mask_q, other=num_kv)
    ke_q = tl.load(ke_ptr + offs_q, mask=mask_q, other=0)
    fill_val = -float("inf") if CLEAN_LOGITS else 0.0

    k_start = pid_k * BLOCK_K
    k_end = k_start + BLOCK_K
    ks_min = tl.min(ks_q, axis=0)
    ke_max = tl.max(ke_q, axis=0)
    out_ptrs = (
        out_ptr
        + offs_q[:, None].to(tl.int64) * stride_out_row
        + offs_k[None, :].to(tl.int64)
    )
    out_mask = mask_q[:, None] & mask_k[None, :]
    if k_start >= ke_max or k_end <= ks_min:
        tl.store(
            out_ptrs, tl.full((BLOCK_Q, BLOCK_K), fill_val, tl.float32), mask=out_mask
        )
        return

    offs_d = tl.arange(0, HEAD_DIM)
    k_ptrs = (
        k_ptr
        + offs_k[:, None].to(tl.int64) * stride_k_row
        + offs_d[None, :].to(tl.int64)
    )
    if FP8_E4M3_SW:
        k_raw = tl.load(k_ptrs, mask=mask_k[:, None], other=0)
        k_bf16 = decode_fp8_e4m3fn(k_raw).to(tl.bfloat16)
    else:
        k_bf16 = tl.load(k_ptrs, mask=mask_k[:, None], other=0.0).to(tl.bfloat16)
    k_t = tl.trans(k_bf16)
    k_scale = tl.load(k_scale_ptr + offs_k.to(tl.int64), mask=mask_k, other=0.0).to(
        tl.float32
    )

    acc = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
    q_row_offs = offs_q[:, None].to(tl.int64) * stride_q_row
    w_row_offs = offs_q.to(tl.int64) * stride_w_row
    for h in range(num_heads):
        q_ptrs = (
            q_ptr
            + q_row_offs
            + tl.full((), h, tl.int64) * stride_q_head
            + offs_d[None, :].to(tl.int64)
        )
        if FP8_E4M3_SW:
            q_raw = tl.load(q_ptrs, mask=mask_q[:, None], other=0)
            q_h = decode_fp8_e4m3fn(q_raw).to(tl.bfloat16)
        else:
            q_h = tl.load(q_ptrs, mask=mask_q[:, None], other=0.0).to(tl.bfloat16)
        w_h = tl.load(
            w_ptr + w_row_offs + tl.full((), h, tl.int64) * stride_w_head,
            mask=mask_q,
            other=0.0,
        ).to(tl.float32)
        scores = tl.dot(q_h, k_t, out_dtype=tl.float32)
        acc += tl.maximum(scores, 0.0) * w_h[:, None]

    acc *= k_scale[None, :]
    valid = (offs_k[None, :] >= ks_q[:, None]) & (offs_k[None, :] < ke_q[:, None])
    tl.store(out_ptrs, tl.where(valid, acc, fill_val), mask=out_mask)


@triton.jit
def _tsuki_sm8x_fp8_paged_mqa_logits_kernel(
    q_ptr,
    kv_bytes_ptr,
    kv_scales_ptr,
    w_ptr,
    seq_lens_ptr,
    block_table_ptr,
    out_ptr,
    max_seq_len,
    max_num_pages,
    num_heads,
    stride_q_row,
    stride_q_head,
    stride_w_row,
    stride_w_head,
    stride_bt_row,
    stride_out_row,
    NEXT_N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    CLEAN_LOGITS: tl.constexpr,
    FP8_E4M3_SW: tl.constexpr,
):
    row = tl.program_id(0)
    page_id = tl.program_id(1)
    batch_idx = row // NEXT_N
    seq_len = tl.load(seq_lens_ptr + row)

    page_start = page_id * PAGE_SIZE
    offs_k = tl.arange(0, PAGE_SIZE)
    col_offs = page_start + offs_k
    col_mask = col_offs < max_seq_len
    out_ptrs = out_ptr + row.to(tl.int64) * stride_out_row + col_offs.to(tl.int64)
    fill_val = -float("inf") if CLEAN_LOGITS else 0.0

    if page_start >= seq_len or page_id >= max_num_pages:
        tl.store(out_ptrs, tl.full((PAGE_SIZE,), fill_val, tl.float32), mask=col_mask)
        return

    phys_page = tl.load(
        block_table_ptr
        + batch_idx.to(tl.int64) * stride_bt_row
        + page_id.to(tl.int64)
    )
    if phys_page < 0:
        tl.store(out_ptrs, tl.full((PAGE_SIZE,), fill_val, tl.float32), mask=col_mask)
        return

    offs_d = tl.arange(0, HEAD_DIM)
    page_i64 = phys_page.to(tl.int64)
    kv_ptrs = (
        kv_bytes_ptr
        + page_i64 * 8448
        + offs_k[:, None].to(tl.int64) * HEAD_DIM
        + offs_d[None, :].to(tl.int64)
    )
    if FP8_E4M3_SW:
        k_bf16 = decode_fp8_e4m3fn(tl.load(kv_ptrs)).to(tl.bfloat16)
    else:
        k_bf16 = tl.load(kv_ptrs).to(tl.bfloat16)
    k_scales = tl.load(
        kv_scales_ptr + page_i64 * 2112 + 2048 + offs_k.to(tl.int64)
    ).to(tl.float32)

    acc = tl.zeros((PAGE_SIZE,), dtype=tl.float32)
    q_row_base = q_ptr + row.to(tl.int64) * stride_q_row
    w_row_base = w_ptr + row.to(tl.int64) * stride_w_row
    for h_start in range(0, num_heads, BLOCK_H):
        offs_h = h_start + tl.arange(0, BLOCK_H)
        mask_h = offs_h < num_heads
        q_ptrs = (
            q_row_base
            + offs_h[:, None].to(tl.int64) * stride_q_head
            + offs_d[None, :].to(tl.int64)
        )
        if FP8_E4M3_SW:
            q_raw = tl.load(q_ptrs, mask=mask_h[:, None], other=0)
            q_bf16 = decode_fp8_e4m3fn(q_raw).to(tl.bfloat16)
        else:
            q_bf16 = tl.load(q_ptrs, mask=mask_h[:, None], other=0.0).to(tl.bfloat16)
        w_tile = tl.load(
            w_row_base + offs_h.to(tl.int64) * stride_w_head,
            mask=mask_h,
            other=0.0,
        ).to(tl.float32)
        scores = tl.dot(k_bf16, tl.trans(q_bf16), out_dtype=tl.float32)
        acc += tl.sum(
            tl.maximum(scores, 0.0) * tl.where(mask_h, w_tile, 0.0)[None, :], axis=1
        )

    acc *= k_scales
    tl.store(out_ptrs, tl.where(col_offs < seq_len, acc, fill_val), mask=col_mask)


def tsuki_sm8x_fp8_mqa_logits(
    q_fp8: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    clean_logits: bool = False,
    max_seqlen_k: int = 0,
) -> torch.Tensor:
    """Fused SM80/SM86 Triton packed FP8 MQA logits (head_dim=128)."""
    _ = max_seqlen_k
    k_fp8, k_scale = kv
    assert q_fp8.ndim == 3, f"Expected 3D q_fp8, got {tuple(q_fp8.shape)}"
    num_q, num_heads, head_dim = q_fp8.shape
    assert head_dim == _HEAD_DIM, f"Expected head_dim={_HEAD_DIM}, got {head_dim}"
    assert q_fp8.dtype == torch.float8_e4m3fn and k_fp8.dtype == torch.float8_e4m3fn
    num_kv = k_fp8.shape[0]
    k_2d = k_fp8.reshape(num_kv, head_dim)
    k_scale_1d = k_scale.reshape(num_kv)
    assert weights.shape == (num_q, num_heads)

    # Pad row stride to 16-byte alignment required by topk_v2.
    num_kv_padded = (num_kv + 3) // 4 * 4
    logits_storage = torch.empty(
        (num_q, num_kv_padded), dtype=torch.float32, device=q_fp8.device
    )
    logits = logits_storage[:, :num_kv]
    if num_q == 0 or num_kv == 0:
        return logits

    use_sw = _use_sw_fp8(q_fp8)
    q_arg = q_fp8.view(torch.uint8) if use_sw else q_fp8
    k_arg = k_2d.view(torch.uint8) if use_sw else k_2d
    if q_arg.stride(-1) != 1:
        q_arg = q_arg.contiguous()
    if k_arg.stride(-1) != 1:
        k_arg = k_arg.contiguous()
    k_scale_arg = k_scale_1d.contiguous()
    ks_arg = ks.contiguous()
    ke_arg = ke.contiguous()

    block_q = 16 if num_q <= 16 else 32
    block_k = 64
    grid = (triton.cdiv(num_q, block_q), triton.cdiv(num_kv, block_k))
    _tsuki_sm8x_fp8_mqa_logits_kernel[grid](
        q_arg,
        k_arg,
        k_scale_arg,
        weights,
        ks_arg,
        ke_arg,
        logits_storage,
        num_q,
        num_kv,
        num_heads,
        q_arg.stride(0),
        q_arg.stride(1),
        k_arg.stride(0),
        weights.stride(0),
        weights.stride(1),
        logits_storage.stride(0),
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        HEAD_DIM=_HEAD_DIM,
        CLEAN_LOGITS=bool(clean_logits),
        FP8_E4M3_SW=use_sw,
        num_warps=4,
        num_stages=2,
    )
    return logits


def tsuki_sm8x_fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_metadata: object,
    max_seq_len: int,
    clean_logits: bool = False,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused SM80/SM86 Triton paged FP8 MQA logits (head_dim=128, page_size=64)."""
    _ = schedule_metadata
    assert indices is None, "SM8x Triton paged MQA logits does not take indices"
    assert q_fp8.ndim == 4, f"Expected 4D q_fp8, got {tuple(q_fp8.shape)}"
    batch_size, next_n, num_heads, head_dim = q_fp8.shape
    block_size = kv_cache_fp8.shape[1]
    assert head_dim == _HEAD_DIM, f"Expected head_dim={_HEAD_DIM}, got {head_dim}"
    assert block_size == _PAGE_SIZE, f"Expected block_size={_PAGE_SIZE}, got {block_size}"
    assert kv_cache_fp8.shape[1:] == (_PAGE_SIZE, 1, _HEAD_DIM + 4)
    assert kv_cache_fp8.is_contiguous()
    assert q_fp8.dtype == torch.float8_e4m3fn
    kv_u8 = kv_cache_fp8.view(torch.uint8)
    assert kv_u8.data_ptr() % 4 == 0, "kv_cache_fp8 must be 4-byte aligned"

    total_rows = batch_size * next_n
    assert weights.numel() == total_rows * num_heads
    assert context_lens.numel() == total_rows
    assert block_table.shape[0] == batch_size

    q_3d = q_fp8.reshape(total_rows, num_heads, head_dim)
    w_2d = weights.reshape(total_rows, num_heads)
    lens_1d = context_lens.reshape(total_rows).contiguous()

    # Pad row stride to 16-byte alignment required by topk_v2.
    cols_padded = (max_seq_len + 3) // 4 * 4
    logits_storage = torch.empty(
        (total_rows, cols_padded), dtype=torch.float32, device=q_fp8.device
    )
    logits = logits_storage[:, :max_seq_len]
    if total_rows == 0 or max_seq_len == 0:
        return logits

    use_sw = _use_sw_fp8(q_fp8)
    q_arg = q_3d.view(torch.uint8) if use_sw else q_3d
    if q_arg.stride(-1) != 1:
        q_arg = q_arg.contiguous()
    kv_data_arg = kv_u8 if use_sw else kv_u8.view(torch.float8_e4m3fn)
    kv_scales_arg = kv_u8.view(torch.float32)

    block_h = min(64, max(16, triton.next_power_of_2(num_heads)))
    grid = (total_rows, triton.cdiv(max_seq_len, _PAGE_SIZE))
    _tsuki_sm8x_fp8_paged_mqa_logits_kernel[grid](
        q_arg,
        kv_data_arg,
        kv_scales_arg,
        w_2d,
        lens_1d,
        block_table,
        logits_storage,
        max_seq_len,
        block_table.shape[1],
        num_heads,
        q_arg.stride(0),
        q_arg.stride(1),
        w_2d.stride(0),
        w_2d.stride(1),
        block_table.stride(0),
        logits_storage.stride(0),
        NEXT_N=next_n,
        PAGE_SIZE=_PAGE_SIZE,
        HEAD_DIM=_HEAD_DIM,
        BLOCK_H=block_h,
        CLEAN_LOGITS=bool(clean_logits),
        FP8_E4M3_SW=use_sw,
        num_warps=4,
        num_stages=1,
    )
    return logits
