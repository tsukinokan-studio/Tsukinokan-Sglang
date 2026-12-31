# Copyright (c) 2026 Tsukinokan Studio for operator modifications.
# https://tsukinokan-sglang.tsukinokan.com/
"""Validated sparse GQA operators migrated from the QSA reference branch."""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequant_compressed_kv_fp4,
)
# Modified by Tsukinokan Studio (2026): reuse shared < SM89 FP8 E4M3FN bitwise helper.
from sglang.kernels.ops.quantization.fp8_e4m3fn_sw import (
    decode_fp8_e4m3fn as _decode_fp8_e4m3fn,
)
from sglang.kernels.ops.quantization.fp8_e4m3fn_sw import (
    needs_sw_fp8_e4m3 as _needs_sw_fp8_e4m3,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

_H20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (1024, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_L20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]


def _config_table():
    return _H20_CONFIGS if "H20" in torch.cuda.get_device_name(0) else _L20_CONFIGS


def _get_best_config(total_q: int):
    if is_batch_invariant_mode_enabled():
        return (32, 4, 2)
    return next(cfg for limit, cfg in _config_table() if total_q <= limit)


@triton.jit
def _sparse_gqa_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_seqlens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    FP8_E4M3_SW: tl.constexpr = False,
):
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    seq_end = tl.load(cu_seqlens + batch + 1).to(tl.int64)
    query_relative = tl.program_id(0).to(tl.int64)
    query = seq_start + query_relative
    if query >= seq_end:
        return

    row_topk = tl.minimum(topk, query_relative + 1)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q
        + query * sq_m
        + (head_start + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + seq_start * sk_n + group * sk_h
    v_base = v + seq_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        valid = token >= 0
        if FP8_E4M3_SW:
            keys = _decode_fp8_e4m3fn(
                tl.load(
                    k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
                    mask=valid[None, :],
                    other=0,
                )
            ).to(q_values.dtype)
            values = _decode_fp8_e4m3fn(
                tl.load(
                    v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
                    mask=valid[:, None],
                    other=0,
                )
            ).to(q_values.dtype)
        else:
            keys = tl.load(
                k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
                mask=valid[:, None],
                other=0.0,
            )
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        safe_next_max = tl.where(next_max > -float("inf"), next_max, 0.0)
        alpha = tl.math.exp2(max_value - safe_next_max)
        probabilities = tl.math.exp2(scores - safe_next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / tl.where(normalizer > 0.0, normalizer, 1.0)[:, None]
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
    fp8_sw = _needs_sw_fp8_e4m3(k)
    k_arg = k.view(torch.uint8) if fp8_sw else k
    v_arg = v.view(torch.uint8) if _needs_sw_fp8_e4m3(v) else v
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_prefill[(max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads)](
        q,
        k_arg,
        v_arg,
        out,
        indices,
        cu_seqlens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        FP8_E4M3_SW=fp8_sw,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_chunk_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SLOT_INDICES: tl.constexpr,
    FP8_E4M3_SW: tl.constexpr = False,
):
    """One query row x one KV head group over its ``topk`` selected tokens.

    ``indices`` hold positions relative to row ``cu_k[batch]`` of ``k``/``v``
    (a packed context), or, with ``SLOT_INDICES``, rows of ``k``/``v`` itself
    (KV-pool slots; ``cu_k`` is unused)."""
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    if SLOT_INDICES:
        k_start = 0
    else:
        k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    row_topk = tl.maximum(0, tl.minimum(topk, visible))
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        valid = token >= 0
        if SLOT_INDICES:
            # 64-bit: slot * sk_n overflows int32 on a pool of a few M tokens.
            token = token.to(tl.int64)
        if FP8_E4M3_SW:
            keys = _decode_fp8_e4m3fn(
                tl.load(
                    k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
                    mask=valid[None, :],
                    other=0,
                )
            ).to(q_values.dtype)
            values = _decode_fp8_e4m3fn(
                tl.load(
                    v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
                    mask=valid[:, None],
                    other=0,
                )
            ).to(q_values.dtype)
        else:
            keys = tl.load(
                k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
                mask=valid[:, None],
                other=0.0,
            )
            # Direct callers and the KV pool can be FP8; packing uses Q's dtype.
            # QSA stores unscaled K/V, so a plain cast supports both callers.
            keys = keys.to(q_values.dtype)
            values = values.to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        safe_next_max = tl.where(next_max > -float("inf"), next_max, 0.0)
        alpha = tl.math.exp2(max_value - safe_next_max)
        probabilities = tl.math.exp2(scores - safe_next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / tl.where(normalizer > 0.0, normalizer, 1.0)[:, None]
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


# SR0 varies per batch for the KV-shard scratch slot table; do not recompile on it.
@triton.jit(do_not_specialize=["TOTAL_K", "BS", "SR0"])
def _pack_qsa_prefill_kv(
    k,
    v,
    k_scales,
    v_scales,
    packed_k,
    packed_v,
    req_to_token,
    req_indices,
    cu_k,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SK2: tl.constexpr,
    SV0: tl.constexpr,
    SV1: tl.constexpr,
    SV2: tl.constexpr,
    SR0,
    SR1: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    TOTAL_K,
    BS,
    COMPACT: tl.constexpr,
    FP8_E4M3_SW: tl.constexpr = False,
    FP4: tl.constexpr = False,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token = offsets // (HEADS * DIM)
    if COMPACT:
        valid = token < TOTAL_K
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = lo + BS
        steps = BS
        while steps > 0:
            mid = (lo + hi + 1) // 2
            start = tl.load(cu_k + mid).to(tl.int64)
            after = token >= start
            lo = tl.where(after, mid, lo)
            hi = tl.where(after, hi, mid - 1)
            steps = steps // 2
        start = tl.load(cu_k + lo, valid, 0).to(tl.int64)
        req = tl.load(req_indices + lo, valid, 0).to(tl.int64)
        token = token - start
        dst = offsets
    else:
        batch = tl.program_id(1)
        start = tl.load(cu_k + batch).to(tl.int64)
        end = tl.load(cu_k + batch + 1).to(tl.int64)
        valid = token < end - start
        req = tl.load(req_indices + batch).to(tl.int64)
        dst = start * HEADS * DIM + offsets
    head = offsets // DIM % HEADS
    dim = offsets % DIM
    slot = tl.load(req_to_token + req * SR0 + token * SR1, valid, 0).to(tl.int64)
    if FP8_E4M3_SW:
        keys = _decode_fp8_e4m3fn(
            tl.load(k + slot * SK0 + head * SK1 + dim * SK2, valid, 0)
        )
        values = _decode_fp8_e4m3fn(
            tl.load(v + slot * SV0 + head * SV1 + dim * SV2, valid, 0)
        )
    elif FP4:
        high = dim % 2 == 1
        sf = (slot * HEADS + head) * (DIM // 16) + dim // 16
        keys = dequant_compressed_kv_fp4(
            tl.load(k + slot * SK0 + head * SK1 + dim // 2 * SK2, valid, 0),
            high,
            tl.load(k_scales + sf, valid, 0),
        )
        values = dequant_compressed_kv_fp4(
            tl.load(v + slot * SV0 + head * SV1 + dim // 2 * SV2, valid, 0),
            high,
            tl.load(v_scales + sf, valid, 0),
        )
    else:
        keys = tl.load(k + slot * SK0 + head * SK1 + dim * SK2, valid, 0.0)
        values = tl.load(v + slot * SV0 + head * SV1 + dim * SV2, valid, 0.0)
    tl.store(packed_k + dst, keys.to(packed_k.dtype.element_ty), valid)
    tl.store(packed_v + dst, values.to(packed_v.dtype.element_ty), valid)


def pack_qsa_prefill_kv(
    *,
    k,
    v,
    req_to_token,
    req_indices,
    cu_k,
    total_k,
    max_k,
    output_dtype=None,
    k_scales=None,
    v_scales=None,
):
    fp4 = k_scales is not None
    fp8_sw = (not fp4) and _needs_sw_fp8_e4m3(k)
    k_arg = k.view(torch.uint8) if fp8_sw else k
    v_arg = v.view(torch.uint8) if ((not fp4) and _needs_sw_fp8_e4m3(v)) else v
    heads, dim = k.shape[1:]
    if fp4:
        assert output_dtype is not None
        assert k_scales.is_contiguous() and v_scales.is_contiguous()
        dim *= 2
    # Keep software-decoded KV out of native FP8 stores on pre-Ada GPUs.
    out_dtype = output_dtype or k.dtype
    if output_dtype is None and fp8_sw:
        out_dtype = (
            torch.bfloat16
            if torch.cuda.get_device_capability(k.device)[0] >= 8
            else torch.float16
        )
    packed_k = torch.empty((total_k, heads, dim), dtype=out_dtype, device=k.device)
    packed_v = torch.empty((total_k, heads, dim), dtype=out_dtype, device=v.device)
    batch_size = req_indices.numel()
    blocks_per_request = triton.cdiv(max_k * heads * dim, 1024)
    compact = (
        max_k * batch_size > 2 * total_k and blocks_per_request * batch_size >= 4096
    )
    grid = (
        (triton.cdiv(total_k * heads * dim, 1024),)
        if compact
        else (blocks_per_request, batch_size)
    )
    _pack_qsa_prefill_kv[grid](
        k_arg,
        v_arg,
        k_scales if fp4 else k_arg,
        v_scales if fp4 else v_arg,
        packed_k,
        packed_v,
        req_to_token,
        req_indices,
        cu_k,
        *k.stride(),
        *v.stride(),
        *req_to_token.stride(),
        HEADS=heads,
        DIM=dim,
        BLOCK=1024,
        TOTAL_K=total_k,
        BS=batch_size,
        COMPACT=compact,
        FP8_E4M3_SW=fp8_sw,
        FP4=fp4,
    )
    return packed_k, packed_v


def sparse_gqa_fwd_interface_triton_ck(
    q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q: Optional[int] = None
):
    k, v = k.contiguous(), v.contiguous()
    fp8_sw = _needs_sw_fp8_e4m3(k)
    k_arg = k.view(torch.uint8) if fp8_sw else k
    v_arg = v.view(torch.uint8) if _needs_sw_fp8_e4m3(v) else v
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    if max_q is None:
        # Host sync; callers that know the longest entry pass it instead.
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k_arg,
        v_arg,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=False,
        FP8_E4M3_SW=fp8_sw,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def sparse_gqa_packed_decode_triton(q, k, v, indices, cu_q, cu_k, kv_lens, scale):
    """Run one packed sparse-attention row per request without a host sync.

    Reuses the chunk-prefill kernel at a fixed query length of one, so graph
    capture never hits the ``.item()`` that the general interface needs to
    derive ``max_q``.
    """

    k, v = k.contiguous(), v.contiguous()
    fp8_sw = _needs_sw_fp8_e4m3(k)
    k_arg = k.view(torch.uint8) if fp8_sw else k
    v_arg = v.view(torch.uint8) if _needs_sw_fp8_e4m3(v) else v
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(1, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k_arg,
        v_arg,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=False,
        FP8_E4M3_SW=fp8_sw,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_decode_split(
    q,
    k,
    v,
    req_to_token,
    row_req,
    indices,
    seq_lens,
    part_out,
    part_lse,
    scale,
    topk,
    sq_m,
    sq_h,
    sk_n,
    sk_h,
    sv_n,
    sv_h,
    sr_m,
    si_m,
    sp_m,
    sp_h,
    sp_s,
    sl_m,
    sl_h,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_LEN: tl.constexpr,
    K_FP8_SW: tl.constexpr,
    V_FP8_SW: tl.constexpr,
):
    """One query row x one KV head group over one split of its selected tokens.

    ``indices`` are logical positions of the row's request (-1 or past
    ``seq_lens[row]`` is not attended); K/V are read in place from the pool
    through ``req_to_token[row_req[row]]``. Writes the split's normalized
    output and its log2-sum-exp for ``_sparse_gqa_decode_combine``."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    split = tl.program_id(2)
    seq_len = tl.load(seq_lens + row)
    req = tl.load(row_req + row).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_mask = offs_h < GROUP_SIZE
    heads = group * GROUP_SIZE + offs_h
    q_values = tl.load(
        q + row * sq_m + heads[:, None] * sq_h + offs_d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + group * sk_h
    v_base = v + group * sv_h
    idx_row = indices + row * si_m
    slot_row = req_to_token + req * sr_m
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    split_start = split * SPLIT_LEN
    for start in range(0, SPLIT_LEN, BLOCK_N):
        cols = split_start + start + offs_n
        position = tl.load(idx_row + cols, mask=cols < topk, other=-1)
        valid = (position >= 0) & (position < seq_len)
        slot = tl.load(slot_row + position, mask=valid, other=0).to(tl.int64)
        keys = tl.load(
            k_base + slot[None, :] * sk_n + offs_d[:, None],
            mask=valid[None, :],
            other=0,
        )
        values = tl.load(
            v_base + slot[:, None] * sv_n + offs_d[None, :],
            mask=valid[:, None],
            other=0,
        )
        if K_FP8_SW:
            keys = _decode_fp8_e4m3fn(keys)
        if V_FP8_SW:
            values = _decode_fp8_e4m3fn(values)
        keys = keys.to(q_values.dtype)
        values = values.to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        # A split can start with no visible token; keep exp2 away from -inf - -inf.
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        alpha = tl.math.exp2(max_value - safe_max)
        probabilities = tl.math.exp2(scores - safe_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    has_tokens = normalizer > 0
    denom = tl.where(has_tokens, normalizer, 1.0)
    lse = tl.where(has_tokens, max_value + tl.math.log2(denom), -float("inf"))
    tl.store(
        part_out + row * sp_m + heads[:, None] * sp_h + split * sp_s + offs_d[None, :],
        accumulator / denom[:, None],
        mask=head_mask[:, None],
    )
    tl.store(part_lse + row * sl_m + heads * sl_h + split, lse, mask=head_mask)


@triton.jit
def _sparse_gqa_decode_combine(
    part_out,
    part_lse,
    out,
    sp_m,
    sp_h,
    sp_s,
    sl_m,
    sl_h,
    so_m,
    so_h,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM)
    split_mask = offs_s < NUM_SPLITS
    lse = tl.load(
        part_lse + row * sl_m + head * sl_h + offs_s,
        mask=split_mask,
        other=-float("inf"),
    )
    top = tl.max(lse, 0)
    weights = tl.math.exp2(lse - tl.where(top == -float("inf"), 0.0, top))
    total = tl.sum(weights, 0)
    partial = tl.load(
        part_out + row * sp_m + head * sp_h + offs_s[:, None] * sp_s + offs_d[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    result = tl.sum(partial * weights[:, None], 0) / tl.where(total > 0, total, 1.0)
    tl.store(out + row * so_m + head * so_h + offs_d, result)


# Programs one split-K decode launch aims for: enough to spread a few rows'
# 2K-token selections over every CU without splitting below one key tile.
_DECODE_SPLIT_TARGET_PROGRAMS = 512


def _try_tsuki_sm70_qsa_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    num_splits: int,
    workspace=None,
):
    """SM70 CUDA QSA paged decode fast path; ``None`` means Triton fallback.

    Gate: a CUDA device, fp16 q, KV caches that are both fp16 or both
    float8_e4m3fn (unscaled raw E4M3FN bytes), head dim 256, and the
    standalone SM70 JIT extension built and usable. Everything else --
    mismatched KV dtypes, ``D != 256``, non-SM70 devices, a missing
    toolchain, or a CUDA graph capture in flight with no cached extension --
    keeps the Triton path below unchanged.
    """
    if (
        not q.is_cuda
        or q.dtype != torch.float16
        or k_cache.dtype != v_cache.dtype
        or k_cache.dtype not in (torch.float16, torch.float8_e4m3fn)
        or q.shape[-1] != 256
    ):
        return None
    try:
        from sglang.srt.layers.attention.qsa.tsuki_sm70_qsa_paged_decode import (
            tsuki_sm70_qsa_paged_decode,
            tsuki_sm70_qsa_paged_decode_supported,
        )

        if not tsuki_sm70_qsa_paged_decode_supported(q.device):
            return None
        return tsuki_sm70_qsa_paged_decode(
            q,
            k_cache,
            v_cache,
            req_to_token,
            req_indices,
            indices,
            kv_lens,
            scale,
            num_splits=num_splits,
            workspace=workspace,
        )
    except Exception:
        return None


def sparse_gqa_decode_splitk_triton(
    q,
    k_cache,
    v_cache,
    req_to_token,
    row_req_pool_indices,
    indices,
    seq_lens,
    scale,
    num_splits: Optional[int] = None,
):
    """Sparse GQA decode / verify over KV-pool slots, split over the selection.

    Row ``r`` attends the logical positions ``indices[r]`` of request
    ``row_req_pool_indices[r]`` that are ``>= 0`` and below ``seq_lens[r]``,
    reading K/V in place (no packed copy). The row's selection is split into
    ``num_splits`` chunks whose partial softmax results one combine pass merges,
    so a handful of rows still occupy the whole GPU."""
    tsuki_out = _try_tsuki_sm70_qsa_paged_decode(
        q,
        k_cache,
        v_cache,
        req_to_token,
        row_req_pool_indices,
        indices,
        seq_lens,
        scale,
        num_splits if num_splits is not None else 0,
        None,
    )
    if tsuki_out is not None:
        return tsuki_out

    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    topk = indices.shape[-1]
    out = torch.empty_like(q)
    if rows == 0:
        return out
    assert indices.ndim == 2 and indices.stride(-1) == 1
    assert req_to_token.stride(-1) == 1
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    block_n = 64
    num_tiles = triton.cdiv(topk, block_n)
    if num_splits is None:
        num_splits = triton.cdiv(_DECODE_SPLIT_TARGET_PROGRAMS, rows * num_kv_heads)
    num_splits = max(1, min(num_splits, num_tiles))
    tiles_per_split = triton.cdiv(num_tiles, num_splits)
    num_splits = triton.cdiv(num_tiles, tiles_per_split)
    part_out = torch.empty(
        (rows, num_q_heads, num_splits, head_dim),
        dtype=torch.float32,
        device=q.device,
    )
    part_lse = torch.empty(
        (rows, num_q_heads, num_splits), dtype=torch.float32, device=q.device
    )
    k_fp8_sw = _needs_sw_fp8_e4m3(k_cache)
    v_fp8_sw = _needs_sw_fp8_e4m3(v_cache)
    _sparse_gqa_decode_split[(rows, num_kv_heads, num_splits)](
        q,
        k_cache.view(torch.uint8) if k_fp8_sw else k_cache,
        v_cache.view(torch.uint8) if v_fp8_sw else v_cache,
        req_to_token,
        row_req_pool_indices,
        indices,
        seq_lens,
        part_out,
        part_lse,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        req_to_token.stride(0),
        indices.stride(0),
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SPLIT_LEN=tiles_per_split * block_n,
        K_FP8_SW=k_fp8_sw,
        V_FP8_SW=v_fp8_sw,
        num_warps=4,
        num_stages=1,
    )
    _sparse_gqa_decode_combine[(rows, num_q_heads)](
        part_out,
        part_lse,
        out,
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        out.stride(0),
        out.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return out


# slot_rows and st_m vary per batch; do not recompile on them.
@triton.jit(do_not_specialize=["slot_rows", "st_m"])
def _resolve_prefill_slots(
    indices,
    slots,
    cu_q,
    slot_table,
    slot_rows,
    topk,
    si_m,
    ss_m,
    st_m,
    BLOCK: tl.constexpr,
):
    """``slots[row, j] = slot_table[entry % slot_rows, indices[row, j]]``, -1
    where the index is; one program per query row of an entry."""
    entry = tl.program_id(1)
    q_start = tl.load(cu_q + entry)
    row = q_start + tl.program_id(0)
    if row >= tl.load(cu_q + entry + 1):
        return
    row = row.to(tl.int64)
    cols = tl.arange(0, BLOCK)
    token = tl.load(indices + row * si_m + cols, mask=cols < topk, other=-1)
    valid = token >= 0
    table_row = slot_table + (entry % slot_rows).to(tl.int64) * st_m
    slot = tl.load(table_row + token, mask=valid, other=-1)
    tl.store(slots + row * ss_m + cols, slot, mask=cols < topk)


@triton.jit
def _sparse_gqa_paged_decode_split(
    q,
    k_cache,
    v_cache,
    req_to_token,
    req_indices,
    indices,
    kv_lens,
    mid_m,
    mid_l,
    mid_o,
    out,
    scale,
    topk,
    sq_b: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    sr_0: tl.constexpr,
    sr_1: tl.constexpr,
    si_b: tl.constexpr,
    si_n: tl.constexpr,
    so_b: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLIT_SIZE: tl.constexpr,
    FP8_E4M3_SW: tl.constexpr = False,
):
    """Fused Split-KV sparse GQA decode directly from the paged KV pool."""
    batch = tl.program_id(0)
    group = tl.program_id(1)
    split_id = tl.program_id(2)

    req = tl.load(req_indices + batch)
    length = tl.load(kv_lens + batch)
    split_start = split_id * SPLIT_SIZE

    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    h_mask = offs_h < GROUP_SIZE

    q_values = tl.load(
        q
        + batch * sq_b
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=h_mask[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)

    k_base = k_cache + group * sk_h
    v_base = v_cache + group * sv_h
    idx_row = indices + batch * si_b
    req_ok = req >= 0
    req_safe = tl.where(req_ok, req, 0).to(tl.int64)
    req_row = req_to_token + req_safe * sr_0

    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for step in range(0, SPLIT_SIZE, BLOCK_N):
        current = split_start + step + offs_n
        in_bounds = current < topk
        pos = tl.load(idx_row + current * si_n, mask=in_bounds, other=-1)
        valid = req_ok & in_bounds & (pos >= 0) & (pos < length)
        if tl.sum(valid.to(tl.int32)) > 0:
            slots = tl.load(
                req_row + tl.where(valid, pos, 0) * sr_1,
                mask=valid,
                other=0,
            ).to(tl.int64)
            if FP8_E4M3_SW:
                keys = _decode_fp8_e4m3fn(
                    tl.load(
                        k_base + slots[None, :] * sk_n + offs_d[:, None] * sk_d,
                        mask=valid[None, :],
                        other=0,
                    )
                ).to(q_values.dtype)
                values = _decode_fp8_e4m3fn(
                    tl.load(
                        v_base + slots[:, None] * sv_n + offs_d[None, :] * sv_d,
                        mask=valid[:, None],
                        other=0,
                    )
                ).to(q_values.dtype)
            else:
                keys = tl.load(
                    k_base + slots[None, :] * sk_n + offs_d[:, None] * sk_d,
                    mask=valid[None, :],
                    other=0.0,
                ).to(q_values.dtype)
                values = tl.load(
                    v_base + slots[:, None] * sv_n + offs_d[None, :] * sv_d,
                    mask=valid[:, None],
                    other=0.0,
                ).to(q_values.dtype)
            scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
            next_max = tl.maximum(max_value, tl.max(scores, 1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.math.exp2(scores - next_max[:, None])
            accumulator = tl.dot(
                probabilities.to(values.dtype), values, accumulator * alpha[:, None]
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, 1)
            max_value = next_max

    if NUM_SPLITS == 1:
        output = tl.where(normalizer[:, None] > 0.0, accumulator / normalizer[:, None], 0.0)
        tl.store(
            out
            + batch * so_b
            + (group * GROUP_SIZE + offs_h[:, None]) * so_h
            + offs_d[None, :] * so_d,
            output,
            mask=h_mask[:, None],
        )
    else:
        head_idx = group * GROUP_SIZE + offs_h
        slot_id = (batch * (NUM_KV_HEADS * GROUP_SIZE) + head_idx) * NUM_SPLITS + split_id
        tl.store(mid_m + slot_id, max_value, mask=h_mask)
        tl.store(mid_l + slot_id, normalizer, mask=h_mask)
        tl.store(
            mid_o + slot_id[:, None] * HEAD_DIM + offs_d[None, :],
            accumulator,
            mask=h_mask[:, None],
        )


@triton.jit
def _sparse_gqa_paged_decode_reduce(
    mid_m,
    mid_l,
    mid_o,
    out,
    so_b: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLIT_PAD: tl.constexpr,
):
    batch = tl.program_id(0)
    head = tl.program_id(1)
    offs_s = tl.arange(0, SPLIT_PAD)
    offs_d = tl.arange(0, HEAD_DIM)
    s_mask = offs_s < NUM_SPLITS
    base_slot = (batch * NUM_Q_HEADS + head) * NUM_SPLITS + offs_s
    m_s = tl.load(mid_m + base_slot, mask=s_mask, other=-float("inf"))
    l_s = tl.load(mid_l + base_slot, mask=s_mask, other=0.0)
    global_max = tl.max(m_s, axis=0)
    alpha_s = tl.where(l_s > 0.0, tl.math.exp2(m_s - global_max), 0.0)
    total_l = tl.sum(l_s * alpha_s, axis=0)
    o_s = tl.load(
        mid_o + base_slot[:, None] * HEAD_DIM + offs_d[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    total_o = tl.sum(o_s * alpha_s[:, None], axis=0)
    final_o = tl.where(total_l > 0.0, total_o / total_l, 0.0)
    tl.store(out + batch * so_b + head * so_h + offs_d * so_d, final_o)


def recommended_qsa_triton_num_splits(batch: int, num_kv_heads: int, topk: int) -> int:
    """Choose static Split-KV partition count tuned for Ampere/SM86 occupancy."""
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


def sparse_gqa_paged_decode_triton(
    q,
    k_cache,
    v_cache,
    req_to_token,
    req_indices,
    indices,
    kv_lens,
    scale,
    *,
    num_splits: int = 0,
    workspace=None,
):
    """Fused QSA paged decode straight from the pool without compact-KV gather."""
    batch, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    topk = indices.shape[-1]
    out = torch.empty_like(q)
    if batch == 0 or topk == 0:
        return out

    if num_splits <= 0:
        num_splits = recommended_qsa_triton_num_splits(batch, num_kv_heads, topk)

    tsuki_out = _try_tsuki_sm70_qsa_paged_decode(
        q,
        k_cache,
        v_cache,
        req_to_token,
        req_indices,
        indices,
        kv_lens,
        scale,
        num_splits,
        workspace,
    )
    if tsuki_out is not None:
        return tsuki_out

    fp8_sw = _needs_sw_fp8_e4m3(k_cache)
    k_arg = k_cache.view(torch.uint8) if fp8_sw else k_cache
    v_arg = v_cache.view(torch.uint8) if _needs_sw_fp8_e4m3(v_cache) else v_cache

    block_m = max(16, triton.next_power_of_2(group_size))
    block_n = 32
    split_size = ((triton.cdiv(topk, num_splits) + block_n - 1) // block_n) * block_n

    needed_partials = batch * num_q_heads * num_splits
    if num_splits > 1:
        if workspace is None or workspace[0].numel() < needed_partials:
            mid_m = torch.empty(needed_partials, dtype=torch.float32, device=q.device)
            mid_l = torch.empty(needed_partials, dtype=torch.float32, device=q.device)
            mid_o = torch.empty(
                (needed_partials, head_dim), dtype=torch.float32, device=q.device
            )
        else:
            mid_m, mid_l, mid_o = workspace
    else:
        mid_m = q
        mid_l = q
        mid_o = q

    _sparse_gqa_paged_decode_split[(batch, num_kv_heads, num_splits)](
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
        out,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        req_to_token.stride(0),
        req_to_token.stride(1),
        indices.stride(0),
        indices.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        NUM_SPLITS=num_splits,
        SPLIT_SIZE=split_size,
        FP8_E4M3_SW=fp8_sw,
        num_warps=4,
        num_stages=2,
    )
    if num_splits > 1:
        _sparse_gqa_paged_decode_reduce[(batch, num_q_heads)](
            mid_m,
            mid_l,
            mid_o,
            out,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            NUM_Q_HEADS=num_q_heads,
            HEAD_DIM=head_dim,
            NUM_SPLITS=num_splits,
            SPLIT_PAD=triton.next_power_of_2(num_splits),
            num_warps=4,
        )
    return out


def sparse_gqa_paged_prefill_triton(
    q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q
):
    """Chunk-prefill sparse attention that reads K/V in place from the KV pool.

    Same entry geometry as ``sparse_gqa_fwd_interface_triton_ck`` (``cu_q`` and
    ``kv_lens`` per entry, ``indices`` are logical positions of the entry's
    request), but no packed copy of each request's context: entry ``e``'s
    position ``t`` is read from pool slot
    ``slot_table[e % slot_table.shape[0], t]``. Prefill CP passes two entries
    per request (zigzag prev blocks, then next blocks) over one table row per
    request. ``max_q`` is the longest entry's query count, from host lengths.
    The selected tokens, the current chunk's included, must already be in the
    pool.

    The slots are resolved in a pass of their own: looking them up inside the
    attention loop puts a second dependent load in front of every K/V load and
    made the kernel 1.5x slower."""
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    num_entries = cu_q.shape[0] - 1
    out = torch.empty_like(q)
    if total_q == 0 or num_entries == 0:
        return out
    indices = indices[:total_q]
    topk = indices.shape[-1]
    assert indices.ndim == 2 and indices.stride(-1) == 1
    assert slot_table.stride(-1) == 1
    slots = torch.empty((total_q, topk), dtype=slot_table.dtype, device=indices.device)
    _resolve_prefill_slots[(max_q, num_entries)](
        indices,
        slots,
        cu_q,
        slot_table,
        slot_table.shape[0],
        topk,
        indices.stride(0),
        slots.stride(0),
        slot_table.stride(0),
        BLOCK=triton.next_power_of_2(topk),
        num_warps=4,
    )
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    fp8_sw = _needs_sw_fp8_e4m3(k_cache)
    k_arg = k_cache.view(torch.uint8) if fp8_sw else k_cache
    v_arg = v_cache.view(torch.uint8) if _needs_sw_fp8_e4m3(v_cache) else v_cache
    _sparse_gqa_chunk_prefill[(max_q, num_entries * num_kv_heads)](
        q,
        k_arg,
        v_arg,
        out,
        slots,
        cu_q,
        cu_q,
        kv_lens,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        slots.stride(0),
        0,
        slots.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=True,
        FP8_E4M3_SW=fp8_sw,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def tsuki_luna_resolve_qsa_prefill_slots_int64(
    indices: torch.Tensor,
    slot_table: torch.Tensor,
    cu_q: torch.Tensor,
    max_q: int,
    total_q: int,
) -> torch.Tensor:
    """Resolve logical top-k indices to int64 KV-pool slots for the SM70 HMMA path.

    Mirrors the internal ``_resolve_prefill_slots`` pass of
    ``sparse_gqa_paged_prefill_triton`` but emits int64 (the SM70 HMMA
    kernel's slots contract) for ``total_q`` rows. ``-1`` marks padding.
    """
    topk = indices.shape[-1]
    num_entries = cu_q.shape[0] - 1
    tsuki_luna_slots = torch.empty(
        (total_q, topk), dtype=torch.int64, device=indices.device
    )
    _resolve_prefill_slots[(max_q, num_entries)](
        indices,
        tsuki_luna_slots,
        cu_q,
        slot_table,
        slot_table.shape[0],
        topk,
        indices.stride(0),
        tsuki_luna_slots.stride(0),
        slot_table.stride(0),
        BLOCK=triton.next_power_of_2(topk),
        num_warps=4,
    )
    return tsuki_luna_slots


def precompile_sparse_gqa_paged_prefill(
    k_cache, v_cache, num_q_heads: int, head_dim: int, topk: int, q_dtype, offsets_dtype
) -> None:
    """Run every tile config of ``_get_best_config`` once, on rows that select nothing."""
    device = k_cache.device
    kv_lens = torch.zeros(1, dtype=torch.int32, device=device)
    slot_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    for total_q in [1] + [limit + 1 for limit, _ in _config_table()[:-1]]:
        sparse_gqa_paged_prefill_triton(
            torch.zeros((total_q, num_q_heads, head_dim), dtype=q_dtype, device=device),
            k_cache,
            v_cache,
            slot_table,
            torch.full((total_q, topk), -1, dtype=torch.int32, device=device),
            torch.tensor([0, total_q], dtype=offsets_dtype, device=device),
            kv_lens,
            1.0,
            max_q=total_q,
        )


@triton.jit
def _topk_valid_counts(
    seq_lens,
    indices,
    counts,
    topk: tl.constexpr,
    stride_i: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_TOPK)
    length = tl.load(seq_lens + row)
    positions = tl.load(
        indices + row * stride_i + cols,
        mask=cols < topk,
        other=-1,
    )
    valid = (positions >= 0) & (positions < length)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def _fa2_prefix_sum(counts, cu_k, batch, BLOCK_B: tl.constexpr):
    rows = tl.arange(0, BLOCK_B)
    valid_rows = rows < batch
    row_counts = tl.load(counts + rows, mask=valid_rows, other=0)
    tl.store(cu_k, 0)
    tl.store(cu_k + rows + 1, tl.cumsum(row_counts, 0), mask=valid_rows)


def qwen_sparse_fa2_cu_seqlens_triton(
    seq_lens, indices, counts, cu_k, batch, topk, block_b: Optional[int] = None
):
    block_b = block_b or triton.next_power_of_2(batch)
    # One request per program: Triton caps a tile at 1M elements,
    # which [next_pow2(topk), next_pow2(batch)] exceeds at topk=2051, batch=512.
    _topk_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )
    # Prefix sum is only over the batch dimension and remains a small 1-D
    # tensor, including during CUDA graph capture.
    _fa2_prefix_sum[(1,)](
        counts,
        cu_k,
        batch,
        BLOCK_B=block_b,
        num_warps=8,
    )


@triton.jit
def _compact_kv(
    k,
    v,
    k_scales,
    v_scales,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    pad_cols,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ZERO_FILL: tl.constexpr,
    FP8_E4M3_SW: tl.constexpr = False,
    FP4: tl.constexpr = False,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    )
    # 64-bit element offsets: slot * heads * dim exceeds int32 once the pool holds
    # more than 2^31 / (heads * dim) tokens (~4.2M for 2 x 256), which an FP8 pool
    # on one GPU does reach.
    src = slots.to(tl.int64)[:, None] * heads * dim + head * dim + dims[None, :]
    dst = (
        (pack_start + cols).to(tl.int64)[:, None] * heads * dim
        + head * dim
        + dims[None, :]
    )
    load_mask = valid[:, None] & (dims[None, :] < dim)
    if ZERO_FILL:
        # Strided (page-aligned) packing: the paged decode kernel reads whole pages,
        # so every slot in [valid_count, pad_cols) must hold zeros, never stale bytes.
        # `valid_count` here is the row's page-aligned stride, not its valid count, so
        # the store covers the full region while the load stays limited to valid rows.
        store_mask = (cols < pad_cols)[:, None] & (dims[None, :] < dim)
    else:
        store_mask = load_mask
    # Dequantize while gathering: the scratch is allocated in the query dtype, so an
    # FP8 pool is read as fp8 and stored as bf16. The QSA backend writes the pool
    # without per-tensor k/v scales (see set_kv_buffer calls in
    # qwen_sparse_attn_backend.py), so no scale is applied here either.
    out_dtype = out_k.dtype.element_ty
    if FP8_E4M3_SW:
        keys = _decode_fp8_e4m3fn(tl.load(k + src, mask=load_mask, other=0))
        values = _decode_fp8_e4m3fn(tl.load(v + src, mask=load_mask, other=0))
    elif FP4:
        row = slots.to(tl.int64)[:, None] * heads + head
        code = row * (dim // 2) + dims[None, :] // 2
        sf = row * (dim // 16) + dims[None, :] // 16
        high = dims[None, :] % 2 == 1
        keys = dequant_compressed_kv_fp4(
            tl.load(k + code, mask=load_mask, other=0),
            high,
            tl.load(k_scales + sf, mask=load_mask, other=0),
        )
        values = dequant_compressed_kv_fp4(
            tl.load(v + code, mask=load_mask, other=0),
            high,
            tl.load(v_scales + sf, mask=load_mask, other=0),
        )
    else:
        keys = tl.load(k + src, mask=load_mask, other=0.0)
        values = tl.load(v + src, mask=load_mask, other=0.0)
    tl.store(out_k + dst, keys.to(out_dtype), mask=store_mask)
    tl.store(out_v + dst, values.to(out_dtype), mask=store_mask)


def qwen_sparse_valid_counts_triton(seq_lens, indices, counts, batch, topk):
    """Valid-count pass alone, without the packed cu_seqlens prefix sum."""
    _topk_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )


def qwen_sparse_kv_extraction_compact_triton(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    batch,
    topk,
    zero_fill_cols: int = 0,
    k_scales=None,
    v_scales=None,
):
    """Gather the selected K/V rows into ``out_k``/``out_v``.

    ``zero_fill_cols`` > 0 selects the strided (page-aligned) layout used by the paged
    decode kernel: row ``b`` owns ``[cu_k[b], cu_k[b] + zero_fill_cols)`` and every slot
    past its valid rows is zero-filled. Paged kernels read whole pages and multiply the
    masked probabilities into V, so stale or uninitialized bytes there (NaN/Inf bit
    patterns) would otherwise leak into the output. ``0`` keeps the compact layout for
    the varlen fallback, whose rows are packed back-to-back.

    ``out_k``/``out_v`` may use a wider dtype than the pool (bf16 scratch for an FP8
    pool); rows are converted while gathering.

    Both layouts assume the valid entries of each ``indices`` row are contiguous at
    the front (``expand_qsa_block_indices`` sorts them that way): ``valid_count`` is a
    count, not a mask, so a ``-1`` in the middle of a row would shift the packing.
    """
    fp4 = k_scales is not None
    _, heads, dim = k.shape
    if fp4:
        assert k.is_contiguous() and v.is_contiguous()
        assert k_scales.is_contiguous() and v_scales.is_contiguous()
        dim *= 2
    fp8_sw = (not fp4) and _needs_sw_fp8_e4m3(k)
    k_arg = k.view(torch.uint8) if fp8_sw else k
    v_arg = v.view(torch.uint8) if ((not fp4) and _needs_sw_fp8_e4m3(v)) else v
    block_topk = 16
    zero_fill = zero_fill_cols > 0
    num_cols = zero_fill_cols if zero_fill else topk
    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](
        k_arg,
        v_arg,
        k_scales if fp4 else k_arg,
        v_scales if fp4 else v_arg,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        out_k,
        out_v,
        topk,
        heads,
        dim,
        req_to_token.stride(0),
        indices.stride(0),
        num_cols,
        BLOCK_TOPK=block_topk,
        BLOCK_D=triton.next_power_of_2(dim),
        ZERO_FILL=zero_fill,
        FP8_E4M3_SW=fp8_sw,
        FP4=fp4,
        num_warps=8,
    )


@triton.jit
def _fa3_page_table(
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    page_table,
    cache_seqlens,
    topk,
    width,
    req_stride,
    idx_stride,
    table_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    length = tl.load(seq_lens + row)
    req = tl.load(req_indices + row).to(tl.int64)
    positions = tl.load(
        indices + row.to(tl.int64) * idx_stride + cols, mask=cols < topk, other=-1
    )
    valid = (positions >= 0) & (positions < length)
    valid_i32 = valid.to(tl.int32)
    count = tl.sum(valid_i32, axis=0)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    )
    table_row = page_table + row.to(tl.int64) * table_stride
    tl.store(table_row + tl.cumsum(valid_i32, axis=0) - 1, slots, mask=valid)
    tl.store(
        table_row + cols, tl.zeros_like(slots), mask=(cols >= count) & (cols < width)
    )
    tl.store(cache_seqlens + row, count)


def qwen_sparse_fa3_page_table_triton(
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
) -> None:
    """Page table for FA3 paged attention with page size 1 over the KV pool.

    ``indices`` int32 ``[rows, topk]`` holds request-relative positions; entry
    ``p`` of row ``r`` is valid when ``0 <= p < seq_lens[r]``. Row ``r`` of
    ``page_table`` (int32 ``[rows, width >= topk]``) receives the pool slots
    ``req_to_token[req_indices[r], p]`` of its valid entries, compacted in order,
    then zeros up to ``width``; ``cache_seqlens[r]`` (int32) receives the count.
    Unlike the packed path, valid entries need not be contiguous.
    """
    rows, topk = indices.shape
    width = page_table.shape[1]
    assert width >= topk and page_table.stride(1) == 1 and indices.stride(1) == 1
    if rows == 0:
        return
    _fa3_page_table[(rows,)](
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        page_table,
        cache_seqlens,
        topk,
        width,
        req_to_token.stride(0),
        indices.stride(0),
        page_table.stride(0),
        BLOCK=triton.next_power_of_2(width),
        num_warps=8,
    )


@triton.jit
def _gather_fp4_kv_paged(
    k,
    v,
    k_scales,
    v_scales,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    out_k,
    out_v,
    out_k_scales,
    out_v_scales,
    q,
    out_q,
    counts,
    q_stride_b,
    q_stride_h,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    page: tl.constexpr,
    stride: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    group: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_COUNT: tl.constexpr,
    BLOCK_GROUP: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(seq_lens + batch)
    if block == 0:
        if head == 0:
            count = 0
            for start in range(0, topk, BLOCK_COUNT):
                count_cols = start + tl.arange(0, BLOCK_COUNT)
                count_positions = tl.load(
                    indices + batch * idx_stride + count_cols,
                    mask=count_cols < topk,
                    other=-1,
                )
                count_valid = (count_positions >= 0) & (count_positions < length)
                count += tl.sum(count_valid.to(tl.int32), axis=0)
            tl.store(counts + batch, count)
        q_heads = head * group + tl.arange(0, BLOCK_GROUP)[:, None]
        q_dims = tl.arange(0, dim)[None, :]
        q_mask = q_heads < (head + 1) * group
        q_values = tl.load(
            q + batch.to(tl.int64) * q_stride_b + q_heads * q_stride_h + q_dims,
            mask=q_mask,
        )
        tl.store(
            out_q + (batch.to(tl.int64) * heads * group + q_heads) * dim + q_dims,
            tl.clamp(q_values.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv),
            mask=q_mask,
        )
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    req = tl.load(req_indices + batch)
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    ).to(tl.int64)
    src = (slots * heads + head)[:, None]
    rows = batch.to(tl.int64) * stride + cols
    token = rows % page
    dst = (((rows // page) * heads + head) * page + token)[:, None]
    load = valid[:, None]
    store = (cols < stride)[:, None]

    codes = tl.arange(0, dim // 2)[None, :]
    tl.store(
        out_k + dst * (dim // 2) + codes,
        tl.load(k + src * (dim // 2) + codes, mask=load, other=0),
        mask=store,
    )
    tl.store(
        out_v + dst * (dim // 2) + codes,
        tl.load(v + src * (dim // 2) + codes, mask=load, other=0),
        mask=store,
    )
    blocks = tl.arange(0, dim // 16)[None, :]
    tl.store(
        out_k_scales + dst * (dim // 16) + blocks,
        tl.load(k_scales + src * (dim // 16) + blocks, mask=load, other=0),
        mask=store,
    )
    lane = (token % 4)[:, None]
    tl.store(
        out_v_scales + (dst - lane) * (dim // 16) + blocks * 4 + lane,
        tl.load(v_scales + src * (dim // 16) + blocks, mask=load, other=0),
        mask=store,
    )


def qwen_sparse_fp4_kv_gather_paged_triton(
    k,
    v,
    k_scales,
    v_scales,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    out_k,
    out_v,
    out_k_scales,
    out_v_scales,
    q,
    out_q,
    counts,
    batch,
    topk,
    stride,
    page,
):
    _, heads, half_dim = k.shape
    dim = half_dim * 2
    group = q.shape[1] // heads
    assert stride % page == 0 and page % 4 == 0
    assert dim >= 64 and dim & (dim - 1) == 0
    assert q.shape[1] == heads * group and q.shape[2] == dim and q.stride(2) == 1
    assert out_q.is_contiguous() and out_q.dtype == torch.float8_e4m3fn
    assert out_q.shape == q.shape and counts.dtype == torch.int32
    assert q.shape[0] == batch and counts.shape[0] >= batch
    for t in (k, v, k_scales, v_scales, out_k, out_v, out_k_scales, out_v_scales):
        assert t.is_contiguous() and t.dtype == torch.uint8
    block_topk = 16
    _gather_fp4_kv_paged[(batch, heads, triton.cdiv(stride, block_topk))](
        k,
        v,
        k_scales,
        v_scales,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        out_k,
        out_v,
        out_k_scales,
        out_v_scales,
        q,
        out_q,
        counts,
        q.stride(0),
        q.stride(1),
        topk,
        heads,
        dim,
        page,
        stride,
        req_to_token.stride(0),
        indices.stride(0),
        group,
        BLOCK_TOPK=block_topk,
        BLOCK_COUNT=min(triton.next_power_of_2(topk), 1024),
        BLOCK_GROUP=max(triton.next_power_of_2(group), 2),
        num_warps=4,
    )


__all__ = [
    "pack_qsa_prefill_kv",
    "qwen_sparse_fa2_cu_seqlens_triton",
    "qwen_sparse_fa3_page_table_triton",
    "qwen_sparse_valid_counts_triton",
    "qwen_sparse_fp4_kv_gather_paged_triton",
    "qwen_sparse_kv_extraction_compact_triton",
    "recommended_qsa_triton_num_splits",
    "sparse_gqa_decode_splitk_triton",
    "sparse_gqa_fwd_interface_triton",
    "sparse_gqa_fwd_interface_triton_ck",
    "sparse_gqa_packed_decode_triton",
    "sparse_gqa_paged_decode_triton",
    "sparse_gqa_paged_prefill_triton",
    "tsuki_luna_resolve_qsa_prefill_slots_int64",
]
