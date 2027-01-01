"""Power-of-two E4M3 index queries and paged keys for sparse MQA."""

import torch
import triton
import triton.language as tl

# Modified by Tsukinokan Studio (2027): reuse shared < SM89 FP8 E4M3FN bitwise codec.
from sglang.kernels.ops.quantization.fp8_e4m3fn_sw import (
    decode_fp8_e4m3fn,
    encode_fp8_e4m3fn,
)


def _use_sw_fp8(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.cuda.get_device_capability(t.device) < (8, 9)


@triton.jit
def _quantize(x):
    # Round the scale up to a power of two, with the same floor as act_quant.
    raw = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4) / 448.0
    bits = (raw.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = bits.to(tl.float32, bitcast=True)
    return (x / scale).to(tl.float8e4nv), scale


@triton.jit
def _quantize_sw(x):
    # Software E4M3FN encode for < SM89 without native fp8e4nv PTX conversion.
    raw = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4) / 448.0
    bits = (raw.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = bits.to(tl.float32, bitcast=True)
    return encode_fp8_e4m3fn(x / scale), scale


@triton.jit
def _quantize_queries(
    Q,
    W,
    Out,
    Weights,
    factor,
    stride_w,
    HEADS: tl.constexpr,
    PADDED: tl.constexpr,
    FP8_E4M3_SW: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    head = row % PADDED
    src = row // PADDED * HEADS + head
    cols = tl.arange(0, 128)
    if head >= HEADS:
        if FP8_E4M3_SW:
            tl.store(Out + row * 128 + cols, tl.zeros((128,), tl.uint8))
        else:
            tl.store(Out + row * 128 + cols, tl.zeros((128,), tl.float8e4nv))
        tl.store(Weights + row, 0.0)
        return
    x = tl.load(Q + src * 128 + cols).to(tl.float32)
    w = tl.load(W + row // PADDED * stride_w + head).to(tl.float32)
    if FP8_E4M3_SW:
        quant, scale = _quantize_sw(x)
    else:
        quant, scale = _quantize(x)
    tl.store(Out + row * 128 + cols, quant)
    tl.store(Weights + row, w * scale * factor)


def quantize_sparse_mqa_queries(q, weights, padded_heads: int, factor: float):
    """Fuse quantization, head padding and query-scale folding into one launch."""
    tokens, heads, dim = q.shape
    assert weights.stride(-1) == 1
    assert dim == 128 and heads <= padded_heads and weights.shape == (tokens, heads)
    out = torch.empty(
        (tokens, padded_heads, dim), device=q.device, dtype=torch.float8_e4m3fn
    )
    scaled = torch.empty((tokens, padded_heads), device=q.device, dtype=torch.float32)
    if tokens:
        use_sw = _use_sw_fp8(q)
        _quantize_queries[(tokens * padded_heads,)](
            q.contiguous(),
            weights,
            out.view(torch.uint8) if use_sw else out,
            scaled,
            factor,
            weights.stride(0),
            heads,
            padded_heads,
            FP8_E4M3_SW=use_sw,
            num_warps=1,
        )
    return out, scaled


@triton.jit
def _fused_indexer_k_norm_quant_store(
    K,
    Loc,
    Pages,
    Scales,
    W,
    Bias,
    eps,
    stride_k,
    PAGE: tl.constexpr,
    FP8_E4M3_SW: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Loc + row).to(tl.int64)
    if slot < 0:
        return
    page = slot // PAGE
    offset = slot % PAGE
    cols = tl.arange(0, 128)
    x = tl.load(K + row * stride_k + cols).to(tl.float32)
    x -= tl.sum(x, axis=0) / 128
    x *= tl.rsqrt(tl.sum(x * x, axis=0) / 128 + eps)
    x = x * tl.load(W + cols).to(tl.float32) + tl.load(Bias + cols).to(tl.float32)
    x_val = x.to(K.dtype.element_ty).to(tl.float32)
    if FP8_E4M3_SW:
        quant_u8, scale = _quantize_sw(x_val)
    else:
        quant, scale = _quantize(x_val)
        quant_u8 = quant.to(tl.uint8, bitcast=True)
    tl.store(
        Pages + page * PAGE * 132 + offset * 128 + cols,
        quant_u8,
    )
    tl.store(Scales + page * PAGE * 33 + PAGE * 32 + offset, scale)


def store_sparse_mqa_keys(buffer, loc, keys, norm):
    """Write each key and its FP32 scale into a DeepGEMM page."""
    assert keys.stride(-1) == 1
    assert keys.shape == (loc.numel(), 128) and buffer.is_contiguous()
    assert buffer.dtype == torch.uint8 and buffer.shape[1] == 64 * 132
    if loc.numel():
        _fused_indexer_k_norm_quant_store[(loc.numel(),)](
            keys,
            loc.contiguous(),
            buffer,
            buffer.view(torch.float32),
            norm.weight,
            norm.bias,
            norm.eps,
            keys.stride(0),
            64,
            FP8_E4M3_SW=_use_sw_fp8(keys),
            num_warps=1,
        )


@triton.jit
def _ordered_slots(
    Indices,
    Lengths,
    Starts,
    Requests,
    Pages,
    Out,
    stride,
    PAGE: tl.constexpr,
    TOPK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, TOPK)
    length = tl.load(Lengths + row)
    # Top-k breaks score ties deterministically but emits the selected set
    # in arrival order. Sort logical positions before applying physical pages
    # so moving a prefix in the cache does not change the reduction order.
    if length > TOPK:
        pos = tl.sort(tl.load(Indices + row * TOPK + cols) - tl.load(Starts + row))
    else:
        pos = cols
    if Pages is None:
        # Single-request FMHA indexes the dequantized workspace directly.
        # Its independent K/V block tables use the same token positions.
        tl.store(Out + row * (2 * TOPK) + cols, pos)
        tl.store(Out + row * (2 * TOPK) + TOPK + cols, pos)
    else:
        req = tl.load(Requests + row).to(tl.int64)
        valid = cols < length
        page = tl.load(Pages + req * stride + pos // PAGE, valid, 0)
        tl.store(Out + row * TOPK + cols, tl.where(valid, page * PAGE + pos % PAGE, -1))


def ordered_sparse_mqa_slots(indices, lengths, starts, requests, pages, page_size):
    rows, topk = indices.shape
    out = indices.new_empty((rows, 2, topk)) if pages is None else indices
    if rows:
        _ordered_slots[(rows,)](
            indices,
            lengths,
            starts,
            requests,
            pages,
            out,
            pages.stride(0) if pages is not None else 0,
            page_size,
            topk,
            num_warps=8,
        )
    return out


@triton.jit
def _fused_store_fp8_kv_block128(
    K, V, Loc, Rows, Scales, stride_k, stride_v, FP8_E4M3_SW: tl.constexpr = False
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    slot = tl.load(Loc + row).to(tl.int64)
    if slot < 0:
        return
    cols = tl.arange(0, 128)
    if group < 2:
        x = tl.load(K + row * stride_k + group * 128 + cols)
    else:
        x = tl.load(V + row * stride_v + (group - 2) * 128 + cols)
    if FP8_E4M3_SW:
        quant_u8, scale = _quantize_sw(x.to(tl.float32))
    else:
        quant, scale = _quantize(x.to(tl.float32))
        quant_u8 = quant.to(tl.uint8, bitcast=True)
    # FlashMLA consumes 512 E4M3 values followed by four FP32 scales.
    tl.store(Rows + slot * 528 + group * 128 + cols, quant_u8)
    tl.store(Scales + slot * 132 + 128 + group, scale)


def store_sparse_mqa_kv(rows, loc, k, v):
    assert k.stride(-1) == v.stride(-1) == 1 and rows.stride(0) == 528
    if loc.numel():
        _fused_store_fp8_kv_block128[(loc.numel(), 4)](
            k,
            v,
            loc.contiguous(),
            rows,
            rows.view(torch.float32),
            k.stride(0),
            v.stride(0),
            FP8_E4M3_SW=_use_sw_fp8(k),
            num_warps=1,
        )


@triton.jit
def _dequantize_kv_pages(
    Rows, Scales, Pages, K, V, FP8_E4M3_SW: tl.constexpr = False
):
    page = tl.program_id(0)
    slot = tl.load(Pages + page).to(tl.int64) * 64 + tl.program_id(1)
    cols = tl.arange(0, 256)
    dst = (page * 64 + tl.program_id(1)) * 256 + cols
    scale = Scales + slot * 132 + 128 + cols // 128
    if FP8_E4M3_SW:
        k = decode_fp8_e4m3fn(tl.load(Rows + slot * 528 + cols))
        v = decode_fp8_e4m3fn(tl.load(Rows + slot * 528 + 256 + cols))
    else:
        k = tl.load(Rows + slot * 528 + cols).to(tl.float32)
        v = tl.load(Rows + slot * 528 + 256 + cols).to(tl.float32)
    tl.store(K + dst, k * tl.load(scale))
    tl.store(V + dst, v * tl.load(scale + 2))


def dequantize_kv_pages(rows, pages):
    """Materialize the pages of a prefill chunk in HND layout."""
    k = torch.empty(
        (pages.numel(), 1, 64, 256), device=rows.device, dtype=torch.bfloat16
    )
    v = torch.empty_like(k)
    use_sw = _use_sw_fp8(rows)
    _dequantize_kv_pages[(pages.numel(), 64)](
        rows if use_sw else rows.view(torch.float8_e4m3fn),
        rows.view(torch.float32),
        pages,
        k,
        v,
        FP8_E4M3_SW=use_sw,
    )
    return k, v
