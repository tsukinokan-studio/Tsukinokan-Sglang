# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Shared software FP8 E4M3FN KV-cache decode helpers for pre-Ada (< SM89) GPUs.

Triton refuses to compile kernels receiving ``fp8e4nv`` tensor pointers on CUDA
architectures below SM89 (including Tesla V100 / SM70).  Callers pass
``float8_e4m3fn`` KV pools as ``uint8`` views and decode tiles inside the
kernel with exact IEEE 754 bit operations (preserving all 254 finite values
including signed zeros and subnormals, and mapping ``0x7F``/``0xFF`` to quiet
NaN).  For FP16 queries, decoding straight to IEEE FP16 halves register usage
versus an FP32 intermediate (all finite E4M3FN values fit exactly in FP16:
range +/-448, min subnormal 2^-9).
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl


@functools.lru_cache(maxsize=16)
def _is_pre_sm89_cuda_index(index: int) -> bool:
    try:
        return tuple(torch.cuda.get_device_capability(index)) < (8, 9)
    except Exception:
        return False


def is_pre_sm89_cuda(t_or_device) -> bool:
    """True on NVIDIA CUDA devices below SM89 (e.g. V100 SM70)."""
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if isinstance(t_or_device, torch.Tensor):
        if not t_or_device.is_cuda:
            return False
        index = t_or_device.device.index
    elif isinstance(t_or_device, torch.device):
        if t_or_device.type != "cuda":
            return False
        index = t_or_device.index
    else:
        index = t_or_device
    if index is None:
        index = torch.cuda.current_device()
    return _is_pre_sm89_cuda_index(index)


def needs_sw_fp8_kv(t: torch.Tensor) -> bool:
    """True when a ``float8_e4m3fn`` CUDA tensor needs software decoding (< SM89)."""
    if t.dtype != torch.float8_e4m3fn or not t.is_cuda:
        return False
    return is_pre_sm89_cuda(t)


def maybe_u8_view(t: torch.Tensor, enabled: bool) -> torch.Tensor:
    """View a tensor as raw ``uint8`` bytes when software FP8 decoding is active."""
    return t.view(torch.uint8) if enabled else t


@triton.jit
def decode_fp8_e4m3fn_to_fp16(raw_u8):
    """Exact IEEE 754 FP8 E4M3FN (uint8) -> IEEE FP16 decode."""
    raw = raw_u8.to(tl.uint16)
    sign = (raw & 0x80) << 8
    mag = raw & 0x7F
    # Bias shift: FP8 E4M3 (7) -> FP16 (15) is 2^-8; lift by 2^8 = 256.0h so
    # both normals and subnormals land on their exact IEEE FP16 encodings.
    raw_bits = (sign | (mag << 7)).to(tl.uint16)
    lifted = raw_bits.to(tl.float16, bitcast=True) * tl.full((), 256.0, tl.float16)
    qnan = (sign | 0x7E00).to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.where(mag == 0x7F, qnan, lifted)


@triton.jit
def decode_fp8_e4m3fn_to_dtype(raw_u8, target_dtype: tl.constexpr):
    """Exact IEEE 754 FP8 E4M3FN (uint8) -> ``target_dtype`` decode."""
    if target_dtype == tl.float16:
        return decode_fp8_e4m3fn_to_fp16(raw_u8)
    raw = raw_u8.to(tl.int32)
    sign = (raw >> 7) & 1
    exp = (raw >> 3) & 0xF
    mant = raw & 0x7
    sub_abs = mant.to(tl.float32) * (1.0 / 512.0)
    sub_val = tl.where(sign != 0, -sub_abs, sub_abs)
    norm_bits = (sign << 31) | ((exp + 120) << 23) | (mant << 20)
    norm_val = norm_bits.to(tl.float32, bitcast=True)
    val = tl.where(exp == 0, sub_val, norm_val)
    val = tl.where((exp == 15) & (mant == 7), float("nan"), val)
    return val.to(target_dtype)


@triton.jit
def encode_fp32_to_fp8_e4m3fn(x_f32):
    """Exact saturating IEEE 754 FP8 E4M3FN RNE encoder (returns ``uint8``).

    Handles normals, subnormals (``2^-9 .. 7 * 2^-9``), seamless subnormal->normal
    rounding at ``2^-6``, signed zero (``-0.0 -> 0x80``), saturation of
    overflow / ``±inf`` to ``±448.0`` (``0x7E`` / ``0xFE``), and NaN -> ``0x7F``.
    """
    bits = x_f32.to(tl.uint32, bitcast=True)
    sign_u8 = ((bits >> 24) & 0x80).to(tl.uint8)
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    is_ovf = abs_bits >= 0x43E00000  # >= 448.0 or +/-inf

    # Subnormal + boundary region (|x| < 2^-6): scale by 2^9 (exact) and round
    # to nearest even integer via FP32 magic bias 1.5 * 2^23 (0x4B400000).
    x_abs = tl.abs(x_f32)
    q_u32 = (x_abs * 512.0 + 12582912.0).to(tl.uint32, bitcast=True) - 0x4B400000
    sub_u8 = q_u32.to(tl.uint8)

    # Normal region (2^-6 <= |x| < 448.0): re-bias exp (127 -> 7) and RNE at bit 20.
    f_exp = ((abs_bits >> 23) & 0xFF) - 120
    f_mant = abs_bits & 0x007FFFFF
    lsb = (f_mant >> 20) & 1
    rounded = (f_exp << 23) + f_mant + 0x7FFFF + lsb
    norm_u8 = (rounded >> 20).to(tl.uint8)

    mag_u8 = tl.where(abs_bits < 0x3C800000, sub_u8, norm_u8)
    mag_u8 = tl.where(is_ovf, tl.full(mag_u8.shape, 0x7E, tl.uint8), mag_u8)
    out_u8 = sign_u8 | mag_u8
    return tl.where(is_nan, tl.full(out_u8.shape, 0x7F, tl.uint8), out_u8)


@triton.jit
def _tsuki_luna_scale_and_encode_fp8(
    val, scale_val, scale_ptr, SCALE_IS_TENSOR: tl.constexpr, HAS_SCALE: tl.constexpr
):
    val_f32 = val.to(tl.float32)
    if HAS_SCALE:
        if SCALE_IS_TENSOR:
            sc = tl.load(scale_ptr).to(val.dtype).to(tl.float32)
            val_f32 = tl.div_rn(val_f32, sc)
        else:
            val_f32 = val_f32 * tl.div_rn(1.0, scale_val)
    return encode_fp32_to_fp8_e4m3fn(val_f32)


@triton.jit
def _tsuki_luna_set_kv_buffer_fp8_kernel(
    k_src_ptr,
    v_src_ptr,
    k_dst_ptr,
    v_dst_ptr,
    loc_ptr,
    k_scale_ptr,
    v_scale_ptr,
    k_scale_val,
    v_scale_val,
    k_src_stride0,
    v_src_stride0,
    k_dst_stride0,
    v_dst_stride0,
    k_dst_page_stride,
    k_dst_head_stride,
    k_dst_off_stride,
    v_dst_page_stride,
    v_dst_head_stride,
    v_dst_off_stride,
    num_tokens,
    size_limit,
    K_ROW_DIM: tl.constexpr,
    V_ROW_DIM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    USE_HND: tl.constexpr,
    HAS_K_SCALE: tl.constexpr,
    HAS_V_SCALE: tl.constexpr,
    K_SCALE_IS_TENSOR: tl.constexpr,
    V_SCALE_IS_TENSOR: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if tok >= num_tokens:
        return
    slot = tl.load(loc_ptr + tok).to(tl.int64)
    if slot < 0 or slot >= size_limit:
        return

    offs = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    k_mask = offs < K_ROW_DIM
    if tile * BLOCK_N < K_ROW_DIM:
        k_val = tl.load(
            k_src_ptr + tok * k_src_stride0 + offs, mask=k_mask, other=0.0
        )
        k_u8 = _tsuki_luna_scale_and_encode_fp8(
            k_val, k_scale_val, k_scale_ptr, K_SCALE_IS_TENSOR, HAS_K_SCALE
        )
        if USE_HND:
            page = slot // PAGE_SIZE
            in_p = slot % PAGE_SIZE
            head = offs // HEAD_DIM
            dim = offs % HEAD_DIM
            k_dst_off = (
                page * k_dst_page_stride
                + head * k_dst_head_stride
                + in_p * k_dst_off_stride
                + dim
            )
        else:
            k_dst_off = slot * k_dst_stride0 + offs
        tl.store(k_dst_ptr + k_dst_off, k_u8, mask=k_mask)

    v_mask = offs < V_ROW_DIM
    if tile * BLOCK_N < V_ROW_DIM:
        v_val = tl.load(
            v_src_ptr + tok * v_src_stride0 + offs, mask=v_mask, other=0.0
        )
        v_u8 = _tsuki_luna_scale_and_encode_fp8(
            v_val, v_scale_val, v_scale_ptr, V_SCALE_IS_TENSOR, HAS_V_SCALE
        )
        if USE_HND:
            page = slot // PAGE_SIZE
            in_p = slot % PAGE_SIZE
            head = offs // V_HEAD_DIM
            dim = offs % V_HEAD_DIM
            v_dst_off = (
                page * v_dst_page_stride
                + head * v_dst_head_stride
                + in_p * v_dst_off_stride
                + dim
            )
        else:
            v_dst_off = slot * v_dst_stride0 + offs
        tl.store(v_dst_ptr + v_dst_off, v_u8, mask=v_mask)


@triton.jit
def _tsuki_luna_set_kv_buffer_prefix_valid_fp8_kernel(
    k_src_ptr,
    v_src_ptr,
    k_dst_ptr,
    v_dst_ptr,
    loc_2d_ptr,
    commit_lens_ptr,
    k_scale_ptr,
    v_scale_ptr,
    k_scale_val,
    v_scale_val,
    k_src_stride_b,
    k_src_stride_s,
    v_src_stride_b,
    v_src_stride_s,
    k_dst_stride0,
    v_dst_stride0,
    loc_stride_b,
    loc_stride_s,
    K_ROW_DIM: tl.constexpr,
    V_ROW_DIM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_K_SCALE: tl.constexpr,
    HAS_V_SCALE: tl.constexpr,
    K_SCALE_IS_TENSOR: tl.constexpr,
    V_SCALE_IS_TENSOR: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bid = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2)
    commit_len = tl.load(commit_lens_ptr + bid)
    if row >= commit_len:
        return
    slot = tl.load(loc_2d_ptr + bid * loc_stride_b + row * loc_stride_s).to(tl.int64)
    if slot < 0:
        return
    offs = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    k_mask = offs < K_ROW_DIM
    if tile * BLOCK_N < K_ROW_DIM:
        k_val = tl.load(
            k_src_ptr + bid * k_src_stride_b + row * k_src_stride_s + offs,
            mask=k_mask,
            other=0.0,
        )
        k_u8 = _tsuki_luna_scale_and_encode_fp8(
            k_val, k_scale_val, k_scale_ptr, K_SCALE_IS_TENSOR, HAS_K_SCALE
        )
        if PAGE_SIZE > 1:
            page = slot // PAGE_SIZE
            in_p = slot % PAGE_SIZE
            head = offs // HEAD_DIM
            dim = offs % HEAD_DIM
            k_dst_off = (
                page * (k_dst_stride0)
                + head * (PAGE_SIZE * HEAD_DIM)
                + in_p * HEAD_DIM
                + dim
            )
        else:
            k_dst_off = slot * k_dst_stride0 + offs
        tl.store(k_dst_ptr + k_dst_off, k_u8, mask=k_mask)

    v_mask = offs < V_ROW_DIM
    if tile * BLOCK_N < V_ROW_DIM:
        v_val = tl.load(
            v_src_ptr + bid * v_src_stride_b + row * v_src_stride_s + offs,
            mask=v_mask,
            other=0.0,
        )
        v_u8 = _tsuki_luna_scale_and_encode_fp8(
            v_val, v_scale_val, v_scale_ptr, V_SCALE_IS_TENSOR, HAS_V_SCALE
        )
        if PAGE_SIZE > 1:
            page = slot // PAGE_SIZE
            in_p = slot % PAGE_SIZE
            head = offs // V_HEAD_DIM
            dim = offs % V_HEAD_DIM
            v_dst_off = (
                page * (v_dst_stride0)
                + head * (PAGE_SIZE * V_HEAD_DIM)
                + in_p * V_HEAD_DIM
                + dim
            )
        else:
            v_dst_off = slot * v_dst_stride0 + offs
        tl.store(v_dst_ptr + v_dst_off, v_u8, mask=v_mask)


def _unpack_fp8_scale(scale, ref_tensor: torch.Tensor):
    """Return ``(has_scale, is_cuda_tensor, tensor_ptr_or_dummy, float_val)``."""
    if scale is None:
        return False, False, ref_tensor, 1.0
    if isinstance(scale, (float, int)):
        return True, False, ref_tensor, float(scale)
    if isinstance(scale, torch.Tensor):
        if scale.is_cuda:
            return True, True, scale, 1.0
        return True, False, ref_tensor, float(scale.item())
    return True, False, ref_tensor, float(scale)


def triton_sm70_set_kv_buffer_fp8(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    loc: torch.Tensor,
    *,
    k_scale=None,
    v_scale=None,
    size_limit: int,
    use_hnd: bool = False,
    page_size: int = 1,
) -> None:
    """Single-launch non-mutating FP8 E4M3FN KV write into ``uint8`` pool."""
    num_tokens = cache_k.shape[0]
    if num_tokens == 0:
        return
    k_src = cache_k.view(num_tokens, -1) if cache_k.stride(-1) == 1 and cache_k.stride(1) == cache_k.shape[2] else cache_k.contiguous().view(num_tokens, -1)
    v_src = cache_v.view(num_tokens, -1) if cache_v.stride(-1) == 1 and cache_v.stride(1) == cache_v.shape[2] else cache_v.contiguous().view(num_tokens, -1)
    k_row_dim = k_src.shape[1]
    v_row_dim = v_src.shape[1]
    head_dim = cache_k.shape[-1]
    v_head_dim = cache_v.shape[-1]
    max_row = max(k_row_dim, v_row_dim)
    block_n = 1024 if max_row >= 1024 else max(128, triton.next_power_of_2(max_row))
    has_ks, ks_t, ks_ptr, ks_v = _unpack_fp8_scale(k_scale, k_src)
    has_vs, vs_t, vs_ptr, vs_v = _unpack_fp8_scale(v_scale, v_src)
    if use_hnd:
        kp, kh, ko = int(k_buf.stride(0)), int(k_buf.stride(1)), int(k_buf.stride(2))
        vp, vh, vo = int(v_buf.stride(0)), int(v_buf.stride(1)), int(v_buf.stride(2))
        ks0, vs0 = kp, vp
    else:
        ks0, vs0 = int(k_buf.stride(0)), int(v_buf.stride(0))
        kp = kh = ko = vp = vh = vo = 0
    _tsuki_luna_set_kv_buffer_fp8_kernel[
        (num_tokens, triton.cdiv(max_row, block_n))
    ](
        k_src,
        v_src,
        k_buf.view(torch.uint8),
        v_buf.view(torch.uint8),
        loc,
        ks_ptr,
        vs_ptr,
        ks_v,
        vs_v,
        int(k_src.stride(0)),
        int(v_src.stride(0)),
        ks0,
        vs0,
        kp,
        kh,
        ko,
        vp,
        vh,
        vo,
        num_tokens,
        int(size_limit),
        K_ROW_DIM=k_row_dim,
        V_ROW_DIM=v_row_dim,
        HEAD_DIM=head_dim,
        V_HEAD_DIM=v_head_dim,
        PAGE_SIZE=page_size,
        USE_HND=use_hnd,
        HAS_K_SCALE=has_ks,
        HAS_V_SCALE=has_vs,
        K_SCALE_IS_TENSOR=ks_t,
        V_SCALE_IS_TENSOR=vs_t,
        BLOCK_N=block_n,
        num_warps=4,
    )


def triton_sm70_set_kv_buffer_prefix_valid_fp8(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    loc_2d: torch.Tensor,
    commit_lens: torch.Tensor,
    *,
    k_scale=None,
    v_scale=None,
    page_size: int = 1,
    head_dim: int = 128,
    v_head_dim: int | None = None,
) -> None:
    """Single-launch SM70 prefix-valid FP8 E4M3FN KV write into ``uint8`` pool."""
    bs, seq_len = loc_2d.shape
    if bs == 0 or seq_len == 0:
        return
    if v_head_dim is None:
        v_head_dim = head_dim
    k_src = cache_k.reshape(bs, seq_len, -1)
    v_src = cache_v.reshape(bs, seq_len, -1)
    k_row_dim = k_src.shape[2]
    v_row_dim = v_src.shape[2]
    max_row = max(k_row_dim, v_row_dim)
    block_n = 1024 if max_row >= 1024 else max(128, triton.next_power_of_2(max_row))
    has_ks, ks_t, ks_ptr, ks_v = _unpack_fp8_scale(k_scale, k_src)
    has_vs, vs_t, vs_ptr, vs_v = _unpack_fp8_scale(v_scale, v_src)
    _tsuki_luna_set_kv_buffer_prefix_valid_fp8_kernel[
        (bs, seq_len, triton.cdiv(max_row, block_n))
    ](
        k_src,
        v_src,
        k_buf.view(torch.uint8),
        v_buf.view(torch.uint8),
        loc_2d,
        commit_lens,
        ks_ptr,
        vs_ptr,
        ks_v,
        vs_v,
        int(k_src.stride(0)),
        int(k_src.stride(1)),
        int(v_src.stride(0)),
        int(v_src.stride(1)),
        int(k_buf.stride(0)),
        int(v_buf.stride(0)),
        int(loc_2d.stride(0)),
        int(loc_2d.stride(1)),
        K_ROW_DIM=k_row_dim,
        V_ROW_DIM=v_row_dim,
        HEAD_DIM=head_dim,
        V_HEAD_DIM=v_head_dim,
        PAGE_SIZE=page_size,
        HAS_K_SCALE=has_ks,
        HAS_V_SCALE=has_vs,
        K_SCALE_IS_TENSOR=ks_t,
        V_SCALE_IS_TENSOR=vs_t,
        BLOCK_N=block_n,
        num_warps=4,
    )
