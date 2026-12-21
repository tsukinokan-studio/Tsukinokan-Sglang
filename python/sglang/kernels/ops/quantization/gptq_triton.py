# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM
# vllm/model_executor/kernels/linear/mixed_precision/rdna_hybrid_w4a16.py.
"""Triton W4A16 kernels for GPTQ checkpoints on ROCm.

GPTQ checkpoints pack weights along K as [K/8, N]. They are repacked once at
load time to the ExLlama-shuffled [N, K/8] layout read by the GEMM below.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

GPTQ_TRITON_SUPPORTED_GROUP_SIZES = {-1, 32, 64, 128, 256}

# Offline-tuned on Radeon 8060S (gfx1151), ROCm 7.2.4, Triton 3.5.1.
# Key: (M bucket, K, N), value: (BLOCK_M, BLOCK_N, BLOCK_K, warps, stages).
_GFX1151_W4A16_CONFIGS = {
    (8, 5120, 16384): (16, 64, 128, 4, 1),
    (8, 17408, 5120): (16, 32, 128, 2, 1),
    (12, 5120, 16384): (16, 64, 128, 4, 1),
    (12, 5120, 14336): (32, 16, 128, 2, 1),
    (12, 5120, 34816): (16, 32, 128, 2, 1),
    (12, 17408, 5120): (16, 32, 128, 2, 1),
    (16, 5120, 16384): (16, 64, 128, 4, 1),
    (16, 5120, 34816): (16, 32, 128, 2, 1),
    (16, 17408, 5120): (16, 32, 128, 2, 1),
    (64, 5120, 16384): (64, 32, 128, 4, 1),
    (64, 5120, 96): (128, 64, 64, 8, 2),
    (64, 6144, 5120): (128, 32, 128, 4, 1),
    (64, 5120, 14336): (64, 64, 128, 4, 1),
    (64, 5120, 34816): (64, 64, 128, 4, 1),
    (64, 17408, 5120): (64, 64, 128, 4, 1),
    (128, 5120, 16384): (128, 64, 64, 8, 2),
    (128, 5120, 96): (64, 32, 128, 4, 1),
    (128, 6144, 5120): (128, 32, 128, 4, 1),
    (128, 5120, 14336): (128, 64, 64, 8, 2),
    (128, 5120, 34816): (128, 64, 64, 8, 2),
    (128, 17408, 5120): (128, 64, 64, 8, 2),
    (512, 5120, 16384): (128, 128, 64, 8, 2),
    (512, 6144, 5120): (128, 64, 64, 8, 2),
    (512, 5120, 14336): (128, 128, 64, 8, 2),
    (512, 17408, 5120): (128, 256, 32, 8, 2),
    (1024, 5120, 16384): (128, 128, 64, 8, 2),
    (1024, 6144, 5120): (128, 128, 64, 8, 2),
    (1024, 5120, 14336): (128, 256, 32, 8, 2),
    (1024, 5120, 34816): (128, 512, 32, 16, 2),
    (1024, 17408, 5120): (128, 128, 64, 8, 2),
    (4096, 5120, 16384): (128, 256, 32, 8, 2),
    (4096, 5120, 96): (64, 128, 32, 4, 3),
    (4096, 5120, 14336): (128, 256, 32, 8, 2),
    (4096, 5120, 34816): (128, 256, 32, 8, 2),
}


@functools.cache
def _is_gfx1151() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0]
    return arch.startswith("gfx1151")


def _gfx1151_w4a16_config(
    m: int, k: int, n: int, group_size: int
) -> tuple[int, int, int, int, int] | None:
    if group_size != 128 or not _is_gfx1151():
        return None
    if m in (8, 12, 16):
        bucket = m
    elif m <= 32:
        return None
    elif m <= 64:
        bucket = 64
    elif m <= 128:
        bucket = 128
    elif m <= 512:
        bucket = 512
    elif m <= 1024:
        bucket = 1024
    elif m <= 4096:
        bucket = 4096
    else:
        return None
    return _GFX1151_W4A16_CONFIGS.get((bucket, k, n))


@triton.jit
def _repack_gptq_w4_to_skinny_kernel(
    source,
    destination,
    K8,
    N,
    BLOCK_K8: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Transpose GPTQ words and apply the ExLlama nibble shuffle."""
    offs_k8 = tl.program_id(0) * BLOCK_K8 + tl.arange(0, BLOCK_K8)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    source_offsets = offs_k8[:, None] * N + offs_n[None, :]
    word = tl.load(
        source + source_offsets,
        mask=(offs_k8[:, None] < K8) & (offs_n[None, :] < N),
        other=0,
    )

    shuffled = word & 0x0000000F
    shuffled |= (word & 0x00000F00) >> 4
    shuffled |= (word & 0x000F0000) >> 8
    shuffled |= (word & 0x0F000000) >> 12
    shuffled |= (word & 0x000000F0) << 12
    shuffled |= (word & 0x0000F000) << 8
    shuffled |= (word & 0x00F00000) << 4
    shuffled |= word & -0x10000000

    destination_offsets = offs_n[None, :] * K8 + offs_k8[:, None]
    tl.store(
        destination + destination_offsets,
        shuffled,
        mask=(offs_k8[:, None] < K8) & (offs_n[None, :] < N),
    )


def repack_gptq_w4_to_skinny(qweight: torch.Tensor, k: int) -> torch.Tensor:
    """Convert [K/8, N] sequential GPTQ words to [N, K/8] ExLlama words."""
    if qweight.dtype != torch.int32 or qweight.ndim != 2:
        raise ValueError("GPTQ skinny kernels require a 2D int32 qweight")
    if k % 8 != 0 or qweight.shape[0] != k // 8:
        raise ValueError(
            f"Unexpected GPTQ qweight shape {tuple(qweight.shape)} for K={k}"
        )

    k8, n = qweight.shape
    output = torch.empty((n, k8), dtype=qweight.dtype, device=qweight.device)
    block_k8 = 32
    block_n = 32
    grid = (triton.cdiv(k8, block_k8), triton.cdiv(n, block_n))
    _repack_gptq_w4_to_skinny_kernel[grid](
        qweight,
        output,
        k8,
        n,
        BLOCK_K8=block_k8,
        BLOCK_N=block_n,
    )
    return output


@triton.jit
def _gptq_w4a16_dequant_kernel(
    b_ptr,
    scales_ptr,
    zeros_ptr,
    out_ptr,
    N,
    K,
    K8,
    num_groups,
    group_size,
    HAS_ZP: tl.constexpr,
    ZP_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Unpack ExLlama-shuffled [N, K/8] INT4 weights into [N, K].

    Reuses the exact nibble shuffle, +1 zero-point bias and ZP_BIAS of
    ``_gptq_w4a16_skinny_gemm_kernel`` so the result is bit-identical to the
    in-kernel unpacking, but pays the dequantization cost once into a
    contiguous buffer instead of inside every M-tile's K loop.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K

    shifts = (tl.arange(0, 8) // 2) * 4 + (tl.arange(0, 8) % 2) * 16
    shifts = tl.reshape(
        tl.broadcast_to(shifts[None, :], (BLOCK_K // 8, 8)),
        (BLOCK_K,),
    )
    shifts = tl.broadcast_to(shifts[None, :], (BLOCK_N, BLOCK_K))

    offs_k8 = pid_k * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
    b_packed = tl.load(
        b_ptr + offs_n[:, None] * K8 + offs_k8[None, :],
        mask=mask_n[:, None] & (offs_k8[None, :] < K8),
        other=0,
    )
    b = tl.interleave(b_packed, b_packed)
    b = tl.interleave(b, b)
    b = tl.interleave(b, b)
    b = (b >> shifts) & 0xF

    # Element-wise group lookup keeps every supported group size correct,
    # including group_size=-1 (num_groups=1) and a partial K tail where the
    # computed group index would otherwise read past the last group.
    group_idx = offs_k // group_size
    scales = tl.load(
        scales_ptr + offs_n[:, None] * num_groups + group_idx[None, :],
        mask=mask_n[:, None] & mask_k[None, :],
        other=1.0,
    )
    if HAS_ZP:
        zero_word = tl.load(
            zeros_ptr + (offs_n[:, None] // 8) * num_groups + group_idx[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0,
        )
        # AutoGPTQ stores qzeros biased by one: unpacked 7 means zp 8.
        zero = ((zero_word >> (4 * (offs_n % 8)[:, None])) & 0xF) + 1
        b = (b - zero).to(scales.dtype) * scales
    else:
        b = (b - ZP_BIAS).to(scales.dtype) * scales

    out_offsets = offs_n[:, None].to(tl.int64) * K + offs_k[None, :]
    tl.store(
        out_ptr + out_offsets,
        b.to(out_ptr.type.element_ty),
        mask=mask_n[:, None] & mask_k[None, :],
    )


def _gptq_w4a16_dequant(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    n: int,
    k: int,
    num_groups: int,
    effective_group_size: int,
    zp_bias: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack [N, K/8] ExLlama-shuffled INT4 weights into [N, K] out_dtype."""
    weight = torch.empty((n, k), dtype=out_dtype, device=qweight.device)
    block_n = 64
    block_k = min(128, effective_group_size)
    grid = (triton.cdiv(n, block_n), triton.cdiv(k, block_k))
    _gptq_w4a16_dequant_kernel[grid](
        qweight,
        scales,
        qzeros if qzeros is not None else scales,
        weight,
        n,
        k,
        k // 8,
        num_groups,
        effective_group_size,
        HAS_ZP=qzeros is not None,
        ZP_BIAS=zp_bias,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return weight


@triton.jit
def _gptq_w4a16_skinny_gemm_kernel(
    a_ptr,
    b_ptr,
    scales_ptr,
    zeros_ptr,
    c_ptr,
    M,
    N,
    K,
    K8,
    num_groups,
    group_size,
    HAS_ZP: tl.constexpr,
    ZP_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """W4A16 GEMM reading ExLlama-shuffled [N, K/8] weights."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # M * K and M * N can exceed int32 for long-context prefill.
    offs_m_i64 = offs_m.to(tl.int64)

    shifts = (tl.arange(0, 8) // 2) * 4 + (tl.arange(0, 8) % 2) * 16
    shifts = tl.reshape(
        tl.broadcast_to(shifts[None, :], (BLOCK_K // 8, 8)),
        (BLOCK_K,),
    )
    shifts = tl.broadcast_to(shifts[None, :], (BLOCK_N, BLOCK_K))
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k_start * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(
            a_ptr + offs_m_i64[:, None] * K + offs_k[None, :],
            mask=(offs_m[:, None] < M) & mask_k[None, :],
            other=0.0,
        )

        offs_k8 = k_start * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
        b_packed = tl.load(
            b_ptr + offs_n[:, None] * K8 + offs_k8[None, :],
            mask=(offs_n[:, None] < N) & (offs_k8[None, :] < K8),
            other=0,
        )
        b = tl.interleave(b_packed, b_packed)
        b = tl.interleave(b, b)
        b = tl.interleave(b, b)
        b = (b >> shifts) & 0xF

        group_idx = (k_start * BLOCK_K) // group_size
        scales = tl.load(
            scales_ptr + offs_n * num_groups + group_idx,
            mask=offs_n < N,
            other=1.0,
        )
        if HAS_ZP:
            zero_word = tl.load(
                zeros_ptr + (offs_n // 8) * num_groups + group_idx,
                mask=offs_n < N,
                other=0,
            )
            # AutoGPTQ stores qzeros biased by one: unpacked 7 means zp 8.
            zero = ((zero_word >> (4 * (offs_n % 8))) & 0xF) + 1
            b = (b - zero[:, None]).to(scales.dtype) * scales[:, None]
        else:
            b = (b - ZP_BIAS).to(scales.dtype) * scales[:, None]

        accumulator += tl.dot(a, tl.trans(b), out_dtype=tl.float32)

    output = accumulator.to(c_ptr.type.element_ty)
    c_ptrs = c_ptr + offs_m_i64[:, None] * N + offs_n[None, :]
    tl.store(
        c_ptrs,
        output,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def _gptq_w4a16_splitk_gemv_kernel(
    a_ptr,
    b_ptr,
    scales_ptr,
    zeros_ptr,
    partials_ptr,
    N,
    K,
    K8,
    num_groups,
    group_size,
    k_blocks_per_split,
    HAS_ZP: tl.constexpr,
    ZP_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Write one FP32 Split-K partial per program without atomics."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    shifts = (tl.arange(0, 8) // 2) * 4 + (tl.arange(0, 8) % 2) * 16
    shifts = tl.reshape(
        tl.broadcast_to(shifts[None, :], (BLOCK_K // 8, 8)),
        (BLOCK_K,),
    )
    shifts = tl.broadcast_to(shifts[None, :], (BLOCK_N, BLOCK_K))

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    k_block_start = pid_k * k_blocks_per_split
    k_block_end = tl.minimum(k_block_start + k_blocks_per_split, tl.cdiv(K, BLOCK_K))

    for k_idx in range(k_block_start, k_block_end):
        offs_k = k_idx * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(a_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)

        offs_k8 = k_idx * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
        b_packed = tl.load(
            b_ptr + offs_n[:, None] * K8 + offs_k8[None, :],
            mask=mask_n[:, None] & (offs_k8[None, :] < K8),
            other=0,
        )
        b = tl.interleave(b_packed, b_packed)
        b = tl.interleave(b, b)
        b = tl.interleave(b, b)
        b = (b >> shifts) & 0xF

        group_idx = (k_idx * BLOCK_K) // group_size
        scales = tl.load(
            scales_ptr + offs_n * num_groups + group_idx,
            mask=mask_n,
            other=1.0,
        ).to(tl.float32)
        if HAS_ZP:
            zero_word = tl.load(
                zeros_ptr + (offs_n // 8) * num_groups + group_idx,
                mask=mask_n,
                other=0,
            )
            # AutoGPTQ stores qzeros biased by one: unpacked 7 means zp 8.
            zero = ((zero_word >> (4 * (offs_n % 8))) & 0xF) + 1
            b_f32 = (b - zero[:, None]).to(tl.float32) * scales[:, None]
        else:
            b_f32 = (b - ZP_BIAS).to(tl.float32) * scales[:, None]

        acc += tl.sum(a[None, :] * b_f32, axis=1)

    tl.store(
        partials_ptr + pid_k.to(tl.int64) * N + offs_n,
        acc,
        mask=mask_n,
    )


@triton.jit
def _gptq_w4a16_splitk_gemv_reduce_kernel(
    partials_ptr,
    out_ptr,
    N,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Reduce GEMV Split-K partials in fixed FP32 order and cast on store."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for split_idx in range(SPLIT_K):
        acc += tl.load(
            partials_ptr + split_idx * N + offs_n,
            mask=mask_n,
            other=0.0,
        )

    tl.store(out_ptr + offs_n, acc.to(out_ptr.type.element_ty), mask=mask_n)


@triton.jit
def _gptq_w4a16_splitk_gemm_kernel(
    a_ptr,
    b_ptr,
    scales_ptr,
    zeros_ptr,
    partials_ptr,
    M,
    N,
    K,
    K8,
    num_groups,
    group_size,
    k_blocks_per_split,
    HAS_ZP: tl.constexpr,
    ZP_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Write one FP32 Split-K partial per program without atomics."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m_i64 = offs_m.to(tl.int64)
    mask_m = offs_m < M
    mask_n = offs_n < N

    shifts = (tl.arange(0, 8) // 2) * 4 + (tl.arange(0, 8) % 2) * 16
    shifts = tl.reshape(
        tl.broadcast_to(shifts[None, :], (BLOCK_K // 8, 8)),
        (BLOCK_K,),
    )
    shifts = tl.broadcast_to(shifts[None, :], (BLOCK_N, BLOCK_K))

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_block_start = pid_k * k_blocks_per_split
    k_block_end = tl.minimum(k_block_start + k_blocks_per_split, tl.cdiv(K, BLOCK_K))

    for k_idx in range(k_block_start, k_block_end):
        offs_k = k_idx * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(
            a_ptr + offs_m_i64[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )

        offs_k8 = k_idx * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
        b_packed = tl.load(
            b_ptr + offs_n[:, None] * K8 + offs_k8[None, :],
            mask=mask_n[:, None] & (offs_k8[None, :] < K8),
            other=0,
        )
        b = tl.interleave(b_packed, b_packed)
        b = tl.interleave(b, b)
        b = tl.interleave(b, b)
        b = (b >> shifts) & 0xF

        group_idx = (k_idx * BLOCK_K) // group_size
        scales = tl.load(
            scales_ptr + offs_n * num_groups + group_idx,
            mask=mask_n,
            other=1.0,
        )
        if HAS_ZP:
            zero_word = tl.load(
                zeros_ptr + (offs_n // 8) * num_groups + group_idx,
                mask=mask_n,
                other=0,
            )
            # AutoGPTQ stores qzeros biased by one: unpacked 7 means zp 8.
            zero = ((zero_word >> (4 * (offs_n % 8))) & 0xF) + 1
            b = (b - zero[:, None]).to(scales.dtype) * scales[:, None]
        else:
            b = (b - ZP_BIAS).to(scales.dtype) * scales[:, None]

        accumulator += tl.dot(a, tl.trans(b.to(a.dtype)), out_dtype=tl.float32)

    partial_ptrs = (
        partials_ptr
        + pid_k.to(tl.int64) * M * N
        + offs_m_i64[:, None] * N
        + offs_n[None, :]
    )
    tl.store(
        partial_ptrs,
        accumulator,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _gptq_w4a16_splitk_gemm_reduce_kernel(
    partials_ptr,
    out_ptr,
    M,
    N,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Reduce GEMM Split-K partials in fixed FP32 order and cast on store."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m_i64 = offs_m.to(tl.int64)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for split_idx in range(SPLIT_K):
        acc += tl.load(
            partials_ptr
            + split_idx * M.to(tl.int64) * N
            + offs_m_i64[:, None] * N
            + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        )

    tl.store(
        out_ptr + offs_m_i64[:, None] * N + offs_n[None, :],
        acc.to(out_ptr.type.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@functools.lru_cache(maxsize=None)
def _cuda_device_capability(device: torch.device) -> tuple[int, int, int]:
    """Return ``(major, minor, num_sms)`` for a CUDA device.

    Cached because the W4A16 decode dispatch queries it once per layer per
    forward; the capability and SM count never change at runtime.
    """
    major, minor = torch.cuda.get_device_capability(device)
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return major, minor, num_sms


def _is_sm70_cuda(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, minor, _ = _cuda_device_capability(device)
    return major == 7 and minor == 0


def gptq_w4a16_skinny_gemm(
    input: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    qzeros: torch.Tensor | None = None,
    zp_bias: int = 8,
) -> torch.Tensor:
    """Run W4A16 GEMV/GEMM from the ExLlama-shuffled [N, K/8] weight layout."""
    if input.ndim != 2 or input.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("GPTQ skinny Triton expects a 2D fp16/bf16 input")
    input = input.contiguous()
    if not qweight.is_contiguous() or not scales.is_contiguous():
        raise ValueError("GPTQ skinny weights and scales must be contiguous")

    m, k = input.shape
    n, k8 = qweight.shape
    effective_group_size = k if group_size == -1 else group_size
    if k8 != k // 8:
        raise ValueError(
            f"Unexpected skinny qweight shape {tuple(qweight.shape)} for K={k}"
        )
    if k % effective_group_size != 0:
        raise ValueError(
            f"GPTQ input size {k} is not divisible by group size {effective_group_size}"
        )
    num_groups = k // effective_group_size
    if scales.shape != (n, num_groups):
        raise ValueError(
            f"Unexpected skinny scales shape {tuple(scales.shape)}; "
            f"expected {(n, num_groups)}"
        )
    if qzeros is not None and qzeros.shape != (n // 8, num_groups):
        raise ValueError(
            f"Unexpected skinny qzeros shape {tuple(qzeros.shape)}; "
            f"expected {(n // 8, num_groups)}"
        )

    # ROCm/HIP also reports device.type == "cuda", so torch.version.hip has to
    # be checked to tell NVIDIA CUDA apart (mirrors _is_gfx1151). Only NVIDIA CUDA
    # takes the split-K and SM70 dequant+cuBLAS paths; ROCm keeps its tuned tiles.
    is_cuda = input.device.type == "cuda" and torch.version.hip is None
    is_sm70 = _is_sm70_cuda(input.device)

    if is_cuda and is_sm70 and 1 <= m <= 8 and k >= 512:
        from sglang.kernels.ops.quantization.sm70_w4a16_cuda import (
            sm70_w4a16_exllama_gemv,
            sm70_w4a16_supported,
        )

        if sm70_w4a16_supported(input, qweight, scales, group_size, qzeros):
            return sm70_w4a16_exllama_gemv(
                input, qweight, scales, group_size, qzeros, zp_bias
            )

    # Wave 1-A: SM70 dense W4A16 for M > 8 (CONC verify steps, prefill). The
    # fused split-K Triton GEMM idles the V100 once M spans several M-tiles, so
    # dequantize once to fp16 and let cuBLAS FP16 Tensor Core HGEMM take it.
    # Falls through to the Triton paths below whenever the gate says no.
    if is_cuda and is_sm70 and m > 8 and k >= 512 and input.dtype == torch.float16:
        from sglang.kernels.ops.quantization.sm70_w4a16_cuda import (
            can_use_sm70_w4a16_exllama_matmul,
            sm70_w4a16_exllama_matmul,
        )

        if can_use_sm70_w4a16_exllama_matmul(
            input, qweight, scales, group_size, qzeros
        ):
            return sm70_w4a16_exllama_matmul(
                input, qweight, scales, group_size, qzeros, zp_bias=zp_bias
            )

    # For low-concurrency decode on CUDA (especially V100 SM70 with 80 SMs),
    # Split-K keeps all SMs saturated without writing dequantized weights to HBM.
    if is_cuda and m == 1 and k >= 512:
        if is_sm70:
            # V100 (SM70): 80 SMs, ~900 GB/s HBM2, 96KB shared memory.
            # A 32-wide N tile gives each of the 128 threads 2 packed weight
            # words per k-iteration (more memory-level parallelism than the
            # 16-wide ROCm tile), and split-K targets 2 resident CTAs per SM.
            # For N >= 1024 the grid cdiv(N, block_n) * split_k then always
            # saturates all 80 SMs (>= 80 CTAs, 160 where the grid allows).
            block_n = 32
            target_ctas = 2 * _cuda_device_capability(input.device)[2]
        else:
            block_n = 32 if n >= 2048 else 16
            target_ctas = 128
        block_k = min(64, effective_group_size)
        num_k_blocks = triton.cdiv(k, block_k)
        grid_n = triton.cdiv(n, block_n)
        # split_k <= 16 and k_blocks_per_split >= 1 keep every split non-empty.
        split_k = min(16, max(1, triton.cdiv(target_ctas, grid_n)), num_k_blocks)
        if split_k > 1:
            k_blocks_per_split = triton.cdiv(num_k_blocks, split_k)
            actual_splits = triton.cdiv(num_k_blocks, k_blocks_per_split)
            partials = torch.empty(
                (actual_splits, m, n), dtype=torch.float32, device=input.device
            )
            _gptq_w4a16_splitk_gemv_kernel[(grid_n, actual_splits)](
                input,
                qweight,
                scales,
                qzeros if qzeros is not None else scales,
                partials,
                n,
                k,
                k8,
                num_groups,
                effective_group_size,
                k_blocks_per_split,
                HAS_ZP=qzeros is not None,
                ZP_BIAS=zp_bias,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
                num_stages=2 if is_sm70 else 1,
            )
            output = torch.empty((m, n), dtype=input.dtype, device=input.device)
            _gptq_w4a16_splitk_gemv_reduce_kernel[(grid_n,)](
                partials,
                output,
                n,
                SPLIT_K=actual_splits,
                BLOCK_N=block_n,
                num_warps=4,
            )
            return output

    if is_cuda and 1 < m <= 16 and k >= 512:
        block_m = 16
        block_n = 32
        block_k = min(64, effective_group_size)
        num_k_blocks = triton.cdiv(k, block_k)
        grid_m = triton.cdiv(m, block_m)
        grid_n = triton.cdiv(n, block_n)
        if is_sm70:
            # V100 (SM70): target 2 resident CTAs per SM; allow up to 16
            # splits so small-N shapes can still reach 80+ CTAs.
            target_ctas = 2 * _cuda_device_capability(input.device)[2]
            max_split_k = 16
        else:
            target_ctas = 128
            max_split_k = 8
        # split_k <= 16 and k_blocks_per_split >= 1 keep every split non-empty
        # while cdiv(M, block_m) * cdiv(N, block_n) * split_k saturates 80 SMs.
        split_k = min(
            max_split_k,
            max(1, triton.cdiv(target_ctas, grid_m * grid_n)),
            num_k_blocks,
        )
        if split_k > 1:
            k_blocks_per_split = triton.cdiv(num_k_blocks, split_k)
            actual_splits = triton.cdiv(num_k_blocks, k_blocks_per_split)
            partials = torch.empty(
                (actual_splits, m, n), dtype=torch.float32, device=input.device
            )
            _gptq_w4a16_splitk_gemm_kernel[(grid_m, grid_n, actual_splits)](
                input,
                qweight,
                scales,
                qzeros if qzeros is not None else scales,
                partials,
                m,
                n,
                k,
                k8,
                num_groups,
                effective_group_size,
                k_blocks_per_split,
                HAS_ZP=qzeros is not None,
                ZP_BIAS=zp_bias,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
                num_stages=2 if is_sm70 else 1,
            )
            output = torch.empty((m, n), dtype=input.dtype, device=input.device)
            _gptq_w4a16_splitk_gemm_reduce_kernel[(grid_m, grid_n)](
                partials,
                output,
                m,
                n,
                SPLIT_K=actual_splits,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=4,
            )
            return output

    # V100 (SM70) prefill: unpacking once into a contiguous input-dtype buffer
    # and handing the GEMM to cuBLAS HMMA avoids per-M-tile INT4 bit-unpacking.
    # That one-off dequant (and its extra HBM round-trip) only pays off once the
    # GEMM clearly spans several M-tiles, so the fused kernel keeps m < 128.
    if is_cuda and is_sm70 and m >= 128:
        weight_fp16 = _gptq_w4a16_dequant(
            qweight,
            scales,
            qzeros,
            n,
            k,
            num_groups,
            effective_group_size,
            zp_bias,
            input.dtype,
        )
        return torch.matmul(input, weight_fp16.t())

    tuned_config = (
        None if is_cuda else _gfx1151_w4a16_config(m, k, n, effective_group_size)
    )
    num_stages = 2 if is_sm70 else None
    if tuned_config is not None:
        block_m, block_n, block_k, num_warps, num_stages = tuned_config
    elif is_sm70:
        # V100 SM70: 96KB max shared memory, HMMA 16x16x16.
        if m <= 32:
            block_m, block_n, block_k, num_warps = 32, 64, 64, 4
        elif m <= 128:
            block_m, block_n, block_k, num_warps = 64, 64, 64, 4
        else:
            block_m, block_n, block_k, num_warps = 64, 128, 32, 8
    else:
        if m <= 32:
            block_m, block_n, block_k, num_warps = 32, 32, 128, 4
        elif m <= 64:
            block_m, block_n, block_k, num_warps = 64, 64, 32, 4
        elif m <= 128:
            if k >= 2 * n:
                block_m, block_n, block_k, num_warps = 64, 16, 64, 1
            elif n > k:
                block_m, block_n, block_k, num_warps = 64, 64, 64, 4
            else:
                block_m, block_n, block_k, num_warps = 64, 32, 64, 4
        elif m <= 1024:
            if k >= 2 * n:
                block_m, block_n, block_k, num_warps = 64, 64, 64, 4
            elif n >= 4 * k:
                block_m, block_n, block_k, num_warps = 128, 64, 64, 8
            else:
                block_m, block_n, block_k, num_warps = 64, 128, 32, 4
        elif k >= 2 * n:
            block_m, block_n, block_k, num_warps = 128, 512, 32, 16
        else:
            block_m, block_n, block_k, num_warps = 128, 64, 64, 8
    block_k = min(block_k, effective_group_size)

    output = torch.empty((m, n), dtype=input.dtype, device=input.device)
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    launch_kwargs = {} if num_stages is None else {"num_stages": num_stages}
    _gptq_w4a16_skinny_gemm_kernel[grid](
        input,
        qweight,
        scales,
        qzeros if qzeros is not None else scales,
        output,
        m,
        n,
        k,
        k8,
        num_groups,
        effective_group_size,
        HAS_ZP=qzeros is not None,
        ZP_BIAS=zp_bias,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        **launch_kwargs,
    )
    return output
