# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Fused activation Triton kernels for pre-SM75 (SM70 and older) GPUs.

Older CUDA devices cannot use the JIT/AOT fused activation kernels (which
require SM75+), so ``SiluAndMul``, ``GeluAndMul``, ``ReLU2``, and
``activation._activation_fallback_2d`` used to fall back to multi-kernel
pure-PyTorch implementations. This module replaces those fallbacks with single
fused Triton kernels: one launch, CUDA Graph capture safe, and correct for any
output dimension ``d`` by looping over ``d`` in ``BLOCK_D`` chunks.
"""

import torch
import triton
import triton.language as tl

# Inner loop chunk size for the output dimension. 1024 keeps the register
# footprint small; rows longer than one chunk are handled by the loop and
# rows shorter than one chunk by the mask.
_BLOCK_D = 1024


@triton.jit
def _tsuki_luna_silu_mul_kernel(
    x_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    d,
    clamp_limit,
    HAS_CLAMP: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One row of fused SiLU-and-mul (with optional symmetric clamp).

    ``x_ptr`` points at the first element of an input row of shape ``(2 * d)``
    and ``out_ptr`` at the first element of the corresponding output row of
    shape ``(d)``. Computes ``out[j] = silu(x[j]) * x[d + j]`` for ``j`` in
    ``[0, d)``, looping over ``d`` in chunks of ``BLOCK_D`` so any output
    dimension is supported.
    """
    moon_row_idx = tl.program_id(0)
    moon_x_row = x_ptr + moon_row_idx * stride_x_row
    moon_out_row = out_ptr + moon_row_idx * stride_out_row
    for offset in range(0, d, BLOCK_D):
        cols = offset + tl.arange(0, BLOCK_D)
        mask = cols < d
        tsuki_gate = tl.load(moon_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        tsuki_up = tl.load(moon_x_row + d + cols, mask=mask, other=0.0).to(tl.float32)
        tsuki_silu_gate = tsuki_gate * tl.sigmoid(tsuki_gate)
        if HAS_CLAMP:
            tsuki_silu_gate = tl.minimum(tsuki_silu_gate, clamp_limit)
            tsuki_up = tl.maximum(tl.minimum(tsuki_up, clamp_limit), -clamp_limit)
        out = (tsuki_silu_gate * tsuki_up).to(out_ptr.dtype.element_ty)
        tl.store(moon_out_row + cols, out, mask=mask)


@triton.jit
def _tsuki_luna_gelu_mul_kernel(
    x_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    d,
    APPROX_TANH: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One row of fused GeLU-and-mul (``approximate="tanh"`` or ``"none"``)."""
    moon_row_idx = tl.program_id(0)
    moon_x_row = x_ptr + moon_row_idx * stride_x_row
    moon_out_row = out_ptr + moon_row_idx * stride_out_row
    for offset in range(0, d, BLOCK_D):
        cols = offset + tl.arange(0, BLOCK_D)
        mask = cols < d
        tsuki_gate = tl.load(moon_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        tsuki_up = tl.load(moon_x_row + d + cols, mask=mask, other=0.0).to(tl.float32)
        if APPROX_TANH:
            # 2 * sigmoid(2 * z) - 1 == tanh(z), overflow-safe and libdevice-free.
            luna_z = 0.7978845608028654 * (
                tsuki_gate + 0.044715 * tsuki_gate * tsuki_gate * tsuki_gate
            )
            luna_gelu = 0.5 * tsuki_gate * (1.0 + (2.0 * tl.sigmoid(2.0 * luna_z) - 1.0))
        else:
            luna_gelu = 0.5 * tsuki_gate * (1.0 + tl.erf(tsuki_gate * 0.7071067811865475))
        out = (luna_gelu * tsuki_up).to(out_ptr.dtype.element_ty)
        tl.store(moon_out_row + cols, out, mask=mask)


@triton.jit
def _tsuki_luna_relu2_kernel(
    x_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    d,
    BLOCK_D: tl.constexpr,
):
    """One row of fused squared ReLU: ``max(0, x)^2``."""
    moon_row_idx = tl.program_id(0)
    moon_x_row = x_ptr + moon_row_idx * stride_x_row
    moon_out_row = out_ptr + moon_row_idx * stride_out_row
    for offset in range(0, d, BLOCK_D):
        cols = offset + tl.arange(0, BLOCK_D)
        mask = cols < d
        tsuki_val = tl.load(moon_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        tsuki_val = tl.maximum(tsuki_val, 0.0)
        out = (tsuki_val * tsuki_val).to(out_ptr.dtype.element_ty)
        tl.store(moon_out_row + cols, out, mask=mask)


def triton_silu_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    clamp_limit: float = 0.0,
) -> torch.Tensor:
    """``out = silu(x[..., :d]) * x[..., d:]`` with ``d = x.shape[-1] // 2``.

    When ``clamp_limit > 0``, ``silu(gate)`` is clamped to ``max=clamp_limit``
    and ``up`` is clamped to ``[-clamp_limit, clamp_limit]``.
    """
    d = x.shape[-1] // 2
    x_2d = x.reshape(-1, 2 * d)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    copy_back = False
    if out is None:
        out_2d = torch.empty((m, d), dtype=x.dtype, device=x.device)
    elif out.is_contiguous():
        out_2d = out.view(m, d)
    else:
        out_2d = torch.empty((m, d), dtype=out.dtype, device=out.device)
        copy_back = True
    has_clamp = clamp_limit > 0.0
    if m > 0:
        _tsuki_luna_silu_mul_kernel[(m,)](
            x_2d,
            out_2d,
            x_2d.stride(0),
            out_2d.stride(0),
            d,
            float(clamp_limit),
            HAS_CLAMP=has_clamp,
            BLOCK_D=_BLOCK_D,
            num_warps=4,
        )
    if copy_back:
        out.copy_(out_2d.view(out.shape))
        return out
    if out is not None:
        return out
    return out_2d.view(*x.shape[:-1], d)


def triton_gelu_and_mul(
    x: torch.Tensor,
    approximate: str = "none",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out = gelu(x[..., :d], approximate) * x[..., d:]`` for SM70."""
    if approximate not in ("tanh", "none"):
        raise ValueError(f"triton_gelu_and_mul only supports tanh or none, got {approximate}")
    d = x.shape[-1] // 2
    x_2d = x.reshape(-1, 2 * d)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    copy_back = False
    if out is None:
        out_2d = torch.empty((m, d), dtype=x.dtype, device=x.device)
    elif out.is_contiguous():
        out_2d = out.view(m, d)
    else:
        out_2d = torch.empty((m, d), dtype=out.dtype, device=out.device)
        copy_back = True
    if m > 0:
        _tsuki_luna_gelu_mul_kernel[(m,)](
            x_2d,
            out_2d,
            x_2d.stride(0),
            out_2d.stride(0),
            d,
            APPROX_TANH=(approximate == "tanh"),
            BLOCK_D=_BLOCK_D,
            num_warps=4,
        )
    if copy_back:
        out.copy_(out_2d.view(out.shape))
        return out
    if out is not None:
        return out
    return out_2d.view(*x.shape[:-1], d)


def triton_relu2(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``out = max(0, x)^2`` in a single fused Triton launch for SM70."""
    d = x.shape[-1]
    x_2d = x.reshape(-1, d)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    copy_back = False
    if out is None:
        out_2d = torch.empty((m, d), dtype=x.dtype, device=x.device)
    elif out.is_contiguous():
        out_2d = out.view(m, d)
    else:
        out_2d = torch.empty((m, d), dtype=out.dtype, device=out.device)
        copy_back = True
    if m > 0:
        _tsuki_luna_relu2_kernel[(m,)](
            x_2d,
            out_2d,
            x_2d.stride(0),
            out_2d.stride(0),
            d,
            BLOCK_D=_BLOCK_D,
            num_warps=4,
        )
    if copy_back:
        out.copy_(out_2d.view(out.shape))
        return out
    if out is not None:
        return out
    return out_2d.view(x.shape)