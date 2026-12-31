# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Fused RMSNorm Triton kernels for pre-SM75 CUDA devices (e.g. V100).

``sgl_kernel``'s CUDA RMSNorm family targets SM75 and newer; on SM70 the
``RMSNorm`` / ``GemmaRMSNorm`` layers would otherwise fall back to a ~8-op
PyTorch chain per norm. These kernels fuse the whole operation into a single
launch: the variance is accumulated in ``tl.float32``, the normalized output
is cast back to the input dtype, and the fused variant updates ``residual``
in place (``residual += x``) before normalizing the sum.

The optional ``weight_offset`` implements the Gemma convention
``norm(x) * (1 + weight)`` without materializing ``1 + weight``.

``num_groups > 1`` covers grouped norms (``grouped_gemma_rmsnorm``): ``x``
arrives flattened to ``(rows * num_groups, group_size)`` while ``weight`` keeps
its ``(num_groups * group_size,)`` layout, so every program normalizes its own
group and scales with weight slice ``pid % num_groups``. ``NUM_GROUPS`` is a
``tl.constexpr`` so single-group calls fold the branch away completely.

Design notes:
- One program per row. ``BLOCK_N`` covers the whole hidden size when
  ``N <= 8192`` (the row loop then runs exactly once); larger ``N`` uses a
  row-chunked two-pass loop with ``BLOCK_N = 8192``.
- CUDA-Graph safe: no host synchronization, no autotuning, fixed launch
  configuration, no per-call dynamic compilation.
"""

from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl

# Rows wider than this are processed with a chunked two-pass loop instead of a
# single in-register pass (keeps register pressure bounded on SM70).
_MAX_BLOCK_N = 8192


@triton.jit
def _tsuki_luna_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    n_cols,
    eps,
    weight_offset,
    NUM_GROUPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """``out = norm(x) * (weight + weight_offset)`` with fp32 variance."""
    moon_row_pid = tl.program_id(0)
    moon_row_start = moon_row_pid * n_cols
    if NUM_GROUPS == 1:
        moon_w_start = 0
    else:
        moon_w_start = (moon_row_pid % NUM_GROUPS) * n_cols

    # Pass 1: sum of squares over the row; the loop runs once when
    # N <= BLOCK_N and chunks the row otherwise.
    tsuki_sum_sq = 0.0
    for moon_start in range(0, n_cols, BLOCK_N):
        luna_cols = moon_start + tl.arange(0, BLOCK_N)
        tsuki_mask = luna_cols < n_cols
        luna_x = tl.load(x_ptr + moon_row_start + luna_cols, mask=tsuki_mask, other=0.0).to(tl.float32)
        tsuki_sum_sq += tl.sum(luna_x * luna_x, axis=0)
    tsuki_rstd = tl.rsqrt(tsuki_sum_sq / n_cols + eps)

    # Pass 2: normalize and scale; a single pass for N <= BLOCK_N.
    for moon_start in range(0, n_cols, BLOCK_N):
        luna_cols = moon_start + tl.arange(0, BLOCK_N)
        tsuki_mask = luna_cols < n_cols
        luna_x = tl.load(x_ptr + moon_row_start + luna_cols, mask=tsuki_mask, other=0.0).to(tl.float32)
        luna_w = tl.load(w_ptr + moon_w_start + luna_cols, mask=tsuki_mask, other=0.0).to(tl.float32)
        luna_out = luna_x * tsuki_rstd * (luna_w + weight_offset)
        tl.store(
            out_ptr + moon_row_start + luna_cols,
            luna_out.to(out_ptr.dtype.element_ty),
            mask=tsuki_mask,
        )


@triton.jit
def _tsuki_luna_fused_add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    n_cols,
    eps,
    weight_offset,
    BLOCK_N: tl.constexpr,
):
    """``residual += x`` in place, then ``x = norm(residual) * weight``.

    The updated residual is stored in its own dtype; the variance and the
    normalization use the fp32 sum (matching ``sgl_kernel.fused_add_rmsnorm``).
    """
    moon_row_pid = tl.program_id(0)
    moon_row_start = moon_row_pid * n_cols

    tsuki_sum_sq = 0.0
    for moon_start in range(0, n_cols, BLOCK_N):
        luna_cols = moon_start + tl.arange(0, BLOCK_N)
        tsuki_mask = luna_cols < n_cols
        luna_x = tl.load(x_ptr + moon_row_start + luna_cols, mask=tsuki_mask, other=0.0).to(tl.float32)
        luna_residual = tl.load(res_ptr + moon_row_start + luna_cols, mask=tsuki_mask, other=0.0).to(tl.float32)
        luna_sum = luna_x + luna_residual
        # Store the updated residual in its own dtype before normalizing.
        tl.store(
            res_ptr + moon_row_start + luna_cols,
            luna_sum.to(res_ptr.dtype.element_ty),
            mask=tsuki_mask,
        )
        tsuki_sum_sq += tl.sum(luna_sum * luna_sum, axis=0)
    tsuki_rstd = tl.rsqrt(tsuki_sum_sq / n_cols + eps)

    for moon_start in range(0, n_cols, BLOCK_N):
        luna_cols = moon_start + tl.arange(0, BLOCK_N)
        tsuki_mask = luna_cols < n_cols
        luna_sum = tl.load(res_ptr + moon_row_start + luna_cols, mask=tsuki_mask, other=0.0).to(tl.float32)
        luna_w = tl.load(w_ptr + luna_cols, mask=tsuki_mask, other=0.0).to(tl.float32)
        luna_out = luna_sum * tsuki_rstd * (luna_w + weight_offset)
        tl.store(
            x_ptr + moon_row_start + luna_cols,
            luna_out.to(x_ptr.dtype.element_ty),
            mask=tsuki_mask,
        )


def _launch_config(n_cols: int) -> Tuple[int, int]:
    """``(BLOCK_N, num_warps)`` for a row of ``n_cols`` elements."""
    block_n = min(max(32, triton.next_power_of_2(n_cols)), _MAX_BLOCK_N)
    num_warps = max(min(triton.next_power_of_2(triton.cdiv(n_cols, 256)), 32), 4)
    return block_n, num_warps


def triton_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: Optional[torch.Tensor] = None,
    weight_offset: float = 0.0,
    out: Optional[torch.Tensor] = None,
    num_groups: int = 1,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Fused RMSNorm in one kernel launch, for pre-SM75 CUDA devices."""
    num_groups = int(num_groups)
    if num_groups < 1:
        raise ValueError(f"num_groups must be >= 1, got {num_groups}")
    if residual is not None and (out is not None or num_groups != 1):
        raise ValueError(
            "out and num_groups > 1 are only supported without residual"
        )

    n = x.shape[-1]
    if n == 0:
        raise ValueError("triton_rmsnorm requires a non-empty last dimension")
    if weight.numel() != n * num_groups:
        expected = (
            f"input size {n}"
            if num_groups == 1
            else f"input size {n} x {num_groups} groups"
        )
        raise ValueError(f"weight size {weight.numel()} does not match {expected}")

    orig_shape = x.shape
    residual_orig_shape = residual.shape if residual is not None else None
    if x.dim() != 2 or not x.is_contiguous():
        x = x.contiguous().reshape(-1, n)
    if residual is not None:
        if residual.dim() != 2 or not residual.is_contiguous():
            residual = residual.contiguous().reshape(-1, n)
        if residual.shape[0] != x.shape[0]:
            raise ValueError("residual must match x in shape")
    if not weight.is_contiguous():
        weight = weight.contiguous()
    weight = weight.reshape(-1)

    block_n, num_warps = _launch_config(n)
    n_rows = x.shape[0]

    if residual is not None:
        if n_rows != 0:
            _tsuki_luna_fused_add_rmsnorm_kernel[(n_rows,)](
                x,
                residual,
                weight,
                n,
                eps,
                weight_offset,
                BLOCK_N=block_n,
                num_warps=num_warps,
            )
        return x.reshape(orig_shape), residual.reshape(residual_orig_shape)

    if out is None:
        out_kernel = torch.empty_like(x)
        wrote_into_caller = False
    elif out.numel() != x.numel():
        raise ValueError(
            f"out holds {out.numel()} elements, expected {x.numel()}"
        )
    elif out.is_contiguous():
        out_kernel = out.view(x.shape)
        wrote_into_caller = True
    else:
        out_kernel = torch.empty(x.shape, dtype=out.dtype, device=out.device)
        wrote_into_caller = False

    if n_rows != 0:
        _tsuki_luna_rmsnorm_kernel[(n_rows,)](
            x,
            weight,
            out_kernel,
            n,
            eps,
            weight_offset,
            NUM_GROUPS=num_groups,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

    if out is None:
        return out_kernel.reshape(orig_shape)
    if not wrote_into_caller:
        out.copy_(out_kernel.view(out.shape))
    return out


@triton.jit
def _tsuki_luna_layernorm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    n_cols,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-launch fp32-accumulated LayerNorm for pre-SM75 CUDA devices."""
    moon_row_pid = tl.program_id(0).to(tl.int64)
    moon_row_start = moon_row_pid * n_cols
    tsuki_sum = 0.0
    for moon_start in range(0, n_cols, BLOCK_N):
        luna_cols = moon_start + tl.arange(0, BLOCK_N)
        tsuki_mask = luna_cols < n_cols
        luna_x = tl.load(
            x_ptr + moon_row_start + luna_cols, mask=tsuki_mask, other=0.0
        ).to(tl.float32)
        tsuki_sum += tl.sum(luna_x, axis=0)
    tsuki_mean = tsuki_sum / n_cols

    tsuki_var_sum = 0.0
    for moon_start in range(0, n_cols, BLOCK_N):
        luna_cols = moon_start + tl.arange(0, BLOCK_N)
        tsuki_mask = luna_cols < n_cols
        luna_x = tl.load(
            x_ptr + moon_row_start + luna_cols, mask=tsuki_mask, other=0.0
        ).to(tl.float32)
        luna_diff = tl.where(tsuki_mask, luna_x - tsuki_mean, 0.0)
        tsuki_var_sum += tl.sum(luna_diff * luna_diff, axis=0)
    tsuki_rstd = tl.rsqrt(tsuki_var_sum / n_cols + eps)

    for moon_start in range(0, n_cols, BLOCK_N):
        luna_cols = moon_start + tl.arange(0, BLOCK_N)
        tsuki_mask = luna_cols < n_cols
        luna_x = tl.load(
            x_ptr + moon_row_start + luna_cols, mask=tsuki_mask, other=0.0
        ).to(tl.float32)
        luna_out = (luna_x - tsuki_mean) * tsuki_rstd
        if HAS_WEIGHT:
            luna_w = tl.load(w_ptr + luna_cols, mask=tsuki_mask, other=0.0).to(
                tl.float32
            )
            luna_out = luna_out * luna_w
        if HAS_BIAS:
            luna_b = tl.load(b_ptr + luna_cols, mask=tsuki_mask, other=0.0).to(
                tl.float32
            )
            luna_out = luna_out + luna_b
        tl.store(
            out_ptr + moon_row_start + luna_cols,
            luna_out.to(out_ptr.dtype.element_ty),
            mask=tsuki_mask,
        )


def triton_layernorm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused LayerNorm in one kernel launch, storing directly in ``x.dtype``."""
    n = x.shape[-1]
    if n == 0:
        raise ValueError("triton_layernorm requires a non-empty last dimension")
    orig_shape = x.shape
    if x.dim() != 2 or not x.is_contiguous():
        x = x.contiguous().reshape(-1, n)
    n_rows = x.shape[0]
    block_n, num_warps = _launch_config(n)
    out_kernel = torch.empty_like(x) if out is None else out.view(x.shape)
    if n_rows != 0:
        _tsuki_luna_layernorm_kernel[(n_rows,)](
            x,
            weight if weight is not None else x,
            bias if bias is not None else x,
            out_kernel,
            n,
            eps,
            HAS_WEIGHT=(weight is not None),
            HAS_BIAS=(bias is not None),
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    return out_kernel.reshape(orig_shape)