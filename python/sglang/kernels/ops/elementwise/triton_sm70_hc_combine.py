# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
"""Fused HyperConnection combine Triton kernel for pre-SM75 (SM70 and older) GPUs.

Replaces the multi-op PyTorch fp32 fallback in ``hc_combine.py`` with a
cuBLAS Tensor-Core gate projection followed by a single fused Triton kernel
that computes ``a = 2 * sigmoid(logit / hc_count)`` and
``out[m, c*H + i] = residual[m, c*H + i] + a * block_output[m, i]`` in
fp32 registers without materializing any full-size fp32 intermediate buffers.
"""

import torch
import triton
import triton.language as tl

_BLOCK_H = 1024


@triton.jit
def _tsuki_luna_hc_combine_kernel(
    y_ptr,
    r_ptr,
    logits_ptr,
    out_ptr,
    stride_y_m,
    stride_r_m,
    stride_l_m,
    stride_l_c,
    stride_out_m,
    hc_count,
    hidden_size,
    BLOCK_H: tl.constexpr,
):
    """Fused gated residual combine for one (row m, branch c) tile."""
    moon_m = tl.program_id(0)
    moon_c = tl.program_id(1)

    tsuki_logit = tl.load(
        logits_ptr + moon_m * stride_l_m + moon_c * stride_l_c
    ).to(tl.float32)
    tsuki_gate = 2.0 * tl.sigmoid(tsuki_logit / hc_count)

    y_row = y_ptr + moon_m * stride_y_m
    r_branch = r_ptr + moon_m * stride_r_m + moon_c * hidden_size
    out_branch = out_ptr + moon_m * stride_out_m + moon_c * hidden_size

    for offset in range(0, hidden_size, BLOCK_H):
        cols = offset + tl.arange(0, BLOCK_H)
        mask = cols < hidden_size
        moon_r = tl.load(r_branch + cols, mask=mask, other=0.0).to(tl.float32)
        moon_y = tl.load(y_row + cols, mask=mask, other=0.0).to(tl.float32)
        combined = (moon_r + tsuki_gate * moon_y).to(out_ptr.dtype.element_ty)
        tl.store(out_branch + cols, combined, mask=mask)


def triton_hc_combine(
    y: torch.Tensor,
    r: torch.Tensor,
    n: torch.Tensor,
    inject_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    out: torch.Tensor,
) -> None:
    """Fused HyperConnection combine into pre-allocated ``out`` [M, hc_count * H]."""
    m = r.shape[0]
    if m == 0:
        return
    from sglang.kernels.ops.quantization.sm70_w4a16_cuda import (
        sm70_fp16_skinny_or_matmul,
    )

    logits = sm70_fp16_skinny_or_matmul(n, inject_weight)
    _tsuki_luna_hc_combine_kernel[(m, hc_count)](
        y,
        r,
        logits,
        out,
        y.stride(0),
        r.stride(0),
        logits.stride(0),
        logits.stride(1),
        out.stride(0),
        hc_count,
        hidden_size,
        BLOCK_H=_BLOCK_H,
        num_warps=4,
    )
