# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Fused HyperConnection combine Triton kernel for pre-SM75 (SM70 and older) GPUs.

Replaces the multi-op PyTorch fp32 fallback in ``hc_combine.py`` with a
cuBLAS Tensor-Core gate projection followed by a single fused Triton kernel
that computes ``a = 2 * sigmoid(logit / hc_count)`` and
``out[m, c*H + i] = residual[m, c*H + i] + a * block_output[m, i]`` in
fp32 registers without materializing any full-size fp32 intermediate buffers.
For short FP16 Qwen4 batches, each CTA also projects its own branch gate.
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


@triton.jit
def _sm70_hc_project_combine_kernel(
    y_ptr,
    r_ptr,
    norm_ptr,
    weight_ptr,
    out_ptr,
    H: tl.constexpr,
    HC: tl.constexpr,
):
    """Compute one gate and its residual branch without an intermediate GEMM."""
    row = tl.program_id(0)
    branch = tl.program_id(1)
    k = tl.arange(0, HC * H)
    norm = tl.load(norm_ptr + row * (HC * H) + k).to(tl.float32)
    weight = tl.load(weight_ptr + branch * (HC * H) + k).to(tl.float32)
    # Match the FP16 logit boundary of the original projection.
    logit = tl.sum(norm * weight, axis=0).to(tl.float16).to(tl.float32)
    gate = 2.0 * tl.sigmoid(logit / HC)
    cols = tl.arange(0, H)
    offset = (row * HC + branch) * H + cols
    residual = tl.load(r_ptr + offset).to(tl.float32)
    y = tl.load(y_ptr + row * H + cols).to(tl.float32)
    tl.store(out_ptr + offset, residual + gate * y)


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
    if (
        8 < m <= 64
        and r.is_cuda
        and not torch.compiler.is_compiling()
        and hc_count == 4
        and hidden_size == 2048
        and n.shape == r.shape == out.shape == (m, 8192)
        and inject_weight.shape == (4, 8192)
        and y.shape == (m, 2048)
        and all(
            t.dtype == torch.float16 and t.is_contiguous() and t.device == r.device
            for t in (y, r, n, inject_weight, out)
        )
        # A branch reads the entire normalized row. Never overwrite its
        # inputs before other branches have consumed them.
        and all(
            out.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
            for t in (n, r, y, inject_weight)
        )
    ):
        _sm70_hc_project_combine_kernel[(m, hc_count)](
            y, r, n, inject_weight, out, hidden_size, hc_count, num_warps=16
        )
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


@triton.jit
def _tsuki_luna_hc_combine_norm_kernel(
    y_ptr,
    r_ptr,
    logits_ptr,
    norm_w_ptr,
    out_ptr,
    norm_out_ptr,
    stride_y_m,
    stride_r_m,
    stride_l_m,
    stride_l_c,
    stride_out_m,
    stride_nout_m,
    eps,
    HC: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused gated residual combine + per-branch GemmaRMSNorm (single pass)."""
    moon_m = tl.program_id(0)
    moon_c = tl.program_id(1)
    tsuki_logit = tl.load(
        logits_ptr + moon_m * stride_l_m + moon_c * stride_l_c
    ).to(tl.float32)
    tsuki_gate = 2.0 * tl.sigmoid(tsuki_logit / HC)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    r_off = moon_m * stride_r_m + moon_c * H + cols
    y_off = moon_m * stride_y_m + cols
    moon_r = tl.load(r_ptr + r_off, mask=mask, other=0.0).to(tl.float32)
    moon_y = tl.load(y_ptr + y_off, mask=mask, other=0.0).to(tl.float32)
    comb = (moon_r + tsuki_gate * moon_y).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + moon_m * stride_out_m + moon_c * H + cols, comb, mask=mask)
    cf = comb.to(tl.float32)
    tsuki_rstd = tl.rsqrt(tl.sum(cf * cf, axis=0) / H + eps)
    nw = tl.load(norm_w_ptr + moon_c * H + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        norm_out_ptr + moon_m * stride_nout_m + moon_c * H + cols,
        (cf * tsuki_rstd * (nw + 1.0)).to(norm_out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _sm70_hc_project_combine_norm_kernel(
    y_ptr,
    r_ptr,
    norm_ptr,
    inject_w_ptr,
    next_nw_ptr,
    out_ptr,
    norm_out_ptr,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
):
    """Fused gate projection + combine + per-branch GemmaRMSNorm (one launch)."""
    row = tl.program_id(0)
    branch = tl.program_id(1)
    k = tl.arange(0, HC * H)
    norm_v = tl.load(norm_ptr + row * (HC * H) + k).to(tl.float32)
    weight = tl.load(inject_w_ptr + branch * (HC * H) + k).to(tl.float32)
    # Match the FP16 logit boundary of the original projection.
    logit = tl.sum(norm_v * weight, axis=0).to(tl.float16).to(tl.float32)
    gate = 2.0 * tl.sigmoid(logit / HC)
    cols = tl.arange(0, H)
    offset = (row * HC + branch) * H + cols
    residual = tl.load(r_ptr + offset).to(tl.float32)
    y = tl.load(y_ptr + row * H + cols).to(tl.float32)
    comb = (residual + gate * y).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offset, comb)
    cf = comb.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(cf * cf, axis=0) / H + eps)
    nw = tl.load(next_nw_ptr + branch * H + cols).to(tl.float32)
    tl.store(
        norm_out_ptr + offset,
        (cf * rstd * (nw + 1.0)).to(norm_out_ptr.dtype.element_ty),
    )


def triton_hc_combine_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> bool:
    """True when the pre-SM75 fused HyperConnection combine applies."""
    from sglang.kernels.arch import current_arch

    cuda_arch = current_arch().cuda
    if cuda_arch is None or cuda_arch.is_sm_at_least(7, 5):
        return False
    return bool(
        block_output.is_cuda
        and residual.is_cuda
        and normed_residual.is_cuda
        and block_output.device == residual.device == normed_residual.device
        and inject_weight.device == residual.device
        and block_output.dtype in (torch.float16, torch.bfloat16)
        and residual.dtype == block_output.dtype
        and normed_residual.dtype == block_output.dtype
        and inject_weight.dtype == block_output.dtype
        and 0 < hidden_size <= 8192
        and hc_count > 0
        and residual.shape[-1] == hc_count * hidden_size
        and normed_residual.shape == residual.shape
        and block_output.shape[:-1] == residual.shape[:-1]
        and block_output.shape[-1] == hidden_size
        and inject_weight.shape == (hc_count, hc_count * hidden_size)
        and block_output.is_contiguous()
        and residual.is_contiguous()
        and normed_residual.is_contiguous()
        and inject_weight.is_contiguous()
    )


def triton_hc_combine_norm_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> bool:
    """True when the pre-SM75 fused combine + per-branch GemmaRMSNorm applies."""
    from sglang.kernels.arch import current_arch

    cuda_arch = current_arch().cuda
    if cuda_arch is None or cuda_arch.is_sm_at_least(7, 5):
        return False
    if not (
        block_output.is_cuda
        and residual.is_cuda
        and normed_residual.is_cuda
        and block_output.device == residual.device == normed_residual.device
        and inject_weight.device == residual.device
        and norm_weight.device == residual.device
        and block_output.dtype in (torch.float16, torch.bfloat16)
        and residual.dtype == block_output.dtype
        and normed_residual.dtype == block_output.dtype
        and inject_weight.dtype == block_output.dtype
        and norm_weight.dtype == block_output.dtype
        and 0 < hidden_size <= 8192
        and hc_count > 0
        and residual.shape[-1] == hc_count * hidden_size
        and normed_residual.shape == residual.shape
        and block_output.shape[:-1] == residual.shape[:-1]
        and block_output.shape[-1] == hidden_size
        and inject_weight.shape == (hc_count, hc_count * hidden_size)
        and norm_weight.numel() == hc_count * hidden_size
        and block_output.is_contiguous()
        and residual.is_contiguous()
        and normed_residual.is_contiguous()
        and inject_weight.is_contiguous()
        and norm_weight.is_contiguous()
    ):
        return False
    return True


def triton_hc_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused HyperConnection combine + per-branch GemmaRMSNorm for SM70."""
    orig_shape = residual.shape
    y = block_output.reshape(-1, hidden_size)
    r = residual.reshape(-1, hc_count * hidden_size)
    n = normed_residual.reshape(-1, hc_count * hidden_size)
    out = torch.empty_like(r)
    norm_out = torch.empty_like(r)
    m = r.shape[0]
    if m == 0:
        return out.reshape(orig_shape), norm_out.reshape(orig_shape)
    nw = norm_weight.reshape(-1)
    if (
        8 < m <= 64
        and not torch.compiler.is_compiling()
        and hc_count == 4
        and hidden_size == 2048
        and r.dtype == torch.float16
    ):
        _sm70_hc_project_combine_norm_kernel[(m, hc_count)](
            y, r, n, inject_weight, nw, out, norm_out, eps, hidden_size, hc_count, num_warps=16
        )
        return out.reshape(orig_shape), norm_out.reshape(orig_shape)
    from sglang.kernels.ops.quantization.sm70_w4a16_cuda import (
        sm70_fp16_skinny_or_matmul,
    )

    logits = sm70_fp16_skinny_or_matmul(n, inject_weight)
    block_h = triton.next_power_of_2(hidden_size)
    num_warps = max(min(triton.next_power_of_2(triton.cdiv(hidden_size, 256)), 16), 4)
    _tsuki_luna_hc_combine_norm_kernel[(m, hc_count)](
        y,
        r,
        logits,
        nw,
        out,
        norm_out,
        y.stride(0),
        r.stride(0),
        logits.stride(0),
        logits.stride(1),
        out.stride(0),
        norm_out.stride(0),
        eps,
        HC=hc_count,
        H=hidden_size,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    return out.reshape(orig_shape), norm_out.reshape(orig_shape)
