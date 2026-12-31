# Copyright (c) 2026 Tsukinokan Studio for operator modifications.
# https://tsukinokan-sglang.tsukinokan.com/
"""Separate HC gate preparation and combine, with optional next-branch norm.

The decode specialization accepts four branches of 2560 BF16 values. Gate
partials belong to each invocation, so overlapping sublayers never reuse them.

On pre-SM75 CUDA devices (e.g. Tesla V100) the JIT kernels below cannot be
built -- CUDA 13's nvcc dropped sm_70 -- so every entry point routes to a pure
PyTorch fallback that mirrors the kernel semantics exactly: the gate is
``2 * sigmoid(dot(normed, weight[c]) / hc_count)`` accumulated in fp32 over
8 partial slots, the combine is ``residual + gate * block``, and the optional
norm is a per-branch Gemma RMSNorm ``combined * rsqrt(mean(combined^2) + eps)
* (1 + weight)`` whose group_size equals hidden_size (matching the caller's
``next_norm.group_size == hidden_size`` gate).
"""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit


def _use_sm70_fallback() -> bool:
    cuda_arch = current_arch().cuda
    return cuda_arch is not None and not cuda_arch.is_sm_at_least(7, 5)


@cache_once
def _jit_module():
    return load_jit(
        "hc_combine_decode",
        cuda_files=["elementwise/hc_combine_decode.cuh"],
        cuda_wrappers=[
            ("gate", "HcCombineDecode::gate"),
            ("apply", "HcCombineDecode::apply"),
            ("apply_norm", "HcCombineNormDecode<2>::run"),
        ],
    )


# Number of partial dot-product slots the JIT gate writes per row/branch; the
# fallback keeps the same [rows, 8, hc] layout so both paths are interchangeable.
_HC_PARTS = 8


def _hc_gate_partials_fallback(normed: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``partials[r, s, c] = sum_k normed[r, s*chunk+k] * weight[c, s*chunk+k]``.

    fp32 accumulation, matching the JIT gate kernel's fp32 partials. ``weight``
    is the [hc, hc*hidden] inject weight; only the row sums of the partials are
    consumed downstream (``2 * sigmoid(sum / hc_count)``), so the 8-way split is
    preserved purely for layout compatibility.
    """
    rows = normed.shape[0]
    hc = weight.shape[0]
    total = normed.shape[1]
    if total % _HC_PARTS != 0:
        raise ValueError(
            f"normed width {total} not divisible by {_HC_PARTS} HC parts"
        )
    chunk = total // _HC_PARTS
    nf = normed.float().view(rows, _HC_PARTS, chunk)
    wf = weight.float().view(hc, _HC_PARTS, chunk)
    return torch.einsum("rsk,csk->rsc", nf, wf)


def _hc_apply_fallback(
    block: torch.Tensor, residual: torch.Tensor, partials: torch.Tensor
) -> torch.Tensor:
    rows = block.shape[0]
    hc = partials.shape[2]
    hidden = residual.shape[1] // hc
    gate = 2.0 * torch.sigmoid(partials.sum(dim=1) / hc)  # [rows, hc]
    res = residual.float().view(rows, hc, hidden)
    blk = block.float().unsqueeze(1)  # [rows, 1, hidden]
    combined = (res + gate.unsqueeze(-1) * blk).view(rows, hc * hidden)
    return combined.to(residual.dtype)


def _hc_apply_norm_fallback(
    block: torch.Tensor,
    residual: torch.Tensor,
    partials: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
):
    rows = block.shape[0]
    hc = partials.shape[2]
    hidden = residual.shape[1] // hc
    # Store the combined value in the residual dtype first, matching the JIT
    # kernel's BF16 store before normalization.
    combined_stored = _hc_apply_fallback(block, residual, partials)
    cf = combined_stored.float().view(rows, hc, hidden)
    sum_sq = (cf * cf).sum(dim=-1, keepdim=True)  # [rows, hc, 1]
    inv_rms = torch.rsqrt(sum_sq / hidden + eps)
    weight_b = weight.float().view(hc, hidden)
    normalized = (cf * inv_rms * (1.0 + weight_b)).view(rows, hc * hidden)
    return combined_stored, normalized.to(residual.dtype)


def hc_combine_gate(normed: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if _use_sm70_fallback():
        return _hc_gate_partials_fallback(normed, weight)
    partials = torch.empty(
        (normed.shape[0], 8, 4), device=normed.device, dtype=torch.float32
    )
    _jit_module().gate(normed, weight, partials)
    return partials


def hc_combine_apply(
    block: torch.Tensor, residual: torch.Tensor, partials: torch.Tensor
) -> torch.Tensor:
    if _use_sm70_fallback():
        return _hc_apply_fallback(block, residual, partials)
    combined = torch.empty_like(residual)
    _jit_module().apply(block, residual, partials, combined)
    return combined


def hc_combine_apply_norm(
    block: torch.Tensor,
    residual: torch.Tensor,
    partials: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _use_sm70_fallback():
        return _hc_apply_norm_fallback(block, residual, partials, weight, eps)
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    _jit_module().apply_norm(
        block, residual, partials, weight, combined, normalized, eps
    )
    return combined, normalized
