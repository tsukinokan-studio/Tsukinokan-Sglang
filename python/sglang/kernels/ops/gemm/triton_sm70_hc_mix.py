# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Decode-size HyperConnection low-rank mix for pre-SM75 (SM70 and older) GPUs.

``hc_mix.py``'s ``fused_hc_mix`` runs an 80-CTA persistent kernel with two
grid-wide atomic spin barriers (~189 us/call on Tesla V100, 36.5% of decode
GPU time). Replacing it with cuBLAS HMMA projections + two lightweight Triton
kernels (fused scale+SiLU and fused sigmoid+branch-sum) removes all spin
barriers and cuts CUDA-graph replay time on V100 down to ~18-23 us (~10x
faster at bs=1, ~8x faster at bs=8).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch

# Decode-size row cap, matching hc_mix._FUSED_MIX_MAX_ROWS.
_MAX_ROWS = 16


def _use_sm70() -> bool:
    """True on CUDA devices below SM75 (e.g. Tesla V100, SM70)."""
    cuda_arch = current_arch().cuda
    return cuda_arch is not None and not cuda_arch.is_sm_at_least(7, 5)


@triton.jit
def _tsuki_luna_hc_silu_scale_kernel(
    t_ptr,
    inv_hc,
    num_elems,
    BLOCK: tl.constexpr,
):
    """In-place ``t = silu(t * inv_hc)`` in fp32 registers."""
    moon_pid = tl.program_id(0)
    moon_off = moon_pid * BLOCK + tl.arange(0, BLOCK)
    moon_mask = moon_off < num_elems
    moon_v = tl.load(t_ptr + moon_off, mask=moon_mask, other=0.0).to(tl.float32)
    moon_a = moon_v * inv_hc
    tsuki_t = moon_a * tl.sigmoid(moon_a)
    tl.store(t_ptr + moon_off, tsuki_t.to(t_ptr.dtype.element_ty), mask=moon_mask)


@triton.jit
def _tsuki_luna_hc_gate_sum_kernel(
    gate_ptr,
    x_ptr,
    out_ptr,
    HS,
    inv_hc,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused ``sum_c(sigmoid(gate[m, c, j]) * x[m, c, j]) * inv_hc``."""
    moon_m = tl.program_id(0)
    moon_jb = tl.program_id(1)
    moon_j = moon_jb * BLOCK_H + tl.arange(0, BLOCK_H)
    moon_mask = moon_j < HS
    tsuki_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for moon_c in tl.static_range(HC):
        moon_off = moon_m * (HC * HS) + moon_c * HS + moon_j
        moon_g = tl.load(gate_ptr + moon_off, mask=moon_mask, other=0.0).to(tl.float32)
        moon_x = tl.load(x_ptr + moon_off, mask=moon_mask, other=0.0).to(tl.float32)
        tsuki_acc += tl.sigmoid(moon_g) * moon_x
    tsuki_out = (tsuki_acc * inv_hc).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + moon_m * HS + moon_j, tsuki_out, mask=moon_mask)


def triton_sm70_hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    """Whether the pre-SM75 cuBLAS + Triton HC mix path handles these inputs."""
    if not _use_sm70():
        return False
    if not hyper_input_normed.is_cuda:
        return False
    if hyper_input_normed.dim() != 2:
        return False
    rows, k = hyper_input_normed.shape
    if not (0 < rows <= _MAX_ROWS):
        return False
    dtype = hyper_input_normed.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    if w_down.dtype != dtype or w_up.dtype != dtype:
        return False
    if not (
        hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    ):
        return False
    if w_down.shape[1] != k or w_up.shape[0] != k:
        return False
    return True


def triton_sm70_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    """Decode-size HyperConnection low-rank mix for pre-SM75 CUDA."""
    rows = hyper_input_normed.shape[0]
    device = hyper_input_normed.device
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    inv_hc = 1.0 / hc
    from sglang.kernels.ops.quantization.sm70_w4a16_cuda import (
        sm70_fp16_skinny_or_matmul,
    )

    t_buf = sm70_fp16_skinny_or_matmul(hyper_input_normed, w_down)
    num_elems = t_buf.numel()
    _tsuki_luna_silu_grid = (triton.cdiv(num_elems, 256),)
    _tsuki_luna_hc_silu_scale_kernel[_tsuki_luna_silu_grid](
        t_buf, inv_hc, num_elems, BLOCK=256, num_warps=4
    )
    gate_logits = sm70_fp16_skinny_or_matmul(t_buf, w_up)
    _tsuki_luna_hc_gate_sum_kernel[(rows, triton.cdiv(hs, 512))](
        gate_logits,
        hyper_input_normed,
        out,
        hs,
        inv_hc,
        HC=hc,
        BLOCK_H=512,
        num_warps=4,
    )
    return out
