# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
"""Fused SiLU-and-mul Triton kernel for pre-SM75 (SM70 and older) GPUs.

Older CUDA devices cannot use the JIT/AOT fused ``silu_and_mul`` kernels
(which require SM75+), so ``SiluAndMul`` used to fall back to a pure-PyTorch
implementation that launches several small kernels (two slices, ``silu`` and
a multiply). This module replaces that fallback with a single fused Triton
kernel: one kernel launch, CUDA Graph capture safe, and correct for any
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
    BLOCK_D: tl.constexpr,
):
    """One row of fused SiLU-and-mul.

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
        out = (tsuki_silu_gate * tsuki_up).to(out_ptr.dtype.element_ty)
        tl.store(moon_out_row + cols, out, mask=mask)


def triton_silu_and_mul(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``out = silu(x[..., :d]) * x[..., d:]`` with ``d = x.shape[-1] // 2``.

    Args:
        x: Input CUDA tensor of shape ``(..., 2 * d)``.
        out: Optional output tensor of shape ``(..., d)``.

    Returns:
        Tensor of shape ``(..., d)`` with the same dtype and device as ``x``.
    """
    d = x.shape[-1] // 2
    x_2d = x.reshape(-1, 2 * d)
    m = x_2d.shape[0]
    if out is None:
        out_2d = torch.empty((m, d), dtype=x.dtype, device=x.device)
    else:
        out_2d = out.reshape(m, d)
    if m > 0:
        _tsuki_luna_silu_mul_kernel[(m,)](
            x_2d,
            out_2d,
            x_2d.stride(0),
            out_2d.stride(0),
            d,
            BLOCK_D=_BLOCK_D,
            num_warps=4,
        )
    return out_2d.view(*x.shape[:-1], d)