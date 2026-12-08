from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    # Checks on the compile key live here, not in `fast_topk`: `cache_once`
    # keys on `topk`, so this runs once per specialisation.
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[("fast_topk", f"FastTopKKernel<{args}>::run")],
    )


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order).

    Parameters
    ----------
    score      : CUDA fp32 tensor [B, L]
    lengths    : CUDA int32 tensor [B]
    topk       : number of indices per row; 512 or 2048
    row_starts : optional CUDA int32 tensor [B]; if omitted, every row starts at 0
                 and no tensor is allocated

    Returns
    -------
    CUDA int32 tensor [B, topk]
    """
    batch = score.shape[0]
    cuda_arch = current_arch().cuda
    if cuda_arch is not None and not cuda_arch.is_sm_at_least(7, 5):
        seq_len = score.shape[1]
        cols = torch.arange(seq_len, device=score.device, dtype=torch.int32).unsqueeze(0)
        starts = (
            torch.zeros((batch, 1), device=score.device, dtype=torch.int32)
            if row_starts is None
            else row_starts.to(torch.int32).unsqueeze(1)
        )
        lens = lengths.to(torch.int32).unsqueeze(1)
        valid = (cols >= starts) & (cols < starts + lens)
        masked_score = score.masked_fill(~valid, float("-inf"))
        k = min(topk, seq_len)
        _, idx = torch.topk(masked_score, k=k, dim=-1, sorted=False)
        rel_idx = idx.to(torch.int32) - starts
        slot_pos = torch.arange(k, device=score.device, dtype=torch.int32).unsqueeze(0)
        rel_idx = torch.where(slot_pos < lens, rel_idx, torch.full_like(rel_idx, -1))
        if k < topk:
            pad = torch.full(
                (batch, topk - k), -1, device=score.device, dtype=torch.int32
            )
            return torch.cat([rel_idx, pad], dim=-1)
        return rel_idx

    indices = score.new_empty((batch, topk), dtype=torch.int32)

    module = _jit_fast_topk_module(topk)
    module.fast_topk(score, row_starts, indices, lengths)
    return indices
