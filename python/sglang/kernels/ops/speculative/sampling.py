# Copyright (c) 2026 Tsukinokan Studio for operator modifications.
# https://tsukinokan-sglang.tsukinokan.com/
from __future__ import annotations

import importlib.util
import math
from typing import TYPE_CHECKING

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

_cuda_arch = current_arch().cuda
_HAS_FLASHINFER = (
    importlib.util.find_spec("flashinfer") is not None
    and _cuda_arch is not None
    and _cuda_arch.is_sm_at_least(7, 5)
)

if TYPE_CHECKING:
    import torch
    from tvm_ffi.module import Module


@cache_once
def _jit_sampling_module(vec_size: int, deterministic: bool) -> Module:
    deterministic_cpp = "true" if deterministic else "false"
    return load_jit(
        "speculative_sampling",
        vec_size,
        deterministic,
        cuda_files=["speculative/sampling.cuh"],
        cuda_wrappers=[
            (
                "sample",
                f"tree_speculative_sampling_target_only<{vec_size}, {deterministic_cpp}>",
            ),
        ],
        extra_dependencies=["flashinfer"],
    )


@debug_kernel_api
def tree_speculative_sampling_target_only(
    predicts: torch.Tensor,  # mutable
    accept_index: torch.Tensor,  # mutable
    accept_token_num: torch.Tensor,  # mutable
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    deterministic: bool = True,
) -> None:
    if not _HAS_FLASHINFER:
        # Pre-Ada / FlashInfer-free CUDA builds (e.g. V100 SM70): the
        # standalone SM70 kernel replaces the Triton multi-launch pipeline
        # with a single fused CTA-per-request launch. It falls back to the
        # Triton port internally whenever the JIT extension cannot serve the
        # operands (no nvcc, build failure, capture, unsupported shapes).
        from sglang.kernels.ops.sampling.tsuki_sm70_sampling import (
            tsuki_sm70_tree_speculative_sampling_target_only,
        )

        tsuki_sm70_tree_speculative_sampling_target_only(
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            uniform_samples,
            uniform_samples_for_final_sampling,
            target_probs,
            draft_probs,
            threshold_single=threshold_single,
            threshold_acc=threshold_acc,
            deterministic=deterministic,
        )
        return

    vec_size = math.gcd(4, target_probs.shape[-1])
    module = _jit_sampling_module(vec_size, deterministic)
    module.sample(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        threshold_single,
        threshold_acc,
    )
