# Copyright (c) 2026 Tsukinokan Studio for operator modifications.
# https://tsukinokan-sglang.tsukinokan.com/
"""Top-k / top-p probability renormalization, resolved once per platform.

A name is ``None`` where the platform has no kernel for it.
"""

import importlib.util

from sglang._lazy_import import LazyImport
from sglang.srt.utils import get_device_sm, is_cuda, is_hip, is_mlu, is_musa, is_npu, is_xpu

if is_cuda():
    if importlib.util.find_spec("flashinfer") is not None and get_device_sm() >= 75:
        # Resolved on first call: CUDA builds with FlashInfer use its sampling ops.
        top_k_renorm_prob = LazyImport("flashinfer.sampling", "top_k_renorm_probs")
        top_p_renorm_prob = LazyImport("flashinfer.sampling", "top_p_renorm_probs")
    else:
        # Pre-Ada / FlashInfer-free CUDA builds (e.g. V100 SM70): the
        # standalone SM70 sampling kernels take precedence over Triton. They
        # fall back to the Triton implementations internally for anything
        # their JIT extension cannot serve (no nvcc, build failure, capture,
        # unsupported operands).
        from sglang.kernels.ops.sampling.tsuki_sm70_sampling import (
            tsuki_sm70_top_k_renorm_probs as _tsuki_top_k_renorm,
        )
        from sglang.kernels.ops.sampling.tsuki_sm70_sampling import (
            tsuki_sm70_top_p_renorm_probs as _tsuki_top_p_renorm,
        )

        def top_k_renorm_prob(probs, maybe_top_k_arr=None, top_k_val=None):
            return _tsuki_top_k_renorm(probs, maybe_top_k_arr, top_k_val)

        def top_p_renorm_prob(probs, maybe_top_p_arr=None, top_p_val=None):
            return _tsuki_top_p_renorm(probs, maybe_top_p_arr, top_p_val)
elif is_hip():
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton as top_k_renorm_prob,
    )
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_p_renorm_probs_triton as top_p_renorm_prob,
    )
elif is_mlu():
    from sglang.srt.hardware_backend.mlu.sampling.renorm import (
        top_k_renorm_prob,
        top_p_renorm_prob,
    )
elif is_npu():
    try:
        from sgl_kernel_npu.operators.sample import top_k_renorm_prob, top_p_renorm_prob
    except ImportError:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
elif is_musa() or is_xpu():
    try:
        from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob
    except Exception:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
else:
    top_k_renorm_prob = None
    top_p_renorm_prob = None

__all__ = ["top_k_renorm_prob", "top_p_renorm_prob"]
