# Copyright (c) 2026 Tsukinokan Studio for operator modifications.
# https://tsukinokan-sglang.tsukinokan.com/
from typing import Any, Union

import torch

from sglang.srt.utils.common import is_mlu
from sglang.srt.utils.device import is_cuda, is_hip, is_musa, is_npu, is_xpu

if is_cuda() or is_hip() or is_musa() or is_xpu():
    from sgl_kernel import weak_ref_tensor
elif is_mlu():
    from sglang.srt.hardware_backend.mlu.graph_runner.weak_ref_tensor import (
        weak_ref_tensor,
    )
elif is_npu():
    from torch_npu._C import _weak_ref_tensor as weak_ref_tensor
else:
    raise NotImplementedError(
        "weak_ref_tensor is implemented only for CUDA, XPU, and NPU."
    )

if is_cuda() and not hasattr(torch.ops.sgl_kernel, "weak_ref_tensor"):
    from functools import lru_cache
    from pathlib import Path

    _native_weak_ref_tensor = weak_ref_tensor

    @lru_cache(maxsize=1)
    def _load_sm70_weak_ref():
        # Some V100 builds ship the Python wrapper without its CUDA op.
        # Reuse the non-owning ATen implementation from the source tree.
        from torch.utils.cpp_extension import load

        here = Path(__file__).resolve()
        original = here.parents[3] / "kernels/aot/csrc/memory/weak_ref_tensor.cpp"
        if not original.is_file():
            raise RuntimeError(f"SM70 graph capture requires the source file {original}")
        load(
            name="tsukinokan_sm70_weak_ref_tensor",
            sources=[
                str(original),
                str(here.with_name("weak_ref_tensor_sm70_registration.cpp")),
            ],
            is_python_module=False,
        )
        return torch.ops.tsukinokan_sm70.weak_ref_tensor_sm70

    def weak_ref_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_cuda and torch.cuda.get_device_capability(tensor.device) == (7, 0):
            if tensor.numel() == 0:
                return torch.empty_strided(
                    tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device
                )
            return _load_sm70_weak_ref()(tensor)
        return _native_weak_ref_tensor(tensor)


def weak_ref_tensors(
    tensors: Union[torch.Tensor, list[torch.Tensor], tuple[torch.Tensor]],
) -> Union[torch.Tensor, list[Any], tuple[Any], Any]:
    """
    Convenience function to create weak references to tensors,
    for single tensor, list of tensors or tuple of tensors.
    """
    if isinstance(tensors, torch.Tensor):
        return weak_ref_tensor(tensors)
    if isinstance(tensors, list):
        return [weak_ref_tensor(t) for t in tensors]
    if isinstance(tensors, tuple):
        return tuple(weak_ref_tensor(t) for t in tensors)
    raise ValueError("Invalid type for tensors")
