# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Python bridge to the pure-Rust ``sglang-weight-loader`` extension.

Enabled by default on V100 to eliminate load-time GPU temporary VRAM spikes and
single-threaded Python safetensors/repack loops via multi-core E5 ``mmap`` +
``rayon`` zero-copy writes and ``POSIX_FADV_DONTNEED`` page-cache release.
Opt out with ``--Tsukinokan-Sglang-v100-py-compat`` or
``TSUKINOKAN_SGLANG_V100_PY_COMPAT=1`` when running PyTorch fine-tuning/training.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Iterator, Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_SAFETENSORS_DTYPE_MAP = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
if hasattr(torch, "uint16"):
    _SAFETENSORS_DTYPE_MAP["U16"] = torch.uint16
if hasattr(torch, "float8_e4m3fn"):
    _SAFETENSORS_DTYPE_MAP["F8_E4M3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _SAFETENSORS_DTYPE_MAP["F8_E5M2"] = torch.float8_e5m2


def is_v100_py_compat() -> bool:
    """True when the user opted back into the Python/PyTorch compatibility path."""
    if envs.TSUKINOKAN_SGLANG_V100_PY_COMPAT.get():
        return True
    try:
        from sglang.srt.runtime_context import get_serving

        return bool(get_serving().tsukinokan_sglang_v100_py_compat)
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _load_ext() -> Optional[Any]:
    try:
        from sglang.srt.model_loader import _weight_loader  # type: ignore[attr-defined]

        return _weight_loader
    except Exception as exc:
        logger.debug("Rust sglang-weight-loader unavailable (%s)", exc)
        return None


def rust_weight_loader_active() -> bool:
    """True when Rust CPU repack / mmap loading is active for this process."""
    return (not is_v100_py_compat()) and (_load_ext() is not None)


def _tensor_to_cpu_bytes_view(t: torch.Tensor) -> memoryview:
    cpu = t.detach()
    if cpu.device.type != "cpu":
        cpu = cpu.to(device="cpu")
    return memoryview(cpu.contiguous().reshape(-1).view(torch.uint8).numpy())


def _alloc_cpu_pair(
    shape: Tuple[int, ...], dtype: torch.dtype
) -> Tuple[torch.Tensor, memoryview]:
    cpu = torch.empty(shape, dtype=dtype, device="cpu")
    return cpu, memoryview(cpu.reshape(-1).view(torch.uint8).numpy())


def rust_iter_safetensors_shard(
    path: str, drop_cache: bool = False, threads: int = 0
) -> Optional[Iterator[Tuple[str, torch.Tensor]]]:
    """Stream tensors from one ``.safetensors`` shard via Rust ``mmap`` + ``rayon``.

    Writes straight into pre-allocated CPU PyTorch tensors with zero Python
    ``safe_open`` overhead and zero intermediate ``bytearray`` copy. Returns
    ``None`` when inactive or if a shard uses an unsupported dtype (caller falls
    back to Python ``safe_open``).
    """
    if not rust_weight_loader_active():
        return None
    ext = _load_ext()
    if ext is None or not hasattr(ext, "ShardReader"):
        return None
    try:
        reader = ext.ShardReader(path)
        keys = reader.keys()
        metas = [(name, reader.meta(name)) for name in keys]
        for _name, (dt_str, _shape, _off, _nbytes) in metas:
            if dt_str not in _SAFETENSORS_DTYPE_MAP:
                return None
    except Exception as exc:
        logger.debug("Rust ShardReader fallback for %s (%s)", path, exc)
        return None

    def _gen() -> Iterator[Tuple[str, torch.Tensor]]:
        try:
            for name, (dt_str, shape, _off, _nbytes) in metas:
                dtype = _SAFETENSORS_DTYPE_MAP[dt_str]
                cpu, view = _alloc_cpu_pair(tuple(shape), dtype)
                reader.read_into(name, view, int(threads))
                yield name, cpu
        finally:
            if drop_cache:
                try:
                    reader.drop_cache()
                except Exception:
                    pass

    return _gen()


def rust_repack_awq_to_sm70_exllama(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    group_size: int,
    threads: int = 0,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Zero-copy E5 CPU repack of AutoAWQ tensors directly into target CPU tensors."""
    if not rust_weight_loader_active():
        return None
    ext = _load_ext()
    if ext is None:
        return None
    device = qweight.device
    k, n8 = int(qweight.shape[0]), int(qweight.shape[1])
    num_groups = k // int(group_size)
    if hasattr(ext, "repack_awq_to_exllama_into"):
        out_qw_cpu, qw_view = _alloc_cpu_pair((n8 * 8, k // 8), torch.int32)
        out_qz_cpu, qz_view = _alloc_cpu_pair((n8, num_groups), torch.int32)
        out_sc_cpu, sc_view = _alloc_cpu_pair((n8 * 8, num_groups), torch.float16)
        ext.repack_awq_to_exllama_into(
            _tensor_to_cpu_bytes_view(qweight), qw_view, k, n8, int(threads)
        )
        ext.repack_awq_qzeros_into(
            _tensor_to_cpu_bytes_view(qzeros), qz_view, num_groups, n8
        )
        ext.transpose_f16_2d_into(
            _tensor_to_cpu_bytes_view(scales), sc_view, num_groups, n8 * 8, int(threads)
        )
        return (
            out_qw_cpu.to(device=device, non_blocking=False).contiguous(),
            out_sc_cpu.to(device=device, non_blocking=False).contiguous(),
            out_qz_cpu.to(device=device, non_blocking=False).contiguous(),
        )
    raw_qw = ext.repack_awq_to_exllama_i32(
        _tensor_to_cpu_bytes_view(qweight), k, n8, int(threads)
    )
    raw_qz = ext.repack_awq_qzeros_i32(
        _tensor_to_cpu_bytes_view(qzeros), num_groups, n8
    )
    raw_sc = ext.transpose_f16_2d(
        _tensor_to_cpu_bytes_view(scales), num_groups, n8 * 8, int(threads)
    )
    return (
        torch.frombuffer(bytearray(raw_qw), dtype=torch.int32)
        .reshape(n8 * 8, k // 8)
        .to(device=device)
        .contiguous(),
        torch.frombuffer(bytearray(raw_sc), dtype=torch.float16)
        .reshape(n8 * 8, num_groups)
        .to(device=device)
        .contiguous(),
        torch.frombuffer(bytearray(raw_qz), dtype=torch.int32)
        .reshape(n8, num_groups)
        .to(device=device)
        .contiguous(),
    )


def rust_repack_ct_to_sm70_exllama(
    packed: torch.Tensor, threads: int = 0
) -> Optional[torch.Tensor]:
    """Zero-copy E5 CPU repack of compressed-tensors int32 words."""
    if not rust_weight_loader_active():
        return None
    ext = _load_ext()
    if ext is None:
        return None
    rows, cols = int(packed.shape[0]), int(packed.shape[1])
    if hasattr(ext, "repack_ct_to_exllama_into"):
        out_cpu, view = _alloc_cpu_pair((rows, cols), torch.int32)
        ext.repack_ct_to_exllama_into(
            _tensor_to_cpu_bytes_view(packed), view, rows, cols, int(threads)
        )
        return out_cpu.to(device=packed.device, non_blocking=False).contiguous()
    raw = ext.repack_ct_to_exllama_i32(
        _tensor_to_cpu_bytes_view(packed), rows, cols, int(threads)
    )
    return (
        torch.frombuffer(bytearray(raw), dtype=torch.int32)
        .reshape(rows, cols)
        .to(device=packed.device)
        .contiguous()
    )


def rust_fadvise_dontneed(path: str) -> bool:
    """Release OS page cache for a finished safetensors shard via Rust."""
    if not rust_weight_loader_active():
        return False
    ext = _load_ext()
    if ext is None:
        return False
    try:
        ext.fadvise_dontneed(path)
        return True
    except Exception:
        return False
