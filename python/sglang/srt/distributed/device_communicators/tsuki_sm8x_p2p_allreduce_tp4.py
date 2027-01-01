# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026-2027 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Opt-in topology-aware P2P AllReduce for TP=4 SM80/SM86 GPUs.

Covers three non-full-NVLink TP=4 layouts behind
``--Tsukinokan-Sglang-sm8x-p2p-allreduce`` (default OFF; zero impact on
default SGLang behavior):

* ``hier_2x2_nvlink``: NVLink Reduce-Scatter -> parallel 1-hop PCIe
  (0.5M bytes/GPU, exact cut lower bound) -> NVLink All-Gather, with a
  CUDA-graph-safe ring (<= 1 MiB) and eager DMA (<= 56 MiB, lossless or
  single-hop PCIe INT8 at 0.25M bytes/GPU).
* ``pcie_tp4``: staggered 1-shot ring (<= 64 KiB, cyclic 1-to-1 push order),
  balanced 4-rank RHD ring (64 KiB .. 1 MiB, 1.5M bytes/GPU), and optional
  RHD-INT8 DMA (> 1 MiB .. 56 MiB when ``use_i8=True``, 0.75M bytes/GPU).
* ``pcie_tp4_rhd_only``: RHD ring (<= 1 MiB) plus optional RHD-INT8 DMA
  without requiring the diagonal PCIe links.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

_DEFAULT_MAX_BYTES = 1048576
_MAX_CONFIG_BYTES = 1048576
_ONESHOT_MAX_BYTES = 65536
_DEFAULT_DMA_MAX_BYTES = 56 * 1024 * 1024
_MAX_DMA_CONFIG_BYTES = 64 * 1024 * 1024
_RHD_DMA_A_BYTES = 16 * 1024 * 1024
_RHD_DMA_B_BYTES = 8 * 1024 * 1024
_SLOT_COUNT = 16
_MAX_BLOCKS = 32
_FLAG_BYTES = 8192
_PCIE_FLAG_BYTES = 16384
_SELF_TEST_TIMEOUT_NS = 3_000_000_000
_RUN_TIMEOUT_NS = 30_000_000_000
_SUPPORTED_CAPS = ((8, 0), (8, 6))
_TP4_MODES = ("hier_2x2_nvlink", "pcie_tp4", "pcie_tp4_rhd_only")
_loaded_exts: dict[Tuple[int, int], object] = {}

_ALL_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_PAIRINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def _sym_link(matrix: Sequence[Sequence[bool]], i: int, j: int) -> bool:
    return bool(matrix[i][j]) and bool(matrix[j][i])


def classify_tp4_topology(
    nv_matrix: Sequence[Sequence[bool]],
    p2p_matrix: Sequence[Sequence[bool]],
) -> Tuple[str, Optional[Tuple[int, int, int, int]]]:
    """Classify a 4-GPU topology into an AllReduce mode and logical order.

    In ``hier_2x2_nvlink`` and ``pcie_tp4_rhd_only``, the returned tuple
    ``(g0, g1, g2, g3)`` maps logical rank ``l`` to group rank ``gl`` so that
    ``l ^ 1`` is the NVLink/peer_b neighbor and ``l ^ 2`` is the PCIe/peer_a
    neighbor.
    """
    if len(nv_matrix) != 4 or len(p2p_matrix) != 4:
        return "unsupported", None
    if any(len(row) != 4 for row in nv_matrix) or any(
        len(row) != 4 for row in p2p_matrix
    ):
        return "unsupported", None

    if all(_sym_link(nv_matrix, i, j) for i, j in _ALL_PAIRS):
        return "full_nvlink", None

    for (a0, a1), (b0, b1) in _PAIRINGS:
        if (
            _sym_link(nv_matrix, a0, a1)
            and _sym_link(nv_matrix, b0, b1)
            and _sym_link(p2p_matrix, a0, a1)
            and _sym_link(p2p_matrix, b0, b1)
        ):
            if _sym_link(p2p_matrix, a0, b0) and _sym_link(p2p_matrix, a1, b1):
                return "hier_2x2_nvlink", (a0, a1, b0, b1)
            if _sym_link(p2p_matrix, a0, b1) and _sym_link(p2p_matrix, a1, b0):
                return "hier_2x2_nvlink", (a0, a1, b1, b0)

    if all(_sym_link(p2p_matrix, i, j) for i, j in _ALL_PAIRS):
        return "pcie_tp4", (0, 1, 2, 3)

    for (a0, a1), (b0, b1) in _PAIRINGS:
        if _sym_link(p2p_matrix, a0, a1) and _sym_link(p2p_matrix, b0, b1):
            if _sym_link(p2p_matrix, a0, b0) and _sym_link(p2p_matrix, a1, b1):
                return "pcie_tp4_rhd_only", (a0, a1, b0, b1)
            if _sym_link(p2p_matrix, a0, b1) and _sym_link(p2p_matrix, a1, b0):
                return "pcie_tp4_rhd_only", (a0, a1, b1, b0)

    return "unsupported", None


def compute_tp4_quarter_counts(total: int) -> Tuple[int, int, int, int]:
    """Split ``total`` across 4 quarters so half sums differ by at most 1."""
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}")
    base, rem = divmod(total, 4)
    return (
        base + (1 if rem >= 1 else 0),
        base + (1 if rem >= 3 else 0),
        base + (1 if rem >= 2 else 0),
        base,
    )


def _hier_ring_layout(max_bytes: int) -> Tuple[int, int]:
    half_slot_bytes = ((max_bytes // 2 + 16) + 255) & ~255
    total_bytes = 48 * half_slot_bytes + _FLAG_BYTES
    return half_slot_bytes, total_bytes


def _pcie_ring_layout(
    max_bytes: int, *, has_full_p2p: bool
) -> Tuple[int, int, int, int]:
    q_slot_bytes = ((max_bytes // 4 + 16) + 255) & ~255
    oneshot_off = 96 * q_slot_bytes
    oneshot_bytes = (_SLOT_COUNT * 3 * _ONESHOT_MAX_BYTES) if has_full_p2p else 0
    flags_off = oneshot_off + oneshot_bytes
    total_bytes = flags_off + _PCIE_FLAG_BYTES
    return q_slot_bytes, oneshot_off, flags_off, total_bytes


def _hier_dma_half_bytes(dma_max_bytes: int) -> int:
    return (dma_max_bytes // 2 + 4095) & ~4095


def _can_use_hier_i8_dma(
    inp: torch.Tensor, dma_half_bytes: int
) -> bool:
    if inp.ndim != 2:
        return False
    rows, hidden = inp.shape
    if rows < 2 or hidden < 16 or (hidden & 7) != 0 or hidden > 8192:
        return False
    rows_0 = rows // 2
    rows_1 = rows - rows_0
    row_f16_bytes = hidden * 2
    row_i8_bytes = hidden + 16
    # Symmetric worst-case check so every rank makes the same dispatch choice.
    return (
        max(rows_0, rows_1) * row_i8_bytes <= min(rows_0, rows_1) * row_f16_bytes
        and max(rows_0, rows_1) * row_f16_bytes <= dma_half_bytes
        and max(rows_0, rows_1) * row_i8_bytes <= dma_half_bytes
    )


def _can_use_rhd_i8_dma(
    inp: torch.Tensor, dma_a_bytes: int, dma_b_bytes: int
) -> bool:
    if inp.ndim != 2:
        return False
    rows, hidden = inp.shape
    if rows < 4 or hidden < 16 or (hidden & 7) != 0 or hidden > 8192:
        return False
    q0, q1, q2, q3 = compute_tp4_quarter_counts(rows)
    row_f16_bytes = hidden * 2
    row_i8_bytes = hidden + 16
    half_0 = q0 + q1
    half_1 = q2 + q3
    # Symmetric worst-case check so every rank enters the same DMA pipeline.
    return (
        row_i8_bytes <= row_f16_bytes
        and max(half_0, half_1) * row_i8_bytes <= min(half_0, half_1) * row_f16_bytes
        and 2 * q0 * row_i8_bytes <= dma_a_bytes
        and q0 * row_i8_bytes <= dma_b_bytes
    )


@contextmanager
def _build_lock(name: str):
    try:
        import fcntl
    except ImportError:
        yield
        return
    path = os.path.join(tempfile.gettempdir(), f".{name}.lock")
    with open(path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@functools.lru_cache(maxsize=1)
def _nvcc_available() -> bool:
    return shutil.which("nvcc") is not None


def _tp4_ext_or_none(device: Optional[Union[int, torch.device]] = None):
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    cap = torch.cuda.get_device_capability(device)
    if cap not in _SUPPORTED_CAPS:
        return None
    ext = _loaded_exts.get(cap)
    if ext is not None:
        return ext
    if not _nvcc_available() or torch.cuda.is_current_stream_capturing():
        return None
    ext_name = f"tsukinokan_sm8x_p2p_allreduce_tp4_sm{cap[0]}{cap[1]}_v1"
    try:
        from torch.utils.cpp_extension import load_inline

        from .tsuki_sm8x_p2p_allreduce_tp4_kernels import (
            _CPP_SOURCES,
            _CUDA_SOURCES,
            _TP4_FUNCTIONS,
        )

        with _build_lock(ext_name):
            ext = load_inline(
                name=ext_name,
                cpp_sources=_CPP_SOURCES,
                cuda_sources=_CUDA_SOURCES,
                functions=list(_TP4_FUNCTIONS),
                extra_cuda_cflags=["-O3", f"-arch=sm_{cap[0]}{cap[1]}"],
                extra_cflags=["-O3"],
                verbose=False,
            )
        _loaded_exts[cap] = ext
    except Exception as exc:
        logger.warning(
            "tsuki SM%d%d TP4 P2P allreduce build failed: %s", cap[0], cap[1], exc
        )
        return None
    return ext


def warmup_tsuki_sm8x_p2p_allreduce_tp4(
    device: Optional[Union[int, torch.device]] = None,
) -> bool:
    return _tp4_ext_or_none(device) is not None


def _gather_group_objects(group: ProcessGroup, rank: int, obj):
    """Exchange small metadata via broadcast_object_list (Gloo + inference_mode safe)."""
    world_size = dist.get_world_size(group=group)
    ranks = sorted(dist.get_process_group_ranks(group=group))
    slots = [[obj] if i == rank else [None] for i in range(world_size)]
    for i, src_rank in enumerate(ranks):
        dist.broadcast_object_list(slots[i], src=src_rank, group=group, device="cpu")
    return [slot[0] for slot in slots]


class TsukiSm8xP2pAllreduceTp4:
    """Direct P2P FP16/BF16 AllReduce for TP=4 SM80/SM86 mixed-NVLink and PCIe."""

    def __init__(
        self,
        group: ProcessGroup,
        device: Union[int, str, torch.device],
        *,
        mode: str,
        logical_to_group_rank: Sequence[int],
        all_local_idx: Sequence[int],
        max_bytes: int = _DEFAULT_MAX_BYTES,
        dma_max_bytes: int = _DEFAULT_DMA_MAX_BYTES,
        use_i8: bool = False,
    ) -> None:
        if mode not in _TP4_MODES:
            raise ValueError(f"unsupported TP4 P2P mode: {mode}")
        self._group = group
        self._device = (
            torch.device(f"cuda:{device}")
            if isinstance(device, int)
            else torch.device(device)
        )
        self._rank = dist.get_rank(group=group)
        self._world_size = dist.get_world_size(group=group)
        if self._world_size != 4:
            raise ValueError(
                f"SM8x TP4 P2P allreduce requires world_size=4, got {self._world_size}"
            )
        if sorted(logical_to_group_rank) != [0, 1, 2, 3]:
            raise ValueError(f"invalid logical_to_group_rank={logical_to_group_rank}")
        if len(all_local_idx) != 4:
            raise ValueError(f"expected 4 local device indices, got {all_local_idx}")
        if max_bytes <= 0 or max_bytes % 16 != 0 or max_bytes > _MAX_CONFIG_BYTES:
            raise ValueError(f"invalid max_bytes={max_bytes}")
        if (
            dma_max_bytes < 0
            or dma_max_bytes % 16 != 0
            or dma_max_bytes > _MAX_DMA_CONFIG_BYTES
        ):
            raise ValueError(f"invalid dma_max_bytes={dma_max_bytes}")

        self._mode = mode
        self._max_bytes = int(max_bytes)
        self._use_i8 = bool(use_i8)
        self._logical_to_group = tuple(int(r) for r in logical_to_group_rank)
        self._logical_rank = self._logical_to_group.index(self._rank)
        self._all_local_idx = tuple(int(i) for i in all_local_idx)
        self._local_idx = self._all_local_idx[self._rank]

        self._ext = _tp4_ext_or_none(self._device)
        if self._ext is None:
            raise RuntimeError("SM8x TP4 P2P allreduce extension unavailable")

        self._half_slot_bytes = 0
        self._q_slot_bytes = 0
        self._oneshot_off = 0
        self._flags_off = 0
        self._dma_half_bytes = 0
        self._dma_a_bytes = 0
        self._dma_b_bytes = 0
        self._dma_max_bytes = 0

        self._my_ring = 0
        self._peer_rings: dict[int, int] = {}
        self._my_dma = 0
        self._peer_dmas: dict[int, int] = {}
        self._dma_seq = 0
        self._d_seq = torch.zeros(1, dtype=torch.int32, device=self._device)
        self._d_done = torch.zeros(1, dtype=torch.int32, device=self._device)
        self._err_host = 0
        self._err_dev = 0
        self._err_view = None
        self._closed = False

        if mode == "hier_2x2_nvlink":
            self._half_slot_bytes, ring_bytes = _hier_ring_layout(self._max_bytes)
            needed_logical = (self._logical_rank ^ 1, self._logical_rank ^ 2)
            self._dma_half_bytes = (
                _hier_dma_half_bytes(dma_max_bytes) if dma_max_bytes > 0 else 0
            )
            dma_bytes = (2 * self._dma_half_bytes + 4096) if dma_max_bytes > 0 else 0
            self._dma_max_bytes = (
                2 * self._dma_half_bytes if self._dma_half_bytes > 0 else 0
            )
        else:
            has_full_p2p = mode == "pcie_tp4"
            (
                self._q_slot_bytes,
                self._oneshot_off,
                self._flags_off,
                ring_bytes,
            ) = _pcie_ring_layout(self._max_bytes, has_full_p2p=has_full_p2p)
            if has_full_p2p:
                needed_logical = tuple(r for r in range(4) if r != self._logical_rank)
            else:
                needed_logical = (self._logical_rank ^ 2, self._logical_rank ^ 1)
            if self._use_i8 and dma_max_bytes > 0:
                self._dma_a_bytes = _RHD_DMA_A_BYTES
                self._dma_b_bytes = _RHD_DMA_B_BYTES
                dma_bytes = self._dma_a_bytes + self._dma_b_bytes + 4096
                self._dma_max_bytes = int(dma_max_bytes)
            else:
                dma_bytes = 0
                self._dma_max_bytes = 0

        with torch.cuda.device(self._device):
            for lr in needed_logical:
                gr = self._logical_to_group[lr]
                p_idx = self._all_local_idx[gr]
                if p_idx == self._local_idx:
                    raise RuntimeError(f"duplicate local CUDA index {p_idx}")
                self._ext.tsuki_sm8x_p2p_tp4_enable_peer(p_idx)
            self._err_host, self._err_dev = (
                int(p) for p in self._ext.tsuki_sm8x_p2p_tp4_alloc_host_err()
            )
            self._err_view = ctypes.c_uint32.from_address(self._err_host)
            try:
                h_ring = torch.zeros(64, dtype=torch.uint8)
                self._my_ring = int(
                    self._ext.tsuki_sm8x_p2p_tp4_alloc_ipc(ring_bytes, h_ring)
                )
                all_ring_h = _gather_group_objects(
                    group, self._rank, bytes(h_ring.numpy().tobytes())
                )
                for lr in needed_logical:
                    gr = self._logical_to_group[lr]
                    peer_h = torch.frombuffer(
                        bytearray(all_ring_h[gr]), dtype=torch.uint8
                    )
                    self._peer_rings[lr] = int(
                        self._ext.tsuki_sm8x_p2p_tp4_open_ipc(peer_h)
                    )
                if dma_bytes > 0:
                    h_dma = torch.zeros(64, dtype=torch.uint8)
                    self._my_dma = int(
                        self._ext.tsuki_sm8x_p2p_tp4_alloc_ipc(dma_bytes, h_dma)
                    )
                    all_dma_h = _gather_group_objects(
                        group, self._rank, bytes(h_dma.numpy().tobytes())
                    )
                    for lr in (self._logical_rank ^ 1, self._logical_rank ^ 2):
                        gr = self._logical_to_group[lr]
                        peer_dh = torch.frombuffer(
                            bytearray(all_dma_h[gr]), dtype=torch.uint8
                        )
                        self._peer_dmas[lr] = int(
                            self._ext.tsuki_sm8x_p2p_tp4_open_ipc(peer_dh)
                        )
                dist.barrier(group=group)
                self._run_startup_self_test()
            except Exception:
                self.close()
                raise

    def _run_startup_self_test(self) -> None:
        """Verify live P2P links and all active ring kernels with 256-byte payloads."""
        probe = torch.full(
            (128,), float(self._rank + 1), dtype=torch.float16, device=self._device
        )
        out = torch.empty_like(probe)
        if self._mode == "hier_2x2_nvlink":
            self._ext.tsuki_sm8x_p2p_tp4_hier_ring(
                probe,
                out,
                self._d_seq,
                self._d_done,
                self._err_dev,
                self._my_ring,
                self._peer_rings[self._logical_rank ^ 1],
                self._peer_rings[self._logical_rank ^ 2],
                self._half_slot_bytes,
                self._logical_rank,
                _SELF_TEST_TIMEOUT_NS,
                False,
            )
            torch.cuda.synchronize(self._device)
            self.check_error()
            if not torch.allclose(out, torch.full_like(out, 10.0), rtol=0.0, atol=0.0):
                raise RuntimeError("SM8x TP4 hier_2x2_nvlink self-test value mismatch")
        elif self._mode == "pcie_tp4":
            other_lrs = [r for r in range(4) if r != self._logical_rank]
            self._ext.tsuki_sm8x_p2p_tp4_1shot_ring(
                probe,
                out,
                self._d_seq,
                self._d_done,
                self._err_dev,
                self._my_ring,
                self._peer_rings[other_lrs[0]],
                self._peer_rings[other_lrs[1]],
                self._peer_rings[other_lrs[2]],
                self._oneshot_off,
                self._flags_off,
                _ONESHOT_MAX_BYTES,
                self._logical_rank,
                _SELF_TEST_TIMEOUT_NS,
                False,
            )
            torch.cuda.synchronize(self._device)
            self.check_error()
            if not torch.allclose(out, torch.full_like(out, 10.0), rtol=0.0, atol=0.0):
                raise RuntimeError("SM8x TP4 1shot self-test value mismatch")
            self._ext.tsuki_sm8x_p2p_tp4_rhd_ring(
                probe,
                out,
                self._d_seq,
                self._d_done,
                self._err_dev,
                self._my_ring,
                self._peer_rings[self._logical_rank ^ 2],
                self._peer_rings[self._logical_rank ^ 1],
                self._q_slot_bytes,
                self._flags_off,
                self._logical_rank,
                _SELF_TEST_TIMEOUT_NS,
                False,
            )
            torch.cuda.synchronize(self._device)
            self.check_error()
            if not torch.allclose(out, torch.full_like(out, 10.0), rtol=0.0, atol=0.0):
                raise RuntimeError("SM8x TP4 rhd self-test value mismatch")
        else:
            self._ext.tsuki_sm8x_p2p_tp4_rhd_ring(
                probe,
                out,
                self._d_seq,
                self._d_done,
                self._err_dev,
                self._my_ring,
                self._peer_rings[self._logical_rank ^ 2],
                self._peer_rings[self._logical_rank ^ 1],
                self._q_slot_bytes,
                self._flags_off,
                self._logical_rank,
                _SELF_TEST_TIMEOUT_NS,
                False,
            )
            torch.cuda.synchronize(self._device)
            self.check_error()
            if not torch.allclose(out, torch.full_like(out, 10.0), rtol=0.0, atol=0.0):
                raise RuntimeError("SM8x TP4 rhd_only self-test value mismatch")
        dist.barrier(group=self._group)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_ar_bytes(self) -> int:
        if self._dma_max_bytes > self._max_bytes:
            return self._dma_max_bytes
        return self._max_bytes

    def check_error(self) -> None:
        if self._err_view is not None:
            err = self._err_view.value
            if err != 0:
                raise RuntimeError(
                    f"SM8x TP4 P2P allreduce peer timeout/error on "
                    f"cuda:{self._device.index} (mode={self._mode}): 0x{err:08x}"
                )

    def can_all_reduce(
        self, inp: torch.Tensor, *, is_capturing: bool = False
    ) -> bool:
        if self._closed or self._ext is None:
            return False
        if (
            inp.dtype not in (torch.float16, torch.bfloat16)
            or not inp.is_cuda
            or not inp.is_contiguous()
            or inp.device != self._device
        ):
            return False
        n_elem = inp.numel()
        if n_elem == 0 or (n_elem & 7) != 0 or (inp.data_ptr() & 15) != 0:
            return False
        nbytes = n_elem * 2
        if self._mode == "hier_2x2_nvlink":
            if 32 <= nbytes <= self._max_bytes:
                return True
            if (
                not is_capturing
                and self._my_dma != 0
                and self._max_bytes < nbytes <= self._dma_max_bytes
            ):
                return True
            return False
        if 64 <= nbytes <= self._max_bytes:
            return True
        if (
            not is_capturing
            and self._use_i8
            and self._my_dma != 0
            and self._max_bytes < nbytes <= self._dma_max_bytes
        ):
            return _can_use_rhd_i8_dma(inp, self._dma_a_bytes, self._dma_b_bytes)
        return False

    def all_reduce(self, inp: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.can_all_reduce(
            inp, is_capturing=torch.cuda.is_current_stream_capturing()
        ):
            return None
        self.check_error()
        nbytes = inp.numel() * 2
        is_bf16 = inp.dtype is torch.bfloat16
        out = torch.empty_like(inp)
        if self._mode == "hier_2x2_nvlink":
            if nbytes <= self._max_bytes:
                self._ext.tsuki_sm8x_p2p_tp4_hier_ring(
                    inp,
                    out,
                    self._d_seq,
                    self._d_done,
                    self._err_dev,
                    self._my_ring,
                    self._peer_rings[self._logical_rank ^ 1],
                    self._peer_rings[self._logical_rank ^ 2],
                    self._half_slot_bytes,
                    self._logical_rank,
                    _RUN_TIMEOUT_NS,
                    is_bf16,
                )
                return out
            self._dma_seq = (self._dma_seq + 1) & 0x00FFFFFF
            if self._dma_seq == 0:
                self._dma_seq = 1
            nv_lr = self._logical_rank ^ 1
            pc_lr = self._logical_rank ^ 2
            use_i8_dma = self._use_i8 and _can_use_hier_i8_dma(
                inp, self._dma_half_bytes
            )
            self._ext.tsuki_sm8x_p2p_tp4_hier_dma(
                inp,
                out,
                self._err_dev,
                self._my_dma,
                self._peer_dmas[nv_lr],
                self._peer_dmas[pc_lr],
                self._all_local_idx[self._logical_to_group[nv_lr]],
                self._all_local_idx[self._logical_to_group[pc_lr]],
                self._dma_half_bytes,
                self._logical_rank,
                self._dma_seq,
                _RUN_TIMEOUT_NS,
                use_i8_dma,
                is_bf16,
            )
            return out

        if nbytes <= self._max_bytes:
            if self._mode == "pcie_tp4" and nbytes <= _ONESHOT_MAX_BYTES:
                other_lrs = [r for r in range(4) if r != self._logical_rank]
                self._ext.tsuki_sm8x_p2p_tp4_1shot_ring(
                    inp,
                    out,
                    self._d_seq,
                    self._d_done,
                    self._err_dev,
                    self._my_ring,
                    self._peer_rings[other_lrs[0]],
                    self._peer_rings[other_lrs[1]],
                    self._peer_rings[other_lrs[2]],
                    self._oneshot_off,
                    self._flags_off,
                    _ONESHOT_MAX_BYTES,
                    self._logical_rank,
                    _RUN_TIMEOUT_NS,
                    is_bf16,
                )
                return out
            self._ext.tsuki_sm8x_p2p_tp4_rhd_ring(
                inp,
                out,
                self._d_seq,
                self._d_done,
                self._err_dev,
                self._my_ring,
                self._peer_rings[self._logical_rank ^ 2],
                self._peer_rings[self._logical_rank ^ 1],
                self._q_slot_bytes,
                self._flags_off,
                self._logical_rank,
                _RUN_TIMEOUT_NS,
                is_bf16,
            )
            return out

        self._dma_seq = (self._dma_seq + 1) & 0x00FFFFFF
        if self._dma_seq == 0:
            self._dma_seq = 1
        pa_lr = self._logical_rank ^ 2
        pb_lr = self._logical_rank ^ 1
        self._ext.tsuki_sm8x_p2p_tp4_rhd_dma_i8(
            inp,
            out,
            self._err_dev,
            self._my_dma,
            self._peer_dmas[pa_lr],
            self._peer_dmas[pb_lr],
            self._all_local_idx[self._logical_to_group[pa_lr]],
            self._all_local_idx[self._logical_to_group[pb_lr]],
            self._dma_a_bytes,
            self._dma_b_bytes,
            self._logical_rank,
            self._dma_seq,
            _RUN_TIMEOUT_NS,
            is_bf16,
        )
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._err_view is not None:
            err = self._err_view.value
            if err != 0:
                logger.error(
                    "SM8x TP4 P2P allreduce recorded peer timeout/error on "
                    "cuda:%s (mode=%s): 0x%08x",
                    self._device.index,
                    self._mode,
                    err,
                )
            self._err_view = None
        if self._ext is not None:
            for ptr in self._peer_dmas.values():
                self._ext.tsuki_sm8x_p2p_tp4_close_ipc(ptr)
            self._peer_dmas.clear()
            if self._my_dma:
                self._ext.tsuki_sm8x_p2p_tp4_free(self._my_dma)
                self._my_dma = 0
            for ptr in self._peer_rings.values():
                self._ext.tsuki_sm8x_p2p_tp4_close_ipc(ptr)
            self._peer_rings.clear()
            if self._my_ring:
                self._ext.tsuki_sm8x_p2p_tp4_free(self._my_ring)
                self._my_ring = 0
            if self._err_host:
                self._ext.tsuki_sm8x_p2p_tp4_free_host_err(self._err_host)
                self._err_host = 0
                self._err_dev = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "TsukiSm8xP2pAllreduceTp4",
    "classify_tp4_topology",
    "compute_tp4_quarter_counts",
    "warmup_tsuki_sm8x_p2p_allreduce_tp4",
]
