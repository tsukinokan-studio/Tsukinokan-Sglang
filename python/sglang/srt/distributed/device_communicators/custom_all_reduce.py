# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/device_communicators/custom_all_reduce.py
# Copyright (c) 2026-2027 Tsukinokan Studio for operator modifications.
# https://tsukinokan-sglang.tsukinokan.com/

import ctypes
import logging
from contextlib import contextmanager
from functools import partial
from typing import Any, List, Optional, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import sglang.srt.distributed.device_communicators.custom_all_reduce_ops as ops
from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
    can_use_custom_all_reduce_with_nvlink,
    is_weak_contiguous,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.utils import (
    get_bool_env_var,
    is_cuda,
    is_hip,
    is_musa,
    log_info_on_rank0,
)

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_musa = is_musa()

logger = logging.getLogger(__name__)


class CustomAllreduce:
    _SUPPORTED_WORLD_SIZES = [2, 4, 6, 8]
    # The kernels throw on other dtypes (csrc/allreduce/custom_all_reduce.cu, .hip).
    _SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
    _MAX_CAR_SIZE = 8192 * 1024
    if _is_hip:
        # crossover is at 16MB buffer size for ROCm
        _MAX_CAR_SIZE = 2 * 8192 * 1024
    if _is_musa:
        # crossover is at 128MB buffer size for MUSA
        _MAX_CAR_SIZE = 16 * 8196 * 1024

    # max_size: max supported allreduce size
    def __init__(
        self,
        group: ProcessGroup,
        device: Union[int, str, torch.device],
        max_size=_MAX_CAR_SIZE,
        enable_register_for_capturing: bool = True,
    ) -> None:
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bind to f"cuda:{local_rank}".
            enable_register_for_capturing: directly register graph-owned input
                buffers instead of staging them through the shared input buffer.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device, and all communicators in this group
        are in the same node.
        """
        self._IS_CAPTURING = False
        self.disabled = True  # This can be modified in-place by context manager in piecewise cuda graph runner
        self.original_disabled = True  # To store the original state
        self.use_amd_deterministic_impl = _use_amd_deterministic_impl()
        self._tsuki_p2p_ar = None
        self._ptr = 0

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        assert isinstance(device, torch.device)
        self.device = device
        self.group = group
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self.max_size = max_size
        self.full_nvlink = False

        sm8x_p2p_enabled, sm8x_p2p_i8 = _tsuki_sm8x_p2p_flags()
        if sm8x_p2p_enabled and _is_cuda and self.world_size in (2, 4):
            if self._tsuki_init_sm8x_p2p_ar(group, device, use_i8=sm8x_p2p_i8):
                return

        if not ops.IS_CUSTOM_AR_AVAILABLE:
            # disable because of missing custom allreduce library
            # e.g. in a non-cuda environment
            return

        full_nvlink = can_use_custom_all_reduce_with_nvlink(
            group=group,
            device=device,
            supported_world_size=self._SUPPORTED_WORLD_SIZES,
            cls_name="CustomAllreduce",
        )
        if full_nvlink is None:
            return  # fail to get nvlink status

        self.full_nvlink = full_nvlink
        rank = self.rank
        world_size = self.world_size
        # Only the ROCm path takes its IPC staging buffer from the caching
        # allocator; the CUDA path uses cudaMalloc and does not check it.
        expandable_segments = False

        if not _is_hip:
            # Buffers memory are owned by this Python class and passed to C++.
            # Meta data composes of two parts: meta data for synchronization and a
            # temporary buffer for storing intermediate allreduce results.
            self.meta_ptrs = self.create_shared_buffer(
                ops.meta_size() + max_size, group=group
            )
            # This is a pre-registered IPC buffer. In eager mode, input tensors
            # are first copied into this buffer before allreduce is performed
            self.buffer_ptrs = self.create_shared_buffer(max_size, group=group)
            # This is a buffer for storing the tuples of pointers pointing to
            # IPC buffers from all ranks. Each registered tuple has size of
            # 8*world_size bytes where world_size is at most 8. Allocating 8MB
            # is enough for 131072 such tuples. The largest model I've seen only
            # needs less than 10000 of registered tuples.
            self.rank_data = torch.empty(
                max_size, dtype=torch.uint8, device=self.device
            )
            self._ptr = ops.init_custom_ar(
                self.meta_ptrs, self.rank_data, rank, self.full_nvlink
            )
            ops.register_buffer(self._ptr, self.buffer_ptrs)
        else:
            # meta data buffers need to be "uncached" for signal on MI200
            self.meta = ops.allocate_meta_buffer(ops.meta_size() + max_size)
            allocator_settings = _allocator_settings()
            expandable_segments = bool(allocator_settings.get("expandable_segments"))
            # `self.buffer` is exported with hipIpcGetMemHandle, which rejects
            # the VMM-backed memory of an expandable segment.
            with _expandable_segments_disabled(allocator_settings):
                self.buffer = torch.empty(
                    max_size, dtype=torch.uint8, device=self.device
                )
            handle = ops.get_meta_buffer_ipc_handle(self.meta)
            shard_data = (
                bytes(handle),  # ipc handle to base ptr
                0,  # offset of base ptr
            )
            handles, offsets = self._gather_ipc_meta(shard_data)
            self.rank_data = torch.empty(
                max_size, dtype=torch.uint8, device=self.device
            )
            self._ptr = ops.init_custom_ar(
                self.meta, self.rank_data, handles, offsets, rank, self.full_nvlink
            )
            self.register_buffer(self.buffer)

        self.disabled = False
        self.original_disabled = False  # Ensure original_disabled == disabled
        self.tms_cudagraph = envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        # Tensors captured into a graph come from the caching allocator, so with
        # expandable segments they cannot be exported to peers either; copy them
        # into the pre-registered `self.buffer` instead.
        self.enable_register_for_capturing = enable_register_for_capturing and not (
            self.tms_cudagraph or expandable_segments
        )

    @staticmethod
    def create_shared_buffer(
        size_in_bytes: int, group: Optional[ProcessGroup] = None
    ) -> List[int]:
        """
        Creates a shared buffer and returns a list of pointers
        representing the buffer on all processes in the group.
        """
        lib = CudaRTLibrary()
        pointer = lib.cudaMalloc(size_in_bytes)
        if _is_musa:
            lib.cudaMemset(pointer, 0, size_in_bytes)
        handle = lib.cudaIpcGetMemHandle(pointer)
        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=group)

        pointers: List[int] = []
        for i, h in enumerate(handles):
            if i == rank:
                pointers.append(pointer.value)  # type: ignore
            else:
                pointers.append(lib.cudaIpcOpenMemHandle(h).value)  # type: ignore

        return pointers

    @staticmethod
    def free_shared_buffer(
        pointers: List[int], group: Optional[ProcessGroup] = None
    ) -> None:
        rank = dist.get_rank(group=group)
        lib = CudaRTLibrary()
        lib.cudaFree(ctypes.c_void_p(pointers[rank]))

    def _tsuki_consensus_active(self, group: ProcessGroup, local_ok: bool) -> bool:
        try:
            dev = (
                self.device
                if dist.get_backend(group) == "nccl"
                else torch.device("cpu")
            )
            flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device=dev)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
            return int(flag.item()) == 1
        except Exception as exc:
            logger.warning("[AR] Tsuki SM8x P2P allreduce consensus failed: %s", exc)
            return False

    def _tsuki_probe_nvlink_matrix(
        self, group: ProcessGroup, phys_ids: List[int]
    ) -> List[List[bool]]:
        n = len(phys_ids)
        matrix = [[False] * n for _ in range(n)]
        ranks = sorted(dist.get_process_group_ranks(group=group))
        if self.rank == 0:
            try:
                import pynvml

                pynvml.nvmlInit()
                try:
                    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in phys_ids]
                    for i in range(n):
                        for j in range(i + 1, n):
                            try:
                                status = pynvml.nvmlDeviceGetP2PStatus(
                                    handles[i],
                                    handles[j],
                                    pynvml.NVML_P2P_CAPS_INDEX_NVLINK,
                                )
                                ok = status == pynvml.NVML_P2P_STATUS_OK
                            except pynvml.NVMLError:
                                ok = False
                            matrix[i][j] = ok
                            matrix[j][i] = ok
                finally:
                    pynvml.nvmlShutdown()
            except Exception as exc:
                logger.warning(
                    "[AR] SM8x P2P NVLink probe failed (%s); treating as PCIe-only.",
                    exc,
                )
        slot = [matrix] if self.rank == 0 else [None]
        dist.broadcast_object_list(slot, src=ranks[0], group=group, device="cpu")
        return slot[0]

    def _tsuki_init_sm8x_p2p_ar(
        self, group: ProcessGroup, device: torch.device, *, use_i8: bool
    ) -> bool:
        """Initialize opt-in SM80/SM86 P2P AllReduce for TP=2 or non-full-NVLink TP=4."""
        if not _is_cuda or self.use_amd_deterministic_impl or self.world_size not in (2, 4):
            return False
        from sglang.srt.distributed.parallel_state import in_the_same_node_as
        from sglang.srt.utils.cuda_vmm_utils import resolve_physical_device_index

        same_node = all(in_the_same_node_as(group, source_rank=0))
        if not self._tsuki_consensus_active(group, same_node):
            return False
        local_cap_ok = (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability(device) in ((8, 0), (8, 6))
            and torch.cuda.device_count() >= self.world_size
        )
        if not self._tsuki_consensus_active(group, local_cap_ok):
            return False

        from .tsuki_sm8x_p2p_allreduce import _gather_group_objects

        local_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        try:
            phys_idx = int(resolve_physical_device_index(device))
        except Exception as exc:
            logger.warning("[AR] SM8x P2P physical GPU index probe failed: %s", exc)
            phys_idx = -1
        if not self._tsuki_consensus_active(group, phys_idx >= 0):
            return False

        gathered = _gather_group_objects(group, self.rank, (local_idx, phys_idx))
        all_local_idx = [int(item[0]) for item in gathered]
        all_phys_idx = [int(item[1]) for item in gathered]
        nv_matrix = self._tsuki_probe_nvlink_matrix(group, all_phys_idx)
        w = self.world_size
        if all(
            nv_matrix[i][j] and nv_matrix[j][i]
            for i in range(w)
            for j in range(w)
            if i != j
        ):
            return False

        if w == 2:
            from .tsuki_sm8x_p2p_allreduce import (
                TsukiSm8xP2pAllreduce,
                warmup_tsuki_sm8x_p2p_allreduce,
            )

            if not self._tsuki_consensus_active(
                group, warmup_tsuki_sm8x_p2p_allreduce(device)
            ):
                return False
            peer_idx = all_local_idx[1 - self.rank]
            local_p2p_ok = (
                peer_idx != local_idx
                and 0 <= peer_idx < torch.cuda.device_count()
                and torch.cuda.can_device_access_peer(local_idx, peer_idx)
            )
            if not self._tsuki_consensus_active(group, local_p2p_ok):
                return False
            comm = None
            init_ok = False
            try:
                comm = TsukiSm8xP2pAllreduce(group, device, use_i8=use_i8)
                init_ok = True
            except Exception as exc:
                logger.warning("[AR] SM8x P2P TP=2 allreduce init failed: %s", exc)
            if not self._tsuki_consensus_active(group, init_ok):
                if comm is not None:
                    comm.close()
                return False
        else:
            from .tsuki_sm8x_p2p_allreduce_tp4 import (
                TsukiSm8xP2pAllreduceTp4,
                classify_tp4_topology,
                warmup_tsuki_sm8x_p2p_allreduce_tp4,
            )

            if not self._tsuki_consensus_active(
                group, warmup_tsuki_sm8x_p2p_allreduce_tp4(device)
            ):
                return False
            dev_count = torch.cuda.device_count()
            p2p_row = [
                (
                    i == self.rank
                    or (
                        all_local_idx[i] != local_idx
                        and 0 <= all_local_idx[i] < dev_count
                        and torch.cuda.can_device_access_peer(
                            local_idx, all_local_idx[i]
                        )
                    )
                )
                for i in range(4)
            ]
            p2p_matrix = _gather_group_objects(group, self.rank, p2p_row)
            mode, logical_order = classify_tp4_topology(nv_matrix, p2p_matrix)
            if mode in ("full_nvlink", "unsupported") or logical_order is None:
                log_info_on_rank0(
                    logger,
                    f"[AR] Skipping opt-in Tsuki SM8x P2P TP=4 allreduce "
                    f"(classified mode={mode}); falling back.",
                )
                return False
            comm = None
            init_ok = False
            try:
                comm = TsukiSm8xP2pAllreduceTp4(
                    group,
                    device,
                    mode=mode,
                    logical_to_group_rank=logical_order,
                    all_local_idx=all_local_idx,
                    use_i8=use_i8,
                )
                init_ok = True
            except Exception as exc:
                logger.warning(
                    "[AR] SM8x P2P TP=4 allreduce init failed (mode=%s): %s",
                    mode,
                    exc,
                )
            if not self._tsuki_consensus_active(group, init_ok):
                if comm is not None:
                    comm.close()
                return False

        self._tsuki_p2p_ar = comm
        self.disabled = False
        self.original_disabled = False
        self._ptr = 0
        self.enable_register_for_capturing = False
        log_info_on_rank0(
            logger,
            f"[AR] Using opt-in Tsuki SM8x P2P allreduce (mode={comm.mode}, "
            f"i8={use_i8}, ring={comm.max_bytes // 1024} KiB, "
            f"max={comm.max_ar_bytes // (1024 * 1024)} MiB)",
        )
        return True

    @contextmanager
    def capture(self):
        """
        The main responsibility of this context manager is the
        `register_graph_buffers` call at the end of the context.
        It records all the buffer addresses used in the CUDA graph.
        """
        try:
            self._IS_CAPTURING = True
            yield
        finally:
            self._IS_CAPTURING = False
            if not self.disabled and self._ptr:
                self.register_graph_buffers()

    def _get_ipc_meta(self, inp: torch.Tensor):
        # _share_cuda_() doesn't accept meta buffer not allocated from
        # PyTorch cache allocator, use direct HIP call to get IPC handle
        handle = ops.get_meta_buffer_ipc_handle(inp)
        shard_data = (
            bytes(handle),  # ipc handle to base ptr
            0,  # offset of base ptr
        )
        return self._gather_ipc_meta(shard_data)

    def _gather_ipc_meta(self, shard_data):
        # Note: don't use `[[None]] * self.world_size` here
        # because it will create a list of the same reference
        all_data: List[Optional[Any]] = [[None] for i in range(self.world_size)]
        all_data[self.rank][0] = shard_data

        ranks = dist.get_process_group_ranks(group=self.group)
        ranks.sort()
        for i, rank in enumerate(ranks):
            dist.broadcast_object_list(
                all_data[i], src=rank, group=self.group, device="cpu"
            )

        # we cannot directly use `dist.all_gather_object` here
        # because it is incompatible with `gloo` backend under inference mode.
        # see https://github.com/pytorch/pytorch/issues/126032 for details.

        handles = []
        offsets = []
        for i in range(len(all_data)):
            handles.append(all_data[i][0][0])  # type: ignore
            offsets.append(all_data[i][0][1])  # type: ignore
        return handles, offsets

    def register_buffer(self, inp: torch.Tensor):
        handles, offsets = self._get_ipc_meta(inp)
        ops.register_buffer(self._ptr, inp, handles, offsets)

    def register_graph_buffers(self):
        if _is_hip:
            handle, offset = ops.get_graph_buffer_ipc_meta(self._ptr)
            handles, offsets = self._gather_ipc_meta((bytes(handle), offset))
            log_info_on_rank0(logger, f"Registering {len(offset)} cuda graph addresses")
            ops.register_graph_buffers(self._ptr, handles, offsets)
        else:
            handle, offset = ops.get_graph_buffer_ipc_meta(self._ptr)
            log_info_on_rank0(logger, f"Registering {len(offset)} cuda graph addresses")
            # We cannot directly use `dist.all_gather_object` here
            # because it is incompatible with `gloo` backend under inference mode.
            # see https://github.com/pytorch/pytorch/issues/126032 for details.
            all_data = [
                [None, None] for _ in range(dist.get_world_size(group=self.group))
            ]
            all_data[self.rank] = [handle, offset]
            ranks = sorted(dist.get_process_group_ranks(group=self.group))
            for i, rank in enumerate(ranks):
                dist.broadcast_object_list(
                    all_data[i], src=rank, group=self.group, device="cpu"
                )
            # Unpack list of tuples to tuple of lists.
            handles = [d[0] for d in all_data]  # type: ignore
            offsets = [d[1] for d in all_data]  # type: ignore
            ops.register_graph_buffers(self._ptr, handles, offsets)

    def should_custom_ar(self, inp: torch.Tensor):
        if self.disabled:
            return False
        if inp.dtype not in self._SUPPORTED_DTYPES:
            return False
        inp_size = inp.numel() * inp.element_size()
        # custom allreduce requires input byte size to be multiples of 16
        if inp_size % 16 != 0:
            return False
        if not is_weak_contiguous(inp):
            return False
        if self._tsuki_p2p_ar is not None:
            is_capturing = torch.cuda.is_current_stream_capturing() or (
                self._IS_CAPTURING and not is_in_tc_piecewise_cuda_graph()
            )
            return self._tsuki_p2p_ar.can_all_reduce(inp, is_capturing=is_capturing)
        # for 4 or more non NVLink-capable GPUs, custom allreduce provides
        # little performance improvement over NCCL.
        if not _is_hip:
            if self.world_size == 2 or self.full_nvlink:
                return inp_size <= self.max_size
            return False

        if _is_hip:
            if self.use_amd_deterministic_impl:
                return True
            if self.full_nvlink:
                return inp_size <= self.max_size
            return False

        return False

    def _all_reduce_impl(self, inp: torch.Tensor, registered: bool):
        out = torch.empty_like(inp)
        if not _is_hip:  # CUDA-like
            if registered:
                ops.all_reduce(self._ptr, inp, out, 0, 0)
            else:
                ops.all_reduce(
                    self._ptr, inp, out, self.buffer_ptrs[self.rank], self.max_size
                )
        elif self.use_amd_deterministic_impl:
            inp_size = inp.numel() * inp.element_size()
            if inp_size <= self.max_size:
                reg_buffer = self.buffer.view(inp.dtype)[: inp.numel()]
                ops.deterministic_all_reduce_unreg(self._ptr, inp, reg_buffer, out)
            else:
                self._deterministic_all_reduce_oversized(inp, out)
        else:  # normal AMD ROCm path
            if registered:
                ops.all_reduce_reg(self._ptr, inp, out)
            else:
                ops.all_reduce_unreg(self._ptr, inp, self.buffer, out)
        return out

    def _deterministic_all_reduce_oversized(
        self, inp: torch.Tensor, out: torch.Tensor
    ) -> None:
        """Reduce an input larger than `self.buffer` one piece at a time.

        Registering the input instead would be cheaper per call, but each
        registration permanently consumes a `rank_data` slot, so a server that
        keeps seeing oversized inputs (a large `chunked_prefill_size` is enough
        to produce one per forward pass) eventually dies with "Rank data buffer
        is overflowed". Splitting cannot change the result of any element: an
        all-reduce is elementwise, and the 1-stage kernel accumulates ranks in
        a fixed order regardless of how many elements it is given.
        """
        # `should_custom_ar` only guarantees weak contiguity, so alias the flat
        # memory span the kernel reads rather than going through `view`.
        flat_inp = inp.as_strided((inp.numel(),), (1,))
        flat_out = out.as_strided((out.numel(),), (1,))
        reg_buffer = self.buffer.view(inp.dtype)
        # `max_size` is a multiple of 16 bytes, so every piece keeps the 16-byte
        # size and alignment the kernel requires.
        chunk = self.max_size // inp.element_size()
        for beg in range(0, flat_inp.numel(), chunk):
            piece = flat_inp[beg : beg + chunk]
            ops.deterministic_all_reduce_unreg(
                self._ptr,
                piece,
                reg_buffer[: piece.numel()],
                flat_out[beg : beg + chunk],
            )

    def custom_all_reduce(self, input: torch.Tensor) -> Optional[torch.Tensor]:
        """The main allreduce API that provides support for cuda graph."""
        # When custom allreduce is disabled, this will be None.
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._tsuki_p2p_ar is not None:
            if (
                self._IS_CAPTURING
                and not torch.cuda.is_current_stream_capturing()
                and not is_in_tc_piecewise_cuda_graph()
            ):
                return torch.zeros_like(input)
            return self._tsuki_p2p_ar.all_reduce(input)
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self._all_reduce_impl(
                    input, registered=self.enable_register_for_capturing
                )
            else:
                # Could be warmup OR piecewise cuda graph split op execution.
                # In piecewise cuda graph, split ops run eagerly outside the graph
                # but _IS_CAPTURING is still True. We need to do real all-reduce.
                if is_in_tc_piecewise_cuda_graph():
                    # Split op execution - do real all-reduce
                    return self._all_reduce_impl(input, registered=False)
                else:
                    # True warmup - mimic the allocation pattern since custom
                    # allreduce is out-of-place.
                    return torch.zeros_like(input)
        else:
            return self._all_reduce_impl(input, registered=False)

    def close(self):
        if self._tsuki_p2p_ar is not None:
            self._tsuki_p2p_ar.close()
            self._tsuki_p2p_ar = None
        if not self.disabled and self._ptr:
            if ops is not None:
                ops.dispose(self._ptr)
            if _is_cuda:
                self.free_shared_buffer(self.meta_ptrs)
                self.free_shared_buffer(self.buffer_ptrs)
            self._ptr = 0

    def __del__(self):
        self.close()


def _tsuki_sm8x_p2p_flags() -> tuple[bool, bool]:
    if not get_context().is_config_namespace_published("exec"):
        return False, False
    comm = get_exec().comm
    return (
        bool(comm.tsukinokan_sglang_sm8x_p2p_allreduce),
        bool(comm.tsukinokan_sglang_sm8x_p2p_allreduce_i8),
    )


def dispatch_custom_allreduce(
    group: ProcessGroup,
    device: torch.device,
):
    """Return the custom all-reduce class to use.

    The JIT-compiled CustomAllReduceV2 is the default on CUDA and, on ROCm
    gfx1250, for single-node all-SPX groups of 2 or 4 ranks and groups of
    partition pairs with 4, 6 or 8 ranks on one node or 12 or 16 across nodes
    (see default_on_gfx1250), where deterministic inference and DP attention
    keep the AITER / 1-stage path unless SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2
    is set. Other ROCm archs use v2 only with
    SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2=1. Multi-node v2 is admitted only
    for a single NVLink clique, or on ROCm a single gfx1250 fabric clique (see
    can_use_custom_all_reduce_v2); other cross-node groups fall back to NCCL.

    Otherwise CUDA uses the legacy CustomAllreduce. ROCm uses sglang's
    CustomAllreduce with 1-stage AR enabled, else AiterCustomAllreduce if
    available. Either is built for copy-in graph capture when DP lanes may
    replay different graphs (see _enable_register_for_capturing).
    """
    if _use_custom_all_reduce_v2(group, device):
        from .custom_all_reduce_v2 import (
            CustomAllReduceV2,
            can_use_custom_all_reduce_v2,
        )

        if can_use_custom_all_reduce_v2(group=group, device=device):
            if _is_hip:
                log_info_on_rank0(logger, "[AR] Using CustomAllReduceV2 (JIT)")
            else:
                logger.debug("[AR] Using CustomAllReduceV2 (JIT-compiled)")
            return CustomAllReduceV2

    if _is_cuda or _is_musa:
        return CustomAllreduce

    assert _is_hip

    enable_register_for_capturing = _enable_register_for_capturing()

    if envs.SGLANG_USE_1STAGE_ALLREDUCE.is_set():
        if envs.SGLANG_USE_1STAGE_ALLREDUCE.get():
            logger.debug(
                "[AR] All-reduce: 1-stage kernel (SGLANG_USE_1STAGE_ALLREDUCE=1)"
            )
        else:
            logger.debug("[AR] All-reduce: default (SGLANG_USE_1STAGE_ALLREDUCE=0)")
    elif envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        logger.debug(
            "[AR] All-reduce: 1-stage kernel (deterministic inference enabled)"
        )
    else:
        logger.debug("[AR] All-reduce: default")

    # On AMD with 1-stage AR, use sglang's CustomAllreduce
    # (AiterCustomAllreduce doesn't have deterministic_all_reduce method)
    if _use_amd_deterministic_impl():
        return partial(
            CustomAllreduce,
            enable_register_for_capturing=enable_register_for_capturing,
        )

    if get_bool_env_var("SGLANG_USE_AITER_AR", default="true"):
        try:
            from aiter.dist.device_communicators.custom_all_reduce import (
                CustomAllreduce as AiterCustomAllreduce,
            )

            logger.info("[AR] Using AiterCustomAllreduce (AMD default)")
            return partial(
                AiterCustomAllreduce,
                enable_register_for_capturing=enable_register_for_capturing,
            )
        except ImportError as e:
            logger.warning(
                "[AR] Aiter custom all-reduce not available; "
                "falling back to sglang CustomAllreduce. Details: %s",
                e,
            )
            return partial(
                CustomAllreduce,
                enable_register_for_capturing=enable_register_for_capturing,
            )

    return partial(
        CustomAllreduce,
        enable_register_for_capturing=enable_register_for_capturing,
    )


def _use_custom_all_reduce_v2(group: ProcessGroup, device: torch.device) -> bool:
    """Whether dispatch tries CustomAllReduceV2 before the platform default."""
    use_v2 = envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2
    if _is_cuda:
        return use_v2.get()
    if not _is_hip:
        return False
    if use_v2.is_set():
        return use_v2.get()
    from .custom_all_reduce_v2 import _is_gfx1250, default_on_gfx1250

    if not _is_gfx1250(device):
        return False
    if _use_amd_deterministic_impl() or _uses_aiter_only_collectives():
        return False
    return default_on_gfx1250(group, device)


def _uses_aiter_only_collectives() -> bool:
    """Whether the run relies on AITER collectives CustomAllReduceV2 lacks.

    DP attention uses the reduce-scatter DP-MoE combine
    (SGLANG_DP_USE_REDUCE_SCATTER), which falls back to RCCL with v2. AITER
    all-reduce fusion does not count: v2 fuses the all-reduce with the residual
    add and RMSNorm on gfx1250, and a per-group quant then runs separately.
    """
    from sglang.srt.runtime_context import get_context, get_parallel

    # unknown config: keep the platform default
    if not get_context().is_config_namespace_published("exec"):
        return True
    return get_parallel().attn_dp_enabled


def _enable_register_for_capturing() -> bool:
    """Whether custom AR may bind graph-owned input pointers directly.

    DSA DP-attention lanes may replay different decode graphs at the same time.
    Direct registration bakes a peer-pointer tuple for one captured graph into
    each custom-AR call. If another rank replays a different graph, that tuple
    still points at the peer buffer from the original graph and reads stale
    data. Copy-in uses one pre-registered address per rank across every graph,
    so independently selected graph variants remain compatible.
    """
    if envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get():
        return False

    from sglang.srt.runtime_context import (
        attention_backends,
        get_context,
        get_parallel,
    )

    # Before publish there is no backend to check; raising here would make the
    # caller drop custom AR for the group.
    if not get_context().is_config_namespace_published("exec"):
        return True

    _prefill_backend, decode_backend = attention_backends()
    # "nsa" is the deprecated alias for "dsa".
    if get_parallel().attn_dp_enabled and decode_backend in ("dsa", "nsa"):
        logger.info(
            "[AR] DSA with DP attention: custom all-reduce, all-gather and "
            "reduce-scatter use copy-in buffers during CUDA graph capture"
        )
        return False
    return True


def _allocator_settings() -> dict:
    """Return the caching allocator's current settings, or `{}` for another backend.

    Only the native backend has expandable segments, and the cudaMallocAsync
    backend raises on `_snapshot()`.
    """
    if torch.cuda.get_allocator_backend() != "native":
        return {}
    # torch only gained a direct getter for these in 2.12; the snapshot carries
    # them on every version the ROCm images ship.
    return torch.cuda.memory._snapshot().get("allocator_settings", {})


@contextmanager
def _expandable_segments_disabled(settings: dict):
    """Allocate from regular segments inside the block, then restore the settings.

    `settings` is the current configuration, as returned by `_allocator_settings()`.
    """
    if not settings.get("expandable_segments"):
        yield
        return
    # Every call resets max_split_size_mb, roundup_power2_divisions and
    # garbage_collection_threshold unless it names them, so restore the last
    # configuration string, re-enabling expandable segments in case it did not.
    last_config = settings.get("PYTORCH_CUDA_ALLOC_CONF")
    restore = ",".join(filter(None, [last_config, "expandable_segments:True"]))
    torch.cuda.memory._set_allocator_settings("expandable_segments:False")
    try:
        yield
    finally:
        torch.cuda.memory._set_allocator_settings(restore)


def _use_amd_deterministic_impl() -> bool:
    if not _is_hip:  # CUDA is always deterministic
        return False
    if envs.SGLANG_USE_1STAGE_ALLREDUCE.is_set():
        return envs.SGLANG_USE_1STAGE_ALLREDUCE.get()
    else:
        return envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
