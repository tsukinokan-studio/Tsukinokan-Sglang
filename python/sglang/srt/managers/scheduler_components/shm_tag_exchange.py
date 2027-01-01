"""Shared-memory all-gather of a few small integers among the ranks of one host.

The scheduler loop runs two tiny CPU collectives on every pass (the request
broadcast size and the HiCache ready counts). Over the gloo backend each one
costs a few hundred microseconds even when every rank is ready. When all ranks
of the group share a host, this exchange replaces them with a shared-memory
table.

Every stored element carries the call's sequence tag in its high bits, and
readers check each element on its own. So the protocol needs no ordering
between stores of different elements, only single-copy atomic aligned 64-bit
loads and stores. The table is double-buffered by sequence parity: a rank can
reuse a slot only after every rank has published the next call, which a rank
does only after it has finished reading the previous call.

Enabled by SGLANG_OPT_SCHEDULER_SHM_SYNC=1 (default off). Groups that span hosts
keep the stock gloo path unless SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST=1 is also
set: then each host exchanges through shared memory and only the host leaders
meet in one small gloo all_gather (HierTagExchange).
"""

from __future__ import annotations

import ctypes
import logging
import os
import socket
import time
from array import array
from multiprocessing import shared_memory
from typing import Dict, List, Optional, Sequence
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_device

logger = logging.getLogger(__name__)

_TAG_BITS = 23
_VAL_BITS = 40
_TAG_MASK = (1 << _TAG_BITS) - 1
_VAL_MASK = (1 << _VAL_BITS) - 1


def _load_rust_shm_classes():
    # Modified by Tsukinokan Studio (2026): delegate SHM sync/payload ops to pure
    # Rust atomics & GIL-free memcpy when the `mem_cache` extension is available.
    try:
        from sglang.srt.mem_cache.rust_tree_core.mem_cache import (
            RustShmPayloadChannel,
            RustShmTagExchange,
        )

        return RustShmTagExchange, RustShmPayloadChannel
    except ImportError:
        return None, None


_RUST_SHM_TAG_EXCHANGE, _RUST_SHM_PAYLOAD_CHANNEL = _load_rust_shm_classes()


class ShmTagExchange:
    def __init__(
        self,
        group: dist.ProcessGroup,
        kind: str,
        width: int = 8,
        rows: Optional[int] = None,
    ):
        from sglang.srt.utils.stale_shm_cleanup import make_shm_name

        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.width = width
        # One row per rank for allgather; publish_rows / read_rows may use any row count.
        self.rows = self.world if rows is None else rows
        self._seq = 0
        self.timeout_s = float(
            os.environ.get("TORCH_DISTRIBUTED_DEFAULT_TIMEOUT", "1800")
        )
        nbytes = 2 * self.rows * width * 8
        ranks = dist.get_process_group_ranks(group)
        self._creator = self.rank == 0
        if self._creator:
            self.shm = shared_memory.SharedMemory(
                create=True, size=nbytes, name=make_shm_name(f"edgex{kind}")
            )
            self.shm.buf[:nbytes] = bytes(nbytes)
            dist.broadcast_object_list([self.shm.name], src=ranks[0], group=group)
        else:
            recv = [None]
            dist.broadcast_object_list(recv, src=ranks[0], group=group)
            # The creator owns unlinking; do not let this process's tracker unlink it.
            with patch(
                "multiprocessing.resource_tracker.register", lambda *a, **k: None
            ):
                self.shm = shared_memory.SharedMemory(name=recv[0])
        if _RUST_SHM_TAG_EXCHANGE is not None:
            self._rust_exchange = _RUST_SHM_TAG_EXCHANGE(
                self.shm.buf, self.rows, self.width, self.rank, self.timeout_s
            )
            self.table = None
        else:
            self._rust_exchange = None
            self.table = (ctypes.c_int64 * (2 * self.rows * width)).from_buffer(
                self.shm.buf
            )
        dist.barrier(group=group)

    @property
    def seq(self) -> int:
        if self._rust_exchange is not None:
            return self._rust_exchange.seq
        return self._seq

    @seq.setter
    def seq(self, value: int) -> None:
        if self._rust_exchange is not None:
            self._rust_exchange.seq = value
        else:
            self._seq = value

    def allgather(self, values: Sequence[int]) -> List[List[int]]:
        """Every rank passes the same number of values, each in [0, 2**40)."""
        if self._rust_exchange is not None:
            assert len(values) <= self.width and self.rows == self.world
            return self._rust_exchange.allgather(list(values))
        n = len(values)
        assert n <= self.width and self.rows == self.world
        self._seq += 1
        tag = self._seq & _TAG_MASK
        base = (self._seq & 1) * self.rows * self.width
        self._store(base + self.rank * self.width, values, tag)
        return self._wait_rows(base, n, tag)

    def publish_rows(self, table: Sequence[Sequence[int]]) -> None:
        """Single writer: stores every row of this call; the other ranks call read_rows."""
        if self._rust_exchange is not None:
            self._rust_exchange.publish_rows([list(row) for row in table])
            return
        self._seq += 1
        tag = self._seq & _TAG_MASK
        base = (self._seq & 1) * self.rows * self.width
        for r, row in enumerate(table):
            self._store(base + r * self.width, row, tag)

    def read_rows(self, n: int) -> List[List[int]]:
        if self._rust_exchange is not None:
            return self._rust_exchange.read_rows(n)
        self._seq += 1
        tag = self._seq & _TAG_MASK
        return self._wait_rows((self._seq & 1) * self.rows * self.width, n, tag)

    def _store(self, start: int, values: Sequence[int], tag: int) -> None:
        tagged = tag << _VAL_BITS
        for i, v in enumerate(values):
            if not 0 <= v <= _VAL_MASK:
                raise ValueError(f"shm exchange value out of range: {v}")
            self.table[start + i] = tagged | v

    def _wait_rows(self, base: int, n: int, tag: int) -> List[List[int]]:
        t = self.table
        out: List[List[int]] = []
        deadline = None
        for r in range(self.rows):
            row = base + r * self.width
            vals = []
            for i in range(n):
                x = t[row + i]
                while (x >> _VAL_BITS) != tag:
                    if deadline is None:
                        deadline = time.monotonic() + self.timeout_s
                    elif time.monotonic() > deadline:
                        raise RuntimeError(
                            f"shm exchange timed out after {self.timeout_s:.0f}s waiting "
                            f"for rank {r} (seq {self.seq}); a peer scheduler is stuck or dead"
                        )
                    os.sched_yield()
                    x = t[row + i]
                vals.append(x & _VAL_MASK)
            out.append(vals)
        return out

    def close(self):
        try:
            if self._rust_exchange is not None:
                self._rust_exchange.close()
                self._rust_exchange = None
            if self.table is not None:
                del self.table
                self.table = None
            self.shm.close()
            if self._creator:
                self.shm.unlink()
        except Exception:
            pass


class _LeaderLink:
    """Persistent TCP connection between the two host leaders; one send and one exact
    receive per call (payloads are a few hundred bytes, so the sends never block)."""

    def __init__(self, leaders: dist.ProcessGroup, first: bool, timeout_s: float):
        from sglang.srt.utils.network import get_local_ip_auto

        server = None
        box: List[Optional[tuple]] = [None]
        if first:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.bind(("0.0.0.0", 0))
            server.listen(1)
            box[0] = (get_local_ip_auto(), server.getsockname()[1])
        src = dist.get_process_group_ranks(leaders)[0]
        dist.broadcast_object_list(box, src=src, group=leaders)
        if first:
            server.settimeout(timeout_s)
            self.sock, _ = server.accept()
            server.close()
        else:
            self.sock = socket.create_connection(box[0], timeout=timeout_s)
        self.sock.settimeout(timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def swap(self, payload: bytes) -> bytes:
        self.sock.sendall(len(payload).to_bytes(4, "little") + payload)
        size = int.from_bytes(self._recv_exact(4), "little")
        return self._recv_exact(size)

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise RuntimeError(
                    "Shared-memory exchange leader link closed by the peer leader"
                )
            buf += chunk
        return bytes(buf)


class HierTagExchange:
    """ShmTagExchange.allgather for a group that spans hosts: ranks exchange through
    shared memory on their host, and only the host leaders run one gloo all_gather."""

    def __init__(self, group: dist.ProcessGroup, kind: str, width: int = 8):
        ranks = dist.get_process_group_ranks(group)
        me = dist.get_rank(group)
        hostnames: List[Optional[str]] = [None] * len(ranks)
        dist.all_gather_object(hostnames, socket.gethostname(), group=group)
        hosts = list(dict.fromkeys(hostnames))
        # Group ranks per host, in group-rank order (new_group keeps that order).
        self.members = [
            [i for i, h in enumerate(hostnames) if h == host] for host in hosts
        ]
        # new_group is collective over the default group: every rank creates every subgroup.
        local_groups = [
            dist.new_group([ranks[i] for i in m], backend="gloo") for m in self.members
        ]
        self.leaders = dist.new_group(
            [ranks[m[0]] for m in self.members], backend="gloo"
        )
        host = hosts.index(hostnames[me])
        self.is_leader = me == self.members[host][0]
        self.host = host
        self.world = len(ranks)
        self.width = width
        self.local_max = max(len(m) for m in self.members)
        self.local = ShmTagExchange(local_groups[host], kind + "l", width)
        self.full = ShmTagExchange(
            local_groups[host], kind + "f", width, rows=self.world
        )
        # Two hosts: the leaders swap rows over one TCP connection instead of a gloo all_gather.
        self.link = None
        if (
            self.is_leader
            and len(self.members) == 2
            and envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP.get()
        ):
            self.link = _LeaderLink(self.leaders, host == 0, self.local.timeout_s)

    def allgather(self, values: Sequence[int]) -> List[List[int]]:
        n = len(values)
        rows_here = self.local.allgather(values)
        if not self.is_leader:
            return self.full.read_rows(n)
        mine = [v for row in rows_here for v in row]
        if self.link is not None:
            peer = array("q")
            peer.frombytes(self.link.swap(array("q", mine).tobytes()))
            per_host = (
                [mine, peer.tolist()] if self.host == 0 else [peer.tolist(), mine]
            )
        else:
            flat = torch.zeros(self.local_max * n, dtype=torch.int64)
            flat[: len(mine)] = torch.tensor(mine, dtype=torch.int64)
            outs = [torch.empty_like(flat) for _ in self.members]
            dist.all_gather(outs, flat, group=self.leaders)
            per_host = [out.tolist() for out in outs]
        table: List[List[int]] = [[] for _ in range(self.world)]
        for m, vals in zip(self.members, per_host):
            for j, g in enumerate(m):
                table[g] = vals[j * n : (j + 1) * n]
        self.full.publish_rows(table)
        return table


_EXCHANGES: Dict[tuple, object] = {}
_PAYLOAD_CHANNELS: Dict[tuple, Optional["ShmPayloadChannel"]] = {}
_DEFAULT_SHM_PAYLOAD_SLOT_BYTES = 64 * 1024 * 1024


# Modified by Tsukinokan Studio (2026): double-buffered POSIX shared-memory
# payload channel paired with ShmTagExchange for zero-TCP single-node TP broadcasts.
class ShmPayloadChannel:
    __slots__ = ("group", "slot_bytes", "_creator", "shm", "_rust_channel")

    def __init__(
        self,
        group: dist.ProcessGroup,
        kind: str,
        slot_bytes: int = _DEFAULT_SHM_PAYLOAD_SLOT_BYTES,
    ):
        from sglang.srt.utils.stale_shm_cleanup import make_shm_name

        if slot_bytes <= 0:
            raise ValueError(f"slot_bytes must be positive, got {slot_bytes}")
        self.group = group
        self.slot_bytes = slot_bytes
        rank = dist.get_rank(group)
        ranks = dist.get_process_group_ranks(group)
        self._creator = rank == 0
        nbytes = 2 * slot_bytes
        if self._creator:
            self.shm = shared_memory.SharedMemory(
                create=True, size=nbytes, name=make_shm_name(f"edgep{kind}")
            )
            dist.broadcast_object_list([self.shm.name], src=ranks[0], group=group)
        else:
            recv = [None]
            dist.broadcast_object_list(recv, src=ranks[0], group=group)
            with patch(
                "multiprocessing.resource_tracker.register", lambda *a, **k: None
            ):
                self.shm = shared_memory.SharedMemory(name=recv[0])
        self._rust_channel = (
            _RUST_SHM_PAYLOAD_CHANNEL(self.shm.buf, self.slot_bytes)
            if _RUST_SHM_PAYLOAD_CHANNEL is not None
            else None
        )
        dist.barrier(group=group)

    def can_fit(self, size: int) -> bool:
        return 0 < size <= self.slot_bytes

    def write_slot(self, seq: int, payload: bytes | bytearray | memoryview) -> None:
        size = len(payload)
        if not self.can_fit(size):
            raise ValueError(
                f"shm payload size {size} exceeds slot capacity {self.slot_bytes}"
            )
        if self._rust_channel is not None:
            self._rust_channel.write_slot(seq, payload)
            return
        base = (seq & 1) * self.slot_bytes
        self.shm.buf[base : base + size] = payload

    def read_slot(self, seq: int, size: int) -> memoryview:
        if not self.can_fit(size):
            raise ValueError(
                f"shm payload size {size} exceeds slot capacity {self.slot_bytes}"
            )
        if self._rust_channel is not None:
            # Wrap in memoryview so callers calling `.release()` keep working unchanged.
            return memoryview(self._rust_channel.read_slot(seq, size))
        base = (seq & 1) * self.slot_bytes
        return memoryview(self.shm.buf)[base : base + size]

    def close(self) -> None:
        try:
            if self._rust_channel is not None:
                self._rust_channel.close()
                self._rust_channel = None
            self.shm.close()
            if self._creator:
                self.shm.unlink()
        except Exception:
            pass


def get_shm_payload_channel(
    group: Optional[dist.ProcessGroup],
    kind: str,
    *,
    slot_bytes: int = _DEFAULT_SHM_PAYLOAD_SLOT_BYTES,
) -> Optional[ShmPayloadChannel]:
    """Collective on first call per (group, kind): single-node groups only."""
    if group is None:
        return None
    key = (id(group), kind, slot_bytes)
    if key not in _PAYLOAD_CHANNELS:
        if get_device().sleep_on_idle or dist.get_world_size(group) <= 1:
            _PAYLOAD_CHANNELS[key] = None
        else:
            from sglang.srt.distributed.parallel_state import in_the_same_node_as

            if all(in_the_same_node_as(group, source_rank=0)):
                # Default Docker /dev/shm is 64 MiB; guard collectively so all
                # ranks agree before allocating the 2 * slot_bytes buffer.
                ranks = dist.get_process_group_ranks(group)
                need = 2 * slot_bytes + 16 * 1024 * 1024
                can_alloc = [False]
                if dist.get_rank(group) == 0:
                    try:
                        st = os.statvfs("/dev/shm")
                        can_alloc[0] = (st.f_bavail * st.f_frsize) >= need
                    except OSError:
                        can_alloc[0] = False
                dist.broadcast_object_list(can_alloc, src=ranks[0], group=group)
                if can_alloc[0]:
                    _PAYLOAD_CHANNELS[key] = ShmPayloadChannel(group, kind, slot_bytes)
                    logger.info(
                        "Shared-memory payload channel '%s' enabled (%d MiB/slot) "
                        "for a %d-rank group",
                        kind,
                        slot_bytes // (1024 * 1024),
                        dist.get_world_size(group),
                    )
                else:
                    logger.warning(
                        "Skipping SHM payload channel '%s': /dev/shm lacks "
                        "%d MiB free (pass --shm-size or --ipc=host to enable)",
                        kind,
                        need // (1024 * 1024),
                    )
                    _PAYLOAD_CHANNELS[key] = None
            else:
                _PAYLOAD_CHANNELS[key] = None
    return _PAYLOAD_CHANNELS[key]


def get_shm_exchange(
    group: Optional[dist.ProcessGroup],
    kind: str,
    multihost: bool = False,
    width: int = 8,
    *,
    force_enable: bool = False,
):
    """Collective on first call per (group, kind): every rank of the group must call it
    at the same point. Returns None (stock path) when disabled, under --sleep-on-idle,
    or when the group spans hosts and the caller did not opt in with multihost=True."""
    if group is None:
        return None
    key = (id(group), kind)
    if key not in _EXCHANGES or (force_enable and _EXCHANGES[key] is None):
        if (
            not (force_enable or envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.get())
            # an idle rank 0 sleeps in its poller; the waiting ranks would spin meanwhile
            or get_device().sleep_on_idle
            or dist.get_world_size(group) <= 1
        ):
            _EXCHANGES[key] = None
        else:
            from sglang.srt.distributed.parallel_state import in_the_same_node_as

            same = in_the_same_node_as(group, source_rank=0)
            if all(same):
                _EXCHANGES[key] = ShmTagExchange(group, kind, width)
                logger.info(
                    "Shared-memory exchange '%s' enabled for a %d-rank group",
                    kind,
                    dist.get_world_size(group),
                )
            elif (
                multihost
                and envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get()
                and dist.get_world_size() == dist.get_world_size(group)
            ):
                # Only when this group is the whole default group, so the subgroup
                # creation inside is collective over exactly these ranks.
                _EXCHANGES[key] = HierTagExchange(group, kind, width)
                logger.info(
                    "Hierarchical shared-memory exchange '%s' enabled for a %d-rank group on %d hosts",
                    kind,
                    dist.get_world_size(group),
                    len(_EXCHANGES[key].members),
                )
            else:
                _EXCHANGES[key] = None
    return _EXCHANGES[key]


def fold_u64(x: int) -> List[int]:
    """Split an arbitrary int into two 32-bit halves of its low 64 bits."""
    x &= (1 << 64) - 1
    return [x & 0xFFFFFFFF, x >> 32]
