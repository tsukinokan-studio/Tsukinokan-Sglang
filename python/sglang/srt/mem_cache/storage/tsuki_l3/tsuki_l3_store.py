# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

"""Thin Python wrapper over the pure Rust `sglang-tsuki-l3` L3 storage engine.

All segment allocation, hard byte-quota accounting, `O_DIRECT` + `pread`/`pwrite`
I/O, S3-FIFO/LRU in-place eviction, BLAKE3 integrity verification, and atomic
`index.snap` persistence run in Rust (`sglang.srt.mem_cache.storage.tsuki_l3._core`)
with the GIL released.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any, List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    l3_page_span,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.pool_host import HostKVCache

logger = logging.getLogger(__name__)

_DEFAULT_ROOT_DIR = "/tmp/tsuki_l3"
_DEFAULT_MAX_GB = 64.0
_DEFAULT_SEGMENT_GB = 2.0
_DEFAULT_SNAPSHOT_INTERVAL = 256
_DIRECT_IO_LAYOUTS = ("page_first", "page_first_direct")


def _load_core_cls():
    try:
        from sglang.srt.mem_cache.storage.tsuki_l3._core import TsukiL3Store
    except ImportError as exc:
        raise ImportError(
            "The 'tsuki_l3' storage backend requires the compiled Rust extension "
            "'sglang.srt.mem_cache.storage.tsuki_l3._core' (crate rust/sglang-tsuki-l3). "
            "Build with `python python/setup.py build_rust --inplace` or enable the "
            "sglang-tsuki-l3 wheel build."
        ) from exc
    return TsukiL3Store


class TsukiL3Storage(HiCacheStorage):
    """HiCacheStorage adapter forwarding L3 operations to `sglang-tsuki-l3`."""

    def __init__(
        self,
        storage_config: HiCacheStorageConfig,
        mem_pool_host: Optional[HostKVCache] = None,
    ):
        if (
            storage_config.unified_suffixes is not None
            or storage_config.unified_pool_plans is not None
        ):
            raise ValueError(
                "TsukiL3Storage stores whole pages and does not support the unified "
                "storage key scheme."
            )
        extra = storage_config.extra_config or {}
        self.root_dir = str(
            extra.get("root_dir")
            or extra.get("file_storage_path")
            or envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.get()
            or _DEFAULT_ROOT_DIR
        )
        self.enable_storage_metrics = storage_config.enable_storage_metrics
        self.mem_pool_host: Optional[HostKVCache] = mem_pool_host
        self.registered_pools: dict[str, HostKVCache] = {}
        self._pool_direct_io: dict[str, bool] = {}
        self._pool_page_bytes: dict[str, int] = {}
        self._finalized = False

        self._metrics_lock = threading.Lock()
        self._prefetch_pgs: list[int] = []
        self._backup_pgs: list[int] = []
        self._prefetch_bandwidth: list[float] = []
        self._backup_bandwidth: list[float] = []

        storage_rank = 0 if storage_config.is_mla_model else storage_config.tp_rank
        ns_fields = [
            "tsuki_l3_v1",
            storage_config.model_name or "",
            storage_rank,
            storage_config.tp_size,
            storage_config.pp_rank,
            storage_config.pp_size,
            storage_config.attn_cp_rank,
            storage_config.attn_cp_size,
            storage_config.is_mla_model,
            storage_config.tp_lcm_size,
            storage_config.should_split_heads,
        ]
        namespace_key = "\0".join(str(field) for field in ns_fields)

        core_cls = _load_core_cls()
        self._core = core_cls(
            root_dir=self.root_dir,
            namespace_key=namespace_key,
            max_gb=float(extra.get("max_gb", _DEFAULT_MAX_GB)),
            segment_gb=float(extra.get("segment_gb", _DEFAULT_SEGMENT_GB)),
            io_threads=int(extra.get("io_threads", 0)),
            o_direct=bool(extra.get("o_direct", True)),
            eviction=str(extra.get("eviction", "s3fifo")),
            verify_checksum=bool(extra.get("verify_checksum", True)),
            snapshot_interval_writes=int(
                extra.get("snapshot_interval_writes", _DEFAULT_SNAPSHOT_INTERVAL)
            ),
        )
        if mem_pool_host is not None:
            self.register_mem_pool_host(mem_pool_host)

    @staticmethod
    def _inspect_pool(host_pool: HostKVCache) -> tuple[bool, int]:
        if host_pool.layout in _DIRECT_IO_LAYOUTS:
            probe = torch.arange(l3_page_span(host_pool), dtype=torch.int64)
            meta = host_pool.get_page_buffer_meta(probe)
            if meta is not None and meta[0] and len(meta[0]) == len(meta[1]):
                return True, sum(int(size) for size in meta[1])
        dummy = host_pool.get_dummy_flat_data_page()
        return False, int(dummy.numel() * dummy.element_size())

    def _register_pool(self, pool_name: str, host_pool: HostKVCache) -> None:
        direct_io, page_bytes = self._inspect_pool(host_pool)
        self.registered_pools[pool_name] = host_pool
        self._pool_direct_io[pool_name] = direct_io
        self._pool_page_bytes[pool_name] = page_bytes
        self._core.register_pool(pool_name, page_bytes)

    def register_mem_pool_host(self, mem_pool_host: HostKVCache) -> None:
        self.mem_pool_host = mem_pool_host
        self._register_pool(str(PoolName.KV), mem_pool_host)

    def register_mem_host_pool_v2(
        self, host_pool: HostKVCache, host_pool_name: str
    ) -> None:
        name = str(host_pool_name)
        if name == PoolName.KV:
            self.mem_pool_host = host_pool
        self._register_pool(name, host_pool)

    def on_host_pools_registered(self) -> None:
        self._core.finalize_pools()
        self._finalized = True

    def _ensure_finalized(self) -> None:
        if not self._finalized:
            self._core.finalize_pools()
            self._finalized = True

    def _record_metrics(
        self, *, prefetch: bool, pages: int, num_bytes: int, elapsed_s: float
    ) -> None:
        if not self.enable_storage_metrics or pages == 0:
            return
        bandwidth = num_bytes / 1e9 / max(elapsed_s, 1e-9)
        with self._metrics_lock:
            if prefetch:
                self._prefetch_pgs.append(pages)
                self._prefetch_bandwidth.append(bandwidth)
            else:
                self._backup_pgs.append(pages)
                self._backup_bandwidth.append(bandwidth)

    def exists(self, key: str) -> bool:
        self._ensure_finalized()
        return bool(self._core.exists(str(PoolName.KV), key))

    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        return self.batch_exists_v2(keys, extra_info=extra_info).kv_hit_pages

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        self._ensure_finalized()
        extra_queries = [
            (
                str(t.name),
                list(t.keys or []),
                t.hit_policy.value if isinstance(t.hit_policy, PoolHitPolicy) else str(t.hit_policy),
                int(t.block_pages),
                int(t.group_pages),
            )
            for t in (pool_transfers or [])
        ]
        kv_hit_pages, extra_hits, restorable = self._core.batch_exists_v2(
            keys, extra_queries
        )
        return PoolTransferResult(
            kv_hit_pages=kv_hit_pages,
            extra_pool_hit_pages=extra_hits,
            restorable_prefix_pages=restorable,
        )

    def _pool_spans(
        self, host_pool: HostKVCache, host_indices: torch.Tensor, num_pages: int
    ) -> Optional[list[list[tuple[int, int]]]]:
        if num_pages == 0:
            return []
        ptrs, sizes = host_pool.get_page_buffer_meta(host_indices)
        if not ptrs or len(ptrs) != len(sizes) or len(ptrs) % num_pages != 0:
            logger.error(
                "TsukiL3Storage invalid page buffer metadata (%d ptrs for %d pages)",
                len(ptrs) if ptrs else 0,
                num_pages,
            )
            return None
        per_page = len(ptrs) // num_pages
        return [
            [(int(ptrs[i + j]), int(sizes[i + j])) for j in range(per_page)]
            for i in range(0, len(ptrs), per_page)
        ]

    def _transfer_pool(
        self,
        pool_name: str,
        host_pool: HostKVCache,
        keys: List[str],
        host_indices: Optional[torch.Tensor],
        *,
        read: bool,
    ) -> tuple[List[bool], int, int]:
        page_span = l3_page_span(host_pool)
        expected = len(keys) * page_span
        if host_indices is None or host_indices.numel() != expected:
            logger.error(
                "TsukiL3Storage %s indices mismatch for %s: expected %d, got %d",
                "read" if read else "write",
                pool_name,
                expected,
                host_indices.numel() if host_indices is not None else 0,
            )
            return [False] * len(keys), 0, 0
        if not keys:
            return [], 0, 0

        page_bytes = self._pool_page_bytes[pool_name]
        if self._pool_direct_io[pool_name]:
            spans = self._pool_spans(host_pool, host_indices, len(keys))
            if spans is None:
                return [False] * len(keys), 0, 0
            op = self._core.batch_read_ptrs if read else self._core.batch_write_ptrs
            results = list(op(pool_name, keys, spans))
            hits = sum(1 for ok in results if ok)
            return results, hits, hits * page_bytes

        results: List[bool] = []
        hits = 0
        for i, key in enumerate(keys):
            offset = int(host_indices[i * page_span].item())
            if read:
                data = self._core.read_bytes(pool_name, key, page_bytes)
                if data is None:
                    results.append(False)
                    continue
                target = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                host_pool.set_from_flat_data_page(offset, target)
                results.append(True)
                hits += 1
            else:
                page = host_pool.get_data_page(offset, flat=True)
                raw = (
                    page.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                )
                ok = bool(self._core.write_bytes(pool_name, key, raw))
                results.append(ok)
                if ok:
                    hits += 1
        return results, hits, hits * page_bytes

    def _batch_io_v2(
        self, transfers: List[PoolTransfer], *, read: bool
    ) -> dict[str, List[bool]]:
        self._ensure_finalized()
        start = time.perf_counter()
        results: dict[str, List[bool]] = {}
        pages = 0
        num_bytes = 0
        for transfer in transfers:
            name = str(transfer.name)
            res, pool_pages, pool_bytes = self._transfer_pool(
                name,
                self.registered_pools[name],
                transfer.keys or [],
                transfer.host_indices,
                read=read,
            )
            results[name] = res
            pages = max(pages, pool_pages)
            num_bytes += pool_bytes
        self._record_metrics(
            prefetch=read,
            pages=pages,
            num_bytes=num_bytes,
            elapsed_s=time.perf_counter() - start,
        )
        return results

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        return self._batch_io_v2(transfers, read=True)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        return self._batch_io_v2(transfers, read=False)

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        return self.batch_get_v2(
            [PoolTransfer(name=PoolName.KV, host_indices=host_indices, keys=keys)],
            extra_info=extra_info,
        )[str(PoolName.KV)]

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        return self.batch_set_v2(
            [PoolTransfer(name=PoolName.KV, host_indices=host_indices, keys=keys)],
            extra_info=extra_info,
        )[str(PoolName.KV)]

    def get(
        self,
        key: str,
        target_location: torch.Tensor,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        self._ensure_finalized()
        size = int(target_location.numel() * target_location.element_size())
        data = self._core.read_bytes(str(PoolName.KV), key, size)
        if data is None:
            return None
        src = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        if target_location.is_contiguous():
            target_location.view(torch.uint8).view(-1).copy_(src)
        else:
            target_location.copy_(
                src.view(target_location.dtype).view(target_location.shape)
            )
        return target_location

    def batch_get(
        self,
        keys: List[str],
        target_locations: List[torch.Tensor],
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        return [self.get(k, loc) for k, loc in zip(keys, target_locations)]

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        self._ensure_finalized()
        if value is None:
            return False
        raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return bool(self._core.write_bytes(str(PoolName.KV), key, raw))

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        if values is None:
            return False
        return all(self.set(k, v) for k, v in zip(keys, values))

    def clear(self) -> bool:
        self._ensure_finalized()
        return bool(self._core.clear())

    def get_stats(self):
        if not self.enable_storage_metrics:
            return None
        from sglang.srt.observability.metrics_collector import StorageMetrics

        with self._metrics_lock:
            metrics = StorageMetrics(
                prefetch_pgs=self._prefetch_pgs,
                backup_pgs=self._backup_pgs,
                prefetch_bandwidth=self._prefetch_bandwidth,
                backup_bandwidth=self._backup_bandwidth,
            )
            self._prefetch_pgs = []
            self._backup_pgs = []
            self._prefetch_bandwidth = []
            self._backup_bandwidth = []
        return metrics

    def close(self) -> None:
        self._core.close()
