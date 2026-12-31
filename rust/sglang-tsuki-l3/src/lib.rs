// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

//! Pure Rust industrial L3 KV cache engine (`tsuki_l3`).
//!
//! Features:
//! - Hard byte quota (`max_gb`) decoupled from filesystem `statvfs` watermarks.
//! - Pre-allocated fixed-size segment files with `O_DIRECT` + `pread`/`pwrite`.
//! - 64-shard concurrent hash index with S3-FIFO (10%/90% + Ghost) or LRU eviction
//!   reusing slots in place (zero runtime `unlink`).
//! - 64-byte `TSK3` slot headers with keyed BLAKE3 integrity verification.
//! - Atomic `index.snap` persistence for fast restarts.
//! - Full SGLang `batch_exists_v2` semantics (`all_pages`, `trailing_pages`, `block_groups`).

pub mod evict;
pub mod format;
pub mod index;
pub mod io;
pub mod snapshot;

#[cfg(feature = "python-extension")]
pub mod py;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::evict::{EvictionPolicy, PoolEvictor, SlotCoord};
use crate::format::{
    align_up_4k, compute_payload_mac, derive_key128, namespace_id_from_str, Key128, SlotHeader,
    FORMAT_VERSION, SLOT_HEADER_LEN,
};
use crate::index::{ShardedIndex, SlotRef};
use crate::io::{remove_file_if_exists, segment_filename, AlignedBuf, SegmentFile};
use crate::snapshot::{load_snapshot, remove_snapshot_if_exists, write_snapshot_atomic};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

thread_local! {
    static IO_BOUNCE_BUF: RefCell<AlignedBuf> = RefCell::new(AlignedBuf::new(0).expect("empty aligned buf"));
}

/// Configuration for [`TsukiL3Engine`].
#[derive(Clone, Debug)]
pub struct TsukiL3Config {
    pub root_dir: PathBuf,
    pub namespace_key: String,
    pub max_gb: f64,
    pub segment_gb: f64,
    pub io_threads: usize,
    pub o_direct: bool,
    pub eviction: EvictionPolicy,
    pub verify_checksum: bool,
    pub snapshot_interval_writes: u64,
}

impl TsukiL3Config {
    pub fn validate(&self) -> Result<(u64, u64, usize), String> {
        if !self.max_gb.is_finite() || self.max_gb <= 0.0 {
            return Err(format!("tsuki_l3 max_gb must be positive, got {}", self.max_gb));
        }
        if !self.segment_gb.is_finite() || self.segment_gb <= 0.0 {
            return Err(format!(
                "tsuki_l3 segment_gb must be positive, got {}",
                self.segment_gb
            ));
        }
        let max_bytes = (self.max_gb * GIB).round() as u64;
        if max_bytes < 4096 {
            return Err(format!(
                "tsuki_l3 max_gb yields {max_bytes} bytes (< 4096)"
            ));
        }
        let raw_seg = (self.segment_gb * GIB).round() as u64;
        let seg_bytes = raw_seg.max(4096).min(max_bytes);
        let io_threads = if self.io_threads == 0 {
            let cpus = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            (cpus / 2).clamp(4, 16)
        } else {
            self.io_threads.max(1)
        };
        Ok((max_bytes, seg_bytes, io_threads))
    }
}

/// Hit policy matching `sglang.srt.mem_cache.hicache_storage.PoolHitPolicy`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HitPolicy {
    AllPages,
    TrailingPages,
    BlockGroups,
}

impl HitPolicy {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "all_pages" => Ok(Self::AllPages),
            "trailing_pages" => Ok(Self::TrailingPages),
            "block_groups" => Ok(Self::BlockGroups),
            other => Err(format!("Unsupported pool hit policy '{other}'")),
        }
    }
}

/// Per-pool existence check descriptor for `batch_exists_v2`.
#[derive(Clone, Debug)]
pub struct ExtraPoolExistsQuery {
    pub pool_name: String,
    pub keys: Vec<String>,
    pub hit_policy: HitPolicy,
    pub block_pages: usize,
    pub group_pages: usize,
}

/// Outcome of `batch_exists_v2`, matching `PoolTransferResult`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BatchExistsOutcome {
    pub kv_hit_pages: usize,
    pub extra_pool_hit_pages: HashMap<String, usize>,
    pub restorable_prefix_pages: Vec<usize>,
}

/// Raw host memory span `(address, byte_len)` for zero-copy transfers.
#[derive(Clone, Copy, Debug)]
pub struct RawSpan {
    pub addr: usize,
    pub len: usize,
}

/// Snapshot of runtime counters exported to SGLang metrics.
#[derive(Clone, Debug, Default)]
pub struct TsukiL3Stats {
    pub index_entries: u64,
    pub allocated_bytes: u64,
    pub max_bytes: u64,
    pub reads: u64,
    pub read_hits: u64,
    pub read_misses: u64,
    pub writes: u64,
    pub write_dedupes: u64,
    pub evictions: u64,
    pub checksum_errors: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub o_direct_segments: u64,
}

struct PoolState {
    pool_id: u16,
    name: String,
    page_bytes: usize,
    slot_stride: u64,
    segments: RwLock<Vec<Arc<SegmentFile>>>,
    evictor: PoolEvictor,
}

struct EngineStats {
    reads: AtomicU64,
    read_hits: AtomicU64,
    read_misses: AtomicU64,
    writes: AtomicU64,
    write_dedupes: AtomicU64,
    evictions: AtomicU64,
    checksum_errors: AtomicU64,
    bytes_read: AtomicU64,
    bytes_written: AtomicU64,
    o_direct_segments: AtomicU64,
    writes_since_snapshot: AtomicU64,
}

impl EngineStats {
    fn new() -> Self {
        Self {
            reads: AtomicU64::new(0),
            read_hits: AtomicU64::new(0),
            read_misses: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            write_dedupes: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            checksum_errors: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            o_direct_segments: AtomicU64::new(0),
            writes_since_snapshot: AtomicU64::new(0),
        }
    }
}

/// Core multi-threaded L3 KV cache storage engine.
pub struct TsukiL3Engine {
    cfg: TsukiL3Config,
    max_bytes: u64,
    segment_bytes: u64,
    io_threads: usize,
    finalized: AtomicBool,
    namespace_id: RwLock<[u8; 32]>,
    ns_dir: RwLock<PathBuf>,
    pools: RwLock<Vec<Arc<PoolState>>>,
    pool_ids: RwLock<HashMap<String, u16>>,
    index: ShardedIndex,
    // Lock order: io_gate -> alloc_mu -> snapshot_mu.
    // Readers/writers hold io_gate.read(); clear() uses try_write() so it
    // never deletes segments or clears the index under an active writer.
    io_gate: RwLock<()>,
    alloc_mu: Mutex<()>,
    snapshot_mu: Mutex<()>,
    closed: AtomicBool,
    allocated_bytes: AtomicU64,
    io_pool: RwLock<Option<ThreadPool>>,
    stats: EngineStats,
}

impl TsukiL3Engine {
    pub fn new(cfg: TsukiL3Config) -> Result<Self, String> {
        let (max_bytes, segment_bytes, io_threads) = cfg.validate()?;
        fs::create_dir_all(&cfg.root_dir)
            .map_err(|e| format!("create root_dir {} failed: {e}", cfg.root_dir.display()))?;
        let init_ns_id = namespace_id_from_str(&cfg.namespace_key);
        let init_dir = cfg.root_dir.clone();
        Ok(Self {
            cfg,
            max_bytes,
            segment_bytes,
            io_threads,
            finalized: AtomicBool::new(false),
            namespace_id: RwLock::new(init_ns_id),
            ns_dir: RwLock::new(init_dir),
            pools: RwLock::new(Vec::new()),
            pool_ids: RwLock::new(HashMap::new()),
            index: ShardedIndex::new(),
            io_gate: RwLock::new(()),
            alloc_mu: Mutex::new(()),
            snapshot_mu: Mutex::new(()),
            closed: AtomicBool::new(false),
            allocated_bytes: AtomicU64::new(0),
            io_pool: RwLock::new(None),
            stats: EngineStats::new(),
        })
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes.load(Ordering::Acquire)
    }

    /// Register a host pool before `finalize_pools()`. Idempotent for identical specs.
    pub fn register_pool(&self, name: &str, page_bytes: usize) -> Result<u16, String> {
        if self.finalized.load(Ordering::Acquire) {
            return Err("cannot register pools after finalize_pools()".to_string());
        }
        if page_bytes == 0 {
            return Err(format!("pool '{name}' page_bytes must be > 0"));
        }
        let slot_stride = align_up_4k((SLOT_HEADER_LEN as u64).checked_add(page_bytes as u64)
            .ok_or_else(|| format!("pool '{name}' page_bytes overflow"))?)
            .ok_or_else(|| format!("pool '{name}' slot_stride overflow"))?;
        if slot_stride > self.max_bytes {
            return Err(format!(
                "pool '{name}' slot_stride ({slot_stride} B) exceeds max_bytes ({})",
                self.max_bytes
            ));
        }

        let mut ids = self.pool_ids.write();
        let mut pools = self.pools.write();
        if let Some(&existing_id) = ids.get(name) {
            let existing = &pools[existing_id as usize];
            if existing.page_bytes != page_bytes {
                return Err(format!(
                    "pool '{name}' already registered with page_bytes={}, got {page_bytes}",
                    existing.page_bytes
                ));
            }
            return Ok(existing_id);
        }
        let pool_id = u16::try_from(pools.len())
            .map_err(|_| "tsuki_l3 supports at most 65535 pools".to_string())?;
        let state = Arc::new(PoolState {
            pool_id,
            name: name.to_string(),
            page_bytes,
            slot_stride,
            segments: RwLock::new(Vec::new()),
            evictor: PoolEvictor::new(self.cfg.eviction),
        });
        pools.push(state);
        ids.insert(name.to_string(), pool_id);
        Ok(pool_id)
    }

    /// Finalize namespace identity, reserve sidecar segments, reload `index.snap`,
    /// and start the dedicated rayon I/O pool.
    pub fn finalize_pools(&self) -> Result<(), String> {
        let _alloc_guard = self.alloc_mu.lock();
        if self.finalized.load(Ordering::Acquire) {
            return Ok(());
        }
        let pools = self.pools.read().clone();
        if pools.is_empty() {
            return Err("tsuki_l3 requires at least one registered pool".to_string());
        }

        // Fold sorted pool geometry into namespace_id so incompatible layouts never collide.
        let mut specs: Vec<(&str, usize)> = pools
            .iter()
            .map(|p| (p.name.as_str(), p.page_bytes))
            .collect();
        specs.sort_by(|a, b| a.0.cmp(b.0));
        let mut identity = format!("v{FORMAT_VERSION}\0{}\0", self.cfg.namespace_key);
        for (name, bytes) in specs {
            identity.push_str(&format!("{name}={bytes};"));
        }
        let ns_id = namespace_id_from_str(&identity);
        let ns_hex = bytes_to_hex12(&ns_id);
        let ns_dir = self.cfg.root_dir.join(format!("ns-{ns_hex}"));
        fs::create_dir_all(&ns_dir)
            .map_err(|e| format!("create namespace dir {} failed: {e}", ns_dir.display()))?;
        *self.namespace_id.write() = ns_id;
        *self.ns_dir.write() = ns_dir.clone();

        // Reload existing segment files matching each pool's stride and slot budget.
        let mut total_alloc = 0u64;
        for pool in &pools {
            let mut seg_id: u16 = 0;
            loop {
                let path = ns_dir.join(segment_filename(pool.pool_id, seg_id));
                if !path.exists() {
                    break;
                }
                let meta = fs::metadata(&path)
                    .map_err(|e| format!("stat {} failed: {e}", path.display()))?;
                let file_len = meta.len();
                let usable_slots = file_len / pool.slot_stride;
                if usable_slots == 0 || total_alloc.saturating_add(file_len) > self.max_bytes {
                    break;
                }
                let seg_size = usable_slots * pool.slot_stride;
                let seg = Arc::new(SegmentFile::open_or_create(
                    &path,
                    seg_size,
                    self.cfg.o_direct,
                )?);
                if seg.o_direct_active {
                    self.stats.o_direct_segments.fetch_add(1, Ordering::Relaxed);
                }
                pool.segments.write().push(seg);
                pool.evictor.add_segment(seg_id, usable_slots as u32);
                total_alloc += seg_size;
                seg_id = match seg_id.checked_add(1) {
                    Some(next) => next,
                    None => break,
                };
            }
        }
        self.allocated_bytes.store(total_alloc, Ordering::Release);

        // Restore validated snapshot entries if present.
        if let Some(entries) = load_snapshot(&ns_dir, &ns_id) {
            let mut per_pool: HashMap<u16, Vec<(Key128, SlotCoord, u64, u64)>> = HashMap::new();
            for (key, slot_ref) in entries {
                let Some(pool) = pools.get(slot_ref.pool_id as usize) else {
                    continue;
                };
                if slot_ref.payload_len as usize != pool.page_bytes {
                    continue;
                }
                let segs = pool.segments.read();
                let Some(seg) = segs.get(slot_ref.seg_id as usize) else {
                    continue;
                };
                let max_slots = seg.size_bytes / pool.slot_stride;
                if (slot_ref.slot_idx as u64) >= max_slots {
                    continue;
                }
                drop(segs);
                let normalized = SlotRef {
                    generation: slot_ref.generation & !1u64,
                    ..slot_ref
                };
                self.index.insert(key, normalized);
                per_pool.entry(slot_ref.pool_id).or_default().push((
                    key,
                    SlotCoord {
                        seg_id: slot_ref.seg_id,
                        slot_idx: slot_ref.slot_idx,
                    },
                    normalized.payload_len,
                    normalized.generation,
                ));
            }
            for (pool_id, restored) in per_pool {
                pools[pool_id as usize].evictor.restore_occupied(&restored);
            }
        }

        // Guarantee every sidecar pool at least one segment so KV cannot starve sidecars.
        let sidecar_target_floor = (self.max_bytes / 16).max(4096);
        for pool in &pools {
            if pool.name == "kv" || !pool.segments.read().is_empty() {
                continue;
            }
            let min_bytes = pool
                .slot_stride
                .saturating_mul(16)
                .max(sidecar_target_floor)
                .min(self.segment_bytes);
            let _ = self.allocate_segment_locked(pool, min_bytes);
        }

        // Ensure KV pool starts with one segment if budget permits.
        if let Some(&kv_id) = self.pool_ids.read().get("kv") {
            let kv_pool = &pools[kv_id as usize];
            if kv_pool.segments.read().is_empty() {
                let _ = self.allocate_segment_locked(kv_pool, self.segment_bytes);
            }
        }

        let thread_pool = ThreadPoolBuilder::new()
            .num_threads(self.io_threads)
            .thread_name(|idx| format!("tsuki-l3-io-{idx}"))
            .build()
            .map_err(|e| format!("failed to build rayon I/O pool: {e}"))?;
        *self.io_pool.write() = Some(thread_pool);
        self.finalized.store(true, Ordering::Release);
        Ok(())
    }

    fn allocate_segment_locked(
        &self,
        pool: &Arc<PoolState>,
        desired_bytes: u64,
    ) -> Result<bool, String> {
        let cur_alloc = self.allocated_bytes.load(Ordering::Acquire);
        let remaining = self.max_bytes.saturating_sub(cur_alloc);
        if remaining < pool.slot_stride {
            return Ok(false);
        }
        let target = desired_bytes.min(self.segment_bytes).min(remaining);
        let num_slots = (target / pool.slot_stride).min(u32::MAX as u64);
        if num_slots == 0 {
            return Ok(false);
        }
        let seg_size = num_slots * pool.slot_stride;
        let seg_id = {
            let segs = pool.segments.read();
            match u16::try_from(segs.len()) {
                Ok(id) => id,
                Err(_) => return Ok(false),
            }
        };
        let path = self.ns_dir.read().join(segment_filename(pool.pool_id, seg_id));
        let seg = Arc::new(SegmentFile::open_or_create(
            &path,
            seg_size,
            self.cfg.o_direct,
        )?);
        if seg.o_direct_active {
            self.stats.o_direct_segments.fetch_add(1, Ordering::Relaxed);
        }
        pool.segments.write().push(seg);
        pool.evictor.add_segment(seg_id, num_slots as u32);
        self.allocated_bytes
            .fetch_add(seg_size, Ordering::AcqRel);
        Ok(true)
    }

    fn try_grow_pool(&self, pool: &Arc<PoolState>) -> Result<bool, String> {
        let _guard = self.alloc_mu.lock();
        if pool.evictor.has_free_slots() {
            return Ok(true);
        }
        self.allocate_segment_locked(pool, self.segment_bytes)
    }

    fn pool_by_name(&self, name: &str) -> Result<Arc<PoolState>, String> {
        let id = *self
            .pool_ids
            .read()
            .get(name)
            .ok_or_else(|| format!("unknown tsuki_l3 pool '{name}'"))?;
        Ok(self.pools.read()[id as usize].clone())
    }

    fn key_for(&self, pool_id: u16, key: &str) -> Key128 {
        let ns_id = self.namespace_id.read();
        derive_key128(&ns_id, pool_id, key)
    }

    pub fn exists_key(&self, pool_name: &str, key: &str) -> bool {
        let Some(&pool_id) = self.pool_ids.read().get(pool_name) else {
            return false;
        };
        let k128 = self.key_for(pool_id, key);
        self.index.contains(&k128)
    }

    /// Full SGLang `batch_exists_v2` semantics across KV and sidecar pools.
    pub fn batch_exists_v2(
        &self,
        kv_keys: &[String],
        extra_pools: &[ExtraPoolExistsQuery],
    ) -> BatchExistsOutcome {
        let kv_pool_id = self.pool_ids.read().get("kv").copied();
        let kv_pages = match kv_pool_id {
            Some(pid) => kv_keys
                .iter()
                .take_while(|k| self.index.contains(&self.key_for(pid, k)))
                .count(),
            None => 0,
        };

        let mut extra_pool_hit_pages = HashMap::new();
        if kv_pages > 0 {
            extra_pool_hit_pages.insert("kv".to_string(), kv_pages);
        }
        let mut restorable: Vec<usize> = (1..=kv_pages).collect();

        for query in extra_pools {
            let pid = match self.pool_ids.read().get(&query.pool_name).copied() {
                Some(id) => id,
                None => {
                    if query.hit_policy != HitPolicy::BlockGroups {
                        restorable.clear();
                    }
                    continue;
                }
            };
            let present_kv = |idx: usize| -> bool {
                kv_keys
                    .get(idx)
                    .map(|k| self.index.contains(&self.key_for(pid, k)))
                    .unwrap_or(false)
            };
            let present_query = |idx: usize| -> bool {
                query
                    .keys
                    .get(idx)
                    .map(|k| self.index.contains(&self.key_for(pid, k)))
                    .unwrap_or(false)
            };
            match query.hit_policy {
                HitPolicy::AllPages => {
                    if restorable.is_empty() {
                        continue;
                    }
                    let boundary = (0..kv_pages).take_while(|&i| present_kv(i)).count();
                    if boundary > 0 {
                        extra_pool_hit_pages.insert(query.pool_name.clone(), boundary);
                    }
                    restorable.retain(|&p| p <= boundary);
                }
                HitPolicy::TrailingPages => {
                    if restorable.is_empty() {
                        continue;
                    }
                    // Matches SGLang's PoolTransfer contract (`swa.py`, `sim_storage.py`,
                    // `seaweedfs_store.py`, `mooncake_store.py`): `query.keys.len()`
                    // specifies the trailing window length while lookups use `kv_keys`.
                    let trailing = query.keys.len().max(1);
                    let mut allowed = HashSet::new();
                    let mut max_boundary = 0usize;
                    for prefix_len in 1..=kv_pages {
                        let start = prefix_len.saturating_sub(trailing);
                        if (start..prefix_len).all(present_kv) {
                            allowed.insert(prefix_len);
                            max_boundary = prefix_len;
                        }
                    }
                    if max_boundary > 0 {
                        extra_pool_hit_pages.insert(query.pool_name.clone(), max_boundary);
                    }
                    restorable.retain(|p| allowed.contains(p));
                }
                HitPolicy::BlockGroups => {
                    if query.block_pages == 0 || query.group_pages == 0 {
                        continue;
                    }
                    let mut complete_pages = 0usize;
                    let total = query.keys.len();
                    let mut offset = 0usize;
                    while offset + query.group_pages <= total {
                        if (offset..offset + query.group_pages).all(present_query) {
                            complete_pages += query.block_pages;
                            offset += query.group_pages;
                        } else {
                            break;
                        }
                    }
                    if complete_pages > 0 {
                        extra_pool_hit_pages.insert(query.pool_name.clone(), complete_pages);
                    }
                }
            }
        }

        let final_pages = restorable.last().copied().unwrap_or(0);
        BatchExistsOutcome {
            kv_hit_pages: final_pages,
            extra_pool_hit_pages,
            restorable_prefix_pages: restorable,
        }
    }

    fn read_into_fn<F>(&self, pool: &Arc<PoolState>, key: &str, copy_out: F) -> bool
    where
        F: FnOnce(&[u8]) -> bool,
    {
        let _io_guard = self.io_gate.read();
        self.stats.reads.fetch_add(1, Ordering::Relaxed);
        let k128 = self.key_for(pool.pool_id, key);
        let Some(slot_ref) = self.index.get(&k128) else {
            self.stats.read_misses.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        if slot_ref.pool_id != pool.pool_id || slot_ref.payload_len as usize != pool.page_bytes {
            self.stats.read_misses.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let coord = SlotCoord {
            seg_id: slot_ref.seg_id,
            slot_idx: slot_ref.slot_idx,
        };
        let Some(_pin) = pool.evictor.try_pin_slot(coord, slot_ref.generation) else {
            self.stats.read_misses.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let Some(seg) = pool.segments.read().get(slot_ref.seg_id as usize).cloned() else {
            self.stats.read_misses.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let offset = (slot_ref.slot_idx as u64) * pool.slot_stride;
        let io_len = pool.slot_stride as usize;
        let ns_id = *self.namespace_id.read();

        let ok = IO_BOUNCE_BUF.with(|cell| {
            let mut bounce = cell.borrow_mut();
            if bounce.ensure_len(io_len).is_err() {
                return false;
            }
            if seg.pread_exact(offset, bounce.as_mut_slice(io_len)).is_err() {
                return false;
            }
            let buf = bounce.as_slice(io_len);
            let hdr_bytes: &[u8; SLOT_HEADER_LEN] = match buf[..SLOT_HEADER_LEN].try_into() {
                Ok(b) => b,
                Err(_) => return false,
            };
            let Some(hdr) = SlotHeader::decode(hdr_bytes) else {
                self.stats.checksum_errors.fetch_add(1, Ordering::Relaxed);
                self.index.remove_if_gen(&k128, slot_ref.generation);
                return false;
            };
            if hdr.pool_id != pool.pool_id
                || hdr.generation != slot_ref.generation
                || hdr.key_hash != k128
                || hdr.payload_len != slot_ref.payload_len
            {
                self.stats.checksum_errors.fetch_add(1, Ordering::Relaxed);
                self.index.remove_if_gen(&k128, slot_ref.generation);
                return false;
            }
            let payload = &buf[SLOT_HEADER_LEN..SLOT_HEADER_LEN + pool.page_bytes];
            if self.cfg.verify_checksum && compute_payload_mac(&ns_id, payload) != hdr.payload_mac {
                self.stats.checksum_errors.fetch_add(1, Ordering::Relaxed);
                self.index.remove_if_gen(&k128, slot_ref.generation);
                return false;
            }
            copy_out(payload)
        });

        if ok {
            pool.evictor.record_hit(coord);
            self.stats.read_hits.fetch_add(1, Ordering::Relaxed);
            self.stats
                .bytes_read
                .fetch_add(pool.page_bytes as u64, Ordering::Relaxed);
        } else {
            self.stats.read_misses.fetch_add(1, Ordering::Relaxed);
        }
        ok
    }

    fn write_from_fn<F>(&self, pool: &Arc<PoolState>, key: &str, fill_in: F) -> Result<bool, String>
    where
        F: FnOnce(&mut [u8]) -> bool,
    {
        let _io_guard = self.io_gate.read();
        self.stats.writes.fetch_add(1, Ordering::Relaxed);
        let k128 = self.key_for(pool.pool_id, key);
        if let Some(existing) = self.index.get(&k128) {
            if existing.pool_id == pool.pool_id && existing.payload_len as usize == pool.page_bytes {
                pool.evictor.record_hit(SlotCoord {
                    seg_id: existing.seg_id,
                    slot_idx: existing.slot_idx,
                });
                self.stats.write_dedupes.fetch_add(1, Ordering::Relaxed);
                return Ok(true);
            }
        }

        // Prefer free slots and grow lazily up to `max_bytes` before evicting in place.
        let claimed = match pool.evictor.claim_slot_for_write(k128, false) {
            Some(c) => c,
            None => {
                if self.allocated_bytes() < self.max_bytes && self.try_grow_pool(pool)? {
                    match pool.evictor.claim_slot_for_write(k128, false) {
                        Some(c) => c,
                        None => match pool.evictor.claim_slot_for_write(k128, true) {
                            Some(c) => c,
                            None => return Ok(false),
                        },
                    }
                } else {
                    match pool.evictor.claim_slot_for_write(k128, true) {
                        Some(c) => c,
                        None => return Ok(false),
                    }
                }
            }
        };

        if let Some((old_key, old_gen)) = claimed.old_entry {
            self.index.remove_if_gen(&old_key, old_gen);
            self.stats.evictions.fetch_add(1, Ordering::Relaxed);
        }

        let seg = match pool.segments.read().get(claimed.coord.seg_id as usize).cloned() {
            Some(s) => s,
            None => {
                pool.evictor.abort_claim(claimed);
                return Err("missing segment for claimed slot".to_string());
            }
        };
        let io_len = pool.slot_stride as usize;
        let offset = (claimed.coord.slot_idx as u64) * pool.slot_stride;
        let ns_id = *self.namespace_id.read();

        let write_res: Result<bool, String> = IO_BOUNCE_BUF.with(|cell| {
            let mut bounce = cell.borrow_mut();
            bounce.ensure_len(io_len)?;
            let buf = bounce.as_mut_slice(io_len);
            let payload_slice = &mut buf[SLOT_HEADER_LEN..SLOT_HEADER_LEN + pool.page_bytes];
            if !fill_in(payload_slice) {
                return Ok(false);
            }
            let mac = compute_payload_mac(&ns_id, payload_slice);
            if io_len > SLOT_HEADER_LEN + pool.page_bytes {
                buf[SLOT_HEADER_LEN + pool.page_bytes..].fill(0);
            }
            let hdr = SlotHeader {
                version: FORMAT_VERSION,
                pool_id: pool.pool_id,
                payload_len: pool.page_bytes as u64,
                generation: claimed.new_gen,
                key_hash: k128,
                payload_mac: mac,
            };
            buf[..SLOT_HEADER_LEN].copy_from_slice(&hdr.encode());
            seg.pwrite_all(offset, buf)?;
            Ok(true)
        });

        match write_res {
            Ok(true) => {
                let slot_ref = SlotRef {
                    pool_id: pool.pool_id,
                    seg_id: claimed.coord.seg_id,
                    slot_idx: claimed.coord.slot_idx,
                    payload_len: pool.page_bytes as u64,
                    generation: claimed.new_gen,
                };
                // Publish slot metadata before inserting into the index so concurrent
                // readers never observe a transient false miss on `try_pin_slot`.
                pool.evictor
                    .mark_slot_ready(&claimed, k128, pool.page_bytes as u64);
                match self.index.insert_if_absent(k128, slot_ref) {
                    Ok(()) => {
                        pool.evictor.enqueue_slot(claimed);
                        self.stats
                            .bytes_written
                            .fetch_add(pool.page_bytes as u64, Ordering::Relaxed);
                        let interval = self.cfg.snapshot_interval_writes;
                        if interval > 0 {
                            let n = self
                                .stats
                                .writes_since_snapshot
                                .fetch_add(1, Ordering::AcqRel)
                                + 1;
                            if n >= interval
                                && self.stats.writes_since_snapshot.swap(0, Ordering::AcqRel)
                                    >= interval
                            {
                                let _ = self.flush_snapshot();
                            }
                        }
                        Ok(true)
                    }
                    Err(_existing) => {
                        pool.evictor.abort_claim(claimed);
                        self.stats.write_dedupes.fetch_add(1, Ordering::Relaxed);
                        Ok(true)
                    }
                }
            }
            Ok(false) => {
                pool.evictor.abort_claim(claimed);
                Ok(false)
            }
            Err(err) => {
                pool.evictor.abort_claim(claimed);
                Err(err)
            }
        }
    }

    pub fn read_bytes(&self, pool_name: &str, key: &str, dst: &mut [u8]) -> Result<bool, String> {
        let pool = self.pool_by_name(pool_name)?;
        if dst.len() != pool.page_bytes {
            return Err(format!(
                "pool '{pool_name}' read buffer size mismatch: expected {}, got {}",
                pool.page_bytes,
                dst.len()
            ));
        }
        Ok(self.read_into_fn(&pool, key, |payload| {
            dst.copy_from_slice(payload);
            true
        }))
    }

    pub fn write_bytes(&self, pool_name: &str, key: &str, src: &[u8]) -> Result<bool, String> {
        let pool = self.pool_by_name(pool_name)?;
        if src.len() != pool.page_bytes {
            return Err(format!(
                "pool '{pool_name}' write buffer size mismatch: expected {}, got {}",
                pool.page_bytes,
                src.len()
            ));
        }
        self.write_from_fn(&pool, key, |payload| {
            payload.copy_from_slice(src);
            true
        })
    }

    /// Read a batch of pages straight into caller-owned host buffer spans using rayon.
    ///
    /// # Safety
    /// Every `(addr, len)` span must point to valid writable host memory alive for
    /// the duration of this call, with non-overlapping destinations across pages.
    pub unsafe fn batch_read_ptrs(
        &self,
        pool_name: &str,
        keys: &[String],
        page_spans: &[Vec<RawSpan>],
    ) -> Result<Vec<bool>, String> {
        if keys.len() != page_spans.len() {
            return Err(format!(
                "batch_read_ptrs length mismatch: {} keys vs {} span lists",
                keys.len(),
                page_spans.len()
            ));
        }
        let pool = self.pool_by_name(pool_name)?;
        for spans in page_spans {
            let total: usize = spans.iter().try_fold(0usize, |acc, s| acc.checked_add(s.len))
                .ok_or_else(|| "span length overflow".to_string())?;
            if total != pool.page_bytes {
                return Err(format!(
                    "pool '{pool_name}' span bytes mismatch: expected {}, got {total}",
                    pool.page_bytes
                ));
            }
            if spans.iter().any(|s| s.len > 0 && s.addr == 0) {
                return Err("null raw span pointer in batch_read_ptrs".to_string());
            }
        }
        let run = || {
            keys.par_iter()
                .zip(page_spans.par_iter())
                .map(|(k, spans)| {
                    self.read_into_fn(&pool, k, |payload| {
                        let mut off = 0usize;
                        for span in spans {
                            if span.len == 0 {
                                continue;
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    payload.as_ptr().add(off),
                                    span.addr as *mut u8,
                                    span.len,
                                );
                            }
                            off += span.len;
                        }
                        true
                    })
                })
                .collect::<Vec<bool>>()
        };
        if let Some(tp) = self.io_pool.read().as_ref() {
            Ok(tp.install(run))
        } else {
            Ok(run())
        }
    }

    /// Write a batch of pages straight from caller-owned host buffer spans using rayon.
    ///
    /// # Safety
    /// Every `(addr, len)` span must point to valid readable host memory alive for
    /// the duration of this call.
    pub unsafe fn batch_write_ptrs(
        &self,
        pool_name: &str,
        keys: &[String],
        page_spans: &[Vec<RawSpan>],
    ) -> Result<Vec<bool>, String> {
        if keys.len() != page_spans.len() {
            return Err(format!(
                "batch_write_ptrs length mismatch: {} keys vs {} span lists",
                keys.len(),
                page_spans.len()
            ));
        }
        let pool = self.pool_by_name(pool_name)?;
        for spans in page_spans {
            let total: usize = spans.iter().try_fold(0usize, |acc, s| acc.checked_add(s.len))
                .ok_or_else(|| "span length overflow".to_string())?;
            if total != pool.page_bytes {
                return Err(format!(
                    "pool '{pool_name}' span bytes mismatch: expected {}, got {total}",
                    pool.page_bytes
                ));
            }
            if spans.iter().any(|s| s.len > 0 && s.addr == 0) {
                return Err("null raw span pointer in batch_write_ptrs".to_string());
            }
        }
        let run = || {
            keys.par_iter()
                .zip(page_spans.par_iter())
                .map(|(k, spans)| {
                    self.write_from_fn(&pool, k, |payload| {
                        let mut off = 0usize;
                        for span in spans {
                            if span.len == 0 {
                                continue;
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    span.addr as *const u8,
                                    payload.as_mut_ptr().add(off),
                                    span.len,
                                );
                            }
                            off += span.len;
                        }
                        true
                    })
                    .unwrap_or(false)
                })
                .collect::<Vec<bool>>()
        };
        if let Some(tp) = self.io_pool.read().as_ref() {
            Ok(tp.install(run))
        } else {
            Ok(run())
        }
    }

    pub fn flush_snapshot(&self) -> Result<(), String> {
        if !self.finalized.load(Ordering::Acquire) {
            return Ok(());
        }
        let _snap_guard = self.snapshot_mu.lock();
        let ns_dir = self.ns_dir.read().clone();
        let ns_id = *self.namespace_id.read();
        let entries = self.index.snapshot_entries();
        write_snapshot_atomic(&ns_dir, &ns_id, &entries)
    }

    pub fn clear(&self) -> Result<bool, String> {
        // Lock order: io_gate -> alloc_mu -> snapshot_mu (try_write avoids
        // blocking rayon workers or racing an active writer past mark_slot_ready).
        let Some(_io_guard) = self.io_gate.try_write() else {
            return Ok(false);
        };
        let _guard = self.alloc_mu.lock();
        let _snap_guard = self.snapshot_mu.lock();
        let pools = self.pools.read().clone();
        if pools.iter().any(|p| p.evictor.has_pinned_slots()) {
            return Ok(false);
        }
        self.index.clear();
        let ns_dir = self.ns_dir.read().clone();
        for pool in &pools {
            let count = {
                let mut segs = pool.segments.write();
                let n = segs.len();
                segs.clear();
                n
            };
            pool.evictor.reset();
            for seg_id in 0..count {
                let path = ns_dir.join(segment_filename(pool.pool_id, seg_id as u16));
                remove_file_if_exists(&path)?;
            }
        }
        self.allocated_bytes.store(0, Ordering::Release);
        self.stats.writes_since_snapshot.store(0, Ordering::Release);
        remove_snapshot_if_exists(&ns_dir)?;
        Ok(true)
    }

    pub fn stats(&self) -> TsukiL3Stats {
        TsukiL3Stats {
            index_entries: self.index.len() as u64,
            allocated_bytes: self.allocated_bytes.load(Ordering::Acquire),
            max_bytes: self.max_bytes,
            reads: self.stats.reads.load(Ordering::Relaxed),
            read_hits: self.stats.read_hits.load(Ordering::Relaxed),
            read_misses: self.stats.read_misses.load(Ordering::Relaxed),
            writes: self.stats.writes.load(Ordering::Relaxed),
            write_dedupes: self.stats.write_dedupes.load(Ordering::Relaxed),
            evictions: self.stats.evictions.load(Ordering::Relaxed),
            checksum_errors: self.stats.checksum_errors.load(Ordering::Relaxed),
            bytes_read: self.stats.bytes_read.load(Ordering::Relaxed),
            bytes_written: self.stats.bytes_written.load(Ordering::Relaxed),
            o_direct_segments: self.stats.o_direct_segments.load(Ordering::Relaxed),
        }
    }

    pub fn close(&self) -> Result<(), String> {
        if self.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let res = self.flush_snapshot();
        *self.io_pool.write() = None;
        res
    }
}

impl Drop for TsukiL3Engine {
    fn drop(&mut self) {
        if !self.closed.load(Ordering::Acquire) {
            let _ = self.flush_snapshot();
        }
    }
}

fn bytes_to_hex12(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(24);
    for b in &bytes[..12] {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AOrd};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, AOrd::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tsuki_l3_test_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_engine(dir: PathBuf, max_bytes: u64, policy: EvictionPolicy) -> TsukiL3Engine {
        let cfg = TsukiL3Config {
            root_dir: dir,
            namespace_key: "model-a|tp=1".to_string(),
            max_gb: max_bytes as f64 / GIB,
            segment_gb: max_bytes as f64 / GIB,
            io_threads: 4,
            o_direct: true,
            eviction: policy,
            verify_checksum: true,
            snapshot_interval_writes: 0,
        };
        TsukiL3Engine::new(cfg).unwrap()
    }

    #[test]
    fn header_encode_decode_and_mac_tamper() {
        let ns = namespace_id_from_str("ns-test");
        let k = derive_key128(&ns, 0, "page-1");
        let mac = compute_payload_mac(&ns, b"hello kv");
        let hdr = SlotHeader {
            version: FORMAT_VERSION,
            pool_id: 0,
            payload_len: 8,
            generation: 2,
            key_hash: k,
            payload_mac: mac,
        };
        let encoded = hdr.encode();
        let decoded = SlotHeader::decode(&encoded).unwrap();
        assert_eq!(hdr, decoded);
        assert_ne!(compute_payload_mac(&ns, b"hello kx"), mac);
        let mut bad = encoded;
        bad[0] = b'X';
        assert!(SlotHeader::decode(&bad).is_none());
    }

    #[test]
    fn hard_quota_s3fifo_eviction_and_snapshot_reload() {
        let dir = temp_dir("quota");
        let page_bytes = 2048usize;
        // slot_stride = align_up_4k(64 + 2048) = 4096; 4 slots = 16384 bytes hard cap.
        let max_bytes = 4 * 4096u64;
        let engine = make_engine(dir.clone(), max_bytes, EvictionPolicy::S3Fifo);
        engine.register_pool("kv", page_bytes).unwrap();
        engine.finalize_pools().unwrap();

        for i in 0..8 {
            let mut payload = vec![i as u8; page_bytes];
            payload[0] = 0xA0 | i as u8;
            assert!(engine.write_bytes("kv", &format!("k{i}"), &payload).unwrap());
            assert!(engine.allocated_bytes() <= max_bytes);
        }
        let st = engine.stats();
        assert!(st.allocated_bytes <= max_bytes);
        assert!(st.evictions >= 4);
        assert_eq!(st.index_entries, 4);

        engine.flush_snapshot().unwrap();
        drop(engine);

        let engine2 = make_engine(dir.clone(), max_bytes, EvictionPolicy::S3Fifo);
        engine2.register_pool("kv", page_bytes).unwrap();
        engine2.finalize_pools().unwrap();
        assert_eq!(engine2.stats().index_entries, 4);
        let mut buf = vec![0u8; page_bytes];
        assert!(engine2.read_bytes("kv", "k7", &mut buf).unwrap());
        assert_eq!(buf[0], 0xA7);
        drop(engine2);

        // Corrupt snapshot must recover cleanly as empty without panicking.
        let snap_dir = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .find(|e| e.file_name().to_string_lossy().starts_with("ns-"))
            .unwrap()
            .path();
        fs::write(snap_dir.join("index.snap"), b"corrupted").unwrap();
        let engine3 = make_engine(dir.clone(), max_bytes, EvictionPolicy::S3Fifo);
        engine3.register_pool("kv", page_bytes).unwrap();
        engine3.finalize_pools().unwrap();
        assert_eq!(engine3.stats().index_entries, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_exists_v2_policies() {
        let dir = temp_dir("exists_v2");
        let engine = make_engine(dir.clone(), 64 * 4096, EvictionPolicy::Lru);
        engine.register_pool("kv", 1024).unwrap();
        engine.register_pool("dsa", 512).unwrap();
        engine.register_pool("mamba", 512).unwrap();
        engine.register_pool("comp", 512).unwrap();
        engine.finalize_pools().unwrap();

        let kv = vec![1u8; 1024];
        let aux = vec![2u8; 512];
        for i in 0..4 {
            engine.write_bytes("kv", &format!("p{i}"), &kv).unwrap();
        }
        // dsa has p0, p1, p2 (all_pages caps at 3)
        for i in 0..3 {
            engine.write_bytes("dsa", &format!("p{i}"), &aux).unwrap();
        }
        // mamba has p1, p2 (trailing=2 -> restorable at prefix 3 only)
        engine.write_bytes("mamba", "p1", &aux).unwrap();
        engine.write_bytes("mamba", "p2", &aux).unwrap();
        // comp has first group [p0, p1] complete
        engine.write_bytes("comp", "p0", &aux).unwrap();
        engine.write_bytes("comp", "p1", &aux).unwrap();

        let kv_keys: Vec<String> = (0..5).map(|i| format!("p{i}")).collect();
        let outcome = engine.batch_exists_v2(
            &kv_keys,
            &[
                ExtraPoolExistsQuery {
                    pool_name: "dsa".to_string(),
                    keys: kv_keys.clone(),
                    hit_policy: HitPolicy::AllPages,
                    block_pages: 0,
                    group_pages: 0,
                },
                ExtraPoolExistsQuery {
                    pool_name: "mamba".to_string(),
                    keys: vec!["x".to_string(), "y".to_string()],
                    hit_policy: HitPolicy::TrailingPages,
                    block_pages: 0,
                    group_pages: 0,
                },
                ExtraPoolExistsQuery {
                    pool_name: "comp".to_string(),
                    keys: kv_keys.clone(),
                    hit_policy: HitPolicy::BlockGroups,
                    block_pages: 2,
                    group_pages: 2,
                },
            ],
        );
        assert_eq!(outcome.kv_hit_pages, 3);
        assert_eq!(outcome.restorable_prefix_pages, vec![3]);
        assert_eq!(outcome.extra_pool_hit_pages.get("kv"), Some(&4));
        assert_eq!(outcome.extra_pool_hit_pages.get("dsa"), Some(&3));
        assert_eq!(outcome.extra_pool_hit_pages.get("mamba"), Some(&3));
        assert_eq!(outcome.extra_pool_hit_pages.get("comp"), Some(&2));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_rw_evict_stress() {
        let dir = temp_dir("stress");
        let page_bytes = 4096usize;
        let engine = Arc::new(make_engine(dir.clone(), 16 * 8192, EvictionPolicy::S3Fifo));
        engine.register_pool("kv", page_bytes).unwrap();
        engine.finalize_pools().unwrap();

        std::thread::scope(|s| {
            for tid in 0..4usize {
                let eng = Arc::clone(&engine);
                s.spawn(move || {
                    let mut read_buf = vec![0u8; page_bytes];
                    for step in 0..32usize {
                        let k = format!("t{tid}_s{step}");
                        let val = vec![(tid * 31 + step) as u8; page_bytes];
                        assert!(eng.write_bytes("kv", &k, &val).unwrap());
                        let _ = eng.read_bytes("kv", &k, &mut read_buf).unwrap();
                    }
                });
            }
        });
        assert!(engine.allocated_bytes() <= 16 * 8192);
        assert_eq!(engine.stats().checksum_errors, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn grows_across_multiple_segments_before_evicting() {
        let dir = temp_dir("multigrow");
        let page_bytes = 2048usize; // slot_stride = 4096
        let max_bytes = 6 * 4096u64;
        let seg_bytes = 2 * 4096u64;
        let cfg = TsukiL3Config {
            root_dir: dir.clone(),
            namespace_key: "grow-test".to_string(),
            max_gb: max_bytes as f64 / GIB,
            segment_gb: seg_bytes as f64 / GIB,
            io_threads: 2,
            o_direct: false,
            eviction: EvictionPolicy::S3Fifo,
            verify_checksum: true,
            snapshot_interval_writes: 0,
        };
        let engine = TsukiL3Engine::new(cfg).unwrap();
        engine.register_pool("kv", page_bytes).unwrap();
        engine.finalize_pools().unwrap();

        for i in 0..6u8 {
            assert!(engine.write_bytes("kv", &format!("g{i}"), &vec![i; page_bytes]).unwrap());
        }
        let st = engine.stats();
        assert_eq!(st.allocated_bytes, max_bytes);
        assert_eq!(st.evictions, 0);
        assert_eq!(st.index_entries, 6);

        assert!(engine.write_bytes("kv", "g6", &vec![6u8; page_bytes]).unwrap());
        let st2 = engine.stats();
        assert_eq!(st2.allocated_bytes, max_bytes);
        assert_eq!(st2.evictions, 1);
        assert_eq!(st2.index_entries, 6);
        let _ = fs::remove_dir_all(&dir);
    }
}
