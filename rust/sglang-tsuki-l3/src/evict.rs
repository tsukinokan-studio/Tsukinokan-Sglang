// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

//! In-place slot eviction (S3-FIFO and LRU/Clock) with Dekker pin protection.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};

use crate::format::Key128;

const ZERO_KEY: Key128 = Key128([0u8; 16]);

/// Eviction algorithm for reclaiming slots in place once segment quota is full.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvictionPolicy {
    S3Fifo,
    Lru,
}

impl EvictionPolicy {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "s3fifo" | "s3_fifo" | "s3-fifo" => Ok(Self::S3Fifo),
            "lru" => Ok(Self::Lru),
            other => Err(format!(
                "Unsupported tsuki_l3 eviction policy '{other}'; expected 's3fifo' or 'lru'."
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SlotCoord {
    pub seg_id: u16,
    pub slot_idx: u32,
}

/// Lock-free per-slot metadata owned inside an `Arc<[SlotMeta]>` segment slice.
///
/// Generation parity implements a Dekker-style reader/evictor handshake:
/// - even `generation`: stable committed slot (readable)
/// - odd  `generation`: exclusive write or eviction in progress (unreadable)
pub struct SlotMeta {
    pub generation: AtomicU64,
    pub pin_count: AtomicU32,
    pub freq: AtomicU8,
    pub occupied: AtomicBool,
    pub payload_len: AtomicU64,
    key: Mutex<Key128>,
}

impl SlotMeta {
    pub fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            pin_count: AtomicU32::new(0),
            freq: AtomicU8::new(0),
            occupied: AtomicBool::new(false),
            payload_len: AtomicU64::new(0),
            key: Mutex::new(ZERO_KEY),
        }
    }

    #[inline]
    pub fn set_key(&self, key: Key128) {
        *self.key.lock() = key;
    }

    #[inline]
    pub fn get_key(&self) -> Key128 {
        *self.key.lock()
    }
}

impl Default for SlotMeta {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII pin holding a slot safe from eviction during disk I/O.
pub struct PinGuard {
    seg: Arc<[SlotMeta]>,
    idx: usize,
}

impl Drop for PinGuard {
    fn drop(&mut self) {
        self.seg[self.idx].pin_count.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Outcome returned when a writer claims a free or evicted slot for writing.
pub struct ClaimedSlot {
    pub coord: SlotCoord,
    pub old_entry: Option<(Key128, u64)>,
    pub new_gen: u64,
    pub promote_main: bool,
    pub _seg: Arc<[SlotMeta]>,
}

struct QueueState {
    free_list: Vec<SlotCoord>,
    small: VecDeque<SlotCoord>,
    main: VecDeque<SlotCoord>,
    ghost: VecDeque<Key128>,
    ghost_set: HashSet<Key128>,
    lru_queue: VecDeque<SlotCoord>,
    total_slots: usize,
}

impl QueueState {
    fn new() -> Self {
        Self {
            free_list: Vec::new(),
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost: VecDeque::new(),
            ghost_set: HashSet::new(),
            lru_queue: VecDeque::new(),
            total_slots: 0,
        }
    }

    fn small_cap(&self) -> usize {
        (self.total_slots / 10).max(1)
    }

    fn push_ghost(&mut self, key: Key128) {
        if self.total_slots == 0 || !self.ghost_set.insert(key) {
            return;
        }
        self.ghost.push_back(key);
        while self.ghost.len() > self.total_slots {
            if let Some(evicted) = self.ghost.pop_front() {
                self.ghost_set.remove(&evicted);
            }
        }
    }
}

/// Per-pool eviction manager coordinating segment slot reuse without `unlink`.
pub struct PoolEvictor {
    policy: EvictionPolicy,
    segments: RwLock<Vec<Arc<[SlotMeta]>>>,
    queues: Mutex<QueueState>,
}

impl PoolEvictor {
    pub fn new(policy: EvictionPolicy) -> Self {
        Self {
            policy,
            segments: RwLock::new(Vec::new()),
            queues: Mutex::new(QueueState::new()),
        }
    }

    /// Register a newly allocated segment and push all its slots onto the free list.
    pub fn add_segment(&self, seg_id: u16, num_slots: u32) {
        let mut metas = Vec::with_capacity(num_slots as usize);
        for _ in 0..num_slots {
            metas.push(SlotMeta::new());
        }
        let arc: Arc<[SlotMeta]> = metas.into();
        {
            let mut segs = self.segments.write();
            let expected = seg_id as usize;
            if segs.len() == expected {
                segs.push(arc);
            } else if expected < segs.len() {
                segs[expected] = arc;
            } else {
                while segs.len() < expected {
                    segs.push(Vec::new().into());
                }
                segs.push(arc);
            }
        }
        let mut q = self.queues.lock();
        q.total_slots += num_slots as usize;
        for slot_idx in (0..num_slots).rev() {
            q.free_list.push(SlotCoord { seg_id, slot_idx });
        }
    }

    /// Mark slots recovered from a validated `index.snap` as occupied in place.
    pub fn restore_occupied(&self, restored: &[(Key128, SlotCoord, u64, u64)]) {
        let segs = self.segments.read();
        let mut occupied_coords = HashSet::with_capacity(restored.len());
        let mut enqueued = Vec::with_capacity(restored.len());
        for (key, coord, payload_len, generation) in restored {
            if let Some(seg) = segs.get(coord.seg_id as usize) {
                if let Some(meta) = seg.get(coord.slot_idx as usize) {
                    if !occupied_coords.insert(*coord) {
                        continue;
                    }
                    meta.set_key(*key);
                    meta.payload_len.store(*payload_len, Ordering::Relaxed);
                    meta.freq.store(0, Ordering::Relaxed);
                    meta.occupied.store(true, Ordering::Relaxed);
                    meta.generation.store(*generation & !1u64, Ordering::Release);
                    enqueued.push(*coord);
                }
            }
        }
        drop(segs);
        let mut q = self.queues.lock();
        q.free_list.retain(|c| !occupied_coords.contains(c));
        for coord in enqueued {
            match self.policy {
                EvictionPolicy::S3Fifo => q.main.push_back(coord),
                EvictionPolicy::Lru => q.lru_queue.push_back(coord),
            }
        }
    }

    /// Acquire a pin guard if `coord` is still committed at `expected_gen`.
    pub fn try_pin_slot(&self, coord: SlotCoord, expected_gen: u64) -> Option<PinGuard> {
        if expected_gen & 1 != 0 {
            return None;
        }
        let seg = self.segments.read().get(coord.seg_id as usize)?.clone();
        let idx = coord.slot_idx as usize;
        if idx >= seg.len() {
            return None;
        }
        let meta = &seg[idx];
        if meta.generation.load(Ordering::SeqCst) != expected_gen || !meta.occupied.load(Ordering::Acquire)
        {
            return None;
        }
        meta.pin_count.fetch_add(1, Ordering::SeqCst);
        if meta.generation.load(Ordering::SeqCst) != expected_gen || !meta.occupied.load(Ordering::Acquire)
        {
            meta.pin_count.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        Some(PinGuard { seg, idx })
    }

    /// Increment saturated hit counter (`0..=3`) for S3-FIFO / Clock-LRU.
    pub fn record_hit(&self, coord: SlotCoord) {
        let segs = self.segments.read();
        if let Some(seg) = segs.get(coord.seg_id as usize) {
            if let Some(meta) = seg.get(coord.slot_idx as usize) {
                let _ = meta
                    .freq
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |f: u8| Some(f.saturating_add(1).min(3)));
            }
        }
    }

    /// Attempt to transition an unpinned slot into odd/claiming generation parity.
    fn try_claim_meta(seg: &Arc<[SlotMeta]>, idx: usize) -> Option<(Option<(Key128, u64)>, u64)> {
        let meta = &seg[idx];
        if meta.pin_count.load(Ordering::SeqCst) != 0 {
            return None;
        }
        let cur = meta.generation.load(Ordering::SeqCst);
        if cur & 1 != 0 {
            return None;
        }
        let claiming = cur.wrapping_add(1);
        if meta
            .generation
            .compare_exchange(cur, claiming, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return None;
        }
        // Re-check pin_count after setting odd generation (Dekker handshake).
        if meta.pin_count.load(Ordering::SeqCst) != 0 {
            meta.generation.store(cur, Ordering::SeqCst);
            return None;
        }
        let old = if meta.occupied.swap(false, Ordering::AcqRel) {
            Some((meta.get_key(), cur))
        } else {
            None
        };
        let new_gen = cur.wrapping_add(2);
        Some((old, new_gen))
    }

    /// True if at least one pre-allocated slot is currently on the free list.
    pub fn has_free_slots(&self) -> bool {
        !self.queues.lock().free_list.is_empty()
    }

    /// Claim either a free slot or (when `allow_evict` is true) an evicted unpinned
    /// slot for writing `new_key`. Returns `None` if no eligible slot is available.
    pub fn claim_slot_for_write(&self, new_key: Key128, allow_evict: bool) -> Option<ClaimedSlot> {
        let segs = self.segments.read().clone();
        let mut q = self.queues.lock();

        if let Some(coord) = q.free_list.pop() {
            let Some(seg) = segs.get(coord.seg_id as usize).cloned() else {
                return None;
            };
            let Some((old_entry, new_gen)) = Self::try_claim_meta(&seg, coord.slot_idx as usize)
            else {
                q.free_list.push(coord);
                return None;
            };
            let promote_main =
                self.policy == EvictionPolicy::S3Fifo && q.ghost_set.remove(&new_key);
            return Some(ClaimedSlot {
                coord,
                old_entry,
                new_gen,
                promote_main,
                _seg: seg,
            });
        }

        if !allow_evict {
            return None;
        }

        let max_iters = (q.total_slots.saturating_mul(4)).saturating_add(16);
        match self.policy {
            EvictionPolicy::S3Fifo => {
                let small_cap = q.small_cap();
                for _ in 0..max_iters {
                    let from_small =
                        !q.small.is_empty() && (q.small.len() > small_cap || q.main.is_empty());
                    let coord = if from_small {
                        q.small.pop_front()?
                    } else {
                        q.main.pop_front()?
                    };
                    let seg = match segs.get(coord.seg_id as usize) {
                        Some(s) => s.clone(),
                        None => continue,
                    };
                    let idx = coord.slot_idx as usize;
                    let meta = match seg.get(idx) {
                        Some(m) => m,
                        None => continue,
                    };
                    if meta.pin_count.load(Ordering::SeqCst) != 0 {
                        if from_small {
                            q.small.push_back(coord);
                        } else {
                            q.main.push_back(coord);
                        }
                        continue;
                    }
                    let freq = meta.freq.load(Ordering::Acquire);
                    if freq > 0 {
                        if from_small {
                            meta.freq.store(0, Ordering::Release);
                            q.main.push_back(coord);
                        } else {
                            let _ = meta.freq.fetch_update(
                                Ordering::AcqRel,
                                Ordering::Acquire,
                                |f: u8| Some(f.saturating_sub(1)),
                            );
                            q.main.push_back(coord);
                        }
                        continue;
                    }
                    if let Some((old_entry, new_gen)) = Self::try_claim_meta(&seg, idx) {
                        if from_small {
                            if let Some((old_key, _)) = old_entry {
                                q.push_ghost(old_key);
                            }
                        }
                        let promote_main = q.ghost_set.remove(&new_key);
                        return Some(ClaimedSlot {
                            coord,
                            old_entry,
                            new_gen,
                            promote_main,
                            _seg: seg,
                        });
                    }
                    if from_small {
                        q.small.push_back(coord);
                    } else {
                        q.main.push_back(coord);
                    }
                }
                None
            }
            EvictionPolicy::Lru => {
                for _ in 0..max_iters {
                    let coord = q.lru_queue.pop_front()?;
                    let seg = match segs.get(coord.seg_id as usize) {
                        Some(s) => s.clone(),
                        None => continue,
                    };
                    let idx = coord.slot_idx as usize;
                    let meta = match seg.get(idx) {
                        Some(m) => m,
                        None => continue,
                    };
                    if meta.pin_count.load(Ordering::SeqCst) != 0 {
                        q.lru_queue.push_back(coord);
                        continue;
                    }
                    let freq = meta.freq.load(Ordering::Acquire);
                    if freq > 0 {
                        meta.freq.store(freq.saturating_sub(1), Ordering::Release);
                        q.lru_queue.push_back(coord);
                        continue;
                    }
                    if let Some((old_entry, new_gen)) = Self::try_claim_meta(&seg, idx) {
                        return Some(ClaimedSlot {
                            coord,
                            old_entry,
                            new_gen,
                            promote_main: false,
                            _seg: seg,
                        });
                    }
                    q.lru_queue.push_back(coord);
                }
                None
            }
        }
    }

    /// Publish slot metadata (even generation parity) so readers may pin it
    /// as soon as the index entry becomes visible.
    pub fn mark_slot_ready(&self, claimed: &ClaimedSlot, key: Key128, payload_len: u64) {
        let meta = &claimed._seg[claimed.coord.slot_idx as usize];
        meta.set_key(key);
        meta.payload_len.store(payload_len, Ordering::Relaxed);
        meta.freq.store(0, Ordering::Release);
        meta.occupied.store(true, Ordering::Release);
        meta.generation.store(claimed.new_gen & !1u64, Ordering::SeqCst);
    }

    /// Insert a ready slot into the eviction queues.
    pub fn enqueue_slot(&self, claimed: ClaimedSlot) {
        let mut q = self.queues.lock();
        match self.policy {
            EvictionPolicy::S3Fifo => {
                if claimed.promote_main {
                    q.main.push_back(claimed.coord);
                } else {
                    q.small.push_back(claimed.coord);
                }
            }
            EvictionPolicy::Lru => {
                q.lru_queue.push_back(claimed.coord);
            }
        }
    }

    /// Publish a freshly written slot (even generation parity) into the eviction queues.
    pub fn commit_slot(&self, claimed: ClaimedSlot, key: Key128, payload_len: u64) {
        self.mark_slot_ready(&claimed, key, payload_len);
        self.enqueue_slot(claimed);
    }

    /// Return an aborted write slot back to the free list without occupying it.
    pub fn abort_claim(&self, claimed: ClaimedSlot) {
        let meta = &claimed._seg[claimed.coord.slot_idx as usize];
        meta.set_key(ZERO_KEY);
        meta.payload_len.store(0, Ordering::Relaxed);
        meta.freq.store(0, Ordering::Release);
        meta.occupied.store(false, Ordering::Release);
        meta.generation.store(claimed.new_gen & !1u64, Ordering::SeqCst);
        self.queues.lock().free_list.push(claimed.coord);
    }

    /// Returns true if any slot across all segments currently has an active pin.
    pub fn has_pinned_slots(&self) -> bool {
        let segs = self.segments.read();
        for seg in segs.iter() {
            for meta in seg.iter() {
                if meta.pin_count.load(Ordering::SeqCst) != 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Clear all queue and segment metadata (caller ensures no active pins).
    pub fn reset(&self) {
        self.segments.write().clear();
        *self.queues.lock() = QueueState::new();
    }

    pub fn total_slots(&self) -> usize {
        self.queues.lock().total_slots
    }
}
