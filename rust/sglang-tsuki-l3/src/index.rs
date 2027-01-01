// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

//! 64-shard concurrent in-memory index mapping `Key128` -> `SlotRef`.

use std::collections::HashMap;

use parking_lot::RwLock;

use crate::format::Key128;

pub const NUM_SHARDS: usize = 64;

/// Location and generation metadata for a committed slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotRef {
    pub pool_id: u16,
    pub seg_id: u16,
    pub slot_idx: u32,
    pub payload_len: u64,
    pub generation: u64,
}

/// Sharded read-mostly hash index with zero cross-shard locking.
pub struct ShardedIndex {
    shards: Box<[RwLock<HashMap<Key128, SlotRef>>]>,
}

impl ShardedIndex {
    pub fn new() -> Self {
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(RwLock::new(HashMap::new()));
        }
        Self {
            shards: shards.into_boxed_slice(),
        }
    }

    #[inline]
    fn shard(&self, key: &Key128) -> &RwLock<HashMap<Key128, SlotRef>> {
        &self.shards[(key.0[0] as usize) & (NUM_SHARDS - 1)]
    }

    #[inline]
    pub fn contains(&self, key: &Key128) -> bool {
        self.shard(key).read().contains_key(key)
    }

    #[inline]
    pub fn get(&self, key: &Key128) -> Option<SlotRef> {
        self.shard(key).read().get(key).copied()
    }

    /// Insert `value` only if `key` is absent; returns `Err(existing)` otherwise.
    pub fn insert_if_absent(&self, key: Key128, value: SlotRef) -> Result<(), SlotRef> {
        let mut guard = self.shard(&key).write();
        if let Some(existing) = guard.get(&key) {
            return Err(*existing);
        }
        guard.insert(key, value);
        Ok(())
    }

    /// Insert unconditionally, used during snapshot recovery.
    pub fn insert(&self, key: Key128, value: SlotRef) -> Option<SlotRef> {
        self.shard(&key).write().insert(key, value)
    }

    /// Remove `key` only when its stored generation matches `expected_gen`.
    pub fn remove_if_gen(&self, key: &Key128, expected_gen: u64) -> bool {
        let mut guard = self.shard(key).write();
        if guard.get(key).map(|e| e.generation) == Some(expected_gen) {
            guard.remove(key);
            true
        } else {
            false
        }
    }

    pub fn clear(&self) {
        for shard in self.shards.iter() {
            shard.write().clear();
        }
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.read().len()).sum()
    }

    pub fn snapshot_entries(&self) -> Vec<(Key128, SlotRef)> {
        let mut out = Vec::new();
        for shard in self.shards.iter() {
            let guard = shard.read();
            out.reserve(guard.len());
            for (k, v) in guard.iter() {
                out.push((*k, *v));
            }
        }
        out
    }
}

impl Default for ShardedIndex {
    fn default() -> Self {
        Self::new()
    }
}
