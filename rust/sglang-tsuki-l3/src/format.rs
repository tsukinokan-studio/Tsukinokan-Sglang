// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

//! On-disk binary format and BLAKE3 namespace/integrity primitives for `tsuki_l3`.

use blake3::Hasher;

pub const MAGIC_SLOT: [u8; 4] = *b"TSK3";
pub const MAGIC_SNAP: [u8; 4] = *b"TSKS";
pub const FORMAT_VERSION: u16 = 1;
pub const ALIGN_4K: u64 = 4096;
pub const SLOT_HEADER_LEN: usize = 64;

/// Truncated 128-bit BLAKE3 key scoped by namespace and pool ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Key128(pub [u8; 16]);

/// Compute a 32-byte namespace identifier isolating models, layouts, and ranks.
pub fn namespace_id_from_str(ns: &str) -> [u8; 32] {
    *blake3::hash(ns.as_bytes()).as_bytes()
}

/// Derive a collision-resistant 128-bit key inside a specific `(namespace_id, pool_id)`.
pub fn derive_key128(namespace_id: &[u8; 32], pool_id: u16, key: &str) -> Key128 {
    let mut hasher = Hasher::new();
    hasher.update(namespace_id);
    hasher.update(&pool_id.to_le_bytes());
    hasher.update(key.as_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest.as_bytes()[..16]);
    Key128(out)
}

/// Compute a 128-bit keyed BLAKE3 MAC over a slot payload bound to `namespace_id`.
pub fn compute_payload_mac(namespace_id: &[u8; 32], payload: &[u8]) -> [u8; 16] {
    let digest = blake3::keyed_hash(namespace_id, payload);
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest.as_bytes()[..16]);
    out
}

/// Round `n` up to a 4 KiB boundary, returning `None` on overflow.
pub fn align_up_4k(n: u64) -> Option<u64> {
    let mask = ALIGN_4K - 1;
    n.checked_add(mask).map(|v| v & !mask)
}

/// Fixed 64-byte little-endian header written before each page payload in a segment file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotHeader {
    pub version: u16,
    pub pool_id: u16,
    pub payload_len: u64,
    pub generation: u64,
    pub key_hash: Key128,
    pub payload_mac: [u8; 16],
}

impl SlotHeader {
    pub fn encode(&self) -> [u8; SLOT_HEADER_LEN] {
        let mut buf = [0u8; SLOT_HEADER_LEN];
        buf[0..4].copy_from_slice(&MAGIC_SLOT);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.pool_id.to_le_bytes());
        buf[8..16].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[16..24].copy_from_slice(&self.generation.to_le_bytes());
        buf[24..40].copy_from_slice(&self.key_hash.0);
        buf[40..56].copy_from_slice(&self.payload_mac);
        buf
    }

    pub fn decode(buf: &[u8; SLOT_HEADER_LEN]) -> Option<Self> {
        if buf[0..4] != MAGIC_SLOT {
            return None;
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != FORMAT_VERSION {
            return None;
        }
        let pool_id = u16::from_le_bytes([buf[6], buf[7]]);
        let payload_len = u64::from_le_bytes(buf[8..16].try_into().ok()?);
        let generation = u64::from_le_bytes(buf[16..24].try_into().ok()?);
        let mut key_bytes = [0u8; 16];
        key_bytes.copy_from_slice(&buf[24..40]);
        let mut payload_mac = [0u8; 16];
        payload_mac.copy_from_slice(&buf[40..56]);
        Some(Self {
            version,
            pool_id,
            payload_len,
            generation,
            key_hash: Key128(key_bytes),
            payload_mac,
        })
    }
}
