// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

//! Atomic BLAKE3-verified `index.snap` persistence for fast restarts.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::format::{Key128, FORMAT_VERSION, MAGIC_SNAP};
use crate::index::SlotRef;

const SNAP_FILENAME: &str = "index.snap";
const SNAP_HEADER_LEN: usize = 4 + 2 + 32 + 8;
const SNAP_ENTRY_LEN: usize = 2 + 2 + 4 + 8 + 8 + 16;
const SNAP_HASH_LEN: usize = 32;
static SNAP_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Persist index entries atomically via temp file + `sync_all()` + `rename()`.
pub fn write_snapshot_atomic(
    dir: &Path,
    namespace_id: &[u8; 32],
    entries: &[(Key128, SlotRef)],
) -> Result<(), String> {
    let mut payload = Vec::with_capacity(
        SNAP_HEADER_LEN + entries.len() * SNAP_ENTRY_LEN + SNAP_HASH_LEN,
    );
    payload.extend_from_slice(&MAGIC_SNAP);
    payload.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    payload.extend_from_slice(namespace_id);
    payload.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (key, slot) in entries {
        payload.extend_from_slice(&slot.pool_id.to_le_bytes());
        payload.extend_from_slice(&slot.seg_id.to_le_bytes());
        payload.extend_from_slice(&slot.slot_idx.to_le_bytes());
        payload.extend_from_slice(&slot.payload_len.to_le_bytes());
        payload.extend_from_slice(&slot.generation.to_le_bytes());
        payload.extend_from_slice(&key.0);
    }
    let digest = blake3::hash(&payload);
    payload.extend_from_slice(digest.as_bytes());

    let seq = SNAP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!("{SNAP_FILENAME}.tmp.{}.{seq}", std::process::id());
    let tmp_path = dir.join(tmp_name);
    let final_path = dir.join(SNAP_FILENAME);
    let mut file = File::create(&tmp_path)
        .map_err(|e| format!("create snapshot tmp {} failed: {e}", tmp_path.display()))?;
    file.write_all(&payload)
        .map_err(|e| format!("write snapshot tmp {} failed: {e}", tmp_path.display()))?;
    file.sync_all()
        .map_err(|e| format!("sync snapshot tmp {} failed: {e}", tmp_path.display()))?;
    drop(file);
    fs::rename(&tmp_path, &final_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "rename snapshot {} -> {} failed: {e}",
            tmp_path.display(),
            final_path.display()
        )
    })?;
    Ok(())
}

/// Load and verify `index.snap`. Returns `None` on missing, corrupt, or mismatched snapshot.
pub fn load_snapshot(dir: &Path, expected_ns_id: &[u8; 32]) -> Option<Vec<(Key128, SlotRef)>> {
    let path = dir.join(SNAP_FILENAME);
    let bytes = fs::read(path).ok()?;
    if bytes.len() < SNAP_HEADER_LEN + SNAP_HASH_LEN {
        return None;
    }
    let body_len = bytes.len() - SNAP_HASH_LEN;
    let body = &bytes[..body_len];
    let expected_hash = &bytes[body_len..];
    if blake3::hash(body).as_bytes() != expected_hash {
        return None;
    }
    if body[0..4] != MAGIC_SNAP {
        return None;
    }
    let version = u16::from_le_bytes([body[4], body[5]]);
    if version != FORMAT_VERSION {
        return None;
    }
    if &body[6..38] != expected_ns_id {
        return None;
    }
    let count = u64::from_le_bytes(body[38..46].try_into().ok()?) as usize;
    let expected_body_len = SNAP_HEADER_LEN.checked_add(count.checked_mul(SNAP_ENTRY_LEN)?)?;
    if body.len() != expected_body_len {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    let mut off = SNAP_HEADER_LEN;
    for _ in 0..count {
        let pool_id = u16::from_le_bytes([body[off], body[off + 1]]);
        let seg_id = u16::from_le_bytes([body[off + 2], body[off + 3]]);
        let slot_idx = u32::from_le_bytes(body[off + 4..off + 8].try_into().ok()?);
        let payload_len = u64::from_le_bytes(body[off + 8..off + 16].try_into().ok()?);
        let generation = u64::from_le_bytes(body[off + 16..off + 24].try_into().ok()?);
        let mut key_bytes = [0u8; 16];
        key_bytes.copy_from_slice(&body[off + 24..off + 40]);
        out.push((
            Key128(key_bytes),
            SlotRef {
                pool_id,
                seg_id,
                slot_idx,
                payload_len,
                generation,
            },
        ));
        off += SNAP_ENTRY_LEN;
    }
    Some(out)
}

/// Remove `index.snap` if present (used by `clear()`).
pub fn remove_snapshot_if_exists(dir: &Path) -> Result<(), String> {
    let path = dir.join(SNAP_FILENAME);
    match fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("remove snapshot {} failed: {e}", path.display())),
    }
}
