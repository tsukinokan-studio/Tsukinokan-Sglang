// SPDX-License-Identifier: Apache-2.0
// Modified by Tsukinokan Studio (2026): pure Rust atomic double-buffered POSIX
// shared-memory tag exchange and payload channel with thin PyO3 bindings.

//! Atomic double-buffered shared-memory transport for single-node TP sync.

use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::time::{Duration, Instant};

pub const TAG_BITS: u32 = 23;
pub const VAL_BITS: u32 = 40;
pub const TAG_MASK: u64 = (1u64 << TAG_BITS) - 1;
pub const VAL_MASK: u64 = (1u64 << VAL_BITS) - 1;

const SPIN_ITERS: u32 = 64;

/// Copyable raw handle into a double-buffered `u64` tag table in shared memory.
#[derive(Copy, Clone)]
pub struct AtomicShmTagTable {
    ptr: *mut AtomicU64,
    rows: usize,
    width: usize,
    rank: usize,
    timeout: Duration,
}

// SAFETY: Every slot carries a sequence tag and is accessed exclusively with
// aligned single-copy Acquire/Release 64-bit atomics; double-buffering by
// sequence parity prevents slot reuse before all peers finish reading.
unsafe impl Send for AtomicShmTagTable {}
unsafe impl Sync for AtomicShmTagTable {}

impl AtomicShmTagTable {
    /// Wrap a caller-owned buffer covering at least `2 * rows * width` `u64` entries.
    pub unsafe fn from_raw_parts(
        ptr: *mut u64,
        byte_len: usize,
        rows: usize,
        width: usize,
        rank: usize,
        timeout: Duration,
    ) -> Result<Self, String> {
        if rows == 0 || width == 0 {
            return Err(format!("rows ({rows}) and width ({width}) must be positive"));
        }
        if rank >= rows {
            return Err(format!("rank ({rank}) out of range for rows ({rows})"));
        }
        let entries = 2usize
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| "shm tag table dimensions overflow".to_owned())?;
        let needed_bytes = entries
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| "shm tag table byte size overflow".to_owned())?;
        if ptr.is_null() || (ptr as usize) % std::mem::align_of::<AtomicU64>() != 0 {
            return Err("shm tag table buffer must be non-null and 8-byte aligned".to_owned());
        }
        if byte_len < needed_bytes {
            return Err(format!(
                "shm tag table buffer too small: got {byte_len} bytes, need {needed_bytes}"
            ));
        }
        Ok(Self {
            ptr: ptr as *mut AtomicU64,
            rows,
            width,
            rank,
            timeout,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn store_row(&self, start: usize, values: &[u64], tag: u64) -> Result<(), String> {
        let tagged = tag << VAL_BITS;
        for (i, &v) in values.iter().enumerate() {
            if v > VAL_MASK {
                return Err(format!("shm exchange value out of range: {v}"));
            }
            unsafe {
                (*self.ptr.add(start + i)).store(tagged | v, Ordering::Release);
            }
        }
        Ok(())
    }

    pub fn wait_rows(&self, base: usize, n: usize, tag: u64, seq: u64) -> Result<Vec<Vec<u64>>, String> {
        let mut out = Vec::with_capacity(self.rows);
        let mut deadline: Option<Instant> = None;
        for r in 0..self.rows {
            let row = base + r * self.width;
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                let slot = unsafe { &*self.ptr.add(row + i) };
                let mut x = slot.load(Ordering::Acquire);
                let mut spins = 0u32;
                while (x >> VAL_BITS) != tag {
                    if spins < SPIN_ITERS {
                        spins += 1;
                        std::hint::spin_loop();
                    } else {
                        let limit = *deadline.get_or_insert_with(|| Instant::now() + self.timeout);
                        if Instant::now() > limit {
                            return Err(format!(
                                "shm exchange timed out after {:.0}s waiting for rank {r} (seq {seq}); a peer scheduler is stuck or dead",
                                self.timeout.as_secs_f64()
                            ));
                        }
                        std::thread::yield_now();
                    }
                    x = slot.load(Ordering::Acquire);
                }
                vals.push(x & VAL_MASK);
            }
            out.push(vals);
        }
        Ok(out)
    }

    pub fn allgather_step(&self, seq: u64, values: &[u64]) -> Result<Vec<Vec<u64>>, String> {
        if values.len() > self.width {
            return Err(format!(
                "shm exchange row length {} exceeds width {}",
                values.len(),
                self.width
            ));
        }
        let tag = seq & TAG_MASK;
        let base = ((seq & 1) as usize) * self.rows * self.width;
        self.store_row(base + self.rank * self.width, values, tag)?;
        self.wait_rows(base, values.len(), tag, seq)
    }

    pub fn publish_rows_step(&self, seq: u64, table: &[Vec<u64>]) -> Result<(), String> {
        if table.len() > self.rows {
            return Err(format!(
                "shm publish row count {} exceeds rows {}",
                table.len(),
                self.rows
            ));
        }
        let tag = seq & TAG_MASK;
        let base = ((seq & 1) as usize) * self.rows * self.width;
        for (r, row) in table.iter().enumerate() {
            if row.len() > self.width {
                return Err(format!(
                    "shm publish row {r} length {} exceeds width {}",
                    row.len(),
                    self.width
                ));
            }
            self.store_row(base + r * self.width, row, tag)?;
        }
        Ok(())
    }

    pub fn read_rows_step(&self, seq: u64, n: usize) -> Result<Vec<Vec<u64>>, String> {
        if n > self.width {
            return Err(format!(
                "shm read length {n} exceeds width {}",
                self.width
            ));
        }
        let tag = seq & TAG_MASK;
        let base = ((seq & 1) as usize) * self.rows * self.width;
        self.wait_rows(base, n, tag, seq)
    }
}

/// Copyable raw handle into a double-buffered byte payload channel in shared memory.
#[derive(Copy, Clone)]
pub struct AtomicShmPayloadBuffer {
    ptr: *mut u8,
    slot_bytes: usize,
}

// SAFETY: Paired with `AtomicShmTagTable` parity handoff so writers and readers
// operate on disjoint slots (or after an Acquire/Release tag handshake).
unsafe impl Send for AtomicShmPayloadBuffer {}
unsafe impl Sync for AtomicShmPayloadBuffer {}

impl AtomicShmPayloadBuffer {
    pub unsafe fn from_raw_parts(
        ptr: *mut u8,
        byte_len: usize,
        slot_bytes: usize,
    ) -> Result<Self, String> {
        if slot_bytes == 0 {
            return Err("slot_bytes must be positive".to_owned());
        }
        let needed = 2usize
            .checked_mul(slot_bytes)
            .ok_or_else(|| "shm payload buffer size overflow".to_owned())?;
        if ptr.is_null() {
            return Err("shm payload buffer must be non-null".to_owned());
        }
        if byte_len < needed {
            return Err(format!(
                "shm payload buffer too small: got {byte_len} bytes, need {needed}"
            ));
        }
        Ok(Self { ptr, slot_bytes })
    }

    #[inline]
    pub fn can_fit(&self, size: usize) -> bool {
        size > 0 && size <= self.slot_bytes
    }

    pub fn write_slot(&self, seq: u64, data: &[u8]) -> Result<(), String> {
        if !self.can_fit(data.len()) {
            return Err(format!(
                "shm payload size {} exceeds slot capacity {}",
                data.len(),
                self.slot_bytes
            ));
        }
        let base = ((seq & 1) as usize) * self.slot_bytes;
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(base), data.len());
        }
        fence(Ordering::Release);
        Ok(())
    }

    pub fn read_slot_into(&self, seq: u64, dst: &mut [u8]) -> Result<(), String> {
        if !self.can_fit(dst.len()) {
            return Err(format!(
                "shm payload size {} exceeds slot capacity {}",
                dst.len(),
                self.slot_bytes
            ));
        }
        fence(Ordering::Acquire);
        let base = ((seq & 1) as usize) * self.slot_bytes;
        unsafe {
            ptr::copy_nonoverlapping(self.ptr.add(base), dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }
}

#[cfg(feature = "python-extension")]
mod py_bindings {
    use pyo3::buffer::PyBuffer;
    use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    use super::*;

    #[derive(Copy, Clone)]
    struct SendConstBytes {
        ptr: *const u8,
        len: usize,
    }

    unsafe impl Send for SendConstBytes {}
    unsafe impl Sync for SendConstBytes {}

    impl SendConstBytes {
        unsafe fn as_slice<'a>(self) -> &'a [u8] {
            if self.len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }
    }

    #[pyclass(unsendable)]
    pub struct RustShmTagExchange {
        buffer: Option<PyBuffer<u8>>,
        table: Option<AtomicShmTagTable>,
        seq: u64,
    }

    impl RustShmTagExchange {
        fn active_table(&self) -> PyResult<AtomicShmTagTable> {
            self.table
                .ok_or_else(|| PyRuntimeError::new_err("RustShmTagExchange is closed"))
        }
    }

    #[pymethods]
    impl RustShmTagExchange {
        #[new]
        fn new(
            _py: Python<'_>,
            buf_obj: &Bound<'_, PyAny>,
            rows: usize,
            width: usize,
            rank: usize,
            timeout_s: f64,
        ) -> PyResult<Self> {
            let buffer = buf_obj.extract::<PyBuffer<u8>>()?;
            if buffer.readonly() {
                drop(buffer);
                return Err(PyValueError::new_err("shared memory buffer must be writable"));
            }
            if !buffer.is_c_contiguous() {
                drop(buffer);
                return Err(PyTypeError::new_err("shared memory buffer must be C-contiguous"));
            }
            let ptr = buffer.buf_ptr() as *mut u64;
            let byte_len = buffer.item_count();
            let timeout = Duration::from_secs_f64(timeout_s.max(0.0));
            let table = match unsafe {
                AtomicShmTagTable::from_raw_parts(ptr, byte_len, rows, width, rank, timeout)
            } {
                Ok(table) => table,
                Err(err) => {
                    drop(buffer);
                    return Err(PyValueError::new_err(err));
                }
            };
            Ok(Self {
                buffer: Some(buffer),
                table: Some(table),
                seq: 0,
            })
        }

        #[getter]
        fn seq(&self) -> u64 {
            self.seq
        }

        #[setter]
        fn set_seq(&mut self, value: u64) {
            self.seq = value;
        }

        fn allgather(&mut self, py: Python<'_>, values: Vec<u64>) -> PyResult<Vec<Vec<u64>>> {
            let table = self.active_table()?;
            let next_seq = self.seq + 1;
            let res = py.detach(|| table.allgather_step(next_seq, &values));
            if res.is_ok() {
                self.seq = next_seq;
            }
            res.map_err(PyRuntimeError::new_err)
        }

        fn publish_rows(&mut self, py: Python<'_>, rows: Vec<Vec<u64>>) -> PyResult<()> {
            let table = self.active_table()?;
            let next_seq = self.seq + 1;
            let res = py.detach(|| table.publish_rows_step(next_seq, &rows));
            if res.is_ok() {
                self.seq = next_seq;
            }
            res.map_err(PyValueError::new_err)
        }

        fn read_rows(&mut self, py: Python<'_>, n: usize) -> PyResult<Vec<Vec<u64>>> {
            let table = self.active_table()?;
            let next_seq = self.seq + 1;
            let res = py.detach(|| table.read_rows_step(next_seq, n));
            if res.is_ok() {
                self.seq = next_seq;
            }
            res.map_err(PyRuntimeError::new_err)
        }

        fn close(&mut self, _py: Python<'_>) {
            self.table = None;
            drop(self.buffer.take());
        }
    }

    #[pyclass(unsendable)]
    pub struct RustShmPayloadChannel {
        buffer: Option<PyBuffer<u8>>,
        channel: Option<AtomicShmPayloadBuffer>,
    }

    impl RustShmPayloadChannel {
        fn active_channel(&self) -> PyResult<AtomicShmPayloadBuffer> {
            self.channel
                .ok_or_else(|| PyRuntimeError::new_err("RustShmPayloadChannel is closed"))
        }
    }

    #[pymethods]
    impl RustShmPayloadChannel {
        #[new]
        fn new(_py: Python<'_>, buf_obj: &Bound<'_, PyAny>, slot_bytes: usize) -> PyResult<Self> {
            let buffer = buf_obj.extract::<PyBuffer<u8>>()?;
            if buffer.readonly() {
                drop(buffer);
                return Err(PyValueError::new_err("shared memory buffer must be writable"));
            }
            if !buffer.is_c_contiguous() {
                drop(buffer);
                return Err(PyTypeError::new_err("shared memory buffer must be C-contiguous"));
            }
            let ptr = buffer.buf_ptr() as *mut u8;
            let byte_len = buffer.item_count();
            let channel =
                match unsafe { AtomicShmPayloadBuffer::from_raw_parts(ptr, byte_len, slot_bytes) } {
                    Ok(channel) => channel,
                    Err(err) => {
                        drop(buffer);
                        return Err(PyValueError::new_err(err));
                    }
                };
            Ok(Self {
                buffer: Some(buffer),
                channel: Some(channel),
            })
        }

        fn write_slot(
            &self,
            py: Python<'_>,
            seq: u64,
            payload: &Bound<'_, PyAny>,
        ) -> PyResult<()> {
            let channel = self.active_channel()?;
            let src_buf = payload.extract::<PyBuffer<u8>>()?;
            if !src_buf.is_c_contiguous() {
                drop(src_buf);
                return Err(PyTypeError::new_err("payload buffer must be C-contiguous"));
            }
            let src = SendConstBytes {
                ptr: src_buf.buf_ptr() as *const u8,
                len: src_buf.item_count(),
            };
            let res = py.detach(|| channel.write_slot(seq, unsafe { src.as_slice() }));
            drop(src_buf);
            res.map_err(PyValueError::new_err)
        }

        fn read_slot(&self, py: Python<'_>, seq: u64, size: usize) -> PyResult<Py<PyBytes>> {
            let channel = self.active_channel()?;
            let bytes = PyBytes::new_with(py, size, |dst| {
                channel
                    .read_slot_into(seq, dst)
                    .map_err(PyValueError::new_err)
            })?;
            Ok(bytes.unbind())
        }

        fn close(&mut self, _py: Python<'_>) {
            self.channel = None;
            drop(self.buffer.take());
        }
    }
}

#[cfg(feature = "python-extension")]
pub use py_bindings::{RustShmPayloadChannel, RustShmTagExchange};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_tag_table_allgather_publish_and_errors() {
        let rows = 2usize;
        let width = 4usize;
        let mut backing = vec![0u64; 2 * rows * width];
        let base_ptr = backing.as_mut_ptr();
        let byte_len = backing.len() * std::mem::size_of::<u64>();

        let t0 = unsafe {
            AtomicShmTagTable::from_raw_parts(base_ptr, byte_len, rows, width, 0, Duration::from_secs(2))
        }
        .unwrap();
        let t1 = unsafe {
            AtomicShmTagTable::from_raw_parts(base_ptr, byte_len, rows, width, 1, Duration::from_secs(2))
        }
        .unwrap();

        let (r0, r1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| t0.allgather_step(1, &[11, 22, 33]).unwrap());
            let h1 = s.spawn(|| t1.allgather_step(1, &[44, 55, 66]).unwrap());
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert_eq!(r0, vec![vec![11, 22, 33], vec![44, 55, 66]]);
        assert_eq!(r1, r0);

        // Parity wrap (seq 2 reuses slot 0 after both ranks finished seq 1).
        t0.publish_rows_step(2, &[vec![7, 8], vec![9, 10]]).unwrap();
        assert_eq!(t1.read_rows_step(2, 2).unwrap(), vec![vec![7, 8], vec![9, 10]]);

        assert!(t0.allgather_step(3, &[VAL_MASK + 1]).is_err());

        let short_timeout = unsafe {
            AtomicShmTagTable::from_raw_parts(base_ptr, byte_len, rows, width, 0, Duration::from_millis(20))
        }
        .unwrap();
        assert!(short_timeout.read_rows_step(4, 1).unwrap_err().contains("timed out"));
    }

    #[test]
    fn atomic_payload_buffer_roundtrip_and_bounds() {
        let slot_bytes = 64usize;
        let mut backing = vec![0u8; 2 * slot_bytes];
        let channel = unsafe {
            AtomicShmPayloadBuffer::from_raw_parts(backing.as_mut_ptr(), backing.len(), slot_bytes)
        }
        .unwrap();

        channel.write_slot(1, b"hello slot 1").unwrap();
        channel.write_slot(2, b"hello slot 2").unwrap();
        let mut out1 = vec![0u8; 12];
        let mut out2 = vec![0u8; 12];
        channel.read_slot_into(1, &mut out1).unwrap();
        channel.read_slot_into(2, &mut out2).unwrap();
        assert_eq!(&out1, b"hello slot 1");
        assert_eq!(&out2, b"hello slot 2");
        assert!(channel.write_slot(3, &[]).is_err());
        assert!(channel.write_slot(3, &[0u8; 65]).is_err());
    }
}
