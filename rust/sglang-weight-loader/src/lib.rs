// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

//! Pure Rust mmap + rayon safetensors reader and SM70 weight repacker.
//!
//! Eliminates load-time GPU temporary VRAM spikes on 16 GB V100 cards by
//! repacking quantized weights (AutoAWQ / compressed-tensors -> SM70 ExLlama)
//! across Dual Xeon E5 CPU cores before H2D copy, and calls
//! `POSIX_FADV_DONTNEED` so shard page caches do not exhaust host RAM.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use serde_json::Value;

#[cfg(feature = "python-extension")]
use pyo3::buffer::PyBuffer;
#[cfg(feature = "python-extension")]
use pyo3::exceptions::{PyIOError, PyValueError};
#[cfg(feature = "python-extension")]
use pyo3::prelude::*;
#[cfg(feature = "python-extension")]
use pyo3::types::PyBytes;

// AutoAWQ nibble shift for logical output column c (0..7) inside [K, N/8].
const AWQ_SHIFTS: [u32; 8] = [0, 16, 4, 20, 8, 24, 12, 28];
// SM70 ExLlama nibble shift for logical k offset j (0..7) inside [N, K/8].
const EXL_SHIFTS: [u32; 8] = [0, 16, 4, 20, 8, 24, 12, 28];

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub abs_offset: usize,
    pub byte_len: usize,
}

#[cfg(unix)]
struct MmapRegion {
    ptr: *mut libc::c_void,
    len: usize,
}

#[cfg(unix)]
impl MmapRegion {
    fn open(file: &File) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        let len = file
            .metadata()
            .map_err(|e| format!("stat failed: {e}"))?
            .len() as usize;
        if len < 8 {
            return Err(format!("safetensors file too small: {len} bytes"));
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err("mmap failed".to_string());
        }
        Ok(Self { ptr, len })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

#[cfg(unix)]
impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }
}

#[cfg(unix)]
unsafe impl Send for MmapRegion {}
#[cfg(unix)]
unsafe impl Sync for MmapRegion {}

pub fn fadvise_dontneed_path(path: &Path) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
        let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        if rc != 0 {
            return Err(format!("posix_fadvise failed: errno {rc}"));
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
    }
    Ok(())
}

fn parse_safetensors_header(bytes: &[u8]) -> Result<(usize, HashMap<String, TensorMeta>), String> {
    if bytes.len() < 8 {
        return Err("file shorter than 8-byte header length".to_string());
    }
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let data_base = 8usize
        .checked_add(hlen)
        .ok_or_else(|| "header length overflow".to_string())?;
    if data_base > bytes.len() {
        return Err(format!(
            "safetensors header truncated: need {data_base} bytes, file has {}",
            bytes.len()
        ));
    }
    let header: Value = serde_json::from_slice(&bytes[8..data_base])
        .map_err(|e| format!("invalid safetensors header JSON: {e}"))?;
    let obj = header
        .as_object()
        .ok_or_else(|| "safetensors header root is not a JSON object".to_string())?;
    let mut out = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let m = v
            .as_object()
            .ok_or_else(|| format!("tensor entry '{k}' is not an object"))?;
        let dtype = m
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("missing dtype for '{k}'"))?
            .to_string();
        let shape_arr = m
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("missing shape for '{k}'"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(
                d.as_u64()
                    .ok_or_else(|| format!("invalid shape dim for '{k}'"))? as usize,
            );
        }
        let offs = m
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("missing data_offsets for '{k}'"))?;
        if offs.len() != 2 {
            return Err(format!("invalid data_offsets length for '{k}'"));
        }
        let start = offs[0]
            .as_u64()
            .ok_or_else(|| format!("invalid start offset for '{k}'"))? as usize;
        let end = offs[1]
            .as_u64()
            .ok_or_else(|| format!("invalid end offset for '{k}'"))? as usize;
        if end < start {
            return Err(format!("reversed offsets for '{k}': {start}..{end}"));
        }
        let abs_offset = data_base
            .checked_add(start)
            .ok_or_else(|| format!("offset overflow for '{k}'"))?;
        let abs_end = data_base
            .checked_add(end)
            .ok_or_else(|| format!("end offset overflow for '{k}'"))?;
        if abs_end > bytes.len() {
            return Err(format!("tensor '{k}' exceeds file size"));
        }
        out.insert(
            k.clone(),
            TensorMeta {
                dtype,
                shape,
                abs_offset,
                byte_len: end - start,
            },
        );
    }
    Ok((data_base, out))
}

#[inline]
fn read_u32_le(src: &[u8], idx_words: usize) -> u32 {
    let off = idx_words * 4;
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

#[inline]
fn write_u32_le(dst: &mut [u8], off_bytes: usize, val: u32) {
    dst[off_bytes..off_bytes + 4].copy_from_slice(&val.to_le_bytes());
}

fn with_pool<F, R>(threads: usize, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    if threads == 0 {
        f()
    } else if let Ok(pool) = ThreadPoolBuilder::new().num_threads(threads).build() {
        pool.install(f)
    } else {
        f()
    }
}

/// Repack AutoAWQ `[K, N/8]` int32 weights into SM70 ExLlama `[N, K/8]` int32.
/// Processes 8 output columns together per task so each source word is read once.
pub fn repack_awq_to_exllama_impl(
    src: &[u8],
    k: usize,
    n8: usize,
    threads: usize,
) -> Result<Vec<u8>, String> {
    if k % 8 != 0 {
        return Err(format!("k={k} must be a multiple of 8"));
    }
    let expected = k
        .checked_mul(n8)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "dimension overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "expected {expected} bytes for ({k}, {n8}) int32, got {}",
            src.len()
        ));
    }
    let k8 = k / 8;
    let mut dst = vec![0u8; expected];
    let block_bytes = 8 * k8 * 4;
    if block_bytes == 0 {
        return Ok(dst);
    }
    with_pool(threads, || {
        dst.par_chunks_mut(block_bytes)
            .enumerate()
            .for_each(|(nb, out_block)| {
                for kb in 0..k8 {
                    let mut s = [0u32; 8];
                    for j in 0..8 {
                        s[j] = read_u32_le(src, (kb * 8 + j) * n8 + nb);
                    }
                    for c in 0..8 {
                        let ash = AWQ_SHIFTS[c];
                        let mut acc = 0u32;
                        for j in 0..8 {
                            acc |= ((s[j] >> ash) & 0xFu32) << EXL_SHIFTS[j];
                        }
                        write_u32_le(out_block, (c * k8 + kb) * 4, acc);
                    }
                }
            });
    });
    Ok(dst)
}

/// Unshuffle AutoAWQ `[G, N/8]` qzeros into `[N/8, G]` LSB-first sequential int32.
pub fn repack_awq_qzeros_impl(
    src: &[u8],
    num_groups: usize,
    n8: usize,
) -> Result<Vec<u8>, String> {
    let expected = num_groups
        .checked_mul(n8)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "dimension overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "expected {expected} bytes for ({num_groups}, {n8}) int32, got {}",
            src.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    for nb in 0..n8 {
        for g in 0..num_groups {
            let w = read_u32_le(src, g * n8 + nb);
            let mut acc = 0u32;
            for c in 0..8 {
                acc |= ((w >> AWQ_SHIFTS[c]) & 0xFu32) << (4 * c);
            }
            write_u32_le(&mut dst, (nb * num_groups + g) * 4, acc);
        }
    }
    Ok(dst)
}

/// Repack compressed-tensors sequential LSB-first `[rows, cols]` int32 words
/// into SM70 ExLlama `[rows, cols]` int32 words (`[0, 2, 4, 6, 1, 3, 5, 7]`).
pub fn repack_ct_to_exllama_impl(
    src: &[u8],
    rows: usize,
    cols: usize,
    threads: usize,
) -> Result<Vec<u8>, String> {
    let expected = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "dimension overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "expected {expected} bytes for ({rows}, {cols}) int32, got {}",
            src.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    let row_bytes = cols * 4;
    if row_bytes == 0 {
        return Ok(dst);
    }
    with_pool(threads, || {
        dst.par_chunks_mut(row_bytes)
            .zip(src.par_chunks(row_bytes))
            .for_each(|(out_row, in_row)| {
                for c in 0..cols {
                    let w = read_u32_le(in_row, c);
                    let out_w = (w & 0x0000_000Fu32)
                        | (((w >> 8) & 0xFu32) << 4)
                        | (((w >> 16) & 0xFu32) << 8)
                        | (((w >> 24) & 0xFu32) << 12)
                        | (((w >> 4) & 0xFu32) << 16)
                        | (((w >> 12) & 0xFu32) << 20)
                        | (((w >> 20) & 0xFu32) << 24)
                        | (((w >> 28) & 0xFu32) << 28);
                    write_u32_le(out_row, c * 4, out_w);
                }
            });
    });
    Ok(dst)
}

/// Tiled parallel 2-byte transpose from `[rows, cols]` to `[cols, rows]`.
pub fn transpose_f16_2d_impl(
    src: &[u8],
    rows: usize,
    cols: usize,
    threads: usize,
) -> Result<Vec<u8>, String> {
    let expected = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "dimension overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "expected {expected} bytes for ({rows}, {cols}) f16, got {}",
            src.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    let dst_row_bytes = rows * 2;
    if dst_row_bytes == 0 || cols == 0 {
        return Ok(dst);
    }
    with_pool(threads, || {
        dst.par_chunks_mut(dst_row_bytes)
            .enumerate()
            .for_each(|(c, out_col)| {
                for r in 0..rows {
                    let s_off = (r * cols + c) * 2;
                    let d_off = r * 2;
                    out_col[d_off] = src[s_off];
                    out_col[d_off + 1] = src[s_off + 1];
                }
            });
    });
    Ok(dst)
}

#[cfg(feature = "python-extension")]
fn read_contiguous_u8_slice(
    obj: &Bound<'_, PyAny>,
) -> PyResult<(*const u8, usize, Option<PyBuffer<u8>>)> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        let s = b.as_bytes();
        return Ok((s.as_ptr(), s.len(), None));
    }
    let buf: PyBuffer<u8> = obj.extract()?;
    if !buf.is_c_contiguous() || buf.item_size() != 1 {
        return Err(PyValueError::new_err("input buffer must be C-contiguous uint8"));
    }
    let len = buf.len_bytes();
    let ptr = buf.buf_ptr() as *const u8;
    Ok((ptr, len, Some(buf)))
}

#[cfg(feature = "python-extension")]
fn write_contiguous_u8_slice(
    obj: &Bound<'_, PyAny>,
) -> PyResult<(*mut u8, usize, PyBuffer<u8>)> {
    let buf: PyBuffer<u8> = obj.extract()?;
    if buf.readonly() {
        return Err(PyValueError::new_err("output buffer must be writable"));
    }
    if !buf.is_c_contiguous() || buf.item_size() != 1 {
        return Err(PyValueError::new_err("output buffer must be C-contiguous uint8"));
    }
    let len = buf.len_bytes();
    let ptr = buf.buf_ptr() as *mut u8;
    Ok((ptr, len, buf))
}

#[inline]
fn repack_awq_to_exllama_into_impl(
    src: &[u8],
    dst: &mut [u8],
    k: usize,
    n8: usize,
    threads: usize,
) -> Result<(), String> {
    if k % 8 != 0 {
        return Err(format!("k={k} must be a multiple of 8"));
    }
    let expected = k
        .checked_mul(n8)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "dimension overflow".to_string())?;
    if src.len() != expected || dst.len() != expected {
        return Err(format!(
            "expected {expected} bytes for ({k}, {n8}) int32, got src={} dst={}",
            src.len(),
            dst.len()
        ));
    }
    let k8 = k / 8;
    let block_bytes = 8 * k8 * 4;
    if block_bytes == 0 {
        return Ok(());
    }
    with_pool(threads, || {
        dst.par_chunks_mut(block_bytes)
            .enumerate()
            .for_each(|(nb, out_block)| {
                for kb in 0..k8 {
                    let mut s = [0u32; 8];
                    for j in 0..8 {
                        s[j] = read_u32_le(src, (kb * 8 + j) * n8 + nb);
                    }
                    for c in 0..8 {
                        let ash = AWQ_SHIFTS[c];
                        let mut acc = 0u32;
                        for j in 0..8 {
                            acc |= ((s[j] >> ash) & 0xFu32) << EXL_SHIFTS[j];
                        }
                        write_u32_le(out_block, (c * k8 + kb) * 4, acc);
                    }
                }
            });
    });
    Ok(())
}

#[inline]
fn repack_awq_qzeros_into_impl(
    src: &[u8],
    dst: &mut [u8],
    num_groups: usize,
    n8: usize,
) -> Result<(), String> {
    let expected = num_groups
        .checked_mul(n8)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "dimension overflow".to_string())?;
    if src.len() != expected || dst.len() != expected {
        return Err(format!(
            "expected {expected} bytes for ({num_groups}, {n8}) int32, got src={} dst={}",
            src.len(),
            dst.len()
        ));
    }
    for nb in 0..n8 {
        for g in 0..num_groups {
            let w = read_u32_le(src, g * n8 + nb);
            let mut acc = 0u32;
            for c in 0..8 {
                acc |= ((w >> AWQ_SHIFTS[c]) & 0xFu32) << (4 * c);
            }
            write_u32_le(dst, (nb * num_groups + g) * 4, acc);
        }
    }
    Ok(())
}

#[inline]
fn repack_ct_to_exllama_into_impl(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    threads: usize,
) -> Result<(), String> {
    let expected = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "dimension overflow".to_string())?;
    if src.len() != expected || dst.len() != expected {
        return Err(format!(
            "expected {expected} bytes for ({rows}, {cols}) int32, got src={} dst={}",
            src.len(),
            dst.len()
        ));
    }
    let row_bytes = cols * 4;
    if row_bytes == 0 {
        return Ok(());
    }
    with_pool(threads, || {
        dst.par_chunks_mut(row_bytes)
            .zip(src.par_chunks(row_bytes))
            .for_each(|(out_row, in_row)| {
                for c in 0..cols {
                    let w = read_u32_le(in_row, c);
                    let out_w = (w & 0x0000_000Fu32)
                        | (((w >> 8) & 0xFu32) << 4)
                        | (((w >> 16) & 0xFu32) << 8)
                        | (((w >> 24) & 0xFu32) << 12)
                        | (((w >> 4) & 0xFu32) << 16)
                        | (((w >> 12) & 0xFu32) << 20)
                        | (((w >> 20) & 0xFu32) << 24)
                        | (((w >> 28) & 0xFu32) << 28);
                    write_u32_le(out_row, c * 4, out_w);
                }
            });
    });
    Ok(())
}

#[inline]
fn transpose_f16_2d_into_impl(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    threads: usize,
) -> Result<(), String> {
    let expected = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "dimension overflow".to_string())?;
    if src.len() != expected || dst.len() != expected {
        return Err(format!(
            "expected {expected} bytes for ({rows}, {cols}) f16, got src={} dst={}",
            src.len(),
            dst.len()
        ));
    }
    let dst_row_bytes = rows * 2;
    if dst_row_bytes == 0 || cols == 0 {
        return Ok(());
    }
    with_pool(threads, || {
        dst.par_chunks_mut(dst_row_bytes)
            .enumerate()
            .for_each(|(c, out_col)| {
                for r in 0..rows {
                    let s_off = (r * cols + c) * 2;
                    let d_off = r * 2;
                    out_col[d_off] = src[s_off];
                    out_col[d_off + 1] = src[s_off + 1];
                }
            });
    });
    Ok(())
}

#[cfg(all(feature = "python-extension", unix))]
#[pyclass(name = "ShardReader")]
pub struct PyShardReader {
    path: String,
    mmap: MmapRegion,
    tensors: HashMap<String, TensorMeta>,
}

#[cfg(all(feature = "python-extension", unix))]
#[pymethods]
impl PyShardReader {
    #[new]
    fn new(path: String) -> PyResult<Self> {
        let file = File::open(&path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
        let mmap = MmapRegion::open(&file).map_err(PyIOError::new_err)?;
        let (_base, tensors) =
            parse_safetensors_header(mmap.as_slice()).map_err(PyValueError::new_err)?;
        Ok(Self {
            path,
            mmap,
            tensors,
        })
    }

    fn keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.tensors.keys().cloned().collect();
        keys.sort();
        keys
    }

    fn meta(&self, name: &str) -> PyResult<(String, Vec<usize>, usize, usize)> {
        let m = self
            .tensors
            .get(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown tensor: {name}")))?;
        Ok((m.dtype.clone(), m.shape.clone(), m.abs_offset, m.byte_len))
    }

    fn read_bytes<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyBytes>> {
        let m = self
            .tensors
            .get(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown tensor: {name}")))?;
        let data = &self.mmap.as_slice()[m.abs_offset..m.abs_offset + m.byte_len];
        Ok(PyBytes::new(py, data))
    }

    #[pyo3(signature = (name, dst, threads = 0))]
    fn read_into(
        &self,
        py: Python<'_>,
        name: &str,
        dst: &Bound<'_, PyAny>,
        threads: usize,
    ) -> PyResult<()> {
        let m = self
            .tensors
            .get(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown tensor: {name}")))?;
        let (dst_ptr, dst_len, dst_guard) = write_contiguous_u8_slice(dst)?;
        if dst_len != m.byte_len {
            drop(dst_guard);
            return Err(PyValueError::new_err(format!(
                "dst buffer size mismatch for '{name}': need {}, got {dst_len}",
                m.byte_len
            )));
        }
        let src_addr = unsafe { self.mmap.as_slice().as_ptr().add(m.abs_offset) } as usize;
        let dst_addr = dst_ptr as usize;
        let nbytes = m.byte_len;
        py.detach(move || {
            let src = unsafe { std::slice::from_raw_parts(src_addr as *const u8, nbytes) };
            let out = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, nbytes) };
            if nbytes >= (4 << 20) {
                let chunk = 1 << 20;
                with_pool(threads, || {
                    out.par_chunks_mut(chunk)
                        .zip(src.par_chunks(chunk))
                        .for_each(|(d, s)| d.copy_from_slice(s));
                });
            } else {
                out.copy_from_slice(src);
            }
        });
        drop(dst_guard);
        Ok(())
    }

    fn drop_cache(&self) -> PyResult<()> {
        fadvise_dontneed_path(Path::new(&self.path)).map_err(PyIOError::new_err)
    }
}

#[cfg(feature = "python-extension")]
#[pyfunction]
#[pyo3(signature = (src, k, n8, threads = 0))]
fn repack_awq_to_exllama_i32<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    k: usize,
    n8: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let (ptr, len, buf_guard) = read_contiguous_u8_slice(src)?;
    let addr = ptr as usize;
    let out = py
        .detach(move || {
            let slice = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
            repack_awq_to_exllama_impl(slice, k, n8, threads)
        })
        .map_err(PyValueError::new_err)?;
    drop(buf_guard);
    Ok(PyBytes::new(py, &out))
}

#[cfg(feature = "python-extension")]
#[pyfunction]
fn repack_awq_qzeros_i32<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    num_groups: usize,
    n8: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let (ptr, len, buf_guard) = read_contiguous_u8_slice(src)?;
    let addr = ptr as usize;
    let out = py
        .detach(move || {
            let slice = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
            repack_awq_qzeros_impl(slice, num_groups, n8)
        })
        .map_err(PyValueError::new_err)?;
    drop(buf_guard);
    Ok(PyBytes::new(py, &out))
}

#[cfg(feature = "python-extension")]
#[pyfunction]
#[pyo3(signature = (src, rows, cols, threads = 0))]
fn repack_ct_to_exllama_i32<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    rows: usize,
    cols: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let (ptr, len, buf_guard) = read_contiguous_u8_slice(src)?;
    let addr = ptr as usize;
    let out = py
        .detach(move || {
            let slice = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
            repack_ct_to_exllama_impl(slice, rows, cols, threads)
        })
        .map_err(PyValueError::new_err)?;
    drop(buf_guard);
    Ok(PyBytes::new(py, &out))
}

#[cfg(feature = "python-extension")]
#[pyfunction]
#[pyo3(signature = (src, rows, cols, threads = 0))]
fn transpose_f16_2d<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    rows: usize,
    cols: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let (ptr, len, buf_guard) = read_contiguous_u8_slice(src)?;
    let addr = ptr as usize;
    let out = py
        .detach(move || {
            let slice = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
            transpose_f16_2d_impl(slice, rows, cols, threads)
        })
        .map_err(PyValueError::new_err)?;
    drop(buf_guard);
    Ok(PyBytes::new(py, &out))
}

#[cfg(feature = "python-extension")]
fn check_no_overlap(sa: usize, slen: usize, da: usize, dlen: usize) -> PyResult<()> {
    let s_end = sa
        .checked_add(slen)
        .ok_or_else(|| PyValueError::new_err("src range overflow"))?;
    let d_end = da
        .checked_add(dlen)
        .ok_or_else(|| PyValueError::new_err("dst range overflow"))?;
    if slen > 0 && dlen > 0 && sa < d_end && da < s_end {
        return Err(PyValueError::new_err(
            "src and dst buffers must not overlap",
        ));
    }
    Ok(())
}

#[cfg(feature = "python-extension")]
#[pyfunction]
#[pyo3(signature = (src, dst, k, n8, threads = 0))]
fn repack_awq_to_exllama_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyAny>,
    k: usize,
    n8: usize,
    threads: usize,
) -> PyResult<()> {
    let (sptr, slen, sguard) = read_contiguous_u8_slice(src)?;
    let (dptr, dlen, dguard) = write_contiguous_u8_slice(dst)?;
    let sa = sptr as usize;
    let da = dptr as usize;
    if let Err(e) = check_no_overlap(sa, slen, da, dlen) {
        drop(dguard);
        drop(sguard);
        return Err(e);
    }
    let res = py
        .detach(move || {
            let s = unsafe { std::slice::from_raw_parts(sa as *const u8, slen) };
            let d = unsafe { std::slice::from_raw_parts_mut(da as *mut u8, dlen) };
            repack_awq_to_exllama_into_impl(s, d, k, n8, threads)
        })
        .map_err(PyValueError::new_err);
    drop(dguard);
    drop(sguard);
    res
}

#[cfg(feature = "python-extension")]
#[pyfunction]
fn repack_awq_qzeros_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyAny>,
    num_groups: usize,
    n8: usize,
) -> PyResult<()> {
    let (sptr, slen, sguard) = read_contiguous_u8_slice(src)?;
    let (dptr, dlen, dguard) = write_contiguous_u8_slice(dst)?;
    let sa = sptr as usize;
    let da = dptr as usize;
    if let Err(e) = check_no_overlap(sa, slen, da, dlen) {
        drop(dguard);
        drop(sguard);
        return Err(e);
    }
    let res = py
        .detach(move || {
            let s = unsafe { std::slice::from_raw_parts(sa as *const u8, slen) };
            let d = unsafe { std::slice::from_raw_parts_mut(da as *mut u8, dlen) };
            repack_awq_qzeros_into_impl(s, d, num_groups, n8)
        })
        .map_err(PyValueError::new_err);
    drop(dguard);
    drop(sguard);
    res
}

#[cfg(feature = "python-extension")]
#[pyfunction]
#[pyo3(signature = (src, dst, rows, cols, threads = 0))]
fn repack_ct_to_exllama_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyAny>,
    rows: usize,
    cols: usize,
    threads: usize,
) -> PyResult<()> {
    let (sptr, slen, sguard) = read_contiguous_u8_slice(src)?;
    let (dptr, dlen, dguard) = write_contiguous_u8_slice(dst)?;
    let sa = sptr as usize;
    let da = dptr as usize;
    if let Err(e) = check_no_overlap(sa, slen, da, dlen) {
        drop(dguard);
        drop(sguard);
        return Err(e);
    }
    let res = py
        .detach(move || {
            let s = unsafe { std::slice::from_raw_parts(sa as *const u8, slen) };
            let d = unsafe { std::slice::from_raw_parts_mut(da as *mut u8, dlen) };
            repack_ct_to_exllama_into_impl(s, d, rows, cols, threads)
        })
        .map_err(PyValueError::new_err);
    drop(dguard);
    drop(sguard);
    res
}

#[cfg(feature = "python-extension")]
#[pyfunction]
#[pyo3(signature = (src, dst, rows, cols, threads = 0))]
fn transpose_f16_2d_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyAny>,
    rows: usize,
    cols: usize,
    threads: usize,
) -> PyResult<()> {
    let (sptr, slen, sguard) = read_contiguous_u8_slice(src)?;
    let (dptr, dlen, dguard) = write_contiguous_u8_slice(dst)?;
    let sa = sptr as usize;
    let da = dptr as usize;
    if let Err(e) = check_no_overlap(sa, slen, da, dlen) {
        drop(dguard);
        drop(sguard);
        return Err(e);
    }
    let res = py
        .detach(move || {
            let s = unsafe { std::slice::from_raw_parts(sa as *const u8, slen) };
            let d = unsafe { std::slice::from_raw_parts_mut(da as *mut u8, dlen) };
            transpose_f16_2d_into_impl(s, d, rows, cols, threads)
        })
        .map_err(PyValueError::new_err);
    drop(dguard);
    drop(sguard);
    res
}

#[cfg(feature = "python-extension")]
#[pyfunction]
fn fadvise_dontneed(path: &str) -> PyResult<()> {
    fadvise_dontneed_path(Path::new(path)).map_err(PyIOError::new_err)
}

#[cfg(feature = "python-extension")]
#[pymodule]
fn _weight_loader(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(unix)]
    m.add_class::<PyShardReader>()?;
    m.add_function(wrap_pyfunction!(repack_awq_to_exllama_i32, m)?)?;
    m.add_function(wrap_pyfunction!(repack_awq_qzeros_i32, m)?)?;
    m.add_function(wrap_pyfunction!(repack_ct_to_exllama_i32, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_f16_2d, m)?)?;
    m.add_function(wrap_pyfunction!(repack_awq_to_exllama_into, m)?)?;
    m.add_function(wrap_pyfunction!(repack_awq_qzeros_into, m)?)?;
    m.add_function(wrap_pyfunction!(repack_ct_to_exllama_into, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_f16_2d_into, m)?)?;
    m.add_function(wrap_pyfunction!(fadvise_dontneed, m)?)?;
    Ok(())
}
