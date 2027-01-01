// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

//! 4 KiB-aligned bounce buffer and `O_DIRECT` + `pread`/`pwrite` segment I/O.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::path::Path;
use std::ptr::NonNull;

use crate::format::ALIGN_4K;

/// Heap buffer aligned to 4096 bytes for `O_DIRECT` segment transfers.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    pub fn new(size: usize) -> Result<Self, String> {
        if size == 0 {
            let layout = Layout::from_size_align(0, ALIGN_4K as usize)
                .map_err(|e| format!("invalid zero layout: {e}"))?;
            return Ok(Self {
                ptr: NonNull::dangling(),
                len: 0,
                layout,
            });
        }
        let aligned = (size
            .checked_add(ALIGN_4K as usize - 1)
            .ok_or_else(|| "aligned buffer size overflow".to_string())?)
            & !(ALIGN_4K as usize - 1);
        let layout = Layout::from_size_align(aligned, ALIGN_4K as usize)
            .map_err(|e| format!("invalid aligned buffer layout: {e}"))?;
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| format!("failed to allocate {aligned}-byte aligned buffer"))?;
        Ok(Self {
            ptr,
            len: aligned,
            layout,
        })
    }

    pub fn ensure_len(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.len {
            return Ok(());
        }
        *self = Self::new(needed)?;
        Ok(())
    }

    #[inline]
    pub fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                dealloc(self.ptr.as_ptr(), self.layout);
            }
        }
    }
}

#[cfg(unix)]
mod imp {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    pub struct SegmentFile {
        fd: libc::c_int,
        pub size_bytes: u64,
        pub o_direct_active: bool,
    }

    unsafe impl Send for SegmentFile {}
    unsafe impl Sync for SegmentFile {}

    impl SegmentFile {
        pub fn open_or_create(path: &Path, size_bytes: u64, o_direct: bool) -> Result<Self, String> {
            let c_path = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| format!("invalid segment path containing NUL: {}", path.display()))?;
            let base_flags = libc::O_RDWR | libc::O_CREAT | libc::O_CLOEXEC;
            let mut o_direct_active = false;
            let fd = if o_direct {
                let raw = unsafe {
                    libc::open(c_path.as_ptr(), base_flags | libc::O_DIRECT, 0o600)
                };
                if raw >= 0 {
                    o_direct_active = true;
                    raw
                } else {
                    let err = std::io::Error::last_os_error();
                    let code = err.raw_os_error();
                    if code == Some(libc::EINVAL) || code == Some(libc::EOPNOTSUPP) {
                        let fallback = unsafe { libc::open(c_path.as_ptr(), base_flags, 0o600) };
                        if fallback < 0 {
                            return Err(format!(
                                "open({}) failed: {}",
                                path.display(),
                                std::io::Error::last_os_error()
                            ));
                        }
                        fallback
                    } else {
                        return Err(format!("open({}, O_DIRECT) failed: {err}", path.display()));
                    }
                }
            } else {
                let raw = unsafe { libc::open(c_path.as_ptr(), base_flags, 0o600) };
                if raw < 0 {
                    return Err(format!(
                        "open({}) failed: {}",
                        path.display(),
                        std::io::Error::last_os_error()
                    ));
                }
                raw
            };

            // Pre-allocate fixed backing storage once so runtime evictions never unlink/grow.
            let target_len = size_bytes as libc::off_t;
            let rc = unsafe { libc::posix_fallocate(fd, 0, target_len) };
            if rc != 0 {
                if rc == libc::EOPNOTSUPP || rc == libc::EINVAL {
                    let trc = unsafe { libc::ftruncate(fd, target_len) };
                    if trc != 0 {
                        let err = std::io::Error::last_os_error();
                        unsafe {
                            libc::close(fd);
                        }
                        return Err(format!("ftruncate({}) failed: {err}", path.display()));
                    }
                } else {
                    unsafe {
                        libc::close(fd);
                    }
                    return Err(format!(
                        "posix_fallocate({}, {size_bytes}) failed: errno {rc}",
                        path.display()
                    ));
                }
            }

            Ok(Self {
                fd,
                size_bytes,
                o_direct_active,
            })
        }

        pub fn pread_exact(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
            let mut done = 0usize;
            while done < buf.len() {
                let off = (offset + done as u64) as libc::off_t;
                let ptr = buf[done..].as_mut_ptr() as *mut libc::c_void;
                let n = unsafe { libc::pread(self.fd, ptr, buf.len() - done, off) };
                if n < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    return Err(format!("pread offset={off} failed: {err}"));
                }
                if n == 0 {
                    return Err(format!("pread offset={off} hit unexpected EOF"));
                }
                done += n as usize;
            }
            Ok(())
        }

        pub fn pwrite_all(&self, offset: u64, buf: &[u8]) -> Result<(), String> {
            let mut done = 0usize;
            while done < buf.len() {
                let off = (offset + done as u64) as libc::off_t;
                let ptr = buf[done..].as_ptr() as *const libc::c_void;
                let n = unsafe { libc::pwrite(self.fd, ptr, buf.len() - done, off) };
                if n < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    return Err(format!("pwrite offset={off} failed: {err}"));
                }
                if n == 0 {
                    return Err(format!("pwrite offset={off} wrote 0 bytes"));
                }
                done += n as usize;
            }
            Ok(())
        }
    }

    impl Drop for SegmentFile {
        fn drop(&mut self) {
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

#[cfg(not(unix))]
mod imp {
    use std::fs::{File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::path::Path;

    use parking_lot::Mutex;

    pub struct SegmentFile {
        file: Mutex<File>,
        pub size_bytes: u64,
        pub o_direct_active: bool,
    }

    impl SegmentFile {
        pub fn open_or_create(path: &Path, size_bytes: u64, _o_direct: bool) -> Result<Self, String> {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .map_err(|e| format!("open({}) failed: {e}", path.display()))?;
            let cur = file
                .metadata()
                .map_err(|e| format!("metadata({}) failed: {e}", path.display()))?
                .len();
            if cur < size_bytes {
                file.set_len(size_bytes)
                    .map_err(|e| format!("set_len({}) failed: {e}", path.display()))?;
            }
            Ok(Self {
                file: Mutex::new(file),
                size_bytes,
                o_direct_active: false,
            })
        }

        pub fn pread_exact(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
            let mut f = self.file.lock();
            f.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seek({offset}) failed: {e}"))?;
            f.read_exact(buf)
                .map_err(|e| format!("read_exact({offset}, {}) failed: {e}", buf.len()))
        }

        pub fn pwrite_all(&self, offset: u64, buf: &[u8]) -> Result<(), String> {
            let mut f = self.file.lock();
            f.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seek({offset}) failed: {e}"))?;
            f.write_all(buf)
                .map_err(|e| format!("write_all({offset}, {}) failed: {e}", buf.len()))
        }
    }
}

pub use imp::SegmentFile;

/// Build the canonical segment file name inside a namespace directory.
pub fn segment_filename(pool_id: u16, seg_id: u16) -> String {
    format!("pool_{pool_id}_seg_{seg_id:04}.dat")
}

/// Remove a segment file if it exists (used only by explicit `clear()`).
pub fn remove_file_if_exists(path: &Path) -> Result<(), String> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("remove_file({}) failed: {e}", path.display())),
    }
}
