// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

//! Thin PyO3 0.29 bindings exposing [`TsukiL3Engine`] with full GIL release.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::evict::EvictionPolicy;
use crate::{ExtraPoolExistsQuery, HitPolicy, RawSpan, TsukiL3Config, TsukiL3Engine};

#[pyclass(name = "TsukiL3Store")]
pub struct PyTsukiL3Store {
    inner: Arc<TsukiL3Engine>,
}

#[pymethods]
impl PyTsukiL3Store {
    #[new]
    #[pyo3(signature = (
        root_dir,
        namespace_key,
        max_gb = 64.0,
        segment_gb = 2.0,
        io_threads = 0,
        o_direct = true,
        eviction = "s3fifo",
        verify_checksum = true,
        snapshot_interval_writes = 256,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        root_dir: String,
        namespace_key: String,
        max_gb: f64,
        segment_gb: f64,
        io_threads: usize,
        o_direct: bool,
        eviction: &str,
        verify_checksum: bool,
        snapshot_interval_writes: u64,
    ) -> PyResult<Self> {
        let policy = EvictionPolicy::parse(eviction).map_err(PyValueError::new_err)?;
        let cfg = TsukiL3Config {
            root_dir: PathBuf::from(root_dir),
            namespace_key,
            max_gb,
            segment_gb,
            io_threads,
            o_direct,
            eviction: policy,
            verify_checksum,
            snapshot_interval_writes,
        };
        let engine = TsukiL3Engine::new(cfg).map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            inner: Arc::new(engine),
        })
    }

    fn register_pool(&self, name: &str, page_bytes: usize) -> PyResult<u16> {
        self.inner
            .register_pool(name, page_bytes)
            .map_err(PyRuntimeError::new_err)
    }

    fn finalize_pools(&self, py: Python<'_>) -> PyResult<()> {
        let eng = Arc::clone(&self.inner);
        py.detach(move || eng.finalize_pools())
            .map_err(PyRuntimeError::new_err)
    }

    fn exists(&self, py: Python<'_>, pool_name: String, key: String) -> bool {
        let eng = Arc::clone(&self.inner);
        py.detach(move || eng.exists_key(&pool_name, &key))
    }

    fn batch_exists_v2(
        &self,
        py: Python<'_>,
        kv_keys: Vec<String>,
        extra_pools: Vec<(String, Vec<String>, String, usize, usize)>,
    ) -> PyResult<(usize, HashMap<String, usize>, Vec<usize>)> {
        let mut parsed = Vec::with_capacity(extra_pools.len());
        for (pool_name, keys, policy_str, block_pages, group_pages) in extra_pools {
            let hit_policy = HitPolicy::parse(&policy_str).map_err(PyValueError::new_err)?;
            parsed.push(ExtraPoolExistsQuery {
                pool_name,
                keys,
                hit_policy,
                block_pages,
                group_pages,
            });
        }
        let eng = Arc::clone(&self.inner);
        let outcome = py.detach(move || eng.batch_exists_v2(&kv_keys, &parsed));
        Ok((
            outcome.kv_hit_pages,
            outcome.extra_pool_hit_pages,
            outcome.restorable_prefix_pages,
        ))
    }

    fn batch_read_ptrs(
        &self,
        py: Python<'_>,
        pool_name: String,
        keys: Vec<String>,
        page_spans: Vec<Vec<(usize, usize)>>,
    ) -> PyResult<Vec<bool>> {
        let spans: Vec<Vec<RawSpan>> = page_spans
            .into_iter()
            .map(|list| {
                list.into_iter()
                    .map(|(addr, len)| RawSpan { addr, len })
                    .collect()
            })
            .collect();
        let eng = Arc::clone(&self.inner);
        py.detach(move || unsafe { eng.batch_read_ptrs(&pool_name, &keys, &spans) })
            .map_err(PyRuntimeError::new_err)
    }

    fn batch_write_ptrs(
        &self,
        py: Python<'_>,
        pool_name: String,
        keys: Vec<String>,
        page_spans: Vec<Vec<(usize, usize)>>,
    ) -> PyResult<Vec<bool>> {
        let spans: Vec<Vec<RawSpan>> = page_spans
            .into_iter()
            .map(|list| {
                list.into_iter()
                    .map(|(addr, len)| RawSpan { addr, len })
                    .collect()
            })
            .collect();
        let eng = Arc::clone(&self.inner);
        py.detach(move || unsafe { eng.batch_write_ptrs(&pool_name, &keys, &spans) })
            .map_err(PyRuntimeError::new_err)
    }

    fn read_bytes<'py>(
        &self,
        py: Python<'py>,
        pool_name: String,
        key: String,
        size: usize,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let eng = Arc::clone(&self.inner);
        let result = py
            .detach(move || {
                let mut buf = vec![0u8; size];
                match eng.read_bytes(&pool_name, &key, &mut buf) {
                    Ok(true) => Ok(Some(buf)),
                    Ok(false) => Ok(None),
                    Err(e) => Err(e),
                }
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(result.map(|buf| PyBytes::new(py, &buf)))
    }

    fn write_bytes(
        &self,
        py: Python<'_>,
        pool_name: String,
        key: String,
        data: Vec<u8>,
    ) -> PyResult<bool> {
        let eng = Arc::clone(&self.inner);
        py.detach(move || eng.write_bytes(&pool_name, &key, &data))
            .map_err(PyRuntimeError::new_err)
    }

    fn clear(&self, py: Python<'_>) -> PyResult<bool> {
        let eng = Arc::clone(&self.inner);
        py.detach(move || eng.clear()).map_err(PyRuntimeError::new_err)
    }

    fn flush_snapshot(&self, py: Python<'_>) -> PyResult<()> {
        let eng = Arc::clone(&self.inner);
        py.detach(move || eng.flush_snapshot())
            .map_err(PyRuntimeError::new_err)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("index_entries", st.index_entries)?;
        d.set_item("allocated_bytes", st.allocated_bytes)?;
        d.set_item("max_bytes", st.max_bytes)?;
        d.set_item("reads", st.reads)?;
        d.set_item("read_hits", st.read_hits)?;
        d.set_item("read_misses", st.read_misses)?;
        d.set_item("writes", st.writes)?;
        d.set_item("write_dedupes", st.write_dedupes)?;
        d.set_item("evictions", st.evictions)?;
        d.set_item("checksum_errors", st.checksum_errors)?;
        d.set_item("bytes_read", st.bytes_read)?;
        d.set_item("bytes_written", st.bytes_written)?;
        d.set_item("o_direct_segments", st.o_direct_segments)?;
        Ok(d)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let eng = Arc::clone(&self.inner);
        py.detach(move || eng.close()).map_err(PyRuntimeError::new_err)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTsukiL3Store>()?;
    Ok(())
}
