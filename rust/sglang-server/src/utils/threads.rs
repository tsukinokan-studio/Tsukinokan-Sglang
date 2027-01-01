//! Thread-group machinery: the frontend's CPU set and the pinned-thread
//! spawners (for [`Runnable`] stages) used by `runtime::start`.
//!
//! Adding a new thread group (encoder, weight loader, KV-cache offloader, …) is
//! two small steps and no spawn boilerplate:
//!   1. a struct implementing [`Runnable`];
//!   2. one [`spawn_pool`] call (N workers, or 1 for a singleton stage).

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::thread::JoinHandle;
use std::time::Duration;

use rustix::thread::{CpuSet, sched_setaffinity};

use super::runtime::Runnable;
use crate::api_server::core::ExtensionCounter;
use crate::message::config::{MetricsConfig, RuntimeConfig, ServerArgs};

/// Panics in the threads [`spawn_pool`] started, by pool and by kind
/// ([`PanicKind`]).
static THREAD_PANICS: LazyLock<&'static ExtensionCounter> = LazyLock::new(|| {
    ExtensionCounter::register(
        "sglang:frontend_thread_panics_total",
        "Number of panics in frontend runtime threads.",
    )
});

/// What a counted panic did: the counter's `kind` label.
#[derive(Clone, Copy)]
enum PanicKind {
    /// It ended a stage thread.
    ThreadDeath,
    /// A pool worker caught it around one request and kept serving.
    Request,
}

impl PanicKind {
    const ALL: [Self; 2] = [Self::ThreadDeath, Self::Request];

    fn label(self) -> &'static str {
        match self {
            Self::ThreadDeath => "thread_death",
            Self::Request => "request",
        }
    }
}

/// The panics of the threads [`spawn_pool`] started.
///
/// A stage that dies of a panic is not restarted (every request routed to a
/// dead detokenizer shard fails, say), so health answers 503 from then on,
/// for the orchestrator to take the server out of rotation and replace it.
/// A stage the server cannot serve without ([`Runnable::FATAL_ON_PANIC`]) is
/// also reported as a fatal failure, for the launching process to take the
/// server down at once. A panic a pool worker catches around one request
/// fails only that request: the worker keeps serving, and health is not
/// affected.
#[derive(Default)]
pub(crate) struct ThreadPanics {
    /// The frontend metric labels (`tokenizer_metric_labels()`) on the
    /// counter's series.
    labels: Vec<(String, String)>,
    thread_died: AtomicBool,
    /// Where a fatal panic is reported (see `Runtime::wait_fatal_failure`).
    fatal_failure: Option<flume::Sender<String>>,
}

impl ThreadPanics {
    pub(crate) fn new(
        metrics: Option<&MetricsConfig>,
        fatal_failure: Option<flume::Sender<String>>,
    ) -> Self {
        let labels = metrics.map(|config| config.labels.clone().into_iter().collect());
        Self {
            labels: labels.unwrap_or_default(),
            thread_died: AtomicBool::new(false),
            fatal_failure,
        }
    }

    /// Whether a stage thread died of a panic.
    pub(crate) fn thread_died(&self) -> bool {
        self.thread_died.load(Ordering::SeqCst)
    }

    fn series_labels<'a>(&'a self, pool: &'a str, kind: PanicKind) -> Vec<(&'a str, &'a str)> {
        self.labels
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .chain([("thread_pool", pool), ("kind", kind.label())])
            .collect()
    }

    /// A stage thread of pool `pool` died of a panic with `payload`. Nothing
    /// restarts it, so health fails from here on.
    pub(crate) fn record_thread_death(&self, pool: &str, payload: &(dyn Any + Send)) {
        // Latched first: once the panic is counted, health already fails.
        self.thread_died.store(true, Ordering::SeqCst);
        tracing::error!(
            thread = current_thread_name(),
            panic = panic_message(payload),
            "frontend thread died of a panic; health now answers 503"
        );
        THREAD_PANICS.inc(&self.series_labels(pool, PanicKind::ThreadDeath));
    }

    /// A stage the server cannot serve without died of a panic: recorded as
    /// by [`Self::record_thread_death`], and reported as a fatal failure.
    pub(crate) fn record_fatal_thread_death(&self, pool: &str, payload: &(dyn Any + Send)) {
        self.record_thread_death(pool, payload);
        if let Some(failure) = &self.fatal_failure {
            let thread = current_thread_name();
            let message = panic_message(payload);
            // Never blocks: a failure already reported takes the server down.
            let _ = failure.try_send(format!("frontend thread {thread} panicked: {message}"));
        }
    }

    /// A worker of pool `pool` caught a panic with `payload` around one
    /// request, which fails; the worker keeps serving, and health is not
    /// affected.
    pub(crate) fn record_request_panic(&self, pool: &str, payload: &(dyn Any + Send)) {
        tracing::error!(
            thread = current_thread_name(),
            panic = panic_message(payload),
            "frontend thread panicked on a request; the request failed and the thread goes on"
        );
        THREAD_PANICS.inc(&self.series_labels(pool, PanicKind::Request));
    }
}

fn current_thread_name() -> String {
    std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .to_owned()
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

/// The CPU set every frontend thread runs on, from `cores` (`None`/empty →
/// run unpinned). The caller (Python `_partition_cores`) passes this rank's
/// NUMA-local cores minus the scheduler's reserved launch cores, so the set
/// keeps the frontend off the scheduler.
///
/// All thread groups share the set instead of owning one core each. A thread
/// pinned to a single core can't migrate: when anything else runs there (the
/// MM workers' decoder threads, which float over this set, or another
/// process), it waits in that core's run queue while the rest of the set
/// idles, and every stream it serves stalls with it. On a shared set the
/// kernel wakes it on any idle core.
pub(super) fn frontend_cpu_set(cfg: &RuntimeConfig) -> Option<CpuSet> {
    let cores = cfg.rust_server_args.cores.as_deref().unwrap_or_default();
    let mut set = CpuSet::new();
    for &core in cores {
        if core < CpuSet::MAX_CPU {
            set.set(core);
        } else {
            tracing::warn!(core, "frontend core id out of range; ignored");
        }
    }
    (set.count() > 0).then_some(set)
}

/// Pin the calling thread to `cpus` if a set was given (no-op otherwise).
pub(super) fn pin_current(cpus: Option<&CpuSet>) {
    if let Some(set) = cpus
        && let Err(error) = sched_setaffinity(None, set)
    {
        tracing::warn!(%error, "could not pin a frontend thread to the frontend cores");
    }
}

// Modified by Tsukinokan Studio (2026): cgroup v1/v2-aware auto-worker sizing
// for the Rust frontend pools (`--Tsukinokan-Sglang-rust-server-auto-workers`
// and `--Tsukinokan-Sglang-rust-server-http-workers`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedWorkerCounts {
    pub(crate) http_api_worker_num: usize,
    pub(crate) tokenizer_worker_num: usize,
    pub(crate) detokenizer_worker_num: usize,
}

pub(crate) fn parse_cgroup_v2_cpu_max(content: &str) -> Option<usize> {
    let mut parts = content.split_whitespace();
    let quota_str = parts.next()?;
    let period_str = parts.next()?;
    if quota_str == "max" {
        return None;
    }
    let quota: u64 = quota_str.parse().ok()?;
    let period: u64 = period_str.parse().ok()?;
    if quota == 0 || period == 0 {
        return None;
    }
    Some((quota.div_ceil(period) as usize).max(1))
}

pub(crate) fn parse_cgroup_v1_cpu_quota(quota_str: &str, period_str: &str) -> Option<usize> {
    let quota: i64 = quota_str.trim().parse().ok()?;
    let period: i64 = period_str.trim().parse().ok()?;
    if quota <= 0 || period <= 0 {
        return None;
    }
    Some(((quota as u64).div_ceil(period as u64) as usize).max(1))
}

pub(crate) fn detect_effective_cpus() -> usize {
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1);
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max")
            && let Some(limit) = parse_cgroup_v2_cpu_max(&content)
        {
            return available.min(limit);
        }
        if let (Ok(quota), Ok(period)) = (
            std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
            std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
        ) && let Some(limit) = parse_cgroup_v1_cpu_quota(&quota, &period)
        {
            return available.min(limit);
        }
    }
    available
}

pub(crate) fn resolve_worker_counts(
    server_args: &ServerArgs,
    default_http_workers: usize,
    pinned_core_count: Option<usize>,
    effective_cpus: usize,
) -> ResolvedWorkerCounts {
    if !server_args.tsukinokan_sglang_rust_server_auto_workers {
        let http_api_worker_num = if server_args.tsukinokan_sglang_rust_server_http_workers > 0 {
            server_args.tsukinokan_sglang_rust_server_http_workers
        } else {
            default_http_workers.max(1)
        };
        return ResolvedWorkerCounts {
            http_api_worker_num,
            tokenizer_worker_num: server_args.tokenizer_worker_num.max(1),
            detokenizer_worker_num: server_args.detokenizer_worker_num.max(1),
        };
    }

    let reserve = (server_args.num_accelerators.max(1) as usize).saturating_add(2);
    let mut budget = effective_cpus.saturating_sub(reserve).max(1);
    if let Some(pinned) = pinned_core_count.filter(|&n| n > 0) {
        budget = budget.min(pinned);
    }
    let auto_tok = (budget / 2).clamp(1, 8);
    let auto_detok = (budget / 4).clamp(1, 4);
    let tokenizer_worker_num = if server_args.tokenizer_worker_num > 1 {
        server_args.tokenizer_worker_num
    } else {
        auto_tok
    };
    let detokenizer_worker_num = if server_args.detokenizer_worker_num > 1 {
        server_args.detokenizer_worker_num
    } else {
        auto_detok
    };
    let http_api_worker_num = if server_args.tsukinokan_sglang_rust_server_http_workers > 0 {
        server_args.tsukinokan_sglang_rust_server_http_workers
    } else {
        budget
            .clamp(1, 16)
            .max(tokenizer_worker_num)
            .max(detokenizer_worker_num)
    };
    ResolvedWorkerCounts {
        http_api_worker_num,
        tokenizer_worker_num,
        detokenizer_worker_num,
    }
}

/// Spawn a single [`Runnable`] stage of pool `pool` on thread `thread`,
/// optionally pinned; a panic ending it is recorded in `panics`. Used by
/// [`spawn_pool`]; every group goes through the pool spawner now.
fn spawn_stage<R: Runnable>(
    pool: &str,
    thread: String,
    cpus: Option<CpuSet>,
    stage: R,
    panics: Arc<ThreadPanics>,
    threads: &mut Vec<JoinHandle<()>>,
) {
    let pool = pool.to_string();
    let handle = std::thread::Builder::new()
        .name(thread)
        .spawn(move || {
            pin_current(cpus.as_ref());
            // Nothing observes the stage after a panic, so the state it
            // leaves half-updated is never read.
            if let Err(payload) = catch_unwind(AssertUnwindSafe(move || stage.run())) {
                if R::FATAL_ON_PANIC {
                    panics.record_fatal_thread_death(&pool, &*payload);
                } else {
                    panics.record_thread_death(&pool, &*payload);
                }
            }
        })
        .expect("spawn stage");
    threads.push(handle);
}

/// Spawn a pool of `count` [`Runnable`] workers, each pinned to `cpus` (when
/// given) and named `{name}-{i}`, their panics recorded in `panics`.
/// `build(i)` constructs worker `i` — cloning shared handles, or moving a
/// per-worker resource out of a captured iterator.
pub(super) fn spawn_pool<R, F>(
    name: &str,
    cpus: Option<CpuSet>,
    count: usize,
    panics: &Arc<ThreadPanics>,
    threads: &mut Vec<JoinHandle<()>>,
    mut build: F,
) where
    R: Runnable,
    F: FnMut(usize) -> R,
{
    // A rate over the counter starts from a zero series, not a missing one.
    for kind in PanicKind::ALL {
        THREAD_PANICS.init_series(&panics.series_labels(name, kind));
    }
    for i in 0..count {
        let thread = format!("{name}-{i}");
        spawn_stage(name, thread, cpus, build(i), panics.clone(), threads);
    }
}

/// Join every handle, giving up after `timeout`.
pub(super) fn join_all_with_timeout(handles: Vec<JoinHandle<()>>, timeout: Duration) -> bool {
    if handles.is_empty() {
        return true;
    }
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        for h in handles {
            let _ = h.join();
        }
        let _ = done_tx.send(());
    });
    done_rx.recv_timeout(timeout).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stage that dies of a panic fails health and counts once, in its
    /// pool's `thread_death` series; its `request` series starts at zero.
    #[test]
    fn a_stage_dying_of_a_panic_is_recorded() {
        struct Dies;
        impl Runnable for Dies {
            fn run(self) {
                panic!("injected stage panic")
            }
        }
        let pool = "test-dying-stage";
        let panics = Arc::new(ThreadPanics::default());
        let mut threads = Vec::new();
        spawn_pool(pool, None, 1, &panics, &mut threads, |_| Dies);
        for thread in threads {
            thread.join().expect("the panic is caught");
        }
        assert!(panics.thread_died(), "health fails");
        let series = |kind| THREAD_PANICS.value(&panics.series_labels(pool, kind));
        assert_eq!(series(PanicKind::ThreadDeath), Some(1));
        assert_eq!(series(PanicKind::Request), Some(0));
    }

    /// A panic caught around a request counts in the `request` series and
    /// leaves health alone.
    #[test]
    fn a_request_panic_counts_without_failing_health() {
        let pool = "test-request-panic";
        let panics = ThreadPanics::default();
        panics.record_request_panic(pool, &"injected request panic");
        assert!(!panics.thread_died(), "health is not affected");
        let series = |kind| THREAD_PANICS.value(&panics.series_labels(pool, kind));
        assert_eq!(series(PanicKind::Request), Some(1));
        assert_eq!(series(PanicKind::ThreadDeath), None);
    }

    #[test]
    fn parses_cgroup_cpu_quotas_and_sizes_workers() {
        assert_eq!(parse_cgroup_v2_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("800000 100000\n"), Some(8));
        assert_eq!(parse_cgroup_v2_cpu_max("250000 100000\n"), Some(3));
        assert_eq!(parse_cgroup_v1_cpu_quota("-1\n", "100000\n"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("400000\n", "100000\n"), Some(4));

        let off = ServerArgs::default();
        assert_eq!(
            resolve_worker_counts(&off, 1, None, 32),
            ResolvedWorkerCounts {
                http_api_worker_num: 1,
                tokenizer_worker_num: 1,
                detokenizer_worker_num: 1,
            }
        );
        let mut explicit_http = ServerArgs::default();
        explicit_http.tsukinokan_sglang_rust_server_http_workers = 6;
        assert_eq!(resolve_worker_counts(&explicit_http, 1, None, 32).http_api_worker_num, 6);

        let mut auto = ServerArgs::default();
        auto.tsukinokan_sglang_rust_server_auto_workers = true;
        auto.num_accelerators = 4; // reserve 4 + 2 = 6 -> budget = 32 - 6 = 26
        assert_eq!(
            resolve_worker_counts(&auto, 1, None, 32),
            ResolvedWorkerCounts {
                http_api_worker_num: 16,
                tokenizer_worker_num: 8,
                detokenizer_worker_num: 4,
            }
        );
        assert_eq!(
            resolve_worker_counts(&auto, 1, Some(8), 32),
            ResolvedWorkerCounts {
                http_api_worker_num: 8,
                tokenizer_worker_num: 4,
                detokenizer_worker_num: 2,
            }
        );
        // Small 4-CPU / 4-GPU container must not oversubscribe HTTP workers.
        assert_eq!(
            resolve_worker_counts(&auto, 1, None, 4),
            ResolvedWorkerCounts {
                http_api_worker_num: 1,
                tokenizer_worker_num: 1,
                detokenizer_worker_num: 1,
            }
        );
    }
}
