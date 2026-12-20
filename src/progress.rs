//! The opt-in dedicated progress thread (feature `progress-thread`, #61).
//!
//! OpenSHMEM 1.3 §Execution Model ("Progress of OpenSHMEM Operations")
//! requires that peers can complete communication with a PE that is
//! computing and makes NO library calls. On a transport with one-sided
//! offload the NIC or kernel serves remote RMA without the target's help
//! (measured for UCX's one-host `sysv`/`posix` + `cma` selection, C1 in
//! `docs/CONFORMANCE.md`; expected, not measured, for UCX rc/dc). On a
//! transport without it (UCX `tcp`, where RMA is emulated over active
//! messages) the target's worker must
//! be progressed, and the crate's default build only does that inside
//! library calls — so a compute-bound target stalls its peers' `quiet`.
//!
//! This module closes that gap: one background thread per PE, spawned at
//! the end of [`crate::init::init`], that runs one progress burst of the
//! backend's [`ProgressSource`] every `OPENSHMEM_RS_PROGRESS_INTERVAL_US`
//! microseconds (default [`DEFAULT_INTERVAL_US`]; `0` = spin with
//! `yield_now`). It is stopped and joined at the start of
//! [`crate::init::finalize`]'s committed teardown, before any endpoint,
//! rkey, registration, counter or the worker itself is released.
//!
//! The two backends hand it different sources (#59 added libfabric):
//!
//! - **UCX**: a clone of the default worker's cross-thread handle; a
//!   burst is `ucp_worker_progress` until it reports no more work. At
//!   SINGLE/FUNNELED/SERIALIZED that is the Serialized-mode `MtWorker`;
//!   after `init_thread(MULTIPLE)` on a Multi grant it is ucx-rs
//!   `MultiWorker` ([`UcxProgress`]). The thread never enters a
//!   `ThreadMode::Single` worker: PRIVATE contexts' workers are progressed
//!   only by their creator, inside its calls.
//! - **libfabric**: libfabric-rs's `ProgressHandle` over the endpoint's
//!   RX counter; a burst is one `fi_cntr_read`, which runs the provider's
//!   progress engine for every endpoint bound to that counter. The handle
//!   exists only for a GRANTED `FI_THREAD_SAFE` domain. It never reads a
//!   CQ (a second CQ reader would consume the completions the application
//!   thread correlates). With a verified `OPENSHMEM_RS_FI_PROGRESS=auto`
//!   grant the thread is not started (the provider progresses on its own;
//!   see the libfabric backend's module docs).
//!
//! ## Why it is not the default
//!
//! Under this feature the UCX worker at SINGLE/FUNNELED/SERIALIZED runs
//! in `ThreadMode::Serialized` behind ucx-rs's `MtWorker` mutex instead
//! of the lock-free `ThreadMode::Single` `StWorker` handle: every
//! RMA/AMO/quiet takes that mutex, and the progress thread contends for
//! it every interval. (At MULTIPLE the worker is `ThreadMode::Multi`
//! with or without this feature; the thread then adds UCX's own lock
//! contention, not a crate mutex.) The
//! default build pays none of this. On libfabric the feature adds no crate
//! lock (see *Soundness*), but the provider's own `FI_THREAD_SAFE` locks
//! are then contended by the thread, and the thread costs CPU (about 1 %
//! of a core idle at the default interval, about half a core under load,
//! measured on `tcp;ofi_rxm`).
//!
//! ## Runtime switch
//!
//! `OPENSHMEM_RS_PROGRESS_THREAD=0` (or `off`/`false`/`no`) leaves the
//! thread unspawned in a feature build — the UCX worker stays Serialized
//! and locked, so this isolates the thread's own cost from the lock's.
//!
//! ## Soundness
//!
//! - **UCX**: the thread owns one clone of the default worker's
//!   cross-thread handle and touches nothing else: not the endpoints, not
//!   the rkeys, not the crate's state, never a context's worker. On the
//!   Serialized worker that is the transport's `MtWorker` (ucx-rs's
//!   audited `Send + Sync` Serialized-mode handle): every ucp call the
//!   backend makes already runs inside the worker's `with` closure, which
//!   under this feature holds the same mutex — so the thread's
//!   `ucp_worker_progress` and the application thread's operations are
//!   serialized, which is exactly what `ThreadMode::Serialized` requires.
//!   On the Multi worker (MULTIPLE) it is the `MultiWorker` (ucx-rs's
//!   audited `Send + Sync` handle, constructed only on a checked MULTI
//!   grant): concurrent `ucp_worker_progress` with the application
//!   threads' calls is what that grant permits, and no crate lock is
//!   involved.
//! - **libfabric**: the thread owns a `ProgressHandle` (libfabric-rs's one
//!   `Send` type, constructed only under a checked `FI_THREAD_SAFE` grant)
//!   and touches nothing else. The application thread's posts and CQ reads
//!   and the thread's `fi_cntr_read` are serialized INSIDE the provider,
//!   which is what `FI_THREAD_SAFE` promises (fi_domain(3)). The crate's
//!   own state (the inbox, the ledger, the read-fence set) is touched only
//!   by the one application thread inside the library (never by this
//!   thread), so the libfabric hot path takes no crate lock in this
//!   build either. The handle's counter is leaked for the process lifetime
//!   (as is the domain it lives on), which is what makes the handle
//!   `'static` for `std::thread::spawn`.
//!
//! The application-facing contract does not change in this build: this
//! progress thread is internal and does not raise the advertised level.
//! `shmem_init` stays FUNNELED (only the init thread calls the library);
//! `init_thread(SERIALIZED)` provides SERIALIZED on the same grant the
//! feature already requires (UCX Serialized worker, libfabric
//! `FI_THREAD_SAFE`), so another application thread may call while no
//! other application thread is inside the library; `init_thread(MULTIPLE)`
//! provides MULTIPLE exactly when it does without the feature (UCX: a
//! Multi grant). The progress thread is not one of those callers.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;
use std::time::Duration;

use crate::error::{Error, Result};

/// Runtime switch for a `progress-thread` build (`0`/`off`/`false`/`no`
/// disables the thread; anything else, or unset, enables it).
pub(crate) const ENV_ENABLE: &str = "OPENSHMEM_RS_PROGRESS_THREAD";
/// Progress interval in microseconds (`0` = spin with `yield_now`).
pub(crate) const ENV_INTERVAL_US: &str = "OPENSHMEM_RS_PROGRESS_INTERVAL_US";
/// The default progress interval: frequent enough that a compute-bound
/// target answers a peer's flush within ~0.1 ms, rare enough that the
/// thread's worker-lock acquisitions are negligible next to the
/// application's own.
pub(crate) const DEFAULT_INTERVAL_US: u64 = 100;
/// The largest accepted [`ENV_INTERVAL_US`] value (60 s). A longer one
/// would park the thread past `finalize`'s join for the whole interval —
/// and an unbounded `u64` cannot be represented by `Instant` at all —
/// so it is a usage error, not a silent cap (post-merge review of #62).
pub(crate) const MAX_INTERVAL_US: u64 = 60_000_000;

/// What the progress thread drives: one transport's cross-thread
/// progress handle (see the module docs for the two backends).
pub(crate) trait ProgressSource: Send + 'static {
    /// One progress burst: everything the transport has ready, then
    /// return (the thread parks for its interval afterwards).
    fn progress_burst(&self);
}

#[cfg(feature = "ucx")]
impl ProgressSource for ucx_sys::worker::MtWorker {
    fn progress_burst(&self) {
        // DRAIN, then park: one `progress()` call is one
        // `uct_worker_progress` round, so a burst of completions needs
        // them all before sleeping.
        while self.progress() {}
    }
}

/// `init_thread(MULTIPLE)` on a Multi grant (slice 25): the thread drives
/// the default worker through `MultiWorker::progress`, which takes no
/// crate lock (UCX takes its own worker lock inside each call). The
/// application threads' calls on the same worker are never blocked by
/// this thread for longer than one UCX call.
#[cfg(feature = "ucx")]
impl ProgressSource for ucx_sys::worker::MultiWorker {
    fn progress_burst(&self) {
        while self.progress() {}
    }
}

/// The UCX progress source the published default worker hands out: the
/// Serialized worker's `MtWorker` clone (SINGLE, FUNNELED, SERIALIZED,
/// and MULTIPLE without a Multi grant), or the `MultiWorker` clone
/// (MULTIPLE on a Multi grant). Never a Single worker: a
/// `progress-thread` init refuses to publish one, and PRIVATE context
/// workers are never handed to this thread.
#[cfg(feature = "ucx")]
#[derive(Debug)]
pub(crate) enum UcxProgress {
    /// The Serialized default worker's mutex-guarded handle.
    Serialized(ucx_sys::worker::MtWorker),
    /// The Multi default worker (no crate mutex).
    Multi(ucx_sys::worker::MultiWorker),
}

#[cfg(feature = "ucx")]
impl ProgressSource for UcxProgress {
    fn progress_burst(&self) {
        match self {
            Self::Serialized(worker) => worker.progress_burst(),
            Self::Multi(worker) => worker.progress_burst(),
        }
    }
}

#[cfg(feature = "libfabric")]
impl ProgressSource for libfabric_rs::ProgressHandle<'static> {
    fn progress_burst(&self) {
        // One `fi_cntr_read`: rxm's counter read runs the progress engine
        // of every endpoint bound to the counter. The value is only
        // informational (libfabric-rs docs).
        let _ = self.progress();
    }
}

/// The libfabric backend's source: the raw stack's `ProgressHandle`, or
/// at MULTIPLE the `SafeDomain` stack's `Sync` RX counter. The same one
/// `fi_cntr_read` per burst either way.
#[cfg(feature = "libfabric")]
impl ProgressSource for crate::transport::libfabric::FiProgress {
    fn progress_burst(&self) {
        self.progress();
    }
}

/// The thread configuration read from the environment at init.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Config {
    pub(crate) enabled: bool,
    pub(crate) interval: Duration,
}

impl Config {
    /// Parse [`ENV_ENABLE`] / [`ENV_INTERVAL_US`] values (as read from the
    /// environment; `None` = unset). An unparsable interval is an error
    /// rather than a silent default, so a typo cannot quietly change the
    /// progress behavior.
    pub(crate) fn parse(enable: Option<&str>, interval_us: Option<&str>) -> Result<Self> {
        let enabled = !matches!(
            enable
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        );
        let interval_us = match interval_us {
            None => DEFAULT_INTERVAL_US,
            Some(value) => value.trim().parse::<u64>().map_err(|_| {
                Error::Usage("OPENSHMEM_RS_PROGRESS_INTERVAL_US is not a non-negative integer")
            })?,
        };
        if interval_us > MAX_INTERVAL_US {
            return Err(Error::Usage(
                "OPENSHMEM_RS_PROGRESS_INTERVAL_US must be at most 60000000 (60 s)",
            ));
        }
        Ok(Self {
            enabled,
            interval: Duration::from_micros(interval_us),
        })
    }

    /// Read the configuration from the process environment.
    pub(crate) fn from_env() -> Result<Self> {
        let enable = std::env::var(ENV_ENABLE).ok();
        let interval = std::env::var(ENV_INTERVAL_US).ok();
        Self::parse(enable.as_deref(), interval.as_deref())
    }
}

/// The wakeable stop signal: the progress loop parks on the condvar for
/// its interval and [`ProgressThread::stop`] wakes it, so teardown never
/// waits out the remaining interval (post-merge review of #62).
#[derive(Debug)]
struct StopSignal {
    flag: std::sync::atomic::AtomicBool,
    lock: std::sync::Mutex<()>,
    wake: std::sync::Condvar,
}

/// The live progress thread's stop signal, published for the one
/// off-thread stopper that exists: the `shmem_global_exit` event handler
/// (PMIx's progress thread), which must not touch the lifecycle mutex
/// the application thread may hold. Published at spawn, cleared at
/// `stop`/drop (both on the owning thread). `request_stop` does not
/// join — the handler's `exit(3)` follows immediately.
static LIVE_STOP_SIGNAL: std::sync::OnceLock<std::sync::Mutex<Option<Arc<StopSignal>>>> =
    std::sync::OnceLock::new();

fn live_stop_signal() -> &'static std::sync::Mutex<Option<Arc<StopSignal>>> {
    LIVE_STOP_SIGNAL.get_or_init(|| std::sync::Mutex::new(None))
}

/// Ask the progress thread to stop WITHOUT joining it (for the exit
/// event handler, which runs on PMIx's progress thread and exits the
/// process right after; the pass-2 review of #65 forbids taking the
/// lifecycle mutex from there). A no-op when no progress thread is
/// running.
pub(crate) fn request_stop_from_event_thread() {
    if let Ok(guard) = live_stop_signal().lock() {
        if let Some(signal) = guard.as_ref() {
            signal.flag.store(true, Ordering::Release);
            signal.wake.notify_all();
        }
    }
}

/// A running progress thread; stopped and joined by [`Self::stop`] or on
/// drop.
#[derive(Debug)]
pub(crate) struct ProgressThread {
    stop: Arc<StopSignal>,
    handle: Option<JoinHandle<()>>,
}

impl ProgressThread {
    /// Spawn the thread over `source` (the backend's cross-thread
    /// progress handle; the thread holds it until joined).
    pub(crate) fn spawn<S: ProgressSource>(source: S, interval: Duration) -> Result<Self> {
        let stop = Arc::new(StopSignal {
            flag: std::sync::atomic::AtomicBool::new(false),
            lock: std::sync::Mutex::new(()),
            wake: std::sync::Condvar::new(),
        });
        // Publish the stop signal for the exit-event handler (see
        // [`request_stop_from_event_thread`]). Best-effort: a poisoned
        // guard means the process is on fire anyway.
        if let Ok(mut published) = live_stop_signal().lock() {
            *published = Some(Arc::clone(&stop));
        }
        let signal = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("openshmem-progress".into())
            .spawn(move || {
                // A panic must not kill the thread silently: the feature
                // is load-bearing for 1.3 passive progress, and a dead
                // progress thread is a silent conformance failure — so
                // contain the unwind and abort the process loudly
                // (post-merge review of #62). (`source` is not UnwindSafe
                // by construction; the thread owns it exclusively and the
                // process aborts before any observer could see a torn
                // state.)
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    loop {
                        if signal.flag.load(Ordering::Acquire) {
                            break;
                        }
                        source.progress_burst();
                        if signal.flag.load(Ordering::Acquire) {
                            break;
                        }
                        if interval.is_zero() {
                            std::thread::yield_now();
                        } else {
                            // `wait_timeout` (not `thread::sleep`): the
                            // stop signal wakes the sleeper, and the park
                            // cannot panic on an interval that overflows
                            // `Instant` (the config bounds it anyway).
                            let guard = signal.lock.lock().unwrap_or_else(|e| e.into_inner());
                            let _ = signal
                                .wake
                                .wait_timeout(guard, interval)
                                .unwrap_or_else(|e| e.into_inner());
                        }
                    }
                }));
                if result.is_err() {
                    // `abort` (unlike `exit`) does not flush stdio
                    // buffers — deliberate: the library is in an
                    // unknown state, and the message above is already
                    // on stderr (unbuffered).
                    eprintln!("openshmem: the progress thread panicked; aborting the process");
                    std::process::abort();
                }
                // `source` (the progress handle) drops HERE, on this
                // thread, before `join` returns — so the transport's
                // teardown never races the thread's last reference.
                drop(source);
            })
            .map_err(|_| Error::Internal("could not spawn the progress thread"))?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }

    /// Signal the thread, wake it out of a park, and wait for it to
    /// exit. Idempotent.
    pub(crate) fn stop(&mut self) {
        self.stop.flag.store(true, Ordering::Release);
        // Wake a parked sleeper so the join does not wait out the
        // interval, and retire the published signal (the thread is no
        // longer stoppable off-thread from here on).
        self.stop.wake.notify_all();
        if let Ok(mut published) = live_stop_signal().lock() {
            *published = None;
        }
        if let Some(handle) = self.handle.take() {
            // The loop body is `catch_unwind`-contained and aborts the
            // process on panic, so the join cannot observe an unwind.
            let _ = handle.join();
        }
    }
}

impl Drop for ProgressThread {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::Transport;
    use std::time::Instant;

    #[test]
    fn config_defaults_to_enabled_with_the_default_interval() {
        let config = Config::parse(None, None).expect("defaults parse");
        assert!(config.enabled);
        assert_eq!(config.interval, Duration::from_micros(DEFAULT_INTERVAL_US));
    }

    #[test]
    fn config_switch_and_interval_parse() {
        for off in ["0", "off", "FALSE", " no "] {
            assert!(
                !Config::parse(Some(off), None).expect("parse").enabled,
                "{off}"
            );
        }
        for on in ["1", "on", "yes", ""] {
            assert!(
                Config::parse(Some(on), None).expect("parse").enabled,
                "{on}"
            );
        }
        assert_eq!(
            Config::parse(None, Some("0")).expect("parse").interval,
            Duration::ZERO
        );
        assert_eq!(
            Config::parse(None, Some(" 250 ")).expect("parse").interval,
            Duration::from_micros(250)
        );
        assert!(Config::parse(None, Some("fast")).is_err());
        assert!(Config::parse(None, Some("-5")).is_err());
        // The park bound (post-merge review of #62): an interval larger
        // than MAX_INTERVAL_US is a usage error, not a silent cap.
        assert!(Config::parse(None, Some(&(MAX_INTERVAL_US + 1).to_string())).is_err());
        assert!(Config::parse(None, Some(&MAX_INTERVAL_US.to_string())).is_ok());
    }

    /// A live progress source of the selected backend, plus the transport
    /// that owns it (kept alive for the test).
    #[cfg(feature = "ucx")]
    fn live_source() -> (impl Sized, impl ProgressSource) {
        let transport =
            crate::transport::ucx::UcxTransport::new(1).expect("UCX context and worker");
        let source = transport.progress_handle();
        (transport, source)
    }

    /// The libfabric source: the `FI_THREAD_SAFE` progress handle over
    /// the transport's (leaked) RX counter.
    #[cfg(feature = "libfabric")]
    fn live_source() -> (impl Sized, impl ProgressSource) {
        let transport = crate::transport::libfabric::FiTransport::new(1).expect("libfabric stack");
        let source = transport
            .progress_handle()
            .expect("tcp;ofi_rxm grants FI_THREAD_SAFE, so the handle exists");
        (transport, source)
    }

    /// `stop` wakes a parked sleeper: with a 60 s interval the join must
    /// return in milliseconds, not wait out the park (post-merge review
    /// of #62).
    #[test]
    fn stop_wakes_a_parked_sleeper() {
        let (_transport, source) = live_source();
        let mut thread =
            ProgressThread::spawn(source, Duration::from_secs(MAX_INTERVAL_US / 1_000_000))
                .expect("spawn");
        std::thread::sleep(Duration::from_millis(50));
        let started = Instant::now();
        thread.stop();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "join waited out the park: {:?}",
            started.elapsed()
        );
        assert!(thread.handle.is_none());
    }

    /// Spawn over a real progress source (a Serialized worker, or a
    /// libfabric progress handle), let it progress, then stop: the join
    /// returns (the loop observes the flag) and a second stop is a no-op.
    #[test]
    fn spawns_progresses_and_joins() {
        let (_transport, source) = live_source();
        let mut thread = ProgressThread::spawn(source, Duration::from_micros(10)).expect("spawn");
        std::thread::sleep(Duration::from_millis(20));
        thread.stop();
        assert!(thread.handle.is_none());
        thread.stop();
    }
}
