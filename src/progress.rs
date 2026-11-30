//! The opt-in dedicated progress thread (feature `progress-thread`, #61).
//!
//! OpenSHMEM 1.3 §Execution Model ("Progress of OpenSHMEM Operations")
//! requires that peers can complete communication with a PE that is
//! computing and makes NO library calls. On a transport with hardware
//! one-sided offload (UCX sm/cma, rc/dc) the NIC/kernel serves remote
//! RMA without the target's help. On a transport without it (UCX `tcp`,
//! where RMA is emulated over active messages) the target's worker must
//! be progressed, and the crate's default build only does that inside
//! library calls — so a compute-bound target stalls its peers' `quiet`.
//!
//! This module closes that gap: one background thread per PE, spawned at
//! the end of [`crate::init::init`], that calls the worker's `progress()`
//! every `OPENSHMEM_RS_PROGRESS_INTERVAL_US` microseconds (default
//! [`DEFAULT_INTERVAL_US`]; `0` = spin with `yield_now`). It is stopped
//! and joined at the start of [`crate::init::finalize`]'s committed
//! teardown, before any endpoint, rkey, registration, or the worker
//! itself is released.
//!
//! ## Why it is not the default
//!
//! Under this feature the UCX worker runs in `ThreadMode::Serialized`
//! behind ucx-rs's `MtWorker` mutex instead of the lock-free
//! `ThreadMode::Single` `StWorker` handle: every RMA/AMO/quiet takes that
//! mutex, and the progress thread contends for it every interval. The
//! default build pays none of this.
//!
//! ## Runtime switch
//!
//! `OPENSHMEM_RS_PROGRESS_THREAD=0` (or `off`/`false`/`no`) leaves the
//! thread unspawned in a feature build — the worker stays Serialized and
//! locked, so this isolates the thread's own cost from the lock's.
//!
//! ## Soundness
//!
//! The thread owns one clone of the transport's `MtWorker` (ucx-rs's
//! audited `Send + Sync` Serialized-mode handle) and touches nothing else:
//! not the endpoints, not the rkeys, not the crate's state. Every ucp call
//! the backend makes already runs inside the worker's `with` closure,
//! which under this feature holds the same mutex — so the thread's
//! `ucp_worker_progress` and the application thread's operations are
//! serialized, which is exactly what `ThreadMode::Serialized` requires.
//! The application-facing contract (SHMEM_THREAD_SINGLE: one application
//! thread per PE) is unchanged.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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

/// A running progress thread; stopped and joined by [`Self::stop`] or on
/// drop.
#[derive(Debug)]
pub(crate) struct ProgressThread {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ProgressThread {
    /// Spawn the thread over `worker` (a clone of the transport's
    /// Serialized-mode `MtWorker`; the thread holds it until joined).
    pub(crate) fn spawn(worker: ucx_sys::worker::MtWorker, interval: Duration) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("openshmem-progress".into())
            .spawn(move || {
                while !flag.load(Ordering::Acquire) {
                    worker.progress();
                    if interval.is_zero() {
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep(interval);
                    }
                }
                // `worker` (the MtWorker clone) drops HERE, on this
                // thread, before `join` returns — so the transport's
                // teardown never races the thread's last reference.
            })
            .map_err(|_| Error::Internal("could not spawn the progress thread"))?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }

    /// Signal the thread and wait for it to exit. Idempotent.
    pub(crate) fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            // A panic inside `progress()` would already have aborted the
            // loop; there is nothing to recover at teardown either way.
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
    }

    /// Spawn over a real Serialized worker, let it progress, then stop:
    /// the join returns (the loop observes the flag) and a second stop
    /// is a no-op.
    #[test]
    fn spawns_progresses_and_joins() {
        let transport =
            crate::transport::ucx::UcxTransport::new(1).expect("UCX context and worker");
        let mut thread =
            ProgressThread::spawn(transport.progress_handle(), Duration::from_micros(10))
                .expect("spawn");
        std::thread::sleep(Duration::from_millis(20));
        thread.stop();
        assert!(thread.handle.is_none());
        thread.stop();
    }
}
