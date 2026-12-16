//! Thread levels and the default-context identity (OpenSHMEM 1.4, #140).
//!
//! `shmem_init` provides [`ThreadLevel::Funneled`] (decision D1). The
//! no-ctx put/get path does not load the level, does not take a lock,
//! and does not look up the context registry: the level lives in
//! [`PROVIDED`], written once at init and read only by
//! [`crate::init::query_thread`].
//!
//! `init_thread(SERIALIZED)` on libfabric provides
//! [`ThreadLevel::Serialized`] when the domain grant is
//! `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` (slice 15). On UCX it still
//! provides [`ThreadLevel::Funneled`] until slice 14
//! ([`ThreadLevel::provide`]; `WORKER_THREAD_MODE` is that slice's).
//! [`ThreadLevel::Multiple`] is never advertised here: libfabric reports
//! the SERIALIZED answer above, UCX reports FUNNELED, until slice 26.
//!
//! The context registry holds exactly one context, the default, whose
//! resources are the process transport already owned by `ShmemState`.
//! It is not a second worker and it is not leaked: it drops with
//! `ShmemState` at finalize. The existing `HotContext` leak is unchanged.
//! [`ctx_create`] returns a recoverable error until slices 16 and 17.
//! `shmem_ctx_create` and `SHMEM_CTX_DEFAULT` are not exported here.

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use crate::error::{Error, Result};
use crate::transport::Backend;

/// `SHMEM_THREAD_*` in spec order.
///
/// 1.4 leaves the integer values implementation-defined. v1.6 requires
/// `SINGLE < FUNNELED < SERIALIZED < MULTIPLE`. These are 0, 1, 2, 3,
/// the values `include/shmem.h` publishes, so `provided >= SHMEM_THREAD_SERIALIZED`
/// means what users already write.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ThreadLevel {
    /// Not multithreaded. Provided only by `init_thread(SINGLE)`.
    Single = 0,
    /// Other threads may exist. Only the thread that called `init` or
    /// `init_thread` may call the library. Provided by `shmem_init` and
    /// by `init_thread(FUNNELED)`.
    Funneled = 1,
    /// Any thread may call, but not concurrently. Libfabric provides this
    /// when the domain grant is `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE`.
    /// UCX still does not (slice 14): the worker is `ThreadMode::Single`.
    Serialized = 2,
    /// Concurrent calls. Not provided. Slice 26 wires it.
    Multiple = 3,
}

impl ThreadLevel {
    /// The four spec values, or `None` for anything else.
    pub fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Single),
            1 => Some(Self::Funneled),
            2 => Some(Self::Serialized),
            3 => Some(Self::Multiple),
            _ => None,
        }
    }

    pub const fn as_raw(self) -> i32 {
        self as i32
    }

    /// Stable name for debug lines and tests. Not a hot-path call.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "SINGLE",
            Self::Funneled => "FUNNELED",
            Self::Serialized => "SERIALIZED",
            Self::Multiple => "MULTIPLE",
        }
    }

    /// The level a backend that did not answer the grant provides.
    ///
    /// `SINGLE` and `FUNNELED` are provided as requested. `SERIALIZED`
    /// and `MULTIPLE` fall to `FUNNELED`: the UCX worker is still
    /// `ThreadMode::Single` (slice 14 raises that). The libfabric
    /// backend does not use this; it reports its domain grant through
    /// [`set_construction_provided`]. The call still succeeds either
    /// way: the spec's return code is 0, and the caller reads
    /// `*provided`.
    pub const fn provide(self) -> Self {
        match self {
            Self::Single => Self::Single,
            Self::Funneled | Self::Serialized | Self::Multiple => Self::Funneled,
        }
    }
}

/// Unset: before init, after a committed finalize, and on every failed init.
const UNSET: i32 = -1;

/// The level the last successful init provided.
///
/// Written with `Release` immediately before the hot snapshot is
/// published, cleared only when finalize will not restore that snapshot.
/// The no-ctx put/get/AMO path does not load this. It is not part of
/// the leaked `HotContext`.
static PROVIDED: AtomicI32 = AtomicI32::new(UNSET);

pub(crate) fn store_provided(level: ThreadLevel) {
    PROVIDED.store(level.as_raw(), Ordering::Release);
}

pub(crate) fn clear_provided() {
    PROVIDED.store(UNSET, Ordering::Release);
}

/// The level stored by the last successful init.
///
/// The caller must already have observed a published snapshot
/// (`is_initialized`): the store happens-before that publication.
pub(crate) fn load_provided() -> Result<ThreadLevel> {
    match ThreadLevel::from_raw(PROVIDED.load(Ordering::Acquire)) {
        Some(level) => Ok(level),
        None => Err(Error::Internal(
            "initialized without a provided thread level",
        )),
    }
}

/// The level [`crate::init`] asked the backend to build for.
///
/// Written by [`arm_construction`] on the init thread, under the
/// lifecycle mutex, before `Backend::new`. The libfabric backend reads
/// it while negotiating `fi_getinfo`. The no-ctx path does not load it.
static CONSTRUCTION_REQUEST: AtomicI32 = AtomicI32::new(UNSET);

/// The level the backend actually supports for that request.
///
/// The libfabric backend stores it after the grant check. UCX does not
/// (slice 14), so [`take_construction_provided`] returns `None` and init
/// uses [`ThreadLevel::provide`].
static CONSTRUCTION_PROVIDED: AtomicI32 = AtomicI32::new(UNSET);

/// Record `requested` for the backend `new` is about to run, and clear
/// any provided level a previous attempt stored.
pub(crate) fn arm_construction(requested: ThreadLevel) {
    CONSTRUCTION_REQUEST.store(requested.as_raw(), Ordering::Relaxed);
    CONSTRUCTION_PROVIDED.store(UNSET, Ordering::Relaxed);
}

/// The request [`arm_construction`] stored, if one is armed.
///
/// The libfabric backend reads this. Unused on the UCX build until
/// slice 14 (that slice's worker-mode switch).
#[cfg_attr(not(feature = "libfabric"), allow(dead_code))]
pub(crate) fn construction_request() -> Option<ThreadLevel> {
    ThreadLevel::from_raw(CONSTRUCTION_REQUEST.load(Ordering::Relaxed))
}

/// The backend's answer. Called from libfabric `Backend::new` on the
/// init thread. Unused on the UCX build until slice 14.
#[cfg_attr(not(feature = "libfabric"), allow(dead_code))]
pub(crate) fn set_construction_provided(level: ThreadLevel) {
    CONSTRUCTION_PROVIDED.store(level.as_raw(), Ordering::Relaxed);
}

/// Take the backend's answer and disarm. `None` when the backend did
/// not store one (the UCX build, until slice 14).
pub(crate) fn take_construction_provided() -> Option<ThreadLevel> {
    // Load then store, not `swap`: amo_guard rejects an atomic RMW
    // outside its allowlist, and this is a process-private init
    // handshake, not symmetric memory.
    let raw = CONSTRUCTION_PROVIDED.load(Ordering::Relaxed);
    CONSTRUCTION_PROVIDED.store(UNSET, Ordering::Relaxed);
    CONSTRUCTION_REQUEST.store(UNSET, Ordering::Relaxed);
    ThreadLevel::from_raw(raw)
}

/// Opaque handle. Index 0, generation 1 is the default context.
///
/// A generation lets a later slice reject a destroyed handle. This
/// slice never hands a handle out: [`ctx_create`] fails, and
/// `SHMEM_CTX_DEFAULT` is not defined here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CtxHandle {
    index: u32,
    generation: u32,
}

/// The process's contexts. Exactly one, the default, until slices 16/17.
///
/// Lives in `ShmemState` and drops with it. It does not join the
/// `HotContext` leak. The no-ctx path does not look it up.
pub(crate) struct CtxRegistry {
    /// How many contexts this slice's registry can hold. Slices 16/17
    /// replace the single slot; they must not leak the extras.
    default: DefaultContext,
}

struct DefaultContext {
    generation: u32,
    /// The process transport. Same allocation `ShmemState` and the hot
    /// snapshot hold — not a second worker.
    transport: Arc<Backend>,
}

impl CtxRegistry {
    /// This slice holds exactly one context.
    pub(crate) const LEN: usize = 1;

    #[allow(clippy::arc_with_non_send_sync)]
    pub(crate) fn with_default(transport: Arc<Backend>) -> Self {
        Self {
            default: DefaultContext {
                generation: 1,
                transport,
            },
        }
    }

    /// The default context's resources are `transport` (pointer identity,
    /// not a clone of the worker).
    pub(crate) fn shares_transport(&self, transport: &Arc<Backend>) -> bool {
        Arc::ptr_eq(&self.default.transport, transport) && self.default.generation == 1
    }
}

/// Create a communication context.
///
/// Not implemented until slices 16 and 17. The error is recoverable:
/// the library is left as it was, the call may be retried, and this
/// function does not abort. Slice 18's C shim must map the error to a
/// nonzero `shmem_ctx_create` return and must not take the fatal path
/// (v1.4 `shmem_ctx_create.tex`: a failed create is not an error).
/// Unknown option bits fail the same way; a later slice must not ignore
/// a bit it does not recognize.
pub fn ctx_create(options: i64) -> Result<CtxHandle> {
    let _ = options;
    Err(Error::Usage(
        "shmem_ctx_create is not implemented; slices 16 and 17 add contexts (the library is unchanged)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_levels_are_zero_through_three_in_spec_order() {
        assert_eq!(ThreadLevel::Single.as_raw(), 0);
        assert_eq!(ThreadLevel::Funneled.as_raw(), 1);
        assert_eq!(ThreadLevel::Serialized.as_raw(), 2);
        assert_eq!(ThreadLevel::Multiple.as_raw(), 3);
        assert!(ThreadLevel::Single < ThreadLevel::Funneled);
        assert!(ThreadLevel::Funneled < ThreadLevel::Serialized);
        assert!(ThreadLevel::Serialized < ThreadLevel::Multiple);
        for raw in 0..4 {
            let level = ThreadLevel::from_raw(raw).unwrap();
            assert_eq!(level.as_raw(), raw);
        }
        assert_eq!(ThreadLevel::from_raw(-1), None);
        assert_eq!(ThreadLevel::from_raw(4), None);
    }

    #[test]
    fn serialized_and_multiple_provide_funneled() {
        // UCX fallback: this function does not see a libfabric grant.
        // A mutant that returns the requested level fails here. The
        // libfabric grant check is `provided_thread_level` in
        // transport/libfabric.rs.
        assert_eq!(ThreadLevel::Single.provide(), ThreadLevel::Single);
        assert_eq!(ThreadLevel::Funneled.provide(), ThreadLevel::Funneled);
        assert_eq!(ThreadLevel::Serialized.provide(), ThreadLevel::Funneled);
        assert_eq!(ThreadLevel::Multiple.provide(), ThreadLevel::Funneled);
        assert_eq!(CtxRegistry::LEN, 1);
    }

    #[test]
    fn construction_channel_is_armed_then_taken() {
        arm_construction(ThreadLevel::Serialized);
        assert_eq!(construction_request(), Some(ThreadLevel::Serialized));
        assert_eq!(take_construction_provided(), None);
        assert_eq!(construction_request(), None);
        arm_construction(ThreadLevel::Multiple);
        set_construction_provided(ThreadLevel::Serialized);
        assert_eq!(take_construction_provided(), Some(ThreadLevel::Serialized));
        assert_eq!(construction_request(), None);
        assert_eq!(take_construction_provided(), None);
    }

    #[test]
    fn ctx_create_is_recoverable_and_does_not_init() {
        for options in [0, 1, 2, 4, 0x100] {
            let error = ctx_create(options).unwrap_err();
            assert!(
                matches!(error, Error::Usage(_)),
                "options {options}: {error:?}"
            );
            assert!(!error.is_communication_failure());
        }
        assert!(!crate::init::is_initialized());
        assert_eq!(PROVIDED.load(Ordering::Acquire), UNSET);
    }
}
