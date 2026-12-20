//! Thread levels and the default-context identity (OpenSHMEM 1.4, #140).
//!
//! `shmem_init` provides [`ThreadLevel::Funneled`] (decision D1). The
//! no-ctx put/get path does not load the level, does not take a lock,
//! and does not look up the context registry: the level lives in
//! [`PROVIDED`], written once at init and read only by
//! [`crate::init::query_thread`].
//!
//! `init_thread(SERIALIZED)` provides [`ThreadLevel::Serialized`] when
//! the transport's grant supports it: on UCX a Serialized (or Multi)
//! worker, on libfabric a `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE`
//! domain. Otherwise it provides [`ThreadLevel::Funneled`] and init
//! still succeeds. [`ThreadLevel::Multiple`] is provided by
//! `init_thread(MULTIPLE)` on UCX when UCX grants the default worker
//! `ThreadMode::Multi` (a UCX built with `--enable-mt`; slice 25): the
//! default context is then a ucx-rs `MultiWorker`, with no crate mutex;
//! and on libfabric when the domain grant is `FI_THREAD_SAFE` (slice
//! 26): the default context is then built on libfabric-rs's `SafeDomain`
//! handles, with no crate mutex. Otherwise (a non-MT UCX, a libfabric
//! grant that is not SAFE) a MULTIPLE request gets the
//! SERIALIZED-or-FUNNELED answer. Each backend reduces its grant to a
//! ceiling, and one
//! function, [`ThreadLevel::granted`], turns request plus ceiling into
//! the provided level for both. The worker mode and the threading hint
//! are chosen in `src/transport/{ucx,libfabric}.rs`, not here. The
//! no-ctx path does not load the level.
//!
//! Communication contexts live in `crate::ctx` (the default context is
//! the process transport the hot snapshot publishes; non-default
//! contexts are in that module's registry). This module only decides
//! and records the level their worker or endpoint mode is read from.

use std::sync::atomic::{AtomicI32, Ordering};

use crate::error::{Error, Result};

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
    /// Any thread may call, but not concurrently. Provided by
    /// `init_thread(SERIALIZED)` when the transport grant supports it
    /// (UCX: a Serialized worker; libfabric: a `FI_THREAD_DOMAIN` or
    /// `FI_THREAD_SAFE` domain). Not by `shmem_init`.
    Serialized = 2,
    /// Concurrent calls. Provided by `init_thread(MULTIPLE)` when the
    /// transport's grant implements it without a crate mutex (UCX: a
    /// `ThreadMode::Multi` worker, slice 25; libfabric: a granted
    /// `FI_THREAD_SAFE`, the `SafeDomain` stack, slice 26). Not by
    /// `shmem_init`.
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

    /// The level provided for this request when the transport's grant
    /// supports at most `ceiling`.
    ///
    /// The one provided-level decision, shared by both backends'
    /// `Transport::provided_thread_level`. Each backend reduces its
    /// grant to `ceiling`: [`Self::Serialized`] when the grant serializes
    /// non-concurrent calls from any thread (UCX Serialized or Multi
    /// worker; libfabric `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE`), else
    /// [`Self::Funneled`].
    ///
    /// `SINGLE` and `FUNNELED` are provided as requested; the grant never
    /// raises them (`shmem_init` stays FUNNELED, D1). `SERIALIZED`
    /// provides `SERIALIZED` when `ceiling` reaches it, else `FUNNELED`,
    /// and is never raised to `MULTIPLE`. `MULTIPLE` is provided only on
    /// a [`Self::Multiple`] ceiling, which a backend reports only for a
    /// grant that implements MULTIPLE without a crate mutex (UCX: a
    /// worker UCX granted `ThreadMode::Multi`, published as ucx-rs
    /// `MultiWorker`, slice 25; libfabric: the `SafeDomain` stack on a
    /// granted `FI_THREAD_SAFE`, slice 26). Below that, a `MULTIPLE`
    /// request gets the `SERIALIZED`-or-`FUNNELED` answer. Init does not
    /// fail on a low ceiling.
    pub(crate) const fn granted(self, ceiling: Self) -> Self {
        match self {
            Self::Single => Self::Single,
            Self::Funneled => Self::Funneled,
            Self::Serialized => match ceiling {
                Self::Serialized | Self::Multiple => Self::Serialized,
                Self::Single | Self::Funneled => Self::Funneled,
            },
            Self::Multiple => match ceiling {
                Self::Multiple => Self::Multiple,
                Self::Serialized => Self::Serialized,
                Self::Single | Self::Funneled => Self::Funneled,
            },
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
    fn granted_follows_the_ceiling_and_multiple_needs_a_multiple_ceiling() {
        // The one decision both backends call. A mutant that returns the
        // request fails the FUNNELED-ceiling rows; one that raises
        // FUNNELED on a SERIALIZED ceiling fails the D1 rows; one that
        // grants MULTIPLE on a SERIALIZED ceiling (a mutex is not
        // MULTIPLE) fails the SERIALIZED-ceiling row. The backend
        // ceilings are `default_worker_is_stworker_and_serialized_follows_the_request`
        // and `multiple_request_publishes_multiworker_when_ucx_grants_multi`
        // (UCX) and `thread_ceiling_is_serialized_for_domain_or_safe_only`
        // plus `multiple_on_a_safe_grant_publishes_the_safe_domain_stack`
        // (libfabric).
        use ThreadLevel::{Funneled, Multiple, Serialized, Single};
        for ceiling in [Single, Funneled, Serialized, Multiple] {
            assert_eq!(Single.granted(ceiling), Single, "{ceiling:?}");
            assert_eq!(Funneled.granted(ceiling), Funneled, "{ceiling:?}");
            assert_ne!(Serialized.granted(ceiling), Multiple, "{ceiling:?}");
        }
        for ceiling in [Single, Funneled] {
            assert_eq!(Serialized.granted(ceiling), Funneled, "{ceiling:?}");
            assert_eq!(Multiple.granted(ceiling), Funneled, "{ceiling:?}");
        }
        for ceiling in [Serialized, Multiple] {
            assert_eq!(Serialized.granted(ceiling), Serialized, "{ceiling:?}");
        }
        assert_eq!(Multiple.granted(Serialized), Serialized);
        assert_eq!(Multiple.granted(Multiple), Multiple);
    }

    #[test]
    fn provided_is_unset_before_init() {
        assert!(!crate::init::is_initialized());
        assert_eq!(PROVIDED.load(Ordering::Acquire), UNSET);
        assert!(matches!(load_provided(), Err(Error::Internal(_))));
    }
}
