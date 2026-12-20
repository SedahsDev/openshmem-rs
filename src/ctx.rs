//! OpenSHMEM 1.4 communication contexts: options, handles, and the
//! registry of non-default contexts (§shmem_ctx_create,
//! §shmem_ctx_destroy; slice 16 of #126).
//!
//! ## The default context is not in here
//!
//! The default context is the process transport, peer table, and nbi
//! count the hot snapshot already publishes ([`crate::init`]). A
//! [`CtxHandle::DEFAULT`] passed to a context entry point routes to the
//! no-ctx function (`crate::rma::putmem`, `quiet`, ...). The no-ctx entry
//! points themselves do not load this module's registry, do not load the
//! thread level, and take no lock (decision D1).
//!
//! ## Non-default contexts
//!
//! A context is a transport `Ctx` (UCX: its own worker on the process
//! `ucp_context`, endpoints to each peer's default worker created on
//! first touch; libfabric: its own endpoint, CQs and counters on the
//! process domain, bound to the shared address vector, connecting to
//! each peer's default endpoint on first touch), plus
//! the options it was created with and its creator thread. The objects
//! live in a fixed table of [`MAX_CONTEXTS`] slots. A handle is a slot
//! index plus a generation, so a handle kept past its `ctx_destroy`
//! (or past `finalize`) fails with [`Error::Usage`] instead of reaching
//! a reused slot.
//!
//! - Create and destroy take the lifecycle `STATE` mutex only to claim
//!   or release a slot. `ctx_destroy` releases the mutex before its
//!   implicit quiet waits.
//! - A data-plane call on a context is one `Acquire` load of its slot,
//!   a generation compare, and (for a context whose worker is
//!   single-threaded) a creator-thread compare. No lock.
//! - `finalize` destroys every context still in the table, PRIVATE
//!   leftovers included (§shmem_finalize makes those UB; they are
//!   destroyed anyway so finalize leaks no worker).
//!
//! ## Options → thread mode
//!
//! | options | library level | worker |
//! |---|---|---|
//! | `PRIVATE` (with or without `SERIALIZED`) | any | Single, creator thread only |
//! | `SERIALIZED` | any | Serialized |
//! | none (shareable) | SINGLE / FUNNELED | Single (the init thread is the only caller) |
//! | none (shareable) | SERIALIZED | Serialized |
//! | none (shareable) | MULTIPLE | Multi (UCX: its own `MultiWorker`, `Shareable` state, slice 25; libfabric: a `Shareable` lane on `SafeDomain` handles, slice 26) |
//!
//! Only a backend whose grant supports it provides MULTIPLE (UCX on a
//! `ThreadMode::Multi` grant, libfabric on a `FI_THREAD_SAFE` domain
//! grant), so only there does a row map to Multi. On libfabric's
//! `SafeDomain` stack a `SHMEM_CTX_SERIALIZED` context (Serialized) is
//! built as the same `Shareable` lane as a Multi one; on UCX it stays a
//! Serialized worker. `NOSTORE` is recorded and changes
//! nothing: neither transport puts a CPU store fence inside quiet or
//! fence, so there is nothing for it to relax. An unknown option bit is
//! a recoverable [`Error::Usage`]: a future spec bit must not be
//! silently ignored.
//!
//! ## Soundness of the table
//!
//! The slots are `AtomicPtr`s, which are `Sync` whatever the transport
//! `Ctx` inside is (UCX's is `!Send + !Sync`: a `OnceCell` endpoint table
//! and, for Single contexts, a master-thread-only worker). The
//! dereference is sound under the same consumer-boundary contract
//! `ShmemState` asserts, made checkable where it can be:
//!
//! - a context with a Single worker is entered only from its creator
//!   thread. [`with_ctx`] compares the calling thread with the
//!   creator and returns [`Error::Usage`] otherwise, so safe Rust on
//!   another thread cannot reach that worker;
//! - a Serialized context may be entered from any thread, never two at
//!   once (`SHMEM_CTX_SERIALIZED` and `SHMEM_THREAD_SERIALIZED` are the
//!   program's promise of exactly that);
//! - a Multi context (a shareable context at MULTIPLE) may be entered
//!   from several threads at once: on UCX its worker was granted
//!   `ThreadMode::Multi` (ucx-rs `MultiWorker`, no crate mutex), on
//!   libfabric it is a lane on `Send + Sync` `SafeDomain` handles, and on
//!   both its bookkeeping is the `Shareable` state model (atomics,
//!   `OnceLock`, libfabric's per-epoch completion ledger);
//! - destroying a context while another thread is still inside a call
//!   on it is the program's error (§shmem_ctx_destroy: "It is the user's
//!   responsibility to ensure that the context is not used after it has
//!   been destroyed"). Destroy frees the object; it is not leaked.

// Public since slice 18 (#145): `CtxHandle`, `ctx_create`, `ctx_destroy`
// (and `rma::ctx_quiet` / `rma::ctx_fence`) are what the C shim
// `openshmem-c/src/ctx.rs` calls. The context RMA entries in `crate::rma`
// are public since slice 19 (#146) and the context AMOs (`rma::ctx_atomic_*`)
// since slice 20 (#147, `openshmem-c/src/amo/ctx.rs`). The stored creation
// options (`options`, `nostore`) are still read only by tests in a non-test
// build.
#![cfg_attr(not(test), allow(dead_code))]

use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use crate::error::{Error, Result};
use crate::thread::ThreadLevel;
use crate::transport::{Backend, CtxThreading, PeerRecord, TeardownFailure, Transport};

/// `SHMEM_CTX_SERIALIZED` (`include/shmem.h`).
pub(crate) const CTX_SERIALIZED: i64 = 1;
/// `SHMEM_CTX_PRIVATE`.
pub(crate) const CTX_PRIVATE: i64 = 2;
/// `SHMEM_CTX_NOSTORE`.
pub(crate) const CTX_NOSTORE: i64 = 4;
const KNOWN_OPTIONS: i64 = CTX_SERIALIZED | CTX_PRIVATE | CTX_NOSTORE;

/// How many non-default contexts may be live at once.
///
/// A create past it fails recoverably (§shmem_ctx_create: the call may be
/// retried "after additional resources become available"). Each UCX
/// context is a worker, which costs far more than a slot.
pub const MAX_CONTEXTS: usize = 256;

/// A communication-context handle: a slot index and a generation.
///
/// Index 0, generation 1 is the default context. A non-default handle
/// names one `ctx_create` result; after `ctx_destroy` (or `finalize`)
/// every entry point refuses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CtxHandle {
    index: u32,
    generation: u32,
}

impl CtxHandle {
    /// The default context (`SHMEM_CTX_DEFAULT`).
    pub const DEFAULT: Self = Self {
        index: 0,
        generation: 1,
    };

    /// Whether this is [`Self::DEFAULT`].
    #[inline]
    pub fn is_default(self) -> bool {
        self == Self::DEFAULT
    }

    /// The handle's slot index and generation, for a foreign-language
    /// binding that must carry the handle in its own type (the C shim packs
    /// both into the pointer-sized `shmem_ctx_t`).
    #[inline]
    pub const fn into_raw_parts(self) -> (u32, u32) {
        (self.index, self.generation)
    }

    /// Rebuild a handle from [`Self::into_raw_parts`].
    ///
    /// Any pair is accepted here and nothing is dereferenced: every entry
    /// point checks the index against the table, the slot for a live
    /// object, and the generation against that object's, so a pair that no
    /// `ctx_create` returned (or one whose context was destroyed) fails
    /// with [`Error::Usage`] instead of reaching another context. `(0, 1)`
    /// is [`Self::DEFAULT`].
    #[inline]
    pub const fn from_raw_parts(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

/// Parsed `shmem_ctx_create` options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CtxOptions(i64);

impl CtxOptions {
    /// Accept a bitwise OR of the three spec options; reject anything
    /// else, recoverably.
    pub(crate) fn parse(raw: i64) -> Result<Self> {
        if raw & !KNOWN_OPTIONS != 0 {
            return Err(Error::Usage(
                "shmem_ctx_create: unknown option bits (known: SHMEM_CTX_SERIALIZED, \
                 SHMEM_CTX_PRIVATE, SHMEM_CTX_NOSTORE); no context was created",
            ));
        }
        Ok(Self(raw))
    }

    pub(crate) fn private(self) -> bool {
        self.0 & CTX_PRIVATE != 0
    }

    pub(crate) fn serialized(self) -> bool {
        self.0 & CTX_SERIALIZED != 0
    }

    /// Recorded only (see the module docs).
    pub(crate) fn nostore(self) -> bool {
        self.0 & CTX_NOSTORE != 0
    }

    /// The worker mode for these options at the provided `level`.
    ///
    /// PRIVATE wins over SERIALIZED (the stricter contract). A shareable
    /// context follows the level: FUNNELED (and SINGLE) mean only the
    /// init thread calls, so a lock-free worker is enough; SERIALIZED
    /// means any thread, never two at once; MULTIPLE means several
    /// threads at once (UCX: a `MultiWorker`, slice 25; libfabric: a
    /// `Shareable` lane on `SafeDomain` handles, slice 26). A
    /// `SHMEM_CTX_SERIALIZED` context stays Serialized at MULTIPLE: the
    /// program promised not to enter it concurrently (libfabric builds
    /// it as the same `Shareable` lane anyway, which is stronger).
    pub(crate) fn threading(self, level: ThreadLevel) -> CtxThreading {
        if self.private() {
            CtxThreading::Single
        } else if self.serialized() {
            CtxThreading::Serialized
        } else {
            match level {
                ThreadLevel::Single | ThreadLevel::Funneled => CtxThreading::Single,
                ThreadLevel::Serialized => CtxThreading::Serialized,
                ThreadLevel::Multiple => CtxThreading::Multi,
            }
        }
    }
}

/// One live non-default context.
pub(crate) struct CtxObject {
    generation: u32,
    options: CtxOptions,
    threading: CtxThreading,
    creator: std::thread::ThreadId,
    resources: <Backend as Transport>::Ctx,
}

impl CtxObject {
    /// The transport resources the data-plane entry points pass down.
    #[inline]
    pub(crate) fn resources(&self) -> &<Backend as Transport>::Ctx {
        &self.resources
    }

    /// The options this context was created with.
    pub(crate) fn options(&self) -> CtxOptions {
        self.options
    }
}

/// Slot `i` holds the `Box::into_raw` of context `i`, or null. Slot 0 is
/// the default context's index and is never filled.
static SLOTS: [AtomicPtr<CtxObject>; MAX_CONTEXTS] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; MAX_CONTEXTS];

/// The next generation to hand out. Process-wide, so a handle from
/// before a finalize/init cycle cannot match a context of the next one.
/// Written only under the lifecycle mutex (load then store: `amo_guard`
/// forbids an atomic RMW outside its allowlist, and the mutex already
/// serializes writers).
static NEXT_GENERATION: AtomicU32 = AtomicU32::new(2);

fn next_generation() -> u32 {
    let generation = NEXT_GENERATION.load(Ordering::Relaxed);
    // 0 is never used and 1 is the default's; skip both on wrap.
    let next = match generation.wrapping_add(1) {
        0 | 1 => 2,
        next => next,
    };
    NEXT_GENERATION.store(next, Ordering::Relaxed);
    generation
}

thread_local! {
    /// This thread's id, read once (the creator compare runs on every
    /// call on a Single context; `std::thread::current()` clones an
    /// `Arc`).
    static THIS_THREAD: std::thread::ThreadId = std::thread::current().id();
}

fn this_thread() -> std::thread::ThreadId {
    THIS_THREAD.with(|id| *id)
}

/// The per-init half of the registry: what `ctx_create` needs that the
/// hot snapshot does not carry. Lives in `ShmemState`.
pub(crate) struct CtxRegistry {
    /// Every peer's bootstrap records, indexed by PE, shared by every
    /// context this init creates (each connects lazily from them).
    directory: Arc<[PeerRecord]>,
}

impl CtxRegistry {
    pub(crate) fn new(directory: Vec<PeerRecord>) -> Self {
        Self {
            directory: directory.into(),
        }
    }

    /// Destroy every context still in the table (finalize). Called with
    /// the lifecycle mutex held, after the completion barrier and before
    /// the default endpoints close: each destroy's implicit quiet needs
    /// the peers' default workers (endpoints), which still progress until
    /// the teardown fence.
    ///
    /// A context created by another thread is destroyed on this one.
    /// For a PRIVATE context that is one the program left alive at
    /// SERIALIZED or MULTIPLE (at FUNNELED only the init thread calls the
    /// library, so it created every context; a shareable or SERIALIZED
    /// context may be entered from any thread anyway), which
    /// §shmem_finalize makes undefined behaviour. It is destroyed rather
    /// than leaked, so no worker or endpoint outlives finalize (design §2):
    ///
    /// - No other thread is inside the library on that context during
    ///   finalize: SERIALIZED's contract orders the creator's last call
    ///   before this one; at MULTIPLE a creator still inside a call on a
    ///   context finalize destroys is the program's error (the context
    ///   is left alive, which §shmem_finalize makes undefined behaviour,
    ///   and used during its destroy, which §shmem_ctx_destroy forbids).
    ///   So the access is not concurrent in a valid program.
    /// - UCX: the context's worker is `ThreadMode::Single`. ucx-rs's
    ///   `StWorker` documents its last drop as belonging on the creating
    ///   thread (ucx-rs `src/worker/worker.rs`, the `StWorker` docs).
    ///   That is stricter than UCX 1.20.1 itself, which keeps no thread
    ///   identity for a Single worker: its async context is a thread
    ///   (mutex or spinlock) mode, not a signal mode bound to a thread
    ///   (`ucp_worker.c:2606-2609`), and `src/ucp` reads no thread id.
    ///   Single forbids concurrent access, which the point above rules
    ///   out. So this path departs from the ucx-rs doc contract on a
    ///   UB-by-spec path only, and does not race the worker.
    /// - libfabric: no threading model ties an object to a thread
    ///   (fi_domain(3) models constrain concurrency), so the endpoint is
    ///   closed here like any other.
    pub(crate) fn destroy_all(&self, transport: &Backend) -> Vec<TeardownFailure> {
        let mut failures = Vec::new();
        for slot in SLOTS.iter().skip(1) {
            let ptr = slot.load(Ordering::Acquire);
            if ptr.is_null() {
                continue;
            }
            slot.store(std::ptr::null_mut(), Ordering::Release);
            // SAFETY: a non-null slot holds the `Box::into_raw` pointer
            // `ctx_create` stored, and only the lifecycle-mutex holder
            // (this caller) takes it out; it was just cleared, so this is
            // its one owner.
            let object = unsafe { Box::from_raw(ptr) };
            if let Err(error) = transport.ctx_destroy(object.resources) {
                failures.push(TeardownFailure::after_exit_window(
                    error.clone(),
                    format!("openshmem: context destroy failed at finalize: {error}\n"),
                ));
            }
        }
        failures
    }
}

/// Run `operation` on the live context `handle` names.
///
/// [`Error::Usage`] for the default handle (the callers route it to the
/// no-ctx path first), an out-of-range index, a destroyed or stale
/// handle, and a single-threaded context entered from a thread other
/// than its creator.
#[inline]
pub(crate) fn with_ctx<T>(
    handle: CtxHandle,
    operation: impl FnOnce(&CtxObject) -> Result<T>,
) -> Result<T> {
    let object = live(handle)?;
    operation(object)
}

/// Resolve `handle` to its live object (see [`with_ctx`]).
fn live<'a>(handle: CtxHandle) -> Result<&'a CtxObject> {
    if handle.is_default() {
        return Err(Error::Internal(
            "the default context has no registry object",
        ));
    }
    let slot = SLOTS
        .get(handle.index as usize)
        .filter(|_| handle.index != 0)
        .ok_or(Error::Usage("invalid communication-context handle"))?;
    let ptr = slot.load(Ordering::Acquire);
    if ptr.is_null() {
        return Err(Error::Usage(
            "the communication context was destroyed (or never created)",
        ));
    }
    // SAFETY: a non-null slot holds a `Box::into_raw` pointer that stays
    // valid until `ctx_destroy` or `finalize` clears the slot and frees
    // it. The Acquire load pairs with the Release store that published
    // the fully built object. Freeing it while this reference is in use
    // requires another thread to destroy the context during this call,
    // which the program must not do (module docs, "Soundness").
    let object = unsafe { &*ptr };
    if object.generation != handle.generation {
        return Err(Error::Usage(
            "the communication context was destroyed (stale handle)",
        ));
    }
    if object.threading == CtxThreading::Single && object.creator != this_thread() {
        return Err(Error::Usage(
            "this communication context may be used only by the thread that created it",
        ));
    }
    Ok(object)
}

/// Create a communication context (§shmem_ctx_create).
///
/// The worker mode comes from `options` and the level init already
/// provided ([`CtxOptions::threading`]). The level is read here, at
/// create time; the no-ctx path never reads it.
///
/// # Errors
///
/// Every error is recoverable: nothing was created, the default context
/// is untouched, and the call may be retried. [`Error::Usage`] for
/// unknown option bits or a full table; [`Error::NotInitialized`]; a
/// transport error if the context's worker (UCX) or endpoint
/// (libfabric) cannot be created. The C shim (`openshmem-c/src/ctx.rs`)
/// maps every one of them to a nonzero `shmem_ctx_create` return and never
/// takes its fatal path. With `SHMEM_DEBUG` set, the error is printed as a
/// debug line, since the C return value cannot carry it.
pub fn ctx_create(options: i64) -> Result<CtxHandle> {
    let result = try_ctx_create(options);
    if let Err(error) = &result {
        crate::env::debug(format_args!(
            "ctx_create(options {options:#x}) failed, no context created: {error}"
        ));
    }
    result
}

fn try_ctx_create(options: i64) -> Result<CtxHandle> {
    let options = CtxOptions::parse(options)?;
    if !crate::init::is_initialized() {
        return Err(Error::NotInitialized);
    }
    let level = crate::thread::load_provided()?;
    let threading = options.threading(level);
    crate::init::with_state_mut(|state| {
        let index = (1..MAX_CONTEXTS)
            .find(|&index| SLOTS[index].load(Ordering::Acquire).is_null())
            .ok_or(Error::Usage(
                "shmem_ctx_create: every communication-context slot is in use",
            ))?;
        let resources = state
            .transport
            .ctx_create(threading, Arc::clone(&state.user_contexts.directory))?;
        let generation = next_generation();
        let object = Box::new(CtxObject {
            generation,
            options,
            threading,
            creator: this_thread(),
            resources,
        });
        SLOTS[index].store(Box::into_raw(object), Ordering::Release);
        Ok(CtxHandle {
            index: index as u32,
            generation,
        })
    })
}

/// Destroy a communication context (§shmem_ctx_destroy): take it out of
/// the table, then an implicit quiet on it, then release its resources.
///
/// The lifecycle mutex is held only to take the slot; the quiet and the
/// teardown run without it.
///
/// # Errors
///
/// [`Error::Usage`] for [`CtxHandle::DEFAULT`] ("It is invalid to pass
/// `SHMEM_CTX_DEFAULT` to this routine"), a destroyed or stale handle,
/// and a single-threaded context (PRIVATE, or shareable at FUNNELED)
/// destroyed from a thread other than its creator ("A context with the
/// `SHMEM_CTX_PRIVATE` option enabled must be destroyed by the thread
/// that created it"). Nothing is changed on those paths. A failed quiet
/// or close is returned after the context's resources were released.
pub fn ctx_destroy(handle: CtxHandle) -> Result<()> {
    if handle.is_default() {
        return Err(Error::Usage(
            "shmem_ctx_destroy: SHMEM_CTX_DEFAULT cannot be destroyed",
        ));
    }
    let (object, transport) = crate::init::with_state_mut(|state| {
        // The same checks every data-plane entry runs, under the mutex
        // so two destroys of one handle cannot both take it.
        live(handle)?;
        let slot = &SLOTS[handle.index as usize];
        let ptr = slot.load(Ordering::Acquire);
        slot.store(std::ptr::null_mut(), Ordering::Release);
        // SAFETY: `live` saw this slot non-null with this handle's
        // generation, the mutex is held, and the slot was just cleared:
        // this is the pointer's one owner.
        let object = unsafe { Box::from_raw(ptr) };
        #[allow(clippy::arc_with_non_send_sync)]
        Ok((object, Arc::clone(&state.transport)))
    })?;
    // Mutex released: the implicit quiet may wait on peers.
    crate::init::assert_lifecycle_released("ctx::ctx_destroy");
    transport.ctx_destroy(object.resources)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_map_to_the_worker_mode_table() {
        use CtxThreading::{Multi, Serialized, Single};
        use ThreadLevel::{Funneled, Multiple, Serialized as LevelSer, Single as LevelSingle};
        let cases = [
            // (options, level, expected)
            (0, LevelSingle, Single),
            (0, Funneled, Single),
            (0, LevelSer, Serialized),
            (0, Multiple, Multi),
            (CTX_SERIALIZED, Funneled, Serialized),
            (CTX_SERIALIZED, LevelSer, Serialized),
            (CTX_SERIALIZED, Multiple, Serialized),
            (CTX_PRIVATE, Funneled, Single),
            (CTX_PRIVATE, LevelSer, Single),
            (CTX_PRIVATE, Multiple, Single),
            (CTX_PRIVATE | CTX_SERIALIZED, LevelSer, Single),
            (CTX_PRIVATE | CTX_SERIALIZED, Multiple, Single),
            (CTX_NOSTORE, Funneled, Single),
            (CTX_NOSTORE, LevelSer, Serialized),
            (CTX_NOSTORE, Multiple, Multi),
            (CTX_NOSTORE | CTX_SERIALIZED, Funneled, Serialized),
        ];
        for (raw, level, expected) in cases {
            let options = CtxOptions::parse(raw).expect("known bits");
            assert_eq!(
                options.threading(level),
                expected,
                "options {raw:#x} at {level:?}"
            );
            assert_eq!(options.nostore(), raw & CTX_NOSTORE != 0);
        }
    }

    #[test]
    fn unknown_option_bits_are_recoverable_usage_errors() {
        for raw in [8, 16, 0x100, -1, i64::MIN, KNOWN_OPTIONS | 8] {
            let error = CtxOptions::parse(raw).unwrap_err();
            assert!(matches!(error, Error::Usage(_)), "{raw:#x}: {error:?}");
            assert!(!error.is_communication_failure());
            // ctx_create rejects them before touching the library.
            assert!(matches!(ctx_create(raw), Err(Error::Usage(_))));
        }
        assert!(!crate::init::is_initialized());
    }

    #[test]
    fn ctx_create_before_init_is_recoverable() {
        for raw in [0, CTX_SERIALIZED, CTX_PRIVATE, CTX_NOSTORE, KNOWN_OPTIONS] {
            assert!(matches!(ctx_create(raw), Err(Error::NotInitialized)));
        }
        assert!(!crate::init::is_initialized());
    }

    #[test]
    fn default_handle_is_rejected_by_destroy_and_has_no_object() {
        assert!(CtxHandle::DEFAULT.is_default());
        assert!(matches!(
            ctx_destroy(CtxHandle::DEFAULT),
            Err(Error::Usage(_))
        ));
        assert!(matches!(
            with_ctx(CtxHandle::DEFAULT, |_| Ok(())),
            Err(Error::Internal(_))
        ));
        // Slot 0 with a non-default generation, out-of-range and empty
        // slots are all refused without a dereference.
        for handle in [
            CtxHandle {
                index: 0,
                generation: 7,
            },
            CtxHandle {
                index: MAX_CONTEXTS as u32,
                generation: 2,
            },
            CtxHandle {
                index: 1,
                generation: 2,
            },
        ] {
            assert!(matches!(with_ctx(handle, |_| Ok(())), Err(Error::Usage(_))));
        }
    }

    #[test]
    fn generations_skip_zero_and_the_default() {
        NEXT_GENERATION.store(u32::MAX, Ordering::Relaxed);
        assert_eq!(next_generation(), u32::MAX);
        assert_eq!(next_generation(), 2);
        assert!(next_generation() >= 3);
    }

    // ── DVM tests (UCX and libfabric). Run ONE per prterun invocation, by
    // full name. ──
    mod dvm {
        use super::*;

        /// How long the stalled PE makes no library call.
        const STALL: std::time::Duration = std::time::Duration::from_secs(3);
        /// What a quiet that did NOT wait for the stalled PE must beat.
        const FAST: std::time::Duration = std::time::Duration::from_secs(1);
        /// How long the stalled PE keeps progressing after the barrier, so
        /// the others can complete their default-context barrier signals
        /// to it before it stalls.
        const PROGRESS_WINDOW: std::time::Duration = std::time::Duration::from_millis(300);

        /// The scoping tests discriminate only where an outstanding put needs
        /// the TARGET's progress to complete: UCX `tcp` (AM-emulated RMA,
        /// flush waits for the target's acknowledgement). On shared memory a
        /// put lands in-call and nothing stays outstanding, so the tests
        /// would prove nothing there. Refuse instead of passing vacuously.
        #[cfg(feature = "ucx")]
        fn require_discriminating_transport() {
            let tls = std::env::var("UCX_TLS").unwrap_or_default();
            let only_tcp_self = !tls.is_empty()
                && tls
                    .split(',')
                    .all(|item| matches!(item.trim(), "tcp" | "self"));
            assert!(
                only_tcp_self && tls.contains("tcp"),
                "this test needs UCX_TLS=tcp,self (prterun -x UCX_TLS); saw {tls:?}"
            );
        }

        /// libfabric: the scoping tests discriminate on `tcp;ofi_rxm` under
        /// manual data progress, where a delivery-complete write (or, under
        /// `OPENSHMEM_RS_FI_QUIET=read-fence`, the fence read) to a PE that
        /// makes no libfabric call does not complete until that PE
        /// progresses (hpc-binding-checklist provider semantics). A
        /// provider-driven `OPENSHMEM_RS_FI_PROGRESS=auto` lands it
        /// without the target, so it is refused like any other provider.
        #[cfg(feature = "libfabric")]
        fn require_discriminating_transport() {
            let provider = std::env::var("FI_PROVIDER").unwrap_or_default();
            assert!(
                provider.is_empty() || provider == "tcp;ofi_rxm",
                "this test needs FI_PROVIDER unset or 'tcp;ofi_rxm'; saw {provider:?}"
            );
            let progress = std::env::var("OPENSHMEM_RS_FI_PROGRESS").unwrap_or_default();
            assert!(
                !progress.trim().eq_ignore_ascii_case("auto"),
                "this test needs manual data progress (OPENSHMEM_RS_FI_PROGRESS unset)"
            );
        }

        fn heap_offset(ptr: crate::symheap::SymPtr) -> usize {
            crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
                .expect("heap offset")
        }

        fn local_u64(ptr: crate::symheap::SymPtr, index: usize) -> u64 {
            let local = crate::symheap::malloc_local_ptr(ptr).expect("local pointer") as *const u64;
            // SAFETY: `ptr` is a live symmetric allocation of at least
            // `index + 1` words; volatile because peers write it remotely.
            unsafe { std::ptr::read_volatile(local.add(index)) }
        }

        fn zero_words(ptr: crate::symheap::SymPtr, words: usize) {
            let local = crate::symheap::malloc_local_ptr(ptr).expect("local pointer") as *mut u64;
            for index in 0..words {
                // SAFETY: as `local_u64`; no peer writes before the barrier
                // that follows the zeroing.
                unsafe { std::ptr::write_volatile(local.add(index), 0) };
            }
        }

        /// Acceptance (#143 UCX, #144 libfabric): two contexts, a put on A,
        /// quiet on A, and B's outstanding put is not waited on.
        ///
        /// UCX_TLS=tcp,self, or libfabric `tcp;ofi_rxm` with manual data
        /// progress (either quiet mode), np >= 2. PE0 creates A and B and
        /// connects both first (warm-up puts plus quiets while every peer
        /// progresses in a barrier). After the barrier the last PE (the
        /// stalled target) makes no library call for [`STALL`], so its
        /// default worker (endpoint) does not progress and nothing PE0
        /// sends it can complete. PE0 posts an nbi put to the stalled PE
        /// on B, a put to itself on A (a context endpoint to PE0's own
        /// default worker or endpoint, which completes only because a
        /// context wait also progresses the default one), and times
        /// `quiet(A)`.
        ///
        /// Asserts:
        /// - `quiet(A)` returns in under [`FAST`], and A's value is in PE0's
        ///   heap after it;
        /// - then `quiet(B)` takes at least [`FAST`] (without the
        ///   `progress-thread` feature, whose thread progresses the stalled
        ///   PE's default worker or endpoint): B's put really was
        ///   outstanding while `quiet(A)` ran. This is what makes the first
        ///   assertion able to fail: a quiet that waited on every context
        ///   would wait out the stall (mutation-checked in the PRs).
        /// - the stalled PE sees B's value after the final barrier.
        #[test]
        #[ignore = "requires a PMIx DVM with >= 2 PEs and UCX_TLS=tcp,self or FI_PROVIDER=tcp;ofi_rxm"]
        fn dvm_ctx_quiet_does_not_wait_on_another_context() {
            require_discriminating_transport();
            crate::init::init().expect("init");
            let me = crate::init::my_pe().expect("rank") as usize;
            let n = crate::init::n_pes().expect("size");
            assert!(n >= 2, "needs at least 2 PEs (saw {n})");
            let stalled = n - 1;
            let slots = crate::symheap::malloc(32).expect("symmetric words");
            zero_words(slots, 4);
            let base = heap_offset(slots);
            let value_a: u64 = 0xA0A0_A0A0_0000_0001;
            let value_b: u64 = 0xB0B0_B0B0_0000_0002;
            crate::barrier::barrier_all().expect("barrier 0");

            if me == 0 {
                let a = ctx_create(0).expect("context A");
                let b = ctx_create(0).expect("context B");
                // Warm-up: connect both contexts while every peer is in the
                // barrier below (progressing), so the timed section measures
                // completion only, not wireup.
                crate::rma::ctx_putmem(b, stalled, &1_u64.to_ne_bytes(), base + 16)
                    .expect("warm B");
                crate::rma::ctx_quiet(b).expect("warm quiet B");
                crate::rma::ctx_putmem(a, 0, &1_u64.to_ne_bytes(), base + 24).expect("warm A");
                crate::rma::ctx_quiet(a).expect("warm quiet A");
                crate::barrier::barrier_all().expect("barrier 1");
                // Let the stalled PE leave the barrier and stop progressing.
                std::thread::sleep(std::time::Duration::from_millis(300));
                let source_b = value_b.to_ne_bytes();
                // SAFETY: `source_b` lives until `quiet(B)` below.
                unsafe { crate::rma::ctx_putmem_nbi(b, stalled, source_b.as_ptr(), 8, base + 8) }
                    .expect("B's put to the stalled PE");
                crate::rma::ctx_putmem(a, 0, &value_a.to_ne_bytes(), base).expect("A's put");
                let started = std::time::Instant::now();
                crate::rma::ctx_quiet(a).expect("quiet A");
                let quiet_a = started.elapsed();
                assert_eq!(local_u64(slots, 0), value_a, "A's put after quiet(A)");
                let started = std::time::Instant::now();
                crate::rma::ctx_quiet(b).expect("quiet B");
                let quiet_b = started.elapsed();
                eprintln!("ctx quiet scope: quiet(A) {quiet_a:?}, then quiet(B) {quiet_b:?}");
                assert!(
                    quiet_a < FAST,
                    "quiet(A) took {quiet_a:?}: it waited on context B's put to the stalled PE"
                );
                #[cfg(not(feature = "progress-thread"))]
                assert!(
                    quiet_b >= FAST,
                    "quiet(B) took only {quiet_b:?}: B's put was not outstanding, so this \
                 run did not discriminate (UCX: is UCX_TLS tcp-only? libfabric: is progress manual?)"
                );
                ctx_destroy(a).expect("destroy A");
                ctx_destroy(b).expect("destroy B");
                crate::barrier::barrier_all().expect("barrier 2");
            } else if me == stalled {
                crate::barrier::barrier_all().expect("barrier 1");
                // No library call: this PE's default worker does not progress.
                std::thread::sleep(STALL);
                crate::barrier::barrier_all().expect("barrier 2");
                assert_eq!(
                    local_u64(slots, 1),
                    value_b,
                    "B's put landed after its quiet"
                );
            } else {
                crate::barrier::barrier_all().expect("barrier 1");
                crate::barrier::barrier_all().expect("barrier 2");
            }
            crate::init::finalize().expect("finalize");
        }

        /// Acceptance (#143, and #144 on libfabric): quiet on the default
        /// context does not complete a non-default context's operations,
        /// and `shmem_barrier` (the active-set barrier, which opens with
        /// the default `quiet`) does not either.
        ///
        /// UCX_TLS=tcp,self or libfabric `tcp;ofi_rxm` (manual progress),
        /// np >= 2 (np >= 3 gives the active-set barrier a
        /// second member). Same stall as above: PE0 posts an nbi put on
        /// context B to the stalled last PE, then times `rma::quiet()` and
        /// `barrier(0, 0, n - 1)` (every PE but the stalled one), then
        /// `quiet(B)`. Asserts both default-context calls return in under
        /// [`FAST`] and, without `progress-thread`, that `quiet(B)` then
        /// takes at least [`FAST`] (B's put was outstanding throughout). A
        /// default quiet that also flushed the contexts would wait out the
        /// stall.
        ///
        /// Every PE first completes its own default-context traffic to the
        /// stalled PE (the barrier's arrival signals) inside a
        /// [`PROGRESS_WINDOW`] during which the stalled PE still
        /// progresses: without that the default quiet would wait out the
        /// stall on the default context's own signal, which is correct
        /// behaviour and would make the test fail for the wrong reason.
        ///
        /// `barrier_all` is not timed here (the stalled PE is a member); it
        /// calls the same `rma::quiet` that is.
        #[test]
        #[ignore = "requires a PMIx DVM with >= 2 PEs and UCX_TLS=tcp,self or FI_PROVIDER=tcp;ofi_rxm"]
        fn dvm_default_quiet_and_barrier_do_not_flush_a_context() {
            require_discriminating_transport();
            crate::init::init().expect("init");
            let me = crate::init::my_pe().expect("rank") as usize;
            let n = crate::init::n_pes().expect("size");
            assert!(n >= 2, "needs at least 2 PEs (saw {n})");
            let stalled = n - 1;
            let slots = crate::symheap::malloc(32).expect("symmetric words");
            zero_words(slots, 4);
            let base = heap_offset(slots);
            let value_b: u64 = 0xB0B0_B0B0_0000_0003;
            crate::barrier::barrier_all().expect("barrier 0");

            if me == 0 {
                let b = ctx_create(0).expect("context B");
                crate::rma::ctx_putmem(b, stalled, &1_u64.to_ne_bytes(), base + 16)
                    .expect("warm B");
                crate::rma::ctx_quiet(b).expect("warm quiet B");
                crate::barrier::barrier_all().expect("barrier 1");
                // The barrier leaves this PE's last arrival signal to the
                // stalled PE unacknowledged on the DEFAULT context. Complete
                // it while the stalled PE still progresses (its
                // `PROGRESS_WINDOW`), so the timed default quiet below has
                // nothing of its own outstanding there; then wait the
                // window out.
                crate::rma::quiet().expect("drain the barrier's signals");
                std::thread::sleep(2 * PROGRESS_WINDOW);
                let source_b = value_b.to_ne_bytes();
                // SAFETY: `source_b` lives until `quiet(B)` below.
                unsafe { crate::rma::ctx_putmem_nbi(b, stalled, source_b.as_ptr(), 8, base + 8) }
                    .expect("B's put to the stalled PE");
                let started = std::time::Instant::now();
                crate::rma::quiet().expect("default quiet");
                let default_quiet = started.elapsed();
                let started = std::time::Instant::now();
                crate::barrier::barrier(0, 0, n - 1).expect("active-set barrier");
                let active_barrier = started.elapsed();
                let started = std::time::Instant::now();
                crate::rma::ctx_quiet(b).expect("quiet B");
                let quiet_b = started.elapsed();
                eprintln!(
                    "default scope: quiet() {default_quiet:?}, barrier(0..{}) {active_barrier:?}, \
                 then quiet(B) {quiet_b:?}",
                    n - 1
                );
                assert!(
                    default_quiet < FAST,
                    "the default quiet took {default_quiet:?}: it waited on context B"
                );
                assert!(
                    active_barrier < FAST,
                    "the active-set barrier took {active_barrier:?}: its quiet waited on context B"
                );
                #[cfg(not(feature = "progress-thread"))]
                assert!(
                    quiet_b >= FAST,
                    "quiet(B) took only {quiet_b:?}: B's put was not outstanding, so this \
                 run did not discriminate (UCX: is UCX_TLS tcp-only? libfabric: is progress manual?)"
                );
                ctx_destroy(b).expect("destroy B");
                crate::barrier::barrier_all().expect("barrier 2");
            } else if me == stalled {
                crate::barrier::barrier_all().expect("barrier 1");
                // Progress for the window (the other PEs drain their
                // barrier signals to this PE), then stall. Progress only:
                // a quiet here would send this PE's own flush traffic, and
                // the replies would sit on the other PEs' default
                // endpoints to this one through the stall.
                let window_end = std::time::Instant::now() + PROGRESS_WINDOW;
                crate::sync::progress_until(|| std::time::Instant::now() >= window_end)
                    .expect("progress window");
                std::thread::sleep(STALL);
                crate::barrier::barrier_all().expect("barrier 2");
                assert_eq!(
                    local_u64(slots, 1),
                    value_b,
                    "B's put landed after its quiet"
                );
            } else {
                crate::barrier::barrier_all().expect("barrier 1");
                crate::rma::quiet().expect("drain the barrier's signals");
                crate::barrier::barrier(0, 0, n - 1).expect("active-set barrier");
                crate::barrier::barrier_all().expect("barrier 2");
            }
            crate::init::finalize().expect("finalize");
        }

        #[cfg(feature = "ucx")]
        fn uses_st_worker(handle: CtxHandle) -> bool {
            with_ctx(handle, |object| Ok(object.resources().uses_st_worker()))
                .expect("live context")
        }

        fn threading_of(handle: CtxHandle) -> CtxThreading {
            with_ctx(handle, |object| Ok(object.threading)).expect("live context")
        }

        /// Acceptance (#143, #144): create/destroy rules and the data plane
        /// at `shmem_init`'s level (FUNNELED). UCX (any `UCX_TLS`) or
        /// libfabric (any provider), np >= 1.
        ///
        /// - an unknown option bit returns `Err(Usage)` and `my_pe` still
        ///   works; destroying the default context is `Err(Usage)`;
        /// - the mode follows the options table (shareable, PRIVATE,
        ///   PRIVATE|SERIALIZED, NOSTORE: `Single`; SERIALIZED:
        ///   `Serialized`); on UCX the worker matches (`StWorker` / locked);
        /// - a PRIVATE context used or destroyed from another thread is
        ///   refused (and stays usable); destroyed from its creator, it is
        ///   gone, and a second destroy of the stale handle is refused, as
        ///   are a quiet and the four RMA entries with zero bytes on it;
        /// - put, get, nbi put/get, strict, posted and fetching AMOs and
        ///   cswap on a context reach every PE with the right values;
        /// - two contexts are left alive and `finalize` destroys them (every
        ///   slot empty afterwards).
        #[test]
        #[ignore = "requires a PMIx DVM"]
        fn dvm_ctx_create_destroy_and_data_plane() {
            crate::init::init().expect("init");
            let me = crate::init::my_pe().expect("rank") as usize;
            let n = crate::init::n_pes().expect("size");

            for raw in [8_i64, 0x100, KNOWN_OPTIONS | 16, -1] {
                assert!(
                    matches!(ctx_create(raw), Err(Error::Usage(_))),
                    "unknown option bits {raw:#x}"
                );
                assert_eq!(
                    crate::init::my_pe().expect("my_pe after a failed create") as usize,
                    me
                );
            }
            assert!(matches!(
                ctx_destroy(CtxHandle::DEFAULT),
                Err(Error::Usage(_))
            ));

            let shareable = ctx_create(0).expect("shareable");
            let serialized = ctx_create(CTX_SERIALIZED).expect("serialized");
            let private = ctx_create(CTX_PRIVATE).expect("private");
            let both = ctx_create(CTX_PRIVATE | CTX_SERIALIZED).expect("private|serialized");
            let nostore = ctx_create(CTX_NOSTORE).expect("nostore");
            assert!(!shareable.is_default());
            assert_eq!(threading_of(shareable), CtxThreading::Single);
            assert_eq!(threading_of(serialized), CtxThreading::Serialized);
            assert_eq!(threading_of(private), CtxThreading::Single);
            assert_eq!(threading_of(both), CtxThreading::Single);
            assert_eq!(threading_of(nostore), CtxThreading::Single);
            #[cfg(feature = "ucx")]
            {
                assert!(uses_st_worker(shareable), "shareable at FUNNELED: StWorker");
                assert!(!uses_st_worker(serialized), "SERIALIZED: locked worker");
                assert!(uses_st_worker(private), "PRIVATE: StWorker");
                assert!(uses_st_worker(both), "PRIVATE wins over SERIALIZED");
                assert!(uses_st_worker(nostore), "NOSTORE does not change the mode");
            }
            assert!(
                with_ctx(nostore, |object| Ok(object.options().nostore())).expect("nostore ctx")
            );

            // Another thread may neither use nor destroy a PRIVATE context.
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        assert!(matches!(
                            crate::rma::ctx_quiet(private),
                            Err(Error::Usage(_))
                        ));
                        assert!(matches!(ctx_destroy(private), Err(Error::Usage(_))));
                    })
                    .join()
                    .expect("other thread");
            });
            crate::rma::ctx_quiet(private).expect("still usable by its creator");
            ctx_destroy(private).expect("destroy PRIVATE from its creator");
            assert!(matches!(ctx_destroy(private), Err(Error::Usage(_))));
            assert!(matches!(
                crate::rma::ctx_quiet(private),
                Err(Error::Usage(_))
            ));
            // The RMA entries refuse the destroyed handle even with nothing
            // to transfer (#146: the C routines' zero-count calls rely on it).
            let nothing = [0_u8; 0];
            assert!(matches!(
                crate::rma::ctx_putmem(private, me, &nothing, 0_usize),
                Err(Error::Usage(_))
            ));
            assert!(matches!(
                crate::rma::ctx_getmem_into(private, me, 0_usize, &mut []),
                Err(Error::Usage(_))
            ));
            // SAFETY: zero bytes: nothing is read or written.
            assert!(matches!(
                unsafe { crate::rma::ctx_putmem_nbi(private, me, nothing.as_ptr(), 0, 0_usize) },
                Err(Error::Usage(_))
            ));
            let mut empty = [0_u8; 0];
            // SAFETY: as above.
            assert!(matches!(
                unsafe { crate::rma::ctx_getmem_nbi(private, me, 0_usize, empty.as_mut_ptr(), 0) },
                Err(Error::Usage(_))
            ));
            ctx_destroy(both).expect("destroy PRIVATE|SERIALIZED");

            // Data plane: word `me` of every PE's `slots` gets this PE's
            // tag through each context; `counter` collects AMOs.
            let slots = crate::symheap::malloc(8 * n).expect("slots");
            let counter = crate::symheap::malloc(16).expect("counter");
            let swap_word = crate::symheap::malloc(8).expect("swap word");
            zero_words(slots, n);
            zero_words(counter, 2);
            zero_words(swap_word, 1);
            crate::barrier::barrier_all().expect("barrier 0");
            let tag = |pe: usize| 0x5100_0000_0000_0000_u64 | ((me as u64) << 16) | pe as u64;
            for pe in 0..n {
                let at = heap_offset(slots) + 8 * me;
                crate::rma::ctx_putmem(shareable, pe, &tag(pe).to_ne_bytes(), at).expect("ctx put");
                crate::rma::ctx_quiet(shareable).expect("ctx quiet");
                let mut back = [0_u8; 8];
                crate::rma::ctx_getmem_into(serialized, pe, at, &mut back).expect("ctx get");
                assert_eq!(
                    u64::from_ne_bytes(back),
                    tag(pe),
                    "get after put+quiet, PE{pe}"
                );
                let source = tag(pe) ^ 0xFF;
                let source_bytes = source.to_ne_bytes();
                // SAFETY: `source_bytes` lives until the ctx quiet below.
                unsafe { crate::rma::ctx_putmem_nbi(serialized, pe, source_bytes.as_ptr(), 8, at) }
                    .expect("ctx nbi put");
                crate::rma::ctx_fence(serialized).expect("ctx fence");
                crate::rma::ctx_quiet(serialized).expect("ctx quiet");
                let mut dest = [0_u8; 8];
                // SAFETY: `dest` is untouched until the ctx quiet below.
                unsafe { crate::rma::ctx_getmem_nbi(nostore, pe, at, dest.as_mut_ptr(), 8) }
                    .expect("ctx nbi get");
                crate::rma::ctx_quiet(nostore).expect("ctx quiet");
                assert_eq!(u64::from_ne_bytes(dest), source, "nbi get, PE{pe}");
                crate::rma::ctx_putmem(nostore, pe, &tag(pe).to_ne_bytes(), at).expect("final put");
                crate::rma::ctx_quiet(nostore).expect("ctx quiet");

                crate::rma::ctx_atomic::<u64>(
                    shareable,
                    crate::transport::AmoOp::Add,
                    pe,
                    heap_offset(counter),
                    1,
                )
                .expect("ctx add");
                crate::rma::ctx_atomic_post::<u64>(
                    serialized,
                    crate::transport::AmoPostOp::Add,
                    pe,
                    heap_offset(counter) + 8,
                    1,
                )
                .expect("ctx posted add");
                crate::rma::ctx_atomic_fetch::<u32>(
                    nostore,
                    crate::transport::FetchAmoOp::Add,
                    pe,
                    heap_offset(counter),
                    0,
                )
                .expect("ctx 32-bit fetch");
            }
            crate::rma::ctx_quiet(serialized).expect("posted adds complete");
            // A ring cswap: every PE replaces 0 on its successor with its tag
            // (each word has exactly one writer, so the old value is 0).
            let next = (me + 1) % n;
            let old = crate::rma::ctx_atomic_fcswap::<u64>(
                shareable,
                next,
                heap_offset(swap_word),
                0,
                tag(next),
            )
            .expect("ctx cswap");
            assert_eq!(old, 0, "cswap on PE{next}");
            // §shmem_barrier_all completes the DEFAULT context only ("Calls
            // to shmem_ctx_quiet can be performed prior to calling the
            // barrier routine to ensure completion of operations issued on
            // additional contexts"): the strict adds on `shareable` are
            // only locally complete until this quiet.
            crate::rma::ctx_quiet(shareable).expect("strict adds complete");
            crate::barrier::barrier_all().expect("barrier 1");
            for writer in 0..n {
                let want = 0x5100_0000_0000_0000_u64 | ((writer as u64) << 16) | me as u64;
                assert_eq!(local_u64(slots, writer), want, "word from PE{writer}");
            }
            assert_eq!(local_u64(counter, 0), n as u64, "strict adds");
            assert_eq!(local_u64(counter, 1), n as u64, "posted adds");
            let prev = (me + n - 1) % n;
            assert_eq!(
                local_u64(swap_word, 0),
                0x5100_0000_0000_0000_u64 | ((prev as u64) << 16) | me as u64,
                "cswap from PE{prev}"
            );

            // `shareable` and `serialized` stay alive: finalize destroys them.
            crate::init::finalize().expect("finalize");
            assert!(
                SLOTS
                    .iter()
                    .all(|slot| slot.load(Ordering::Acquire).is_null()),
                "finalize destroyed every context"
            );
            assert!(matches!(
                crate::rma::ctx_quiet(shareable),
                Err(Error::NotInitialized)
            ));
        }

        /// Regression (#143): a context's first touch of every peer, all PEs
        /// at once, is a posted AMO, then a fence, with no barrier between.
        /// Each first touch waits for wireup from the peer's DEFAULT worker.
        /// A context fence that waited inside libucp (a strong
        /// `ucp_worker_fence`'s inner `ucp_rma_wait`, which progresses only
        /// the context worker) parks every PE where none progresses the
        /// default worker the others need: that mutant hangs this test at
        /// np 3 and 4. Asserts the adds all land (counter == n on every
        /// PE). UCX_TLS=tcp,self, np >= 3.
        ///
        /// libfabric (#144): each first touch is rxm's lazy connection of
        /// the context endpoint to every peer's DEFAULT endpoint, all PEs
        /// at once (so each PE's default endpoint accepts while its own
        /// context connects out), over the one shared AV. A context wait
        /// that did not also progress the default endpoint hangs it at
        /// np 2 and 3 (mutant L1 in #144).
        ///
        /// Does not show that `ucp_atomic_post` on a context deadlocks: a
        /// mutant posting through it passed here and in the flood test
        /// below. The request-based context post is by construction (every
        /// context wait progresses the default worker), not test-proven.
        #[test]
        #[ignore = "requires a PMIx DVM with >= 3 PEs and UCX_TLS=tcp,self or FI_PROVIDER=tcp;ofi_rxm"]
        fn dvm_ctx_first_touch_post_and_fence_do_not_deadlock() {
            require_discriminating_transport();
            crate::init::init().expect("init");
            let me = crate::init::my_pe().expect("rank") as usize;
            let n = crate::init::n_pes().expect("size");
            let counter = crate::symheap::malloc(8).expect("counter");
            zero_words(counter, 1);
            let ctx = ctx_create(0).expect("context");
            crate::barrier::barrier_all().expect("barrier 0");
            for step in 1..=n {
                let pe = (me + step) % n;
                crate::rma::ctx_atomic_post::<u64>(
                    ctx,
                    crate::transport::AmoPostOp::Add,
                    pe,
                    heap_offset(counter),
                    1,
                )
                .expect("first-touch posted add");
            }
            crate::rma::ctx_fence(ctx).expect("ctx fence");
            crate::rma::ctx_quiet(ctx).expect("ctx quiet");
            crate::barrier::barrier_all().expect("barrier 1");
            assert_eq!(local_u64(counter, 0), n as u64, "every PE's add landed");
            ctx_destroy(ctx).expect("destroy");
            crate::init::finalize().expect("finalize");
        }

        /// Every PE floods its successor with 200 000 posted AMOs on a
        /// context, all at once, then quiets; asserts every add lands
        /// (the context's posted-AMO and quiet path under load).
        ///
        /// Does not discriminate how the post waits for local completion:
        /// a mutant using `ucp_atomic_post` (inner wait on the context
        /// worker only) passed at np 2-4.
        #[test]
        #[ignore = "requires a PMIx DVM with >= 2 PEs and UCX_TLS=tcp,self or FI_PROVIDER=tcp;ofi_rxm"]
        fn dvm_ctx_posted_amo_flood_does_not_deadlock() {
            const FLOOD: u64 = 200_000;
            require_discriminating_transport();
            crate::init::init().expect("init");
            let me = crate::init::my_pe().expect("rank") as usize;
            let n = crate::init::n_pes().expect("size");
            let counter = crate::symheap::malloc(16).expect("counter");
            zero_words(counter, 2);
            let ctx = ctx_create(0).expect("context");
            let next = (me + 1) % n;
            // Connect first, so the flood measures steady-state posting.
            crate::rma::ctx_putmem(ctx, next, &0_u64.to_ne_bytes(), heap_offset(counter) + 8)
                .expect("warm put");
            crate::rma::ctx_quiet(ctx).expect("warm quiet");
            crate::barrier::barrier_all().expect("barrier 0");
            for _ in 0..FLOOD {
                crate::rma::ctx_atomic_post::<u64>(
                    ctx,
                    crate::transport::AmoPostOp::Add,
                    next,
                    heap_offset(counter),
                    1,
                )
                .expect("posted add");
            }
            crate::rma::ctx_quiet(ctx).expect("ctx quiet");
            crate::barrier::barrier_all().expect("barrier 1");
            assert_eq!(
                local_u64(counter, 0),
                FLOOD,
                "every add from the predecessor"
            );
            ctx_destroy(ctx).expect("destroy");
            crate::init::finalize().expect("finalize");
        }

        /// Acceptance (#143, #144): at library level SERIALIZED a shareable
        /// context is Serialized (UCX: a locked worker) and another thread
        /// may use it while the first is outside the library; a PRIVATE
        /// context stays Single (UCX: `StWorker`) and the other thread is
        /// refused. UCX, or libfabric on a grant that provides SERIALIZED
        /// (`tcp;ofi_rxm` grants `FI_THREAD_SAFE`), np >= 1.
        #[test]
        #[ignore = "requires a PMIx DVM"]
        fn dvm_ctx_worker_mode_follows_serialized_level() {
            let provided =
                crate::init::init_thread(ThreadLevel::Serialized).expect("init_thread(SERIALIZED)");
            assert_eq!(provided, ThreadLevel::Serialized, "SERIALIZED provided");
            let me = crate::init::my_pe().expect("rank") as usize;
            let n = crate::init::n_pes().expect("size");
            let shareable = ctx_create(0).expect("shareable");
            let private = ctx_create(CTX_PRIVATE).expect("private");
            assert_eq!(threading_of(shareable), CtxThreading::Serialized);
            assert_eq!(threading_of(private), CtxThreading::Single);
            #[cfg(feature = "ucx")]
            {
                assert!(
                    !uses_st_worker(shareable),
                    "shareable at SERIALIZED: locked"
                );
                assert!(uses_st_worker(private), "PRIVATE: StWorker");
            }
            let slots = crate::symheap::malloc(8 * n).expect("slots");
            zero_words(slots, n);
            crate::barrier::barrier_all().expect("barrier 0");
            let at = heap_offset(slots) + 8 * me;
            let value = 0x5E00_0000_0000_0000_u64 | me as u64;
            // The main thread is outside the library (blocked in join).
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        for pe in 0..n {
                            crate::rma::ctx_putmem(shareable, pe, &value.to_ne_bytes(), at)
                                .expect("other thread's put on the shareable context");
                        }
                        crate::rma::ctx_quiet(shareable).expect("other thread's quiet");
                        assert!(matches!(
                            crate::rma::ctx_quiet(private),
                            Err(Error::Usage(_))
                        ));
                    })
                    .join()
                    .expect("other thread");
            });
            crate::barrier::barrier_all().expect("barrier 1");
            for writer in 0..n {
                assert_eq!(
                    local_u64(slots, writer),
                    0x5E00_0000_0000_0000_u64 | writer as u64,
                    "word from PE{writer}"
                );
            }
            ctx_destroy(private).expect("destroy PRIVATE");
            ctx_destroy(shareable).expect("destroy shareable");
            crate::init::finalize().expect("finalize");
        }

        /// How long [`dvm_ctx_multiple_private_contexts_run_concurrently`]
        /// waits for its threads before calling the run a deadlock.
        #[cfg(feature = "ucx")]
        const MT_DEADLINE: std::time::Duration = std::time::Duration::from_secs(60);

        /// Acceptance (#150, slice 25), UCX on a UCX built with
        /// `--enable-mt`, `UCX_TLS=tcp` (or `tcp,self`), np >= 2; the
        /// discriminating row runs the `progress-thread` build.
        ///
        /// - `init_thread(MULTIPLE)` provides MULTIPLE and publishes ucx-rs
        ///   `MultiWorker` as the default context; a shareable context is
        ///   Multi (`MultiWorker`), a PRIVATE one `StWorker`;
        /// - two threads per PE each create a PRIVATE context and put to the
        ///   successor PE at the same time: thread A runs three rounds of
        ///   eight large nbi puts (32 MiB each, the same bytes to the same
        ///   place) on its context and a `ctx_quiet` that waits for them;
        ///   meanwhile thread B completes small `ctx_putmem` +
        ///   `ctx_quiet` rounds on its own context. At least one whole B
        ///   round must start and finish inside one of A's quiets, and B's
        ///   slowest round must take under half of A's longest quiet (a
        ///   lock held across A's wait would park a B round for about a
        ///   whole A quiet): a blocked quiet on ctx A does not stop a put on
        ///   ctx B, `threads_intro.tex` item 3. Both threads first touch
        ///   their peer before the measured rounds. Every quiet returns,
        ///   under a deadlock bound;
        /// - both threads then use the one shareable context at once;
        /// - after a barrier every word from the predecessor is there.
        ///
        /// Red on main: `init_thread(MULTIPLE)` provides SERIALIZED there
        /// (the first assert). A mutant that holds one crate mutex across
        /// every context call (a mutex is not MULTIPLE) fails the window
        /// count. What it does not show: the window on shared memory
        /// (the large put lands in-call there, so it refuses any
        /// `UCX_TLS` but tcp / tcp,self).
        #[cfg(feature = "ucx")]
        #[test]
        #[ignore = "requires a PMIx DVM, an --enable-mt UCX and UCX_TLS=tcp"]
        fn dvm_ctx_multiple_private_contexts_run_concurrently() {
            use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
            use std::time::Instant;
            const BIG: usize = 32 << 20;
            const BIG_POSTS: usize = 8;
            const BIG_ROUNDS: usize = 3;
            const SMALL_WORDS: usize = 64;
            require_discriminating_transport();
            let provided =
                crate::init::init_thread(ThreadLevel::Multiple).expect("init_thread(MULTIPLE)");
            assert_eq!(
                provided,
                ThreadLevel::Multiple,
                "MULTIPLE provided (needs an --enable-mt UCX first in LD_LIBRARY_PATH)"
            );
            assert!(
                crate::init::with_hot(|hot| Ok(hot.transport.uses_multi_worker())).expect("hot"),
                "init_thread(MULTIPLE) publishes MultiWorker as the default context"
            );
            let me = crate::init::my_pe().expect("rank") as usize;
            let n = crate::init::n_pes().expect("size");
            let right = (me + 1) % n;
            let left = (me + n - 1) % n;
            let shareable = ctx_create(0).expect("shareable");
            assert_eq!(threading_of(shareable), CtxThreading::Multi);
            assert!(
                with_ctx(shareable, |object| Ok(object
                    .resources()
                    .uses_multi_worker()))
                .expect("live"),
                "a shareable context at MULTIPLE is MultiWorker"
            );
            // Layout: [BIG bytes for A][SMALL_WORDS words for B][2 words for
            // the shareable context's two threads].
            let big = crate::symheap::malloc(BIG + 8 * (SMALL_WORDS + 2)).expect("buffers");
            let base = heap_offset(big);
            let small = base + BIG;
            let shared_words = small + 8 * SMALL_WORDS;
            zero_words(big, (BIG + 8 * (SMALL_WORDS + 2)) / 8);
            crate::barrier::barrier_all().expect("barrier 0");

            let pattern: Vec<u8> = (0..BIG).map(|i| (i as u8) ^ (me as u8)).collect();
            // A's quiet epoch: odd while A is inside a ctx_quiet. Written by
            // A only (load + store, no RMW), read by B.
            let epoch = AtomicU64::new(0);
            let a_done = AtomicBool::new(false);
            let warmed = std::sync::Barrier::new(2);
            let started = Instant::now();
            let (longest_a_quiet, (inside, slowest_b_round)) = std::thread::scope(|scope| {
                let a = scope.spawn(|| {
                    let ctx = ctx_create(CTX_PRIVATE).expect("PRIVATE A");
                    assert!(
                        with_ctx(ctx, |object| Ok(object.resources().uses_st_worker()))
                            .expect("live"),
                        "PRIVATE stays StWorker at MULTIPLE"
                    );
                    // First touch (the context's wireup to `right`) before
                    // the measured rounds.
                    crate::rma::ctx_putmem(ctx, right, &[0_u8; 8], base).expect("A: warm-up");
                    crate::rma::ctx_quiet(ctx).expect("A: warm-up quiet");
                    warmed.wait();
                    let mut longest = std::time::Duration::ZERO;
                    for _ in 0..BIG_ROUNDS {
                        for _ in 0..BIG_POSTS {
                            // SAFETY: `pattern` lives, unmodified, past the
                            // quiet; every post writes the same bytes.
                            unsafe {
                                crate::rma::ctx_putmem_nbi(ctx, right, pattern.as_ptr(), BIG, base)
                            }
                            .expect("A: large nbi put");
                        }
                        let entered = epoch.load(AtomicOrdering::SeqCst) + 1;
                        epoch.store(entered, AtomicOrdering::SeqCst);
                        let quiet_started = Instant::now();
                        crate::rma::ctx_quiet(ctx).expect("A: ctx quiet");
                        longest = longest.max(quiet_started.elapsed());
                        epoch.store(entered + 1, AtomicOrdering::SeqCst);
                    }
                    a_done.store(true, AtomicOrdering::SeqCst);
                    ctx_destroy(ctx).expect("A: destroy");
                    longest
                });
                let b = scope.spawn(|| {
                    let ctx = ctx_create(CTX_PRIVATE).expect("PRIVATE B");
                    crate::rma::ctx_putmem(ctx, right, &[0_u8; 8], small).expect("B: warm-up");
                    crate::rma::ctx_quiet(ctx).expect("B: warm-up quiet");
                    warmed.wait();
                    let mut round = 0_u64;
                    let mut inside = 0_u64;
                    let mut slowest = std::time::Duration::ZERO;
                    while !a_done.load(AtomicOrdering::SeqCst) {
                        assert!(started.elapsed() < MT_DEADLINE, "B: deadlock bound");
                        let before = epoch.load(AtomicOrdering::SeqCst);
                        let round_started = Instant::now();
                        let word = 0xB000_0000_0000_0000_u64 | (me as u64) << 32 | round;
                        let at = small + 8 * (round as usize % SMALL_WORDS);
                        crate::rma::ctx_putmem(ctx, right, &word.to_ne_bytes(), at)
                            .expect("B: ctx put");
                        crate::rma::ctx_quiet(ctx).expect("B: ctx quiet");
                        slowest = slowest.max(round_started.elapsed());
                        // The whole round ran inside one of A's quiets.
                        if before % 2 == 1 && epoch.load(AtomicOrdering::SeqCst) == before {
                            inside += 1;
                        }
                        round += 1;
                    }
                    // Fill every slot with a final, known word.
                    for slot in 0..SMALL_WORDS {
                        let word = 0xBF00_0000_0000_0000_u64 | (me as u64) << 32 | slot as u64;
                        crate::rma::ctx_putmem(ctx, right, &word.to_ne_bytes(), small + 8 * slot)
                            .expect("B: final put");
                    }
                    crate::rma::ctx_quiet(ctx).expect("B: final quiet");
                    ctx_destroy(ctx).expect("B: destroy");
                    (inside, slowest)
                });
                let longest = a.join().expect("thread A");
                (longest, b.join().expect("thread B"))
            });
            assert!(started.elapsed() < MT_DEADLINE, "deadlock bound");
            eprintln!(
                "PE{me}: {inside} B rounds inside A's quiets; slowest B round {slowest_b_round:?}, \
                 longest A quiet {longest_a_quiet:?}; {:?} total",
                started.elapsed()
            );
            assert!(
                inside > 0,
                "PE{me}: no B round started and finished while A was blocked in ctx_quiet"
            );
            // A lock held across A's quiet would park the B round that
            // meets A's longest quiet for about that whole quiet; B's rounds
            // stay far shorter than it.
            assert!(
                slowest_b_round * 2 < longest_a_quiet,
                "PE{me}: a B round took {slowest_b_round:?}, against A's longest quiet \
                 {longest_a_quiet:?}: B was held up by A's wait"
            );
            // Both threads on the one shareable context at once.
            std::thread::scope(|scope| {
                for thread in 0..2_u64 {
                    scope.spawn(move || {
                        let word = 0x5C00_0000_0000_0000_u64 | (me as u64) << 8 | thread;
                        for _ in 0..100 {
                            crate::rma::ctx_putmem(
                                shareable,
                                right,
                                &word.to_ne_bytes(),
                                shared_words + 8 * thread as usize,
                            )
                            .expect("shareable put");
                            crate::rma::ctx_quiet(shareable).expect("shareable quiet");
                        }
                    });
                }
            });
            crate::barrier::barrier_all().expect("barrier 1");
            let local = crate::symheap::malloc_local_ptr(big).expect("local") as *const u8;
            // SAFETY: the allocation holds BIG bytes, written by the left
            // PE's completed (quieted) put before barrier 1.
            let landed = unsafe { std::slice::from_raw_parts(local, BIG) };
            let wrong = landed
                .iter()
                .enumerate()
                .filter(|(i, byte)| **byte != (*i as u8) ^ (left as u8))
                .count();
            assert_eq!(wrong, 0, "A's large put from PE{left}");
            for slot in 0..SMALL_WORDS {
                assert_eq!(
                    local_u64(big, BIG / 8 + slot),
                    0xBF00_0000_0000_0000_u64 | (left as u64) << 32 | slot as u64,
                    "B's word {slot} from PE{left}"
                );
            }
            for thread in 0..2 {
                assert_eq!(
                    local_u64(big, BIG / 8 + SMALL_WORDS + thread),
                    0x5C00_0000_0000_0000_u64 | (left as u64) << 8 | thread as u64,
                    "shareable-context word of thread {thread} from PE{left}"
                );
            }
            crate::barrier::barrier_all().expect("barrier 2");
            ctx_destroy(shareable).expect("destroy shareable");
            crate::init::finalize().expect("finalize");
        }

        /// How long the libfabric MULTIPLE DVM tests wait for their threads
        /// before calling the run a deadlock.
        #[cfg(feature = "libfabric")]
        const LF_MT_DEADLINE: std::time::Duration = std::time::Duration::from_secs(60);

        /// The libfabric lane kind of a live context (`"raw"`,
        /// `"safe-single"`, `"safe-shared"`).
        #[cfg(feature = "libfabric")]
        fn lf_kind(handle: CtxHandle) -> &'static str {
            with_ctx(handle, |object| Ok(object.resources().kind())).expect("live context")
        }

        /// Acceptance (#151, slice 26): libfabric `tcp;ofi_rxm` with manual
        /// data progress, np >= 2, with and without the `progress-thread`
        /// feature.
        ///
        /// - `init_thread(MULTIPLE)` provides MULTIPLE (the provider grants
        ///   `FI_THREAD_SAFE`), and the default context is the
        ///   `SafeDomain` stack; PRIVATE contexts are one-thread lanes on
        ///   `SafeDomain` handles, a shareable one a `Shareable` lane;
        /// - on PE0 two threads each create a PRIVATE context: thread A
        ///   posts an nbi put to the last PE, which then makes no library
        ///   call for [`STALL`], and blocks in `ctx_quiet` on it; meanwhile
        ///   thread B completes `ctx_putmem` + `ctx_quiet` rounds to PE0
        ///   itself on its own context (their completion needs PE0's
        ///   default endpoint progressed, which every context wait does).
        ///   Without `progress-thread` A's quiet must take at least
        ///   [`FAST`] (else the run did not discriminate), at least one
        ///   whole B round must start and finish inside it, and no B round
        ///   may take [`FAST`]: a blocked quiet on context A does not stop
        ///   a put on context B (`threads_intro.tex` item 3). With the
        ///   progress thread the stalled PE still progresses, so A's quiet
        ///   is short and only the data is checked. Both threads touch
        ///   their peer first; every wait is bounded by [`LF_MT_DEADLINE`];
        /// - then two threads on every PE use the one shareable context at
        ///   once, and the default context at once (puts, fetch-adds,
        ///   quiets);
        /// - every word and every count lands.
        ///
        /// Red on main: `init_thread(MULTIPLE)` provides SERIALIZED there
        /// (the first assert). A mutant that holds one crate mutex across
        /// every context call (a mutex is not MULTIPLE) fails the window
        /// count. What it does not show: progress of a PRIVATE nbi that its
        /// creator abandons while blocked outside the library (design §3;
        /// slice 27 checks the SOS `mt_*` tests for it).
        #[cfg(feature = "libfabric")]
        #[test]
        #[ignore = "requires a PMIx DVM with >= 2 PEs and FI_PROVIDER=tcp;ofi_rxm"]
        fn dvm_lf_multiple_private_contexts_run_concurrently() {
            use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
            use std::time::Instant;
            const SMALL_WORDS: usize = 64;
            const SHARED_ROUNDS: u64 = 100;
            require_discriminating_transport();
            let provided =
                crate::init::init_thread(ThreadLevel::Multiple).expect("init_thread(MULTIPLE)");
            assert_eq!(
                provided,
                ThreadLevel::Multiple,
                "MULTIPLE provided on tcp;ofi_rxm (an FI_THREAD_SAFE grant)"
            );
            assert_eq!(
                crate::init::query_thread().expect("query"),
                ThreadLevel::Multiple
            );
            assert!(
                crate::init::with_hot(|hot| Ok(hot.transport.uses_safe_domain())).expect("hot"),
                "init_thread(MULTIPLE) publishes the SafeDomain stack"
            );
            let me = crate::init::my_pe().expect("rank") as usize;
            let n = crate::init::n_pes().expect("size");
            let right = (me + 1) % n;
            let left = (me + n - 1) % n;
            let shareable = ctx_create(0).expect("shareable");
            assert_eq!(lf_kind(shareable), "safe-shared");
            assert!(n >= 2, "needs at least 2 PEs (saw {n})");
            let stalled = n - 1;
            // Words: [0] A's warm-up, [1] A's put to the stalled PE,
            // [2..2 + SMALL_WORDS] B's words, then 2 for the shareable
            // context's threads, 2 for the default context's, 1 counter.
            const WORDS: usize = 2 + SMALL_WORDS + 2 + 2 + 1;
            let words = crate::symheap::malloc(8 * WORDS).expect("buffers");
            let base = heap_offset(words);
            let small = base + 16;
            let shared_words = small + 8 * SMALL_WORDS;
            let default_words = shared_words + 16;
            let counter = default_words + 16;
            let value_a: u64 = 0xA0A0_A0A0_0000_0151;
            zero_words(words, WORDS);
            crate::barrier::barrier_all().expect("barrier 0");

            // The window, on PE0 only: thread A blocks in a ctx_quiet on a
            // put to the stalled PE (which makes no library call for
            // STALL), while thread B completes put + quiet rounds to PE0
            // itself on its own PRIVATE context. A's quiet epoch is odd
            // while A is inside it (written by A only: load + store, no RMW).
            let epoch = AtomicU64::new(0);
            let a_done = AtomicBool::new(false);
            let started = Instant::now();
            if me == 0 {
                let warmed = std::sync::Barrier::new(3);
                let go = std::sync::Barrier::new(3);
                let (quiet_a, (inside, slowest_b_round, rounds)) = std::thread::scope(|scope| {
                    let a = scope.spawn(|| {
                        let ctx = ctx_create(CTX_PRIVATE).expect("PRIVATE A");
                        assert_eq!(lf_kind(ctx), "safe-single", "PRIVATE is a one-thread lane");
                        // Warm-up while the stalled PE still progresses
                        // (it waits in barrier 1).
                        crate::rma::ctx_putmem(ctx, stalled, &1_u64.to_ne_bytes(), base)
                            .expect("A: warm-up");
                        crate::rma::ctx_quiet(ctx).expect("A: warm-up quiet");
                        warmed.wait();
                        go.wait();
                        let source = value_a.to_ne_bytes();
                        // SAFETY: `source` lives, unmodified, past the quiet.
                        unsafe {
                            crate::rma::ctx_putmem_nbi(ctx, stalled, source.as_ptr(), 8, base + 8)
                        }
                        .expect("A: nbi put to the stalled PE");
                        epoch.store(1, AtomicOrdering::SeqCst);
                        let quiet_started = Instant::now();
                        crate::rma::ctx_quiet(ctx).expect("A: ctx quiet");
                        let quiet = quiet_started.elapsed();
                        epoch.store(2, AtomicOrdering::SeqCst);
                        a_done.store(true, AtomicOrdering::SeqCst);
                        ctx_destroy(ctx).expect("A: destroy");
                        quiet
                    });
                    let b = scope.spawn(|| {
                        let ctx = ctx_create(CTX_PRIVATE).expect("PRIVATE B");
                        assert_eq!(lf_kind(ctx), "safe-single");
                        crate::rma::ctx_putmem(ctx, 0, &[0_u8; 8], small).expect("B: warm-up");
                        crate::rma::ctx_quiet(ctx).expect("B: warm-up quiet");
                        warmed.wait();
                        go.wait();
                        let mut round = 0_u64;
                        let mut inside = 0_u64;
                        let mut slowest = std::time::Duration::ZERO;
                        while !a_done.load(AtomicOrdering::SeqCst) {
                            assert!(started.elapsed() < LF_MT_DEADLINE, "B: deadlock bound");
                            let before = epoch.load(AtomicOrdering::SeqCst);
                            let round_started = Instant::now();
                            let word = 0xB000_0000_0000_0000_u64 | round;
                            let at = small + 8 * (round as usize % SMALL_WORDS);
                            crate::rma::ctx_putmem(ctx, 0, &word.to_ne_bytes(), at)
                                .expect("B: ctx put");
                            crate::rma::ctx_quiet(ctx).expect("B: ctx quiet");
                            slowest = slowest.max(round_started.elapsed());
                            // The whole round ran inside A's quiet.
                            if before == 1 && epoch.load(AtomicOrdering::SeqCst) == 1 {
                                inside += 1;
                            }
                            round += 1;
                        }
                        for slot in 0..SMALL_WORDS {
                            let word = 0xBF00_0000_0000_0000_u64 | slot as u64;
                            crate::rma::ctx_putmem(ctx, 0, &word.to_ne_bytes(), small + 8 * slot)
                                .expect("B: final put");
                        }
                        crate::rma::ctx_quiet(ctx).expect("B: final quiet");
                        ctx_destroy(ctx).expect("B: destroy");
                        (inside, slowest, round)
                    });
                    warmed.wait();
                    crate::barrier::barrier_all().expect("barrier 1");
                    // Let the stalled PE leave the barrier and stop progressing.
                    std::thread::sleep(PROGRESS_WINDOW);
                    go.wait();
                    let quiet = a.join().expect("thread A");
                    (quiet, b.join().expect("thread B"))
                });
                eprintln!(
                    "PE0: quiet(A) on the stalled PE {quiet_a:?}; {rounds} B rounds, {inside} \
                     inside it, slowest {slowest_b_round:?}"
                );
                #[cfg(not(feature = "progress-thread"))]
                {
                    assert!(
                        quiet_a >= FAST,
                        "quiet(A) took only {quiet_a:?}: A's put was not outstanding, so this \
                         run did not discriminate (is progress manual?)"
                    );
                    assert!(
                        inside > 0,
                        "no B round started and finished while A was blocked in ctx_quiet"
                    );
                    assert!(
                        slowest_b_round < FAST,
                        "a B round took {slowest_b_round:?}: B was held up by A's wait"
                    );
                }
                for slot in 0..SMALL_WORDS {
                    assert_eq!(
                        local_u64(words, 2 + slot),
                        0xBF00_0000_0000_0000_u64 | slot as u64,
                        "B's slot {slot}"
                    );
                }
                crate::barrier::barrier_all().expect("barrier 2");
            } else if me == stalled {
                crate::barrier::barrier_all().expect("barrier 1");
                // No library call: this PE's default endpoint does not
                // progress (without the progress thread).
                std::thread::sleep(STALL);
                crate::barrier::barrier_all().expect("barrier 2");
                assert_eq!(
                    local_u64(words, 1),
                    value_a,
                    "A's put landed after its quiet"
                );
            } else {
                crate::barrier::barrier_all().expect("barrier 1");
                crate::barrier::barrier_all().expect("barrier 2");
            }
            assert!(started.elapsed() < LF_MT_DEADLINE, "deadlock bound");
            // Both threads on the one shareable context, and on the default
            // context, at once.
            std::thread::scope(|scope| {
                for thread in 0..2_u64 {
                    scope.spawn(move || {
                        let word = 0x5C00_0000_0000_0000_u64 | (me as u64) << 8 | thread;
                        for _ in 0..SHARED_ROUNDS {
                            assert!(started.elapsed() < LF_MT_DEADLINE, "shared: deadlock bound");
                            crate::rma::ctx_putmem(
                                shareable,
                                right,
                                &word.to_ne_bytes(),
                                shared_words + 8 * thread as usize,
                            )
                            .expect("shareable put");
                            crate::rma::ctx_quiet(shareable).expect("shareable quiet");
                            crate::rma::putmem(
                                right,
                                &(word ^ 0xD).to_ne_bytes(),
                                default_words + 8 * thread as usize,
                            )
                            .expect("default put");
                            crate::rma::atomic_fadd::<u64>(right, counter, 1)
                                .expect("default fetch-add");
                            crate::rma::quiet().expect("default quiet");
                        }
                    });
                }
            });
            crate::barrier::barrier_all().expect("barrier 3");
            for thread in 0..2_u64 {
                let word = 0x5C00_0000_0000_0000_u64 | (left as u64) << 8 | thread;
                assert_eq!(
                    local_u64(words, 2 + SMALL_WORDS + thread as usize),
                    word,
                    "PE{me}: shareable word {thread} from PE{left}"
                );
                assert_eq!(
                    local_u64(words, 2 + SMALL_WORDS + 2 + thread as usize),
                    word ^ 0xD,
                    "PE{me}: default word {thread} from PE{left}"
                );
            }
            assert_eq!(
                local_u64(words, 2 + SMALL_WORDS + 4),
                2 * SHARED_ROUNDS,
                "PE{me}: every fetch-add from PE{left}'s two threads"
            );
            ctx_destroy(shareable).expect("destroy shareable");
            crate::init::finalize().expect("finalize");
        }

        /// Acceptance (#151): a domain grant that is not `FI_THREAD_SAFE`
        /// makes `init_thread(MULTIPLE)` return a lower level (Ok, which the
        /// C shim maps to 0), and the library keeps working (`my_pe`,
        /// `n_pes`, a put + barrier, a context). Two launches, chosen by the
        /// test-build-only knobs `FiConfig::from_env` reads:
        ///
        /// - `FI_PROVIDER=sockets OPENSHMEM_RS_TEST_FI_FORCE_HINT=domain`:
        ///   sockets grants exactly `FI_THREAD_DOMAIN`, libfabric-rs's
        ///   `SafeDomain::new` refuses it (a real grant, a real refusal),
        ///   and SERIALIZED is provided. A `progress-thread` build also
        ///   needs `OPENSHMEM_RS_PROGRESS_THREAD=0` here: with the thread
        ///   on, init refuses any grant that is not SAFE (#59, unchanged
        ///   here; no progress handle exists for the thread);
        /// - `FI_PROVIDER='tcp;ofi_rxm' OPENSHMEM_RS_TEST_FI_FAKE_GRANT=fid`:
        ///   the level decision sees FID, the wrap is skipped, and
        ///   FUNNELED is provided.
        ///
        /// Red on a mutant that ignores the fake grant (the FID launch then
        /// opens the SafeDomain stack: the `uses_safe_domain` assert) and on
        /// one that fails init when `SafeDomain::new` refuses (the sockets
        /// launch: the `init_thread` expect).
        #[cfg(feature = "libfabric")]
        #[test]
        #[ignore = "requires a PMIx DVM and the env described in the doc comment"]
        fn dvm_lf_multiple_on_a_grant_that_is_not_safe_provides_a_lower_level() {
            let forced = std::env::var(crate::transport::libfabric::TEST_ENV_FORCE_HINT).ok();
            let faked = std::env::var(crate::transport::libfabric::TEST_ENV_FAKE_GRANT).ok();
            let expect = match (forced.as_deref(), faked.as_deref()) {
                (Some("domain"), None) => ThreadLevel::Serialized,
                (None, Some("fid")) => ThreadLevel::Funneled,
                other => panic!(
                    "set OPENSHMEM_RS_TEST_FI_FORCE_HINT=domain (with FI_PROVIDER=sockets) or \
                     OPENSHMEM_RS_TEST_FI_FAKE_GRANT=fid; saw {other:?}"
                ),
            };
            let provided = crate::init::init_thread(ThreadLevel::Multiple)
                .expect("a grant that is not SAFE must not fail init");
            assert!(
                !crate::init::with_hot(|hot| Ok(hot.transport.uses_safe_domain())).expect("hot"),
                "no SafeDomain stack without a SAFE grant"
            );
            assert_eq!(provided, expect);
            assert_ne!(provided, ThreadLevel::Multiple);
            assert_eq!(crate::init::query_thread().expect("query"), expect);
            let me = crate::init::my_pe().expect("my_pe after a lower level") as usize;
            let n = crate::init::n_pes().expect("n_pes");
            assert!(me < n);
            let right = (me + 1) % n;
            let left = (me + n - 1) % n;
            let slots = crate::symheap::malloc(16).expect("slots");
            zero_words(slots, 2);
            crate::barrier::barrier_all().expect("barrier 0");
            let word = 0x10E0_0000_0000_0000_u64 | me as u64;
            crate::rma::putmem(right, &word.to_ne_bytes(), heap_offset(slots)).expect("put");
            let ctx = ctx_create(0).expect("context at the lower level");
            assert_eq!(lf_kind(ctx), "raw");
            crate::rma::ctx_putmem(
                ctx,
                right,
                &(word ^ 1).to_ne_bytes(),
                heap_offset(slots) + 8,
            )
            .expect("ctx put");
            crate::rma::ctx_quiet(ctx).expect("ctx quiet");
            crate::barrier::barrier_all().expect("barrier 1");
            assert_eq!(local_u64(slots, 0), 0x10E0_0000_0000_0000_u64 | left as u64);
            assert_eq!(
                local_u64(slots, 1),
                (0x10E0_0000_0000_0000_u64 | left as u64) ^ 1
            );
            println!("lf-multiple-lower: PE{me} provided={}", provided.as_str());
            ctx_destroy(ctx).expect("destroy");
            crate::init::finalize().expect("finalize");
        }

        /// How many contexts [`dvm_ctx_many_contexts_created_and_used`]
        /// keeps live per PE: past the 48 that libfabric `tcp;ofi_rxm` 1.22
        /// allowed while every counter had a wait object (#176).
        const MANY: usize = 64;

        /// #176: every PE creates [`MANY`] contexts and keeps them live,
        /// then on each one posts an add to every PE (the context's first
        /// touch: one lazy connection per peer, all PEs at once) and puts
        /// a word into the successor's slot for it, then quiets that
        /// context. Asserts every create and operation succeeds, and after
        /// a barrier that every PE's counter is `n * MANY` and every slot
        /// holds the predecessor's word. Any transport, np >= 1.
        ///
        /// On libfabric `tcp;ofi_rxm` with counters opened `FI_WAIT_UNSPEC`
        /// (main before #176) the 49th create fails with `-FI_EINVAL`; with
        /// 32 live contexts first touch already fails at the 17th. Does not
        /// show where the new limit is (the PR body has the measured one).
        ///
        /// Memory on libfabric 1.22.0 `tcp;ofi_rxm`: each context endpoint
        /// preposts 4096 receive buffers of 16 KiB (about 135 MB per
        /// context per PE at the defaults, so about 9 GB per PE here).
        /// `FI_OFI_RXM_MSG_RX_SIZE=16` (prterun `-x`) shrinks that to
        /// about 18 MB; the wait-fd behaviour does not depend on it.
        #[test]
        #[ignore = "requires a PMIx DVM"]
        fn dvm_ctx_many_contexts_created_and_used() {
            crate::init::init().expect("init");
            let me = crate::init::my_pe().expect("rank") as usize;
            let n = crate::init::n_pes().expect("size");
            // Word 0: the add counter; words 1..=MANY: one slot per context.
            let words = crate::symheap::malloc(8 * (MANY + 1)).expect("symmetric words");
            zero_words(words, MANY + 1);
            let base = heap_offset(words);
            crate::barrier::barrier_all().expect("barrier 0");
            let contexts: Vec<CtxHandle> = (0..MANY)
                .map(|i| {
                    ctx_create(0)
                        .unwrap_or_else(|e| panic!("PE{me}: ctx_create #{} of {MANY}: {e}", i + 1))
                })
                .collect();
            let next = (me + 1) % n;
            for (i, &ctx) in contexts.iter().enumerate() {
                for pe in 0..n {
                    crate::rma::ctx_atomic_post::<u64>(
                        ctx,
                        crate::transport::AmoPostOp::Add,
                        pe,
                        base,
                        1,
                    )
                    .unwrap_or_else(|e| panic!("PE{me}: add to PE{pe} on context #{}: {e}", i + 1));
                }
                let word = ((me as u64) << 32) | i as u64;
                crate::rma::ctx_putmem(ctx, next, &word.to_ne_bytes(), base + 8 * (i + 1))
                    .unwrap_or_else(|e| panic!("PE{me}: put on context #{}: {e}", i + 1));
                crate::rma::ctx_quiet(ctx)
                    .unwrap_or_else(|e| panic!("PE{me}: quiet on context #{}: {e}", i + 1));
            }
            crate::barrier::barrier_all().expect("barrier 1");
            assert_eq!(
                local_u64(words, 0),
                (n * MANY) as u64,
                "PE{me}: one add per context from every PE"
            );
            let prev = (me + n - 1) % n;
            for i in 0..MANY {
                assert_eq!(
                    local_u64(words, i + 1),
                    ((prev as u64) << 32) | i as u64,
                    "PE{me}: slot {i} from PE{prev}"
                );
            }
            for ctx in contexts {
                ctx_destroy(ctx).expect("destroy");
            }
            crate::init::finalize().expect("finalize");
        }
    }
}
