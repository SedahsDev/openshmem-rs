//! PMIx-backed OpenSHMEM process lifecycle.
//!
//! A process must call [`init`] before [`my_pe`] or [`n_pes`], and should call
//! [`finalize`] exactly once when it is done. The latter is safe to call more
//! than once. This module explicitly calls `PmixClient::disconnect`: dropping a
//! `pmix-rs` client does not finalize the PMIx session. Non-blocking
//! requests ([`crate::rma::RmaRequest`] and `coll::CollectiveRequest`) use the
//! transport and the symmetric heap and must be dropped before
//! [`finalize`]; see its documentation for the bounded-wait teardown barrier.
//! Posted AMOs ([`crate::rma::atomic_add_post`] and friends) need no such
//! care: they carry no request handle, and [`finalize`]'s peer-close
//! sequence completes them — an implicit quiet, as SHMEM's finalize
//! performs.
//!
//! ## Post-init lock freedom: the hot snapshot
//!
//! After [`init`] completes, the **default context's** resources are
//! immutable until [`finalize`] begins: the peer set, transport, worker,
//! UCC runtime (feature `collectives`), and heap. Non-default
//! communication contexts own theirs ([`crate::ctx`]): a context is
//! created and destroyed after init, but never adds to or changes the
//! default context's resources, and the no-ctx path never looks at
//! them. Every post-init hot-path
//! call (RMA, AMO, `quiet`, collectives, `my_pe`/`n_pes`, the read-only
//! symheap helpers) therefore resolves through [`HotContext`] — a snapshot
//! published once at the end of [`init`] and read through a single
//! `AtomicPtr` load — and takes **no lifecycle lock at all**. In the
//! default build, [`init`] and [`init_thread`]`(SINGLE|FUNNELED)` run the
//! UCX worker `ThreadMode::Single` behind a lock-free `StWorker`, so that
//! hot call takes **zero locks of any kind**. [`init_thread`]`(SERIALIZED)`
//! in the same binary publishes `LockedWorker` on UCX: every worker touch
//! takes that mutex, including `quiet`'s flush. On libfabric the same
//! request only changes the `fi_getinfo` threading hint
//! (`FI_THREAD_DOMAIN`); no crate lock is added at any level. With the
//! opt-in `progress-thread` feature (#61) the UCX worker is Serialized
//! behind the same mutex on every init, and the advertised level is not
//! raised. That is the cost that keeps the feature off by default.
//!
//! The `STATE` mutex below is lifecycle-only: [`init`], [`finalize`], and the
//! heap-mutating symheap entry points (`malloc`/`free`) take it; nothing on
//! the per-operation path does. This permanently removes the re-entrancy
//! class where a blocking collective's transport progress loop re-entered
//! the lifecycle mutex (#43): a collective wait now drives the worker
//! through the snapshot's transport, and no hot-path code holds `STATE`.
//!
//! ## Threading contract
//!
//! [`init`] provides FUNNELED (decision D1): other threads may exist, but
//! only the thread that called [`init`] or [`init_thread`] may call the
//! library. That path's UCX worker is `ThreadMode::Single` behind
//! `StWorker`, so there is no worker mutex. Cross-thread request access
//! is undefined behavior. [`init_thread`]`(SERIALIZED)` provides
//! SERIALIZED when the transport's grant supports it — UCX: a Serialized
//! (or Multi) worker, published as `LockedWorker`; libfabric: a
//! `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` domain. Then another thread may
//! call while the first is outside the library, and calls must not
//! overlap. `init` and `finalize` stay on the same thread. A SERIALIZED
//! or MULTIPLE request that the grant cannot support is reported as the
//! highest level it does support (SERIALIZED or FUNNELED), and init still
//! succeeds. [`init_thread`]`(MULTIPLE)` provides MULTIPLE on both
//! transports when the grant implements it without a crate mutex:
//! - UCX, when UCX grants the default worker `ThreadMode::Multi` (a UCX
//!   built `--enable-mt`, #150): the default context is then ucx-rs
//!   `MultiWorker` with `Shareable` state;
//! - libfabric, with a GRANTED `FI_THREAD_SAFE` domain (`tcp;ofi_rxm`
//!   grants it, #151): init then builds the default context, and every
//!   context, on libfabric-rs's `SafeDomain` handles with `Shareable`
//!   state.
//!
//! Any threads may then call at once. A non-MT UCX and any other
//! libfabric grant answer SERIALIZED or FUNNELED. [`init`] never provides
//! more than FUNNELED. Both
//! transports answer through `Transport::provided_thread_level` and
//! [`crate::thread::ThreadLevel::granted`]. The `progress-thread` feature
//! keeps the UCX worker Serialized (libfabric: `FI_THREAD_SAFE`)
//! internally at SINGLE/FUNNELED and does not raise the advertised level. The level is an
//! `AtomicI32` the no-ctx path does not load. The snapshot's lock-free
//! reads are safe because publication happens-before [`init`] returns,
//! and the snapshot allocation is never freed (see [`finalize`]'s leak
//! note).
//!
//! Per-context bookkeeping (UCX's released-nbi count and endpoint slots;
//! libfabric's posted / drained counts, completion inbox and read-fence
//! tables) is typed by a state model (`crate::transport::state`):
//! `OneThread` (`Cell` / `RefCell` / `OnceCell`) for every context one
//! thread at a time enters, including the default one below MULTIPLE,
//! and `Shareable` (atomics, a per-context mutex, `OnceLock`, libfabric's
//! per-epoch completion ledger) for a shareable context at MULTIPLE, for
//! the UCX default context's released-nbi count on the Multi worker, and
//! for the libfabric MULTIPLE default context. The model is a type
//! parameter chosen at init (UCX: a separate field on the default
//! transport, chosen by the handle init published), so FUNNELED pays no
//! lock and no atomic read-modify-write for it. No data-plane wait runs
//! with
//! the lifecycle mutex held (malloc/free and `ctx_destroy` release it
//! first; test builds check every wait, `assert_lifecycle_released`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use pmix::events::NotificationFn as _;
use pmix::{PmixClient, RANK_WILDCARD, get_value};

use crate::bootstrap::{PeerConnection, handshake};
use crate::error::{Error, Result};
use crate::symheap::SymHeap;
use crate::transport::{Backend, Transport};

pub(crate) struct ShmemState {
    // Fields are dropped in declaration order — the ordering `finalize`
    // relies on for sound teardown. Drop peer handles first, then the
    // heap (its registered segments need the live backend), and finally
    // the transport that owns their worker/context or domain (the UCX
    // worker field drops before the context field: `ucp_worker_destroy`
    // runs before `ucp_cleanup`). `finalize` only drops this state once
    // the transport's outstanding-request ledger has drained, so no
    // request can outlive the backend resources it was posted on.
    //
    // The peers, transport, and collectives runtime are `Arc`-shared with
    // the [`HotContext`] snapshot (the same live objects, not copies):
    // the snapshot needs them for lock-free reads, and the backend
    // handles cannot have a second owner. Ownership for teardown
    // purposes still lives HERE — `finalize` runs the fence-ordered
    // teardown through this state — but the snapshot's clones (leaked at
    // finalize, see [`finalize`]) keep the underlying allocations alive
    // until process exit, so the Drop-driven destruction below becomes
    // process-exit work rather than finalize work. Every destruction step
    // driven by explicit FFI calls (backend peer close, PMIx fence, PMIx
    // disconnect) still runs at finalize.
    /// The opt-in dedicated progress thread (#61). FIRST, so even a
    /// plain drop of the state joins the thread (dropping its worker
    /// clone) before any endpoint, the heap registration, or the
    /// transport is released; `finalize` also stops it explicitly at the
    /// start of the committed teardown.
    #[cfg(feature = "progress-thread")]
    pub(crate) progress: Option<crate::progress::ProgressThread>,
    pub(crate) peers: BTreeMap<u32, Arc<PeerConnection<Backend>>>,
    pub(crate) heap: SymHeap,
    /// The executable's registered data segment (global and static
    /// variables, #69): a backend registration like the heap's, so it is
    /// declared before the transport too.
    pub(crate) data: crate::dataseg::DataSegment,
    pub(crate) transport: Arc<Backend>,
    #[cfg(feature = "collectives")]
    pub(crate) collectives: Option<Arc<crate::coll::Runtime>>,
    client: PmixClient,
    /// The `shmem_global_exit` PMIx event handler reference (registered
    /// at init, see [`register_exit_event_handler`]); deregistered in
    /// [`finalize`]'s committed teardown before the client disconnects.
    exit_handler: Option<pmix::events::EventHandlerRef>,
    /// The non-default communication contexts' per-init record (the peer
    /// directory they connect from). The contexts themselves live in
    /// [`crate::ctx`]'s table; [`finalize`] destroys every one still
    /// there. The default context is [`Self::transport`] itself, not an
    /// entry here. The no-ctx path does not look this up.
    pub(crate) user_contexts: crate::ctx::CtxRegistry,
}

// SAFETY: the ONLY reason this impl exists is the process-global `STATE`
// static: `OnceLock<Mutex<Option<ShmemState>>>` requires
// `Mutex<ShmemState>: Sync`, which requires `ShmemState: Send`. The impl
// is unconditional (it does not consult field bounds — the transport and
// peers inside are deliberately `!Send`/`!Sync` UCX-backed types), and it
// is sound ONLY because `ShmemState` is `pub(crate)` — nothing public
// returns it, and no safe path exists to move it to another thread. A
// move would already violate the crate's threading contract (FUNNELED:
// only the init thread may call the library, and the default worker is
// ThreadMode::Single, master-thread-only, including the last drop;
// SERIALIZED: another thread may call only when the first is outside,
// not concurrently; the UCX worker mutex, or the libfabric
// FI_THREAD_DOMAIN/FI_THREAD_SAFE grant, covers the backend handles,
// and the program's serialization orders the crate's own `Cell` state).
// This impl
// is the consumer-boundary assertion for that contract; it is NOT a
// license to touch the PE's state concurrently, and there is deliberately
// no `Sync` impl — none of the statics in this crate require it.
//
// Re-audited for MULTIPLE (#150; UCX on a `ThreadMode::Multi` grant):
// this value is still only reached under the `STATE` mutex (malloc/free,
// ctx_create/destroy, finalize), and `init`/`finalize` stay on one thread
// (`threads_intro.tex` item 1). What other threads touch concurrently is
// the `Arc`-shared snapshot half: the transport's `MultiWorker` handle
// (`Send + Sync`, built only on a checked MULTI grant), its `Shareable`
// released-nbi count (an atomic; the `OneThread` `Cell` is never touched
// on that handle), the mutex-guarded UCX context, and the peers'
// endpoints and rkeys on that worker, which a MULTI worker lets UCX enter
// from any thread (the worker lock is taken inside each call). Shareable
// contexts carry `Shareable` state and their own Multi worker; PRIVATE
// ones stay on their creator. Collectives and heap management are
// ordered by the program (`threads_intro.tex` item 5).
//
// MULTIPLE (libfabric, a granted FI_THREAD_SAFE domain, #151): several
// threads then enter at once, but only through the immutable hot snapshot
// (its transport's `SafeDomain` stack is `Sync`: libfabric-rs's
// `SafeEp`/`SafeCq`/`SafeCntr`, `Shareable` ledgers, both pinned at
// compile time in transport/libfabric.rs) and through `crate::ctx`'s
// table; the `!Sync` `Cell`/`RefCell` fields of `FiTransport` (heap
// record, address list, auto-progress state) are written at init only and
// read under the lifecycle mutex. Below MULTIPLE libfabric's
// `Cell`/`RefCell` state keeps the SERIALIZED argument above.
unsafe impl Send for ShmemState {}

/// Everything the post-init API surface needs, immutable until `finalize`.
///
/// Published at the END of [`init`] (after bootstrap and — under the
/// `collectives` feature — UCC runtime creation), so a racing first hot call
/// that observes a non-null [`HOT`] sees a fully built context. Never
/// mutated afterwards; torn down only by [`finalize`] swapping [`HOT`] to
/// null.
///
/// The dense `peers` table replaces the `BTreeMap` walk on the hot path: PE
/// numbers are `0..size`, so peer resolution is one array index. The
/// transport and (with `collectives`) the UCC runtime are the same `Arc`'d
/// objects [`ShmemState`] owns. The heap geometry fields back the read-only
/// symheap helpers (`heap_base`, `malloc_local_ptr` validation) without
/// touching the mutable allocator in `ShmemState`.
pub(crate) struct HotContext {
    pub(crate) rank: u32,
    pub(crate) size: usize,
    /// Dense peer table indexed by PE number (`0..size`, all `Some` for a
    /// successfully bootstrapped job; `None`/out-of-range means "PE not in
    /// the job").
    pub(crate) peers: Vec<Option<Arc<PeerConnection<Backend>>>>,
    pub(crate) transport: Arc<Backend>,
    #[cfg(feature = "collectives")]
    pub(crate) collectives: Option<Arc<crate::coll::Runtime>>,
    /// This PE's symmetric-heap base address (immutable geometry).
    pub(crate) heap_base: u64,
    /// The user-visible heap capacity in bytes, excluding the internal
    /// block registered past it (immutable geometry; the RMA bound).
    pub(crate) heap_capacity: usize,
    /// The native barrier engine's state (#75): the offset of its
    /// reserved symmetric counter block and this PE's consumed counts,
    /// plus the native collective framework's state (#80) in the same
    /// reserved block.
    pub(crate) barrier: crate::barrier::SyncState,
    /// This PE's data-segment base and size (immutable geometry; size 0 =
    /// no data segment) — the resolver's second region
    /// ([`crate::addr::resolve`]).
    pub(crate) data_base: u64,
    pub(crate) data_size: usize,
}

/// The published [`HotContext`] snapshot: null = not initialized / torn down.
///
/// Points at a `Box<HotContext>` — the classic atomic-published-immutable
/// pattern, implemented locally:
///
/// - publish ([`init`]): `Box::into_raw(Box::new(ctx))` then
///   `store(ptr, Release)`;
/// - hot read ([`with_hot`]): `load(Acquire)`; null → `Error::NotInitialized`,
///   else dereference — no refcount touch and no reader counter is needed,
///   because the only writer ([`finalize`]) NEVER frees the allocation:
///   it swaps in null and either restores the snapshot (nothing-torn-down
///   refusal) or deliberately leaks it (committed teardown; see
///   [`leak_hot`]). A snapshot that is never dropped cannot race a
///   concurrent reader's in-flight reference, so the dereference is valid
///   forever. (An `Arc<HotContext>` wrapper would only exist to support
///   refcounted clones by readers — exactly what the leak decision makes
///   unnecessary; clippy's `redundant_allocation` caught that vestige.)
///   The cost is one bounded `HotContext` leak per process (init/finalize
///   run once per process); documented as the explicit decision at
///   [`finalize`].
static HOT: AtomicPtr<HotContext> = AtomicPtr::new(std::ptr::null_mut());

static STATE: OnceLock<Mutex<Option<ShmemState>>> = OnceLock::new();

/// How long [`finalize`] waits for outstanding non-blocking RMA requests to
/// be dropped before refusing to tear down with [`Error::Usage`] (nothing
/// is destroyed on the refusal; see [`finalize`]'s documentation). The
/// backend peer-close drain has its own constant inside the backend.
const FINALIZE_REQUEST_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Poll interval for the [`finalize`] outstanding-request drain.
const FINALIZE_REQUEST_DRAIN_POLL: std::time::Duration = std::time::Duration::from_millis(1);

fn state() -> &'static Mutex<Option<ShmemState>> {
    STATE.get_or_init(|| Mutex::new(None))
}

/// The lifecycle `STATE` mutex guard.
///
/// A plain newtype over the `MutexGuard` in release builds. Test builds
/// also count, per thread, the guards this thread holds, so
/// [`assert_lifecycle_released`] can prove that no data-plane wait
/// (quiet, a barrier signal wait, a lock or `wait_until` poll) runs with
/// the lifecycle mutex held: malloc/free release it before their
/// implicit barrier, `ctx_destroy` before its implicit quiet, and
/// `clear_lock` never takes it (design §3; slice 21). `init` and
/// `finalize` hold it across their own bootstrap and teardown waits by
/// design (they are the lifecycle, and no other library call may run
/// concurrently with them).
struct LifecycleGuard(std::sync::MutexGuard<'static, Option<ShmemState>>);

impl LifecycleGuard {
    fn new(guard: std::sync::MutexGuard<'static, Option<ShmemState>>) -> Self {
        #[cfg(test)]
        LIFECYCLE_HELD.with(|held| held.set(held.get() + 1));
        Self(guard)
    }
}

impl Drop for LifecycleGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        LIFECYCLE_HELD.with(|held| held.set(held.get() - 1));
    }
}

impl std::ops::Deref for LifecycleGuard {
    type Target = Option<ShmemState>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for LifecycleGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[cfg(test)]
thread_local! {
    /// Lifecycle guards this thread holds (test builds only).
    static LIFECYCLE_HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// [`assert_lifecycle_released`] calls this thread has made.
    static LIFECYCLE_CHECKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Called at the entry of every data-plane wait (`rma::quiet`,
/// `rma::quiet_pe`, `rma::ctx_quiet`, the barrier engine's signal wait,
/// `sync::progress_until`): test builds panic if this thread holds the
/// lifecycle mutex, naming `site`. Release builds compile it to nothing.
#[inline(always)]
pub(crate) fn assert_lifecycle_released(site: &'static str) {
    #[cfg(test)]
    {
        LIFECYCLE_CHECKS.with(|checks| checks.set(checks.get() + 1));
        assert_eq!(
            LIFECYCLE_HELD.with(std::cell::Cell::get),
            0,
            "{site}: a data-plane wait ran with the lifecycle mutex held"
        );
    }
    #[cfg(not(test))]
    let _ = site;
}

/// How many [`assert_lifecycle_released`] checks this thread has made.
#[cfg(test)]
pub(crate) fn lifecycle_checks() -> u64 {
    LIFECYCLE_CHECKS.with(std::cell::Cell::get)
}

fn lock_state() -> Result<LifecycleGuard> {
    state()
        .lock()
        .map(LifecycleGuard::new)
        .map_err(|_| Error::Internal("lifecycle state lock poisoned"))
}

/// Lifecycle-only MUTABLE state access: [`init`], [`finalize`], and the
/// heap-mutating symheap entry points. Hot-path code uses [`with_hot`].
/// (The immutable `with_state` accessor was removed with the snapshot: no
/// post-init reader should resolve through the lifecycle mutex.)
pub(crate) fn with_state_mut<F, T>(operation: F) -> Result<T>
where
    F: FnOnce(&mut ShmemState) -> Result<T>,
{
    let mut state = lock_state()?;
    let state = state.as_mut().ok_or(Error::NotInitialized)?;
    operation(state)
}

/// Run `operation` against the immutable post-init snapshot.
///
/// This is the hot-path state resolution: one `AtomicPtr::load(Acquire)` and
/// no locks (see [`HotContext`]). Before [`init`] and after [`finalize`] the
/// snapshot is absent and every hot call reports [`Error::NotInitialized`].
pub(crate) fn with_hot<F, T>(operation: F) -> Result<T>
where
    F: FnOnce(&HotContext) -> Result<T>,
{
    let ptr = HOT.load(Ordering::Acquire);
    if ptr.is_null() {
        return Err(Error::NotInitialized);
    }
    // SAFETY: a non-null `HOT` is the `Box::into_raw` pointer stored by
    // `init`, and that allocation is never freed while (or after) it is
    // visible here: `finalize` swaps in null and leaks the snapshot instead
    // of dropping it, so even a reader that loaded the pointer just before
    // the swap dereferences a live `HotContext`. Publication used `Release`
    // and this load uses `Acquire`, so the fully built context (bootstrap,
    // UCC runtime, heap geometry) happens-before this read.
    let hot: &HotContext = unsafe { &*ptr };
    operation(hot)
}

/// Publish the snapshot at the end of a successful [`init`].
fn publish_hot(hot: HotContext) {
    let ptr = Box::into_raw(Box::new(hot));
    HOT.store(ptr, Ordering::Release);
}

/// Take the snapshot out of [`HOT`]: swap to null and hand the `Box` back.
///
/// While a taken snapshot is out, every hot call reports
/// [`Error::NotInitialized`]. The taker MUST either [`restore_hot`] it
/// (nothing-torn-down refusal paths in [`finalize`]) or [`leak_hot`] it
/// (committed teardown) — the allocation is never freed by [`HOT`] itself.
fn take_hot() -> Option<Box<HotContext>> {
    let ptr = HOT.swap(std::ptr::null_mut(), Ordering::AcqRel);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: this pointer came from `Box::into_raw` in `publish_hot`, was
    // visible in `HOT`, and has not been taken before in this lifecycle
    // (HOT only moves null <-> the one published pointer).
    Some(unsafe { Box::from_raw(ptr) })
}

/// Publish a [`take_hot`] snapshot back: the lifecycle state it mirrors is
/// intact, so hot calls may resume against it.
fn restore_hot(hot: Box<HotContext>) {
    let ptr = Box::into_raw(hot);
    HOT.store(ptr, Ordering::Release);
}

/// The leak decision (see [`finalize`]): commit to never dropping a taken
/// snapshot, keeping every racing in-flight hot reader's reference valid
/// and the snapshot's `Arc` clones (transport, peers, UCC runtime) alive
/// until process exit.
fn leak_hot(hot: Option<Box<HotContext>>) {
    // `mem::forget` runs no destructor: the Box is never dropped, so the
    // `Arc` refcounts the snapshot's fields hold never fall either.
    std::mem::forget(hot);
}

/// Initialize the OpenSHMEM process and cache its PE identity.
///
/// This is one logical initialization per process. Calling it while already
/// initialized returns [`Error::AlreadyInitialized`]. PMIx job size is read
/// from `PMIX_JOB_SIZE`; if that value is unavailable, `PMIX_SIZE` is used as
/// a compatibility fallback for PRRTE environments that do not publish it.
///
/// On success the immutable [`HotContext`] snapshot is published LAST, so
/// the first hot call through [`with_hot`] observes a fully bootstrapped
/// context. The provided thread level is [`crate::thread::ThreadLevel::Funneled`]
/// (decision D1). It is stored off the hot path; the no-ctx put/get path
/// does not load it.
///
/// ## Environment (§Environment Variables)
///
/// The symmetric-heap configuration ([`crate::symheap::HeapConfig`]:
/// `SHMEM_SYMMETRIC_SIZE`, its deprecated alias `SMA_SYMMETRIC_SIZE`, and
/// `SHMEM_SYMMETRIC_HEAP_ALLOCATE`) is parsed FIRST, before PMIx is
/// contacted: a malformed value is an [`Error::Usage`] naming the
/// variable, returned by every PE on its own with nothing to unwind and
/// no peer to wait on. Once PMIx reports this PE's rank, PE 0 prints the
/// `SHMEM_VERSION` / `SHMEM_INFO` output, and `SHMEM_DEBUG` enables the
/// init/finalize trace lines. Each of the four also answers to its
/// deprecated `SMA_*` name; when both are set the `SHMEM_*` one wins
/// ([`crate::env::SpecVar::select`]).
pub fn init() -> Result<()> {
    init_with_level(crate::thread::ThreadLevel::Funneled)
}

/// Initialize and report the thread level this build actually provides.
///
/// [`crate::thread::ThreadLevel::Single`] and [`crate::thread::ThreadLevel::Funneled`] are provided as
/// requested, on today's worker and today's libfabric grant.
/// [`crate::thread::ThreadLevel::Serialized`] is provided when the
/// transport's grant supports it (UCX: a Serialized worker; libfabric: a
/// `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` domain). A grant that does not
/// is reported as [`crate::thread::ThreadLevel::Funneled`]; init still
/// succeeds. [`crate::thread::ThreadLevel::Multiple`] is provided on UCX
/// when UCX grants the default worker `ThreadMode::Multi` (a UCX built
/// `--enable-mt`): the default context is ucx-rs `MultiWorker`; and on
/// libfabric when the domain grant is `FI_THREAD_SAFE` (the `SafeDomain`
/// stack, #151). Several threads may then call at once. Without that
/// grant (a non-MT UCX, any other libfabric grant) a MULTIPLE request
/// gets the SERIALIZED or FUNNELED answer above. [`init`] stays FUNNELED.
/// The `progress-thread` feature does not raise the level. A second call
/// returns [`Error::AlreadyInitialized`] and does not change the level
/// the first call provided.
///
/// # Errors
///
/// [`Error::AlreadyInitialized`] if the library is already initialized.
/// Any other error is a real init failure, the same class as [`init`];
/// the library is left uninitialized. A grant too low for the request
/// (a UCX Single worker, a libfabric model that is neither DOMAIN nor
/// SAFE) is not that failure.
pub fn init_thread(requested: crate::thread::ThreadLevel) -> Result<crate::thread::ThreadLevel> {
    // Pass the request through. The transport grant decides the level
    // (`Transport::provided_thread_level`): clamping first would build a
    // Single worker or skip the DOMAIN hint and then have nothing left
    // to raise.
    init_with_level(requested)?;
    query_thread()
}

/// The thread level the last successful init provided.
///
/// After [`init`], this is [`crate::thread::ThreadLevel::Funneled`]. After
/// [`init_thread`], it is the level that call provided, which may be
/// lower than requested. The no-ctx put/get path does not call this.
///
/// # Errors
///
/// [`Error::NotInitialized`] before [`init`] / [`init_thread`] or after
/// a committed [`finalize`].
pub fn query_thread() -> Result<crate::thread::ThreadLevel> {
    if !is_initialized() {
        return Err(Error::NotInitialized);
    }
    crate::thread::load_provided()
}

fn init_with_level(level: crate::thread::ThreadLevel) -> Result<()> {
    let mut state = lock_state()?;
    if state.is_some() {
        return Err(Error::AlreadyInitialized);
    }
    // Parse the progress-thread configuration before anything is
    // connected, so a malformed value fails init with nothing to unwind.
    #[cfg(feature = "progress-thread")]
    let progress_config = crate::progress::Config::from_env()?;
    // Same for the heap configuration (§Environment Variables): a
    // malformed heap size fails every PE here, before any PE can
    // block in PMIx waiting for a peer that already failed.
    let heap_config = crate::symheap::HeapConfig::from_env()?;
    // And the global-exit window (#114). It is stored before PMIx is
    // contacted (#117): a connect failure below is fatal in the C API,
    // whose `fatal` defers it for this window, so
    // `OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS=0` must already apply there.
    let exit_window = global_exit_window_from_env()?;
    GLOBAL_EXIT_WINDOW_MS.store(exit_window, Ordering::Release);

    let client = PmixClient::connect_new(None).map_err(Error::from)?;
    let rank = client.require_rank();
    crate::env::set_debug_pe(rank);
    crate::env::print_startup(rank);
    // Register the shmem_global_exit notification handler before anything
    // else can fail (post-merge review of #60, blocker 3): a PE that
    // aborts must leave its peers terminating cleanly — stdio flushed,
    // atexit handlers run — instead of being SIGKILLed by the runtime's
    // abort path.
    let exit_handler = register_exit_event_handler(&client);
    // The job size is read before the transport is created so the UCX context
    // can be sized for the job: `estimated_num_eps` is a sizing hint UCX uses
    // for resource planning, and it is fed `n_pes - 1` (the number of peers
    // this PE will create endpoints for; clamped to >= 1 for single-PE jobs
    // where the hint would otherwise be 0 and no more informative than 1).
    // This was previously hardcoded to 1, which under-provisioned the
    // endpoint estimate on multi-PE jobs.
    let size = (|| {
        let wildcard = client.proc_with_nspace(RANK_WILDCARD).ok()?;
        get_value(&wildcard, pmix::JOB_SIZE, None)
            .ok()
            .map(|value| value.uint32() as usize)
    })()
    .or_else(|| {
        std::env::var("PMIX_SIZE")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
    });
    let Some(size) = size else {
        let _ = client.disconnect(None);
        return Err(Error::Internal(
            "PMIx job size unavailable and PMIX_SIZE is not set to a valid value",
        ));
    };
    crate::env::debug(format_args!("init: PMIx connected, {size} PEs"));
    let estimated_num_eps = size.saturating_sub(1).max(1);
    let transport = match Backend::new_with_thread_level(estimated_num_eps, level) {
        Ok(transport) => transport,
        Err(error) => {
            let _ = client.disconnect(None);
            return Err(error);
        }
    };
    // The grant may be lower than `level`. Store that, not the request.
    // `shmem_init` passes FUNNELED and gets FUNNELED. The no-ctx path
    // does not load this.
    let requested = level;
    let level = transport.provided_thread_level(requested);
    // The heap registers the internal sync block (barrier counters, #75,
    // plus the collective framework's block, #80) past the user-visible
    // capacity, so the user still gets exactly the requested
    // heap-size bytes (#68).
    let barrier_bytes = match crate::barrier::SyncState::block_bytes(size) {
        Ok(bytes) => bytes,
        Err(error) => {
            let _ = client.disconnect(None);
            return Err(error);
        }
    };
    let mut heap = match SymHeap::with_reserve(
        &transport,
        heap_config.size,
        heap_config.mode,
        barrier_bytes,
    ) {
        Ok(heap) => heap,
        Err(error) => {
            let _ = client.disconnect(None);
            return Err(error);
        }
    };
    if crate::env::debug_enabled() {
        crate::env::debug(format_args!(
            "init: symmetric heap capacity {} bytes (requested {} via {}), {:?} mode, base {:#x}",
            heap.capacity(),
            heap_config.size,
            heap_config.size_source.name(),
            heap.alloc_mode(),
            heap.local_base(),
        ));
        // Every variable set under both names: the SMA_ one is ignored
        // (the shared rule, `env::SpecVar::select`).
        for var in crate::env::ALL {
            if let Some(crate::env::Setting {
                name,
                ignored: Some(ignored),
                ..
            }) = var.get()
            {
                crate::env::debug(format_args!(
                    "init: {ignored} is ignored: {name} takes precedence"
                ));
            }
        }
    }
    // The internal sync block — the native barrier engine's counters (#75)
    // followed by the native collective framework's signal counters and
    // scratch (#80, `collective::CollState`): the heap's reserved range
    // right past its capacity — the same offset on every PE, never
    // handed out by the allocator — zeroed here, before the handshake
    // publishes the heap, so no peer can reach it first (see
    // `barrier::SyncState::reserve`).
    let barrier = match crate::barrier::SyncState::reserve(&heap, size) {
        Ok(barrier) => barrier,
        Err(error) => {
            let _ = client.disconnect(None);
            return Err(error);
        }
    };

    let data = match crate::dataseg::DataSegment::register(&transport) {
        Ok(data) => data,
        Err(error) => {
            let _ = client.disconnect(None);
            return Err(error);
        }
    };

    let bootstrap = match handshake(&client, &transport, &heap, &data, size) {
        Ok(bootstrap) => bootstrap,
        Err(error) => {
            let _ = client.disconnect(None);
            return Err(error);
        }
    };

    let crate::bootstrap::Bootstrap { peers, directory } = bootstrap;
    crate::env::debug(format_args!(
        "init: bootstrap complete, {} peer endpoints",
        peers.len()
    ));
    // Allocator determinism input (see `crate::symheap`): every PE checks
    // the same published bases against the capacity's base alignment.
    heap.agree_base_congruence(peers.values().map(|peer| peer.heap_base));
    // `Arc` for co-ownership with the `HotContext` snapshot and with the
    // default-context registry. Not a license for concurrent use: the
    // backend transport is deliberately `!Send + !Sync`. At FUNNELED
    // every use and clone of it happens on this PE's init thread. At
    // SERIALIZED another thread may reach it through the snapshot
    // pointer while no other thread is inside the library; the UCX
    // Serialized worker's mutex or the libfabric DOMAIN/SAFE grant covers
    // the backend handles, and the program's non-concurrent calls order
    // the crate's own state. At MULTIPLE (UCX, a Multi grant) any thread
    // may reach it at once: the handle is `MultiWorker` and its state
    // `Shareable` (see the `ShmemState` `Send` note). At MULTIPLE
    // (libfabric, SAFE grant) concurrent threads reach only the
    // transport's `Sync` SafeDomain stack (see `ShmemState`). The last
    // drop is `finalize`, on the init thread.
    #[allow(clippy::arc_with_non_send_sync)]
    let transport = Arc::new(transport);
    // The opt-in progress thread (#61; libfabric since #59) starts once
    // every endpoint exists: from here on a compute-bound PE still serves
    // its peers' RMA. The backend picks the source (`Ok(None)` = not
    // needed: a verified libfabric FI_PROGRESS_AUTO grant) or refuses
    // (libfabric without an FI_THREAD_SAFE grant).
    #[cfg(feature = "progress-thread")]
    let progress = if progress_config.enabled {
        let spawned = transport.progress_source().and_then(|source| {
            source
                .map(|source| {
                    crate::progress::ProgressThread::spawn(source, progress_config.interval)
                })
                .transpose()
        });
        match spawned {
            Ok(Some(thread)) => {
                // The thread drives the DEFAULT context only (UCX: the
                // default worker; libfabric: the default endpoint's RX
                // counter). Incoming RMA/AMO lands there for every
                // context; a non-default context's own completions are
                // progressed by the thread waiting on it.
                crate::env::debug(format_args!(
                    "init: progress thread started on the default context only, interval {:?}",
                    progress_config.interval
                ));
                Some(thread)
            }
            Ok(None) => {
                crate::env::debug(format_args!(
                    "init: progress thread not started: the provider's verified \
                     FI_PROGRESS_AUTO already progresses without library calls"
                ));
                None
            }
            Err(error) => {
                let _ = client.disconnect(None);
                // Explicit ShmemState-order teardown (peers → heap →
                // transport). The implicit drop order would destroy the
                // `Arc`'s last owner — and with it the UCX context
                // (`ucp_cleanup`) — BEFORE `SymHeap` unregisters its
                // segments (`ucp_mem_unmap` on the freed context): a
                // use-after-free (post-merge review of #62, blocker 1).
                // With the explicit drops below, the implicit ones are
                // no-ops.
                drop(peers);
                drop(heap);
                drop(data);
                drop(transport);
                return Err(error);
            }
        }
    } else {
        None
    };
    // The default context's resources are this transport, not a second
    // worker and not a registry entry. Non-default contexts connect
    // lazily from `directory`.
    let user_contexts = crate::ctx::CtxRegistry::new(directory);
    *state = Some(ShmemState {
        #[cfg(feature = "progress-thread")]
        progress,
        peers,
        heap,
        data,
        transport,
        #[cfg(feature = "collectives")]
        collectives: None,
        client,
        exit_handler,
        user_contexts,
    });
    #[cfg(feature = "collectives")]
    {
        let client = state
            .as_ref()
            .expect("state was just installed")
            .client
            .clone();
        let runtime = match crate::coll::Runtime::new(client, rank, size, level) {
            // `Arc` for co-ownership by `STATE` and `HOT`, not for concurrent
            // use: `coll::COLLECTIVES` guards the handles (#189).
            #[allow(clippy::arc_with_non_send_sync)]
            Ok(runtime) => Arc::new(runtime),
            Err(error) => {
                if let Some(failed_state) = state.take() {
                    let _ = failed_state.client.disconnect(None);
                }
                return Err(error);
            }
        };
        state
            .as_mut()
            .expect("state was just installed")
            .collectives = Some(runtime);
    }
    // Publish the immutable snapshot LAST: bootstrap is complete, and (with
    // `collectives`) the UCC runtime exists. A dense peer table is built
    // here, once — the hot path pays one array index per peer lookup instead
    // of a BTreeMap walk.
    let state = state.as_ref().expect("state was just installed");
    let hot = HotContext {
        rank,
        size,
        peers: (0..size as u32)
            .map(|pe| state.peers.get(&pe).map(Arc::clone))
            .collect(),
        transport: Arc::clone(&state.transport),
        #[cfg(feature = "collectives")]
        collectives: state.collectives.clone(),
        heap_base: state.heap.local_base(),
        heap_capacity: state.heap.capacity(),
        barrier,
        data_base: state.data.base(),
        data_size: state.data.size(),
    };
    // Publish the level before the snapshot, so a query that observes
    // HOT also observes the level (Release here, Release in publish_hot,
    // Acquire in query_thread). The no-ctx path does not load it.
    crate::thread::store_provided(level);
    publish_hot(hot);
    crate::env::debug(format_args!("init: complete"));
    crate::env::debug(format_args!(
        "init: thread level {} (requested {})",
        level.as_str(),
        requested.as_str()
    ));
    Ok(())
}

/// Return this process's PE rank, mirroring `shmem_my_pe()`.
///
/// Snapshot read: no lifecycle lock (see [`HotContext`]).
pub fn my_pe() -> Result<u32> {
    with_hot(|hot| Ok(hot.rank))
}

/// Return the number of PEs in the job, mirroring `shmem_n_pes()`.
///
/// Snapshot read: no lifecycle lock (see [`HotContext`]).
pub fn n_pes() -> Result<usize> {
    with_hot(|hot| Ok(hot.size))
}

/// Whether [`init`] has completed and [`finalize`] has not yet run.
///
/// Snapshot read: one `Acquire` load, no lock.
pub fn is_initialized() -> bool {
    !HOT.load(Ordering::Acquire).is_null()
}

/// Out-of-band global barrier: [`crate::rma::quiet`] then a
/// non-blocking PMIx fence over the whole job, driving transport progress
/// until the fence completes.
///
/// Completes every outstanding RMA/AMO this PE issued, then waits until
/// every PE has entered the fence — the `shmem_barrier_all` contract
/// (quiet + all-PE synchronization). The wait is a `PMIx_Fence_nb` plus a
/// progress loop, NOT a blocking `PMIx_Fence`: on transports without
/// hardware one-sided RMA (UCX tcp, libfabric `tcp;ofi_rxm` under manual
/// progress) a peer's quiet or put needs THIS PE's transport progress to
/// complete, and a thread blocked inside PMIx would strand it — UCX tcp
/// hung and libfabric left puts unapplied with the blocking fence (#59).
///
/// Since #75 it is no longer the application barrier — `shmem_barrier_all`
/// and the allocation routines run the native engine
/// ([`crate::barrier::barrier_all`]). It remains [`finalize`]'s opening
/// barrier: a PMIx round-trip (not a fast path) whose partial-success
/// error, when a peer has aborted, latches the dying flag (see
/// `fence_nb_wait`). It does not give passive progress to a PE that is
/// computing outside the library (still #59).
///
/// The PMIx client proc is read under the lifecycle mutex; the wait loop
/// runs without it. That is required, not a style choice: at MULTIPLE
/// another thread's `shmem_malloc` or `shmem_ctx_create`
/// takes the same mutex and must not block behind this wait
/// (`threads_intro.tex` item 3). Test builds check it at every
/// data-plane wait ([`assert_lifecycle_released`]).
pub fn barrier_all_oob() -> Result<()> {
    crate::rma::quiet()?;
    // Clone the client out so the wait loop runs WITHOUT the lifecycle
    // mutex (the guard drops at the end of this statement).
    let client = with_state_mut(|state| Ok(state.client.clone()))?;
    fence_nb_wait(&client, || {
        with_hot(|hot| {
            hot.transport
                .with_worker(crate::transport::WorkerProgress::progress);
            Ok(())
        })
    })
}

/// Issue a non-blocking PMIx fence over the whole job and yield until
/// the callback publishes its status, driving `progress` each
/// iteration.
///
/// The progress closure is what makes the fence SAFE on transports
/// without one-sided offload: PMIx resolves the fence on its own
/// progress thread while THIS thread keeps the transport alive for its
/// peers — a UCX-tcp flush ack or a peer's endpoint-close handshake
/// needs this PE's worker progress, and a thread blocked inside PMIx
/// (or spinning without progressing) strands it (#59, and the 30 s
/// endpoint-close stalls seen on main). For the finalize teardown call
/// the closure progresses the worker directly (the endpoints are
/// already closed, but the worker itself stays alive until process
/// exit via the snapshot leak — and a peer may still be closing its
/// endpoint toward THIS PE until the fence completes).
///
/// A partial-success fence error means a peer has aborted — the job is
/// dying — so it latches [`DYING`] before returning: later fatal paths
/// must exit locally instead of notifying/aborting again (a survivor's
/// error must not override the aborting PE's status; post-merge review
/// of #60, blocker 3).
fn fence_nb_wait<F>(client: &PmixClient, mut progress: F) -> Result<()>
where
    F: FnMut() -> Result<()>,
{
    let wildcard = client
        .proc_with_nspace(RANK_WILDCARD)
        .map_err(Error::from)?;
    let done = Arc::new(FenceDone(std::sync::atomic::AtomicI64::new(FENCE_PENDING)));
    pmix::data_ops::fence_nb(
        std::slice::from_ref(&wildcard),
        None,
        Box::new(FenceSignal(Arc::clone(&done))),
    )
    .map_err(|status| {
        Error::Pmix(pmix::PmixError::from_raw(status.to_raw()).unwrap_or(pmix::PmixError::Error))
    })?;
    loop {
        let raw = done.0.load(Ordering::Acquire);
        if raw != FENCE_PENDING {
            let status = raw as i32;
            if status == 0 {
                return Ok(());
            }
            let error =
                Error::Pmix(pmix::PmixError::from_raw(status).unwrap_or(pmix::PmixError::Error));
            if matches!(error, Error::Pmix(pmix::PmixError::ErrPartialSuccess)) {
                DYING.store(true, Ordering::Release);
            }
            return Err(error);
        }
        progress()?;
        // `yield_now` (not only `spin_loop`): PMIx completes the fence on
        // its own thread, so under CFS — and on a single-core binding in
        // particular — a pure spin loop starves it.
        std::thread::yield_now();
    }
}

/// `fence_nb` completion slot: [`FENCE_PENDING`] until the PMIx callback
/// stores the raw `pmix_status_t`.
struct FenceDone(std::sync::atomic::AtomicI64);
const FENCE_PENDING: i64 = i64::MIN;

/// The `fence_nb` callback: runs on PMIx's progress thread and only
/// publishes the status (no library state is touched off-thread).
struct FenceSignal(Arc<FenceDone>);

impl pmix::data_ops::FenceCallback for FenceSignal {
    fn on_complete(self: Box<Self>, status: pmix::PmixStatus) {
        self.0
            .0
            .store(i64::from(status.to_raw()), Ordering::Release);
    }
}

/// Set once the process or the whole job is terminating — by
/// [`global_exit`], by the exit-event handler, or by a fence error that
/// means a peer aborted. Later fatal paths consult it (via
/// [`is_exiting`]) to exit locally instead of notifying and aborting
/// again: a survivor's error must not override the aborting PE's status,
/// and a dying job must not start a second abort (post-merge review of
/// #60, blocker 3). The C API's implicit-finalize `atexit` handler also
/// consults it to skip a collective finalize on a dying job.
static DYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The exit status the aborting PE published (its event code's payload),
/// or `-1` when no exit event has been seen. A PE that reacts to a dying
/// job — the exit-event handler, or a survivor whose fence error turned
/// fatal — terminates with THIS status rather than its own, so the
/// aborting PE's status is what every PE reports (1.3
/// `shmem_global_exit`).
static EXIT_STATUS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

/// Set around [`global_exit`]'s `notify_event` call: OpenPMIx delivers a
/// `PMIX_RANGE_GLOBAL` notification to the ORIGINATOR's own handler too,
/// on the progress thread, before the blocking notify returns (see the
/// pass-2 review of #65). The handler must not exit the originator —
/// that would kill the progress thread with the outbound send still
/// queued, so the peers would never be notified and `PMIx_Abort` would
/// never run. While this flag is set the handler only completes the
/// event chain and returns; the application thread continues to the
/// abort/exit.
static NOTIFYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the job is already terminating: [`global_exit`] and the
/// exit-event handler set this before exiting, and a partial-success
/// fence error latches it.
pub fn is_exiting() -> bool {
    DYING.load(Ordering::Acquire)
}

// ── The global-exit window (#114) ───────────────────────────────────────
//
// On a transport whose endpoints are connections (UCX `tcp`, libfabric
// `tcp;ofi_rxm`) a survivor's worker progress (re)connects to the PE
// that called `shmem_global_exit`. The exit event reaches the survivors
// some time after the originator's `notify_event` returns (0.1 ms to
// about 40 ms through PRRTE on Beast), so an originator that exits at
// once leaves the survivors' next progress round to find its listener
// gone: UCX prints `connect(...) failed: Connection refused`, in-flight
// operations fail with `UCS_ERR_ENDPOINT_TIMEOUT`, and the survivor
// reported that as a library failure before the event marked the job as
// dying. Two halves close it:
//
// - the ORIGINATOR, after notifying and aborting, stays alive (idle)
//   until the runtime's job teardown sends it SIGTERM or the window
//   expires ([`drain_peers_before_exit`]);
// - a SURVIVOR still exits from the handler at once, and a
//   communication error it sees before its event arrives is deferred
//   for up to the window, so a late event still turns it into a quiet
//   exit ([`defer_to_global_exit`]).
//
// The survivors do NOT acknowledge the event. Acknowledgements were
// measured (a PMIx notification back from each survivor, which exited
// once its acknowledgement was out): through PRRTE that completion takes
// up to ~40 ms, so the survivors left the job up to 40 ms apart, and a
// survivor still flushing toward one that had already gone printed
// UCX's `error during flush: Connection reset by remote peer` in 7-11 of
// 20 launches of `tests-c/peer_failure.c exit` at np3/np4 (0 of 20 on
// main, whose survivors all exit within microseconds of the one event).
// The survivors' simultaneous exit matters more than an early end of the
// originator's drain.

/// Environment variable bounding both halves of the global-exit window,
/// in milliseconds (default [`DEFAULT_GLOBAL_EXIT_WINDOW_MS`], `0`
/// restores the pre-#114 behavior: no drain, no deferral).
pub const GLOBAL_EXIT_WINDOW_ENV: &str = "OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS";
/// The default global-exit window: far above the event latency measured
/// on Beast (about 40 ms) and PRRTE's teardown (SIGTERM within about
/// 250 ms of `PMIx_Abort`), far below a job's patience.
pub const DEFAULT_GLOBAL_EXIT_WINDOW_MS: u64 = 1_000;
/// The largest accepted [`GLOBAL_EXIT_WINDOW_ENV`] value (60 s).
const MAX_GLOBAL_EXIT_WINDOW_MS: u64 = 60_000;

/// The window in milliseconds, set by [`init`] (the default before it).
static GLOBAL_EXIT_WINDOW_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(DEFAULT_GLOBAL_EXIT_WINDOW_MS);

/// Set by [`global_exit`] before it notifies the job: this PE originated
/// the exit. The handler then never exits it (the self-delivery rule of
/// [`NOTIFYING`], kept even for a delivery that arrives after
/// `notify_event` returned), and [`defer_to_global_exit`] does not wait.
/// Never cleared: the process terminates.
static ORIGINATOR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set by the handler when a PEER's exit event arrived: the handler is
/// terminating this process with [`EXIT_STATUS`].
static EXIT_EVENT_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The exit-once latch of [`terminate`].
static TERMINATING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set by [`atexit_begin`] from the C library's implicit-finalize
/// `atexit` handler (`openshmem-c`'s `finalize_at_exit`) before it defers
/// to a peer exit or terminates. While set, [`terminate`] bypasses
/// `std::process::exit` and `_exit`s after a best-effort flush (#125):
/// a second thread (the PMIx exit-event handler, or this same atexit
/// thread re-entering through `wait_for_exit_event`) calling `terminate`
/// would otherwise re-enter `exit`/atexit, which is UB.
static ATEXIT_IN_PROGRESS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Mark that the C library's implicit-finalize atexit handler is running,
/// so a concurrent [`terminate`] takes the `_exit` path instead of
/// re-entering `exit`/atexit (#125). Called by `openshmem-c`'s
/// `finalize_at_exit` before it defers/terminates. Idempotent; the flag
/// is never cleared because the process is tearing down.
pub fn atexit_begin() {
    ATEXIT_IN_PROGRESS.store(true, Ordering::Release);
}

/// Whether [`terminate`] must bypass `std::process::exit` (an atexit
/// handler is on the stack, so `exit` would re-enter atexit, UB).
fn terminate_needs_bypass() -> bool {
    ATEXIT_IN_PROGRESS.load(Ordering::Acquire)
}

/// Set by [`note_sigterm`]: the runtime is tearing the job down.
static SIGTERM_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Parse a [`GLOBAL_EXIT_WINDOW_ENV`] value (`None` = unset).
fn parse_global_exit_window(value: Option<&str>) -> Result<u64> {
    let Some(text) = value else {
        return Ok(DEFAULT_GLOBAL_EXIT_WINDOW_MS);
    };
    match text.trim().parse::<u64>() {
        Ok(ms) if ms <= MAX_GLOBAL_EXIT_WINDOW_MS => Ok(ms),
        _ => Err(Error::Usage(
            "OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS must be a whole number of milliseconds \
             in 0..=60000",
        )),
    }
}

/// Read [`GLOBAL_EXIT_WINDOW_ENV`]; a malformed value fails [`init`]
/// before anything is connected (a typo must not silently change the
/// exit behavior).
fn global_exit_window_from_env() -> Result<u64> {
    match std::env::var(GLOBAL_EXIT_WINDOW_ENV) {
        Ok(text) => parse_global_exit_window(Some(&text)),
        Err(std::env::VarError::NotPresent) => parse_global_exit_window(None),
        Err(std::env::VarError::NotUnicode(_)) => parse_global_exit_window(Some("")),
    }
}

fn global_exit_window() -> std::time::Duration {
    std::time::Duration::from_millis(GLOBAL_EXIT_WINDOW_MS.load(Ordering::Acquire))
}

/// Terminate the process with `status`, once: every exit path of the
/// global-exit machinery (the exit-event handler on PMIx's thread, the
/// application thread's [`global_exit`]) goes through here, and a second
/// caller parks instead of racing the first one's `exit` (two concurrent
/// `exit` calls are undefined behavior in C).
fn terminate(status: i32) -> ! {
    if TERMINATING.swap(true, Ordering::AcqRel) {
        loop {
            std::thread::park();
        }
    }
    if terminate_needs_bypass() {
        // #125: an atexit handler is on the stack (or another thread is
        // terminating while one runs), so `exit` would re-enter atexit -
        // UB. `_exit` cannot run the remaining atexit handlers; that is
        // the point of the bypass. The one thing v1.4 still requires here
        // is flushing standard I/O (content/shmem_global_exit.tex:30-31,
        // :53-54), so fflush(NULL) first. No RMA quiet: the exit-event
        // handler runs on PMIx's thread, and a quiet there is a FUNNELED
        // break on the Single-worker (D1) path and can wedge on a peer
        // that has already left (flush_endpoint_with/wait_posted have no
        // deadline); endpoint close inside finalize is already the quiet.
        // SAFETY: `_exit` terminates the process immediately; it cannot
        // return, and the stdio flush above is done and best-effort first.
        let _ = unsafe { libc::fflush(std::ptr::null_mut()) };
        unsafe { libc::_exit(status) }
    }
    std::process::exit(status)
}

/// The SIGTERM handler installed for the originator's drain: only
/// records the signal (async-signal-safe); the drain loop then exits
/// normally (stdio flushed, `atexit` handlers run) instead of dying by
/// the signal.
extern "C" fn note_sigterm(_signal: libc::c_int) {
    SIGTERM_SEEN.store(true, Ordering::Release);
}

/// Install [`note_sigterm`]. Done right before `PMIx_Abort`, whose job
/// teardown (PRRTE: SIGCONT, then SIGTERM, then SIGKILL) may reach this
/// PE at once; the process never returns to the application afterwards,
/// so a previous handler is not restored.
///
/// Fails when `sigaction` does (#117): SIGTERM then keeps its previous
/// disposition (by default it kills the process with status 143 and no
/// `exit` flush), so the caller must not drain; see [`plan_drain`].
fn install_sigterm_note() -> std::io::Result<()> {
    install_note_handler(libc::SIGTERM)
}

/// Install [`note_sigterm`] for `signal`, or return `sigaction`'s error
/// (a separate function so a test can make it fail with a signal that
/// cannot be caught).
fn install_note_handler(signal: libc::c_int) -> std::io::Result<()> {
    // SAFETY: a zeroed `sigaction` is a valid "no flags, empty mask"
    // value once `sigemptyset` has run on its mask; the handler is an
    // `extern "C" fn(c_int)` that only stores to an atomic.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = note_sigterm as extern "C" fn(libc::c_int) as libc::sighandler_t;
        libc::sigemptyset(&mut action.sa_mask);
        if libc::sigaction(signal, &action, std::ptr::null_mut()) == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }
}

/// Whether [`global_exit`] drains: only with peers to serve (a 1-PE job
/// exits at once, as before), a nonzero window, and the SIGTERM note
/// installed (`install`, called only when the first two hold). Without
/// the note the runtime's SIGTERM would kill the draining PE (status 143,
/// no flush), so a failed install falls back to the no-drain exit of a
/// zero window (#117), with one diagnostic line.
fn plan_drain(
    peers: usize,
    window: std::time::Duration,
    install: impl FnOnce() -> std::io::Result<()>,
) -> bool {
    if peers == 0 || window.is_zero() {
        return false;
    }
    match install() {
        Ok(()) => true,
        Err(error) => {
            let line = format!(
                "openshmem: shmem_global_exit: could not install the SIGTERM handler \
                 ({error}); exiting without the global-exit drain\n"
            );
            let _ = std::io::Write::write_all(&mut std::io::stderr(), line.as_bytes());
            false
        }
    }
}

/// The originator's half of the global-exit window: stay alive — and
/// idle — until the runtime's job teardown sends SIGTERM or the window
/// expires. Under PRRTE the SIGTERM follows `PMIx_Abort` within about
/// 250 ms (sooner when a survivor's exit wakes the teardown), and it
/// reaches the survivors that are still running at the same moment, so
/// this PE does not leave before them. A no-op with a zero window.
///
/// Alive is what a survivor needs until its event arrives: this PE's tcp
/// listener and its shared-memory segments exist, so a survivor's
/// (re)connect or send to it is accepted and merely stays pending
/// instead of failing. The drain deliberately does NOT drive this PE's
/// worker: progress here completed stale connection setups toward
/// survivors that had already exited, and the originator then printed
/// UCX errors itself (`connect(...) failed`, `mm_posix.c open(...)
/// failed`) in 5 of 60 measured np2 launches; idle, 0 of 60. (The
/// opt-in progress thread is already stopped — `global_exit` stops it
/// first.)
fn drain_peers_before_exit() {
    let window = global_exit_window();
    if window.is_zero() {
        return;
    }
    let start = std::time::Instant::now();
    let deadline = start + window;
    let reason = loop {
        if SIGTERM_SEEN.load(Ordering::Acquire) {
            break "SIGTERM from the runtime";
        }
        if std::time::Instant::now() >= deadline {
            break "window expired";
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    crate::env::debug(format_args!(
        "global_exit: drained for {:?} ({reason})",
        start.elapsed()
    ));
}

/// The survivor's half of the global-exit window, for callers about to
/// report `error` as fatal.
///
/// A communication error (see [`Error::is_communication_failure`]) can
/// be the side effect of a `shmem_global_exit` by a peer whose exit
/// event has not reached this PE yet. This waits up to the window
/// ([`GLOBAL_EXIT_WINDOW_ENV`]) for that event and, if it arrives,
/// NEVER RETURNS: the exit-event handler terminates the process quietly
/// with the exiting PE's status. It returns — at once for any other
/// error or on the originator, or after the window with no event — when
/// the error must be reported as before. It does not drive progress
/// while it waits.
///
/// The C API calls it on every fatal path (`fatal`, the implicit
/// finalize at exit), and [`finalize`] runs its endpoint-teardown
/// failures through the same wait (#117); a Rust caller that turns a
/// communication error into a job abort should call it first too.
pub fn defer_to_global_exit(error: &Error) {
    defer_for(error, global_exit_window());
}

/// [`defer_to_global_exit`] with an explicit window.
fn defer_for(error: &Error, window: std::time::Duration) {
    if !error.is_communication_failure() {
        return;
    }
    wait_for_exit_event(window);
}

/// Wait up to `window` for a peer's exit event; NEVER RETURNS if it
/// arrives (the handler is terminating the process). Returns at once on
/// the originator. The caller has decided that the failure it is about
/// to report may be a side effect of that event.
fn wait_for_exit_event(window: std::time::Duration) {
    if ORIGINATOR.load(Ordering::Acquire) {
        return;
    }
    let deadline = std::time::Instant::now() + window;
    while !EXIT_EVENT_SEEN.load(Ordering::Acquire) {
        if std::time::Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // The handler is terminating the process: `terminate` parks this
    // thread (or, should it get there first, exits with the same status).
    terminate(exit_status_or(1))
}

/// Report `finalize`'s endpoint-teardown failures
/// ([`crate::transport::TeardownFailure`], #117) through the survivor's
/// half of the global-exit window: when any of them is marked
/// [`defer`](crate::transport::TeardownFailure::defer) (every
/// `close_peers` failure is), wait for a peer's exit event first
/// ([`wait_for_exit_event`], which never returns when the event
/// arrives), then write every line with one `write` each. The mark, not
/// [`Error::is_communication_failure`], decides: libfabric returns a
/// peer's CQ error completion as `Error::Internal`. Without this the
/// backends printed `endpoint close failed at finalize` at once, from
/// inside `finalize`, before the C API's `finalize_at_exit` reached
/// [`defer_to_global_exit`].
pub(crate) fn report_teardown_failures(
    failures: &[crate::transport::TeardownFailure],
    window: std::time::Duration,
    write: &mut dyn FnMut(&str),
) {
    if failures.iter().any(|failure| failure.defer) {
        wait_for_exit_event(window);
    }
    for failure in failures {
        crate::env::debug(format_args!(
            "finalize: teardown failure {:?} (deferred: {})",
            failure.error, failure.defer
        ));
        write(&failure.line);
    }
}

/// Write one diagnostic line to stderr with ONE `write_all` (see
/// [`crate::env`]: `prterun --output tag` misattributes multi-write lines).
fn write_stderr_line(line: &str) {
    let _ = std::io::Write::write_all(&mut std::io::stderr(), line.as_bytes());
}

/// The published job exit status, or `fallback` when none was latched.
fn exit_status_or(fallback: i32) -> i32 {
    let latched = EXIT_STATUS.load(Ordering::Acquire);
    if latched >= 0 { latched } else { fallback }
}

/// The `shmem_global_exit` PMIx event code family:
/// [`EXIT_EVENT_BASE`] + exit status (`0..=255`). The base is derived
/// from `PMIX_EXTERNAL_ERR_BASE` (below it = user/implementation
/// defined, which the PMIx headers require of user codes because the
/// constant can move), and the family is a negative value the runtime
/// does not act on by itself — it is delivered only to the handlers
/// every PE registers at init (see [`register_exit_event_handler`]).
const EXIT_EVENT_BASE: i32 = pmix::PmixError::ExternalErrBase as i32 - 18_000;

/// Decode a PMIx event code back into the `shmem_global_exit` status it
/// carries, or `None` for a foreign code.
fn exit_event_status(code: i32) -> Option<i32> {
    let offset = code.checked_sub(EXIT_EVENT_BASE)?;
    (0..=255).contains(&offset).then_some(offset)
}

#[cfg(test)]
mod exit_event_tests {
    use super::*;

    #[test]
    fn exit_codes_round_trip_and_reject_foreign_values() {
        for status in [0, 1, 3, 127, 255] {
            assert_eq!(exit_event_status(EXIT_EVENT_BASE + status), Some(status));
        }
        // One past the family, and the negative direction: foreign codes
        // must decode to None (the handler passes them through instead
        // of exiting).
        assert_eq!(exit_event_status(EXIT_EVENT_BASE + 256), None);
        assert_eq!(exit_event_status(EXIT_EVENT_BASE - 1), None);
        // The base itself is a valid "status 0" notification.
        assert_eq!(exit_event_status(EXIT_EVENT_BASE), Some(0));
        // Standard PMIx error codes must not be mistaken for exits.
        for foreign in [-1, -205, -9999, -13579] {
            assert_eq!(exit_event_status(foreign), None, "{foreign}");
        }
    }

    #[test]
    fn global_exit_window_parses_milliseconds_and_rejects_garbage() {
        assert_eq!(
            parse_global_exit_window(None),
            Ok(DEFAULT_GLOBAL_EXIT_WINDOW_MS)
        );
        assert_eq!(parse_global_exit_window(Some("0")), Ok(0));
        assert_eq!(parse_global_exit_window(Some(" 250 ")), Ok(250));
        assert_eq!(parse_global_exit_window(Some("60000")), Ok(60_000));
        for bad in ["", "60001", "-1", "1s", "0x10", "1.5"] {
            match parse_global_exit_window(Some(bad)) {
                Err(Error::Usage(message)) => assert!(
                    message.starts_with(GLOBAL_EXIT_WINDOW_ENV),
                    "the error must name the variable: {message}"
                ),
                other => panic!("{bad:?} must be refused, got {other:?}"),
            }
        }
    }

    #[test]
    fn only_communication_failures_are_deferred_to_a_global_exit() {
        assert!(Error::Pmix(pmix::PmixError::ErrPartialSuccess).is_communication_failure());
        #[cfg(feature = "ucx")]
        assert!(Error::Ucx(ucx_sys::Status::ENDPOINT_TIMEOUT).is_communication_failure());
        for local in [
            Error::Usage("x"),
            Error::HeapExhausted,
            Error::NotInitialized,
            Error::AlreadyInitialized,
            Error::Internal("x"),
        ] {
            assert!(!local.is_communication_failure(), "{local:?}");
        }
        // And a local error returns from the deferral at once, even with
        // a nonzero window (it never waits for an event).
        let start = std::time::Instant::now();
        defer_to_global_exit(&Error::Usage("x"));
        assert!(start.elapsed() < std::time::Duration::from_millis(100));
    }

    /// `finalize`'s endpoint-teardown failures (#117) wait out the
    /// global-exit window before they are written when one of them is
    /// marked `defer` (a late exit event would have ended the process
    /// quietly in that time), whatever its error variant: a marked
    /// `Error::Internal` (libfabric's CQ error completion) waits too.
    /// The backends used to `eprintln!` them from inside `close_peers`.
    #[test]
    fn teardown_failures_are_reported_after_the_global_exit_window() {
        use crate::transport::TeardownFailure;
        use std::time::{Duration, Instant};
        let window = Duration::from_millis(300);
        let report = |failures: &[TeardownFailure]| {
            let start = Instant::now();
            let mut written: Vec<(Duration, String)> = Vec::new();
            report_teardown_failures(failures, window, &mut |line| {
                written.push((start.elapsed(), line.to_owned()));
            });
            written
        };
        let assert_deferred = |written: &[(Duration, String)]| {
            for (at, line) in written {
                assert!(
                    *at >= window,
                    "{line:?} was written after {at:?}, before the {window:?} window"
                );
                assert!(
                    *at < window * 3,
                    "{line:?} waited {at:?}: more than one window"
                );
            }
        };
        let communication = || {
            TeardownFailure::after_exit_window(
                Error::Pmix(pmix::PmixError::ErrUnreach),
                "openshmem: endpoint close failed at finalize: x\n".to_owned(),
            )
        };
        // The shape libfabric's `close_peers` returns for a CQ error
        // completion: not a communication failure, still deferred.
        let internal = || {
            TeardownFailure::after_exit_window(
                Error::Internal("x"),
                "openshmem: libfabric teardown completion failed: y\n".to_owned(),
            )
        };
        assert!(!internal().error.is_communication_failure());

        // Two marked failures: nothing is written until the window has
        // passed with no event, then every line, in order.
        let written = report(&[internal(), communication()]);
        let lines: Vec<&str> = written.iter().map(|(_, line)| line.as_str()).collect();
        assert_eq!(
            lines,
            [
                "openshmem: libfabric teardown completion failed: y\n",
                "openshmem: endpoint close failed at finalize: x\n"
            ]
        );
        assert_deferred(&written);

        // A marked `Error::Internal` alone waits as well.
        let written = report(&[internal()]);
        assert_eq!(written.len(), 1);
        assert_deferred(&written);

        // An unmarked failure (no backend builds one today) is written
        // at once: the mark is the whole decision.
        let unmarked = TeardownFailure {
            defer: false,
            ..communication()
        };
        let written = report(&[unmarked]);
        assert_eq!(written.len(), 1);
        assert!(
            written[0].0 < Duration::from_millis(100),
            "{:?}",
            written[0].0
        );

        // Nothing failed: nothing written, no wait.
        let start = Instant::now();
        assert!(report(&[]).is_empty());
        assert!(start.elapsed() < Duration::from_millis(100));
    }

    /// `shmem_global_exit`'s drain needs the SIGTERM note (#117): when
    /// `sigaction` fails, the runtime's SIGTERM would kill the draining
    /// PE with status 143 and no `exit` flush, so it must not drain.
    /// SIGKILL cannot be caught, so `sigaction` refuses it (EINVAL): that
    /// is the real failure path, not a stub.
    #[test]
    fn global_exit_drains_only_with_the_sigterm_note_installed() {
        let window = std::time::Duration::from_millis(1_000);
        let refused = install_note_handler(libc::SIGKILL);
        assert_eq!(
            refused.as_ref().map_err(std::io::Error::raw_os_error),
            Err(Some(libc::EINVAL)),
            "sigaction(SIGKILL) must fail"
        );
        assert!(
            !plan_drain(1, window, || install_note_handler(libc::SIGKILL)),
            "a failed sigaction must fall back to the no-drain exit"
        );
        assert!(plan_drain(3, window, || Ok(())), "installed: drain");
        // The install is not attempted when there is nothing to drain.
        let never = || -> std::io::Result<()> { panic!("installed without a drain") };
        assert!(!plan_drain(0, window, never));
        assert!(!plan_drain(1, std::time::Duration::ZERO, never));
    }

    /// The child half of
    /// [`zero_window_applies_to_a_pmix_connect_failure`]: run alone, in a
    /// process of its own, with the window set to 0 and no PMIx server.
    #[test]
    #[ignore = "child process of zero_window_applies_to_a_pmix_connect_failure"]
    fn zero_window_connect_failure_child() {
        let error = init().expect_err("init must fail without a PMIx server");
        assert!(
            error.is_communication_failure(),
            "the connect failure must be one the C API's fatal path defers: {error:?}"
        );
        assert_eq!(
            global_exit_window(),
            std::time::Duration::ZERO,
            "OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS=0 was not applied before the connect"
        );
        let start = std::time::Instant::now();
        defer_to_global_exit(&error);
        let waited = start.elapsed();
        assert!(
            waited < std::time::Duration::from_millis(100),
            "the connect failure was deferred for {waited:?} with a zero window"
        );
        println!("ZERO-WINDOW-CONNECT-FAILURE-CHILD-OK");
    }

    /// `OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS=0` covers a failed PMIx
    /// connect (#117): `init` stored the parsed window only after
    /// `connect_new` succeeded, so the C API's `fatal` deferred a connect
    /// failure for the 1000 ms default. Runs the check in a child process
    /// (the window is process-global, and the child must see no PMIx
    /// server) and requires its marker line.
    #[test]
    fn zero_window_applies_to_a_pmix_connect_failure() {
        let exe = std::env::current_exe().expect("test binary path");
        let mut command = std::process::Command::new(exe);
        command
            .args([
                "--ignored",
                "--exact",
                "--nocapture",
                "--test-threads=1",
                "init::exit_event_tests::zero_window_connect_failure_child",
            ])
            .env(GLOBAL_EXIT_WINDOW_ENV, "0");
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("PMIX_") {
                command.env_remove(key);
            }
        }
        let output = command.output().expect("spawn the child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("ZERO-WINDOW-CONNECT-FAILURE-CHILD-OK"),
            "child failed ({}):\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// The exit-event handler, registered on every PE at init and run on
/// PMIx's progress thread.
///
/// The handler ALWAYS completes the PMIx event chain first (the pass-2
/// review of #65: exiting before the chain completes would kill the
/// progress thread with the outbound send of a notifier's own
/// `notify_event` still queued — peers would never be notified, and the
/// notifier's `PMIx_Abort` would never run).
///
/// - A **peer** receiving the notification then terminates with the
///   aborting PE's status: normally `exit(3)` flushes the C runtime's stdio
///   buffers and runs `atexit` handlers — the implicit-finalize handler
///   observes `is_exiting` and skips the collective finalize. That is the
///   1.3 `shmem_global_exit` contract ("normal termination of all PEs with
///   flushing of standard I/O"); the runtime's abort path (SIGKILL) cannot
///   provide it. But if this PE is itself inside that atexit finalize when
///   the peer's exit event arrives, [`terminate`] takes the #125 bypass:
///   `fflush(NULL)` then `_exit`, so it cannot re-enter atexit (the
///   remaining atexit handlers are not run; that is the point of the
///   bypass). The exit goes through the exit-once latch
///   ([`terminate`], #114).
/// - The **originator** (self-delivery while [`NOTIFYING`] is set, or
///   any delivery once [`ORIGINATOR`] is) returns instead: the
///   application thread is inside or past `notify_event` and continues
///   to its own `PMIx_Abort` / drain / `exit`.
/// - A foreign code (provisional-window delivery) passes through.
#[allow(clippy::too_many_arguments)] // the pmix-rs EventNotificationFn ABI
unsafe fn exit_event_handler(
    _registration: pmix::events::EventHandlerRef,
    status: i32,
    _source: *const std::ffi::c_void,
    _info: *mut std::ffi::c_void,
    _ninfo: usize,
    _results: *mut std::ffi::c_void,
    _nresults: usize,
    completion: Option<pmix::events::NotificationCallbackWrapper>,
    cbdata: *mut std::ffi::c_void,
) {
    let exit_status = exit_event_status(status);
    // Complete the chain on EVERY path before anything else: a stalled
    // chain blocks every later notification through this PMIx client,
    // including the blocking notify_event a notifier is sitting in.
    if let Some(completion) = completion {
        let mut no_results: [pmix::views::InfoView; 0] = [];
        completion.call(
            pmix::PmixStatus::from_raw(status),
            &mut no_results,
            None,
            std::ptr::null_mut(),
            cbdata,
        );
    }
    let Some(exit_status) = exit_status else {
        return; // a foreign code: chain completed, nothing to do
    };
    if NOTIFYING.load(Ordering::Acquire) || ORIGINATOR.load(Ordering::Acquire) {
        // Self-delivery (or this PE is itself global-exiting): the
        // application thread is inside notify_event or past it, on its
        // way to abort/drain/exit; IT performs the termination.
        return;
    }
    // A peer: latch the aborting PE's status (first exit wins), stop the
    // opt-in progress thread without touching the lifecycle mutex (the
    // application thread may hold it), and terminate cleanly — through
    // the exit-once latch, so an application thread on a fatal path
    // parks instead of calling `exit` concurrently (#114).
    if EXIT_STATUS.load(Ordering::Acquire) < 0 {
        EXIT_STATUS.store(exit_status, Ordering::Release);
    }
    DYING.store(true, Ordering::Release);
    EXIT_EVENT_SEEN.store(true, Ordering::Release);
    #[cfg(feature = "progress-thread")]
    crate::progress::request_stop_from_event_thread();
    terminate(exit_status);
}

/// Register [`exit_event_handler`] for the whole exit-code family.
/// Returns `None` (after a warning) when the runtime refuses the
/// registration: `shmem_global_exit` still works, but peers fall back
/// to the runtime's abort path (no clean flush).
fn register_exit_event_handler(_client: &PmixClient) -> Option<pmix::events::EventHandlerRef> {
    let codes: Vec<pmix::PmixStatus> = (0..=255)
        .map(|status| pmix::PmixStatus::Unknown(EXIT_EVENT_BASE + status))
        .collect();
    match pmix::events::register_event_handler(
        &codes,
        &pmix::info::empty(),
        Some(exit_event_handler),
        None,
    ) {
        Ok(reference) => Some(reference),
        Err(status) => {
            eprintln!(
                "openshmem: could not register the shmem_global_exit event handler ({status}); \
                 peers will be terminated by the runtime's abort path instead of exiting \
                 cleanly"
            );
            None
        }
    }
}

/// Terminate every PE in the job with `status`, mirroring
/// `shmem_global_exit`. Never returns.
///
/// 1.3 requires immediate notification of every PE and a
/// normal-termination flush of their standard I/O. The caller therefore
/// (1) notifies the job with a [`EXIT_EVENT_BASE`] code carrying the
/// status — every PE's handler exits it cleanly with that status — and
/// (2) only then falls back to `PMIx_Abort`, which tears down any PE
/// whose handler did not run (one that never reached `shmem_init`, or a
/// runtime without event support). OpenPMIx also delivers the
/// notification to THIS PE's own handler on the PMIx progress thread;
/// [`NOTIFYING`] makes the handler ignore that self-delivery so this
/// thread can proceed to its own abort/exit (the pass-2 review of #65).
///
/// (3) Then it DRAINS (#114, [`drain_peers_before_exit`]): it stays
/// alive, idle, until the runtime's job teardown sends it SIGTERM or the
/// global-exit window ([`GLOBAL_EXIT_WINDOW_ENV`], default 1 s) expires,
/// and only then exits. On a connection-based transport (UCX `tcp`) a
/// peer whose event is still in flight would otherwise reconnect to a PE
/// that is gone and report the refused connection as a failure. The
/// drain comes AFTER `PMIx_Abort`: a peer that exits before the job is
/// marked aborted is an "exit without finalize" to PRRTE, which then
/// rewrites a 0 status to 1. The added latency is bounded by the window;
/// under PRRTE the teardown's SIGTERM bounds it at about 250 ms (the
/// drain measured 1.1-251 ms on Beast, median 38 ms, over 136 #114
/// launches).
///
/// If the job is already dying (a peer aborted first) the notification
/// is skipped and the process exits with the status the aborting PE
/// published ([`EXIT_STATUS`]) — a survivor's exit must not override the
/// aborting PE's status.
///
/// The status is masked to `0..=255` on entry: the OS observes exit
/// codes modulo 256 anyway, and a single masked value keeps the caller,
/// the event, and the peers consistent.
pub fn global_exit(status: i32) -> ! {
    let status = status & 0xff;
    let already_dying = DYING.swap(true, Ordering::AcqRel);
    // Latch this PE's own status as the job's exit status when it is the
    // first to abort; otherwise keep the aborting PE's.
    if EXIT_STATUS.load(Ordering::Acquire) < 0 {
        EXIT_STATUS.store(status, Ordering::Release);
    }
    // Stop the opt-in progress thread first (post-merge review of #62):
    // it can be inside `ucp_worker_progress` while `exit(3)` runs the
    // `atexit` handlers. Same discipline as `finalize`'s committed
    // teardown. (`global_exit` may run before init or after a refused
    // finalize; a missing state just means there is no thread.)
    #[cfg(feature = "progress-thread")]
    let _ = with_state_mut(|state| {
        if let Some(mut thread) = state.progress.take() {
            thread.stop();
        }
        Ok(())
    });
    if !already_dying && is_initialized() {
        // Before the notification can reach anyone: from here on this
        // PE never exits from the handler.
        ORIGINATOR.store(true, Ordering::Release);
        let notified = with_state_mut(|state| {
            let Some(proc) = state.client.proc() else {
                return Err(Error::Internal("the PMIx client is not live"));
            };
            // NOTIFYING tells our own handler (self-delivery) to only
            // complete the chain: exiting there would kill the PMIx
            // progress thread with the peers' notification still queued.
            NOTIFYING.store(true, Ordering::Release);
            let result = pmix::events::notify_event(
                pmix::PmixStatus::Unknown(EXIT_EVENT_BASE + status),
                &proc,
                pmix::PmixDataRange::Global,
                &pmix::info::empty(),
            )
            .map_err(|status| {
                Error::Pmix(
                    pmix::PmixError::from_raw(status.to_raw()).unwrap_or(pmix::PmixError::Error),
                )
            });
            NOTIFYING.store(false, Ordering::Release);
            result
        });
        if let Err(error) = notified {
            let line = format!(
                "openshmem: shmem_global_exit: could not notify the peers to exit cleanly \
                 ({error}); falling back to the runtime's abort path\n"
            );
            let _ = std::io::Write::write_all(&mut std::io::stderr(), line.as_bytes());
        }
        // Drain only when there are peers to serve (a 1-PE job exits at
        // once, as before) and the SIGTERM note is in place (#117).
        let peers = with_hot(|hot| Ok(hot.size.saturating_sub(1))).unwrap_or(0);
        let drain = plan_drain(peers, global_exit_window(), install_sigterm_note);
        let _ = pmix::process_mgmt::abort(
            pmix::PmixStatus::from_raw(status),
            Some("shmem_global_exit"),
            None,
        );
        if drain {
            drain_peers_before_exit();
        }
    }
    // A survivor reacting to a dying job exits with the aborting PE's
    // status, not its own.
    let exit_status = if already_dying {
        exit_status_or(status)
    } else {
        status
    };
    terminate(exit_status)
}

/// Finalize the PMIx session.
///
/// Finalization is idempotent. The stored client is explicitly disconnected
/// before the state is cleared because `pmix-rs` does not finalize on `Drop`.
///
/// ## Snapshot teardown and the deliberate leak
///
/// `finalize` FIRST takes [`HOT`] out (every hot call while it is out
/// reports [`Error::NotInitialized`]) and then runs the fence-ordered
/// teardown below through the lifecycle state. The taken snapshot is
/// **restored** on the nothing-torn-down refusal paths (the
/// held-request timeout puts the state back, and the #42 contract that a
/// refused `finalize` leaves a fully working library is preserved), and
/// **leaked** once teardown is committed (see [`leak_hot`]). The leak is
/// what allows lock-free hot reads: the snapshot's `Arc` clones
/// (transport, peers, UCC runtime) keep those allocations alive until
/// process exit, so a hot call racing the start of `finalize` still
/// dereferences a live context.
///
/// What that means for teardown, resolved explicitly:
///
/// - Every teardown step driven by explicit FFI calls runs UNCHANGED, in
///   the #44 order: held-request barrier → UCC
///   runtime dropped (state's clone) → graceful endpoint close + flush (an
///   implicit quiet for any outstanding posted AMO) →
///   PMIx fence → heap unmap, then data-segment deregistration (the
///   executable's memory itself stays; safe: the leaked snapshot's transport Arc
///   keeps the UCX context / libfabric domain alive past the unmap —
///   1.3's finalize notes make the symmetric heap inaccessible once
///   released) → PMIx disconnect.
/// - The Drop-driven destructions (ucp_worker_destroy, ucp_cleanup, UCC
///   context cleanup, ucp_rkey_destroy) do NOT run at finalize: the leaked
///   snapshot holds a live `Arc` clone of each, so their refcounts never
///   reach zero in-process. They become process-exit work. This is the
///   accepted cost of one bounded leak per process — and it removes the
///   entire destroy-order hazard class (a freed-worker read can no longer
///   happen, because nothing is freed).
/// - The endpoint-close loop below moves the backend `ep` handles out of
///   the `Arc`-shared `PeerConnection` values. That is only sound because
///   those values are never dropped afterwards: the leaked snapshot holds a
///   clone of every peer `Arc`, so no refcount ever reaches zero and no
///   double-free of the moved-out handles can run.
///
/// ## Teardown ordering (non-blocking requests)
///
/// Every [`crate::rma::RmaRequest`] co-owns
/// backend transport state (the UCX request holds an `StWorker` `Arc` clone;
/// the libfabric handle co-owns the transport's progress/queue state), and
/// the LAST clone to drop can run backend destruction work (UCX:
/// `ucp_worker_destroy`). The backend's resources are destroyed when this
/// function drops the transport — after its worker, which is only sound once
/// no request clone can outlive it: a worker destroy after `ucp_cleanup`
/// reads the freed context (the live-found SEGV in `uct_mm_iface_query`).
///
/// The contract is therefore explicit: **all non-blocking requests must
/// be dropped before `finalize` is called** (a completed-but-still-held
/// request still owns its backend clone — `wait()`/`test()` do not release
/// it). Before tearing
/// anything down, `finalize` waits (bounded, see
/// `FINALIZE_REQUEST_DRAIN_TIMEOUT`) for the transport's outstanding-request
/// ledger to drain — under the Single-mode worker this is a same-thread
/// usage barrier, not a cross-thread race guard: requests are dropped on
/// the PE's owning thread (see `RmaRequest`'s contract note), so a
/// single-threaded caller holding a request can never observe the count
/// fall while finalize blocks. If requests are still held when the wait
/// expires, `finalize` returns [`Error::Usage`] without having destroyed
/// anything, and can be retried once the requests are dropped. Only at a
/// zero count does teardown proceed.
///
/// Collective requests are counted too. One that was dropped before it
/// completed may still write to the symmetric heap, so in that case the heap
/// stays mapped until the process exits.
pub fn finalize() -> Result<()> {
    // 1.3 `shmem_finalize` must complete pending communication. Run the
    // progress-aware barrier FIRST, while every PE's worker is still
    // serving its peers (post-merge review of #60, blocker 2): a PE
    // blocking later, inside the endpoint-close drain or the teardown
    // fence, would strand a peer still completing its own flush. This
    // runs before the snapshot is detached, so the fence wait loop can
    // drive transport progress, and on every refusal path below it has
    // torn nothing down.
    if is_initialized() {
        crate::env::debug(format_args!("finalize: begin (completion barrier)"));
        barrier_all_oob()?;
    }
    // Detach the hot snapshot FIRST (a taken snapshot is restored on the
    // nothing-torn-down refusal paths below, and leaked on the committed
    // teardown — see `leak_hot`): while it is out, hot calls report
    // NotInitialized and nothing on the per-operation path can race the
    // teardown.
    let mut hot = take_hot();
    let mut state = match lock_state() {
        Ok(state) => state,
        Err(error) => {
            // Lifecycle lock poisoned: a panic left the state locked. The
            // snapshot is still valid (nothing was torn down), so put it
            // back rather than stranding an intact state.
            if let Some(hot) = hot.take() {
                restore_hot(hot);
            }
            return Err(error);
        }
    };
    // Defensive second take: if a concurrent finalize took HOT null while
    // the concurrent init that completed before this lock was still
    // bootstrapping, that init published a snapshot AFTER the first take —
    // this one catches it before the state is torn down underneath it.
    // (Lifecycle calls are externally serialized by the API contract; this
    // closes the window anyway. Both takes returning Some is impossible —
    // init publishes once per process — but the stale one is leaked
    // defensively rather than dropped.)
    match (&hot, take_hot()) {
        (Some(_), extra) => leak_hot(extra),
        (None, Some(fresh)) => hot = Some(fresh),
        (None, None) => {}
    }
    let Some(shmem_state) = state.take() else {
        return Ok(());
    };
    // Posted AMOs need no pre-teardown step: with the flush-driven design
    // they are `ucp_atomic_post` calls (no request handle, nothing to
    // drain), and the graceful endpoint-close sequence below flushes every
    // endpoint before disconnecting — completing any outstanding post
    // remotely, an implicit quiet exactly as SHMEM's finalize performs.
    // Teardown barrier: no nb request's worker clone may outlive the UCX
    // context this function is about to destroy. The ledger is polled
    // through an `Arc`; under the Single-mode worker requests are dropped
    // on the PE's owning thread (requests are `!Send`, so they drop on
    // the thread that posted them), so this is
    // a same-thread usage barrier rather than a cross-thread wait.
    let outstanding = shmem_state.transport.outstanding_requests();
    let deadline = std::time::Instant::now() + FINALIZE_REQUEST_DRAIN_TIMEOUT;
    while outstanding.count() > 0 {
        if std::time::Instant::now() >= deadline {
            // Nothing has been torn down yet: publish the snapshot again
            // (the state it mirrors is intact — the #42 contract that a
            // refused finalize leaves a fully working library), put the
            // state back untouched, and report the contract violation
            // instead of racing the held requests' `StWorker` drops
            // against the freed UCX context.
            if let Some(hot) = hot.take() {
                restore_hot(hot);
            }
            *state = Some(shmem_state);
            return Err(Error::Usage(
                "finalize() called while non-blocking requests are still held; \
                 drop them first",
            ));
        }
        std::thread::sleep(FINALIZE_REQUEST_DRAIN_POLL);
    }
    // ── Graceful, fence-ordered teardown (classic UCX discipline) ──
    //
    // Remote workers must not be torn down before their peers' endpoints
    // have finished disconnecting, or the kernel resets the connections
    // (the `Connection reset by remote peer` noise) and a peer mid-close
    // can hit a freed worker. The proven sequence:
    //
    //   1. drop the UCC runtime first — its tl/ucp component holds this
    //      worker's endpoint handles;
    //   2. close every peer connection (complete every outstanding
    //      operation — an implicit quiet for any posted AMO — then
    //      gracefully retire the handles), backend-owned through
    //      [`Transport::close_peers`];
    //   3. PMIx fence: an out-of-band barrier — no PE proceeds until
    //      every PE has finished closing its connections;
    //   4. only then destroy the backend's resources; the PMIx client
    //      disconnects last.
    //
    // With the leaked snapshot, step 1 drops the STATE's `Arc` clone but
    // the UCC runtime itself stays allocated until process exit (the
    // snapshot holds a clone) — nothing touches UCC after this point (the
    // collective entry points read the null `HOT` and report
    // NotInitialized), so "allocated" is strictly safer than "destroyed
    // while its endpoint handles are referenced": the use-after-close
    // hazard step 1 exists to prevent cannot occur. Steps 2-4 run
    // unchanged through the state's own handles.
    let mut shmem_state = shmem_state;
    // Committed teardown starts with the non-default communication
    // contexts (§shmem_finalize: "This routine destroys all shareable
    // contexts"; PRIVATE leftovers too, so no worker outlives finalize).
    // Each destroy quiets its context first. That quiet needs the
    // peers' default workers, which are still progressing: every PE is
    // past the completion barrier and will keep driving its default
    // worker through its own context teardown, endpoint close and the
    // teardown fence below. The progress thread, if any, still runs.
    let context_failures = shmem_state
        .user_contexts
        .destroy_all(&shmem_state.transport);
    report_teardown_failures(
        &context_failures,
        global_exit_window(),
        &mut write_stderr_line,
    );
    // Then stop and join the progress thread
    // (#61), so its worker clone is gone and no background
    // `ucp_worker_progress` runs while endpoints close and resources are
    // released. (The refusal path above leaves it running.)
    #[cfg(feature = "progress-thread")]
    if let Some(mut thread) = shmem_state.progress.take() {
        thread.stop();
    }
    // UCC holds this worker's endpoint handles (team ep params) — its
    // runtime must die before the connections close.
    #[cfg(feature = "collectives")]
    drop(shmem_state.collectives.take());
    // Move the backend endpoint handles out of the `Arc`-shared
    // `PeerConnection` values and hand them to the backend's own close
    // sequence (the UCX rkey-destroy/endpoint-close discipline, or the
    // libfabric counter-drain; see each backend's `close_peers`). The
    // move is only sound because the moved-from values are never
    // dropped afterwards: the leaked snapshot holds a clone of every peer
    // `Arc`, so no refcount ever reaches zero and no double-free of the
    // moved-out handles can run (see `leak_hot`).
    let peers: Vec<Arc<PeerConnection<Backend>>> = std::mem::take(&mut shmem_state.peers)
        .into_values()
        .collect();
    let endpoints: Vec<<Backend as Transport>::Ep> = peers
        .iter()
        .map(|peer| {
            // SAFETY: `peer` is behind an `Arc` whose refcount never
            // reaches zero (the leaked snapshot holds a clone of every
            // peer `Arc`), so the moved-from value is never dropped and
            // the `ep` handle has exactly this one owner from here on.
            unsafe { std::ptr::read(std::ptr::addr_of!(peer.ep)) }
        })
        .collect();
    let failures = shmem_state.transport.close_peers(endpoints);
    // Reported after the global-exit deferral, not by the backend
    // (#117). This PE holds the lifecycle lock here; if the exit event
    // arrives, its handler exits the process and the C API's
    // `finalize_at_exit` returns early on `is_exiting`, never taking the
    // lock. (When this `finalize` is itself the implicit one, inside
    // `exit`'s atexit handler, a peer exit event arriving during the
    // deferral makes the handler's `terminate` take the #125 bypass
    // (fflush + `_exit`) instead of nesting a second `exit` — the #114
    // race fixed in #125.)
    report_teardown_failures(&failures, global_exit_window(), &mut write_stderr_line);
    crate::env::debug(format_args!("finalize: peer endpoints closed"));

    // Out-of-band barrier: every PE has closed its endpoints before any
    // PE destroys its worker.
    //
    // A `?` here would be a trap: the error return would drop
    // `shmem_state` in declaration order, destroying the worker WITHOUT a
    // completed fence — the resets this sequence exists to prevent — and
    // leave STATE empty so a later `finalize()` silently returned Ok
    // without disconnecting. Instead, put the state back and report the
    // error: the endpoints are already closed, so a retried `finalize()`
    // re-runs as a no-op drain and re-attempts the fence. (Peers already
    // inside their fence keep waiting until PMIx resolves — the retry is
    // their only chance to complete it.)
    //
    // The fence is `fence_nb` + a yield loop, and the loop KEEPS DRIVING
    // THE WORKER (post-merge review of #60, blocker 2): a peer can still
    // be inside its own endpoint close while this PE already finished
    // closing — on UCX tcp that peer's close handshake needs THIS PE's
    // worker progress, and stopping it is exactly the 30 s
    // `endpoint close drain timed out` stall main exhibits on tcp. The
    // fence completion itself is PMIx-side (its own progress thread), so
    // the loop only yields between progress rounds.
    let fenced = fence_nb_wait(&shmem_state.client, || {
        shmem_state
            .transport
            .with_worker(crate::transport::WorkerProgress::progress);
        Ok(())
    });
    if let Err(error) = fenced {
        // The endpoints are already closed here, so the snapshot is NOT
        // published again — new hot traffic against closed endpoints is
        // refused with NotInitialized (strictly safer than serving the
        // closed-endpoint state). The state goes back for the retried
        // finalize, which is the only caller that can still use it.
        leak_hot(hot.take());
        // HOT is not restored. Drop the level with it so a query cannot
        // observe a level for a snapshot that is gone.
        crate::thread::clear_provided();
        state.replace(shmem_state);
        return Err(error);
    }

    crate::env::debug(format_args!("finalize: teardown fence complete"));
    // Teardown is committed from here: leak the snapshot (see `leak_hot`).
    // Its `Arc` clones keep the worker/context/UCC runtime/peer handle
    // structs allocated until process exit; the Drop-driven destructions
    // below consequently become process-exit work, while every FFI-driven
    // teardown step still runs, in the #44 order.
    leak_hot(hot.take());
    // The snapshot is leaked; the level is not. A later init (the Rust
    // API allows init after finalize) stores a new one before publishing.
    crate::thread::clear_provided();

    // Dismantle in explicit order: the leaked snapshot keeps the
    // transport's resources alive until process exit (see `leak_hot`),
    // so the Drop-driven destruction below is process-exit work anyway.
    // The heap is dropped (not leaked) after the fence: 1.3's
    // `shmem_finalize` notes say the released resources — including the
    // symmetric heap — are no longer accessible to the program, so a
    // post-finalize read of symmetric data is off-contract, and the
    // drop is safe here because the snapshot's transport Arc keeps the
    // UCX context / libfabric domain alive past the unmap (the order
    // the backends' Drop discipline requires).
    let crate::init::ShmemState {
        peers,
        heap,
        data,
        transport,
        client,
        exit_handler,
        user_contexts,
        ..
    } = shmem_state;
    // Only the peer directory is left in it: every context was destroyed
    // at the start of the committed teardown.
    drop(user_contexts);
    drop(peers);
    #[cfg(feature = "collectives")]
    let heap_in_use = crate::coll::abandoned();
    #[cfg(not(feature = "collectives"))]
    let heap_in_use = false;
    if heap_in_use {
        std::mem::forget(heap);
    } else {
        drop(heap);
    }
    drop(data);
    drop(transport);
    if let Some(handler) = exit_handler {
        // Deregister before disconnect: no late event delivery can run
        // against a finalizing process (the handler exits the process,
        // which would race this very teardown).
        let _ = pmix::events::deregister_event_handler(handler, None);
    }
    client.disconnect(None).map_err(|status| {
        Error::Pmix(pmix::PmixError::from_raw(status).unwrap_or(pmix::PmixError::Error))
    })?;
    crate::env::debug(format_args!("finalize: complete"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queries_fail_before_initialization() {
        assert!(matches!(my_pe(), Err(Error::NotInitialized)));
        assert!(matches!(n_pes(), Err(Error::NotInitialized)));
    }

    #[test]
    fn finalize_is_idempotent_without_a_pmix_server() {
        finalize().expect("finalize before init is a no-op");
        finalize().expect("repeated finalize is a no-op");
    }

    /// Run this test under a PMIx DVM (for example, `prterun -n 2 ...`).
    #[test]
    #[ignore = "requires a live PMIx server / PRRTE DVM"]
    fn dvm_reports_rank_and_size() {
        init().expect("PMIx init");
        assert!(my_pe().expect("rank") < n_pes().expect("size") as u32);
        assert!(n_pes().expect("size") >= 1);
        finalize().expect("PMIx finalize");
    }

    /// Run under a PMIx DVM: after `finalize`, every hot-path call must
    /// report `NotInitialized` through the detached (null) snapshot — the
    /// lock the hot path no longer takes means the snapshot's absence is the
    /// ONLY thing standing between a post-finalize call and freed UCX
    /// handles, so this is the contract that must hold.
    #[test]
    #[ignore = "requires a live PMIx server / PRRTE DVM"]
    fn dvm_hot_calls_fail_after_finalize() {
        init().expect("PMIx init");
        finalize().expect("PMIx finalize");
        // Identity queries.
        assert!(matches!(my_pe(), Err(Error::NotInitialized)));
        assert!(matches!(n_pes(), Err(Error::NotInitialized)));
        // RMA / AMO / completion paths.
        assert!(matches!(crate::rma::quiet(), Err(Error::NotInitialized)));
        assert!(matches!(
            crate::rma::quiet_pe(0),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(crate::rma::fence(), Err(Error::NotInitialized)));
        assert!(matches!(
            crate::rma::putmem(0, &[0u8; 8], 0),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(
            crate::rma::fetch::<u8>(0, 0, 8),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(
            crate::rma::atomic_add::<u64>(0, 0, 1),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(
            crate::rma::atomic_add_post::<u64>(0, 0, 1),
            Err(Error::NotInitialized)
        ));
        // Symheap read helpers.
        assert!(matches!(
            crate::symheap::heap_base(),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(
            crate::symheap::malloc_local_ptr(crate::symheap::SymPtr(usize::MAX)),
            Err(Error::NotInitialized)
        ));
        // A second finalize stays a no-op.
        finalize().expect("repeated finalize is a no-op");
    }

    /// Run under a PMIx DVM with `OPENSHMEM_RS_TEST_EXPECT_HEAP_BYTES` set
    /// to the 16-byte-rounded heap size the job's `SHMEM_SYMMETRIC_SIZE` /
    /// `SMA_SYMMETRIC_SIZE` configuration must produce (for example
    /// `SHMEM_SYMMETRIC_SIZE=1M OPENSHMEM_RS_TEST_EXPECT_HEAP_BYTES=1048576
    /// prterun -np 2 <lib-test-binary> --ignored --exact
    /// init::tests::dvm_heap_capacity_follows_sma_symmetric_size`). The
    /// expectation is a separate plain integer on purpose: it is not
    /// derived from the parser under test.
    ///
    /// Asserts, on every PE: the user-visible capacity equals the
    /// expectation, one allocation of exactly that many bytes succeeds and
    /// leaves the heap exhausted, and one allocation larger than it fails.
    /// Does NOT prove anything about peers' heaps beyond what init's
    /// bootstrap symmetry check already enforces (every PE must publish
    /// the same capacity, or init fails).
    #[test]
    #[ignore = "requires a PMIx DVM with OPENSHMEM_RS_TEST_EXPECT_HEAP_BYTES set"]
    fn dvm_heap_capacity_follows_sma_symmetric_size() {
        let expected: usize = std::env::var("OPENSHMEM_RS_TEST_EXPECT_HEAP_BYTES")
            .expect("OPENSHMEM_RS_TEST_EXPECT_HEAP_BYTES must be exported to every PE")
            .parse()
            .expect("OPENSHMEM_RS_TEST_EXPECT_HEAP_BYTES must be a plain integer");
        init().expect("PMIx init");
        assert_eq!(
            crate::symheap::heap_capacity().expect("heap capacity"),
            expected
        );
        let whole = crate::symheap::malloc(expected).expect("whole-heap allocation");
        assert_eq!(
            crate::symheap::malloc(crate::symheap::HEAP_ALIGNMENT),
            Err(Error::HeapExhausted)
        );
        crate::symheap::free(whole).expect("free");
        assert_eq!(
            crate::symheap::malloc(expected + crate::symheap::HEAP_ALIGNMENT),
            Err(Error::HeapExhausted)
        );
        finalize().expect("PMIx finalize");
    }

    /// Run under a PMIx DVM with a malformed heap-size variable exported
    /// to every PE and `OPENSHMEM_RS_TEST_EXPECT_BAD_VAR` naming the
    /// variable that must be reported (for example
    /// `SMA_SYMMETRIC_SIZE=garbage OPENSHMEM_RS_TEST_EXPECT_BAD_VAR=SMA_SYMMETRIC_SIZE
    /// prterun -np 3 <lib-test-binary> --ignored --exact
    /// init::tests::dvm_malformed_symmetric_size_fails_init_naming_the_variable`).
    ///
    /// Asserts, on every PE: `init` returns `Error::Usage` whose message
    /// starts with that variable's name (no silent 64 MiB default), and
    /// leaves the library uninitialized (a following `finalize` is a no-op
    /// and identity queries report `NotInitialized`). A prterun rc of 0
    /// therefore means every PE observed the error; the C API's fatal
    /// path (job abort, rc != 0) is covered by
    /// `openshmem-c/tools/sma_env_check.sh`.
    #[test]
    #[ignore = "requires a PMIx DVM with a malformed SMA_SYMMETRIC_SIZE"]
    fn dvm_malformed_symmetric_size_fails_init_naming_the_variable() {
        let variable = std::env::var("OPENSHMEM_RS_TEST_EXPECT_BAD_VAR")
            .expect("OPENSHMEM_RS_TEST_EXPECT_BAD_VAR must be exported to every PE");
        match init() {
            Err(Error::Usage(message)) => assert!(
                message.starts_with(&format!("{variable} ")),
                "the error must name {variable}: {message}"
            ),
            other => panic!("init must refuse a malformed {variable}, got {other:?}"),
        }
        assert!(!is_initialized());
        assert!(matches!(my_pe(), Err(Error::NotInitialized)));
        finalize().expect("finalize after a refused init is a no-op");
    }

    /// Run under a PMIx DVM with `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx` exported
    /// to every PE (for example,
    /// `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx prterun -n 2 --output ... cargo test -- --ignored dvm_ucx_allocated`):
    /// the job must boot on UCX-allocated (symmetric-rkey) heap segments and
    /// serve cross-PE put/get through them. This is the no-RDMA-host path a
    /// private `Vec` registration cannot provide. **UCX transport only** —
    /// the libfabric backend refuses the allocation mode (it has no
    /// symmetric-mapping equivalent), so the test only exists under the
    /// `ucx` feature.
    #[cfg(feature = "ucx")]
    #[test]
    #[ignore = "requires a PMIx DVM with SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx"]
    fn dvm_ucx_allocated_heap_boots_and_serves_rma() {
        crate::init::init().expect("PMIx init on a UCX-allocated symmetric heap");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let ptr = crate::symheap::malloc(8).expect("symmetric allocation");
        // Local write pointer into the UCX-allocated segment (gups-style
        // direct local update).
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local pointer");
        unsafe { (local as *mut u64).write(pe as u64) }
        // Cross-PE roundtrip through the allocated segments: put my marker
        // into the peer's slot, complete it, read it back.
        let peer = (pe + 1) % n;
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        crate::rma::put(peer, &[peer as u64], offset).expect("cross-PE put");
        crate::rma::quiet().expect("quiet");
        let observed = crate::rma::fetch::<u64>(peer, offset, 1).expect("cross-PE get");
        assert_eq!(observed, vec![peer as u64]);
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Slice 21, under a PMIx DVM (np >= 2; one test per launch):
    ///
    /// - after `shmem_init` the provided level is FUNNELED and, on UCX
    ///   without `progress-thread`, the published default worker is the
    ///   lock-free `StWorker` (the FUNNELED put path takes no mutex);
    /// - `shmem_malloc`'s shape (`symheap::malloc`, then the exit
    ///   `barrier_all`, as `openshmem-c/src/memory.rs` calls them)
    ///   releases the lifecycle mutex before the barrier waits; so does
    ///   `shmem_free`'s (entry barrier, then `symheap::free`, then any
    ///   later barrier); the barrier's signal wait and its quiet reached
    ///   the lifecycle check (which panics if this thread still holds the
    ///   mutex);
    /// - `clear_lock` quiets the default context only (exactly one
    ///   `rma::quiet` entry; it takes no context argument, so it cannot
    ///   reach one), and that quiet and the hand-off wait run with no
    ///   lifecycle mutex held;
    /// - `ctx_destroy`'s implicit quiet runs after the mutex is released.
    ///
    /// What it does not show: that another THREAD could run while this
    /// one waits (this test is FUNNELED; the MULTIPLE windows are
    /// `ctx::tests::dvm::dvm_ctx_multiple_private_contexts_run_concurrently`
    /// on UCX, #150, and
    /// `ctx::tests::dvm::dvm_lf_multiple_private_contexts_run_concurrently`
    /// on libfabric, #151),
    /// or that the context's put was still in flight at the lock release
    /// (shared memory completes puts inline).
    #[test]
    #[ignore = "requires a live PMIx server / PRRTE DVM"]
    fn dvm_funneled_state_model_waits_run_without_the_lifecycle_mutex() {
        use crate::thread::ThreadLevel;
        init().expect("init");
        assert_eq!(
            crate::thread::load_provided().expect("level"),
            ThreadLevel::Funneled
        );
        #[cfg(all(feature = "ucx", not(feature = "progress-thread")))]
        assert!(
            with_hot(|hot| Ok(hot.transport.uses_st_worker())).expect("hot"),
            "shmem_init publishes StWorker"
        );
        let me = my_pe().expect("rank") as usize;
        let n = n_pes().expect("size");
        let right = (me + 1) % n;
        let held = || LIFECYCLE_HELD.with(std::cell::Cell::get);

        // shmem_malloc = allocate, then the implicit barrier.
        let checks = lifecycle_checks();
        let block = crate::symheap::malloc(64).expect("malloc");
        assert_eq!(held(), 0, "malloc returned with the lifecycle mutex held");
        crate::barrier::barrier_all().expect("malloc's implicit barrier");
        assert!(
            lifecycle_checks() >= checks + 2,
            "the barrier's quiet and signal wait ran their lifecycle check"
        );
        let base = crate::symheap::heap_base().expect("base");
        let offset = block.offset_from(base).expect("offset");
        let local = crate::symheap::malloc_local_ptr(block)
            .expect("local")
            .cast::<u64>();
        for word in 0..8 {
            // SAFETY: inside the fresh 64-byte allocation; no peer touches
            // it before the barrier below.
            unsafe { local.add(word).write_volatile(0) };
        }
        crate::barrier::barrier_all().expect("zeroed");

        // A context put, then the default-only clear_lock.
        let ctx = crate::ctx::ctx_create(0).expect("ctx_create");
        crate::lock::set_lock(offset).expect("set_lock");
        crate::rma::ctx_putmem(ctx, right, &[me as u8 + 1; 8], offset + 16).expect("ctx put");
        let quiets = crate::rma::quiet_calls();
        let checks = lifecycle_checks();
        crate::lock::clear_lock(offset).expect("clear_lock");
        assert_eq!(
            crate::rma::quiet_calls() - quiets,
            1,
            "clear_lock ran exactly one default-context quiet"
        );
        assert!(lifecycle_checks() > checks, "its quiet ran the check");
        assert_eq!(held(), 0);
        crate::rma::ctx_quiet(ctx).expect("the context's own quiet");
        let checks = lifecycle_checks();
        crate::ctx::ctx_destroy(ctx).expect("ctx_destroy");
        assert!(
            lifecycle_checks() > checks,
            "ctx_destroy's implicit quiet ran after the mutex was released"
        );
        crate::barrier::barrier_all().expect("puts visible");
        let landed = crate::rma::fetch::<u8>(me, offset + 16, 8).expect("local get");
        let left = (me + n - 1) % n;
        assert_eq!(landed, vec![left as u8 + 1; 8], "the left PE's context put");

        // shmem_free = the entry barrier, then free (memory.rs); a later
        // barrier must not find the mutex still held either.
        let checks = lifecycle_checks();
        crate::barrier::barrier_all().expect("free's entry barrier");
        assert!(lifecycle_checks() >= checks + 2);
        crate::symheap::free(block).expect("free");
        assert_eq!(held(), 0, "free returned with the lifecycle mutex held");
        let checks = lifecycle_checks();
        crate::barrier::barrier_all().expect("barrier after free");
        assert!(lifecycle_checks() >= checks + 2);
        finalize().expect("finalize");
    }
}

#[cfg(test)]
mod exit_atexit_tests {
    use super::*;

    /// #125: `atexit_begin` arms the bypass and `terminate_needs_bypass`
    /// reports it, so a concurrent `terminate` takes the `_exit` path
    /// instead of re-entering `exit`/atexit. The exit itself is not
    /// exercised (it would kill the test runner); the decision is.
    #[test]
    fn atexit_begin_arms_terminate_bypass() {
        assert!(
            !terminate_needs_bypass(),
            "bypass should start disarmed in a fresh test process"
        );
        atexit_begin();
        assert!(
            terminate_needs_bypass(),
            "after atexit_begin the bypass must be armed"
        );
        // Idempotent.
        atexit_begin();
        assert!(terminate_needs_bypass());
    }
}
