//! UCX transport setup and capability gating.
//!
//! The transport is deliberately gated by UCX context creation with the RMA
//! feature. This asks UCX, rather than parsing `ucx_info -d`, whether the
//! locally configured transports can provide the requested UCP API.
//!
//! UCX transport expectations:
//! - `self`/`cma`/intra-node transports support single-PE loopback.
//! - `tcp` has no UCT atomic operations. UCP still completes AMOs,
//!   including fetching and/or, by software emulation over active
//!   messages when tcp is the selected lane (`amo_am`). `UCX_ATOMIC_MODE`
//!   (`cpu`, `device`, or `guess`) does not add atomics to a transport
//!   that has none.
//! - `ib`/`rc` and `rc_verbs` are the production inter-node transports.
//!
//! Transport selection and cross-node endpoint exchange are intentionally
//! left to the bootstrap ([`crate::bootstrap`]); the address blob the
//! exchange carries is [`UcxTransport`]'s own packed worker address (the
//! heap's remote-access record travels through the exchange's separate
//! descriptor publication). A successful `UcxTransport::new` only claims
//! that UCX accepted the RMA context features on this process.

use std::sync::Arc;

use ucx_sys::context;
use ucx_sys::context::Context;
use ucx_sys::ep;
use ucx_sys::ep::Ep;
use ucx_sys::worker::MultiWorker;
use ucx_sys::worker::RemoteWorkerAddress;
use ucx_sys::worker::StWorker;
use ucx_sys::{Completion, RequestParamBuilder};

use crate::addr::{Segment, SymAddr};
use crate::error::{Error, Result};
use crate::symheap::AllocMode;
use crate::transport::state::{Counter, OnceSlot, OneThread, Shareable, StateModel};
use crate::transport::{
    AmoOp, AmoPostOp, AmoWidth, FetchAmoOp, HeapSegment, OutstandingRequests, PeerRecord,
    PeerSegment, PutOpHandle, Transport, TransportCapabilities, WorkerProgress,
};

/// `UCP_MEM_MAP_ALLOCATE` (`ucp_mem_map` flag; value 2, UCP 1.x ABI): UCX
/// allocates the region instead of registering caller memory.
///
/// Defined locally because ucx-sys does not re-export the flag constants;
/// gups-rs passes the same literal (`flags(2 | 8)`).
const UCP_MEM_MAP_ALLOCATE: u32 = 2;
/// `UCP_MEM_MAP_SYMMETRIC_RKEY` (value 8): rkeys packed for this region are
/// symmetric, so peers can reach a UCX-allocated (shared) segment on
/// transports without RDMA registration, via sysv/posix.
const UCP_MEM_MAP_SYMMETRIC_RKEY: u32 = 8;

/// The UCX worker mode to request first for `requested`.
///
/// - MULTIPLE asks for [`ucx_sys::ThreadMode::Multi`] (slice 25), with or
///   without `progress-thread`: the progress thread then calls
///   `MultiWorker::progress`, which takes no crate lock. A UCX built
///   without `--enable-mt` grants `Single` for that request;
///   [`open_transport`] then asks again for `Serialized` (the honest
///   lower level), so a non-MT UCX still provides SERIALIZED.
/// - SERIALIZED asks for `Serialized` (published as [`locked::LockedWorker`]).
/// - SINGLE, FUNNELED and `shmem_init` ask for `Single` (`StWorker`, no
///   lock), unless `progress-thread` is on: its thread shares the
///   worker, and Serialized mode plus [`locked::LockedWorker`]'s mutex is
///   how those two threads stay non-concurrent inside UCX.
fn ucx_mode_for(requested: crate::thread::ThreadLevel) -> ucx_sys::ThreadMode {
    use crate::thread::ThreadLevel;
    match requested {
        ThreadLevel::Multiple => ucx_sys::ThreadMode::Multi,
        ThreadLevel::Serialized => ucx_sys::ThreadMode::Serialized,
        ThreadLevel::Single | ThreadLevel::Funneled => {
            if cfg!(feature = "progress-thread") {
                ucx_sys::ThreadMode::Serialized
            } else {
                ucx_sys::ThreadMode::Single
            }
        }
    }
}

/// True when `requested` may be published on a threaded (Serialized or
/// Multi) worker: SERIALIZED, MULTIPLE, and every level under
/// `progress-thread`. A SINGLE/FUNNELED request outside that feature must
/// get the lock-free `StWorker`.
fn wants_threaded_worker(requested: crate::thread::ThreadLevel) -> bool {
    !matches!(ucx_mode_for(requested), ucx_sys::ThreadMode::Single)
}

/// The Serialized-mode worker handle.
///
/// Used by `init_thread(SERIALIZED)`, by `init_thread(MULTIPLE)` when UCX
/// does not grant `ThreadMode::Multi`, and by every SINGLE/FUNNELED init
/// when `progress-thread` is on. Not cfg-gated: decision D5
/// is one binary, so the default build must be able to create this
/// handle without a cargo feature.
mod locked {
    use std::marker::PhantomData;

    use ucx_sys::Status;
    use ucx_sys::ep::{Ep, Params};
    use ucx_sys::worker::{MtWorker, Worker};

    /// ucx-rs's Serialized-mode `MtWorker` (one mutex around the worker)
    /// behind the `StWorker`-shaped surface the backend calls, so the
    /// backend's every `with` closure takes the same lock the progress
    /// thread's `progress()` takes.
    ///
    /// `MtWorker` itself is `Send + Sync` (ucx-rs's audited impls); this
    /// wrapper is deliberately `!Send + !Sync` (the `PhantomData<*const
    /// ()>` marker) so the auto traits of `UcxTransport` and the nb
    /// request handles stay `!Send + !Sync` on both the FUNNELED and
    /// SERIALIZED paths. A second thread at SERIALIZED enters through the
    /// C API's snapshot pointer, not by moving this value. The progress
    /// thread, when the feature is on, gets its own `MtWorker` clone.
    #[derive(Debug, Clone)]
    pub(crate) struct LockedWorker {
        inner: MtWorker,
        _single_thread: PhantomData<*const ()>,
    }

    impl LockedWorker {
        /// Wrap a worker; ucx-rs refuses a worker whose GRANTED mode is
        /// not Serialized/Multi.
        pub(crate) fn new(worker: Worker) -> Result<Self, Status> {
            Ok(Self {
                inner: MtWorker::new(worker)?,
                _single_thread: PhantomData,
            })
        }

        /// Run `operation` with the worker locked.
        pub(crate) fn with<F, T>(&self, operation: F) -> T
        where
            F: FnOnce(&Worker) -> T,
        {
            self.inner.with_worker(operation)
        }

        /// Create an endpoint, under the lock.
        pub(crate) fn create_ep(&self, params: Params<'_>) -> Result<Ep, Status> {
            self.inner.create_ep(params)
        }

        /// The `Send` clone the progress thread drives.
        #[cfg(feature = "progress-thread")]
        pub(crate) fn progress_handle(&self) -> MtWorker {
            self.inner.clone()
        }
    }
}

/// The worker handle published at init.
///
/// One binary (D5). The variant is chosen once, in [`open_transport`],
/// and the no-ctx path does not load the thread level to find it. `with`
/// on [`Self::Single`] is [`StWorker::with`]: no lock and no atomic. A
/// predicted match is the cost of keeping the handles in one type; it is
/// not a lock on the FUNNELED path. [`Self::Serialized`] is
/// [`locked::LockedWorker`]: every `with` closure, including `quiet`'s
/// flush, holds that mutex for the whole closure. [`Self::Multi`] is
/// ucx-rs [`MultiWorker`] (slice 25): UCX granted `ThreadMode::Multi`,
/// `with` takes no lock (UCX takes and releases its own worker lock
/// inside each call), so several threads may be inside `with` at once;
/// every wait here is a progress + poll loop the calling thread runs, so
/// a waiting thread holds no lock between rounds. Never call
/// `Worker::fence` inside a Multi `with` (UCX's strong fence waits while
/// holding the worker lock); use [`MultiWorker::fence`].
#[derive(Debug, Clone)]
enum WorkerHandle {
    Single(StWorker),
    Serialized(locked::LockedWorker),
    Multi(MultiWorker),
}

/// [`WorkerHandle::with`]'s Multi arm: `operation` on the Multi worker, no
/// crate lock. `#[inline(never)]` keeps the closure's third copy out of
/// the callers' bodies (see the call site).
#[inline(never)]
fn with_multi<F, T>(worker: &MultiWorker, operation: F) -> T
where
    F: FnOnce(&ucx_sys::worker::Worker) -> T,
{
    worker.with_worker(operation)
}

impl WorkerHandle {
    #[inline]
    fn with<F, T>(&self, operation: F) -> T
    where
        F: FnOnce(&ucx_sys::worker::Worker) -> T,
    {
        match self {
            // No lock, no atomic. This is the arm `shmem_init` publishes.
            Self::Single(worker) => worker.with(operation),
            Self::Serialized(worker) => worker.with(operation),
            // No crate lock (UCX's own lock is per call). Out of line, like
            // the Serialized arm's `MtWorker::with_worker`, so the closure
            // body is not inlined a third time into every caller: callers
            // keep main's inlining shape on the FUNNELED path.
            Self::Multi(worker) => with_multi(worker, operation),
        }
    }

    /// Create an endpoint on this worker. The Multi arm hands back the
    /// plain [`Ep`] (not ucx-rs's `MultiEp`): the endpoint lives in a
    /// [`UcxPeerEndpoint`], which is closed before the worker is
    /// destroyed (finalize's `close_peers`, a context's `destroy`), and
    /// UCX's MULTI grant covers concurrent calls on it, which is the
    /// argument ucx-rs's `MultiEp` impls rest on (the `Ep`'s own Rust
    /// state is a raw handle and an `Arc<AtomicBool>`).
    fn create_ep(
        &self,
        params: ucx_sys::ep::Params<'_>,
    ) -> std::result::Result<ucx_sys::ep::Ep, ucx_sys::Status> {
        match self {
            Self::Single(worker) => worker.create_ep(params),
            Self::Serialized(worker) => worker.create_ep(params),
            Self::Multi(worker) => worker.worker().create_ep(params),
        }
    }

    #[cfg(test)]
    fn is_single(&self) -> bool {
        matches!(self, Self::Single(_))
    }

    #[cfg(test)]
    fn is_multi(&self) -> bool {
        matches!(self, Self::Multi(_))
    }

    /// The `Send` clone the progress thread drives: the `MtWorker` behind
    /// a Serialized handle, or the `MultiWorker` itself (the thread then
    /// calls `MultiWorker::progress`, no crate lock). Never a Single
    /// worker: `progress-thread` init refuses to publish one.
    #[cfg(feature = "progress-thread")]
    fn progress_handle(&self) -> crate::progress::UcxProgress {
        match self {
            Self::Serialized(worker) => {
                crate::progress::UcxProgress::Serialized(worker.progress_handle())
            }
            Self::Multi(worker) => crate::progress::UcxProgress::Multi(worker.clone()),
            Self::Single(_) => unreachable!(
                "progress-thread init publishes LockedWorker or MultiWorker; Single has no progress handle"
            ),
        }
    }
}

/// An owned UCX context and worker for one OpenSHMEM PE.
///
/// ## FUNNELED and SINGLE (`shmem_init`, `init_thread(SINGLE|FUNNELED)`)
///
/// The worker is created `ThreadMode::Single` and wrapped as a ucx-rs
/// `StWorker` ([`WorkerHandle::Single`]). UCX granted Single, so the
/// worker has no internal locking and [`WorkerHandle::with`] adds none.
/// Soundness is the FUNNELED contract: only the thread that called
/// `init` or `init_thread` may call the library. Other threads may
/// exist and must not enter it. A library call from another thread is
/// undefined behavior. Held `PutmemRequest` / `GetmemRequest` stay
/// `!Send`; testing or dropping one from another thread is undefined
/// behavior. There is no worker mutex on this path.
///
/// ## SERIALIZED (`init_thread(SERIALIZED)`, and `init_thread(MULTIPLE)` without a Multi grant)
///
/// The worker is created `ThreadMode::Serialized` and wrapped as
/// [`locked::LockedWorker`]. Any thread may call the library, but not
/// concurrently (`threads_intro.tex`: the program ensures the interfaces
/// are not invoked concurrently; `init` and `finalize` stay on the same
/// thread). Every `with` closure holds the worker mutex for the whole
/// closure, including `quiet`'s flush. That hold is conformant at
/// SERIALIZED and is not dropped here. It is not MULTIPLE: a blocking
/// call holding the mutex would stop other threads, which SERIALIZED
/// allows and MULTIPLE does not (`threads_intro.tex` item 3). If UCX
/// grants only Single, this init provides FUNNELED and publishes
/// `StWorker` instead of claiming a level the grant does not support.
///
/// ## MULTIPLE (`init_thread(MULTIPLE)` on a UCX built with `--enable-mt`)
///
/// The worker is requested `ThreadMode::Multi`. When UCX grants Multi it
/// is published as ucx-rs [`MultiWorker`] ([`WorkerHandle::Multi`]) and
/// MULTIPLE is provided: no crate mutex, UCX takes its own worker lock
/// inside each call, and every wait (blocking RMA/AMO, `quiet`, `fence`,
/// the nbi bound drain, a barrier's signal wait) is a progress + poll
/// loop that holds no lock between rounds, so a thread blocked in one
/// does not stop another thread's call (item 3). `fence` is
/// [`MultiWorker::fence`] (a flush driven the same way), never
/// `ucp_worker_fence`, whose strong mode waits holding UCX's worker lock.
/// The released-nbi count is the [`Shareable`] one
/// (`nbi_released_multi`, an atomic). A UCX built without `--enable-mt`
/// grants Single for a Multi request: that worker is dropped and a
/// Serialized one is requested instead, which provides SERIALIZED. This
/// is a different handle chosen at init, not a branch the FUNNELED path
/// executes: `shmem_init` still publishes `StWorker`.
///
/// The transport stays `!Send + !Sync` on every path. A second thread
/// enters through the C API's snapshot pointer, not by moving this
/// value; at MULTIPLE the state it reaches there is UCX-MULTI-covered
/// handles, atomics, and fields that are immutable after init (module
/// docs of `crate::init`, the `ShmemState` SAFETY note). A Rust
/// `PutmemRequest` is still `!Send`: no level revives cross-thread
/// request testing.
///
/// ## `progress-thread`
///
/// SINGLE/FUNNELED/SERIALIZED: the worker is Serialized internally so the
/// progress thread can share it under the same mutex. MULTIPLE: the
/// worker is the Multi one and the thread calls `MultiWorker::progress`
/// (no crate mutex). The advertised level is not raised: `shmem_init`
/// and `init_thread(SINGLE|FUNNELED)` stay at the level they requested.
/// If UCX does not grant a threaded mode, init fails: the progress
/// thread cannot share a Single worker.
///
/// ## Field drop order is load-bearing
///
/// Fields drop in declaration order: the `worker` drops before the
/// `context`. Teardown therefore runs `ucp_worker_destroy` before
/// `ucp_cleanup` — the order UCX requires — and only after
/// [`crate::init::finalize`] has verified through the
/// `OutstandingRequests` ledger that no request still holds a worker
/// clone. Do not reorder these fields. The last worker clone must be
/// dropped on a thread that may call the library (the init thread at
/// FUNNELED; any thread, not concurrently, at SERIALIZED; finalize's
/// thread at MULTIPLE).
///
/// ```compile_fail
/// use openshmem::transport::ucx::UcxTransport;
/// fn assert_send<T: Send>() {}
/// assert_send::<UcxTransport>();
/// ```
///
/// ```compile_fail
/// use openshmem::transport::ucx::UcxTransport;
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<UcxTransport>();
/// ```
#[derive(Debug)]
pub struct UcxTransport {
    worker: WorkerHandle,
    /// The highest level this worker's grant can honestly support.
    ///
    /// `Funneled` for a Single worker (it also covers SINGLE).
    /// `Serialized` for a Serialized grant, and for a Multi grant
    /// published as `LockedWorker` (a SERIALIZED request). `Multiple`
    /// only for a [`WorkerHandle::Multi`] (a MULTIPLE request UCX granted
    /// `ThreadMode::Multi`). `shmem_init` does not load this;
    /// [`Self::provided_thread_level`] is an init-time query.
    worker_ceiling: crate::thread::ThreadLevel,
    /// The process UCX context. Behind a mutex because ucx-rs's
    /// `Context::worker_create` takes `&mut Context` (the exclusivity
    /// `ucp_worker_create`'s unprotected cache update needs), and a
    /// communication context creates its worker after init, through the
    /// shared `&UcxTransport`. Init-time registration (`register_heap`,
    /// `register_data`) and `ctx_create` lock it; the no-ctx data path
    /// never does (it never touches the context).
    context: std::sync::Mutex<Context>,
    packed_address: Vec<u8>,
    capabilities: TransportCapabilities,
    /// Teardown ledger for the nb requests this transport posts; see
    /// [`OutstandingRequests`] and [`crate::init::finalize`].
    outstanding: Arc<OutstandingRequests>,
    /// Non-blocking-implicit requests released to UCX while still in
    /// flight since the last completion point (see [`Self::post_nbi`]
    /// and [`crate::transport::NBI_OUTSTANDING_BOUND`]). The default
    /// context's count on the Single and Serialized handles, in the
    /// [`OneThread`] state model: a `Cell<u64>`.
    /// The FUNNELED path touches it only on the init thread; at
    /// SERIALIZED the program's non-concurrent calls are the
    /// happens-before; the progress thread never reads it. Not an
    /// atomic: the FUNNELED path must not gain one. The Multi handle
    /// never touches it (it uses [`Self::nbi_released_multi`]), so the
    /// `Cell` is never entered by two threads.
    nbi_released: <OneThread as StateModel>::Count,
    /// The default context's released-nbi count on the
    /// [`WorkerHandle::Multi`] handle (MULTIPLE), in the [`Shareable`]
    /// state model (an `AtomicU64`): several threads post and quiet on
    /// the default context at once. Chosen by the handle's arm, which
    /// init fixed; the Single and Serialized arms never touch it.
    nbi_released_multi: <Shareable as StateModel>::Count,
}

// Deliberately NO `unsafe impl Send`/`Sync` here. This type is PUBLIC with
// a safe constructor and safe `&self` methods. The Single-mode worker is
// master-thread-only. An `unsafe impl Send` would let safe code move a
// transport to another thread and drop it there, and an `unsafe impl Sync`
// would license concurrent `&self` calls. That is the hole the ucx-rs
// #235 review closed on `StWorker`; a public wrapper must not re-open it.
// SERIALIZED and MULTIPLE do not change this: a second thread enters
// through the C API's snapshot pointer (under the program's
// non-concurrency promise at SERIALIZED, concurrently on the Multi handle
// at MULTIPLE), not by moving this value in safe Rust. The transport
// stays `!Send + !Sync`.
//
// Nothing actually needs these impls: `HotContext`'s snapshot and the
// `STATE` static publish through `AtomicPtr`/`OnceLock` whose bounds do
// not consult this type's fields (the `ShmemState: Send` assertion in
// `crate::init` is unconditional). Held nb requests embed the worker
// clone and stay `!Send` on both arms.

// Sealing: the UCX arm of the compile-time transport option. Closing the
// impl set keeps the trait's surface an internal contract (see the
// `transport` module docs).
impl crate::transport::private::Sealed for UcxTransport {}

/// The UCX progress surface: the crate's `WorkerProgress` maps straight
/// onto the worker's own `progress` (one `ucp_worker_progress` round).
impl WorkerProgress for ucx_sys::worker::Worker {
    fn progress(&self) {
        ucx_sys::worker::Worker::progress(self);
    }
}

impl UcxTransport {
    /// Return the capability decision made during construction.
    pub fn capabilities(&self) -> TransportCapabilities {
        self.capabilities
    }

    /// Run `operation` with the UCX context (registration and key
    /// packing: the heap registration path and the UCX-specific tests).
    ///
    /// Takes the context mutex for the closure. Not a data-path call.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] if a panic poisoned the context mutex.
    pub fn with_context<T>(&self, operation: impl FnOnce(&Context) -> T) -> Result<T> {
        self.with_context_mut(|context| operation(context))
    }

    /// [`Self::with_context`] with the `&mut Context` ucx-rs requires for
    /// `worker_create`.
    fn with_context_mut<T>(&self, operation: impl FnOnce(&mut Context) -> T) -> Result<T> {
        let mut context = self
            .context
            .lock()
            .map_err(|_| Error::Internal("UCX context lock poisoned"))?;
        Ok(operation(&mut context))
    }

    /// The `Send` worker clone the dedicated progress thread drives
    /// (`progress-thread` builds only; see [`crate::progress`]).
    #[cfg(feature = "progress-thread")]
    pub(crate) fn progress_handle(&self) -> crate::progress::UcxProgress {
        self.worker.progress_handle()
    }

    /// True when the published handle is the lock-free `StWorker`.
    ///
    /// `shmem_init` and `init_thread(SINGLE|FUNNELED)` must see this when
    /// `progress-thread` is off. A unit test asserts it. Not a hot-path call.
    #[cfg(test)]
    pub(crate) fn uses_st_worker(&self) -> bool {
        self.worker.is_single()
    }

    /// True when the published handle is ucx-rs `MultiWorker`
    /// (`init_thread(MULTIPLE)` on a Multi grant). Not a hot-path call.
    #[cfg(test)]
    pub(crate) fn uses_multi_worker(&self) -> bool {
        self.worker.is_multi()
    }

    /// What `init` hands the progress thread: always the worker clone
    /// (`Some`; UCX has no provider-side progress that would make the
    /// thread redundant). The libfabric backend has the same method.
    #[cfg(feature = "progress-thread")]
    pub(crate) fn progress_source(
        &self,
    ) -> crate::error::Result<Option<crate::progress::UcxProgress>> {
        Ok(Some(self.progress_handle()))
    }

    /// Create an endpoint addressed to this worker, useful for PE-0 loopback.
    pub fn loopback_endpoint(&self) -> std::result::Result<ep::Ep, Error> {
        if !self.capabilities.loopback {
            return Err(Error::Internal("UCX worker has no loopback address"));
        }
        let address = RemoteWorkerAddress::new(self.packed_address.clone());
        self.worker
            .create_ep(ep::ParamsBuilder::new().address(&address).build())
            .map_err(Error::from)
    }

    /// The remote address and rkey UCX addresses `target` with: the
    /// peer's base of the target's region plus the symmetric offset, and
    /// that region's rkey (UCX rkeys refer to the peer's own registration,
    /// which covers the region starting at its base). The heap arm is
    /// first; the data arm needs the peer's data-segment record.
    #[inline]
    fn remote(
        peer: &UcxPeerEndpoint,
        target: SymAddr,
    ) -> Result<(u64, &ucx_sys::rma::RemoteKey<'static>)> {
        let (base, rkey) = match target.segment() {
            Segment::Heap => (peer.heap_base, &peer.rkey),
            Segment::Data => match &peer.data_rkey {
                Some(rkey) => (peer.data_base, rkey),
                None => {
                    return Err(Error::Usage(
                        "peer PE has no registered symmetric data segment",
                    ));
                }
            },
        };
        base.checked_add(target.offset())
            .map(|address| (address, rkey))
            .ok_or(Error::Usage("RMA address overflow"))
    }

    /// Post an ownership-transferring UCX operation and drive it to
    /// completion inside one `with` closure.
    ///
    /// Current ucx-rs has no single-request wait: an operation hands back a
    /// [`Completion`] whose pending arm owns the data, and the caller
    /// progresses the worker and polls `try_complete`. The closure receives
    /// the [`ucx_sys::worker::Worker`] directly: on the Single arm no lock
    /// is taken (FUNNELED: only the init thread calls), on the Serialized
    /// arm the `LockedWorker` mutex is held for the whole drive loop. So
    /// posting and completion happen inside one `with_worker` closure. The
    /// loop is unbounded, like the previous
    /// `wait_request` retry wrapper: RMA completion is guaranteed once the
    /// peer endpoint is healthy.
    ///
    /// Every call drives at least one `ucp_worker_progress` round (#102):
    /// the pending arm's loop progresses before each poll, and an inline
    /// (`Completion::Immediate`) completion runs one round before
    /// returning — see [`progress_after_immediate`].
    fn drive_owned<D>(
        &self,
        post: impl for<'w> FnOnce(
            &'w ucx_sys::worker::Worker,
        ) -> std::result::Result<
            Completion<D, ucx_sys::OwningRequest<'w, D>>,
            ucx_sys::Status,
        >,
    ) -> Result<D> {
        drive_owned_on(&self.worker, &OwnRounds, post)
    }

    /// The `put_nbi` post with explicit request parameters (the trait
    /// method passes the defaults; the unit tests pass `NO_IMM_CMPL` to
    /// force the in-flight path).
    ///
    /// # Safety
    ///
    /// As [`Transport::put_nbi`]; `len > 0`.
    unsafe fn post_put_nbi(
        &self,
        peer: &UcxPeerEndpoint,
        source: *const u8,
        len: usize,
        target: SymAddr,
        params: &ucx_sys::RequestParam,
    ) -> Result<()> {
        let (address, rkey) = Self::remote(peer, target)?;
        // SAFETY: caller contract — `source` is valid for `len` reads
        // and stays valid and unmodified until the next completion
        // point, which is as long as UCX may read it (the put is
        // complete at the flush that point runs). The slice is only
        // the post's view; UCX keeps the raw pointer.
        let bytes = unsafe { std::slice::from_raw_parts(source, len) };
        self.post_nbi_default(
            // SAFETY: `post_nbi_default` runs this inside the handle's
            // `with` on the Single arm (only the init thread enters,
            // FUNNELED, no lock) and the Serialized arm (the
            // `LockedWorker` mutex is held for the closure), so no other
            // thread drives this worker meanwhile; on the Multi arm UCX
            // granted `ThreadMode::Multi`, so a concurrent post from
            // another thread is UCX's documented use. The buffer outlives
            // the operation (above); the endpoint and rkey belong to
            // this worker.
            || unsafe { post_raw_put(&peer.endpoint, bytes, address, rkey, params) },
        )
    }

    /// The `get_nbi` post with explicit request parameters (as
    /// [`Self::post_put_nbi`]).
    ///
    /// # Safety
    ///
    /// As [`Transport::get_nbi`]; `len > 0`.
    unsafe fn post_get_nbi(
        &self,
        peer: &UcxPeerEndpoint,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
        params: &ucx_sys::RequestParam,
    ) -> Result<()> {
        let (address, rkey) = Self::remote(peer, target)?;
        // SAFETY: caller contract — `dest` is valid for `len` writes
        // and untouched by anything else until the next completion
        // point, the latest moment UCX writes it.
        let bytes = unsafe { std::slice::from_raw_parts_mut(dest, len) };
        self.post_nbi_default(
            // SAFETY: as `post_put_nbi`.
            || unsafe { post_raw_get(&peer.endpoint, bytes, address, rkey, params) },
        )
    }

    /// One default-context nbi post on the published handle, against the
    /// count that handle's state model owns: [`Self::post_nbi`] (the
    /// [`OneThread`] `nbi_released`, drained by [`flush_worker`]) inside
    /// `with` on the Single and Serialized arms, exactly the code those
    /// arms ran before the Multi arm existed; on the Multi arm the
    /// [`Shareable`] `nbi_released_multi`, drained by
    /// [`MultiWorker::flush`] (post + progress loop, no lock held).
    #[inline]
    fn post_nbi_default(
        &self,
        post: impl FnOnce() -> Result<Option<ucx_sys::Request>>,
    ) -> Result<()> {
        match &self.worker {
            WorkerHandle::Single(handle) => {
                handle.with(|worker| self.post_nbi(|| flush_worker(worker), post))
            }
            WorkerHandle::Serialized(handle) => {
                handle.with(|worker| self.post_nbi(|| flush_worker(worker), post))
            }
            WorkerHandle::Multi(handle) => post_nbi_counted(
                &self.nbi_released_multi,
                || handle.flush().map_err(Error::from),
                post,
            ),
        }
    }

    /// One nbi post under the released-request bound (see
    /// [`crate::transport::NBI_OUTSTANDING_BOUND`]): drain first if this
    /// post could reach the bound, then post, then release the request.
    ///
    /// The drain (`drain`: in production [`flush_worker`],
    /// `ucp_worker_flush_nbx` — "All the AMO and RMA operations issued on
    /// the worker prior to this call are completed both at the origin and
    /// at the target", `ucp.h`, UCX 1.20) runs BEFORE `post`, like
    /// libfabric's `drain_nbi_at_bound`, so an `Err` from this call always
    /// means the new operation was NOT handed to UCX: a drain failure
    /// returns before `post` runs, with the caller's buffer unused and the
    /// count unchanged (the next post retries the drain); a `post` failure
    /// is UCX refusing the operation. Draining after the post instead
    /// would report an operation already released to UCX (and still
    /// reading or writing the caller's buffer) as a failed post.
    ///
    /// `None` from `post` (UCX completed the operation inline) costs
    /// nothing. A live request is released at once with
    /// `ucp_request_free`, which UCX defines for an incomplete request:
    /// "releases the non-blocking request back to the library, regardless
    /// of its current state. Communications operations associated with
    /// this request will make progress internally" (`ucp.h`, UCX 1.20).
    /// The operation then completes at the next flush — `quiet`'s
    /// `ucp_ep_flush_nbx` per endpoint, or the next bound drain — so
    /// nothing is kept per operation, only this count, which never
    /// exceeds `NBI_OUTSTANDING_BOUND - 1` when a post returns.
    ///
    /// Runs inside the post's `with` closure (one worker touch per post),
    /// on the Single and Serialized handles ([`Self::post_nbi_default`]).
    /// Under `progress-thread` that means the bound drain holds the
    /// `LockedWorker` mutex across its flush wait, exactly as `quiet` does:
    /// ucx-rs's flush request borrows the worker for the closure, so the
    /// wait cannot release the lock between rounds. The Multi handle's
    /// drain is [`MultiWorker::flush`], which holds no lock.
    fn post_nbi(
        &self,
        drain: impl FnOnce() -> Result<()>,
        post: impl FnOnce() -> Result<Option<ucx_sys::Request>>,
    ) -> Result<()> {
        post_nbi_counted(&self.nbi_released, drain, post)
    }
}

/// [`Transport::quiet`]'s body on `worker`, against the default
/// context's released-nbi count for the published handle.
///
/// Every endpoint in `eps` is flushed to remote completion; at least one
/// progress round runs per call (when every flush completed inline, one
/// [`progress_after_immediate`] round, #102). `released` is observed
/// before the flushes, which complete every request released before
/// them, and only that observation is retired. On a [`OneThread`] count
/// the load is dead in a release build (`retire` stores zero): the code
/// the Single and Serialized arms always ran.
#[inline]
fn quiet_on<C: Counter>(
    worker: &ucx_sys::worker::Worker,
    eps: &[&UcxPeerEndpoint],
    released: &C,
) -> Result<()> {
    let seen = released.get();
    let mut progressed = false;
    for peer in eps {
        progressed |= flush_endpoint(&peer.endpoint, worker)?;
    }
    if !progressed {
        progress_after_immediate(worker);
    }
    released.retire(seen);
    Ok(())
}

/// [`UcxTransport::post_nbi`] against a caller-owned released-request
/// count: the default context's `nbi_released`, or a non-default
/// context's own (so one context's posts never drain another's).
///
/// Generic over the state model's [`Counter`]: a [`OneThread`] count
/// compiles to the `Cell` load and stores the default context always ran
/// (the drain resets it to zero); a
/// [`crate::transport::state::Shareable`] count retires only the
/// requests it observed before the drain, so a request another thread
/// released after the observation stays counted. Under concurrent posting
/// on one shareable context the bound can be passed by the number of
/// threads posting at once (each may pass the check before any counts):
/// it bounds UCX's request pool, it is not a completion mechanism.
#[inline]
fn post_nbi_counted<C: Counter>(
    released: &C,
    drain: impl FnOnce() -> Result<()>,
    post: impl FnOnce() -> Result<Option<ucx_sys::Request>>,
) -> Result<()> {
    let seen = released.get();
    if seen + 1 >= crate::transport::NBI_OUTSTANDING_BOUND as u64 {
        drain()?;
        released.retire(seen);
    }
    if let Some(request) = post()? {
        request.free();
        released.bump();
    }
    Ok(())
}

/// Post an ownership-transferring UCX operation on `handle` and drive it
/// to completion with `rounds` (the body of
/// [`UcxTransport::drive_owned`], shared with the context path).
#[inline]
fn drive_owned_on<D, R: Rounds>(
    handle: &WorkerHandle,
    rounds: &R,
    post: impl for<'w> FnOnce(
        &'w ucx_sys::worker::Worker,
    ) -> std::result::Result<
        Completion<D, ucx_sys::OwningRequest<'w, D>>,
        ucx_sys::Status,
    >,
) -> Result<D> {
    crate::transport::state::assert_no_book_held("ucx drive_owned_on");
    handle.with(|worker| {
        let mut request = match post(worker).map_err(Error::from)? {
            Completion::Immediate(data) => {
                rounds.round(worker);
                return Ok(data);
            }
            Completion::Pending(request) => request,
        };
        loop {
            rounds.round(worker);
            match request.try_complete() {
                Ok(Ok(data)) => return Ok(data),
                Ok(Err(failed)) => return Err(Error::from(failed.status)),
                Err(still) => request = still,
            }
        }
    })
}

/// The progress round a blocking operation runs when UCX completed it
/// inline (#102).
///
/// A `Completion::Immediate` (or a flush with nothing outstanding) never
/// enters a completion loop, so without this round a PE looping on such
/// calls — a self-targeted AMO on the loopback endpoint (#72), a
/// self-targeted put/get — never progresses its worker, and a peer's
/// operation that needs this PE's progress (UCX software-emulated AMOs,
/// AM-based RMA on `tcp`) starves (§Execution Model, progress of
/// OpenSHMEM operations). One non-blocking `ucp_worker_progress` round:
/// it returns when there is nothing to do and never spins. It runs on
/// the `Worker` the caller's `with` closure already holds, so under the
/// `progress-thread` feature it takes no extra lock: the operation's own
/// per-call lock acquisition covers it.
#[inline]
fn progress_after_immediate(worker: &ucx_sys::worker::Worker) {
    progress_round(worker);
}

/// What one progress round of a blocking wait drives.
///
/// The default context's waits drive its own worker ([`OwnRounds`], a
/// zero-sized type: the no-ctx path compiles to the bare
/// [`progress_round`] it always called). A non-default context's waits
/// drive the context's worker AND one round of the default worker
/// ([`CtxRounds`]): incoming RMA and AMOs from peers land on this PE's
/// default worker, and a context endpoint to this PE itself is an
/// endpoint to that default worker, so a PE blocked in a context call
/// must keep serving it (§Execution Model, progress; the #102 rule).
trait Rounds {
    /// One round, after a post that completed inline or before each poll.
    fn round(&self, worker: &ucx_sys::worker::Worker);
}

/// The default context's rounds: [`progress_round`] on its own worker.
struct OwnRounds;

impl Rounds for OwnRounds {
    #[inline(always)]
    fn round(&self, worker: &ucx_sys::worker::Worker) {
        progress_round(worker);
    }
}

/// A non-default context's rounds: its own worker, then the default
/// worker.
///
/// `default` is never the context's own worker (a context always owns
/// a worker of its own), so the nested `with` below cannot re-enter a
/// held [`locked::LockedWorker`] mutex: a Serialized context's closure
/// holds the context's mutex and this takes the default's, in that
/// order only (nothing takes the default's and then a context's). The
/// `progress-thread` thread takes the default's mutex alone. At
/// MULTIPLE the default is a [`WorkerHandle::Multi`]: this round takes
/// no crate lock, so a PRIVATE context's waiter on one thread and other
/// threads' calls progress the default worker side by side (design §3,
/// "Progress, including `SHMEM_CTX_PRIVATE`").
struct CtxRounds<'a> {
    default: &'a WorkerHandle,
}

impl Rounds for CtxRounds<'_> {
    #[inline]
    fn round(&self, worker: &ucx_sys::worker::Worker) {
        progress_round(worker);
        self.default.with(|default| {
            default.progress();
        });
    }
}

/// One `ucp_worker_progress` round on a blocking operation's completion
/// path: the round [`progress_after_immediate`] adds and every round of
/// the completion loops ([`UcxTransport::drive_owned`],
/// [`complete_amo_with`], [`complete_fetch_with`], [`flush_endpoint`]).
///
/// Test builds count the rounds per thread ([`progress_rounds`]), so a
/// unit test can assert that each blocking call made at least one round
/// (#102) on any transport — whether or not the call completed inline
/// there (`tests::every_blocking_call_counts_a_progress_round`, #94).
/// Release builds compile to the bare call.
#[inline(always)]
fn progress_round(worker: &ucx_sys::worker::Worker) {
    #[cfg(test)]
    PROGRESS_ROUNDS.with(|rounds| rounds.set(rounds.get() + 1));
    worker.progress();
}

#[cfg(test)]
thread_local! {
    /// [`progress_round`] calls made on this thread (test builds only).
    static PROGRESS_ROUNDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The number of [`progress_round`] calls this thread has made so far.
#[cfg(test)]
fn progress_rounds() -> u64 {
    PROGRESS_ROUNDS.with(std::cell::Cell::get)
}

/// [`complete_amo_with`] on the default context's rounds (the unit
/// tests' driver).
#[cfg(test)]
fn complete_amo(
    worker: &ucx_sys::worker::Worker,
    completion: ucx_sys::rma::AmoCompletion<'_>,
) -> Result<()> {
    complete_amo_with(worker, completion, &OwnRounds)
}

/// Drive a UCX AMO completion to completion: the pending arm's loop
/// runs a [`Rounds`] round before each poll; an inline completion runs
/// one round ([`progress_after_immediate`]'s rule, #102).
#[inline]
fn complete_amo_with<R: Rounds>(
    worker: &ucx_sys::worker::Worker,
    completion: ucx_sys::rma::AmoCompletion<'_>,
    rounds: &R,
) -> Result<()> {
    crate::transport::state::assert_no_book_held("ucx complete_amo_with");
    let Completion::Pending(mut request) = completion else {
        rounds.round(worker);
        return Ok(());
    };
    loop {
        rounds.round(worker);
        match request.try_complete() {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(status)) => return Err(Error::from(status)),
            Err(still) => request = still,
        }
    }
}

/// [`complete_fetch_with`] on the default context's rounds (the unit
/// tests' driver).
#[cfg(test)]
fn complete_fetch<T: ucx_sys::rma::AmoWord>(
    worker: &ucx_sys::worker::Worker,
    completion: ucx_sys::rma::FetchAmoCompletion<'_, T>,
) -> Result<T> {
    complete_fetch_with(worker, completion, &OwnRounds)
}

/// Drive a UCX fetch-AMO completion, returning the pre-operation value;
/// an inline completion runs one [`Rounds`] round first (#102).
#[inline]
fn complete_fetch_with<T: ucx_sys::rma::AmoWord, R: Rounds>(
    worker: &ucx_sys::worker::Worker,
    completion: ucx_sys::rma::FetchAmoCompletion<'_, T>,
    rounds: &R,
) -> Result<T> {
    crate::transport::state::assert_no_book_held("ucx complete_fetch_with");
    let mut request = match completion {
        Completion::Immediate(old) => {
            rounds.round(worker);
            return Ok(old);
        }
        Completion::Pending(request) => request,
    };
    loop {
        rounds.round(worker);
        match request.try_complete() {
            Ok(Ok(old)) => return Ok(old),
            Ok(Err(status)) => return Err(Error::from(status)),
            Err(still) => request = still,
        }
    }
}

/// Create the context and the worker for `requested`.
///
/// The granted mode is queried, not trusted. A FUNNELED/SINGLE request
/// that is granted anything but Single fails: that would put a lock on
/// the path that must stay lock-free. A SERIALIZED request that is
/// granted only Single publishes `StWorker` and a FUNNELED ceiling, so
/// init can report the honest lower level instead of failing. A
/// MULTIPLE request asks for `Multi` first; a UCX built without
/// `--enable-mt` grants Single for it (UCX 1.20 `ucp_worker_create` sets
/// the MULTI flag only `#if ENABLE_MT`), so that worker is destroyed and
/// a `Serialized` one is created instead, and the request is answered as
/// a SERIALIZED one would be. The `progress-thread` feature still fails
/// when no threaded mode is granted: its thread cannot share a Single
/// worker.
fn open_transport(
    estimated_num_eps: usize,
    requested: crate::thread::ThreadLevel,
) -> Result<UcxTransport> {
    let features =
        context::Flags::Tag | context::Flags::Rma | context::Flags::Amo32 | context::Flags::Amo64;
    let mut params_builder = context::ParamsBuilder::new();
    params_builder
        .features(features)
        .mt_workers_shared(1)
        .estimated_num_eps(estimated_num_eps);
    let params = params_builder.build();
    let config = context::Config::read("", "").map_err(|error| match error {
        context::ConfigError::Ucs(status) => Error::from(status),
        context::ConfigError::Nul(_) => Error::Internal("invalid UCX configuration string"),
    })?;
    let mut context = Context::new(&config, &params).map_err(Error::from)?;
    drop(config);

    let mode = ucx_mode_for(requested);
    let (mut worker, mut granted) = create_worker(&mut context, mode)?;
    if matches!(mode, ucx_sys::ThreadMode::Multi) && !matches!(granted, ucx_sys::ThreadMode::Multi)
    {
        // No Multi grant (a non-MT UCX): fall back to what a SERIALIZED
        // request gets. The refused worker drops (destroyed) first.
        drop(worker);
        (worker, granted) = create_worker(&mut context, ucx_sys::ThreadMode::Serialized)?;
    }
    let packed_address = worker.pack_address().map_err(Error::from)?.to_vec();
    let (handle, ceiling) = wrap_granted_worker(worker, requested, granted)?;
    Ok(UcxTransport {
        context: std::sync::Mutex::new(context),
        worker: handle,
        worker_ceiling: ceiling,
        capabilities: TransportCapabilities {
            rma: true,
            loopback: !packed_address.is_empty(),
        },
        packed_address,
        outstanding: Arc::new(OutstandingRequests::default()),
        nbi_released: Counter::zero(),
        nbi_released_multi: Counter::zero(),
    })
}

/// A worker on `context` requested in `mode`, and the mode UCX granted.
fn create_worker(
    context: &mut Context,
    mode: ucx_sys::ThreadMode,
) -> Result<(ucx_sys::worker::Worker, ucx_sys::ThreadMode)> {
    let worker_params = ucx_sys::worker::ParamsBuilder::new()
        .thread_mode(mode)
        .build();
    let worker = context.worker_create(&worker_params).map_err(Error::from)?;
    let granted = worker
        .query(ucx_sys::worker::WorkerAttrFields::THREAD_MODE)
        .map_err(Error::from)?
        .thread_mode
        .ok_or(Error::Internal(
            "UCX worker query omitted the granted thread mode",
        ))?;
    Ok((worker, granted))
}

/// Wrap `worker` in the handle the grant actually supports.
///
/// A Multi grant for a MULTIPLE request is the only path to
/// [`WorkerHandle::Multi`] and the MULTIPLE ceiling; ucx-rs's
/// `MultiWorker::new` re-checks the grant. A Multi grant for any other
/// request (SERIALIZED, or a progress-thread SINGLE/FUNNELED request) is
/// wrapped in the mutex as before, with a SERIALIZED ceiling.
fn wrap_granted_worker(
    worker: ucx_sys::worker::Worker,
    requested: crate::thread::ThreadLevel,
    granted: ucx_sys::ThreadMode,
) -> Result<(WorkerHandle, crate::thread::ThreadLevel)> {
    let want_threaded = wants_threaded_worker(requested);
    match granted {
        ucx_sys::ThreadMode::Single => {
            if cfg!(feature = "progress-thread") {
                return Err(Error::Internal(
                    "progress-thread requires a UCX worker granted ThreadMode::Serialized; this build granted Single",
                ));
            }
            // A SERIALIZED request granted only Single is not a failure.
            // The ceiling stays FUNNELED and the handle stays lock-free.
            let handle = WorkerHandle::Single(StWorker::new(worker).map_err(Error::from)?);
            Ok((handle, crate::thread::ThreadLevel::Funneled))
        }
        ucx_sys::ThreadMode::Multi if requested == crate::thread::ThreadLevel::Multiple => {
            let handle = WorkerHandle::Multi(MultiWorker::new(worker).map_err(Error::from)?);
            Ok((handle, crate::thread::ThreadLevel::Multiple))
        }
        ucx_sys::ThreadMode::Serialized | ucx_sys::ThreadMode::Multi => {
            if !want_threaded {
                return Err(Error::Internal(
                    "UCX granted a threaded worker for a SINGLE or FUNNELED request; refusing to put a lock on that path",
                ));
            }
            let handle =
                WorkerHandle::Serialized(locked::LockedWorker::new(worker).map_err(Error::from)?);
            // Behind the mutex: SERIALIZED, whatever UCX granted.
            Ok((handle, crate::thread::ThreadLevel::Serialized))
        }
        ucx_sys::ThreadMode::Unknown | _ => Err(Error::Internal(
            "UCX worker query returned an unknown thread mode",
        )),
    }
}

/// Run `$body` with `$c` bound to the [`UcxCtx`] inside a [`UcxContext`],
/// whichever state model it has (the two arms are the same generic code).
macro_rules! on_ctx {
    ($ctx:expr, $c:ident => $body:expr) => {
        match $ctx {
            UcxContext::OneThread($c) => $body,
            UcxContext::Shareable($c) => $body,
        }
    };
}

impl Transport for UcxTransport {
    type Heap = UcxHeap;
    type Data = UcxData;
    type Ep = UcxPeerEndpoint;
    type PutOp = UcxPutOp;
    type GetOp = UcxGetOp;
    type Worker = ucx_sys::worker::Worker;

    /// Create a context requesting tag matching, RMA, and 32- and 64-bit
    /// AMO support (`Tag | Rma | Amo32 | Amo64`).
    ///
    /// The worker mode follows `requested` (and the `progress-thread`
    /// feature). See [`UcxTransport`].
    ///
    /// `Amo64` and `Amo32` are required for the `atomic_*`/`atomic_fetch`
    /// surface at its two widths: UCX 1.20 rejects a `ucp_atomic_*` call
    /// whose operand width the context was not created with
    /// (`UCS_ERR_INVALID_PARAM` — every 32-bit AMO failed that way while
    /// only `Amo64` was requested, #72), so omitting either bit makes that
    /// width's typed AMOs fail at runtime even on AMO-capable transports
    /// (`ib`/`rc`, `rc_verbs`).
    fn new(estimated_num_eps: usize) -> Result<Self> {
        open_transport(estimated_num_eps, crate::thread::ThreadLevel::Funneled)
    }

    fn new_with_thread_level(
        estimated_num_eps: usize,
        requested: crate::thread::ThreadLevel,
    ) -> Result<Self> {
        open_transport(estimated_num_eps, requested)
    }

    fn provided_thread_level(
        &self,
        requested: crate::thread::ThreadLevel,
    ) -> crate::thread::ThreadLevel {
        // The shared decision: never raise SINGLE or FUNNELED, never
        // return MULTIPLE. The ceiling is this worker's grant.
        requested.granted(self.worker_ceiling)
    }

    /// The packed worker address for the bootstrap exchange; the blob
    /// format is UCX's own (see the [`crate::transport`] module docs).
    /// UCX's heap record travels through the exchange's separate heap
    /// descriptor, so the heap need not be registered first.
    fn packed_address(&self) -> Result<&[u8]> {
        Ok(&self.packed_address)
    }

    /// Connect a peer: create the endpoint from its packed worker address
    /// and unpack the heap rkey (and the data-segment rkey, when the job
    /// has a data segment) on it.
    fn create_endpoint(
        &self,
        address: &[u8],
        heap_descriptor: &[u8],
        heap_base: u64,
        data: Option<PeerSegment<'_>>,
    ) -> Result<Self::Ep> {
        let address = RemoteWorkerAddress::new(address.to_vec());
        let endpoint = self
            .worker
            .create_ep(ep::ParamsBuilder::new().address(&address).build())
            .map_err(Error::from)?;
        UcxPeerEndpoint::new(endpoint, heap_descriptor, heap_base, data)
    }

    /// Register the symmetric heap on the UCX context — the former
    /// `SymHeap::with_mode` body, now the backend's heap segment.
    fn register_heap(
        &self,
        size: usize,
        mode: AllocMode,
        base_alignment: usize,
    ) -> Result<Self::Heap> {
        self.with_context(|context| UcxHeap::with_mode(context, size, mode, base_alignment))?
    }

    /// Register the executable's data segment in place: `ucp_mem_map`
    /// of existing memory (address + length, no `UCP_MEM_MAP_ALLOCATE`)
    /// and its packed rkey. The segment cannot be UCX-allocated — the
    /// variables already live there — so under
    /// `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx` it is still reachable only
    /// where a private registration is (RDMA, or cma on one host).
    unsafe fn register_data(&self, base: *mut u8, len: usize) -> Result<Self::Data> {
        let mut params = ucx_sys::memh::MemMapParamsBuilder::new();
        params.address(base.cast()).length(len);
        let (memh, packed_rkey) = self.with_context(|context| -> Result<_> {
            let memh = ucx_sys::memh::MemHandle::map(context, &mut params).map_err(Error::from)?;
            let packed_rkey = ucx_sys::memh::pack_rkey(context, &memh)
                .map_err(Error::from)?
                .as_bytes()
                .to_vec();
            Ok((memh, packed_rkey))
        })??;
        Ok(UcxData {
            memh,
            local_base: base as u64,
            packed_rkey,
        })
    }

    /// The transport's outstanding-nb-request ledger.
    ///
    /// [`crate::init::finalize`] waits for this count to reach zero before
    /// dropping the transport (worker, then context), guaranteeing no
    /// request's `StWorker` clone outlives the UCX context.
    fn outstanding_requests(&self) -> Arc<OutstandingRequests> {
        Arc::clone(&self.outstanding)
    }

    /// Run `operation` against the underlying worker.
    ///
    /// On [`WorkerHandle::Single`] this is a plain reference handout: the
    /// FUNNELED hot path takes zero locks. On [`WorkerHandle::Serialized`]
    /// the closure, including `quiet`'s flush, holds the worker mutex for
    /// the whole call. The no-ctx path does not load the thread level;
    /// the variant was chosen at init. Calling the Single handle from a
    /// thread other than the init thread is undefined behavior.
    fn with_worker<F, T>(&self, operation: F) -> T
    where
        F: FnOnce(&ucx_sys::worker::Worker) -> T,
    {
        self.worker.with(operation)
    }

    /// Blocking put: the owned-RMA API takes the source by value, so the
    /// borrowed slice is copied for the duration of the drive loop and the
    /// borrow ends when the operation completes.
    fn put_blocking(&self, peer: &Self::Ep, data: &[u8], target: SymAddr) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let params = RequestParamBuilder::new().build();
        let (address, rkey) = Self::remote(peer, target)?;
        self.drive_owned(|worker| {
            peer.endpoint
                .rma_put(worker, data.to_vec(), address, rkey, &params)
        })?;
        Ok(())
    }

    /// Blocking get: decode only after request completion.
    fn get_blocking(&self, peer: &Self::Ep, buf: &mut [u8], target: SymAddr) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let params = RequestParamBuilder::new().build();
        let (address, rkey) = Self::remote(peer, target)?;
        let observed = self.drive_owned(|worker| {
            peer.endpoint
                .rma_get(worker, vec![0_u8; buf.len()], address, rkey, &params)
        })?;
        buf.copy_from_slice(&observed);
        Ok(())
    }

    /// Post an ownership-transferring non-blocking put on `peer`.
    ///
    /// An empty `data` is never posted (the caller short-circuits,
    /// mirroring `putmem`'s empty no-op). The returned request owns the
    /// source buffer until completion; an inline (immediate) UCX
    /// completion is reported as an already-complete request.
    fn put_nb(&self, peer: &Self::Ep, data: Vec<u8>, target: SymAddr) -> Result<Self::PutOp> {
        if data.is_empty() {
            return Ok(UcxPutOp {
                request: None,
                buffer: data,
                worker: self.worker.clone(),
            });
        }
        let params = RequestParamBuilder::new().build();
        let (address, rkey) = Self::remote(peer, target)?;
        // Post inside `with` and keep only the RAW request handle.
        // ucx-rs's `OwningRequest` stores the `&Worker` reborrow of the
        // `with_worker` closure, so it cannot leave this closure soundly
        // (its own compile_fail doctest pins exactly that escape); a
        // request that must survive between polls holds the plain handle
        // instead, and every later touch (poll, progress, cancel, free)
        // runs inside `with` again on the thread that holds the `!Send`
        // `UcxPutOp` — see `UcxPutOp`. The closure's `_worker` binding is
        // the proof that the worker is held, not something to use.
        let request = self.worker.with(|_worker| {
            // SAFETY: this closure runs inside `worker.with`: the Single
            // arm is entered only by the init thread (FUNNELED, no lock),
            // the Serialized arm holds the `LockedWorker` mutex for the
            // closure, so no other thread drives this worker meanwhile.
            // `data` is owned below at a stable heap address for as long
            // as the request may be in flight, and the endpoint/rkey
            // belong to this worker.
            unsafe { post_raw_put(&peer.endpoint, &data, address, rkey, &params) }
        })?;
        Ok(UcxPutOp {
            request,
            buffer: data,
            worker: self.worker.clone(),
        })
    }

    /// Post an ownership-transferring non-blocking get on `peer`.
    ///
    /// A zero `len` is never posted (the caller short-circuits,
    /// mirroring `getmem`). An inline (immediate) UCX completion hands
    /// the filled buffer back on the first poll.
    fn get_nb(&self, peer: &Self::Ep, len: usize, target: SymAddr) -> Result<Self::GetOp> {
        if len == 0 {
            return Ok(UcxGetOp {
                request: None,
                buffer: Some(Vec::new()),
                worker: self.worker.clone(),
            });
        }
        let params = RequestParamBuilder::new().build();
        let (address, rkey) = Self::remote(peer, target)?;
        let mut bytes = vec![0_u8; len];
        // As `put_nb`: post inside `with`, keep only the raw handle.
        let request = self.worker.with(|_worker| {
            // SAFETY: as the put path — the worker is held for this
            // closure (Single arm: init thread only; Serialized arm: the
            // `LockedWorker` mutex), `bytes` is owned below at a stable
            // heap address for the life of the request, and the
            // endpoint/rkey belong to this worker.
            unsafe { post_raw_get(&peer.endpoint, &mut bytes, address, rkey, &params) }
        })?;
        Ok(UcxGetOp {
            request,
            buffer: Some(bytes),
            worker: self.worker.clone(),
        })
    }

    /// Handle-less put: `ucp_put_nbx` straight from the caller's buffer
    /// (no copy — §shmem_put_nbi lets the source stay in use until
    /// `shmem_quiet`), the request released at once (see
    /// [`UcxTransport::post_nbi`]).
    unsafe fn put_nbi(
        &self,
        peer: &Self::Ep,
        source: *const u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        let params = RequestParamBuilder::new().build();
        // SAFETY: forwarded caller contract.
        unsafe { self.post_put_nbi(peer, source, len, target, &params) }
    }

    /// Handle-less get: `ucp_get_nbx` straight into the caller's buffer,
    /// the request released at once. UCX: completion of a get "signals
    /// the local buffer holds the expected data" (`ucp.h`,
    /// `ucp_get_nbx`), and the next flush completes it.
    unsafe fn get_nbi(
        &self,
        peer: &Self::Ep,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        let params = RequestParamBuilder::new().build();
        // SAFETY: forwarded caller contract.
        unsafe { self.post_get_nbi(peer, dest, len, target, &params) }
    }

    /// Complete all outstanding RMA operations on every connected PE:
    /// each endpoint flush waits until prior RMA has completed remotely
    /// (origin AND target — the documented UCX flush contract, which is
    /// also the completion point for posted AMOs and for the released
    /// nbi requests, whose count restarts here). At least one progress
    /// round runs per call: when every flush completed inline, one
    /// [`progress_after_immediate`] round (#102).
    fn quiet(&self, eps: &[&Self::Ep]) -> Result<()> {
        match &self.worker {
            WorkerHandle::Single(handle) => {
                handle.with(|worker| quiet_on(worker, eps, &self.nbi_released))
            }
            WorkerHandle::Serialized(handle) => {
                handle.with(|worker| quiet_on(worker, eps, &self.nbi_released))
            }
            // No lock: each endpoint flush is a post + progress loop on
            // this thread; other threads keep posting meanwhile (their
            // later posts are not waited on). The Shareable count retires
            // only what was observed before the flushes.
            WorkerHandle::Multi(handle) => quiet_on(handle.worker(), eps, &self.nbi_released_multi),
        }
    }

    /// Complete outstanding RMA operations for one PE: the per-endpoint
    /// flush waits only on that endpoint's outstanding set, so it
    /// cannot block on work destined for another PE. As [`Self::quiet`],
    /// an inline flush runs one progress round (#102).
    fn quiet_ep(&self, peer: &Self::Ep) -> Result<()> {
        self.worker.with(|worker| {
            if !flush_endpoint(&peer.endpoint, worker)? {
                progress_after_immediate(worker);
            }
            // `nbi_released` is deliberately not reset: requests released
            // toward OTHER endpoints may still be in flight, so the count
            // stays an upper bound (the next bound drain only runs early).
            Ok(())
        })
    }

    /// Order UCX operations issued before this call before operations
    /// issued afterward (worker-scoped `ucp_worker_fence`), then run one
    /// [`progress_after_immediate`] round (#102). `ucp_worker_fence` is
    /// an ordering call, not a completion wait (`ucp.h`: it "does not
    /// guarantee completion of the operations on the call return"), and
    /// is not documented to progress the worker, so without the round a
    /// PE looping on fence could starve peers that need its progress.
    /// Fence and round run in one `with` closure: one lock acquisition
    /// under `progress-thread`, as before.
    fn fence(&self) -> Result<()> {
        match &self.worker {
            // A Multi worker's `ucp_worker_fence` would wait holding UCX's
            // worker lock (strong mode, UCX 1.20's `auto` default), which
            // stops every other thread on the default context: the
            // flush-driven `MultiWorker::fence` holds no lock while it
            // waits (§shmem_fence permits completion as the ordering).
            WorkerHandle::Multi(handle) => {
                handle.fence().map_err(Error::from)?;
                progress_after_immediate(handle.worker());
                Ok(())
            }
            _ => self.worker.with(|worker| {
                worker.fence().map_err(Error::from)?;
                progress_after_immediate(worker);
                Ok(())
            }),
        }
    }

    /// Strict AMO: post the request and drive it to completion inside
    /// the call.
    fn amo(
        &self,
        peer: &Self::Ep,
        op: AmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        amo_on(&self.worker, &OwnRounds, peer, op, width, operand, target)
    }

    /// Post AMO with SHMEM semantics through `ucp_atomic_post`
    /// (ucx-rs's `amo_*_post`): operand by value, local completion inside
    /// libucp, no request handle; remote completion is `quiet`/`quiet_ep`'s
    /// endpoint flush.
    ///
    /// One progress round follows every successful post (#102). On
    /// libucp's default protocol path `ucp_atomic_post` never progresses
    /// the worker: `ucp_atomic_op_nbx` (`src/ucp/rma/amo_send.c`) frees a
    /// request whose operand it packed and returns `UCS_OK`, so
    /// `ucp_rma_wait` (`src/ucp/rma/rma.inl`) has nothing to wait on even
    /// while the operation is in flight; an inline completion returns
    /// `UCS_OK` too. Only a pending request whose operand was not packed
    /// (the `goto out` path) is progressed to completion inside libucp.
    /// The wrapper cannot tell these cases apart, so the round runs
    /// unconditionally, after such a post's own rounds too.
    fn amo_post(
        &self,
        peer: &Self::Ep,
        op: AmoPostOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        let (addr, rkey) = Self::remote(peer, target)?;
        self.worker.with(|worker| {
            match (op, width) {
                (AmoPostOp::Add, AmoWidth::W32) => {
                    peer.endpoint
                        .amo_add32_post(worker, operand as u32, addr, rkey)
                }
                (AmoPostOp::Add, AmoWidth::W64) => {
                    peer.endpoint.amo_add64_post(worker, operand, addr, rkey)
                }
                (AmoPostOp::Xor, AmoWidth::W32) => {
                    peer.endpoint
                        .amo_xor32_post(worker, operand as u32, addr, rkey)
                }
                (AmoPostOp::Xor, AmoWidth::W64) => {
                    peer.endpoint.amo_xor64_post(worker, operand, addr, rkey)
                }
                (AmoPostOp::And, AmoWidth::W32) => {
                    peer.endpoint
                        .amo_and32_post(worker, operand as u32, addr, rkey)
                }
                (AmoPostOp::And, AmoWidth::W64) => {
                    peer.endpoint.amo_and64_post(worker, operand, addr, rkey)
                }
                (AmoPostOp::Or, AmoWidth::W32) => {
                    peer.endpoint
                        .amo_or32_post(worker, operand as u32, addr, rkey)
                }
                (AmoPostOp::Or, AmoWidth::W64) => {
                    peer.endpoint.amo_or64_post(worker, operand, addr, rkey)
                }
            }
            .map_err(Error::from)?;
            progress_after_immediate(worker);
            Ok(())
        })
    }

    /// Fetching AMO: complete the fetch request, returning the
    /// pre-operation value (32-bit results are zero-extended into the
    /// `u64` the surface exchanges).
    fn amo_fetch(
        &self,
        peer: &Self::Ep,
        op: FetchAmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<u64> {
        amo_fetch_on(&self.worker, &OwnRounds, peer, op, width, operand, target)
    }

    /// Compare-and-swap (strict): complete in-call, return the
    /// pre-operation value. UCX's plain `amo_cswap*` discards the old
    /// value (`AmoCompletion<()>`), so this posts the fetch-cswap
    /// (`amo_fcswap*`) — the same remote compare-and-swap with the old
    /// value handed back — which is what the surface's return contract
    /// needs.
    fn amo_cswap(
        &self,
        peer: &Self::Ep,
        width: AmoWidth,
        expected: u64,
        replacement: u64,
        target: SymAddr,
    ) -> Result<u64> {
        amo_cswap_on(
            &self.worker,
            &OwnRounds,
            peer,
            width,
            expected,
            replacement,
            target,
        )
    }

    /// Graceful, fence-ordered peer teardown (the `finalize` sequence):
    /// rkey destroyed first, then every endpoint closed with flush,
    /// progressing until each close completes. `finalize`'s PMIx fence
    /// follows, so no PE destroys its worker before every PE closed its
    /// endpoints.
    ///
    /// A failed close and a timed-out close drain are returned, not
    /// printed (#117): `finalize` reports them after the global-exit
    /// deferral.
    fn close_peers(&self, peers: Vec<Self::Ep>) -> Vec<super::TeardownFailure> {
        let mut failures = Vec::new();
        self.worker.with(|worker| {
            // In-flight close requests (OwningRequest<()>), polled below.
            let mut in_flight: Vec<ucx_sys::OwningRequest<'_, ()>> = Vec::new();
            for peer in peers {
                // `UcxPeerEndpoint` implements Drop (its field order IS the
                // destroy-order invariant), so move the fields out through
                // a ManuallyDrop: the rkeys are destroyed explicitly first,
                // then the endpoint is closed gracefully; the wrapper's
                // Drop never runs. The Arc-shared peer VALUE the fields
                // were moved out of is never dropped afterwards (the
                // leaked snapshot holds a live clone of every peer Arc, so
                // its refcount never reaches zero) — see
                // `crate::init::leak_hot`.
                let peer = std::mem::ManuallyDrop::new(peer);
                let peer: &UcxPeerEndpoint = &peer;
                // SAFETY: `peer` is a ManuallyDrop wrapper, so the
                // ptr::read values below are the ONLY owners of these
                // handles; the wrapper's drop never runs.
                let rkey = unsafe { std::ptr::read(std::ptr::addr_of!(peer.rkey)) };
                let data_rkey = unsafe { std::ptr::read(std::ptr::addr_of!(peer.data_rkey)) };
                let endpoint = unsafe { std::ptr::read(std::ptr::addr_of!(peer.endpoint)) };
                drop(rkey);
                drop(data_rkey);
                match endpoint.close(worker, ucx_sys::ep::CloseMode::Flush) {
                    Ok(ucx_sys::Completion::Immediate(())) => {} // closed inline
                    Ok(ucx_sys::Completion::Pending(request)) => in_flight.push(request),
                    Err(error) => failures.push(super::TeardownFailure::after_exit_window(
                        Error::from(error.status),
                        format!("openshmem: endpoint close failed at finalize: {error:?}\n"),
                    )),
                }
            }
            let deadline = std::time::Instant::now() + EP_CLOSE_DRAIN_TIMEOUT;
            while !in_flight.is_empty() {
                if std::time::Instant::now() >= deadline {
                    failures.push(super::TeardownFailure::after_exit_window(
                        Error::Ucx(ucx_sys::Status::TIMED_OUT),
                        "openshmem: endpoint close drain timed out at finalize; \
                         proceeding with worker teardown\n"
                            .to_owned(),
                    ));
                    break;
                }
                worker.progress();
                let mut still_open = Vec::with_capacity(in_flight.len());
                for request in std::mem::take(&mut in_flight) {
                    match request.try_complete() {
                        // Completed — the close request frees itself.
                        Ok(_) => {}
                        Err(still) => still_open.push(still),
                    }
                }
                in_flight = still_open;
            }
            // Any leftover close requests drop here: OwningRequest's Drop is
            // the audited cancel + leak-on-timeout fail-safe.
        });
        failures
    }

    type Ctx = UcxContext;

    /// A worker of the context's own on the process `ucp_context`
    /// ([`UcxCtx::open`]). The state model follows `threading`, chosen
    /// here once: [`CtxThreading::Multi`](crate::transport::CtxThreading::Multi)
    /// (a shareable context at MULTIPLE) gets a Multi worker with
    /// [`Shareable`] state, because several threads enter it at once;
    /// Single and Serialized contexts are entered by one thread at a time
    /// and get [`OneThread`] state, the code they ran before slice 25.
    fn ctx_create(
        &self,
        threading: crate::transport::CtxThreading,
        peers: Arc<[PeerRecord]>,
    ) -> Result<UcxContext> {
        use crate::transport::CtxThreading;
        match threading {
            CtxThreading::Multi => {
                UcxCtx::<Shareable>::open(self, threading, peers).map(UcxContext::Shareable)
            }
            CtxThreading::Single | CtxThreading::Serialized => {
                UcxCtx::<OneThread>::open(self, threading, peers).map(UcxContext::OneThread)
            }
        }
    }

    /// [`UcxCtx::destroy`].
    fn ctx_destroy(&self, ctx: UcxContext) -> Result<()> {
        match ctx {
            UcxContext::OneThread(ctx) => ctx.destroy(self),
            UcxContext::Shareable(ctx) => ctx.destroy(self),
        }
    }

    fn ctx_put_blocking(
        &self,
        ctx: &UcxContext,
        pe: u32,
        data: &[u8],
        target: SymAddr,
    ) -> Result<()> {
        on_ctx!(ctx, c => c.put_blocking(self, pe, data, target))
    }

    fn ctx_get_blocking(
        &self,
        ctx: &UcxContext,
        pe: u32,
        buf: &mut [u8],
        target: SymAddr,
    ) -> Result<()> {
        on_ctx!(ctx, c => c.get_blocking(self, pe, buf, target))
    }

    /// [`UcxCtx::put_nbi`].
    unsafe fn ctx_put_nbi(
        &self,
        ctx: &UcxContext,
        pe: u32,
        source: *const u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        // SAFETY: forwarded caller contract (`Transport::ctx_put_nbi`).
        on_ctx!(ctx, c => unsafe { c.put_nbi(self, pe, source, len, target) })
    }

    /// [`UcxCtx::get_nbi`].
    unsafe fn ctx_get_nbi(
        &self,
        ctx: &UcxContext,
        pe: u32,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        // SAFETY: forwarded caller contract (`Transport::ctx_get_nbi`).
        on_ctx!(ctx, c => unsafe { c.get_nbi(self, pe, dest, len, target) })
    }

    fn ctx_amo(
        &self,
        ctx: &UcxContext,
        pe: u32,
        op: AmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        on_ctx!(ctx, c => c.amo(self, pe, op, width, operand, target))
    }

    /// [`UcxCtx::amo_post`].
    fn ctx_amo_post(
        &self,
        ctx: &UcxContext,
        pe: u32,
        op: AmoPostOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        on_ctx!(ctx, c => c.amo_post(self, pe, op, width, operand, target))
    }

    fn ctx_amo_fetch(
        &self,
        ctx: &UcxContext,
        pe: u32,
        op: FetchAmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<u64> {
        on_ctx!(ctx, c => c.amo_fetch(self, pe, op, width, operand, target))
    }

    fn ctx_amo_cswap(
        &self,
        ctx: &UcxContext,
        pe: u32,
        width: AmoWidth,
        expected: u64,
        replacement: u64,
        target: SymAddr,
    ) -> Result<u64> {
        on_ctx!(ctx, c => c.amo_cswap(self, pe, width, expected, replacement, target))
    }

    /// [`UcxCtx::quiet`].
    fn ctx_quiet(&self, ctx: &UcxContext) -> Result<()> {
        on_ctx!(ctx, c => c.quiet(self))
    }

    /// [`UcxCtx::fence`].
    fn ctx_fence(&self, ctx: &UcxContext) -> Result<()> {
        on_ctx!(ctx, c => c.fence(self))
    }
}

/// A non-default UCX context's resources, in the state model its
/// threading fixed at `ctx_create` ([`Transport::ctx_create`]):
/// [`OneThread`] for a Single (PRIVATE, or shareable at SINGLE/FUNNELED)
/// or Serialized context, [`Shareable`] for a Multi one (a shareable
/// context at MULTIPLE, on a [`WorkerHandle::Multi`] worker). The arm is
/// matched once per context call; the no-ctx path never sees this type.
///
/// `!Send + !Sync` like [`UcxCtx`] (the `OneThread` arm's `Cell`s, its
/// `StWorker`). A Multi context is entered from several threads through
/// `crate::ctx`'s slot table, under that module's soundness notes: its
/// worker is MULTI-granted, its counts and endpoint slots are atomics and
/// `OnceLock`s, and its other fields are immutable after create.
#[derive(Debug)]
pub(crate) enum UcxContext {
    /// One thread at a time: `Cell` / `OnceCell` state.
    OneThread(UcxCtx<OneThread>),
    /// Several threads at once: `AtomicU64` / `OnceLock` state on a Multi
    /// worker.
    Shareable(UcxCtx<Shareable>),
}

impl UcxContext {
    /// True when this context's worker is the lock-free `StWorker`.
    #[cfg(test)]
    pub(crate) fn uses_st_worker(&self) -> bool {
        on_ctx!(self, c => c.uses_st_worker())
    }

    /// True when this context's worker is ucx-rs `MultiWorker`.
    #[cfg(test)]
    pub(crate) fn uses_multi_worker(&self) -> bool {
        on_ctx!(self, c => c.worker.is_multi())
    }

    /// How many PEs this context has connected to so far (test-only).
    #[cfg(test)]
    pub(crate) fn connected_peers(&self) -> usize {
        on_ctx!(self, c => c.connected_peers())
    }

    /// The [`OneThread`] context inside (test-only; panics on a
    /// Shareable one).
    #[cfg(test)]
    fn one(&self) -> &UcxCtx<OneThread> {
        match self {
            UcxContext::OneThread(ctx) => ctx,
            UcxContext::Shareable(_) => panic!("a Shareable context, not a OneThread one"),
        }
    }
}

/// A non-default communication context on UCX (§shmem_ctx_create).
///
/// Its own `ucp_worker` on the process `ucp_context`, so registrations
/// and the peers' rkeys stay the ones the bootstrap exchanged. Each
/// endpoint targets a peer's **default** worker, from the address the
/// bootstrap already published (`shmem.worker.addr`): contexts are
/// origin-side, there is no remote context object, and no exchange
/// runs at `ctx_create`. UCX's wireup carries this worker's own address
/// to the peer inside the connection request, so the peer's default
/// worker builds its reply lane without a collective (the peer only has
/// to progress, which every blocking call and the barrier do).
///
/// The endpoint to a PE is created on first touch, so a context costs
/// O(peers contacted), not O(npes). Quiet flushes this worker's
/// endpoints; fence is the same flush (never `ucp_worker_fence`, see
/// [`Self::fence`]); the nbi bound counts this context's released
/// requests only. No context operation calls a libucp entry point that
/// waits inside the call (`ucp_worker_fence`, `ucp_atomic_post`): such a
/// wait progresses only this worker, while completion can need the
/// default worker, which only [`CtxRounds`] progresses.
///
/// ## State model
///
/// `M` ([`StateModel`]) holds the context's own bookkeeping: the
/// endpoint table (filled on first touch) and the released-nbi count.
/// Single and Serialized contexts are [`OneThread`] (`OnceCell`,
/// `Cell<u64>`); a Multi context (a shareable context at MULTIPLE) is
/// [`Shareable`] (`OnceLock`, `AtomicU64`), the same code over `Sync`
/// state. [`Transport::ctx_create`] fixes the pairing ([`UcxContext`]).
///
/// ## Threading
///
/// [`WorkerHandle::Single`] (`StWorker`, no lock) for a PRIVATE context
/// and for a shareable context at SINGLE/FUNNELED: one thread enters,
/// which `crate::ctx` checks (the creator thread) before every call.
/// [`WorkerHandle::Serialized`] (`LockedWorker`) for SERIALIZED: any
/// thread, never two at once (the program's promise).
/// [`WorkerHandle::Multi`] (`MultiWorker`, no crate lock) for a shareable
/// context at MULTIPLE: several threads at once; no wait holds a lock
/// between its rounds. `!Send + !Sync` in every state model, like
/// [`UcxTransport`]: the Single worker is master-thread-only and
/// `LockedWorker` is pinned `!Send + !Sync`.
///
/// ## Field drop order is load-bearing
///
/// `peers` (endpoints and their rkeys) drop before `worker`: the worker
/// must outlive its endpoints. [`Self::destroy`] is the real teardown
/// (quiet, graceful close, worker destroy); this order is the fallback
/// for a plain drop.
pub(crate) struct UcxCtx<M: StateModel = OneThread> {
    peers: Box<[M::Once<UcxPeerEndpoint>]>,
    worker: WorkerHandle,
    directory: Arc<[PeerRecord]>,
    /// As [`UcxTransport`]'s `nbi_released`, for this context only (a
    /// later nbi AMO family must not share one count across contexts).
    nbi_released: M::Count,
}

impl<M: StateModel> std::fmt::Debug for UcxCtx<M> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("UcxCtx")
            .field("worker", &self.worker)
            .field(
                "connected",
                &self
                    .peers
                    .iter()
                    .filter(|slot| slot.get().is_some())
                    .count(),
            )
            .finish_non_exhaustive()
    }
}

impl<M: StateModel> UcxCtx<M> {
    /// A worker of the context's own on the process `ucp_context`, in
    /// the mode `threading` names. The granted mode is queried, not
    /// trusted: a SERIALIZED request granted only Single fails
    /// (recoverably) instead of handing a lock-free worker to callers on
    /// several threads, and a Multi request granted anything but Multi
    /// fails (recoverably) instead of handing several threads a locked or
    /// single-thread worker. A Single request granted a threaded mode is
    /// wrapped in the mutex (correct, only slower). No endpoint is
    /// created here: each PE's is created on first touch.
    ///
    /// `M` must be [`Shareable`] for a Multi `threading`
    /// ([`Transport::ctx_create`] is the one caller that pairs them).
    fn open(
        transport: &UcxTransport,
        threading: crate::transport::CtxThreading,
        peers: Arc<[PeerRecord]>,
    ) -> Result<Self> {
        use crate::transport::CtxThreading;
        let mode = match threading {
            CtxThreading::Single => ucx_sys::ThreadMode::Single,
            CtxThreading::Serialized => ucx_sys::ThreadMode::Serialized,
            CtxThreading::Multi => ucx_sys::ThreadMode::Multi,
        };
        let params = ucx_sys::worker::ParamsBuilder::new()
            .thread_mode(mode)
            .build();
        let worker = transport
            .with_context_mut(|context| context.worker_create(&params))?
            .map_err(Error::from)?;
        let granted = worker
            .query(ucx_sys::worker::WorkerAttrFields::THREAD_MODE)
            .map_err(Error::from)?
            .thread_mode
            .ok_or(Error::Internal(
                "UCX worker query omitted the granted thread mode",
            ))?;
        let worker = match (threading, granted) {
            (CtxThreading::Single, ucx_sys::ThreadMode::Single) => {
                WorkerHandle::Single(StWorker::new(worker).map_err(Error::from)?)
            }
            (CtxThreading::Multi, ucx_sys::ThreadMode::Multi) => {
                WorkerHandle::Multi(MultiWorker::new(worker).map_err(Error::from)?)
            }
            (CtxThreading::Multi, _) => {
                return Err(Error::Internal(
                    "UCX did not grant ThreadMode::Multi for a shareable context worker at MULTIPLE",
                ));
            }
            (_, ucx_sys::ThreadMode::Serialized | ucx_sys::ThreadMode::Multi) => {
                WorkerHandle::Serialized(locked::LockedWorker::new(worker).map_err(Error::from)?)
            }
            (CtxThreading::Serialized, ucx_sys::ThreadMode::Single) => {
                return Err(Error::Internal(
                    "UCX granted ThreadMode::Single for a serialized context worker",
                ));
            }
            (_, ucx_sys::ThreadMode::Unknown | _) => {
                return Err(Error::Internal(
                    "UCX worker query returned an unknown thread mode",
                ));
            }
        };
        Ok(Self {
            peers: (0..peers.len()).map(|_| OnceSlot::empty()).collect(),
            worker,
            directory: peers,
            nbi_released: Counter::zero(),
        })
    }

    /// [`Self::quiet`], then every endpoint this context created is
    /// closed gracefully (rkeys first) with the same bounded drain as
    /// [`Transport::close_peers`], and the worker is dropped
    /// (`ucp_worker_destroy`). Nothing is leaked on any path: a failed
    /// quiet or close is reported after the release.
    fn destroy(self, transport: &UcxTransport) -> Result<()> {
        let quieted = self.quiet(transport);
        let rounds = CtxRounds {
            default: &transport.worker,
        };
        let UcxCtx {
            peers,
            worker,
            directory,
            nbi_released: _,
        } = self;
        let closed = worker.with(|w| {
            let mut first_error: Option<Error> = None;
            let mut in_flight: Vec<ucx_sys::OwningRequest<'_, ()>> = Vec::new();
            for slot in peers.into_vec() {
                let Some(peer) = slot.into_inner() else {
                    continue;
                };
                match peer.into_endpoint().close(w, ucx_sys::ep::CloseMode::Flush) {
                    Ok(Completion::Immediate(())) => {}
                    Ok(Completion::Pending(request)) => in_flight.push(request),
                    Err(error) => {
                        first_error.get_or_insert(Error::from(error.status));
                    }
                }
            }
            let deadline = std::time::Instant::now() + EP_CLOSE_DRAIN_TIMEOUT;
            while !in_flight.is_empty() {
                if std::time::Instant::now() >= deadline {
                    first_error.get_or_insert(Error::Ucx(ucx_sys::Status::TIMED_OUT));
                    break;
                }
                rounds.round(w);
                let mut still_open = Vec::with_capacity(in_flight.len());
                for request in std::mem::take(&mut in_flight) {
                    match request.try_complete() {
                        Ok(Ok(())) => {}
                        Ok(Err(failed)) => {
                            first_error.get_or_insert(Error::from(failed.status));
                        }
                        Err(still) => still_open.push(still),
                    }
                }
                in_flight = still_open;
            }
            // Leftover close requests drop here (OwningRequest's audited
            // cancel + leak-on-timeout fail-safe), before the worker.
            first_error.map_or(Ok(()), Err)
        });
        // The last clone of the context's worker: `ucp_worker_destroy`.
        drop(worker);
        drop(directory);
        quieted.and(closed)
    }

    /// [`Transport::put_blocking`] on this context's endpoint to `pe`.
    fn put_blocking(
        &self,
        transport: &UcxTransport,
        pe: u32,
        data: &[u8],
        target: SymAddr,
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let peer = self.peer(pe)?;
        let params = RequestParamBuilder::new().build();
        let (address, rkey) = UcxTransport::remote(peer, target)?;
        drive_owned_on(&self.worker, &self.rounds(transport), |worker| {
            peer.endpoint
                .rma_put(worker, data.to_vec(), address, rkey, &params)
        })?;
        Ok(())
    }

    /// [`Transport::get_blocking`] on this context's endpoint to `pe`.
    fn get_blocking(
        &self,
        transport: &UcxTransport,
        pe: u32,
        buf: &mut [u8],
        target: SymAddr,
    ) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let peer = self.peer(pe)?;
        let params = RequestParamBuilder::new().build();
        let (address, rkey) = UcxTransport::remote(peer, target)?;
        let observed = drive_owned_on(&self.worker, &self.rounds(transport), |worker| {
            peer.endpoint
                .rma_get(worker, vec![0_u8; buf.len()], address, rkey, &params)
        })?;
        buf.copy_from_slice(&observed);
        Ok(())
    }

    /// As [`Transport::put_nbi`], on the context's worker and against the
    /// context's own `nbi_released` count; the bound drain flushes the
    /// context's worker only.
    ///
    /// # Safety
    ///
    /// As [`Transport::ctx_put_nbi`].
    unsafe fn put_nbi(
        &self,
        transport: &UcxTransport,
        pe: u32,
        source: *const u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        let params = RequestParamBuilder::new().build();
        // SAFETY: forwarded caller contract.
        unsafe { self.post_put_nbi(transport, pe, source, len, target, &params) }
    }

    /// [`Self::put_nbi`] with explicit request parameters (the unit tests
    /// pass `NO_IMM_CMPL` to force the released-request path).
    ///
    /// # Safety
    ///
    /// As [`Transport::ctx_put_nbi`]; `len > 0`.
    unsafe fn post_put_nbi(
        &self,
        transport: &UcxTransport,
        pe: u32,
        source: *const u8,
        len: usize,
        target: SymAddr,
        params: &ucx_sys::RequestParam,
    ) -> Result<()> {
        let peer = self.peer(pe)?;
        let (address, rkey) = UcxTransport::remote(peer, target)?;
        let rounds = self.rounds(transport);
        self.worker.with(|worker| {
            // SAFETY: forwarded caller contract (`Transport::ctx_put_nbi`):
            // `source` is valid for `len` reads until this context's next
            // completion point.
            let bytes = unsafe { std::slice::from_raw_parts(source, len) };
            post_nbi_counted(
                &self.nbi_released,
                || flush_worker_with(worker, &|w| rounds.round(w)),
                // SAFETY: as `UcxTransport::post_put_nbi`; the endpoint and
                // rkey belong to this context's worker.
                || unsafe { post_raw_put(&peer.endpoint, bytes, address, rkey, params) },
            )
        })
    }

    /// As [`Transport::get_nbi`], on the context (see [`Self::put_nbi`]).
    ///
    /// # Safety
    ///
    /// As [`Transport::ctx_get_nbi`].
    unsafe fn get_nbi(
        &self,
        transport: &UcxTransport,
        pe: u32,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        let peer = self.peer(pe)?;
        let params = RequestParamBuilder::new().build();
        let (address, rkey) = UcxTransport::remote(peer, target)?;
        let rounds = self.rounds(transport);
        self.worker.with(|worker| {
            // SAFETY: forwarded caller contract (`Transport::ctx_get_nbi`).
            let bytes = unsafe { std::slice::from_raw_parts_mut(dest, len) };
            post_nbi_counted(
                &self.nbi_released,
                || flush_worker_with(worker, &|w| rounds.round(w)),
                // SAFETY: as `UcxTransport::post_get_nbi`.
                || unsafe { post_raw_get(&peer.endpoint, bytes, address, rkey, &params) },
            )
        })
    }

    /// [`Transport::amo`] on this context.
    fn amo(
        &self,
        transport: &UcxTransport,
        pe: u32,
        op: AmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        let peer = self.peer(pe)?;
        amo_on(
            &self.worker,
            &self.rounds(transport),
            peer,
            op,
            width,
            operand,
            target,
        )
    }

    /// A context's posted AMO is the request-based AMO, driven to local
    /// completion with [`CtxRounds`], not `ucp_atomic_post`, whose
    /// internal `ucp_rma_wait` progresses only the context worker. That
    /// inner wait is fine for the default context (the waiting worker is
    /// the one incoming traffic lands on); for a context it breaks the
    /// rule that every context wait also progresses the default worker,
    /// which `ctx_fence` showed matters (a strong `ucp_worker_fence`
    /// deadlocked three PEs). No test has made `ucp_atomic_post` itself
    /// hang here, so this is by construction. Remote completion is the
    /// context's quiet, as for any posted AMO.
    fn amo_post(
        &self,
        transport: &UcxTransport,
        pe: u32,
        op: AmoPostOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        let op = match op {
            AmoPostOp::Add => AmoOp::Add,
            AmoPostOp::Xor => AmoOp::Xor,
            AmoPostOp::And => AmoOp::And,
            AmoPostOp::Or => AmoOp::Or,
        };
        self.amo(transport, pe, op, width, operand, target)
    }

    /// [`Transport::amo_fetch`] on this context.
    fn amo_fetch(
        &self,
        transport: &UcxTransport,
        pe: u32,
        op: FetchAmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<u64> {
        let peer = self.peer(pe)?;
        amo_fetch_on(
            &self.worker,
            &self.rounds(transport),
            peer,
            op,
            width,
            operand,
            target,
        )
    }

    /// [`Transport::amo_cswap`] on this context.
    fn amo_cswap(
        &self,
        transport: &UcxTransport,
        pe: u32,
        width: AmoWidth,
        expected: u64,
        replacement: u64,
        target: SymAddr,
    ) -> Result<u64> {
        let peer = self.peer(pe)?;
        amo_cswap_on(
            &self.worker,
            &self.rounds(transport),
            peer,
            width,
            expected,
            replacement,
            target,
        )
    }

    /// Flush every endpoint THIS context created, on this context's
    /// worker: the same per-endpoint `ucp_ep_flush_nbx` + wait as
    /// [`Transport::quiet`] (origin and target completion), over a
    /// disjoint set of endpoints. The default worker is only progressed
    /// (one round per wait round, [`CtxRounds`]), never flushed, and no
    /// other context's worker is touched. Retires the released requests
    /// this context had counted when the flush began.
    fn quiet(&self, transport: &UcxTransport) -> Result<()> {
        let released = self.nbi_released.get();
        self.flush(&self.rounds(transport))?;
        self.nbi_released.retire(released);
        Ok(())
    }

    /// The context's endpoint flushes, as [`Self::quiet`] (§shmem_fence
    /// permits completion as the ordering): NOT `ucp_worker_fence`, whose
    /// strong mode (UCX 1.20's `auto` default) is a flush waited for
    /// inside libucp progressing only the context worker. Three PEs each
    /// fencing a context to the others deadlock on that inner wait (each
    /// peer's acknowledgement needs its default worker progressed); the
    /// flushes here are driven with [`CtxRounds`]. The worker carries only
    /// this context's endpoints, so no other context's operations are
    /// waited on.
    fn fence(&self, transport: &UcxTransport) -> Result<()> {
        self.flush(&self.rounds(transport))
    }

    /// This context's endpoint to `pe`, created on first touch from the
    /// bootstrap record: the endpoint to the peer's default worker, then
    /// the heap (and data-segment) rkeys unpacked on it.
    ///
    /// Not called inside a `with` closure: a Serialized worker's
    /// `create_ep` takes the worker mutex itself.
    fn peer(&self, pe: u32) -> Result<&UcxPeerEndpoint> {
        let index = pe as usize;
        let slot = self
            .peers
            .get(index)
            .ok_or(Error::Usage("PE number is not in the job"))?;
        if let Some(peer) = slot.get() {
            return Ok(peer);
        }
        let record = self
            .directory
            .get(index)
            .ok_or(Error::Internal("context peer directory is short"))?;
        let address = RemoteWorkerAddress::new(record.address.clone());
        let endpoint = self
            .worker
            .create_ep(ep::ParamsBuilder::new().address(&address).build())
            .map_err(Error::from)?;
        let peer = UcxPeerEndpoint::new(
            endpoint,
            &record.heap_descriptor,
            record.heap_base,
            record.data_segment(),
        )?;
        // `OneThread`: the slot was empty above and nothing between could
        // fill it (one thread enters a context at a time), so `set`
        // succeeds. `Shareable`: another thread's first touch of the same
        // PE may have won; the new endpoint then drops here (rkeys, then
        // a graceful close) and the stored one is used.
        let _ = slot.set(peer);
        slot.get()
            .ok_or(Error::Internal("context endpoint slot is empty after set"))
    }

    /// This context's wait rounds: its own worker, then the default one.
    fn rounds<'t>(&self, transport: &'t UcxTransport) -> CtxRounds<'t> {
        CtxRounds {
            default: &transport.worker,
        }
    }

    /// Flush every endpoint this context has created, driving each flush
    /// with `rounds`; one round when there was nothing to wait on (#102).
    /// The endpoints all live on this context's worker, so nothing on the
    /// default worker or another context's is waited on.
    fn flush(&self, rounds: &CtxRounds<'_>) -> Result<()> {
        self.worker.with(|worker| {
            let mut progressed = false;
            for peer in self.peers.iter().filter_map(|slot| slot.get()) {
                progressed |= flush_endpoint_with(&peer.endpoint, worker, rounds)?;
            }
            if !progressed {
                rounds.round(worker);
            }
            Ok(())
        })
    }

    /// True when this context's worker is the lock-free `StWorker`.
    #[cfg(test)]
    pub(crate) fn uses_st_worker(&self) -> bool {
        self.worker.is_single()
    }

    /// How many PEs this context has connected to so far (test-only).
    #[cfg(test)]
    pub(crate) fn connected_peers(&self) -> usize {
        self.peers
            .iter()
            .filter(|slot| slot.get().is_some())
            .count()
    }
}

/// Strict AMO on `peer`, driven on `handle` with `rounds` (the default
/// context's [`Transport::amo`] and the context path share this body).
#[inline]
#[allow(clippy::too_many_arguments)]
fn amo_on<R: Rounds>(
    handle: &WorkerHandle,
    rounds: &R,
    peer: &UcxPeerEndpoint,
    op: AmoOp,
    width: AmoWidth,
    operand: u64,
    target: SymAddr,
) -> Result<()> {
    let (addr, rkey) = UcxTransport::remote(peer, target)?;
    let params = RequestParamBuilder::new().build();
    handle.with(|worker| {
        let completion = match (op, width) {
            (AmoOp::Add, AmoWidth::W32) => {
                peer.endpoint
                    .amo_add32(worker, operand as u32, addr, rkey, &params)
            }
            (AmoOp::Add, AmoWidth::W64) => peer
                .endpoint
                .amo_add64(worker, operand, addr, rkey, &params),
            (AmoOp::Xor, AmoWidth::W32) => {
                peer.endpoint
                    .amo_xor32(worker, operand as u32, addr, rkey, &params)
            }
            (AmoOp::Xor, AmoWidth::W64) => peer
                .endpoint
                .amo_xor64(worker, operand, addr, rkey, &params),
            (AmoOp::And, AmoWidth::W32) => {
                peer.endpoint
                    .amo_and32(worker, operand as u32, addr, rkey, &params)
            }
            (AmoOp::And, AmoWidth::W64) => peer
                .endpoint
                .amo_and64(worker, operand, addr, rkey, &params),
            (AmoOp::Or, AmoWidth::W32) => {
                peer.endpoint
                    .amo_or32(worker, operand as u32, addr, rkey, &params)
            }
            (AmoOp::Or, AmoWidth::W64) => {
                peer.endpoint.amo_or64(worker, operand, addr, rkey, &params)
            }
            (AmoOp::Swap, AmoWidth::W32) => {
                peer.endpoint
                    .amo_swap32(worker, operand as u32, addr, rkey, &params)
            }
            (AmoOp::Swap, AmoWidth::W64) => peer
                .endpoint
                .amo_swap64(worker, operand, addr, rkey, &params),
        }
        .map_err(Error::from)?;
        complete_amo_with(worker, completion, rounds)
    })
}

/// Fetching AMO on `peer` (32-bit results zero-extended), shared by the
/// default and context paths.
#[inline]
#[allow(clippy::too_many_arguments)]
fn amo_fetch_on<R: Rounds>(
    handle: &WorkerHandle,
    rounds: &R,
    peer: &UcxPeerEndpoint,
    op: FetchAmoOp,
    width: AmoWidth,
    operand: u64,
    target: SymAddr,
) -> Result<u64> {
    let (addr, rkey) = UcxTransport::remote(peer, target)?;
    handle.with(|worker| match (op, width) {
        (FetchAmoOp::Add, AmoWidth::W32) => {
            let completion = peer
                .endpoint
                .amo_fadd32(worker, operand as u32, addr, rkey)
                .map_err(Error::from)?;
            Ok(complete_fetch_with(worker, completion, rounds)? as u64)
        }
        (FetchAmoOp::Add, AmoWidth::W64) => {
            let completion = peer
                .endpoint
                .amo_fadd64(worker, operand, addr, rkey)
                .map_err(Error::from)?;
            complete_fetch_with(worker, completion, rounds)
        }
        (FetchAmoOp::Xor, AmoWidth::W32) => {
            let completion = peer
                .endpoint
                .amo_fxor32(worker, operand as u32, addr, rkey)
                .map_err(Error::from)?;
            Ok(complete_fetch_with(worker, completion, rounds)? as u64)
        }
        (FetchAmoOp::Xor, AmoWidth::W64) => {
            let completion = peer
                .endpoint
                .amo_fxor64(worker, operand, addr, rkey)
                .map_err(Error::from)?;
            complete_fetch_with(worker, completion, rounds)
        }
        (FetchAmoOp::Swap, AmoWidth::W32) => {
            let completion = peer
                .endpoint
                .amo_fswap32(worker, operand as u32, addr, rkey)
                .map_err(Error::from)?;
            Ok(complete_fetch_with(worker, completion, rounds)? as u64)
        }
        (FetchAmoOp::Swap, AmoWidth::W64) => {
            let completion = peer
                .endpoint
                .amo_fswap64(worker, operand, addr, rkey)
                .map_err(Error::from)?;
            complete_fetch_with(worker, completion, rounds)
        }
        // Explicit arms, not a wildcard and not `amo_fxor*`.
        // `amo_fand*` / `amo_for*` are the same owned-fetch path as
        // `amo_fxor*` with `AtomicOp::And` / `Or` (ucx-rs #240).
        // `UCX_ATOMIC_MODE` does not change the opcode. On a host
        // with no device-atomic iface, `device` selects the AM
        // emulation lane `amo_am(sysv/memory)` (measured; the default
        // and `cpu` modes use the UCT lane `amo(sysv/memory
        // posix/memory)`). `tcp` has no UCT atomics; UCP emulates the
        // fetch over AM (`amo_am(tcp/...)`).
        (FetchAmoOp::And, AmoWidth::W32) => {
            let completion = peer
                .endpoint
                .amo_fand32(worker, operand as u32, addr, rkey)
                .map_err(Error::from)?;
            Ok(complete_fetch_with(worker, completion, rounds)? as u64)
        }
        (FetchAmoOp::And, AmoWidth::W64) => {
            let completion = peer
                .endpoint
                .amo_fand64(worker, operand, addr, rkey)
                .map_err(Error::from)?;
            complete_fetch_with(worker, completion, rounds)
        }
        (FetchAmoOp::Or, AmoWidth::W32) => {
            let completion = peer
                .endpoint
                .amo_for32(worker, operand as u32, addr, rkey)
                .map_err(Error::from)?;
            Ok(complete_fetch_with(worker, completion, rounds)? as u64)
        }
        (FetchAmoOp::Or, AmoWidth::W64) => {
            let completion = peer
                .endpoint
                .amo_for64(worker, operand, addr, rkey)
                .map_err(Error::from)?;
            complete_fetch_with(worker, completion, rounds)
        }
    })
}

/// Compare-and-swap on `peer` through the fetch-cswap (the old value is
/// the return contract), shared by the default and context paths.
#[inline]
#[allow(clippy::too_many_arguments)]
fn amo_cswap_on<R: Rounds>(
    handle: &WorkerHandle,
    rounds: &R,
    peer: &UcxPeerEndpoint,
    width: AmoWidth,
    expected: u64,
    replacement: u64,
    target: SymAddr,
) -> Result<u64> {
    let (addr, rkey) = UcxTransport::remote(peer, target)?;
    handle.with(|worker| match width {
        AmoWidth::W32 => {
            let completion = peer
                .endpoint
                .amo_fcswap32(worker, expected as u32, replacement as u32, addr, rkey)
                .map_err(Error::from)?;
            Ok(complete_fetch_with(worker, completion, rounds)? as u64)
        }
        AmoWidth::W64 => {
            let completion = peer
                .endpoint
                .amo_fcswap64(worker, expected, replacement, addr, rkey)
                .map_err(Error::from)?;
            complete_fetch_with(worker, completion, rounds)
        }
    })
}

/// How long `close_peers`' flush-drain waits before proceeding to the
/// worker teardown (mirrors the `finalize` constant it absorbed).
const EP_CLOSE_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// A fully-addressed UCX connection to one peer: the endpoint plus the
/// remote keys for that peer's symmetric heap and data segment (and the
/// peer's region bases, which turn symmetric offsets into virtual
/// addresses).
///
/// ## Field drop order is load-bearing
///
/// The rkeys (`rkey`, then `data_rkey`) are destroyed FIRST (ucx-rs's
/// `RemoteKey::drop` runs `ucp_rkey_destroy` under the assumption that
/// the endpoint the key was unpacked on is still alive), then the
/// `endpoint`. The `Drop` impl keeps the fields from being separated; the
/// bootstrap constructs this type on the PE's owning thread and the
/// crate's hot path only reads it.
pub struct UcxPeerEndpoint {
    rkey: ucx_sys::rma::RemoteKey<'static>,
    /// The peer's data-segment rkey; `None` when the job's data segment
    /// is empty.
    data_rkey: Option<ucx_sys::rma::RemoteKey<'static>>,
    endpoint: Ep,
    heap_base: u64,
    data_base: u64,
}

impl Drop for UcxPeerEndpoint {
    /// Destroy the pair in the required order: `rkey` first, then
    /// `endpoint`.
    ///
    /// The sequencing itself is carried by field declaration order — fields
    /// drop after this method returns, in declaration order — but this impl
    /// is required to keep that guarantee: a type with `Drop` cannot be
    /// partially moved out of, so `rkey` and `endpoint` can never be
    /// separated, which would break the destroy-order rule the
    /// `RemoteKey<'static>` transmute in [`UcxPeerEndpoint::new`] relies on.
    fn drop(&mut self) {
        // Field drop order after this method: `rkey` and `data_rkey`
        // (destroy the UCX rkeys while their endpoint and worker are still
        // alive), then `endpoint`.
    }
}

impl UcxPeerEndpoint {
    /// Destroy the rkeys (while the endpoint is still alive, as the
    /// field order requires) and hand back the endpoint for a graceful
    /// close: the shape `close_peers` builds inline, for a context's
    /// owned endpoints (`ctx_destroy`).
    fn into_endpoint(self) -> Ep {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `this` is a ManuallyDrop wrapper, so the three
        // ptr::read values below are the ONLY owners of these handles;
        // the wrapper's (empty) Drop and its field drops never run.
        let rkey = unsafe { std::ptr::read(std::ptr::addr_of!(this.rkey)) };
        let data_rkey = unsafe { std::ptr::read(std::ptr::addr_of!(this.data_rkey)) };
        let endpoint = unsafe { std::ptr::read(std::ptr::addr_of!(this.endpoint)) };
        drop(rkey);
        drop(data_rkey);
        endpoint
    }

    /// Unpack the framed heap rkey (and the data-segment rkey, if any) on
    /// `endpoint`.
    ///
    /// `RemoteKey` borrows the endpoint it was unpacked on; this struct owns
    /// that endpoint for exactly as long, so the borrow is extended to
    /// `'static` and made sound by the field order above (the rkeys are
    /// declared and destroyed before `endpoint`) plus the `Drop` impl that
    /// prevents the fields from being separated, rather than by a lifetime
    /// in the struct type.
    fn new(
        endpoint: Ep,
        rkey_bytes: &[u8],
        heap_base: u64,
        data: Option<PeerSegment<'_>>,
    ) -> Result<Self> {
        // SAFETY (both transmutes): the lifetime parameter of `RemoteKey`
        // is `PhantomData` over the endpoint reference — the handle itself
        // is a raw UCX rkey with no stored reference. The endpoint these
        // keys borrow is owned by the struct being constructed, which
        // declares `rkey` and `data_rkey` before `endpoint` and implements
        // `Drop`, so the keys are always destroyed before the endpoint
        // (ucx-rs's `RemoteKey::drop` requires its endpoint to be alive when
        // `ucp_rkey_destroy` runs); the UCX destroy-order rule the lifetime
        // encodes cannot be violated. (If the data unpack fails, the heap
        // key drops before `endpoint` here too: locals drop in reverse
        // declaration order.)
        let rkey: ucx_sys::rma::RemoteKey<'static> = unsafe {
            std::mem::transmute::<ucx_sys::rma::RemoteKey<'_>, ucx_sys::rma::RemoteKey<'static>>(
                ucx_sys::rma::RemoteKey::unpack(&endpoint, rkey_bytes).map_err(Error::from)?,
            )
        };
        let (data_rkey, data_base) = match data {
            Some(segment) => {
                let key: ucx_sys::rma::RemoteKey<'static> = unsafe {
                    std::mem::transmute::<
                        ucx_sys::rma::RemoteKey<'_>,
                        ucx_sys::rma::RemoteKey<'static>,
                    >(
                        ucx_sys::rma::RemoteKey::unpack(&endpoint, segment.descriptor)
                            .map_err(Error::from)?,
                    )
                };
                (Some(key), segment.base)
            }
            None => (None, 0),
        };
        Ok(Self {
            rkey,
            data_rkey,
            endpoint,
            heap_base,
            data_base,
        })
    }
}

/// The UCX symmetric-heap segment: the registration (and, in
/// [`AllocMode::Allocate`], the mapping) UCX owns on this PE's behalf,
/// plus the packed rkey peers reach the heap through.
///
/// The allocator metadata lives above this in
/// [`crate::symheap::SymHeap`]; this type is the registration itself.
pub struct UcxHeap {
    /// Declared first so UCX unmaps before the backing region is dropped.
    /// In [`AllocMode::Allocate`] UCX owns the memory and `region` is
    /// `None`; the handle is what unmaps (and frees) the segment.
    #[allow(dead_code)]
    memh: ucx_sys::memh::MemHandle,
    /// The registered backing storage. `None` in [`AllocMode::Allocate`],
    /// where UCX allocated the segment and owns the pages. Never read: the
    /// field exists to own the registered mapping until the heap drops,
    /// after `memh` unmaps it.
    #[allow(dead_code)]
    region: Option<crate::symheap::PrivateRegion>,
    alloc_mode: AllocMode,
    local_base: u64,
    packed_rkey: Vec<u8>,
}

impl HeapSegment for UcxHeap {
    fn local_base(&self) -> u64 {
        self.local_base
    }

    fn packed_descriptor(&self) -> &[u8] {
        &self.packed_rkey
    }
}

impl UcxHeap {
    /// Create and register a heap of exactly `size` bytes (16-byte
    /// rounded up) using the given allocation mode, with its local base at
    /// a multiple of `base_alignment` (a power of two; see
    /// [`crate::symheap::base_alignment_for`]).
    ///
    /// ## Modes
    ///
    /// - [`AllocMode::Private`] (the original behavior): the heap is a
    ///   private mapping ([`crate::symheap::PrivateRegion`], trimmed to an
    ///   aligned base) registered with UCX at its own address. RDMA
    ///   transports reach it through the packed rkey.
    /// - [`AllocMode::Allocate`]: the segment is mapped with
    ///   `UCP_MEM_MAP_ALLOCATE | UCP_MEM_MAP_SYMMETRIC_RKEY` and a null
    ///   address, so UCX allocates the memory and hands the base back
    ///   through `MemHandle::query` (`field_mask = ADDRESS | LENGTH |
    ///   MEM_TYPE`, set by ucx-rs's `query`). UCX picks the address, so the
    ///   segment is `base_alignment` bytes longer than the heap and the
    ///   heap starts at its first `base_alignment`-aligned address; that
    ///   address becomes `local_base()` — the local write pointer for
    ///   direct table updates and the address peers address through
    ///   `heap_base + offset` (the rkey covers the whole segment). On
    ///   no-RDMA hosts UCX backs such segments with sysv/posix shared
    ///   memory, which is what makes cross-process RMA work where a
    ///   private registration cannot.
    pub fn with_mode(
        context: &Context,
        size: usize,
        mode: AllocMode,
        base_alignment: usize,
    ) -> Result<Self> {
        use ucx_sys::memh;
        if size < crate::symheap::HEAP_ALIGNMENT {
            return Err(Error::Usage("symmetric heap is too small"));
        }
        let units = size
            .checked_add(crate::symheap::HEAP_ALIGNMENT - 1)
            .ok_or(Error::Usage("symmetric heap size overflow"))?
            / crate::symheap::HEAP_ALIGNMENT;
        let capacity = units
            .checked_mul(crate::symheap::HEAP_ALIGNMENT)
            .ok_or(Error::Usage("symmetric heap size overflow"))?;
        let (memh, local_base, region) = match mode {
            AllocMode::Private => {
                let region = crate::symheap::PrivateRegion::map(capacity, base_alignment)?;
                let local_base = region.base() as u64;
                let mut params = memh::MemMapParamsBuilder::new();
                params
                    .address(region.base().cast::<std::ffi::c_void>())
                    .length(capacity);
                let memh = memh::MemHandle::map(context, &mut params).map_err(Error::from)?;
                (memh, local_base, Some(region))
            }
            AllocMode::Allocate => {
                let segment_len = capacity
                    .checked_add(base_alignment)
                    .ok_or(Error::Usage("symmetric heap size overflow"))?;
                let mut params = memh::MemMapParamsBuilder::new();
                params
                    .address(std::ptr::null_mut())
                    .length(segment_len)
                    .flags(UCP_MEM_MAP_ALLOCATE | UCP_MEM_MAP_SYMMETRIC_RKEY);
                let memh = memh::MemHandle::map(context, &mut params).map_err(Error::from)?;
                // MemHandle::query sets field_mask = ADDRESS | LENGTH |
                // MEM_TYPE, so this reads the UCX-returned base, the actual
                // mapped length, and the memory type in one call.
                let attr = memh.query().map_err(Error::from)?;
                let base = attr.address();
                if base.is_null() {
                    return Err(Error::Internal(
                        "UCX returned a null base for the allocated symmetric heap",
                    ));
                }
                if attr.mem_type() != ucx_sys::MemoryType::Host {
                    return Err(Error::Internal(
                        "UCX allocated the symmetric heap in non-host memory",
                    ));
                }
                // The heap starts at the segment's first aligned address;
                // `segment_len` covers any padding before it, so this only
                // fails if UCX mapped less than it was asked for.
                let local_base = crate::symheap::aligned_base_within(
                    base as usize,
                    attr.length(),
                    capacity,
                    base_alignment,
                )
                .ok_or(Error::Internal(
                    "UCX allocated less than the requested symmetric heap size",
                ))?;
                (memh, local_base as u64, None)
            }
        };
        let packed_rkey = memh::pack_rkey(context, &memh)
            .map_err(Error::from)?
            .as_bytes()
            .to_vec();
        Ok(Self {
            memh,
            region,
            alloc_mode: mode,
            local_base,
            packed_rkey,
        })
    }

    /// The allocation mode this heap segment was created with.
    pub fn alloc_mode(&self) -> AllocMode {
        self.alloc_mode
    }
}

/// The UCX registration of the executable's data segment (registered in
/// place — see [`Transport::register_data`]) plus its packed rkey.
///
/// The memory itself belongs to the executable; this type owns only the
/// registration, which `MemHandle`'s `Drop` unmaps.
pub struct UcxData {
    #[allow(dead_code)]
    memh: ucx_sys::memh::MemHandle,
    local_base: u64,
    packed_rkey: Vec<u8>,
}

impl HeapSegment for UcxData {
    fn local_base(&self) -> u64 {
        self.local_base
    }

    fn packed_descriptor(&self) -> &[u8] {
        &self.packed_rkey
    }
}

/// The UCX handle behind a posted non-blocking `putmem`: the raw UCX
/// request, the owned source buffer, and the co-owning `StWorker` clone
/// every request-handle use runs through.
pub struct UcxPutOp {
    /// The in-flight put. `None` once complete (or when the post
    /// short-circuited: empty payload or inline UCX completion). Only
    /// touched inside `with_worker` on the owning thread.
    request: Option<ucx_sys::Request>,
    /// The source bytes, read by UCX until the request completes.
    buffer: Vec<u8>,
    /// Co-owns the UCX worker; every request-handle use runs through this.
    worker: WorkerHandle,
}

impl PutOpHandle for UcxPutOp {
    /// Poll once, driving one round of worker progress first while the
    /// request is in flight (the progress guarantee: a poll loop can never
    /// starve the transport). A put UCX completed at post time, or a
    /// completed poll, leaves no request and returns without a round.
    fn poll(&mut self) -> Result<bool> {
        let Some(request) = self.request.take() else {
            return Ok(true);
        };
        // SAFETY of the handle touch: this closure is `WorkerHandle::with`.
        // The Single arm holds no lock (FUNNELED: init thread only). The
        // Serialized arm already holds the worker mutex for the closure.
        // The Multi arm holds no lock: UCX granted MULTI, so another
        // thread's concurrent call on the worker is UCX's documented use
        // (the request itself stays on this thread: `UcxPutOp` is `!Send`).
        // The request was posted on this worker, whose allocation this
        // request co-owns.
        let (still, outcome) = self.worker.with(|worker| {
            // Progress guarantee: every poll advances the worker first, so a
            // poll loop can never starve the transport (SOS complete_op
            // model; see the crate-level docs).
            worker.progress();
            poll_raw(request)
        });
        self.request = still;
        outcome
    }

    /// Fail-safe for an in-flight put: run ucx-rs's `OwningRequest::drop`
    /// semantics (cancel, bounded progress, leak on timeout) inside
    /// `WorkerHandle::with`. The Single arm holds no lock. The Serialized
    /// arm holds the worker mutex for the whole closure. This is the path a panic
    /// during `wait` unwinds into.
    fn abandon(&mut self) {
        let Some(request) = self.request.take() else {
            return;
        };
        let buffer = std::mem::take(&mut self.buffer);
        self.worker.with(|worker| {
            // Hand the live handle and the buffer to a fresh `OwningRequest`
            // bound to THIS closure's worker borrow, then let its Drop
            // fail-safe run: ucp_request_cancel + up to
            // `DROP_PROGRESS_BUDGET` progress rounds, freeing the request
            // and dropping the buffer on completion, leaking both on
            // timeout. Nothing escapes the closure.
            //
            // SAFETY: `handle` is the return value of the `ucp_put_nbx` post
            // that created this request (kept in the `Request` wrapper,
            // never freed), it was posted on this worker, and it accesses
            // only `buffer`'s stable heap storage, which is exactly the
            // `data` handed over here. Forgetting the wrapper first leaves
            // the handle with a single owner: the `OwningRequest` this call
            // constructs.
            let handle = request.as_ptr();
            std::mem::forget(request);
            debug_assert!(!handle.is_null(), "in-flight request handle is live");
            let _ = unsafe { ucx_sys::completion::status_ptr_with_data(handle, buffer, worker) };
        });
    }
}

/// The UCX handle behind a posted non-blocking `getmem`: the raw request,
/// the owned destination buffer, and the co-owning `StWorker` clone.
pub struct UcxGetOp {
    /// The in-flight get. Only touched inside `with_worker` on the owning
    /// thread.
    request: Option<ucx_sys::Request>,
    /// The in-flight destination buffer (UCX writes into it); handed back
    /// on completion.
    buffer: Option<Vec<u8>>,
    /// Co-owns the UCX worker; every request-handle use runs through this.
    worker: WorkerHandle,
}

impl crate::transport::GetOpHandle for UcxGetOp {
    /// Poll once, driving one round of worker progress first while the
    /// request is in flight (none when UCX completed the get at post time
    /// or an earlier poll completed it); the completing poll hands the
    /// filled buffer back.
    fn poll(&mut self) -> Result<Option<Vec<u8>>> {
        let Some(request) = self.request.take() else {
            // Inline completion at post time, or a completed poll: the
            // buffer is handed back exactly once (this `take`).
            return Ok(self.buffer.take());
        };
        // SAFETY of the handle touch: as in `UcxPutOp::poll`. The closure
        // is `WorkerHandle::with` (no lock on the Single arm; the mutex is
        // already held on the Serialized arm; no lock, MULTI-covered, on
        // the Multi arm) and the worker outlives this request.
        let (still, outcome) = self.worker.with(|worker| {
            // Progress guarantee: every poll advances the worker first.
            worker.progress();
            poll_raw(request)
        });
        match outcome {
            Ok(true) => {
                self.request = still;
                Ok(self.buffer.take())
            }
            Ok(false) => {
                self.request = still;
                Ok(None)
            }
            Err(error) => {
                // Completed with an error: UCX is done writing the buffer,
                // so it is dropped rather than kept in flight.
                self.request = still;
                self.buffer = None;
                Err(error)
            }
        }
    }

    /// Fail-safe for an in-flight get: as `UcxPutOp::abandon`, on the
    /// owning thread — cancel, bounded progress, leak request and buffer
    /// on timeout.
    fn abandon(&mut self) {
        let Some(request) = self.request.take() else {
            return;
        };
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        self.worker.with(|worker| {
            // SAFETY: as in `UcxPutOp::abandon` — `handle` is the
            // `ucp_get_nbx` return value, posted on this worker and never
            // freed, and it accesses only `buffer`'s stable heap storage,
            // which is handed over as the `OwningRequest`'s data. The
            // wrapper is forgotten first so the handle has one owner.
            let handle = request.as_ptr();
            std::mem::forget(request);
            debug_assert!(!handle.is_null(), "in-flight request handle is live");
            let _ = unsafe { ucx_sys::completion::status_ptr_with_data(handle, buffer, worker) };
        });
    }
}

/// Flush every endpoint of `worker` to remote completion: the nbi bound
/// drain ([`UcxTransport::post_nbi`]). `ucp_worker_flush_nbx`: "All
/// the AMO and RMA operations issued on the worker prior to this call are
/// completed both at the origin and at the target when this call returns"
/// (`ucp.h`, UCX 1.20). The same drive loop as [`flush_endpoint`], on the
/// caller's owning thread.
fn flush_worker(worker: &ucx_sys::worker::Worker) -> Result<()> {
    flush_worker_with(worker, &|worker: &ucx_sys::worker::Worker| {
        worker.progress();
    })
}

/// [`flush_worker`] whose wait loop runs `round` (a context's drain also
/// rounds the default worker; see [`CtxRounds`]).
#[inline]
fn flush_worker_with(
    worker: &ucx_sys::worker::Worker,
    round: &impl Fn(&ucx_sys::worker::Worker),
) -> Result<()> {
    crate::transport::state::assert_no_book_held("ucx flush_worker_with");
    let params = RequestParamBuilder::new().build();
    match worker.flush(&params).map_err(Error::from)? {
        Completion::Immediate(()) => Ok(()), // flushed inline
        Completion::Pending(mut request) => loop {
            round(worker);
            match request.try_complete() {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(failed)) => return Err(Error::from(failed.status)),
                Err(still) => request = still,
            }
        },
    }
}

/// Flush one endpoint to remote completion. Called from inside
/// `WorkerHandle::with`: no extra lock on the Single arm; the Serialized
/// arm already holds the worker mutex for the whole flush. The flush is
/// what `quiet_ep` completes posted AMOs with — the flush contract
/// covers all outstanding operations at origin and target).
///
/// `Ok(true)` when the flush went through the wait loop (at least one
/// progress round ran), `Ok(false)` when it completed inline with no
/// round; `quiet`/`quiet_ep` then run one themselves (#102), once per
/// call rather than once per endpoint.
fn flush_endpoint(endpoint: &ep::Ep, worker: &ucx_sys::worker::Worker) -> Result<bool> {
    flush_endpoint_with(endpoint, worker, &OwnRounds)
}

/// [`flush_endpoint`] with the caller's [`Rounds`].
#[inline]
fn flush_endpoint_with<R: Rounds>(
    endpoint: &ep::Ep,
    worker: &ucx_sys::worker::Worker,
    rounds: &R,
) -> Result<bool> {
    crate::transport::state::assert_no_book_held("ucx flush_endpoint_with");
    let params = RequestParamBuilder::new().build();
    match endpoint.flush(worker, &params).map_err(Error::from)? {
        Completion::Immediate(()) => Ok(false), // flushed inline
        Completion::Pending(mut request) => loop {
            rounds.round(worker);
            match request.try_complete() {
                Ok(Ok(())) => return Ok(true),
                Ok(Err(failed)) => return Err(Error::from(failed.status)),
                Err(still) => request = still,
            }
        },
    }
}

/// Post a non-blocking put that reports completion through a **raw request
/// handle** rather than ucx-rs's owned request type.
///
/// The caller posts from inside a `with_worker` closure. The Single arm
/// holds no lock. The Serialized arm holds the worker mutex for the
/// closure. The returned handle is
/// `None` when UCX completed the operation inline.
///
/// This uses ucx-rs's deprecated raw-pointer entry point deliberately: the
/// owned API's `OwningRequest` stores the `&Worker` reborrow of the
/// `with_worker` closure and cannot leave the closure it was created in,
/// while a request that must survive between polls needs a handle-only
/// representation. With the empty `RequestParam` used by the nb requests
/// (field mask 0), the raw call passes UCX exactly the parameters the
/// owned API would derive for it; the only difference is the absent
/// `Host` memory-type hint, which leaves UCX to detect host memory
/// itself, as every raw C-API call does.
///
/// # Safety
///
/// `buffer` must stay at a stable address and remain owned by the caller
/// until the request completes (the caller keeps the `Vec` alive), and
/// `endpoint`/`rkey` must belong to this worker.
#[allow(deprecated)]
pub(crate) unsafe fn post_raw_put(
    endpoint: &ep::Ep,
    buffer: &[u8],
    address: u64,
    rkey: &ucx_sys::rma::RemoteKey,
    params: &ucx_sys::RequestParam,
) -> Result<Option<ucx_sys::Request>> {
    // SAFETY: see the function-level contract.
    let pending = unsafe {
        ucx_sys::rma::put_nbx(
            endpoint,
            buffer.as_ptr().cast(),
            buffer.len(),
            address,
            rkey,
            params,
        )
    }
    .map_err(Error::from)?;
    Ok(match pending {
        ucx_sys::Pending::Complete => None,
        ucx_sys::Pending::InProgress(request) => Some(request),
    })
}

/// Post a non-blocking get that reports completion through a **raw request
/// handle**; see [`post_raw_put`] for why, and for the safety contract
/// (`buffer` must stay at a stable address and remain owned by the caller
/// until completion). Called from inside `WorkerHandle::with` (no lock on
/// the Single arm; the mutex is already held on the Serialized arm).
#[allow(deprecated)]
pub(crate) unsafe fn post_raw_get(
    endpoint: &ep::Ep,
    buffer: &mut [u8],
    address: u64,
    rkey: &ucx_sys::rma::RemoteKey,
    params: &ucx_sys::RequestParam,
) -> Result<Option<ucx_sys::Request>> {
    // SAFETY: see `post_raw_put`.
    let pending = unsafe {
        ucx_sys::rma::get_nbx(
            endpoint,
            buffer.as_mut_ptr().cast(),
            buffer.len(),
            address,
            rkey,
            params,
        )
    }
    .map_err(Error::from)?;
    Ok(match pending {
        ucx_sys::Pending::Complete => None,
        ucx_sys::Pending::InProgress(request) => Some(request),
    })
}

/// Poll a raw request handle once. Called from inside `with_worker`: the
/// Single arm holds no lock; the Serialized arm already holds the worker
/// mutex.
///
/// On completion (success or error) UCX is done with the request's buffer,
/// so the request handle is freed and `None` is handed back with the
/// outcome; while still in flight the handle is returned for the next poll.
fn poll_raw(request: ucx_sys::Request) -> (Option<ucx_sys::Request>, Result<bool>) {
    match request.check_finished() {
        // Still in flight: hand the handle back for the next poll.
        Ok(false) => (Some(request), Ok(false)),
        // Completed successfully: free the request; the buffer is no longer
        // read by UCX.
        Ok(true) => {
            request.free();
            (None, Ok(true))
        }
        // Completed with an error (including cancellation): UCX is also
        // finished with the buffer, so the request can be freed.
        Err(status) => {
            request.free();
            (None, Err(Error::from(status)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::GetOpHandle;

    #[test]
    fn creates_rma_worker_and_loopback_capability() {
        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        assert!(transport.capabilities().rma);
        assert!(transport.capabilities().loopback);
        assert!(!transport.packed_address().expect("blob").is_empty());
    }

    /// The default constructor (`shmem_init`'s level, FUNNELED) publishes
    /// `StWorker` and a granted `ThreadMode::Single` when `progress-thread`
    /// is off. With that feature the worker is Serialized internally and
    /// the advertised level for a FUNNELED request stays FUNNELED.
    ///
    /// A SERIALIZED request publishes `LockedWorker` and provides
    /// SERIALIZED; so does a MULTIPLE request when UCX does not grant
    /// `ThreadMode::Multi` (a non-MT UCX).
    /// A SINGLE request stays on `StWorker` unless `progress-thread` is on,
    /// and still provides SINGLE.
    #[test]
    fn default_worker_is_stworker_and_serialized_follows_the_request() {
        use crate::thread::ThreadLevel;
        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let mode = granted_mode(&transport);
        #[cfg(not(feature = "progress-thread"))]
        {
            assert!(
                transport.uses_st_worker(),
                "shmem_init must publish StWorker, not LockedWorker"
            );
            assert_eq!(mode, ucx_sys::ThreadMode::Single);
            assert_eq!(
                transport.provided_thread_level(ThreadLevel::Funneled),
                ThreadLevel::Funneled
            );
        }
        #[cfg(feature = "progress-thread")]
        {
            assert!(
                !transport.uses_st_worker(),
                "progress-thread keeps a Serialized worker internally"
            );
            assert_eq!(mode, ucx_sys::ThreadMode::Serialized);
            // The feature must not raise the advertised level.
            assert_eq!(
                transport.provided_thread_level(ThreadLevel::Funneled),
                ThreadLevel::Funneled
            );
            assert_eq!(
                transport.provided_thread_level(ThreadLevel::Single),
                ThreadLevel::Single
            );
        }

        let serialized = UcxTransport::new_with_thread_level(1, ThreadLevel::Serialized)
            .expect("serialized worker");
        assert!(
            !serialized.uses_st_worker(),
            "init_thread(SERIALIZED) must publish LockedWorker"
        );
        assert_eq!(granted_mode(&serialized), ucx_sys::ThreadMode::Serialized);
        assert_eq!(
            serialized.provided_thread_level(ThreadLevel::Serialized),
            ThreadLevel::Serialized
        );
        // MULTIPLE without a Multi grant (a non-MT UCX) is answered with
        // the same Serialized worker; with one, see
        // `multiple_request_publishes_multiworker_when_ucx_grants_multi`.
        if !ucx_grants_multi("default_worker_is_stworker_and_serialized_follows_the_request") {
            let multiple = UcxTransport::new_with_thread_level(1, ThreadLevel::Multiple)
                .expect("multiple request");
            assert!(!multiple.uses_st_worker());
            assert!(!multiple.uses_multi_worker());
            assert_eq!(
                multiple.provided_thread_level(ThreadLevel::Multiple),
                ThreadLevel::Serialized
            );
        }

        #[cfg(not(feature = "progress-thread"))]
        {
            let single =
                UcxTransport::new_with_thread_level(1, ThreadLevel::Single).expect("single worker");
            assert!(single.uses_st_worker());
            assert_eq!(granted_mode(&single), ucx_sys::ThreadMode::Single);
            assert_eq!(
                single.provided_thread_level(ThreadLevel::Single),
                ThreadLevel::Single
            );
            let funneled = UcxTransport::new_with_thread_level(1, ThreadLevel::Funneled)
                .expect("funneled worker");
            assert!(funneled.uses_st_worker());
            assert_eq!(granted_mode(&funneled), ucx_sys::ThreadMode::Single);
        }
    }

    fn granted_mode(transport: &UcxTransport) -> ucx_sys::ThreadMode {
        transport
            .with_worker(|worker| {
                worker
                    .query(ucx_sys::worker::WorkerAttrFields::THREAD_MODE)
                    .map_err(Error::from)
            })
            .expect("thread-mode query")
            .thread_mode
            .expect("THREAD_MODE was requested in the query mask")
    }

    /// Test scaffolding: a fully-addressed loopback peer — the endpoint
    /// addressed to this worker, with a locally-registered target the
    /// transport's own registration path owns.
    ///
    /// Declaration order is the teardown order: `peer` (its rkey was
    /// unpacked on the context `transport` owns) drops first, then the
    /// registration and its target, and the transport (context + worker)
    /// last — the same UCX close-order discipline `ShmemState` follows.
    struct Loopback {
        peer: UcxPeerEndpoint,
        #[allow(dead_code)]
        memh: ucx_sys::memh::MemHandle,
        target: Vec<u8>,
        transport: UcxTransport,
    }

    /// Build the loopback pair the transport tests use: a registered 4 KiB
    /// target, its rkey unpacked on a self-endpoint, with the peer's heap
    /// base set to the target's own base (offsets then address the target
    /// directly, as the hot path's `heap_base + offset` does).
    fn loopback(transport: UcxTransport) -> Loopback {
        let mut target = vec![0_u8; 4096];
        // The owned-registration path `UcxHeap::with_mode`'s Private arm
        // uses (an owned `MemHandle`, no borrow of `target` — the struct
        // keeps the registration alive past the registration's target
        // through field order).
        let mut params = ucx_sys::memh::MemMapParamsBuilder::new();
        params
            .address(target.as_mut_ptr() as *mut std::ffi::c_void)
            .length(target.len());
        let (memh, packed_rkey) = transport
            .with_context(|context| {
                let memh =
                    ucx_sys::memh::MemHandle::map(context, &mut params).expect("registered heap");
                let packed_rkey = ucx_sys::memh::pack_rkey(context, &memh)
                    .expect("pack heap rkey")
                    .as_bytes()
                    .to_vec();
                (memh, packed_rkey)
            })
            .expect("context lock");
        let endpoint = transport.loopback_endpoint().expect("self endpoint");
        let base = target.as_ptr() as u64;
        let peer = UcxPeerEndpoint::new(endpoint, &packed_rkey, base, None).expect("loopback peer");
        Loopback {
            transport,
            memh,
            target,
            peer,
        }
    }

    /// Drive an owned RMA request to completion inside a `with_worker`
    /// closure — the test twin of `drive_owned`'s inner loop.
    fn complete_owned<D>(
        worker: &ucx_sys::worker::Worker,
        posted: std::result::Result<
            ucx_sys::Completion<D, ucx_sys::OwningRequest<'_, D>>,
            ucx_sys::Status,
        >,
    ) -> Result<D> {
        let mut request = match posted.map_err(Error::from)? {
            ucx_sys::Completion::Immediate(data) => return Ok(data),
            ucx_sys::Completion::Pending(request) => request,
        };
        loop {
            worker.progress();
            match request.try_complete() {
                Ok(Ok(data)) => return Ok(data),
                Ok(Err(failed)) => return Err(Error::from(failed.status)),
                Err(still) => request = still,
            }
        }
    }

    #[test]
    fn loopback_rma_put_get_roundtrip_uses_real_completion_path() {
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        // NO_IMM_CMPL defers the operation so the test exercises the pending
        // completion path, not UCX's inline short-put fast path.
        let params = RequestParamBuilder::new().no_imm_cmpl().build();
        let source = b"loopback RMA".to_vec();
        let target_addr = lb.target.as_ptr() as u64;

        lb.transport
            .with_worker(|worker| {
                let completion = lb.peer.endpoint.rma_put(
                    worker,
                    source.clone(),
                    target_addr,
                    &lb.peer.rkey,
                    &params,
                );
                complete_owned(worker, completion).map(|_| ())
            })
            .expect("loopback put");
        lb.transport.fence().expect("ordering fence");
        lb.transport
            .with_worker(|worker| {
                let completion = lb.peer.endpoint.rma_put(
                    worker,
                    source.clone(),
                    target_addr,
                    &lb.peer.rkey,
                    &params,
                );
                complete_owned(worker, completion).map(|_| ())
            })
            .expect("second loopback put");
        lb.transport
            .with_worker(|worker| flush_endpoint(&lb.peer.endpoint, worker))
            .expect("endpoint flush");
        let destination = lb
            .transport
            .with_worker(|worker| {
                let completion = lb.peer.endpoint.rma_get(
                    worker,
                    vec![0_u8; source.len()],
                    target_addr,
                    &lb.peer.rkey,
                    &params,
                );
                complete_owned(worker, completion)
            })
            .expect("loopback get");

        assert_eq!(destination, source);
    }

    #[test]
    fn loopback_nb_put_get_roundtrip_completes_via_polling() {
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let source: Vec<u8> = (0..64u8).collect();

        // Post a put window; it must NOT complete the transfer synchronously
        // (the caller is expected to poll).
        let mut put = lb
            .transport
            .put_nb(&lb.peer, source.clone(), SymAddr::heap(0))
            .expect("post nb put");
        // poll() drives progress itself; poll to completion.
        let mut polls = 0;
        while !put.poll().expect("poll nb put") {
            polls += 1;
            assert!(polls < 10_000, "nb put did not complete");
        }
        // poll() stays true after completion.
        assert!(put.poll().expect("re-poll completed put"));

        // A concurrent get window reads the bytes back.
        let mut get = lb
            .transport
            .get_nb(&lb.peer, source.len(), SymAddr::heap(0))
            .expect("post nb get");
        let observed = loop {
            if let Some(bytes) = get.poll().expect("nb get poll") {
                break bytes;
            }
            std::thread::yield_now();
        };
        assert_eq!(observed, source);
    }

    /// The data-segment arm of the addressing contract, in process: a
    /// static registered in place through `register_data` is reachable
    /// through `SymAddr::data` (base + offset with the data rkey), the
    /// heap stays reachable through `SymAddr::heap` on the same endpoint,
    /// and a data address on a peer without a data record is refused.
    /// What this does NOT prove: cross-process reachability (the DVM
    /// tests and the C `static_data` example cover that).
    #[test]
    fn loopback_rma_reaches_a_data_segment_registered_in_place() {
        static mut SEGMENT: [u64; 64] = [0; 64];
        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let heap = transport
            .register_heap(
                4096,
                AllocMode::Private,
                crate::symheap::base_alignment_for(4096),
            )
            .expect("heap registration");
        let base = (&raw mut SEGMENT).cast::<u8>();
        // SAFETY: a static is mapped, writable memory for the whole
        // process, outliving the registration.
        let data = unsafe { transport.register_data(base, std::mem::size_of::<[u64; 64]>()) }
            .expect("data registration");
        assert_eq!(data.local_base(), base as u64);
        let segment = PeerSegment {
            descriptor: data.packed_descriptor(),
            base: data.local_base(),
        };
        let peer = UcxPeerEndpoint::new(
            transport.loopback_endpoint().expect("self endpoint"),
            heap.packed_descriptor(),
            heap.local_base(),
            Some(segment),
        )
        .expect("loopback peer with a data segment");

        let source: Vec<u8> = (1..=32).collect();
        transport
            .put_blocking(&peer, &source, SymAddr::data(64))
            .expect("put into the data segment");
        // SAFETY: the 32 bytes at offset 64 lie inside SEGMENT (512 bytes);
        // the volatile reads observe the transport's write.
        let landed: Vec<u8> = (0..32)
            .map(|i| unsafe { std::ptr::read_volatile(base.add(64 + i)) })
            .collect();
        assert_eq!(landed, source);
        let mut back = vec![0_u8; 32];
        transport
            .get_blocking(&peer, &mut back, SymAddr::data(64))
            .expect("get from the data segment");
        assert_eq!(back, source);
        transport
            .put_blocking(&peer, &[7; 8], SymAddr::heap(0))
            .expect("the heap is still addressed separately");
        let mut heap_back = [0_u8; 8];
        transport
            .get_blocking(&peer, &mut heap_back, SymAddr::heap(0))
            .expect("heap get");
        assert_eq!(heap_back, [7; 8]);

        let heap_only = UcxPeerEndpoint::new(
            transport.loopback_endpoint().expect("self endpoint"),
            heap.packed_descriptor(),
            heap.local_base(),
            None,
        )
        .expect("heap-only loopback peer");
        assert!(matches!(
            transport.put_blocking(&heap_only, &[1], SymAddr::data(0)),
            Err(Error::Usage(_))
        ));
        // Teardown order: peers (rkeys + endpoints), then registrations,
        // then the transport.
        drop(heap_only);
        drop(peer);
        drop(data);
        drop(heap);
    }

    #[test]
    fn nb_requests_short_circuit_empty_transfers() {
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));

        // Empty payload: never posted, already complete.
        let mut put = lb
            .transport
            .put_nb(&lb.peer, Vec::new(), SymAddr::heap(0))
            .expect("empty nb put");
        assert!(put.poll().expect("empty put is complete"));
        // Zero length: never posted, hands back an empty buffer.
        let mut get = lb
            .transport
            .get_nb(&lb.peer, 0, SymAddr::heap(0))
            .expect("zero-length nb get");
        let bytes = loop {
            if let Some(bytes) = get.poll().expect("zero-length get poll") {
                break bytes;
            }
            std::thread::yield_now();
        };
        assert_eq!(bytes, Vec::<u8>::new());
    }

    /// The nbi path (#77) with UCX's default parameters: a handle-less
    /// put from a caller buffer and a handle-less get into one, each
    /// complete after `quiet` (values checked), with nothing left in the
    /// released count afterwards. On the loopback's `self` lane UCX
    /// usually completes both inline, so this proves the values and the
    /// count, not that `quiet` was needed; the next test forces the
    /// in-flight path.
    #[test]
    fn loopback_nbi_put_get_complete_at_quiet() {
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let source: Vec<u8> = (0..96u8).map(|b| b ^ 0x5A).collect();
        // SAFETY: `source` lives, unmodified, past the quiet below.
        unsafe {
            lb.transport
                .put_nbi(&lb.peer, source.as_ptr(), source.len(), SymAddr::heap(128))
        }
        .expect("post nbi put");
        lb.transport.quiet(&[&lb.peer]).expect("quiet");
        assert!(
            lb.target[128..128 + source.len()] == source[..],
            "nbi put after quiet"
        );
        let mut dest = vec![0_u8; source.len()];
        // SAFETY: `dest` is not touched until after the quiet below.
        unsafe {
            lb.transport
                .get_nbi(&lb.peer, dest.as_mut_ptr(), dest.len(), SymAddr::heap(128))
        }
        .expect("post nbi get");
        lb.transport.quiet(&[&lb.peer]).expect("quiet");
        assert!(dest == source, "nbi get after quiet");
        assert_eq!(lb.transport.nbi_released.get(), 0);
    }

    /// `NO_IMM_CMPL` params for the bound tests: every nbi post returns a
    /// live UCX request (the contiguous-bytes datatype is the raw-post
    /// workaround the in-flight drop tests use too).
    fn forced_request_params() -> ucx_sys::RequestParam {
        RequestParamBuilder::new()
            .no_imm_cmpl()
            .datatype(ucx_sys::dt::dt_make_contig(1))
            .build()
    }

    /// One 4-byte word per heap slot, distinct per slot: `NBI_OUTSTANDING_BOUND`
    /// of them fill the 4 KiB loopback target.
    fn bound_values() -> Vec<u32> {
        use crate::transport::NBI_OUTSTANDING_BOUND;
        (0..NBI_OUTSTANDING_BOUND as u32)
            .map(|i| i.wrapping_mul(2_654_435_761))
            .collect()
    }

    /// Count the target words that differ from `values` in `0..n`.
    fn wrong_words(target: &[u8], values: &[u32], n: usize) -> usize {
        target
            .chunks_exact(4)
            .take(n)
            .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
            .zip(values)
            .filter(|(a, b)| a != *b)
            .count()
    }

    /// The released-request bound (#77): with `NO_IMM_CMPL` every nbi post
    /// returns a live UCX request, which `post_nbi` frees at once and
    /// counts. Asserted: after `NBI_OUTSTANDING_BOUND - 1` puts the count
    /// is exactly that (one per released in-flight request, nothing
    /// else kept); the next put, which would reach the bound, drains first
    /// (a worker flush) and then posts — so it succeeds, leaves the count
    /// at 1, and every EARLIER put's bytes are in the target with no
    /// `quiet` called; `quiet` then completes the last put and restarts
    /// the count; a further get is counted again and completed by `quiet`.
    /// What it does NOT show: that the drain is what made the bytes land
    /// (`NO_IMM_CMPL` defers UCX's completion report; the `self` lane may
    /// still copy at post time), nor UCX's internal reuse of the freed
    /// requests (`ucp_request_free` makes that UCX's job). The count
    /// assertions do pin that the drain path ran, without a `quiet`.
    #[test]
    fn loopback_nbi_released_requests_drain_at_the_bound() {
        use crate::transport::NBI_OUTSTANDING_BOUND;
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let params = forced_request_params();
        assert_eq!(NBI_OUTSTANDING_BOUND * 4, lb.target.len());
        let values = bound_values();
        let post = |i: usize| {
            // SAFETY: `values` lives, unmodified, past every completion
            // point below; slot i lies inside the target.
            unsafe {
                lb.transport.post_put_nbi(
                    &lb.peer,
                    values[i..].as_ptr().cast(),
                    4,
                    SymAddr::heap(i * 4),
                    &params,
                )
            }
            .expect("post nbi put")
        };
        for i in 0..NBI_OUTSTANDING_BOUND - 1 {
            post(i);
        }
        assert_eq!(
            lb.transport.nbi_released.get(),
            NBI_OUTSTANDING_BOUND as u64 - 1
        );
        post(NBI_OUTSTANDING_BOUND - 1);
        assert_eq!(
            lb.transport.nbi_released.get(),
            1,
            "the bound drains before the post, which is then counted"
        );
        // The drain completed every earlier put: no quiet has run.
        assert_eq!(
            wrong_words(&lb.target, &values, NBI_OUTSTANDING_BOUND - 1),
            0,
            "puts not complete after the bound drain"
        );
        lb.transport.quiet(&[&lb.peer]).expect("quiet");
        assert_eq!(lb.transport.nbi_released.get(), 0);
        assert_eq!(
            wrong_words(&lb.target, &values, NBI_OUTSTANDING_BOUND),
            0,
            "puts not complete after quiet"
        );

        let mut dest = vec![0_u8; 64];
        // SAFETY: `dest` is not touched until after the quiet below.
        unsafe {
            lb.transport.post_get_nbi(
                &lb.peer,
                dest.as_mut_ptr(),
                dest.len(),
                SymAddr::heap(64),
                &params,
            )
        }
        .expect("post nbi get");
        assert_eq!(lb.transport.nbi_released.get(), 1);
        lb.transport.quiet(&[&lb.peer]).expect("quiet");
        assert_eq!(
            lb.transport.nbi_released.get(),
            0,
            "quiet restarts the count"
        );
        assert!(dest[..] == lb.target[64..128], "nbi get after quiet");
    }

    /// A failing bound drain (#77 review): with the count at
    /// `NBI_OUTSTANDING_BOUND - 1` (forced live requests), a post whose
    /// drain fails (injected through `post_nbi`'s `drain` argument; the
    /// real post closure is the production `post_raw_put` on the
    /// loopback) must return that error WITHOUT posting — the post
    /// closure never runs, so the caller's buffer was never handed to UCX
    /// and may be reused — and leave the count unchanged, so the next
    /// post (the production path, real `flush_worker`) retries the drain:
    /// it succeeds and leaves the count at 1. Fails on the old
    /// post-then-free-then-flush order (the post ran and its request was
    /// already released when the flush error came back, and the retry
    /// did not drain first, leaving the count at 0). What it does NOT
    /// show: a real `ucp_worker_flush_nbx` failure (not injectable on a
    /// healthy loopback).
    #[test]
    fn loopback_nbi_failed_bound_drain_posts_nothing_and_retries() {
        use crate::transport::NBI_OUTSTANDING_BOUND;
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let params = forced_request_params();
        let values = bound_values();
        let post = |i: usize| {
            // SAFETY: `values` lives, unmodified, past the quiet below;
            // slot i lies inside the target.
            unsafe {
                lb.transport.post_put_nbi(
                    &lb.peer,
                    values[i..].as_ptr().cast(),
                    4,
                    SymAddr::heap(i * 4),
                    &params,
                )
            }
            .expect("post nbi put")
        };
        for i in 0..NBI_OUTSTANDING_BOUND - 1 {
            post(i);
        }
        assert_eq!(
            lb.transport.nbi_released.get(),
            NBI_OUTSTANDING_BOUND as u64 - 1
        );

        let last = NBI_OUTSTANDING_BOUND - 1;
        let (address, rkey) =
            UcxTransport::remote(&lb.peer, SymAddr::heap(last * 4)).expect("slot address");
        let posted = std::cell::Cell::new(false);
        let drained = std::cell::Cell::new(false);
        let result = lb.transport.worker.with(|_worker| {
            lb.transport.post_nbi(
                || {
                    drained.set(true);
                    Err(Error::Internal("injected bound-drain failure"))
                },
                || {
                    posted.set(true);
                    let bytes: &[u8] = word_bytes(&values[last]);
                    // SAFETY: `values` outlives the quiet below; the
                    // endpoint and rkey belong to this worker, on its
                    // owning thread.
                    unsafe { post_raw_put(&lb.peer.endpoint, bytes, address, rkey, &params) }
                },
            )
        });
        assert!(drained.get(), "the post that would reach the bound drains");
        assert!(
            matches!(result, Err(Error::Internal("injected bound-drain failure"))),
            "the drain error is returned: {result:?}"
        );
        assert!(!posted.get(), "a failed bound drain must not post");
        assert_eq!(
            lb.transport.nbi_released.get(),
            NBI_OUTSTANDING_BOUND as u64 - 1,
            "a failed drain leaves the count unchanged"
        );

        // The retry runs the real drain first, then posts and counts.
        post(last);
        assert_eq!(
            lb.transport.nbi_released.get(),
            1,
            "the next post retried the drain"
        );
        assert_eq!(
            wrong_words(&lb.target, &values, NBI_OUTSTANDING_BOUND - 1),
            0,
            "the retried drain completed every earlier put"
        );
        lb.transport.quiet(&[&lb.peer]).expect("quiet");
        assert_eq!(wrong_words(&lb.target, &values, NBI_OUTSTANDING_BOUND), 0);
    }

    /// The native-endian bytes of one `u32` (a borrowed view, no copy).
    fn word_bytes(word: &u32) -> &[u8] {
        // SAFETY: a `u32` is 4 initialized bytes with no padding; the
        // slice borrows `word` for its lifetime.
        unsafe { std::slice::from_raw_parts((word as *const u32).cast::<u8>(), 4) }
    }

    /// Dropping an in-flight put request must run the cancel +
    /// bounded-progress fail-safe entirely on the owning thread and still
    /// free the request (not leak it) when the operation completes. This is
    /// the path a panic during a `wait` unwinds into.
    ///
    /// `put_nb` posts with default parameters, which let UCX complete a
    /// small loopback put inline — so the in-flight state is forced the same
    /// way the deferred-completion test above forces it: a raw
    /// `NO_IMM_CMPL` post with the contiguous-bytes datatype workaround
    /// ucx-rs's owned API derives for `NO_IMM_CMPL` posts.
    #[test]
    fn dropping_an_in_flight_nb_put_runs_the_thread_local_fail_safe() {
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let target_addr = lb.target.as_ptr() as u64;
        let source: Vec<u8> = (0..64u8).collect();
        let params = RequestParamBuilder::new()
            .no_imm_cmpl()
            .datatype(ucx_sys::dt::dt_make_contig(1))
            .build();

        // Post on the owning thread through the same raw entry point
        // `put_nb` uses, with the forced-deferred parameters, and wrap the
        // handle in the same op type `put_nb` returns.
        let request = lb
            .transport
            .with_worker(|_worker| {
                // SAFETY: this runs on the owning thread (single-thread
                // contract), `source` is owned below at a stable heap
                // address, and the endpoint/rkey belong to this worker.
                unsafe {
                    post_raw_put(
                        &lb.peer.endpoint,
                        &source,
                        target_addr,
                        &lb.peer.rkey,
                        &params,
                    )
                }
            })
            .expect("post deferred nb put");
        assert!(request.is_some(), "NO_IMM_CMPL put must still be in flight");
        let mut put = UcxPutOp {
            request,
            buffer: source.clone(),
            worker: lb.transport.worker.clone(),
        };

        // Drop in flight: the fail-safe cancels and drives the worker until
        // the request completes (RMA requests ignore cancel and complete
        // normally), then frees the request and drops the buffer.
        put.abandon();

        // The request was really freed (not leaked): the endpoint still
        // flushes cleanly and the dropped put's bytes are visible locally.
        lb.transport
            .with_worker(|worker| flush_endpoint(&lb.peer.endpoint, worker))
            .expect("endpoint flush after in-flight drop");
        assert_eq!(&lb.target[..source.len()], &source[..]);
    }

    /// Pins the backend's own 64-bit AMO surface (strict swap/add/xor/
    /// and/or/cswap, then the fetch family, each value checked) over a
    /// locally registered target through the loopback (self) endpoint —
    /// the same endpoint kind a self-targeted SHMEM AMO uses (#72). The
    /// UCX `self` transport serves 4- and 8-byte atomics on its
    /// `self/memory` lane (`UCX_PROTO_INFO=y`), so this runs in
    /// plain `cargo test --lib`: verified against UCX 1.20.1 (Beast) and
    /// Ubuntu 24.04's libucx 1.16.0 (what CI links) with CI's
    /// `UCX_TLS=self,sm,tcp`. It does NOT cover the public `atomic_*`
    /// wrappers, the 32-bit lane or cross-PE AMOs; those are the DVM
    /// tests in `crate::rma` (`dvm_amo_contention_every_pe_including_owner`
    /// and its siblings), which CI skips.
    #[test]
    fn loopback_integer_atomics_use_real_completion_and_fetch_replies() {
        let transport = UcxTransport::new(1).expect("UCX transport");
        let mut target = vec![0_u64; 1];
        // SAFETY: u64 has no invalid bit patterns and the slice covers exactly
        // the initialized allocation for the duration of the registered handle.
        let target_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                target.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(target.as_slice()),
            )
        };
        let (_memh, packed) = transport
            .with_context(|context| {
                let memh = ucx_sys::memh::MemHandle::map_slice(context, target_bytes, 0)
                    .expect("registered atomic target");
                let packed = ucx_sys::memh::pack_rkey(context, memh.mem_handle())
                    .expect("packed target rkey")
                    .as_bytes()
                    .to_vec();
                (memh, packed)
            })
            .expect("context lock");
        let endpoint = transport.loopback_endpoint().expect("loopback endpoint");
        let rkey = ucx_sys::rma::RemoteKey::unpack(&endpoint, &packed).expect("unpacked rkey");
        let params = RequestParamBuilder::new().build();
        let address = target.as_ptr() as u64;

        transport.with_worker(|worker| {
            let completion = endpoint
                .amo_swap64(worker, 10, address, &rkey, &params)
                .expect("swap");
            complete_amo(worker, completion).expect("swap completion");
        });
        transport.with_worker(|worker| {
            let completion = endpoint
                .amo_add64(worker, 5, address, &rkey, &params)
                .expect("add");
            complete_amo(worker, completion).expect("add completion");
        });
        transport.with_worker(|worker| {
            let completion = endpoint
                .amo_xor64(worker, 0b11, address, &rkey, &params)
                .expect("xor");
            complete_amo(worker, completion).expect("xor completion");
        });
        transport.with_worker(|worker| {
            let completion = endpoint
                .amo_and64(worker, !0b10, address, &rkey, &params)
                .expect("and");
            complete_amo(worker, completion).expect("and completion");
        });
        transport.with_worker(|worker| {
            let completion = endpoint
                .amo_or64(worker, 0b100, address, &rkey, &params)
                .expect("or");
            complete_amo(worker, completion).expect("or completion");
        });
        transport.with_worker(|worker| {
            let completion = endpoint
                .amo_cswap64(worker, 12, 20, address, &rkey, &params)
                .expect("compare-and-swap");
            complete_amo(worker, completion).expect("compare-and-swap completion");
        });
        assert_eq!(target[0], 20);

        let old = transport.with_worker(|worker| {
            let completion = endpoint
                .amo_fadd64(worker, 2, address, &rkey)
                .expect("fetch-add");
            complete_fetch(worker, completion).expect("fetch-add completion")
        });
        assert_eq!(old, 20);
        assert_eq!(target[0], 22);

        let old = transport.with_worker(|worker| {
            let completion = endpoint
                .amo_fxor64(worker, 0b11, address, &rkey)
                .expect("fetch-xor");
            complete_fetch(worker, completion).expect("fetch-xor completion")
        });
        assert_eq!(old, 22);
        assert_eq!(target[0], 21);

        let old = transport.with_worker(|worker| {
            let completion = endpoint
                .amo_fswap64(worker, 7, address, &rkey)
                .expect("fetch-swap");
            complete_fetch(worker, completion).expect("fetch-swap completion")
        });
        assert_eq!(old, 21);
        assert_eq!(target[0], 7);

        let old = transport.with_worker(|worker| {
            let completion = endpoint
                .amo_fcswap64(worker, 7, 9, address, &rkey)
                .expect("fetch-compare-and-swap");
            complete_fetch(worker, completion).expect("fetch-compare-and-swap completion")
        });
        assert_eq!(old, 7);
        assert_eq!(target[0], 9);
    }

    /// Progress a pending (or inline-completed) AMO request of worker A
    /// to completion while ALSO progressing transport B's worker — the
    /// two-worker test's drain, bounded so a regression fails instead of
    /// hanging.
    fn drive_both(
        worker_a: &ucx_sys::worker::Worker,
        b: &UcxTransport,
        completion: ucx_sys::rma::AmoCompletion<'_>,
    ) {
        let Completion::Pending(mut request) = completion else {
            return;
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            worker_a.progress();
            b.with_worker(|worker_b| worker_b.progress());
            match request.try_complete() {
                Ok(Ok(())) => return,
                Ok(Err(status)) => panic!("A's AMO completed in error: {status:?}"),
                Err(still) => request = still,
            }
            assert!(
                std::time::Instant::now() < deadline,
                "A's AMO did not complete with both workers progressing"
            );
        }
    }

    /// One blocking backend call per case, on the loopback endpoint `p`
    /// of transport `t` (RMA/AMO on heap words 1-2): the set of calls #102
    /// requires to make a worker progress round even when UCX completes
    /// them inline. Shared by the two tests below so they cover the same
    /// calls.
    type BlockingCase = (
        &'static str,
        fn(&UcxTransport, &UcxPeerEndpoint) -> Result<()>,
    );

    fn blocking_cases() -> [BlockingCase; 9] {
        [
            ("amo", |t, p| {
                t.amo(p, AmoOp::Add, AmoWidth::W64, 0, SymAddr::heap(8))
            }),
            ("amo_post", |t, p| {
                t.amo_post(p, AmoPostOp::Add, AmoWidth::W64, 0, SymAddr::heap(8))
            }),
            ("amo_fetch", |t, p| {
                t.amo_fetch(p, FetchAmoOp::Add, AmoWidth::W64, 0, SymAddr::heap(8))
                    .map(|_| ())
            }),
            ("amo_cswap", |t, p| {
                t.amo_cswap(p, AmoWidth::W64, 0, 0, SymAddr::heap(8))
                    .map(|_| ())
            }),
            ("put_blocking", |t, p| {
                t.put_blocking(p, &[0; 8], SymAddr::heap(16))
            }),
            ("get_blocking", |t, p| {
                t.get_blocking(p, &mut [0; 8], SymAddr::heap(16))
            }),
            ("quiet", |t, p| t.quiet(&[p])),
            ("quiet_ep", |t, p| t.quiet_ep(p)),
            ("fence", |t, _p| t.fence()),
        ]
    }

    /// #102's rule, transport-independently (#94): each blocking call in
    /// [`blocking_cases`] makes at least one worker progress round, counted
    /// by the test-build hook in `progress_round`. Unlike
    /// `immediately_completing_ops_still_progress_the_worker`, which needs
    /// a peer AMO that only the target's progress can apply and SKIPs on a
    /// lane that applies it without (an offload TLS), this cannot be
    /// vacuous: on any transport, removing the round an inline completion
    /// adds (`progress_after_immediate`) leaves an inline-completing call
    /// at zero rounds and fails here. It does NOT show that the round
    /// served a peer (the two-transport test and the C `progress_self_amo`
    /// DVM example do, where the lane allows), and a call that completes
    /// pending passes through its wait loop's rounds.
    #[test]
    fn every_blocking_call_counts_a_progress_round() {
        let lb = loopback(UcxTransport::new(1).expect("UCX transport"));
        for (name, op) in blocking_cases() {
            let before = progress_rounds();
            op(&lb.transport, &lb.peer).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let rounds = progress_rounds() - before;
            assert!(rounds >= 1, "{name}: made no worker progress round (#102)");
        }
    }

    /// #102, in process: every blocking operation this backend completes
    /// INLINE still runs one worker progress round, so a PE whose only
    /// library calls are such operations keeps applying a peer's AMO
    /// that needs its progress.
    ///
    /// Two transports (two UCX contexts/workers) in one process: B owns a
    /// registered target and its self endpoint — the endpoint a
    /// self-targeted SHMEM operation uses (#72) — and A has an endpoint to
    /// B. Per case, A posts a 64-bit add into B's word 0 and progresses
    /// only its OWN worker; B then makes exactly ONE call of the backend
    /// method under test on its self endpoint (RMA/AMO on other words),
    /// and the test asserts A's add is already in B's word: B's call
    /// applied it.
    /// Only then are both workers driven so A's request completes. Cases:
    /// `amo`, `amo_post`, `amo_fetch`, `amo_cswap`, `put_blocking`,
    /// `get_blocking`, `quiet`, `quiet_ep`, and `fence` (an ordering call
    /// with no completion to wait for: its round is unconditional).
    ///
    /// Precondition: A's add must NOT land before B progresses (observed
    /// on Beast, UCX 1.20.1 default `UCX_TLS`: the add lands only inside
    /// one of B's `ucp_worker_progress` rounds). A lane that applies it
    /// without B's progress makes the test vacuous; it then reports SKIP
    /// and asserts nothing. What it does NOT prove: that the B call's
    /// own operation completed inline (on a pending completion the
    /// existing wait loop progresses anyway, and the assertion holds for
    /// that reason), anything about the fence's ordering guarantee, or
    /// anything across processes (the C
    /// `progress_self_amo` DVM example covers that). The
    /// transport-independent check that every such call progresses is
    /// `every_blocking_call_counts_a_progress_round`.
    #[test]
    fn immediately_completing_ops_still_progress_the_worker() {
        let lb = loopback(UcxTransport::new(2).expect("UCX transport B"));
        let a = UcxTransport::new(2).expect("UCX transport A");
        assert_eq!(lb.target.as_ptr() as usize % 8, 0, "AMO target alignment");
        let packed = lb
            .transport
            .with_context(|context| {
                ucx_sys::memh::pack_rkey(context, &lb.memh)
                    .expect("pack B's rkey")
                    .as_bytes()
                    .to_vec()
            })
            .expect("context lock");
        let b_address = RemoteWorkerAddress::new(lb.transport.packed_address.clone());
        let endpoint = a
            .worker
            .create_ep(ep::ParamsBuilder::new().address(&b_address).build())
            .expect("A -> B endpoint");
        let rkey = ucx_sys::rma::RemoteKey::unpack(&endpoint, &packed).expect("B's rkey on A");
        let word = lb.target.as_ptr() as u64;
        // B's word 0 as UCX wrote it (volatile: written behind Rust's back).
        let read_word = || {
            let bytes: [u8; 8] = std::array::from_fn(|i| {
                // SAFETY: bytes 0..8 of the live 4 KiB target.
                unsafe { std::ptr::read_volatile(lb.target.as_ptr().add(i)) }
            });
            u64::from_ne_bytes(bytes)
        };
        let params = RequestParamBuilder::new().build();
        // Wire A <-> B up with both workers progressing: a FETCHING add
        // completes only once B's reply is back at A, so the connection is
        // fully established afterwards (a non-fetching post can complete
        // locally while A still queues it behind the wireup).
        a.with_worker(|worker_a| {
            let mut request = match endpoint
                .amo_fadd64(worker_a, 0, word, &rkey)
                .expect("warm-up post")
            {
                Completion::Immediate(_) => return,
                Completion::Pending(request) => request,
            };
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                worker_a.progress();
                lb.transport.with_worker(|worker_b| worker_b.progress());
                match request.try_complete() {
                    Ok(Ok(_)) => return,
                    Ok(Err(status)) => panic!("warm-up fetch-add failed: {status:?}"),
                    Err(still) => request = still,
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "warm-up fetch-add hung"
                );
            }
        });

        let cases = blocking_cases();
        let mut expected = read_word();
        for (i, (name, op)) in cases.iter().enumerate() {
            let add = 1_u64 << i;
            let (before, after) = a.with_worker(|worker_a| {
                let posted = endpoint
                    .amo_add64(worker_a, add, word, &rkey, &params)
                    .expect("A's add");
                // A's own rounds push the add out of A (they cannot apply
                // it: that needs B's progress, which the precondition
                // below checks).
                for _ in 0..16 {
                    worker_a.progress();
                }
                let before = read_word();
                op(&lb.transport, &lb.peer).unwrap_or_else(|e| panic!("B's {name}: {e:?}"));
                let after = read_word();
                drive_both(worker_a, &lb.transport, posted);
                (before, after)
            });
            if before != expected {
                assert_eq!(i, 0, "{name}: A's add landed before B progressed");
                eprintln!(
                    "SKIP immediately_completing_ops_still_progress_the_worker: A's AMO \
                     landed without B's progress (non-emulated AMO lane); nothing to prove"
                );
                break;
            }
            expected += add;
            assert_eq!(
                after, expected,
                "{name}: B's single call did not apply A's pending add (no progress round)"
            );
            assert_eq!(read_word(), expected, "{name}: word after both drained");
        }
        drop(rkey);
        a.with_worker(
            |worker_a| match endpoint.close(worker_a, ep::CloseMode::Flush) {
                Ok(Completion::Immediate(())) => {}
                Ok(Completion::Pending(mut request)) => loop {
                    worker_a.progress();
                    lb.transport.with_worker(|worker_b| worker_b.progress());
                    match request.try_complete() {
                        Ok(_) => break,
                        Err(still) => request = still,
                    }
                },
                Err(error) => panic!("A -> B endpoint close: {:?}", error.status),
            },
        );
    }

    /// The get-side twin of the in-flight drop test: abandoning an
    /// in-flight get must run the fail-safe on the owning thread and leave
    /// the worker usable afterwards.
    #[test]
    fn dropping_an_in_flight_nb_get_runs_the_thread_local_fail_safe() {
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let target_addr = lb.target.as_ptr() as u64;
        // Seed the target so the in-flight get has real data to read.
        let seed: Vec<u8> = (0..64u8).collect();
        let put_params = RequestParamBuilder::new().build();
        lb.transport
            .with_worker(|worker| {
                let completion = lb.peer.endpoint.rma_put(
                    worker,
                    seed.clone(),
                    target_addr,
                    &lb.peer.rkey,
                    &put_params,
                );
                complete_owned(worker, completion).map(|_| ())
            })
            .expect("seed put");
        let params = RequestParamBuilder::new()
            .no_imm_cmpl()
            .datatype(ucx_sys::dt::dt_make_contig(1))
            .build();

        let mut buffer = vec![0_u8; seed.len()];
        let request = lb
            .transport
            .with_worker(|_worker| {
                // SAFETY: this runs on the owning thread (single-thread
                // contract), `buffer` is owned below at a stable heap
                // address, and the endpoint/rkey belong to this worker.
                unsafe {
                    post_raw_get(
                        &lb.peer.endpoint,
                        &mut buffer,
                        target_addr,
                        &lb.peer.rkey,
                        &params,
                    )
                }
            })
            .expect("post deferred nb get");
        assert!(request.is_some(), "NO_IMM_CMPL get must still be in flight");
        let mut get = UcxGetOp {
            request,
            buffer: Some(buffer),
            worker: lb.transport.worker.clone(),
        };

        get.abandon();

        // The fail-safe completed and freed the request; the worker and
        // endpoint are still usable for new operations.
        lb.transport
            .with_worker(|worker| flush_endpoint(&lb.peer.endpoint, worker))
            .expect("endpoint flush after in-flight drop");
        let mut fresh = lb
            .transport
            .get_nb(&lb.peer, seed.len(), SymAddr::heap(0))
            .expect("fresh nb get after drop");
        let observed = loop {
            if let Some(bytes) = fresh.poll().expect("nb get poll") {
                break bytes;
            }
            std::thread::yield_now();
        };
        assert_eq!(observed, seed);
    }

    /// The bootstrap record a context connects from, for the loopback
    /// target: this transport's own (default-worker) address and the
    /// target's rkey. A context endpoint built from it runs from the
    /// context's worker to THIS transport's default worker, which is
    /// exactly a context endpoint to the calling PE in a job.
    fn loopback_directory(lb: &Loopback) -> Arc<[PeerRecord]> {
        let packed = lb
            .transport
            .with_context(|context| {
                ucx_sys::memh::pack_rkey(context, &lb.memh)
                    .expect("pack loopback rkey")
                    .as_bytes()
                    .to_vec()
            })
            .expect("context lock");
        vec![PeerRecord {
            address: lb.transport.packed_address.clone(),
            heap_descriptor: packed,
            heap_base: lb.target.as_ptr() as u64,
            data: None,
        }]
        .into()
    }

    /// A context's RMA, nbi, AMOs, fence and quiet run on the context's
    /// own worker, through an endpoint created on first touch, and every
    /// blocking call makes a progress round (#102). Destroy succeeds and
    /// the default context still works afterwards.
    ///
    /// What this does not show: that the operations were in flight at
    /// quiet (the loopback lanes complete most of them in-call). The
    /// scoping claims are the tcp DVM tests in `crate::ctx`.
    #[test]
    fn context_rma_amo_fence_quiet_and_destroy_on_its_own_worker() {
        use crate::transport::CtxThreading;
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let ctx = lb
            .transport
            .ctx_create(CtxThreading::Single, loopback_directory(&lb))
            .expect("context worker");
        assert!(ctx.uses_st_worker(), "a Single context is StWorker");
        assert_eq!(ctx.connected_peers(), 0, "no endpoint before first touch");

        let rounds = progress_rounds();
        let bytes = [1_u8, 2, 3, 4, 5, 6, 7, 8];
        lb.transport
            .ctx_put_blocking(&ctx, 0, &bytes, SymAddr::heap(0))
            .expect("context put");
        assert_eq!(ctx.connected_peers(), 1, "first touch creates the endpoint");
        assert!(progress_rounds() > rounds, "a context put makes a round");
        let rounds = progress_rounds();
        lb.transport.ctx_quiet(&ctx).expect("context quiet");
        assert!(progress_rounds() > rounds, "a context quiet makes a round");
        assert_eq!(&lb.target[..8], &bytes);
        let mut back = [0_u8; 8];
        lb.transport
            .ctx_get_blocking(&ctx, 0, &mut back, SymAddr::heap(0))
            .expect("context get");
        assert_eq!(back, bytes);

        let source = [0xA5_u8; 16];
        // SAFETY: `source` outlives the context quiet below.
        unsafe {
            lb.transport
                .ctx_put_nbi(&ctx, 0, source.as_ptr(), 16, SymAddr::heap(64))
        }
        .expect("context nbi put");
        lb.transport.ctx_quiet(&ctx).expect("context quiet");
        assert_eq!(&lb.target[64..80], &source);
        let mut dest = [0_u8; 16];
        // SAFETY: `dest` is untouched until the context quiet below.
        unsafe {
            lb.transport
                .ctx_get_nbi(&ctx, 0, dest.as_mut_ptr(), 16, SymAddr::heap(64))
        }
        .expect("context nbi get");
        lb.transport.ctx_quiet(&ctx).expect("context quiet");
        assert_eq!(dest, source);

        let word = SymAddr::heap(256);
        lb.transport
            .ctx_amo(&ctx, 0, AmoOp::Swap, AmoWidth::W64, 10, word)
            .expect("context swap");
        lb.transport
            .ctx_amo_post(&ctx, 0, AmoPostOp::Add, AmoWidth::W64, 5, word)
            .expect("context posted add");
        lb.transport.ctx_quiet(&ctx).expect("context quiet");
        assert_eq!(
            lb.transport
                .ctx_amo_fetch(&ctx, 0, FetchAmoOp::Add, AmoWidth::W64, 1, word)
                .expect("context fetch-add"),
            15
        );
        assert_eq!(
            lb.transport
                .ctx_amo_cswap(&ctx, 0, AmoWidth::W64, 16, 99, word)
                .expect("context cswap"),
            16
        );
        assert_eq!(
            lb.transport
                .ctx_amo_fetch(
                    &ctx,
                    0,
                    FetchAmoOp::Or,
                    AmoWidth::W32,
                    0x100,
                    SymAddr::heap(512)
                )
                .expect("context 32-bit fetch-or"),
            0
        );
        let rounds = progress_rounds();
        lb.transport.ctx_fence(&ctx).expect("context fence");
        assert!(progress_rounds() > rounds, "a context fence makes a round");
        assert_eq!(
            lb.transport
                .ctx_amo_fetch(&ctx, 0, FetchAmoOp::Add, AmoWidth::W64, 0, word)
                .expect("context fetch"),
            99
        );

        lb.transport.ctx_destroy(ctx).expect("context destroy");
        // The default context is untouched by the context's teardown.
        lb.transport
            .put_blocking(&lb.peer, &[9_u8; 8], SymAddr::heap(0))
            .expect("default put after destroy");
        lb.transport.quiet(&[&lb.peer]).expect("default quiet");
        assert_eq!(&lb.target[..8], &[9_u8; 8]);
    }

    /// A Serialized context is `LockedWorker`; a Single one is
    /// `StWorker`. Each context's nbi count is its own: the default
    /// quiet restarts only the default's count, a context quiet only
    /// that context's (the bound drain of one never runs for another's
    /// posts). A mutant that resets every count in either quiet fails.
    #[test]
    fn context_worker_modes_and_nbi_counts_are_per_context() {
        use crate::transport::CtxThreading;
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let serialized = lb
            .transport
            .ctx_create(CtxThreading::Serialized, loopback_directory(&lb))
            .expect("serialized context");
        let single = lb
            .transport
            .ctx_create(CtxThreading::Single, loopback_directory(&lb))
            .expect("single context");
        assert!(!serialized.uses_st_worker(), "Serialized is LockedWorker");
        assert!(single.uses_st_worker());

        serialized.one().nbi_released.set(5);
        single.one().nbi_released.set(6);
        lb.transport.nbi_released.set(7);
        lb.transport.quiet(&[&lb.peer]).expect("default quiet");
        assert_eq!(lb.transport.nbi_released.get(), 0);
        assert_eq!(serialized.one().nbi_released.get(), 5);
        assert_eq!(single.one().nbi_released.get(), 6);

        lb.transport.nbi_released.set(7);
        lb.transport
            .ctx_quiet(&serialized)
            .expect("serialized quiet");
        assert_eq!(serialized.one().nbi_released.get(), 0);
        assert_eq!(single.one().nbi_released.get(), 6);
        assert_eq!(lb.transport.nbi_released.get(), 7);
        lb.transport.ctx_quiet(&single).expect("single quiet");
        assert_eq!(single.one().nbi_released.get(), 0);
        assert_eq!(lb.transport.nbi_released.get(), 7);
        lb.transport.nbi_released.set(0);

        lb.transport
            .ctx_destroy(serialized)
            .expect("serialized destroy");
        lb.transport.ctx_destroy(single).expect("single destroy");
    }

    /// Slice 21 acceptance: the default context's lock-free worker stays
    /// `!Sync` (and `!Send`), and the default transport and a
    /// [`OneThread`] context stay `!Sync`, so no safe code can share the
    /// FUNNELED path's `Cell` state across threads. Compile-time pins: each
    /// `check` call is ambiguous, and fails to compile, exactly when the
    /// type implements the auto trait.
    #[test]
    fn stworker_and_one_thread_state_stay_unshareable() {
        trait AmbiguousIfSync<A> {
            fn sync_check() {}
        }
        impl<T: ?Sized> AmbiguousIfSync<()> for T {}
        struct IsSync;
        impl<T: ?Sized + Sync> AmbiguousIfSync<IsSync> for T {}
        trait AmbiguousIfSend<A> {
            fn send_check() {}
        }
        impl<T: ?Sized> AmbiguousIfSend<()> for T {}
        struct IsSend;
        impl<T: ?Sized + Send> AmbiguousIfSend<IsSend> for T {}

        <StWorker as AmbiguousIfSync<_>>::sync_check();
        <StWorker as AmbiguousIfSend<_>>::send_check();
        <UcxTransport as AmbiguousIfSync<_>>::sync_check();
        <UcxCtx as AmbiguousIfSync<_>>::sync_check();
        <UcxContext as AmbiguousIfSync<_>>::sync_check();
        <WorkerHandle as AmbiguousIfSync<_>>::sync_check();
        <WorkerHandle as AmbiguousIfSend<_>>::send_check();
    }

    /// Slice 21 acceptance (UCX): two contexts do not share
    /// `nbi_released`. Real released requests (`NO_IMM_CMPL` keeps every
    /// nbi put in flight when its request is freed) are counted on the
    /// context that posted them only; a quiet on the other context, or on
    /// the default context, leaves them counted; the posting context's
    /// own quiet retires them. Run for both state models: the
    /// [`OneThread`] contexts `ctx_create` makes, and a
    /// [`crate::transport::state::Shareable`] one (`AtomicU64` count,
    /// `OnceLock` endpoint slots) over the same code. A mutant that
    /// shares one count, or resets every count in any quiet, fails.
    ///
    /// What it does not show: two threads on one shareable context (see
    /// `multi_context_serves_two_threads_at_once`, which needs a UCX that
    /// grants `ThreadMode::Multi`; `state::tests` hammers the shareable
    /// count itself from eight threads).
    #[test]
    fn two_contexts_do_not_share_nbi_released() {
        use crate::transport::CtxThreading;
        use crate::transport::state::Shareable;
        fn post_in_flight<M: StateModel>(lb: &Loopback, ctx: &UcxCtx<M>, words: &[u32]) {
            let params = forced_request_params();
            for (i, word) in words.iter().enumerate() {
                // SAFETY: `words` outlives the posting context's quiet in
                // the caller; slot i lies inside the 4 KiB target.
                unsafe {
                    ctx.post_put_nbi(
                        &lb.transport,
                        0,
                        std::ptr::from_ref(word).cast(),
                        4,
                        SymAddr::heap(i * 4),
                        &params,
                    )
                }
                .expect("context nbi put");
            }
        }
        fn run<M: StateModel>(lb: &Loopback) {
            let a = UcxCtx::<M>::open(&lb.transport, CtxThreading::Single, loopback_directory(lb))
                .expect("context A");
            let b = UcxCtx::<M>::open(
                &lb.transport,
                CtxThreading::Serialized,
                loopback_directory(lb),
            )
            .expect("context B");
            let words: Vec<u32> = (0..8).map(|i| 0xA000_0000 | i).collect();
            post_in_flight(lb, &a, &words);
            assert_eq!(a.nbi_released.get(), 8, "A counts its own released puts");
            assert_eq!(b.nbi_released.get(), 0, "B does not see A's puts");
            assert_eq!(lb.transport.nbi_released.get(), 0, "nor does the default");
            b.quiet(&lb.transport).expect("quiet B");
            lb.transport.quiet(&[&lb.peer]).expect("default quiet");
            assert_eq!(
                a.nbi_released.get(),
                8,
                "neither B's quiet nor the default's retires A's puts"
            );
            post_in_flight(lb, &b, &words[..3]);
            assert_eq!(b.nbi_released.get(), 3);
            a.quiet(&lb.transport).expect("quiet A");
            assert_eq!(a.nbi_released.get(), 0, "A's quiet retires A's count");
            assert_eq!(b.nbi_released.get(), 3, "and only A's");
            b.quiet(&lb.transport).expect("quiet B");
            assert_eq!(b.nbi_released.get(), 0);
            assert_eq!(wrong_words(&lb.target, &words, 8), 0, "A's puts landed");
            a.destroy(&lb.transport).expect("destroy A");
            b.destroy(&lb.transport).expect("destroy B");
        }
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        run::<OneThread>(&lb);
        run::<Shareable>(&lb);
    }

    /// The shareable state model over the whole UCX context data path,
    /// on one thread: put, get, nbi put/get, strict / posted / fetching
    /// AMOs, cswap, fence and quiet through a `UcxCtx<Shareable>`, with
    /// the values checked, and every wait loop's no-table-lock check
    /// reached. What it does not show: concurrency (see
    /// `two_contexts_do_not_share_nbi_released`).
    #[test]
    fn shareable_context_state_runs_the_data_path() {
        use crate::transport::CtxThreading;
        use crate::transport::state::Shareable;
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let t = &lb.transport;
        let ctx = UcxCtx::<Shareable>::open(t, CtxThreading::Serialized, loopback_directory(&lb))
            .expect("shareable context");
        let checks = crate::transport::state::wait_checks();
        let bytes = [7_u8; 8];
        ctx.put_blocking(t, 0, &bytes, SymAddr::heap(0))
            .expect("put");
        let mut back = [0_u8; 8];
        ctx.get_blocking(t, 0, &mut back, SymAddr::heap(0))
            .expect("get");
        assert_eq!(back, bytes);
        let source = [0x5A_u8; 16];
        // SAFETY: `source` outlives the quiet below.
        unsafe { ctx.put_nbi(t, 0, source.as_ptr(), 16, SymAddr::heap(64)) }.expect("nbi put");
        ctx.quiet(t).expect("quiet");
        assert_eq!(&lb.target[64..80], &source);
        let mut dest = [0_u8; 16];
        // SAFETY: `dest` is untouched until the quiet below.
        unsafe { ctx.get_nbi(t, 0, dest.as_mut_ptr(), 16, SymAddr::heap(64)) }.expect("nbi get");
        ctx.quiet(t).expect("quiet");
        assert_eq!(dest, source);
        let word = SymAddr::heap(256);
        ctx.amo(t, 0, AmoOp::Swap, AmoWidth::W64, 10, word)
            .expect("swap");
        ctx.amo_post(t, 0, AmoPostOp::Add, AmoWidth::W64, 5, word)
            .expect("posted add");
        ctx.fence(t).expect("fence");
        assert_eq!(
            ctx.amo_fetch(t, 0, FetchAmoOp::Add, AmoWidth::W64, 1, word)
                .expect("fetch-add"),
            15
        );
        assert_eq!(
            ctx.amo_cswap(t, 0, AmoWidth::W64, 16, 99, word)
                .expect("cswap"),
            16
        );
        ctx.quiet(t).expect("quiet");
        assert_eq!(ctx.nbi_released.get(), 0);
        assert!(
            crate::transport::state::wait_checks() > checks,
            "the wait loops ran their no-table-lock check"
        );
        ctx.destroy(t).expect("destroy");
    }

    // ── MULTIPLE (slice 25) ─────────────────────────────────────────────

    /// Set to `1` to make the MULTIPLE tests below FAIL instead of skip
    /// when this UCX library does not grant `ThreadMode::Multi` (a UCX
    /// built without `--enable-mt`; Beast's MT build is `~/.local/ucx-mt`).
    /// Not named `UCX_*`: UCX warns about unknown `UCX_*` variables.
    const REQUIRE_MT: &str = "OPENSHMEM_RS_TEST_REQUIRE_MT";

    /// Whether this process's UCX grants `ThreadMode::Multi`, asked
    /// directly (a fresh context and worker), not through the code under
    /// test. With [`REQUIRE_MT`]`=1`, a refusal panics.
    fn ucx_grants_multi(test: &str) -> bool {
        let config = context::Config::read("", "").expect("UCX config");
        let params = context::ParamsBuilder::new()
            .features(context::Flags::Rma)
            .mt_workers_shared(1)
            .build();
        let mut context = Context::new(&config, &params).expect("UCX context");
        let (worker, granted) =
            create_worker(&mut context, ucx_sys::ThreadMode::Multi).expect("probe worker");
        drop(worker);
        let multi = matches!(granted, ucx_sys::ThreadMode::Multi);
        if !multi {
            assert_ne!(
                std::env::var(REQUIRE_MT).as_deref(),
                Ok("1"),
                "{test}: {REQUIRE_MT}=1 but UCX granted {granted:?} for a Multi request \
                 (is LD_LIBRARY_PATH an --enable-mt UCX first?)"
            );
            eprintln!(
                "{test}: UCX granted {granted:?} for a Multi request (built without \
                 --enable-mt); the MULTIPLE-path checks are skipped. Set {REQUIRE_MT}=1 to \
                 make this a failure."
            );
        }
        multi
    }

    /// A MULTIPLE transport on a Multi grant, or `None` (skipped, see
    /// [`ucx_grants_multi`]).
    fn multi_transport(test: &str) -> Option<UcxTransport> {
        if !ucx_grants_multi(test) {
            return None;
        }
        let transport =
            UcxTransport::new_with_thread_level(1, crate::thread::ThreadLevel::Multiple)
                .expect("init_thread(MULTIPLE) transport");
        assert!(
            transport.uses_multi_worker(),
            "{test}: UCX grants Multi, so init_thread(MULTIPLE) must publish MultiWorker"
        );
        Some(transport)
    }

    /// The test-only consumer boundary for MULTIPLE: shares a reference
    /// across scoped threads, as the C API's snapshot pointer does.
    ///
    /// The UCX types are deliberately `!Sync` (the public wrappers must not
    /// license concurrent safe calls). Each use below wraps a transport
    /// whose published handle is [`WorkerHandle::Multi`] (checked before
    /// sharing), endpoints created on that worker, or a context whose
    /// handle is Multi; the MULTI grant and the `Shareable` state are the
    /// soundness argument, exactly as for `crate::init`'s snapshot.
    struct AcrossThreads<'a, T>(&'a T);
    // SAFETY: see the type docs; every wrapped value is entered only
    // through a MULTI-granted worker's handle and atomics, and outlives the
    // scope its threads run in.
    unsafe impl<T> Send for AcrossThreads<'_, T> {}
    // SAFETY: as `Send`.
    unsafe impl<T> Sync for AcrossThreads<'_, T> {}

    /// Moves a value created on one thread to another (the silent-peer
    /// child's endpoint, closed on a helper thread while the creating
    /// thread progresses the peer). The endpoint lives on a MULTI-granted
    /// worker, which UCX lets any thread use; nothing else holds it.
    struct MoveAcross<T>(T);
    // SAFETY: see the type docs.
    unsafe impl<T> Send for MoveAcross<T> {}

    /// Acceptance 1 (UCX half): `init_thread(MULTIPLE)` publishes ucx-rs
    /// `MultiWorker` and provides MULTIPLE when UCX grants
    /// `ThreadMode::Multi`; when it does not (non-MT UCX) the same request
    /// publishes `LockedWorker` and provides SERIALIZED, never MULTIPLE.
    /// A SERIALIZED request never gets the Multi handle or MULTIPLE, MT or
    /// not (a mutex is not MULTIPLE), and `shmem_init` stays `StWorker`
    /// (without `progress-thread`; with it, the Serialized `LockedWorker`).
    ///
    /// Red on main: there `init_thread(MULTIPLE)` provides SERIALIZED
    /// whatever UCX grants. Run with `OPENSHMEM_RS_TEST_REQUIRE_MT=1` and
    /// an MT UCX first in `LD_LIBRARY_PATH` to make the Multi rows binding.
    #[test]
    fn multiple_request_publishes_multiworker_when_ucx_grants_multi() {
        use crate::thread::ThreadLevel;
        let multi =
            ucx_grants_multi("multiple_request_publishes_multiworker_when_ucx_grants_multi");
        let multiple = UcxTransport::new_with_thread_level(1, ThreadLevel::Multiple)
            .expect("init_thread(MULTIPLE) transport");
        if multi {
            assert!(
                multiple.uses_multi_worker(),
                "a Multi grant publishes MultiWorker"
            );
            assert!(!multiple.uses_st_worker());
            assert_eq!(granted_mode(&multiple), ucx_sys::ThreadMode::Multi);
            assert_eq!(
                multiple.provided_thread_level(ThreadLevel::Multiple),
                ThreadLevel::Multiple
            );
            // The same transport answers a lower request with that level.
            assert_eq!(
                multiple.provided_thread_level(ThreadLevel::Serialized),
                ThreadLevel::Serialized
            );
        } else {
            assert!(!multiple.uses_multi_worker());
            assert!(
                !multiple.uses_st_worker(),
                "the fallback is the Serialized LockedWorker"
            );
            assert_eq!(granted_mode(&multiple), ucx_sys::ThreadMode::Serialized);
            assert_eq!(
                multiple.provided_thread_level(ThreadLevel::Multiple),
                ThreadLevel::Serialized
            );
        }
        let serialized = UcxTransport::new_with_thread_level(1, ThreadLevel::Serialized)
            .expect("init_thread(SERIALIZED) transport");
        assert!(
            !serialized.uses_multi_worker(),
            "SERIALIZED is never the Multi handle"
        );
        assert_eq!(
            serialized.provided_thread_level(ThreadLevel::Multiple),
            ThreadLevel::Serialized,
            "a locked worker's ceiling stops at SERIALIZED"
        );
        let funneled = UcxTransport::new(1).expect("shmem_init transport");
        assert!(!funneled.uses_multi_worker());
        #[cfg(not(feature = "progress-thread"))]
        assert!(funneled.uses_st_worker(), "shmem_init publishes StWorker");
        assert_eq!(
            funneled.provided_thread_level(ThreadLevel::Funneled),
            ThreadLevel::Funneled
        );
    }

    /// Two threads at once on the MULTIPLE default context (loopback):
    /// strict, fetching and posted AMOs, blocking and nbi puts, gets,
    /// quiet and fence, interleaved on both threads with no lock. Every
    /// fetch-add is counted once, every word lands, and the released-nbi
    /// accounting is the Shareable count's alone (the one-thread `Cell`
    /// is never touched on the Multi handle). Then a shareable context
    /// (Multi worker, Shareable state) entered by both threads at once,
    /// first touch included, and a PRIVATE context per thread (`StWorker`,
    /// created, used and destroyed on its thread, its waits progressing
    /// the Multi default worker).
    ///
    /// What it does not show: that a blocked wait does not stop the other
    /// thread (loopback completes in-call; see
    /// `multi_quiet_blocked_on_a_silent_peer_does_not_stop_another_thread`).
    #[test]
    fn multi_context_serves_two_threads_at_once() {
        use crate::transport::CtxThreading;
        const ROUNDS: usize = 500;
        let Some(transport) = multi_transport("multi_context_serves_two_threads_at_once") else {
            return;
        };
        let lb = loopback(transport);
        let counter = SymAddr::heap(2048);
        let shared = AcrossThreads(&lb);
        std::thread::scope(|scope| {
            for thread in 0..2_u8 {
                let shared = &shared;
                scope.spawn(move || {
                    let lb = shared.0;
                    let t = &lb.transport;
                    let slot = 256 * thread as usize;
                    let source = [thread + 1; 64];
                    for round in 0..ROUNDS {
                        t.amo_fetch(&lb.peer, FetchAmoOp::Add, AmoWidth::W64, 1, counter)
                            .expect("fetch-add");
                        t.amo_post(&lb.peer, AmoPostOp::Add, AmoWidth::W64, 1, counter)
                            .expect("posted add");
                        t.put_blocking(&lb.peer, &[thread + 1; 8], SymAddr::heap(slot))
                            .expect("put");
                        // SAFETY: `source` lives, unmodified, past the
                        // quiet right below.
                        unsafe {
                            t.put_nbi(&lb.peer, source.as_ptr(), 64, SymAddr::heap(slot + 64))
                        }
                        .expect("nbi put");
                        if round % 16 == 0 {
                            t.fence().expect("fence");
                        }
                        t.quiet(&[&lb.peer]).expect("quiet");
                        let mut back = [0_u8; 8];
                        t.get_blocking(&lb.peer, &mut back, SymAddr::heap(slot))
                            .expect("get");
                        assert_eq!(back, [thread + 1; 8]);
                    }
                });
            }
        });
        lb.transport.quiet(&[&lb.peer]).expect("final quiet");
        assert_eq!(
            lb.transport
                .amo_fetch(&lb.peer, FetchAmoOp::Add, AmoWidth::W64, 0, counter)
                .expect("read counter"),
            (4 * ROUNDS) as u64,
            "every add from both threads, counted once"
        );
        for thread in 0..2_usize {
            let slot = 256 * thread;
            assert_eq!(&lb.target[slot..slot + 8], &[thread as u8 + 1; 8]);
            assert_eq!(&lb.target[slot + 64..slot + 128], &[thread as u8 + 1; 64]);
        }
        assert_eq!(
            lb.transport.nbi_released_multi.get(),
            0,
            "quiet retired the Multi count"
        );
        assert_eq!(
            lb.transport.nbi_released.get(),
            0,
            "the Multi handle never touches the one-thread count"
        );

        // A shareable context at MULTIPLE: Multi worker, Shareable state,
        // entered by both threads at once (both race the first touch).
        let shareable = lb
            .transport
            .ctx_create(CtxThreading::Multi, loopback_directory(&lb))
            .expect("shareable context at MULTIPLE");
        assert!(
            shareable.uses_multi_worker(),
            "a shareable context at MULTIPLE is MultiWorker"
        );
        assert!(matches!(shareable, UcxContext::Shareable(_)));
        let ctx_counter = SymAddr::heap(3072);
        let both = AcrossThreads(&(&lb, &shareable));
        std::thread::scope(|scope| {
            for thread in 0..2_u8 {
                let both = &both;
                scope.spawn(move || {
                    let (lb, ctx) = *both.0;
                    let t = &lb.transport;
                    let at = SymAddr::heap(1024 + 64 * thread as usize);
                    for _ in 0..ROUNDS {
                        t.ctx_put_blocking(ctx, 0, &[0xC0 | thread; 8], at)
                            .expect("ctx put");
                        t.ctx_amo_fetch(ctx, 0, FetchAmoOp::Add, AmoWidth::W64, 1, ctx_counter)
                            .expect("ctx fetch-add");
                        t.ctx_quiet(ctx).expect("ctx quiet");
                    }
                    // A PRIVATE context of this thread's own: StWorker,
                    // used and destroyed here.
                    let private = t
                        .ctx_create(CtxThreading::Single, loopback_directory(lb))
                        .expect("private context");
                    assert!(
                        private.uses_st_worker(),
                        "PRIVATE stays StWorker at MULTIPLE"
                    );
                    for _ in 0..ROUNDS {
                        t.ctx_amo_fetch(
                            &private,
                            0,
                            FetchAmoOp::Add,
                            AmoWidth::W64,
                            1,
                            ctx_counter,
                        )
                        .expect("private fetch-add");
                    }
                    t.ctx_quiet(&private).expect("private quiet");
                    t.ctx_destroy(private).expect("private destroy");
                });
            }
        });
        assert_eq!(
            shareable.connected_peers(),
            1,
            "one endpoint survived the first-touch race"
        );
        assert_eq!(
            lb.transport
                .ctx_amo_fetch(
                    &shareable,
                    0,
                    FetchAmoOp::Add,
                    AmoWidth::W64,
                    0,
                    ctx_counter
                )
                .expect("read ctx counter"),
            (4 * ROUNDS) as u64
        );
        lb.transport
            .ctx_destroy(shareable)
            .expect("shareable destroy");
        for thread in 0..2_usize {
            let at = 1024 + 64 * thread;
            assert_eq!(&lb.target[at..at + 8], &[0xC0 | thread as u8; 8]);
        }
    }

    /// A shareable context is only ever built Multi on a Multi grant: on
    /// a non-MT UCX the request fails recoverably (`ctx_create`'s nonzero
    /// return), rather than handing several threads a locked or Single
    /// worker. On an MT UCX the same request succeeds (see above).
    #[test]
    fn multi_context_needs_a_multi_grant() {
        use crate::transport::CtxThreading;
        if ucx_grants_multi("multi_context_needs_a_multi_grant") {
            return;
        }
        let lb = loopback(UcxTransport::new(1).expect("UCX RMA context and worker"));
        let refused = lb
            .transport
            .ctx_create(CtxThreading::Multi, loopback_directory(&lb));
        assert!(matches!(refused, Err(Error::Internal(_))), "{refused:?}");
        // The default context is untouched by the refusal.
        lb.transport
            .put_blocking(&lb.peer, &[3_u8; 8], SymAddr::heap(0))
            .expect("default put after the refusal");
        lb.transport.quiet(&[&lb.peer]).expect("quiet");
        assert_eq!(&lb.target[..8], &[3_u8; 8]);
    }

    /// Marks the child run of the silent-peer test.
    const SILENT_PEER_CHILD: &str = "OPENSHMEM_RS_TEST_SILENT_PEER_CHILD";

    /// The progress thread's source at MULTIPLE is the `MultiWorker`
    /// (`MultiWorker::progress`, no crate lock), never a context's worker
    /// and never the Serialized `MtWorker`; at FUNNELED under the feature
    /// it stays the `MtWorker`. The other thread's burst loop is running
    /// (its first burst done) before this thread's loopback puts and
    /// quiets start, and keeps running until they complete.
    ///
    /// `source` is declared after `lb`, so it drops first on every path,
    /// unwinding included: its worker clone must go before the transport
    /// and its UCX context (the order `progress::stop` keeps). With the
    /// opposite declaration order a failed assert destroyed the worker on
    /// a freed context (SIGSEGV in `ucp_worker_destroy`).
    #[cfg(feature = "progress-thread")]
    #[test]
    fn multi_progress_thread_drives_the_multiworker() {
        use crate::progress::{ProgressSource, UcxProgress};
        use std::sync::atomic::{AtomicBool, Ordering};
        let funneled = UcxTransport::new(1).expect("FUNNELED transport");
        assert!(matches!(
            funneled.progress_handle(),
            UcxProgress::Serialized(_)
        ));
        drop(funneled);
        let Some(transport) = multi_transport("multi_progress_thread_drives_the_multiworker")
        else {
            return;
        };
        let lb = loopback(transport);
        let source = lb.transport.progress_handle();
        assert!(matches!(source, UcxProgress::Multi(_)), "{source:?}");
        let stop = AtomicBool::new(false);
        let running = AtomicBool::new(false);
        let bursts = std::thread::scope(|scope| {
            let progress = scope.spawn(|| {
                let mut bursts = 0_u64;
                loop {
                    source.progress_burst();
                    bursts += 1;
                    running.store(true, Ordering::SeqCst);
                    if stop.load(Ordering::SeqCst) {
                        break bursts;
                    }
                }
            });
            // Under load the spawned thread may not have run yet; the puts
            // below must overlap its loop, not precede it.
            while !running.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            for round in 0..200_u8 {
                lb.transport
                    .put_blocking(&lb.peer, &[round; 8], SymAddr::heap(0))
                    .expect("put while the progress source runs");
                lb.transport.quiet(&[&lb.peer]).expect("quiet");
            }
            stop.store(true, Ordering::SeqCst);
            progress.join().expect("progress source thread")
        });
        assert!(bursts > 0);
        assert_eq!(&lb.target[..8], &[199_u8; 8]);
        drop(source);
        drop(lb);
    }

    /// Acceptance 2 at the transport layer (`threads_intro.tex` item 3):
    /// on the MULTIPLE default context, a thread blocked in `quiet` on an
    /// endpoint to a peer that is not progressing does not stop another
    /// thread's put, get, fetching AMO and quiet on another endpoint of
    /// the same worker. Runs in a child process with `UCX_TLS=tcp` (the
    /// put to the silent peer and its wireup need the peer to answer; on
    /// shared memory the quiet would not block at all).
    ///
    /// The silent peer is a second, FUNNELED transport in the child,
    /// progressed only when the test says so: after the other thread's
    /// work completed, it is progressed until the blocked quiet returns.
    /// A crate lock held across the quiet's wait (the `LockedWorker`
    /// shape, `MtWorker::with_worker`), or UCX's blocking flush, leaves
    /// the other thread stuck until the peer is progressed; the child
    /// reports that as a failure after 20 s instead of hanging.
    ///
    /// Red on main: no Multi handle exists, so `init_thread(MULTIPLE)`
    /// publishes the locked worker and the other thread blocks.
    #[test]
    fn multi_quiet_blocked_on_a_silent_peer_does_not_stop_another_thread() {
        if !ucx_grants_multi("multi_quiet_blocked_on_a_silent_peer_does_not_stop_another_thread") {
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
                "transport::ucx::tests::multi_silent_peer_child",
            ])
            .env(SILENT_PEER_CHILD, "1")
            .env("UCX_TLS", "tcp")
            .output()
            .expect("spawn the silent-peer child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("silent-peer-child: done"),
            "silent-peer child failed or did not run:\n{stdout}\n{stderr}"
        );
    }

    /// The child of the silent-peer test (see there).
    #[test]
    #[ignore = "spawned in a fresh process (UCX_TLS=tcp) by the silent-peer test"]
    fn multi_silent_peer_child() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;
        use std::time::{Duration, Instant};
        if std::env::var_os(SILENT_PEER_CHILD).is_none() {
            return;
        }
        let Some(transport) = multi_transport("multi_silent_peer_child") else {
            panic!("the parent checked the Multi grant");
        };
        let lb = loopback(transport);
        // The silent peer: its own UCX context and Single worker, on this
        // thread, progressed only below.
        let peer = UcxTransport::new(1).expect("silent peer transport");
        let mut peer_target = vec![0_u8; 64];
        let mut params = ucx_sys::memh::MemMapParamsBuilder::new();
        params
            .address(peer_target.as_mut_ptr().cast())
            .length(peer_target.len());
        let (peer_memh, peer_rkey) = peer
            .with_context(|context| {
                let memh = ucx_sys::memh::MemHandle::map(context, &mut params).expect("map");
                let rkey = ucx_sys::memh::pack_rkey(context, &memh)
                    .expect("pack")
                    .as_bytes()
                    .to_vec();
                (memh, rkey)
            })
            .expect("peer context");
        let to_peer = lb
            .transport
            .create_endpoint(
                peer.packed_address().expect("peer address"),
                &peer_rkey,
                peer_target.as_ptr() as u64,
                None,
            )
            .expect("endpoint to the silent peer");

        let payload = *b"to-peer!";
        let in_wait = AtomicBool::new(false);
        let a_done = AtomicBool::new(false);
        let (b_tx, b_rx) = mpsc::channel::<std::result::Result<bool, String>>();
        let shared = AcrossThreads(&(&lb, &to_peer));
        let mut b_outcome = None;
        let mut peer_rounds = 0_u64;
        std::thread::scope(|scope| {
            let a = {
                let shared = &shared;
                let (in_wait, a_done) = (&in_wait, &a_done);
                scope.spawn(move || {
                    let (lb, to_peer) = *shared.0;
                    // SAFETY: `payload` outlives this thread's quiet.
                    unsafe {
                        lb.transport.put_nbi(
                            to_peer,
                            payload.as_ptr(),
                            payload.len(),
                            SymAddr::heap(0),
                        )
                    }
                    .expect("nbi put to the silent peer");
                    in_wait.store(true, Ordering::SeqCst);
                    let result = lb.transport.quiet(&[to_peer]);
                    a_done.store(true, Ordering::SeqCst);
                    result
                })
            };
            {
                let shared = &shared;
                let (in_wait, a_done) = (&in_wait, &a_done);
                scope.spawn(move || {
                    let (lb, _) = *shared.0;
                    while !in_wait.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                    // Let thread A settle into its wait loop.
                    std::thread::sleep(Duration::from_millis(100));
                    let t = &lb.transport;
                    let outcome = (|| -> Result<bool> {
                        t.put_blocking(&lb.peer, b"loopback", SymAddr::heap(8))?;
                        t.quiet(&[&lb.peer])?;
                        let mut back = [0_u8; 8];
                        t.get_blocking(&lb.peer, &mut back, SymAddr::heap(8))?;
                        if &back != b"loopback" {
                            return Err(Error::Internal("loopback get returned the wrong bytes"));
                        }
                        t.amo_fetch(
                            &lb.peer,
                            FetchAmoOp::Add,
                            AmoWidth::W64,
                            1,
                            SymAddr::heap(16),
                        )?;
                        Ok(a_done.load(Ordering::SeqCst))
                    })();
                    let _ = b_tx.send(outcome.map_err(|error| error.to_string()));
                });
            }
            match b_rx.recv_timeout(Duration::from_secs(20)) {
                Ok(outcome) => b_outcome = Some(outcome),
                Err(_) => b_outcome = None,
            }
            // Now let the peer answer, until A's quiet returns.
            let deadline = Instant::now() + Duration::from_secs(60);
            while !a_done.load(Ordering::SeqCst) && Instant::now() < deadline {
                peer.with_worker(|worker| {
                    worker.progress();
                });
                peer_rounds += 1;
            }
            assert!(
                a_done.load(Ordering::SeqCst),
                "the quiet to the silent peer did not return after the peer progressed"
            );
            a.join()
                .expect("thread A")
                .expect("quiet to the silent peer");
        });
        match b_outcome {
            None => panic!(
                "the other thread's calls did not finish within 20 s while thread A was blocked \
                 in quiet: a lock is held across the wait"
            ),
            Some(Err(error)) => panic!("the other thread's calls failed: {error}"),
            Some(Ok(a_was_done)) => assert!(
                !a_was_done,
                "thread A's quiet returned before the peer progressed: the test did not block it"
            ),
        }
        assert!(peer_rounds > 0);
        assert_eq!(
            &peer_target[..8],
            &payload,
            "the put to the peer landed after its quiet"
        );
        assert_eq!(&lb.target[8..16], b"loopback");
        // Teardown: close the endpoint to the peer while the peer
        // progresses (a graceful close needs its answer), then drop the
        // peer's registration before its transport.
        let closing = AcrossThreads(&lb);
        let to_peer = MoveAcross(to_peer);
        let closed = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let closer = {
                let (closing, closed) = (&closing, &closed);
                scope.spawn(move || {
                    let to_peer = to_peer;
                    let failures = closing.0.transport.close_peers(vec![to_peer.0]);
                    closed.store(true, Ordering::SeqCst);
                    failures.len()
                })
            };
            while !closed.load(Ordering::SeqCst) {
                peer.with_worker(|worker| {
                    worker.progress();
                });
            }
            assert_eq!(
                closer.join().expect("closer"),
                0,
                "close to the peer failed"
            );
        });
        drop(peer_memh);
        drop(peer);
        println!("silent-peer-child: done");
    }
}
