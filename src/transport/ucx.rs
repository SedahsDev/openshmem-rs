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

use std::cell::Cell;
use std::sync::Arc;

use ucx_sys::context;
use ucx_sys::context::Context;
use ucx_sys::ep;
use ucx_sys::ep::Ep;
use ucx_sys::worker::RemoteWorkerAddress;
use ucx_sys::worker::StWorker;
use ucx_sys::{Completion, RequestParamBuilder};

use crate::addr::{Segment, SymAddr};
use crate::error::{Error, Result};
use crate::symheap::AllocMode;
use crate::transport::{
    AmoOp, AmoPostOp, AmoWidth, FetchAmoOp, HeapSegment, OutstandingRequests, PeerSegment,
    PutOpHandle, Transport, TransportCapabilities, WorkerProgress,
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

/// True when this init must create a Serialized UCX worker.
///
/// `progress-thread` always does: its thread shares the worker, and
/// Serialized mode plus [`LockedWorker`]'s mutex is how those two
/// threads stay non-concurrent inside UCX. Without that feature, only
/// a SERIALIZED or MULTIPLE request does. SINGLE, FUNNELED, and
/// `shmem_init` stay on `ThreadMode::Single`. MULTIPLE is not requested
/// from UCX here (slice 25): a non-MT UCX build grants Single when asked
/// for Multi, and this slice must not advertise MULTIPLE.
fn wants_serialized_worker(requested: crate::thread::ThreadLevel) -> bool {
    if cfg!(feature = "progress-thread") {
        return true;
    }
    matches!(
        requested,
        crate::thread::ThreadLevel::Serialized | crate::thread::ThreadLevel::Multiple
    )
}

/// The UCX mode to request. Never [`ucx_sys::ThreadMode::Multi`].
fn ucx_mode_for(requested: crate::thread::ThreadLevel) -> ucx_sys::ThreadMode {
    if wants_serialized_worker(requested) {
        ucx_sys::ThreadMode::Serialized
    } else {
        ucx_sys::ThreadMode::Single
    }
}

/// The Serialized-mode worker handle.
///
/// Used by `init_thread(SERIALIZED)` / `init_thread(MULTIPLE)` and by
/// every init when `progress-thread` is on. Not cfg-gated: decision D5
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
/// predicted match is the cost of keeping both handles in one type; it is
/// not a lock on the FUNNELED path. [`Self::Serialized`] is
/// [`locked::LockedWorker`]: every `with` closure, including `quiet`'s
/// flush, holds that mutex for the whole closure.
#[derive(Debug, Clone)]
enum WorkerHandle {
    Single(StWorker),
    Serialized(locked::LockedWorker),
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
        }
    }

    fn create_ep(
        &self,
        params: ucx_sys::ep::Params<'_>,
    ) -> std::result::Result<ucx_sys::ep::Ep, ucx_sys::Status> {
        match self {
            Self::Single(worker) => worker.create_ep(params),
            Self::Serialized(worker) => worker.create_ep(params),
        }
    }

    #[cfg(test)]
    fn is_single(&self) -> bool {
        matches!(self, Self::Single(_))
    }

    /// The `Send` clone the progress thread drives. Only a Serialized
    /// handle has one; `progress-thread` init refuses to publish Single.
    #[cfg(feature = "progress-thread")]
    fn progress_handle(&self) -> ucx_sys::worker::MtWorker {
        match self {
            Self::Serialized(worker) => worker.progress_handle(),
            Self::Single(_) => unreachable!(
                "progress-thread init publishes LockedWorker; Single has no progress handle"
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
/// ## SERIALIZED (`init_thread(SERIALIZED)`, and `init_thread(MULTIPLE)` until slice 25)
///
/// The worker is created `ThreadMode::Serialized` and wrapped as
/// [`locked::LockedWorker`]. Any thread may call the library, but not
/// concurrently (`threads_intro.tex`: the program ensures the interfaces
/// are not invoked concurrently; `init` and `finalize` stay on the same
/// thread). Every `with` closure holds the worker mutex for the whole
/// closure, including `quiet`'s flush. That hold is conformant at
/// SERIALIZED and is not dropped here. MULTIPLE is not advertised: a
/// blocking call holding the mutex would stop other threads, which
/// SERIALIZED allows and MULTIPLE does not. If UCX grants only Single,
/// this init provides FUNNELED and publishes `StWorker` instead of
/// claiming a level the grant does not support. A non-MT UCX build
/// grants Serialized when asked; it grants Single when asked for Multi,
/// so this slice never requests Multi.
///
/// The transport stays `!Send + !Sync` on both paths. SERIALIZED's
/// second thread enters through the C API's snapshot pointer, not by
/// moving this value. A Rust `PutmemRequest` is still `!Send`: this
/// slice does not revive cross-thread request testing.
///
/// ## `progress-thread`
///
/// The worker is Serialized internally so the progress thread can share
/// it under the same mutex. The advertised level is not raised:
/// `shmem_init` and `init_thread(SINGLE|FUNNELED)` stay at the level
/// they requested. `init_thread(SERIALIZED)` and `init_thread(MULTIPLE)`
/// provide SERIALIZED, because that is what was asked and the grant
/// supports it. If UCX does not grant Serialized, init fails: the
/// progress thread cannot share a Single worker.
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
/// FUNNELED; any thread, not concurrently, at SERIALIZED).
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
    /// `Serialized` for a Serialized or Multi grant. Never `Multiple`.
    /// `shmem_init` does not load this; [`Self::provided_thread_level`]
    /// is an init-time query.
    worker_ceiling: crate::thread::ThreadLevel,
    #[allow(dead_code)]
    context: Context,
    packed_address: Vec<u8>,
    capabilities: TransportCapabilities,
    /// Teardown ledger for the nb requests this transport posts; see
    /// [`OutstandingRequests`] and [`crate::init::finalize`].
    outstanding: Arc<OutstandingRequests>,
    /// Non-blocking-implicit requests released to UCX while still in
    /// flight since the last completion point (see [`Self::post_nbi`]
    /// and [`crate::transport::NBI_OUTSTANDING_BOUND`]). A `Cell`:
    /// the FUNNELED path touches it only on the init thread. At
    /// SERIALIZED the program's non-concurrent calls are the
    /// happens-before; the progress thread never reads it. Not an
    /// atomic: the FUNNELED path must not gain one.
    nbi_released: Cell<usize>,
}

// Deliberately NO `unsafe impl Send`/`Sync` here. This type is PUBLIC with
// a safe constructor and safe `&self` methods. The Single-mode worker is
// master-thread-only. An `unsafe impl Send` would let safe code move a
// transport to another thread and drop it there, and an `unsafe impl Sync`
// would license concurrent `&self` calls. That is the hole the ucx-rs
// #235 review closed on `StWorker`; a public wrapper must not re-open it.
// SERIALIZED does not change this: a second thread enters through the C
// API's snapshot pointer under the program's non-concurrency promise, not
// by moving this value in safe Rust. The transport stays `!Send + !Sync`.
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

    /// Borrow the UCX context for registration and key packing (used by
    /// the heap registration path and the UCX-specific tests).
    pub fn context(&self) -> &context::Context {
        &self.context
    }

    /// The `Send` worker clone the dedicated progress thread drives
    /// (`progress-thread` builds only; see [`crate::progress`]).
    #[cfg(feature = "progress-thread")]
    pub(crate) fn progress_handle(&self) -> ucx_sys::worker::MtWorker {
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

    /// What `init` hands the progress thread: always the worker clone
    /// (`Some`; UCX has no provider-side progress that would make the
    /// thread redundant). The libfabric backend has the same method.
    #[cfg(feature = "progress-thread")]
    pub(crate) fn progress_source(
        &self,
    ) -> crate::error::Result<Option<ucx_sys::worker::MtWorker>> {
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
        self.worker.with(|worker| {
            let mut request = match post(worker).map_err(Error::from)? {
                Completion::Immediate(data) => {
                    progress_after_immediate(worker);
                    return Ok(data);
                }
                Completion::Pending(request) => request,
            };
            loop {
                progress_round(worker);
                match request.try_complete() {
                    Ok(Ok(data)) => return Ok(data),
                    Ok(Err(failed)) => return Err(Error::from(failed.status)),
                    Err(still) => request = still,
                }
            }
        })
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
        self.worker.with(|worker| {
            // SAFETY: caller contract — `source` is valid for `len` reads
            // and stays valid and unmodified until the next completion
            // point, which is as long as UCX may read it (the put is
            // complete at the flush that point runs). The slice is only
            // the post's view; UCX keeps the raw pointer.
            let bytes = unsafe { std::slice::from_raw_parts(source, len) };
            self.post_nbi(
                || flush_worker(worker),
                // SAFETY: this closure runs inside `worker.with`: on the
                // Single arm only the init thread enters (FUNNELED, no
                // lock); on the Serialized arm the `LockedWorker` mutex is
                // held for the closure. Either way no other thread drives
                // this worker meanwhile. The buffer outlives the operation
                // (above); the endpoint and rkey belong to this worker.
                || unsafe { post_raw_put(&peer.endpoint, bytes, address, rkey, params) },
            )
        })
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
        self.worker.with(|worker| {
            // SAFETY: caller contract — `dest` is valid for `len` writes
            // and untouched by anything else until the next completion
            // point, the latest moment UCX writes it.
            let bytes = unsafe { std::slice::from_raw_parts_mut(dest, len) };
            self.post_nbi(
                || flush_worker(worker),
                // SAFETY: as `post_put_nbi`.
                || unsafe { post_raw_get(&peer.endpoint, bytes, address, rkey, params) },
            )
        })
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
    /// Runs inside the post's `with` closure (one worker touch per post).
    /// Under `progress-thread` that means the bound drain holds the
    /// `LockedWorker` mutex across its flush wait, exactly as `quiet` does:
    /// ucx-rs's flush request borrows the worker for the closure, so the
    /// wait cannot release the lock between rounds.
    fn post_nbi(
        &self,
        drain: impl FnOnce() -> Result<()>,
        post: impl FnOnce() -> Result<Option<ucx_sys::Request>>,
    ) -> Result<()> {
        if self.nbi_released.get() + 1 >= crate::transport::NBI_OUTSTANDING_BOUND {
            drain()?;
            self.nbi_released.set(0);
        }
        if let Some(request) = post()? {
            request.free();
            self.nbi_released.set(self.nbi_released.get() + 1);
        }
        Ok(())
    }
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

/// One `ucp_worker_progress` round on a blocking operation's completion
/// path: the round [`progress_after_immediate`] adds and every round of
/// the completion loops ([`UcxTransport::drive_owned`], [`complete_amo`],
/// [`complete_fetch`], [`flush_endpoint`]).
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

/// Drive a UCX AMO completion to completion: the pending arm's loop
/// progresses before each poll; an inline completion runs one progress
/// round ([`progress_after_immediate`], #102).
fn complete_amo(
    worker: &ucx_sys::worker::Worker,
    completion: ucx_sys::rma::AmoCompletion<'_>,
) -> Result<()> {
    let Completion::Pending(mut request) = completion else {
        progress_after_immediate(worker);
        return Ok(());
    };
    loop {
        progress_round(worker);
        match request.try_complete() {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(status)) => return Err(Error::from(status)),
            Err(still) => request = still,
        }
    }
}

/// Drive a UCX fetch-AMO completion, returning the pre-operation value;
/// an inline completion runs one progress round first
/// ([`progress_after_immediate`], #102).
fn complete_fetch<T: ucx_sys::rma::AmoWord>(
    worker: &ucx_sys::worker::Worker,
    completion: ucx_sys::rma::FetchAmoCompletion<'_, T>,
) -> Result<T> {
    let mut request = match completion {
        Completion::Immediate(old) => {
            progress_after_immediate(worker);
            return Ok(old);
        }
        Completion::Pending(request) => request,
    };
    loop {
        progress_round(worker);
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
/// the path that must stay lock-free. A SERIALIZED/MULTIPLE request that
/// is granted only Single publishes `StWorker` and a FUNNELED ceiling,
/// so init can report the honest lower level instead of failing. The
/// `progress-thread` feature still fails in that case: its thread cannot
/// share a Single worker.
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

    let worker_params = ucx_sys::worker::ParamsBuilder::new()
        .thread_mode(ucx_mode_for(requested))
        .build();
    let worker = context.worker_create(&worker_params).map_err(Error::from)?;
    let packed_address = worker.pack_address().map_err(Error::from)?.to_vec();
    let granted = worker
        .query(ucx_sys::worker::WorkerAttrFields::THREAD_MODE)
        .map_err(Error::from)?
        .thread_mode
        .ok_or(Error::Internal(
            "UCX worker query omitted the granted thread mode",
        ))?;
    let (handle, ceiling) = wrap_granted_worker(worker, requested, granted)?;
    Ok(UcxTransport {
        context,
        worker: handle,
        worker_ceiling: ceiling,
        capabilities: TransportCapabilities {
            rma: true,
            loopback: !packed_address.is_empty(),
        },
        packed_address,
        outstanding: Arc::new(OutstandingRequests::default()),
        nbi_released: Cell::new(0),
    })
}

/// Wrap `worker` in the handle the grant actually supports.
fn wrap_granted_worker(
    worker: ucx_sys::worker::Worker,
    requested: crate::thread::ThreadLevel,
    granted: ucx_sys::ThreadMode,
) -> Result<(WorkerHandle, crate::thread::ThreadLevel)> {
    let want_serialized = wants_serialized_worker(requested);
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
        ucx_sys::ThreadMode::Serialized | ucx_sys::ThreadMode::Multi => {
            if !want_serialized {
                return Err(Error::Internal(
                    "UCX granted a threaded worker for a SINGLE or FUNNELED request; refusing to put a lock on that path",
                ));
            }
            let handle =
                WorkerHandle::Serialized(locked::LockedWorker::new(worker).map_err(Error::from)?);
            // Multi is stronger than Serialized. This slice still does not
            // advertise MULTIPLE (slice 25). The ceiling stops at Serialized.
            Ok((handle, crate::thread::ThreadLevel::Serialized))
        }
        ucx_sys::ThreadMode::Unknown | _ => Err(Error::Internal(
            "UCX worker query returned an unknown thread mode",
        )),
    }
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
        UcxHeap::with_mode(&self.context, size, mode, base_alignment)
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
        let memh =
            ucx_sys::memh::MemHandle::map(&self.context, &mut params).map_err(Error::from)?;
        let packed_rkey = ucx_sys::memh::pack_rkey(&self.context, &memh)
            .map_err(Error::from)?
            .as_bytes()
            .to_vec();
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
        self.worker.with(|worker| {
            let mut progressed = false;
            for peer in eps {
                progressed |= flush_endpoint(&peer.endpoint, worker)?;
            }
            if !progressed {
                progress_after_immediate(worker);
            }
            self.nbi_released.set(0);
            Ok(())
        })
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
        self.worker.with(|worker| {
            worker.fence().map_err(Error::from)?;
            progress_after_immediate(worker);
            Ok(())
        })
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
        let (addr, rkey) = Self::remote(peer, target)?;
        let params = RequestParamBuilder::new().build();
        self.worker.with(|worker| {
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
            complete_amo(worker, completion)
        })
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
        let (addr, rkey) = Self::remote(peer, target)?;
        self.worker.with(|worker| match (op, width) {
            (FetchAmoOp::Add, AmoWidth::W32) => {
                let completion = peer
                    .endpoint
                    .amo_fadd32(worker, operand as u32, addr, rkey)
                    .map_err(Error::from)?;
                Ok(complete_fetch(worker, completion)? as u64)
            }
            (FetchAmoOp::Add, AmoWidth::W64) => {
                let completion = peer
                    .endpoint
                    .amo_fadd64(worker, operand, addr, rkey)
                    .map_err(Error::from)?;
                complete_fetch(worker, completion)
            }
            (FetchAmoOp::Xor, AmoWidth::W32) => {
                let completion = peer
                    .endpoint
                    .amo_fxor32(worker, operand as u32, addr, rkey)
                    .map_err(Error::from)?;
                Ok(complete_fetch(worker, completion)? as u64)
            }
            (FetchAmoOp::Xor, AmoWidth::W64) => {
                let completion = peer
                    .endpoint
                    .amo_fxor64(worker, operand, addr, rkey)
                    .map_err(Error::from)?;
                complete_fetch(worker, completion)
            }
            (FetchAmoOp::Swap, AmoWidth::W32) => {
                let completion = peer
                    .endpoint
                    .amo_fswap32(worker, operand as u32, addr, rkey)
                    .map_err(Error::from)?;
                Ok(complete_fetch(worker, completion)? as u64)
            }
            (FetchAmoOp::Swap, AmoWidth::W64) => {
                let completion = peer
                    .endpoint
                    .amo_fswap64(worker, operand, addr, rkey)
                    .map_err(Error::from)?;
                complete_fetch(worker, completion)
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
                Ok(complete_fetch(worker, completion)? as u64)
            }
            (FetchAmoOp::And, AmoWidth::W64) => {
                let completion = peer
                    .endpoint
                    .amo_fand64(worker, operand, addr, rkey)
                    .map_err(Error::from)?;
                complete_fetch(worker, completion)
            }
            (FetchAmoOp::Or, AmoWidth::W32) => {
                let completion = peer
                    .endpoint
                    .amo_for32(worker, operand as u32, addr, rkey)
                    .map_err(Error::from)?;
                Ok(complete_fetch(worker, completion)? as u64)
            }
            (FetchAmoOp::Or, AmoWidth::W64) => {
                let completion = peer
                    .endpoint
                    .amo_for64(worker, operand, addr, rkey)
                    .map_err(Error::from)?;
                complete_fetch(worker, completion)
            }
        })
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
        let (addr, rkey) = Self::remote(peer, target)?;
        self.worker.with(|worker| match width {
            AmoWidth::W32 => {
                let completion = peer
                    .endpoint
                    .amo_fcswap32(worker, expected as u32, replacement as u32, addr, rkey)
                    .map_err(Error::from)?;
                Ok(complete_fetch(worker, completion)? as u64)
            }
            AmoWidth::W64 => {
                let completion = peer
                    .endpoint
                    .amo_fcswap64(worker, expected, replacement, addr, rkey)
                    .map_err(Error::from)?;
                complete_fetch(worker, completion)
            }
        })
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
        // already held on the Serialized arm) and the worker
        // outlives this request.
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
    let params = RequestParamBuilder::new().build();
    match worker.flush(&params).map_err(Error::from)? {
        Completion::Immediate(()) => Ok(()), // flushed inline
        Completion::Pending(mut request) => loop {
            worker.progress();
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
    let params = RequestParamBuilder::new().build();
    match endpoint.flush(worker, &params).map_err(Error::from)? {
        Completion::Immediate(()) => Ok(false), // flushed inline
        Completion::Pending(mut request) => loop {
            progress_round(worker);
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
    /// SERIALIZED, including when the request was MULTIPLE (not advertised).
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
        // MULTIPLE is not advertised. The same Serialized worker is the
        // honest lower level until slice 25.
        let multiple = UcxTransport::new_with_thread_level(1, ThreadLevel::Multiple)
            .expect("multiple request");
        assert!(!multiple.uses_st_worker());
        assert_eq!(
            multiple.provided_thread_level(ThreadLevel::Multiple),
            ThreadLevel::Serialized
        );
        assert_ne!(
            multiple.provided_thread_level(ThreadLevel::Multiple),
            ThreadLevel::Multiple
        );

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
        let memh = ucx_sys::memh::MemHandle::map(transport.context(), &mut params)
            .expect("registered heap");
        let packed_rkey = ucx_sys::memh::pack_rkey(transport.context(), &memh)
            .expect("pack heap rkey")
            .as_bytes()
            .to_vec();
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
        assert_eq!(lb.transport.nbi_released.get(), NBI_OUTSTANDING_BOUND - 1);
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
        assert_eq!(lb.transport.nbi_released.get(), NBI_OUTSTANDING_BOUND - 1);

        let last = NBI_OUTSTANDING_BOUND - 1;
        let (address, rkey) =
            UcxTransport::remote(&lb.peer, SymAddr::heap(last * 4)).expect("slot address");
        let posted = Cell::new(false);
        let drained = Cell::new(false);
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
            NBI_OUTSTANDING_BOUND - 1,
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
        let memh = ucx_sys::memh::MemHandle::map_slice(transport.context(), target_bytes, 0)
            .expect("registered atomic target");
        let packed = ucx_sys::memh::pack_rkey(transport.context(), memh.mem_handle())
            .expect("packed target rkey")
            .as_bytes()
            .to_vec();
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
        let packed = ucx_sys::memh::pack_rkey(lb.transport.context(), &lb.memh)
            .expect("pack B's rkey")
            .as_bytes()
            .to_vec();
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
}
