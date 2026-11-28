//! UCX transport setup and capability gating.
//!
//! The transport is deliberately gated by UCX context creation with the RMA
//! feature. This asks UCX, rather than parsing `ucx_info -d`, whether the
//! locally configured transports can provide the requested UCP API.
//!
//! UCX transport expectations:
//! - `self`/`cma`/intra-node transports support single-PE loopback.
//! - `tcp` supports zcopy RMA, but does not provide atomics for this phase.
//! - `ib`/`rc` and `rc_verbs` are the production inter-node transports.
//!
//! ## Atomic operations
//!
//! The typed atomic API follows the AMO surface exposed by `ucx-rs`: 32-bit and
//! 64-bit integer families (`u32`/`i32` and `u64`/`i64`) support add, xor,
//! swap, compare-and-swap, and non-fetch and/or. Fetch add, xor, swap, and
//! compare-and-swap are also provided. Signed values preserve their two's-
//! complement bit pattern when converted to the unsigned UCX operation.
//!
//! UCX exposes no 8/16-bit or floating-point AMOs, nor fetch-and/or,
//! increment/decrement, or fetch-only operations. Those operations are
//! deliberately not represented rather than emulated with non-atomic RMA.
//!
//! ## Completion semantics: `atomic_*` vs `atomic_*_post`
//!
//! The `atomic_*` family is the strict surface: every call drives its UCX
//! request to completion before returning. That is over-strict for SHMEM,
//! which only guarantees an AMO is complete at the next `quiet`/`quiet_pe` —
//! and the per-operation spin it costs is real (it is the gap behind this
//! crate's GUPS shootout loss; see the `atomic_*_post` family).
//!
//! The `atomic_*_post` family has the SHMEM semantics: the operation is
//! posted to UCX and the call returns immediately without driving the
//! request. Each posted request is registered in the transport's posted-AMO
//! ledger, which every subsequent post polls (so it stays bounded) and which
//! `quiet`/`quiet_pe`/`finalize` drain to completion. Remote visibility of
//! posted AMOs is guaranteed at `quiet`/`quiet_pe`, exactly as SHMEM
//! specifies. Note that ucx-rs's `ucp_atomic_post`-based `amo_*_post`
//! family (ucx-rs PR #234) does NOT provide this: since UCX 1.13,
//! `ucp_atomic_post` internally waits for local completion, so the true
//! zero-wait surface is the request-returning AMO plus this ledger.
//!
//! Loopback/self transport cannot run UCX atomics; its atomic path uses the
//! active-message interface without an atomic-message handler. Atomic
//! operations therefore require an AMO-capable transport (`ib`/`rc`,
//! `rc_verbs`). Cross-PE atomic tests are DVM-gated.

//!
//! Transport selection and cross-node endpoint exchange are intentionally left
//! to later phases. A successful [`UcxTransport::new`] only claims that UCX
//! accepted the RMA context features on this process.

use ucx_sys::context;
use ucx_sys::context::Context;
use ucx_sys::ep;
use ucx_sys::worker::{MtWorker, RemoteWorkerAddress};
use ucx_sys::{Completion, RequestParamBuilder};

use crate::error::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Outstanding-nb-request ledger, shared between a [`UcxTransport`] and every
/// [`PutmemRequest`]/[`GetmemRequest`] it posted.
///
/// Every request co-owns the transport's UCX worker through an `MtWorker`
/// `Arc` clone, and the LAST clone to drop runs `ucp_worker_destroy` — which
/// must never execute against a context that already went through
/// `ucp_cleanup` (the live-found SEGV: worker destroy queried the freed
/// context's `mm` iface in `uct_mm_iface_query`). Requests register on
/// construction and release on drop, so a zero count proves to `finalize`
/// that no worker clone can outlive the context it tears down.
///
/// The counter is only ever touched through atomics: a request can be
/// dropped from any thread, while `finalize` polls the count after taking
/// the transport out of the lifecycle state.
#[derive(Debug, Default)]
pub(crate) struct OutstandingRequests {
    count: AtomicUsize,
}

/// Posted-AMO ledger high-water mark: once this many posted AMOs are
/// outstanding, the next post blocks draining them instead of queueing.
///
/// This is the bounded-memory half of the post design (the GUPS pattern
/// posts millions of AMOs before a quiet): the ledger is a queue whose
/// front is polled cheaply on every post (a request-status check, no
/// progress), and whose full drain — one worker progress round per pass,
/// repeated until empty — runs when it fills. That is OSHMEM's own shape:
/// a fixed-capacity atomic queue that applies backpressure instead of
/// growing per operation.
pub(crate) const AMO_LEDGER_HIGH_WATER: usize = 1024;

impl OutstandingRequests {
    /// Count one live request.
    pub(crate) fn register(&self) {
        self.count.fetch_add(1, Ordering::SeqCst);
    }

    /// Mark one request dropped. Paired with [`Self::register`] by
    /// construction: both run exactly once per request, so the count never
    /// underflows.
    pub(crate) fn release(&self) {
        let previous = self.count.fetch_sub(1, Ordering::SeqCst);
        debug_assert!(previous > 0, "request release without a register");
    }

    /// Number of live requests.
    pub(crate) fn count(&self) -> usize {
        self.count.load(Ordering::SeqCst)
    }
}

/// The capabilities required by the phase-0 transport bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportCapabilities {
    /// UCP RMA put/get operations are available.
    pub rma: bool,
    /// The worker can be used for single-PE loopback addressing.
    pub loopback: bool,
}

/// An owned UCX context and thread-safe worker for one OpenSHMEM PE.
///
/// ## Field drop order is load-bearing
///
/// Fields drop in declaration order: the `worker` (an `MtWorker`, so only if
/// it holds the LAST `Arc` clone) drops before the `context`. Teardown
/// therefore runs `ucp_worker_destroy` before `ucp_cleanup` — the order UCX
/// requires — and only after [`crate::init::finalize`] has verified through
/// the `OutstandingRequests` ledger that no request still holds a worker
/// clone. Do not reorder these fields.
#[derive(Debug)]
pub struct UcxTransport {
    /// Posted-AMO ledger; see [`atomic_add_post`](crate::rma::atomic_add_post).
    ///
    /// **Declared first so it drops first**: an in-flight entry's `Drop`
    /// fail-safe drives the shared UCX worker, and the field-drop order
    /// guarantee below (worker, then context) must not run while an entry
    /// still needs the context alive. `finalize` drains the ledger to
    /// completion before any teardown, so this ordering is a fail-safe, not
    /// the main path.
    ///
    /// **No mutex**: unlike the nb-RMA request handles, a posted-AMO
    /// ledger entry is never user-held — every access (post register,
    /// front-poll, drain, and the entries' own `Drop` fail-safes) happens
    /// inside a `with_worker` closure, so the UCX worker serialization
    /// lock IS the ledger's lock. That is why the field is a `RefCell`
    /// rather than a `Mutex`: the borrow discipline is enforced by the
    /// worker lock (one borrow at a time, always inside `with_worker`),
    /// and a `RefCell` makes an accidental out-of-lock borrow a panic
    /// instead of silent shared state. The hot path therefore takes ONE
    /// lock per AMO (the worker's), not two.
    posted_amos: std::cell::RefCell<std::collections::VecDeque<AmoPostRequest>>,
    worker: MtWorker,
    #[allow(dead_code)]
    context: Context,
    packed_address: Vec<u8>,
    capabilities: TransportCapabilities,
    /// Teardown ledger for the nb requests this transport posts; see
    /// [`OutstandingRequests`] and [`crate::init::finalize`].
    outstanding: Arc<OutstandingRequests>,
}

// SAFETY: `UcxTransport` is `Sync` for one reason — its `posted_amos`
// `RefCell` is `!Sync` by type, but every borrow of it happens inside a
// `with_worker` closure, and the UCX worker mutex serializes those closures
// (the worker is created in `Serialized` thread mode). Two threads can only
// reach the ledger by first taking the same worker lock, so the dynamic
// borrow can never overlap. The remaining fields are `Send`/`Sync` by
// construction (`MtWorker` and `Context` carry their own audited
// `unsafe impl Send + Sync` in ucx-rs). `Sync` is required because the
// immutable `HotContext` snapshot shares this transport behind an `Arc`
// for lock-free hot-path reads (see `crate::init`).
unsafe impl Sync for UcxTransport {}

impl UcxTransport {
    /// Borrow the UCX context for registration and key packing.
    pub(crate) fn context(&self) -> &context::Context {
        &self.context
    }

    /// Create a context requesting RMA, exported-memory-handle, and 64-bit
    /// AMO support.
    ///
    /// Context creation is the capability gate: UCX returns an error when no
    /// usable transport satisfies the requested feature set. The worker is
    /// serialized by its binding-level mutex so this handle can be retained in
    /// the process-global lifecycle state.
    ///
    /// `Amo64` is required for the `atomic_*`/`atomic_fetch` surface: UCX 1.20
    /// rejects `ucp_atomic_*` calls issued on a context that was not created
    /// with the AMO feature bit, so omitting it would make every typed AMO
    /// fail at runtime even on AMO-capable transports (`ib`/`rc`,
    /// `rc_verbs`).
    pub fn new(estimated_num_eps: usize) -> Result<Self> {
        let features = context::Flags::Tag | context::Flags::Rma | context::Flags::Amo64;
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
            .thread_mode(ucx_sys::ThreadMode::Serialized)
            .build();
        let worker = context.worker_create(&worker_params).map_err(Error::from)?;
        let packed_address = worker.pack_address().map_err(Error::from)?.to_vec();
        let worker = MtWorker::new(worker).map_err(Error::from)?;
        Ok(Self {
            posted_amos: std::cell::RefCell::new(std::collections::VecDeque::new()),
            context,
            worker,
            capabilities: TransportCapabilities {
                rma: true,
                loopback: !packed_address.is_empty(),
            },
            packed_address,
            outstanding: Arc::new(OutstandingRequests::default()),
        })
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

    /// Return the capability decision made during construction.
    pub fn capabilities(&self) -> TransportCapabilities {
        self.capabilities
    }

    /// The transport's outstanding-nb-request ledger.
    ///
    /// [`crate::init::finalize`] waits for this count to reach zero before
    /// dropping the transport (worker, then context), guaranteeing no
    /// request's `MtWorker` clone outlives the UCX context.
    pub(crate) fn outstanding_requests(&self) -> Arc<OutstandingRequests> {
        Arc::clone(&self.outstanding)
    }

    /// Return the packed worker address for a future PMIx exchange.
    pub fn packed_address(&self) -> &[u8] {
        &self.packed_address
    }

    pub(crate) fn create_endpoint(
        &self,
        address: &RemoteWorkerAddress,
    ) -> std::result::Result<ep::Ep, Error> {
        self.worker
            .create_ep(ep::ParamsBuilder::new().address(address).build())
            .map_err(Error::from)
    }

    /// Post an ownership-transferring UCX operation and drive it to completion
    /// while holding the worker serialization lock.
    ///
    /// Current ucx-rs has no single-request wait: an operation hands back a
    /// [`Completion`] whose pending arm owns the data, and the caller
    /// progresses the worker and polls `try_complete`. The closure receives
    /// the locked [`ucx_sys::worker::Worker`] (its borrow is what keeps the
    /// owning request from outliving the worker), so posting and completion
    /// happen inside one `with_worker` critical section. The loop is
    /// unbounded, like the previous `wait_request` retry wrapper: RMA
    /// completion is guaranteed once the peer endpoint is healthy.
    pub(crate) fn drive_owned<D>(
        &self,
        post: impl for<'w> FnOnce(
            &'w ucx_sys::worker::Worker,
        ) -> std::result::Result<
            Completion<D, ucx_sys::OwningRequest<'w, D>>,
            ucx_sys::Status,
        >,
    ) -> Result<D> {
        self.worker.with_worker(|worker| {
            let mut request = match post(worker).map_err(Error::from)? {
                Completion::Immediate(data) => return Ok(data),
                Completion::Pending(request) => request,
            };
            loop {
                worker.progress();
                match request.try_complete() {
                    Ok(Ok(data)) => return Ok(data),
                    Ok(Err(failed)) => return Err(Error::from(failed.status)),
                    Err(still) => request = still,
                }
            }
        })
    }

    /// Borrow the underlying worker while holding its serialization lock.
    pub(crate) fn with_worker<F, T>(&self, operation: F) -> T
    where
        F: FnOnce(&ucx_sys::worker::Worker) -> T,
    {
        self.worker.with_worker(operation)
    }

    /// Clone the thread-safe worker handle.
    ///
    /// An [`MtWorker`] clone co-owns the underlying UCX worker (it is an
    /// `Arc`), so the raw request handles held by
    /// [`PutmemRequest`]/[`GetmemRequest`] keep referring to a live worker
    /// allocation for as long as the requests exist. The handles themselves
    /// are only ever used inside `with_worker` closures on that clone, under
    /// the worker's serialization lock.
    pub(crate) fn clone_worker(&self) -> ucx_sys::worker::MtWorker {
        self.worker.clone()
    }

    /// Post an ownership-transferring non-blocking put on `endpoint`.
    ///
    /// An empty `data` short-circuits to an already-complete request (no UCX
    /// operation is posted), mirroring `putmem`'s empty no-op. The returned
    /// request owns the source buffer until completion; an inline (immediate)
    /// UCX completion is reported as an already-complete request.
    pub(crate) fn put_nb(
        &self,
        endpoint: &ep::Ep,
        rkey: &ucx_sys::rma::RemoteKey,
        data: Vec<u8>,
        address: u64,
    ) -> Result<PutmemRequest> {
        let worker = self.clone_worker();
        let outstanding = self.outstanding_requests();
        if data.is_empty() {
            return Ok(PutmemRequest::new(None, Vec::new(), worker, outstanding));
        }
        let params = RequestParamBuilder::new().build();
        // Post inside the worker lock and keep only the RAW request handle.
        // ucx-rs's `OwningRequest` stores the `&Worker` reborrow of the
        // `with_worker` guard, so it cannot leave this closure soundly (its
        // own compile_fail doctest pins exactly that escape); a request that
        // must survive between polls holds the plain handle instead, and
        // every later touch (poll, progress, cancel, free) runs inside
        // `with_worker` again — see `PutmemRequest`. The closure's `_worker`
        // binding exists to run under the lock, not to be used.
        let request = self.worker.with_worker(|_worker| {
            // SAFETY: this closure runs under the worker lock; `data` is
            // owned below at a stable heap address for as long as the request
            // may be in flight, and `endpoint`/`rkey` belong to this worker.
            unsafe { post_raw_put(endpoint, &data, address, rkey, &params) }
        })?;
        Ok(PutmemRequest::new(request, data, worker, outstanding))
    }

    /// Post an ownership-transferring non-blocking get on `endpoint`.
    ///
    /// A zero `len` short-circuits to an already-complete request holding an
    /// empty buffer, mirroring `getmem`. An inline (immediate) UCX completion
    /// stores the received bytes directly.
    pub(crate) fn get_nb(
        &self,
        endpoint: &ep::Ep,
        rkey: &ucx_sys::rma::RemoteKey,
        len: usize,
        address: u64,
    ) -> Result<GetmemRequest> {
        let worker = self.clone_worker();
        let outstanding = self.outstanding_requests();
        if len == 0 {
            return Ok(GetmemRequest::new(
                None,
                None,
                Some(Vec::new()),
                worker,
                outstanding,
            ));
        }
        let params = RequestParamBuilder::new().build();
        let mut bytes = vec![0_u8; len];
        // As `put_nb`: post under the lock, keep only the raw handle.
        let request = self.worker.with_worker(|_worker| {
            // SAFETY: as the put path — the lock is held, `bytes` is owned
            // below at a stable heap address for the life of the request,
            // and `endpoint`/`rkey` belong to this worker.
            unsafe { post_raw_get(endpoint, &mut bytes, address, rkey, &params) }
        })?;
        let (buffer, data) = if request.is_some() {
            (Some(bytes), None)
        } else {
            (None, Some(bytes))
        };
        Ok(GetmemRequest::new(
            request,
            buffer,
            data,
            worker,
            outstanding,
        ))
    }

    pub(crate) fn fence(&self) -> Result<()> {
        self.worker.fence().map_err(Error::from)
    }

    // ── Posted-AMO ledger ──
    //
    // SHMEM completes AMOs at quiet, not at the operation. `amo_nb` posts the
    // request-returning UCX AMO and registers the raw request in this ledger
    // instead of driving it. The ledger is bounded the same way OSHMEM bounds
    // its atomic queues: every post front-polls the queue (a cheap
    // request-status check per completed head, no progress), and a post that
    // finds the queue at [`AMO_LEDGER_HIGH_WATER`] drains it — one worker
    // progress round per pass until it empties — before queueing more
    // (backpressure, not growth). `drain_amo_ledger` is the full drain used
    // by that backpressure path and by `quiet`/`quiet_pe`/`finalize`. This is
    // the same raw-handle + `with_worker` discipline as `put_nb`/`get_nb`.
    //
    // The ledger has NO mutex of its own: no entry is ever user-held, so
    // every borrow happens inside a `with_worker` closure and the worker
    // serialization lock serializes all of them (see the field docs above).
    // `amo_nb` and the drains consequently take the worker lock ONCE per
    // call — the whole ledger operation, post included, runs inside it.

    /// Front-poll the posted-AMO ledger: free every request that has
    /// completed, draining from the front while the head keeps completing.
    ///
    /// The caller holds the WORKER lock (the ledger has no separate mutex —
    /// all its access is serialized by the worker lock): the status checks
    /// go through `poll_raw` (`ucp_request_check_status`/
    /// `ucp_request_free`), which may only touch the raw handle under the
    /// same lock `PutmemRequest::test`/`Drop` use — `AmoPostRequest`'s
    /// `unsafe impl Send` relies on that discipline.
    ///
    /// This is deliberately NOT a full pass with worker progress: measured
    /// on the 2-PE DVM, a progress round per post cost more than the
    /// per-operation spin this ledger exists to remove (the strict family
    /// completes inline and pays no progress at all). Requests complete in
    /// roughly posting order, so front-polling keeps the amortized cost at
    /// one status check per post; whatever is still in flight waits for the
    /// high-water drain, a `quiet`, or a `finalize` — all of which drive
    /// progress. A failed posted AMO surfaces here and aborts the batch of
    /// already-freed entries; the error is reported to the posting caller.
    fn front_poll_amo_ledger(
        ledger: &mut std::collections::VecDeque<AmoPostRequest>,
    ) -> Result<()> {
        while let Some(front) = ledger.front_mut() {
            match front.poll_locked() {
                Ok(true) => {
                    ledger.pop_front();
                }
                Ok(false) => break,
                Err(error) => {
                    ledger.pop_front();
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Drive posted AMOs to local completion, freeing their requests.
    ///
    /// With `only_pe`, blocks only on entries posted to that PE (a
    /// `quiet_pe` flushed that endpoint, so its requests are complete once
    /// observed). The scoped pass is a MASKED sweep, not a front drain:
    /// after the progress round it polls every entry once, freeing
    /// completed entries wherever they sit and keeping the loop alive
    /// only while an entry for the target PE is still in flight. A
    /// still-pending post to another PE ahead of a completed post to the
    /// target must not make `quiet_pe(X)` wait on it (the front-only
    /// drain coupled them: A posts to B then C, and `quiet_pe(C)` spun
    /// on B's head). Foreign completions are freed opportunistically;
    /// foreign heads never gate the return. The sweep is O(ledger) per
    /// round, but it runs only at `quiet_pe` — a completion point, not
    /// the per-post fast path. With `deadline`, exceeding it while
    /// entries remain returns [`Error::Usage`] with nothing freed beyond
    /// what completed.
    ///
    /// Without `only_pe` (the `quiet`/backpressure/`finalize` path) the
    /// drain is FRONT-ONLY and returns only when the ledger is empty:
    /// each round drives one worker progress pass, then pops completed
    /// entries from the front while the head keeps completing — requests
    /// complete in roughly posting order, so every entry is handled once
    /// (a whole-ledger scan per round would be O(rounds × n) and is
    /// exactly the per-op tax this design removes). `quiet`/`quiet_pe`
    /// call this after their endpoint flush, which has already
    /// completed every outstanding operation remotely — the loop
    /// therefore only observes completions, like `drive_owned`'s
    /// unbounded progress wait. `finalize` calls it with a deadline
    /// before checking the teardown ledger (a posted entry holds a
    /// teardown slot, so an undrained ledger would otherwise look like
    /// a held request). The backpressure drain in [`amo_nb`] uses it
    /// too, when the ledger reaches [`AMO_LEDGER_HIGH_WATER`].
    ///
    /// Lock cost: ONE `with_worker` acquisition for the entire drain —
    /// the ledger is borrowed inside it (no separate ledger mutex), so
    /// unlike the per-round lock pairs the pre-snapshot design paid,
    /// every progress round of a multi-round drain runs under a single
    /// worker-lock hold.
    pub(crate) fn drain_amo_ledger(
        &self,
        only_pe: Option<u32>,
        deadline: Option<std::time::Instant>,
    ) -> Result<()> {
        self.worker.with_worker(|worker| {
            let mut ledger = self.posted_amos.borrow_mut();
            Self::drain_locked(&mut ledger, worker, only_pe, deadline)
        })
    }

    /// [`drain_amo_ledger`]'s inner loop; the caller holds the worker lock
    /// and an exclusively borrowed ledger (both required — the entries'
    /// raw request handles may only be touched under the worker lock).
    fn drain_locked(
        ledger: &mut std::collections::VecDeque<AmoPostRequest>,
        worker: &ucx_sys::worker::Worker,
        only_pe: Option<u32>,
        deadline: Option<std::time::Instant>,
    ) -> Result<()> {
        loop {
            if ledger.is_empty() {
                return Ok(());
            }
            let mut failure = None;
            // Set by the masked sweep: an entry for the quiet target is
            // still in flight, so the scoped drain must keep looping.
            let mut target_pending = false;
            worker.progress();
            match only_pe {
                Some(pe) => {
                    // Masked sweep (quiet_pe): poll every entry once.
                    // Completed entries are freed wherever they sit —
                    // a completed post to the target must be reclaimed
                    // even when a foreign pending entry sits ahead of
                    // it — and only a still-pending entry for `pe`
                    // keeps this drain looping. Entries for other PEs
                    // are NEVER waited on.
                    let mut index = 0;
                    while index < ledger.len() {
                        let own = ledger[index].destination_pe() == pe;
                        match ledger[index].poll_locked() {
                            Ok(true) => {
                                // Free the completed entry in place;
                                // the next entry slides into `index`,
                                // so do not advance.
                                ledger.remove(index);
                            }
                            Ok(false) => {
                                if own {
                                    target_pending = true;
                                }
                                index += 1;
                            }
                            Err(error) => {
                                ledger.remove(index);
                                failure = Some(error);
                                break;
                            }
                        }
                    }
                }
                None => {
                    // Front-drain: pop while the head keeps completing.
                    // This drain returns only when the ledger is
                    // empty, so front-only is correct here.
                    while let Some(front) = ledger.front_mut() {
                        match front.poll_locked() {
                            Ok(true) => {
                                ledger.pop_front();
                            }
                            Ok(false) => break,
                            Err(error) => {
                                ledger.pop_front();
                                failure = Some(error);
                                break;
                            }
                        }
                    }
                }
            }
            if let Some(error) = failure {
                return Err(error);
            }
            if ledger.is_empty() {
                return Ok(());
            }
            if only_pe.is_some() && !target_pending {
                // Scoped exit: every entry for the quiet target has been
                // reclaimed. Other PEs' in-flight heads stay in the ledger
                // for a later post's front-poll, a full `quiet`, or
                // `finalize` — they do not gate `quiet_pe`.
                return Ok(());
            }
            if let Some(deadline) = deadline {
                if std::time::Instant::now() >= deadline {
                    return Err(Error::Usage(
                        "posted atomic operations did not complete before the drain deadline",
                    ));
                }
            }
        }
    }

    /// Number of posted AMOs still holding a request in the ledger
    /// (test observability for the bounded-ledger and `quiet_pe` drains).
    #[cfg(test)]
    pub(crate) fn posted_amo_count(&self) -> usize {
        self.worker.with_worker(|_| self.posted_amos.borrow().len())
    }

    /// Number of ledger entries still outstanding for one destination PE
    /// (test observability for `quiet_pe`'s masked scoped drain).
    #[cfg(test)]
    pub(crate) fn posted_amo_count_for(&self, pe: u32) -> usize {
        self.worker.with_worker(|_| {
            self.posted_amos
                .borrow()
                .iter()
                .filter(|entry| entry.destination_pe() == pe)
                .count()
        })
    }

    /// Post an AMO and return without driving it to completion.
    ///
    /// This is the SHMEM post semantics: the request-returning UCX AMO is
    /// posted under the worker lock, the raw handle is registered in the
    /// posted-AMO ledger (front-polling it, and draining under backpressure
    /// when it is at [`AMO_LEDGER_HIGH_WATER`]), and `Ok(())` returns
    /// immediately. Completion — local, and remotely at the next endpoint
    /// flush — is the caller's `quiet`/`quiet_pe`.
    ///
    /// `reply` is `Some` exactly for the swap family, where UCX requires a
    /// reply buffer (slot 1 of the operand slots, owned by the ledger entry
    /// until completion; for CSWAP it carries the replacement value in).
    /// `dst_pe` records the destination for `quiet_pe`'s scoped drain.
    ///
    /// The whole operation — post, ledger register, front-poll, and the
    /// backpressure drain — runs inside ONE `with_worker` hold: the ledger
    /// is lock-free behind the worker lock (no separate mutex, see the
    /// field docs), so this is one lock acquisition per AMO.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn amo_nb<B: ucx_sys::rma::AmoWord>(
        &self,
        endpoint: &ep::Ep,
        op: ucx_sys::rma::AtomicOp,
        operand: B,
        reply: Option<B>,
        address: u64,
        rkey: &ucx_sys::rma::RemoteKey,
        dst_pe: u32,
    ) -> Result<()> {
        // Heap slots for one AMO: `[0]` operand, `[1]` reply (swap family).
        // `u64` slots are 8-byte aligned, covering both operand widths; the
        // entry owns them until UCX is done reading (and writing) them.
        let mut slots: Box<[u64; 2]> = Box::new([0; 2]);
        // SAFETY: slot 0 is 8-byte aligned and at least `size_of::<B>()`.
        unsafe { (slots.as_mut_ptr() as *mut B).write(operand) };
        // AMOs require an explicit element datatype (contig 4 or 8), unlike
        // the byte transfers `put_nb` posts with a bare parameter. The
        // builder borrows itself through `&mut self`, so build it in steps
        // (the swap family adds the reply buffer after the operand lands).
        let mut params = RequestParamBuilder::new();
        params.datatype(ucx_sys::dt::dt_make_contig(std::mem::size_of::<B>()));
        if let Some(reply) = reply {
            // SAFETY: slot 1 is 8-byte aligned, past slot 0, and at least
            // `size_of::<B>()` bytes.
            let reply_ptr: *mut u64 = unsafe { slots.as_mut_ptr().add(1) };
            unsafe { (reply_ptr as *mut B).write(reply) };
            params.reply_buffer(reply_ptr.cast());
        }
        let params = params.build();
        self.worker.with_worker(|worker| {
            // Post inside the worker lock and keep only the RAW request
            // handle — ucx-rs's `OwningRequest` cannot leave the closure
            // (see `put_nb`).
            // SAFETY: the lock is held; `slots` is owned below at a stable
            // heap address for as long as the request may be in flight, and
            // `endpoint`/`rkey` belong to this worker.
            let request = unsafe { post_raw_amo(endpoint, op, &slots, address, rkey, &params) }?;
            if request.is_none() {
                // UCX completed the AMO inline (local completion): it is
                // done with the slots, the ledger holds nothing, and remote
                // visibility is the endpoint flush in `quiet`.
                return Ok(());
            }
            let entry = AmoPostRequest::new(
                request,
                slots,
                dst_pe,
                self.worker.clone(),
                self.outstanding_requests(),
            );
            let mut ledger = self.posted_amos.borrow_mut();
            let at_high_water = ledger.len() >= AMO_LEDGER_HIGH_WATER;
            // Register the entry BEFORE polling the front: if an older
            // post's failure surfaces below, this just-posted AMO is
            // already ledger-owned — a later post's front-poll, a
            // `quiet`, or `finalize` completes it — instead of being
            // drop-cancelled mid-flight by the error return.
            ledger.push_back(entry);
            // Free what has already completed (cheap front-poll; see
            // `front_poll_amo_ledger`). The status checks run under this
            // same worker-lock hold — `poll_raw` dereferences the raw
            // request handle (`ucp_request_check_status`/
            // `ucp_request_free`), the same operations
            // `PutmemRequest::test`/`Drop` serialize through `with_worker`,
            // and `AmoPostRequest`'s `unsafe impl Send` relies on
            // handle-deref-only-under-that-lock — but still NO progress
            // round: the lock is cheap, the per-post progress call was the
            // measured cost (the 833 vs 400 ns lesson).
            let front_error = Self::front_poll_amo_ledger(&mut ledger).err();
            drop(ledger);
            if let Some(error) = front_error {
                return Err(error);
            }
            if at_high_water {
                // Backpressure: the ledger is full, so this post completes
                // the backlog (progress rounds) before it returns. Bounded
                // memory — exactly the shape of OSHMEM's fixed-capacity
                // atomic queue. The drain runs under THIS lock hold (the
                // ledger cannot be borrowed twice).
                let mut ledger = self.posted_amos.borrow_mut();
                return Self::drain_locked(&mut ledger, worker, None, None);
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_rma_worker_and_loopback_capability() {
        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        assert!(transport.capabilities().rma);
        assert!(transport.capabilities().loopback);
        assert!(!transport.packed_address().is_empty());
    }

    #[test]
    fn loopback_rma_put_get_roundtrip_uses_real_completion_path() {
        use ucx_sys::rma::RemoteKey;

        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let mut target = vec![0_u8; 4096];
        let memh = ucx_sys::memh::MemHandle::map_slice(transport.context(), &mut target, 0)
            .expect("registered heap");
        let packed_rkey = ucx_sys::rma::RemoteKey::pack(transport.context(), memh.mem_handle())
            .expect("pack heap rkey");
        let endpoint = transport.loopback_endpoint().expect("self endpoint");
        let rkey = RemoteKey::unpack(&endpoint, &packed_rkey).expect("own framed rkey");
        // NO_IMM_CMPL defers the operation so the test exercises the pending
        // completion path, not UCX's inline short-put fast path.
        let params = RequestParamBuilder::new().no_imm_cmpl().build();
        let source = b"loopback RMA".to_vec();
        let target_addr = target.as_ptr() as u64;

        transport
            .drive_owned(|worker| {
                endpoint.rma_put(worker, source.clone(), target_addr, &rkey, &params)
            })
            .expect("loopback put");
        transport.fence().expect("ordering fence");
        transport
            .drive_owned(|worker| {
                endpoint.rma_put(worker, source.clone(), target_addr, &rkey, &params)
            })
            .expect("second loopback put");
        transport
            .drive_owned(|worker| endpoint.flush(worker, &params))
            .expect("endpoint flush");
        let destination = transport
            .drive_owned(|worker| {
                endpoint.rma_get(
                    worker,
                    vec![0_u8; source.len()],
                    target_addr,
                    &rkey,
                    &params,
                )
            })
            .expect("loopback get");

        assert_eq!(destination, source);
    }

    #[test]
    fn loopback_nb_put_get_roundtrip_completes_via_polling() {
        use ucx_sys::rma::RemoteKey;

        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let mut target = vec![0_u8; 4096];
        let memh = ucx_sys::memh::MemHandle::map_slice(transport.context(), &mut target, 0)
            .expect("registered heap");
        let packed_rkey = ucx_sys::rma::RemoteKey::pack(transport.context(), memh.mem_handle())
            .expect("pack heap rkey");
        let endpoint = transport.loopback_endpoint().expect("self endpoint");
        let rkey = RemoteKey::unpack(&endpoint, &packed_rkey).expect("own framed rkey");
        let target_addr = target.as_ptr() as u64;
        let source: Vec<u8> = (0..64u8).collect();

        // Post a put window; it must NOT complete the transfer synchronously
        // (the caller is expected to poll).
        let mut put = transport
            .put_nb(&endpoint, &rkey, source.clone(), target_addr)
            .expect("post nb put");
        // test() drives progress itself; poll to completion.
        let mut polls = 0;
        while !put.test().expect("poll nb put") {
            polls += 1;
            assert!(polls < 10_000, "nb put did not complete");
        }
        // test() stays true after completion.
        assert!(put.test().expect("re-poll completed put"));
        put.wait().expect("wait on completed put");

        // A concurrent get window reads the bytes back.
        let mut get = transport
            .get_nb(&endpoint, &rkey, source.len(), target_addr)
            .expect("post nb get");
        let observed = get.wait().expect("nb get completes");
        assert_eq!(observed, source);
        assert!(get.test().expect("poll completed get"));
    }

    #[test]
    fn nb_requests_short_circuit_empty_transfers() {
        use ucx_sys::rma::RemoteKey;

        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let mut target = vec![0_u8; 64];
        let memh = ucx_sys::memh::MemHandle::map_slice(transport.context(), &mut target, 0)
            .expect("registered heap");
        let packed_rkey = ucx_sys::rma::RemoteKey::pack(transport.context(), memh.mem_handle())
            .expect("pack heap rkey");
        let endpoint = transport.loopback_endpoint().expect("self endpoint");
        let rkey = RemoteKey::unpack(&endpoint, &packed_rkey).expect("own framed rkey");

        // Empty payload: already complete, no UCX request posted.
        let mut put = transport
            .put_nb(&endpoint, &rkey, Vec::new(), target.as_ptr() as u64)
            .expect("empty nb put");
        assert!(put.test().expect("empty put is complete"));
        put.wait().expect("empty put wait");

        // Zero length: already complete with an empty buffer.
        let mut get = transport
            .get_nb(&endpoint, &rkey, 0, target.as_ptr() as u64)
            .expect("zero-length nb get");
        assert!(get.test().expect("zero-length get is complete"));
        assert_eq!(get.wait().expect("zero-length get wait"), Vec::<u8>::new());
    }
    /// Dropping an in-flight request must run the cancel + bounded-progress
    /// fail-safe entirely under the worker lock and still free the request
    /// (not leak it) when the operation completes. This is the path a panic
    /// during `wait()` unwinds into.
    ///
    /// `put_nb` posts with default parameters, which let UCX complete a
    /// small loopback put inline — so the in-flight state is forced the same
    /// way the deferred-completion test above forces it: a raw
    /// `NO_IMM_CMPL` post with the contiguous-bytes datatype workaround
    /// ucx-rs's owned API derives for `NO_IMM_CMPL` posts.
    #[test]
    fn dropping_an_in_flight_nb_put_runs_the_locked_fail_safe() {
        use ucx_sys::rma::RemoteKey;

        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let mut target = vec![0_u8; 4096];
        let memh = ucx_sys::memh::MemHandle::map_slice(transport.context(), &mut target, 0)
            .expect("registered heap");
        let packed_rkey = ucx_sys::rma::RemoteKey::pack(transport.context(), memh.mem_handle())
            .expect("pack heap rkey");
        let endpoint = transport.loopback_endpoint().expect("self endpoint");
        let rkey = RemoteKey::unpack(&endpoint, &packed_rkey).expect("own framed rkey");
        let target_addr = target.as_ptr() as u64;
        let source: Vec<u8> = (0..64u8).collect();
        let params = RequestParamBuilder::new()
            .no_imm_cmpl()
            .datatype(ucx_sys::dt::dt_make_contig(1))
            .build();

        // Post under the lock through the same raw entry point `put_nb`
        // uses, with the forced-deferred parameters, and hold the request in
        // flight inside a `PutmemRequest`.
        let request = transport
            .with_worker(|_worker| {
                // SAFETY: the lock is held, `source` is owned below at a
                // stable heap address, and the endpoint/rkey belong to this
                // worker.
                unsafe { post_raw_put(&endpoint, &source, target_addr, &rkey, &params) }
            })
            .expect("post deferred nb put");
        assert!(request.is_some(), "NO_IMM_CMPL put must still be in flight");
        let put = PutmemRequest::new(
            request,
            source.clone(),
            transport.clone_worker(),
            transport.outstanding_requests(),
        );

        // Drop in flight: the fail-safe cancels and drives the worker until
        // the request completes (RMA requests ignore cancel and complete
        // normally), then frees the request and drops the buffer.
        drop(put);

        // The request was really freed (not leaked): the endpoint still
        // flushes cleanly and the dropped put's bytes are visible locally.
        transport
            .drive_owned(|worker| endpoint.flush(worker, &RequestParamBuilder::new().build()))
            .expect("endpoint flush after in-flight drop");
        assert_eq!(&target[..source.len()], &source[..]);
    }

    /// The get-side twin of the in-flight drop test: dropping an in-flight
    /// `GetmemRequest` must run the fail-safe under the lock and leave the
    /// worker usable afterwards.
    #[test]
    fn dropping_an_in_flight_nb_get_runs_the_locked_fail_safe() {
        use ucx_sys::rma::RemoteKey;

        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let mut target = vec![0_u8; 4096];
        let memh = ucx_sys::memh::MemHandle::map_slice(transport.context(), &mut target, 0)
            .expect("registered heap");
        let packed_rkey = ucx_sys::rma::RemoteKey::pack(transport.context(), memh.mem_handle())
            .expect("pack heap rkey");
        let endpoint = transport.loopback_endpoint().expect("self endpoint");
        let rkey = RemoteKey::unpack(&endpoint, &packed_rkey).expect("own framed rkey");
        let target_addr = target.as_ptr() as u64;
        // Seed the target so the in-flight get has real data to read.
        let seed: Vec<u8> = (0..64u8).collect();
        let put_params = RequestParamBuilder::new().build();
        transport
            .drive_owned(|worker| {
                endpoint.rma_put(worker, seed.clone(), target_addr, &rkey, &put_params)
            })
            .expect("seed put");
        let params = RequestParamBuilder::new()
            .no_imm_cmpl()
            .datatype(ucx_sys::dt::dt_make_contig(1))
            .build();

        let mut buffer = vec![0_u8; seed.len()];
        let request = transport
            .with_worker(|_worker| {
                // SAFETY: the lock is held, `buffer` is owned below at a
                // stable heap address, and the endpoint/rkey belong to this
                // worker.
                unsafe { post_raw_get(&endpoint, &mut buffer, target_addr, &rkey, &params) }
            })
            .expect("post deferred nb get");
        assert!(request.is_some(), "NO_IMM_CMPL get must still be in flight");
        let get = GetmemRequest::new(
            request,
            Some(buffer),
            None,
            transport.clone_worker(),
            transport.outstanding_requests(),
        );

        drop(get);

        // The fail-safe completed and freed the request; the worker and
        // endpoint are still usable for new operations.
        transport
            .drive_owned(|worker| endpoint.flush(worker, &RequestParamBuilder::new().build()))
            .expect("endpoint flush after in-flight drop");
        let observed = transport
            .get_nb(&endpoint, &rkey, seed.len(), target_addr)
            .expect("fresh nb get after drop")
            .wait()
            .expect("nb get completes");
        assert_eq!(observed, seed);
    }

    /// Run under a PMIx DVM: posts several concurrent putmem_nb/getmem_nb
    /// windows against a peer's symmetric heap — the concurrency the osu
    /// bandwidth bins measure — and verifies every window completes with the
    /// right bytes.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 PEs"]
    fn dvm_nb_rma_posts_concurrent_windows() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let peer = (pe + 1) % n;
        const WINDOWS: usize = 8;
        const WINDOW_BYTES: usize = 256;

        let ptr = crate::symheap::malloc(WINDOWS * WINDOW_BYTES).expect("symmetric window");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");

        // Post all put windows before completing any of them.
        let mut puts = (0..WINDOWS)
            .map(|window| {
                let payload = vec![window as u8; WINDOW_BYTES];
                crate::rma::putmem_nb(peer, &payload, offset + window * WINDOW_BYTES)
                    .expect("post put window")
            })
            .collect::<Vec<_>>();
        for (window, request) in puts.iter_mut().enumerate() {
            request.wait().expect("put window completes");
            assert_eq!(
                crate::rma::getmem(peer, offset + window * WINDOW_BYTES, WINDOW_BYTES).unwrap(),
                vec![window as u8; WINDOW_BYTES],
                "put window {window} must land in the peer's heap"
            );
        }

        // Post all get windows (reading back the blocks this PE put into the
        // peer's heap; put completion implies remote visibility, so the
        // content is deterministic) before completing any of them.
        let mut gets = (0..WINDOWS)
            .map(|window| {
                crate::rma::getmem_nb(peer, offset + window * WINDOW_BYTES, WINDOW_BYTES)
                    .expect("post get window")
            })
            .collect::<Vec<_>>();
        for (window, request) in gets.iter_mut().enumerate() {
            let observed = request.wait().expect("get window completes");
            assert_eq!(
                observed,
                vec![window as u8; WINDOW_BYTES],
                "get window {window} must read back this PE's put"
            );
        }
        // finalize() requires every nb request to be dropped first: a live
        // request co-owns the UCX worker through its `MtWorker` clone, and
        // finalize tears the transport (worker, then context) down. Dropping
        // these AFTER finalize was the live-found SEGV: the last clone ran
        // `ucp_worker_destroy` against the freed context
        // (`uct_mm_iface_query`).
        drop(puts);
        drop(gets);
        crate::init::finalize().expect("PMIx finalize");
    }

    /// The transport's teardown ledger counts exactly the live nb requests:
    /// every construction path (posted, inline-complete, empty
    /// short-circuit) registers, and every drop path releases. A zero count
    /// is what `finalize` waits on before destroying the UCX context, so a
    /// mis-wired register/release pair fails here instead of racing at
    /// teardown.
    #[test]
    fn nb_requests_register_with_the_teardown_ledger_until_dropped() {
        use ucx_sys::rma::RemoteKey;

        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let mut target = vec![0_u8; 64];
        let memh = ucx_sys::memh::MemHandle::map_slice(transport.context(), &mut target, 0)
            .expect("registered heap");
        let packed_rkey = ucx_sys::rma::RemoteKey::pack(transport.context(), memh.mem_handle())
            .expect("pack heap rkey");
        let endpoint = transport.loopback_endpoint().expect("self endpoint");
        let rkey = RemoteKey::unpack(&endpoint, &packed_rkey).expect("own framed rkey");
        let target_addr = target.as_ptr() as u64;
        let ledger = transport.outstanding_requests();

        assert_eq!(ledger.count(), 0, "no requests are live yet");
        let put = transport
            .put_nb(&endpoint, &rkey, vec![7_u8; 8], target_addr)
            .expect("post nb put");
        assert_eq!(ledger.count(), 1, "a posted put is outstanding");
        let get = transport
            .get_nb(&endpoint, &rkey, 8, target_addr)
            .expect("post nb get");
        assert_eq!(ledger.count(), 2, "a posted get is outstanding");
        // The empty short-circuits register too: they still hold a worker
        // clone for as long as they live.
        let empty_put = transport
            .put_nb(&endpoint, &rkey, Vec::new(), target_addr)
            .expect("empty nb put");
        assert_eq!(ledger.count(), 3, "the empty short-circuit counts");
        drop(empty_put);
        assert_eq!(ledger.count(), 2);
        drop(put);
        drop(get);
        assert_eq!(ledger.count(), 0, "every drop path releases");

        // With the ledger drained, the transport's own scope exit runs the
        // exact teardown finalize performs — the last worker clone (the
        // transport's own) drops before the context. The transport is
        // declared first, so its drop runs after this test's rkey/endpoint
        // locals; dropping it any earlier would destroy the context under
        // the still-registered memory region (the rcache holds it).
    }

    /// #42 second fix round: a completed nb request dropped before
    /// `finalize` must not SEGV. Every request co-owns the UCX worker via an
    /// `MtWorker` clone; `finalize` waits for the teardown ledger to drain
    /// and then destroys worker before context, so a request dropped ahead
    /// of it can no longer run `ucp_worker_destroy` on a freed context (the
    /// live-found SEGV in `uct_mm_iface_query`). Single-rank loopback is
    /// sufficient: the crash was teardown-local, not peer-dependent.
    #[test]
    #[ignore = "requires a PMIx DVM (single-rank loopback is fine)"]
    fn dvm_finalize_after_completed_nb_request_does_not_segv() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let ptr = crate::symheap::malloc(8).expect("symmetric allocation");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        let mut put = crate::rma::putmem_nb(pe, &[0xAB; 8], offset).expect("post nb put");
        put.wait().expect("nb put completes");
        let observed = crate::rma::getmem(pe, offset, 8).expect("nb-free getmem still works");
        assert_eq!(observed, vec![0xAB; 8]);
        // The completed request's worker clone must be gone BEFORE the
        // transport drops — this is the contract finalize enforces.
        drop(put);
        crate::init::finalize().expect("finalize after a dropped nb request");
    }

    /// #42 second fix round: `finalize` refuses to tear down while an nb
    /// request is still held, with a clear error and nothing destroyed —
    /// instead of racing the request's later `MtWorker` drop against the
    /// freed UCX context. After the request is dropped, finalize succeeds.
    #[test]
    #[ignore = "requires a PMIx DVM (single-rank loopback is fine)"]
    fn dvm_finalize_rejects_a_held_nb_request_without_tearing_down() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let ptr = crate::symheap::malloc(8).expect("symmetric allocation");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        let mut put = crate::rma::putmem_nb(pe, &[0xCD; 8], offset).expect("post nb put");
        put.wait().expect("nb put completes");
        // finalize with the completed request still held: the bounded drain
        // times out (a single-threaded holder can never drop it while
        // finalize blocks), finalize reports a clear usage error, and the
        // state is left intact.
        let error = crate::init::finalize().expect_err("finalize must refuse a held request");
        assert!(
            matches!(error, crate::error::Error::Usage(_)),
            "finalize must name the held-request contract, got {error:?}"
        );
        // Nothing was torn down: the transport still serves RMA.
        let observed = crate::rma::getmem(pe, offset, 8).expect("state survived the refusal");
        assert_eq!(observed, vec![0xCD; 8]);
        drop(put);
        crate::init::finalize().expect("finalize after dropping the request");
    }

    /// Posted-AMO ledger entries register with the transport's teardown
    /// ledger exactly like nb RMA requests: `finalize`'s drain waits on
    /// that count, so a register/release mispairing must fail here rather
    /// than race at teardown. Loopback suffices — this is bookkeeping, not
    /// a UCX AMO (the loopback transport cannot host atomics).
    #[test]
    fn posted_amo_entries_register_with_the_teardown_ledger_until_dropped() {
        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let ledger = transport.outstanding_requests();
        assert_eq!(ledger.count(), 0, "no requests are live yet");
        assert_eq!(
            transport.posted_amo_count(),
            0,
            "the posted-AMO ledger is empty"
        );
        // An entry with no in-flight request (the inline-complete path)
        // still registers: it holds a worker clone for as long as it lives.
        let mut entry = AmoPostRequest::new(
            None,
            Box::new([0; 2]),
            0,
            transport.clone_worker(),
            transport.outstanding_requests(),
        );
        assert_eq!(ledger.count(), 1, "a posted-AMO entry is outstanding");
        assert_eq!(
            transport.posted_amo_count(),
            0,
            "not yet in the transport ledger"
        );
        // An entry without a request polls complete without touching UCX.
        assert!(entry.poll_locked().expect("inline entry polls complete"));
        drop(entry);
        assert_eq!(ledger.count(), 0, "the drop path releases");
    }

    /// Drive one UCX progress round while a test polls, as any active
    /// SHMEM program would (every SHMEM API call progresses the transport).
    ///
    /// A PE that only sleeps never services its incoming transport queues,
    /// and on this stack a quiescent PE stalls its PEERS: posted AMOs that
    /// UCX could not complete inline wait for the destination to progress,
    /// so a sleeping poller deadlocks a predecessor's quiet/ledger drain
    /// (observed on the 3-PE same-node DVM: one PE starved in its sleep
    /// loop held another PE's posted batch at zero for the whole 30 s
    /// deadline). The strict family has the same physics — `complete_amo`'s
    /// spin and `quiet`'s flush also wait for peer progress.
    fn progress_transport_once() {
        crate::init::with_hot(|hot| {
            hot.transport.with_worker(|worker| worker.progress());
            Ok(())
        })
        .expect("lifecycle state");
    }

    /// Distributed barrier over the library's own surface: every PE adds 1
    /// to PE0's counter slot and quiets, then polls the counter (with
    /// transport progress) until all `n_pes` increments are visible.
    ///
    /// A test must not let one PE reach `finalize` while a slower PE still
    /// holds operations addressed to it: `finalize` closes this PE's
    /// endpoints (gracefully, but closed), and the slower PE's subsequent
    /// `quiet` then faces a closed connection and hangs (observed on the
    /// 3-PE same-node DVM: one PE sat in `quiet`'s flush forever while a
    /// peer had already fenced). This barrier is where every PE proves it
    /// owes nothing before any PE tears down.
    fn dvm_all_pes_settled(counter_offset: usize) {
        let n = crate::init::n_pes().expect("size") as u64;
        crate::rma::atomic_add::<u64>(0, counter_offset, 1).expect("barrier counter add");
        crate::rma::quiet().expect("barrier quiet completes the counter add");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        loop {
            let count = crate::rma::get::<u64>(0, counter_offset, 1).expect("barrier counter")[0];
            if count == n {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "barrier never reached {n} (saw {count})"
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Run under a PMIx DVM with at least 2 AMO-capable PEs (e.g.
    /// `prterun -np 2 ... cargo test -- --ignored dvm_atomic_posts`).
    ///
    /// Posts a batch of AMOs with NO quiet and NO per-operation completion,
    /// then makes `quiet` the completion point and verifies the values:
    /// every PE posts `AMOS` adds of 1 to its successor's slot, so after
    /// quiet each PE's own slot must read exactly `AMOS` (remote completion
    /// from the predecessor, observed locally) and a `get` from the
    /// successor's slot must read exactly `AMOS` too (this PE's posts are
    /// remotely complete). This is the SHMEM contract the `_post` family
    /// exists for: posted immediately, complete at quiet.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs"]
    fn dvm_atomic_posts_complete_at_quiet() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let peer = (pe + 1) % n;
        const AMOS: usize = 4_096;
        let ptr = crate::symheap::malloc(8).expect("symmetric target");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        // Barrier counter (see `dvm_all_pes_settled`); allocated in the same
        // sequence on every PE so the offsets match.
        let counter = crate::symheap::malloc(8).expect("symmetric barrier counter");
        let counter_offset =
            crate::symheap::SymPtr::offset_from(counter, crate::symheap::heap_base().unwrap())
                .expect("counter offset");

        // The batch: every post returns without driving its request. No
        // completion wait happens between posts — that is the point.
        for _ in 0..AMOS {
            crate::rma::atomic_add_post::<u64>(peer, offset, 1).expect("post AMO");
        }
        // The ledger must have stayed bounded through the batch: it never
        // exceeds the high-water mark (front-polling plus the backpressure
        // drain), instead of growing per operation.
        let outstanding_posts =
            crate::init::with_hot(|hot| Ok(hot.transport.posted_amo_count())).expect("state");
        assert!(
            outstanding_posts <= AMO_LEDGER_HIGH_WATER,
            "posted-AMO ledger grew to {outstanding_posts} entries; \
             it must stay bounded by the high-water mark"
        );

        // Completion point: quiet flushes every endpoint (remote
        // completion) and drains the ledger (request handles freed).
        crate::rma::quiet().expect("quiet completes the posted AMOs");
        assert_eq!(
            crate::init::with_hot(|hot| Ok(hot.transport.posted_amo_count())).expect("state"),
            0,
            "quiet drained the posted-AMO ledger"
        );

        // My own slot received the predecessor's AMOS adds; quiet on the
        // predecessor guarantees they are remotely complete, so the local
        // read is deterministic (poll only against a slow predecessor).
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local target pointer");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let observed = unsafe { *(local as *const u64) };
            if observed == AMOS as u64 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "predecessor's posted adds never landed (saw {observed})"
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        // And my own posts are remotely complete: a get from the successor's
        // slot reads exactly what quiet guaranteed.
        let observed = crate::rma::get::<u64>(peer, offset, 1).expect("read successor slot");
        assert_eq!(observed, vec![AMOS as u64]);
        // No PE may finalize while a peer still holds ops for it.
        dvm_all_pes_settled(counter_offset);
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Run under a PMIx DVM with at least 2 AMO-capable PEs. Verifies
    /// `quiet_pe` as a scoped completion point: after posting a batch to
    /// the successor only, `quiet_pe(peer)` must flush that endpoint and
    /// free exactly that PE's ledger entries (with a ring topology every
    /// post targets the successor, so the ledger must be empty afterwards).
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs"]
    fn dvm_quiet_pe_drains_posted_amos() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let peer = (pe + 1) % n;
        const AMOS: usize = 1_024;
        let ptr = crate::symheap::malloc(8).expect("symmetric target");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        // Barrier counter (see `dvm_all_pes_settled`).
        let counter = crate::symheap::malloc(8).expect("symmetric barrier counter");
        let counter_offset =
            crate::symheap::SymPtr::offset_from(counter, crate::symheap::heap_base().unwrap())
                .expect("counter offset");
        // Zero the local target first so the expected value is exact.
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local target pointer");
        unsafe { (local as *mut u64).write(0) };

        for _ in 0..AMOS {
            crate::rma::atomic_xor_post::<u64>(peer, offset, 0x55).expect("post AMO");
        }
        crate::rma::quiet_pe(peer).expect("quiet_pe flushes and drains");
        assert_eq!(
            crate::init::with_hot(|hot| Ok(hot.transport.posted_amo_count())).expect("state"),
            0,
            "quiet_pe drained every posted AMO (all posts target the successor)"
        );
        // The predecessor's xor posts landed in my slot: AMOS xors of
        // 0x55 into 0. Quiet_pe on the predecessor guarantees completion.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let expected = if AMOS % 2 == 0 { 0 } else { 0x55 };
        loop {
            let observed = unsafe { *(local as *const u64) };
            if observed == expected {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "predecessor's posted xors never landed (saw {observed:#x})"
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // No PE may finalize while a peer still holds ops for it.
        dvm_all_pes_settled(counter_offset);
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Run under a PMIx DVM with at least 3 AMO-capable PEs. Exercises
    /// `quiet_pe`'s masked scoped drain with MIXED-PE ledger entries:
    /// PE0 posts a burst to PE1 and then ONE post to PE2, so PE2's
    /// entry sits at the BACK of the ledger, behind every PE1 entry;
    /// `quiet_pe(2)` must reclaim PE2's entry WITHOUT waiting on PE1's
    /// in-flight heads. The front-only drain this replaces coupled
    /// `quiet_pe(X)` to any pending entry ahead of it, whatever its
    /// destination (grok's A→B→C scenario: A posts to B then C, and
    /// `quiet_pe(C)` spun on B's head — a cross-PE deadlock).
    ///
    /// Transport honesty, as the microbenchmark below records: on the sm
    /// transport these AMOs complete inline, so the ledger is empty by
    /// the time `quiet_pe(2)` runs and the foreign-pending-head state
    /// never materializes — the test prints which case it observed.
    /// What it PROVES on sm is the scoped contract: after a burst to
    /// PE1, `quiet_pe(2)` returns with no PE2 entry outstanding and
    /// PE2's slot already holds the posted value (remote completion).
    /// Where posts DO stay pending (`ucp_atomic_op_nbx` returns a
    /// request — the np16/rc transports this PR targets), the old
    /// front-only drain fails here by hanging on PE1's head, which is
    /// exactly the deadlock the masked drain removes.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 3 AMO-capable PEs"]
    fn dvm_quiet_pe_ignores_foreign_ledger_heads() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        if n < 3 {
            // The mixed-PE case needs two distinct foreign PEs; below 3
            // there is nothing to mask (every post is same-PE or
            // loopback), so skip instead of proving a weaker claim.
            eprintln!(
                "dvm_quiet_pe_ignores_foreign_ledger_heads: needs >= 3 PEs, \
                 skipping (saw {n})"
            );
            crate::init::finalize().expect("PMIx finalize");
            return;
        }
        // Just UNDER the high-water mark: a backpressure drain at 1024
        // would empty the whole ledger and erase the mixed-PE state
        // this test needs to observe before quiet_pe runs.
        const BURST: usize = AMO_LEDGER_HIGH_WATER - 1;
        // Same allocation sequence on every PE so the offsets match.
        let ptr = crate::symheap::malloc(8).expect("symmetric target");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        let counter = crate::symheap::malloc(8).expect("symmetric barrier counter");
        let counter_offset =
            crate::symheap::SymPtr::offset_from(counter, crate::symheap::heap_base().unwrap())
                .expect("counter offset");
        // Zero the local slot first so the expected values are exact.
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local target pointer");
        unsafe { (local as *mut u64).write(0) };

        if pe == 0 {
            // Burst to PE1 first, then ONE post to PE2: PE2's entry is
            // behind every PE1 entry in the ledger.
            for _ in 0..BURST {
                crate::rma::atomic_add_post::<u64>(1, offset, 1).expect("burst post to PE1");
            }
            crate::rma::atomic_add_post::<u64>(2, offset, 1).expect("post to PE2");
            let (for_pe1, for_pe2) = crate::init::with_hot(|hot| {
                Ok((
                    hot.transport.posted_amo_count_for(1),
                    hot.transport.posted_amo_count_for(2),
                ))
            })
            .expect("state");
            eprintln!(
                "ledger before quiet_pe(2): {for_pe1} PE1 entries + {for_pe2} PE2 entries \
                 (0/0 = sm completed them inline)"
            );
            // The assertion under test: quiet_pe(2) must not wait on
            // PE1's entries. If entries are pending (non-sm transports),
            // the old front-only drain hangs HERE on PE1's head — that
            // hang is the failure mode; on sm this still proves the
            // reclaim contract below.
            let started = std::time::Instant::now();
            crate::rma::quiet_pe(2).expect("quiet_pe(2) ignores PE1's heads");
            eprintln!("quiet_pe(2) returned in {:?}", started.elapsed());
            let remaining_for_pe2 =
                crate::init::with_hot(|hot| Ok(hot.transport.posted_amo_count_for(2)))
                    .expect("state");
            assert_eq!(
                remaining_for_pe2, 0,
                "quiet_pe(2) reclaimed PE2's entry even with PE1 entries ahead of it"
            );
            // Remote completion of the single post: quiet_pe(2)'s flush
            // guarantees it, so a get through the library must see it.
            let observed = crate::rma::get::<u64>(2, offset, 1).expect("read PE2 slot");
            assert_eq!(observed[0], 1, "PE2's posted add landed remotely");
        }

        // Every PE settles: drain the rest and prove where the adds
        // landed. After the settled barrier all posts are complete
        // everywhere, so the local reads are deterministic: PE1's slot
        // received the BURST, PE2's slot the single add, PE0's nothing.
        crate::rma::quiet().expect("quiet drains the rest");
        dvm_all_pes_settled(counter_offset);
        let expected: u64 = if pe == 1 {
            BURST as u64
        } else if pe == 2 {
            1
        } else {
            0
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let observed = unsafe { *(local as *const u64) };
            if observed == expected {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "posted adds never landed on PE{pe} (saw {observed}, want {expected})"
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // No PE may finalize while a peer still holds ops for it.
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Micro-benchmark for the PR's claim: the per-operation spin in the
    /// strict `atomic_*` family is the cost, the `_post` family removes it.
    /// Run under a PMIx DVM with 2 PEs and `--nocapture`:
    ///
    /// ```text
    /// prterun -np 2 ... cargo test dvm_atomic_post_vs_waiting -- --ignored --nocapture
    /// ```
    ///
    /// Times the post loop and its `quiet` separately for both families, so
    /// the completion cost each family cannot skip is measured honestly:
    /// the posted family pays it at `quiet`, the strict family pays the
    /// per-operation wait wherever UCX does not complete the AMO inline.
    /// Not a committed probe: it also asserts the posted values, so it
    /// fails rather than silently producing numbers.
    ///
    /// Transport caveat, learned on the 2-PE same-node DVM: over the sm
    /// transport UCX completes these AMOs inline — the ledger stays empty
    /// and the strict family never spins, so the posted family's win there
    /// is the pipelining, not the spin removal (see the PR body for the
    /// measured numbers). The spin the design removes is real where
    /// `ucp_atomic_op_nbx` returns a pending request — the transports and
    /// batch sizes the GUPS shootout exercises.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs"]
    fn dvm_atomic_post_vs_waiting_microbenchmark() {
        use std::time::Instant;
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let peer = (pe + 1) % n;
        // 100k per batch is the two-PE number the PR quotes. At 3+ PEs on
        // one node the same flood trips a PRE-EXISTING sm-transport stall
        // that is not this family's regression: a control run with the
        // strict family in BOTH batches (this ledger bypassed entirely)
        // stalls identically, a rank's `quiet` flush never completing
        // while its peers progress. 10k per batch keeps the 3-PE ring
        // green (verified over repeated runs).
        let ops = if n > 2 { 10_000 } else { 100_000 };
        // The two PEs' loops couple through the shared transport, so a
        // single-shot comparison is order-biased (measured: whichever
        // family runs first is slower). Alternate the order for a few
        // rounds and report every round; the medians are the number to
        // quote.
        const ROUNDS: usize = 3;
        // Two slots: [0] for the posted family, [8] for the waiting family.
        let ptr = crate::symheap::malloc(16).expect("symmetric targets");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        // Barrier counter (see `dvm_all_pes_settled`).
        let counter = crate::symheap::malloc(8).expect("symmetric barrier counter");
        let counter_offset =
            crate::symheap::SymPtr::offset_from(counter, crate::symheap::heap_base().unwrap())
                .expect("counter offset");
        let target = crate::symheap::malloc_local_ptr(ptr).expect("local targets pointer");
        let slots = unsafe { std::slice::from_raw_parts(target as *const u64, 2) };

        let mut max_ledger = 0_usize;
        for round in 0..ROUNDS {
            // Round 0 warms up; later rounds alternate which family goes
            // first so the order bias cancels in the medians.
            let posted_first = round % 2 == 1;
            let run_strict = || {
                let start = Instant::now();
                for _ in 0..ops {
                    crate::rma::atomic_add::<u64>(peer, offset + 8, 1).expect("waiting AMO");
                }
                let posts = start.elapsed();
                let start = Instant::now();
                crate::rma::quiet().expect("quiet completes the waiting batch");
                (posts, start.elapsed())
            };
            let mut run_posted = || {
                let start = Instant::now();
                for _ in 0..ops {
                    crate::rma::atomic_add_post::<u64>(peer, offset, 1).expect("post AMO");
                }
                let posts = start.elapsed();
                // Whether the transport completed any post asynchronously
                // (a non-zero ledger means requests went pending and the
                // machinery was exercised).
                let ledger = crate::init::with_hot(|hot| Ok(hot.transport.posted_amo_count()))
                    .expect("state");
                max_ledger = max_ledger.max(ledger);
                let start = Instant::now();
                crate::rma::quiet().expect("quiet completes the batch");
                (posts, start.elapsed())
            };
            let (strict, posted) = if posted_first {
                let posted = run_posted();
                let strict = run_strict();
                (strict, posted)
            } else {
                let strict = run_strict();
                let posted = run_posted();
                (strict, posted)
            };
            println!(
                "PE {pe} round {round} ({} first): \
                 {ops} atomic_add_post = {:.0} ns/op + quiet {:?} | \
                 {ops} atomic_add = {:.0} ns/op + quiet {:?}",
                if posted_first { "posted" } else { "strict" },
                posted.0.as_nanos() as f64 / ops as f64,
                posted.1,
                strict.0.as_nanos() as f64 / ops as f64,
                strict.1,
            );
        }
        println!(
            "PE {pe}: posted-AMO ledger high-water across rounds: \
             {max_ledger} entries (0 = every AMO completed inline on this \
             transport, so the strict family has no per-op spin to remove \
             here; see the PR body)"
        );

        // Correctness under measurement: my own slots each received
        // ROUNDS × OPS adds from the predecessor (every batch was
        // quiet-completed).
        let expected = (ROUNDS * ops) as u64;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if slots[0] == expected && slots[1] == expected {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "measured adds never landed (saw [{}, {}], expected {expected})",
                slots[0],
                slots[1]
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // No PE may finalize while a peer still holds ops for it.
        dvm_all_pes_settled(counter_offset);
        crate::init::finalize().expect("PMIx finalize");
    }
}

/// Private sealing marker so the impl set of [`Pod`] is closed to this crate.
///
/// Soundness of [`pod_as_bytes`] — reinterpreting `&[T]` as `&[u8]` and sending
/// the object representation over the wire — depends on every `Pod` being one of
/// the ten native-endian scalars below (no padding, `encode` == object
/// representation). A non-sealed `Pod` could be implemented downstream for a
/// struct with internal padding, making the raw-byte view read uninitialized
/// bytes from safe code (UB), or for a type whose `encode` differs from its
/// in-memory layout (silent data corruption). Sealing closes that set.
mod private {
    pub trait Sealed {}
}

/// Plain-old-data supported by the typed RMA interface.
///
/// **Sealed** — implementations are closed to the crate (the ten scalar types
/// `u8/i8/u16/i16/u32/i32/u64/i64/f32/f64`). This is what lets `put` view
/// `&[T]` as native-endian wire bytes soundly.
pub trait Pod: Copy + Sized + private::Sealed {
    const SIZE: usize;
    fn encode(self, dst: &mut Vec<u8>);
    fn decode(src: &[u8]) -> Result<Self>;
    #[cfg(feature = "collectives")]
    fn ucc_datatype() -> ucc::collective::DataType;
    #[cfg(feature = "collectives")]
    fn reduction_supported(op: ucc::collective::UccReductionOp) -> bool;
}

macro_rules! pod_types {
    ($($ty:ty => $size:expr => $ucc:expr => $reduce:expr),+ $(,)?) => {$ (
        impl private::Sealed for $ty {}
        impl Pod for $ty {
            const SIZE: usize = $size;
            fn encode(self, dst: &mut Vec<u8>) { dst.extend_from_slice(&self.to_ne_bytes()); }
            fn decode(src: &[u8]) -> Result<Self> {
                let bytes: [u8; $size] = src.try_into().map_err(|_| Error::Internal("invalid typed RMA byte count"))?;
                Ok(<$ty>::from_ne_bytes(bytes))
            }
            #[cfg(feature = "collectives")]
            fn ucc_datatype() -> ucc::collective::DataType { $ucc }
            #[cfg(feature = "collectives")]
            fn reduction_supported(op: ucc::collective::UccReductionOp) -> bool { $reduce(op) }
        }
    )+ };
}

pod_types!(
    u8 => 1 => ucc::collective::DataType::Uint8 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    i8 => 1 => ucc::collective::DataType::Int8 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    u16 => 2 => ucc::collective::DataType::Uint16 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    i16 => 2 => ucc::collective::DataType::Int16 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    u32 => 4 => ucc::collective::DataType::Uint32 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    i32 => 4 => ucc::collective::DataType::Int32 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    u64 => 8 => ucc::collective::DataType::Uint64 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    i64 => 8 => ucc::collective::DataType::Int64 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    f32 => 4 => ucc::collective::DataType::Float32 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max),
    f64 => 8 => ucc::collective::DataType::Float64 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max),
);

/// Resolve a PE and symmetric-heap offset to a peer connection and remote
/// address, through the immutable hot snapshot.
///
/// Peer lookup is ONE dense-array index (the snapshot's `peers` table is
/// indexed by PE number), not a `BTreeMap` walk — this helper runs on every
/// RMA/AMO call.
fn hot_peer_and_address(
    hot: &crate::init::HotContext,
    pe: usize,
    offset: usize,
    len: usize,
) -> Result<(&crate::bootstrap::PeerConnection, u64)> {
    let pe = u32::try_from(pe).map_err(|_| Error::Usage("PE number is out of range"))?;
    let peer = hot
        .peers
        .get(pe as usize)
        .and_then(|peer| peer.as_ref())
        .ok_or(Error::Usage("PE number is not in the job"))?;
    let offset = u64::try_from(offset).map_err(|_| Error::Usage("RMA offset is out of range"))?;
    let address = peer
        .heap_base
        .checked_add(offset)
        .ok_or(Error::Usage("RMA address overflow"))?;
    offset
        .checked_add(u64::try_from(len).map_err(|_| Error::Usage("RMA length is out of range"))?)
        .ok_or(Error::Usage("RMA range overflow"))?;
    Ok((peer, address))
}

/// Put raw bytes in the destination PE's symmetric heap.
///
/// UCX may defer the transfer. The ucx-rs owned-RMA API takes ownership of
/// the source buffer and hands it back on completion, so the borrowed slice
/// is copied into an owned buffer for the duration of the blocking call;
/// future `quiet` support can return that request to the caller instead.
pub fn putmem(dst_pe: usize, bytes: &[u8], dst_offset: usize) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (peer, address) = hot_peer_and_address(hot, dst_pe, dst_offset, bytes.len())?;
        if bytes.is_empty() {
            return Ok(());
        }
        let params = RequestParamBuilder::new().build();
        let endpoint = &peer.endpoint;
        let rkey = &peer.rkey;
        hot.transport.drive_owned(|worker| {
            endpoint.rma_put(worker, bytes.to_vec(), address, rkey, &params)
        })?;
        Ok(())
    })
}

/// Get raw bytes, decoding only after UCX request completion.
pub fn getmem(src_pe: usize, src_offset: usize, len: usize) -> Result<Vec<u8>> {
    crate::init::with_hot(|hot| {
        let (peer, address) = hot_peer_and_address(hot, src_pe, src_offset, len)?;
        let bytes = vec![0_u8; len];
        if bytes.is_empty() {
            return Ok(bytes);
        }
        let params = RequestParamBuilder::new().build();
        let endpoint = &peer.endpoint;
        let rkey = &peer.rkey;
        hot.transport
            .drive_owned(|worker| endpoint.rma_get(worker, bytes, address, rkey, &params))
    })
}

/// A teardown-ledger slot released by its own `Drop`.
///
/// Stored as the **last** field of a non-blocking request (declared after
/// `worker`), so the drop order is: the in-flight fail-safe (in
/// `Drop::drop`, while the worker is alive), then the request's `MtWorker`
/// clone is destroyed, and only then does the slot release. A zero ledger
/// count therefore guarantees that no request worker clone can outlive the
/// UCX context — the invariant `crate::init::finalize`'s drain relies on.
/// (Releasing inside `Drop::drop` instead would publish count == 0 while
/// the clone is still in the field: a concurrent finalize would tear the
/// context down and the field drop would then run `ucp_worker_destroy` on
/// freed memory.)
#[derive(Debug)]
struct LedgerSlot(Arc<OutstandingRequests>);

impl Drop for LedgerSlot {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// A posted non-blocking `putmem`, owning its in-flight source buffer.
///
/// Posted by [`putmem_nb`]. The request holds four things:
///
/// * the **raw UCX request handle** (`ucx_sys::Request`, a plain pointer
///   with no stored worker reference),
/// * the owned source buffer,
/// * a co-owning handle to the UCX worker
///   ([`ucx_sys::worker::MtWorker`], an `Arc`), and
/// * a clone of the transport's `OutstandingRequests` teardown ledger,
///   released in `Drop` so [`crate::init::finalize`] can prove no worker
///   clone outlives the UCX context it destroys.
///
/// The handle is only ever touched inside `with_worker` closures, under the
/// worker's serialization lock: no borrow of the worker outlives the lock
/// guard, and the worker allocation itself outlives the request through the
/// shared [`MtWorker`] handle. This is the invariant that makes the request
/// safe to store across polls — an earlier design transmuted ucx-rs's
/// `OwningRequest<'_, D>` (which stores the guard's `&Worker` reborrow) to
/// `'static` and then used it outside the lock; the raw-handle design needs
/// no lifetime escape at all. Poll with [`Self::test`] or drive to
/// completion with [`Self::wait`].
///
/// ## Progress guarantee
///
/// [`Self::test`] drives one round of worker progress before polling, so a
/// plain `while !request.test()? {}` loop can never starve the transport
/// (the SOS `complete_op` model; see the crate-level docs).
///
/// ## Dropping in flight
///
/// Dropping an incomplete request runs ucx-rs's own request fail-safe while
/// holding the worker lock: the request is canceled and the worker
/// progressed for a bounded budget; on timeout the request and its buffer
/// are leaked rather than freed under UCX. Completing requests with
/// [`Self::wait`] is the supported pattern.
#[derive(Debug)]
pub struct PutmemRequest {
    /// The in-flight put. `None` once complete (or when the post
    /// short-circuited: empty payload or inline UCX completion). Only
    /// touched inside `with_worker`.
    request: Option<ucx_sys::Request>,
    /// The source bytes, read by UCX until the request completes.
    buffer: Vec<u8>,
    /// Co-owns the UCX worker; every request-handle use runs through this.
    worker: ucx_sys::worker::MtWorker,
    /// Teardown ledger slot; its `Drop` runs AFTER the `worker` field
    /// drop (declaration order), so a zero count means every request
    /// worker clone is gone (see [`LedgerSlot`]). Never read directly —
    /// the field exists for its drop side effect.
    #[allow(dead_code)]
    outstanding: LedgerSlot,
}

impl PutmemRequest {
    /// Assemble a request and register it with the transport's teardown
    /// ledger — every construction path (posted, inline-complete, and the
    /// empty short-circuit alike) holds a worker `Arc` clone, so every one
    /// of them must be counted for [`crate::init::finalize`]'s drain.
    pub(crate) fn new(
        request: Option<ucx_sys::Request>,
        buffer: Vec<u8>,
        worker: ucx_sys::worker::MtWorker,
        outstanding: Arc<OutstandingRequests>,
    ) -> Self {
        outstanding.register();
        Self {
            request,
            buffer,
            worker,
            outstanding: LedgerSlot(outstanding),
        }
    }

    /// Poll once, driving one round of worker progress first.
    ///
    /// Returns `true` when the put has completed. Polling is safe to call
    /// after completion.
    pub fn test(&mut self) -> Result<bool> {
        let Some(request) = self.request.take() else {
            return Ok(true);
        };
        // SAFETY of the handle touch: this closure runs with the worker lock
        // held (`with_worker`); the request was posted on this worker, whose
        // allocation this request co-owns.
        let (still, outcome) = self.worker.with_worker(|worker| {
            // Progress guarantee: every poll advances the worker first, so a
            // poll loop can never starve the transport (SOS complete_op
            // model; see the crate-level docs).
            worker.progress();
            poll_raw(request)
        });
        self.request = still;
        outcome
    }

    /// Drive progress until the put completes.
    pub fn wait(&mut self) -> Result<()> {
        while !self.test()? {}
        Ok(())
    }
}

impl Drop for PutmemRequest {
    /// Fail-safe for an in-flight put: run ucx-rs's `OwningRequest::drop`
    /// semantics (cancel, bounded progress, leak on timeout) **while holding
    /// the worker lock**. This is the path a panic during [`Self::wait`]
    /// unwinds into.
    fn drop(&mut self) {
        // The ledger slot is NOT released here: it lives in the
        // `outstanding` field, whose own Drop runs after `worker`'s field
        // drop (declaration order). Releasing here would publish count == 0
        // while this request's worker clone is still alive, and a concurrent
        // finalize would tear the context down before the clone dies.
        let Some(request) = self.request.take() else {
            return;
        };
        let buffer = std::mem::take(&mut self.buffer);
        self.worker.with_worker(|worker| {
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

/// A posted non-blocking `getmem`, owning its in-flight destination buffer.
///
/// Posted by [`getmem_nb`]. The request owns the destination buffer until
/// UCX has filled it; [`Self::wait`] hands the bytes back. Poll-only
/// consumers can use [`Self::test`] and retrieve the data with
/// [`Self::wait`] (which returns immediately once complete).
///
/// Same raw-handle/`with_worker` discipline, progress-guarantee, and
/// drop-in-flight fail-safe as [`PutmemRequest`]: the request handle is
/// only touched under the worker lock, inside `with_worker`.
#[derive(Debug)]
pub struct GetmemRequest {
    /// The in-flight get. Only touched inside `with_worker`.
    request: Option<ucx_sys::Request>,
    /// The in-flight destination buffer (UCX writes into it); moved to
    /// `data` on completion.
    buffer: Option<Vec<u8>>,
    /// The received bytes, present once the request completes.
    data: Option<Vec<u8>>,
    /// Co-owns the UCX worker; every request-handle use runs through this.
    worker: ucx_sys::worker::MtWorker,
    /// Teardown ledger slot; its `Drop` runs AFTER the `worker` field
    /// drop (declaration order), so a zero count means every request
    /// worker clone is gone (see [`LedgerSlot`]). Never read directly —
    /// the field exists for its drop side effect.
    #[allow(dead_code)]
    outstanding: LedgerSlot,
}

impl GetmemRequest {
    /// Assemble a request and register it with the transport's teardown
    /// ledger — as [`PutmemRequest::new`], every construction path holds a
    /// worker `Arc` clone and must be counted for
    /// [`crate::init::finalize`]'s drain.
    pub(crate) fn new(
        request: Option<ucx_sys::Request>,
        buffer: Option<Vec<u8>>,
        data: Option<Vec<u8>>,
        worker: ucx_sys::worker::MtWorker,
        outstanding: Arc<OutstandingRequests>,
    ) -> Self {
        outstanding.register();
        Self {
            request,
            buffer,
            data,
            worker,
            outstanding: LedgerSlot(outstanding),
        }
    }

    /// Poll once, driving one round of worker progress first.
    ///
    /// Returns `true` when the get has completed and [`Self::wait`] can hand
    /// back the bytes. Polling is safe to call after completion.
    pub fn test(&mut self) -> Result<bool> {
        let Some(request) = self.request.take() else {
            return Ok(true);
        };
        // SAFETY of the handle touch: as in `PutmemRequest::test` — the
        // worker lock is held and the worker outlives this request.
        let (still, outcome) = self.worker.with_worker(|worker| {
            // Progress guarantee: every poll advances the worker first, so a
            // poll loop can never starve the transport (SOS complete_op
            // model; see the crate-level docs).
            worker.progress();
            poll_raw(request)
        });
        match outcome {
            Ok(complete) => {
                self.request = still;
                if complete {
                    self.data = self.buffer.take();
                }
                Ok(complete)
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

    /// Drive progress until the get completes, then return the bytes.
    pub fn wait(&mut self) -> Result<Vec<u8>> {
        while !self.test()? {}
        self.data
            .take()
            .ok_or(Error::Internal("completed getmem request lost its buffer"))
    }
}

impl Drop for GetmemRequest {
    /// Fail-safe for an in-flight get: as `PutmemRequest::drop`, under the
    /// worker lock — cancel, bounded progress, leak request and buffer on
    /// timeout.
    fn drop(&mut self) {
        // Ledger slot releases via its own field Drop, after the worker
        // clone dies — as `PutmemRequest::drop` (see `LedgerSlot`).
        let Some(request) = self.request.take() else {
            return;
        };
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        self.worker.with_worker(|worker| {
            // SAFETY: as in `PutmemRequest::drop` — `handle` is the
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

/// A posted AMO held by the transport's posted-AMO ledger.
///
/// Built by [`UcxTransport::amo_nb`] (the transport half of
/// [`atomic_add_post`](crate::rma::atomic_add_post) and friends). Same
/// raw-handle/`with_worker` discipline as [`PutmemRequest`]: the handle is
/// only touched under the worker lock, the operand/reply slots are owned
/// until completion, and a teardown-ledger slot proves no worker clone
/// outlives the UCX context.
///
/// Unlike `PutmemRequest`/`GetmemRequest`, this type never reaches the
/// caller: the ledger itself completes it — every subsequent post polls
/// ([`UcxTransport::front_poll_amo_ledger`], which keeps the ledger
/// bounded) and
/// `quiet`/`quiet_pe`/`finalize` drain it
/// ([`UcxTransport::drain_amo_ledger`]).
#[derive(Debug)]
pub(crate) struct AmoPostRequest {
    /// The in-flight AMO. `None` once complete. Only touched inside
    /// `with_worker`.
    request: Option<ucx_sys::Request>,
    /// Operand (`[0]`) and, for the swap family, the reply buffer (`[1]`);
    /// UCX reads (and for swaps writes) them until the request completes.
    slots: Box<[u64; 2]>,
    /// The destination PE, so `quiet_pe` can drain only its own posts.
    dst_pe: u32,
    /// Co-owns the UCX worker; every request-handle use runs through this.
    worker: ucx_sys::worker::MtWorker,
    /// Teardown ledger slot; its `Drop` runs AFTER the `worker` field drop
    /// (declaration order) — see [`LedgerSlot`]. Never read directly.
    #[allow(dead_code)]
    outstanding: LedgerSlot,
}

// SAFETY: the raw request handle and the operand/reply slots are only ever
// touched inside `with_worker`, under the same worker serialization lock
// that justifies `MtWorker`'s own `unsafe impl Send/Sync` (the worker is
// created in `Serialized` mode). Moving an entry between threads moves no
// UCX-owned memory: the slots stay at their stable heap address (the `Box`
// allocation does not move with the handle), and the request handle is only
// dereferenced (progress/poll/free/cancel) while the lock is held. The
// transport's ledger (a `RefCell` behind the worker lock, not a `Mutex`)
// needs this `Send` to sit in the process-global shared lifecycle state.
unsafe impl Send for AmoPostRequest {}

impl AmoPostRequest {
    /// Assemble an entry and register it with the transport's teardown
    /// ledger — as `PutmemRequest::new`, the worker `Arc` clone must be
    /// counted for [`crate::init::finalize`]'s drain.
    pub(crate) fn new(
        request: Option<ucx_sys::Request>,
        slots: Box<[u64; 2]>,
        dst_pe: u32,
        worker: ucx_sys::worker::MtWorker,
        outstanding: Arc<OutstandingRequests>,
    ) -> Self {
        outstanding.register();
        Self {
            request,
            slots,
            dst_pe,
            worker,
            outstanding: LedgerSlot(outstanding),
        }
    }

    /// The PE this AMO was posted to (for `quiet_pe`'s scoped drain).
    pub(crate) fn destination_pe(&self) -> u32 {
        self.dst_pe
    }

    /// Poll once without taking the worker lock or progressing.
    ///
    /// The caller (a ledger pass) holds the worker lock and has already
    /// driven one progress round for the whole pass — one `ucp_worker_progress`
    /// flushes every send the worker has queued, so per-entry progress would
    /// be redundant work (and was: N lock+progress rounds per post).
    ///
    /// Returns `true` when the AMO has completed (the request handle is
    /// freed; the slots are UCX's no longer).
    pub(crate) fn poll_locked(&mut self) -> Result<bool> {
        let Some(request) = self.request.take() else {
            return Ok(true);
        };
        let (still, outcome) = poll_raw(request);
        self.request = still;
        outcome
    }
}

impl Drop for AmoPostRequest {
    /// Fail-safe for an in-flight posted AMO: as `PutmemRequest::drop`,
    /// under the worker lock — cancel, bounded progress, leak request and
    /// slots on timeout. The supported path is ledger completion (every
    /// post polls; quiet/finalize drain), so this only runs if an entry is
    /// somehow dropped mid-flight.
    fn drop(&mut self) {
        // Ledger slot releases via its own field Drop, after the worker
        // clone dies — as `PutmemRequest::drop` (see `LedgerSlot`).
        let Some(request) = self.request.take() else {
            return;
        };
        let slots = std::mem::take(&mut self.slots);
        self.worker.with_worker(|worker| {
            // SAFETY: as in `PutmemRequest::drop` — `handle` is the return
            // value of the `ucp_atomic_op_nbx` post that created this
            // request, it was posted on this worker, and it accesses only
            // `slots`' stable heap storage, handed over as the
            // `OwningRequest`'s data. Forgetting the wrapper first leaves
            // the handle with a single owner.
            let handle = request.as_ptr();
            std::mem::forget(request);
            debug_assert!(!handle.is_null(), "in-flight request handle is live");
            let _ = unsafe { ucx_sys::completion::status_ptr_with_data(handle, slots, worker) };
        });
    }
}

/// Post a non-blocking put that reports completion through a **raw request
/// handle** rather than ucx-rs's owned request type.
///
/// The worker serialization lock must already be held by the caller (post
/// from inside a `with_worker` closure). The returned handle is `None` when
/// UCX completed the operation inline.
///
/// This uses ucx-rs's deprecated raw-pointer entry point deliberately: the
/// owned API's `OwningRequest` stores the `&Worker` reborrow of the
/// `with_worker` guard and cannot leave the closure it was created in, while
/// a request that must survive between polls needs a handle-only
/// representation. With the empty `RequestParam` used by
/// [`PutmemRequest`]/[`GetmemRequest`] (field mask 0), the raw call passes
/// UCX exactly the parameters the owned API would derive for it; the only
/// difference is the absent `Host` memory-type hint, which leaves UCX to
/// detect host memory itself, as every raw C-API call does.
///
/// # Safety
///
/// `buffer` must stay at a stable address and remain owned by the caller
/// until the request completes (the caller keeps the `Vec` alive), and
/// `endpoint`/`rkey` must belong to the locked worker.
#[allow(deprecated)]
unsafe fn post_raw_put(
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
/// until completion). The worker lock must be held.
#[allow(deprecated)]
unsafe fn post_raw_get(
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

/// Post a non-blocking AMO that reports completion through a **raw request
/// handle**; see [`post_raw_put`] for why the raw entry point is used (the
/// owned AMO API's request cannot leave the `with_worker` closure it was
/// posted in, while the posted-AMO ledger needs a handle-only representation
/// that survives until a later poll or drain).
///
/// The worker serialization lock must already be held. The returned handle
/// is `None` when UCX completed the operation inline (local completion).
/// Unlike the byte transfers, the `params` must carry an explicit element
/// datatype (contig 4 or 8) and, for the swap family, the reply buffer —
/// the caller builds those via [`ucx_sys::RequestParamBuilder`].
///
/// # Safety
///
/// `slots` must stay at a stable address and remain owned by the caller
/// until the request completes (UCX reads the operand, and for the swap
/// family writes the reply, until then), and `endpoint`/`rkey` must belong
/// to the locked worker.
#[allow(deprecated)]
unsafe fn post_raw_amo(
    endpoint: &ep::Ep,
    op: ucx_sys::rma::AtomicOp,
    slots: &[u64; 2],
    address: u64,
    rkey: &ucx_sys::rma::RemoteKey,
    params: &ucx_sys::RequestParam,
) -> Result<Option<ucx_sys::Request>> {
    // SAFETY: see the function-level contract. `count` is 1 element of the
    // datatype width the caller encoded in `params`.
    let pending = unsafe {
        ucx_sys::rma::atomic_op_nbx(
            endpoint,
            op,
            slots.as_ptr().cast(),
            1,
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

/// Poll a raw request handle once; the worker lock must be held (this is
/// only called inside `with_worker`).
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

/// Put raw bytes in the destination PE's symmetric heap without blocking.
///
/// This is the [`putmem`] window entry point: like the blocking form it
/// copies the borrowed slice into an owned buffer, but it posts the UCX
/// operation and returns immediately with a [`PutmemRequest`]. Posting
/// several requests before completing them is what lets bandwidth-style
/// callers keep concurrent transfers in flight (the blocking form measures
/// latency-in-a-loop instead of bandwidth).
///
/// An empty `bytes` yields an already-complete request, mirroring `putmem`'s
/// empty no-op.
pub fn putmem_nb(dst_pe: usize, bytes: &[u8], dst_offset: usize) -> Result<PutmemRequest> {
    crate::init::with_hot(|hot| {
        let (peer, address) = hot_peer_and_address(hot, dst_pe, dst_offset, bytes.len())?;
        hot.transport
            .put_nb(&peer.endpoint, &peer.rkey, bytes.to_vec(), address)
    })
}

/// Get raw bytes from the source PE's symmetric heap without blocking.
///
/// This is the [`getmem`] window entry point: the request owns the
/// destination buffer and [`GetmemRequest::wait`] hands the bytes back once
/// the transfer completes. A zero `len` yields an already-complete request
/// holding an empty buffer, mirroring `getmem`.
pub fn getmem_nb(src_pe: usize, src_offset: usize, len: usize) -> Result<GetmemRequest> {
    crate::init::with_hot(|hot| {
        let (peer, address) = hot_peer_and_address(hot, src_pe, src_offset, len)?;
        hot.transport
            .get_nb(&peer.endpoint, &peer.rkey, len, address)
    })
}

/// View a `Pod` slice as the native-endian bytes `putmem` already transfers.
///
/// Every `Pod` impl is a scalar whose `encode` is `to_ne_bytes`, so the
/// in-memory representation is the wire format. No padding: `SIZE` equals
/// `size_of::<T>()` for the ten impls.
fn pod_as_bytes<T: Pod>(src: &[T]) -> Result<&[u8]> {
    if T::SIZE != std::mem::size_of::<T>() {
        return Err(Error::Internal("Pod SIZE does not match size_of"));
    }
    let len = src
        .len()
        .checked_mul(T::SIZE)
        .ok_or(Error::Usage("typed RMA length overflow"))?;
    // SAFETY: `Pod` is sealed (see `private::Sealed`), so `T` is one of the ten
    // scalar types below. They are `Copy`, have no padding (`SIZE == size_of`),
    // and `encode` writes `to_ne_bytes()`, which is exactly the object
    // representation. The returned slice borrows `src` for the duration of the
    // blocking `putmem` (which waits for the UCX request), so the origin remains
    // valid for the transfer.
    Ok(unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), len) })
}

/// Put typed POD values in native-endian representation.
///
/// The source slice is passed through to UCX without an intermediate
/// encode buffer. Completion still waits inside `putmem` so the borrow
/// remains valid for the transfer.
pub fn put<T: Pod>(dst_pe: usize, src: &[T], dst_offset: usize) -> Result<()> {
    putmem(dst_pe, pod_as_bytes(src)?, dst_offset)
}

/// Get typed POD values after the underlying UCX request has completed.
pub fn get<T: Pod>(src_pe: usize, src_offset: usize, len_elems: usize) -> Result<Vec<T>> {
    let len = len_elems
        .checked_mul(T::SIZE)
        .ok_or(Error::Usage("typed RMA length overflow"))?;
    getmem(src_pe, src_offset, len)?
        .chunks_exact(T::SIZE)
        .map(T::decode)
        .collect()
}

fn complete_amo(
    worker: &ucx_sys::worker::Worker,
    completion: ucx_sys::rma::AmoCompletion<'_>,
) -> Result<()> {
    let Completion::Pending(mut request) = completion else {
        return Ok(());
    };
    loop {
        worker.progress();
        match request.try_complete() {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(status)) => return Err(Error::from(status)),
            Err(still) => request = still,
        }
    }
}

fn complete_fetch<T: ucx_sys::rma::AmoWord>(
    worker: &ucx_sys::worker::Worker,
    completion: ucx_sys::rma::FetchAmoCompletion<'_, T>,
) -> Result<T> {
    let mut request = match completion {
        Completion::Immediate(old) => return Ok(old),
        Completion::Pending(request) => request,
    };
    loop {
        worker.progress();
        match request.try_complete() {
            Ok(Ok(old)) => return Ok(old),
            Ok(Err(status)) => return Err(Error::from(status)),
            Err(still) => request = still,
        }
    }
}

/// Typed AMO operations supported by UCX's 32/64-bit integer surface.
///
/// The `T` type parameter is public so callers can use the generated API with
/// `u32`, `i32`, `u64`, or `i64`; implementations are generated by one macro
/// per width family. Signed implementations preserve the unsigned
/// two's-complement bit pattern.
pub trait AtomicValue: Copy + 'static {
    type Bits: Copy + ucx_sys::rma::AmoWord;
    const SIZE: usize;
    fn bits(self) -> Self::Bits;
    fn from_bits(bits: Self::Bits) -> Self;
    fn add<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
        p: &ucx_sys::RequestParam,
    ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status>;
    fn xor<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
        p: &ucx_sys::RequestParam,
    ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status>;
    fn swap<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
        p: &ucx_sys::RequestParam,
    ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status>;
    fn and<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
        p: &ucx_sys::RequestParam,
    ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status>;
    fn or<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
        p: &ucx_sys::RequestParam,
    ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status>;
    fn cswap<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        expected: Self::Bits,
        replacement: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
        p: &ucx_sys::RequestParam,
    ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status>;
    fn fadd<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
    ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, Self::Bits>, ucx_sys::Status>;
    fn fxor<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
    ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, Self::Bits>, ucx_sys::Status>;
    fn fswap<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
    ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, Self::Bits>, ucx_sys::Status>;
    fn fcswap<'w>(
        ep: &ep::Ep,
        worker: &'w ucx_sys::worker::Worker,
        expected: Self::Bits,
        replacement: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
    ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, Self::Bits>, ucx_sys::Status>;
}

macro_rules! atomic_family {
    ($unsigned:ty, $signed:ty, $add:ident, $xor:ident, $swap:ident, $and:ident, $or:ident, $cswap:ident, $fadd:ident, $fxor:ident, $fswap:ident, $fcswap:ident) => {
        impl AtomicValue for $unsigned {
            type Bits = $unsigned;
            const SIZE: usize = std::mem::size_of::<$unsigned>();
            fn bits(self) -> Self::Bits {
                self
            }
            fn from_bits(v: Self::Bits) -> Self {
                v
            }
            fn add<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                e.$add(w, v, a, k, p)
            }
            fn xor<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                e.$xor(w, v, a, k, p)
            }
            fn swap<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                e.$swap(w, v, a, k, p)
            }
            fn and<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                e.$and(w, v, a, k, p)
            }
            fn or<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                e.$or(w, v, a, k, p)
            }
            fn cswap<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                x: $unsigned,
                y: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                e.$cswap(w, x, y, a, k, p)
            }
            fn fadd<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, $unsigned>, ucx_sys::Status> {
                e.$fadd(w, v, a, k)
            }
            fn fxor<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, $unsigned>, ucx_sys::Status> {
                e.$fxor(w, v, a, k)
            }
            fn fswap<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, $unsigned>, ucx_sys::Status> {
                e.$fswap(w, v, a, k)
            }
            fn fcswap<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                x: $unsigned,
                y: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, $unsigned>, ucx_sys::Status> {
                e.$fcswap(w, x, y, a, k)
            }
        }
        impl AtomicValue for $signed {
            type Bits = $unsigned;
            const SIZE: usize = std::mem::size_of::<$signed>();
            fn bits(self) -> Self::Bits {
                self as $unsigned
            }
            fn from_bits(v: Self::Bits) -> Self {
                v as $signed
            }
            fn add<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                <$unsigned>::add(e, w, v, a, k, p)
            }
            fn xor<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                <$unsigned>::xor(e, w, v, a, k, p)
            }
            fn swap<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                <$unsigned>::swap(e, w, v, a, k, p)
            }
            fn and<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                <$unsigned>::and(e, w, v, a, k, p)
            }
            fn or<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                <$unsigned>::or(e, w, v, a, k, p)
            }
            fn cswap<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                x: $unsigned,
                y: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
                p: &ucx_sys::RequestParam,
            ) -> std::result::Result<ucx_sys::rma::AmoCompletion<'w>, ucx_sys::Status> {
                <$unsigned>::cswap(e, w, x, y, a, k, p)
            }
            fn fadd<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, $unsigned>, ucx_sys::Status> {
                <$unsigned>::fadd(e, w, v, a, k)
            }
            fn fxor<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, $unsigned>, ucx_sys::Status> {
                <$unsigned>::fxor(e, w, v, a, k)
            }
            fn fswap<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, $unsigned>, ucx_sys::Status> {
                <$unsigned>::fswap(e, w, v, a, k)
            }
            fn fcswap<'w>(
                e: &ep::Ep,
                w: &'w ucx_sys::worker::Worker,
                x: $unsigned,
                y: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<ucx_sys::rma::FetchAmoCompletion<'w, $unsigned>, ucx_sys::Status> {
                <$unsigned>::fcswap(e, w, x, y, a, k)
            }
        }
    };
}

atomic_family!(
    u32,
    i32,
    amo_add32,
    amo_xor32,
    amo_swap32,
    amo_and32,
    amo_or32,
    amo_cswap32,
    amo_fadd32,
    amo_fxor32,
    amo_fswap32,
    amo_fcswap32
);
atomic_family!(
    u64,
    i64,
    amo_add64,
    amo_xor64,
    amo_swap64,
    amo_and64,
    amo_or64,
    amo_cswap64,
    amo_fadd64,
    amo_fxor64,
    amo_fswap64,
    amo_fcswap64
);

macro_rules! atomic_op {
    ($name:ident, $method:ident) => {
        pub fn $name<T: AtomicValue>(pe: usize, offset: usize, value: T) -> Result<()> {
            crate::init::with_hot(|hot| {
                let (peer, addr) = hot_peer_and_address(hot, pe, offset, T::SIZE)?;
                // The owned AMO API derives the operand width from the value
                // itself and controls the datatype request field, so a plain
                // parameter carries only flags/callbacks here.
                let params = RequestParamBuilder::new().build();
                let endpoint = &peer.endpoint;
                let rkey = &peer.rkey;
                hot.transport.with_worker(|worker| {
                    let completion =
                        T::$method(endpoint, worker, value.bits(), addr, rkey, &params)
                            .map_err(Error::from)?;
                    complete_amo(worker, completion)
                })
            })
        }
    };
}
atomic_op!(atomic_add, add);
atomic_op!(atomic_xor, xor);
atomic_op!(atomic_swap, swap);
atomic_op!(atomic_and, and);
atomic_op!(atomic_or, or);

pub fn atomic_cswap<T: AtomicValue>(
    pe: usize,
    offset: usize,
    expected: T,
    replacement: T,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (peer, addr) = hot_peer_and_address(hot, pe, offset, T::SIZE)?;
        let params = RequestParamBuilder::new().build();
        let endpoint = &peer.endpoint;
        let rkey = &peer.rkey;
        hot.transport.with_worker(|worker| {
            let completion = T::cswap(
                endpoint,
                worker,
                expected.bits(),
                replacement.bits(),
                addr,
                rkey,
                &params,
            )
            .map_err(Error::from)?;
            complete_amo(worker, completion)
        })
    })
}

// ── SHMEM post-semantics AMOs ──
//
// The `atomic_*` family above is over-strict: SHMEM only guarantees an AMO
// is complete at the next `quiet`/`quiet_pe`, and the per-operation spin the
// strict family performs is measurable (the GUPS gap). The `_post` family
// below posts the request-returning UCX AMO, registers it in the
// transport's posted-AMO ledger, and returns immediately; the ledger is
// polled by every post (bounded) and drained by `quiet`/`quiet_pe`
// (remote completion, exactly SHMEM's contract) and `finalize`.
//
// Note the design deliberately does NOT use ucx-rs's `amo_*_post`
// (`ucp_atomic_post`) family: since UCX 1.13 that call internally waits for
// local completion, so it would reintroduce a per-operation wait (ucx-rs
// PR #234 documents this honestly). The request-returning AMO + this
// ledger is the true zero-wait surface.

/// The destination PE validated once for the post family (the transport
/// records it so `quiet_pe` drains only its own posts).
fn post_target_pe(pe: usize) -> Result<u32> {
    u32::try_from(pe).map_err(|_| Error::Usage("PE number is out of range"))
}

macro_rules! atomic_op_post {
    ($name:ident, $op:ident, $reply:expr) => {
        /// Post `value` into the AMO at `pe`:`offset` with SHMEM post
        /// semantics: return without driving the operation, complete at
        /// [`quiet`]/[`quiet_pe`](crate::rma::quiet_pe).
        ///
        /// The operation is posted to UCX immediately and its request is
        /// registered in the transport's posted-AMO ledger. The ledger is
        /// polled by every subsequent post (so it stays bounded) and freed
        /// by `quiet`/`quiet_pe`, whose endpoint flush also makes the
        /// update remotely visible — exactly SHMEM's "atomic operations are
        /// guaranteed complete after `shmem_quiet`". Unlike the strict
        /// [`atomic_add`], no per-operation completion spin runs.
        ///
        /// A failed earlier post surfaces from the next post or from
        /// `quiet` (completion is where SHMEM reports AMO errors).
        pub fn $name<T: AtomicValue>(pe: usize, offset: usize, value: T) -> Result<()> {
            crate::init::with_hot(|hot| {
                let dst_pe = post_target_pe(pe)?;
                let (peer, address) = hot_peer_and_address(hot, pe, offset, T::SIZE)?;
                let bits = value.bits();
                hot.transport.amo_nb(
                    &peer.endpoint,
                    ucx_sys::rma::AtomicOp::$op,
                    bits,
                    // The swap family requires a reply buffer (owned by the
                    // ledger entry, overwritten with the old value); the
                    // other ops post none.
                    $reply.then_some(bits),
                    address,
                    &peer.rkey,
                    dst_pe,
                )
            })
        }
    };
}
atomic_op_post!(atomic_add_post, Add, false);
atomic_op_post!(atomic_xor_post, Xor, false);
atomic_op_post!(atomic_swap_post, Swap, true);
atomic_op_post!(atomic_and_post, And, false);
atomic_op_post!(atomic_or_post, Or, false);

/// Post a compare-and-swap with SHMEM post semantics; see
/// [`atomic_add_post`] for the completion contract. The remote value is
/// replaced with `replacement` only when it equals `expected`; the old
/// value is discarded (the reply slot is owned by the ledger entry).
/// The fetched old value is never observable: the reply slot stays
/// ledger-owned until the request completes and is then dropped with
/// the entry — there is no fetch surface after `quiet`, same as the
/// strict `atomic_cswap` (which returns `Result<()>`).
pub fn atomic_cswap_post<T: AtomicValue>(
    pe: usize,
    offset: usize,
    expected: T,
    replacement: T,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let dst_pe = post_target_pe(pe)?;
        let (peer, address) = hot_peer_and_address(hot, pe, offset, T::SIZE)?;
        hot.transport.amo_nb(
            &peer.endpoint,
            ucx_sys::rma::AtomicOp::CSwap,
            expected.bits(),
            // CSWAP reads the replacement from the reply buffer (and then
            // writes the old value there); both slots are entry-owned.
            Some(replacement.bits()),
            address,
            &peer.rkey,
            dst_pe,
        )
    })
}

macro_rules! atomic_fetch {
    ($name:ident, $method:ident) => {
        pub fn $name<T: AtomicValue>(pe: usize, offset: usize, operand: T) -> Result<T> {
            crate::init::with_hot(|hot| {
                let (peer, addr) = hot_peer_and_address(hot, pe, offset, T::SIZE)?;
                let endpoint = &peer.endpoint;
                let rkey = &peer.rkey;
                hot.transport.with_worker(|worker| {
                    let completion = T::$method(endpoint, worker, operand.bits(), addr, rkey)
                        .map_err(Error::from)?;
                    Ok(T::from_bits(complete_fetch(worker, completion)?))
                })
            })
        }
    };
}
atomic_fetch!(atomic_fadd, fadd);
atomic_fetch!(atomic_fxor, fxor);
atomic_fetch!(atomic_fswap, fswap);

pub fn atomic_fcswap<T: AtomicValue>(
    pe: usize,
    offset: usize,
    expected: T,
    replacement: T,
) -> Result<T> {
    crate::init::with_hot(|hot| {
        let (peer, addr) = hot_peer_and_address(hot, pe, offset, T::SIZE)?;
        let endpoint = &peer.endpoint;
        let rkey = &peer.rkey;
        hot.transport.with_worker(|worker| {
            let completion = T::fcswap(
                endpoint,
                worker,
                expected.bits(),
                replacement.bits(),
                addr,
                rkey,
            )
            .map_err(Error::from)?;
            Ok(T::from_bits(complete_fetch(worker, completion)?))
        })
    })
}

/// Order RMA operations issued before this call before RMA operations issued afterward.
///
/// This uses UCX's worker-scoped `ucp_worker_fence`, because ucx-rs exposes no
/// per-endpoint fence wrapper. OpenSHMEM defines `shmem_fence` on the default
/// context, so this process-wide ordering is stronger than per-PE ordering.
/// It is not a completion operation: use [`quiet`] when remote data must be
/// complete before proceeding.
///
/// Snapshot read + one worker lock: no lifecycle state is taken.
pub fn fence() -> Result<()> {
    crate::init::with_hot(|hot| hot.transport.fence())
}

/// Flush one endpoint to remote completion inside the caller's `with_worker`
/// hold (the worker lock is required by every UCX call and by the ledger
/// borrow the completion points pair it with).
fn flush_endpoint(
    endpoint: &ep::Ep,
    worker: &ucx_sys::worker::Worker,
    params: &ucx_sys::RequestParam,
) -> Result<()> {
    match endpoint.flush(worker, params).map_err(Error::from)? {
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

/// Complete all outstanding RMA operations on every connected PE.
///
/// This is completion, not merely ordering: each endpoint flush waits until
/// prior RMA has completed remotely. In contrast, [`fence`] only orders RMA
/// before and after the call. Use quiet before observing remote results or
/// reusing data that was the source of a put. This loops over endpoints so
/// PE-specific completion remains explicit.
///
/// This is also the completion point for posted AMOs
/// ([`atomic_add_post`](crate::rma::atomic_add_post) and friends): the flush
/// completes them remotely, then the posted-AMO ledger is drained and every
/// request freed — SHMEM's "guaranteed complete after `shmem_quiet`".
///
/// Lock cost: the endpoint flushes AND the ledger drain run inside ONE
/// `with_worker` hold (the #45 masked-sweep/front-drain semantics are
/// unchanged — see [`UcxTransport::drain_amo_ledger`]); state resolution is
/// a lock-free snapshot read.
pub fn quiet() -> Result<()> {
    crate::init::with_hot(|hot| {
        let params = RequestParamBuilder::new().build();
        let transport = &hot.transport;
        transport.with_worker(|worker| {
            for peer in hot.peers.iter().flatten() {
                flush_endpoint(&peer.endpoint, worker, &params)?;
            }
            // The flushes completed every posted AMO remotely; free their
            // requests (the drain only observes completions here).
            let mut ledger = transport.posted_amos.borrow_mut();
            UcxTransport::drain_locked(&mut ledger, worker, None, None)
        })
    })
}

/// Complete outstanding RMA operations for one PE.
///
/// As [`quiet`], this is the completion point for AMOs posted to `pe`:
/// the endpoint flush completes them remotely and the ledger is drained of
/// that PE's entries (other PEs' in-flight posts are polled but not waited
/// on).
///
/// Lock cost: as [`quiet`] — one snapshot read, one `with_worker` hold for
/// the flush and the scoped drain.
pub fn quiet_pe(pe: usize) -> Result<()> {
    crate::init::with_hot(|hot| {
        let pe = u32::try_from(pe).map_err(|_| Error::Usage("PE number is out of range"))?;
        let peer = hot
            .peers
            .get(pe as usize)
            .and_then(|peer| peer.as_ref())
            .ok_or(Error::Usage("PE number is not in the job"))?;
        let params = RequestParamBuilder::new().build();
        let transport = &hot.transport;
        transport.with_worker(|worker| {
            flush_endpoint(&peer.endpoint, worker, &params)?;
            let mut ledger = transport.posted_amos.borrow_mut();
            UcxTransport::drain_locked(&mut ledger, worker, Some(pe), None)
        })
    })
}

/// Alias for [`quiet`], completing RMA operations for all PEs.
pub fn quiet_all() -> Result<()> {
    quiet()
}

#[cfg(test)]
mod pod_tests {
    use super::*;

    fn roundtrip<T: Pod + PartialEq + std::fmt::Debug>(value: T) {
        let mut bytes = Vec::new();
        value.encode(&mut bytes);
        assert_eq!(T::decode(&bytes).unwrap(), value);
        assert_eq!(bytes.len(), T::SIZE);
        assert_eq!(pod_as_bytes(std::slice::from_ref(&value)).unwrap(), bytes);
    }

    #[test]
    fn pod_covers_all_supported_scalar_types() {
        roundtrip(1_u8);
        roundtrip(-1_i8);
        roundtrip(2_u16);
        roundtrip(-2_i16);
        roundtrip(3_u32);
        roundtrip(-3_i32);
        roundtrip(4_u64);
        roundtrip(-4_i64);
        roundtrip(1.5_f32);
        roundtrip(-2.5_f64);
    }

    #[test]
    fn typed_length_overflow_is_rejected_before_state_lookup() {
        assert!(matches!(get::<u64>(0, 0, usize::MAX), Err(Error::Usage(_))));
    }

    #[test]
    // The public `atomic_*` wrappers and signed bit-pattern casts are runtime-
    // untested pending a multi-PE AMO-capable fixture; the loopback endpoint cannot
    // exercise UCX atomics.
    #[ignore = "loopback self transport cannot execute UCX atomics (no AM handler); requires a multi-PE AMO-capable fixture"]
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
        let packed = ucx_sys::rma::RemoteKey::pack(transport.context(), memh.mem_handle())
            .expect("packed target rkey");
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

    #[test]
    fn atomic_value_dispatch_preserves_signed_bit_patterns_without_ucx() {
        assert_eq!(<i32 as AtomicValue>::from_bits(u32::MAX), -1);
        assert_eq!(<i64 as AtomicValue>::from_bits(u64::MAX), -1);
        assert_eq!(<i32 as AtomicValue>::bits(-1), u32::MAX);
        assert_eq!(<i64 as AtomicValue>::bits(-1), u64::MAX);
        assert_eq!(<u32 as AtomicValue>::SIZE, std::mem::size_of::<u32>());
        assert_eq!(<u64 as AtomicValue>::SIZE, std::mem::size_of::<u64>());
    }
}
