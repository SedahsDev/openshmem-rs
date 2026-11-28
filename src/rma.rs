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
//! The `atomic_*_post` family has the SHMEM semantics through UCX's own
//! completion model: `atomic_add_post` and friends wrap ucx-rs's
//! `amo_*_post` family (ucx-rs PR #234), which calls `ucp_atomic_post`.
//! The operand travels BY VALUE — UCX copies it before returning, so there
//! are no operand buffers to keep alive — and no request handle exists at
//! all. Since UCX 1.13 the call internally waits for the operation's LOCAL
//! completion (a `ucp_rma_wait` progress loop inside libucp), which is
//! exactly OSHMEM's own per-op mechanism. Remote visibility is guaranteed
//! at `quiet`/`quiet_pe`: the `ucp_ep_flush_nbx` (+ wait) those perform
//! completes every outstanding operation **both at the origin and at the
//! target** — the documented UCX flush contract — so after quiet returns,
//! every posted AMO is remotely complete. There is nothing to track, poll,
//! or drain: no request ledger, no high-water bound, and `finalize` needs
//! no implicit posted-AMO quiet beyond the flush its endpoint-close
//! sequence already performs.
//!
//! `atomic_swap_post`/`atomic_cswap_post` are the exception: fetch opcodes
//! are not expressible with `ucp_atomic_post`, so they fold onto the strict
//! waiting family (`atomic_swap`/`atomic_cswap` — complete-in-call, stricter
//! than the post contract) rather than keeping operand/reply-slot tracking
//! machinery alive for two rare operations outside the GUPS hot path.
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
use ucx_sys::worker::{RemoteWorkerAddress, StWorker};
use ucx_sys::{Completion, RequestParamBuilder};

use crate::error::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Outstanding-nb-request ledger, shared between a [`UcxTransport`] and every
/// [`PutmemRequest`]/[`GetmemRequest`] it posted.
///
/// Every request co-owns the transport's UCX worker through an `StWorker`
/// `Arc` clone, and the LAST clone to drop runs `ucp_worker_destroy` — which
/// must never execute against a context that already went through
/// `ucp_cleanup` (the live-found SEGV: worker destroy queried the freed
/// context's `mm` iface in `uct_mm_iface_query`). Requests register on
/// construction and release on drop, so a zero count proves to `finalize`
/// that no worker clone can outlive the context it tears down.
///
/// The counter is only ever touched through atomics so `finalize` can poll
/// it after taking the transport out of the lifecycle state. NOTE (contract
/// change, Single mode): the atomics are a teardown-ordering mechanism,
/// NOT a license for cross-thread request access — requests are posted,
/// tested and dropped on the PE's one owning thread (see
/// [`PutmemRequest`]'s single-thread contract).
#[derive(Debug, Default)]
pub(crate) struct OutstandingRequests {
    count: AtomicUsize,
}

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

/// An owned UCX context and single-thread worker for one OpenSHMEM PE.
///
/// ## The single-thread contract (breaking, supersedes the #45/#47 reviews)
///
/// The worker is created and wrapped as a ucx-rs `StWorker`: UCX granted
/// `ThreadMode::Single`, so the worker has NO internal locking and the
/// binding adds none — [`Self::with_worker`] is a plain reference handout,
/// zero locks per call. Soundness rests entirely on SHMEM's
/// `SHMEM_THREAD_SINGLE` semantics: **every** interaction with this
/// transport — posts, gets, quiet/quiet_pe, held-request `test`/`wait`/drop,
/// `finalize`, and collectives progress — happens on ONE thread per PE,
/// externally serialized by the caller. Concurrent access from another
/// thread is undefined behavior. The #45-review invariant that held
/// `PutmemRequest`/`GetmemRequest` may be tested/dropped from another
/// thread (licensed by the `Serialized`-mode worker mutex) is SUPERSEDED:
/// under Single mode there is no mutex, and cross-thread request access is
/// UB.
///
/// ## Field drop order is load-bearing
///
/// Fields drop in declaration order: the `worker` (an `StWorker`, so only if
/// it holds the LAST `Arc` clone) drops before the `context`. Teardown
/// therefore runs `ucp_worker_destroy` before `ucp_cleanup` — the order UCX
/// requires — and only after [`crate::init::finalize`] has verified through
/// the `OutstandingRequests` ledger that no request still holds a worker
/// clone. Do not reorder these fields.
#[derive(Debug)]
pub struct UcxTransport {
    worker: StWorker,
    #[allow(dead_code)]
    context: Context,
    packed_address: Vec<u8>,
    capabilities: TransportCapabilities,
    /// Teardown ledger for the nb requests this transport posts; see
    /// [`OutstandingRequests`] and [`crate::init::finalize`].
    outstanding: Arc<OutstandingRequests>,
}

// SAFETY (the consumer-boundary assertion): ucx-rs's `StWorker` is
// DELIBERATELY `!Send + !Sync` — Single-mode workers are master-thread-only
// with no internal locking, so the handle itself cannot promise thread
// safety. THIS impl is where the contract gets asserted instead:
// openshmem's documented surface is SHMEM_THREAD_SINGLE — every library
// interaction on one thread per PE, externally serialized by the caller —
// so no field of this transport is ever accessed concurrently while live,
// and the raw UCX pointers inside `StWorker`/`Context` are sound to hold
// here. Under the previous `Serialized` mode this audit leaned on the
// worker mutex; Single mode removes that mutex, so the justification is
// now this contract alone, asserted at the crate boundary (see the
// matching `ShmemState` impls in `crate::init`). `Sync` is required
// because the immutable `HotContext` snapshot shares this transport behind
// an `Arc` for lock-free hot-path reads (see `crate::init`).
unsafe impl Sync for UcxTransport {}
// SAFETY: `Send` is the same assertion as `Sync` above, read for moves:
// a `UcxTransport` (and the `Arc`s that share it — `ShmemState`, the
// `HotContext` snapshot, every held nb request) only ever moves within
// the PE's single thread under the SHMEM_THREAD_SINGLE contract; the
// fields' raw UCX pointers are not touched from any other thread. This
// impl also restores `Send`+`Sync` for `Arc<UcxTransport>` (auto-derived
// from `Send + Sync`), which the `HotContext` static requires.
unsafe impl Send for UcxTransport {}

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
    /// created `ThreadMode::Single` and wrapped in ucx-rs's `StWorker` (a
    /// lock-free handle that verifies the granted mode); all access is then
    /// governed by the single-thread contract on [`UcxTransport`].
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

        // ThreadMode::Single: UCX grants it (the context-level
        // `mt_workers_shared(1)` scaling matches), the worker runs with no
        // internal locking, and StWorker::new verifies the GRANTED mode —
        // if UCX ever hands back anything else, construction fails here
        // instead of the hot path racing a lock that no longer exists.
        let worker_params = ucx_sys::worker::ParamsBuilder::new()
            .thread_mode(ucx_sys::ThreadMode::Single)
            .build();
        let worker = context.worker_create(&worker_params).map_err(Error::from)?;
        let packed_address = worker.pack_address().map_err(Error::from)?.to_vec();
        let worker = StWorker::new(worker).map_err(Error::from)?;
        Ok(Self {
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
    /// request's `StWorker` clone outlives the UCX context.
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
    /// on the owning thread.
    ///
    /// Current ucx-rs has no single-request wait: an operation hands back a
    /// [`Completion`] whose pending arm owns the data, and the caller
    /// progresses the worker and polls `try_complete`. The closure receives
    /// the [`ucx_sys::worker::Worker`] directly (no lock is taken — the
    /// single-thread contract on [`UcxTransport`] is what makes the whole
    /// drive loop sound), so posting and completion happen inside one
    /// `with_worker` closure. The loop is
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
        self.worker.with(|worker| {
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

    /// Run `operation` against the underlying worker — **no lock**.
    ///
    /// This is a plain reference handout through the `StWorker`: the hot
    /// path takes zero locks per call. Sound under the single-thread
    /// contract documented on [`UcxTransport`] (the caller — this crate's
    /// API surface — is externally serialized per PE); calling it from any
    /// thread other than the PE's owning thread is undefined behavior.
    pub(crate) fn with_worker<F, T>(&self, operation: F) -> T
    where
        F: FnOnce(&ucx_sys::worker::Worker) -> T,
    {
        self.worker.with(operation)
    }

    /// Clone the single-thread worker handle.
    ///
    /// An [`StWorker`] clone co-owns the underlying UCX worker (it is an
    /// `Arc`), so the raw request handles held by
    /// [`PutmemRequest`]/[`GetmemRequest`] keep referring to a live worker
    /// allocation for as long as the requests exist. The handles themselves
    /// are only ever used inside `with_worker` closures on that clone, on
    /// the PE's one owning thread (the single-thread contract — there is no
    /// lock, so cross-thread request access is UB; see
    /// [`PutmemRequest`]'s contract note).
    pub(crate) fn clone_worker(&self) -> ucx_sys::worker::StWorker {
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
        // Post on the owning thread and keep only the RAW request handle.
        // ucx-rs's `OwningRequest` stores the `&Worker` reborrow of the
        // `with_worker` closure, so it cannot leave this closure soundly (its
        // own compile_fail doctest pins exactly that escape); a request that
        // must survive between polls holds the plain handle instead, and
        // every later touch (poll, progress, cancel, free) runs inside
        // `with_worker` again on the same owning thread — see
        // `PutmemRequest`. The closure's `_worker`
        // binding exists for the single-thread contract, not to be used.
        let request = self.worker.with(|_worker| {
            // SAFETY: this closure runs on the PE's owning thread
            // (single-thread contract); `data` is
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
        // As `put_nb`: post on the owning thread, keep only the raw handle.
        let request = self.worker.with(|_worker| {
            // SAFETY: as the put path — the owning thread runs this closure,
            // `bytes` is owned below at a stable heap address for the life of
            // the request, and `endpoint`/`rkey` belong to this worker.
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

    /// The transport must run its worker in `ThreadMode::Single` after init
    /// (queried through the `StWorker`, which also verified it at
    /// construction): the entire zero-lock hot path — `with_worker` as a
    /// plain reference handout, no binding mutex, no UCX internal mutex —
    /// is only sound under the granted Single mode plus the crate's
    /// single-thread contract. If UCX ever hands back a different mode,
    /// this fails next to `UcxTransport::new`'s own `StWorker::new`
    /// refusal instead of the hot path silently racing a lock that no
    /// longer exists.
    #[test]
    fn transport_runs_the_worker_in_single_thread_mode() {
        let transport = UcxTransport::new(1).expect("UCX RMA context and worker");
        let mode = transport
            .with_worker(|worker| {
                worker
                    .query(ucx_sys::worker::WorkerAttrFields::THREAD_MODE)
                    .map_err(Error::from)
            })
            .expect("thread-mode query")
            .thread_mode
            .expect("THREAD_MODE was requested in the query mask");
        assert_eq!(mode, ucx_sys::ThreadMode::Single);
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
    /// fail-safe entirely on the owning thread and still free the request
    /// (not leak it) when the operation completes. This is the path a panic
    /// during `wait()` unwinds into.
    ///
    /// `put_nb` posts with default parameters, which let UCX complete a
    /// small loopback put inline — so the in-flight state is forced the same
    /// way the deferred-completion test above forces it: a raw
    /// `NO_IMM_CMPL` post with the contiguous-bytes datatype workaround
    /// ucx-rs's owned API derives for `NO_IMM_CMPL` posts.
    #[test]
    fn dropping_an_in_flight_nb_put_runs_the_thread_local_fail_safe() {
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

        // Post on the owning thread through the same raw entry point `put_nb`
        // uses, with the forced-deferred parameters, and hold the request in
        // flight inside a `PutmemRequest`.
        let request = transport
            .with_worker(|_worker| {
                // SAFETY: this runs on the owning thread (single-thread
                // contract), `source` is owned below at a stable heap
                // address, and the endpoint/rkey belong to this worker.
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
    /// `GetmemRequest` must run the fail-safe on the owning thread and leave the
    /// worker usable afterwards.
    #[test]
    fn dropping_an_in_flight_nb_get_runs_the_thread_local_fail_safe() {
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
                // SAFETY: this runs on the owning thread (single-thread
                // contract), `buffer` is owned below at a stable heap
                // address, and the endpoint/rkey belong to this worker.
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
        // request co-owns the UCX worker through its `StWorker` clone, and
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
    /// `StWorker` clone; `finalize` waits for the teardown ledger to drain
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
    /// instead of racing the request's later `StWorker` drop against the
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

    /// Drive one UCX progress round while a test polls, as any active
    /// SHMEM program would (every SHMEM API call progresses the transport).
    ///
    /// A PE that only sleeps never services its incoming transport queues,
    /// and on this stack a quiescent PE stalls its PEERS: operations the
    /// transport could not complete inline wait for the destination to
    /// progress, so a sleeping poller deadlocks a predecessor's quiet or
    /// completion spin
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
    /// Posts a batch of AMOs with NO quiet between posts, then makes
    /// `quiet` the remote-visibility point and verifies the VALUES:
    /// every PE posts `AMOS` adds of 1 to its successor's slot, so after
    /// quiet each PE's own slot must read exactly `AMOS` (remote
    /// completion from the predecessor, observed locally) and a `get` from the
    /// successor's slot must read exactly `AMOS` too (this PE's posts are
    /// remotely complete). This is the SHMEM contract the `_post` family
    /// exists for: with the flush-driven design (`ucp_atomic_post` +
    /// quiet's `ucp_ep_flush_nbx`) there is no ledger to inspect — the
    /// test asserts the quiet semantics itself, the values.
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

        // The batch: every post is a `ucp_atomic_post` (locally complete
        // inside the call, no request handle, nothing to track) and remote
        // visibility stays deferred until quiet — no completion wait the
        // caller can observe happens between posts.
        for _ in 0..AMOS {
            crate::rma::atomic_add_post::<u64>(peer, offset, 1).expect("post AMO");
        }

        // Completion point: quiet's endpoint flushes complete every posted
        // AMO remotely (origin AND target — the flush contract).
        crate::rma::quiet().expect("quiet completes the posted AMOs");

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
    /// the successor only, `quiet_pe(peer)` must flush that endpoint so
    /// every posted update is remotely complete — with the flush-driven
    /// design the proof is the VALUE: the predecessor's batch must be
    /// fully visible in my own slot (nothing else would flush it).
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs"]
    fn dvm_quiet_pe_completes_posted_amos() {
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
        crate::rma::quiet_pe(peer).expect("quiet_pe flushes and completes");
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
    /// `quiet_pe`'s scoping with MIXED-PE posted work: PE0 posts a burst
    /// to PE1 and then ONE post to PE2, then `quiet_pe(2)` must complete
    /// the PE2 work. What this test ASSERTS is the scoped value contract:
    /// a get of PE2's slot returns the posted add immediately after
    /// `quiet_pe(2)`, and both PEs' slots hold their exact expected
    /// values after the later full `quiet`.
    ///
    /// What it does NOT assert: that PE1's burst was still incomplete
    /// when `quiet_pe(2)` returned. On this host's sm transport every post
    /// completes inline inside `ucp_atomic_post`, and any flush wait
    /// progresses the whole worker (retiring other endpoints' ops as a
    /// side effect), so incompleteness is not observable here. The
    /// non-coupling property is STRUCTURAL — `ucp_ep_flush_nbx` waits on
    /// that one endpoint's outstanding set and there is no shared queue
    /// to couple PEs (the #45 front-only-drain failure mode). A coupling
    /// regression manifests as `quiet_pe(2)` hanging on PE1's in-flight
    /// work; on an inline-completing transport that hang detector is
    /// vacuous, and this test then proves only the value contract above.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 3 AMO-capable PEs"]
    fn dvm_quiet_pe_completes_only_its_target() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        if n < 3 {
            // The mixed-PE case needs two distinct foreign PEs; below 3
            // every post is same-PE or loopback, so skip instead of
            // proving a weaker claim.
            eprintln!(
                "dvm_quiet_pe_completes_only_its_target: needs >= 3 PEs, \
                 skipping (saw {n})"
            );
            crate::init::finalize().expect("PMIx finalize");
            return;
        }
        const BURST: usize = 4_096;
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
            // Burst to PE1 first, then ONE post to PE2.
            for _ in 0..BURST {
                crate::rma::atomic_add_post::<u64>(1, offset, 1).expect("burst post to PE1");
            }
            crate::rma::atomic_add_post::<u64>(2, offset, 1).expect("post to PE2");
            // The assertion under test: quiet_pe(2) flushes ONLY PE2's
            // endpoint. A design that coupled quiet_pe(2) to PE1's
            // in-flight work (the #45 front-only-drain failure mode)
            // hangs HERE; the flush-driven design returns as soon as
            // PE2's own outstanding set is empty.
            let started = std::time::Instant::now();
            crate::rma::quiet_pe(2).expect("quiet_pe(2) ignores PE1's burst");
            eprintln!("quiet_pe(2) returned in {:?}", started.elapsed());
            // Remote completion of the single post: quiet_pe(2)'s flush
            // guarantees it, so a get through the library must see it.
            let observed = crate::rma::get::<u64>(2, offset, 1).expect("read PE2 slot");
            assert_eq!(observed[0], 1, "PE2's posted add landed remotely");
        }

        // Every PE settles: full quiet completes the remaining burst and
        // proves where the adds landed. After the settled barrier all
        // posts are complete everywhere, so the local reads are
        // deterministic: PE1's slot received the BURST, PE2's slot the
        // single add, PE0's nothing.
        crate::rma::quiet().expect("quiet completes the rest");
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
    /// with the flush-driven design the posted family's per-op cost is
    /// the `ucp_atomic_post` call itself (libucp's internal local-completion
    /// wait), and remote completion is the single `quiet` flush; the strict
    /// family pays the per-operation request wait wherever UCX does not
    /// complete the AMO inline. Not a committed probe: it also asserts the
    /// posted values, so it fails rather than silently producing numbers.
    ///
    /// Transport caveat, learned on the 2-PE same-node DVM: over the sm
    /// transport both families complete locally without a spin, so the
    /// posted family's win there is the removed request/ledger bookkeeping
    /// (see the PR body for the measured numbers). The wait the design
    /// removes is real where the AMO does not complete inline — the
    /// transports and batch sizes the GUPS shootout exercises.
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
        // strict family in BOTH batches stalls identically, a rank's
        // `quiet` flush never completing while its peers progress. 10k
        // per batch keeps the 3-PE ring green (verified over repeated
        // runs).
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
            let run_posted = || {
                let start = Instant::now();
                for _ in 0..ops {
                    crate::rma::atomic_add_post::<u64>(peer, offset, 1).expect("post AMO");
                }
                let posts = start.elapsed();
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
            "PE {pe}: posted family = ucp_atomic_post per op (local completion inside libucp) \
             + one flush at quiet; no ledger exists"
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
/// `Drop::drop`, while the worker is alive), then the request's `StWorker`
/// clone is destroyed, and only then does the slot release. A zero ledger
/// count therefore guarantees that no request worker clone can outlive the
/// UCX context — the invariant `crate::init::finalize`'s drain relies on.
/// (Releasing inside `Drop::drop` instead would publish count == 0 while
/// the clone is still in the field: a finalize on the owning thread would
/// tear the context down and the field drop would then run
/// `ucp_worker_destroy` on freed memory.)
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
///   ([`ucx_sys::worker::StWorker`], an `Arc`), and
/// * a clone of the transport's `OutstandingRequests` teardown ledger,
///   released in `Drop` so [`crate::init::finalize`] can prove no worker
///   clone outlives the UCX context it destroys.
///
/// ## Single-thread contract (BREAKING — supersedes the #45 review)
///
/// The handle is only ever touched inside `with_worker` closures **on the
/// PE's one owning thread**: the worker runs UCX `ThreadMode::Single`
/// behind a lock-free `StWorker`, so there is no mutex anywhere on this
/// path. Testing or dropping this request from another thread is
/// **undefined behavior** — under Single mode UCX itself has no internal
/// locking. The pre-Single review invariant that a held request could be
/// tested/dropped from any thread (sound only because the
/// `Serialized`-mode worker mutex serialized every touch) no longer holds
/// and is explicitly superseded by this note: post, poll, complete and drop
/// the request on the thread that created it. The worker allocation itself
/// outlives the request through the shared [`StWorker`] handle. Poll with
/// [`Self::test`] or drive to completion with [`Self::wait`].
///
/// ## Progress guarantee
///
/// [`Self::test`] drives one round of worker progress before polling, so a
/// plain `while !request.test()? {}` loop can never starve the transport
/// (the SOS `complete_op` model; see the crate-level docs).
///
/// ## Dropping in flight
///
/// Dropping an incomplete request runs ucx-rs's own request fail-safe on
/// the owning thread: the request is canceled and the worker
/// progressed for a bounded budget; on timeout the request and its buffer
/// are leaked rather than freed under UCX. Completing requests with
/// [`Self::wait`] is the supported pattern.
#[derive(Debug)]
pub struct PutmemRequest {
    /// The in-flight put. `None` once complete (or when the post
    /// short-circuited: empty payload or inline UCX completion). Only
    /// touched inside `with_worker` on the owning thread.
    request: Option<ucx_sys::Request>,
    /// The source bytes, read by UCX until the request completes.
    buffer: Vec<u8>,
    /// Co-owns the UCX worker; every request-handle use runs through this.
    worker: ucx_sys::worker::StWorker,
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
        worker: ucx_sys::worker::StWorker,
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
    /// after completion — from the owning thread (see the type-level
    /// single-thread contract).
    pub fn test(&mut self) -> Result<bool> {
        let Some(request) = self.request.take() else {
            return Ok(true);
        };
        // SAFETY of the handle touch: this closure runs on the PE's owning
        // thread (the single-thread contract — no lock exists or is
        // needed); the request was posted on this worker, whose
        // allocation this request co-owns.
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

    /// Drive progress until the put completes.
    pub fn wait(&mut self) -> Result<()> {
        while !self.test()? {}
        Ok(())
    }
}

impl Drop for PutmemRequest {
    /// Fail-safe for an in-flight put: run ucx-rs's `OwningRequest::drop`
    /// semantics (cancel, bounded progress, leak on timeout) on the owning
    /// thread — no lock exists to hold (the single-thread contract is what
    /// makes the cancel/progress loop sound). This is the path a panic
    /// during [`Self::wait`] unwinds into.
    fn drop(&mut self) {
        // The ledger slot is NOT released here: it lives in the
        // `outstanding` field, whose own Drop runs after `worker`'s field
        // drop (declaration order). Releasing here would publish count == 0
        // while this request's worker clone is still alive, and a
        // finalize on the owning thread could tear
        // the context down before the clone dies.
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

/// A posted non-blocking `getmem`, owning its in-flight destination buffer.
///
/// Posted by [`getmem_nb`]. The request owns the destination buffer until
/// UCX has filled it; [`Self::wait`] hands the bytes back. Poll-only
/// consumers can use [`Self::test`] and retrieve the data with
/// [`Self::wait`] (which returns immediately once complete).
///
/// Same raw-handle/`with_worker` discipline, progress-guarantee, and
/// drop-in-flight fail-safe as [`PutmemRequest`]: the request handle is
/// only touched inside `with_worker` closures **on the PE's one owning
/// thread** — under the Single-mode worker there is no lock, so
/// cross-thread `test`/`wait`/drop is undefined behavior (see
/// [`PutmemRequest`]'s single-thread contract, which this type shares).
#[derive(Debug)]
pub struct GetmemRequest {
    /// The in-flight get. Only touched inside `with_worker` on the owning
    /// thread.
    request: Option<ucx_sys::Request>,
    /// The in-flight destination buffer (UCX writes into it); moved to
    /// `data` on completion.
    buffer: Option<Vec<u8>>,
    /// The received bytes, present once the request completes.
    data: Option<Vec<u8>>,
    /// Co-owns the UCX worker; every request-handle use runs through this.
    worker: ucx_sys::worker::StWorker,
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
        worker: ucx_sys::worker::StWorker,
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
    /// back the bytes. Polling is safe to call after completion — from the
    /// owning thread (the single-thread contract shared with
    /// [`PutmemRequest`]).
    pub fn test(&mut self) -> Result<bool> {
        let Some(request) = self.request.take() else {
            return Ok(true);
        };
        // SAFETY of the handle touch: as in `PutmemRequest::test` — the
        // closure runs on the PE's owning thread (no lock exists; the
        // single-thread contract is the safety story) and the worker
        // outlives this request.
        let (still, outcome) = self.worker.with(|worker| {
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
    /// Fail-safe for an in-flight get: as `PutmemRequest::drop`, on the
    /// owning thread (no lock — the single-thread contract) — cancel,
    /// bounded progress, leak request and buffer on timeout.
    fn drop(&mut self) {
        // Ledger slot releases via its own field Drop, after the worker
        // clone dies — as `PutmemRequest::drop` (see `LedgerSlot`).
        let Some(request) = self.request.take() else {
            return;
        };
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        self.worker.with(|worker| {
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

/// Post a non-blocking put that reports completion through a **raw request
/// handle** rather than ucx-rs's owned request type.
///
/// The caller must be on the PE's owning thread (post from inside a
/// `with_worker` closure — under the Single-mode worker there is no lock;
/// the single-thread contract is the safety story). The returned handle is
/// `None` when UCX completed the operation inline.
///
/// This uses ucx-rs's deprecated raw-pointer entry point deliberately: the
/// owned API's `OwningRequest` stores the `&Worker` reborrow of the
/// `with_worker` closure and cannot leave the closure it was created in, while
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
/// `endpoint`/`rkey` must belong to this worker.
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
/// until completion). The caller must be on the PE's owning thread (the
/// single-thread contract — no lock exists).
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

/// Poll a raw request handle once; the caller must be on the PE's owning
/// thread — the single-thread contract is the safety story (there is no
/// lock; this is only called inside `with_worker`).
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
    /// `ucp_atomic_post` ADD — operand by value, local completion inside
    /// the call, no request handle (see the `atomic_*_post` family).
    fn post_add(
        ep: &ep::Ep,
        worker: &ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
    ) -> std::result::Result<(), ucx_sys::Status>;
    /// `ucp_atomic_post` XOR; see [`AtomicValue::post_add`].
    fn post_xor(
        ep: &ep::Ep,
        worker: &ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
    ) -> std::result::Result<(), ucx_sys::Status>;
    /// `ucp_atomic_post` AND; see [`AtomicValue::post_add`].
    fn post_and(
        ep: &ep::Ep,
        worker: &ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
    ) -> std::result::Result<(), ucx_sys::Status>;
    /// `ucp_atomic_post` OR; see [`AtomicValue::post_add`].
    fn post_or(
        ep: &ep::Ep,
        worker: &ucx_sys::worker::Worker,
        operand: Self::Bits,
        addr: u64,
        key: &ucx_sys::rma::RemoteKey,
    ) -> std::result::Result<(), ucx_sys::Status>;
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
    ($unsigned:ty, $signed:ty, $add:ident, $xor:ident, $swap:ident, $and:ident, $or:ident, $post_add:ident, $post_xor:ident, $post_and:ident, $post_or:ident, $cswap:ident, $fadd:ident, $fxor:ident, $fswap:ident, $fcswap:ident) => {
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
            fn post_add(
                e: &ep::Ep,
                w: &ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<(), ucx_sys::Status> {
                e.$post_add(w, v, a, k)
            }
            fn post_xor(
                e: &ep::Ep,
                w: &ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<(), ucx_sys::Status> {
                e.$post_xor(w, v, a, k)
            }
            fn post_and(
                e: &ep::Ep,
                w: &ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<(), ucx_sys::Status> {
                e.$post_and(w, v, a, k)
            }
            fn post_or(
                e: &ep::Ep,
                w: &ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<(), ucx_sys::Status> {
                e.$post_or(w, v, a, k)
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
            fn post_add(
                e: &ep::Ep,
                w: &ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<(), ucx_sys::Status> {
                <$unsigned>::post_add(e, w, v, a, k)
            }
            fn post_xor(
                e: &ep::Ep,
                w: &ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<(), ucx_sys::Status> {
                <$unsigned>::post_xor(e, w, v, a, k)
            }
            fn post_and(
                e: &ep::Ep,
                w: &ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<(), ucx_sys::Status> {
                <$unsigned>::post_and(e, w, v, a, k)
            }
            fn post_or(
                e: &ep::Ep,
                w: &ucx_sys::worker::Worker,
                v: $unsigned,
                a: u64,
                k: &ucx_sys::rma::RemoteKey,
            ) -> std::result::Result<(), ucx_sys::Status> {
                <$unsigned>::post_or(e, w, v, a, k)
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
    amo_add32_post,
    amo_xor32_post,
    amo_and32_post,
    amo_or32_post,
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
    amo_add64_post,
    amo_xor64_post,
    amo_and64_post,
    amo_or64_post,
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
// below wraps ucx-rs's `amo_*_post` (`ucp_atomic_post`, ucx-rs PR #234):
// the operand travels BY VALUE (no operand slots to keep alive), no
// request handle exists, and since UCX 1.13 libucp internally waits for
// LOCAL completion before returning — exactly the per-op mechanism OSHMEM
// itself uses. Remote completion stays where SHMEM puts it: `quiet`/
// `quiet_pe` perform `ucp_ep_flush_nbx` (+ wait), which UCX documents as
// completing every outstanding operation at the origin AND the target, so
// after the flush returns every posted AMO IS remotely complete. Nothing
// is tracked: no ledger, no front-poll, no high-water bound, no drain —
// this deletes the entire #45 ledger subsystem.

macro_rules! atomic_op_post {
    ($name:ident, $method:ident) => {
        /// Post `value` into the AMO at `pe`:`offset` with SHMEM post
        /// semantics: guaranteed remotely complete at
        /// [`quiet`]/[`quiet_pe`](crate::rma::quiet_pe).
        ///
        /// The call is a `ucp_atomic_post`: UCX copies the operand by
        /// value, and the call returns after the operation's LOCAL
        /// completion (libucp's internal wait — the same per-op mechanism
        /// OSHMEM uses). No request handle exists, so there is nothing
        /// to track or drain; remote visibility is the endpoint flush
        /// `quiet`/`quiet_pe` performs, which completes the operation at
        /// the target too — exactly SHMEM's "atomic operations are
        /// guaranteed complete after `shmem_quiet`". Unlike the strict
        /// [`atomic_add`], no per-operation REQUEST wait or completion
        /// machinery runs above UCX.
        ///
        /// **Do not call from a UCX callback.** The call re-enters
        /// `ucp_worker_progress` inside libucp, and UCX forbids driving a
        /// worker's progress from a callback already running in that
        /// worker's progress context (the crate-level callback rules).
        /// Under the Single-mode worker there is no binding lock to
        /// deadlock on — the rule is now UCX's own re-entrancy contract,
        /// not a mutex side effect.
        ///
        /// `Err` covers both immediate rejection (unsupported
        /// operation, invalid key, ...) and the LOCAL completion status
        /// libucp's internal wait returns — a locally-failed post is
        /// reported here. `Ok` means locally complete, NOT remotely
        /// visible; remote errors surface at the next
        /// [`quiet`]/[`quiet_pe`](crate::rma::quiet_pe) flush.
        pub fn $name<T: AtomicValue>(pe: usize, offset: usize, value: T) -> Result<()> {
            crate::init::with_hot(|hot| {
                let (peer, addr) = hot_peer_and_address(hot, pe, offset, T::SIZE)?;
                let endpoint = &peer.endpoint;
                let rkey = &peer.rkey;
                hot.transport.with_worker(|worker| {
                    T::$method(endpoint, worker, value.bits(), addr, rkey).map_err(Error::from)
                })
            })
        }
    };
}
atomic_op_post!(atomic_add_post, post_add);
atomic_op_post!(atomic_xor_post, post_xor);
atomic_op_post!(atomic_and_post, post_and);
atomic_op_post!(atomic_or_post, post_or);

/// Post a swap with SHMEM post semantics; see [`atomic_add_post`].
///
/// `ucp_atomic_post` supports no fetch opcodes, so this folds onto the
/// strict [`atomic_swap`]: the call completes the swap in-full before
/// returning, which is STRICTER than the post contract (a guarantee, not
/// a violation — "complete at quiet" is a lower bound). Swap is rare and
/// outside the GUPS hot path, so this is the least-machinery choice: it
/// deletes the operand/reply-slot tracking the #45 ledger existed to
/// provide for the fetch family. The old value is discarded, same as the
/// strict `atomic_swap` (which returns `Result<()>`).
pub fn atomic_swap_post<T: AtomicValue>(pe: usize, offset: usize, value: T) -> Result<()> {
    atomic_swap(pe, offset, value)
}

/// Post a compare-and-swap with SHMEM post semantics; see
/// [`atomic_swap_post`] for why this folds onto the strict family.
/// The remote value is replaced with `replacement` only when it equals
/// `expected`; the old value is discarded (as the strict `atomic_cswap`,
/// which returns `Result<()>`).
pub fn atomic_cswap_post<T: AtomicValue>(
    pe: usize,
    offset: usize,
    expected: T,
    replacement: T,
) -> Result<()> {
    atomic_cswap(pe, offset, expected, replacement)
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
/// Snapshot read + the fence call: no lock is taken anywhere (the
/// single-thread contract replaces the old worker mutex).
pub fn fence() -> Result<()> {
    crate::init::with_hot(|hot| hot.transport.fence())
}

/// Flush one endpoint to remote completion on the caller's `with_worker`
/// thread (no lock exists under the Single-mode worker; the flush is
/// what `quiet`/`quiet_pe` complete posted AMOs with — the flush contract
/// covers all outstanding operations at origin and target).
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
/// ([`atomic_add_post`](crate::rma::atomic_add_post) and friends): the
/// `ucp_ep_flush_nbx` (+ wait) each endpoint performs completes every
/// outstanding operation **both at the origin and at the target** (the
/// documented UCX flush contract), so after this returns every posted AMO
/// is remotely complete — SHMEM's "guaranteed complete after
/// `shmem_quiet`". With the flush-driven post design there is no ledger to
/// drain: `ucp_atomic_post` holds no request handle, so the flush IS the
/// whole completion story.
///
/// Lock cost: ZERO — one lock-free snapshot read, then the endpoint flushes
/// run through the `StWorker`'s plain reference handout (the Single-mode
/// worker has no mutex, and the binding adds none).
pub fn quiet() -> Result<()> {
    crate::init::with_hot(|hot| {
        let params = RequestParamBuilder::new().build();
        let transport = &hot.transport;
        transport.with_worker(|worker| {
            for peer in hot.peers.iter().flatten() {
                flush_endpoint(&peer.endpoint, worker, &params)?;
            }
            Ok(())
        })
    })
}

/// Complete outstanding RMA operations for one PE.
///
/// As [`quiet`], this is the completion point for AMOs posted to `pe`:
/// the endpoint flush completes them at the origin AND the target, so
/// every posted AMO addressed to `pe` is remotely complete when this
/// returns. The flush is per-endpoint and waits only on that endpoint's
/// outstanding set, so it cannot block on work destined for another PE.
///
/// Lock cost: as [`quiet`] — one snapshot read, zero locks (the
/// Single-mode worker has no mutex).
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
        transport.with_worker(|worker| flush_endpoint(&peer.endpoint, worker, &params))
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
