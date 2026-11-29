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
//! Transport selection and cross-node endpoint exchange are intentionally
//! left to the bootstrap ([`crate::bootstrap`]); the address blob the
//! exchange carries is [`UcxTransport`]'s own packed
//! worker address. A successful `UcxTransport::new` only claims that UCX
//! accepted the RMA context features on this process.

use std::sync::Arc;

use ucx_sys::context;
use ucx_sys::context::Context;
use ucx_sys::ep;
use ucx_sys::worker::{RemoteWorkerAddress, StWorker};
use ucx_sys::{Completion, RequestParamBuilder};

use crate::error::{Error, Result};
use crate::transport::{OutstandingRequests, Transport, TransportCapabilities};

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
///
/// This type is `!Send + !Sync` (see the impl-site comment below): a
/// transport embeds a master-thread-only `StWorker`, and safe code must
/// not be able to move it to another thread.
///
/// ```compile_fail
/// use openshmem::transport::ucx::UcxTransport;
/// fn assert_send<T: Send>() {}
/// assert_send::<UcxTransport>();
/// ```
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

// Deliberately NO `unsafe impl Send`/`Sync` here. This type is PUBLIC with
// a safe constructor and safe `&self` methods, and its `StWorker` field is
// master-thread-only (Single mode: create, use, and drop on the worker's
// creating thread). An `unsafe impl Send` would let safe code move a
// transport to another thread and drop it there — a Single violation all
// by itself — and an `unsafe impl Sync` would license concurrent calls to
// safe `&self` methods from two threads. That is exactly the hole the
// ucx-rs #235 review closed on `StWorker`; a public wrapper must not
// re-open it one type up. The transport stays `!Send + !Sync`.
//
// Nothing actually needs these impls: `HotContext`'s snapshot and the
// `STATE` static publish through `AtomicPtr`/`OnceLock` whose own
// bounds do not consult this type's fields (the `ShmemState: Send`
// assertion in `crate::init` is unconditional), and every use happens
// on the PE's single thread under the crate's SHMEM_THREAD_SINGLE
// contract. Held nb requests (`PutmemRequest`/`GetmemRequest`) embed
// the `StWorker` clone directly and correctly stay `!Send`.

// Sealing: the only backend this crate compiles today. Closing the impl set
// keeps the trait's surface an internal contract (see the `transport`
// module docs); the upcoming compile-time transport option widens it.
impl crate::transport::private::Sealed for UcxTransport {}

impl UcxTransport {
    /// Return the capability decision made during construction.
    pub fn capabilities(&self) -> TransportCapabilities {
        self.capabilities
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
}

impl Transport for UcxTransport {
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
    fn new(estimated_num_eps: usize) -> Result<Self> {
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

    /// The packed worker address for the bootstrap exchange; the blob format
    /// is UCX's own (see the [`crate::transport`] module docs).
    fn packed_address(&self) -> &[u8] {
        &self.packed_address
    }

    /// Create an endpoint addressed to a peer's packed worker address (the
    /// opaque blob [`Self::packed_address`] published through the bootstrap
    /// channel).
    fn create_endpoint(&self, address: &[u8]) -> Result<ep::Ep> {
        let address = RemoteWorkerAddress::new(address.to_vec());
        self.worker
            .create_ep(ep::ParamsBuilder::new().address(&address).build())
            .map_err(Error::from)
    }

    /// The transport's outstanding-nb-request ledger.
    ///
    /// [`crate::init::finalize`] waits for this count to reach zero before
    /// dropping the transport (worker, then context), guaranteeing no
    /// request's `StWorker` clone outlives the UCX context.
    fn outstanding_requests(&self) -> Arc<OutstandingRequests> {
        Arc::clone(&self.outstanding)
    }

    /// Borrow the UCX context for registration and key packing.
    fn context(&self) -> &context::Context {
        &self.context
    }

    /// Run `operation` against the underlying worker — **no lock**.
    ///
    /// This is a plain reference handout through the `StWorker`: the hot
    /// path takes zero locks per call. Sound under the single-thread
    /// contract documented on [`UcxTransport`] (the caller — this crate's
    /// API surface — is externally serialized per PE); calling it from any
    /// thread other than the PE's owning thread is undefined behavior.
    fn with_worker<F, T>(&self, operation: F) -> T
    where
        F: FnOnce(&ucx_sys::worker::Worker) -> T,
    {
        self.worker.with(operation)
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

    /// Clone the single-thread worker handle.
    ///
    /// An [`StWorker`] clone co-owns the underlying UCX worker (it is an
    /// `Arc`), so the raw request handles held by
    /// [`crate::rma::PutmemRequest`]/[`crate::rma::GetmemRequest`] keep referring to a live worker
    /// allocation for as long as the requests exist. The handles themselves
    /// are only ever used inside `with_worker` closures on that clone, on
    /// the PE's one owning thread (the single-thread contract — there is no
    /// lock, so cross-thread request access is UB; see
    /// [`crate::rma::PutmemRequest`]'s contract note).
    fn clone_worker(&self) -> ucx_sys::worker::StWorker {
        self.worker.clone()
    }

    /// Post an ownership-transferring non-blocking put on `endpoint`.
    ///
    /// An empty `data` short-circuits to an already-complete request (no UCX
    /// operation is posted), mirroring `putmem`'s empty no-op. The returned
    /// request owns the source buffer until completion; an inline (immediate)
    /// UCX completion is reported as an already-complete request.
    fn put_nb(
        &self,
        endpoint: &ep::Ep,
        rkey: &ucx_sys::rma::RemoteKey,
        data: Vec<u8>,
        address: u64,
    ) -> Result<crate::rma::PutmemRequest> {
        let worker = self.clone_worker();
        let outstanding = self.outstanding_requests();
        if data.is_empty() {
            return Ok(crate::rma::PutmemRequest::new(
                None,
                Vec::new(),
                worker,
                outstanding,
            ));
        }
        let params = RequestParamBuilder::new().build();
        // Post on the owning thread and keep only the RAW request handle.
        // ucx-rs's `OwningRequest` stores the `&Worker` reborrow of the
        // `with_worker` closure, so it cannot leave this closure soundly (its
        // own compile_fail doctest pins exactly that escape); a request that
        // must survive between polls holds the plain handle instead, and
        // every later touch (poll, progress, cancel, free) runs inside
        // `with_worker` again on the same owning thread — see
        // `crate::rma::PutmemRequest`. The closure's `_worker`
        // binding exists for the single-thread contract, not to be used.
        let request = self.worker.with(|_worker| {
            // SAFETY: this closure runs on the PE's owning thread
            // (single-thread contract); `data` is
            // owned below at a stable heap address for as long as the request
            // may be in flight, and `endpoint`/`rkey` belong to this worker.
            unsafe { post_raw_put(endpoint, &data, address, rkey, &params) }
        })?;
        Ok(crate::rma::PutmemRequest::new(
            request,
            data,
            worker,
            outstanding,
        ))
    }

    /// Post an ownership-transferring non-blocking get on `endpoint`.
    ///
    /// A zero `len` short-circuits to an already-complete request holding an
    /// empty buffer, mirroring `getmem`. An inline (immediate) UCX completion
    /// stores the received bytes directly.
    fn get_nb(
        &self,
        endpoint: &ep::Ep,
        rkey: &ucx_sys::rma::RemoteKey,
        len: usize,
        address: u64,
    ) -> Result<crate::rma::GetmemRequest> {
        let worker = self.clone_worker();
        let outstanding = self.outstanding_requests();
        if len == 0 {
            return Ok(crate::rma::GetmemRequest::new(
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
        Ok(crate::rma::GetmemRequest::new(
            request,
            buffer,
            data,
            worker,
            outstanding,
        ))
    }

    /// Order UCX operations issued before this call before operations issued
    /// afterward (worker-scoped `ucp_worker_fence`).
    fn fence(&self) -> Result<()> {
        self.worker.fence().map_err(Error::from)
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
/// `PutmemRequest`/`GetmemRequest` (field mask 0), the raw call passes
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
/// until completion). The caller must be on the PE's owning thread (the
/// single-thread contract — no lock exists).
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rma::PutmemRequest;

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
        let get = crate::rma::GetmemRequest::new(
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
}
