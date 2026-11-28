//! PMIx-backed OpenSHMEM process lifecycle.
//!
//! A process must call [`init`] before [`my_pe`] or [`n_pes`], and should call
//! [`finalize`] exactly once when it is done. The latter is safe to call more
//! than once. This module explicitly calls `PmixClient::disconnect`: dropping a
//! `pmix-rs` client does not finalize the PMIx session. Non-blocking RMA
//! requests ([`crate::rma::PutmemRequest`]/[`crate::rma::GetmemRequest`])
//! co-own the UCX worker and must be dropped or completed before
//! [`finalize`]; see its documentation for the bounded-wait teardown barrier.
//! Posted AMOs ([`crate::rma::atomic_add_post`] and friends) need no such
//! care: [`finalize`] completes them itself, as SHMEM's finalize does.
//!
//! PMIx's FFI is serialized by the mutex protecting the process-global state.
//! A successful initialization stores the PMIx client and cached rank and job
//! size. Re-initialization after finalization is not supported by `pmix-rs`.

use std::sync::{Mutex, OnceLock};

use pmix::{PmixClient, RANK_WILDCARD, get_value};

use crate::bootstrap::{PeerConnection, handshake};
use crate::error::{Error, Result};
use crate::rma::UcxTransport;
use crate::symheap::SymHeap;

pub(crate) struct ShmemState {
    // Fields are dropped in declaration order — the ordering `finalize`
    // relies on for sound teardown. Drop peer UCX handles first, then the
    // heap (its UCX-allocated segments and keys need the live context), and
    // finally the transport that owns their worker/context (the worker
    // field drops before the context field: `ucp_worker_destroy` runs
    // before `ucp_cleanup`). `finalize` only drops this state once the
    // transport's outstanding-request ledger has drained, so no request's
    // `MtWorker` clone can outlive the context.
    #[allow(dead_code)]
    pub(crate) peers: std::collections::BTreeMap<u32, PeerConnection>,
    pub(crate) heap: SymHeap,
    #[allow(dead_code)]
    pub(crate) transport: UcxTransport,
    #[cfg(feature = "collectives")]
    pub(crate) collectives: Option<crate::coll::Runtime>,
    client: PmixClient,
    /// This PE's rank. `pub(crate)`: coll entry points run inside
    /// `with_state` and cannot call the free `my_pe()` (the state mutex is
    /// not reentrant).
    pub(crate) rank: u32,
    /// Job size; see `rank` for why this is `pub(crate)`.
    pub(crate) size: usize,
    #[allow(dead_code)]
    peer_rkeys: crate::symheap::PeerRkeys,
}

static STATE: OnceLock<Mutex<Option<ShmemState>>> = OnceLock::new();

/// How long [`finalize`] waits for outstanding non-blocking RMA requests to
/// be dropped before refusing to tear down with [`Error::Usage`] (nothing
/// is destroyed on the refusal; see [`finalize`]'s documentation).
const EP_CLOSE_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
const FINALIZE_REQUEST_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Poll interval for the [`finalize`] outstanding-request drain.
const FINALIZE_REQUEST_DRAIN_POLL: std::time::Duration = std::time::Duration::from_millis(1);

fn state() -> &'static Mutex<Option<ShmemState>> {
    STATE.get_or_init(|| Mutex::new(None))
}

fn lock_state() -> Result<std::sync::MutexGuard<'static, Option<ShmemState>>> {
    state()
        .lock()
        .map_err(|_| Error::Internal("lifecycle state lock poisoned"))
}

pub(crate) fn with_state<F, T>(operation: F) -> Result<T>
where
    F: FnOnce(&ShmemState) -> Result<T>,
{
    let state = lock_state()?;
    let state = state.as_ref().ok_or(Error::NotInitialized)?;
    operation(state)
}

pub(crate) fn with_state_mut<F, T>(operation: F) -> Result<T>
where
    F: FnOnce(&mut ShmemState) -> Result<T>,
{
    let mut state = lock_state()?;
    let state = state.as_mut().ok_or(Error::NotInitialized)?;
    operation(state)
}

/// Initialize the OpenSHMEM process and cache its PE identity.
///
/// This is one logical initialization per process. Calling it while already
/// initialized returns [`Error::AlreadyInitialized`]. PMIx job size is read
/// from `PMIX_JOB_SIZE`; if that value is unavailable, `PMIX_SIZE` is used as a
/// compatibility fallback for PRRTE environments that do not publish it.
pub fn init() -> Result<()> {
    let mut state = lock_state()?;
    if state.is_some() {
        return Err(Error::AlreadyInitialized);
    }

    let client = PmixClient::connect_new(None).map_err(Error::from)?;
    let rank = client.require_rank();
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
    let estimated_num_eps = size.saturating_sub(1).max(1);
    let transport = match UcxTransport::new(estimated_num_eps) {
        Ok(transport) => transport,
        Err(error) => {
            let _ = client.disconnect(None);
            return Err(error);
        }
    };
    let heap = match SymHeap::new(&transport) {
        Ok(heap) => heap,
        Err(error) => {
            let _ = client.disconnect(None);
            return Err(error);
        }
    };

    let bootstrap = match handshake(&client, &transport, &heap, size) {
        Ok(bootstrap) => bootstrap,
        Err(error) => {
            let _ = client.disconnect(None);
            return Err(error);
        }
    };

    let crate::bootstrap::Bootstrap { peer_rkeys, peers } = bootstrap;
    *state = Some(ShmemState {
        peers,
        heap,
        transport,
        #[cfg(feature = "collectives")]
        collectives: None,
        client,
        rank,
        size,
        peer_rkeys,
    });
    #[cfg(feature = "collectives")]
    {
        let client = state
            .as_ref()
            .expect("state was just installed")
            .client
            .clone();
        let runtime = match crate::coll::Runtime::new(client, rank, size) {
            Ok(runtime) => runtime,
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
    Ok(())
}

/// Return this process's PE rank, mirroring `shmem_my_pe()`.
pub fn my_pe() -> Result<u32> {
    lock_state()?
        .as_ref()
        .map(|state| state.rank)
        .ok_or(Error::NotInitialized)
}

/// Return the number of PEs in the job, mirroring `shmem_n_pes()`.
pub fn n_pes() -> Result<usize> {
    lock_state()?
        .as_ref()
        .map(|state| state.size)
        .ok_or(Error::NotInitialized)
}

/// Finalize the PMIx session.
///
/// Finalization is idempotent. The stored client is explicitly disconnected
/// before the state is cleared because `pmix-rs` does not finalize on `Drop`.
///
/// ## Teardown ordering (nb-RMA requests)
///
/// Every [`crate::rma::PutmemRequest`]/[`crate::rma::GetmemRequest`] co-owns
/// the UCX worker through an `MtWorker` `Arc` clone, and the LAST clone to
/// drop runs `ucp_worker_destroy`. The UCX context is destroyed when this
/// function drops the transport — after its worker, which is only sound once
/// no request clone can outlive the context: a worker destroy after
/// `ucp_cleanup` reads the freed context (the live-found SEGV in
/// `uct_mm_iface_query`).
///
/// The contract is therefore explicit: **all non-blocking RMA requests must
/// be dropped before `finalize` is called** (a completed-but-still-held
/// request still owns its worker clone — `wait()`/`test()` do not release
/// it). Before tearing
/// anything down, `finalize` waits (bounded, see
/// `FINALIZE_REQUEST_DRAIN_TIMEOUT`) for the transport's outstanding-request
/// ledger to drain — a request dropped concurrently by another thread is
/// waited for, not raced. If requests are still held when the wait expires
/// (a single-threaded caller holding a request can never observe the count
/// fall), `finalize` returns [`Error::Usage`] without having destroyed
/// anything, and can be retried once the requests are dropped. Only at a
/// zero count does teardown proceed: the state drops its fields in
/// declaration order (peer endpoints, heap, then the transport's worker
/// followed by its context), so `ucp_worker_destroy` always runs before
/// `ucp_cleanup`.
pub fn finalize() -> Result<()> {
    let mut state = lock_state()?;
    let Some(shmem_state) = state.take() else {
        return Ok(());
    };
    // Posted AMOs complete here — an implicit quiet, as SHMEM's finalize
    // performs. This must run BEFORE the outstanding-request wait below:
    // every posted-AMO ledger entry holds a teardown slot, so an undrained
    // ledger would hold the count above zero and look exactly like a held
    // nb request. Bounded like that wait; nothing is torn down on timeout.
    let amo_deadline = std::time::Instant::now() + FINALIZE_REQUEST_DRAIN_TIMEOUT;
    if let Err(error) = shmem_state
        .transport
        .drain_amo_ledger(None, Some(amo_deadline))
    {
        // Nothing has been torn down: put the state back untouched and
        // report, exactly like the held-request refusal below.
        *state = Some(shmem_state);
        return Err(error);
    }
    // Teardown barrier: no nb request's worker clone may outlive the UCX
    // context this function is about to destroy. The ledger is polled
    // through an `Arc` so a request dropped on another thread is observed
    // here without needing the lifecycle lock the holder cannot take.
    let outstanding = shmem_state.transport.outstanding_requests();
    let deadline = std::time::Instant::now() + FINALIZE_REQUEST_DRAIN_TIMEOUT;
    while outstanding.count() > 0 {
        if std::time::Instant::now() >= deadline {
            // Nothing has been torn down yet: put the state back untouched
            // and report the contract violation instead of racing the held
            // requests' `MtWorker` drops against the freed context.
            *state = Some(shmem_state);
            return Err(Error::Usage(
                "finalize() called while non-blocking RMA requests are still held; \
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
    //   2. close every peer endpoint (flush + disconnect), progressing
    //      until every close completes;
    //   3. PMIx fence: an out-of-band barrier — no PE proceeds until
    //      every PE has finished closing its endpoints;
    //   4. only then destroy the worker and context; the PMIx client
    //      disconnects last.
    let mut shmem_state = shmem_state;
    // UCC holds this worker's endpoint handles (team ep params) — its
    // runtime must die before the endpoints close.
    #[cfg(feature = "collectives")]
    drop(shmem_state.collectives.take());
    shmem_state.transport.with_worker(|worker| {
        let peers: Vec<PeerConnection> = std::mem::take(&mut shmem_state.peers)
            .into_values()
            .collect();
        // In-flight close requests (OwningRequest<()>), polled below.
        let mut in_flight: Vec<ucx_sys::OwningRequest<'_, ()>> = Vec::new();
        for peer in peers {
            // PeerConnection implements Drop (its drop order IS the
            // invariant), so move the fields out through a ManuallyDrop:
            // the rkey is destroyed explicitly first, then the endpoint is
            // closed gracefully; the wrapper's Drop never runs.
            // ManuallyDrop + ptr::read: move both fields out without
            // running PeerConnection's Drop (which exists only to pin the
            // field order; here the order is honored manually).
            let peer = std::mem::ManuallyDrop::new(peer);
            let rkey =
                unsafe { std::ptr::read(std::ptr::addr_of!((*std::ptr::from_ref(&*peer)).rkey)) };
            let endpoint = unsafe {
                std::ptr::read(std::ptr::addr_of!((*std::ptr::from_ref(&*peer)).endpoint))
            };
            drop(rkey);
            match endpoint.close(worker, ucx_sys::ep::CloseMode::Flush) {
                Ok(ucx_sys::Completion::Immediate(())) => {} // closed inline
                Ok(ucx_sys::Completion::Pending(request)) => in_flight.push(request),
                Err(error) => {
                    eprintln!("openshmem: endpoint close failed at finalize: {error:?}")
                }
            }
        }
        let deadline = std::time::Instant::now() + EP_CLOSE_DRAIN_TIMEOUT;
        while !in_flight.is_empty() {
            if std::time::Instant::now() >= deadline {
                eprintln!(
                    "openshmem: endpoint close drain timed out at finalize; \
                     proceeding with worker teardown"
                );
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
    let fenced = shmem_state
        .client
        .proc_with_nspace(RANK_WILDCARD)
        .map_err(Error::from)
        .and_then(|wildcard| {
            pmix::fence(&wildcard, None).map_err(|status| {
                Error::Pmix(pmix::PmixError::from_raw(status).unwrap_or(pmix::PmixError::Error))
            })
        });
    if let Err(error) = fenced {
        state.replace(shmem_state);
        return Err(error);
    }

    // Dismantle in explicit order: heap (registered segments need the live
    // context), then the transport (worker before context), then the PMIx
    // client.
    let crate::init::ShmemState {
        peers,
        heap,
        transport,
        client,
        rank: _,
        size: _,
        peer_rkeys,
        ..
    } = shmem_state;
    drop(peer_rkeys);
    drop(peers);
    drop(heap);
    drop(transport);
    client.disconnect(None).map_err(|status| {
        Error::Pmix(pmix::PmixError::from_raw(status).unwrap_or(pmix::PmixError::Error))
    })?;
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

    /// Run under a PMIx DVM with `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx` exported
    /// to every PE (for example,
    /// `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx prterun -n 2 --output ... cargo test -- --ignored dvm_ucx_allocated`):
    /// the job must boot on UCX-allocated (symmetric-rkey) heap segments and
    /// serve cross-PE put/get through them. This is the no-RDMA-host path a
    /// private `Vec` registration cannot provide.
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
        unsafe { (local as *mut u64).write(pe as u64) };
        // Cross-PE roundtrip through the allocated segments: put my marker
        // into the peer's slot, complete it, read it back.
        let peer = (pe + 1) % n;
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        crate::rma::put(peer, &[peer as u64], offset).expect("cross-PE put");
        crate::rma::quiet().expect("quiet");
        let observed = crate::rma::get::<u64>(peer, offset, 1).expect("cross-PE get");
        assert_eq!(observed, vec![peer as u64]);
        crate::init::finalize().expect("PMIx finalize");
    }
}
