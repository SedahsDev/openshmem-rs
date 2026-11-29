//! The transport surface: the sealed set of backend operations every other
//! module of this crate talks to.
//!
//! [`ucx::UcxTransport`] is the only implementation today, wrapping a
//! UCX context and a `ThreadMode::Single` worker. The trait exists so the
//! backend can become a **compile-time option**: the next step is a
//! `libfabric` backend (`fi_getname`/`fi_mr_reg`/`fi_atomic*`) implementing
//! this same surface, selected instead of UCX. The surface is therefore
//! shaped by what the crate's modules actually call — put/get (blocking and
//! windowed), the AMO families at their 32/64-bit widths, `quiet`/`quiet_pe`
//! flushes, startup and address exchange, and the worker/context handling
//! that the Single-mode threading contract governs — nothing more.
//!
//! ## Sealed
//!
//! The trait extends `private::Sealed`, which is closed to this crate, so
//! no backend can be implemented outside it. That keeps the surface free to
//! evolve with the backends that implement it (the upcoming feature switch
//! and `libfabric` backend) without it being public API.
//!
//! ## Bootstrap blob contract
//!
//! `Transport::packed_address` and `Transport::create_endpoint` exchange
//! an **opaque, backend-owned address blob** through the bootstrap channel
//! ([`crate::bootstrap::handshake`]): UCX packs its worker address, a
//! `libfabric` backend would publish its own format (e.g. `fi_getname`
//! strings + memory-region key + heap base) — the bootstrap treats the blob
//! as bytes, publishes it under `shmem.worker.addr`, and hands it back to
//! `Transport::create_endpoint` verbatim; it never parses it.
//!
//! ## Threading contract (the consumer's)
//!
//! Every backend runs under the crate's `SHMEM_THREAD_SINGLE` semantics: all
//! interaction — startup, posts, gets, quiet/quiet_pe, held-request
//! `test`/`wait`/drop, `finalize` — happens on ONE thread per PE,
//! externally serialized by the caller. The trait itself adds no
//! synchronization and promises none; the concrete types carry the
//! `!Send`/`!Sync` pins (see [`ucx::UcxTransport`]) and the soundness audits.

mod private {
    /// Sealing marker: closes the [`Transport`](super::Transport) impl set
    /// to this crate.
    pub(crate) trait Sealed {}
}

use std::sync::Arc;

use ucx_sys::context;
use ucx_sys::ep;

use crate::error::Result;

pub mod ucx;

/// The transport surface required by the crate's bootstrap, lifecycle, RMA,
/// AMO, and collective code.
///
/// Every method here is one of the operations the rest of the crate performs
/// on the backend; implementations live in this module's submodules ([`ucx`]
/// today). **Sealed** — see the module docs.
pub(crate) trait Transport: private::Sealed {
    /// Startup hook: create the backend's context/worker resources.
    ///
    /// `estimated_num_eps` is a sizing hint for the number of peer
    /// connections this PE will create.
    fn new(estimated_num_eps: usize) -> Result<Self>
    where
        Self: Sized;

    /// The backend-owned address blob for the bootstrap exchange.
    ///
    /// Treated as opaque bytes by [`crate::bootstrap::handshake`]; see the
    /// module docs (Bootstrap blob contract).
    fn packed_address(&self) -> &[u8];

    /// Connect to a peer from its exchanged address blob (as published by
    /// that PE's [`Self::packed_address`] through the bootstrap channel).
    fn create_endpoint(&self, address: &[u8]) -> Result<ep::Ep>;

    /// The backend's outstanding-nb-request teardown ledger.
    ///
    /// [`crate::init::finalize`] waits for this count to reach zero before
    /// dropping the transport, guaranteeing no request handle can outlive
    /// the resources it was posted on.
    fn outstanding_requests(&self) -> Arc<OutstandingRequests>;

    /// The backend's memory-registration context.
    ///
    /// Used by the symmetric heap ([`crate::symheap::SymHeap`]) to register
    /// its backing region and pack the rkey the bootstrap exchanges.
    fn context(&self) -> &context::Context;

    /// Run `operation` against the backend's worker — **no lock**.
    ///
    /// Sound only under the crate's single-thread contract (the consumer's
    /// externally-serialized `SHMEM_THREAD_SINGLE` surface; see the module
    /// docs): calling it from any thread other than the PE's owning thread is
    /// undefined behavior. The concrete type documents what its worker is
    /// (for UCX: a lock-free `StWorker` around a `ThreadMode::Single`
    /// worker).
    fn with_worker<F, T>(&self, operation: F) -> T
    where
        F: FnOnce(&ucx_sys::worker::Worker) -> T;

    /// Post an ownership-transferring backend operation and drive it to
    /// completion on the owning thread.
    ///
    /// The closure receives the backend's worker directly (no lock is
    /// taken; the single-thread contract is what makes the whole drive loop
    /// sound), so posting and completion happen inside one
    /// [`Self::with_worker`] closure.
    fn drive_owned<D>(
        &self,
        post: impl for<'w> FnOnce(
            &'w ucx_sys::worker::Worker,
        ) -> std::result::Result<
            ucx_sys::Completion<D, ucx_sys::OwningRequest<'w, D>>,
            ucx_sys::Status,
        >,
    ) -> Result<D>;

    /// Clone the single-thread worker handle.
    ///
    /// A clone co-owns the backend's worker, so the raw request handles held
    /// by [`crate::rma::PutmemRequest`]/[`crate::rma::GetmemRequest`] keep
    /// referring to a live worker allocation for as long as the requests
    /// exist. The handles are only ever used inside
    /// [`Self::with_worker`] closures on that clone, on the PE's one owning
    /// thread.
    fn clone_worker(&self) -> ucx_sys::worker::StWorker;

    /// Post an ownership-transferring non-blocking put on `endpoint`.
    ///
    /// An empty `data` short-circuits to an already-complete request (no
    /// backend operation is posted), mirroring `putmem`'s empty no-op. The
    /// returned request owns the source buffer until completion; an inline
    /// (immediate) completion is reported as an already-complete request.
    fn put_nb(
        &self,
        endpoint: &ep::Ep,
        rkey: &ucx_sys::rma::RemoteKey,
        data: Vec<u8>,
        address: u64,
    ) -> Result<crate::rma::PutmemRequest>;

    /// Post an ownership-transferring non-blocking get on `endpoint`.
    ///
    /// A zero `len` short-circuits to an already-complete request holding an
    /// empty buffer, mirroring `getmem`. An inline (immediate) completion
    /// stores the received bytes directly.
    fn get_nb(
        &self,
        endpoint: &ep::Ep,
        rkey: &ucx_sys::rma::RemoteKey,
        len: usize,
        address: u64,
    ) -> Result<crate::rma::GetmemRequest>;

    /// Order backend operations issued before this call before operations
    /// issued afterward.
    ///
    /// Not a completion operation: use `quiet`/`quiet_pe` when remote data
    /// must be complete before proceeding.
    fn fence(&self) -> Result<()>;
}

/// The capabilities required by the phase-0 transport bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportCapabilities {
    /// UCP RMA put/get operations are available.
    pub rma: bool,
    /// The worker can be used for single-PE loopback addressing.
    pub loopback: bool,
}

/// Outstanding-nb-request ledger, shared between a transport and every
/// [`crate::rma::PutmemRequest`]/[`crate::rma::GetmemRequest`] it posted.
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
/// [`crate::rma::PutmemRequest`]'s single-thread contract).
#[derive(Debug, Default)]
pub(crate) struct OutstandingRequests {
    count: std::sync::atomic::AtomicUsize,
}

impl OutstandingRequests {
    /// Count one live request.
    pub(crate) fn register(&self) {
        self.count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    /// Mark one request dropped. Paired with [`Self::register`] by
    /// construction: both run exactly once per request, so the count never
    /// underflows.
    pub(crate) fn release(&self) {
        let previous = self.count.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        debug_assert!(previous > 0, "request release without a register");
    }

    /// Number of live requests.
    pub(crate) fn count(&self) -> usize {
        self.count.load(std::sync::atomic::Ordering::SeqCst)
    }
}
