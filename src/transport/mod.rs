//! The transport surface: the sealed set of backend operations every other
//! module of this crate talks to.
//!
//! The backend is a **compile-time option**: the `ucx` feature (the
//! default) selects `ucx::UcxTransport`, the `libfabric` feature
//! selects `libfabric::FiTransport`, and the crate refuses to build
//! with both or neither (the `compile_error!`s in `crate::lib`'s root).
//! Everything past this module — bootstrap, lifecycle, RMA, AMO,
//! collectives — talks to the selected backend through [`Transport`]
//! and its associated types only; the concrete backend is named in one
//! place, the [`Backend`] alias, which is what `ShmemState` and the hot
//! snapshot store. Selecting both or neither is rejected at compile
//! time; the alias cannot name two backends or none.
//!
//! The surface is shaped by what the crate's modules actually call —
//! put/get (blocking and windowed), the AMO families at their 32/64-bit
//! widths, `quiet`/`quiet_pe` flushes, startup and address exchange,
//! heap registration, and the progress/worker handling that the
//! Single-mode threading contract governs — nothing more.
//!
//! ## Sealed
//!
//! The trait extends `private::Sealed`, which is closed to this crate, so
//! no backend can be implemented outside it. That keeps the surface free
//! to evolve with the backends that implement it without it being public
//! API.
//!
//! ## Bootstrap blob contract
//!
//! `Transport::packed_address` and `Transport::create_endpoint` exchange
//! an **opaque, backend-owned address blob** through the bootstrap channel
//! ([`crate::bootstrap::handshake`]): UCX packs its worker address,
//! libfabric packs `fi_getname` bytes plus the heap's memory-region key
//! and base (the blob is self-contained there) — the bootstrap treats
//! the blob as bytes, publishes it under `shmem.worker.addr`, and hands
//! it back to `Transport::create_endpoint` verbatim alongside the heap
//! descriptor and base the exchange also publishes; it never parses it.
//!
//! ## Addressing contract
//!
//! Every data-plane method takes a [`SymAddr`] — a symmetric region (the
//! heap or the executable's data segment, [`crate::addr::Segment`]) plus
//! the byte **offset** from that region's base on the peer — not a raw
//! virtual address: how a peer's region is addressed is backend-owned.
//! UCX translates the offset into the peer's virtual address
//! (`region_base + offset`, with the rkey the exchange carried for that
//! region's registration); libfabric addresses
//! `(fi_addr, region_mr_key, offset)` with the offset taken directly
//! (probed `tcp;ofi_rxm` mr_mode 0: no `FI_MR_VIRT_ADDR`, the requested
//! key is honored — the heap and the data segment register different
//! job-wide keys).
//!
//! ## Threading contract (the consumer's)
//!
//! `shmem_init` provides FUNNELED: other threads may exist, but all
//! library interaction happens on the init thread, and the UCX worker
//! on that path is `ThreadMode::Single` behind `StWorker` (no lock).
//! `init_thread(SERIALIZED)` provides SERIALIZED when the backend's
//! grant supports it, through one path for both backends:
//! [`Transport::new_with_thread_level`] builds for the request,
//! [`Transport::provided_thread_level`] reports what the grant allows
//! (via [`crate::thread::ThreadLevel::granted`]). UCX then publishes a
//! Serialized worker behind the `LockedWorker` mutex; libfabric opens a
//! `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` domain and takes no crate
//! lock. Another thread may call when the first is outside the library,
//! not concurrently. A lower grant is reported as FUNNELED.
//! `init_thread(MULTIPLE)` provides MULTIPLE on a grant the backend
//! implements it on without a crate mutex (UCX: `ThreadMode::Multi`,
//! ucx-rs `MultiWorker`; libfabric: `FI_THREAD_SAFE`, the `SafeDomain`
//! stack), else the SERIALIZED-or-FUNNELED answer. The `progress-thread`
//! feature keeps the UCX worker Serialized (Multi at MULTIPLE) and the
//! libfabric domain `FI_THREAD_SAFE` internally and does not by itself
//! raise the advertised level. The trait itself adds no
//! synchronization. The no-ctx path does not load the thread level.
//! The concrete types carry the `!Send`/`!Sync` pins.
//!
//! ## Worker/progress mapping
//!
//! [`Transport::with_worker`] hands a closure the backend's progress
//! handle ([`Transport::Worker`], which implements [`WorkerProgress`]).
//! UCX's handle is the real worker (progress = `ucp_worker_progress`):
//! `ThreadMode::Single` on the FUNNELED path, `ThreadMode::Serialized`
//! when that level was requested or `progress-thread` is on. libfabric
//! has **no worker object** — its
//! handle is a thin progress surface over the endpoint's bound
//! completion queue (progress = one `FI_PROGRESS_MANUAL` CQ drain),
//! handed out directly with no crate lock (the calling thread is the
//! init thread at FUNNELED, or the one thread inside the library at
//! SERIALIZED); no UCX worker concept is faked.

mod private {
    /// Sealing marker: closes the [`Transport`](super::Transport) impl set
    /// to this crate.
    pub(crate) trait Sealed {}
}

use std::sync::Arc;

use crate::addr::SymAddr;
use crate::error::Result;
use crate::symheap::AllocMode;

#[cfg(feature = "libfabric")]
pub mod libfabric;
pub(crate) mod state;
#[cfg(feature = "ucx")]
pub mod ucx;

#[cfg(feature = "libfabric")]
pub use self::libfabric::FiTransport as Backend;
/// The transport backend selected at compile time by the crate's
/// features: `UcxTransport` under the default `ucx` feature,
/// `FiTransport` under `libfabric`.
///
/// This alias is the ONE place the concrete backend is named; every
/// consumer (`ShmemState`, the hot snapshot, the RMA request wrappers)
/// stores backend values through it and the associated types below.
#[cfg(feature = "ucx")]
pub use self::ucx::UcxTransport as Backend;

/// The AMO operations the crate's SHMEM surface maps onto the backend,
/// at 32- or 64-bit width ([`AmoWidth`]). Signed values travel as their
/// two's-complement bit pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AmoOp {
    /// `target += operand` (SHMEM add).
    Add,
    /// `target ^= operand` (SHMEM xor).
    Xor,
    /// `target &= operand` (SHMEM and).
    And,
    /// `target |= operand` (SHMEM or).
    Or,
    /// `target = operand` (SHMEM swap; the old value is discarded).
    Swap,
}

/// The deferrable AMO subset the `atomic_*_post` family maps onto the
/// backend. Swap/cswap posts fold onto the strict family (see
/// `crate::rma`), so they are not represented here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AmoPostOp {
    Add,
    Xor,
    And,
    Or,
}

/// A fetching AMO: apply the operand, return the pre-operation value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FetchAmoOp {
    Add,
    Xor,
    Swap,
    /// `target &= operand`, return the pre-operation value (SHMEM
    /// `fetch_and`). UCX calls `amo_fand32` / `amo_fand64` (explicit
    /// arms, not `amo_fxor*`). libfabric calls `FI_BAND`.
    And,
    /// `target |= operand`, return the pre-operation value (SHMEM
    /// `fetch_or`). UCX calls `amo_for32` / `amo_for64`. libfabric
    /// calls `FI_BOR`.
    Or,
}

/// The operand width of a typed AMO. The 32-bit family reinterprets the
/// low 32 bits of the `u64` operand bits; the 64-bit family uses all 64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AmoWidth {
    W32,
    W64,
}

/// The bound on non-blocking-implicit (`put_nbi`/`get_nbi`) operations a
/// backend lets accumulate between completion points.
///
/// The nbi family is handle-less: the caller holds nothing, so the
/// backend must keep its own in-flight state finite even for a program
/// that posts without ever calling `quiet`. Each backend counts what its
/// mechanism leaves outstanding — UCX: requests released to UCX while
/// still in flight (`ucp_request_free` on an incomplete request; an
/// operation UCX completes inline is not counted); libfabric: transmits
/// posted but not yet drained from the CQs (`posted - completed`). The
/// backend **drains** — completes everything outstanding — BEFORE an nbi
/// post that would otherwise exceed the bound (UCX: a
/// `ucp_worker_flush_nbx` and its wait, the worker-wide form of `quiet`'s
/// per-endpoint flush, when the post could take the count to the bound;
/// libfabric: `quiet`'s own CQ
/// drain-count wait, once the count has reached it) — so no nbi post
/// returns with more than the bound outstanding. Reaching the bound is not
/// itself an error; it only completes operations earlier than the next
/// `shmem_quiet`, which the completion rule of §shmem_put_nbi /
/// §shmem_get_nbi (complete after a subsequent `shmem_quiet`) allows. A
/// drain that FAILS is returned as the post's error, and because the
/// drain runs first, that error always means the new operation was not
/// posted (its buffer was never handed to the transport) and the count is
/// unchanged, so the next post retries the drain.
pub(crate) const NBI_OUTSTANDING_BOUND: usize = 1024;

/// The progress surface a backend's `Transport::Worker` exposes.
///
/// `progress` drives ONE round of the backend's progress engine; the
/// crate's "every library call advances pending operations" guarantee
/// rests on it (polling loops call it before each poll).
pub(crate) trait WorkerProgress {
    // Dead in the non-test libfabric build (the UCC collectives wait
    // loop, this surface's in-crate consumer, is ucx-only); the DVM
    // test helpers exercise it under both backends.
    #[allow(dead_code)]
    fn progress(&self);
}

/// A registered symmetric region a backend keeps for this PE's process
/// lifetime: the symmetric heap ([`Transport::Heap`]) or the executable's
/// data segment ([`Transport::Data`]).
///
/// The heap's allocator metadata ([`crate::symheap::SymHeap`]) lives
/// above this; the segment is the registration itself — the local base
/// and the opaque descriptor the bootstrap publishes to peers
/// (`shmem.heap.rkey` / `shmem.data.rkey`). Teardown is the backend's
/// `Drop`.
pub(crate) trait HeapSegment {
    /// This PE's local region base (the address symmetric offsets are
    /// measured from).
    fn local_base(&self) -> u64;
    /// The opaque remote-access descriptor peers address this region
    /// through: UCX packs its framed rkey; libfabric publishes the
    /// 8-byte little-endian memory-region key (the same key every PE
    /// registered for that region, so the descriptor is identical
    /// job-wide).
    fn packed_descriptor(&self) -> &[u8];
}

/// A peer's exchanged record for one registered region: its descriptor
/// (the peer's [`HeapSegment::packed_descriptor`]) and its base.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PeerSegment<'a> {
    pub(crate) descriptor: &'a [u8],
    pub(crate) base: u64,
}

/// One peer's bootstrap records, kept after init so that a non-default
/// communication context can connect to that peer on first touch.
///
/// These are the same bytes [`Transport::create_endpoint`] consumed for
/// the default context: the peer's packed address blob (its **default**
/// worker or endpoint), its heap descriptor and base, and its
/// data-segment record when this PE may address it (same executable,
/// nonzero size). A context's endpoint always targets the peer's
/// default resources, which own the registrations: contexts are
/// origin-side. No new exchange runs after init.
#[derive(Debug, Clone)]
pub(crate) struct PeerRecord {
    pub(crate) address: Vec<u8>,
    pub(crate) heap_descriptor: Vec<u8>,
    pub(crate) heap_base: u64,
    /// `(descriptor, base)`; `None` when the job's data segment is empty
    /// or the peer runs another executable.
    pub(crate) data: Option<(Vec<u8>, u64)>,
}

impl PeerRecord {
    /// The data-segment record in the shape `create_endpoint` takes.
    pub(crate) fn data_segment(&self) -> Option<PeerSegment<'_>> {
        self.data.as_ref().map(|(descriptor, base)| PeerSegment {
            descriptor,
            base: *base,
        })
    }
}

/// How a non-default context's backend resources may be entered.
///
/// Chosen by `crate::ctx` from the context options and the thread level
/// init already provided. `Multi` only when that level is MULTIPLE,
/// which only a backend that can build a `Multi` context provides (UCX,
/// slice 25; libfabric on its `SafeDomain` stack, slice 26); a backend
/// configuration that never provides MULTIPLE never sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CtxThreading {
    /// One thread enters: the creator for `SHMEM_CTX_PRIVATE`, the init
    /// thread for a shareable context at SINGLE/FUNNELED. UCX:
    /// `ThreadMode::Single` behind `StWorker`, no lock. libfabric: the
    /// context's own endpoint, no lock.
    Single,
    /// Any thread, never two at once: `SHMEM_CTX_SERIALIZED`, or a
    /// shareable context when the library provides SERIALIZED. UCX:
    /// `ThreadMode::Serialized` behind the worker mutex. libfabric: the
    /// same endpoint as `Single`, no lock, on a domain granted
    /// `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` (refused otherwise).
    ///
    /// At MULTIPLE this is what `crate::ctx` hands a
    /// `SHMEM_CTX_SERIALIZED` context (a shareable one gets `Multi`).
    /// libfabric provides MULTIPLE only on its `SafeDomain` stack (slice
    /// 26) and builds every `Serialized` context there as a `Shareable`
    /// lane on `Send + Sync` handles, which several threads may enter at
    /// once: stronger than the SERIALIZED promise. UCX keeps it a
    /// Serialized worker.
    Serialized,
    /// Several threads at once: a shareable context when the library
    /// provides MULTIPLE. UCX: a worker UCX granted `ThreadMode::Multi`,
    /// behind ucx-rs `MultiWorker` (no crate mutex), with the
    /// `Shareable` state model (`crate::transport::state`). libfabric: a
    /// `Shareable` lane on `SafeDomain` handles (the same lane as
    /// `Serialized` there; refused on the raw stack).
    Multi,
}

/// A posted, ownership-transferring non-blocking put (the handle behind
/// `crate::rma::PutmemRequest`).
///
/// The handle OWNS the source buffer while the operation may be in
/// flight (the backend may read it lazily until completion).
pub(crate) trait PutOpHandle {
    /// Poll once, driving one round of backend progress first while the
    /// put is in flight (the crate's progress guarantee: a poll loop can
    /// never starve the transport); an already-complete handle returns
    /// without a round. `Ok(true)` once the put has completed; polling after
    /// completion keeps returning `Ok(true)`.
    ///
    /// The handle is `!Send`: it is polled on the thread that posted it.
    /// On the FUNNELED path that is the init thread and the backends
    /// take no lock (UCX `StWorker`; libfabric's provider grant). On
    /// the UCX SERIALIZED path the poll's progress round holds the
    /// worker mutex; on libfabric SERIALIZED the program's
    /// non-concurrent calls serialize it (`FI_THREAD_DOMAIN`/`SAFE`).
    fn poll(&mut self) -> Result<bool>;
    /// Drop-time fail-safe for a possibly in-flight put, consuming the
    /// live handle per the backend's discipline (UCX cancels and
    /// bounded-progresses, leaking on timeout; libfabric leaks the
    /// buffer — the provider may still read it). A completed handle is
    /// a no-op. The source buffer dies with the handle either way; it
    /// is never freed under the backend.
    fn abandon(&mut self);
}

/// A posted, ownership-transferring non-blocking get (the handle behind
/// `crate::rma::GetmemRequest`).
///
/// The handle OWNS the destination buffer while the operation may be
/// in flight (the backend writes it lazily).
pub(crate) trait GetOpHandle {
    /// Poll once, driving one round of backend progress first while the
    /// get is in flight (an already-complete handle runs none). Returns
    /// `Ok(Some(bytes))` exactly once — on the poll that observes
    /// completion, handing back the filled destination buffer;
    /// `Ok(None)` while still in flight, and after completion (the
    /// request wrapper caches the completion). An error completes the
    /// operation and is returned; the buffer is dropped, not kept.
    fn poll(&mut self) -> Result<Option<Vec<u8>>>;
    /// Drop-time fail-safe for a possibly in-flight get, consuming the
    /// live handle per the backend's discipline (UCX as `PutOpHandle`;
    /// libfabric leaks the destination buffer — the provider may still
    /// write it). A completed handle is a no-op.
    fn abandon(&mut self);
}

/// The transport surface required by the crate's bootstrap, lifecycle, RMA,
/// AMO, and collective code.
///
/// Every method here is one of the operations the rest of the crate performs
/// on the backend; implementations live in this module's submodules
/// ([`ucx`], [`libfabric`]). **Sealed** — see the module docs.
pub(crate) trait Transport: private::Sealed {
    /// This PE's registered symmetric-heap segment.
    type Heap: HeapSegment;
    /// This PE's registered data segment (the executable's `.data` +
    /// `.bss`, registered in place; see [`crate::dataseg`]).
    type Data: HeapSegment;
    /// One fully-addressed peer connection: the endpoint/peer handle plus
    /// everything the backend needs to reach that peer's heap.
    type Ep;
    /// A posted non-blocking put.
    type PutOp: PutOpHandle;
    /// A posted non-blocking get.
    type GetOp: GetOpHandle;
    /// The progress handle `with_worker` closures receive.
    type Worker: WorkerProgress;

    /// Startup hook: create the backend's context/resources.
    ///
    /// `estimated_num_eps` is a sizing hint for the number of peer
    /// connections this PE will create. This is the FUNNELED shorthand:
    /// it does not ask for a Serialized worker or a threading hint.
    /// `init` and `init_thread` call [`Self::new_with_thread_level`]
    /// instead, so outside unit tests nothing calls this (hence the
    /// `dead_code` allow); it stays for the many single-PE tests that
    /// need a FUNNELED transport.
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(estimated_num_eps: usize) -> Result<Self>
    where
        Self: Sized;

    /// Create the backend for `requested`.
    ///
    /// Required, so no backend can silently ignore the request. UCX
    /// selects the worker mode from `requested` and the `progress-thread`
    /// feature. libfabric selects the `fi_getinfo` threading hint
    /// (`FI_THREAD_DOMAIN` for SERIALIZED, `FI_THREAD_SAFE` for MULTIPLE
    /// and under `progress-thread`, none otherwise). A grant lower than the
    /// request is not an error here; [`Self::provided_thread_level`]
    /// reports it.
    fn new_with_thread_level(
        estimated_num_eps: usize,
        requested: crate::thread::ThreadLevel,
    ) -> Result<Self>
    where
        Self: Sized;

    /// The level this backend actually provides for `requested`.
    ///
    /// Required. Both backends reduce their grant to a ceiling (UCX:
    /// the granted worker mode; libfabric: the granted domain threading
    /// model) and return [`crate::thread::ThreadLevel::granted`] of it,
    /// so the SINGLE/FUNNELED rules and the MULTIPLE-only-on-a-MULTIPLE-
    /// ceiling rule live in one place.
    /// Not a hot-path call.
    fn provided_thread_level(
        &self,
        requested: crate::thread::ThreadLevel,
    ) -> crate::thread::ThreadLevel;

    /// The backend-owned address blob for the bootstrap exchange,
    /// **including the heap's remote-access record** (libfabric packs
    /// its `fi_getname` bytes plus the heap MR key and base; UCX packs
    /// its worker address — its heap record travels through the
    /// separate descriptor exchange). Requires [`Self::register_heap`]
    /// to have run where the blob carries heap fields; the bootstrap's
    /// call order guarantees that.
    fn packed_address(&self) -> Result<&[u8]>;

    /// Connect a peer from its exchanged bootstrap records: the address
    /// blob (that PE's [`Self::packed_address`]) plus the heap
    /// descriptor and base the exchange publishes separately, and the
    /// peer's data-segment record (`None` when the job's data segment is
    /// empty). The returned endpoint is fully addressed: every data-plane
    /// method below needs only it and a [`SymAddr`].
    fn create_endpoint(
        &self,
        address: &[u8],
        heap_descriptor: &[u8],
        heap_base: u64,
        data: Option<PeerSegment<'_>>,
    ) -> Result<Self::Ep>;

    /// Register this PE's symmetric heap: `size` bytes, obtained per
    /// `mode` (a backend may refuse a mode it cannot serve —
    /// libfabric serves [`AllocMode::Private`] only), with the local base
    /// at a multiple of `base_alignment` (a power of two of at least
    /// [`crate::symheap::HEAP_ALIGNMENT`]; see
    /// [`crate::symheap::base_alignment_for`] — every PE's base must be
    /// congruent modulo it, whatever address the mapping lands at).
    fn register_heap(
        &self,
        size: usize,
        mode: AllocMode,
        base_alignment: usize,
    ) -> Result<Self::Heap>;

    /// Register `len` bytes of existing memory at `base` — the
    /// executable's data segment — in place for remote access (UCX
    /// `ucp_mem_map` without `UCP_MEM_MAP_ALLOCATE`; libfabric
    /// `fi_mr_regattr` with the data segment's job-wide key).
    ///
    /// # Safety
    ///
    /// `[base, base + len)` must be mapped, writable memory that stays
    /// mapped for as long as the returned registration lives (the
    /// executable's segment lives for the whole process).
    unsafe fn register_data(&self, base: *mut u8, len: usize) -> Result<Self::Data>;

    /// The backend's outstanding-nb-request teardown ledger.
    ///
    /// [`crate::init::finalize`] waits for this count to reach zero before
    /// dropping the transport, guaranteeing no request handle can outlive
    /// the resources it was posted on.
    fn outstanding_requests(&self) -> Arc<OutstandingRequests>;

    /// Run `operation` against the backend's progress handle.
    ///
    /// On the UCX FUNNELED path this is a lock-free `StWorker` handout.
    /// On the UCX SERIALIZED path, and under `progress-thread`, it holds
    /// the worker mutex for the whole closure (including a flush). The
    /// no-ctx path does not load the thread level to choose: the handle
    /// published at init already did. libfabric has no worker object;
    /// its handle is the endpoint's CQ progress surface. Calling the
    /// FUNNELED handle from a thread other than the init thread is
    /// undefined behavior.
    // Dead in the non-test libfabric build, as `WorkerProgress`
    // above (the ucx-only collectives progress loop is the consumer).
    #[allow(dead_code)]
    fn with_worker<F, T>(&self, operation: F) -> T
    where
        F: FnOnce(&Self::Worker) -> T;

    /// Blocking put of `data` into the peer's symmetric region at
    /// `target`.
    ///
    /// Completes the transfer before returning (the backend's blocking
    /// window: the source borrow ends at return).
    fn put_blocking(&self, ep: &Self::Ep, data: &[u8], target: SymAddr) -> Result<()>;

    /// Blocking get of `buf.len()` bytes from the peer's symmetric
    /// region at `target`; the bytes are in `buf` when this returns.
    fn get_blocking(&self, ep: &Self::Ep, buf: &mut [u8], target: SymAddr) -> Result<()>;

    /// Post an ownership-transferring non-blocking put on `ep`.
    ///
    /// The returned handle owns the source buffer until completion; the
    /// backend completes it asynchronously. An empty `data` must not be
    /// posted (the caller short-circuits, mirroring `putmem`'s empty
    /// no-op).
    fn put_nb(&self, ep: &Self::Ep, data: Vec<u8>, target: SymAddr) -> Result<Self::PutOp>;

    /// Post an ownership-transferring non-blocking get on `ep`.
    ///
    /// The returned handle owns the destination buffer and hands it
    /// back filled on the completing poll. A zero `len` must not be
    /// posted (the caller short-circuits, mirroring `getmem`).
    fn get_nb(&self, ep: &Self::Ep, len: usize, target: SymAddr) -> Result<Self::GetOp>;

    /// Post a handle-less non-blocking-implicit put (§shmem_put_nbi) of
    /// the `len` bytes at `source` into the peer's region at `target`.
    ///
    /// Returns once the operation is posted; nothing the caller can see
    /// tracks it. It is complete after the next [`Self::quiet`], or
    /// earlier when the backend drains at [`NBI_OUTSTANDING_BOUND`]. The
    /// backend may read `source` lazily until then. A zero `len` must not
    /// be posted (the caller short-circuits).
    ///
    /// # Safety
    ///
    /// `source` must be valid for `len` byte reads, and the bytes must
    /// stay valid and unmodified until the next completion point —
    /// `quiet`, which `crate::barrier`'s barriers and `finalize` run.
    unsafe fn put_nbi(
        &self,
        ep: &Self::Ep,
        source: *const u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()>;

    /// Post a handle-less non-blocking-implicit get (§shmem_get_nbi) of
    /// `len` bytes from the peer's region at `target` into `dest`.
    ///
    /// The bytes are in `dest` only once the next completion point
    /// (as [`Self::put_nbi`]) has returned; before it, `dest` may hold
    /// any mix of old and new bytes. A zero `len` must not be posted.
    ///
    /// # Safety
    ///
    /// `dest` must be valid for `len` byte writes until the next
    /// completion point, and nothing else may access it until then.
    unsafe fn get_nbi(
        &self,
        ep: &Self::Ep,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()>;

    /// Complete every outstanding operation this PE has posted
    /// (completion, not ordering: posted puts and AMOs are remotely
    /// complete when this returns, per the backend's own completion
    /// mechanism — UCX flushes each endpoint; libfabric waits its CQ
    /// drain count out to the posted count). `eps` is every connected
    /// peer. This is also the completion point of [`Self::put_nbi`] /
    /// [`Self::get_nbi`]: a get's bytes are in its destination when this
    /// returns.
    fn quiet(&self, eps: &[&Self::Ep]) -> Result<()>;

    /// Complete outstanding operations for one PE.
    ///
    /// Must not block on work destined for another PE beyond what the
    /// backend's mechanism requires (a backend that can only wait a
    /// shared completion mechanism waits a SUPERSET — stricter, and
    /// documented as such on the backend).
    fn quiet_ep(&self, ep: &Self::Ep) -> Result<()>;

    /// Order operations issued before this call before operations issued
    /// afterward.
    ///
    /// Not a completion operation: use `quiet`/`quiet_pe` when remote
    /// data must be complete before proceeding. Backends may implement
    /// this stronger than the ordering contract (a completion wait
    /// implies order); they may not implement it weaker.
    fn fence(&self) -> Result<()>;

    /// Strict AMO: complete the operation at the backend's strict
    /// completion point before returning (stricter than SHMEM's
    /// "complete at quiet" lower bound — the guarantee the
    /// `atomic_*` family makes).
    fn amo(
        &self,
        ep: &Self::Ep,
        op: AmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()>;

    /// Post AMO with SHMEM semantics: completion is deferred to the next
    /// `quiet`/`quiet_ep` — no per-operation wait runs. The operand
    /// travels by value; the backend owns whatever tracking its
    /// completion story needs.
    fn amo_post(
        &self,
        ep: &Self::Ep,
        op: AmoPostOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()>;

    /// Fetching AMO: apply the operand, return the pre-operation value
    /// (the backend's completion point makes the fetched value
    /// trustworthy).
    fn amo_fetch(
        &self,
        ep: &Self::Ep,
        op: FetchAmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<u64>;

    /// Compare-and-swap: replace the remote value with `replacement`
    /// only when it equals `expected`; return the pre-operation value.
    fn amo_cswap(
        &self,
        ep: &Self::Ep,
        width: AmoWidth,
        expected: u64,
        replacement: u64,
        target: SymAddr,
    ) -> Result<u64>;

    /// Pre-teardown at `finalize`: complete every outstanding operation
    /// this PE has posted (an implicit quiet) and gracefully close the
    /// peer connections. Runs AFTER the nb-request ledger has drained
    /// and BEFORE the PMIx fence, with the peer endpoints moved out of
    /// the Arc-shared connections (the leaked snapshot keeps the
    /// shells alive; nothing re-drops them).
    ///
    /// The backend prints nothing: every failure comes back as a
    /// [`TeardownFailure`], and `finalize` reports them through the
    /// global-exit deferral (#117), because a peer that is gone may be a
    /// `shmem_global_exit` whose event has not reached this PE yet.
    #[must_use = "the teardown failures must be reported"]
    fn close_peers(&self, peers: Vec<Self::Ep>) -> Vec<TeardownFailure>;

    // ── Communication contexts (OpenSHMEM 1.4 §shmem_ctx_create) ──
    //
    // The default context is NOT represented here: it is the transport
    // itself (the methods above), and the no-ctx entry points keep
    // calling them. These methods are the non-default contexts' backend
    // half: slice 16 implemented them for UCX, slice 17 for libfabric,
    // with this one method set.
    //
    // Every `pe` argument has already been validated against the job and
    // the address range against the region (`crate::rma`'s geometry
    // check); the backend resolves (and on first touch creates) the
    // context's own connection to that PE.

    /// A non-default context's resources: its own completion domain
    /// (UCX: a worker on the process context; libfabric: an endpoint,
    /// counter, and dirty list on the shared domain). Dropping one
    /// without [`Self::ctx_destroy`] is a leak path only for finalize's
    /// error handling; `ctx_destroy` is the teardown.
    type Ctx;

    /// Create a context's resources with `threading`, connecting to
    /// peers lazily from `peers` (indexed by PE number).
    ///
    /// Every failure is recoverable (§shmem_ctx_create: "An unsuccessful
    /// context creation call is not treated as an error and the
    /// OpenSHMEM library remains in a correct state"): nothing the
    /// default context owns is touched, and the call may be retried.
    fn ctx_create(&self, threading: CtxThreading, peers: Arc<[PeerRecord]>) -> Result<Self::Ctx>;

    /// Destroy a context: an implicit quiet on it (§shmem_ctx_destroy),
    /// then release its connections and its completion domain.
    ///
    /// The resources are released even when the quiet fails; the first
    /// failure is returned.
    fn ctx_destroy(&self, ctx: Self::Ctx) -> Result<()>;

    /// [`Self::put_blocking`] on `ctx`'s connection to `pe`.
    fn ctx_put_blocking(
        &self,
        ctx: &Self::Ctx,
        pe: u32,
        data: &[u8],
        target: SymAddr,
    ) -> Result<()>;

    /// [`Self::get_blocking`] on `ctx`'s connection to `pe`.
    fn ctx_get_blocking(
        &self,
        ctx: &Self::Ctx,
        pe: u32,
        buf: &mut [u8],
        target: SymAddr,
    ) -> Result<()>;

    /// [`Self::put_nbi`] on `ctx`: complete at [`Self::ctx_quiet`] on the
    /// same context (or at the context's own bound drain), never at the
    /// default context's quiet.
    ///
    /// # Safety
    ///
    /// As [`Self::put_nbi`], with "the next completion point" meaning
    /// the next `ctx_quiet(ctx)` or `ctx_destroy(ctx)`.
    unsafe fn ctx_put_nbi(
        &self,
        ctx: &Self::Ctx,
        pe: u32,
        source: *const u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()>;

    /// [`Self::get_nbi`] on `ctx`.
    ///
    /// # Safety
    ///
    /// As [`Self::get_nbi`], with the completion point as
    /// [`Self::ctx_put_nbi`].
    unsafe fn ctx_get_nbi(
        &self,
        ctx: &Self::Ctx,
        pe: u32,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()>;

    /// [`Self::amo`] on `ctx`.
    fn ctx_amo(
        &self,
        ctx: &Self::Ctx,
        pe: u32,
        op: AmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()>;

    /// [`Self::amo_post`] on `ctx`: complete at `ctx_quiet(ctx)`.
    fn ctx_amo_post(
        &self,
        ctx: &Self::Ctx,
        pe: u32,
        op: AmoPostOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()>;

    /// [`Self::amo_fetch`] on `ctx`.
    fn ctx_amo_fetch(
        &self,
        ctx: &Self::Ctx,
        pe: u32,
        op: FetchAmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<u64>;

    /// [`Self::amo_cswap`] on `ctx`.
    fn ctx_amo_cswap(
        &self,
        ctx: &Self::Ctx,
        pe: u32,
        width: AmoWidth,
        expected: u64,
        replacement: u64,
        target: SymAddr,
    ) -> Result<u64>;

    /// §shmem_ctx_quiet: complete every operation issued on `ctx`, and
    /// only those. Must not wait on the default context's operations or
    /// on another context's: a context quiet that waited on another
    /// context's put to a slow PE would hang a program that has
    /// finished with this one.
    fn ctx_quiet(&self, ctx: &Self::Ctx) -> Result<()>;

    /// §shmem_ctx_fence: order delivery of operations issued on `ctx`
    /// to each PE. Not a completion operation. May be stronger than the
    /// ordering contract (a completion wait implies order), never weaker.
    fn ctx_fence(&self, ctx: &Self::Ctx) -> Result<()>;
}

/// One failure of [`Transport::close_peers`], handed back to `finalize`
/// instead of printed by the backend (#117).
///
/// Build it with [`TeardownFailure::after_exit_window`]: every
/// `close_peers` failure is reported only after the survivor's
/// global-exit window, whatever its [`crate::error::Error`] variant. The
/// variant is not a usable test: libfabric returns a peer's CQ error
/// completion as `Error::Internal` (the attributed or unattributed
/// error of `wait_posted`), and
/// [`crate::error::Error::is_communication_failure`] is false for that,
/// yet it is exactly what a peer's `shmem_global_exit` causes.
#[derive(Debug)]
pub(crate) struct TeardownFailure {
    /// What failed, as the backend returned it (kept for the record and
    /// for tests; the report prints `line`).
    pub(crate) error: crate::error::Error,
    /// The diagnostic line, newline-terminated, written with one
    /// `write_all`.
    pub(crate) line: String,
    /// The report waits for a peer's exit event first (up to the
    /// global-exit window). Set for every `close_peers` failure.
    pub(crate) defer: bool,
}

impl TeardownFailure {
    /// A `close_peers` failure whose report waits out the global-exit
    /// window: a peer that is gone may be a `shmem_global_exit` whose
    /// event has not reached this PE yet.
    pub(crate) fn after_exit_window(error: crate::error::Error, line: String) -> Self {
        Self {
            error,
            line,
            defer: true,
        }
    }
}

/// The capabilities required by the phase-0 transport bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportCapabilities {
    /// RMA put/get operations are available.
    pub rma: bool,
    /// The transport can be used for single-PE loopback addressing.
    pub loopback: bool,
}

/// Outstanding-nb-request ledger, shared between a transport and every
/// [`crate::rma::PutmemRequest`]/[`crate::rma::GetmemRequest`] it posted.
///
/// Every request co-owns backend resources the transport owns (UCX: an
/// `StWorker` `Arc` clone; libfabric: the transport's progress/queue
/// state), and teardown must never run against resources a live request
/// still refers to. Requests register on construction and release on
/// drop, so a zero count proves to `finalize` that no request can
/// outlive the transport it was posted on.
///
/// The counter is only ever touched through atomics so `finalize` can poll
/// it after taking the transport out of the lifecycle state. NOTE (contract
/// change, Single mode): the atomics are a teardown-ordering mechanism,
/// NOT a license for cross-thread request access — a request is `!Send`,
/// so it is posted, tested and dropped on the thread that holds it (see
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
