//! libfabric transport: `fi_getname` / `fi_mr_regattr` / `fi_write` /
//! `fi_read` / `fi_atomic` / `fi_fetch_atomic` behind the sealed
//! [`Transport`] surface.
//!
//! Selected at compile time by the `libfabric` crate feature (mutually
//! exclusive with `ucx`); the binding surface is SedahsDev's
//! `libfabric-rs` main (PR #7 merged), which carries the 32-bit +
//! bitwise AMO families this backend maps the SHMEM operations onto.
//!
//! ## Provider
//!
//! The provider is `tcp;ofi_rxm` by default, selected by setting
//! `FI_PROVIDER` before `fi_getinfo` **only when the environment does
//! not already carry a selection** — `FI_PROVIDER=tcp`, `FI_PROVIDER=shm`
//! and any other value a deployment chooses win over the default (the
//! standard libfabric environment override). The backend's probed
//! contract (`mr_mode 0` offset addressing, `requested_key` honored,
//! the atomic validity matrix) is the 1.22.0 `tcp;ofi_rxm` one; other
//! providers fail loudly at the asserts instead of misaddressing.
//!
//! ## Addressing model
//!
//! Every PE registers its symmetric heap with the SAME requested
//! memory-region key ([`HEAP_MR_KEY`]) — probed honored by `tcp;ofi_rxm`
//! (`mr_mode 0`, no `FI_MR_PROV_KEY`, asserted at registration). A peer
//! therefore addresses the heap as `(fi_addr, HEAP_MR_KEY, offset)` with
//! the offset taken **directly** (`mr_mode 0` has no `FI_MR_VIRT_ADDR`:
//! `remote_addr` is a 0-based offset into the registered region, not a
//! virtual address) — the probed addressing the backend asserts and the
//! first operation to a misbehaving provider would fail loudly on.
//!
//! The executable's data segment (global and static variables, #69) is a
//! second region with its own job-wide key ([`DATA_MR_KEY`]), registered
//! in place; a [`SymAddr`]'s region selects the key and its offset is the
//! 0-based `remote_addr` into that region.
//!
//! ## Bootstrap blob
//!
//! [`FiTransport::packed_address`] is self-contained: the endpoint's
//! `fi_getname` bytes, the heap's memory-region key, and the heap base,
//! framed as `[name_len: u32 LE][name][key: u64 LE][base: u64 LE]`. The
//! exchange also publishes the key as the heap descriptor and the base
//! separately; `create_endpoint` cross-checks the three against the
//! blob and refuses a mismatched record (a defense-in-depth check on
//! top of the bootstrap's own symmetry validation). The blob is opaque
//! to the bootstrap (see the [`crate::transport`] module docs).
//!
//! ## Completion model
//!
//! One active endpoint (`fi_endpoint`) with a bound FI_SEND transmit
//! counter and a bound TX completion queue:
//!
//! - **Per-op correlation** (blocking RMA, nb RMA windows, strict AMOs,
//!   fetch AMOs): every op posts with a fresh heap-allocated context
//!   pointer; one `FI_PROGRESS_MANUAL` progress round drains the TX CQ
//!   into an inbox of completed contexts, and the op's wait/poll claims
//!   its entry by pointer identity. An error completion is attributed
//!   the same way (drained through `fi_cq_readerr`).
//! - **`quiet`/`quiet_pe`**: the CQ drain count. The transport counts
//!   every posted transmit (writes, reads, atomics — and the
//!   fire-and-forget posted AMOs, which carry a NULL context so their
//!   completions are dropped by the drain instead of flooding the
//!   inbox), and the drain counts every completion it observes
//!   (success and error alike); `quiet` waits until the drain count
//!   covers the posted count. This is NOT the bound FI_SEND counter:
//!   on the probed 1.22.0 `tcp;ofi_rxm` stack the bound counter never
//!   increments while the CQ delivers every completion (libfabric-rs's
//!   own counter coverage is sockets-only), so the drain is the honest
//!   cross-provider mechanism. Record the count before, wait for the
//!   delta — cheap and honest.
//! - **`fence`**: libfabric has no worker-level fence, so this waits
//!   the same transmit counter out to the posted count (all previously
//!   posted ops complete at the origin). That is STRICTLY STRONGER than
//!   the ordering-only contract (a completion wait implies order, and
//!   per-peer delivery ordering is the provider's reliable-connection
//!   guarantee), documented here instead of faking a UCX concept.
//! - **`quiet_pe`**: the shared counter cannot be scoped per peer, so
//!   this waits a SUPERSET (all posted transmits). Stricter than the
//!   trait's scoped contract — a guarantee, not a violation — and the
//!   honest statement of what the young path can do today.
//!
//! ## Threading
//!
//! There is **no worker object** in libfabric: progress is the
//! `FI_PROGRESS_MANUAL` CQ/counter drain the backend performs inline.
//! [`Transport::with_worker`] therefore hands closures a
//! [`FiWorker`] — a thin, `Arc`-shared handle to the transport's
//! progress state whose `progress()` runs one drain round directly on
//! the calling thread under the master-thread-only contract. No UCX
//! worker concept is faked. The transport is `!Send + !Sync` (pinned
//! by compile_fail doctests): every libfabric-rs handle it embeds is
//! master-thread-only by the binding's own discipline, and the
//! `SHMEM_THREAD_SINGLE` contract of this crate is the entire
//! serialization story.

use std::cell::{Cell, RefCell};
use std::os::raw::c_void;
use std::sync::Arc;

use libfabric_rs::{
    AtomicOp, Av, AvAttr, Cntr, CntrAttr, Cq, CqAttr, CqFormat, Domain, Ep, Error as FiError,
    Fabric, FabricInfo, FetchAtomicOp, MrAccess, MrAttr,
};

use crate::addr::{Segment, SymAddr};
use crate::error::{Error, Result};
use crate::symheap::AllocMode;
use crate::transport::{
    AmoOp, AmoPostOp, AmoWidth, FetchAmoOp, GetOpHandle, HeapSegment, OutstandingRequests,
    PeerSegment, PutOpHandle, Transport, TransportCapabilities, WorkerProgress,
};

// The `FI_*` capability bits this backend hints `fi_getinfo` with,
// defined locally because libfabric-rs does not re-export its `fi-sys`
// constants (the same discipline symheap.rs applies to UCX's
// `UCP_MEM_MAP_*` flags). The values are the ABI-stable 1.x ones
// (fi_types.h `fi_cap_bits`), and the post-query assert below fails
// loudly if a provider ever answers a hint without actually carrying
// the bits.
const FI_MSG: u64 = 2;
const FI_TAGGED: u64 = 8;
const FI_RMA: u64 = 4;
const FI_ATOMICS: u64 = 16;
/// `-FI_EAVAIL`: a `fi_cq_read` that hit an error completion (the
/// `fi_errno` value 259, ABI-stable in 1.x).
const FI_EAVAIL: i32 = 259;
/// `-FI_EAGAIN` (errno 11): the transient post refusal retried with
/// progress between attempts.
const FI_EAGAIN: i32 = 11;

/// The default provider selected when the environment carries no
/// `FI_PROVIDER` (see the module docs).
const DEFAULT_PROVIDER: &str = "tcp;ofi_rxm";

/// The memory-region key every PE registers its symmetric heap with.
///
/// A job-wide constant: `fi_mr_regattr` honors `requested_key` on
/// `mr_mode 0` providers (probed on 1.22.0 `tcp;ofi_rxm`; asserted at
/// registration), so every peer's heap answers to the SAME key and the
/// bootstrap's heap descriptor is identical job-wide — the
/// `(fi_addr, key, offset)` addressing model.
const HEAP_MR_KEY: u64 = 0x5EED_0001;

/// The memory-region key every PE registers its data segment (the
/// executable's `.data` + `.bss`, see [`crate::dataseg`]) with — the same
/// job-wide-key model as [`HEAP_MR_KEY`], a distinct key so
/// `(fi_addr, key, offset)` selects the region.
const DATA_MR_KEY: u64 = 0x5EED_0002;

/// The per-op correlation token posted as the libfabric `context`:
/// one fresh heap allocation per posted op, so completion entries are
/// claimed by POINTER IDENTITY (no two live ops share an address, and
/// an abandoned op's leaked token can never alias a live one).
///
/// The `u8` payload is LOAD-BEARING: a zero-sized `OpCtx` would make
/// `Box<OpCtx>` hand every op the SAME dangling alignment pointer (Rust
/// guarantees ZST boxes are non-null but not unique), collapsing the
/// per-op identity so `claim` matched the first queued completion of
/// ANY op — buffers were freed while still in flight, and a concurrent
/// window test read back zeros (the live-found bug on the 8-window DVM
/// probe). One real byte keeps every token's address unique; nothing
/// reads it.
struct OpCtx(
    /// Never read (see the doc above); exists so each Box has a unique
    /// heap address.
    #[allow(dead_code)]
    u8,
);

/// The transport's shared progress state: the TX completion queue (the
/// per-op correlation drain surface) and the inbox of completed
/// contexts. Shared with the nb op handles through an `Arc` — the
// handles keep this alive; the single-thread contract makes the
/// `RefCell`/`Cell` interior mutability sound (no lock exists by
/// design).
struct FiInner {
    /// The TX CQ transmit completions arrive on (tagged-format entries;
    /// data ops carry `op_context`, the correlation key).
    tx_cq: Cq<'static>,
    /// The RX CQ: the OTHER half of the per-op correlation surface.
    /// libfabric reports an initiator-side `fi_read` completion as a
    /// RECEIVE event (fi_cq(3): completions with `FI_RECV` include
    /// "receive and RMA read operations"), so a read's completion can
    /// arrive on EITHER CQ depending on the provider's read protocol —
    /// probed on 1.22.0 `tcp;ofi_rxm`: same-process loopback reads
    /// completed on the TX CQ, cross-process reads on the RX CQ. The
    /// drain reads BOTH, so the wait cannot miss a completion no
    /// matter which path the provider picked.
    rx_cq: Cq<'static>,
    /// Completed-but-unclaimed `(op context, error)` pairs, in CQ
    /// arrival order. Entries for live ops are claimed by their
    /// handle; entries for abandoned (leaked-context) ops stay until
    /// process exit — bounded by the number of in-flight abandons.
    inbox: RefCell<Vec<(*mut c_void, Option<FiError>)>>,
    /// Error completions for context-less (fire-and-forget posted-AMO)
    /// ops — `quiet`'s only error surface for those.
    unattributed_errors: Cell<u64>,
    /// Total TX completions the drain has observed (success and error,
    /// attributed and NULL-context alike) — the completion ledger
    /// `quiet`/`quiet_pe`/`fence` wait out against the transport's
    /// posted count. This is a DRAIN COUNT, not the bound FI_SEND
    /// counter: on the probed 1.22.0 `tcp;ofi_rxm` stack the bound
    /// counter never increments while the CQ delivers every completion
    /// (libfabric-rs's own counter coverage is sockets-only for the
    /// same reason — see its `cntr_srx_ping` gate), so the CQ drain is
    /// the honest cross-provider mechanism. The counters stay bound
    /// (the endpoint constructor's mandatory set) but nothing waits on
    /// them.
    completed: Cell<u64>,
}

impl FiInner {
    /// One `FI_PROGRESS_MANUAL` progress round: drain the TX CQ into
    /// the inbox until it is empty (`-FI_EAGAIN`).
    ///
    /// This is also the progress engine for EAGAIN retry loops (the
    /// CQ read is the documented progress driver on manual-progress
    /// providers), the poll-guarantee round the nb handles run before
    /// each poll, and what `FiWorker::progress` runs.
    fn drive_progress(&self) -> Result<()> {
        // BOTH bound CQs: transmit completions arrive on the TX CQ, but
        // an initiator-side read completion is a RECEIVE event and can
        // arrive on the RX CQ (see the field docs). Draining both is
        // what makes the per-op correlation complete.
        for cq in [&self.tx_cq, &self.rx_cq] {
            loop {
                match cq.read_tagged() {
                    Ok(Some(entry)) => {
                        // Every drained entry is a completed op: the
                        // quiet ledger counts it FIRST (the count is
                        // what `wait_posted` waits out).
                        self.completed.set(self.completed.get() + 1);
                        // NULL context = fire-and-forget posted AMO:
                        // its completion is progress only; do not flood
                        // the inbox.
                        if entry.op_context.is_null() {
                            continue;
                        }
                        self.inbox.borrow_mut().push((entry.op_context, None));
                    }
                    Ok(None) => break,
                    Err(error) if error.0 == -FI_EAVAIL => {
                        // An error completion is queued; drain it and
                        // attribute it by its own context. It is a
                        // completed op too — the quiet ledger counts it.
                        match cq.readerr() {
                            Ok(err_entry) => {
                                self.completed.set(self.completed.get() + 1);
                                if err_entry.op_context.is_null() {
                                    self.unattributed_errors
                                        .set(self.unattributed_errors.get() + 1);
                                } else {
                                    self.inbox
                                        .borrow_mut()
                                        .push((err_entry.op_context, Some(err_entry.err)));
                                }
                            }
                            // No error entry after -FI_EAVAIL cannot
                            // happen (the read said one exists); treat
                            // it as progress and re-poll rather than
                            // failing.
                            Err(_) => break,
                        }
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        }
        Ok(())
    }

    /// Claim the completion of `ctx`, if it has arrived:
    /// `Some(None)` = completed successfully, `Some(Some(err))` =
    /// completed in error, `None` = still in flight.
    fn claim(&self, ctx: *mut c_void) -> Option<Option<FiError>> {
        let mut inbox = self.inbox.borrow_mut();
        let index = inbox.iter().position(|(c, _)| *c == ctx)?;
        let (_, error) = inbox.remove(index);
        Some(error)
    }
}

/// A fully-addressed libfabric connection to one peer.
///
/// libfabric has ONE endpoint per PE: the peer record is the peer's
/// `fi_addr_t` in this PE's address vector plus the (job-wide) heap key
/// and the peer's heap base — plain data, no per-peer handles, no
/// teardown. All data-plane operations go through the transport's own
/// endpoint with `fi_addr` selecting the peer.
#[derive(Debug, Clone, Copy)]
pub struct FiPeerEndpoint {
    /// The peer's address in this PE's AV (`fi_av_insert` of its
    /// `fi_getname` bytes).
    fi_addr: libfabric_rs::FiAddr,
    /// The job-wide heap memory-region key.
    key: u64,
    /// The job-wide data-segment key; `None` when the job's data segment
    /// is empty.
    data_key: Option<u64>,
    /// The peer's symmetric-heap base (carried for record-keeping and
    /// the bootstrap cross-check; offsets, not bases, are addressed —
    /// the field is the honest record of what the blob advertised).
    #[allow(dead_code)]
    heap_base: u64,
}

/// The registered symmetric-heap segment: the region (owned here, at a
/// stable address) plus its libfabric registration.
///
/// The `Mr` handle borrows the transport's domain at `'static` — sound
/// because the domain is declared in [`FiTransport`] (which
/// `ShmemState` declares the heap BEFORE, so the MR closes first) and
/// no cross-thread access exists under the crate's single-thread
/// contract.
pub struct FiHeap {
    /// Declared first: the registration closes before the owned region
    /// frees its pages. Never read directly — the field exists for its
    /// `Drop` (the `fi_close` on the MR while the region is still
    /// alive).
    #[allow(dead_code)]
    mr: libfabric_rs::Mr<'static>,
    /// The registered backing storage. Never read directly: the field
    /// owns the registered mapping until after `mr` deregisters it. A
    /// [`crate::symheap::PrivateRegion`], so the base is a multiple of the
    /// heap's base alignment (and so `max_align_t`-aligned, the 1.3
    /// `shmem_malloc` alignment contract).
    #[allow(dead_code)]
    region: crate::symheap::PrivateRegion,
    local_base: u64,
    /// The job-wide key (retained as the segment's own record of what
    /// it registered; the bootstrap reads it through
    /// [`HeapSegment::packed_descriptor`]).
    #[allow(dead_code)]
    key: u64,
}

/// The libfabric registration of the executable's data segment (in
/// place — the memory belongs to the executable; this owns only the MR,
/// whose `Drop` closes it).
pub struct FiData {
    #[allow(dead_code)]
    mr: libfabric_rs::Mr<'static>,
    local_base: u64,
}

impl HeapSegment for FiData {
    fn local_base(&self) -> u64 {
        self.local_base
    }

    fn packed_descriptor(&self) -> &[u8] {
        // The 8-byte little-endian job-wide data key (identical on every
        // PE, as the heap's).
        static DESCRIPTOR: [u8; 8] = DATA_MR_KEY.to_le_bytes();
        &DESCRIPTOR
    }
}

impl HeapSegment for FiHeap {
    fn local_base(&self) -> u64 {
        self.local_base
    }

    fn packed_descriptor(&self) -> &[u8] {
        // The 8-byte little-endian job-wide key — identical on every
        // PE, so the descriptor the bootstrap publishes and
        // symmetry-checks is the same bytes everywhere.
        static DESCRIPTOR: [u8; 8] = HEAP_MR_KEY.to_le_bytes();
        &DESCRIPTOR
    }
}

/// A libfabric transport for one OpenSHMEM PE: one `fi_endpoint`
/// stack (fabric → domain → AV → TX/RX CQs → TX/RX counters → endpoint)
/// with the symmetric-heap registration and the progress state.
///
/// ## Field drop order is load-bearing
///
/// Fields drop in declaration order: the endpoint closes FIRST (before
/// every bound AV/CQ/counter), then the counters, then the shared
/// progress state (its `Arc` clone in the transport is usually the
/// last, so BOTH bound CQs close here), the AV, and the domain/fabric
/// (process-lifetime, never closed; see `new`).
/// The one `'static` transmute in this backend ([`FiTransport::new`],
/// on the endpoint) is justified by exactly this order: the endpoint
/// borrows the AV/CQs/counters, which are declared (and closed) after
/// it — nothing outlives its referent.
///
/// ## Threading
///
/// This type is `!Send + !Sync` (see the compile_fail doctests): every
/// libfabric-rs handle it embeds is master-thread-only by the
/// binding's own pins, and the crate's `SHMEM_THREAD_SINGLE` contract —
/// all interaction on ONE thread per PE, externally serialized by the
/// caller — is the entire serialization story. Concurrent access from
/// another thread is undefined behavior.
///
/// ```compile_fail
/// use openshmem::transport::libfabric::FiTransport;
/// fn assert_send<T: Send>() {}
/// assert_send::<FiTransport>();
/// ```
///
/// ```compile_fail
/// use openshmem::transport::libfabric::FiTransport;
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<FiTransport>();
/// ```
pub struct FiTransport {
    // ── drop order (declaration order) ──
    /// The active endpoint (bound to everything below). First, so
    /// `fi_close` runs on it before any bound resource closes.
    ep: Ep<'static, 'static, 'static, 'static, 'static, 'static, 'static>,
    /// The FI_SEND/FI_RECV counters bound to the endpoint. NEITHER is
    /// read: the quiet ledger is the CQ drain count (the bound FI_SEND
    /// counter never incremented on the probed stack — see
    /// [`FiInner::completed`]), and one-sided ops never receive. Both
    /// fields exist for their `Drop`, in the endpoint-then-counters
    /// close order, and stay bound because the endpoint constructor's
    /// bind set is mandatory.
    #[allow(dead_code)]
    tx_cntr: Cntr<'static>,
    #[allow(dead_code)]
    rx_cntr: Cntr<'static>,
    /// Shared progress state (the TX and RX CQs live here; the nb
    /// handles and `FiWorker` hold `Arc` clones). Closing the last `Arc`
    /// closes both CQs — after the endpoint, before the AV.
    shared: Arc<FiInner>,
    /// The address vector the peers' `fi_getname` bytes are mapped in.
    av: Av<'static>,
    // ── process-lifetime state (never closed; see `new`) ──
    /// The domain every handle above was created on, leaked for the
    /// process lifetime (a `&'static Domain<'static>`, so every handle
    /// built from it is `'static` without further transmutes). The
    /// endpoint, counters, CQs and AV above DO close at transport
    /// drop; the domain and fabric do not — `fi_close` on them is
    /// process-exit work, mirroring the crate's leaked-snapshot
    /// teardown discipline (see `crate::init::leak_hot`: the hot
    /// snapshot keeps the transport `Arc` alive until exit anyway, so
    /// no destructor of this transport ever runs in a live job).
    domain: &'static Domain<'static>,
    // ── plain state ──
    /// The endpoint's raw provider address (`fi_getname` bytes),
    /// captured at construction (stable for the endpoint's lifetime on
    /// the tcp-family providers, per libfabric-rs's own docs).
    name: Vec<u8>,
    /// The heap record (key + base), set by `register_heap`; the
    /// bootstrap's call order guarantees it exists before
    /// `packed_address`.
    heap: RefCell<Option<HeapRecord>>,
    /// The packed bootstrap blob, built ONCE at `packed_address`
    /// (the blob carries this transport's one heap record, so a
    /// heap re-registration after the blob exists is refused — see
    /// [`Self::register_heap`]). A `OnceCell` because the borrow the
    /// trait's `packed_address` returns must be a STABLE shared
    /// reference (a `RefCell` guard cannot outlive the call).
    packed: std::cell::OnceCell<Vec<u8>>,
    /// Total transmits posted (writes, reads, atomics — every op the
    /// TX CQ will report a completion for). `quiet`/`fence` wait for
    /// the CQ drain count to cover this.
    posted: Cell<u64>,
    /// Teardown ledger for the nb requests this transport posts; see
    /// [`OutstandingRequests`] and [`crate::init::finalize`].
    outstanding: Arc<OutstandingRequests>,
    capabilities: TransportCapabilities,
}

/// The symmetric-heap record `packed_address` frames into the blob.
#[derive(Debug, Clone, Copy)]
struct HeapRecord {
    key: u64,
    base: u64,
}

// SAFETY: deliberately NO `unsafe impl Send`/`Sync` here — none is
// needed. The `STATE` static's bounds (`OnceLock<Mutex<Option<ShmemState>>>`)
// do not consult this type's fields (`ShmemState: Send` in `crate::init`
// is unconditional, like the UCX backend), and every use happens on the
// PE's single thread under the SHMEM_THREAD_SINGLE contract. An
// `unsafe impl` would let safe code move master-thread-only libfabric
// handles to another thread — the exact hole this crate pins shut on
// `UcxTransport`, re-opened for no bound that exists.

// Sealing: the libfabric arm of the compile-time transport option.
// Closing the impl set keeps the trait's surface an internal contract
// (see the `transport` module docs).
impl crate::transport::private::Sealed for FiTransport {}

/// The libfabric "worker": there is no worker object — this handle is
/// the transport's shared progress state, handed to `with_worker`
/// closures directly under the master-thread-only contract.
#[derive(Clone)]
pub struct FiWorker {
    shared: Arc<FiInner>,
}

impl WorkerProgress for FiWorker {
    /// One `FI_PROGRESS_MANUAL` drain round (the TX CQ read that drives
    /// libfabric's progress on manual-progress providers).
    fn progress(&self) {
        let _ = self.shared.drive_progress();
    }
}

impl FiTransport {
    /// The capability decision (the backend is usable or
    /// construction failed).
    pub fn capabilities(&self) -> TransportCapabilities {
        self.capabilities
    }

    /// The `(mr_key, remote_addr)` pair `target` is addressed with: the
    /// target region's job-wide key and the offset itself — `mr_mode 0`
    /// (no `FI_MR_VIRT_ADDR`) takes `remote_addr` as a 0-based offset
    /// into the registered region (probed on 1.22.0 `tcp;ofi_rxm`; see
    /// the module docs). The heap arm is first.
    #[inline]
    fn remote(peer: &FiPeerEndpoint, target: SymAddr) -> Result<(u64, u64)> {
        let key = match target.segment() {
            Segment::Heap => peer.key,
            Segment::Data => peer.data_key.ok_or(Error::Usage(
                "peer PE has no registered symmetric data segment",
            ))?,
        };
        Ok((key, target.offset()))
    }

    /// Allocate a fresh per-op correlation context (a unique heap
    /// address per post — see [`OpCtx`]).
    fn new_ctx() -> *mut c_void {
        Box::into_raw(Box::new(OpCtx(0))) as *mut c_void
    }

    /// Reclaim a claimed (completed) correlation context.
    ///
    /// # Safety
    ///
    /// `ctx` must be a live `Box<OpCtx>` allocation exactly once.
    unsafe fn drop_ctx(ctx: *mut c_void) {
        // SAFETY: the caller guarantees the pointer is the
        // `Box::into_raw` result of [`Self::new_ctx`] and not yet
        // reclaimed; the box frees exactly once here.
        drop(unsafe { Box::from_raw(ctx.cast::<OpCtx>()) });
    }

    /// Post one operation, retrying on `-FI_EAGAIN` (the transient
    /// first-op-to-a-new-peer refusal while the provider's connection
    /// handshake runs): between attempts this drives one progress
    /// round, which is what advances the handshake on a
    /// `FI_PROGRESS_MANUAL` domain. Unbounded, like the crate's other
    /// drive loops — a healthy peer always completes the handshake.
    fn post_retry(
        &self,
        mut post: impl FnMut(*mut c_void) -> std::result::Result<(), FiError>,
        ctx: *mut c_void,
    ) -> Result<()> {
        loop {
            match post(ctx) {
                Ok(()) => return Ok(()),
                Err(error) if error.0 == -FI_EAGAIN => {
                    self.shared.drive_progress()?;
                    std::thread::yield_now();
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    /// Post one op (EAGAIN-retried) and count it: the posted count
    /// grows ONLY for ops the provider actually queued, so the FI_SEND
    /// counter can never be asked to cover a refused post (that wait
    /// would hang forever).
    fn post_counted(
        &self,
        post: impl FnMut(*mut c_void) -> std::result::Result<(), FiError>,
        ctx: *mut c_void,
    ) -> Result<()> {
        self.post_retry(post, ctx)?;
        self.posted.set(self.posted.get() + 1);
        Ok(())
    }

    /// Wait for the op behind `ctx` to complete, claiming its inbox
    /// entry. Returns the claimed error, if the op completed in error.
    fn wait_ctx(&self, ctx: *mut c_void) -> Result<()> {
        loop {
            self.shared.drive_progress()?;
            match self.shared.claim(ctx) {
                Some(None) => return Ok(()),
                Some(Some(error)) => return Err(error.into()),
                None => std::thread::yield_now(),
            }
        }
    }

    /// Wait for the CQ drain count to cover every op posted so far
    /// (`quiet`/`quiet_pe`/`fence`'s completion mechanism): record the
    /// posted count before, wait for the drain to observe that many
    /// completions. Every drained entry — success or error, attributed
    /// or NULL-context — advances the drain count, so the wait cannot
    /// miss a completion; any error — attributed (an inbox entry) or
    /// not (the fire-and-forget ledger) — surfaces as an `Err` on the
    /// wait. (The bound FI_SEND counter is deliberately NOT the
    /// mechanism: see [`FiInner::completed`].)
    fn wait_posted(&self) -> Result<()> {
        let target = self.posted.get();
        let error_baseline = self.shared.unattributed_errors.get();
        loop {
            self.shared.drive_progress()?;
            let covered = self.shared.completed.get();
            if covered >= target {
                if self.shared.unattributed_errors.get() > error_baseline {
                    return Err(Error::Internal(
                        "a posted operation completed in error before quiet; \
                         the failure is not attributable through the counter",
                    ));
                }
                // Attributed errors stay in the inbox for their own
                // handles to claim — but a quiet that leaves a failed
                // op unreported would be dishonest: surface the fact
                // (not the specific op) here.
                if self
                    .shared
                    .inbox
                    .borrow()
                    .iter()
                    .any(|(_, error)| error.is_some())
                {
                    return Err(Error::Internal(
                        "a posted operation completed in error before quiet; \
                         its own handle surfaces the detailed status",
                    ));
                }
                return Ok(());
            }
            std::thread::yield_now();
        }
    }

    /// The nbi bound ([`crate::transport::NBI_OUTSTANDING_BOUND`]): once
    /// the transmits posted but not yet drained from the CQs reach it,
    /// wait them all out ([`Self::wait_posted`], `quiet`'s own mechanism)
    /// before the next nbi post. The count includes every transmit, nbi or
    /// not; only the nbi posts check it.
    fn drain_nbi_at_bound(&self) -> Result<()> {
        let outstanding = self
            .posted
            .get()
            .saturating_sub(self.shared.completed.get());
        if outstanding >= crate::transport::NBI_OUTSTANDING_BOUND as u64 {
            self.wait_posted()?;
        }
        Ok(())
    }

    /// The 32/64-bit element type the AMO families post: the unsigned
    /// element whose bit pattern IS the SHMEM operand (bitwise ops are
    /// identical on either reading, and SUM on the two's-complement
    /// bits is the same sum), so signedness never needs a separate
    /// dispatch.
    fn amo_post_op(op: AmoPostOp) -> AtomicOp {
        match op {
            AmoPostOp::Add => AtomicOp::Add,
            AmoPostOp::Xor => AtomicOp::Bxor,
            AmoPostOp::And => AtomicOp::Band,
            AmoPostOp::Or => AtomicOp::Bor,
        }
    }

    fn amo_op(op: AmoOp) -> AtomicOp {
        match op {
            AmoOp::Add => AtomicOp::Add,
            AmoOp::Xor => AtomicOp::Bxor,
            AmoOp::And => AtomicOp::Band,
            AmoOp::Or => AtomicOp::Bor,
            AmoOp::Swap => AtomicOp::Write,
        }
    }
}

impl Transport for FiTransport {
    type Heap = FiHeap;
    type Data = FiData;
    type Ep = FiPeerEndpoint;
    type PutOp = FiPutOp;
    type GetOp = FiGetOp;
    type Worker = FiWorker;

    /// Bring up the endpoint stack: provider selection (the
    /// env-overridable `tcp;ofi_rxm` default), the caps-hinted
    /// `fi_getinfo` (hintless `tcp;ofi_rxm` records do not advertise
    /// `FI_ATOMICS` — the hinted query does, probed on 1.22.0), then
    /// fabric → domain → AV (`FI_AV_MAP`) → TX/RX CQs → TX/RX counters
    /// → `fi_endpoint` + binds + enable (libfabric-rs's
    /// `endpoint_cntr` performs the mandatory bind-before-enable
    /// lifecycle).
    fn new(estimated_num_eps: usize) -> Result<Self> {
        // The default provider selection: standard libfabric
        // environment override semantics — an explicit FI_PROVIDER
        // always wins; only an unset one gets the probed default.
        if std::env::var_os("FI_PROVIDER").is_none() {
            // SAFETY: this runs during `init`, before any user
            // thread exists under the crate's SHMEM_THREAD_SINGLE
            // contract (all library interaction is on ONE thread per
            // PE, externally serialized by the caller); no concurrent
            // getenv can race this set.
            unsafe { std::env::set_var("FI_PROVIDER", DEFAULT_PROVIDER) };
        }

        let hints = FI_MSG | FI_TAGGED | FI_RMA | FI_ATOMICS;
        let list = match FabricInfo::get_with_caps(hints) {
            Ok(list) => list,
            Err(_) => {
                return Err(Error::Internal(
                    "no libfabric provider matches the RMA + atomics capability hint \
                     (check FI_PROVIDER and the FI_PREFIX/LD_LIBRARY_PATH setup)",
                ));
            }
        };
        let info = list.first();
        // Fail loudly if the provider that answered the hint does not
        // actually carry the caps the data-plane asserts on.
        if info.caps() & (FI_RMA | FI_ATOMICS) != FI_RMA | FI_ATOMICS {
            return Err(Error::Internal(
                "the selected libfabric provider does not carry FI_RMA | FI_ATOMICS",
            ));
        }

        let fabric = Fabric::new(&info).map_err(Error::from)?;
        // The fabric is a process-lifetime object: it is never
        // `fi_close`d, because the domain opened on it (leaked below)
        // is never closed either, and closing a fabric with a live
        // domain is not a valid libfabric sequence. Leaking it here
        // (Box::leak) keeps it alive for the process lifetime AND
        // hands out the `&'static Fabric` the domain constructor
        // borrows — no transmute and no destructor, the same
        // process-lifetime decision the crate's leaked-snapshot
        // teardown makes everywhere else.
        let fabric: &'static Fabric = Box::leak(Box::new(fabric));
        let domain = Domain::new(fabric, &info).map_err(Error::from)?;
        // Leaking the boxed domain hands out the `&'static
        // Domain<'static>` every constructor below requires (the AV,
        // both CQs, both counters, the endpoint, every heap `Mr`) —
        // all of them then carry 'static NATURALLY, with no domain
        // transmute at all. The one transmute left in this backend is
        // the endpoint's, justified below.
        let domain: &'static Domain<'static> = Box::leak(Box::new(domain));

        let av = Av::new(domain, &AvAttr::new()).map_err(Error::from)?;
        let tx_cq = Cq::new(domain, &CqAttr::new(CqFormat::Tagged)).map_err(Error::from)?;
        let rx_cq = Cq::new(domain, &CqAttr::new(CqFormat::Tagged)).map_err(Error::from)?;
        let tx_cntr = domain.cntr_open(&CntrAttr::new()).map_err(Error::from)?;
        let rx_cntr = domain.cntr_open(&CntrAttr::new()).map_err(Error::from)?;
        let ep = domain
            .endpoint_cntr(&info, &av, &tx_cq, &rx_cq, &tx_cntr, &rx_cntr)
            .map_err(Error::from)?;
        // SAFETY: the second (and last) transmute in this backend. The
        // endpoint's `av`/`cq`/`cntr` lifetime parameters are
        // `PhantomData` over the borrows the constructor took of the
        // LOCAL `av`/`tx_cq`/`rx_cq`/`tx_cntr`/`rx_cntr` values — which
        // are all moved into the struct being constructed, in fields
        // declared AFTER `ep` (so they close after it: endpoint first,
        // then counters, then the shared CQ state, then the AV — the
        // drop-order rule the struct docs state).
        // The extended borrows can therefore never outlive their
        // referents, exactly the justification the domain transmute
        // above carries; all uses are on the PE's single owning thread
        // under the SHMEM_THREAD_SINGLE contract.
        let ep: Ep<'static, 'static, 'static, 'static, 'static, 'static, 'static> =
            unsafe { std::mem::transmute(ep) };
        let name = ep.getname().map_err(Error::from)?;
        if name.is_empty() {
            return Err(Error::Internal("fi_getname returned an empty address"));
        }
        let _ = estimated_num_eps; // the AV sizes itself under FI_AV_MAP

        // The shared progress state is master-thread-only by the
        // single-thread contract (see the module docs): the `Arc`
        // exists for co-ownership with the nb op handles on this PE's
        // ONE thread, never for cross-thread sharing — the same
        // `arc_with_non_send_sync` justification `crate::init` carries.
        #[allow(clippy::arc_with_non_send_sync)]
        let shared = Arc::new(FiInner {
            tx_cq,
            rx_cq,
            inbox: RefCell::new(Vec::new()),
            unattributed_errors: Cell::new(0),
            completed: Cell::new(0),
        });
        Ok(Self {
            ep,
            tx_cntr,
            rx_cntr,
            shared,
            av,
            domain,
            name,
            heap: RefCell::new(None),
            packed: std::cell::OnceCell::new(),
            posted: Cell::new(0),
            outstanding: Arc::new(OutstandingRequests::default()),
            capabilities: TransportCapabilities {
                rma: true,
                loopback: true,
            },
        })
    }

    /// The self-contained bootstrap blob: `fi_getname` bytes plus the
    /// heap's MR key and base (see the module docs). Requires
    /// [`Self::register_heap`] to have run — the bootstrap's call
    /// order guarantees that.
    fn packed_address(&self) -> Result<&[u8]> {
        let Some(heap) = *self.heap.borrow() else {
            return Err(Error::Internal(
                "packed_address before the symmetric heap was registered",
            ));
        };
        let name_len = u32::try_from(self.name.len())
            .map_err(|_| Error::Internal("fi_getname address too large"))?;
        let blob = self.packed.get_or_init(|| {
            let mut blob = Vec::with_capacity(4 + self.name.len() + 16);
            blob.extend_from_slice(&name_len.to_le_bytes());
            blob.extend_from_slice(&self.name);
            blob.extend_from_slice(&heap.key.to_le_bytes());
            blob.extend_from_slice(&heap.base.to_le_bytes());
            blob
        });
        Ok(blob)
    }

    /// Connect a peer: map its `fi_getname` bytes into the AV
    /// (`fi_av_insert` → `fi_addr_t`) and cross-check the blob's heap
    /// record against the exchange's separate descriptor/base
    /// publications (defense-in-depth on top of the bootstrap's own
    /// symmetry validation — a mismatch means the job bootstrapped
    /// asymmetrically and must fail loudly, not misaddress).
    fn create_endpoint(
        &self,
        address: &[u8],
        heap_descriptor: &[u8],
        heap_base: u64,
        data: Option<PeerSegment<'_>>,
    ) -> Result<Self::Ep> {
        if address.len() < 4 + 16 {
            return Err(Error::Internal("truncated libfabric bootstrap blob"));
        }
        let name_len =
            u32::from_le_bytes([address[0], address[1], address[2], address[3]]) as usize;
        if 4 + name_len + 16 != address.len() {
            return Err(Error::Internal("malformed libfabric bootstrap blob"));
        }
        let name = &address[4..4 + name_len];
        let key = u64::from_le_bytes(
            address[4 + name_len..4 + name_len + 8]
                .try_into()
                .expect("8 bytes checked above"),
        );
        let blob_base = u64::from_le_bytes(
            address[4 + name_len + 8..4 + name_len + 16]
                .try_into()
                .expect("8 bytes checked above"),
        );
        if heap_descriptor.len() != 8 || heap_base == 0 {
            return Err(Error::Internal("peer published an invalid heap record"));
        }
        let descriptor_key =
            u64::from_le_bytes(heap_descriptor.try_into().expect("length checked above"));
        if key != descriptor_key || blob_base != heap_base {
            return Err(Error::Internal(
                "peer's libfabric heap record disagrees with its bootstrap blob",
            ));
        }
        // The data segment's record: the job-wide data key (the
        // descriptor is its 8 little-endian bytes, like the heap's).
        let data_key = match data {
            Some(segment) => {
                let key = <[u8; 8]>::try_from(segment.descriptor)
                    .map(u64::from_le_bytes)
                    .map_err(|_| Error::Internal("peer published an invalid data-segment key"))?;
                if key != DATA_MR_KEY || segment.base == 0 {
                    return Err(Error::Internal(
                        "peer published an invalid data-segment record",
                    ));
                }
                Some(key)
            }
            None => None,
        };
        let fi_addr = self.av.insert(name).map_err(Error::from)?;
        if fi_addr == libfabric_rs::FI_ADDR_UNSPEC {
            return Err(Error::Internal("fi_av_insert rejected the peer address"));
        }
        Ok(FiPeerEndpoint {
            fi_addr,
            key,
            data_key,
            heap_base,
        })
    }

    /// Register this PE's symmetric heap: a private region (libfabric
    /// has no `UCP_MEM_MAP_ALLOCATE`-style symmetric mapping —
    /// [`AllocMode::Allocate`] is refused with a clear usage error),
    /// mapped at a multiple of `base_alignment`
    /// ([`crate::symheap::PrivateRegion`]) and registered with the
    /// job-wide [`HEAP_MR_KEY`] and full access set (local READ|WRITE,
    /// remote READ|WRITE — the fabtests shape).
    ///
    /// ONE heap per transport: the bootstrap blob (if already built)
    /// carries the registered heap's key/base, so a re-registration
    /// after that is refused with a usage error instead of stranding
    /// the first heap's record in peers' blobs.
    fn register_heap(
        &self,
        size: usize,
        mode: AllocMode,
        base_alignment: usize,
    ) -> Result<Self::Heap> {
        if self.packed.get().is_some() {
            return Err(Error::Usage(
                "the libfabric backend builds its bootstrap blob once; \
                 re-registering the symmetric heap on one transport is \
                 not supported (the blob carries the first heap's record)",
            ));
        }
        if mode != AllocMode::Private {
            return Err(Error::Usage(
                "SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx requires the ucx transport; \
                 the libfabric backend serves the private heap only",
            ));
        }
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
        let region = crate::symheap::PrivateRegion::map(capacity, base_alignment)?;
        // SAFETY: the slice covers the first `capacity` bytes of the
        // `region` mapping (at least `capacity` bytes, readable, writable
        // and zero-initialized) for the lifetime of the heap — the `Mr`
        // and the region live together in `FiHeap` (`mr` declared first,
        // so it deregisters before the region unmaps).
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(region.base(), capacity) };
        let attr = MrAttr::new(
            MrAccess::READ | MrAccess::WRITE | MrAccess::REMOTE_READ | MrAccess::REMOTE_WRITE,
        )
        .requested_key(HEAP_MR_KEY);
        let mr = self.domain.mr_regattr(bytes, &attr).map_err(Error::from)?;
        let key = mr.key();
        // mr_mode 0 (no FI_MR_PROV_KEY): the requested key IS the key.
        // A provider that assigns its own keys would break the
        // job-wide-key addressing model — fail loudly here instead of
        // misaddressing later.
        if key != HEAP_MR_KEY {
            return Err(Error::Internal(
                "the libfabric provider did not honor the requested MR key \
                 (FI_MR_PROV_KEY?); the job-wide-key addressing model needs \
                 an mr_mode-0 provider (tcp;ofi_rxm is the probed default)",
            ));
        }
        let base = region.base() as u64;
        *self.heap.borrow_mut() = Some(HeapRecord { key, base });
        Ok(FiHeap {
            mr,
            region,
            local_base: base,
            key,
        })
    }

    /// Register the executable's data segment in place with the job-wide
    /// [`DATA_MR_KEY`] and the heap's access set; the provider must honor
    /// the requested key (the same `mr_mode 0` assertion as the heap).
    unsafe fn register_data(&self, base: *mut u8, len: usize) -> Result<Self::Data> {
        if len == 0 {
            return Err(Error::Usage("an empty data segment is not registered"));
        }
        // SAFETY: the caller guarantees `[base, base + len)` is mapped
        // memory that outlives the registration; the shared view exists
        // only for the registration call (libfabric records the iov),
        // and remote writes land through the provider afterwards.
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(base.cast_const(), len) };
        let attr = MrAttr::new(
            MrAccess::READ | MrAccess::WRITE | MrAccess::REMOTE_READ | MrAccess::REMOTE_WRITE,
        )
        .requested_key(DATA_MR_KEY);
        let mr = self.domain.mr_regattr(bytes, &attr).map_err(Error::from)?;
        if mr.key() != DATA_MR_KEY {
            return Err(Error::Internal(
                "the libfabric provider did not honor the requested data-segment \
                 MR key (FI_MR_PROV_KEY?); the job-wide-key addressing model needs \
                 an mr_mode-0 provider",
            ));
        }
        Ok(FiData {
            mr,
            local_base: base as u64,
        })
    }

    fn outstanding_requests(&self) -> Arc<OutstandingRequests> {
        Arc::clone(&self.outstanding)
    }

    /// Run `operation` against the progress handle — a direct call.
    /// libfabric has no worker; the handle is the transport's shared
    /// progress state and the closure runs inline on the calling
    /// thread (sound only under the single-thread contract; see the
    /// module docs).
    fn with_worker<F, T>(&self, operation: F) -> T
    where
        F: FnOnce(&Self::Worker) -> T,
    {
        operation(&FiWorker {
            shared: Arc::clone(&self.shared),
        })
    }

    /// Blocking put: `fi_write` + per-op correlation wait. The source
    /// borrow ends when the op completes (the provider has read its
    /// last byte when the completion is claimed).
    fn put_blocking(&self, peer: &Self::Ep, data: &[u8], target: SymAddr) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let (key, remote) = Self::remote(peer, target)?;
        let ctx = Self::new_ctx();
        // SAFETY: the PE's owning thread runs this post (the
        // single-thread contract); `data` is a live readable borrow
        // that stays valid and untouched until the completion below
        // is claimed (the wait consumes it); `remote`/`key`
        // address exactly the peer's registered symmetric heap — the
        // hot path bounds-checked the offset against the heap
        // geometry, and the peer registered [0, capacity) with remote
        // write access.
        unsafe {
            self.post_counted(
                |ctx| self.ep.write(data, peer.fi_addr, remote, key, ctx),
                ctx,
            )?
        };
        let outcome = self.wait_ctx(ctx);
        // SAFETY: `ctx` was created by `new_ctx` above and is claimed
        // (or failed) — exactly one reclaim.
        unsafe { Self::drop_ctx(ctx) };
        outcome
    }

    /// Blocking get: `fi_read` + per-op correlation wait; the provider
    /// has filled `buf` when this returns. The fill is read back
    /// through a volatile copy — the provider wrote it by DMA, an
    /// FFI-clobber invisible to Rust's abstract machine (the same
    /// read-volatile discipline libfabric-rs's tests apply).
    fn get_blocking(&self, peer: &Self::Ep, buf: &mut [u8], target: SymAddr) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let (key, remote) = Self::remote(peer, target)?;
        let ctx = Self::new_ctx();
        // SAFETY: as `put_blocking`, with `buf` the live writable
        // borrow the provider fills lazily until the claimed
        // completion.
        unsafe { self.post_counted(|ctx| self.ep.read(buf, peer.fi_addr, remote, key, ctx), ctx)? };
        let outcome = self.wait_ctx(ctx);
        // SAFETY: one reclaim, as above.
        unsafe { Self::drop_ctx(ctx) };
        outcome?;
        // The completion is claimed: the provider is done writing
        // `buf`. Read it back through volatile byte reads (the
        // provider's DMA writes are FFI clobbers).
        for slot in buf.iter_mut() {
            // SAFETY: `slot` is a live, initialized byte of `buf`
            // (zeroed at post time) that only the provider wrote; the
            // volatile read observes those writes.
            *slot = unsafe { std::ptr::read_volatile(slot as *mut u8) };
        }
        Ok(())
    }

    /// Post an ownership-transferring non-blocking put on `peer`.
    ///
    /// The returned handle owns the source buffer until completion
    /// (claimed by pointer identity); an empty `data` is never posted
    /// and hands back an already-complete handle.
    fn put_nb(&self, peer: &Self::Ep, data: Vec<u8>, target: SymAddr) -> Result<Self::PutOp> {
        if data.is_empty() {
            return Ok(FiPutOp {
                shared: Arc::clone(&self.shared),
                ctx: std::ptr::null_mut(),
                buffer: Some(data),
                completed: true,
            });
        }
        let (key, remote) = Self::remote(peer, target)?;
        let ctx = Self::new_ctx();
        // SAFETY: as `put_blocking`, with the buffer owned by the
        // returned handle at a stable heap address for as long as the
        // op may be in flight.
        unsafe {
            self.post_counted(
                |ctx| self.ep.write(&data, peer.fi_addr, remote, key, ctx),
                ctx,
            )?;
        }
        Ok(FiPutOp {
            shared: Arc::clone(&self.shared),
            ctx,
            buffer: Some(data),
            completed: false,
        })
    }

    /// Post an ownership-transferring non-blocking get on `peer`.
    /// The handle owns the destination buffer and hands it back
    /// filled on the completing poll; a zero `len` is never posted and
    /// hands back an empty buffer.
    fn get_nb(&self, peer: &Self::Ep, len: usize, target: SymAddr) -> Result<Self::GetOp> {
        if len == 0 {
            return Ok(FiGetOp {
                shared: Arc::clone(&self.shared),
                ctx: std::ptr::null_mut(),
                buffer: Some(Vec::new()),
                completed: true,
            });
        }
        let (key, remote) = Self::remote(peer, target)?;
        let ctx = Self::new_ctx();
        let mut buffer = vec![0_u8; len];
        // SAFETY: as `get_blocking`, with the buffer owned by the
        // returned handle.
        unsafe {
            self.post_counted(
                |ctx| self.ep.read(&mut buffer, peer.fi_addr, remote, key, ctx),
                ctx,
            )?;
        }
        Ok(FiGetOp {
            shared: Arc::clone(&self.shared),
            ctx,
            buffer: Some(buffer),
            completed: false,
        })
    }

    /// Handle-less put: `fi_write` straight from the caller's buffer with
    /// a NULL context — the `amo_post` discipline: the completion is
    /// counted by the CQ drain and nothing else is kept — after the bound
    /// check ([`FiTransport::drain_nbi_at_bound`]).
    unsafe fn put_nbi(
        &self,
        peer: &Self::Ep,
        source: *const u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        let (key, remote) = Self::remote(peer, target)?;
        self.drain_nbi_at_bound()?;
        // SAFETY: caller contract — `source` is valid for `len` reads and
        // stays valid and unmodified until the next completion point,
        // which waits this write's CQ entry out (the provider may read the
        // buffer until then). The slice is only the post's view.
        let data = unsafe { std::slice::from_raw_parts(source, len) };
        // SAFETY: the owning thread posts (single-thread contract); the
        // buffer outlives the op (above); `remote`/`key` address the
        // peer's registered region, bounds-checked by the caller.
        unsafe {
            self.post_counted(
                |_| {
                    self.ep
                        .write(data, peer.fi_addr, remote, key, std::ptr::null_mut())
                },
                std::ptr::null_mut(),
            )
        }
    }

    /// Handle-less get: `fi_read` straight into the caller's buffer with
    /// a NULL context, as [`Self::put_nbi`]. The read's completion (on
    /// either CQ, see [`FiInner::rx_cq`]) is what the next `quiet`'s
    /// drain-count wait covers; the bytes are in `dest` after it.
    unsafe fn get_nbi(
        &self,
        peer: &Self::Ep,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        let (key, remote) = Self::remote(peer, target)?;
        self.drain_nbi_at_bound()?;
        // SAFETY: caller contract — `dest` is valid for `len` writes and
        // untouched by anything else until the next completion point.
        let buffer = unsafe { std::slice::from_raw_parts_mut(dest, len) };
        // SAFETY: as `put_nbi`, with `buffer` the region the provider
        // fills until the counted completion.
        unsafe {
            self.post_counted(
                |_| {
                    self.ep.read(
                        &mut *buffer,
                        peer.fi_addr,
                        remote,
                        key,
                        std::ptr::null_mut(),
                    )
                },
                std::ptr::null_mut(),
            )
        }
    }

    /// Complete every outstanding operation: wait the CQ drain count
    /// out to the posted count (see [`Self::wait_posted`]). The
    /// endpoint list is unused — the drain covers the one endpoint
    /// every op went out on.
    fn quiet(&self, _eps: &[&Self::Ep]) -> Result<()> {
        self.wait_posted()
    }

    /// Complete outstanding operations for one PE. The shared counter
    /// cannot be scoped per peer, so this waits a SUPERSET (all
    /// posted transmits) — stricter than the scoped contract, and the
    /// honest statement of the young path's mechanism (see the module
    /// docs).
    fn quiet_ep(&self, _peer: &Self::Ep) -> Result<()> {
        self.wait_posted()
    }

    /// Order operations issued before this call before operations
    /// issued afterward. Implemented as the origin-side completion
    /// wait (stronger than ordering, and the honest mapping of
    /// libfabric's no-worker-fence reality; see the module docs).
    fn fence(&self) -> Result<()> {
        self.wait_posted()
    }

    /// Strict AMO: `fi_atomic` + per-op correlation wait — the
    /// operation is complete (per the provider's completion) before
    /// the call returns.
    fn amo(
        &self,
        peer: &Self::Ep,
        op: AmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        let (key, remote) = Self::remote(peer, target)?;
        let ctx = Self::new_ctx();
        let atomic_op = Self::amo_op(op);
        let outcome = match width {
            AmoWidth::W32 => {
                let operands = [operand as u32];
                // SAFETY: the owning thread posts (single-thread
                // contract); `operands` is a live local read only by
                // the provider until the claimed completion below;
                // `remote`/`key` address the peer's registered
                // heap; the (datatype, op) pair is provider-probed
                // (asserted at construction through the caps hint —
                // a rejected pair returns an error, never UB).
                self.post_counted(
                    |ctx| unsafe {
                        self.ep
                            .atomic::<u32>(&operands, atomic_op, peer.fi_addr, remote, key, ctx)
                    },
                    ctx,
                )
                .and_then(|()| self.wait_ctx(ctx))
            }
            AmoWidth::W64 => {
                let operands = [operand];
                // SAFETY: as the 32-bit arm.
                self.post_counted(
                    |ctx| unsafe {
                        self.ep
                            .atomic::<u64>(&operands, atomic_op, peer.fi_addr, remote, key, ctx)
                    },
                    ctx,
                )
                .and_then(|()| self.wait_ctx(ctx))
            }
        };
        // SAFETY: one reclaim of the live ctx.
        unsafe { Self::drop_ctx(ctx) };
        outcome
    }

    /// Post AMO with SHMEM semantics: `fi_atomic` with a NULL context
    /// (fire-and-forget — its completion is dropped by the progress
    /// drain instead of flooding the inbox; the FI_SEND counter still
    /// counts it, which is what `quiet`/`quiet_ep` wait out). No
    /// per-operation wait runs: the operand travels by value and the
    /// deferred completion is the SHMEM "complete at quiet" contract.
    ///
    /// One `FI_PROGRESS_MANUAL` drain round follows every successful post
    /// (#102): the post itself drives progress only on its `-FI_EAGAIN`
    /// retry path, so without the round a PE looping on posted AMOs would
    /// never progress the provider (the blocking ops above all go through
    /// [`Self::wait_ctx`], whose loop drains before its first claim).
    fn amo_post(
        &self,
        peer: &Self::Ep,
        op: AmoPostOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        let (key, remote) = Self::remote(peer, target)?;
        let atomic_op = Self::amo_post_op(op);
        let posted = match width {
            AmoWidth::W32 => {
                let operands = [operand as u32];
                // SAFETY: as `amo`'s 32-bit arm, with the NULL context
                // (nothing to keep alive beyond the call — the
                // operand is copied by the provider at post time per
                // fi_atomic's queueing contract, and the completion
                // correlation is the counter's business).
                self.post_counted(
                    |_| unsafe {
                        self.ep.atomic::<u32>(
                            &operands,
                            atomic_op,
                            peer.fi_addr,
                            remote,
                            key,
                            std::ptr::null_mut(),
                        )
                    },
                    std::ptr::null_mut(),
                )
            }
            AmoWidth::W64 => {
                let operands = [operand];
                // SAFETY: as the 32-bit arm.
                self.post_counted(
                    |_| unsafe {
                        self.ep.atomic::<u64>(
                            &operands,
                            atomic_op,
                            peer.fi_addr,
                            remote,
                            key,
                            std::ptr::null_mut(),
                        )
                    },
                    std::ptr::null_mut(),
                )
            }
        };
        posted?;
        self.shared.drive_progress()
    }

    /// Fetching AMO: `fi_fetch_atomic` + correlation wait, then the
    /// volatile read of the lazily-written result (trustworthy only
    /// after the completion is claimed — the binding's own contract).
    fn amo_fetch(
        &self,
        peer: &Self::Ep,
        op: FetchAmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<u64> {
        let (key, remote) = Self::remote(peer, target)?;
        let ctx = Self::new_ctx();
        let fetch_op = match op {
            FetchAmoOp::Add => FetchAtomicOp::Add,
            FetchAmoOp::Xor => FetchAtomicOp::Bxor,
            FetchAmoOp::Swap => FetchAtomicOp::Write,
        };
        let observed = match width {
            AmoWidth::W32 => {
                let operands = [operand as u32];
                let mut results = [0_u32];
                // SAFETY: as `amo`'s 32-bit arm, plus `results` — a
                // live local the provider writes lazily, read only
                // after the completion below is claimed.
                self.post_counted(
                    |ctx| unsafe {
                        self.ep.fetch_atomic::<u32>(
                            &operands,
                            &mut results,
                            fetch_op,
                            peer.fi_addr,
                            remote,
                            key,
                            ctx,
                        )
                    },
                    ctx,
                )
                .and_then(|()| self.wait_ctx(ctx))?;
                // SAFETY: the completion is claimed; the volatile read
                // observes the provider's DMA write.
                Ok(unsafe { std::ptr::read_volatile(&results[0]) } as u64)
            }
            AmoWidth::W64 => {
                let operands = [operand];
                let mut results = [0_u64];
                // SAFETY: as the 32-bit arm.
                self.post_counted(
                    |ctx| unsafe {
                        self.ep.fetch_atomic::<u64>(
                            &operands,
                            &mut results,
                            fetch_op,
                            peer.fi_addr,
                            remote,
                            key,
                            ctx,
                        )
                    },
                    ctx,
                )
                .and_then(|()| self.wait_ctx(ctx))?;
                // SAFETY: as the 32-bit arm.
                Ok(unsafe { std::ptr::read_volatile(&results[0]) })
            }
        };
        // SAFETY: one reclaim of the live ctx.
        unsafe { Self::drop_ctx(ctx) };
        observed
    }

    /// Compare-and-swap: `fi_compare_atomic` + correlation wait; the
    /// pre-operation value comes back with the completion (volatile
    /// read, lazily written by the provider).
    fn amo_cswap(
        &self,
        peer: &Self::Ep,
        width: AmoWidth,
        expected: u64,
        replacement: u64,
        target: SymAddr,
    ) -> Result<u64> {
        let (key, remote) = Self::remote(peer, target)?;
        let ctx = Self::new_ctx();
        let observed = match width {
            AmoWidth::W32 => {
                let values = [replacement as u32];
                let compares = [expected as u32];
                let mut results = [0_u32];
                // SAFETY: as `amo_fetch`'s 32-bit arm (live locals,
                // lazily-written results read only after the claimed
                // completion).
                self.post_counted(
                    |ctx| unsafe {
                        self.ep.compare_atomic::<u32>(
                            &values,
                            &compares,
                            &mut results,
                            libfabric_rs::CompareAtomicOp::Cswap,
                            peer.fi_addr,
                            remote,
                            key,
                            ctx,
                        )
                    },
                    ctx,
                )
                .and_then(|()| self.wait_ctx(ctx))?;
                // SAFETY: claimed completion; volatile read.
                Ok(unsafe { std::ptr::read_volatile(&results[0]) } as u64)
            }
            AmoWidth::W64 => {
                let values = [replacement];
                let compares = [expected];
                let mut results = [0_u64];
                // SAFETY: as the 32-bit arm.
                self.post_counted(
                    |ctx| unsafe {
                        self.ep.compare_atomic::<u64>(
                            &values,
                            &compares,
                            &mut results,
                            libfabric_rs::CompareAtomicOp::Cswap,
                            peer.fi_addr,
                            remote,
                            key,
                            ctx,
                        )
                    },
                    ctx,
                )
                .and_then(|()| self.wait_ctx(ctx))?;
                // SAFETY: as the 32-bit arm.
                Ok(unsafe { std::ptr::read_volatile(&results[0]) })
            }
        };
        // SAFETY: one reclaim of the live ctx.
        unsafe { Self::drop_ctx(ctx) };
        observed
    }

    /// Pre-teardown at `finalize`: complete every outstanding
    /// operation (the implicit quiet — the counter wait covers every
    /// posted write/AMO, error-surfaced) and retire the peer records.
    ///
    /// libfabric has nothing to close per peer (the peer record is
    /// plain data; the ONE endpoint belongs to the transport, which
    /// closes at transport drop — process-exit work under the leaked
    /// snapshot, like every Drop-driven destruction in this crate).
    /// Closing the endpoint NOW, before the PMIx fence, would reset
    /// the connections under peers that are still fencing — the exact
    /// hazard the UCX close sequence's fence ordering exists to
    /// prevent — so the young path deliberately does NOT close it;
    /// that is the documented gap (no graceful per-peer disconnect
    /// exists to sequence yet).
    fn close_peers(&self, peers: Vec<Self::Ep>) {
        if let Err(error) = self.wait_posted() {
            eprintln!("openshmem: libfabric teardown completion failed: {error:?}");
        }
        drop(peers);
    }
}

/// A posted non-blocking put handle: the correlation context and the
/// owned source buffer.
pub struct FiPutOp {
    shared: Arc<FiInner>,
    /// The op's correlation identity. `null` for the never-posted
    /// short-circuit; leaked (never reclaimed) if abandoned in flight.
    ctx: *mut c_void,
    buffer: Option<Vec<u8>>,
    completed: bool,
}

impl PutOpHandle for FiPutOp {
    /// One progress round, then claim by pointer identity (no round once
    /// the put is complete).
    fn poll(&mut self) -> Result<bool> {
        if self.completed {
            return Ok(true);
        }
        self.shared.drive_progress()?;
        match self.shared.claim(self.ctx) {
            Some(None) => {
                self.completed = true;
                // SAFETY: the ctx is live (never reclaimed or leaked
                // before this) and this is its single reclaim.
                unsafe { FiTransport::drop_ctx(self.ctx) };
                self.ctx = std::ptr::null_mut();
                self.buffer = None;
                Ok(true)
            }
            Some(Some(error)) => {
                self.completed = true;
                // SAFETY: as the success arm.
                unsafe { FiTransport::drop_ctx(self.ctx) };
                self.ctx = std::ptr::null_mut();
                self.buffer = None;
                Err(error.into())
            }
            None => Ok(false),
        }
    }

    /// Fail-safe for an in-flight put: libfabric cannot cancel a
    /// queued `fi_write`, so the source buffer and its context are
    /// LEAKED (the provider may still read the buffer; freeing it
    /// under the provider is use-after-free, and the context must
    /// never be reclaimed or it could alias a future op). Bounded by
    /// the number of in-flight drops — the same class as the UCX
    /// backend's leak-on-timeout, on the young path.
    fn abandon(&mut self) {
        if !self.completed {
            let buffer = self.buffer.take();
            if let Some(buffer) = buffer {
                std::mem::forget(buffer);
            }
            // The ctx stays leaked: never reclaimed, never aliased.
        }
        self.completed = true;
    }
}

impl Drop for FiPutOp {
    /// Belt-and-braces twin of [`FiPutOp::abandon`]: a handle dropped
    /// without a completing poll runs the same in-flight fail-safe
    /// (idempotent — `PutmemRequest`'s Drop calls `abandon` first, and
    /// a completed handle drops as a no-op).
    fn drop(&mut self) {
        self.abandon();
    }
}

/// A posted non-blocking get handle: the correlation context and the
/// owned destination buffer.
pub struct FiGetOp {
    shared: Arc<FiInner>,
    ctx: *mut c_void,
    buffer: Option<Vec<u8>>,
    completed: bool,
}

impl GetOpHandle for FiGetOp {
    /// One progress round, then claim (no round for a never-posted or
    /// already-claimed get); the completing poll hands the
    /// filled buffer back (read through volatile byte reads — the
    /// provider filled it by DMA).
    fn poll(&mut self) -> Result<Option<Vec<u8>>> {
        // A null ctx means "nothing was ever posted" (the zero-length
        // short-circuit) or "completion already claimed": hand back
        // whatever buffer is still held (exactly once, via the take —
        // the never-posted handle yields its empty buffer on the FIRST
        // poll, the completed one yields nothing). This mirrors the
        // UCX handle's request-None arm.
        if self.ctx.is_null() {
            return Ok(self.buffer.take());
        }
        if self.completed {
            return Ok(None);
        }
        self.shared.drive_progress()?;
        match self.shared.claim(self.ctx) {
            Some(None) => {
                self.completed = true;
                // SAFETY: the single reclaim of the live ctx.
                unsafe { FiTransport::drop_ctx(self.ctx) };
                self.ctx = std::ptr::null_mut();
                let mut buffer = self.buffer.take().expect("buffer lives until completion");
                // SAFETY: the completion is claimed; the volatile
                // reads observe the provider's DMA fill.
                for slot in buffer.iter_mut() {
                    *slot = unsafe { std::ptr::read_volatile(slot as *mut u8) };
                }
                Ok(Some(buffer))
            }
            Some(Some(error)) => {
                self.completed = true;
                // SAFETY: as the success arm.
                unsafe { FiTransport::drop_ctx(self.ctx) };
                self.ctx = std::ptr::null_mut();
                self.buffer = None;
                Err(error.into())
            }
            None => Ok(None),
        }
    }

    /// Fail-safe for an in-flight get: as `FiPutOp::abandon` — the
    /// destination buffer and context are leaked (the provider may
    /// still write the buffer).
    fn abandon(&mut self) {
        if !self.completed {
            let buffer = self.buffer.take();
            if let Some(buffer) = buffer {
                std::mem::forget(buffer);
            }
        }
        self.completed = true;
    }
}

impl Drop for FiGetOp {
    /// Belt-and-braces twin of [`FiGetOp::abandon`]: as `FiPutOp`'s
    /// Drop — idempotent with the handle's own abandon path.
    fn drop(&mut self) {
        self.abandon();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::GetOpHandle;

    /// A transport with a registered heap and a fully-connected
    /// loopback peer (this PE's own blob mapped into its own AV) —
    /// the in-process smoke the backend's data plane can run without
    /// a PMIx DVM.
    struct Loopback {
        transport: FiTransport,
        heap: FiHeap,
        peer: FiPeerEndpoint,
    }

    fn loopback(heap_size: usize) -> Loopback {
        let transport = FiTransport::new(1).expect("libfabric stack");
        let heap = transport
            .register_heap(
                heap_size,
                AllocMode::Private,
                crate::symheap::base_alignment_for(heap_size),
            )
            .expect("heap registration");
        let blob = transport.packed_address().expect("blob").to_vec();
        let descriptor = heap.packed_descriptor().to_vec();
        let base = heap.local_base();
        let peer = transport
            .create_endpoint(&blob, &descriptor, base, None)
            .expect("self endpoint from the packed blob");
        Loopback {
            transport,
            heap,
            peer,
        }
    }

    /// The packed blob roundtrip: the blob is self-contained
    /// (name + key + base), frames exactly, and connects back to
    /// this PE through the AV — the same path the PMIx exchange
    /// drives between PEs.
    #[test]
    fn packed_blob_roundtrips_into_a_self_endpoint() {
        let lb = loopback(64 * 1024);
        assert!(!lb.transport.name.is_empty());
        // The blob is non-empty and framed; the endpoint it produced
        // carries the job-wide key and the heap base.
        assert_ne!(lb.peer.fi_addr, libfabric_rs::FI_ADDR_UNSPEC);
        assert_eq!(lb.peer.key, HEAP_MR_KEY);
        assert_eq!(lb.peer.heap_base, lb.heap.local_base());
    }

    /// A second `create_endpoint` from the SAME blob must produce a
    /// fresh AV mapping (FI_AV_MAP maps the address bytes; the peer
    /// records are independent) — the bootstrap creates one per PE,
    /// and duplicates must not corrupt the first.
    #[test]
    fn blob_parses_are_independent() {
        let lb = loopback(64 * 1024);
        let blob = lb.transport.packed_address().expect("blob").to_vec();
        let descriptor = lb.heap.packed_descriptor().to_vec();
        let base = lb.heap.local_base();
        let again = lb
            .transport
            .create_endpoint(&blob, &descriptor, base, None)
            .expect("second mapping");
        assert_ne!(again.fi_addr, libfabric_rs::FI_ADDR_UNSPEC);
    }

    /// A truncated or malformed blob is refused, not misparsed.
    #[test]
    fn malformed_blobs_are_refused() {
        let lb = loopback(64 * 1024);
        let descriptor = lb.heap.packed_descriptor().to_vec();
        let base = lb.heap.local_base();
        assert!(
            lb.transport
                .create_endpoint(b"", &descriptor, base, None)
                .is_err()
        );
        assert!(
            lb.transport
                .create_endpoint(&[0; 5], &descriptor, base, None)
                .is_err()
        );
        let mut blob = lb.transport.packed_address().expect("blob").to_vec();
        // Corrupt the frame length: the parse must reject it.
        blob[0] = 0xFF;
        assert!(
            lb.transport
                .create_endpoint(&blob, &descriptor, base, None)
                .is_err()
        );
    }

    /// The full data plane over the loopback peer: blocking put/get,
    /// strict and posted AMOs at both widths, fetch AMOs, compare-swap,
    /// and the counter-driven quiet — all in-process, no DVM.
    #[test]
    fn loopback_data_plane_roundtrips() {
        let lb = loopback(128 * 1024);
        // A 64-byte window at the heap start, written through the
        // local pointer the same way gups-style tests write their own
        // tables.
        let window = lb.heap.local_base() as usize;
        // Blocking put/get roundtrip.
        let source: Vec<u8> = (0..64u8).collect();
        lb.transport
            .put_blocking(&lb.peer, &source, SymAddr::heap(0))
            .expect("loopback put");
        let mut observed = vec![0_u8; 64];
        lb.transport
            .get_blocking(&lb.peer, &mut observed, SymAddr::heap(0))
            .expect("loopback get");
        assert_eq!(observed, source);

        // Strict AMOs at both widths: add/xor/and/or/swap into the
        // first 16 bytes of the window (zeroed first).
        unsafe { ((window + 16) as *mut u64).write(0) };
        unsafe { ((window + 24) as *mut u32).write(0) };
        lb.transport
            .amo(&lb.peer, AmoOp::Add, AmoWidth::W64, 5, SymAddr::heap(16))
            .expect("strict add64");
        lb.transport
            .amo(&lb.peer, AmoOp::Xor, AmoWidth::W64, 0b11, SymAddr::heap(16))
            .expect("strict xor64");
        lb.transport
            .amo(&lb.peer, AmoOp::Or, AmoWidth::W64, 0b100, SymAddr::heap(16))
            .expect("strict or64");
        lb.transport
            .amo(
                &lb.peer,
                AmoOp::And,
                AmoWidth::W64,
                !0b10,
                SymAddr::heap(16),
            )
            .expect("strict and64");
        let strict_cell = unsafe { std::ptr::read_volatile((window + 16) as *const u64) };
        assert_eq!(strict_cell, (((5u64 ^ 0b11) | 0b100) & !0b10));
        // Swap at 32-bit width.
        lb.transport
            .amo(
                &lb.peer,
                AmoOp::Swap,
                AmoWidth::W32,
                0xABCD,
                SymAddr::heap(24),
            )
            .expect("strict swap32");
        let swapped = unsafe { std::ptr::read_volatile((window + 24) as *const u32) };
        assert_eq!(swapped, 0xABCD);

        // Fetch AMOs: the pre-operation value comes back.
        let old = lb
            .transport
            .amo_fetch(
                &lb.peer,
                FetchAmoOp::Add,
                AmoWidth::W64,
                10,
                SymAddr::heap(16),
            )
            .expect("fetch add64");
        assert_eq!(old, strict_cell);
        let old = lb
            .transport
            .amo_fetch(
                &lb.peer,
                FetchAmoOp::Xor,
                AmoWidth::W32,
                0,
                SymAddr::heap(24),
            )
            .expect("fetch xor32");
        assert_eq!(old, 0xABCD);
        // Compare-and-swap: matched then mismatched.
        let old = lb
            .transport
            .amo_cswap(
                &lb.peer,
                AmoWidth::W64,
                strict_cell + 10,
                999,
                SymAddr::heap(16),
            )
            .expect("cswap64");
        assert_eq!(old, strict_cell + 10);
        let after = unsafe { std::ptr::read_volatile((window + 16) as *const u64) };
        assert_eq!(after, 999);
        let old = lb
            .transport
            .amo_cswap(&lb.peer, AmoWidth::W64, 0xDEAD, 1, SymAddr::heap(16))
            .expect("mismatched cswap64");
        assert_eq!(old, 999);
        let after = unsafe { std::ptr::read_volatile((window + 16) as *const u64) };
        assert_eq!(after, 999);

        // Posted AMOs: complete at quiet (the counter wait).
        for _ in 0..64 {
            lb.transport
                .amo_post(
                    &lb.peer,
                    AmoPostOp::Add,
                    AmoWidth::W64,
                    1,
                    SymAddr::heap(16),
                )
                .expect("post add64");
            lb.transport
                .amo_post(
                    &lb.peer,
                    AmoPostOp::Xor,
                    AmoWidth::W32,
                    0x55,
                    SymAddr::heap(24),
                )
                .expect("post xor32");
        }
        lb.transport
            .quiet(&[&lb.peer])
            .expect("quiet completes the posted AMOs");
        let cell64 = unsafe { std::ptr::read_volatile((window + 16) as *const u64) };
        assert_eq!(cell64, 999 + 64);
        let cell32 = unsafe { std::ptr::read_volatile((window + 24) as *const u32) };
        assert_eq!(cell32, 0xABCD, "64 xors of 0x55 into 0xABCD cancel out");
        // Fence returns after previously posted work completed.
        lb.transport.fence().expect("fence");
    }

    /// The nb window surface over the loopback peer: concurrent
    /// put/get handles complete by polling, and the empty/zero-length
    /// short-circuits hand back already-complete handles.
    #[test]
    fn loopback_nb_windows_complete_by_polling() {
        let lb = loopback(64 * 1024);
        let source: Vec<u8> = (0..128u8).collect();
        let mut put = lb
            .transport
            .put_nb(&lb.peer, source.clone(), SymAddr::heap(512))
            .expect("post nb put");
        let mut polls = 0;
        while !put.poll().expect("poll nb put") {
            polls += 1;
            assert!(polls < 100_000, "nb put did not complete");
        }
        assert!(put.poll().expect("re-poll completed put"));

        let mut get = lb
            .transport
            .get_nb(&lb.peer, source.len(), SymAddr::heap(512))
            .expect("post nb get");
        let observed = loop {
            match get.poll().expect("poll nb get") {
                Some(bytes) => break bytes,
                None => std::thread::yield_now(),
            }
        };
        assert_eq!(observed, source);
        // After completion, poll keeps returning None (the request
        // wrapper caches the completion).

        // The short-circuits: empty put and zero-length get are
        // already-complete handles.
        let mut empty_put = lb
            .transport
            .put_nb(&lb.peer, Vec::new(), SymAddr::heap(0))
            .expect("empty nb put");
        assert!(empty_put.poll().expect("empty put complete"));
        let mut empty_get = lb
            .transport
            .get_nb(&lb.peer, 0, SymAddr::heap(0))
            .expect("zero-length nb get");
        let bytes = loop {
            match empty_get.poll().expect("zero-length get poll") {
                Some(bytes) => break bytes,
                None => std::thread::yield_now(),
            }
        };
        assert_eq!(bytes, Vec::<u8>::new());
        // The teardown ledger is empty: no request is live.
        assert_eq!(lb.transport.outstanding_requests().count(), 0);
    }

    /// The data-segment arm in process: a static registered in place
    /// with the job-wide data key is reachable through `SymAddr::data`
    /// on the same peer that serves the heap, the key travels as the
    /// 8-byte descriptor, a malformed descriptor is refused, and a data
    /// address on a peer without a data record is refused. Cross-process
    /// reachability is the DVM tests' and the C example's job.
    #[test]
    fn loopback_rma_reaches_a_data_segment_registered_in_place() {
        static mut SEGMENT: [u64; 64] = [0; 64];
        let lb = loopback(64 * 1024);
        let base = (&raw mut SEGMENT).cast::<u8>();
        // SAFETY: a static is mapped, writable memory for the whole
        // process, outliving the registration.
        let data = unsafe {
            lb.transport
                .register_data(base, std::mem::size_of::<[u64; 64]>())
        }
        .expect("data registration");
        assert_eq!(data.packed_descriptor(), DATA_MR_KEY.to_le_bytes());
        let blob = lb.transport.packed_address().expect("blob").to_vec();
        let heap_descriptor = lb.heap.packed_descriptor().to_vec();
        let segment = PeerSegment {
            descriptor: data.packed_descriptor(),
            base: data.local_base(),
        };
        let peer = lb
            .transport
            .create_endpoint(&blob, &heap_descriptor, lb.heap.local_base(), Some(segment))
            .expect("peer with a data segment");
        assert_eq!(peer.data_key, Some(DATA_MR_KEY));

        let source: Vec<u8> = (1..=32).collect();
        lb.transport
            .put_blocking(&peer, &source, SymAddr::data(64))
            .expect("put into the data segment");
        // SAFETY: inside SEGMENT; volatile reads observe the provider's write.
        let landed: Vec<u8> = (0..32)
            .map(|i| unsafe { std::ptr::read_volatile(base.add(64 + i)) })
            .collect();
        assert_eq!(landed, source);
        let mut back = vec![0_u8; 32];
        lb.transport
            .get_blocking(&peer, &mut back, SymAddr::data(64))
            .expect("get from the data segment");
        assert_eq!(back, source);

        let bad = PeerSegment {
            descriptor: &[1, 2, 3],
            base: data.local_base(),
        };
        assert!(
            lb.transport
                .create_endpoint(&blob, &heap_descriptor, lb.heap.local_base(), Some(bad))
                .is_err()
        );
        assert!(matches!(
            lb.transport.put_blocking(&lb.peer, &[1], SymAddr::data(0)),
            Err(Error::Usage(_))
        ));
        drop(data);
    }

    /// `register_heap` refuses the UCX-only allocation mode with a
    /// clear usage error (the mode cannot be served by this backend).
    #[test]
    fn heap_registration_refuses_the_ucx_allocation_mode() {
        let transport = FiTransport::new(1).expect("libfabric stack");
        // `FiHeap` is not `Debug` (it embeds the raw `Mr` handle), so
        // the refusal is matched by hand instead of `expect_err`.
        let error = match transport.register_heap(
            4096,
            AllocMode::Allocate,
            crate::symheap::base_alignment_for(4096),
        ) {
            Err(error) => error,
            Ok(_) => panic!("Allocate mode must be refused"),
        };
        assert!(matches!(error, Error::Usage(_)));
    }

    /// The nbi path (#77) over the loopback peer: a burst of
    /// `NBI_OUTSTANDING_BOUND + 64` handle-less puts never leaves more
    /// than the bound outstanding after any post (the drain before a post
    /// keeps `posted - completed` at or under it), `quiet` then completes
    /// all of them (every value checked through the heap's local copy),
    /// and a burst of handle-less gets is in its destinations after the
    /// next `quiet`. What it does NOT show: that the bound was ever
    /// reached — on the in-process loopback the provider may complete
    /// writes as fast as they are posted; the assertion is the invariant,
    /// not that the drain ran.
    #[test]
    fn loopback_nbi_bursts_stay_bounded_and_complete_at_quiet() {
        let lb = loopback(128 * 1024);
        let count = crate::transport::NBI_OUTSTANDING_BOUND + 64;
        let values: Vec<u64> = (0..count as u64).map(|i| i * 3 + 1).collect();
        for (i, value) in values.iter().enumerate() {
            // SAFETY: `values` lives, unmodified, past the quiet below.
            unsafe {
                lb.transport.put_nbi(
                    &lb.peer,
                    std::ptr::from_ref(value).cast(),
                    8,
                    SymAddr::heap(i * 8),
                )
            }
            .expect("post nbi put");
            let outstanding = lb.transport.posted.get() - lb.transport.shared.completed.get();
            assert!(
                outstanding <= crate::transport::NBI_OUTSTANDING_BOUND as u64,
                "{outstanding} transmits outstanding after nbi put {i}"
            );
        }
        lb.transport
            .quiet(&[&lb.peer])
            .expect("quiet completes the puts");
        let window = lb.heap.local_base() as usize;
        for (i, value) in values.iter().enumerate() {
            // SAFETY: slot i lies inside the 128 KiB heap; the volatile
            // read observes the provider's write.
            let landed = unsafe { std::ptr::read_volatile((window + i * 8) as *const u64) };
            assert_eq!(landed, *value, "slot {i} after quiet");
        }
        let mut back = vec![0_u64; count];
        for (i, slot) in back.iter_mut().enumerate() {
            // SAFETY: `back` is not touched until after the quiet below.
            unsafe {
                lb.transport.get_nbi(
                    &lb.peer,
                    std::ptr::from_mut(slot).cast(),
                    8,
                    SymAddr::heap(i * 8),
                )
            }
            .expect("post nbi get");
        }
        lb.transport
            .quiet(&[&lb.peer])
            .expect("quiet completes the gets");
        let back: Vec<u64> = back
            .iter()
            // SAFETY: a live element; the volatile read observes the
            // provider's fill.
            .map(|slot| unsafe { std::ptr::read_volatile(slot) })
            .collect();
        assert!(back == values, "nbi gets did not read the values back");
    }
}
