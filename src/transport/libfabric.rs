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
//! The provider is `tcp;ofi_rxm` by default. When `FI_PROVIDER` is unset,
//! that name is passed on the `fi_getinfo` hints ([`Hints::provider`]).
//! The library does not modify the process environment: under
//! `SHMEM_THREAD_FUNNELED` other threads may already exist during init
//! and may call `getenv`, so `setenv` is unsound. An explicit
//! `FI_PROVIDER` (`tcp`, `shm`, any other deployment value) is left
//! alone and filters `fi_getinfo` itself, so it wins over the default
//! (libfabric applies that variable on top of a hinted provider name;
//! setting both can empty the intersection or narrow a user list). The
//! backend's probed contract (`mr_mode 0` offset addressing,
//! `requested_key` honored, the atomic validity matrix) is the 1.22.0
//! `tcp;ofi_rxm` one; other providers fail loudly at the asserts instead
//! of misaddressing.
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
//! One active endpoint (`fi_endpoint`) with bound TX and RX completion
//! queues and two bound counters: the TX counter (bound `FI_SEND | FI_WRITE |
//! FI_READ`, so it counts every RMA and AMO this endpoint initiates) and
//! the RX counter (bound `FI_RECV`; the `progress-thread` build's handle,
//! see *Progress* below):
//!
//! - **Per-op correlation** (blocking RMA, nb RMA windows, strict AMOs,
//!   fetch AMOs): every op posts with a fresh heap-allocated context
//!   pointer; one progress round drains the TX and RX CQs into an inbox
//!   of completed contexts, and the op's wait/poll claims its entry by
//!   pointer identity. An error completion is attributed the same way
//!   (drained through `fi_cq_readerr`).
//! - **The completion ledger** is the CQ drain count: the transport
//!   counts every posted transmit (writes, reads, atomics, and the
//!   fire-and-forget posted AMOs, which carry a NULL context so their
//!   completions are dropped by the drain instead of flooding the inbox),
//!   and the drain counts every completion it observes (success and error
//!   alike). The wait records the posted count and waits for the drain to
//!   cover it. The CQ, not the TX counter, is the mechanism because the
//!   CQ is also where error completions are attributed; the counter now
//!   counts the same operations (a unit test pins `posted == counter`),
//!   but nothing waits on it.
//!
//! ## Remote completion (`quiet`, #59)
//!
//! OpenSHMEM's `quiet` means the operations are complete AT THE TARGET.
//! A libfabric transmit completion with the provider's default flags is
//! local only: on 1.22.0 `tcp;ofi_rxm` it arrives while the target's
//! memory does not yet hold the data (probed at every size from 8 B to
//! 1 MiB). Init therefore negotiates one of two remote-completion modes
//! and fails when neither is available:
//!
//! 1. **`FI_DELIVERY_COMPLETE`** (preferred): the hints request
//!    `tx_attr.op_flags = FI_DELIVERY_COMPLETE` and init checks the GRANTED
//!    `tx_op_flags`. Every write and AMO then completes only once it is
//!    visible at the target, so the drain-count wait above IS remote
//!    completion. `tcp;ofi_rxm` grants it. Cost: a blocking put waits one
//!    round trip (about 2x the latency of a local completion); pipelined
//!    puts about +18 %; nothing on AMOs (rxm AMOs are request/response).
//!    `fence` = the drain-count wait: every earlier operation is
//!    delivered before it returns, which orders it before every later one.
//! 2. **Read fence** (fallback, or forced with `OPENSHMEM_RS_FI_QUIET=
//!    read-fence`): only when the granted tx AND rx `msg_order` contain
//!    `FI_ORDER_RMA_RAW | FI_ORDER_RMA_WAW | FI_ORDER_ATOMIC_RAW` (the
//!    class bits; rxm with `FI_ATOMIC` refuses the generic `RAW|WAW` ones).
//!    The backend remembers which peers it wrote (puts) or updated with a
//!    non-fetching AMO since the last quiet (a per-peer bit plus a dirty
//!    list, touched only on this thread). `quiet` drains the CQs, then
//!    posts one 8-byte `fi_read` (written peers, ordered by `RMA_RAW`) and
//!    one 8-byte `FI_ATOMIC_READ` fetch (AMO peers, ordered by
//!    `ATOMIC_RAW`) of heap offset 0 on each dirty peer, and waits for
//!    them: a read that completes after the earlier writes is proof they
//!    landed (the ordering is per endpoint pair, so a heap read also
//!    covers writes into the peer's data segment). Fetching AMOs and gets
//!    need no fence (their result comes back from the target). `fence` =
//!    `quiet` in this mode: no granted bit orders an RMA write before a
//!    later AMO (or the reverse), so the ordering-only call has to
//!    complete the earlier operations. A fence that fails (a refused
//!    post, or an error from the wait) leaves every peer it took dirty,
//!    so a retried `quiet` fences them again (#120).
//!
//! If neither DC nor the ordering is granted, init fails with an error
//! that names the provider and both missing grants. The selected mode is
//! printed by `SMA_DEBUG` (`init: libfabric provider ..., quiet = ...`).
//! `quiet_pe` waits a SUPERSET (all posted transmits and every dirty
//! peer): stricter than the scoped contract, a guarantee, not a
//! violation.
//!
//! ## Progress (`OPENSHMEM_RS_FI_PROGRESS`, `progress-thread`)
//!
//! - **Default: manual.** The backend does not ask for
//!   `FI_PROGRESS_AUTO`, and `tcp;ofi_rxm` grants `FI_PROGRESS_MANUAL`:
//!   the provider moves data only inside libfabric calls, which every
//!   library call makes (see the crate's progress guarantee). A target
//!   that computes without calling the library serves nothing, so the
//!   default build is NOT OpenSHMEM 1.3 §Progress-conformant on this
//!   provider (the same decision as UCX `tcp`, N1), and a remote-complete
//!   quiet towards such a target waits for its next library call.
//! - **`OPENSHMEM_RS_FI_PROGRESS=auto`** hints `FI_PROGRESS_AUTO` data
//!   progress, requires the GRANTED value to be `Auto`, and then proves
//!   it at heap registration: a loopback write (delivery-complete when
//!   granted) of a known pattern into this PE's own heap, then plain
//!   volatile loads for at most 200 ms with NO libfabric call. Plain `tcp`
//!   grants AUTO and never progresses, so a grant alone is not trusted. A
//!   failed check is a loud init error. Measured cost on `tcp;ofi_rxm`
//!   (the provider's own thread): about 2.5x per blocking operation,
//!   35-60 % of a core under load, 0 % idle.
//! - **`progress-thread` feature** (MANUAL provider): the crate's
//!   progress thread (`src/progress.rs`) calls libfabric-rs's
//!   [`libfabric_rs::ProgressHandle::progress`] (`fi_cntr_read` on the RX counter) every
//!   `OPENSHMEM_RS_PROGRESS_INTERVAL_US`. The feature build hints
//!   `FI_THREAD_SAFE`, and `Domain::progress_handle` returns a handle only
//!   for a GRANTED `FI_THREAD_SAFE` domain, so init fails loudly without
//!   it. The thread never reads a CQ (it would steal the completions this
//!   thread correlates). With a VERIFIED `auto` grant the thread is not
//!   started: the provider already progresses, and a second poller only
//!   burns CPU.
//!
//! ## First contact with a peer
//!
//! rxm connects lazily: the first operation to a peer this PE has not
//! talked to yet (an AMO or anything else) waits for the connection
//! handshake, 1-20 ms on Beast, scaling with rxm's
//! `FI_OFI_RXM_CM_PROGRESS_INTERVAL` (default 10 ms). It is not an
//! atomic-path cost: a first get pays the same, and an AMO after it is
//! cheap. The first `shmem_barrier_all` connects each PE with its
//! dissemination partners. There is deliberately no eager all-peer
//! warm-up at init: it would open O(npes) connections per PE.
//!
//! ## Communication contexts (#144)
//!
//! A non-default context ([`FiCtx`]) is one more endpoint on the process
//! domain, opened from the same negotiated `fi_info` record as the
//! default one, with its own TX/RX CQs, TX/RX counters, posted count and
//! read-fence tables (a [`Lane`]; the default context is the
//! transport's own lane). The fabric, domain, heap and data-segment
//! MRs, and the address vector are shared. What that means per rule:
//!
//! - **Addressing: the same AV, no new insert, no exchange.** The context
//!   endpoint binds the one AV the default endpoint uses (libfabric
//!   1.22.0 `prov/util/src/util_ep.c:85` `ofi_ep_bind_av`: an AV keeps a
//!   list of bound endpoints; only binding the SAME endpoint twice is
//!   `-FI_EINVAL`). A context reaches PE `p` at the `fi_addr_t` that
//!   init's single `fi_av_insert` of `p`'s default-endpoint name returned
//!   ([`FiTransport::addresses`]), so rxm connects the context endpoint
//!   to the peer's DEFAULT endpoint, lazily, on first use
//!   (`prov/rxm/src/rxm_conn.c:446` `rxm_get_conn`, one connection per
//!   (rxm endpoint, peer); the peer record itself is AV-wide).
//! - **The peer needs nothing about the new endpoint.** The connection
//!   request carries the initiator's listening port
//!   (`rxm_conn.c:267`); the accepting default endpoint looks the
//!   initiator up by address and, finding no AV entry, allocates a peer
//!   record with `FI_ADDR_NOTAVAIL` (`rxm_conn.c:645-669`
//!   `rxm_process_connreq`, `prov/util/src/rxm_av.c:70-81,102`). RMA and
//!   atomics name only the target's MR key and offset, and the MRs are
//!   domain-scoped (`mr_mode` 0, above), so the target's DEFAULT
//!   endpoint serves every context's operations, and an atomic's
//!   response returns on the connection the request came in on
//!   (`prov/rxm/src/rxm_cq.c:1011` `rxm_atomic_send_resp`: `rx_buf->conn`).
//!   Contexts are therefore origin-side only: no new bootstrap record
//!   and no collective at create.
//! - **The AV lives for the process.** Every context endpoint holds the
//!   AV, and `fi_close` of an AV with bound endpoints is `-FI_EBUSY`
//!   (fi_av(3)), so the AV is leaked like the domain.
//! - **Progress.** Under `FI_PROGRESS_MANUAL` the default endpoint is
//!   what accepts this PE's incoming connections and applies incoming
//!   operations, for every context of every peer, so every context wait
//!   also drains the default endpoint's CQs once per round
//!   ([`CtxRounds`]; progress only, never a wait on the default's ledger).
//!   The progress thread's [`libfabric_rs::ProgressHandle`] stays on the
//!   default endpoint's RX counter: a context endpoint binds its own.
//!   The thread's `fi_cntr_read` can still run the tcp provider's
//!   domain-wide progress engine (`prov/tcp/src/xnet.h:476-516`: the
//!   endpoint, CQ and counter progress objects all resolve to
//!   `&domain->progress`), which also serves context connections. That
//!   is concurrent with this thread's context calls, so it relies on the
//!   `FI_THREAD_SAFE` grant the `progress-thread` build already requires
//!   (the engine takes its own locks, e.g. `progress->ep_lock` in
//!   `xnet_ep_close`, `prov/tcp/src/xnet_ep.c:585-610`); no crate state is
//!   shared with it.
//! - **Completion.** `ctx_quiet`/`ctx_fence` run [`Lane::complete_remote`]
//!   on the context's lane only: its own drain-count wait, then (read-fence
//!   mode) a fence read of its OWN dirty peers on its OWN endpoint, the
//!   endpoint its writes went out on (the `FI_ORDER_*_RAW` bits order one
//!   endpoint's operations). `FI_DELIVERY_COMPLETE`, the read-fence
//!   choice and the init-time error rule are per endpoint and come from
//!   the same `fi_info` record, so they are unchanged.
//! - **Threading.** No lock: the context's state is `Cell`/`RefCell`
//!   touched by one application thread at a time (the module's
//!   `## Threading`, and `crate::ctx`'s creator check for PRIVATE).
//!   A SERIALIZED context needs nothing more than the domain grant that
//!   already gives SERIALIZED.
//! - **No wait objects (#176).** Every counter is opened with
//!   `FI_WAIT_NONE` ([`polled_cntr_attr`]) and every CQ already is
//!   (libfabric-rs `CqAttr` zeroes `wait_obj`): nothing here calls
//!   `fi_cntr_wait` or `fi_cq_sread`, every wait is a poll loop. A wait
//!   object would cost a context: when any bound CQ or counter has one,
//!   rxm opens its internal MSG CQ with `FI_WAIT_FD` and nests that CQ's
//!   wait fd (which holds the tcp domain's progress epoll fd) into the
//!   wait set of every such CQ and counter at `fi_enable`
//!   (`prov/rxm/src/rxm_ep.c:1323-1347`, `:1384-1398`), and on 1.22.0
//!   `tcp;ofi_rxm` that nesting fails with `-FI_EINVAL` at about 100
//!   wait objects per process (`prov/util/src/util_wait.c:826-833`):
//!   `shmem_ctx_create` stopped at 48 contexts per PE, and first-touch
//!   connections ran out sooner. The next costs are memory and file
//!   descriptors: each context endpoint preposts `RXM_MSG_SRX_SIZE`
//!   (4096) receive buffers of 16 KiB on its own MSG SRX
//!   (`prov/rxm/src/rxm_cq.c:1782-1800`), about 135 MB per context per
//!   PE unless `FI_OFI_RXM_MSG_RX_SIZE` lowers it (libfabric reads it
//!   from the environment; this backend never sets it), and holds about
//!   7 fds plus 2 per peer it has touched (measured on Beast).
//!
//! ## Threading
//!
//! There is **no worker object** in libfabric: progress is the CQ drain
//! the backend performs inline. [`Transport::with_worker`] therefore hands
//! closures a [`FiWorker`]: a thin, `Arc`-shared handle to the
//! transport's progress state whose `progress()` runs one drain round
//! directly on the calling thread. No UCX worker concept is faked. The
//! transport is `!Send + !Sync` (pinned by compile_fail doctests).
//!
//! `shmem_init` and `init_thread(SINGLE|FUNNELED)` keep today's grant:
//! no threading hint, unless the `progress-thread` feature is on, which
//! still hints `FI_THREAD_SAFE` and still takes no crate lock.
//! `init_thread(SERIALIZED)` hints `FI_THREAD_DOMAIN` (fi_domain(3): the
//! application serializes every object on the domain — the SERIALIZED
//! contract) and accepts a granted `FI_THREAD_SAFE` (stronger; every
//! provider must support it, and `tcp;ofi_rxm` 1.22.0 returns it for a
//! DOMAIN hint). If neither is granted, the provided level is FUNNELED
//! and init still succeeds. `init_thread(MULTIPLE)` uses that same
//! grant and provides SERIALIZED, never MULTIPLE (slice 26). The grant
//! is reduced to a ceiling ([`thread_ceiling`]) and the level comes from
//! the same [`crate::thread::ThreadLevel::granted`] decision UCX uses,
//! through [`Transport::provided_thread_level`]. No `Cell`/`RefCell` is
//! replaced: at SERIALIZED one application thread at a time is inside
//! the library, and the program's own serialization (the lock or join
//! that orders its calls) gives the happens-before between them. The
//! progress thread still only calls `fi_cntr_read`.
//!
//! **No crate lock in the `progress-thread` build.** Unlike UCX (where the
//! progress thread and the application share a `Serialized` worker behind
//! a mutex), the libfabric progress thread shares NO crate state: it owns
//! a [`libfabric_rs::ProgressHandle`] over a leaked counter and calls only
//! `fi_cntr_read`. The provider serializes that call against this
//! thread's posts and CQ reads itself, because the granted threading is
//! `FI_THREAD_SAFE` (fi_domain(3): any resource through any interface,
//! without restriction). The inbox, ledger and dirty set stay
//! `Cell`/`RefCell` state that only the application thread inside the
//! library touches (the init thread at FUNNELED; one thread at a time at
//! SERIALIZED), so the hot path keeps zero crate locks in both builds.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::os::raw::c_void;
use std::sync::Arc;
use std::time::{Duration, Instant};

use libfabric_rs::{
    AtomicElem, AtomicOp, Av, AvAttr, Cntr, CntrAttr, CntrBind, CntrWait, CompareAtomicOp, Cq,
    CqAttr, CqErrEntry, CqFormat, Domain, Ep, Error as FiError, Fabric, FabricInfo, FetchAtomicOp,
    Hints, Info, Mr, MrAccess, MrAttr, MsgOrder, OpFlags, Progress, SafeAv, SafeCntr, SafeCq,
    SafeDomain, SafeEp, TaggedEntry, Threading,
};

use crate::addr::{Segment, SymAddr};
use crate::error::{Error, Result};
use crate::symheap::AllocMode;
use crate::transport::state::{Book, Counter, OnceSlot, OneThread, Shareable, StateModel};
use crate::transport::{
    AmoOp, AmoPostOp, AmoWidth, CtxThreading, FetchAmoOp, GetOpHandle, HeapSegment,
    OutstandingRequests, PeerRecord, PeerSegment, PutOpHandle, Transport, TransportCapabilities,
    WorkerProgress,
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
/// `FI_PROVIDER` (passed on the `fi_getinfo` hints; see the module docs).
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

/// The data-progress request: `OPENSHMEM_RS_FI_PROGRESS=manual|auto`
/// (unset or empty = `manual`, the default; any other value is an init
/// error). See the module docs, *Progress*.
pub(crate) const ENV_FI_PROGRESS: &str = "OPENSHMEM_RS_FI_PROGRESS";

/// The remote-completion request: `OPENSHMEM_RS_FI_QUIET=auto|read-fence`
/// (unset or empty = `auto`: `FI_DELIVERY_COMPLETE` when granted, else the
/// read fence). `read-fence` skips the delivery-complete request so the
/// fallback can be exercised on a provider that grants DC; it still
/// requires the ordering grant. Any other value is an init error.
pub(crate) const ENV_FI_QUIET: &str = "OPENSHMEM_RS_FI_QUIET";

/// How long the `auto` self-test watches its own heap word with plain
/// loads and no libfabric call. In the backend, rxm's AUTO thread lands
/// the loopback write in about 8-12 µs on Beast (the `SMA_DEBUG` line);
/// the campaign's raw C probe measured 11.6-13.4 ms for a first operation
/// with connection set-up inside the window. Plain `tcp`'s
/// granted-but-absent AUTO never lands it.
pub(crate) const AUTO_SELF_TEST_BUDGET: Duration = Duration::from_millis(200);

/// The pattern the `auto` self-test writes (nonzero: the heap starts
/// zeroed, so a landed write is unambiguous).
const AUTO_SELF_TEST_PATTERN: u64 = 0x5EED_A070_5E1F_7E57;

/// The ordering the read-fence quiet needs from the provider (granted on
/// BOTH the tx and the rx side): an RMA read after RMA writes, writes in
/// order, and an atomic read after atomic writes. The class bits, not the
/// generic `FI_ORDER_RAW | FI_ORDER_WAW`: rxm with `FI_ATOMIC` refuses
/// the generic ones (fi_rxm(7); probed on 1.22.0).
pub(crate) const FENCE_ORDER: MsgOrder = MsgOrder::from_bits(
    MsgOrder::RMA_RAW.bits() | MsgOrder::RMA_WAW.bits() | MsgOrder::ATOMIC_RAW.bits(),
);

/// `OPENSHMEM_RS_FI_PROGRESS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DataProgress {
    /// No `FI_PROGRESS_AUTO` request (the provider's default applies:
    /// MANUAL on `tcp;ofi_rxm`).
    Manual,
    /// Request `FI_PROGRESS_AUTO`; require the grant and the self-test.
    Auto,
}

/// `OPENSHMEM_RS_FI_QUIET`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuietRequest {
    /// `FI_DELIVERY_COMPLETE` when granted, else the read fence.
    Auto,
    /// Do not request `FI_DELIVERY_COMPLETE`; use the read fence.
    ReadFence,
}

/// The remote-completion mode init selected (module docs, *Remote
/// completion*).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuietMode {
    /// Granted `FI_DELIVERY_COMPLETE`: the drain-count wait is remote.
    DeliveryComplete,
    /// Drain, then one read per dirty peer (ordering-backed).
    ReadFence,
}

impl std::fmt::Display for QuietMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            QuietMode::DeliveryComplete => "FI_DELIVERY_COMPLETE",
            QuietMode::ReadFence => "read fence (RMA_RAW|RMA_WAW|ATOMIC_RAW)",
        })
    }
}

/// The backend configuration read from the environment at init.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FiConfig {
    pub(crate) progress: DataProgress,
    pub(crate) quiet: QuietRequest,
    /// Hint `FI_THREAD_SAFE` (the `progress-thread` build: the progress
    /// handle exists only under that grant). This wins over
    /// [`Self::requested`]: a progress thread calls `fi_cntr_read` while
    /// the application posts, so a DOMAIN-only grant cannot host it.
    pub(crate) thread_safe: bool,
    /// The OpenSHMEM level the caller asked for. `SERIALIZED` hints
    /// `FI_THREAD_DOMAIN` and `MULTIPLE` hints `FI_THREAD_SAFE` (see
    /// [`threading_hint`]), unless `thread_safe` already hints
    /// `FI_THREAD_SAFE`. `SINGLE` and `FUNNELED` leave the threading hint
    /// unset (today's grant).
    pub(crate) requested: crate::thread::ThreadLevel,
    /// Test-only override of the grant the level decision reads. The
    /// domain is still opened on the real `fi_getinfo` grant, so a
    /// `progress-thread` handle still requires the real `FI_THREAD_SAFE`.
    /// Beast's `tcp;ofi_rxm` raises a DOMAIN request to SAFE; the
    /// DOMAIN-only and refuse branches are covered by setting this. At
    /// MULTIPLE, a fake that is not `FI_THREAD_SAFE` also skips the
    /// [`SafeDomain`] wrap, as a real non-SAFE grant makes
    /// [`SafeDomain::new`] refuse it.
    #[cfg(test)]
    pub(crate) fake_grant: Option<Threading>,
    /// Test-only: replace the threading hint (so a real provider can be
    /// made to grant less than SAFE at MULTIPLE: `sockets` grants exactly
    /// a hinted `FI_THREAD_DOMAIN`).
    #[cfg(test)]
    pub(crate) force_hint: Option<Threading>,
}

impl FiConfig {
    /// Parse the two variables (`None` = unset). Values are trimmed and
    /// case-insensitive; empty means unset; anything else is a usage
    /// error naming the variable, so a typo cannot silently select the
    /// non-conformant default.
    pub(crate) fn parse(progress: Option<&str>, quiet: Option<&str>) -> Result<Self> {
        let norm = |v: Option<&str>| v.map(|v| v.trim().to_ascii_lowercase());
        let progress = match norm(progress).as_deref() {
            None | Some("") | Some("manual") => DataProgress::Manual,
            Some("auto") => DataProgress::Auto,
            Some(_) => {
                return Err(Error::Usage(
                    "OPENSHMEM_RS_FI_PROGRESS must be `manual` or `auto`",
                ));
            }
        };
        let quiet = match norm(quiet).as_deref() {
            None | Some("") | Some("auto") => QuietRequest::Auto,
            Some("read-fence") => QuietRequest::ReadFence,
            Some(_) => {
                return Err(Error::Usage(
                    "OPENSHMEM_RS_FI_QUIET must be `auto` or `read-fence`",
                ));
            }
        };
        Ok(Self {
            progress,
            quiet,
            thread_safe: cfg!(feature = "progress-thread"),
            requested: crate::thread::ThreadLevel::Funneled,
            #[cfg(test)]
            fake_grant: None,
            #[cfg(test)]
            force_hint: None,
        })
    }

    /// Read the configuration from the process environment (a non-UTF-8
    /// value is an error, like an unknown one).
    ///
    /// Test builds also read [`TEST_ENV_FAKE_GRANT`] and
    /// [`TEST_ENV_FORCE_HINT`] (`domain`, `fid` or `safe`), so a DVM test
    /// can drive `init_thread` through a non-SAFE grant. Release builds
    /// never read them.
    pub(crate) fn from_env() -> Result<Self> {
        let read = |name: &str, error: &'static str| match std::env::var(name) {
            Ok(value) => Ok(Some(value)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(std::env::VarError::NotUnicode(_)) => Err(Error::Usage(error)),
        };
        let progress = read(
            ENV_FI_PROGRESS,
            "OPENSHMEM_RS_FI_PROGRESS is not valid UTF-8",
        )?;
        let quiet = read(ENV_FI_QUIET, "OPENSHMEM_RS_FI_QUIET is not valid UTF-8")?;
        #[allow(unused_mut)]
        let mut config = Self::parse(progress.as_deref(), quiet.as_deref())?;
        #[cfg(test)]
        {
            let threading = |name: &str| match std::env::var(name).ok().as_deref() {
                Some("domain") => Some(Threading::Domain),
                Some("fid") => Some(Threading::Fid),
                Some("safe") => Some(Threading::Safe),
                _ => None,
            };
            config.fake_grant = threading(TEST_ENV_FAKE_GRANT);
            config.force_hint = threading(TEST_ENV_FORCE_HINT);
        }
        Ok(config)
    }
}

/// Test builds only: [`FiConfig::fake_grant`] from the environment.
#[cfg(test)]
pub(crate) const TEST_ENV_FAKE_GRANT: &str = "OPENSHMEM_RS_TEST_FI_FAKE_GRANT";
/// Test builds only: [`FiConfig::force_hint`] from the environment.
#[cfg(test)]
pub(crate) const TEST_ENV_FORCE_HINT: &str = "OPENSHMEM_RS_TEST_FI_FORCE_HINT";

/// The remote-completion decision, from what the provider GRANTED:
/// `dc_granted` = the delivery-complete query's record echoed
/// `FI_DELIVERY_COMPLETE` in `tx_op_flags`; `fence_order` = the
/// read-fence query's granted `(tx, rx)` `msg_order`, `None` when that
/// query found no provider. `Err` carries the human-readable reason the
/// fallback was refused (the caller adds the provider and the DC
/// outcome).
pub(crate) fn select_quiet_mode(
    dc_granted: bool,
    fence_order: Option<(MsgOrder, MsgOrder)>,
) -> std::result::Result<QuietMode, String> {
    if dc_granted {
        return Ok(QuietMode::DeliveryComplete);
    }
    match fence_order {
        Some((tx, rx)) if tx.contains(FENCE_ORDER) && rx.contains(FENCE_ORDER) => {
            Ok(QuietMode::ReadFence)
        }
        Some((tx, rx)) => Err(format!(
            "msg_order {FENCE_ORDER} not granted (tx {tx}, rx {rx})"
        )),
        None => Err(format!(
            "msg_order {FENCE_ORDER} refused (no provider matches the ordering hint)"
        )),
    }
}

/// The data-progress decision from the GRANTED `data_progress`:
/// `Ok(true)` = run the AUTO self-test, `Ok(false)` = manual (nothing to
/// verify; a provider that is AUTO anyway still progresses on its own),
/// `Err` = `auto` was requested and not granted.
pub(crate) fn check_progress_grant(
    requested: DataProgress,
    granted: Progress,
    provider: &str,
) -> std::result::Result<bool, String> {
    match (requested, granted) {
        (DataProgress::Manual, _) => Ok(false),
        (DataProgress::Auto, Progress::Auto) => Ok(true),
        (DataProgress::Auto, other) => Err(format!(
            "OPENSHMEM_RS_FI_PROGRESS=auto: provider {provider} granted data_progress \
             {other:?}, not FI_PROGRESS_AUTO; unset OPENSHMEM_RS_FI_PROGRESS or use the \
             progress-thread build"
        )),
    }
}

/// The self-test verdict (see [`FiTransport::verify_auto_progress`]).
pub(crate) fn auto_self_test_verdict(
    landed: Option<Duration>,
    provider: &str,
) -> std::result::Result<Duration, String> {
    landed.ok_or_else(|| {
        format!(
            "provider {provider} granted FI_PROGRESS_AUTO but did not progress (a loopback \
             delivery-complete write did not land within {} ms without libfabric calls); \
             unset OPENSHMEM_RS_FI_PROGRESS or use the progress-thread build",
            AUTO_SELF_TEST_BUDGET.as_millis()
        )
    })
}

/// Spin on `landed()` with no other work for at most `budget`: the
/// self-test's observation window (the closure must make NO libfabric
/// call). Returns when it became true.
pub(crate) fn spin_until(mut landed: impl FnMut() -> bool, budget: Duration) -> Option<Duration> {
    let start = Instant::now();
    loop {
        if landed() {
            return Some(start.elapsed());
        }
        if start.elapsed() >= budget {
            return None;
        }
        std::hint::spin_loop();
    }
}

/// The `auto` self-test's observation window: plain volatile loads of
/// `word` until it holds [`AUTO_SELF_TEST_PATTERN`], for at most
/// [`AUTO_SELF_TEST_BUDGET`], with NO libfabric call (so a provider that
/// only progresses inside calls cannot land the write). `Some(elapsed)`
/// = it landed.
///
/// # Safety
///
/// `word` must be aligned and valid for volatile reads for the whole
/// window (the provider may write it concurrently; that is the point).
pub(crate) unsafe fn self_test_window(word: *const u64) -> Option<Duration> {
    spin_until(
        // SAFETY: the caller's contract; the volatile read observes the
        // provider's write.
        || unsafe { std::ptr::read_volatile(word) } == AUTO_SELF_TEST_PATTERN,
        AUTO_SELF_TEST_BUDGET,
    )
}

/// The attributes of every counter this backend opens: completion
/// events, `FI_WAIT_NONE` (#176, module docs *Communication contexts*).
///
/// Each counter is only ever polled: the TX counters are read
/// (`fi_cntr_read`) by unit tests alone, the default endpoint's RX
/// counter by the `progress-thread` build's
/// [`libfabric_rs::ProgressHandle`] (also `fi_cntr_read`), and a
/// context's RX counter not at all. `ofi_cntr_read` runs the counter's
/// progress function whatever its wait object
/// (`prov/util/src/util_cntr.c:72-80`), and the `FI_WAIT_NONE` ops
/// table keeps `read`/`readerr`/`add`/`set` and refuses only `wait`
/// (`util_cntr.c:196-205`), so the progress thread is unaffected. A
/// counter that needed `fi_cntr_wait` would need its own attributes
/// and would bring back rxm's per-endpoint wait-fd nesting.
fn polled_cntr_attr() -> CntrAttr {
    CntrAttr::new().wait(CntrWait::None)
}

/// An init failure whose text is built at run time (provider names,
/// granted values). `Error` carries `&'static str`, so the message is
/// leaked: once, on a fatal init path, bounded by the number of failed
/// inits.
fn init_error(message: String) -> Error {
    Error::Internal(Box::leak(message.into_boxed_str()))
}

/// The capability bits every query carries.
const CAPS: u64 = FI_MSG | FI_TAGGED | FI_RMA | FI_ATOMICS;

/// The provider record init opens, and the remote-completion mode it
/// was negotiated with.
struct Negotiated {
    list: FabricInfo,
    quiet: QuietMode,
}

/// Provider name for the `fi_getinfo` hints, or `None` when `FI_PROVIDER`
/// is already set.
///
/// An explicit `FI_PROVIDER` filters provider registration and is the
/// only selection: libfabric applies it on top of `hints.prov_name`, so
/// setting both can empty the intersection or narrow a user list. When
/// it is unset, the probed default goes on the hints. This never calls
/// `setenv`. `SHMEM_THREAD_FUNNELED` allows other threads during init,
/// and those threads may call `getenv`.
fn default_provider_hint() -> Option<&'static str> {
    if std::env::var_os("FI_PROVIDER").is_none() {
        Some(DEFAULT_PROVIDER)
    } else {
        None
    }
}

/// The highest OpenSHMEM level a libfabric domain grant supports.
///
/// [`crate::thread::ThreadLevel::Serialized`] when the grant is
/// `FI_THREAD_DOMAIN` (fi_domain(3): the application serializes every
/// object on the domain — exactly the SERIALIZED contract) or
/// `FI_THREAD_SAFE` (stronger; the provider serializes). Anything else
/// — `FID`, `ENDPOINT`, `COMPLETION`, `UNSPEC`, `Other` — is
/// [`crate::thread::ThreadLevel::Funneled`]. That is conservative, not
/// forced: `FID`, `ENDPOINT` and `COMPLETION` each ask the application to
/// serialize a subset of the domain's objects, which a SERIALIZED program
/// also does. Issue #142 accepts exactly DOMAIN or SAFE, and no test here
/// can open a domain on those other models, so they are not widened.
/// Never `MULTIPLE`, even for `FI_THREAD_SAFE`: this is the ceiling of the
/// RAW stack, whose `Cell`/`RefCell` state is not concurrent. MULTIPLE is
/// the ceiling of the [`SafeDomain`] stack only, which `init_thread(MULTIPLE)`
/// opens when the grant is `FI_THREAD_SAFE` ([`FiTransport::with_config`]).
///
/// The level itself is [`crate::thread::ThreadLevel::granted`] of this
/// ceiling, the same decision UCX makes: `SINGLE`/`FUNNELED` are provided
/// as requested even on a SAFE grant (D1), and a low ceiling does not
/// fail init.
pub(crate) fn thread_ceiling(granted: Threading) -> crate::thread::ThreadLevel {
    match granted {
        Threading::Domain | Threading::Safe => crate::thread::ThreadLevel::Serialized,
        Threading::Unspec
        | Threading::Fid
        | Threading::Completion
        | Threading::Endpoint
        | Threading::Other(_) => crate::thread::ThreadLevel::Funneled,
    }
}

/// The `fi_getinfo` threading hint for this configuration.
///
/// The `progress-thread` build always hints `FI_THREAD_SAFE`: the
/// progress handle exists only under that grant, and a second thread
/// calls `fi_cntr_read` (tcp's `xnet_cntr_ops` assume no parallel waiter
/// under `FI_THREAD_DOMAIN`, xnet_cq.c). `MULTIPLE` hints `FI_THREAD_SAFE`
/// (the [`SafeDomain`] stack needs that grant). `SERIALIZED` otherwise
/// hints `FI_THREAD_DOMAIN`. `SINGLE` and `FUNNELED` hint nothing, which
/// is today's grant (`FI_THREAD_UNSPEC`: the provider returns the model
/// that allows the greatest parallelism).
pub(crate) fn threading_hint(config: &FiConfig) -> Option<Threading> {
    #[cfg(test)]
    if let Some(forced) = config.force_hint {
        return Some(forced);
    }
    if config.thread_safe {
        return Some(Threading::Safe);
    }
    match config.requested {
        crate::thread::ThreadLevel::Multiple => Some(Threading::Safe),
        crate::thread::ThreadLevel::Serialized => Some(Threading::Domain),
        crate::thread::ThreadLevel::Single | crate::thread::ThreadLevel::Funneled => None,
    }
}

/// The fi_getinfo negotiation (module docs, *Remote completion*): the
/// base hints (caps; the default provider when `FI_PROVIDER` is unset;
/// the threading hint from [`threading_hint`]; `FI_PROGRESS_AUTO`
/// under `auto`), then the DC query, then the read-fence query, else an
/// error naming the provider and both grants.
///
/// A level threading hint (`FI_THREAD_DOMAIN` for SERIALIZED,
/// `FI_THREAD_SAFE` for MULTIPLE) that matches no provider is retried
/// with no threading hint. That is not an init failure: the level
/// decision reads whatever the retry grants (a MULTIPLE request then
/// gets the [`SafeDomain`] stack only if the unhinted grant is SAFE).
/// The `progress-thread` build's SAFE hint is not retried: its progress
/// handle needs that grant, and init fails without it.
fn negotiate(config: &FiConfig) -> Result<Negotiated> {
    let provider_hint = default_provider_hint();
    let hints_for = |progress: DataProgress, threading: Option<Threading>| {
        let mut hints = Hints::new().caps(CAPS);
        if let Some(name) = provider_hint {
            hints = hints.provider(name);
        }
        if let Some(threading) = threading {
            hints = hints.threading(threading);
        }
        if progress == DataProgress::Auto {
            hints = hints.data_progress(Progress::Auto);
        }
        hints
    };
    let mut threading = threading_hint(config);
    let provider = match FabricInfo::get_with_hints(&hints_for(config.progress, threading)) {
        Ok(list) => list.first().provider().to_owned(),
        Err(_) if threading.is_some() && !config.thread_safe => {
            // The level hint was refused. Today's grant (no threading
            // hint), then the same quiet negotiation. Do not fail init.
            threading = None;
            match FabricInfo::get_with_hints(&hints_for(config.progress, threading)) {
                Ok(list) => list.first().provider().to_owned(),
                Err(_) => {
                    return Err(Error::Internal(
                        "no libfabric provider matches the RMA + atomics capability hint \
                         (check FI_PROVIDER and the FI_PREFIX/LD_LIBRARY_PATH setup)",
                    ));
                }
            }
        }
        Err(_) => {
            if config.progress == DataProgress::Auto {
                if let Ok(list) =
                    FabricInfo::get_with_hints(&hints_for(DataProgress::Manual, threading))
                {
                    return Err(init_error(format!(
                        "OPENSHMEM_RS_FI_PROGRESS=auto: provider {} offers no \
                         FI_PROGRESS_AUTO data progress with RMA + atomics; unset \
                         OPENSHMEM_RS_FI_PROGRESS or use the progress-thread build",
                        list.first().provider()
                    )));
                }
            }
            return Err(Error::Internal(
                "no libfabric provider matches the RMA + atomics capability hint \
                 (check FI_PROVIDER and the FI_PREFIX/LD_LIBRARY_PATH setup)",
            ));
        }
    };
    let dc_outcome = match config.quiet {
        QuietRequest::ReadFence => "not requested (OPENSHMEM_RS_FI_QUIET=read-fence)".to_owned(),
        QuietRequest::Auto => {
            match FabricInfo::get_with_hints(
                &hints_for(config.progress, threading).tx_op_flags(OpFlags::DELIVERY_COMPLETE),
            ) {
                Ok(list) => {
                    let granted = list.first().tx_op_flags();
                    if granted.contains(OpFlags::DELIVERY_COMPLETE) {
                        return Ok(Negotiated {
                            list,
                            quiet: QuietMode::DeliveryComplete,
                        });
                    }
                    format!("not granted (tx_op_flags {granted})")
                }
                Err(error) => format!("refused ({error})"),
            }
        }
    };
    let fence =
        FabricInfo::get_with_hints(&hints_for(config.progress, threading).msg_order(FENCE_ORDER))
            .ok();
    let fence_order = fence
        .as_ref()
        .map(|list| (list.first().tx_msg_order(), list.first().rx_msg_order()));
    match select_quiet_mode(false, fence_order) {
        Ok(quiet) => Ok(Negotiated {
            list: fence.expect("a granted order implies a record"),
            quiet,
        }),
        Err(fence_reason) => Err(init_error(format!(
            "libfabric provider {provider} offers no remote-completion quiet: \
             FI_DELIVERY_COMPLETE {dc_outcome}, and the read-fence fallback's {fence_reason}"
        ))),
    }
}

/// Which kind of fence a dirty peer needs (read-fence mode only).
const DIRTY_RMA: u8 = 1;
const DIRTY_AMO: u8 = 2;

/// What the read fence needs to address one peer.
#[derive(Debug, Clone, Copy)]
struct FencePeer {
    fi_addr: libfabric_rs::FiAddr,
    key: u64,
}

/// One peer's bootstrap records, checked: its `fi_getname` bytes, the
/// job-wide heap key, and the data-segment key (when it has one).
struct ParsedPeer<'a> {
    name: &'a [u8],
    key: u64,
    data_key: Option<u64>,
}

/// Parse and cross-check one peer's bootstrap records (the blob, the
/// separately published heap descriptor and base, the data-segment
/// record): [`Transport::create_endpoint`]'s check, and the same check a
/// context runs on first touch from the retained [`PeerRecord`]. A
/// mismatch means the job bootstrapped asymmetrically and must fail
/// loudly, not misaddress.
fn parse_peer_record<'a>(
    address: &'a [u8],
    heap_descriptor: &[u8],
    heap_base: u64,
    data: Option<PeerSegment<'_>>,
) -> Result<ParsedPeer<'a>> {
    if address.len() < 4 + 16 {
        return Err(Error::Internal("truncated libfabric bootstrap blob"));
    }
    let name_len = u32::from_le_bytes([address[0], address[1], address[2], address[3]]) as usize;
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
    Ok(ParsedPeer {
        name,
        key,
        data_key,
    })
}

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

/// One completed-but-unclaimed operation's correlation identity: the
/// address of its `Box<OpCtx>` (see [`OpCtx`]), or null for a
/// fire-and-forget posted AMO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OpToken(*mut c_void);

// SAFETY: an `OpToken` is an address used only as a key: the inbox
// compares it with `==` and hands it back to the one handle that owns the
// `Box<OpCtx>` behind it (which reclaims it on its own thread). Nothing
// reads or writes through it, so moving the address to another thread
// moves no access. `Send` is what a `Shareable` inbox (`Mutex<Vec<..>>`)
// needs to be `Sync`.
unsafe impl Send for OpToken {}

// ── The two handle stacks (slice 26) ──────────────────────────────────
//
// The FUNNELED / SINGLE / SERIALIZED stack is the raw libfabric-rs handles
// (`Domain`, `Av`, `Cq`, `Cntr`, `Ep`: `!Send + !Sync`), exactly as before
// this slice. The MULTIPLE stack is libfabric-rs's `SafeDomain` and the
// `Send + Sync` handles it opens (`SafeAv`, `SafeCq`, `SafeCntr`,
// `SafeEp`), built only on a checked `FI_THREAD_SAFE` grant. No raw
// handle is ever made `Sync` here. The lane code is generic over the
// flavor ([`Flavor`]) through the small traits below, so the raw stack's
// lane compiles to the same calls it made before.

/// The CQ calls a lane's progress drain makes.
trait CqOps: 'static {
    fn read_tagged(&self) -> std::result::Result<Option<TaggedEntry>, FiError>;
    fn readerr(&self) -> std::result::Result<CqErrEntry, FiError>;
}

impl CqOps for Cq<'static> {
    #[inline(always)]
    fn read_tagged(&self) -> std::result::Result<Option<TaggedEntry>, FiError> {
        Cq::read_tagged(self)
    }

    #[inline(always)]
    fn readerr(&self) -> std::result::Result<CqErrEntry, FiError> {
        Cq::readerr(self)
    }
}

impl CqOps for SafeCq<'static> {
    #[inline(always)]
    fn read_tagged(&self) -> std::result::Result<Option<TaggedEntry>, FiError> {
        SafeCq::read_tagged(self)
    }

    #[inline(always)]
    fn readerr(&self) -> std::result::Result<CqErrEntry, FiError> {
        SafeCq::readerr(self)
    }
}

/// The endpoint data operations a lane posts. Every method keeps the
/// unsafe CONTRACT of the libfabric-rs operation of the same name (the
/// buffers stay valid until the completion with that context is read).
trait EpOps: 'static {
    /// # Safety
    /// The CONTRACT of `Ep::write`.
    unsafe fn write(
        &self,
        buf: &[u8],
        dest: libfabric_rs::FiAddr,
        remote_addr: u64,
        mr_key: u64,
        context: *mut c_void,
    ) -> std::result::Result<(), FiError>;
    /// # Safety
    /// The CONTRACT of `Ep::read`.
    unsafe fn read(
        &self,
        buf: &mut [u8],
        src: libfabric_rs::FiAddr,
        remote_addr: u64,
        mr_key: u64,
        context: *mut c_void,
    ) -> std::result::Result<(), FiError>;
    /// # Safety
    /// The CONTRACT of `Ep::atomic`.
    unsafe fn atomic<T: AtomicElem>(
        &self,
        operands: &[T],
        op: AtomicOp,
        dest: libfabric_rs::FiAddr,
        remote_addr: u64,
        mr_key: u64,
        context: *mut c_void,
    ) -> std::result::Result<(), FiError>;
    /// # Safety
    /// The CONTRACT of `Ep::fetch_atomic`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn fetch_atomic<T: AtomicElem>(
        &self,
        operands: &[T],
        results: &mut [T],
        op: FetchAtomicOp,
        dest: libfabric_rs::FiAddr,
        remote_addr: u64,
        mr_key: u64,
        context: *mut c_void,
    ) -> std::result::Result<(), FiError>;
    /// # Safety
    /// The CONTRACT of `Ep::compare_atomic`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn compare_atomic<T: AtomicElem>(
        &self,
        values: &[T],
        compares: &[T],
        results: &mut [T],
        op: CompareAtomicOp,
        dest: libfabric_rs::FiAddr,
        remote_addr: u64,
        mr_key: u64,
        context: *mut c_void,
    ) -> std::result::Result<(), FiError>;
}

/// One `EpOps` impl per endpoint type: each method forwards to the
/// inherent method of the same name (the raw `Ep`'s or `SafeEp`'s).
macro_rules! forward_ep_ops {
    ($ty:ty) => {
        impl EpOps for $ty {
            #[inline(always)]
            unsafe fn write(
                &self,
                buf: &[u8],
                dest: libfabric_rs::FiAddr,
                remote_addr: u64,
                mr_key: u64,
                context: *mut c_void,
            ) -> std::result::Result<(), FiError> {
                // SAFETY: the caller keeps this CONTRACT (the trait's).
                unsafe { <$ty>::write(self, buf, dest, remote_addr, mr_key, context) }
            }

            #[inline(always)]
            unsafe fn read(
                &self,
                buf: &mut [u8],
                src: libfabric_rs::FiAddr,
                remote_addr: u64,
                mr_key: u64,
                context: *mut c_void,
            ) -> std::result::Result<(), FiError> {
                // SAFETY: the caller keeps this CONTRACT (the trait's).
                unsafe { <$ty>::read(self, buf, src, remote_addr, mr_key, context) }
            }

            #[inline(always)]
            unsafe fn atomic<T: AtomicElem>(
                &self,
                operands: &[T],
                op: AtomicOp,
                dest: libfabric_rs::FiAddr,
                remote_addr: u64,
                mr_key: u64,
                context: *mut c_void,
            ) -> std::result::Result<(), FiError> {
                // SAFETY: the caller keeps this CONTRACT (the trait's).
                unsafe { <$ty>::atomic(self, operands, op, dest, remote_addr, mr_key, context) }
            }

            #[inline(always)]
            unsafe fn fetch_atomic<T: AtomicElem>(
                &self,
                operands: &[T],
                results: &mut [T],
                op: FetchAtomicOp,
                dest: libfabric_rs::FiAddr,
                remote_addr: u64,
                mr_key: u64,
                context: *mut c_void,
            ) -> std::result::Result<(), FiError> {
                // SAFETY: the caller keeps this CONTRACT (the trait's).
                unsafe {
                    <$ty>::fetch_atomic(
                        self,
                        operands,
                        results,
                        op,
                        dest,
                        remote_addr,
                        mr_key,
                        context,
                    )
                }
            }

            #[inline(always)]
            unsafe fn compare_atomic<T: AtomicElem>(
                &self,
                values: &[T],
                compares: &[T],
                results: &mut [T],
                op: CompareAtomicOp,
                dest: libfabric_rs::FiAddr,
                remote_addr: u64,
                mr_key: u64,
                context: *mut c_void,
            ) -> std::result::Result<(), FiError> {
                // SAFETY: the caller keeps this CONTRACT (the trait's).
                unsafe {
                    <$ty>::compare_atomic(
                        self,
                        values,
                        compares,
                        results,
                        op,
                        dest,
                        remote_addr,
                        mr_key,
                        context,
                    )
                }
            }
        }
    };
}

forward_ep_ops!(FiEp);
forward_ep_ops!(SafeFiEp);

/// The endpoint type every MULTIPLE-stack [`Lane`] posts on: the
/// endpoint borrows extended to `'static` (see [`Safe::open`]).
type SafeFiEp = SafeEp<'static, 'static>;

/// Everything [`Flavor::open`] creates for one lane: the endpoint, its TX
/// counter, its TX/RX CQs and its RX counter. The endpoint is bound to
/// all four, so it must drop first ([`Lane`] declares `ep` first; the RX
/// counter is kept beside the lane and dropped after it).
struct Opened<F: Flavor> {
    ep: F::Ep,
    tx_cntr: F::Cntr,
    tx_cq: F::Cq,
    rx_cq: F::Cq,
    rx_cntr: F::Cntr,
}

/// A handle stack: the domain-level objects a lane is opened on, and the
/// lane-level handle types.
trait Flavor: Sized + 'static {
    /// The leaked domain.
    type Domain: 'static;
    /// The leaked address vector every endpoint binds.
    type Av: 'static;
    type Ep: EpOps;
    type Cq: CqOps;
    type Cntr: 'static;
    /// Open one lane's TX/RX CQs and counters (every counter polled,
    /// [`polled_cntr_attr`]) and an enabled endpoint bound to them and
    /// to `av`, from the negotiated record `info`.
    fn open(
        domain: &'static Self::Domain,
        av: &'static Self::Av,
        info: &Info<'_>,
    ) -> Result<Opened<Self>>;
    /// `fi_av_open` on the domain (the one AV every endpoint binds).
    fn av_open(domain: &'static Self::Domain) -> Result<Self::Av>;
    /// `fi_av_insert` of one peer name.
    fn insert(av: &Self::Av, name: &[u8]) -> Result<libfabric_rs::FiAddr>;
    /// `fi_mr_regattr` on the domain.
    fn register(domain: &'static Self::Domain, bytes: &[u8], attr: &MrAttr) -> Result<Mr<'static>>;
    /// The granted data progress model of the domain.
    fn data_progress(domain: &Self::Domain) -> Progress;
}

/// The raw stack (SINGLE, FUNNELED, SERIALIZED, and MULTIPLE on a grant
/// that is not `FI_THREAD_SAFE`): libfabric-rs's `!Send + !Sync` handles.
enum Raw {}

/// The MULTIPLE stack: a [`SafeDomain`] (constructed only on a GRANTED
/// `FI_THREAD_SAFE`) and its `Send + Sync` handles.
enum Safe {}

impl Flavor for Raw {
    type Domain = Domain<'static>;
    type Av = Av<'static>;
    type Ep = FiEp;
    type Cq = Cq<'static>;
    type Cntr = Cntr<'static>;

    fn open(
        domain: &'static Domain<'static>,
        av: &'static Av<'static>,
        info: &Info<'_>,
    ) -> Result<Opened<Self>> {
        let tx_cq = Cq::new(domain, &CqAttr::new(CqFormat::Tagged)).map_err(Error::from)?;
        let rx_cq = Cq::new(domain, &CqAttr::new(CqFormat::Tagged)).map_err(Error::from)?;
        // Polled only (FI_WAIT_NONE): a wait object here is what capped
        // contexts at 48 per PE on tcp;ofi_rxm (#176, module docs).
        let tx_cntr = domain.cntr_open(&polled_cntr_attr()).map_err(Error::from)?;
        let rx_cntr = domain.cntr_open(&polled_cntr_attr()).map_err(Error::from)?;
        // The counter bind fix (#59): `endpoint_cntr` binds the TX counter
        // with FI_SEND only, which never counts an RMA or AMO completion
        // (probe S7). WRITE|READ makes it count every write, read and AMO
        // this endpoint initiates (atomics count as writes, fetching ones
        // as reads); SEND is kept for completeness (the backend sends
        // nothing). The RX counter keeps FI_RECV: it is the default
        // endpoint's progress-handle counter (rxm's counter read
        // progresses every endpoint bound to it, whatever the bind flags;
        // probed Q3b), and a context's own, never read.
        let ep = domain
            .endpoint_cntr_with(
                info,
                av,
                &tx_cq,
                &rx_cq,
                &tx_cntr,
                CntrBind::SEND | CntrBind::WRITE | CntrBind::READ,
                &rx_cntr,
                CntrBind::RECV,
            )
            .map_err(Error::from)?;
        // SAFETY: the one endpoint transmute of the raw stack. The
        // endpoint's `cq`/`cntr` lifetime parameters are `PhantomData` over
        // the borrows the constructor took of the LOCAL `tx_cq`/`rx_cq`/
        // `tx_cntr`/`rx_cntr` (the AV and domain are already `'static`,
        // leaked). All five values move into the returned `Opened`, whose
        // callers keep the drop order the struct docs state: the endpoint
        // first (`Lane::ep` is declared first), then its TX counter and
        // CQs (in the lane), then the RX counter (beside the lane, or
        // leaked for the default lane). Moving the values does not move
        // the libfabric objects the endpoint is bound to (they hold the
        // fids), so no extended borrow outlives its referent. The
        // lifetimes are what this transmute extends; threading is
        // unchanged by it (the raw stack is never entered concurrently,
        // see `FiTransport`'s `## Threading`).
        let ep: FiEp = unsafe { std::mem::transmute(ep) };
        Ok(Opened {
            ep,
            tx_cntr,
            tx_cq,
            rx_cq,
            rx_cntr,
        })
    }

    #[inline]
    fn av_open(domain: &'static Domain<'static>) -> Result<Av<'static>> {
        Av::new(domain, &AvAttr::new()).map_err(Error::from)
    }

    #[inline]
    fn insert(av: &Av<'static>, name: &[u8]) -> Result<libfabric_rs::FiAddr> {
        av.insert(name).map_err(Error::from)
    }

    fn register(
        domain: &'static Domain<'static>,
        bytes: &[u8],
        attr: &MrAttr,
    ) -> Result<Mr<'static>> {
        domain.mr_regattr(bytes, attr).map_err(Error::from)
    }

    fn data_progress(domain: &Domain<'static>) -> Progress {
        domain.data_progress()
    }
}

impl Flavor for Safe {
    type Domain = SafeDomain<'static>;
    type Av = SafeAv<'static>;
    type Ep = SafeFiEp;
    type Cq = SafeCq<'static>;
    type Cntr = SafeCntr<'static>;

    fn open(
        domain: &'static SafeDomain<'static>,
        av: &'static SafeAv<'static>,
        info: &Info<'_>,
    ) -> Result<Opened<Self>> {
        let tx_cq = domain
            .cq_open(&CqAttr::new(CqFormat::Tagged))
            .map_err(Error::from)?;
        let rx_cq = domain
            .cq_open(&CqAttr::new(CqFormat::Tagged))
            .map_err(Error::from)?;
        let tx_cntr = domain.cntr_open(&polled_cntr_attr()).map_err(Error::from)?;
        let rx_cntr = domain.cntr_open(&polled_cntr_attr()).map_err(Error::from)?;
        // The same binds as the raw stack. `SafeDomain::endpoint_cntr_with`
        // also refuses (before any libfabric call) a resource of another
        // domain and an `info` whose threading is not SAFE.
        let ep = domain
            .endpoint_cntr_with(
                info,
                av,
                &tx_cq,
                &rx_cq,
                &tx_cntr,
                CntrBind::SEND | CntrBind::WRITE | CntrBind::READ,
                &rx_cntr,
                CntrBind::RECV,
            )
            .map_err(Error::from)?;
        // SAFETY: the MULTIPLE stack's endpoint transmute, justified as the
        // raw one in `Raw::open`: `'d` is already `'static` (the leaked
        // `SafeDomain`), and `'r` is the borrow of the LOCAL CQs and
        // counters, which move into the returned `Opened` and are dropped
        // after the endpoint by every caller (the same drop order). The
        // move does not move the libfabric objects, and libfabric-rs keeps
        // each object's close gate in an `Arc` the endpoint clones, so a
        // move does not dangle the gate either (libfabric-rs `safe.rs`,
        // SAFETY point 3). Only lifetimes change: the `Send + Sync`
        // promise is libfabric-rs's, from the checked SAFE grant.
        let ep: SafeFiEp = unsafe { std::mem::transmute(ep) };
        Ok(Opened {
            ep,
            tx_cntr,
            tx_cq,
            rx_cq,
            rx_cntr,
        })
    }

    #[inline]
    fn av_open(domain: &'static SafeDomain<'static>) -> Result<SafeAv<'static>> {
        domain.av_open(&AvAttr::new()).map_err(Error::from)
    }

    #[inline]
    fn insert(av: &SafeAv<'static>, name: &[u8]) -> Result<libfabric_rs::FiAddr> {
        av.insert(name).map_err(Error::from)
    }

    fn register(
        domain: &'static SafeDomain<'static>,
        bytes: &[u8],
        attr: &MrAttr,
    ) -> Result<Mr<'static>> {
        domain.mr_regattr(bytes, attr).map_err(Error::from)
    }

    fn data_progress(domain: &SafeDomain<'static>) -> Progress {
        domain.data_progress()
    }
}

// ── The completion ledger's per-model half ────────────────────────────

/// What a lane's state model adds to its completion ledger.
///
/// [`OneThread`]: nothing ([`NoEpochs`], a ZST). One thread at a time
/// posts and drains, so "the drain count reached the posted count I read"
/// means every operation counted in it completed: exactly the drain-count
/// wait the raw stack ran before this slice, and the same code.
///
/// [`Shareable`]: an [`EpochBook`]. Several threads post and drain one
/// lane, and the provider may complete a later post first, so a count
/// alone proves nothing about the snapshot's own posts (the gap slice 21
/// left open, `crate::transport::state` module docs). Each post is
/// counted in the epoch it was posted in, its context carries that
/// epoch, and a quiet waits until every epoch up to the one it closed has
/// drained.
trait FiModel: StateModel {
    type Epochs: Epochs;
}

impl FiModel for OneThread {
    type Epochs = NoEpochs;
}

impl FiModel for Shareable {
    type Epochs = EpochBook;
}

/// The per-model completion bookkeeping (see [`FiModel`]).
trait Epochs {
    fn new() -> Self;
    /// A fresh context for an operation whose completion its poster
    /// claims from the inbox (by pointer identity), counted as posted.
    fn correlated(&self) -> *mut c_void;
    /// The context for an operation nothing claims (a posted AMO, an nbi
    /// transfer, a fence read), counted as posted.
    fn detached(&self) -> *mut c_void;
    /// The post with `ctx` was not queued: uncount it. A correlated
    /// context stays with its caller.
    ///
    /// # Safety
    ///
    /// `ctx` came from [`Self::correlated`] or [`Self::detached`] of this
    /// ledger, and the provider refused (never queued) its operation.
    unsafe fn refused(&self, ctx: *mut c_void);
    /// The drain read a completion (success or error) whose context is
    /// `ctx`: count it, and say whether it is a correlated operation
    /// (its token goes to the inbox) or a detached one (dropped).
    ///
    /// # Safety
    ///
    /// `ctx` is the `op_context` of a completion read from this lane's
    /// CQs, so it came from this ledger and is read exactly once.
    unsafe fn completed(&self, ctx: *mut c_void) -> bool;
    /// Free a correlated context after its completion was claimed.
    ///
    /// # Safety
    ///
    /// `ctx` came from [`Self::correlated`], and is released once.
    unsafe fn release(ctx: *mut c_void);
    /// The mark a completion wait waits for, taken at its start, when
    /// `posted` operations have been counted.
    fn mark(&self, posted: u64) -> u64;
    /// Whether everything counted before `mark` has completed, when the
    /// drain has seen `completed` completions.
    fn reached(&self, mark: u64, completed: u64) -> bool;
}

/// [`OneThread`]'s ledger half: the raw stack's original contexts (a
/// unique `Box<OpCtx>` per correlated operation, NULL for a detached one)
/// and the drain-count comparison. A ZST: every method is the code the
/// lane ran before this slice.
struct NoEpochs;

impl Epochs for NoEpochs {
    #[inline(always)]
    fn new() -> Self {
        NoEpochs
    }

    #[inline(always)]
    fn correlated(&self) -> *mut c_void {
        Box::into_raw(Box::new(OpCtx(0))) as *mut c_void
    }

    #[inline(always)]
    fn detached(&self) -> *mut c_void {
        std::ptr::null_mut()
    }

    #[inline(always)]
    unsafe fn refused(&self, _ctx: *mut c_void) {}

    #[inline(always)]
    unsafe fn completed(&self, ctx: *mut c_void) -> bool {
        !ctx.is_null()
    }

    #[inline(always)]
    unsafe fn release(ctx: *mut c_void) {
        // SAFETY: the caller guarantees the pointer is the
        // `Box::into_raw` result of `correlated` and not yet reclaimed;
        // the box frees exactly once here.
        drop(unsafe { Box::from_raw(ctx.cast::<OpCtx>()) });
    }

    #[inline(always)]
    fn mark(&self, posted: u64) -> u64 {
        posted
    }

    #[inline(always)]
    fn reached(&self, mark: u64, completed: u64) -> bool {
        completed >= mark
    }
}

/// A [`Shareable`] lane's operation context: the epoch it was counted in,
/// and whether a poster claims it. One heap allocation per operation (a
/// unique address, like [`OpCtx`]).
struct SharedOp {
    epoch: u64,
    detached: bool,
}

/// One epoch's counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EpochCount {
    epoch: u64,
    posted: u64,
    completed: u64,
}

/// The epochs that may still have operations in flight, oldest first. The
/// last entry is the open (current) epoch, the one new posts count in.
#[derive(Debug)]
struct EpochTable {
    open: VecDeque<EpochCount>,
}

impl EpochTable {
    fn new() -> Self {
        Self {
            open: VecDeque::from([EpochCount {
                epoch: 0,
                posted: 0,
                completed: 0,
            }]),
        }
    }

    fn current(&self) -> u64 {
        self.open
            .back()
            .expect("the open epoch is never retired")
            .epoch
    }

    /// Count one post in the open epoch; returns that epoch.
    fn post(&mut self) -> u64 {
        let open = self
            .open
            .back_mut()
            .expect("the open epoch is never retired");
        open.posted += 1;
        open.epoch
    }

    fn entry(&mut self, epoch: u64) -> &mut EpochCount {
        self.open
            .iter_mut()
            .find(|entry| entry.epoch == epoch)
            .expect("an epoch with an operation in flight is not retired")
    }

    /// Close the open epoch (a new one opens); returns the closed one.
    fn close(&mut self) -> u64 {
        let closed = self.current();
        self.open.push_back(EpochCount {
            epoch: closed + 1,
            posted: 0,
            completed: 0,
        });
        closed
    }

    /// Retire drained closed epochs from the front; true when no epoch up
    /// to `mark` is left.
    fn reached(&mut self, mark: u64) -> bool {
        while self.open.len() > 1 {
            let front = self.open[0];
            if front.posted != front.completed {
                break;
            }
            self.open.pop_front();
        }
        self.open[0].epoch > mark
    }
}

/// [`Shareable`]'s ledger half (see [`FiModel`]). The table sits behind
/// the lane's own per-context mutex ([`Book`]), taken for a few
/// instructions per post, per completion and per wait round, never across
/// a post or a wait.
struct EpochBook {
    table: <Shareable as StateModel>::Book<EpochTable>,
}

impl EpochBook {
    fn boxed(&self, detached: bool) -> *mut c_void {
        let epoch = self.table.with(EpochTable::post);
        Box::into_raw(Box::new(SharedOp { epoch, detached })) as *mut c_void
    }

    /// Read a context's epoch and kind, and free it if it is detached.
    ///
    /// # Safety
    ///
    /// `ctx` is a live `SharedOp` from [`Self::boxed`], not used again by
    /// the caller when it is detached.
    unsafe fn take(ctx: *mut c_void) -> (u64, bool) {
        // SAFETY: the caller's contract: a live `SharedOp`. A correlated
        // one stays owned by its poster, which frees it only after it
        // claimed this completion from the inbox, after this read.
        let SharedOp { epoch, detached } = *unsafe { &*ctx.cast::<SharedOp>() };
        if detached {
            // SAFETY: a detached context has no other owner; this is its
            // one completion (or refusal), so it is freed exactly once.
            drop(unsafe { Box::from_raw(ctx.cast::<SharedOp>()) });
        }
        (epoch, detached)
    }
}

impl Epochs for EpochBook {
    fn new() -> Self {
        Self {
            table: Book::new(EpochTable::new()),
        }
    }

    fn correlated(&self) -> *mut c_void {
        self.boxed(false)
    }

    fn detached(&self) -> *mut c_void {
        self.boxed(true)
    }

    unsafe fn refused(&self, ctx: *mut c_void) {
        // SAFETY: the trait contract: a live context of this ledger whose
        // operation was never queued (no completion will name it).
        let (epoch, _) = unsafe { Self::take(ctx) };
        self.table.with(|table| table.entry(epoch).posted -= 1);
    }

    unsafe fn completed(&self, ctx: *mut c_void) -> bool {
        if ctx.is_null() {
            // Nothing on a shareable lane posts a NULL context.
            return false;
        }
        // SAFETY: the trait contract: a context of this ledger, read once.
        let (epoch, detached) = unsafe { Self::take(ctx) };
        self.table.with(|table| table.entry(epoch).completed += 1);
        !detached
    }

    unsafe fn release(ctx: *mut c_void) {
        // SAFETY: the trait contract: a correlated `SharedOp` box, claimed,
        // released once.
        drop(unsafe { Box::from_raw(ctx.cast::<SharedOp>()) });
    }

    fn mark(&self, _posted: u64) -> u64 {
        self.table.with(EpochTable::close)
    }

    fn reached(&self, mark: u64, _completed: u64) -> bool {
        self.table.with(|table| table.reached(mark))
    }
}

/// The transport's shared progress state: the TX completion queue (the
/// per-op correlation drain surface) and the inbox of completed
/// contexts. Shared with the nb op handles through an `Arc` — the
/// handles keep this alive.
///
/// The bookkeeping (inbox, completion and error counts, the epoch
/// ledger) is held in the state model `M` (`crate::transport::state`).
/// Every raw-stack lane is [`OneThread`] (`RefCell` / `Cell`, no lock):
/// sound because only the application thread inside the library touches
/// it — the init thread at FUNNELED, one thread at a time (ordered by the
/// program's serialization) at SERIALIZED, the creator of a PRIVATE
/// context — and the progress thread never does. A shareable lane of the
/// MULTIPLE stack (the default context, and every context that is not
/// PRIVATE) is the [`Shareable`] model over the same code: a per-lane
/// `Mutex` inbox and epoch table, atomic counts, and `Sync` CQs.
struct FiInner<M: FiModel = OneThread, C: CqOps = Cq<'static>> {
    /// The TX CQ transmit completions arrive on (tagged-format entries;
    /// data ops carry `op_context`, the correlation key).
    tx_cq: C,
    /// The RX CQ: the OTHER half of the per-op correlation surface.
    /// libfabric reports an initiator-side `fi_read` completion as a
    /// RECEIVE event (fi_cq(3): completions with `FI_RECV` include
    /// "receive and RMA read operations"), so a read's completion can
    /// arrive on EITHER CQ depending on the provider's read protocol —
    /// probed on 1.22.0 `tcp;ofi_rxm`: same-process loopback reads
    /// completed on the TX CQ, cross-process reads on the RX CQ. The
    /// drain reads BOTH, so the wait cannot miss a completion no
    /// matter which path the provider picked.
    rx_cq: C,
    /// Completed-but-unclaimed `(op context, error)` pairs, in CQ
    /// arrival order. Entries for live ops are claimed by their
    /// handle; entries for abandoned (leaked-context) ops stay until
    /// process exit — bounded by the number of in-flight abandons.
    inbox: M::Book<Vec<(OpToken, Option<FiError>)>>,
    /// Error completions for detached (fire-and-forget) ops — `quiet`'s
    /// only error surface for those.
    unattributed_errors: M::Count,
    /// Total TX completions the drain has observed (success and error,
    /// attributed and detached alike) — the completion ledger
    /// `quiet`/`quiet_pe`/`fence` wait out against the transport's
    /// posted count. This is a DRAIN COUNT, not the TX counter: the CQ
    /// is where error completions are attributed, so waiting on it is
    /// what surfaces them. (Before #59 the TX counter was bound
    /// `FI_SEND` only and never counted an RMA or AMO completion; it is
    /// now bound `FI_SEND | FI_WRITE | FI_READ` and counts the same
    /// operations, pinned by a unit test, but nothing waits on it.)
    completed: M::Count,
    /// The model's half of the ledger ([`FiModel`]): nothing on a
    /// [`OneThread`] lane, the epoch table on a [`Shareable`] one.
    epochs: M::Epochs,
}

impl<M: FiModel, C: CqOps> FiInner<M, C> {
    /// One `FI_PROGRESS_MANUAL` progress round: drain the TX CQ into
    /// the inbox until it is empty (`-FI_EAGAIN`).
    ///
    /// This is also the progress engine for EAGAIN retry loops (the
    /// CQ read is the documented progress driver on manual-progress
    /// providers), the poll-guarantee round the nb handles run before
    /// each poll, and what `FiWorker::progress` runs. On a [`Shareable`]
    /// lane several threads may drain at once: each entry is read (and
    /// counted) by exactly one of them.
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
                        self.completed.bump();
                        // A detached op (posted AMO, nbi, fence read):
                        // its completion is progress only; do not flood
                        // the inbox.
                        // SAFETY: the entry's context came from this
                        // lane's ledger, and this is its one completion.
                        if !unsafe { self.epochs.completed(entry.op_context) } {
                            continue;
                        }
                        self.inbox
                            .with(|inbox| inbox.push((OpToken(entry.op_context), None)));
                    }
                    Ok(None) => break,
                    Err(error) if error.0 == -FI_EAVAIL => {
                        // An error completion is queued; drain it and
                        // attribute it by its own context. It is a
                        // completed op too — the quiet ledger counts it.
                        match cq.readerr() {
                            Ok(err_entry) => {
                                self.completed.bump();
                                // SAFETY: as the success arm.
                                if !unsafe { self.epochs.completed(err_entry.op_context) } {
                                    self.unattributed_errors.bump();
                                } else {
                                    self.inbox.with(|inbox| {
                                        inbox.push((
                                            OpToken(err_entry.op_context),
                                            Some(err_entry.err),
                                        ))
                                    });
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
        self.inbox.with(|inbox| {
            let index = inbox.iter().position(|(c, _)| c.0 == ctx)?;
            let (_, error) = inbox.remove(index);
            Some(error)
        })
    }

    /// True when an attributed error completion waits in the inbox.
    fn inbox_has_error(&self) -> bool {
        self.inbox
            .with(|inbox| inbox.iter().any(|(_, error)| error.is_some()))
    }

    /// Fresh progress state over a lane's two CQs.
    fn new(tx_cq: C, rx_cq: C) -> Self {
        Self {
            tx_cq,
            rx_cq,
            inbox: Book::new(Vec::new()),
            unattributed_errors: Counter::zero(),
            completed: Counter::zero(),
            epochs: Epochs::new(),
        }
    }

    /// Free a correlated context after its completion was claimed (or its
    /// post refused and its caller is done with it).
    ///
    /// # Safety
    ///
    /// As [`Epochs::release`]: `ctx` came from this lane's
    /// [`Epochs::correlated`], and is released once.
    #[inline(always)]
    unsafe fn release(ctx: *mut c_void) {
        // SAFETY: forwarded contract.
        unsafe { M::Epochs::release(ctx) }
    }
}

/// The endpoint type every raw-stack [`Lane`] posts on: all borrow
/// lifetimes extended to `'static` (see the transmute SAFETY text in
/// [`Raw::open`]).
type FiEp = Ep<'static, 'static, 'static, 'static, 'static, 'static, 'static>;

/// How a lane's waits drive `FI_PROGRESS_MANUAL` progress: one round per
/// wait iteration, at least one per blocking call (#102).
trait Rounds {
    /// One progress round for a lane whose own state is `own`.
    fn round<M: FiModel, C: CqOps>(&self, own: &FiInner<M, C>) -> Result<()>;
}

/// The default context's rounds: its own CQ drain, exactly the code the
/// no-ctx path ran before contexts existed (a ZST, so the no-ctx path
/// pays nothing for the parameter).
struct OwnRounds;

impl Rounds for OwnRounds {
    #[inline(always)]
    fn round<M: FiModel, C: CqOps>(&self, own: &FiInner<M, C>) -> Result<()> {
        own.drive_progress()
    }
}

/// A non-default context's rounds: its own CQ drain, then one drain of
/// the DEFAULT endpoint's CQs.
///
/// The default round is progress, never a wait: it moves the default
/// endpoint's completions into the default inbox and ledger (where the
/// default context's own waits claim them) and does not look at the
/// default's posted count. It is required because incoming traffic,
/// including this context's own connection requests and operations to
/// this PE, lands on this PE's DEFAULT endpoint (contexts are
/// origin-side, module docs *Communication contexts*): under
/// `FI_PROGRESS_MANUAL` a PE whose only library calls are context waits
/// would otherwise never accept a peer's context connection or apply its
/// writes, and two such PEs waiting on each other would deadlock.
///
/// `D` is the default lane's state model: [`OneThread`], the raw stack's.
/// The MULTIPLE stack's contexts use [`SafeCtxRounds`] instead.
struct CtxRounds<'t, D: FiModel = OneThread> {
    default: &'t FiInner<D>,
}

impl<D: FiModel> Rounds for CtxRounds<'_, D> {
    #[inline]
    fn round<M: FiModel, C: CqOps>(&self, own: &FiInner<M, C>) -> Result<()> {
        own.drive_progress()?;
        self.default.drive_progress()
    }
}

/// A MULTIPLE-stack context's rounds: its own CQ drain, then one read of
/// the DEFAULT endpoint's RX counter ([`SafeCntr::read`], `fi_cntr_read`).
///
/// The same rule as [`CtxRounds`] (every context wait gives the default
/// endpoint one progress pass, never a wait on its ledger), through the
/// default context's counter instead of its CQs: rxm's counter read runs
/// the progress of every endpoint bound to it (only the default one;
/// `prov/util/src/util_cntr.c:281-294`), which accepts incoming
/// connections and applies incoming operations, and it consumes no CQ
/// entry, so the default lane's completions stay where its own waits
/// claim them and no thread's context wait contends for the default
/// lane's inbox. The counter is a `Sync` [`SafeCntr`]: any number of
/// threads' context waits read it at once, with no crate lock. It is the
/// same counter the progress thread reads at MULTIPLE.
struct SafeCtxRounds<'t> {
    default: &'t SafeCntr<'static>,
}

impl Rounds for SafeCtxRounds<'_> {
    #[inline]
    fn round<M: FiModel, C: CqOps>(&self, own: &FiInner<M, C>) -> Result<()> {
        own.drive_progress()?;
        let _ = self.default.read();
        Ok(())
    }
}

/// Test-only fault-injection flag (#120): an `AtomicBool`, so a
/// [`Shareable`] lane stays `Sync` in test builds too (the const pins
/// below compile there).
#[cfg(test)]
#[derive(Debug, Default)]
struct TestFlag(std::sync::atomic::AtomicBool);

#[cfg(test)]
impl TestFlag {
    fn set(&self, value: bool) {
        self.0.store(value, std::sync::atomic::Ordering::Relaxed);
    }

    fn get(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn take(&self) -> bool {
        // A plain load and store (`amo_guard` allows no atomic RMW here);
        // only the one test thread that set it reads it.
        let value = self.get();
        self.set(false);
        value
    }
}

/// One endpoint's completion domain: the default context's (inside
/// [`FiTransport`]) or a non-default context's (inside [`FiCtx`]).
///
/// Everything quiet scopes over lives here, per endpoint: the endpoint,
/// its TX counter, its CQs and inbox ([`FiInner`]), its posted count, and
/// its read-fence tables. A quiet on one lane drains only that lane's
/// CQs against that lane's posted count and fences only that lane's
/// dirty peers, on that lane's endpoint. The domain, the memory
/// registrations and the address vector are shared and are not here.
///
/// ## State model and handle flavor
///
/// The posted count and the read-fence tables are held in `M`
/// (`crate::transport::state`), the handles in `F` ([`Flavor`]). Every
/// raw-stack lane is [`OneThread`] over [`Raw`] handles (`Cell` /
/// `RefCell`, no lock): only the one application thread inside the
/// library touches it (the init thread at FUNNELED; one thread at a time
/// at SERIALIZED; the creator thread for a single-threaded context,
/// checked by `crate::ctx`). The MULTIPLE stack's lanes are on [`Safe`]
/// handles: [`Shareable`] for the default context and every context that
/// is not PRIVATE (an atomic posted count, the epoch table, and one
/// per-lane `Mutex` around the tables, which every caller copies out of
/// and releases before it posts or waits, [`Self::read_fence`]), and
/// [`OneThread`] for a PRIVATE context, which only its creator enters.
///
/// ## Field drop order is load-bearing
///
/// `ep` is declared first, so `fi_close` runs on it before the TX
/// counter and the CQs (in `shared`) it is bound to close.
struct Lane<M: FiModel = OneThread, F: Flavor = Raw> {
    /// The active endpoint (bound to the CQs in `shared`, `tx_cntr`, an
    /// RX counter, and the shared AV).
    ep: F::Ep,
    /// The TX counter, bound `FI_SEND | FI_WRITE | FI_READ`: it counts
    /// every operation this endpoint initiates. The quiet ledger is still
    /// the CQ drain count (the CQ is where errors are attributed, see
    /// [`FiInner::completed`]); the counter is read only by unit tests
    /// that pin it to the posted count.
    #[cfg_attr(not(test), allow(dead_code))]
    tx_cntr: F::Cntr,
    /// This lane's progress state (its TX and RX CQs live here). The
    /// default lane's is shared with the nb handles and `FiWorker`;
    /// closing the last `Arc` closes both CQs, after the endpoint.
    shared: Arc<FiInner<M, F::Cq>>,
    /// The remote-completion mode negotiated at init (module docs). The
    /// same for every lane: every endpoint is opened from the one
    /// negotiated `fi_info` record.
    quiet: QuietMode,
    /// Total transmits posted on this endpoint (writes, reads, atomics —
    /// every op its CQs will report a completion for). On a
    /// [`OneThread`] lane, `quiet`/`fence` wait for the CQ drain count to
    /// cover this; on a [`Shareable`] one it bounds the nbi count only
    /// (the waits use the epoch table, [`FiModel`]).
    posted: M::Count,
    /// Read-fence mode only: this lane's [`FenceTables`]. Untouched in
    /// delivery-complete mode beyond the sizing.
    fence: M::Book<FenceTables>,
    /// Test-only fault injection (#120): when set, the next read
    /// fence's drain-count wait reports an error (after the wait itself
    /// ran), so the unit tests can drive [`Self::read_fence`]'s error
    /// path. Not compiled outside `cfg(test)`.
    #[cfg(test)]
    fail_next_fence_wait: TestFlag,
}

/// One lane's read-fence bookkeeping: one record per peer slot (the
/// index is [`FiPeerEndpoint::index`]), the per-peer `DIRTY_*` bits, and
/// the list of peers whose bits are set (so `quiet` visits only the
/// peers written on this endpoint since its last quiet, never all PEs).
#[derive(Debug, Default)]
struct FenceTables {
    peers: Vec<FencePeer>,
    dirty: Vec<u8>,
    list: Vec<u32>,
}

impl FenceTables {
    /// `peer_slots` empty slots.
    fn with_slots(peer_slots: usize) -> Self {
        Self {
            peers: vec![
                FencePeer {
                    fi_addr: libfabric_rs::FI_ADDR_UNSPEC,
                    key: 0,
                };
                peer_slots
            ],
            dirty: vec![0; peer_slots],
            list: Vec::new(),
        }
    }

    /// Set `kind` on slot `index`, listing the slot on its first mark
    /// since the last quiet.
    #[inline]
    fn mark(&mut self, index: u32, kind: u8) {
        let slot = &mut self.dirty[index as usize];
        if *slot == 0 {
            self.list.push(index);
        }
        *slot |= kind;
    }
}

// The shareable flavor of every per-lane table is `Send + Sync`, and so
// are the MULTIPLE stack's shareable lane, the stack itself, and a
// shareable context built from them (`SafeDomain` handles plus
// `Shareable` state): two threads may enter them at once. The one-thread
// lanes are not `Sync` (`tests::one_thread_lanes_are_not_sync`).
const _: () = {
    const fn shareable<T: Send + Sync>() {}
    shareable::<<Shareable as StateModel>::Count>();
    shareable::<<Shareable as StateModel>::Book<FenceTables>>();
    shareable::<<Shareable as StateModel>::Book<Vec<(OpToken, Option<FiError>)>>>();
    shareable::<<Shareable as StateModel>::Once<FiPeerEndpoint>>();
    shareable::<FiInner<Shareable, SafeCq<'static>>>();
    shareable::<Lane<Shareable, Safe>>();
    shareable::<Stack<Safe, Shareable>>();
    shareable::<CtxCore<Shareable, Safe>>();
};

/// A fully-addressed libfabric connection to one peer.
///
/// The peer record is the peer's `fi_addr_t` in this PE's (shared)
/// address vector plus the job-wide heap key (and data-segment key, when
/// the job has a data segment) and the peer's heap base — plain data, no
/// per-peer handles, no teardown. Operations go through a lane's endpoint
/// (the default context's, or a non-default context's) with `fi_addr`
/// selecting the peer.
#[derive(Debug, Clone, Copy)]
pub struct FiPeerEndpoint {
    /// The peer's address in this PE's AV (`fi_av_insert` of its
    /// `fi_getname` bytes, once, at `create_endpoint`).
    fi_addr: libfabric_rs::FiAddr,
    /// The job-wide heap memory-region key.
    key: u64,
    /// The job-wide data-segment key; `None` when the job's data segment
    /// is empty.
    data_key: Option<u64>,
    /// This peer record's slot in the read-fence tables of the lane that
    /// posts to it: the default lane's (assigned at `create_endpoint`,
    /// dense from 0), or, for a context's record, the PE number.
    index: u32,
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
/// no concurrent access exists: the init thread at FUNNELED, one thread
/// at a time at SERIALIZED (`FI_THREAD_DOMAIN`/`SAFE`), and the last
/// drop is `finalize` on the init thread.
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

/// One default context's handle stack: its lane, its leaked RX counter,
/// the leaked address vector, and the leaked domain, all of flavor `F`;
/// `M` is the default lane's state model.
///
/// ## Field drop order is load-bearing
///
/// The lane first (its endpoint closes before its TX counter and CQs, see
/// [`Lane`]; the lane's `Arc` clone of the progress state is usually the
/// last, so BOTH bound CQs close there). The RX counter, AV and domain
/// are process-lifetime references (never closed; see
/// [`FiTransport::with_config`]), so nothing the endpoint borrows closes
/// before it.
struct Stack<F: Flavor, M: FiModel> {
    /// The default context's lane: its endpoint (bound to everything
    /// below), TX counter, CQs, posted count and read-fence tables.
    lane: Lane<M, F>,
    /// The RX counter (bound `FI_RECV`), leaked for the process lifetime
    /// (see `with_config`): the `progress-thread` build's progress
    /// thread reads it (raw stack: through a `ProgressHandle`; MULTIPLE
    /// stack: as the `Sync` [`SafeCntr`] itself), and on the MULTIPLE
    /// stack every context wait reads it too ([`SafeCtxRounds`]). Only
    /// the DEFAULT endpoint is bound to it; a context's endpoint binds
    /// its own.
    #[cfg_attr(not(feature = "progress-thread"), allow(dead_code))]
    rx_cntr: &'static F::Cntr,
    /// The address vector the peers' `fi_getname` bytes are mapped in,
    /// leaked for the process lifetime like the domain. Every endpoint
    /// (the default one and each context's) is bound to it, so it must
    /// outlive all of them: fi_av(3) refuses to close an AV with an
    /// endpoint still associated (`-FI_EBUSY`), and a context can be
    /// destroyed after this transport would have dropped.
    av: &'static F::Av,
    /// The domain every handle above was created on, leaked for the
    /// process lifetime (a `&'static`, so every handle built from it is
    /// `'static` without further transmutes). The endpoint, counters and
    /// CQs of the lanes DO close at drop; the AV, domain and fabric do not
    /// — `fi_close` on them is process-exit work, mirroring the crate's
    /// leaked-snapshot teardown discipline (see `crate::init::leak_hot`:
    /// the hot snapshot keeps the transport `Arc` alive until exit anyway,
    /// so no destructor of this transport ever runs in a live job).
    domain: &'static F::Domain,
}

/// The default context's stack: chosen at init by the requested level
/// and the grant, never switched afterwards.
///
/// - [`FiStack::Raw`]: every init except a granted MULTIPLE. The raw
///   libfabric-rs handles and the [`OneThread`] lane, the code this
///   backend ran before slice 26.
/// - [`FiStack::Safe`]: `init_thread(MULTIPLE)` on a GRANTED
///   `FI_THREAD_SAFE` domain ([`SafeDomain::new`] accepted it). The
///   `SafeDomain` handles and the [`Shareable`] lane.
///
/// Every [`Transport`] method matches this once and calls the generic
/// lane code of that stack; the raw arm is the pre-slice code with no
/// lock and no atomic added (`funneled_publishes_the_raw_one_thread_stack`).
enum FiStack {
    Raw(Stack<Raw, OneThread>),
    Safe(Stack<Safe, Shareable>),
}

/// Run `$body` with `$stack` bound to the default context's stack, of
/// either flavor.
macro_rules! on_stack {
    ($transport:expr, $stack:ident => $body:expr) => {
        match &$transport.stack {
            FiStack::Raw($stack) => $body,
            FiStack::Safe($stack) => $body,
        }
    };
}

/// Run `$body` with `$core` bound to `$ctx`'s [`CtxCore`] and `$rounds` to
/// the rounds its waits run on `$transport`'s default stack: the raw
/// stack's [`CtxRounds`] (a drain of the default CQs) or the `SafeDomain`
/// stack's [`SafeCtxRounds`] (a read of the default RX counter). A context
/// is always opened on the stack it is used with (one transport per
/// init); the mismatch arm is defense in depth.
macro_rules! on_ctx {
    ($transport:expr, $ctx:expr, $core:ident, $rounds:ident => $body:expr) => {
        match (&$transport.stack, &$ctx.core) {
            (FiStack::Raw(stack), CtxKind::Raw($core)) => {
                let $rounds = stack.ctx_rounds();
                $body
            }
            (FiStack::Safe(stack), CtxKind::Single($core)) => {
                let $rounds = stack.ctx_rounds();
                $body
            }
            (FiStack::Safe(stack), CtxKind::Shared($core)) => {
                let $rounds = stack.ctx_rounds();
                $body
            }
            _ => Err(Error::Internal(
                "a libfabric context was used with a default stack it was not opened on",
            )),
        }
    };
}

/// A libfabric transport for one OpenSHMEM PE: one `fi_endpoint`
/// stack (fabric → domain → AV → TX/RX CQs → TX/RX counters → endpoint,
/// raw or `SafeDomain`, [`FiStack`]) with the symmetric-heap registration
/// and the progress state.
///
/// ## Field drop order is load-bearing
///
/// Fields drop in declaration order: the default stack first ([`Stack`]:
/// its lane's endpoint closes before its TX counter and CQs; the RX
/// counter, AV, domain and fabric are process-lifetime, never closed).
/// The endpoint `'static` transmutes ([`Raw::open`], [`Safe::open`]) are
/// justified by exactly this order: the endpoint borrows the
/// CQs/counters, which are declared (and closed) after it, and the AV, RX
/// counter and domain, which never close — nothing outlives its referent.
///
/// ## Threading
///
/// This type is `!Send + !Sync` (see the compile_fail doctests): the raw
/// libfabric-rs handles of [`FiStack::Raw`] are pinned `!Send + !Sync` by
/// the binding, because libfabric's `FI_THREAD_*` models are application
/// contracts the binding cannot vouch for, and the init-time fields below
/// are `Cell`s. This crate keeps the contract itself, and it depends on
/// the provided level:
///
/// - FUNNELED (`shmem_init`, `init_thread(SINGLE|FUNNELED)`): only the
///   init thread calls the library.
/// - SERIALIZED (`init_thread(SERIALIZED)`, or MULTIPLE without a SAFE
///   grant, on a `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` grant): another
///   thread may reach this transport through the snapshot pointer while
///   no other thread is inside the library. That is what
///   `FI_THREAD_DOMAIN` requires (fi_domain(3): the application
///   serializes access to every object of the domain), and the program's
///   serialization orders the crate's `Cell`/`RefCell` state.
/// - MULTIPLE (`init_thread(MULTIPLE)` on a GRANTED `FI_THREAD_SAFE`):
///   the default stack is [`FiStack::Safe`], which is `Send + Sync`
///   (pinned at compile time above): its handles are libfabric-rs's
///   `SafeDomain` handles and its lane state is [`Shareable`]. Several
///   threads enter it at once through the snapshot pointer. The other
///   fields are written only during init, before the snapshot is
///   published, and afterwards are read only (`name`, `provider`,
///   `thread_ceiling`, `capabilities`, the `OnceLock` address table) or
///   touched only under the lifecycle mutex (`addresses`, by
///   `ctx_create`); `auto_progress`, `heap` and `packed` are init-only.
///
/// The `!Send` pin holds at every level: nothing moves this value, and the
/// last drop is `finalize` on the init thread.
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
    /// The default context's handle stack (lane, RX counter, AV,
    /// domain). First, so `fi_close` runs on the default endpoint before
    /// any bound resource closes.
    stack: FiStack,
    /// The negotiated `fi_info` record the default endpoint was opened
    /// from. Every context endpoint is opened from the same record, so it
    /// gets the same provider, caps, granted `tx_op_flags` (the
    /// `FI_DELIVERY_COMPLETE` default) and message order.
    info: FabricInfo,
    // ── plain state ──
    /// The endpoint's raw provider address (`fi_getname` bytes),
    /// captured at construction (stable for the endpoint's lifetime on
    /// the tcp-family providers, per libfabric-rs's own docs).
    name: Vec<u8>,
    /// The provider that answered the negotiation (`fi_info` prov_name),
    /// for diagnostics.
    provider: String,
    /// The highest level this stack supports: MULTIPLE for
    /// [`FiStack::Safe`], else [`thread_ceiling`] of `level_grant`.
    /// Written at init and read only by
    /// [`Transport::provided_thread_level`] and by `ctx_create`. The
    /// no-ctx put/get path does not load it.
    thread_ceiling: crate::thread::ThreadLevel,
    /// The threading value that ceiling was computed from: the real
    /// domain grant, or the `#[cfg(test)]` fake. Tests assert it. The
    /// debug line prints the same local. Not a second lock.
    #[cfg_attr(not(test), allow(dead_code))]
    level_grant: Threading,
    /// The `OPENSHMEM_RS_FI_PROGRESS=auto` state: requested and granted
    /// (`Pending`), proven by the self-test at heap registration
    /// (`Verified`), or not requested. Written during init only.
    auto_progress: Cell<AutoProgress>,
    /// Every peer blob's `fi_getname` bytes and the `fi_addr_t` the one
    /// `fi_av_insert` at `create_endpoint` returned for them. Written at
    /// init only (the bootstrap's `create_endpoint` calls), on the init
    /// thread; read once more by the first `ctx_create`, which freezes it
    /// into [`Self::ctx_addresses`] under the lifecycle mutex. No context
    /// path borrows this `RefCell`.
    addresses: RefCell<Vec<(Vec<u8>, libfabric_rs::FiAddr)>>,
    /// The frozen copy of [`Self::addresses`] every context resolves a
    /// peer's address in on first touch (module docs, *Communication
    /// contexts*), instead of inserting it again. An immutable
    /// `Arc<[..]>` behind a `OnceLock`, so two contexts' first touches on
    /// two threads (MULTIPLE) read it without sharing a `RefCell` borrow
    /// flag.
    ctx_addresses: std::sync::OnceLock<AddressTable>,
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
    /// Teardown ledger for the nb requests this transport posts; see
    /// [`OutstandingRequests`] and [`crate::init::finalize`].
    outstanding: Arc<OutstandingRequests>,
    capabilities: TransportCapabilities,
}

/// The `OPENSHMEM_RS_FI_PROGRESS=auto` lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AutoProgress {
    /// `manual`: nothing to verify.
    NotRequested,
    /// `auto` requested and `FI_PROGRESS_AUTO` granted; the self-test runs
    /// at heap registration.
    Pending,
    /// The self-test proved the provider progresses without calls.
    Verified,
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
// is unconditional, like the UCX backend). Uses happen on the init thread
// at FUNNELED, at SERIALIZED on one thread at a time through the
// snapshot pointer, and at MULTIPLE concurrently on the `Send + Sync`
// MULTIPLE stack only (see the `## Threading` section above); none moves
// the value. An `unsafe impl` would let safe code move or share the raw
// `!Send + !Sync` libfabric-rs handles with no threading contract in
// force — the exact hole this crate pins shut on `UcxTransport`,
// re-opened for no bound that exists.

// Sealing: the libfabric arm of the compile-time transport option.
// Closing the impl set keeps the trait's surface an internal contract
// (see the `transport` module docs).
impl crate::transport::private::Sealed for FiTransport {}

/// The default lane's progress state, of either stack: what
/// [`FiWorker`] and the nb op handles hold.
#[derive(Clone)]
enum DefaultInner {
    Raw(Arc<FiInner<OneThread, Cq<'static>>>),
    Safe(Arc<FiInner<Shareable, SafeCq<'static>>>),
}

impl DefaultInner {
    #[inline]
    fn drive_progress(&self) -> Result<()> {
        match self {
            DefaultInner::Raw(inner) => inner.drive_progress(),
            DefaultInner::Safe(inner) => inner.drive_progress(),
        }
    }

    #[inline]
    fn claim(&self, ctx: *mut c_void) -> Option<Option<FiError>> {
        match self {
            DefaultInner::Raw(inner) => inner.claim(ctx),
            DefaultInner::Safe(inner) => inner.claim(ctx),
        }
    }

    /// Free a claimed correlated context of this lane.
    ///
    /// # Safety
    ///
    /// As [`FiInner::release`].
    #[inline]
    unsafe fn release(&self, ctx: *mut c_void) {
        match self {
            // SAFETY: forwarded contract.
            DefaultInner::Raw(_) => unsafe { FiInner::<OneThread, Cq<'static>>::release(ctx) },
            // SAFETY: forwarded contract.
            DefaultInner::Safe(_) => unsafe { FiInner::<Shareable, SafeCq<'static>>::release(ctx) },
        }
    }
}

/// The libfabric "worker": there is no worker object — this handle is
/// the transport's shared progress state, handed to `with_worker`
/// closures directly with no crate lock (the calling thread is the one
/// application thread inside the library: the init thread at FUNNELED,
/// one thread at a time at SERIALIZED; at MULTIPLE any thread, on the
/// `Sync` MULTIPLE stack).
#[derive(Clone)]
pub struct FiWorker {
    shared: DefaultInner,
}

impl WorkerProgress for FiWorker {
    /// One `FI_PROGRESS_MANUAL` drain round (the TX CQ read that drives
    /// libfabric's progress on manual-progress providers).
    fn progress(&self) {
        let _ = self.shared.drive_progress();
    }
}

/// What the `progress-thread` build's thread drives: the raw stack's
/// [`libfabric_rs::ProgressHandle`] (`Send`, built only on a GRANTED
/// `FI_THREAD_SAFE`), or the MULTIPLE stack's `Sync` default RX counter.
/// Either way one `fi_cntr_read` per burst, never a CQ read, and nothing
/// but a libfabric-rs thread-safe handle (`crate::progress`).
#[cfg(feature = "progress-thread")]
pub(crate) enum FiProgress {
    Handle(libfabric_rs::ProgressHandle<'static>),
    Safe(&'static SafeCntr<'static>),
}

#[cfg(feature = "progress-thread")]
impl FiProgress {
    /// One `fi_cntr_read` on the default endpoint's RX counter.
    pub(crate) fn progress(&self) {
        match self {
            FiProgress::Handle(handle) => {
                let _ = handle.progress();
            }
            FiProgress::Safe(cntr) => {
                let _ = cntr.progress();
            }
        }
    }
}

impl FiTransport {
    /// Bring up the endpoint stack for `config`: provider selection (the
    /// env-overridable `tcp;ofi_rxm` default, passed on the hints when
    /// `FI_PROVIDER` is unset — the variable itself is never written),
    /// the caps-hinted `fi_getinfo` (hintless `tcp;ofi_rxm` records do
    /// not advertise `FI_ATOMICS` — the hinted query does, probed on
    /// 1.22.0), then
    /// fabric → domain → AV (`FI_AV_MAP`) → TX/RX CQs → TX/RX counters
    /// → `fi_endpoint` + binds + enable (libfabric-rs's
    /// `endpoint_cntr_with` performs the mandatory bind-before-enable
    /// lifecycle). The remote-completion mode and the data-progress grant
    /// are negotiated first (module docs); an `auto` request is verified
    /// later, at [`Transport::register_heap`] (the self-test needs the
    /// heap).
    pub(crate) fn with_config(estimated_num_eps: usize, config: FiConfig) -> Result<Self> {
        // Provider selection is on the fi_getinfo hints inside
        // `negotiate` (default_provider_hint). Never setenv: FUNNELED
        // allows other threads during init, and those may call getenv.
        // An explicit FI_PROVIDER is not also hinted, so it wins.
        let Negotiated { list, quiet } = negotiate(&config)?;
        let info = list.first();
        let provider = info.provider().to_owned();
        let auto_requested = check_progress_grant(config.progress, info.data_progress(), &provider)
            .map_err(init_error)?;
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
        let real_grant = domain.threading();
        // A test fake covers a grant Beast's providers do not return
        // under these hints (DOMAIN-only, or neither DOMAIN nor SAFE). The
        // domain itself stays on the real grant: progress-thread still
        // requires that real `FI_THREAD_SAFE`.
        let level_grant = {
            #[cfg(test)]
            {
                config.fake_grant.unwrap_or(real_grant)
            }
            #[cfg(not(test))]
            {
                real_grant
            }
        };
        // The stack (slice 26): MULTIPLE wraps the domain in a
        // `SafeDomain`. libfabric-rs checks the GRANTED threading and hands
        // the domain back unchanged when it is not FI_THREAD_SAFE; that
        // refusal keeps the raw stack, the level falls to what the grant
        // supports, and init goes on. Every other level keeps the raw
        // domain: FUNNELED does not pay for MULTIPLE. A test fake that is
        // not SAFE takes the refusal branch too.
        #[cfg(test)]
        let fake_refuses = config
            .fake_grant
            .is_some_and(|grant| grant != Threading::Safe);
        #[cfg(not(test))]
        let fake_refuses = false;
        let domain = if config.requested == crate::thread::ThreadLevel::Multiple && !fake_refuses {
            SafeDomain::new(domain).map_err(libfabric_rs::NotThreadSafe::into_domain)
        } else {
            Err(domain)
        };
        // Leaking the boxed domain (raw or safe) hands out the `&'static`
        // domain every constructor below requires (the AV, both CQs, both
        // counters, the endpoint, every heap `Mr`) — all of them then
        // carry 'static NATURALLY, with no domain transmute at all. The
        // one transmute per stack is the endpoint's ([`Raw::open`],
        // [`Safe::open`]).
        let stack = match domain {
            Ok(safe) => FiStack::Safe(Stack::open(Box::leak(Box::new(safe)), &info, quiet)?),
            Err(raw) => FiStack::Raw(Stack::open(Box::leak(Box::new(raw)), &info, quiet)?),
        };
        let (name, data_progress, stack_name) = match &stack {
            FiStack::Raw(raw) => (raw.lane.ep.getname(), Raw::data_progress(raw.domain), "raw"),
            FiStack::Safe(safe) => (
                safe.lane.ep.getname(),
                Safe::data_progress(safe.domain),
                "SafeDomain",
            ),
        };
        let name = name.map_err(Error::from)?;
        if name.is_empty() {
            return Err(Error::Internal("fi_getname returned an empty address"));
        }
        let _ = estimated_num_eps; // the AV sizes itself under FI_AV_MAP
        crate::env::debug(format_args!(
            "init: libfabric provider {provider}, quiet = {quiet}, data progress {:?} \
             ({ENV_FI_PROGRESS}={}), threading {real_grant:?}, TX counter binds SEND|WRITE|READ",
            data_progress,
            match config.progress {
                DataProgress::Manual => "manual",
                DataProgress::Auto => "auto",
            },
        ));
        // The ceiling: MULTIPLE only on the SafeDomain stack; the raw
        // stack's is the grant's ([`thread_ceiling`], at most SERIALIZED).
        let thread_ceiling = match &stack {
            FiStack::Safe(_) => crate::thread::ThreadLevel::Multiple,
            FiStack::Raw(_) => thread_ceiling(level_grant),
        };
        crate::env::debug(format_args!(
            "init: libfabric thread request {}, grant {level_grant:?} (domain {real_grant:?}), \
             {stack_name} stack, ceiling {}, provided {}",
            config.requested.as_str(),
            thread_ceiling.as_str(),
            config.requested.granted(thread_ceiling).as_str(),
        ));
        Ok(Self {
            stack,
            info: list,
            name,
            provider,
            thread_ceiling,
            level_grant,
            auto_progress: Cell::new(if auto_requested {
                AutoProgress::Pending
            } else {
                AutoProgress::NotRequested
            }),
            addresses: RefCell::new(Vec::new()),
            ctx_addresses: std::sync::OnceLock::new(),
            heap: RefCell::new(None),
            packed: std::cell::OnceCell::new(),
            outstanding: Arc::new(OutstandingRequests::default()),
            capabilities: TransportCapabilities {
                rma: true,
                loopback: true,
            },
        })
    }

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

    /// The default lane's progress state, for the nb handles and
    /// [`FiWorker`].
    #[inline]
    fn default_inner(&self) -> DefaultInner {
        match &self.stack {
            FiStack::Raw(raw) => DefaultInner::Raw(Arc::clone(&raw.lane.shared)),
            FiStack::Safe(safe) => DefaultInner::Safe(Arc::clone(&safe.lane.shared)),
        }
    }

    /// True when the default stack is the MULTIPLE one ([`FiStack::Safe`]).
    #[cfg(test)]
    pub(crate) fn uses_safe_domain(&self) -> bool {
        matches!(self.stack, FiStack::Safe(_))
    }
}

impl<F: Flavor, M: FiModel> Stack<F, M> {
    /// The default context's stack on `domain`: the AV (leaked for the
    /// process lifetime: every context endpoint is bound to this same AV,
    /// module docs *Communication contexts*, and fi_av(3) refuses to close
    /// an AV that still has an endpoint associated), the default lane, and
    /// its RX counter.
    fn open(domain: &'static F::Domain, info: &Info<'_>, quiet: QuietMode) -> Result<Self> {
        let av: &'static F::Av = Box::leak(Box::new(F::av_open(domain)?));
        let Opened {
            ep,
            tx_cntr,
            tx_cq,
            rx_cq,
            rx_cntr,
        } = F::open(domain, av, info)?;
        // The RX counter is leaked for the process lifetime, like the
        // domain it lives on: it is the counter the `progress-thread`
        // build's thread reads, and `std::thread::spawn` needs that
        // handle to be `'static` (libfabric-rs's "leak" pattern). It is
        // never closed; the endpoint bound to it still closes first at
        // transport drop. `finalize` joins the progress thread after it
        // destroys the leftover context endpoints (which never bind this
        // counter) and before the default endpoint closes (crate::init,
        // committed teardown). It is polled like the others
        // (`polled_cntr_attr`, FI_WAIT_NONE).
        let rx_cntr: &'static F::Cntr = Box::leak(Box::new(rx_cntr));
        // Raw stack: the progress state is touched only by the
        // application thread inside the library (see the module docs):
        // the `Arc` exists for co-ownership with the nb op handles (which
        // are `!Send`), never for concurrent sharing — the same
        // `arc_with_non_send_sync` justification `crate::init` carries.
        // MULTIPLE stack: `Send + Sync`, shared by every thread.
        #[allow(clippy::arc_with_non_send_sync)]
        let shared = Arc::new(FiInner::new(tx_cq, rx_cq));
        Ok(Self {
            lane: Lane::new(ep, tx_cntr, shared, quiet, 0),
            rx_cntr,
            av,
            domain,
        })
    }

    /// A context's lane in the state model `L`: its own endpoint, TX/RX
    /// CQs and counters on this stack's domain, bound to this stack's
    /// AV, with `peer_slots` read-fence slots. Returns the lane and the
    /// endpoint's RX counter, which must drop AFTER the lane (the
    /// endpoint is bound to it): [`CtxCore`] declares them in that order,
    /// and a `(lane, counter)` tuple drops `.0` first.
    fn open_lane<L: FiModel>(
        &self,
        info: &FabricInfo,
        peer_slots: usize,
    ) -> Result<(Lane<L, F>, F::Cntr)> {
        let info = info.first();
        if self.lane.quiet == QuietMode::DeliveryComplete
            && !info.tx_op_flags().contains(OpFlags::DELIVERY_COMPLETE)
        {
            return Err(Error::Internal(
                "the negotiated fi_info record lost its FI_DELIVERY_COMPLETE tx default",
            ));
        }
        // The same binds as the default endpoint, except that the RX
        // counter is the context's own: the progress thread's counter
        // stays bound to the default endpoint only, so its `fi_cntr_read`
        // never walks a context endpoint (libfabric-rs `gate.rs`; the
        // provider's domain-wide tcp engine is ordered by its own lock
        // there).
        let Opened {
            ep,
            tx_cntr,
            tx_cq,
            rx_cq,
            rx_cntr,
        } = F::open(self.domain, self.av, &info)?;
        // One field type for both lanes: a context's progress state has
        // no nb handle to share it with, so this `Arc` has one owner.
        #[allow(clippy::arc_with_non_send_sync)]
        let shared = Arc::new(FiInner::<L, F::Cq>::new(tx_cq, rx_cq));
        Ok((
            Lane::new(ep, tx_cntr, shared, self.lane.quiet, peer_slots),
            rx_cntr,
        ))
    }

    /// The `OPENSHMEM_RS_FI_PROGRESS=auto` self-test (module docs,
    /// *Progress*): one loopback write (delivery-complete when granted) of
    /// a known pattern into the first word of this PE's own heap
    /// (`heap_base`, zeroed and not yet published), then plain volatile
    /// loads of that word for at most [`AUTO_SELF_TEST_BUDGET`] with NO
    /// libfabric call. Then the write is waited out (with progress) and
    /// the word zeroed again. `Ok` = the provider applied the write on its
    /// own, in the returned time; `Err` = it did not (plain `tcp` grants
    /// AUTO and would fail here), a loud init error.
    fn verify_auto_progress(
        &self,
        name: &[u8],
        heap_base: *mut u8,
        provider: &str,
    ) -> Result<Duration> {
        let self_addr = F::insert(self.av, name)?;
        let pattern = Box::new(AUTO_SELF_TEST_PATTERN);
        let word = heap_base.cast::<u64>();
        let lane = &self.lane;
        let ctx = lane.shared.epochs.correlated();
        // SAFETY: `pattern` is a live boxed u64 that the provider reads
        // until the completion below is claimed; the target is the first 8
        // bytes of this PE's own registered heap (offset 0, job-wide key);
        // only this thread posts (init).
        unsafe {
            let bytes = std::slice::from_raw_parts((&raw const *pattern).cast::<u8>(), 8);
            lane.post_counted(
                &OwnRounds,
                |ctx| lane.ep.write(bytes, self_addr, 0, HEAP_MR_KEY, ctx),
                ctx,
            )?;
        }
        // The observation window: plain loads only. No libfabric call may
        // run here, or a MANUAL provider would be progressed by the test.
        // SAFETY: `word` is the aligned start of the live heap mapping.
        let landed = unsafe { self_test_window(word) };
        let outcome = lane.wait_ctx(&OwnRounds, ctx);
        // SAFETY: the ctx from `correlated` above, claimed (or failed) once.
        unsafe { FiInner::<M, F::Cq>::release(ctx) };
        outcome?;
        drop(pattern);
        // SAFETY: as the read above; the write is complete, so the word is
        // restored to the zero the heap is published with.
        unsafe { std::ptr::write_volatile(word, 0) };
        auto_self_test_verdict(landed, provider).map_err(init_error)
    }
}

/// `fi_av_insert` of a peer's name into `stack`'s AV.
fn insert_peer<F: Flavor, M: FiModel>(
    stack: &Stack<F, M>,
    name: &[u8],
) -> Result<libfabric_rs::FiAddr> {
    F::insert(stack.av, name)
}

/// `fi_mr_regattr` of `bytes` on `stack`'s domain.
fn register_on<F: Flavor, M: FiModel>(
    stack: &Stack<F, M>,
    bytes: &[u8],
    attr: &MrAttr,
) -> Result<Mr<'static>> {
    F::register(stack.domain, bytes, attr)
}

impl Stack<Raw, OneThread> {
    /// The rounds a raw-stack context's waits run: its own CQs, then one
    /// round on this (default) lane's ([`CtxRounds`]).
    #[inline]
    fn ctx_rounds(&self) -> CtxRounds<'_> {
        CtxRounds {
            default: &self.lane.shared,
        }
    }
}

impl Stack<Safe, Shareable> {
    /// The rounds a MULTIPLE-stack context's waits run: its own CQs, then
    /// one read of the default RX counter ([`SafeCtxRounds`]).
    #[inline]
    fn ctx_rounds(&self) -> SafeCtxRounds<'_> {
        SafeCtxRounds {
            default: self.rx_cntr,
        }
    }
}

impl<M: FiModel, F: Flavor> Lane<M, F> {
    /// A lane over a freshly enabled endpoint, with `peer_slots` empty
    /// read-fence slots (the default lane grows its tables at
    /// `create_endpoint`; a context's has one slot per PE).
    fn new(
        ep: F::Ep,
        tx_cntr: F::Cntr,
        shared: Arc<FiInner<M, F::Cq>>,
        quiet: QuietMode,
        peer_slots: usize,
    ) -> Self {
        Self {
            ep,
            tx_cntr,
            shared,
            quiet,
            posted: Counter::zero(),
            fence: Book::new(FenceTables::with_slots(peer_slots)),
            #[cfg(test)]
            fail_next_fence_wait: TestFlag::default(),
        }
    }

    /// Post one operation, retrying on `-FI_EAGAIN` (the transient
    /// first-op-to-a-new-peer refusal while the provider's connection
    /// handshake runs): between attempts this drives one progress
    /// round, which is what advances the handshake on a
    /// `FI_PROGRESS_MANUAL` domain. Unbounded, like the crate's other
    /// drive loops — a healthy peer always completes the handshake.
    #[inline]
    fn post_retry(
        &self,
        rounds: &impl Rounds,
        mut post: impl FnMut(*mut c_void) -> std::result::Result<(), FiError>,
        ctx: *mut c_void,
    ) -> Result<()> {
        // The retry loop can wait for a peer's handshake.
        crate::transport::state::assert_no_book_held("libfabric post_retry");
        loop {
            match post(ctx) {
                Ok(()) => return Ok(()),
                Err(error) if error.0 == -FI_EAGAIN => {
                    rounds.round(&self.shared)?;
                    std::thread::yield_now();
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    /// Post one op (EAGAIN-retried) and count it: the posted count
    /// grows ONLY for ops the provider actually queued, so the drain
    /// wait can never be asked to cover a refused post (that wait
    /// would hang forever). A refused post is uncounted in the model's
    /// ledger too ([`Epochs::refused`]: nothing on a [`OneThread`] lane,
    /// its epoch's posted count on a [`Shareable`] one).
    #[inline]
    fn post_counted(
        &self,
        rounds: &impl Rounds,
        post: impl FnMut(*mut c_void) -> std::result::Result<(), FiError>,
        ctx: *mut c_void,
    ) -> Result<()> {
        if let Err(error) = self.post_retry(rounds, post, ctx) {
            // SAFETY: `ctx` came from this lane's ledger (every caller
            // takes it from `self.shared.epochs`), and every error out of
            // `post_retry` means the provider did not queue the operation.
            unsafe { self.shared.epochs.refused(ctx) };
            return Err(error);
        }
        self.posted.bump();
        Ok(())
    }

    /// Wait for the op behind `ctx` to complete, claiming its inbox
    /// entry. Returns the claimed error, if the op completed in error.
    #[inline]
    fn wait_ctx(&self, rounds: &impl Rounds, ctx: *mut c_void) -> Result<()> {
        crate::transport::state::assert_no_book_held("libfabric wait_ctx");
        loop {
            rounds.round(&self.shared)?;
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
    /// wait. (The TX counter is deliberately NOT the mechanism: see
    /// [`FiInner::completed`].) This is remote completion only under
    /// `FI_DELIVERY_COMPLETE`; [`Self::complete_remote`] adds the read
    /// fence otherwise. Only THIS lane's posted count and CQs are
    /// waited on: a context's `rounds` also progress the default lane,
    /// but never wait for its ledger.
    ///
    /// On a [`Shareable`] lane the count argument does not hold (another
    /// thread may post during the wait, and the provider may complete a
    /// later post first), so the wait closes the lane's open epoch and
    /// waits until every epoch up to it has drained ([`EpochBook`]): the
    /// operations counted before this call all completed, whatever later
    /// posts do, and a thread that keeps posting on the same lane cannot
    /// hold the wait up (its new posts count in a newer epoch). On a
    /// [`OneThread`] lane the mark is the posted count and the check is
    /// the drain-count comparison, the code this wait always ran.
    fn wait_posted(&self, rounds: &impl Rounds) -> Result<()> {
        crate::transport::state::assert_no_book_held("libfabric wait_posted");
        let target = self.shared.epochs.mark(self.posted.get());
        let error_baseline = self.shared.unattributed_errors.get();
        loop {
            rounds.round(&self.shared)?;
            let covered = self.shared.completed.get();
            if self.shared.epochs.reached(target, covered) {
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
                if self.shared.inbox_has_error() {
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
    fn drain_nbi_at_bound(&self, rounds: &impl Rounds) -> Result<()> {
        if self.outstanding() >= crate::transport::NBI_OUTSTANDING_BOUND as u64 {
            self.wait_posted(rounds)?;
        }
        Ok(())
    }

    /// Transmits posted on this lane and not yet drained from its CQs:
    /// what the nbi bound counts (the libfabric counterpart of UCX's
    /// released-request count), per lane.
    #[inline]
    fn outstanding(&self) -> u64 {
        self.posted
            .get()
            .saturating_sub(self.shared.completed.get())
    }

    /// Remember that `peer` needs a read fence of `kind` at the next
    /// quiet. A single predictable branch under delivery complete (the
    /// mode `tcp;ofi_rxm` negotiates); under the read fence, a bit test
    /// and, on the first mark since the last quiet, one push, inside one
    /// short table borrow (no lock and no atomic on a [`OneThread`]
    /// lane; the lane's mutex on a [`Shareable`] one, never held across
    /// the post that follows).
    #[inline]
    fn mark_dirty(&self, peer: &FiPeerEndpoint, kind: u8) {
        if self.quiet == QuietMode::ReadFence {
            self.fence.with(|tables| tables.mark(peer.index, kind));
        }
    }

    /// Remote completion of everything posted on this lane so far
    /// (`quiet`, `fence`, `ctx_quiet`, `ctx_fence`, the finalize drain):
    /// the drain-count wait, then, in read-fence mode,
    /// [`Self::read_fence`].
    fn complete_remote(&self, rounds: &impl Rounds) -> Result<()> {
        self.wait_posted(rounds)?;
        if self.quiet == QuietMode::ReadFence {
            self.read_fence(rounds)?;
        }
        Ok(())
    }

    /// The read fence (module docs, *Remote completion*): for every peer
    /// marked on this lane since its last quiet, one 8-byte `fi_read` of
    /// heap offset 0 (after puts; `FI_ORDER_RMA_RAW` orders it after
    /// them) and/or one 8-byte `FI_ATOMIC_READ` fetch (after non-fetching
    /// AMOs; `FI_ORDER_ATOMIC_RAW`), all pipelined on THIS lane's
    /// endpoint, then the drain-count wait for them. The ordering bits
    /// order operations of one endpoint to one target, so the fence read
    /// must go out on the endpoint the writes went out on: a context
    /// fences its own dirty peers on its own endpoint. The values read
    /// are discarded. On any failure — a post refused partway through,
    /// or the wait reporting an error — every `(peer, kind)` taken from
    /// the dirty set is marked again, so a retried quiet fences them all
    /// (re-fencing a peer whose read did complete costs only an extra
    /// round trip; a peer left unmarked would let the retry return `Ok`
    /// with nothing fenced, #120).
    ///
    /// The tables are copied out (and the dirty marks taken) in ONE short
    /// borrow, which ends before the first post: no table lock is held
    /// across a post, a retry, or the wait (the `Shareable` item-3
    /// split; test builds check it in every wait loop).
    fn read_fence(&self, rounds: &impl Rounds) -> Result<()> {
        let (list, kinds, peers) = self.fence.with(|tables| {
            let list = std::mem::take(&mut tables.list);
            let kinds: Vec<u8> = list
                .iter()
                .map(|&index| std::mem::take(&mut tables.dirty[index as usize]))
                .collect();
            let peers: Vec<FencePeer> = list
                .iter()
                .map(|&index| tables.peers[index as usize])
                .collect();
            (list, kinds, peers)
        });
        if list.is_empty() {
            return Ok(());
        }
        // Two 8-byte sinks per peer (RMA read, atomic read). The provider
        // writes them until the wait below covers the reads; if that wait
        // does not succeed they are leaked, never freed under the provider.
        let mut sinks = vec![0_u64; 2 * list.len()];
        let sink_base = sinks.as_mut_ptr();
        let operand = [0_u64];
        let mut outcome = Ok(());
        for (n, (&peer, &kind)) in peers.iter().zip(&kinds).enumerate() {
            let post = || -> Result<()> {
                if kind & DIRTY_RMA != 0 {
                    // SAFETY: sink 2n lies inside `sinks` (2 per peer),
                    // which outlives the reads (freed only after a
                    // successful wait, else leaked).
                    let sink = unsafe {
                        std::slice::from_raw_parts_mut(sink_base.add(2 * n).cast::<u8>(), 8)
                    };
                    // SAFETY: the one application thread inside the
                    // library posts (no concurrent endpoint use at
                    // FUNNELED or SERIALIZED); `sink` as above;
                    // heap offset 0 (8 bytes) lies inside the peer's
                    // registered heap (at least one allocation unit) under
                    // the job-wide key.
                    unsafe {
                        self.post_counted(
                            rounds,
                            |ctx| self.ep.read(&mut *sink, peer.fi_addr, 0, peer.key, ctx),
                            self.shared.epochs.detached(),
                        )?;
                    }
                }
                if kind & DIRTY_AMO != 0 {
                    // SAFETY: sink 2n+1, as above.
                    let sink =
                        unsafe { std::slice::from_raw_parts_mut(sink_base.add(2 * n + 1), 1) };
                    self.post_counted(
                        rounds,
                        // SAFETY: as the RMA arm; `operand` (ignored by
                        // FI_ATOMIC_READ) outlives the wait; a u64
                        // FI_ATOMIC_READ fetch is in the provider's probed
                        // validity matrix (the same one the fetch-AMO
                        // family relies on).
                        |ctx| unsafe {
                            self.ep.fetch_atomic::<u64>(
                                &operand,
                                &mut *sink,
                                FetchAtomicOp::Read,
                                peer.fi_addr,
                                0,
                                peer.key,
                                ctx,
                            )
                        },
                        self.shared.epochs.detached(),
                    )?;
                }
                Ok(())
            };
            if let Err(error) = post() {
                outcome = Err(error);
                break;
            }
        }
        if outcome.is_ok() {
            outcome = self.wait_posted(rounds);
            #[cfg(test)]
            if outcome.is_ok() && self.fail_next_fence_wait.take() {
                outcome = Err(Error::Internal("injected read-fence wait failure (test)"));
            }
        }
        if outcome.is_err() {
            // Put back everything taken above (the slots were zeroed,
            // so each index is pushed onto the list once), in one short
            // borrow after the wait.
            self.fence.with(|tables| {
                for (&index, &kind) in list.iter().zip(&kinds) {
                    tables.mark(index, kind);
                }
            });
            std::mem::forget(sinks);
        }
        outcome
    }

    /// This lane's dirty-peer list (unit tests).
    #[cfg(test)]
    fn dirty_list(&self) -> Vec<u32> {
        self.fence.with(|tables| tables.list.clone())
    }

    /// Slot `index`'s `DIRTY_*` bits (unit tests).
    #[cfg(test)]
    fn dirty_bits(&self, index: usize) -> u8 {
        self.fence.with(|tables| tables.dirty[index])
    }
}

impl FiTransport {
    /// The `OPENSHMEM_RS_FI_PROGRESS=auto` self-test on the default stack
    /// ([`Stack::verify_auto_progress`]).
    pub(crate) fn verify_auto_progress(&self, heap_base: *mut u8) -> Result<Duration> {
        on_stack!(self, stack => stack.verify_auto_progress(&self.name, heap_base, &self.provider))
    }

    /// True once `OPENSHMEM_RS_FI_PROGRESS=auto` was granted AND the
    /// self-test proved it (the `progress-thread` build then does not
    /// start its thread).
    #[cfg(any(test, feature = "progress-thread"))]
    pub(crate) fn auto_progress_verified(&self) -> bool {
        self.auto_progress.get() == AutoProgress::Verified
    }

    /// The remote-completion mode init negotiated.
    #[cfg(test)]
    pub(crate) fn quiet_mode(&self) -> QuietMode {
        on_stack!(self, stack => stack.lane.quiet)
    }

    /// The provider that answered the negotiation.
    #[cfg(test)]
    pub(crate) fn provider(&self) -> &str {
        &self.provider
    }

    /// The raw stack's progress handle: libfabric-rs's
    /// [`libfabric_rs::ProgressHandle`] over the leaked RX counter, so it
    /// is `'static` and can move into `std::thread::spawn`. `None` unless
    /// the domain's GRANTED threading is `FI_THREAD_SAFE`, and `None` on
    /// the MULTIPLE stack (whose RX counter is itself `Sync`, see
    /// [`Self::progress_source`]). Lifetime: the counter and its domain
    /// are leaked for the process lifetime (never closed), so the handle
    /// cannot dangle; `finalize` joins the thread before it closes the
    /// default endpoint and releases the domain's resources (leftover
    /// context endpoints, which this counter is not bound to, close
    /// before the join).
    #[cfg(feature = "progress-thread")]
    pub(crate) fn progress_handle(&self) -> Option<libfabric_rs::ProgressHandle<'static>> {
        match &self.stack {
            FiStack::Raw(raw) => raw.domain.progress_handle(raw.rx_cntr),
            FiStack::Safe(_) => None,
        }
    }

    /// What `init` hands the progress thread (the precedence rule in the
    /// module docs, *Progress*): `Ok(None)` when `OPENSHMEM_RS_FI_PROGRESS
    /// =auto` was granted AND verified (the provider already progresses
    /// without calls, so the thread is not started), `Ok(Some(source))`
    /// otherwise — the raw stack's [`libfabric_rs::ProgressHandle`], or on
    /// the MULTIPLE stack its `Sync` default RX counter (the same
    /// `fi_cntr_read`, on a handle the binding already made thread-safe)
    /// — and an init error when the raw domain's granted threading is not
    /// `FI_THREAD_SAFE` (no handle can exist, and a feature build that
    /// asked for the thread must not run without one).
    #[cfg(feature = "progress-thread")]
    pub(crate) fn progress_source(&self) -> Result<Option<FiProgress>> {
        if self.auto_progress_verified() {
            return Ok(None);
        }
        match &self.stack {
            FiStack::Safe(safe) => Ok(Some(FiProgress::Safe(safe.rx_cntr))),
            FiStack::Raw(raw) => match self.progress_handle() {
                Some(handle) => Ok(Some(FiProgress::Handle(handle))),
                None => Err(init_error(format!(
                    "progress-thread: libfabric provider {} granted threading {:?}, not \
                     FI_THREAD_SAFE, so no progress handle can drive a background thread; \
                     set OPENSHMEM_RS_PROGRESS_THREAD=0 or choose a provider that grants \
                     FI_THREAD_SAFE",
                    self.provider,
                    raw.domain.threading()
                ))),
            },
        }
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

// The data operations, on one lane. The default context's trait methods
// call them with `OwnRounds` (the no-ctx path's code, monomorphized with a
// ZST), a context's with `CtxRounds`.
impl<M: FiModel, F: Flavor> Lane<M, F> {
    /// Blocking put: `fi_write` + per-op correlation wait. The source
    /// borrow ends when the op completes (the provider has read its
    /// last byte when the completion is claimed).
    #[inline]
    fn put_blocking(
        &self,
        rounds: &impl Rounds,
        peer: &FiPeerEndpoint,
        data: &[u8],
        target: SymAddr,
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let (key, remote) = FiTransport::remote(peer, target)?;
        let ctx = self.shared.epochs.correlated();
        // SAFETY: the one application thread inside the library runs
        // this post (no concurrent endpoint use at FUNNELED or
        // SERIALIZED); `data` is a live readable borrow
        // that stays valid and untouched until the completion below
        // is claimed (the wait consumes it). `remote`/`key` name a
        // range of a peer registration, not this process's memory:
        // `FiTransport::remote` picks the heap MR key (`HEAP_MR_KEY`,
        // whose MR covers the user capacity plus the internal block past
        // it) or the data-segment MR key (`DATA_MR_KEY`) by `target`'s
        // segment and passes the raw offset (mr_mode 0, no virtual
        // addresses). The callers bound the range: the public RMA path by
        // the user region (`rma::hot_peer_and_target`), the library's own
        // engines (barrier, collectives) by their internal block.
        unsafe {
            self.post_counted(
                rounds,
                |ctx| self.ep.write(data, peer.fi_addr, remote, key, ctx),
                ctx,
            )?
        };
        self.mark_dirty(peer, DIRTY_RMA);
        let outcome = self.wait_ctx(rounds, ctx);
        // SAFETY: `ctx` was created by `new_ctx` above and is claimed
        // (or failed) — exactly one reclaim.
        unsafe { FiInner::<M, F::Cq>::release(ctx) };
        outcome
    }

    /// Blocking get: `fi_read` + per-op correlation wait; the provider
    /// has filled `buf` when this returns. The fill is read back
    /// through a volatile copy — the provider wrote it by DMA, an
    /// FFI-clobber invisible to Rust's abstract machine (the same
    /// read-volatile discipline libfabric-rs's tests apply).
    #[inline]
    fn get_blocking(
        &self,
        rounds: &impl Rounds,
        peer: &FiPeerEndpoint,
        buf: &mut [u8],
        target: SymAddr,
    ) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let (key, remote) = FiTransport::remote(peer, target)?;
        let ctx = self.shared.epochs.correlated();
        // SAFETY: as `put_blocking`, with `buf` the live writable
        // borrow the provider fills lazily until the claimed
        // completion.
        unsafe {
            self.post_counted(
                rounds,
                |ctx| self.ep.read(buf, peer.fi_addr, remote, key, ctx),
                ctx,
            )?
        };
        let outcome = self.wait_ctx(rounds, ctx);
        // SAFETY: one reclaim, as above.
        unsafe { FiInner::<M, F::Cq>::release(ctx) };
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

    /// Handle-less put: `fi_write` straight from the caller's buffer with
    /// a NULL context — the `amo_post` discipline: the completion is
    /// counted by the CQ drain and nothing else is kept — after the bound
    /// check ([`Self::drain_nbi_at_bound`]).
    ///
    /// # Safety
    ///
    /// As [`Transport::put_nbi`], with "the next completion point" being
    /// the next quiet (or bound drain) of THIS lane.
    #[inline]
    unsafe fn put_nbi(
        &self,
        rounds: &impl Rounds,
        peer: &FiPeerEndpoint,
        source: *const u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        let (key, remote) = FiTransport::remote(peer, target)?;
        self.drain_nbi_at_bound(rounds)?;
        // SAFETY: caller contract — `source` is valid for `len` reads and
        // stays valid and unmodified until the next completion point,
        // which waits this write's CQ entry out (the provider may read the
        // buffer until then). The slice is only the post's view.
        let data = unsafe { std::slice::from_raw_parts(source, len) };
        // SAFETY: the one application thread inside the library posts
        // (no concurrent endpoint use at FUNNELED or SERIALIZED); the
        // buffer outlives the op (above); `remote`/`key` address the
        // peer's registered region, bounds-checked by the caller.
        unsafe {
            self.post_counted(
                rounds,
                |ctx| self.ep.write(data, peer.fi_addr, remote, key, ctx),
                self.shared.epochs.detached(),
            )?;
        }
        self.mark_dirty(peer, DIRTY_RMA);
        Ok(())
    }

    /// Handle-less get: `fi_read` straight into the caller's buffer with
    /// a NULL context, as [`Self::put_nbi`]. The read's completion (on
    /// either CQ, see [`FiInner::rx_cq`]) is what this lane's next
    /// `quiet` drain-count wait covers; the bytes are in `dest` after it.
    ///
    /// # Safety
    ///
    /// As [`Transport::get_nbi`], with the completion point of
    /// [`Self::put_nbi`].
    #[inline]
    unsafe fn get_nbi(
        &self,
        rounds: &impl Rounds,
        peer: &FiPeerEndpoint,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        let (key, remote) = FiTransport::remote(peer, target)?;
        self.drain_nbi_at_bound(rounds)?;
        // SAFETY: caller contract — `dest` is valid for `len` writes and
        // untouched by anything else until the next completion point.
        let buffer = unsafe { std::slice::from_raw_parts_mut(dest, len) };
        // SAFETY: as `put_nbi`, with `buffer` the region the provider
        // fills until the counted completion.
        unsafe {
            self.post_counted(
                rounds,
                |ctx| self.ep.read(&mut *buffer, peer.fi_addr, remote, key, ctx),
                self.shared.epochs.detached(),
            )
        }
    }

    /// Strict AMO: `fi_atomic` + per-op correlation wait — the
    /// operation is complete (per the provider's completion) before
    /// the call returns.
    #[inline]
    fn amo(
        &self,
        rounds: &impl Rounds,
        peer: &FiPeerEndpoint,
        op: AmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        let (key, remote) = FiTransport::remote(peer, target)?;
        let ctx = self.shared.epochs.correlated();
        let atomic_op = FiTransport::amo_op(op);
        let outcome = match width {
            AmoWidth::W32 => {
                let operands = [operand as u32];
                // SAFETY: the one application thread inside the library
                // posts (no concurrent endpoint use at FUNNELED or
                // SERIALIZED); `operands` is a live local read only by
                // the provider until the claimed completion below;
                // `remote`/`key` address the peer's registered
                // heap; the (datatype, op) pair is provider-probed
                // (asserted at construction through the caps hint —
                // a rejected pair returns an error, never UB).
                self.post_counted(
                    rounds,
                    |ctx| unsafe {
                        self.ep
                            .atomic::<u32>(&operands, atomic_op, peer.fi_addr, remote, key, ctx)
                    },
                    ctx,
                )
                .and_then(|()| self.wait_ctx(rounds, ctx))
            }
            AmoWidth::W64 => {
                let operands = [operand];
                // SAFETY: as the 32-bit arm.
                self.post_counted(
                    rounds,
                    |ctx| unsafe {
                        self.ep
                            .atomic::<u64>(&operands, atomic_op, peer.fi_addr, remote, key, ctx)
                    },
                    ctx,
                )
                .and_then(|()| self.wait_ctx(rounds, ctx))
            }
        };
        // SAFETY: one reclaim of the live ctx.
        unsafe { FiInner::<M, F::Cq>::release(ctx) };
        // A non-fetching AMO's completion is local by contract: the read
        // fence must cover it (a no-op mark under delivery complete).
        self.mark_dirty(peer, DIRTY_AMO);
        outcome
    }

    /// Post AMO with SHMEM semantics: `fi_atomic` with a NULL context
    /// (fire-and-forget — its completion is dropped by the progress
    /// drain instead of flooding the inbox; draining it still advances
    /// the CQ drain count, which is what this lane's quiet waits out). No
    /// per-operation wait runs: the operand travels by value and the
    /// deferred completion is the SHMEM "complete at quiet" contract.
    ///
    /// One progress round follows every successful post (#102): the
    /// post itself drives progress only on its `-FI_EAGAIN` retry path,
    /// so without the round a PE looping on posted AMOs would never
    /// progress the provider (the blocking ops above all go through
    /// [`Self::wait_ctx`], whose loop drains before its first claim).
    #[inline]
    fn amo_post(
        &self,
        rounds: &impl Rounds,
        peer: &FiPeerEndpoint,
        op: AmoPostOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        let (key, remote) = FiTransport::remote(peer, target)?;
        let atomic_op = FiTransport::amo_post_op(op);
        let posted = match width {
            AmoWidth::W32 => {
                let operands = [operand as u32];
                // SAFETY: as `amo`'s 32-bit arm, with the NULL context
                // (nothing to keep alive beyond the call — the
                // operand is copied by the provider at post time per
                // fi_atomic's queueing contract, and the completion
                // correlation is the counter's business).
                self.post_counted(
                    rounds,
                    |ctx| unsafe {
                        self.ep
                            .atomic::<u32>(&operands, atomic_op, peer.fi_addr, remote, key, ctx)
                    },
                    self.shared.epochs.detached(),
                )
            }
            AmoWidth::W64 => {
                let operands = [operand];
                // SAFETY: as the 32-bit arm.
                self.post_counted(
                    rounds,
                    |ctx| unsafe {
                        self.ep
                            .atomic::<u64>(&operands, atomic_op, peer.fi_addr, remote, key, ctx)
                    },
                    self.shared.epochs.detached(),
                )
            }
        };
        posted?;
        self.mark_dirty(peer, DIRTY_AMO);
        rounds.round(&self.shared)
    }

    /// Fetching AMO: `fi_fetch_atomic` + correlation wait, then the
    /// volatile read of the lazily-written result (trustworthy only
    /// after the completion is claimed — the binding's own contract).
    #[inline]
    fn amo_fetch(
        &self,
        rounds: &impl Rounds,
        peer: &FiPeerEndpoint,
        op: FetchAmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<u64> {
        let (key, remote) = FiTransport::remote(peer, target)?;
        let ctx = self.shared.epochs.correlated();
        let fetch_op = match op {
            FetchAmoOp::Add => FetchAtomicOp::Add,
            FetchAmoOp::Xor => FetchAtomicOp::Bxor,
            FetchAmoOp::Swap => FetchAtomicOp::Write,
            // libfabric 1.22.0 `fi_fetch_atomic` + FI_BAND / FI_BOR.
            // tcp;ofi_rxm (ofi util integer handlers) accepts these on
            // FI_INT32/UINT32/INT64/UINT64 (fi_fetch_atomicvalid rc 0,
            // max_count 4072 / 2036). FI_FLOAT and FI_DOUBLE are NULL
            // handler slots: both fi_atomicvalid and fi_fetch_atomicvalid
            // return -FI_EOPNOTSUPP (-95). This path only posts u32/u64,
            // which are the supported combos. rxm does not check validity
            // before sending, so an unsupported combo would be delivered
            // to a NULL target handler; we do not post one.
            FetchAmoOp::And => FetchAtomicOp::Band,
            FetchAmoOp::Or => FetchAtomicOp::Bor,
        };
        let observed = match width {
            AmoWidth::W32 => {
                let operands = [operand as u32];
                let mut results = [0_u32];
                // SAFETY: as `amo`'s 32-bit arm, plus `results` — a
                // live local the provider writes lazily, read only
                // after the completion below is claimed.
                self.post_counted(
                    rounds,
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
                .and_then(|()| self.wait_ctx(rounds, ctx))?;
                // SAFETY: the completion is claimed; the volatile read
                // observes the provider's DMA write.
                Ok(unsafe { std::ptr::read_volatile(&results[0]) } as u64)
            }
            AmoWidth::W64 => {
                let operands = [operand];
                let mut results = [0_u64];
                // SAFETY: as the 32-bit arm.
                self.post_counted(
                    rounds,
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
                .and_then(|()| self.wait_ctx(rounds, ctx))?;
                // SAFETY: as the 32-bit arm.
                Ok(unsafe { std::ptr::read_volatile(&results[0]) })
            }
        };
        // SAFETY: one reclaim of the live ctx.
        unsafe { FiInner::<M, F::Cq>::release(ctx) };
        observed
    }

    /// Compare-and-swap: `fi_compare_atomic` + correlation wait; the
    /// pre-operation value comes back with the completion (volatile
    /// read, lazily written by the provider).
    #[inline]
    fn amo_cswap(
        &self,
        rounds: &impl Rounds,
        peer: &FiPeerEndpoint,
        width: AmoWidth,
        expected: u64,
        replacement: u64,
        target: SymAddr,
    ) -> Result<u64> {
        let (key, remote) = FiTransport::remote(peer, target)?;
        let ctx = self.shared.epochs.correlated();
        let observed = match width {
            AmoWidth::W32 => {
                let values = [replacement as u32];
                let compares = [expected as u32];
                let mut results = [0_u32];
                // SAFETY: as `amo_fetch`'s 32-bit arm (live locals,
                // lazily-written results read only after the claimed
                // completion).
                self.post_counted(
                    rounds,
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
                .and_then(|()| self.wait_ctx(rounds, ctx))?;
                // SAFETY: claimed completion; volatile read.
                Ok(unsafe { std::ptr::read_volatile(&results[0]) } as u64)
            }
            AmoWidth::W64 => {
                let values = [replacement];
                let compares = [expected];
                let mut results = [0_u64];
                // SAFETY: as the 32-bit arm.
                self.post_counted(
                    rounds,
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
                .and_then(|()| self.wait_ctx(rounds, ctx))?;
                // SAFETY: as the 32-bit arm.
                Ok(unsafe { std::ptr::read_volatile(&results[0]) })
            }
        };
        // SAFETY: one reclaim of the live ctx.
        unsafe { FiInner::<M, F::Cq>::release(ctx) };
        observed
    }

    /// Post the write of an nb put handle; returns its correlated context,
    /// which the handle claims and releases.
    ///
    /// # Safety
    ///
    /// `data` stays valid and unmodified until the returned context's
    /// completion is claimed (the handle owns the buffer).
    #[inline]
    unsafe fn post_put_nb(
        &self,
        peer: &FiPeerEndpoint,
        data: &[u8],
        target: SymAddr,
    ) -> Result<*mut c_void> {
        let (key, remote) = FiTransport::remote(peer, target)?;
        let ctx = self.shared.epochs.correlated();
        // SAFETY: as `put_blocking`, with the buffer owned by the caller's
        // handle at a stable heap address for as long as the op may be in
        // flight (the caller's contract).
        let posted = unsafe {
            self.post_counted(
                &OwnRounds,
                |ctx| self.ep.write(data, peer.fi_addr, remote, key, ctx),
                ctx,
            )
        };
        if let Err(error) = posted {
            // SAFETY: the refused post's context, released once.
            unsafe { FiInner::<M, F::Cq>::release(ctx) };
            return Err(error);
        }
        self.mark_dirty(peer, DIRTY_RMA);
        Ok(ctx)
    }

    /// Post the read of an nb get handle; returns its correlated context.
    ///
    /// # Safety
    ///
    /// As [`Self::post_put_nb`], with `buffer` the region the provider
    /// fills until the completion is claimed.
    #[inline]
    unsafe fn post_get_nb(
        &self,
        peer: &FiPeerEndpoint,
        buffer: &mut [u8],
        target: SymAddr,
    ) -> Result<*mut c_void> {
        let (key, remote) = FiTransport::remote(peer, target)?;
        let ctx = self.shared.epochs.correlated();
        // SAFETY: as `get_blocking`, with the buffer owned by the caller's
        // handle (the caller's contract).
        let posted = unsafe {
            self.post_counted(
                &OwnRounds,
                |ctx| self.ep.read(&mut *buffer, peer.fi_addr, remote, key, ctx),
                ctx,
            )
        };
        if let Err(error) = posted {
            // SAFETY: the refused post's context, released once.
            unsafe { FiInner::<M, F::Cq>::release(ctx) };
            return Err(error);
        }
        Ok(ctx)
    }
}

impl Transport for FiTransport {
    type Heap = FiHeap;
    type Data = FiData;
    type Ep = FiPeerEndpoint;
    type PutOp = FiPutOp;
    type GetOp = FiGetOp;
    type Worker = FiWorker;

    /// Bring up the endpoint stack with the environment's configuration
    /// ([`FiConfig::from_env`]; see [`FiTransport::with_config`]).
    fn new(estimated_num_eps: usize) -> Result<Self> {
        Self::with_config(estimated_num_eps, FiConfig::from_env()?)
    }

    /// As [`Self::new`], with [`FiConfig::requested`] set: SERIALIZED
    /// hints `FI_THREAD_DOMAIN` and MULTIPLE hints `FI_THREAD_SAFE`
    /// ([`threading_hint`]; the `progress-thread` build's SAFE hint wins).
    /// A refused level hint is retried unhinted and does not fail init.
    fn new_with_thread_level(
        estimated_num_eps: usize,
        requested: crate::thread::ThreadLevel,
    ) -> Result<Self> {
        let mut config = FiConfig::from_env()?;
        config.requested = requested;
        Self::with_config(estimated_num_eps, config)
    }

    /// [`crate::thread::ThreadLevel::granted`] of this transport's
    /// ceiling: MULTIPLE for a MULTIPLE request on the `SafeDomain` stack
    /// (a granted `FI_THREAD_SAFE`), else [`thread_ceiling`] of the grant:
    /// SERIALIZED for a SERIALIZED or MULTIPLE request on a
    /// `FI_THREAD_DOMAIN`/`FI_THREAD_SAFE` grant, FUNNELED for one on any
    /// other grant, SINGLE/FUNNELED as requested.
    fn provided_thread_level(
        &self,
        requested: crate::thread::ThreadLevel,
    ) -> crate::thread::ThreadLevel {
        requested.granted(self.thread_ceiling)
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
        let parsed = parse_peer_record(address, heap_descriptor, heap_base, data)?;
        let fi_addr = on_stack!(self, stack => insert_peer(stack, parsed.name))?;
        if fi_addr == libfabric_rs::FI_ADDR_UNSPEC {
            return Err(Error::Internal("fi_av_insert rejected the peer address"));
        }
        // The read-fence tables (init time only; see `Lane::fence`).
        let index = on_stack!(self, stack => stack.lane.fence.with(|tables| {
            let index = u32::try_from(tables.peers.len())
                .map_err(|_| Error::Internal("too many libfabric peer endpoints"))?;
            tables.peers.push(FencePeer {
                fi_addr,
                key: parsed.key,
            });
            tables.dirty.push(0);
            Ok::<u32, Error>(index)
        }))?;
        // The one insert of this name: a context resolves it here.
        self.addresses
            .borrow_mut()
            .push((parsed.name.to_vec(), fi_addr));
        Ok(FiPeerEndpoint {
            fi_addr,
            key: parsed.key,
            data_key: parsed.data_key,
            index,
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
        let mr = on_stack!(self, stack => register_on(stack, bytes, &attr))?;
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
        let heap = FiHeap {
            mr,
            region,
            local_base: base,
            key,
        };
        if self.auto_progress.get() == AutoProgress::Pending {
            // OPENSHMEM_RS_FI_PROGRESS=auto: prove the grant before any
            // peer relies on it (module docs, *Progress*). On failure the
            // heap drops here (its MR closes, its region unmaps).
            let took = self.verify_auto_progress(base as *mut u8)?;
            self.auto_progress.set(AutoProgress::Verified);
            crate::env::debug(format_args!(
                "init: FI_PROGRESS_AUTO verified: the loopback self-test write landed in \
                 {took:?} with no libfabric call"
            ));
        }
        Ok(heap)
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
        let mr = on_stack!(self, stack => register_on(stack, bytes, &attr))?;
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
    /// thread with no crate lock (sound on the raw stack because only one
    /// application thread is inside the library at a time — the init
    /// thread at FUNNELED, one at a time at SERIALIZED on a DOMAIN/SAFE
    /// grant — and on the MULTIPLE stack because its state is `Sync`; see
    /// the module docs).
    fn with_worker<F, T>(&self, operation: F) -> T
    where
        F: FnOnce(&Self::Worker) -> T,
    {
        operation(&FiWorker {
            shared: self.default_inner(),
        })
    }

    /// Blocking put on the default lane ([`Lane::put_blocking`]).
    fn put_blocking(&self, peer: &Self::Ep, data: &[u8], target: SymAddr) -> Result<()> {
        on_stack!(self, stack => stack.lane.put_blocking(&OwnRounds, peer, data, target))
    }

    /// Blocking get on the default lane ([`Lane::get_blocking`]).
    fn get_blocking(&self, peer: &Self::Ep, buf: &mut [u8], target: SymAddr) -> Result<()> {
        on_stack!(self, stack => stack.lane.get_blocking(&OwnRounds, peer, buf, target))
    }

    /// Post an ownership-transferring non-blocking put on `peer`.
    ///
    /// The returned handle owns the source buffer until completion
    /// (claimed by pointer identity); an empty `data` is never posted
    /// and hands back an already-complete handle.
    fn put_nb(&self, peer: &Self::Ep, data: Vec<u8>, target: SymAddr) -> Result<Self::PutOp> {
        let shared = self.default_inner();
        if data.is_empty() {
            return Ok(FiPutOp {
                shared,
                ctx: std::ptr::null_mut(),
                buffer: Some(data),
                completed: true,
            });
        }
        // SAFETY: the buffer moves into the returned handle (a stable heap
        // address), which keeps it until the completion is claimed.
        let ctx = on_stack!(self, stack => unsafe { stack.lane.post_put_nb(peer, &data, target) })?;
        Ok(FiPutOp {
            shared,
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
        let shared = self.default_inner();
        if len == 0 {
            return Ok(FiGetOp {
                shared,
                ctx: std::ptr::null_mut(),
                buffer: Some(Vec::new()),
                completed: true,
            });
        }
        let mut buffer = vec![0_u8; len];
        // SAFETY: as `put_nb`: the buffer moves into the returned handle.
        let ctx =
            on_stack!(self, stack => unsafe { stack.lane.post_get_nb(peer, &mut buffer, target) })?;
        Ok(FiGetOp {
            shared,
            ctx,
            buffer: Some(buffer),
            completed: false,
        })
    }

    /// Handle-less put on the default lane ([`Lane::put_nbi`]).
    unsafe fn put_nbi(
        &self,
        peer: &Self::Ep,
        source: *const u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        // SAFETY: forwarded caller contract; the completion point is the
        // default lane's quiet, which `quiet`/`fence` run.
        on_stack!(self, stack => unsafe {
            stack.lane.put_nbi(&OwnRounds, peer, source, len, target)
        })
    }

    /// Handle-less get on the default lane ([`Lane::get_nbi`]).
    unsafe fn get_nbi(
        &self,
        peer: &Self::Ep,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        // SAFETY: as `put_nbi`.
        on_stack!(self, stack => unsafe {
            stack.lane.get_nbi(&OwnRounds, peer, dest, len, target)
        })
    }

    /// Complete every operation outstanding on the DEFAULT lane remotely
    /// ([`Lane::complete_remote`]: the drain-count wait, which is remote
    /// under `FI_DELIVERY_COMPLETE`, plus the read fence in the fallback
    /// mode). The endpoint list is unused: the drain covers the one
    /// endpoint every default-context op went out on, and the dirty list
    /// names the peers. No context's lane is touched (`rma::quiet` is
    /// the default context's quiet, §shmem_quiet).
    fn quiet(&self, _eps: &[&Self::Ep]) -> Result<()> {
        on_stack!(self, stack => stack.lane.complete_remote(&OwnRounds))
    }

    /// Complete outstanding operations for one PE. The drain count
    /// cannot be scoped per peer, so this waits a SUPERSET (all posted
    /// transmits, every dirty peer, of the default lane): stricter than
    /// the scoped contract (see the module docs).
    fn quiet_ep(&self, _peer: &Self::Ep) -> Result<()> {
        on_stack!(self, stack => stack.lane.complete_remote(&OwnRounds))
    }

    /// Order operations issued before this call before operations issued
    /// afterward, by completing them remotely ([`Lane::complete_remote`]).
    /// Under `FI_DELIVERY_COMPLETE` that is the drain-count wait (each
    /// earlier operation is delivered before this returns). Under the
    /// read fence it is the full quiet: no granted ordering bit orders an
    /// RMA write before a later AMO or the reverse, so waiting for local
    /// completion would not order them. Both are stronger than the
    /// ordering-only contract.
    fn fence(&self) -> Result<()> {
        on_stack!(self, stack => stack.lane.complete_remote(&OwnRounds))
    }

    /// Strict AMO on the default lane ([`Lane::amo`]).
    fn amo(
        &self,
        peer: &Self::Ep,
        op: AmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        on_stack!(self, stack => stack.lane.amo(&OwnRounds, peer, op, width, operand, target))
    }

    /// Posted AMO on the default lane ([`Lane::amo_post`]): complete at
    /// the default context's `quiet`.
    fn amo_post(
        &self,
        peer: &Self::Ep,
        op: AmoPostOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        on_stack!(self, stack => stack.lane.amo_post(&OwnRounds, peer, op, width, operand, target))
    }

    /// Fetching AMO on the default lane ([`Lane::amo_fetch`]).
    fn amo_fetch(
        &self,
        peer: &Self::Ep,
        op: FetchAmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<u64> {
        on_stack!(self, stack => stack.lane.amo_fetch(&OwnRounds, peer, op, width, operand, target))
    }

    /// Compare-and-swap on the default lane ([`Lane::amo_cswap`]).
    fn amo_cswap(
        &self,
        peer: &Self::Ep,
        width: AmoWidth,
        expected: u64,
        replacement: u64,
        target: SymAddr,
    ) -> Result<u64> {
        on_stack!(self, stack => stack.lane.amo_cswap(
            &OwnRounds, peer, width, expected, replacement, target
        ))
    }

    /// Pre-teardown at `finalize`: complete every operation outstanding
    /// on the default lane (the implicit quiet, [`Lane::complete_remote`],
    /// which covers every posted write/AMO, error-surfaced) and retire
    /// the peer records. Every non-default context was destroyed (and
    /// quieted) before this, by `crate::ctx::CtxRegistry::destroy_all`.
    ///
    /// libfabric has nothing to close per peer (the peer record is
    /// plain data; the default endpoint belongs to the transport, which
    /// closes at transport drop — process-exit work under the leaked
    /// snapshot, like every Drop-driven destruction in this crate).
    /// Closing the endpoint NOW, before the PMIx fence, would reset
    /// the connections under peers that are still fencing — the exact
    /// hazard the UCX close sequence's fence ordering exists to
    /// prevent — so the young path deliberately does NOT close it;
    /// that is the documented gap (no graceful per-peer disconnect
    /// exists to sequence yet).
    ///
    /// A failed completion is returned, not printed (#117), and marked
    /// to wait out the global-exit window whatever its error variant:
    /// `wait_posted` reports a peer's CQ error completion as
    /// `Error::Internal`, which is not a communication failure, but is
    /// what a peer's `shmem_global_exit` leaves behind. `finalize`
    /// reports it after the deferral.
    fn close_peers(&self, peers: Vec<Self::Ep>) -> Vec<super::TeardownFailure> {
        let failures = match on_stack!(self, stack => stack.lane.complete_remote(&OwnRounds)) {
            Ok(()) => Vec::new(),
            Err(error) => {
                let line = format!("openshmem: libfabric teardown completion failed: {error:?}\n");
                vec![super::TeardownFailure::after_exit_window(error, line)]
            }
        };
        drop(peers);
        failures
    }

    // Communication contexts (slice 17 of #126; module docs,
    // *Communication contexts*): each non-default context is its own
    // `Lane` — endpoint, TX/RX counters, CQs, posted count, read-fence
    // tables — on the shared domain, AV and memory registrations. Every
    // method below runs on that context's lane with `CtxRounds`, which
    // also progresses (never waits on) the default lane.

    type Ctx = FiCtx;

    /// A new endpoint on the shared domain, opened from the same
    /// negotiated `fi_info` record as the default one and bound to the
    /// same AV, with its own TX/RX CQs and counters. No peer is
    /// connected here: rxm connects lazily on the first operation to
    /// each peer.
    ///
    /// Recoverable failures (nothing the default context owns is
    /// touched; the partly built objects close as they drop): a
    /// libfabric error from any constructor, and a record that would not
    /// keep the init-time remote-completion mode (defense in depth: the
    /// same record cannot lose its granted `FI_DELIVERY_COMPLETE`).
    ///
    /// `threading` picks the lane (module docs, *Thread levels*). On the
    /// raw stack every context is a [`OneThread`] lane on raw handles: a
    /// `Serialized` context may be entered from several threads one at a
    /// time only when the provided level is SERIALIZED, which
    /// [`thread_ceiling`] grants only on a `FI_THREAD_DOMAIN` or
    /// `FI_THREAD_SAFE` domain; below that the program may call from the
    /// init thread only. On the `SafeDomain` stack (MULTIPLE) `crate::ctx`
    /// hands a shareable context `Multi` and a `SHMEM_CTX_SERIALIZED` one
    /// `Serialized`: both are a [`Shareable`] lane on `SafeDomain`
    /// handles, which any number of threads may enter at once (for
    /// `Serialized`, stronger than the SERIALIZED promise). A PRIVATE
    /// (`Single`) context is a [`OneThread`] lane on `SafeDomain` handles,
    /// `!Sync` as a whole, entered only by its creator (checked by
    /// `crate::ctx`). `Multi` on the raw stack is refused: `crate::ctx`
    /// only hands out `Multi` at a provided MULTIPLE, which only the
    /// `SafeDomain` stack provides.
    fn ctx_create(&self, threading: CtxThreading, peers: Arc<[PeerRecord]>) -> Result<FiCtx> {
        // The address table is complete once init returned (the bootstrap
        // made every `create_endpoint` call); this first context freezes
        // it, under the lifecycle mutex `crate::ctx::ctx_create` holds.
        let addresses = Arc::clone(
            self.ctx_addresses
                .get_or_init(|| self.addresses.borrow().clone().into()),
        );
        let core = match (&self.stack, threading) {
            (FiStack::Raw(stack), CtxThreading::Single | CtxThreading::Serialized) => {
                CtxKind::Raw(CtxCore::open(stack, &self.info, peers, addresses)?)
            }
            (FiStack::Raw(_), CtxThreading::Multi) => {
                return Err(Error::Internal(
                    "libfabric: a Multi context needs the SafeDomain stack (MULTIPLE provided)",
                ));
            }
            (FiStack::Safe(stack), CtxThreading::Single) => {
                CtxKind::Single(CtxCore::open(stack, &self.info, peers, addresses)?)
            }
            (FiStack::Safe(stack), CtxThreading::Serialized | CtxThreading::Multi) => {
                CtxKind::Shared(CtxCore::open(stack, &self.info, peers, addresses)?)
            }
        };
        Ok(FiCtx { core })
    }

    /// `ctx_quiet` on the context's lane, then the endpoint closes (and
    /// its counters and CQs after it) as the `FiCtx` drops. rxm closes
    /// the context's connections with it; each peer's default endpoint
    /// retires its side of them in its own progress. Nothing is leaked
    /// on any path, and a failed quiet is returned after the release.
    fn ctx_destroy(&self, ctx: FiCtx) -> Result<()> {
        let quieted = self.ctx_quiet(&ctx);
        drop(ctx);
        quieted
    }

    fn ctx_put_blocking(&self, ctx: &FiCtx, pe: u32, data: &[u8], target: SymAddr) -> Result<()> {
        on_ctx!(self, ctx, core, rounds => {
            let peer = core.peer(pe)?;
            core.lane.put_blocking(&rounds, &peer, data, target)
        })
    }

    fn ctx_get_blocking(
        &self,
        ctx: &FiCtx,
        pe: u32,
        buf: &mut [u8],
        target: SymAddr,
    ) -> Result<()> {
        on_ctx!(self, ctx, core, rounds => {
            let peer = core.peer(pe)?;
            core.lane.get_blocking(&rounds, &peer, buf, target)
        })
    }

    unsafe fn ctx_put_nbi(
        &self,
        ctx: &FiCtx,
        pe: u32,
        source: *const u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        on_ctx!(self, ctx, core, rounds => {
            let peer = core.peer(pe)?;
            // SAFETY: forwarded caller contract; the completion point is
            // this context's lane's quiet (`ctx_quiet` / `ctx_destroy`).
            unsafe { core.lane.put_nbi(&rounds, &peer, source, len, target) }
        })
    }

    unsafe fn ctx_get_nbi(
        &self,
        ctx: &FiCtx,
        pe: u32,
        dest: *mut u8,
        len: usize,
        target: SymAddr,
    ) -> Result<()> {
        on_ctx!(self, ctx, core, rounds => {
            let peer = core.peer(pe)?;
            // SAFETY: as `ctx_put_nbi`.
            unsafe { core.lane.get_nbi(&rounds, &peer, dest, len, target) }
        })
    }

    fn ctx_amo(
        &self,
        ctx: &FiCtx,
        pe: u32,
        op: AmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        on_ctx!(self, ctx, core, rounds => {
            let peer = core.peer(pe)?;
            core.lane.amo(&rounds, &peer, op, width, operand, target)
        })
    }

    /// The same NULL-context `fi_atomic` post as the default context's
    /// (no per-operation wait; complete at this context's quiet), with
    /// one progress round after the post (#102).
    fn ctx_amo_post(
        &self,
        ctx: &FiCtx,
        pe: u32,
        op: AmoPostOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<()> {
        on_ctx!(self, ctx, core, rounds => {
            let peer = core.peer(pe)?;
            core.lane.amo_post(&rounds, &peer, op, width, operand, target)
        })
    }

    fn ctx_amo_fetch(
        &self,
        ctx: &FiCtx,
        pe: u32,
        op: FetchAmoOp,
        width: AmoWidth,
        operand: u64,
        target: SymAddr,
    ) -> Result<u64> {
        on_ctx!(self, ctx, core, rounds => {
            let peer = core.peer(pe)?;
            core.lane.amo_fetch(&rounds, &peer, op, width, operand, target)
        })
    }

    fn ctx_amo_cswap(
        &self,
        ctx: &FiCtx,
        pe: u32,
        width: AmoWidth,
        expected: u64,
        replacement: u64,
        target: SymAddr,
    ) -> Result<u64> {
        on_ctx!(self, ctx, core, rounds => {
            let peer = core.peer(pe)?;
            core.lane
                .amo_cswap(&rounds, &peer, width, expected, replacement, target)
        })
    }

    /// §shmem_ctx_quiet: remote completion of this context's lane only
    /// ([`Lane::complete_remote`]: its CQ drain against its own posted
    /// operations, then, in read-fence mode, a fence read of each of ITS
    /// dirty peers on ITS endpoint). The default endpoint is progressed
    /// once per wait round and never waited on; no other context's lane
    /// is touched.
    fn ctx_quiet(&self, ctx: &FiCtx) -> Result<()> {
        on_ctx!(self, ctx, core, rounds => core.lane.complete_remote(&rounds))
    }

    /// §shmem_ctx_fence: as the default `fence`, on this context's lane
    /// (completion, which implies the per-PE delivery order).
    fn ctx_fence(&self, ctx: &FiCtx) -> Result<()> {
        on_ctx!(self, ctx, core, rounds => core.lane.complete_remote(&rounds))
    }
}

/// One non-default communication context's libfabric resources, of the
/// lane kind its options and the provided level select
/// ([`Transport::ctx_create`]).
///
/// ## Threading
///
/// `!Send + !Sync` as a type (the raw and one-thread variants hold
/// libfabric-rs raw handles or `Cell`/`RefCell` state). Who enters it:
///
/// - [`CtxKind::Raw`] (every context below MULTIPLE): one thread at a
///   time — the init thread at FUNNELED, one thread at a time at
///   SERIALIZED (the program's serialization orders the `Cell` state; the
///   provided level is SERIALIZED only on a `FI_THREAD_DOMAIN` or
///   `FI_THREAD_SAFE` grant, [`thread_ceiling`]), and for a
///   single-threaded context only its creator (`crate::ctx` checks the
///   thread). Its waits also drain the DEFAULT lane's CQs
///   ([`CtxRounds`]) on the same thread, which the same rule covers.
/// - [`CtxKind::Single`] (PRIVATE at MULTIPLE): [`OneThread`] state over
///   `SafeDomain` handles, so the context as a whole is `!Sync`. It is
///   entered only by its creator (`crate::ctx` checks it). Its waits read
///   the default RX counter ([`SafeCtxRounds`]), a `Sync` handle, so they
///   never touch the default lane's state while other threads use it.
/// - [`CtxKind::Shared`] (a shareable or `SHMEM_CTX_SERIALIZED` context at
///   MULTIPLE): `Send + Sync` (pinned at compile time: `SafeDomain`
///   handles and [`Shareable`] state); any number of threads enter it at
///   once.
///
/// libfabric has no thread affinity (fi_domain(3) threading models
/// constrain concurrency, not which thread), so a context left for
/// `finalize` may be destroyed on the finalize thread.
///
/// ```compile_fail
/// use openshmem::transport::libfabric::FiCtx;
/// fn assert_send<T: Send>() {}
/// assert_send::<FiCtx>();
/// ```
pub struct FiCtx {
    core: CtxKind,
}

/// The three lane kinds a context can be ([`FiCtx`]'s `## Threading`).
enum CtxKind {
    /// Raw handles, [`OneThread`] state: every context below MULTIPLE.
    Raw(CtxCore<OneThread, Raw>),
    /// `SafeDomain` handles, [`OneThread`] state: PRIVATE at MULTIPLE.
    Single(CtxCore<OneThread, Safe>),
    /// `SafeDomain` handles, [`Shareable`] state: shareable or
    /// `SHMEM_CTX_SERIALIZED` at MULTIPLE.
    Shared(CtxCore<Shareable, Safe>),
}

/// One context's lane, its own RX counter, and its per-PE addressing,
/// resolved on first touch.
///
/// ## Field drop order is load-bearing
///
/// `lane` drops first (its endpoint closes before its TX counter and
/// CQs), then `rx_cntr`, which the endpoint is also bound to. The AV and
/// domain are process-lifetime ([`Stack`]).
struct CtxCore<M: FiModel, F: Flavor> {
    lane: Lane<M, F>,
    /// The context endpoint's RX counter (bound `FI_RECV`). Never read;
    /// it exists because the endpoint constructor binds one, and it is
    /// deliberately not the default's progress counter.
    #[allow(dead_code)]
    rx_cntr: F::Cntr,
    /// Per-PE addressing, filled on the first operation to each PE
    /// (`OnceCell` on a [`OneThread`] lane, `OnceLock` on a
    /// [`Shareable`] one).
    peers: Box<[M::Once<FiPeerEndpoint>]>,
    /// Every PE's bootstrap records (shared by every context of this
    /// init), indexed by PE.
    directory: Arc<[PeerRecord]>,
    /// The transport's frozen address table ([`FiTransport`]'s
    /// `ctx_addresses`), shared by every context: first touch reads it
    /// here, not through a transport `RefCell`.
    addresses: AddressTable,
}

/// Every peer's `fi_getname` bytes and its `fi_addr_t` in the shared AV,
/// frozen after init (see [`FiTransport`]'s `ctx_addresses`).
type AddressTable = Arc<[(Vec<u8>, libfabric_rs::FiAddr)]>;

impl std::fmt::Debug for FiCtx {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, posted, connected) = match &self.core {
            CtxKind::Raw(core) => ("raw", core.lane.posted.get(), core.connected_peers()),
            CtxKind::Single(core) => (
                "safe-single",
                core.lane.posted.get(),
                core.connected_peers(),
            ),
            CtxKind::Shared(core) => (
                "safe-shared",
                core.lane.posted.get(),
                core.connected_peers(),
            ),
        };
        formatter
            .debug_struct("FiCtx")
            .field("kind", &kind)
            .field("posted", &posted)
            .field("connected", &connected)
            .finish_non_exhaustive()
    }
}

impl FiCtx {
    /// How many PEs this context has resolved so far (test-only).
    #[cfg(test)]
    pub(crate) fn connected_peers(&self) -> usize {
        match &self.core {
            CtxKind::Raw(core) => core.connected_peers(),
            CtxKind::Single(core) => core.connected_peers(),
            CtxKind::Shared(core) => core.connected_peers(),
        }
    }

    /// Which lane kind this context is: `"raw"`, `"safe-single"` or
    /// `"safe-shared"` (test-only).
    #[cfg(test)]
    pub(crate) fn kind(&self) -> &'static str {
        match &self.core {
            CtxKind::Raw(_) => "raw",
            CtxKind::Single(_) => "safe-single",
            CtxKind::Shared(_) => "safe-shared",
        }
    }
}

impl<M: FiModel, F: Flavor> CtxCore<M, F> {
    /// A fresh context on `stack`'s domain and AV (no peer touched yet).
    fn open<D: FiModel>(
        stack: &Stack<F, D>,
        info: &FabricInfo,
        directory: Arc<[PeerRecord]>,
        addresses: AddressTable,
    ) -> Result<Self> {
        let slots = directory.len();
        let (lane, rx_cntr) = stack.open_lane::<M>(info, slots)?;
        Ok(Self {
            lane,
            rx_cntr,
            peers: (0..slots).map(|_| OnceSlot::empty()).collect(),
            directory,
            addresses,
        })
    }

    /// This context's addressing for `pe`, resolved on first touch.
    ///
    /// The peer's bootstrap record is parsed and cross-checked exactly as
    /// `create_endpoint` did, and its `fi_addr_t` is the one that single
    /// `fi_av_insert` at init returned (looked up by name in the frozen
    /// address table; no second insert, no exchange). The record's slot
    /// in this context's read-fence tables is the PE number.
    fn peer(&self, pe: u32) -> Result<FiPeerEndpoint> {
        let index = pe as usize;
        let slot = self
            .peers
            .get(index)
            .ok_or(Error::Usage("PE number is not in the job"))?;
        if let Some(peer) = slot.get() {
            return Ok(*peer);
        }
        let record = self
            .directory
            .get(index)
            .ok_or(Error::Internal("context peer directory is short"))?;
        let parsed = parse_peer_record(
            &record.address,
            &record.heap_descriptor,
            record.heap_base,
            record.data_segment(),
        )?;
        let fi_addr = self
            .addresses
            .iter()
            .find(|(name, _)| name.as_slice() == parsed.name)
            .map(|&(_, fi_addr)| fi_addr)
            .ok_or(Error::Internal(
                "a context peer's address is not in the shared address vector",
            ))?;
        let peer = FiPeerEndpoint {
            fi_addr,
            key: parsed.key,
            data_key: parsed.data_key,
            index: pe,
            heap_base: record.heap_base,
        };
        self.lane.fence.with(|tables| {
            tables.peers[index] = FencePeer {
                fi_addr,
                key: parsed.key,
            };
        });
        // A [`OneThread`] context: one thread at a time enters, so the
        // slot is still empty and `set` succeeds. A [`Shareable`] one: two
        // threads' first touches may race, and the loser's `set` hands its
        // value back. Either way the value (and the fence slot written
        // above) is a pure function of the directory, so both are equal.
        let _ = slot.set(peer);
        Ok(peer)
    }

    /// How many PEs this context has resolved so far.
    fn connected_peers(&self) -> usize {
        self.peers
            .iter()
            .filter(|slot| slot.get().is_some())
            .count()
    }
}

/// A posted non-blocking put handle: the correlation context and the
/// owned source buffer.
pub struct FiPutOp {
    /// The default lane's progress state (either stack).
    shared: DefaultInner,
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
                unsafe { self.shared.release(self.ctx) };
                self.ctx = std::ptr::null_mut();
                self.buffer = None;
                Ok(true)
            }
            Some(Some(error)) => {
                self.completed = true;
                // SAFETY: as the success arm.
                unsafe { self.shared.release(self.ctx) };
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
    shared: DefaultInner,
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
                unsafe { self.shared.release(self.ctx) };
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
                unsafe { self.shared.release(self.ctx) };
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
impl FiTransport {
    /// `fi_fetch_atomicvalid` for a bitwise fetch op at one width.
    /// Integer BAND/BOR are supported on 1.22.0 `tcp;ofi_rxm`; a
    /// provider that drops the combo fails the loopback test instead
    /// of posting into a NULL target handler.
    fn fetch_bitwise_valid(
        &self,
        op: FetchAtomicOp,
        width: AmoWidth,
    ) -> std::result::Result<usize, FiError> {
        on_stack!(self, stack => match width {
            AmoWidth::W32 => stack.lane.ep.fetch_atomic_valid::<u32>(op),
            AmoWidth::W64 => stack.lane.ep.fetch_atomic_valid::<u64>(op),
        })
    }

    /// The raw default stack (unit tests that drive the FUNNELED /
    /// SERIALIZED stack's lane directly). Panics on the `SafeDomain`
    /// stack.
    fn raw(&self) -> &Stack<Raw, OneThread> {
        match &self.stack {
            FiStack::Raw(stack) => stack,
            FiStack::Safe(_) => panic!("the default stack is the SafeDomain one, not raw"),
        }
    }

    /// The `SafeDomain` default stack (unit tests). Panics on the raw
    /// stack.
    fn safe(&self) -> &Stack<Safe, Shareable> {
        match &self.stack {
            FiStack::Safe(stack) => stack,
            FiStack::Raw(_) => panic!("the default stack is the raw one, not SafeDomain"),
        }
    }
}

#[cfg(test)]
impl FiCtx {
    /// A raw-stack context's core (unit tests). Panics on any other kind.
    fn raw(&self) -> &CtxCore<OneThread, Raw> {
        match &self.core {
            CtxKind::Raw(core) => core,
            _ => panic!("not a raw-stack context"),
        }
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

        // Fetching bitwise and/or. The operand pair makes and, or, and
        // xor differ, so a Band arm wired to Bxor fails. Integer
        // BAND/BOR must be valid first: FI_FLOAT/FI_DOUBLE + FI_BAND
        // is -FI_EOPNOTSUPP on this provider and is not posted.
        for (op, width) in [
            (FetchAtomicOp::Band, AmoWidth::W32),
            (FetchAtomicOp::Bor, AmoWidth::W32),
            (FetchAtomicOp::Band, AmoWidth::W64),
            (FetchAtomicOp::Bor, AmoWidth::W64),
        ] {
            let count = lb
                .transport
                .fetch_bitwise_valid(op, width)
                .unwrap_or_else(|e| panic!("{op:?} {width:?} fetch not valid: {e}"));
            assert!(count >= 1, "{op:?} {width:?} count {count}");
        }
        let pre = 0xF0F0_F0F0_F0F0_F0F0u64;
        let opnd = 0xFF00_FF00_FF00_FF00u64;
        unsafe { ((window + 32) as *mut u64).write(pre) };
        let old = lb
            .transport
            .amo_fetch(
                &lb.peer,
                FetchAmoOp::And,
                AmoWidth::W64,
                opnd,
                SymAddr::heap(32),
            )
            .expect("fetch and64");
        assert_eq!(old, pre);
        let post = unsafe { std::ptr::read_volatile((window + 32) as *const u64) };
        assert_eq!(post, pre & opnd);
        assert_ne!(post, pre ^ opnd, "fetch-and must not be a xor");
        assert_ne!(post, pre | opnd, "fetch-and must not be an or");
        unsafe { ((window + 32) as *mut u64).write(pre) };
        let old = lb
            .transport
            .amo_fetch(
                &lb.peer,
                FetchAmoOp::Or,
                AmoWidth::W64,
                opnd,
                SymAddr::heap(32),
            )
            .expect("fetch or64");
        assert_eq!(old, pre);
        let post = unsafe { std::ptr::read_volatile((window + 32) as *const u64) };
        assert_eq!(post, pre | opnd);
        assert_ne!(post, pre ^ opnd, "fetch-or must not be a xor");
        let pre32 = 0xA5A5_A5A5u32;
        let opnd32 = 0x0F0F_0F0Fu32;
        unsafe { ((window + 40) as *mut u32).write(pre32) };
        let old = lb
            .transport
            .amo_fetch(
                &lb.peer,
                FetchAmoOp::And,
                AmoWidth::W32,
                u64::from(opnd32),
                SymAddr::heap(40),
            )
            .expect("fetch and32");
        assert_eq!(old, u64::from(pre32));
        let post32 = unsafe { std::ptr::read_volatile((window + 40) as *const u32) };
        assert_eq!(post32, pre32 & opnd32);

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
            let outstanding = lb.transport.raw().lane.posted.get()
                - lb.transport.raw().lane.shared.completed.get();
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

    // ---- #59: remote-completion quiet, the counter binds, progress ----

    /// An explicit configuration (the tests never touch the process
    /// environment: libtest runs them on several threads).
    fn config(progress: DataProgress, quiet: QuietRequest) -> FiConfig {
        FiConfig {
            progress,
            quiet,
            thread_safe: cfg!(feature = "progress-thread"),
            requested: crate::thread::ThreadLevel::Funneled,
            fake_grant: None,
            force_hint: None,
        }
    }

    /// [`loopback`] over an explicit configuration; `Err` = the heap
    /// registration (where the `auto` self-test runs) failed.
    fn loopback_with(config: FiConfig, heap_size: usize) -> Result<Loopback> {
        let transport = FiTransport::with_config(1, config)?;
        let heap = transport.register_heap(
            heap_size,
            AllocMode::Private,
            crate::symheap::base_alignment_for(heap_size),
        )?;
        let blob = transport.packed_address()?.to_vec();
        let descriptor = heap.packed_descriptor().to_vec();
        let base = heap.local_base();
        let peer = transport.create_endpoint(&blob, &descriptor, base, None)?;
        Ok(Loopback {
            transport,
            heap,
            peer,
        })
    }

    /// True when the negotiation ran on the probed default provider (the
    /// grant-dependent assertions below are about `tcp;ofi_rxm`; an
    /// explicit `FI_PROVIDER` elsewhere skips them loudly).
    fn on_rxm(transport: &FiTransport) -> bool {
        let rxm = transport.provider() == DEFAULT_PROVIDER;
        if !rxm {
            eprintln!(
                "SKIP: grant assertions are for {DEFAULT_PROVIDER}, this run negotiated {}",
                transport.provider()
            );
        }
        rxm
    }

    /// `OPENSHMEM_RS_FI_PROGRESS` / `OPENSHMEM_RS_FI_QUIET` parsing: unset
    /// and empty mean the defaults (manual; DC-else-fence), values are
    /// trimmed and case-insensitive, and anything else is a usage error
    /// naming the variable (a typo must not select the default).
    #[test]
    fn fi_config_parses_the_environment_values() {
        let progress = |v: Option<&str>| FiConfig::parse(v, None).map(|c| c.progress);
        let quiet = |v: Option<&str>| FiConfig::parse(None, v).map(|c| c.quiet);
        for v in [None, Some(""), Some("manual"), Some(" Manual\n")] {
            assert_eq!(progress(v).expect("parse"), DataProgress::Manual, "{v:?}");
        }
        for v in ["auto", "AUTO", " auto "] {
            assert_eq!(progress(Some(v)).expect("parse"), DataProgress::Auto, "{v}");
        }
        for v in ["on", "1", "automatic", "thread", "manual,auto"] {
            assert!(
                matches!(progress(Some(v)), Err(Error::Usage(m)) if m.contains(ENV_FI_PROGRESS)),
                "{v} must be refused"
            );
        }
        for v in [None, Some(""), Some("auto"), Some("AUTO")] {
            assert_eq!(quiet(v).expect("parse"), QuietRequest::Auto, "{v:?}");
        }
        assert_eq!(
            quiet(Some(" read-fence ")).expect("parse"),
            QuietRequest::ReadFence
        );
        for v in ["dc", "readfence", "fence", "none"] {
            assert!(
                matches!(quiet(Some(v)), Err(Error::Usage(m)) if m.contains(ENV_FI_QUIET)),
                "{v} must be refused"
            );
        }
        assert_eq!(
            FiConfig::parse(None, None).expect("defaults").thread_safe,
            cfg!(feature = "progress-thread")
        );
        assert_eq!(
            FiConfig::parse(None, None).expect("defaults").requested,
            crate::thread::ThreadLevel::Funneled
        );
    }

    /// The libfabric ceiling is the grant, not the request: DOMAIN or SAFE
    /// reach SERIALIZED, everything else stays FUNNELED. Composed with the
    /// shared [`crate::thread::ThreadLevel::granted`], a mutant that
    /// returns the requested level, or that treats only SAFE as
    /// SERIALIZED, fails here. MULTIPLE is never the raw stack's answer:
    /// only the `SafeDomain` stack reports a MULTIPLE ceiling
    /// (`multiple_on_a_safe_grant_publishes_the_safe_domain_stack`).
    #[test]
    fn thread_ceiling_is_serialized_for_domain_or_safe_only() {
        use crate::thread::ThreadLevel::{Funneled, Multiple, Serialized, Single};
        assert_eq!(thread_ceiling(Threading::Domain), Serialized);
        assert_eq!(thread_ceiling(Threading::Safe), Serialized);
        let level =
            |requested: crate::thread::ThreadLevel, grant| requested.granted(thread_ceiling(grant));
        assert_eq!(level(Single, Threading::Safe), Single);
        assert_eq!(level(Funneled, Threading::Domain), Funneled);
        assert_eq!(level(Funneled, Threading::Safe), Funneled);
        assert_eq!(level(Serialized, Threading::Domain), Serialized);
        assert_eq!(level(Serialized, Threading::Safe), Serialized);
        assert_eq!(level(Multiple, Threading::Domain), Serialized);
        assert_eq!(level(Multiple, Threading::Safe), Serialized);
        assert_ne!(level(Multiple, Threading::Safe), Multiple);
        for grant in [
            Threading::Fid,
            Threading::Endpoint,
            Threading::Completion,
            Threading::Unspec,
            Threading::Other(9),
        ] {
            assert_eq!(thread_ceiling(grant), Funneled, "{grant:?}");
            assert_eq!(level(Serialized, grant), Funneled, "{grant:?}");
            assert_eq!(level(Multiple, grant), Funneled, "{grant:?}");
        }
    }

    /// FUNNELED/SINGLE hint nothing. SERIALIZED hints DOMAIN, unless the
    /// progress-thread build already requires SAFE (that hint wins).
    #[test]
    fn threading_hint_is_domain_for_serialized_unless_progress_thread() {
        let mut cfg = config(DataProgress::Manual, QuietRequest::Auto);
        assert_eq!(cfg.requested, crate::thread::ThreadLevel::Funneled);
        if cfg.thread_safe {
            assert_eq!(threading_hint(&cfg), Some(Threading::Safe));
        } else {
            assert_eq!(threading_hint(&cfg), None);
        }
        cfg.thread_safe = false;
        cfg.requested = crate::thread::ThreadLevel::Single;
        assert_eq!(threading_hint(&cfg), None);
        cfg.requested = crate::thread::ThreadLevel::Funneled;
        assert_eq!(threading_hint(&cfg), None);
        cfg.requested = crate::thread::ThreadLevel::Serialized;
        assert_eq!(threading_hint(&cfg), Some(Threading::Domain));
        // MULTIPLE needs the SafeDomain stack, which needs a SAFE grant.
        cfg.requested = crate::thread::ThreadLevel::Multiple;
        assert_eq!(threading_hint(&cfg), Some(Threading::Safe));
        cfg.thread_safe = true;
        assert_eq!(threading_hint(&cfg), Some(Threading::Safe));
    }

    fn serialized_config(grant: Option<Threading>) -> FiConfig {
        let mut cfg = config(DataProgress::Manual, QuietRequest::Auto);
        cfg.requested = crate::thread::ThreadLevel::Serialized;
        // The grant decision, not the progress-thread hint. The feature
        // build still requires the real SAFE grant in progress_source.
        cfg.thread_safe = false;
        cfg.fake_grant = grant;
        cfg
    }

    /// tcp;ofi_rxm raises a DOMAIN request to SAFE. That grant provides
    /// SERIALIZED. A mutant that only accepts DOMAIN fails here.
    #[test]
    fn rxm_serialized_accepts_the_safe_grant() {
        let lb = loopback_with(serialized_config(None), 4096)
            .expect("SERIALIZED init on the default provider");
        if !on_rxm(&lb.transport) {
            return;
        }
        assert_eq!(lb.transport.raw().domain.threading(), Threading::Safe);
        assert_eq!(lb.transport.level_grant, Threading::Safe);
        assert_eq!(
            lb.transport
                .provided_thread_level(crate::thread::ThreadLevel::Serialized),
            crate::thread::ThreadLevel::Serialized
        );
    }

    /// Beast's conformance provider does not return a DOMAIN-only grant
    /// (it raises the hint to SAFE). The loopback harness fakes that
    /// grant. A mutant that ignores the fake and reads the real SAFE
    /// grant fails the level_grant assertion.
    #[test]
    fn fake_domain_grant_provides_serialized() {
        let lb = loopback_with(serialized_config(Some(Threading::Domain)), 4096)
            .expect("a DOMAIN grant must not fail init");
        assert_eq!(lb.transport.level_grant, Threading::Domain);
        assert_eq!(
            lb.transport
                .provided_thread_level(crate::thread::ThreadLevel::Serialized),
            crate::thread::ThreadLevel::Serialized
        );
        if on_rxm(&lb.transport) {
            assert_eq!(
                lb.transport.raw().domain.threading(),
                Threading::Safe,
                "the fake must not rewrite the opened domain"
            );
        }
    }

    /// Neither DOMAIN nor SAFE: provide FUNNELED, init still succeeds.
    /// The real rxm grant is SAFE, so a mutant that ignores the fake
    /// provides SERIALIZED and fails.
    #[test]
    fn fake_fid_grant_provides_funneled_and_init_succeeds() {
        let lb = loopback_with(serialized_config(Some(Threading::Fid)), 4096)
            .expect("a non-DOMAIN non-SAFE grant must not fail init");
        assert_eq!(lb.transport.level_grant, Threading::Fid);
        assert_eq!(
            lb.transport
                .provided_thread_level(crate::thread::ThreadLevel::Serialized),
            crate::thread::ThreadLevel::Funneled
        );
    }

    /// A MULTIPLE request on a grant that is not `FI_THREAD_SAFE` keeps
    /// the raw stack and provides what the grant supports: SERIALIZED on
    /// DOMAIN, FUNNELED on FID. Init succeeds and the data path still
    /// works. (The real rxm grant is SAFE, so a mutant that ignores the
    /// fake opens the SafeDomain stack and fails the first assert; the
    /// real refusal by `SafeDomain::new` is the sockets child below.)
    #[test]
    fn multiple_on_a_grant_that_is_not_safe_keeps_the_raw_stack() {
        use crate::thread::ThreadLevel::{Funneled, Multiple, Serialized};
        for (fake, expect) in [(Threading::Domain, Serialized), (Threading::Fid, Funneled)] {
            let mut cfg = serialized_config(Some(fake));
            cfg.requested = Multiple;
            let lb = loopback_with(cfg, 4096).expect("MULTIPLE must not fail init");
            assert!(!lb.transport.uses_safe_domain(), "{fake:?}: raw stack");
            assert_eq!(lb.transport.level_grant, fake);
            let provided = lb.transport.provided_thread_level(Multiple);
            assert_eq!(provided, expect, "{fake:?}");
            assert_ne!(provided, Multiple, "{fake:?}");
            lb.transport
                .put_blocking(&lb.peer, &[0x7E; 8], SymAddr::heap(0))
                .expect("put");
            lb.transport.quiet(&[&lb.peer]).expect("quiet");
            assert_eq!(heap_u64(&lb, 0), u64::from_ne_bytes([0x7E; 8]));
        }
    }

    /// Acceptance (#151, unit half): `init_thread(MULTIPLE)` on a GRANTED
    /// `FI_THREAD_SAFE` (Beast's `tcp;ofi_rxm`) opens the `SafeDomain`
    /// stack: the ceiling and the provided level are MULTIPLE, the
    /// default lane runs every data operation (blocking, nb, nbi, AMOs,
    /// quiet, the worker's progress), a PRIVATE context is a one-thread
    /// lane on `SafeDomain` handles and a shareable (`Serialized`) one is
    /// a `Shareable` lane. On main the provided level is SERIALIZED
    /// (`multiple_provides_serialized_when_the_grant_allows`, deleted
    /// here).
    #[test]
    fn multiple_on_a_safe_grant_publishes_the_safe_domain_stack() {
        use crate::thread::ThreadLevel::Multiple;
        use crate::transport::PutOpHandle;
        let mut cfg = config(DataProgress::Manual, QuietRequest::Auto);
        cfg.requested = Multiple;
        let lb = loopback_with(cfg, 64 * 1024).expect("MULTIPLE init");
        if !on_rxm(&lb.transport) {
            return;
        }
        let t = &lb.transport;
        assert!(
            t.uses_safe_domain(),
            "a SAFE grant opens the SafeDomain stack"
        );
        assert_eq!(t.safe().domain.threading(), Threading::Safe);
        assert_eq!(t.thread_ceiling, Multiple);
        assert_eq!(t.provided_thread_level(Multiple), Multiple);

        t.put_blocking(&lb.peer, &[0x11; 8], SymAddr::heap(0))
            .expect("put");
        let mut back = [0_u8; 8];
        t.get_blocking(&lb.peer, &mut back, SymAddr::heap(0))
            .expect("get");
        assert_eq!(back, [0x11; 8]);
        t.amo_post(
            &lb.peer,
            AmoPostOp::Add,
            AmoWidth::W64,
            5,
            SymAddr::heap(64),
        )
        .expect("posted add");
        t.quiet(&[&lb.peer]).expect("quiet");
        assert_eq!(heap_u64(&lb, 64), 5);
        t.amo(&lb.peer, AmoOp::Add, AmoWidth::W32, 2, SymAddr::heap(96))
            .expect("strict add");
        assert_eq!(
            t.amo_fetch(
                &lb.peer,
                FetchAmoOp::Add,
                AmoWidth::W64,
                1,
                SymAddr::heap(64)
            )
            .expect("fetch add"),
            5
        );
        assert_eq!(
            t.amo_cswap(&lb.peer, AmoWidth::W64, 6, 9, SymAddr::heap(64))
                .expect("cswap"),
            6
        );
        let word = 0xC0FF_EE00_u64;
        // SAFETY: `word` lives, unmodified, past the quiet below.
        unsafe {
            t.put_nbi(
                &lb.peer,
                std::ptr::from_ref(&word).cast(),
                8,
                SymAddr::heap(192),
            )
        }
        .expect("nbi put");
        t.fence().expect("fence");
        t.quiet(&[&lb.peer]).expect("quiet");
        assert_eq!(heap_u64(&lb, 64), 9);
        assert_eq!(heap_u64(&lb, 192), word);
        let mut put = t
            .put_nb(&lb.peer, vec![0x22; 16], SymAddr::heap(128))
            .expect("nb put");
        while !put.poll().expect("poll put") {}
        let mut get = t.get_nb(&lb.peer, 16, SymAddr::heap(128)).expect("nb get");
        let fetched = loop {
            if let Some(bytes) = get.poll().expect("poll get") {
                break bytes;
            }
        };
        assert_eq!(fetched, vec![0x22; 16]);
        t.with_worker(|worker| worker.progress());

        let private = t
            .ctx_create(CtxThreading::Single, self_directory(&lb))
            .expect("PRIVATE context");
        assert_eq!(private.kind(), "safe-single");
        let shared = t
            .ctx_create(CtxThreading::Serialized, self_directory(&lb))
            .expect("shareable context");
        assert_eq!(shared.kind(), "safe-shared");
        for (ctx, at) in [(&private, 256), (&shared, 320)] {
            t.ctx_put_blocking(ctx, 0, &(at as u64).to_ne_bytes(), SymAddr::heap(at))
                .expect("ctx put");
            t.ctx_amo_post(
                ctx,
                0,
                AmoPostOp::Add,
                AmoWidth::W64,
                3,
                SymAddr::heap(at + 8),
            )
            .expect("ctx posted add");
            t.ctx_quiet(ctx).expect("ctx quiet");
            assert_eq!(heap_u64(&lb, at), at as u64);
            assert_eq!(
                t.ctx_amo_fetch(
                    ctx,
                    0,
                    FetchAmoOp::Add,
                    AmoWidth::W64,
                    0,
                    SymAddr::heap(at + 8)
                )
                .expect("ctx fetch"),
                3
            );
            assert_eq!(ctx.connected_peers(), 1);
        }
        t.ctx_destroy(private).expect("destroy PRIVATE");
        t.ctx_destroy(shared).expect("destroy shareable");
    }

    /// The `SafeDomain` stack's shareable lanes under real concurrency:
    /// four threads at once post blocking puts, posted AMOs and quiets on
    /// the default lane, and strict AMOs, nbi puts and quiets on one
    /// shareable context, with no crate lock around any of it (the lanes
    /// are `Sync`; pinned at compile time). Every count and every word
    /// lands, and every ledger drains. A thread's quiet waits only for
    /// what was posted before it (the epoch ledger), so the other threads'
    /// continuous posting cannot starve it.
    #[test]
    fn safe_domain_lanes_take_concurrent_threads() {
        const THREADS: usize = 4;
        const ROUNDS: usize = 200;
        let mut cfg = config(DataProgress::Manual, QuietRequest::Auto);
        cfg.requested = crate::thread::ThreadLevel::Multiple;
        let lb = loopback_with(cfg, 64 * 1024).expect("MULTIPLE init");
        if !on_rxm(&lb.transport) {
            return;
        }
        let t = &lb.transport;
        let stack = t.safe();
        let shared = t
            .ctx_create(CtxThreading::Serialized, self_directory(&lb))
            .expect("shareable context");
        let CtxKind::Shared(core) = &shared.core else {
            panic!("a shareable context at MULTIPLE is a Shareable lane");
        };
        let rounds = stack.ctx_rounds();
        let peer = lb.peer;
        let ctx_peer = core.peer(0).expect("first touch");
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let rounds = &rounds;
                scope.spawn(move || {
                    for round in 0..ROUNDS {
                        let word = (thread as u64) << 32 | round as u64;
                        stack
                            .lane
                            .put_blocking(
                                &OwnRounds,
                                &peer,
                                &word.to_ne_bytes(),
                                SymAddr::heap(8 * thread),
                            )
                            .expect("default put");
                        stack
                            .lane
                            .amo_post(
                                &OwnRounds,
                                &peer,
                                AmoPostOp::Add,
                                AmoWidth::W64,
                                1,
                                SymAddr::heap(1024),
                            )
                            .expect("default posted add");
                        core.lane
                            .amo(
                                rounds,
                                &ctx_peer,
                                AmoOp::Add,
                                AmoWidth::W64,
                                1,
                                SymAddr::heap(2048),
                            )
                            .expect("context add");
                        // SAFETY: `word` lives, unmodified, past the
                        // context quiet right after.
                        unsafe {
                            core.lane.put_nbi(
                                rounds,
                                &ctx_peer,
                                std::ptr::from_ref(&word).cast(),
                                8,
                                SymAddr::heap(4096 + 8 * thread),
                            )
                        }
                        .expect("context nbi put");
                        core.lane.complete_remote(rounds).expect("context quiet");
                        stack
                            .lane
                            .complete_remote(&OwnRounds)
                            .expect("default quiet");
                    }
                });
            }
        });
        let total = (THREADS * ROUNDS) as u64;
        assert_eq!(heap_u64(&lb, 1024), total, "every default posted add");
        assert_eq!(heap_u64(&lb, 2048), total, "every context add");
        for thread in 0..THREADS {
            let last = (thread as u64) << 32 | (ROUNDS - 1) as u64;
            assert_eq!(heap_u64(&lb, 8 * thread), last, "default slot {thread}");
            assert_eq!(
                heap_u64(&lb, 4096 + 8 * thread),
                last,
                "context slot {thread}"
            );
        }
        assert_eq!(stack.lane.outstanding(), 0);
        assert_eq!(core.lane.outstanding(), 0);
        t.ctx_destroy(shared).expect("destroy");
    }

    /// The shareable completion ledger is per epoch, not a count: with
    /// two threads on one lane the provider may complete a later post
    /// first, and "the drain saw as many completions as were posted when
    /// I started" then holds while an earlier post is still in flight.
    /// Here `a` and `b` are posted, a quiet marks, `c` is posted after
    /// the mark, and `c` and `b` complete first: the count comparison
    /// ([`NoEpochs`], the one-thread ledger) says done; the epoch ledger
    /// waits for `a`. A refused post leaves its epoch drainable.
    #[test]
    fn epoch_ledger_is_not_fooled_by_a_later_post_completing_first() {
        let book = EpochBook::new();
        let a = book.detached();
        let b = book.correlated();
        let mark = book.mark(2);
        let c = book.detached();
        // SAFETY: each context is this ledger's and completes once.
        unsafe {
            assert!(!book.completed(c), "a detached op is not claimed");
            assert!(book.completed(b), "a correlated op goes to the inbox");
        }
        assert!(
            NoEpochs.reached(NoEpochs.mark(2), 2),
            "the count comparison would return here"
        );
        assert!(
            !book.reached(mark, 2),
            "`a`, posted before the mark, is in flight"
        );
        // SAFETY: as above.
        unsafe { book.completed(a) };
        assert!(book.reached(mark, 3));
        let later = book.mark(3);
        assert!(book.reached(later, 3), "`c`'s epoch drained too");
        // SAFETY: `b` was claimed above; released once.
        unsafe { EpochBook::release(b) };

        let d = book.correlated();
        let mark = book.mark(0);
        assert!(!book.reached(mark, 0), "`d` counts until it is refused");
        // SAFETY: `d` is this ledger's; its post was never queued.
        unsafe { book.refused(d) };
        assert!(book.reached(mark, 0));
        // SAFETY: a refused correlated context stays with its caller.
        unsafe { EpochBook::release(d) };
    }

    /// FUNNELED (and SINGLE, SERIALIZED) never pay for MULTIPLE: on the
    /// same SAFE grant they publish the raw stack and its one-thread lane,
    /// whose ledger half and default rounds are zero-sized (the code the
    /// no-ctx path ran before slice 26: no lock, no atomic, no epoch).
    #[test]
    fn funneled_publishes_the_raw_one_thread_stack() {
        use crate::thread::ThreadLevel::{Funneled, Serialized, Single};
        for level in [Single, Funneled, Serialized] {
            let mut cfg = config(DataProgress::Manual, QuietRequest::Auto);
            cfg.requested = level;
            let lb = loopback_with(cfg, 4096).expect("loopback");
            assert!(!lb.transport.uses_safe_domain(), "{level:?}: raw stack");
            let _: &Stack<Raw, OneThread> = lb.transport.raw();
            assert_ne!(
                lb.transport.thread_ceiling,
                crate::thread::ThreadLevel::Multiple,
                "{level:?}"
            );
        }
        assert_eq!(std::mem::size_of::<NoEpochs>(), 0);
        assert_eq!(std::mem::size_of::<OwnRounds>(), 0);
    }

    /// The one-thread lanes and every context type are not `Sync` (the
    /// shareable ones are pinned `Sync` at compile time next to their
    /// definitions): safe code cannot share a PRIVATE context's lane.
    #[test]
    fn one_thread_lanes_are_not_sync() {
        trait AmbiguousIfSync<A> {
            fn check() {}
        }
        impl<T: ?Sized> AmbiguousIfSync<()> for T {}
        struct IsSync;
        impl<T: ?Sized + Sync> AmbiguousIfSync<IsSync> for T {}
        <Lane<OneThread, Raw> as AmbiguousIfSync<_>>::check();
        <Lane<OneThread, Safe> as AmbiguousIfSync<_>>::check();
        <CtxCore<OneThread, Safe> as AmbiguousIfSync<_>>::check();
        <FiCtx as AmbiguousIfSync<_>>::check();
        <FiTransport as AmbiguousIfSync<_>>::check();
    }

    /// sockets grants FI_THREAD_DOMAIN for a DOMAIN hint (probed 1.22.0).
    /// A fresh process, because FI_PROVIDER is read once. The parent
    /// requires the marker: a skip would hide a provider that stopped
    /// granting DOMAIN.
    #[test]
    fn sockets_domain_grant_provides_serialized() {
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
                "transport::libfabric::tests::sockets_domain_grant_child",
            ])
            .env("FI_PROVIDER", "sockets")
            .env(SOCKETS_DOMAIN_ENV, "1")
            .output()
            .expect("spawn the sockets child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success()
                && stdout.contains("sockets-domain: grant=Domain provided=SERIALIZED")
                && stdout.contains("sockets-domain: trait new_with_thread_level grant=")
                && stdout.contains(
                    "sockets-domain: multiple grant=Domain stack=raw provided=SERIALIZED"
                ),
            "sockets DOMAIN child failed or did not run:\n{stdout}\n{stderr}"
        );
    }

    const SOCKETS_DOMAIN_ENV: &str = "OPENSHMEM_RS_TEST_SOCKETS_DOMAIN";

    #[test]
    #[ignore = "spawned in a fresh process by sockets_domain_grant_provides_serialized"]
    fn sockets_domain_grant_child() {
        if std::env::var_os(SOCKETS_DOMAIN_ENV).is_none() {
            return;
        }
        assert_eq!(
            std::env::var("FI_PROVIDER").ok().as_deref(),
            Some("sockets")
        );
        let lb = loopback_with(serialized_config(None), 4096)
            .expect("sockets must open under a DOMAIN hint");
        assert_eq!(lb.transport.raw().domain.threading(), Threading::Domain);
        assert_eq!(lb.transport.level_grant, Threading::Domain);
        assert_eq!(
            lb.transport
                .provided_thread_level(crate::thread::ThreadLevel::Serialized),
            crate::thread::ThreadLevel::Serialized
        );
        assert_eq!(
            std::env::var("FI_PROVIDER").ok().as_deref(),
            Some("sockets")
        );
        println!("sockets-domain: grant=Domain provided=SERIALIZED");
        // The trait constructor `init` calls: the request must reach the
        // hint. A `new_with_thread_level` that dropped `requested` would
        // open sockets unhinted (its widest model), not DOMAIN. Under
        // `progress-thread` the SAFE hint wins (the progress handle needs
        // it), so that build expects SAFE here.
        let expect_trait_grant = if cfg!(feature = "progress-thread") {
            Threading::Safe
        } else {
            Threading::Domain
        };
        let via_trait = <FiTransport as Transport>::new_with_thread_level(
            1,
            crate::thread::ThreadLevel::Serialized,
        )
        .expect("trait constructor at SERIALIZED");
        assert_eq!(via_trait.raw().domain.threading(), expect_trait_grant);
        assert_eq!(
            via_trait.provided_thread_level(crate::thread::ThreadLevel::Serialized),
            crate::thread::ThreadLevel::Serialized
        );
        let unhinted = <FiTransport as Transport>::new(1).expect("FUNNELED constructor");
        assert_ne!(
            unhinted.raw().domain.threading(),
            Threading::Domain,
            "sockets unhinted must not already be DOMAIN, or the trait check above has no teeth"
        );
        assert_eq!(
            unhinted.provided_thread_level(crate::thread::ThreadLevel::Funneled),
            crate::thread::ThreadLevel::Funneled
        );
        println!(
            "sockets-domain: trait new_with_thread_level grant={:?}, new grant={:?}",
            via_trait.raw().domain.threading(),
            unhinted.raw().domain.threading()
        );
        // MULTIPLE through a grant libfabric-rs's `SafeDomain::new` really
        // refuses: the hint is forced to DOMAIN (sockets grants exactly
        // that), the domain is DOMAIN, the wrap hands it back, and init
        // keeps the raw stack and provides SERIALIZED. No fake grant.
        let mut multiple = serialized_config(None);
        multiple.requested = crate::thread::ThreadLevel::Multiple;
        multiple.force_hint = Some(Threading::Domain);
        let lb = loopback_with(multiple, 4096).expect("MULTIPLE on a real DOMAIN grant");
        assert_eq!(lb.transport.raw().domain.threading(), Threading::Domain);
        assert!(!lb.transport.uses_safe_domain());
        assert_eq!(
            lb.transport
                .provided_thread_level(crate::thread::ThreadLevel::Multiple),
            crate::thread::ThreadLevel::Serialized
        );
        lb.transport
            .put_blocking(&lb.peer, &[0x3D; 8], SymAddr::heap(0))
            .expect("put after the refused wrap");
        lb.transport.quiet(&[&lb.peer]).expect("quiet");
        println!("sockets-domain: multiple grant=Domain stack=raw provided=SERIALIZED");
    }

    /// FUNNELED keeps today's grant and does not upgrade when the
    /// provider returns SAFE.
    #[test]
    fn funneled_does_not_upgrade_on_a_safe_grant() {
        let lb = loopback_with(config(DataProgress::Manual, QuietRequest::Auto), 4096)
            .expect("FUNNELED loopback");
        if !on_rxm(&lb.transport) {
            return;
        }
        assert_eq!(lb.transport.raw().domain.threading(), Threading::Safe);
        // The ceiling allows SERIALIZED, and FUNNELED is still FUNNELED.
        assert_eq!(
            lb.transport.thread_ceiling,
            crate::thread::ThreadLevel::Serialized
        );
        assert_eq!(
            lb.transport
                .provided_thread_level(crate::thread::ThreadLevel::Funneled),
            crate::thread::ThreadLevel::Funneled
        );
        assert_eq!(
            threading_hint(&config(DataProgress::Manual, QuietRequest::Auto)),
            {
                if cfg!(feature = "progress-thread") {
                    Some(Threading::Safe)
                } else {
                    None
                }
            }
        );
    }

    /// The remote-completion decision from mocked grants: DC wins; else
    /// the read fence needs ALL of `RMA_RAW|RMA_WAW|ATOMIC_RAW` on BOTH
    /// sides; else an error that names what is missing.
    #[test]
    fn quiet_mode_selection_from_the_grants() {
        // The tx/rx msg_order 1.22.0 rxm grants with FI_ATOMIC requested
        // (probe Q1a).
        let rxm = MsgOrder::RAS
            | MsgOrder::WAS
            | MsgOrder::SAS
            | MsgOrder::RMA_RAR
            | MsgOrder::RMA_RAW
            | MsgOrder::RMA_WAW
            | MsgOrder::ATOMIC_RAR
            | MsgOrder::ATOMIC_RAW
            | MsgOrder::ATOMIC_WAW;
        assert_eq!(
            select_quiet_mode(true, None),
            Ok(QuietMode::DeliveryComplete)
        );
        assert_eq!(
            select_quiet_mode(true, Some((rxm, rxm))),
            Ok(QuietMode::DeliveryComplete)
        );
        assert_eq!(
            select_quiet_mode(false, Some((rxm, rxm))),
            Ok(QuietMode::ReadFence)
        );
        assert_eq!(
            select_quiet_mode(false, Some((FENCE_ORDER, FENCE_ORDER))),
            Ok(QuietMode::ReadFence)
        );
        let rma_only = MsgOrder::RMA_RAW | MsgOrder::RMA_WAW;
        let generic = MsgOrder::RAW | MsgOrder::WAW | MsgOrder::RAR | MsgOrder::WAR;
        for (tx, rx, case) in [
            (rma_only, rma_only, "no ATOMIC_RAW"),
            (generic, generic, "generic RAW|WAW only"),
            (rxm, MsgOrder::NONE, "rx side missing"),
            (MsgOrder::NONE, rxm, "tx side missing"),
            (
                MsgOrder::RMA_RAW | MsgOrder::ATOMIC_RAW,
                rxm,
                "no RMA_WAW on tx",
            ),
        ] {
            let error = select_quiet_mode(false, Some((tx, rx)))
                .expect_err(&format!("{case}: the read fence must be refused"));
            assert!(error.contains("not granted"), "{case}: {error}");
        }
        let error = select_quiet_mode(false, None).expect_err("no fence record");
        assert!(error.contains("refused"), "{error}");
    }

    /// The data-progress decision from mocked grants: `manual` never
    /// verifies anything; `auto` needs a GRANTED `FI_PROGRESS_AUTO` (then
    /// the self-test runs), and a refusal names the provider, the grant
    /// and both remedies.
    #[test]
    fn progress_grant_decision() {
        for granted in [Progress::Manual, Progress::Auto, Progress::Unspec] {
            assert_eq!(
                check_progress_grant(DataProgress::Manual, granted, "p"),
                Ok(false)
            );
        }
        assert_eq!(
            check_progress_grant(DataProgress::Auto, Progress::Auto, "p"),
            Ok(true)
        );
        for granted in [Progress::Manual, Progress::Unspec] {
            let error = check_progress_grant(DataProgress::Auto, granted, "tcp;ofi_rxm")
                .expect_err("auto without the grant");
            assert!(error.contains("tcp;ofi_rxm"), "{error}");
            assert!(error.contains("not FI_PROGRESS_AUTO"), "{error}");
            assert!(
                error.contains("unset OPENSHMEM_RS_FI_PROGRESS or use the progress-thread build"),
                "{error}"
            );
        }
    }

    /// The self-test verdict: a landing time passes through, a miss is
    /// the loud error the spec words (provider named, both remedies).
    #[test]
    fn auto_self_test_verdict_wording() {
        let took = Duration::from_millis(12);
        assert_eq!(auto_self_test_verdict(Some(took), "tcp"), Ok(took));
        let error = auto_self_test_verdict(None, "tcp").expect_err("a miss fails");
        assert!(
            error.contains("provider tcp granted FI_PROGRESS_AUTO but did not progress"),
            "{error}"
        );
        assert!(
            error.contains("unset OPENSHMEM_RS_FI_PROGRESS or use the progress-thread build"),
            "{error}"
        );
    }

    /// `spin_until` returns at once when the condition holds, and gives
    /// up after (not before) the budget when it never does.
    #[test]
    fn spin_until_honours_the_budget() {
        assert!(spin_until(|| true, Duration::from_millis(50)).is_some());
        let budget = Duration::from_millis(5);
        let start = Instant::now();
        assert_eq!(spin_until(|| false, budget), None);
        assert!(start.elapsed() >= budget);
    }

    /// The default negotiation on `tcp;ofi_rxm`: `FI_DELIVERY_COMPLETE`
    /// granted (probe Q1a) and `FI_PROGRESS_MANUAL` (no `auto` request);
    /// forcing the fallback selects the read fence, because rxm grants the
    /// `RMA_*`/`ATOMIC_*` ordering classes.
    #[test]
    fn rxm_negotiates_delivery_complete_and_the_read_fence() {
        let dc = FiTransport::with_config(1, config(DataProgress::Manual, QuietRequest::Auto))
            .expect("libfabric stack");
        if !on_rxm(&dc) {
            return;
        }
        assert_eq!(dc.quiet_mode(), QuietMode::DeliveryComplete);
        assert_eq!(dc.raw().domain.data_progress(), Progress::Manual);
        assert!(!dc.auto_progress_verified());
        let fence =
            FiTransport::with_config(1, config(DataProgress::Manual, QuietRequest::ReadFence))
                .expect("libfabric stack");
        assert_eq!(fence.quiet_mode(), QuietMode::ReadFence);
    }

    /// The counter bind fix (probe S7): the TX counter, bound
    /// `FI_SEND | FI_WRITE | FI_READ`, counts EXACTLY the operations the
    /// backend posted (puts, gets, strict/fetch/posted AMOs, nbi), so it
    /// equals the posted count after `quiet`. Bound `FI_SEND` only (the
    /// pre-#59 `endpoint_cntr`) it stays 0.
    #[test]
    fn tx_counter_counts_every_rma_and_amo() {
        let lb = loopback_with(config(DataProgress::Manual, QuietRequest::Auto), 64 * 1024)
            .expect("loopback");
        let t = &lb.transport;
        let before = t.raw().lane.posted.get();
        assert_eq!(
            t.raw().lane.tx_cntr.read(),
            before,
            "only counted posts so far"
        );
        t.put_blocking(&lb.peer, &[7; 64], SymAddr::heap(0))
            .expect("put");
        let mut buf = [0_u8; 64];
        t.get_blocking(&lb.peer, &mut buf, SymAddr::heap(0))
            .expect("get");
        t.amo(&lb.peer, AmoOp::Add, AmoWidth::W64, 1, SymAddr::heap(64))
            .expect("amo");
        t.amo_fetch(
            &lb.peer,
            FetchAmoOp::Add,
            AmoWidth::W64,
            1,
            SymAddr::heap(64),
        )
        .expect("fetch");
        t.amo_cswap(&lb.peer, AmoWidth::W32, 0, 5, SymAddr::heap(72))
            .expect("cswap");
        for _ in 0..3 {
            t.amo_post(
                &lb.peer,
                AmoPostOp::Add,
                AmoWidth::W64,
                1,
                SymAddr::heap(80),
            )
            .expect("post");
        }
        let value = 9_u64;
        // SAFETY: `value` outlives the quiet below.
        unsafe {
            t.put_nbi(
                &lb.peer,
                std::ptr::from_ref(&value).cast(),
                8,
                SymAddr::heap(88),
            )
        }
        .expect("nbi");
        t.quiet(&[&lb.peer]).expect("quiet");
        let posted = t.raw().lane.posted.get();
        assert_eq!(posted - before, 9, "nine operations posted");
        assert_eq!(
            t.raw().lane.tx_cntr.read(),
            posted,
            "the TX counter must count every RMA and AMO the endpoint initiated"
        );
    }

    /// The read-fence quiet on the loopback peer (forced with
    /// `OPENSHMEM_RS_FI_QUIET=read-fence`): a put marks the peer for an
    /// RMA read, a posted AMO for an atomic read; `quiet` posts exactly
    /// those two fence reads, clears the dirty set, and the data is in
    /// place; a second `quiet` with nothing written posts nothing; `fence`
    /// is the same full wait in this mode. Under delivery complete nothing
    /// is ever marked.
    #[test]
    fn read_fence_quiet_fences_exactly_the_dirty_peers() {
        let lb = loopback_with(
            config(DataProgress::Manual, QuietRequest::ReadFence),
            64 * 1024,
        )
        .expect("loopback");
        let t = &lb.transport;
        if !on_rxm(t) {
            return;
        }
        assert_eq!(t.quiet_mode(), QuietMode::ReadFence);
        let index = lb.peer.index as usize;
        t.put_blocking(&lb.peer, &[0xA5; 32], SymAddr::heap(128))
            .expect("put");
        t.amo_post(
            &lb.peer,
            AmoPostOp::Add,
            AmoWidth::W64,
            3,
            SymAddr::heap(256),
        )
        .expect("posted amo");
        assert_eq!(t.raw().lane.dirty_list(), vec![index as u32]);
        assert_eq!(t.raw().lane.dirty_bits(index), DIRTY_RMA | DIRTY_AMO);
        let before = t.raw().lane.posted.get();
        t.quiet(&[&lb.peer]).expect("quiet");
        assert_eq!(
            t.raw().lane.posted.get() - before,
            2,
            "one RMA read and one atomic read"
        );
        assert!(t.raw().lane.dirty_list().is_empty());
        assert_eq!(t.raw().lane.dirty_bits(index), 0);
        let base = lb.heap.local_base() as usize;
        // SAFETY: inside the 64 KiB heap; volatile reads observe the writes.
        unsafe {
            assert_eq!(std::ptr::read_volatile((base + 128) as *const u8), 0xA5);
            assert_eq!(std::ptr::read_volatile((base + 256) as *const u64), 3);
        }
        let before = t.raw().lane.posted.get();
        t.quiet(&[&lb.peer]).expect("clean quiet");
        assert_eq!(
            t.raw().lane.posted.get(),
            before,
            "nothing dirty, nothing fenced"
        );
        // A get or a fetching AMO needs no fence.
        let mut buf = [0_u8; 8];
        t.get_blocking(&lb.peer, &mut buf, SymAddr::heap(0))
            .expect("get");
        t.amo_fetch(
            &lb.peer,
            FetchAmoOp::Add,
            AmoWidth::W64,
            0,
            SymAddr::heap(256),
        )
        .expect("fetch");
        assert!(t.raw().lane.dirty_list().is_empty());
        // fence = the full quiet here.
        t.put_blocking(&lb.peer, &[1; 8], SymAddr::heap(512))
            .expect("put");
        let before = t.raw().lane.posted.get();
        t.fence().expect("fence");
        assert_eq!(
            t.raw().lane.posted.get() - before,
            1,
            "fence posts the RMA read"
        );

        // Delivery complete marks nothing.
        let dc = loopback_with(config(DataProgress::Manual, QuietRequest::Auto), 64 * 1024)
            .expect("loopback");
        dc.transport
            .put_blocking(&dc.peer, &[1; 8], SymAddr::heap(0))
            .expect("put");
        assert!(dc.transport.raw().lane.dirty_list().is_empty());
    }

    /// A read fence whose drain-count wait fails must leave its peers
    /// dirty (#120): the fence took them off the dirty list, so if the
    /// error path does not put them back, a retried `quiet` sees
    /// `completed >= posted` and an empty list and returns `Ok` without
    /// fencing anything. The failure is the test-only
    /// `fail_next_fence_wait` flag (a real provider error is not
    /// injectable here: a fence read under a corrupted key is dropped by
    /// the tcp target with no origin-side error completion, so the wait
    /// would spin forever). The retried `quiet` must post the RMA read
    /// and the atomic read again and leave the dirty set clear.
    #[test]
    fn read_fence_wait_error_keeps_peers_dirty_for_the_retry() {
        let lb = loopback_with(
            config(DataProgress::Manual, QuietRequest::ReadFence),
            64 * 1024,
        )
        .expect("loopback");
        let t = &lb.transport;
        if !on_rxm(t) {
            return;
        }
        assert_eq!(t.quiet_mode(), QuietMode::ReadFence);
        let index = lb.peer.index as usize;
        t.put_blocking(&lb.peer, &[0x5A; 16], SymAddr::heap(128))
            .expect("put");
        t.amo_post(
            &lb.peer,
            AmoPostOp::Add,
            AmoWidth::W64,
            7,
            SymAddr::heap(256),
        )
        .expect("posted amo");
        assert_eq!(t.raw().lane.dirty_bits(index), DIRTY_RMA | DIRTY_AMO);

        t.raw().lane.fail_next_fence_wait.set(true);
        let before = t.raw().lane.posted.get();
        let failed = t.quiet(&[&lb.peer]);
        assert!(
            !t.raw().lane.fail_next_fence_wait.get(),
            "the fence wait ran"
        );
        assert!(failed.is_err(), "the injected fence-wait error surfaces");
        assert_eq!(
            t.raw().lane.posted.get() - before,
            2,
            "both fence reads were posted"
        );
        assert_eq!(
            t.raw().lane.dirty_list(),
            vec![index as u32],
            "a failed fence wait must re-mark the peer"
        );
        assert_eq!(t.raw().lane.dirty_bits(index), DIRTY_RMA | DIRTY_AMO);

        // The retry re-fences.
        let before = t.raw().lane.posted.get();
        t.quiet(&[&lb.peer]).expect("retried quiet");
        assert_eq!(
            t.raw().lane.posted.get() - before,
            2,
            "the retried quiet must post the RMA read and the atomic read again"
        );
        assert!(t.raw().lane.dirty_list().is_empty());
        assert_eq!(t.raw().lane.dirty_bits(index), 0);
        let base = lb.heap.local_base() as usize;
        // SAFETY: inside the 64 KiB heap; volatile reads observe the writes.
        unsafe {
            assert_eq!(std::ptr::read_volatile((base + 128) as *const u8), 0x5A);
            assert_eq!(std::ptr::read_volatile((base + 256) as *const u64), 7);
        }
    }

    /// `close_peers` hands a failed teardown completion back to
    /// `finalize` instead of printing it, marked to wait out the
    /// global-exit window (#117). The failure is the read-fence fault
    /// flag, as in the test above. It is an `Error::Internal`, the same
    /// variant `wait_posted` returns for a peer's CQ error completion
    /// on the delivery-complete path, so a decision made on
    /// `is_communication_failure` would write it at once. The returned
    /// value goes through the real `report_teardown_failures`, which
    /// must hold the line for the whole window.
    #[test]
    fn close_peers_returns_a_failed_completion_instead_of_printing_it() {
        let lb = loopback_with(
            config(DataProgress::Manual, QuietRequest::ReadFence),
            64 * 1024,
        )
        .expect("loopback");
        let t = &lb.transport;
        if !on_rxm(t) {
            return;
        }
        assert!(t.close_peers(Vec::new()).is_empty(), "nothing to complete");
        t.put_blocking(&lb.peer, &[0x5A; 16], SymAddr::heap(128))
            .expect("put");
        t.raw().lane.fail_next_fence_wait.set(true);
        let failures = t.close_peers(Vec::new());
        assert!(
            !t.raw().lane.fail_next_fence_wait.get(),
            "the fence wait ran"
        );
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(
            matches!(failures[0].error, Error::Internal(_)),
            "{:?}",
            failures[0].error
        );
        assert!(
            failures[0]
                .line
                .starts_with("openshmem: libfabric teardown completion failed: ")
                && failures[0].line.ends_with('\n'),
            "{:?}",
            failures[0].line
        );
        assert!(
            failures[0].defer,
            "a teardown completion failure must be deferred"
        );
        let window = std::time::Duration::from_millis(200);
        let start = std::time::Instant::now();
        let mut written = Vec::new();
        crate::init::report_teardown_failures(&failures, window, &mut |line| {
            written.push((start.elapsed(), line.to_owned()));
        });
        assert_eq!(written.len(), 1, "{written:?}");
        assert!(
            written[0].0 >= window,
            "{:?} was written after {:?}, before the {window:?} window",
            written[0].1,
            written[0].0
        );
    }

    /// `OPENSHMEM_RS_FI_PROGRESS=auto` on `tcp;ofi_rxm`: AUTO is granted
    /// and the self-test proves it (rxm runs a provider thread), so heap
    /// registration succeeds and records the verified grant.
    #[test]
    fn auto_progress_is_granted_and_verified_on_rxm() {
        let lb = loopback_with(config(DataProgress::Auto, QuietRequest::Auto), 64 * 1024)
            .expect("rxm grants and honours FI_PROGRESS_AUTO");
        if !on_rxm(&lb.transport) {
            return;
        }
        assert_eq!(lb.transport.raw().domain.data_progress(), Progress::Auto);
        assert!(lb.transport.auto_progress_verified());
        // SAFETY: the heap's first word; the self-test restored it to 0.
        let word = unsafe { std::ptr::read_volatile(lb.heap.local_base() as *const u64) };
        assert_eq!(word, 0, "the self-test leaves the heap zeroed");
    }

    /// The self-test has teeth on a provider that does NOT progress
    /// without calls: run against the default MANUAL rxm domain, the
    /// loopback write cannot land inside the window, and the check fails
    /// with the loud error (the write still completes afterwards, with
    /// progress, and the heap word is restored).
    #[test]
    fn auto_self_test_refuses_a_provider_that_does_not_progress() {
        let lb = loopback_with(config(DataProgress::Manual, QuietRequest::Auto), 64 * 1024)
            .expect("loopback");
        if !on_rxm(&lb.transport) {
            return;
        }
        let base = lb.heap.local_base() as *mut u8;
        match lb.transport.verify_auto_progress(base) {
            Err(Error::Internal(message)) => {
                assert!(
                    message.contains("granted FI_PROGRESS_AUTO but did not progress"),
                    "{message}"
                );
            }
            other => panic!("a MANUAL provider must fail the self-test, got {other:?}"),
        }
        // SAFETY: the heap's first word.
        assert_eq!(unsafe { std::ptr::read_volatile(base.cast::<u64>()) }, 0);
    }

    /// The self-test's observation window against a raw libfabric-rs
    /// stack of `provider` with `progress` hinted and GRANTED: a loopback
    /// write of the pattern into a registered word, then the window.
    /// `None` = no such provider/grant here (the caller skips loudly).
    fn raw_self_test_window(provider: &str, progress: Progress) -> Option<Option<Duration>> {
        let hints = Hints::new()
            .caps(FI_MSG | FI_RMA)
            .provider(provider)
            .data_progress(progress);
        let list = FabricInfo::get_with_hints(&hints).ok()?;
        let info = list
            .iter()
            .find(|i| i.provider() == provider && i.data_progress() == progress)?;
        let fabric = Fabric::new(&info).expect("fi_fabric");
        let domain = Domain::new(&fabric, &info).expect("fi_domain");
        let av = Av::new(&domain, &AvAttr::new()).expect("av");
        let tx = Cq::new(&domain, &CqAttr::new(CqFormat::Tagged)).expect("tx cq");
        let rx = Cq::new(&domain, &CqAttr::new(CqFormat::Tagged)).expect("rx cq");
        let ep = domain.endpoint(&info, &av, &tx, &rx).expect("endpoint");
        let me = av
            .insert(&ep.getname().expect("name"))
            .expect("self address");
        let target = Box::new(0_u64);
        // SAFETY: the boxed word, alive (and registered) until the end.
        let bytes = unsafe { std::slice::from_raw_parts((&raw const *target).cast::<u8>(), 8) };
        let mr = domain
            .mr_regattr(
                bytes,
                &MrAttr::new(
                    MrAccess::READ
                        | MrAccess::WRITE
                        | MrAccess::REMOTE_READ
                        | MrAccess::REMOTE_WRITE,
                )
                .requested_key(HEAP_MR_KEY),
            )
            .expect("mr");
        let pattern = AUTO_SELF_TEST_PATTERN.to_ne_bytes();
        loop {
            // SAFETY: `pattern` and the target outlive the completion
            // drained below; the address and key are this endpoint's own.
            match unsafe { ep.write(&pattern, me, 0, mr.key(), std::ptr::null_mut()) } {
                Ok(()) => break,
                Err(error) if error.0 == -FI_EAGAIN => std::thread::yield_now(),
                Err(error) => panic!("fi_write: {error}"),
            }
        }
        // SAFETY: the registered boxed word.
        let landed = unsafe { self_test_window(&raw const *target) };
        // Drain the completion (with progress) before anything drops.
        let deadline = Instant::now() + Duration::from_secs(10);
        'drain: loop {
            for cq in [&tx, &rx] {
                if let Ok(Some(_)) = cq.read_tagged() {
                    break 'drain;
                }
            }
            assert!(Instant::now() < deadline, "the write never completed");
            std::thread::yield_now();
        }
        drop(mr);
        Some(landed)
    }

    /// Why the self-test exists (probe S1): plain `tcp` RDM GRANTS
    /// `FI_PROGRESS_AUTO` but never progresses without calls, so its
    /// loopback write cannot land inside the window. Plain `tcp` must be
    /// probed in a FRESH process: libfabric reads `FI_PROVIDER` once, at
    /// its first `fi_getinfo`, and registers only the providers that
    /// variable names. A parent (or the user's environment) that exported
    /// `FI_PROVIDER=tcp;ofi_rxm` filters plain `tcp` out for the rest of
    /// the process. `FiTransport` does not set the variable; the child
    /// still removes it so the probe does not inherit a user filter.
    /// This test re-runs the test binary on [`plain_tcp_window_child`]
    /// alone and checks its verdict.
    #[test]
    fn self_test_window_fails_on_plain_tcps_granted_auto() {
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
                "transport::libfabric::tests::plain_tcp_window_child",
            ])
            .env_remove("FI_PROVIDER")
            .env(PLAIN_TCP_CHILD_ENV, "1")
            .output()
            .expect("spawn the plain-tcp child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("plain-tcp-window: did not land"),
            "plain tcp child failed or did not run:\n{stdout}\n{stderr}"
        );
    }

    /// The child process of the test above (ignored, and a no-op unless
    /// that test spawned it).
    const PLAIN_TCP_CHILD_ENV: &str = "OPENSHMEM_RS_TEST_PLAIN_TCP_CHILD";

    #[test]
    #[ignore = "spawned in a fresh process by self_test_window_fails_on_plain_tcps_granted_auto"]
    fn plain_tcp_window_child() {
        if std::env::var_os(PLAIN_TCP_CHILD_ENV).is_none() {
            return;
        }
        let landed = raw_self_test_window("tcp", Progress::Auto)
            .expect("plain tcp RDM granting FI_PROGRESS_AUTO (libfabric 1.22.0 offers it)");
        assert_eq!(
            landed, None,
            "plain tcp's granted AUTO landed the write without calls"
        );
        println!("plain-tcp-window: did not land");
    }

    /// The window discriminates on real providers: `tcp;ofi_rxm` with
    /// AUTO lands the write (rxm's provider thread), MANUAL rxm does not.
    #[test]
    fn self_test_window_discriminates_rxm_auto_from_manual() {
        let auto = raw_self_test_window(DEFAULT_PROVIDER, Progress::Auto)
            .expect("rxm grants FI_PROGRESS_AUTO");
        assert!(auto.is_some(), "rxm AUTO did not land the write");
        let manual = raw_self_test_window(DEFAULT_PROVIDER, Progress::Manual)
            .expect("rxm grants FI_PROGRESS_MANUAL");
        assert_eq!(manual, None, "rxm MANUAL landed without calls");
    }

    /// The default provider must be selected without mutating the process
    /// environment. FUNNELED allows other threads during init; those may
    /// call `getenv`, so `setenv("FI_PROVIDER")` is unsound. A child with
    /// the variable removed builds a transport, still negotiates
    /// `tcp;ofi_rxm`, and leaves the variable unset. Restoring the
    /// `set_var` fails the unset check.
    #[test]
    fn default_provider_does_not_set_fi_provider() {
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
                "transport::libfabric::tests::default_provider_env_child",
            ])
            .env_remove("FI_PROVIDER")
            .env(DEFAULT_PROVIDER_ENV, "1")
            .output()
            .expect("spawn the default-provider child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success()
                && stdout.contains(&format!(
                    "default-provider-env: unset provider={DEFAULT_PROVIDER}"
                )),
            "default-provider child failed or did not run:\n{stdout}\n{stderr}"
        );
    }

    const DEFAULT_PROVIDER_ENV: &str = "OPENSHMEM_RS_TEST_DEFAULT_PROVIDER_ENV";

    #[test]
    #[ignore = "spawned in a fresh process by default_provider_does_not_set_fi_provider"]
    fn default_provider_env_child() {
        if std::env::var_os(DEFAULT_PROVIDER_ENV).is_none() {
            return;
        }
        assert!(
            std::env::var_os("FI_PROVIDER").is_none(),
            "the child must start with FI_PROVIDER unset"
        );
        let lb = loopback_with(config(DataProgress::Manual, QuietRequest::Auto), 4096)
            .expect("loopback on the default provider");
        assert_eq!(lb.transport.provider(), DEFAULT_PROVIDER);
        assert!(
            std::env::var_os("FI_PROVIDER").is_none(),
            "init set FI_PROVIDER; the default must be a fi_getinfo hint, not setenv"
        );
        println!(
            "default-provider-env: unset provider={}",
            lb.transport.provider()
        );
    }

    /// An explicit `FI_PROVIDER` must still win, and must not be rewritten.
    /// `sockets` has no RMA+atomics record here, so init fails — the same
    /// outcome as leaving the variable to filter `fi_getinfo`. A mutant
    /// that ignores the variable and hints `tcp;ofi_rxm` anyway succeeds
    /// on that provider and fails this test. A mutant that `set_var`s the
    /// default over the user's value fails the env check.
    #[test]
    fn explicit_fi_provider_is_not_overwritten() {
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
                "transport::libfabric::tests::explicit_fi_provider_child",
            ])
            .env("FI_PROVIDER", "sockets")
            .env(EXPLICIT_PROVIDER_ENV, "1")
            .output()
            .expect("spawn the explicit-provider child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("explicit-fi-provider: not overwritten"),
            "explicit-provider child failed or did not run:\n{stdout}\n{stderr}"
        );
    }

    const EXPLICIT_PROVIDER_ENV: &str = "OPENSHMEM_RS_TEST_EXPLICIT_FI_PROVIDER";

    #[test]
    #[ignore = "spawned in a fresh process by explicit_fi_provider_is_not_overwritten"]
    fn explicit_fi_provider_child() {
        if std::env::var_os(EXPLICIT_PROVIDER_ENV).is_none() {
            return;
        }
        assert_eq!(
            std::env::var("FI_PROVIDER").ok().as_deref(),
            Some("sockets"),
            "the child must start with the user's FI_PROVIDER"
        );
        if let Ok(lb) = loopback_with(config(DataProgress::Manual, QuietRequest::Auto), 4096) {
            assert_ne!(
                lb.transport.provider(),
                DEFAULT_PROVIDER,
                "FI_PROVIDER=sockets must not be replaced by the default provider"
            );
        }
        assert_eq!(
            std::env::var("FI_PROVIDER").ok().as_deref(),
            Some("sockets"),
            "init rewrote FI_PROVIDER"
        );
        println!("explicit-fi-provider: not overwritten");
    }

    /// The `progress-thread` build on libfabric: with the thread running
    /// over the RX counter's `ProgressHandle`, a loopback write lands in
    /// this PE's heap while THIS thread makes no libfabric call (the same
    /// window the MANUAL control above fails). Then the thread stops and
    /// the write's completion is drained by `quiet`.
    #[cfg(feature = "progress-thread")]
    #[test]
    fn progress_thread_lands_a_write_without_owner_calls() {
        let lb = loopback_with(config(DataProgress::Manual, QuietRequest::Auto), 64 * 1024)
            .expect("loopback");
        let source = lb
            .transport
            .progress_source()
            .expect("FI_THREAD_SAFE grant")
            .expect("manual progress: the thread is needed");
        let mut thread = crate::progress::ProgressThread::spawn(source, Duration::from_micros(100))
            .expect("spawn");
        let pattern = AUTO_SELF_TEST_PATTERN;
        // SAFETY: `pattern` outlives the quiet below.
        unsafe {
            lb.transport.put_nbi(
                &lb.peer,
                std::ptr::from_ref(&pattern).cast(),
                8,
                SymAddr::heap(4096),
            )
        }
        .expect("post");
        let word = (lb.heap.local_base() as usize + 4096) as *const u64;
        // SAFETY: inside the live heap.
        let landed = unsafe { self_test_window(word) };
        thread.stop();
        lb.transport.quiet(&[&lb.peer]).expect("quiet");
        assert!(
            landed.is_some(),
            "the progress thread did not land the write within {AUTO_SELF_TEST_BUDGET:?}"
        );
    }

    /// At MULTIPLE the progress thread enters only `Sync` handles: its
    /// source is the `SafeDomain` stack's own default RX counter
    /// (`SafeCntr`), not a raw `ProgressHandle`, and it lands a loopback
    /// write while this thread makes no libfabric call.
    #[cfg(feature = "progress-thread")]
    #[test]
    fn progress_thread_at_multiple_runs_on_the_safe_counter() {
        let mut cfg = config(DataProgress::Manual, QuietRequest::Auto);
        cfg.requested = crate::thread::ThreadLevel::Multiple;
        let lb = loopback_with(cfg, 64 * 1024).expect("loopback");
        if !on_rxm(&lb.transport) {
            return;
        }
        assert!(lb.transport.uses_safe_domain());
        assert!(
            lb.transport.progress_handle().is_none(),
            "no raw ProgressHandle"
        );
        let source = lb
            .transport
            .progress_source()
            .expect("FI_THREAD_SAFE grant")
            .expect("manual progress: the thread is needed");
        assert!(matches!(source, FiProgress::Safe(_)), "the Sync SafeCntr");
        let mut thread = crate::progress::ProgressThread::spawn(source, Duration::from_micros(100))
            .expect("spawn");
        let pattern = AUTO_SELF_TEST_PATTERN;
        // SAFETY: `pattern` outlives the quiet below.
        unsafe {
            lb.transport.put_nbi(
                &lb.peer,
                std::ptr::from_ref(&pattern).cast(),
                8,
                SymAddr::heap(4096),
            )
        }
        .expect("post");
        let word = (lb.heap.local_base() as usize + 4096) as *const u64;
        // SAFETY: inside the live heap.
        let landed = unsafe { self_test_window(word) };
        thread.stop();
        lb.transport.quiet(&[&lb.peer]).expect("quiet");
        assert!(
            landed.is_some(),
            "the progress thread did not land the write within {AUTO_SELF_TEST_BUDGET:?}"
        );
    }

    /// The loopback PE's own records, as `crate::init` hands contexts
    /// their peer directory (PE 0 = this process).
    fn self_directory(lb: &Loopback) -> Arc<[PeerRecord]> {
        Arc::from(vec![PeerRecord {
            address: lb.transport.packed_address().expect("blob").to_vec(),
            heap_descriptor: lb.heap.packed_descriptor().to_vec(),
            heap_base: lb.heap.local_base(),
            data: None,
        }])
    }

    fn heap_u64(lb: &Loopback, offset: usize) -> u64 {
        // SAFETY: callers pass offsets inside the live 64 KiB heap; the
        // volatile read observes a completed remote write.
        unsafe { std::ptr::read_volatile((lb.heap.local_base() as usize + offset) as *const u64) }
    }

    /// Acceptance (#144): a context is its own lane on the shared domain.
    /// Every RMA and AMO kind on a context reaches the (loopback) target
    /// with the right values; the context's posted count and TX counter
    /// account for them while the DEFAULT lane's posted count does not
    /// move; the context addresses the peer with the `fi_addr_t` of the
    /// one init-time `fi_av_insert` (no second insert); a PE outside the
    /// directory is `Usage`; destroy succeeds.
    ///
    /// Does not show the scoping under a slow target (single process: the
    /// DVM tests do).
    #[test]
    fn loopback_ctx_is_its_own_lane_on_the_shared_domain() {
        let lb = loopback(64 * 1024);
        let t = &lb.transport;
        let ctx = t
            .ctx_create(CtxThreading::Single, self_directory(&lb))
            .expect("ctx_create");
        assert_eq!(ctx.connected_peers(), 0, "no peer is touched at create");
        let default_before = t.raw().lane.posted.get();

        t.ctx_put_blocking(&ctx, 0, &7_u64.to_ne_bytes(), SymAddr::heap(0))
            .expect("ctx put");
        assert_eq!(ctx.connected_peers(), 1);
        assert_eq!(
            ctx.raw().peers[0].get().expect("resolved").fi_addr,
            lb.peer.fi_addr,
            "the context reuses the init-time AV entry"
        );
        let mut word = [0_u8; 8];
        t.ctx_get_blocking(&ctx, 0, &mut word, SymAddr::heap(0))
            .expect("ctx get");
        assert_eq!(u64::from_ne_bytes(word), 7);
        let source = 0x1122_3344_5566_7788_u64;
        let mut sink = 0_u64;
        // SAFETY: `source`/`sink` outlive the ctx_quiet below.
        unsafe {
            t.ctx_put_nbi(
                &ctx,
                0,
                std::ptr::from_ref(&source).cast(),
                8,
                SymAddr::heap(64),
            )
            .expect("ctx put_nbi");
        }
        t.ctx_quiet(&ctx).expect("ctx quiet after nbi put");
        // SAFETY: as above.
        unsafe {
            t.ctx_get_nbi(
                &ctx,
                0,
                std::ptr::from_mut(&mut sink).cast(),
                8,
                SymAddr::heap(64),
            )
            .expect("ctx get_nbi");
        }
        t.ctx_quiet(&ctx).expect("ctx quiet after nbi get");
        assert_eq!(std::hint::black_box(sink), source);
        assert_eq!(heap_u64(&lb, 64), source);

        t.ctx_amo(&ctx, 0, AmoOp::Add, AmoWidth::W64, 5, SymAddr::heap(128))
            .expect("ctx amo");
        t.ctx_amo_post(
            &ctx,
            0,
            AmoPostOp::Add,
            AmoWidth::W64,
            6,
            SymAddr::heap(128),
        )
        .expect("ctx posted amo");
        t.ctx_quiet(&ctx).expect("ctx quiet after posted amo");
        let fetched = t
            .ctx_amo_fetch(
                &ctx,
                0,
                FetchAmoOp::Add,
                AmoWidth::W64,
                1,
                SymAddr::heap(128),
            )
            .expect("ctx fetch");
        assert_eq!(fetched, 11);
        let old = t
            .ctx_amo_cswap(&ctx, 0, AmoWidth::W64, 12, 99, SymAddr::heap(128))
            .expect("ctx cswap");
        assert_eq!(old, 12);
        t.ctx_fence(&ctx).expect("ctx fence");
        assert_eq!(heap_u64(&lb, 128), 99);

        let posted = ctx.raw().lane.posted.get();
        assert!(posted >= 8, "eight data operations posted on the context");
        assert_eq!(
            ctx.raw().lane.tx_cntr.read(),
            posted,
            "the context's TX counter counts every RMA and AMO it initiated"
        );
        assert_eq!(
            t.raw().lane.posted.get(),
            default_before,
            "no context operation is posted on, or waited for on, the default lane"
        );
        assert!(matches!(
            t.ctx_put_blocking(&ctx, 1, &[0; 8], SymAddr::heap(0)),
            Err(Error::Usage(_))
        ));
        t.ctx_destroy(ctx).expect("ctx_destroy");
        // The default context still works after a context's endpoint closed.
        t.put_blocking(&lb.peer, &[3; 8], SymAddr::heap(256))
            .expect("default put after destroy");
        t.quiet(&[&lb.peer]).expect("default quiet after destroy");
    }

    /// How many contexts [`many_contexts_child`] opens: past the 48 that a
    /// wait object per counter allowed on 1.22.0 `tcp;ofi_rxm` (#176), and
    /// the >= 64 the issue asks for.
    const MANY_CONTEXTS: usize = 64;

    /// The marker that makes [`many_contexts_child`] run.
    const MANY_CONTEXTS_CHILD_ENV: &str = "OPENSHMEM_RS_TEST_MANY_CONTEXTS_CHILD";

    /// #176: no counter carries a wait object, and so many contexts can be
    /// created and used at once. Runs [`many_contexts_child`] in a fresh
    /// process with `FI_OFI_RXM_MSG_RX_SIZE=16`.
    ///
    /// Why the child: on 1.22.0 each rxm endpoint preposts
    /// `RXM_MSG_SRX_SIZE` = 4096 receive buffers of 16 KiB on its own MSG
    /// SRX at `fi_enable` (`prov/rxm/src/rxm_cq.c:1782-1800`,
    /// `rxm.h:195-196`, `rxm_init.c:55,197-198`), about 135 MB of touched
    /// memory per context (measured on Beast), so 64 contexts at the
    /// defaults would need about 9 GB in a unit test. libfabric reads that
    /// size from its environment once per process, so it is set on a
    /// child. The knob does not touch the wait-fd path: with it set, main
    /// still fails a create with `-FI_EINVAL` (PR body).
    #[test]
    fn loopback_many_contexts_are_created_and_used() {
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
                "transport::libfabric::tests::many_contexts_child",
            ])
            .env_remove("FI_PROVIDER")
            .env("FI_OFI_RXM_MSG_RX_SIZE", "16")
            .env(MANY_CONTEXTS_CHILD_ENV, "1")
            .output()
            .expect("spawn the many-contexts child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success()
                && stdout.contains(&format!(
                    "many-contexts: {MANY_CONTEXTS} created and used, no wait objects"
                )),
            "many-contexts child failed or did not run:\n{stdout}\n{stderr}"
        );
    }

    /// The child of [`loopback_many_contexts_are_created_and_used`]
    /// (ignored, and a no-op unless that test spawned it).
    ///
    /// - [`MANY_CONTEXTS`] contexts are live at once, and each one's first
    ///   touch (rxm's lazy connection to the default endpoint), a posted
    ///   add, an nbi put and its quiet all succeed; the values land. With
    ///   `FI_WAIT_UNSPEC` counters (main) a create fails with
    ///   `-FI_EINVAL` at `fi_enable` (`ofi_wait_get_fid_fds`,
    ///   `prov/util/src/util_wait.c:826-833`): the 50th here, the 49th
    ///   per PE under prterun.
    /// - Then every counter the backend opened (default TX and RX, each
    ///   context's TX and RX) refuses `fi_cntr_wait` with `-FI_ENOSYS`,
    ///   the `FI_WAIT_NONE` ops table's `fi_no_cntr_wait`
    ///   (`prov/util/src/util_cntr.c:196-205`, `src/enosys.c:503-506`).
    ///   A counter with a wait object returns at once for threshold 0
    ///   instead. Checked after the contexts, so each half fails on its
    ///   own mutant.
    ///
    /// Does not show the limit at np > 1 (single process: the DVM test
    /// `dvm_ctx_many_contexts_created_and_used` does), nor that the
    /// progress thread still progresses through the default RX counter
    /// (the `progress-thread` DVM rows and `progress_matrix.sh` do).
    #[test]
    #[ignore = "spawned in a fresh process by loopback_many_contexts_are_created_and_used"]
    fn many_contexts_child() {
        if std::env::var_os(MANY_CONTEXTS_CHILD_ENV).is_none() {
            return;
        }
        const ENOSYS: i32 = 38; // FI_ENOSYS == ENOSYS on Linux
        let lb = loopback(64 * 1024);
        let t = &lb.transport;
        let mut contexts = Vec::with_capacity(MANY_CONTEXTS);
        for i in 0..MANY_CONTEXTS {
            let ctx = t
                .ctx_create(CtxThreading::Single, self_directory(&lb))
                .unwrap_or_else(|e| panic!("ctx_create #{} of {MANY_CONTEXTS}: {e}", i + 1));
            contexts.push(ctx);
        }
        let words: Vec<u64> = (0..MANY_CONTEXTS as u64)
            .map(|i| 0xC0DE_0000_0000_0000 | i)
            .collect();
        for (i, ctx) in contexts.iter().enumerate() {
            t.ctx_amo_post(ctx, 0, AmoPostOp::Add, AmoWidth::W64, 1, SymAddr::heap(0))
                .unwrap_or_else(|e| panic!("first touch (posted add) on context #{}: {e}", i + 1));
            // SAFETY: `words` outlives the ctx_quiet below.
            unsafe {
                t.ctx_put_nbi(
                    ctx,
                    0,
                    std::ptr::from_ref(&words[i]).cast(),
                    8,
                    SymAddr::heap(8 * (i + 1)),
                )
            }
            .unwrap_or_else(|e| panic!("nbi put on context #{}: {e}", i + 1));
            t.ctx_quiet(ctx)
                .unwrap_or_else(|e| panic!("quiet on context #{}: {e}", i + 1));
        }
        assert_eq!(
            heap_u64(&lb, 0),
            MANY_CONTEXTS as u64,
            "one add per context"
        );
        for (i, word) in words.iter().enumerate() {
            assert_eq!(
                heap_u64(&lb, 8 * (i + 1)),
                *word,
                "context #{}'s put",
                i + 1
            );
        }

        let refuses_wait = |cntr: &Cntr<'_>, what: &str| {
            assert_eq!(
                cntr.wait(0, 0),
                Err(FiError(-ENOSYS)),
                "{what}: fi_cntr_wait must be refused (FI_WAIT_NONE counter)"
            );
        };
        refuses_wait(&t.raw().lane.tx_cntr, "default TX counter");
        refuses_wait(t.raw().rx_cntr, "default RX counter");
        for ctx in &contexts {
            refuses_wait(&ctx.raw().lane.tx_cntr, "context TX counter");
            refuses_wait(&ctx.raw().rx_cntr, "context RX counter");
        }

        for ctx in contexts {
            t.ctx_destroy(ctx).expect("ctx_destroy");
        }
        t.put_blocking(&lb.peer, &[3; 8], SymAddr::heap(0))
            .expect("default put after the destroys");
        t.quiet(&[&lb.peer])
            .expect("default quiet after the destroys");
        println!("many-contexts: {MANY_CONTEXTS} created and used, no wait objects");
    }

    /// Acceptance (#144): under `OPENSHMEM_RS_FI_QUIET=read-fence`, a
    /// quiet fences only its own context's dirty peers on its own
    /// endpoint: post on B, quiet A, and B's peer is still dirty (and B
    /// posted nothing). The default context and the contexts do not
    /// clean each other either way; each quiet posts exactly its own
    /// fence read.
    ///
    /// Does not show that the fence read orders after the writes on the
    /// wire (the loopback target is local; `FI_ORDER_RMA_RAW` is the
    /// provider's).
    #[test]
    fn loopback_read_fence_cleans_only_the_quieted_context() {
        let lb = loopback_with(
            config(DataProgress::Manual, QuietRequest::ReadFence),
            64 * 1024,
        )
        .expect("loopback");
        let t = &lb.transport;
        assert_eq!(t.raw().lane.quiet, QuietMode::ReadFence);
        let a = t
            .ctx_create(CtxThreading::Single, self_directory(&lb))
            .expect("A");
        let b = t
            .ctx_create(CtxThreading::Serialized, self_directory(&lb))
            .expect("B");
        assert_eq!(
            a.raw().lane.quiet,
            QuietMode::ReadFence,
            "the mode is per endpoint, unchanged"
        );

        // Post on B: only B's peer is dirty.
        t.ctx_put_blocking(&b, 0, &[0xB; 8], SymAddr::heap(0))
            .expect("put on B");
        assert_eq!(b.raw().lane.dirty_list(), vec![0]);
        assert_eq!(b.raw().lane.dirty_bits(0), DIRTY_RMA);
        assert!(a.raw().lane.dirty_list().is_empty());
        assert!(t.raw().lane.dirty_list().is_empty());

        // Quiet A (A clean): no fence read anywhere; B still dirty.
        let (a_before, b_before) = (a.raw().lane.posted.get(), b.raw().lane.posted.get());
        t.ctx_quiet(&a).expect("quiet A");
        assert_eq!(
            a.raw().lane.posted.get(),
            a_before,
            "A had nothing to fence"
        );
        assert_eq!(
            b.raw().lane.posted.get(),
            b_before,
            "quiet A posted nothing on B"
        );
        assert_eq!(b.raw().lane.dirty_list(), vec![0], "B's peer still dirty");
        assert_eq!(b.raw().lane.dirty_bits(0), DIRTY_RMA);

        // Dirty A and the default too; quiet A fences A's peer only.
        t.ctx_amo_post(&a, 0, AmoPostOp::Add, AmoWidth::W64, 1, SymAddr::heap(64))
            .expect("posted amo on A");
        t.put_blocking(&lb.peer, &[0xD; 8], SymAddr::heap(128))
            .expect("default put");
        let index = lb.peer.index as usize;
        assert_eq!(t.raw().lane.dirty_bits(index), DIRTY_RMA);
        let (a_before, b_before, d_before) = (
            a.raw().lane.posted.get(),
            b.raw().lane.posted.get(),
            t.raw().lane.posted.get(),
        );
        t.ctx_quiet(&a).expect("quiet A");
        assert_eq!(
            a.raw().lane.posted.get() - a_before,
            1,
            "A's one atomic fence read"
        );
        assert!(a.raw().lane.dirty_list().is_empty());
        assert_eq!(b.raw().lane.posted.get(), b_before);
        assert_eq!(b.raw().lane.dirty_list(), vec![0], "B's peer still dirty");
        assert_eq!(
            t.raw().lane.posted.get(),
            d_before,
            "no fence on the default lane"
        );
        assert_eq!(
            t.raw().lane.dirty_bits(index),
            DIRTY_RMA,
            "default still dirty"
        );

        // The default quiet fences the default's peer only.
        let b_before = b.raw().lane.posted.get();
        t.quiet(&[&lb.peer]).expect("default quiet");
        assert_eq!(
            t.raw().lane.posted.get() - d_before,
            1,
            "the default's RMA fence read"
        );
        assert!(t.raw().lane.dirty_list().is_empty());
        assert_eq!(b.raw().lane.posted.get(), b_before);
        assert_eq!(b.raw().lane.dirty_list(), vec![0], "B's peer still dirty");

        // B's own fence (ctx_fence = completion) cleans B.
        t.ctx_fence(&b).expect("fence B");
        assert_eq!(
            b.raw().lane.posted.get() - b_before,
            1,
            "B's RMA fence read"
        );
        assert!(b.raw().lane.dirty_list().is_empty());
        assert_eq!(heap_u64(&lb, 0), u64::from_ne_bytes([0xB; 8]));
        assert_eq!(heap_u64(&lb, 64), 1);
        t.ctx_destroy(a).expect("destroy A");
        t.ctx_destroy(b).expect("destroy B");
    }

    /// A context's first touch re-checks the peer's records like
    /// `create_endpoint` did and fails loudly (recoverable `Internal`,
    /// nothing posted) on a malformed blob or on a name the shared AV was
    /// never given (a context never inserts an address of its own).
    #[test]
    fn ctx_first_touch_rejects_bad_records_without_posting() {
        let lb = loopback(64 * 1024);
        let t = &lb.transport;
        let good = self_directory(&lb);
        let mut truncated = good[0].clone();
        truncated.address.truncate(8);
        let mut unknown = good[0].clone();
        // Flip a byte of the provider name (the length prefix and the
        // trailing key/base stay valid): the name is not in the AV.
        unknown.address[4] ^= 0xFF;
        for (label, record) in [("truncated", truncated), ("unknown name", unknown)] {
            let ctx = t
                .ctx_create(CtxThreading::Single, Arc::from(vec![record]))
                .expect("create");
            let error = t
                .ctx_put_blocking(&ctx, 0, &[1; 8], SymAddr::heap(0))
                .expect_err(label);
            assert!(matches!(error, Error::Internal(_)), "{label}: {error:?}");
            assert_eq!(ctx.raw().lane.posted.get(), 0, "{label}: nothing posted");
            assert_eq!(ctx.connected_peers(), 0, "{label}: nothing cached");
            t.ctx_destroy(ctx).expect("destroy");
        }
    }

    /// Slice 21 acceptance (libfabric): two contexts do not share their
    /// nbi bookkeeping (the posted / drained counts the nbi bound reads,
    /// libfabric's counterpart of UCX's `nbi_released`). Puts posted on
    /// A grow A's posted and outstanding counts only; B's quiet and the
    /// default quiet leave A's outstanding count alone (they never drain
    /// A's CQs); A's own quiet drains it to zero. Run over two
    /// [`OneThread`] contexts (`ctx_create`) and over two
    /// [`crate::transport::state::Shareable`] lanes (`AtomicU64` counts,
    /// mutex-guarded inbox and fence tables) opened on the same domain.
    ///
    /// What it does not show: two threads on one shareable lane (slice
    /// 26 adds the `SafeDomain` handles that must come first).
    #[test]
    fn two_contexts_do_not_share_nbi_outstanding() {
        use crate::transport::state::Shareable;
        let lb = loopback(64 * 1024);
        let t = &lb.transport;
        let words: Vec<u64> = (0..6).map(|i| 0xF00D_0000 + i).collect();

        // OneThread contexts, through the trait.
        let a = t
            .ctx_create(CtxThreading::Single, self_directory(&lb))
            .expect("A");
        let b = t
            .ctx_create(CtxThreading::Serialized, self_directory(&lb))
            .expect("B");
        for (i, word) in words.iter().enumerate() {
            // SAFETY: `words` outlives A's quiet below.
            unsafe {
                t.ctx_put_nbi(
                    &a,
                    0,
                    std::ptr::from_ref(word).cast(),
                    8,
                    SymAddr::heap(i * 8),
                )
            }
            .expect("A nbi put");
        }
        assert_eq!(a.raw().lane.posted.get(), 6, "A counts its own posts");
        assert_eq!(b.raw().lane.posted.get(), 0, "B does not see A's posts");
        t.ctx_quiet(&b).expect("quiet B");
        t.quiet(&[&lb.peer]).expect("default quiet");
        assert_eq!(b.raw().lane.outstanding(), 0);
        assert_eq!(
            a.raw().lane.posted.get(),
            6,
            "other quiets do not touch A's ledger"
        );
        t.ctx_quiet(&a).expect("quiet A");
        assert_eq!(a.raw().lane.outstanding(), 0, "A's quiet drains A");
        for (i, word) in words.iter().enumerate() {
            assert_eq!(heap_u64(&lb, i * 8), *word);
        }
        t.ctx_destroy(a).expect("destroy A");
        t.ctx_destroy(b).expect("destroy B");

        // Shareable lanes over the same generic code.
        let rounds = t.raw().ctx_rounds();
        let (sa, sa_rx) = t
            .raw()
            .open_lane::<Shareable>(&t.info, 1)
            .expect("shareable A");
        let (sb, sb_rx) = t
            .raw()
            .open_lane::<Shareable>(&t.info, 1)
            .expect("shareable B");
        for (i, word) in words.iter().enumerate() {
            // SAFETY: as above.
            unsafe {
                sa.put_nbi(
                    &rounds,
                    &lb.peer,
                    std::ptr::from_ref(word).cast(),
                    8,
                    SymAddr::heap(512 + i * 8),
                )
            }
            .expect("shareable A nbi put");
        }
        assert_eq!(sa.posted.get(), 6);
        assert_eq!(sb.posted.get(), 0);
        sb.complete_remote(&rounds).expect("quiet shareable B");
        assert_eq!(sa.posted.get(), 6);
        sa.complete_remote(&rounds).expect("quiet shareable A");
        assert_eq!(sa.outstanding(), 0);
        assert_eq!(sb.outstanding(), 0);
        for (i, word) in words.iter().enumerate() {
            assert_eq!(heap_u64(&lb, 512 + i * 8), *word);
        }
        drop((sa, sa_rx));
        drop((sb, sb_rx));
    }

    /// The shareable state model over the libfabric data path and the
    /// read fence, on one thread: a [`crate::transport::state::Shareable`]
    /// lane (mutex-guarded fence tables and completion inbox, atomic
    /// counts) runs put, get, posted and fetching AMOs and cswap with the
    /// values checked; under `read-fence` its quiet posts exactly one
    /// fence read per marked kind and cleans its table; an injected
    /// fence-wait failure re-marks the peer (#120) and a retry fences it.
    /// Every wait loop reached its no-table-lock check (each would have
    /// panicked had the table mutex been held: `state::tests`).
    #[test]
    fn shareable_lane_runs_the_data_path_and_read_fence() {
        use crate::transport::state::{Shareable, wait_checks};
        let lb = loopback_with(
            config(DataProgress::Manual, QuietRequest::ReadFence),
            64 * 1024,
        )
        .expect("loopback");
        let t = &lb.transport;
        let rounds = t.raw().ctx_rounds();
        let (lane, rx) = t
            .raw()
            .open_lane::<Shareable>(&t.info, 1)
            .expect("shareable lane");
        let peer = FiPeerEndpoint {
            index: 0,
            ..lb.peer
        };
        lane.fence.with(|tables| {
            tables.peers[0] = FencePeer {
                fi_addr: peer.fi_addr,
                key: peer.key,
            };
        });
        let checks = wait_checks();
        lane.put_blocking(&rounds, &peer, &[0x3C; 8], SymAddr::heap(0))
            .expect("put");
        let mut back = [0_u8; 8];
        lane.get_blocking(&rounds, &peer, &mut back, SymAddr::heap(0))
            .expect("get");
        assert_eq!(back, [0x3C; 8]);
        lane.amo_post(
            &rounds,
            &peer,
            AmoPostOp::Add,
            AmoWidth::W64,
            4,
            SymAddr::heap(64),
        )
        .expect("posted add");
        assert_eq!(lane.dirty_list(), vec![0]);
        assert_eq!(lane.dirty_bits(0), DIRTY_RMA | DIRTY_AMO);

        // An injected fence-wait failure re-marks; the retry fences.
        lane.fail_next_fence_wait.set(true);
        let before = lane.posted.get();
        assert!(lane.complete_remote(&rounds).is_err());
        assert_eq!(lane.posted.get() - before, 2, "both fence reads posted");
        assert_eq!(lane.dirty_list(), vec![0], "the failure re-marked the peer");
        assert_eq!(lane.dirty_bits(0), DIRTY_RMA | DIRTY_AMO);
        let before = lane.posted.get();
        lane.complete_remote(&rounds).expect("retried quiet");
        assert_eq!(lane.posted.get() - before, 2);
        assert!(lane.dirty_list().is_empty());

        assert_eq!(
            lane.amo_fetch(
                &rounds,
                &peer,
                FetchAmoOp::Add,
                AmoWidth::W64,
                1,
                SymAddr::heap(64)
            )
            .expect("fetch-add"),
            4
        );
        assert_eq!(
            lane.amo_cswap(&rounds, &peer, AmoWidth::W64, 5, 77, SymAddr::heap(64))
                .expect("cswap"),
            5
        );
        lane.complete_remote(&rounds).expect("quiet");
        assert_eq!(heap_u64(&lb, 64), 77);
        assert_eq!(heap_u64(&lb, 0), u64::from_ne_bytes([0x3C; 8]));
        assert_eq!(lane.outstanding(), 0);
        assert!(wait_checks() > checks, "the wait loops ran their check");
        drop((lane, rx));
    }
}
