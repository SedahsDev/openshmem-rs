//! The native active-set barrier engine (#75): [`barrier`] over any
//! `(PE_start, logPE_stride, PE_size)` active set and [`barrier_all`] over
//! the whole job, built from transport AMOs and `quiet` only — no PMIx,
//! no UCC. [`sync`] / [`sync_all`] (OpenSHMEM 1.4 §shmem_sync /
//! §shmem_sync_all) are the same arrival with the quiet omitted.
//!
//! [`barrier`] is the 1.3 §shmem_barrier / §shmem_barrier_all contract:
//! every store, RMA and AMO a member issued before the call is complete
//! before any member returns, and no member returns until every member
//! has entered. [`sync`] completes and makes visible previously issued
//! memory stores and does **not** complete remote updates: it does not
//! call [`crate::rma::quiet`]. User `pSync` arrays are accepted by the C
//! API and left untouched; the engine's own synchronization state lives
//! in one internal symmetric block reserved at [`crate::init::init`]
//! (which also holds the native collective framework's state, see
//! [`SyncState`] and [`crate::collective`]).
//!
//! ## Algorithm: dissemination over per-pair sequence counters
//!
//! A call on an active set of `n` members (member index `i` is PE
//! `PE_start + i * 2^logPE_stride`) runs:
//!
//! 1. On [`barrier`] only: [`crate::rma::quiet`] — completes every RMA/AMO
//!    this PE issued, to any PE, before it announces its arrival (the
//!    "previously issued ... are complete" half of the barrier contract).
//!    [`sync`] skips this step. Both then take a `SeqCst` fence so this
//!    PE's plain local stores are ordered before its first signal
//!    (§shmem_sync: completion and visibility of previously issued
//!    stores, which does not require a quiet);
//! 2. `ceil(log2 n)` dissemination rounds: in round `r` (distance
//!    `d = 2^r < n`) the PE posts one signal to member `(i + d) mod n` and
//!    then waits for the signal from member `(i - d) mod n` (see
//!    [`schedule`]). After the last round every member has heard,
//!    transitively, from every other member *of this arrival*. On
//!    [`barrier`] each of those members quieted before its first signal,
//!    so everything every member issued before entering is complete.
//!    [`barrier`] then quiets again, after the last round, so those
//!    arrival signals themselves are remotely complete before it returns
//!    (a posted AMO can still be queued; see [`barrier`]). On
//!    [`sync`] they did not: the arrival orders previously issued memory
//!    stores and does not complete remote updates, and [`sync`] does not
//!    take that second quiet.
//!
//! A signal is a 64-bit transport AMO add of 1 ([`AmoPostOp::Add`],
//! never a CPU atomic on symmetric memory — locked decision #72) into
//! the receiver's counter slot **for the sender's global PE number**:
//! the reserved block holds one `u64` per PE in the job, so slot `s` on PE
//! `j` counts every signal PE `s` has ever sent PE `j`. The receiver keeps
//! a process-local `consumed[s]` and waits (an acquire load of its own
//! slot per iteration) until `slot[s] >= consumed[s] + 1`, then
//! increments `consumed[s]`. The AMO is atomic at 64-bit granularity, so
//! a partially applied update can never satisfy the wait. A signal never
//! targets the sender itself (`d` is never `0 mod n`), and `n == 1` posts
//! nothing at all — no self-AMO path is needed.
//!
//! ## Why counter/epoch confusion is impossible
//!
//! The counters are per ordered PE **pair**, not per active set. That is
//! deliberate: a per-set counter would need a slot every member of the
//! set derives identically without communicating, for every set the
//! program might ever use; per-pair counters need `n_pes` slots per PE
//! and no set identity at all. Correctness then rests on three facts.
//!
//! 1. **At most one signal per ordered pair per barrier instance.** The
//!    round distances `2^r < n` are distinct values in `1..n`, hence
//!    distinct and nonzero mod `n`: member `i`'s round targets are
//!    pairwise distinct, so `i` signals any given member at most once per
//!    call, and `j` expects `i` in round `r` exactly when `i` signals `j`
//!    in round `r` (both evaluate `j - i == 2^r mod n` on the same
//!    arguments, which §shmem_barrier requires to be equal on every
//!    member).
//! 2. **Every pair sees its common barriers in the same order.** Let PEs
//!    `p` and `q` both belong to sets `A` and `B`. If `p` calls `A` then
//!    `B` while `q` calls `B` then `A`, neither call can complete under
//!    barrier semantics (`p`'s `A` needs `q` to enter `A`, which follows
//!    `q`'s `B`, which needs `p` to enter `B`, which follows `p`'s `A`) —
//!    the program deadlocks on every conforming implementation. So in
//!    every program that completes, the sequence of barrier calls `p`
//!    shares with `q` is identical on both PEs, whatever other
//!    (overlapping or disjoint) sets each also synchronizes on.
//! 3. **Counts are cumulative and monotonic.** By 1 and 2 the `k`-th
//!    signal `p` sends `q` belongs to the same barrier instance as the
//!    `k`-th signal `q` waits for from `p`. `slot >= consumed + 1` means
//!    "`p` has sent at least its signal for this instance": a sender that
//!    has already moved on to a later common barrier (count ahead) is
//!    still a sender that completed this one's earlier rounds, which is
//!    all the dissemination step needs; a count that is behind keeps the
//!    receiver waiting. No count is ever reset, so there is no epoch to
//!    wrap or alternate (a `u64` of signals does not overflow).
//!
//! Consequently back-to-back barriers on one set need no `pSync`
//! alternation, interleaved barriers on overlapping sets (PE 1 in both
//! `{0,1}` and `{1,2}`) cannot steal each other's signals, and
//! `barrier_all` is simply the active set `(0, 0, n_pes)` on the same
//! counters. [`sync`] / [`sync_all`] are the same arrival on those
//! counters, so a sync and a barrier on an overlapping set are ordered
//! by the same argument and cannot steal each other's signals.
//! `tests::model_*` replays the protocol on random overlapping-set
//! programs and asserts the instance invariant.
//!
//! ## Progress and locking
//!
//! Every wait is [`wait_for_signal`]: one acquire load of the local slot,
//! then ONE transport progress round through [`Transport::with_worker`]
//! per iteration (the same shape as the #74 wait helper). In the default
//! build that takes no lock; under `progress-thread` it takes the
//! `MtWorker` mutex for that one progress round only — the lock is never
//! held across the wait, so the progress thread interleaves with it. The
//! loop yields the CPU every [`YIELD_EVERY`] polls so PMIx's own thread
//! (which delivers the `shmem_global_exit` event) is not starved on a
//! single-core binding.
//!
//! ## What the engine does NOT do
//!
//! The signals are posted AMOs and the barrier returns without flushing
//! them (a flush would add a round trip, and on UCX tcp its ack needs the
//! receiver's progress after it may already have left): the receiver of
//! the final-round signal cannot leave its own barrier before that signal
//! arrives, and the sender's next `quiet` (every [`barrier`] starts with
//! one; a [`sync`] does not, so that signal completes at the next quiet
//! the sender issues) completes it remotely. Where the transport delivers
//! without the initiator's later progress (UCX shared memory, rc/dc) that
//! is the whole story. On transports without one-sided offload (UCX tcp,
//! libfabric `tcp;ofi_rxm`) a sender that leaves the barrier and then
//! computes without calling the library may delay delivery of its last
//! signal until its next call — the passive-progress gap of the default
//! build (#59). The opt-in `progress-thread` feature closes it on both
//! backends (UCX: a thread progressing the worker; libfabric, since PR
//! #119: a thread whose `fi_cntr_read` on the RX counter runs the
//! provider's progress engine, see `crate::progress`), and on libfabric
//! so does a verified `OPENSHMEM_RS_FI_PROGRESS=auto` grant (`docs/CONFORMANCE.md`,
//! configuration C4). C2-C4 are the configurations that close the gap.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::addr::SymAddr;
use crate::error::{Error, Result};
use crate::init::HotContext;
use crate::symheap::SymHeap;
use crate::transport::{AmoPostOp, AmoWidth, Transport};

/// Bytes per counter slot (one `u64` per PE in the job).
const SLOT_BYTES: usize = std::mem::size_of::<u64>();

/// Yield the CPU once every this many unsatisfied polls in
/// [`wait_for_signal`]; between yields the loop only spins (with one
/// progress round per poll).
pub(crate) const YIELD_EVERY: u32 = 64;

/// The engine's per-PE state, published in the hot snapshot.
///
/// `offset` locates the reserved counter block (identical on every PE,
/// see [`SyncState::reserve`]); `consumed[s]` counts the signals this PE
/// has consumed from PE `s`. `consumed` is process-local (not
/// symmetric) and touched only by the PE's one application thread; it
/// is atomic only so the immutable snapshot can hold it without a
/// `RefCell`, so every access is `Relaxed`.
///
/// The reserved block is laid out as `[barrier counters | collective
/// state]`: the barrier's `n_pes` slots first, then the native collective
/// framework's own block ([`crate::collective::CollState`], #80), so the
/// one reservation `init` makes covers every internal synchronization
/// object and `init` needs no per-engine plumbing.
pub(crate) struct SyncState {
    offset: usize,
    consumed: Box<[AtomicU64]>,
    collective: crate::collective::CollState,
}

impl SyncState {
    /// Bytes of the barrier's own counters (one `u64` slot per PE).
    fn counter_bytes(n_pes: usize) -> Result<usize> {
        if n_pes == 0 {
            return Err(Error::Usage("job size must be nonzero"));
        }
        n_pes
            .checked_mul(SLOT_BYTES)
            .ok_or(Error::Usage("barrier sync block size overflow"))
    }

    /// Bytes of the whole internal block for a job of `n_pes` PEs — the
    /// barrier's counters plus the collective framework's block: what
    /// `init` asks [`SymHeap::with_reserve`] to register past the
    /// user-visible heap.
    pub(crate) fn block_bytes(n_pes: usize) -> Result<usize> {
        Self::counter_bytes(n_pes)?
            .checked_add(crate::collective::CollState::block_bytes(n_pes)?)
            .ok_or(Error::Usage("barrier sync block size overflow"))
    }

    /// The native collective framework's state (#80), which lives in the
    /// same reserved block.
    pub(crate) fn collective(&self) -> &crate::collective::CollState {
        &self.collective
    }

    /// Claim the internal block — the barrier's `n_pes` zeroed `u64`
    /// slots followed by the collective framework's zeroed block — in
    /// the heap's internal reserved range.
    ///
    /// `init` creates the heap with [`SymHeap::with_reserve`]`(..,
    /// block_bytes(n_pes))`, so the block sits right past the allocatable
    /// capacity, at [`SymHeap::reserved_offset`]: the same offset on every
    /// PE without communication (every PE's capacity is equal; the
    /// handshake verifies it). It is not an allocation: the allocator never
    /// hands those bytes out and the user-visible capacity excludes them,
    /// so user allocations can never alias the block and the heap keeps
    /// exactly the `SMA_SYMMETRIC_SIZE` bytes the user asked for. Zeroing
    /// here is race-free: no peer holds this heap's remote-access
    /// descriptor before the handshake publishes it.
    pub(crate) fn reserve(heap: &SymHeap, n_pes: usize) -> Result<Self> {
        let bytes = Self::block_bytes(n_pes)?;
        if heap.reserved_len() < bytes {
            return Err(Error::Internal(
                "symmetric heap was created without room for the barrier block",
            ));
        }
        let offset = heap.reserved_offset();
        let start = (heap.local_base() as usize)
            .checked_add(offset)
            .ok_or(Error::Internal("barrier block address overflow"))?;
        // SAFETY: `[start, start + bytes)` lies inside the heap's reserved
        // range, which the backend registration maps right after the
        // allocatable capacity (`SymHeap::with_reserve`; `reserved_len`
        // was just checked to cover `bytes`), and no peer can write it yet
        // (the descriptor is published only by the handshake that
        // follows), so this plain write has no concurrent accessor.
        unsafe { std::ptr::write_bytes(start as *mut u8, 0, bytes) };
        let consumed = (0..n_pes).map(|_| AtomicU64::new(0)).collect();
        let collective =
            crate::collective::CollState::new(offset + Self::counter_bytes(n_pes)?, n_pes);
        Ok(Self {
            offset,
            consumed,
            collective,
        })
    }

    /// The symmetric offset of PE `sender`'s counter slot (on any PE).
    fn slot_offset(&self, sender: usize) -> usize {
        self.offset + sender * SLOT_BYTES
    }

    /// This PE's local counter slot for signals from `sender`.
    fn slot<'a>(&self, hot: &'a HotContext, sender: usize) -> &'a AtomicU64 {
        let address = hot.heap_base as usize + self.slot_offset(sender);
        // SAFETY: `sender < n_pes` (callers pass a validated member PE),
        // so the address is inside the block `reserve` claimed in this
        // PE's registered heap; the heap base is 16-aligned and every
        // slot offset is a multiple of 8, so the `u64` is naturally
        // aligned. The memory stays mapped while the snapshot is
        // published (`finalize` unpublishes before it releases the heap,
        // and the finalize ordering rule rules out a barrier racing
        // `finalize`: `shmem_finalize` "must be the last OpenSHMEM
        // library call encountered" (`shmem_finalize.tex`), on the
        // thread that called init (`threads_intro.tex` item 1), at every
        // thread level including MULTIPLE, so no barrier is in flight on
        // another thread when the heap goes). Peers update it only
        // through transport AMOs, and this PE only ever reads it through
        // this atomic, never through a plain reference.
        unsafe { AtomicU64::from_ptr(address as *mut u64) }
    }
}

/// A validated `(PE_start, logPE_stride, PE_size)` active set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ActiveSet {
    start: usize,
    stride: usize,
    size: usize,
}

impl ActiveSet {
    /// Validate an active set against a job of `n_pes` PEs: a nonzero
    /// size, a representable stride, and every member PE inside the job.
    pub(crate) fn new(start: usize, log_stride: u32, size: usize, n_pes: usize) -> Result<Self> {
        if size == 0 {
            return Err(Error::Usage("active set size must be at least 1"));
        }
        let stride = 1usize
            .checked_shl(log_stride)
            .ok_or(Error::Usage("active set logPE_stride is too large"))?;
        let last = (size - 1)
            .checked_mul(stride)
            .and_then(|span| span.checked_add(start))
            .ok_or(Error::Usage("active set does not fit in the job"))?;
        if last >= n_pes {
            return Err(Error::Usage("active set does not fit in the job"));
        }
        Ok(Self {
            start,
            stride,
            size,
        })
    }

    /// The number of members (`PE_size`, at least 1).
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    /// The global PE number of member `index` (`index < size`).
    pub(crate) fn member(&self, index: usize) -> usize {
        self.start + index * self.stride
    }

    /// The member index of global PE `pe`, or `None` when `pe` is not in
    /// the set.
    pub(crate) fn index_of(&self, pe: usize) -> Option<usize> {
        let offset = pe.checked_sub(self.start)?;
        if offset % self.stride != 0 {
            return None;
        }
        let index = offset / self.stride;
        (index < self.size).then_some(index)
    }
}

/// The dissemination schedule of member `index` in a set of `size`
/// members: one `(signal_to, wait_from)` pair of member indices per
/// round, at distances `1, 2, 4, ... < size`. Empty for `size == 1`.
pub(crate) fn schedule(index: usize, size: usize) -> impl Iterator<Item = (usize, usize)> {
    std::iter::successors(Some(1usize), |distance| distance.checked_mul(2))
        .take_while(move |&distance| distance < size)
        .map(move |distance| ((index + distance) % size, (index + size - distance) % size))
}

/// The #74-style progress-driving wait: return once `slot >= target`,
/// driving ONE transport progress round per unsatisfied poll.
///
/// Under `progress-thread`, `with_worker` takes the worker mutex for
/// that one round only (never across the wait). See the module docs for
/// the yield cadence.
fn wait_for_signal(hot: &HotContext, slot: &AtomicU64, target: u64) {
    // A thread blocked here must not hold the lifecycle mutex (the
    // allocation routines' implicit barrier runs after it is released).
    crate::init::assert_lifecycle_released("barrier::wait_for_signal");
    let mut polls: u32 = 0;
    while slot.load(Ordering::Acquire) < target {
        hot.transport
            .with_worker(crate::transport::WorkerProgress::progress);
        polls = polls.wrapping_add(1);
        if polls % YIELD_EVERY == 0 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

/// Validate the active set and this PE's membership. Both checks run
/// before anything is posted, and before [`barrier`]'s quiet, so a
/// rejected call has no side effect on peers or on the quiet counter.
fn checked_arrival(
    hot: &HotContext,
    pe_start: usize,
    log_pe_stride: u32,
    pe_size: usize,
) -> Result<(ActiveSet, usize)> {
    let set = ActiveSet::new(pe_start, log_pe_stride, pe_size, hot.size)?;
    let index = set
        .index_of(hot.rank as usize)
        .ok_or(Error::Usage("the calling PE is not in the active set"))?;
    Ok((set, index))
}

/// Dissemination arrival. No quiet.
///
/// The `SeqCst` fence orders this PE's plain stores before its first
/// signal. That is the store-visibility half of both §shmem_barrier and
/// §shmem_sync. Remote updates are completed only when the caller
/// quieted first ([`barrier`]); [`sync`] does not.
fn arrive(hot: &HotContext, set: &ActiveSet, index: usize) -> Result<()> {
    let me = hot.rank as usize;
    std::sync::atomic::fence(Ordering::SeqCst);
    let sync = &hot.barrier;
    for (to, from) in schedule(index, set.size) {
        let target = set.member(to);
        let peer = hot
            .peers
            .get(target)
            .and_then(|peer| peer.as_ref())
            .ok_or(Error::Internal("active-set member has no peer endpoint"))?;
        hot.transport.amo_post(
            &peer.ep,
            AmoPostOp::Add,
            AmoWidth::W64,
            1,
            SymAddr::heap(sync.slot_offset(me)),
        )?;
        let sender = set.member(from);
        let expected = sync.consumed[sender].load(Ordering::Relaxed) + 1;
        wait_for_signal(hot, sync.slot(hot, sender), expected);
        sync.consumed[sender].store(expected, Ordering::Relaxed);
    }
    Ok(())
}

/// Barrier over the active set `(pe_start, log_pe_stride, pe_size)`,
/// mirroring 1.3 §shmem_barrier (without the unused `pSync`).
///
/// Every member must call it with the same arguments; control returns
/// after every member has called it, and every store, RMA and AMO any
/// member issued before its call is complete. A call by a PE outside the
/// set — undefined behavior in the specification — is rejected with
/// [`Error::Usage`], as is a set that does not fit in the job; both
/// checks run before anything is posted and before the quiet. Consecutive
/// calls on the same set, and interleaved calls on overlapping sets, need
/// no extra synchronization (see the module docs for why).
///
/// An `Err` from the transport mid-barrier leaves this PE's sequence
/// state for the failing pair undefined; the C API treats every such
/// error as fatal to the job.
pub fn barrier(pe_start: usize, log_pe_stride: u32, pe_size: usize) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (set, index) = checked_arrival(hot, pe_start, log_pe_stride, pe_size)?;
        // Quiet BEFORE arriving: everything this PE issued completes
        // before any member can learn of its arrival. [`sync`] is this
        // function without these calls.
        crate::rma::quiet()?;
        arrive(hot, &set, index)?;
        // Quiet AFTER arriving (#154). A signal is `ucp_atomic_post`:
        // libucp can return `UCS_OK` while the AMO is still queued, and
        // [`wait_for_signal`] does no progress round when the inbound
        // count is already satisfied. A PE can therefore leave `arrive`
        // with its outbound signal unsent. The default build has no
        // progress thread, so a later sleep, return to user code, or
        // SIGKILL drops that signal and a peer spins in this barrier
        // forever — the np4 `peer_failure` kill hang, where the leaver
        // had already returned and died while PE 0 and PE 2 were still
        // in `arrive`. This flush makes the signals remotely visible
        // before any member returns. It is not part of [`sync`]: sync
        // must not complete user RMA, and a full quiet would.
        crate::rma::quiet()
    })
}

/// Arrival over the active set, without a quiet.
///
/// OpenSHMEM 1.4 §shmem_sync: returns once every member has called it,
/// and previously issued memory stores are complete and visible. It does
/// not complete remote memory updates. The C `pSync` array is not an
/// argument here; the C wrapper accepts it and does not read it. The
/// same internal counters as [`barrier`] are used, so a sync and a
/// barrier on overlapping sets cannot steal each other's signals (module
/// docs). A non-member call is [`Error::Usage`], checked before any
/// signal is posted. This function does not call [`crate::rma::quiet`].
pub fn sync(pe_start: usize, log_pe_stride: u32, pe_size: usize) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (set, index) = checked_arrival(hot, pe_start, log_pe_stride, pe_size)?;
        arrive(hot, &set, index)
    })
}

/// [`sync`] on the active set `(0, 0, n_pes)`. Does not call
/// [`crate::rma::quiet`]. [`barrier_all`] is this plus a quiet.
pub fn sync_all() -> Result<()> {
    let n_pes = crate::init::n_pes()?;
    sync(0, 0, n_pes)
}

/// Barrier over every PE in the job, mirroring 1.3 §shmem_barrier_all:
/// [`barrier`] on the active set `(0, 0, n_pes)`, which quiets first.
pub fn barrier_all() -> Result<()> {
    let n_pes = crate::init::n_pes()?;
    barrier(0, 0, n_pes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn active_set_validation_and_membership() {
        // Stride 2^1 from PE 1, three members: PEs 1, 3, 5.
        let set = ActiveSet::new(1, 1, 3, 6).unwrap();
        assert_eq!((0..3).map(|i| set.member(i)).collect::<Vec<_>>(), [1, 3, 5]);
        assert_eq!(set.index_of(1), Some(0));
        assert_eq!(set.index_of(5), Some(2));
        for outside in [0, 2, 4, 7] {
            assert_eq!(set.index_of(outside), None, "PE {outside}");
        }
        // The last member must exist in the job.
        assert!(matches!(ActiveSet::new(1, 1, 3, 5), Err(Error::Usage(_))));
        // Size 0, an unrepresentable stride, and an overflowing span.
        assert!(matches!(ActiveSet::new(0, 0, 0, 4), Err(Error::Usage(_))));
        assert!(matches!(ActiveSet::new(0, 64, 2, 4), Err(Error::Usage(_))));
        assert!(matches!(
            ActiveSet::new(usize::MAX, 0, 2, 4),
            Err(Error::Usage(_))
        ));
        // A size-1 set is its own start PE; any stride is fine.
        let single = ActiveSet::new(3, 5, 1, 4).unwrap();
        assert_eq!(single.index_of(3), Some(0));
        assert_eq!(single.index_of(2), None);
    }

    /// Fact 1 of the module docs, exhaustively for every size up to 130:
    /// a member's round targets are distinct and never itself, there are
    /// `ceil(log2 n)` rounds, and `j` waits on `i` in round `r` exactly
    /// when `i` signals `j` in round `r`.
    #[test]
    fn schedule_signals_each_pair_at_most_once_and_matches_the_waits() {
        assert_eq!(schedule(0, 1).count(), 0, "a size-1 set has no rounds");
        for size in 2..=130usize {
            let rounds = size.next_power_of_two().trailing_zeros() as usize;
            for index in 0..size {
                let rounds_of: Vec<_> = schedule(index, size).collect();
                assert_eq!(rounds_of.len(), rounds, "size {size}");
                let mut targets: Vec<_> = rounds_of.iter().map(|&(to, _)| to).collect();
                assert!(targets.iter().all(|&to| to != index), "self signal");
                targets.sort_unstable();
                targets.dedup();
                assert_eq!(targets.len(), rounds, "repeated target, size {size}");
                for (round, &(to, _)) in rounds_of.iter().enumerate() {
                    let (_, from) = schedule(to, size).nth(round).unwrap();
                    assert_eq!(from, index, "size {size} round {round}");
                }
            }
        }
    }

    /// A tiny deterministic generator (no dev-dependencies).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, bound: usize) -> usize {
            (self.next() % bound as u64) as usize
        }
    }

    /// One modelled PE: its barrier program and where it is in it.
    struct ModelPe {
        program: Vec<ActiveSet>,
        call: usize,
        /// `Some(round)` while inside call `call` at that round, having
        /// already posted that round's signal.
        round: Option<usize>,
        consumed: Vec<u64>,
    }

    /// Replay the engine's protocol (the real [`schedule`], per-pair
    /// cumulative counters, `slot >= consumed + 1` waits) on `n_pes`
    /// modelled PEs under a random interleaving, for a program drawn as a
    /// random global sequence of overlapping active sets (each PE runs
    /// the subsequence it belongs to — a program that completes under
    /// barrier semantics). Asserts the instance invariant: when a PE
    /// leaves its m-th call on set S, every member of S has entered its
    /// m-th call on S. Also asserts the run completes (no deadlock).
    ///
    /// `flawed` swaps in a deliberately wrong wait (`slot >= 1`: "has the
    /// sender EVER signalled me", i.e. a non-cumulative flag that is never
    /// re-armed) so the negative control can show the invariant check has
    /// teeth.
    fn model_run(n_pes: usize, calls: usize, seed: u64, flawed: bool) {
        let mut rng = Lcg(seed);
        let mut global = Vec::new();
        while global.len() < calls {
            let start = rng.below(n_pes);
            let log_stride = rng.below(3) as u32;
            let max = (n_pes - 1 - start) / (1 << log_stride) + 1;
            let size = 1 + rng.below(max);
            global.push(ActiveSet::new(start, log_stride, size, n_pes).unwrap());
        }
        let mut pes: Vec<ModelPe> = (0..n_pes)
            .map(|pe| ModelPe {
                program: global
                    .iter()
                    .copied()
                    .filter(|set| set.index_of(pe).is_some())
                    .collect(),
                call: 0,
                round: None,
                consumed: vec![0; n_pes],
            })
            .collect();
        // slots[receiver][sender]: the cumulative AMO-add counters.
        let mut slots = vec![vec![0u64; n_pes]; n_pes];
        // entered[(set, pe)] = how many calls on `set` PE `pe` has entered.
        let mut entered: BTreeMap<((usize, usize, usize), usize), usize> = BTreeMap::new();
        let key = |set: &ActiveSet| (set.start, set.stride, set.size);
        let mut idle_sweeps = 0;
        while pes.iter().any(|pe| pe.call < pe.program.len()) {
            let pe = rng.below(n_pes);
            let state = &mut pes[pe];
            if state.call == state.program.len() {
                idle_sweeps += 1;
                assert!(idle_sweeps < 100_000, "seed {seed}: the model deadlocked");
                continue;
            }
            let set = state.program[state.call];
            let index = set.index_of(pe).unwrap();
            let rounds: Vec<_> = schedule(index, set.size).collect();
            let mut progressed = false;
            match state.round {
                None => {
                    // Enter the call (the quiet is not modelled), then
                    // post round 0's signal, or leave a size-1 set.
                    *entered.entry((key(&set), pe)).or_default() += 1;
                    progressed = true;
                    if let Some(&(to, _)) = rounds.first() {
                        slots[set.member(to)][pe] += 1;
                        state.round = Some(0);
                    } else {
                        state.call += 1;
                    }
                }
                Some(round) => {
                    let sender = set.member(rounds[round].1);
                    let ready = if flawed {
                        slots[pe][sender] >= 1
                    } else {
                        slots[pe][sender] > state.consumed[sender]
                    };
                    if ready {
                        state.consumed[sender] += 1;
                        progressed = true;
                        if let Some(&(to, _)) = rounds.get(round + 1) {
                            slots[set.member(to)][pe] += 1;
                            state.round = Some(round + 1);
                        } else {
                            // Leaving call m on `set`: every member must
                            // have entered its m-th call on `set`.
                            let m = entered[&(key(&set), pe)];
                            for member in (0..set.size).map(|i| set.member(i)) {
                                let theirs = entered.get(&(key(&set), member)).copied();
                                assert!(
                                    theirs.unwrap_or(0) >= m,
                                    "seed {seed}: PE {pe} left call {m} on {set:?} before \
                                     PE {member} entered it"
                                );
                            }
                            state.round = None;
                            state.call += 1;
                        }
                    }
                }
            }
            idle_sweeps = if progressed { 0 } else { idle_sweeps + 1 };
            assert!(idle_sweeps < 100_000, "seed {seed}: the model deadlocked");
        }
    }

    #[test]
    fn model_overlapping_sets_never_confuse_instances() {
        for seed in 0..300 {
            for n_pes in [2, 3, 4, 5, 7, 8] {
                model_run(n_pes, 40, seed * 31 + n_pes as u64, false);
            }
        }
    }

    /// Negative control for the model above: the same programs with a
    /// never-re-armed flag wait must trip the instance invariant (a PE
    /// leaves a later barrier on a stale signal), so a passing
    /// `model_overlapping_sets_never_confuse_instances` is evidence, not a
    /// vacuous check.
    #[test]
    fn model_negative_control_catches_a_stale_signal_design() {
        let caught = (0..50u64)
            .any(|seed| std::panic::catch_unwind(|| model_run(4, 40, seed, true)).is_err());
        assert!(
            caught,
            "the flawed wait was never caught: the model has no teeth"
        );
    }

    #[test]
    fn barrier_requires_initialization() {
        assert!(matches!(barrier(0, 0, 1), Err(Error::NotInitialized)));
        assert!(matches!(barrier_all(), Err(Error::NotInitialized)));
        assert!(matches!(sync(0, 0, 1), Err(Error::NotInitialized)));
        assert!(matches!(sync_all(), Err(Error::NotInitialized)));
    }

    // ── DVM tests: run ONE per prterun invocation, e.g.
    // `prterun -np 3 <lib test binary> --ignored --exact --nocapture
    //  barrier::tests::dvm_barrier_active_set_matrix` ──

    /// Symmetric allocation of `words` u64s, zeroed locally; returns the
    /// heap offset and this PE's local pointer. Every PE must call it in
    /// the same sequence (symmetric offsets).
    fn dvm_alloc_words(words: usize) -> (usize, *mut u64) {
        let ptr = crate::symheap::malloc(words * 8).expect("symmetric allocation");
        let offset = ptr
            .offset_from(crate::symheap::heap_base().unwrap())
            .expect("offset");
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local pointer") as *mut u64;
        for word in 0..words {
            // SAFETY: inside the fresh `words`-u64 allocation; no peer
            // writes it before the barrier that follows every caller.
            unsafe { local.add(word).write_volatile(0) };
        }
        (offset, local)
    }

    /// A volatile read of local word `index` (written by peers' RMA).
    fn dvm_read(local: *const u64, index: usize) -> u64 {
        // SAFETY: callers index inside their own allocation.
        unsafe { local.add(index).read_volatile() }
    }

    /// Delay the member chosen by `step` so a barrier that returned before
    /// every member arrived would read its not-yet-written values.
    fn dvm_jitter(step: usize, index: usize, size: usize) {
        if size > 1 && step % size == index {
            std::thread::sleep(std::time::Duration::from_micros(
                300 + 100 * (step % 7) as u64,
            ));
        }
    }

    /// Acceptance #1/#2: puts and posted AMOs issued before `barrier_all`
    /// are visible after it on every peer, and no PE returns before every
    /// PE arrived.
    ///
    /// Each round, every PE puts a round-unique token into its own slot
    /// of every peer's array and posts one AMO add into every peer's
    /// counter — with NO user quiet — then calls `barrier_all` and checks
    /// with LOCAL loads that every peer's token and all `n - 1` adds are
    /// present; a second `barrier_all` keeps the next round's writes out
    /// of a slow reader's check (back-to-back barriers, no `pSync`). One
    /// PE per round sleeps before writing, so an early return reads a
    /// stale token.
    ///
    /// What it does NOT prove: that the barrier's own `quiet` is what made
    /// the data visible — UCX only promises local completion for a
    /// blocking `putmem`, but on this host's transports the data has in
    /// practice landed by the time it returns, and sm completes posted
    /// AMOs inline, so the values would be there anyway (a mutant with the `quiet`
    /// removed still passes at np3, with the default TLS and with
    /// `UCX_TLS=tcp,self`); the test pins the lower-bound contract
    /// (visible by the time the barrier returns).
    #[test]
    #[ignore = "requires a PMIx DVM"]
    fn dvm_barrier_all_makes_prior_puts_and_amos_visible() {
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap();
        let (data, data_local) = dvm_alloc_words(n);
        let (counter, counter_local) = dvm_alloc_words(1);
        barrier_all().expect("barrier after zeroing");
        const ROUNDS: usize = 64;
        for round in 0..ROUNDS {
            dvm_jitter(round, me, n);
            let token = |pe: usize| ((round as u64 + 1) << 16) | pe as u64;
            for peer in (0..n).filter(|&peer| peer != me) {
                crate::rma::putmem(peer, &token(me).to_ne_bytes(), data + 8 * me)
                    .expect("token put");
                crate::rma::atomic_add_post::<u64>(peer, counter, 1).expect("posted add");
            }
            barrier_all().expect("barrier_all");
            for peer in (0..n).filter(|&peer| peer != me) {
                assert_eq!(
                    dvm_read(data_local, peer),
                    token(peer),
                    "round {round}: PE {me} missed PE {peer}'s pre-barrier put"
                );
            }
            assert_eq!(
                dvm_read(counter_local, 0),
                (round as u64 + 1) * (n as u64 - 1),
                "round {round}: PE {me} missed a pre-barrier posted AMO"
            );
            barrier_all().expect("barrier_all (reuse fence)");
        }
        crate::init::finalize().expect("PMIx finalize");
    }

    /// The active sets the matrix test drives on `n` PEs (those that fit):
    /// the full set, `PE_start != 0` (`{1..n-1}`, odd at np4), stride 2
    /// from 0 and from 1 (a size-1 `{1}` at np3), the overlapping pairs
    /// `{0,1}` / `{1,2}`, and the overlapping pair again interleaved.
    fn dvm_matrix_sets(n: usize) -> Vec<(usize, u32, usize)> {
        [
            (0, 0, n),
            (1, 0, n.saturating_sub(1)),
            (0, 1, n.div_ceil(2)),
            (1, 1, n / 2),
            (0, 0, 2),
            (1, 0, 2),
            (0, 0, 2),
            (1, 0, 2),
        ]
        .into_iter()
        .filter(|&(start, log, size)| ActiveSet::new(start, log, size, n).is_ok())
        .collect()
    }

    /// Acceptance #3: back-to-back barriers on the same and on overlapping
    /// active sets (`PE_start != 0`, `logPE_stride > 0`, `PE_size == 1`,
    /// odd sizes) with no `pSync` alternation.
    ///
    /// The program is one global sequence of sets (see
    /// [`dvm_matrix_sets`], plus each PE's own size-1 set `{me}`); each PE
    /// runs the subsequence containing it, so PE 1 interleaves `{0,1}`
    /// and `{1,2}` while PE 0 and PE 2 each see only one of them. At each
    /// step every member puts a step-unique token into its slot of every
    /// other member's per-set region, calls `barrier`, checks all the
    /// other members' tokens with local loads, and calls `barrier` again
    /// on the same set (the back-to-back case). One member per step
    /// sleeps first, so a barrier that returned before every member
    /// arrived — or consumed a signal from the wrong instance — reads a
    /// stale token. Also checks that a non-member call and a set that does
    /// not fit are rejected before anything is posted.
    ///
    /// What it does NOT prove: anything about pairs beyond np4, or
    /// timing-dependent interleavings the scheduler never produced here
    /// (the in-process model test covers random interleavings).
    #[test]
    #[ignore = "requires a PMIx DVM (np3/np4 for the overlapping sets)"]
    fn dvm_barrier_active_set_matrix() {
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap();
        let sets = dvm_matrix_sets(n);
        let (region, local) = dvm_alloc_words(sets.len() * n);
        barrier_all().expect("barrier after zeroing");
        // Rejected before posting anything (so no peer is left waiting).
        assert!(matches!(barrier(0, 0, n + 1), Err(Error::Usage(_))));
        if n > 1 {
            let outside = if me == 0 { (1, 0, n - 1) } else { (0, 0, me) };
            assert!(matches!(
                barrier(outside.0, outside.1, outside.2),
                Err(Error::Usage(_))
            ));
        }
        const ITERATIONS: usize = 25;
        let mut step = 0usize;
        let mut joined = 0usize;
        for _ in 0..ITERATIONS {
            for (slot, &(start, log, size)) in sets.iter().enumerate() {
                step += 1;
                let set = ActiveSet::new(start, log, size, n).unwrap();
                let Some(index) = set.index_of(me) else {
                    continue;
                };
                joined += 1;
                let token = |pe: usize| ((step as u64) << 16) | pe as u64;
                let base = region + 8 * slot * n;
                dvm_jitter(step, index, size);
                for member in (0..size).map(|i| set.member(i)).filter(|&pe| pe != me) {
                    crate::rma::putmem(member, &token(me).to_ne_bytes(), base + 8 * me)
                        .expect("token put");
                }
                barrier(start, log, size).expect("active-set barrier");
                for member in (0..size).map(|i| set.member(i)).filter(|&pe| pe != me) {
                    assert_eq!(
                        dvm_read(local, slot * n + member),
                        token(member),
                        "step {step} set ({start},{log},{size}): PE {me} passed the \
                         barrier before PE {member}'s put"
                    );
                }
                barrier(start, log, size).expect("back-to-back barrier, same set");
            }
            // Every PE's own size-1 set.
            barrier(me, 0, 1).expect("size-1 barrier");
        }
        eprintln!(
            "PE {me}/{n}: {joined} checked active-set steps over {} sets",
            sets.len()
        );
        barrier_all().expect("final barrier");
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Acceptance #5 (latency half): native `barrier_all` vs the PMIx
    /// interim `barrier_all_oob`, interleaved rounds (alternating which
    /// goes first), medians printed by PE 0. Not an assertion test — run
    /// with `--nocapture`; numbers from a shared host are indicative only.
    #[test]
    #[ignore = "requires a PMIx DVM; run with --nocapture"]
    fn dvm_barrier_latency_vs_pmix_interim() {
        use std::time::Instant;
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().unwrap();
        let n = crate::init::n_pes().unwrap();
        const ROUNDS: usize = 7;
        const NATIVE: usize = 2_000;
        const OOB: usize = 200;
        let time = |native: bool| {
            barrier_all().unwrap();
            let iterations = if native { NATIVE } else { OOB };
            let start = Instant::now();
            for _ in 0..iterations {
                if native {
                    barrier_all().unwrap();
                } else {
                    crate::init::barrier_all_oob().unwrap();
                }
            }
            start.elapsed().as_nanos() as f64 / iterations as f64 / 1_000.0
        };
        let (mut native, mut oob) = (Vec::new(), Vec::new());
        for round in 0..ROUNDS {
            if round % 2 == 0 {
                native.push(time(true));
                oob.push(time(false));
            } else {
                oob.push(time(false));
                native.push(time(true));
            }
        }
        let median = |values: &mut Vec<f64>| {
            values.sort_by(|a, b| a.partial_cmp(b).unwrap());
            values[values.len() / 2]
        };
        if me == 0 {
            println!("np{n} native barrier_all us/op per round: {native:.2?}");
            println!("np{n} pmix barrier_all_oob us/op per round: {oob:.2?}");
            let (native, oob) = (median(&mut native), median(&mut oob));
            println!(
                "np{n} MEDIAN native {native:.2} us/op | pmix interim {oob:.2} us/op | \
                 speedup {:.1}x",
                oob / native
            );
        }
        barrier_all().unwrap();
        crate::init::finalize().expect("PMIx finalize");
    }

    /// `sync` / `sync_all` do not call `quiet`; `barrier_all` does, twice
    /// (once before the signals, once after, so a queued signal cannot
    /// be lost when the caller leaves the library — #154).
    ///
    /// The proof is [`crate::rma::quiet_calls`], not a value check. A put
    /// that becomes visible after `sync_all` does not mean quiet ran
    /// (target progress during the arrival can apply it), and a put that
    /// stays invisible does not mean quiet was skipped (it may simply not
    /// have been sent yet). The counter moves only inside `quiet`.
    ///
    /// Also: a local store is visible to a peer `get` after `sync_all`,
    /// and a call from outside the set is `Usage` and does not quiet.
    #[test]
    #[ignore = "requires a PMIx DVM"]
    fn dvm_sync_does_not_call_quiet() {
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap();

        let before = crate::rma::quiet_calls();
        sync_all().expect("sync_all");
        assert_eq!(crate::rma::quiet_calls(), before, "sync_all called quiet");

        if n > 1 {
            let outside = if me == 0 { (1, 0, n - 1) } else { (0, 0, me) };
            let before = crate::rma::quiet_calls();
            assert!(matches!(
                sync(outside.0, outside.1, outside.2),
                Err(Error::Usage(_))
            ));
            assert_eq!(
                crate::rma::quiet_calls(),
                before,
                "a rejected sync called quiet"
            );
        }

        let before = crate::rma::quiet_calls();
        sync(me, 0, 1).expect("size-1 sync");
        assert_eq!(
            crate::rma::quiet_calls(),
            before,
            "size-1 sync called quiet"
        );

        // Non-world set {0}: only PE 0 calls. Others must not.
        if n > 1 && me == 0 {
            let before = crate::rma::quiet_calls();
            sync(0, 0, 1).expect("non-world sync");
            assert_eq!(
                crate::rma::quiet_calls(),
                before,
                "non-world sync called quiet"
            );
        }
        let before = crate::rma::quiet_calls();
        sync_all().expect("sync_all after non-world");
        assert_eq!(crate::rma::quiet_calls(), before, "sync_all called quiet");

        let before = crate::rma::quiet_calls();
        barrier_all().expect("barrier_all");
        assert_eq!(
            crate::rma::quiet_calls(),
            before + 2,
            "barrier_all must quiet before the signals and again after them"
        );

        let (offset, local) = dvm_alloc_words(1);
        // SAFETY: the one-word allocation this PE just zeroed; no peer
        // writes it before the sync_all below.
        unsafe { local.write_volatile((me as u64 + 1) << 8) };
        let before = crate::rma::quiet_calls();
        sync_all().expect("sync_all after store");
        assert_eq!(
            crate::rma::quiet_calls(),
            before,
            "store sync_all called quiet"
        );
        for peer in (0..n).filter(|&peer| peer != me) {
            let bytes = crate::rma::fetch::<u8>(peer, offset, 8).expect("get of peer store");
            let got = u64::from_ne_bytes(bytes.as_slice().try_into().unwrap());
            assert_eq!(
                got,
                (peer as u64 + 1) << 8,
                "PE {me} missed PE {peer}'s pre-sync store"
            );
        }

        crate::init::finalize().expect("PMIx finalize");
    }
}
