//! The native collective framework (#80) and the data-movement
//! collectives built on it: [`broadcast`] (§shmem_broadcast), [`collect`]
//! and [`fcollect`] (§shmem_collect), over any `(PE_start, logPE_stride,
//! PE_size)` active set.
//!
//! Everything here is transport puts and AMOs plus the progress-driving
//! wait of [`crate::sync::progress_until`] — no PMIx, no UCC. (The
//! UCC-backed `coll` module of the `collectives` feature is a
//! separate path.) User `pSync` arrays (and the reductions' `pWrk`,
//! [`crate::reduction`]) are accepted by the C API and never read or written; the framework's own state lives
//! in the internal symmetric block [`crate::barrier::SyncState`] reserves
//! at [`crate::init::init`], past the user-visible heap.
//!
//! ## The framework
//!
//! A collective call builds a [`Team`] — the validated active set, the
//! calling PE's member index and the hot snapshot — and moves data with
//! three primitives:
//!
//! * [`Team::put`]: a blocking transport put of local bytes to another
//!   member's symmetric address (never the calling PE: a blocking put's
//!   return promises a reusable source (§shmem_put), not that a self-put's
//!   bytes are in place, so a PE's own block is a plain local copy,
//!   [`place_own`]);
//! * [`Team::signal`]: `fence`, then a 64-bit posted transport AMO add of
//!   1 into the receiver's counter slot **for the sender's global PE**
//!   (never a CPU atomic — locked decision #72; never to the sender
//!   itself);
//! * [`Team::wait`]: wait, driving one transport progress round per poll,
//!   until the counter slot for one sender reaches its next expected
//!   value.
//!
//! "put, put, ..., signal" on one side and "wait" on the other is the
//! §shmem_fence pattern: the fence guarantees every put (and earlier
//! signal) to that PE is delivered before the signal AMO, and the waiter's
//! `Acquire` load of its slot orders its later reads of the data after
//! the load that saw the signal (the [`crate::sync`] loads argument). So
//! when `wait` returns, everything the sender put to this PE before the
//! signal is in this PE's memory.
//!
//! On top of the primitives the framework provides two schedules:
//!
//! * [`binomial_parent`] / [`binomial_children`]: a binomial tree over
//!   ranks relative to a root (relative rank `r` is `popcount(r)` hops
//!   from the root, at most `ceil(log2 n)`) — [`broadcast`];
//! * [`allgather`]: Bruck-style concatenation over the dissemination
//!   schedule of the barrier ([`crate::barrier::schedule`], `ceil(log2
//!   n)` rounds). It takes a caller-supplied [`Block`] layout (where
//!   member `k`'s block lives, symmetric address plus this PE's local
//!   copy), coalesces adjacent blocks into one put, and is shared by
//!   [`fcollect`] (fixed blocks in `dest`), [`collect`]'s count exchange
//!   (one `u64` per member in the internal scratch) and its data phase
//!   (prefix-sum offsets in `dest`). Its first round forwards the
//!   caller's own block straight from local memory, so every caller
//!   places that block LOCALLY first ([`place_own`], or a local store
//!   into its own scratch slot) — never with a self-put.
//!
//! ### Why per-pair counters cannot confuse two calls
//!
//! The counters are cumulative and per ordered PE pair, exactly like the
//! barrier's (see the [`crate::barrier`] module docs), but in a SEPARATE
//! block: a collective's signals never satisfy a barrier's waits or the
//! other way round, whatever order a program mixes the two in. Within
//! the collective channel the argument is the barrier's, with one input
//! taken from the specification instead of from deadlock:
//!
//! 1. **Matching counts per call.** Every schedule above is a pure
//!    function of the arguments §shmem_broadcast/§shmem_collect require
//!    to be equal on every member (`PE_root`, `PE_start`, `logPE_stride`,
//!    `PE_size`) — never of the data or of `nelems` — so in every call the
//!    number of signals `p` sends `q` equals the number of waits `q` runs
//!    for `p`. (A block of zero bytes still gets its signal.)
//! 2. **Same order of common calls.** §Collective Routines requires "all
//!    PEs in the active set to simultaneously call the routine": two PEs
//!    that share several active sets issue their common collective calls
//!    in the same order. (Unlike a barrier, a broadcast root or an early
//!    `collect` member may leave before the others arrive, so this is the
//!    specification's requirement, not a consequence of deadlock.)
//! 3. **Monotonic counts.** By 1 and 2, `p`'s `k`-th signal to `q` belongs
//!    to the same call as `q`'s `k`-th wait for `p`; `slot >= consumed + 1`
//!    means "`p` has at least reached this call's signal" — and because
//!    each signal is preceded by a fence, a count that is ahead still
//!    implies this call's data was delivered first.
//!
//! ### The internal scratch and why reuse is safe
//!
//! [`collect`] needs every member's `nelems` before any member can place
//! a block (the exclusive prefix sum, §shmem_collect). The counts travel
//! through [`CollState`]'s scratch: one `u64` slot **per global PE** on
//! every PE, reserved with the counters. Slot `s` only ever holds PE
//! `s`'s count, and a write of `s`'s count for some call `X` exists only
//! after `s` entered `X`, which (by fact 2) is after `s` finished every
//! earlier common call `Y`. Finishing `Y`'s data phase requires every
//! member's data-phase signals (the dissemination schedule gives every
//! member a causal chain from every other member's first round; a call
//! rejected after its count exchange still runs those signals, without
//! data, for exactly this reason), and a
//! member reads the scratch only during the count phase that precedes
//! its own data phase — so no write for `X` can land while a member still
//! reads its `Y` counts. Back-to-back calls, and calls on overlapping
//! active sets, therefore need no synchronization in between. The user's
//! `dest` is the user's: §shmem_broadcast and §shmem_collect require it
//! to be ready to receive before any member calls.
//!
//! ### Progress and locking
//!
//! [`Team::wait`] is [`crate::sync::progress_until`]: one progress round
//! and one `Acquire` load per iteration inside one `with_worker` closure,
//! so the default build takes no lock and the `progress-thread` build
//! takes the worker lock per iteration only, never across the wait. The
//! signals are posted AMOs that the collectives never flush (as in the
//! barrier; the receiver cannot leave before the signal arrives). On
//! transports without one-sided offload a sender that leaves and then
//! computes may delay its last signal until its next library call — the
//! default build's passive-progress gap (#59, out of scope here).
//! Likewise libfabric's `fence`/`quiet` are origin-side completion only
//! (#59), so on that backend the put-before-signal delivery order is
//! only as strong as its fence.
//!
//! ## How to add a collective
//!
//! (The intended path for alltoall/alltoalls (#81) and the reductions
//! (#82).)
//!
//! 1. Write a `pub fn` that enters [`crate::init::with_hot`] and builds a
//!    [`Team::new`]: it validates the active set and the caller's
//!    membership BEFORE anything is posted, so a usage error never strands
//!    a peer. Validate every symmetric range you will write with
//!    [`Team::local`] (also before posting) and keep its local address for
//!    reading what peers delivered.
//! 2. Express the data movement as rounds of [`Team::put`]s to one member
//!    followed by ONE [`Team::signal`] to that member, and a [`Team::wait`]
//!    for each signal this PE expects. The pair counts must be a pure
//!    function of the collective's equal-on-every-member arguments (fact
//!    1): send a signal even when the round moves zero bytes. Data for
//!    the calling PE itself is a local copy ([`place_own`], after
//!    [`check_disjoint`]); [`Team::put`] refuses the own PE.
//! 3. Reuse a schedule if one fits ([`allgather`] with your own [`Block`]
//!    layout, [`binomial_children`]/[`binomial_parent`],
//!    [`crate::barrier::schedule`] for dissemination or recursive
//!    exchange). A new schedule gets an exhaustive in-process test of
//!    fact 1 (who signals whom matches who waits on whom) like
//!    `tests::allgather_model_*` here.
//! 4. Need symmetric scratch beyond `dest`? Grow [`CollState`]'s block
//!    ([`CollState::block_bytes`] and the layout accessors): it is part of
//!    the one internal reservation, never a user-heap allocation. Write
//!    down why a later call's write cannot land while an earlier call
//!    still reads it (see the scratch argument above) — per-global-PE
//!    slots are what make that argument local.
//! 5. Never wait with the worker held across the wait, and never touch
//!    symmetric memory with a CPU read-modify-write: [`Team::wait`] and
//!    [`Team::signal`] already satisfy both rules.
//! 6. Add the C entry points in their own `openshmem-c/src/<family>.rs`,
//!    delete their `spec/expected-missing.txt` lines, and add a DVM test
//!    that covers strided, offset, size-1 and non-power-of-two sets.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::addr::{Segment, SymAddr};
use crate::barrier::{ActiveSet, schedule};
use crate::bootstrap::PeerConnection;
use crate::error::{Error, Result};
use crate::init::HotContext;
use crate::transport::{AmoPostOp, AmoWidth, Backend, Transport};

/// Bytes per counter or scratch slot.
const SLOT_BYTES: usize = std::mem::size_of::<u64>();

/// Bytes per reduction scratch slot ([`crate::reduction`], #82): the
/// largest partial result one member sends its tree parent in one chunk.
/// A multiple of every reduction element width, so a chunk always holds
/// whole elements.
pub(crate) const REDUCE_SLOT_BYTES: usize = 1024;

/// The framework's per-PE state, held by [`crate::barrier::SyncState`]
/// in the hot snapshot.
///
/// Its symmetric block (same heap offset on every PE, zeroed by
/// `SyncState::reserve` before the handshake publishes the heap) is laid
/// out as `[signal counters: n_pes u64 | scratch: n_pes u64 | reduction
/// scratch: n_pes x REDUCE_SLOT_BYTES]`:
///
/// * signal slot `s` on PE `j` counts every collective signal PE `s` has
///   sent PE `j` (cumulative, never reset);
/// * scratch slot `s` on PE `j` holds PE `s`'s contribution to the
///   current count exchange ([`collect`]);
/// * reduction slot `s` on PE `j` holds the partial result PE `s` sent
///   its tree parent `j` for the current chunk ([`crate::reduction`]).
///
/// `consumed[s]` counts the signals this PE has consumed from PE `s`; it
/// is process-local and touched only by the PE's one application thread
/// (atomic only so the immutable snapshot can hold it), so every access
/// is `Relaxed`.
pub(crate) struct CollState {
    signals: usize,
    scratch: usize,
    reduce: usize,
    consumed: Box<[AtomicU64]>,
}

impl CollState {
    /// Bytes of the framework's block for a job of `n_pes` PEs: one
    /// signal slot, one scratch slot and one reduction slot per PE.
    pub(crate) fn block_bytes(n_pes: usize) -> Result<usize> {
        n_pes
            .checked_mul(2 * SLOT_BYTES + REDUCE_SLOT_BYTES)
            .ok_or(Error::Usage("collective sync block size overflow"))
    }

    /// The state for a block that starts at heap offset `offset` (which
    /// `SyncState::reserve` has already zeroed and bounds-checked).
    pub(crate) fn new(offset: usize, n_pes: usize) -> Self {
        Self {
            signals: offset,
            scratch: offset + n_pes * SLOT_BYTES,
            reduce: offset + 2 * n_pes * SLOT_BYTES,
            consumed: (0..n_pes).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// The heap offset of PE `sender`'s signal slot (on any PE).
    fn signal_offset(&self, sender: usize) -> usize {
        self.signals + sender * SLOT_BYTES
    }

    /// The heap offset of PE `pe`'s scratch slot (on any PE).
    fn scratch_offset(&self, pe: usize) -> usize {
        self.scratch + pe * SLOT_BYTES
    }

    /// The heap offset of PE `pe`'s reduction slot (on any PE).
    fn reduce_offset(&self, pe: usize) -> usize {
        self.reduce + pe * REDUCE_SLOT_BYTES
    }

    /// This PE's local `u64` slot at heap offset `offset` inside the
    /// block.
    fn local_slot(hot: &HotContext, offset: usize) -> &AtomicU64 {
        let address = hot.heap_base as usize + offset;
        // SAFETY: callers pass `signal_offset`/`scratch_offset` of a PE
        // below `n_pes`, which lies inside the block `SyncState::reserve`
        // claimed in this PE's registered heap (its reserved range was
        // checked to cover `SyncState::block_bytes`); the heap base is
        // 16-aligned and every slot offset is a multiple of 8, so the
        // `u64` is naturally aligned. The memory stays mapped while the
        // snapshot is published (`finalize` unpublishes before it
        // releases the heap; the single-thread contract rules out a
        // collective racing `finalize`). Peers write it only through the
        // transport. A signal slot is read only through this atomic; a
        // scratch slot is also read as plain bytes, when `allgather`
        // forwards it (`std::slice::from_raw_parts` there), but only after
        // the `wait` that observed the delivering put's signal, and never
        // while a put to the same slot can be in flight (each slot is
        // delivered once per call; see the scratch argument in the module
        // docs). The one exception to "peers write it through the
        // transport" is this PE's scratch slot for ITSELF: no peer ever
        // writes it (an allgather never delivers a block to its owner),
        // and this PE writes it with a plain atomic store
        // ([`Team::set_own_scratch`]) before its count exchange. The
        // application thread sequences both accesses.
        unsafe { AtomicU64::from_ptr(address as *mut u64) }
    }
}

/// One member's block in an [`allgather`] layout: its symmetric address
/// (identical on every PE), the address of this PE's local copy of it,
/// and its length in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Block {
    pub(crate) addr: SymAddr,
    pub(crate) local: usize,
    pub(crate) len: usize,
}

/// `addr + bytes` in the same symmetric region. Callers only advance
/// inside a range [`Team::local`] (or the reserved block) has already
/// bounds-checked, so the sum cannot overflow.
pub(crate) fn advance(addr: SymAddr, bytes: usize) -> SymAddr {
    match addr.segment() {
        Segment::Heap => SymAddr::heap(addr.offset() as usize + bytes),
        Segment::Data => SymAddr::data(addr.offset() + bytes as u64),
    }
}

/// Merge consecutive blocks that are adjacent both symmetrically and
/// locally into one block (one put instead of several), dropping empty
/// blocks.
pub(crate) fn coalesce(blocks: impl IntoIterator<Item = Block>) -> Vec<Block> {
    let mut runs: Vec<Block> = Vec::new();
    for block in blocks.into_iter().filter(|block| block.len > 0) {
        match runs.last_mut() {
            Some(run)
                if run.addr.segment() == block.addr.segment()
                    && run.addr.offset() + run.len as u64 == block.addr.offset()
                    && run.local + run.len == block.local =>
            {
                run.len += block.len;
            }
            _ => runs.push(block),
        }
    }
    runs
}

/// One collective call's view of its active set: the validated set, the
/// calling PE's member index, and the hot snapshot the primitives use.
pub(crate) struct Team<'h> {
    hot: &'h HotContext,
    set: ActiveSet,
    index: usize,
}

impl<'h> Team<'h> {
    /// Validate the active set `(pe_start, log_pe_stride, pe_size)`
    /// against the job and find the calling PE in it. Both checks run
    /// before anything is posted; a caller outside the set (undefined
    /// behavior in §Collective Routines) is [`Error::Usage`].
    pub(crate) fn new(
        hot: &'h HotContext,
        pe_start: usize,
        log_pe_stride: u32,
        pe_size: usize,
    ) -> Result<Self> {
        let set = ActiveSet::new(pe_start, log_pe_stride, pe_size, hot.size)?;
        let index = set
            .index_of(hot.rank as usize)
            .ok_or(Error::Usage("the calling PE is not in the active set"))?;
        Ok(Self { hot, set, index })
    }

    /// The number of members.
    pub(crate) fn size(&self) -> usize {
        self.set.size()
    }

    /// The calling PE's member index.
    pub(crate) fn index(&self) -> usize {
        self.index
    }

    /// The global PE number of member `member`.
    pub(crate) fn pe(&self, member: usize) -> usize {
        self.set.member(member)
    }

    fn state(&self) -> &'h CollState {
        self.hot.barrier.collective()
    }

    fn peer(&self, member: usize) -> Result<&'h PeerConnection<Backend>> {
        self.hot
            .peers
            .get(self.pe(member))
            .and_then(|peer| peer.as_deref())
            .ok_or(Error::Internal("active-set member has no peer endpoint"))
    }

    /// Bounds-check the symmetric range `[addr, addr + len)` against its
    /// region (the user-visible heap capacity or the data segment) and
    /// return this PE's local address of `addr`. Use it before posting
    /// anything, on every member (the region sizes are equal job-wide).
    pub(crate) fn local(&self, addr: SymAddr, len: usize) -> Result<usize> {
        let (base, size) = match addr.segment() {
            Segment::Heap => (self.hot.heap_base, self.hot.heap_capacity),
            Segment::Data => (self.hot.data_base, self.hot.data_size),
        };
        usize::try_from(addr.offset())
            .ok()
            .and_then(|offset| {
                offset
                    .checked_add(len)
                    .filter(|&end| end <= size)
                    .map(|_| base as usize + offset)
            })
            .ok_or(Error::Usage(
                "collective destination does not fit in its symmetric region",
            ))
    }

    /// The scratch slot for global PE `pe` as an [`allgather`] block
    /// (8 bytes, in the internal reserved block).
    pub(crate) fn scratch_block(&self, pe: usize) -> Block {
        let offset = self.state().scratch_offset(pe);
        Block {
            addr: SymAddr::heap(offset),
            local: self.hot.heap_base as usize + offset,
            len: SLOT_BYTES,
        }
    }

    /// The reduction slot for global PE `pe` as a block
    /// ([`REDUCE_SLOT_BYTES`], in the internal reserved block): where PE
    /// `pe` puts its partial result on its tree parent, and where the
    /// parent reads it ([`crate::reduction`]).
    pub(crate) fn reduce_block(&self, pe: usize) -> Block {
        let offset = self.state().reduce_offset(pe);
        Block {
            addr: SymAddr::heap(offset),
            local: self.hot.heap_base as usize + offset,
            len: REDUCE_SLOT_BYTES,
        }
    }

    /// Read this PE's scratch slot for global PE `pe`.
    pub(crate) fn scratch_value(&self, pe: usize) -> u64 {
        CollState::local_slot(self.hot, self.state().scratch_offset(pe)).load(Ordering::Acquire)
    }

    /// Store `value` into this PE's scratch slot for ITSELF — its own
    /// block of a count exchange, placed locally before the
    /// [`allgather`] that forwards it (a plain store: no peer writes this
    /// slot, see [`CollState::local_slot`]).
    pub(crate) fn set_own_scratch(&self, value: u64) {
        let offset = self.state().scratch_offset(self.hot.rank as usize);
        CollState::local_slot(self.hot, offset).store(value, Ordering::Relaxed);
    }

    /// Blocking put of `bytes` to member `member`'s symmetric address
    /// `dst` — never the calling PE's own (an `Error::Internal`): a
    /// blocking put returns "after the data has been copied out of the
    /// source array" (§shmem_put), which does not say a self-put's bytes
    /// are in place, so the own block is a local copy ([`place_own`]).
    /// An empty `bytes` posts nothing.
    pub(crate) fn put(&self, member: usize, bytes: &[u8], dst: SymAddr) -> Result<()> {
        if member == self.index {
            return Err(Error::Internal("a collective put to its own PE"));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        self.hot
            .transport
            .put_blocking(&self.peer(member)?.ep, bytes, dst)
    }

    /// Signal member `member` (never the calling PE): `fence` — every put
    /// and signal this PE issued to it before is delivered first
    /// (§shmem_fence) — then a posted 64-bit transport AMO add of 1 into
    /// its signal slot for this PE.
    pub(crate) fn signal(&self, member: usize) -> Result<()> {
        if member == self.index {
            return Err(Error::Internal("a collective signalled its own PE"));
        }
        let peer = self.peer(member)?;
        self.hot.transport.fence()?;
        self.hot.transport.amo_post(
            &peer.ep,
            AmoPostOp::Add,
            AmoWidth::W64,
            1,
            SymAddr::heap(self.state().signal_offset(self.hot.rank as usize)),
        )
    }

    /// Wait for the next signal from member `member`, driving one
    /// transport progress round per poll ([`crate::sync::progress_until`]:
    /// the worker lock, under `progress-thread`, is taken per iteration
    /// only). Everything `member` put to this PE before that signal is
    /// visible when this returns.
    pub(crate) fn wait(&self, member: usize) -> Result<()> {
        let sender = self.pe(member);
        let state = self.state();
        let slot = CollState::local_slot(self.hot, state.signal_offset(sender));
        let expected = state.consumed[sender].load(Ordering::Relaxed) + 1;
        crate::sync::progress_until(|| slot.load(Ordering::Acquire) >= expected)?;
        state.consumed[sender].store(expected, Ordering::Relaxed);
        Ok(())
    }
}

/// The parent of relative rank `rel > 0` in the binomial tree rooted at
/// relative rank 0: `rel` with its highest set bit cleared.
pub(crate) fn binomial_parent(rel: usize) -> usize {
    debug_assert!(rel > 0, "the root has no parent");
    rel & !(1usize << (usize::BITS - 1 - rel.leading_zeros()))
}

/// The children of relative rank `rel` in a binomial tree of `size`
/// ranks, largest subtree first: `rel + d` for every power of two
/// `d > rel` with `rel + d < size`.
pub(crate) fn binomial_children(rel: usize, size: usize) -> impl Iterator<Item = usize> {
    let mut distances: Vec<usize> =
        std::iter::successors(Some(1usize), |distance| distance.checked_mul(2))
            .skip_while(|&distance| distance <= rel)
            .take_while(|&distance| rel + distance < size)
            .collect();
    distances.reverse();
    distances.into_iter().map(move |distance| rel + distance)
}

/// The blocks member `index` forwards in the [`allgather`] round at
/// `distance` in a set of `size` members: `count` blocks starting at
/// member `first`, cyclically — the `min(distance, size - distance)`
/// blocks that end at `index` itself.
pub(crate) fn allgather_round(index: usize, size: usize, distance: usize) -> (usize, usize) {
    let count = distance.min(size - distance);
    ((index + size + 1 - count) % size, count)
}

/// The blocks member `index` forwards in the [`allgather`] round at
/// `distance`, as coalesced runs of the `block` layout (what
/// [`allgather`] reads from local memory and puts to `index + distance`).
pub(crate) fn round_runs(
    index: usize,
    size: usize,
    distance: usize,
    block: impl Fn(usize) -> Block,
) -> Vec<Block> {
    let (first, count) = allgather_round(index, size, distance);
    coalesce((0..count).map(|k| block((first + k) % size)))
}

/// Reject a source range `[source, + source_len)` (local addresses) that
/// overlaps this PE's `dest` range `[dest_local, + dest_len)`.
/// §shmem_collect gives overlapping `source` and `dest` arrays no meaning
/// (undefined), and the own block is copied out of `source` while peers
/// write the rest of `dest`, so the concatenations raise it as
/// [`Error::Usage`]. Empty ranges never overlap.
pub(crate) fn check_disjoint(
    source: usize,
    source_len: usize,
    dest_local: usize,
    dest_len: usize,
    what: &'static str,
) -> Result<()> {
    let ends_after = |start: usize, len: usize, other: usize| start.saturating_add(len) > other;
    if source_len > 0
        && dest_len > 0
        && ends_after(dest_local, dest_len, source)
        && ends_after(source, source_len, dest_local)
    {
        return Err(Error::Usage(what));
    }
    Ok(())
}

/// Place this PE's own block: copy `source` into `own` with a plain
/// local copy. Program order makes it visible to this PE's later reads
/// (the [`allgather`] precondition, and "`dest` complete on return")
/// whatever the transport's self-put completion semantics.
///
/// # Safety
///
/// `[own.local, + own.len)` must be a writable range of this PE's mapped
/// symmetric memory (bounds-checked, e.g. by [`Team::local`]) that no
/// peer writes during the call and that does not overlap `source`
/// ([`check_disjoint`]); `own.len == source.len()`.
pub(crate) unsafe fn place_own(own: Block, source: &[u8]) {
    debug_assert_eq!(own.len, source.len());
    if !source.is_empty() {
        // SAFETY: the caller contract above.
        unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), own.local as *mut u8, own.len) };
    }
}

/// Bruck-style allgather over the dissemination schedule: on return this
/// PE's local copy of every member's block (as `block` lays them out)
/// holds that member's data.
///
/// Precondition: this PE's own block (`block(team.index())`) is already
/// in place locally — placed by a local copy or store, never a self-put
/// (the first round forwards exactly that block, read from local memory;
/// `tests::allgather_first_round_*`, `tests::allgather_bytes_model_*`).
/// In the round at distance `d` member `i` puts the blocks `[i - m + 1, i]` (`m = min(d, n - d)`, cyclic) to member
/// `i + d`, signals it, and waits for member `i - d`, which delivers
/// `[i - d - m + 1, i - d]`; after the last round every member holds all
/// `n` blocks. Each member's blocks reach every other member exactly
/// once, the blocks a member reads in a round were completed by an
/// earlier round's wait, and they are disjoint from the blocks it
/// receives in that round (`tests::allgather_model_*`).
pub(crate) fn allgather(team: &Team<'_>, block: impl Fn(usize) -> Block) -> Result<()> {
    let (size, index) = (team.size(), team.index());
    for (to, from) in schedule(index, size) {
        let distance = (to + size - index) % size;
        for run in round_runs(index, size, distance, &block) {
            // SAFETY: `run` covers whole blocks of the caller's layout,
            // whose local ranges the caller validated (`Team::local`, or
            // the reserved scratch block). They are blocks this PE
            // already holds — its own (precondition) or ones a completed
            // `wait` delivered — so no write to them is in flight in this
            // call (every block is delivered to a PE once per call and
            // the incoming blocks of this round are disjoint from these),
            // and the user may not touch `dest` during the call.
            let bytes = unsafe { std::slice::from_raw_parts(run.local as *const u8, run.len) };
            team.put(to, bytes, run.addr)?;
        }
        team.signal(to)?;
        team.wait(from)?;
    }
    Ok(())
}

/// Broadcast `source` from the member with index `pe_root` of the active
/// set `(pe_start, log_pe_stride, pe_size)` to `dest` on every other
/// member (§shmem_broadcast).
///
/// `source.len()` is the byte count and must be equal on every member;
/// only the root reads its `source`. The root's `dest` is not written
/// ("the data is not copied to the dest area on the root PE"). Data moves
/// down a binomial tree over member indices relative to the root, each
/// non-root forwarding from its own `dest` once its parent's signal
/// arrived. On return the calling PE's `dest` is complete (non-root) and
/// `source` is reusable; the root may return before the others received.
///
/// A set that does not fit, a caller outside it, `pe_root >= pe_size`,
/// or a `dest` range outside its symmetric region is [`Error::Usage`],
/// raised before anything is posted. A transport `Err` mid-call leaves
/// the framework's pair state undefined; the C API treats every error as
/// fatal to the job.
pub fn broadcast(
    dest: impl Into<SymAddr>,
    source: &[u8],
    pe_root: usize,
    pe_start: usize,
    log_pe_stride: u32,
    pe_size: usize,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let team = Team::new(hot, pe_start, log_pe_stride, pe_size)?;
        let size = team.size();
        if pe_root >= size {
            return Err(Error::Usage(
                "PE_root is not a member index of the active set",
            ));
        }
        let dest = dest.into();
        let dest_local = team.local(dest, source.len())?;
        let rel = (team.index() + size - pe_root) % size;
        let member = |rel: usize| (rel + pe_root) % size;
        let data: &[u8] = if rel == 0 {
            source
        } else {
            team.wait(member(binomial_parent(rel)))?;
            if source.is_empty() {
                &[]
            } else {
                // SAFETY: `[dest_local, + len)` was bounds-checked by
                // `Team::local`; the parent's put of the whole range was
                // delivered before its signal, which `wait` observed, and
                // nothing else writes this PE's `dest` in this call (the
                // tree delivers it once; the user keeps it untouched).
                unsafe { std::slice::from_raw_parts(dest_local as *const u8, source.len()) }
            }
        };
        for child in binomial_children(rel, size) {
            team.put(member(child), data, dest)?;
            team.signal(member(child))?;
        }
        Ok(())
    })
}

/// Concatenate every member's `source` into `dest` on every member, in
/// member order, with the same byte count on every member (§shmem_collect,
/// the `fcollect` routines).
///
/// `dest` must hold `pe_size * source.len()` bytes; member `k`'s block
/// lands at byte `k * source.len()`. The calling PE's own block goes into
/// its `dest` with a local copy ([`place_own`]), the rest by
/// [`allgather`]. On return the calling PE's `dest` is complete and
/// `source` is reusable. Errors as [`broadcast`]; in addition a `source`
/// that overlaps this PE's `dest` range (no meaning in §shmem_collect) is
/// [`Error::Usage`], raised before anything is posted.
pub fn fcollect(
    dest: impl Into<SymAddr>,
    source: &[u8],
    pe_start: usize,
    log_pe_stride: u32,
    pe_size: usize,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let team = Team::new(hot, pe_start, log_pe_stride, pe_size)?;
        let len = source.len();
        let total = len
            .checked_mul(team.size())
            .ok_or(Error::Usage("fcollect destination size overflow"))?;
        let dest = dest.into();
        let base = team.local(dest, total)?;
        let block = |member: usize| Block {
            addr: advance(dest, member * len),
            local: base + member * len,
            len,
        };
        check_disjoint(
            source.as_ptr() as usize,
            len,
            base,
            total,
            "fcollect source and dest overlap",
        )?;
        // SAFETY: the own block lies inside `[base, + total)`, which
        // `Team::local` bounds-checked against this PE's mapped region
        // and which does not overlap `source` (checked above); peers write
        // only the other members' blocks of this PE's `dest`, and the user
        // may not touch `dest` during the call.
        unsafe { place_own(block(team.index()), source) };
        allgather(&team, block)
    })
}

/// [`collect`]'s data-phase layout from the exchanged counts: every
/// member's byte offset and length in `dest` and this PE's local address
/// of `dest`, after the checks that can only run once the total is known
/// (the counts fit, `dest` holds the total, `source` does not overlap
/// it).
fn data_layout(
    team: &Team<'_>,
    dest: SymAddr,
    source: &[u8],
) -> Result<(Vec<usize>, Vec<usize>, usize)> {
    let size = team.size();
    let mut offsets = Vec::with_capacity(size);
    let mut lens = Vec::with_capacity(size);
    let mut total = 0usize;
    for member in 0..size {
        let len = usize::try_from(team.scratch_value(team.pe(member)))
            .map_err(|_| Error::Usage("collect element count overflow"))?;
        offsets.push(total);
        lens.push(len);
        total = total
            .checked_add(len)
            .ok_or(Error::Usage("collect destination size overflow"))?;
    }
    let base = team.local(dest, total)?;
    // Every member tests the same range (the largest count, from the same
    // symmetric `source`), so the rejection is uniform.
    let widest = lens.iter().copied().max().unwrap_or(0);
    check_disjoint(
        source.as_ptr() as usize,
        widest,
        base,
        total,
        "collect source and dest overlap",
    )?;
    Ok((offsets, lens, base))
}

/// Concatenate every member's `source` into `dest` on every member, in
/// member order, where the byte count may differ per member (zero
/// included) (§shmem_collect, the `collect` routines).
///
/// Two allgather phases: first every member's byte count, through the
/// framework's per-PE scratch slots (see the module docs), from which
/// every member computes the same exclusive prefix sum; then the data,
/// member `k`'s block at byte `sum(len_0 .. len_{k-1})` of `dest`. `dest`
/// must hold the total. Each phase places the calling PE's own block
/// locally (a store into its own scratch slot, then [`place_own`]) before
/// its [`allgather`]. On return the calling PE's `dest` is complete and
/// `source` is reusable. Errors as [`broadcast`], except that the `dest`
/// range can only be checked after the count exchange. Likewise a
/// `source` that overlaps `dest` (no meaning in §shmem_collect) is
/// [`Error::Usage`] raised after the count exchange: every member tests
/// the range `[source, + the largest member count)`, so when every
/// member passes the same symmetric `source` and `dest` (§shmem_collect
/// requires it) all of them reject together. A member that rejects after
/// the count exchange puts no data but still sends and waits for the
/// data phase's signals, so the pair counts stay matched and later calls
/// are unaffected.
pub fn collect(
    dest: impl Into<SymAddr>,
    source: &[u8],
    pe_start: usize,
    log_pe_stride: u32,
    pe_size: usize,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let team = Team::new(hot, pe_start, log_pe_stride, pe_size)?;
        let index = team.index();
        let dest = dest.into();
        // Phase 1: the byte counts, one scratch slot per global PE.
        team.set_own_scratch(source.len() as u64);
        allgather(&team, |member| team.scratch_block(team.pe(member)))?;
        // Every error from here on is a function of the exchanged counts
        // and of `dest`/`source` (the same on every member under the
        // §shmem_collect argument rules), so every member raises it
        // together; it still runs the data phase's signals, with no data,
        // because that phase is what orders a later call's count writes
        // after this call's count reads (the scratch argument).
        let layout = data_layout(&team, dest, source);
        let (offsets, lens, base) = match layout {
            Ok(layout) => layout,
            Err(error) => {
                allgather(&team, |_| Block {
                    addr: dest,
                    local: 0,
                    len: 0,
                })?;
                return Err(error);
            }
        };
        let block = |member: usize| Block {
            addr: advance(dest, offsets[member]),
            local: base + offsets[member],
            len: lens[member],
        };
        // SAFETY: as in `fcollect`: the own block lies inside `dest`'s
        // range `[base, + total)`, which `data_layout` bounds-checked and
        // found disjoint from `[source, + widest)` (`widest >=
        // source.len()`, this PE's own count); no peer writes this PE's
        // own block.
        unsafe { place_own(block(index), source) };
        allgather(&team, block)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn coll_state_layout_is_signals_then_scratch() {
        assert_eq!(
            CollState::block_bytes(5).unwrap(),
            80 + 5 * REDUCE_SLOT_BYTES
        );
        assert!(matches!(
            CollState::block_bytes(usize::MAX),
            Err(Error::Usage(_))
        ));
        let state = CollState::new(64, 5);
        assert_eq!(state.signal_offset(0), 64);
        assert_eq!(state.signal_offset(4), 96);
        assert_eq!(state.scratch_offset(0), 104);
        assert_eq!(state.scratch_offset(4), 136);
        assert_eq!(state.reduce_offset(0), 144);
        assert_eq!(state.reduce_offset(4), 144 + 4 * REDUCE_SLOT_BYTES);
        // Every reduction element width divides a slot.
        assert!([2, 4, 8].iter().all(|w| REDUCE_SLOT_BYTES % w == 0));
        // The barrier's block precedes the collective block and the total
        // is what `init` reserves.
        assert_eq!(
            crate::barrier::SyncState::block_bytes(5).unwrap(),
            5 * 8 + 80 + 5 * REDUCE_SLOT_BYTES
        );
    }

    #[test]
    fn advance_stays_in_the_region() {
        assert_eq!(advance(SymAddr::heap(16), 8), SymAddr::heap(24));
        assert_eq!(advance(SymAddr::data(4), 4), SymAddr::data(8));
    }

    #[test]
    fn coalesce_merges_only_adjacent_nonempty_blocks() {
        let heap = |offset: usize, len: usize| Block {
            addr: SymAddr::heap(offset),
            local: 0x1000 + offset,
            len,
        };
        // Adjacent blocks merge; an empty block disappears and does not
        // break adjacency; a gap starts a new run.
        assert_eq!(
            coalesce([heap(0, 8), heap(8, 0), heap(8, 4), heap(16, 4)]),
            vec![heap(0, 12), heap(16, 4)]
        );
        // A cyclic wrap (member n-1 then member 0) is two runs.
        assert_eq!(
            coalesce([heap(24, 8), heap(0, 8)]),
            vec![heap(24, 8), heap(0, 8)]
        );
        // Strided scratch slots (8-byte blocks 16 bytes apart) never merge.
        assert_eq!(coalesce([heap(0, 8), heap(16, 8)]).len(), 2);
        // Same offsets in different segments never merge.
        let data = Block {
            addr: SymAddr::data(8),
            local: 0x1008,
            len: 8,
        };
        assert_eq!(coalesce([heap(0, 8), data]).len(), 2);
        assert!(coalesce([heap(0, 0)]).is_empty());
    }

    /// The binomial tree, exhaustively up to 130 ranks: every non-root
    /// rank has exactly one parent, which lists it as a child; the parent
    /// is a smaller rank (so the tree is acyclic and rooted at 0); rank
    /// `r` is `popcount(r)` hops from the root (at most `ceil(log2 n)`);
    /// children come largest subtree first.
    #[test]
    fn binomial_tree_is_a_spanning_tree_of_log_depth() {
        for size in 1..=130usize {
            let mut parent_of = vec![None; size];
            for rel in 0..size {
                let children: Vec<_> = binomial_children(rel, size).collect();
                assert!(children.windows(2).all(|w| w[0] > w[1]), "order");
                for child in children {
                    assert!(child < size && child > rel);
                    assert_eq!(parent_of[child].replace(rel), None, "two parents");
                    assert_eq!(binomial_parent(child), rel, "size {size}");
                }
            }
            assert_eq!(parent_of[0], None);
            let depth = |mut rel: usize| {
                let mut hops = 0;
                while rel != 0 {
                    rel = parent_of[rel].expect("every non-root rank is reached");
                    hops += 1;
                }
                hops
            };
            for rel in 0..size {
                assert_eq!(depth(rel), rel.count_ones() as usize, "size {size}");
            }
            let max = (0..size).map(depth).max().unwrap();
            assert!(max <= size.next_power_of_two().trailing_zeros() as usize);
        }
    }

    /// The allgather schedule, replayed round by round for every size up
    /// to 130: a member only forwards blocks it holds, never sends a
    /// block its receiver already holds (each block arrives once), the
    /// blocks it forwards are disjoint from the blocks it receives in the
    /// same round (no read/write overlap in `dest`), the sender/receiver
    /// pairing matches the barrier schedule's signal/wait pairing, and
    /// every member ends with all blocks.
    #[test]
    fn allgather_model_delivers_every_block_once() {
        for size in 1..=130usize {
            let mut held: Vec<BTreeSet<usize>> = (0..size).map(|i| BTreeSet::from([i])).collect();
            let pair = |index: usize, round: usize| schedule(index, size).nth(round).unwrap();
            for round in 0..schedule(0, size).count() {
                let mut incoming: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); size];
                for index in 0..size {
                    let (to, from) = pair(index, round);
                    let distance = (to + size - index) % size;
                    assert_eq!((index + size - from) % size, distance);
                    let (first, count) = allgather_round(index, size, distance);
                    let sent: BTreeSet<usize> = (0..count).map(|k| (first + k) % size).collect();
                    assert_eq!(sent.len(), count);
                    assert!(
                        sent.is_subset(&held[index]),
                        "size {size}: forwards a block it lacks"
                    );
                    assert!(
                        sent.is_disjoint(&held[to]),
                        "size {size}: duplicate delivery"
                    );
                    assert!(incoming[to].is_empty(), "two senders in one round");
                    incoming[to] = sent;
                }
                for (index, received) in incoming.iter().enumerate() {
                    let (to, _) = pair(index, round);
                    let distance = (to + size - index) % size;
                    let (first, count) = allgather_round(index, size, distance);
                    let sent: BTreeSet<usize> = (0..count).map(|k| (first + k) % size).collect();
                    assert!(
                        sent.is_disjoint(received),
                        "size {size}: reads a block it receives in the same round"
                    );
                }
                for (index, blocks) in incoming.into_iter().enumerate() {
                    held[index].extend(blocks);
                }
            }
            for (index, blocks) in held.iter().enumerate() {
                assert_eq!(blocks.len(), size, "size {size}: member {index} incomplete");
            }
        }
    }

    /// Every overlap of a non-empty source with a non-empty `dest` range
    /// is rejected (in-place, front, tail, containing, contained); empty
    /// ranges and exactly adjacent ranges are not.
    #[test]
    fn check_disjoint_rejects_every_overlap() {
        let overlaps =
            |source: usize, len: usize| check_disjoint(source, len, 100, 40, "o").is_err();
        for (source, len) in [
            (100, 8),
            (96, 8),
            (136, 8),
            (90, 60),
            (110, 4),
            (139, 1),
            (99, 2),
        ] {
            assert!(
                overlaps(source, len),
                "[{source}, +{len}) overlaps [100, +40)"
            );
        }
        for (source, len) in [(92, 8), (140, 8), (0, 100), (140, 1), (110, 0)] {
            assert!(!overlaps(source, len), "[{source}, +{len}) is disjoint");
        }
        assert!(check_disjoint(100, 8, 100, 0, "o").is_ok(), "empty dest");
        assert!(check_disjoint(usize::MAX - 4, 8, usize::MAX - 2, 2, "o").is_err());
    }

    /// The allgather precondition, structurally: for every size up to 130
    /// the first round of every member forwards exactly ONE block, its
    /// own — the block it must have placed locally before the call's
    /// first put, since nothing has been delivered to it yet.
    #[test]
    fn allgather_first_round_forwards_only_the_own_block() {
        for size in 2..=130usize {
            for index in 0..size {
                let (to, _) = schedule(index, size).next().expect("a first round");
                let distance = (to + size - index) % size;
                assert_eq!(
                    allgather_round(index, size, distance),
                    (index, 1),
                    "size {size}"
                );
            }
        }
    }

    /// Replay [`allgather`] at the byte level on `size` simulated PEs'
    /// `dest` buffers (pre-filled with a sentinel): optionally place each
    /// member's own block with the real [`place_own`], then for every
    /// round copy the real [`round_runs`] of every member out of ITS
    /// buffer (local memory, as `allgather` reads it) into the receiver's
    /// buffer at the same symmetric offset. Returns whether every buffer
    /// ends as the member-order concatenation with the sentinel tail
    /// intact.
    fn allgather_bytes_model(lens: &[usize], place: bool) -> bool {
        const SENTINEL: u8 = 0xEE;
        const OFFSET: usize = 64; // the simulated `dest` heap offset
        let size = lens.len();
        let offsets: Vec<usize> = lens
            .iter()
            .scan(0, |sum, &len| {
                let at = *sum;
                *sum += len;
                Some(at)
            })
            .collect();
        let total: usize = lens.iter().sum();
        let sources: Vec<Vec<u8>> = (0..size).map(|k| dvm_pattern(size, k, lens[k])).collect();
        let mut buffers: Vec<Vec<u8>> = vec![vec![SENTINEL; total + 8]; size];
        let ptrs: Vec<*mut u8> = buffers
            .iter_mut()
            .map(|buffer| buffer.as_mut_ptr())
            .collect();
        let (offsets, ptrs) = (&offsets, &ptrs);
        let block = |pe: usize| {
            move |member: usize| Block {
                addr: SymAddr::heap(OFFSET + offsets[member]),
                local: ptrs[pe] as usize + offsets[member],
                len: lens[member],
            }
        };
        if place {
            for (pe, source) in sources.iter().enumerate() {
                // SAFETY: inside `buffers[pe]` (offset + len <= total),
                // disjoint from the separately allocated `source`.
                unsafe { place_own(block(pe)(pe), source) };
            }
        }
        for round in 0..schedule(0, size).count() {
            let mut sends = Vec::new();
            for pe in 0..size {
                let (to, _) = schedule(pe, size).nth(round).unwrap();
                let distance = (to + size - pe) % size;
                for run in round_runs(pe, size, distance, block(pe)) {
                    // SAFETY: a run of whole blocks inside `buffers[pe]`.
                    let bytes =
                        unsafe { std::slice::from_raw_parts(run.local as *const u8, run.len) };
                    sends.push((to, run.addr.offset() as usize - OFFSET, bytes.to_vec()));
                }
            }
            for (to, at, bytes) in sends {
                // SAFETY: `at + len <= total`, inside `buffers[to]`.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptrs[to].add(at), bytes.len())
                };
            }
        }
        let expected: Vec<u8> = sources.concat().into_iter().chain([SENTINEL; 8]).collect();
        (0..size).all(|pe| {
            // SAFETY: `buffers[pe]` is `total + 8` bytes long.
            let observed = unsafe { std::slice::from_raw_parts(ptrs[pe], total + 8) };
            observed == expected.as_slice()
        })
    }

    /// The byte-level allgather model, fixed and variable (zero
    /// included) block lengths, every size up to 40: with the own block
    /// placed locally first every member ends complete; WITHOUT the
    /// placement (an own block not yet in place when the first round
    /// reads it — what a self-put not yet delivered would leave) the
    /// same replay ends wrong, for every size including 1 (the
    /// non-vacuity check). It replays the schedule sequentially; it does
    /// not exercise a transport or the signal/wait ordering.
    #[test]
    fn allgather_bytes_model_needs_the_own_block_in_place() {
        for size in 1..=40usize {
            let fixed = vec![5usize; size];
            let variable: Vec<usize> = (0..size)
                .map(|k| if k % 3 == 1 { 0 } else { k % 7 + 1 })
                .collect();
            for lens in [&fixed, &variable] {
                assert!(allgather_bytes_model(lens, true), "size {size} {lens:?}");
                assert!(
                    !allgather_bytes_model(lens, false),
                    "size {size}: vacuous without placement"
                );
            }
        }
    }

    #[test]
    fn collectives_require_initialization() {
        assert!(matches!(
            broadcast(0, &[0; 8], 0, 0, 0, 1),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(
            fcollect(0, &[0; 8], 0, 0, 1),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(
            collect(0, &[0; 8], 0, 0, 1),
            Err(Error::NotInitialized)
        ));
    }

    // ── DVM tests: run ONE per prterun invocation, e.g.
    // `prterun -np 3 <lib test binary> --ignored --exact --nocapture
    //  collective::tests::dvm_collectives_active_set_matrix` ──

    /// Symmetric allocation of `bytes`; returns the heap offset and this
    /// PE's local pointer. Every PE calls it in the same sequence.
    fn dvm_alloc(bytes: usize) -> (usize, *mut u8) {
        let ptr = crate::symheap::malloc(bytes).expect("symmetric allocation");
        let offset = ptr
            .offset_from(crate::symheap::heap_base().unwrap())
            .expect("offset");
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local pointer");
        (offset, local)
    }

    /// A volatile copy of `len` local bytes (written by peers' RMA).
    fn dvm_read(local: *const u8, len: usize) -> Vec<u8> {
        // SAFETY: callers read inside their own allocation.
        (0..len)
            .map(|i| unsafe { local.add(i).read_volatile() })
            .collect()
    }

    /// Fill `len` local bytes with `byte`.
    fn dvm_fill(local: *mut u8, len: usize, byte: u8) {
        // SAFETY: inside the caller's allocation; callers fill only
        // between barriers, when no peer writes it.
        unsafe { std::ptr::write_bytes(local, byte, len) };
    }

    /// The byte pattern member PE `pe` contributes at `step`.
    fn dvm_pattern(step: usize, pe: usize, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (step * 31 + pe * 7 + i) as u8 | 1)
            .collect()
    }

    /// Count mismatching bytes (no `{:?}` of large buffers).
    fn dvm_mismatches(observed: &[u8], expected: &[u8]) -> usize {
        assert_eq!(observed.len(), expected.len());
        observed
            .iter()
            .zip(expected)
            .filter(|(a, b)| a != b)
            .count()
    }

    /// The active sets the matrix drives on `n` PEs (those that fit): the
    /// full set, `PE_start != 0`, stride 2 from 0 and from 1 (a size-1
    /// set at np2/np3), the overlapping pairs `{0,1}` / `{1,2}`, and a
    /// stride-4 set.
    fn dvm_matrix_sets(n: usize) -> Vec<(usize, u32, usize)> {
        [
            (0, 0, n),
            (1, 0, n.saturating_sub(1)),
            (0, 1, n.div_ceil(2)),
            (1, 1, n / 2),
            (0, 0, 2),
            (1, 0, 2),
            (0, 2, n.div_ceil(4)),
        ]
        .into_iter()
        .filter(|&(start, log, size)| ActiveSet::new(start, log, size, n).is_ok())
        .collect()
    }

    /// Acceptance #1-#3 at the core level, on every set of
    /// [`dvm_matrix_sets`] plus each PE's own size-1 set: per set,
    /// [`broadcast`] with a rotating root (non-zero whenever the set has
    /// more than one member), [`fcollect`], and [`collect`] with per-member
    /// byte counts that include zero — back-to-back, no barrier between
    /// calls, each into its own `dest` region pre-filled with a sentinel.
    /// Every member checks its `dest` right after each call returns (the
    /// "dest complete on return" contract): the broadcast root's `dest` is
    /// still all sentinel, every other member's holds the root's data
    /// (each member's `source` is its own pattern, so forwarding the
    /// wrong buffer fails; a non-root forwards only in a set of four or
    /// more members, here np4's full set),
    /// and the collects hold every member's pattern at its member-order
    /// offset with the sentinel intact past the end. The `dest` regions
    /// are refilled only between `barrier_all`s (the §shmem_broadcast
    /// "dest ready" precondition is the user's).
    ///
    /// What it does NOT prove: anything at sizes beyond np4, or
    /// interleavings the scheduler never produced here (the in-process
    /// model tests cover the schedules exhaustively); and on Beast's UCX
    /// sm every put is complete at the target inside the call, so a
    /// missing fence before a signal would not be observable here.
    #[test]
    #[ignore = "requires a PMIx DVM (np2/np3/np4)"]
    fn dvm_collectives_active_set_matrix() {
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap();
        let mut sets = dvm_matrix_sets(n);
        // Each PE's own size-1 set (only that PE calls it).
        sets.push((me, 0, 1));
        const SENTINEL: u8 = 0xEE;
        const MAX: usize = 40; // largest per-member contribution, bytes
        // Three dest regions per set (broadcast, fcollect, collect), each
        // big enough for every member's largest block plus a tail guard.
        let region = MAX * n + 16;
        let (dests, dests_local) = dvm_alloc(sets.len() * 3 * region);
        let (_, source_local) = dvm_alloc(MAX);
        const ITERATIONS: usize = 12;
        let mut checked = 0usize;
        for iteration in 0..ITERATIONS {
            dvm_fill(dests_local, sets.len() * 3 * region, SENTINEL);
            crate::barrier::barrier_all().expect("barrier before the calls");
            for (slot, &(start, log, size)) in sets.iter().enumerate() {
                let set = ActiveSet::new(start, log, size, n).unwrap();
                let Some(index) = set.index_of(me) else {
                    continue;
                };
                let step = iteration * sets.len() + slot;
                let at = |which: usize| slot * 3 * region + which * region;

                // broadcast: the root rotates over the members (so it is
                // != 0 on most steps of a set with more than one member);
                // 8 * k + 4 bytes keeps 32-bit granularity. Every member
                // passes its OWN pattern as `source`, so a non-root that
                // forwarded its `source` instead of its `dest`, or bytes
                // from the wrong member, fails the check.
                let root = (step + 1) % size;
                let len = 8 * (step % 4) + 4;
                let mine = dvm_pattern(step, me, len);
                let data = dvm_pattern(step, set.member(root), len);
                broadcast(dests + at(0), &mine, root, start, log, size).expect("broadcast");
                let observed = dvm_read(unsafe { dests_local.add(at(0)) }, len + 8);
                let expected: Vec<u8> = if index == root {
                    vec![SENTINEL; len + 8]
                } else {
                    data.iter().copied().chain([SENTINEL; 8]).collect()
                };
                assert_eq!(
                    dvm_mismatches(&observed, &expected),
                    0,
                    "step {step} set ({start},{log},{size}) root {root}: PE {me} broadcast dest"
                );

                // fcollect: equal counts, here 12 bytes.
                let len = 12;
                let mine = dvm_pattern(step, me, len);
                fcollect(dests + at(1), &mine, start, log, size).expect("fcollect");
                let expected: Vec<u8> = (0..size)
                    .flat_map(|k| dvm_pattern(step, set.member(k), len))
                    .chain([SENTINEL; 8])
                    .collect();
                let observed = dvm_read(unsafe { dests_local.add(at(1)) }, expected.len());
                assert_eq!(
                    dvm_mismatches(&observed, &expected),
                    0,
                    "step {step} set ({start},{log},{size}): PE {me} fcollect dest"
                );

                // collect: per-member counts of 0 or 4..=MAX bytes,
                // rotating with the step, so some members contribute 0.
                let count_of = |k: usize| {
                    if (k + step) % 3 == 0 {
                        0
                    } else {
                        4 * ((k + step) % (MAX / 4)) + 4
                    }
                };
                let mine = dvm_pattern(step, me, count_of(index));
                // SAFETY: inside this PE's `MAX`-byte source allocation.
                unsafe { std::ptr::copy_nonoverlapping(mine.as_ptr(), source_local, mine.len()) };
                // SAFETY: the bytes just written; no peer writes `source`.
                let source = unsafe { std::slice::from_raw_parts(source_local, mine.len()) };
                collect(dests + at(2), source, start, log, size).expect("collect");
                let expected: Vec<u8> = (0..size)
                    .flat_map(|k| dvm_pattern(step, set.member(k), count_of(k)))
                    .chain([SENTINEL; 8])
                    .collect();
                let observed = dvm_read(unsafe { dests_local.add(at(2)) }, expected.len());
                assert_eq!(
                    dvm_mismatches(&observed, &expected),
                    0,
                    "step {step} set ({start},{log},{size}): PE {me} collect dest"
                );
                checked += 1;
            }
            crate::barrier::barrier_all().expect("barrier after the calls");
        }
        // Usage errors are raised before anything is posted.
        assert!(matches!(
            broadcast(dests, &[0; 8], n, 0, 0, n),
            Err(Error::Usage(_))
        ));
        assert!(matches!(
            fcollect(dests, &[0; 8], 0, 0, n + 1),
            Err(Error::Usage(_))
        ));
        if n > 1 {
            let outside = if me == 0 { (1, 0, n - 1) } else { (0, 0, me) };
            assert!(matches!(
                collect(dests, &[0; 8], outside.0, outside.1, outside.2),
                Err(Error::Usage(_))
            ));
        }
        // A `source` overlapping `dest` (§shmem_collect gives it no
        // meaning) is a usage error on every member — fcollect before
        // anything is posted, collect after its count exchange — and the
        // pair counts stay matched, so the checked calls after it succeed.
        // Every member passes the same symmetric `source` (here inside the
        // `dests` allocation, which is far larger than `2 * total`).
        let len = 12;
        let total = len * n;
        dvm_fill(dests_local, 2 * total + 8, SENTINEL);
        crate::barrier::barrier_all().expect("barrier before the overlap checks");
        // SAFETY: `[at, + bytes)` lies inside the `dests` allocation, which
        // no peer writes while these slices are live (the overlapping
        // calls are rejected before any data is put; the adjacent call's
        // puts land in `[dests, + total)` only).
        let symmetric = |at: usize, bytes: usize| unsafe {
            std::slice::from_raw_parts(dests_local.add(at), bytes)
        };
        for (at, what) in [(0, "in place"), (total - 4, "tail"), (total / 2, "middle")] {
            assert!(
                matches!(
                    fcollect(dests, symmetric(at, len), 0, 0, n),
                    Err(Error::Usage(_))
                ),
                "PE {me}: fcollect with a {what} overlapping source"
            );
        }
        assert!(matches!(
            collect(dests, symmetric(total - 4, len), 0, 0, n),
            Err(Error::Usage(_))
        ));
        // Only member 0 contributes, and its source overlaps; the members
        // with an empty `source` at the same address reject too.
        let mine = if me == 0 { len } else { 0 };
        assert!(
            matches!(
                collect(dests, symmetric(len - 4, mine), 0, 0, n),
                Err(Error::Usage(_))
            ),
            "PE {me}: collect rejection is uniform"
        );
        // Exactly adjacent (`source` right past `dest`): accepted.
        let pattern = dvm_pattern(7, me, len);
        // SAFETY: inside the `dests` allocation, between barriers.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), dests_local.add(total), len) };
        crate::barrier::barrier_all().expect("barrier before the adjacent call");
        fcollect(dests, symmetric(total, len), 0, 0, n).expect("adjacent fcollect");
        let expected: Vec<u8> = (0..n)
            .flat_map(|k| dvm_pattern(7, k, len))
            .chain(pattern.iter().copied())
            .collect();
        assert_eq!(
            dvm_mismatches(&dvm_read(dests_local, total + len), &expected),
            0,
            "PE {me}: adjacent fcollect dest (and its untouched source)"
        );
        crate::barrier::barrier_all().expect("barrier before the last collect");
        collect(dests, &pattern, 0, 0, n).expect("collect after the rejections");
        assert_eq!(
            dvm_mismatches(&dvm_read(dests_local, total), &expected[..total]),
            0,
            "PE {me}: collect after the rejections"
        );
        eprintln!(
            "PE {me}/{n}: {checked} checked steps (3 collectives each) over {} sets",
            sets.len()
        );
        crate::barrier::barrier_all().expect("final barrier");
        crate::init::finalize().expect("PMIx finalize");
    }

    /// The O(n) baselines for the latency comparison: the root puts to
    /// every member; every member puts its block to every member. Same
    /// primitives and pair counts as the real schedules (one signal per
    /// pair per call), so they can run on the same channel.
    fn linear_broadcast(dest: usize, source: &[u8], root: usize, size: usize) -> Result<()> {
        crate::init::with_hot(|hot| {
            let team = Team::new(hot, 0, 0, size)?;
            if team.index() == root {
                for member in (0..size).filter(|&member| member != root) {
                    team.put(member, source, SymAddr::heap(dest))?;
                    team.signal(member)?;
                }
            } else {
                team.wait(root)?;
            }
            Ok(())
        })
    }

    fn linear_fcollect(dest: usize, source: &[u8], size: usize) -> Result<()> {
        crate::init::with_hot(|hot| {
            let team = Team::new(hot, 0, 0, size)?;
            let len = source.len();
            let at = SymAddr::heap(dest + team.index() * len);
            // The own block is a local copy, as in `fcollect`.
            let base = team.local(SymAddr::heap(dest), size * len)?;
            let own = Block {
                addr: at,
                local: base + team.index() * len,
                len,
            };
            check_disjoint(source.as_ptr() as usize, len, base, size * len, "overlap")?;
            // SAFETY: inside the bounds-checked `dest`, disjoint from
            // `source` (checked); peers write only their own blocks.
            unsafe { place_own(own, source) };
            for member in (0..size).filter(|&member| member != team.index()) {
                team.put(member, source, at)?;
                team.signal(member)?;
            }
            for member in (0..size).filter(|&member| member != team.index()) {
                team.wait(member)?;
            }
            Ok(())
        })
    }

    /// Latency comparison (not an assertion test; run with `--nocapture`):
    /// the binomial [`broadcast`] vs the linear root fan-out, and the
    /// dissemination [`fcollect`] vs the linear all-to-all-puts baseline,
    /// over the whole job, 8-byte and 4 KiB payloads. Rounds alternate
    /// which variant goes first; PE 0 prints per-round values and medians.
    /// A `barrier_all` separates every call so the number is a per-call
    /// latency (barrier included, identical for both variants). Numbers
    /// from a shared host are indicative only.
    #[test]
    #[ignore = "requires a PMIx DVM; run with --nocapture"]
    fn dvm_collectives_latency_tree_vs_linear() {
        use std::time::Instant;
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().unwrap();
        let n = crate::init::n_pes().unwrap();
        const ROUNDS: usize = 7;
        const CALLS: usize = 500;
        let (dest, _) = dvm_alloc(4096 * n);
        let median = |values: &mut Vec<f64>| {
            values.sort_by(|a, b| a.partial_cmp(b).unwrap());
            values[values.len() / 2]
        };
        for bytes in [8usize, 4096] {
            let source = vec![0x5Au8; bytes];
            type Run<'a> = &'a dyn Fn() -> Result<()>;
            let variants: [(&str, Run, Run); 2] = [
                (
                    "broadcast",
                    &|| broadcast(dest, &source, n - 1, 0, 0, n),
                    &|| linear_broadcast(dest, &source, n - 1, n),
                ),
                ("fcollect", &|| fcollect(dest, &source, 0, 0, n), &|| {
                    linear_fcollect(dest, &source, n)
                }),
            ];
            for (name, tree, linear) in variants {
                let time = |run: Run| {
                    crate::barrier::barrier_all().unwrap();
                    let start = Instant::now();
                    for _ in 0..CALLS {
                        run().unwrap();
                        crate::barrier::barrier_all().unwrap();
                    }
                    start.elapsed().as_nanos() as f64 / CALLS as f64 / 1_000.0
                };
                let (mut trees, mut linears) = (Vec::new(), Vec::new());
                for round in 0..ROUNDS {
                    if round % 2 == 0 {
                        trees.push(time(tree));
                        linears.push(time(linear));
                    } else {
                        linears.push(time(linear));
                        trees.push(time(tree));
                    }
                }
                if me == 0 {
                    println!("np{n} {name} {bytes} B tree   us/call per round: {trees:.2?}");
                    println!("np{n} {name} {bytes} B linear us/call per round: {linears:.2?}");
                    let (tree, linear) = (median(&mut trees), median(&mut linears));
                    println!(
                        "np{n} {name} {bytes} B MEDIAN tree {tree:.2} us | linear {linear:.2} us \
                         (barrier_all per call included)"
                    );
                }
            }
        }
        crate::barrier::barrier_all().unwrap();
        crate::init::finalize().expect("PMIx finalize");
    }
}
