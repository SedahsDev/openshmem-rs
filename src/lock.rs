//! Distributed mutual-exclusion locks on a symmetric `long` (#79):
//! [`set_lock`], [`clear_lock`] and [`test_lock`] (§shmem_lock).
//!
//! §shmem_lock: the lock is a symmetric data object of type `long`, zero on
//! every PE before its first use and touched only through these routines;
//! `shmem_set_lock` waits for the lock and "waiting PEs are assured of
//! getting the lock in a first-come, first-served manner";
//! `shmem_clear_lock` releases it "after ensuring that all local and remote
//! stores initiated in the critical region are complete"; `shmem_test_lock`
//! sets the lock only if it is clear and "returns without waiting"
//! otherwise. A test-and-set spin lock is not FCFS, so the algorithm is a
//! queue lock.
//!
//! ## Algorithm: an MCS queue lock inside the one symmetric `long`
//!
//! Every PE owns its own copy of the symmetric lock variable, so the 8
//! bytes give one 8-byte slot per PE without any library-side storage.
//! The slot is split into two naturally aligned 32-bit words, each
//! updated only by 32-bit transport AMOs:
//!
//! | Bytes | Word | Meaningful on | Contents |
//! |---|---|---|---|
//! | `[0, 4)` | **tail** | the home PE ([`HOME_PE`], PE 0) only | `0` = no holder and no waiter; otherwise `pe + 1` of the PE that arrived last |
//! | `[4, 8)` | **node** | every PE (its own copy) | bit 31 = `SIGNAL` (the predecessor has handed the lock to this PE); bits 0..=30 = `next`, `pe + 1` of this PE's successor in the queue, `0` = none yet |
//!
//! A zero-initialized `long` is the empty, unlocked state on every PE,
//! which is exactly the initialization the specification mandates (no
//! other initialization call exists in 1.3). The tail word of a non-home
//! PE is never touched. The `pe + 1` encoding needs the job size to fit in
//! 31 bits; larger jobs are rejected with [`Error::Usage`].
//!
//! With `me = pe + 1` (all words below are AMO targets; "own" means this
//! PE's copy, still addressed through the transport):
//!
//! - **acquire** ([`set_lock`]): `prev = fetch_swap(tail@home, me)`. If
//!   `prev == 0` the lock was free and this PE holds it. Otherwise
//!   `or(node@prev, me)` links this PE behind its predecessor, then the
//!   PE waits until its own node has `SIGNAL` set and clears it with
//!   `xor(node@own, SIGNAL)`.
//! - **try-acquire** ([`test_lock`]): `fetch_cswap(tail@home, 0 -> me)`;
//!   acquired iff the old value was `0`.
//! - **release** ([`clear_lock`]): `quiet`, then
//!   `fetch_cswap(tail@home, me -> 0)`. If the old value was `me`, no PE
//!   arrived after this one and the lock is now free. Otherwise the PE
//!   waits until its own node's `next` is nonzero, clears it with
//!   `xor(node@own, next)`, and hands the lock over with
//!   `or(node@next, SIGNAL)`.
//!
//! The home PE is PE 0 for every lock: it exists in every job and needs no
//! agreement. Every lock's arrivals therefore serialize at PE 0's
//! transport (one AMO per acquire/try/release); a waiter spins only on its
//! OWN copy, so waiting creates no remote traffic.
//!
//! ## Correctness argument
//!
//! Let an **arrival** be an acquire's swap on the tail word, or a
//! try-acquire's cswap that succeeds. AMOs on one object are atomic with
//! respect to each other (§Execution Model, Atomicity Guarantees, all
//! within this crate's one atomic domain — locked decision #72: every AMO
//! here, the self-targeted ones on the home PE and on a PE's own node
//! included, goes through the transport), so the arrivals of one lock are
//! totally ordered.
//!
//! 1. **Queue = arrival order.** The tail always holds the last arrival
//!    since the lock was last free, and each acquire's swap returns the
//!    arrival immediately before it (`prev`). So the PEs that arrived
//!    since the lock was last free form a chain in arrival order, each
//!    linked (by its own `or` into `prev`'s next) behind its predecessor.
//!    A release resets the tail to `0` only through its cswap, which
//!    succeeds only when the releaser is still the last arrival, i.e. the
//!    chain is exactly the releaser and nobody waits.
//! 2. **Mutual exclusion.** Invariant: at most one PE holds the lock, and
//!    it is the head of the chain. A PE returns from acquire only when its
//!    swap returned `0` (the chain was empty, so there was no holder), or
//!    when its own `SIGNAL` was set — which only its predecessor does, as
//!    the LAST step of the predecessor's release. A successful try-acquire
//!    found the tail `0` (no holder, no chain). A release whose cswap
//!    succeeds empties the chain; one whose cswap fails moves the head to
//!    its successor.
//! 3. **FCFS (§shmem_set_lock).** The lock passes only from a holder to
//!    the next PE in the chain, i.e. in arrival order (1). A try-acquire
//!    succeeds only on an empty chain, so it never overtakes a waiter; a
//!    PE's place is fixed at its arrival AMO, the only order the
//!    specification can mean for concurrent arrivals. That order is the
//!    order in which the HOME PE's transport applies the arrival AMOs. On
//!    transports without passive-target progress (UCX `tcp`, libfabric
//!    `tcp;ofi_rxm`, in the default build; #59) a home PE that computes
//!    outside the library applies the arrivals pending at it only at its
//!    next library call, in the order it then reads them, so wall-clock
//!    call order and arrival order can differ there; the opt-in
//!    `progress-thread` feature closes that gap (UCX and libfabric).
//! 4. **No lost wakeup.** If a release's cswap fails, some acquire's swap
//!    followed the releaser's arrival, and the FIRST such swap returned the
//!    releaser's id: that PE links itself into the releaser's `next`, for
//!    which the releaser waits. If the cswap succeeds, nobody followed,
//!    and the next arrival's swap returns `0` and takes the free lock
//!    directly. `SIGNAL` stays set in the successor's node until the
//!    successor consumes it, so a hand-over that happens before the
//!    successor starts waiting is not lost.
//! 5. **Clean reuse.** A PE's node is `0` whenever the PE is outside the
//!    lock routines: acquire clears `SIGNAL` before returning, and release
//!    clears `next` before handing over (a holder that released through a
//!    successful cswap never had a `next`). Both clears are strict AMOs
//!    (complete before the call returns), so they precede this PE's next
//!    arrival and therefore any `or` a later successor makes into its
//!    node. `SIGNAL` and `next` are disjoint bits and every update is an
//!    `or`/`xor` of bits the updater owns, so concurrent updates from the
//!    predecessor and the successor commute.
//! 6. **`test_lock` never waits and never enqueues.** It is one cswap: no
//!    wait loop, and a failing cswap leaves the tail unchanged, so the
//!    caller is in no chain.
//!
//! `tests::model_*` run these very functions ([`acquire`], [`release`],
//! [`try_acquire`]) on threads over an in-memory model of the words, and
//! assert mutual exclusion, the exact final count of an unsynchronized
//! counter, acquisition order == arrival order, and all-zero words at the
//! end; a negative control shows the checks catch a broken acquire.
//!
//! ## Completion on release (§shmem_clear_lock)
//!
//! [`clear_lock`] calls [`crate::rma::quiet`] — completing every put and
//! AMO this PE issued, to every PE — and a `SeqCst` fence (this PE's
//! plain local stores) BEFORE the AMO that releases the lock, so the next
//! holder, which can only acquire after that AMO, observes them.
//!
//! ## Progress and locking
//!
//! The two waits (acquire's `SIGNAL`, release's `next`) are
//! [`crate::sync::progress_until`]: one transport progress round plus one
//! `Acquire` load of this PE's own node word per iteration, with the
//! worker lock taken per iteration (never across the wait) under the
//! `progress-thread` feature. The AMOs use the strict family (complete in
//! the call), so no lock-protocol AMO is left in flight for a later quiet
//! to finish. Each of them also runs at least one transport progress
//! round, even when the transport completes it immediately (the
//! crate-level progress guarantee, #102), so a home PE spinning on
//! [`test_lock`] of a lock it homes keeps applying the other PEs' lock
//! AMOs. A local atomic LOAD of the node is not an AMO (see the
//! `sync` module docs); every read-modify-write of a lock word, the
//! clearing of a PE's own bits included, is a transport AMO.
//!
//! ## Contract
//!
//! The lock must be an 8-byte, naturally aligned symmetric object (heap or
//! data segment) that is zero on every PE before its first use and is
//! accessed only by these routines (§shmem_lock notes). Releasing a lock
//! this PE does not hold, or acquiring one it already holds, is undefined
//! in the specification; a release of a lock nobody holds is reported as
//! [`Error::Usage`], the other misuses may hang. On the FUNNELED path
//! every call happens on the init thread. At SERIALIZED another thread
//! may call when the first is outside the library, not concurrently.
//!
//! ## Errors: the lock survives only those raised before its first AMO
//!
//! An `Err` from [`set_lock`], [`clear_lock`] or [`test_lock`] is one of:
//!
//! - **Raised before any lock-word AMO**: [`Error::NotInitialized`] and the
//!   [`Error::Usage`] checks of the lock address and job size. No lock
//!   word was touched; the lock is as it was before the call. The same
//!   holds for [`clear_lock`]'s "not set" [`Error::Usage`] (its cswap found
//!   the tail `0` and replaced nothing) and for an error from its `quiet`,
//!   which comes before the releasing cswap: this PE still holds the lock,
//!   and whether its critical-region stores completed is unknown.
//! - **A transport error from a lock AMO** (the tail swap or cswap, a link
//!   or hand-over `or`, a clearing `xor`): the lock is left in an
//!   unspecified state and nothing repairs it. A failed tail AMO may still
//!   have been applied, so this PE may be queued, or even hold the lock,
//!   without knowing it; its predecessor may wait forever in release for
//!   a link that never comes, and every later arrival queues behind a PE
//!   that will never hand over. The MCS queue has no abort step that could
//!   unlink a PE, and a retry arrives a second time. Such a lock must not
//!   be used again by any PE, and the error should end the job. The C API
//!   does exactly that: every lock routine passes its result to the shim's
//!   `check`, which terminates the job on any error
//!   (`shmem::init::global_exit(1)`).

use std::sync::atomic::{AtomicU32, Ordering};

use crate::addr::{Segment, SymAddr};
use crate::error::{Error, Result};

/// The PE whose copy of a lock holds its tail word (see the module docs).
pub const HOME_PE: usize = 0;

/// Size in bytes of a lock object (a C `long` on LP64).
pub const LOCK_BYTES: usize = 8;

/// Byte offset of the tail word inside the lock object.
const TAIL_BYTE: u64 = 0;
/// Byte offset of the node word inside the lock object.
const NODE_BYTE: u64 = 4;
/// The node's hand-over bit.
const SIGNAL: u32 = 1 << 31;
/// The node's successor field (`pe + 1`, `0` = none).
const NEXT_MASK: u32 = SIGNAL - 1;

/// The word operations the lock protocol is written against, from ONE
/// PE's point of view. PE ids are encoded `pe + 1` (`0` = none).
///
/// The production implementation ([`TransportWords`]) maps every method
/// onto a strict transport AMO and the progress-driving wait; the tests
/// map them onto an in-memory model so the protocol functions below run
/// unchanged under a thread interleaving.
trait LockWords {
    /// This PE's encoded id.
    fn me(&self) -> u32;
    /// Swap `value` into the home tail word, returning the old value.
    fn tail_exchange(&mut self, value: u32) -> Result<u32>;
    /// Replace the home tail word with `replacement` if it equals
    /// `expected`, returning the old value.
    fn tail_compare_replace(&mut self, expected: u32, replacement: u32) -> Result<u32>;
    /// Atomically OR `bits` into the node word of PE `id`.
    fn node_or(&mut self, id: u32, bits: u32) -> Result<()>;
    /// Atomically XOR `bits` into this PE's own node word.
    fn own_node_xor(&mut self, bits: u32) -> Result<()>;
    /// Wait until `until(own node word)` holds; return the word that
    /// satisfied it.
    fn own_node_wait(&mut self, until: impl FnMut(u32) -> bool) -> Result<u32>;
}

/// Acquire (see the module docs, "acquire").
fn acquire<W: LockWords>(words: &mut W) -> Result<()> {
    let me = words.me();
    let prev = words.tail_exchange(me)?;
    if prev == 0 {
        return Ok(());
    }
    words.node_or(prev, me)?;
    words.own_node_wait(|node| node & SIGNAL != 0)?;
    words.own_node_xor(SIGNAL)
}

/// Try-acquire (see the module docs): `true` when this call set the lock.
fn try_acquire<W: LockWords>(words: &mut W) -> Result<bool> {
    let me = words.me();
    Ok(words.tail_compare_replace(0, me)? == 0)
}

/// Release, without the quiet (see the module docs, "release").
fn release<W: LockWords>(words: &mut W) -> Result<()> {
    let me = words.me();
    match words.tail_compare_replace(me, 0)? {
        old if old == me => return Ok(()),
        0 => return Err(Error::Usage("shmem_clear_lock on a lock that is not set")),
        _ => {}
    }
    let node = words.own_node_wait(|node| node & NEXT_MASK != 0)?;
    let next = node & NEXT_MASK;
    words.own_node_xor(next)?;
    words.node_or(next, SIGNAL)
}

/// One PE's transport-backed view of one lock (see [`LockWords`]).
struct TransportWords {
    me: u32,
    tail: SymAddr,
    node: SymAddr,
    /// This PE's local address of its own node word.
    node_local: usize,
}

/// `addr` advanced by `bytes` inside its region.
fn word_at(addr: SymAddr, bytes: u64) -> SymAddr {
    let offset = addr.offset() + bytes;
    match addr.segment() {
        Segment::Heap => SymAddr::heap(offset as usize),
        Segment::Data => SymAddr::data(offset),
    }
}

impl TransportWords {
    /// Validate `lock` against this PE's registered regions and the job
    /// size, and locate this PE's own node word.
    fn new(lock: SymAddr) -> Result<Self> {
        crate::init::with_hot(|hot| {
            if hot.size > NEXT_MASK as usize {
                return Err(Error::Usage(
                    "the job has too many PEs for the lock word encoding (2^31 - 1 at most)",
                ));
            }
            let (base, size) = match lock.segment() {
                Segment::Heap => (hot.heap_base as usize, hot.heap_capacity),
                Segment::Data => (hot.data_base as usize, hot.data_size),
            };
            let offset = usize::try_from(lock.offset())
                .map_err(|_| Error::Usage("lock offset is out of range"))?;
            if offset.checked_add(LOCK_BYTES).is_none_or(|end| end > size) {
                return Err(Error::Usage(
                    "lock is not an 8-byte object inside the symmetric heap or data segment",
                ));
            }
            let local = base + offset;
            if local % std::mem::align_of::<i64>() != 0 {
                return Err(Error::Usage("lock is not naturally aligned for a long"));
            }
            Ok(Self {
                me: hot.rank + 1,
                tail: word_at(lock, TAIL_BYTE),
                node: word_at(lock, NODE_BYTE),
                node_local: local + NODE_BYTE as usize,
            })
        })
    }

    /// Decode an encoded id into a PE number.
    fn pe(id: u32) -> usize {
        id as usize - 1
    }
}

impl LockWords for TransportWords {
    fn me(&self) -> u32 {
        self.me
    }

    fn tail_exchange(&mut self, value: u32) -> Result<u32> {
        crate::rma::atomic_fswap(HOME_PE, self.tail, value)
    }

    fn tail_compare_replace(&mut self, expected: u32, replacement: u32) -> Result<u32> {
        crate::rma::atomic_fcswap(HOME_PE, self.tail, expected, replacement)
    }

    fn node_or(&mut self, id: u32, bits: u32) -> Result<()> {
        crate::rma::atomic_or(Self::pe(id), self.node, bits)
    }

    fn own_node_xor(&mut self, bits: u32) -> Result<()> {
        crate::rma::atomic_xor(Self::pe(self.me), self.node, bits)
    }

    fn own_node_wait(&mut self, mut until: impl FnMut(u32) -> bool) -> Result<u32> {
        // SAFETY: `node_local` is this PE's copy of the lock's node word:
        // `new` checked that the 8-byte lock lies inside a region this PE
        // registered (heap or data segment, mapped until `finalize`, which
        // the finalize ordering rule keeps from running concurrently with
        // this call: `finalize` is the program's last library call
        // (`shmem_finalize.tex`), at every thread level) and
        // that it is 8-aligned, so `+ 4` is a 4-aligned `u32`. Peers and
        // this PE update the word only through transport AMOs, and the
        // §shmem_lock contract forbids any other access to the lock.
        let node = unsafe { AtomicU32::from_ptr(self.node_local as *mut u32) };
        let mut seen = 0;
        crate::sync::progress_until(|| {
            seen = node.load(Ordering::Acquire);
            until(seen)
        })?;
        Ok(seen)
    }
}

/// Acquire the lock at `lock`, waiting until it is free; waiting PEs get
/// it in first-come, first-served order (§shmem_set_lock).
///
/// `lock` is the symmetric address of an 8-byte, 8-aligned object (a C
/// `long`; a plain `usize` is a heap offset) that is zero on every PE
/// before its first use and is accessed only by this module. See the
/// module docs for the algorithm, the lock-word encoding and the
/// correctness argument.
///
/// # Errors
///
/// [`Error::NotInitialized`] outside `init`..`finalize`;
/// [`Error::Usage`] for a lock outside the registered regions, a
/// misaligned lock, or a job too large for the encoding (all raised before
/// any AMO; the lock is untouched); transport errors from the AMOs, after
/// which the lock is unusable and must not be retried by any PE (module
/// docs, "Errors").
pub fn set_lock(lock: impl Into<SymAddr>) -> Result<()> {
    acquire(&mut TransportWords::new(lock.into())?)
}

/// Release the lock at `lock`, previously acquired by this PE through
/// [`set_lock`] or [`test_lock`], after completing every put and AMO this
/// PE issued (a [`crate::rma::quiet`]) and fencing its local stores
/// (§shmem_clear_lock).
///
/// When another PE is queued behind this one, the call waits (driving
/// progress) until that PE has linked itself in, then hands the lock to
/// it.
///
/// # Errors
///
/// As [`set_lock`], plus [`Error::Usage`] when the lock is not set at all
/// (nothing changed). An error from the quiet comes before the release, so
/// this PE still holds the lock.
pub fn clear_lock(lock: impl Into<SymAddr>) -> Result<()> {
    let mut words = TransportWords::new(lock.into())?;
    crate::rma::quiet()?;
    std::sync::atomic::fence(Ordering::SeqCst);
    release(&mut words)
}

/// Acquire the lock at `lock` only if it is currently clear, without
/// waiting (§shmem_test_lock). Returns `true` when this call set the
/// lock (C: `0`) and `false` when the lock was set (C: `1`); a `false`
/// call leaves no trace (it does not join the queue).
///
/// # Errors
///
/// As [`set_lock`]: after a transport error from the cswap, this PE may
/// hold the lock without knowing it, so the lock is unusable.
pub fn test_lock(lock: impl Into<SymAddr>) -> Result<bool> {
    try_acquire(&mut TransportWords::new(lock.into())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    #[test]
    fn encoding_constants_are_disjoint_and_cover_the_word() {
        assert_eq!(SIGNAL & NEXT_MASK, 0);
        assert_eq!(SIGNAL | NEXT_MASK, u32::MAX);
        assert_eq!(TAIL_BYTE % 4, 0);
        assert_eq!(NODE_BYTE % 4, 0);
        assert_eq!(NODE_BYTE + 4, LOCK_BYTES as u64);
        assert_eq!(LOCK_BYTES, std::mem::size_of::<std::ffi::c_long>());
    }

    #[test]
    fn word_addresses_stay_in_their_region() {
        assert_eq!(word_at(SymAddr::heap(64), NODE_BYTE), SymAddr::heap(68));
        assert_eq!(word_at(SymAddr::data(8), TAIL_BYTE), SymAddr::data(8));
        assert_eq!(word_at(SymAddr::data(8), NODE_BYTE), SymAddr::data(12));
    }

    #[test]
    fn lock_routines_require_initialization() {
        assert!(matches!(set_lock(0usize), Err(Error::NotInitialized)));
        assert!(matches!(clear_lock(0usize), Err(Error::NotInitialized)));
        assert!(matches!(test_lock(0usize), Err(Error::NotInitialized)));
    }

    // ── In-memory model: the real protocol functions on threads ──

    /// Which acquire the model runs: the real one, or a deliberately
    /// broken one for the negative control.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Variant {
        Real,
        /// Returns right after linking behind the predecessor, without
        /// waiting for the hand-over.
        SkipWait,
    }

    /// The shared model state, all under ONE mutex: each [`LockWords`]
    /// method is one critical section, i.e. one atomic AMO.
    struct ModelState {
        /// The home PE's tail word.
        tail: u32,
        /// Every PE's node word, indexed by PE.
        nodes: Vec<u32>,
        /// The PE inside the critical section, if any.
        holder: Option<u32>,
        /// Arrival order: encoded ids, in tail-AMO order.
        arrivals: Vec<u32>,
        /// Acquisition order: encoded ids, in critical-section-entry order.
        acquisitions: Vec<u32>,
        /// Queue hand-overs (`SIGNAL` ors): evidence the run contended.
        handovers: u64,
        /// The first violation seen (stops every thread).
        violation: Option<String>,
    }

    struct Model {
        state: Mutex<ModelState>,
        /// The unsynchronized shared counter: read and written in two
        /// separate critical sections, so overlapping holders lose
        /// updates.
        counter: Mutex<u64>,
    }

    impl Model {
        fn new(n_pes: usize) -> Self {
            Self {
                state: Mutex::new(ModelState {
                    tail: 0,
                    nodes: vec![0; n_pes],
                    holder: None,
                    arrivals: Vec::new(),
                    acquisitions: Vec::new(),
                    handovers: 0,
                    violation: None,
                }),
                counter: Mutex::new(0),
            }
        }

        fn state(&self) -> MutexGuard<'_, ModelState> {
            self.state.lock().unwrap()
        }

        fn fail(&self, message: String) {
            let mut state = self.state();
            state.violation.get_or_insert(message);
        }
    }

    /// A tiny deterministic generator (no dev-dependencies).
    struct Lcg(u64);
    impl Lcg {
        fn below(&mut self, bound: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % bound
        }
        /// Yield a random number of times (widens interleavings).
        fn jitter(&mut self) {
            for _ in 0..self.below(4) {
                std::thread::yield_now();
            }
        }
    }

    struct ModelWords {
        model: Arc<Model>,
        me: u32,
        rng: Lcg,
        deadline: Instant,
    }

    impl ModelWords {
        fn amo<T>(&mut self, op: impl FnOnce(&mut ModelState) -> T) -> Result<T> {
            self.rng.jitter();
            let mut state = self.model.state();
            if state.violation.is_some() {
                return Err(Error::Internal("model stopped"));
            }
            Ok(op(&mut state))
        }
    }

    impl LockWords for ModelWords {
        fn me(&self) -> u32 {
            self.me
        }
        fn tail_exchange(&mut self, value: u32) -> Result<u32> {
            self.amo(|state| {
                state.arrivals.push(value);
                std::mem::replace(&mut state.tail, value)
            })
        }
        fn tail_compare_replace(&mut self, expected: u32, replacement: u32) -> Result<u32> {
            self.amo(|state| {
                let old = state.tail;
                if old == expected {
                    state.tail = replacement;
                    if expected == 0 {
                        // A successful try-acquire is an arrival.
                        state.arrivals.push(replacement);
                    }
                }
                old
            })
        }
        fn node_or(&mut self, id: u32, bits: u32) -> Result<()> {
            self.amo(|state| {
                state.handovers += u64::from(bits == SIGNAL);
                state.nodes[id as usize - 1] |= bits;
            })
        }
        fn own_node_xor(&mut self, bits: u32) -> Result<()> {
            let me = self.me as usize - 1;
            self.amo(|state| state.nodes[me] ^= bits)
        }
        fn own_node_wait(&mut self, mut until: impl FnMut(u32) -> bool) -> Result<u32> {
            let me = self.me as usize - 1;
            loop {
                let node = self.amo(|state| state.nodes[me])?;
                if until(node) {
                    return Ok(node);
                }
                if Instant::now() > self.deadline {
                    self.model.fail(format!(
                        "PE {me}: wait exceeded the deadline (lost wakeup?)"
                    ));
                    return Err(Error::Internal("model deadline"));
                }
                std::thread::yield_now();
            }
        }
    }

    /// Run `iterations` lock/unlock rounds on each of `n_pes` threads.
    /// Every third round of each PE uses try-acquire (retrying until it
    /// succeeds) instead of acquire. The critical section checks the
    /// holder slot, records the acquisition, and increments the
    /// unsynchronized counter. All threads start their rounds together
    /// (a start barrier), so the run is contended even where thread spawn
    /// is slow relative to a round. Returns the number of queue
    /// hand-overs, or the violation; a wait that outlives the run's
    /// deadline is reported as one (a lost wakeup).
    fn model_run(
        n_pes: usize,
        iterations: u64,
        seed: u64,
        variant: Variant,
    ) -> std::result::Result<u64, String> {
        let model = Arc::new(Model::new(n_pes));
        let budget = match variant {
            Variant::Real => Duration::from_secs(30),
            Variant::SkipWait => Duration::from_secs(5),
        };
        let deadline = Instant::now() + budget;
        let start = Arc::new(std::sync::Barrier::new(n_pes));
        let threads: Vec<_> = (0..n_pes)
            .map(|pe| {
                let model = Arc::clone(&model);
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    start.wait();
                    let mut words = ModelWords {
                        model: Arc::clone(&model),
                        me: pe as u32 + 1,
                        rng: Lcg(seed ^ (pe as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                        deadline,
                    };
                    for round in 0..iterations {
                        let entered = if round % 3 == 2 {
                            loop {
                                match try_acquire(&mut words) {
                                    Ok(true) => break Ok(()),
                                    Ok(false) => std::thread::yield_now(),
                                    Err(error) => break Err(error),
                                }
                            }
                        } else if variant == Variant::SkipWait {
                            // The broken acquire: link, but never wait.
                            let me = words.me();
                            words.tail_exchange(me).and_then(|prev| {
                                if prev != 0 {
                                    words.node_or(prev, me)?;
                                }
                                Ok(())
                            })
                        } else {
                            acquire(&mut words)
                        };
                        if entered.is_err() {
                            return;
                        }
                        {
                            let mut state = model.state();
                            if let Some(other) = state.holder {
                                let message = format!(
                                    "PE {pe} entered the critical section held by PE {}",
                                    other - 1
                                );
                                state.violation.get_or_insert(message);
                                return;
                            }
                            state.holder = Some(words.me);
                            state.acquisitions.push(words.me);
                        }
                        let value = *model.counter.lock().unwrap();
                        words.rng.jitter();
                        *model.counter.lock().unwrap() = value + 1;
                        model.state().holder = None;
                        if release(&mut words).is_err() {
                            return;
                        }
                    }
                })
            })
            .collect();
        for thread in threads {
            if thread.join().is_err() {
                model.fail("a model thread panicked".to_string());
            }
        }
        let state = model.state();
        if let Some(violation) = &state.violation {
            return Err(violation.clone());
        }
        let expected = n_pes as u64 * iterations;
        let counter = *model.counter.lock().unwrap();
        if counter != expected {
            return Err(format!("counter {counter}, expected {expected}"));
        }
        if state.acquisitions != state.arrivals {
            let first = state
                .acquisitions
                .iter()
                .zip(&state.arrivals)
                .position(|(acquired, arrived)| acquired != arrived);
            return Err(format!(
                "acquisition order differs from arrival order (first at index {first:?} of {})",
                state.arrivals.len()
            ));
        }
        if state.tail != 0 || state.nodes.iter().any(|&node| node != 0) {
            return Err("lock words are not all zero after the run".to_string());
        }
        Ok(state.handovers)
    }

    /// Mutual exclusion, an exact unsynchronized counter, FCFS
    /// (acquisition order == arrival order, try-acquires included), no
    /// lost wakeup (every run finishes before its deadline) and clean
    /// reuse (all words zero at the end), for 1..=6 PEs. Also asserts the
    /// multi-PE runs actually queued (hand-overs happened), so the checks
    /// are not vacuously passed by uncontended acquisitions: if the 4
    /// base seeds of an np queued nowhere (seen once on a 2-vCPU CI
    /// runner at np3 before the start barrier), up to 60 more seeds run,
    /// every one under the same checks, until one queues.
    ///
    /// What it does NOT prove: anything about the transport (each model
    /// AMO is a mutex-protected step; the real AMOs' atomicity is the
    /// backend's), nor interleavings the OS scheduler never produced.
    #[test]
    fn model_queue_lock_is_exclusive_fcfs_and_resets() {
        for n_pes in 1..=6 {
            let mut handovers = 0;
            let mut runs = 0;
            for seed in 0..64 {
                if seed >= 4 && (n_pes == 1 || handovers > 0) {
                    break;
                }
                match model_run(n_pes, 150, seed * 7 + n_pes as u64, Variant::Real) {
                    Ok(count) => handovers += count,
                    Err(violation) => panic!("np{n_pes} seed {seed}: {violation}"),
                }
                runs += 1;
            }
            eprintln!("model np{n_pes}: {handovers} queue hand-overs in {runs} runs");
            if n_pes > 1 {
                assert!(handovers > 0, "np{n_pes}: no run ever queued");
            }
        }
    }

    /// Negative control: an acquire that links itself in but does not
    /// wait for the hand-over must be caught BY THE MUTUAL-EXCLUSION
    /// checks (the holder slot or the unsynchronized counter — not merely
    /// the leftover `SIGNAL` bits it also leaves behind), so the passing
    /// model test above is evidence, not a vacuous check.
    #[test]
    fn model_negative_control_catches_an_acquire_that_does_not_wait() {
        let caught = (0..20).any(|seed| {
            matches!(model_run(4, 150, seed, Variant::SkipWait),
                     Err(violation) if violation.contains("critical section")
                         || violation.starts_with("counter"))
        });
        assert!(caught, "the broken acquire was never caught");
    }

    // ── DVM test: run ONE per prterun invocation, e.g.
    // `prterun -np 4 <lib test binary> --ignored --exact --nocapture
    //  lock::tests::dvm_lock_counter_stress_and_test_lock` ──

    /// Run under a PMIx DVM with at least 2 PEs (np2/np3/np4 gated).
    ///
    /// 1. `test_lock` semantics: with PE 0 holding lock A (taken with
    ///    `test_lock` on the free lock: `true`), every other PE's
    ///    `test_lock(A)` returns `false` and PE 0's own retry too; lock B
    ///    is independent (PE `n-1` takes and releases it while A is
    ///    held). After PE 0 releases A, PE `n-1`'s `test_lock(A)` returns
    ///    `true` — which also shows the failed calls did not enqueue (a
    ///    queued PE would have been handed the lock by PE 0's release).
    ///    Releasing a free lock is a usage error.
    /// 2. Mutual exclusion: `ROUNDS` rounds per PE alternating lock A
    ///    (heap) and lock B; the critical section is a non-atomic
    ///    get + increment + put of a counter on PE 0 (one per lock), so
    ///    two overlapping holders lose an update. Asserts the exact totals.
    /// 3. Release completes the critical section's AMOs
    ///    (§shmem_clear_lock): each holder also POSTS an AMO add of 1 into
    ///    a second per-lock counter on PE `n-1` (no quiet of its own), and
    ///    each holder first checks that this posted counter equals the
    ///    put counter, i.e. the previous holder's posted add had landed.
    ///
    /// Check 3 is the one that depends on `clear_lock`'s quiet: the put
    /// counter alone does not (UCX's put completes at the target inside
    /// the call), but a posted AMO can still be in flight at release. A
    /// mutant `clear_lock` without the quiet failed check 3 on Beast at
    /// np3/np4 (UCX sm, and once at np4 on `UCX_TLS=tcp,self`); at np2 the
    /// posted target is a holder itself (self AMOs apply inline), so np2
    /// cannot catch it. Detection is probabilistic, not a proof.
    ///
    /// What it does NOT prove: FCFS under a controlled stagger (the C
    /// `locks.c` example and the model test cover it).
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 PEs"]
    fn dvm_lock_counter_stress_and_test_lock() {
        const ROUNDS: u64 = 200;
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap();
        assert!(n >= 2, "needs at least 2 PEs");
        // Locks A, B, the two put counters (used on PE 0), the two posted
        // counters (used on PE n-1): 6 zeroed u64 words.
        const WORDS: usize = 6;
        let block = crate::symheap::malloc(8 * WORDS).expect("symmetric block");
        let base = crate::symheap::heap_base().unwrap();
        let offset = block.offset_from(base).unwrap();
        let local = crate::symheap::malloc_local_ptr(block)
            .unwrap()
            .cast::<u64>();
        for word in 0..WORDS {
            // SAFETY: inside the fresh allocation of WORDS u64s; no peer
            // touches it before the barrier below.
            unsafe { local.add(word).write_volatile(0) };
        }
        let (lock_a, lock_b) = (offset, offset + 8);
        let counter = |which: usize| offset + 16 + 8 * which;
        let posted = |which: usize| offset + 32 + 8 * which;
        let last = n - 1;
        crate::barrier::barrier_all().unwrap();

        // 1. test_lock semantics and lock independence.
        if me == 0 {
            assert!(
                test_lock(lock_a).unwrap(),
                "free lock: test_lock must set it"
            );
        }
        crate::barrier::barrier_all().unwrap();
        let started = Instant::now();
        assert!(
            !test_lock(lock_a).unwrap(),
            "PE {me}: held lock reported clear"
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "test_lock waited"
        );
        if me == n - 1 {
            assert!(test_lock(lock_b).unwrap(), "lock B is independent of A");
            clear_lock(lock_b).unwrap();
        }
        crate::barrier::barrier_all().unwrap();
        if me == 0 {
            clear_lock(lock_a).unwrap();
            assert!(matches!(clear_lock(lock_a), Err(Error::Usage(_))));
        }
        crate::barrier::barrier_all().unwrap();
        if me == n - 1 {
            assert!(test_lock(lock_a).unwrap(), "released lock must be free");
            clear_lock(lock_a).unwrap();
        }
        crate::barrier::barrier_all().unwrap();

        // 2./3. Mutual-exclusion stress on two independent locks.
        let mut unlanded = 0u64;
        for round in 0..ROUNDS {
            let which = (round as usize + me) % 2;
            let lock = [lock_a, lock_b][which];
            set_lock(lock).unwrap();
            let value: u64 = crate::rma::fetch::<u64>(0, counter(which), 1).unwrap()[0];
            let landed: u64 = crate::rma::fetch::<u64>(last, posted(which), 1).unwrap()[0];
            unlanded += u64::from(landed != value);
            if round % 16 == 0 {
                std::thread::sleep(Duration::from_micros(50));
            }
            crate::rma::put(0, &[value + 1], counter(which)).unwrap();
            crate::rma::atomic_add_post::<u64>(last, posted(which), 1).unwrap();
            clear_lock(lock).unwrap();
        }
        assert_eq!(
            unlanded, 0,
            "PE {me}: rounds that saw the previous holder's posted AMO not yet applied"
        );
        crate::barrier::barrier_all().unwrap();
        if me == 0 {
            let total: u64 = (0..2)
                .map(|which| {
                    // SAFETY: the counters are words 2 and 3 of this PE's
                    // block; every update completed before the barrier.
                    unsafe { local.add(2 + which).read_volatile() }
                })
                .sum();
            assert_eq!(total, n as u64 * ROUNDS, "lost counter updates");
            // Each lock got exactly its share (PE parity decides the
            // first lock, so the split is exact).
            for which in 0..2 {
                // SAFETY: as above.
                let count = unsafe { local.add(2 + which).read_volatile() };
                assert_eq!(count, n as u64 * ROUNDS / 2, "lock {which}");
            }
            eprintln!("PE 0/{n}: {total} locked increments, exact");
        }
        crate::barrier::barrier_all().unwrap();
        crate::init::finalize().expect("PMIx finalize");
    }
}
