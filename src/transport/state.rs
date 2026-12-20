//! The per-context state model (slice 21 of #126, `design.md` §3 "What
//! replaces `Cell` / `RefCell`").
//!
//! A communication context's transport bookkeeping — the UCX
//! released-nbi count, the libfabric posted/completed counts, its CQ
//! inbox and its read-fence tables, the lazily filled per-PE connection
//! table — comes in two flavors, chosen by a type parameter
//! ([`StateModel`]), never by a runtime branch:
//!
//! | | [`OneThread`] | [`Shareable`] |
//! |---|---|---|
//! | who enters | one thread at a time: SINGLE, FUNNELED, PRIVATE, SERIALIZED | several threads at once (a shareable context at MULTIPLE) |
//! | counters ([`StateModel::Count`]) | `Cell<u64>` | `AtomicU64` |
//! | tables ([`StateModel::Book`]) | `RefCell<T>` | `Mutex<T>` (one per context) |
//! | first-touch slots ([`StateModel::Once`]) | `OnceCell<T>` | `OnceLock<T>` |
//! | `Sync` | no (pinned below) | yes (pinned below) |
//!
//! Below MULTIPLE every context, on both transports, is [`OneThread`].
//! At MULTIPLE:
//! - UCX (#150, slice 25): a shareable context is [`Shareable`]
//!   (`UcxContext::Shareable`, its own `MultiWorker`), and the default
//!   transport's released-nbi count on the Multi handle is the separate
//!   [`Shareable`] field `nbi_released_multi`; PRIVATE and
//!   `SHMEM_CTX_SERIALIZED` contexts stay [`OneThread`].
//! - libfabric (#151, slice 26), on a granted `FI_THREAD_SAFE` domain:
//!   the default context and the shareable contexts are [`Shareable`]
//!   lanes on the `SafeDomain` handles; PRIVATE contexts are
//!   [`OneThread`] lanes on Safe handles.
//!
//! The FUNNELED default context (the transport itself) is [`OneThread`],
//! so the no-ctx path `shmem_init` publishes compiles to the same `Cell`
//! loads and stores it did before this module existed:
//! no atomic read-modify-write, no lock, no thread-level load, no branch
//! on the flavor (the type parameter is resolved at compile time).
//!
//! ## The per-context lock is never held across a wait
//!
//! A [`Book`] is entered only through [`Book::with`], whose closure gets
//! `&mut T` and returns. Callers copy out what a post or a wait needs,
//! return, and only then post or wait. That is the item-3 split of
//! `threads_intro.tex` (a thread blocked in a call must not stop another
//! thread's calls): a quiet on context A holds A's table lock only long
//! enough to take its dirty peers, a put on context A takes it only to
//! mark one peer, and a put on context B never takes A's.
//!
//! Test builds enforce it: [`Book::with`] counts the guards this thread
//! holds, and every transport wait loop calls [`assert_no_book_held`]
//! first, which panics if one is held. The guard is counted for both
//! flavors, so the tests that drive the [`OneThread`] lanes also check
//! the code the [`Shareable`] lanes run (it is the same generic code).
//! Release builds compile the count and the check away.
//!
//! ## What publishing a shareable context required
//!
//! - **The libfabric drain-count wait (slice 26, done).** A one-thread
//!   lane snapshots the posted count and waits for the drained count to
//!   reach it. With two threads posting on one lane the provider may
//!   complete a later post first, so "the drain reached the snapshot" no
//!   longer proves the snapshot's own posts are done: a `Shareable`
//!   libfabric lane waits on a per-epoch completion ledger instead
//!   (`EpochBook` in transport/libfabric.rs, unit test
//!   `epoch_ledger_is_not_fooled_by_a_later_post_completing_first`); the
//!   one-thread lane keeps the zero-sized count comparison.
//! - **The default context's state type (UCX: slice 25, done; libfabric:
//!   slice 26, done).** A MULTIPLE default context is built with
//!   [`Shareable`] state chosen at init (`init_thread(MULTIPLE)`), never
//!   by a branch on the FUNNELED path. UCX: the FUNNELED `nbi_released`
//!   stays `OneThread`, and `UcxTransport::nbi_released_multi` is used
//!   only on the Multi handle (#150). libfabric: `init_thread(MULTIPLE)`
//!   on a SAFE grant builds the default lane with [`Shareable`] state;
//!   the FUNNELED path keeps `OneThread` with no branch on it (#151).
//! - **The nbi bound under concurrency.** The released-nbi count is a pool
//!   bound, not a completion mechanism: with N threads posting on one
//!   shareable context it may overshoot by up to N. UCX's shareable
//!   contexts and Multi default context accept that overshoot (slice 25).

// Each backend uses a subset of the model (UCX: counts and first-touch
// slots, no table to lock; libfabric: counts and tables, its first-touch
// slots are concrete `OnceCell`s); the unit tests exercise all of it.
#![cfg_attr(not(test), allow(dead_code))]

use std::cell::{Cell, OnceCell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

mod private {
    /// Seals [`super::StateModel`] to the two flavors below.
    pub(crate) trait Sealed {}
}

/// How a context's bookkeeping is held: [`OneThread`] or [`Shareable`].
pub(crate) trait StateModel: private::Sealed + 'static {
    /// A monotonic or retirable `u64` count.
    type Count: Counter;
    /// A table entered under a short exclusive borrow (never across a
    /// wait; module docs).
    type Book<T>: Book<T>;
    /// A slot filled once, on first touch.
    type Once<T>: OnceSlot<T>;
}

/// One thread at a time: `Cell` / `RefCell` / `OnceCell`. `!Sync`.
///
/// Sound because the program's contract (SINGLE, FUNNELED, PRIVATE, or
/// SERIALIZED's non-concurrent calls) orders every access, and because
/// the type is `!Sync`, so safe code cannot share it between threads.
#[derive(Debug)]
pub(crate) enum OneThread {}

/// Several threads at once: `AtomicU64` / `Mutex` / `OnceLock`. `Sync`.
#[derive(Debug)]
pub(crate) enum Shareable {}

impl private::Sealed for OneThread {}
impl private::Sealed for Shareable {}

impl StateModel for OneThread {
    type Count = Cell<u64>;
    type Book<T> = RefCell<T>;
    type Once<T> = OnceCell<T>;
}

impl StateModel for Shareable {
    type Count = AtomicU64;
    type Book<T> = Mutex<T>;
    type Once<T> = OnceLock<T>;
}

/// A `u64` count: posted / completed operations, released requests.
pub(crate) trait Counter: std::fmt::Debug {
    /// A count starting at zero.
    fn zero() -> Self;
    /// The current value. [`Shareable`]: an `Acquire` load, so a waiter
    /// that sees a completion count also sees what the thread that
    /// counted it observed before (the provider's writes into a get's
    /// destination, for libfabric's drain count).
    fn get(&self) -> u64;
    /// Add one. [`Shareable`]: a `fetch_add` (`Release`), so no
    /// concurrent increment is lost.
    fn bump(&self);
    /// Take away `observed`, a value [`Self::get`] returned before a
    /// completion point (a flush or a drain wait) that covered every
    /// operation counted in it.
    ///
    /// [`Shareable`]: a subtraction that saturates at zero, so an
    /// operation another thread counted after the observation stays
    /// counted, and two threads that retire overlapping observations (two
    /// concurrent quiets on one context, or a quiet racing a bound drain:
    /// each completion point covers the same operations) cannot wrap the
    /// count. The overlap can leave the count below the number of
    /// operations counted since, by at most the overlap. The one count
    /// that is retired is UCX's released-nbi count, a request-pool bound
    /// no completion waits on (the libfabric posted / drained counts only
    /// grow), so a low count lets the pool pass the bound by at most the
    /// overlap and loses no completion.
    /// [`OneThread`]: the
    /// count is reset to zero. No other thread can count in between (the
    /// type is `!Sync` and its contract is one thread at a time), so the
    /// count IS `observed` here (a test build asserts it), and the store
    /// of zero is the exact code the default context ran before this
    /// model existed.
    fn retire(&self, observed: u64);
}

impl Counter for Cell<u64> {
    #[inline(always)]
    fn zero() -> Self {
        Cell::new(0)
    }

    #[inline(always)]
    fn get(&self) -> u64 {
        Cell::get(self)
    }

    #[inline(always)]
    fn bump(&self) {
        self.set(Cell::get(self) + 1);
    }

    #[inline(always)]
    fn retire(&self, observed: u64) {
        #[cfg(test)]
        assert_eq!(
            Cell::get(self),
            observed,
            "a one-thread count changed between its observation and its retirement"
        );
        let _ = observed;
        self.set(0);
    }
}

impl Counter for AtomicU64 {
    #[inline]
    fn zero() -> Self {
        AtomicU64::new(0)
    }

    #[inline]
    fn get(&self) -> u64 {
        self.load(Ordering::Acquire)
    }

    #[inline]
    fn bump(&self) {
        self.fetch_add(1, Ordering::Release);
    }

    #[inline]
    fn retire(&self, observed: u64) {
        // A compare-exchange loop rather than `fetch_update` (deprecated
        // in newer toolchains in favour of `try_update`, which older ones
        // lack).
        let mut count = self.load(Ordering::Relaxed);
        loop {
            let next = count.saturating_sub(observed);
            match self.compare_exchange_weak(count, next, Ordering::Release, Ordering::Relaxed) {
                Ok(_) => break,
                Err(now) => count = now,
            }
        }
    }
}

/// A table entered under a short exclusive borrow: [`OneThread`] borrows
/// a `RefCell`, [`Shareable`] locks the context's `Mutex`.
pub(crate) trait Book<T> {
    /// A table holding `value`.
    fn new(value: T) -> Self;
    /// Run `operation` with exclusive access to the table, then release it.
    ///
    /// `operation` must not post, progress, or wait: copy out what those
    /// need and return (module docs). Test builds count the borrow, and
    /// [`assert_no_book_held`] in every wait loop catches a violation.
    fn with<R>(&self, operation: impl FnOnce(&mut T) -> R) -> R;
}

impl<T> Book<T> for RefCell<T> {
    #[inline(always)]
    fn new(value: T) -> Self {
        RefCell::new(value)
    }

    #[inline(always)]
    fn with<R>(&self, operation: impl FnOnce(&mut T) -> R) -> R {
        let _held = Held::enter();
        operation(&mut self.borrow_mut())
    }
}

impl<T> Book<T> for Mutex<T> {
    #[inline]
    fn new(value: T) -> Self {
        Mutex::new(value)
    }

    /// A poisoned table is entered anyway: its contents are counts and
    /// peer lists that a panicking closure leaves at worst with a stale
    /// mark (an extra fence read at the next quiet), never with a broken
    /// invariant that later code would trust.
    #[inline]
    fn with<R>(&self, operation: impl FnOnce(&mut T) -> R) -> R {
        let _held = Held::enter();
        let mut guard = self.lock().unwrap_or_else(PoisonError::into_inner);
        operation(&mut guard)
    }
}

/// A slot filled once, on a context's first touch of a PE.
pub(crate) trait OnceSlot<T> {
    /// An empty slot.
    fn empty() -> Self;
    /// The value, once set.
    fn get(&self) -> Option<&T>;
    /// Fill the slot; `Err(value)` hands `value` back when another call
    /// filled it first (only possible on [`Shareable`]).
    fn set(&self, value: T) -> std::result::Result<(), T>;
    /// The value, consuming the slot (teardown).
    fn into_inner(self) -> Option<T>;
}

impl<T> OnceSlot<T> for OnceCell<T> {
    #[inline(always)]
    fn empty() -> Self {
        OnceCell::new()
    }

    #[inline(always)]
    fn get(&self) -> Option<&T> {
        OnceCell::get(self)
    }

    #[inline(always)]
    fn set(&self, value: T) -> std::result::Result<(), T> {
        OnceCell::set(self, value)
    }

    fn into_inner(self) -> Option<T> {
        OnceCell::into_inner(self)
    }
}

impl<T> OnceSlot<T> for OnceLock<T> {
    #[inline]
    fn empty() -> Self {
        OnceLock::new()
    }

    #[inline]
    fn get(&self) -> Option<&T> {
        OnceLock::get(self)
    }

    #[inline]
    fn set(&self, value: T) -> std::result::Result<(), T> {
        OnceLock::set(self, value)
    }

    fn into_inner(self) -> Option<T> {
        OnceLock::into_inner(self)
    }
}

#[cfg(test)]
thread_local! {
    /// [`Book`] borrows this thread holds right now (test builds only).
    static BOOKS_HELD: Cell<u32> = const { Cell::new(0) };
    /// [`assert_no_book_held`] calls this thread has made (test builds
    /// only), so a test can show its path reached the check.
    static WAIT_CHECKS: Cell<u64> = const { Cell::new(0) };
}

/// The test-build guard count of one [`Book::with`]. A zero-sized no-op
/// in release builds.
struct Held;

impl Held {
    #[inline(always)]
    fn enter() -> Self {
        #[cfg(test)]
        BOOKS_HELD.with(|held| held.set(held.get() + 1));
        Held
    }
}

impl Drop for Held {
    #[inline(always)]
    fn drop(&mut self) {
        #[cfg(test)]
        BOOKS_HELD.with(|held| held.set(held.get() - 1));
    }
}

/// Called first by every transport wait loop (a drain-count wait, a
/// per-operation completion wait, an EAGAIN retry loop): test builds
/// panic if this thread holds a [`Book`] borrow, naming `site`. Release
/// builds compile it to nothing.
#[inline(always)]
pub(crate) fn assert_no_book_held(site: &'static str) {
    #[cfg(test)]
    {
        WAIT_CHECKS.with(|checks| checks.set(checks.get() + 1));
        let held = BOOKS_HELD.with(Cell::get);
        assert_eq!(
            held, 0,
            "{site}: waiting while holding {held} per-context table lock(s); copy the state out \
             and release the lock before any wait"
        );
    }
    #[cfg(not(test))]
    let _ = site;
}

/// How many [`assert_no_book_held`] checks this thread has made.
#[cfg(test)]
pub(crate) fn wait_checks() -> u64 {
    WAIT_CHECKS.with(Cell::get)
}

// The flavors' thread-safety, pinned at compile time: the shareable
// flavor's state is `Send + Sync` for any `Send` payload, and the
// one-thread flavor's is not `Sync` (so no safe code can share it).
const _: () = {
    const fn shareable<T: Send + Sync>() {}
    shareable::<<Shareable as StateModel>::Count>();
    shareable::<<Shareable as StateModel>::Book<Vec<u32>>>();
    shareable::<<Shareable as StateModel>::Once<u64>>();
};

#[cfg(test)]
mod tests {
    use super::*;

    /// `T: !Sync`, checked at compile time: the call is ambiguous (and
    /// fails to compile) exactly when `T: Sync`.
    trait AmbiguousIfSync<A> {
        fn check() {}
    }
    impl<T: ?Sized> AmbiguousIfSync<()> for T {}
    struct IsSync;
    impl<T: ?Sized + Sync> AmbiguousIfSync<IsSync> for T {}

    #[test]
    fn one_thread_state_is_not_sync() {
        <<OneThread as StateModel>::Count as AmbiguousIfSync<_>>::check();
        <<OneThread as StateModel>::Book<Vec<u32>> as AmbiguousIfSync<_>>::check();
        <<OneThread as StateModel>::Once<u64> as AmbiguousIfSync<_>>::check();
    }

    /// The one-thread count is a plain `Cell`: bump adds one, retire of
    /// what was observed empties it.
    #[test]
    fn one_thread_count_bumps_and_retires() {
        let count = <OneThread as StateModel>::Count::zero();
        count.bump();
        count.bump();
        let seen = count.get();
        assert_eq!(seen, 2);
        count.retire(seen);
        assert_eq!(count.get(), 0);
    }

    /// The test build catches a one-thread count that moved between its
    /// observation and its retirement (a violated contract).
    #[test]
    #[should_panic(expected = "changed between its observation and its retirement")]
    fn one_thread_retire_rejects_a_moved_count() {
        let count = <OneThread as StateModel>::Count::zero();
        let seen = count.get();
        count.bump();
        count.retire(seen);
    }

    /// Eight threads bump one shareable count while one thread retires
    /// what it observed, over and over: nothing is lost, and nothing
    /// counted after an observation is retired by it.
    #[test]
    fn shareable_count_loses_no_concurrent_bump() {
        const THREADS: u64 = 8;
        const BUMPS: u64 = 20_000;
        let count = <Shareable as StateModel>::Count::zero();
        let retired = AtomicU64::new(0);
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Ordering::Acquire) {
                    let seen = count.get();
                    count.retire(seen);
                    retired.store(retired.load(Ordering::Relaxed) + seen, Ordering::Relaxed);
                }
            });
            let bumpers: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        for _ in 0..BUMPS {
                            count.bump();
                        }
                    })
                })
                .collect();
            for bumper in bumpers {
                bumper.join().expect("bumper");
            }
            done.store(true, Ordering::Release);
        });
        assert_eq!(
            count.get() + retired.load(Ordering::Relaxed),
            THREADS * BUMPS,
            "every bump is either still counted or was retired once"
        );
    }

    /// Two threads retire overlapping observations (two concurrent quiets
    /// on one shareable context) while four threads bump: the count never
    /// wraps below zero. With a plain `fetch_sub` the second retirement of
    /// one observation wraps the count to near `u64::MAX`.
    #[test]
    fn shareable_count_survives_overlapping_retirements() {
        const THREADS: u64 = 4;
        const BUMPS: u64 = 50_000;
        let count = <Shareable as StateModel>::Count::zero();
        let done = std::sync::atomic::AtomicBool::new(false);
        let highest = std::thread::scope(|scope| {
            let retirers: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        let mut highest = 0;
                        while !done.load(Ordering::Acquire) {
                            let seen = count.get();
                            highest = highest.max(seen);
                            count.retire(seen);
                        }
                        highest
                    })
                })
                .collect();
            let bumpers: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        for _ in 0..BUMPS {
                            count.bump();
                        }
                    })
                })
                .collect();
            for bumper in bumpers {
                bumper.join().expect("bumper");
            }
            done.store(true, Ordering::Release);
            retirers
                .into_iter()
                .map(|retirer| retirer.join().expect("retirer"))
                .max()
                .unwrap_or(0)
        });
        let highest = highest.max(count.get());
        assert!(
            highest <= THREADS * BUMPS,
            "the count wrapped: saw {highest}, only {} bumps happened",
            THREADS * BUMPS
        );
    }

    /// Several threads mark peers in one shareable table and one thread
    /// takes the marks out (the read fence's copy-out): every mark is
    /// taken exactly once.
    #[test]
    fn shareable_book_hands_every_mark_out_once() {
        const THREADS: u32 = 6;
        const MARKS: u32 = 5_000;
        let book = <Shareable as StateModel>::Book::new(Vec::<u32>::new());
        let taken = Mutex::new(Vec::new());
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                loop {
                    let finished = done.load(Ordering::Acquire);
                    let batch = book.with(std::mem::take);
                    taken.lock().expect("taken").extend(batch);
                    if finished {
                        break;
                    }
                }
            });
            let markers: Vec<_> = (0..THREADS)
                .map(|thread| {
                    let book = &book;
                    scope.spawn(move || {
                        for mark in 0..MARKS {
                            book.with(|marks| marks.push(thread * MARKS + mark));
                        }
                    })
                })
                .collect();
            for marker in markers {
                marker.join().expect("marker");
            }
            done.store(true, Ordering::Release);
        });
        let mut taken = taken.into_inner().expect("taken");
        taken.sort_unstable();
        assert_eq!(taken, (0..THREADS * MARKS).collect::<Vec<_>>());
    }

    /// The wait check has teeth: a wait inside a [`Book::with`] closure
    /// panics in a test build, for both flavors, and a wait after the
    /// closure returned does not.
    #[test]
    fn a_wait_under_a_table_borrow_panics() {
        fn try_wait_inside<B: Book<u32>>() -> (bool, B) {
            let book = B::new(0);
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                book.with(|_| assert_no_book_held("test wait"));
            }))
            .is_err();
            (panicked, book)
        }
        let (one_panicked, one) = try_wait_inside::<<OneThread as StateModel>::Book<u32>>();
        let (shared_panicked, shared) = try_wait_inside::<<Shareable as StateModel>::Book<u32>>();
        assert!(one_panicked, "OneThread: wait under the borrow");
        assert!(shared_panicked, "Shareable: wait under the mutex guard");
        // The panicking closures released their guards while unwinding.
        let before = wait_checks();
        one.with(|value| *value += 1);
        shared.with(|value| *value += 1);
        assert_no_book_held("after the borrows");
        assert_eq!(wait_checks(), before + 1);
    }

    #[test]
    fn once_slots_fill_once() {
        fn exercise<S: OnceSlot<u64>>() {
            let slot = S::empty();
            assert!(slot.get().is_none());
            assert_eq!(slot.set(7), Ok(()));
            assert_eq!(slot.set(8), Err(8), "a second fill hands its value back");
            assert_eq!(slot.get(), Some(&7));
            assert_eq!(slot.into_inner(), Some(7));
        }
        exercise::<<OneThread as StateModel>::Once<u64>>();
        exercise::<<Shareable as StateModel>::Once<u64>>();
    }
}
