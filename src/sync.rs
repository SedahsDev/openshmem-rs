//! Point-to-point synchronization: waits on a LOCAL variable that peers
//! update, driving transport progress while they wait (§shmem_wait).
//!
//! [`wait_until`] and [`wait`] poll an integer cell in this PE's own
//! memory — normally a symmetric object a peer updates with a put or an
//! AMO — until a comparison against `cmp_value` holds. They are built on
//! [`progress_until`], the crate's shared progress-driving wait loop, which
//! later blocking waits (the FCFS locks of #79, the native barrier and
//! collectives of #75) reuse instead of growing their own spin loops.
//!
//! ## The wait loop
//!
//! Every iteration of [`progress_until`] runs ONE transport progress round
//! (UCX `ucp_worker_progress`; libfabric one `FI_PROGRESS_MANUAL` CQ
//! drain) and then evaluates the caller's predicate, both inside a single
//! `with_worker` closure:
//!
//! - **Default build:** `with_worker` is a lock-free handout (Single-mode
//!   worker), so an iteration takes no lock.
//! - **`progress-thread` build:** `with_worker` takes the `MtWorker` mutex,
//!   so the lock is taken once per ITERATION and released between
//!   iterations — never held across the wait — and the background progress
//!   thread interleaves with the waiter.
//!
//! Driving progress while waiting is what lets a waiting PE keep serving
//! its peers on transports without one-sided offload (UCX `tcp`, libfabric
//! `tcp;ofi_rxm`): a peer's put into this PE, or a peer's `quiet` that
//! needs this PE's acknowledgement, completes while this PE is inside the
//! wait. It does not give passive progress to a PE that computes OUTSIDE
//! the library (that is the `progress-thread` feature, #59/#61).
//!
//! Between iterations the loop issues `spin_loop` hints and yields the CPU
//! every `YIELD_EVERY` polls, so a waiter that shares a core with the PE
//! it waits for (an oversubscribed host) cannot starve it. The yield is a
//! scheduling courtesy, not part of the correctness argument.
//!
//! ## Loads
//!
//! The poll is an `Acquire` load of a naturally aligned `AtomicI16` /
//! `AtomicI32` / `AtomicI64` (/ `AtomicU32` / `AtomicU64` for in-crate
//! counters): the load itself is single-copy atomic, so the waiter never
//! assembles a value from two different reads, and this PE's reads after
//! the wait returns are ordered after the load that saw the condition. So
//! data the transport delivered before the flag (a peer's put data,
//! `shmem_fence`, put flag — delivery order is the fence's, §shmem_fence)
//! is visible once the wait returns. An atomic LOAD of local
//! memory is not an AMO: locked decision #72 (every AMO goes through the
//! transport) concerns read-modify-write and remote operations, not this
//! poll.
//!
//! ## Partial updates (§shmem_wait, implementation notes)
//!
//! 1.3 requires that "partial updates to the memory must not cause
//! shmem_wait or shmem_wait_until to return". The waiter's own load cannot
//! tear (above), so whether a partial update can become visible depends on
//! how the WRITER's transport stores the new value into this PE's memory.
//! What each transport does for an aligned, ivar-sized (2/4/8-byte) PUT,
//! as recorded for #74 on Beast (UCX 1.20.1, Linux 7.3 x86_64, Zen 3 with
//! FSRM). The protocol column is from `UCX_PROTO_INFO=y` and an `strace`
//! count of the writer's `process_vm_writev` calls; source references are
//! UCX `v1.20.1` and the running kernel's headers.
//!
//! | Writer path | How the bytes land at the target | Single-copy atomic? |
//! |---|---|---|
//! | UCX sm, default private heap: `cma` zero-copy for every put size (one `process_vm_writev` per put) | `uct/sm/scopy/cma/cma_ep.c:125` → the kernel's `copy_user_generic`, which is `rep movsb` on FSRM CPUs (`arch/x86/include/asm/uaccess_64.h:126-129`) | **Not guaranteed.** A string move is not one of the single loads/stores the x86 atomicity rules cover. |
//! | UCX sm, `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx`: `sysv` short put up to 4434 B (no `process_vm_writev` for the heap puts) | `memcpy` into the mapped peer segment (`uct/sm/base/sm_ep.c:25`) | **Not guaranteed**: whatever store sequence libc's `memcpy` picks for the size. |
//! | UCX `tcp` (a note, not a gate): `tcp` zero-copy put | `memcpy` / `recv` into the address inside the TARGET's progress (`uct/tcp/tcp_ep.c:1410-1412`, the `memcpy` of the bytes that arrived with the put header in `uct_tcp_ep_handle_put_req`, and `:1589-1590`, the `ucs_socket_recv_nb` of the rest in `uct_tcp_ep_progress_put_rx`); one put may finish over several progress rounds (`uct_tcp_ep_put_rx_advance`, `:1375-1398`) | **No**: an update that is split across progress rounds can be observed between them. |
//! | UCX `rc`/`dc` | RDMA write by the HCA | Not on Beast (no HCA); not gated. |
//! | libfabric `tcp;ofi_rxm` | the provider's receive path at the target | **Not measured**: the probe below was not run on libfabric. |
//!
//! Measured with `openshmem-c/tests-c/wait_tear_probe.c` (a free-running
//! writer alternating two byte-disjoint patterns; the waiter, after each
//! wait returns, reads the ivar 64 more times and counts every value that
//! is neither pattern nor the sentinel): **0 torn values** for 2-, 4- and
//! 8-byte ivars in 10^6 writes each on cma and on the sysv path, and in
//! 2·10^5 writes each on tcp. The probe samples AFTER the wait returns
//! and does not record the value the wait itself returned on, so a torn
//! value that woke the wait and was overwritten before the first sample
//! would go unrecorded. That is evidence about this host, not a guarantee.
//!
//! What the implementation itself guarantees:
//!
//! - the waiter's load never tears (one aligned atomic load);
//! - a software-delivered write that is applied inside ONE progress call
//!   (a UCX active-message put handler) is never observed half-done: the
//!   predicate runs in the same `with_worker` closure, after the progress
//!   round returns — on this thread in the default build, and under the
//!   worker lock the background thread also holds while it progresses in
//!   the `progress-thread` build;
//! - for a hardware or kernel write (cma, sysv `memcpy`, RDMA), the
//!   guarantee is the writer path's, per the table above: none of the
//!   gated paths makes an ivar-sized put single-copy atomic
//!   architecturally. The AMOs (#72/#73) are the way to update a wait
//!   variable with a single-copy-atomic store; their per-transport
//!   atomicity against a CPU load is recorded with those routines.
//!
//! ## Contract
//!
//! The cell must live in THIS PE's memory and stay valid for the call;
//! symmetry (so that peers can address it) is the caller's precondition —
//! the wait itself never consults the symmetric-heap geometry, so it works
//! the same for heap and static objects. Every call happens on the PE's
//! owning thread (the crate's SHMEM_THREAD_FUNNELED contract: only the
//! init thread may call the library).

use std::sync::atomic::{AtomicI16, AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};

use crate::error::Result;
use crate::transport::Transport as _;

/// How many polls [`progress_until`] runs between `yield_now` calls.
const YIELD_EVERY: u32 = 64;

/// A `SHMEM_CMP_*` comparison operator (§shmem_wait, the `cmp` table).
///
/// The condition is `ivar <cmp> cmp_value`, compared in the cell's own
/// (signed or unsigned) integer type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cmp {
    /// `SHMEM_CMP_EQ`: equal.
    Eq,
    /// `SHMEM_CMP_NE`: not equal.
    Ne,
    /// `SHMEM_CMP_GT`: greater than.
    Gt,
    /// `SHMEM_CMP_LE`: less than or equal to.
    Le,
    /// `SHMEM_CMP_LT`: less than.
    Lt,
    /// `SHMEM_CMP_GE`: greater than or equal to.
    Ge,
}

impl Cmp {
    /// Every operator, in `SHMEM_CMP_*` constant order (EQ = 0 .. GE = 5).
    pub const ALL: [Cmp; 6] = [Cmp::Eq, Cmp::Ne, Cmp::Gt, Cmp::Le, Cmp::Lt, Cmp::Ge];

    /// Whether `value <self> cmp_value` holds.
    #[inline]
    pub fn holds<T: PartialOrd>(self, value: T, cmp_value: T) -> bool {
        match self {
            Cmp::Eq => value == cmp_value,
            Cmp::Ne => value != cmp_value,
            Cmp::Gt => value > cmp_value,
            Cmp::Le => value <= cmp_value,
            Cmp::Lt => value < cmp_value,
            Cmp::Ge => value >= cmp_value,
        }
    }
}

mod private {
    pub trait Sealed {}
}

/// An integer atomic cell a wait can poll: an `Acquire` load of a
/// naturally aligned, single-copy-atomic integer.
///
/// Sealed: implemented for `AtomicI16`, `AtomicI32`, `AtomicI64` (the C
/// `short`/`int`/`long`/`long long` waits on LP64) and `AtomicU32`,
/// `AtomicU64` (in-crate counters and flags).
pub trait WaitCell: private::Sealed {
    /// The integer type the cell holds.
    type Value: Copy + PartialOrd;
    /// One `Acquire` load of the cell.
    fn load_acquire(&self) -> Self::Value;
}

macro_rules! wait_cell {
    ($($atomic:ty => $value:ty),* $(,)?) => {$(
        impl private::Sealed for $atomic {}
        impl WaitCell for $atomic {
            type Value = $value;
            #[inline]
            fn load_acquire(&self) -> $value {
                self.load(Ordering::Acquire)
            }
        }
    )*};
}

wait_cell!(
    AtomicI16 => i16,
    AtomicI32 => i32,
    AtomicI64 => i64,
    AtomicU32 => u32,
    AtomicU64 => u64,
);

/// The shared progress-driving wait loop: run one transport progress round
/// and then `done`, until `done` returns `true`.
///
/// Each iteration is ONE `with_worker` closure containing the progress
/// round followed by `done` (see the module docs: lock-free in the default
/// build, one worker-mutex acquisition per iteration under
/// `progress-thread`, never held between iterations). At least one
/// progress round runs even when `done` already holds on entry, so every
/// call advances pending operations.
///
/// `done` runs while the worker is held, so it must only inspect local
/// memory: it **must not call into this crate** (an RMA, AMO, quiet, or a
/// nested wait). Under `progress-thread` such a call would re-lock the
/// `std::sync::Mutex` this loop already holds on the same thread, which
/// deadlocks or panics (std leaves the choice unspecified).
///
/// # Errors
///
/// [`crate::error::Error::NotInitialized`] before [`crate::init::init`] or
/// after [`crate::init::finalize`]; the loop otherwise runs until `done`
/// holds (there is no timeout — a wait that is never satisfied never
/// returns, as §shmem_wait specifies).
pub fn progress_until<F>(mut done: F) -> Result<()>
where
    F: FnMut() -> bool,
{
    let mut polls: u32 = 0;
    loop {
        let satisfied = crate::init::with_hot(|hot| {
            Ok(hot.transport.with_worker(|worker| {
                crate::transport::WorkerProgress::progress(worker);
                done()
            }))
        })?;
        if satisfied {
            return Ok(());
        }
        polls = polls.wrapping_add(1);
        if polls % YIELD_EVERY == 0 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

/// Wait until `ivar <cmp> cmp_value` holds, driving transport progress
/// while waiting (§shmem_wait: "The `shmem_wait_until` routines return
/// when the compare condition is true").
///
/// `ivar` is a cell in this PE's memory (normally a symmetric object a
/// peer updates); see the module docs for the loop, the per-iteration
/// locking, and the per-transport partial-update guarantee.
///
/// # Errors
///
/// As [`progress_until`].
pub fn wait_until<C: WaitCell>(ivar: &C, cmp: Cmp, cmp_value: C::Value) -> Result<()> {
    progress_until(|| cmp.holds(ivar.load_acquire(), cmp_value))
}

/// Wait until `ivar` is no longer equal to `cmp_value` (§shmem_wait:
/// "The `shmem_wait` routines return when `ivar` is no longer equal to
/// `cmp_value`") — [`wait_until`] with [`Cmp::Ne`].
///
/// # Errors
///
/// As [`progress_until`].
pub fn wait<C: WaitCell>(ivar: &C, cmp_value: C::Value) -> Result<()> {
    wait_until(ivar, Cmp::Ne, cmp_value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    #[test]
    fn cmp_table_matches_the_specification() {
        // (operator, value, cmp_value, holds)
        let cases: [(Cmp, i64, i64, bool); 18] = [
            (Cmp::Eq, 5, 5, true),
            (Cmp::Eq, 4, 5, false),
            (Cmp::Eq, 6, 5, false),
            (Cmp::Ne, 5, 5, false),
            (Cmp::Ne, 4, 5, true),
            (Cmp::Ne, 6, 5, true),
            (Cmp::Gt, 6, 5, true),
            (Cmp::Gt, 5, 5, false),
            (Cmp::Gt, 4, 5, false),
            (Cmp::Le, 4, 5, true),
            (Cmp::Le, 5, 5, true),
            (Cmp::Le, 6, 5, false),
            (Cmp::Lt, 4, 5, true),
            (Cmp::Lt, 5, 5, false),
            (Cmp::Lt, 6, 5, false),
            (Cmp::Ge, 6, 5, true),
            (Cmp::Ge, 5, 5, true),
            (Cmp::Ge, 4, 5, false),
        ];
        for (cmp, value, cmp_value, holds) in cases {
            assert_eq!(
                cmp.holds(value, cmp_value),
                holds,
                "{value} {cmp:?} {cmp_value}"
            );
        }
    }

    #[test]
    fn signed_cells_compare_signed() {
        // -1 < 0 as i16; an unsigned comparison (0xffff > 0) would invert it.
        assert!(Cmp::Lt.holds(AtomicI16::new(-1).load_acquire(), 0));
        assert!(Cmp::Gt.holds(AtomicI32::new(1).load_acquire(), -2));
        assert!(Cmp::Le.holds(AtomicI64::new(i64::MIN).load_acquire(), -1));
        // Unsigned cells compare unsigned.
        assert!(Cmp::Gt.holds(AtomicU64::new(u64::MAX).load_acquire(), 0));
    }

    #[test]
    fn waits_report_not_initialized_before_init() {
        // Even a condition that already holds reports NotInitialized: the
        // loop drives progress before its first check, which needs the
        // transport.
        let cell = AtomicI32::new(1);
        assert!(matches!(
            wait_until(&cell, Cmp::Eq, 1),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(wait(&cell, 0), Err(Error::NotInitialized)));
        assert!(matches!(
            progress_until(|| true),
            Err(Error::NotInitialized)
        ));
    }

    /// Run under a PMIx DVM with at least 2 PEs (np2 and np3 gated):
    /// pairwise ping-pong through the core surface. In each pair the even
    /// PE puts `round` into the odd PE's flag (after a payload put and a
    /// `fence`); the odd PE waits for `flag >= round`, checks the payload,
    /// and answers the same way. With an odd PE count the last PE only
    /// joins the barriers.
    ///
    /// Asserts: every wait returns with the condition true and the payload
    /// that was ordered before the flag visible. Does NOT prove the wait's
    /// progress is what completed the peer's put: on UCX sm the put is a
    /// `cma` kernel copy that needs no target progress (run it with
    /// `UCX_TLS=tcp` for that).
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 PEs"]
    fn dvm_wait_until_pingpong_sees_ordered_payload() {
        const ROUNDS: i64 = 50;
        const PAYLOAD: usize = 4096;
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        assert!(n >= 2, "needs at least 2 PEs");
        // Flag (8 bytes) then payload: one symmetric block.
        let block = crate::symheap::malloc(8 + PAYLOAD).expect("symmetric block");
        let base = crate::symheap::heap_base().expect("heap base");
        let offset = crate::symheap::SymPtr::offset_from(block, base).expect("offset");
        let local = crate::symheap::malloc_local_ptr(block).expect("local pointer");
        // SAFETY: `local` is this PE's 16-aligned symmetric allocation of
        // 8 + PAYLOAD bytes, alive until finalize; the flag is only ever
        // accessed atomically by this PE (and by remote puts).
        let flag: &AtomicI64 = unsafe { AtomicI64::from_ptr(local.cast::<i64>()) };
        flag.store(0, Ordering::Release);
        crate::init::barrier_all_oob().expect("barrier");

        let partner = pe ^ 1;
        if partner < n {
            let pinger = pe % 2 == 0;
            for round in 1..=ROUNDS {
                let send = |round: i64| {
                    let payload = vec![(round as u8) ^ (pe as u8); PAYLOAD];
                    crate::rma::putmem(partner, &payload, offset + 8).expect("payload put");
                    crate::rma::fence().expect("fence");
                    crate::rma::put(partner, &[round], offset).expect("flag put");
                };
                if pinger {
                    send(round);
                }
                wait_until(flag, Cmp::Ge, round).expect("wait_until");
                assert!(flag.load(Ordering::Acquire) >= round);
                // SAFETY: the partner's payload put completed before its
                // flag put (fence), and the Acquire load above orders this
                // read after it; no one writes the payload until this PE
                // answers.
                let payload = unsafe { std::slice::from_raw_parts(local.add(8), PAYLOAD) };
                let expected = (round as u8) ^ (partner as u8);
                let mismatches = payload.iter().filter(|&&byte| byte != expected).count();
                assert_eq!(
                    mismatches, 0,
                    "round {round}: payload not visible after the wait"
                );
                if !pinger {
                    send(round);
                }
            }
        }
        crate::init::barrier_all_oob().expect("barrier");
        crate::init::finalize().expect("PMIx finalize");
    }
}
