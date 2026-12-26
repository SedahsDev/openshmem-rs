//! GUPS-pattern smoke over the crate's PUBLIC surface (integration test —
//! it links the crate exactly as a consumer would).
//!
//! Run under a PMIx DVM, e.g.:
//!
//! ```text
//! prterun -np 2 --output tag ... cargo test --test gups_smoke -- --ignored --nocapture
//! ```
//!
//! This is the fence-teardown + hot-path smoke the lock-minimization work
//! gates on: it floods the posted-AMO hot path (`atomic_add_post` + one
//! `quiet` at the end of the timed region — the gups shape), asserts every
//! scattered update landed, runs the full init/finalize lifecycle, and
//! prints ns/op + GUP/s for the before/after comparison. At `-np 4` the
//! same run is the 0-ep-close-error teardown smoke: a finalize that breaks
//! the #44 fence ordering prints `openshmem: endpoint close failed` /
//! `Connection reset by remote peer` noise on stderr; zero such lines is
//! the pass criterion.
//!
//! Not a diagnostic probe: like the in-crate `dvm_atomic_post_vs_waiting`
//! microbenchmark it asserts the posted values, so it fails rather than
//! silently producing numbers.

use std::time::{Duration, Instant};

use openshmem::init::{finalize, init, my_pe, n_pes};
use openshmem::rma::{atomic_add, atomic_add_post, get, quiet};
use openshmem::symheap::{SymPtr, heap_base, malloc, malloc_slice};

/// The `u64` at heap offset `offset` on PE `pe`.
fn read(pe: usize, offset: usize) -> u64 {
    let mut value = [0];
    get(pe, offset, &mut value).expect("get");
    value[0]
}

/// A settle barrier over the public surface, in two phases. No PE
/// proceeds to its assertions or to `finalize` while a peer still owes
/// traffic — including traffic addressed TO it: on a backend whose
/// one-sided operations need the target PE's application-side progress
/// (the libfabric backend on `tcp;ofi_rxm`; same-host UCX jobs hide
/// the same physics behind the sm transport's passive service), a PE
/// blocked in `finalize`'s PMIx fence serves nothing, so a peer whose
/// read is still in flight could strand. The second phase makes the
/// exit safe: every PE posts a quiet-completed "exiting" mark to every
/// OTHER PE's counter, then polls its OWN counter (a self-`get`: drives
/// progress, needs no peer's service) until all `n - 1` marks are
/// visible — a PE exits only once every peer has proven it is done
/// with all of its traffic.
fn settle(counter_offset: usize) {
    let marks_offset = counter_offset + 8;
    let n = n_pes().expect("size");
    let pe = my_pe().expect("rank") as usize;
    // Phase 1: the classic settle round (everyone polls PE0's counter).
    atomic_add::<u64>(0, counter_offset, 1).expect("settle counter add");
    quiet().expect("settle quiet");
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let count = read(0, counter_offset);
        if count >= n as u64 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "settle barrier never reached {n} (saw {count})"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    // Phase 2: the exit witness, into a SEPARATE marks slot (the 8
    // bytes at counter_offset + 8) so a slow PE's phase-1 polling can
    // never observe the marks.
    for peer in 0..n {
        if peer != pe {
            atomic_add::<u64>(peer, marks_offset, 1).expect("exit-witness mark add");
        }
    }
    quiet().expect("exit-witness quiet completes the marks");
    let expected = n as u64 - 1;
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let count = read(pe, marks_offset);
        if count >= expected {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "exit witness never reached {expected} (saw {count})"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// GUPS smoke: scatter `4 × 2^16` posted adds of 1 per PE across the
/// successor's table (ring keeps the verification exact), one quiet at the
/// end of the timed region, verify every update landed, then finalize.
#[test]
#[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs (prterun -np N ...)"]
fn dvm_gups_smoke() {
    init().expect("PMIx init");
    let pe = my_pe().expect("rank") as usize;
    let n = n_pes().expect("size");
    // t16 table (2^16 u64 slots, 512 KiB) with 4x updates per PE — the
    // gups shape scaled to a smoke-sized run. The typed slice owns the
    // block and frees it on drop; `sym_addr_at` is the symmetric address
    // of each slot on every PE.
    const LOG_SLOTS: usize = 16;
    const SLOTS: usize = 1 << LOG_SLOTS;
    const UPDATES: usize = 4 * SLOTS;

    let table = malloc_slice::<u64>(SLOTS).expect("symmetric table");
    let counter = malloc(16).expect("settle counter (phase-1 counter + phase-2 marks)");
    let counter_offset =
        SymPtr::offset_from(counter, heap_base().expect("heap base")).expect("counter offset");

    // Timed region: the posted-AMO hot path only (no completion per op),
    // one quiet at the end — the batched gups kernel.
    let peer = (pe + 1) % n;
    let mut state: u64 = pe as u64 + 1;
    let started = Instant::now();
    for _ in 0..UPDATES {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let slot = ((state >> 33) as usize) % SLOTS;
        atomic_add_post::<u64>(peer, table.sym_addr_at(slot), 1).expect("post update");
    }
    let posted = started.elapsed();
    quiet().expect("quiet completes the batch");
    let elapsed = started.elapsed();
    println!(
        "PE {pe}: {UPDATES} posted adds = {:.0} ns/op (posts) + quiet {:?} \
         = {:.0} ns/op end-to-end | job total {:.4} GUP/s",
        posted.as_nanos() as f64 / UPDATES as f64,
        elapsed - posted,
        elapsed.as_nanos() as f64 / UPDATES as f64,
        (UPDATES * n) as f64 / elapsed.as_secs_f64() / 1e9,
    );

    // Correctness under measurement: after the settle barrier, every PE's
    // own table holds exactly UPDATES adds (the ring predecessor's whole
    // batch, quiet-complete before it settled).
    settle(counter_offset);
    let sum: u64 = table.iter().sum();
    assert_eq!(sum, UPDATES as u64, "every scattered posted add landed");

    drop(table);
    finalize().expect("PMIx finalize (fence-ordered teardown, 0 ep-close errors)");
}
