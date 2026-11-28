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
use openshmem::symheap::{SymPtr, heap_base, malloc, malloc_local_ptr};

/// A settle barrier over the public surface: every PE adds 1 to PE0's
/// counter slot and quiets, then polls the counter (each `get` drives the
/// transport) until all `n` increments are visible. No PE proceeds to its
/// assertions or to `finalize` while a peer still owes traffic.
fn settle(counter_offset: usize) {
    let n = n_pes().expect("size") as u64;
    atomic_add::<u64>(0, counter_offset, 1).expect("settle counter add");
    quiet().expect("settle quiet");
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let count = get::<u64>(0, counter_offset, 1).expect("settle counter read")[0];
        if count == n {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "settle barrier never reached {n} (saw {count})"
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
    // gups shape scaled to a smoke-sized run.
    const LOG_SLOTS: usize = 16;
    const SLOTS: usize = 1 << LOG_SLOTS;
    const UPDATES: usize = 4 * SLOTS;

    let table = malloc(SLOTS * 8).expect("symmetric table");
    let base = heap_base().expect("heap base");
    let offset = SymPtr::offset_from(table, base).expect("table offset");
    let counter = malloc(8).expect("settle counter");
    let counter_offset = SymPtr::offset_from(counter, base).expect("counter offset");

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
        atomic_add_post::<u64>(peer, offset + slot * 8, 1).expect("post update");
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
    let local = malloc_local_ptr(table).expect("local table pointer") as *const u64;
    let slots = unsafe { std::slice::from_raw_parts(local, SLOTS) };
    let sum: u64 = slots.iter().sum();
    assert_eq!(sum, UPDATES as u64, "every scattered posted add landed");

    finalize().expect("PMIx finalize (fence-ordered teardown, 0 ep-close errors)");
}
