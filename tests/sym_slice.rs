//! Typed symmetric slices over the public API, in a two-PE loopback.
//!
//! Run under a PMIx DVM, e.g. (build first, then launch the test binary):
//!
//! ```text
//! prterun -np 2 -x PMIX_SIZE=2 ./target/debug/deps/sym_slice-<hash> --ignored --test-threads=1
//! ```
//!
//! The test allocates two [`symheap::SymSlice`](openshmem::symheap::SymSlice)s
//! (identical offsets on every PE by symmetry), fills them locally, puts one
//! into the peer's memory, gets the peer's table back, writes a remote table
//! straight into a slice with `get_nb` and back with `put_nb`, atomically xors an element of
//! the peer's slice, and verifies every value. Dropping the slices frees
//! both blocks.

use openshmem::barrier::barrier_all;
use openshmem::init::{finalize, init, my_pe, n_pes};
use openshmem::rma::{atomic_xor, get, get_nb, put, put_nb, quiet_pe};
use openshmem::symheap::{SymSlice, malloc_slice};

const WORDS: usize = 64;
const MASK: u64 = 0x0f0f_0f0f_0f0f_0f0f;

fn fill(slice: &mut SymSlice<u64>, pe: u64) {
    for (index, slot) in slice.iter_mut().enumerate() {
        *slot = (pe << 32) | index as u64;
    }
}

fn pattern(pe: u64) -> Vec<u64> {
    (0..WORDS).map(|index| (pe << 32) | index as u64).collect()
}

#[test]
#[ignore = "requires a 2-PE PMIx DVM (prterun -np 2 ...)"]
fn sym_slice_put_get_and_remote_atomic() {
    init().expect("PMIx init");
    let pe = my_pe().expect("rank") as u64;
    let n = n_pes().expect("size");
    assert_eq!(n, 2, "this test needs exactly two PEs");
    let peer = 1 - pe as usize;
    let peer_pe = peer as u64;

    // Drop returns the block to the heap: the next same-size slice reuses
    // the offset (the heap starts empty, so the reused block is at 0).
    let first = malloc_slice::<u64>(WORDS).expect("first slice");
    let first_offset = first.offset();
    drop(first);
    let reused = malloc_slice::<u64>(WORDS).expect("reuse after drop");
    assert_eq!(
        reused.offset(),
        first_offset,
        "Drop freed the block for reuse"
    );
    drop(reused);

    let mut table = malloc_slice::<u64>(WORDS).expect("symmetric table");
    let mut scratch = malloc_slice::<u64>(WORDS).expect("symmetric scratch");
    fill(&mut table, pe);
    fill(&mut scratch, pe);
    barrier_all().expect("barrier after both allocations");

    // The slice offset is symmetric: `table.sym_addr()` names this PE's
    // copy, and the same address names the peer's copy at the same offset.
    // Remote writes land in the peer's scratch; the peer's own `table` is
    // never remotely written, so it is also the remote-read source.
    put(peer, &table, scratch.sym_addr()).expect("put the table into the peer");
    quiet_pe(peer).expect("quiet the peer");

    // `shmem_quiet` does not order the target PE's accesses (#31): this
    // PE's quiet only completes its own put, so the peer may not have
    // executed its put into our scratch yet. Both PEs reach this barrier
    // after their own `quiet_pe`, which orders the peer's put before the
    // read below.
    barrier_all().expect("barrier after both quiet_pe calls");

    // The peer's put is visible in our own scratch (remote write).
    assert_eq!(
        scratch.to_vec(),
        pattern(peer_pe),
        "the peer's put landed in our scratch"
    );

    // Remote read: the peer's table still holds its own pattern.
    let mut remote = vec![0; WORDS];
    get(peer, table.sym_addr(), &mut remote).expect("get the peer's table");
    assert_eq!(
        remote,
        pattern(peer_pe),
        "the remote get read the peer's table"
    );

    // Non-blocking: read the peer's table into this PE's scratch in two parts,
    // then write it back into the peer's table.
    scratch.fill(0);
    let (low, high) = scratch.sym_mut(..).split_at_mut(WORDS / 4);
    let mut gets = [
        get_nb(peer, table.sym_addr(), low).expect("post the first get"),
        get_nb(peer, table.sym_addr_at(WORDS / 4), high).expect("post the second get"),
    ];
    for request in &mut gets {
        request.wait().expect("get completes");
    }
    drop(gets);
    assert_eq!(scratch.to_vec(), pattern(peer_pe), "both gets landed");
    let mut request = put_nb(peer, &scratch, table.sym_addr()).expect("post the put");
    request.wait().expect("put completes");
    drop(request);

    // Remote atomic xor on one element of the peer's table. Both PEs xor the
    // peer's slot 0, so each table's slot 0 ends up masked.
    atomic_xor::<u64>(peer, table.sym_addr_at(0), MASK).expect("remote atomic xor");
    quiet_pe(peer).expect("quiet the atomic xor");
    barrier_all().expect("barrier after the atomic xor");

    let mut observed = [0];
    get(peer, table.sym_addr_at(0), &mut observed).expect("get slot 0");
    assert_eq!(
        observed,
        [(peer_pe << 32) ^ MASK],
        "the remote xor landed on the peer's slice"
    );

    drop(scratch);
    drop(table);
    finalize().expect("finalize");
}
