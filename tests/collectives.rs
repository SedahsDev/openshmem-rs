#![cfg(feature = "collectives")]

//! DVM integration scaffold for Phase 5. Every execution test remains ignored
//! until the PRRTE/UCC launcher harness is available.

#[test]
#[ignore = "requires DVM + UCC"]
fn prterun_collectives_smoke() {
    openshmem::init::init().expect("PMIx initialization");
    openshmem::coll::barrier().expect("UCC barrier");
    openshmem::init::finalize().expect("PMIx finalization");
}

/// A crate that depends only on openshmem-rs can name the operator.
#[test]
#[ignore = "requires DVM + UCC"]
fn reductions_are_callable_from_another_crate() {
    use openshmem::coll::{UccReductionOp, reduce};

    openshmem::init::init().expect("init");
    let me = openshmem::init::my_pe().expect("my_pe") as u64;
    let n = openshmem::init::n_pes().expect("n_pes") as u64;
    let mut values = openshmem::symheap::malloc_slice::<u64>(2).expect("malloc_slice");
    values.copy_from_slice(&[me + 1, 1]);
    reduce(UccReductionOp::Sum, &mut values).expect("sum");
    assert_eq!(*values, [n * (n + 1) / 2, n]);
    values[0] = me;
    reduce(UccReductionOp::Max, &mut values).expect("max");
    assert_eq!(*values, [n - 1, n]);
    drop(values);
    openshmem::init::finalize().expect("finalize");
}
