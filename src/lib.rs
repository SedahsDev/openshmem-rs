//! # openshmem
//!
//! An OpenSHMEM-style **partitioned global address space (PGAS)** library for Rust,
//! modeled on the OSSS-UCX reference implementation and built on three SedahsDev
//! binding crates:
//!
//! - `pmix` — process bootstrap, rank/size discovery, key/value exchange
//! - `ucx-sys` — RMA (`put`/`get`), atomic ops, `fence`/`flush`, symmetric-memory
//!   registration and rkey packing
//! - `ucc` (optional) — collectives (`barrier`, `broadcast`, `collect`, `reduce`)
//!
//! Phase 1 provides a contiguous UCX-registered symmetric heap and address-only
//! allocation tokens; the phased implementation roadmap lives in the issue
//! tracker.
//!
//! ## Progress guarantee
//!
//! This crate makes the same guarantee the OpenSHMEM model makes: **every
//! library call advances pending operations**. There is deliberately no
//! user-facing progress API — matching the Sandia SOS transport (`complete_op`
//! "must generate progress to avoid deadlock") and OpenMPI's OSHMEM, where
//! every API call and spin-wait internally invokes `opal_progress` and no
//! progress entry point is exposed. Concretely, on this crate:
//!
//! - every blocking RMA/AMO operation drives `ucp_worker_progress` in its own
//!   completion loop until the posted request completes,
//! - the non-blocking request handles' `test`/`wait` methods progress the
//!   worker on every poll (a poll never starves the transport), and
//! - the UCC collective wait/test paths drive `ucc_context_progress` between
//!   polls.
//!
//! Application-level polling therefore can never deadlock on a quiet worker.
//!
// The crate-level `forbid(unsafe_code)` policy is intentionally relaxed for
// the single narrow `SymHeap` Send implementation required by global state;
// all other library code remains safe Rust.

pub mod bootstrap;
#[cfg(feature = "collectives")]
pub mod coll;
#[cfg(feature = "device")]
pub mod device;
pub mod error;
pub mod init;
pub mod rma;
pub mod symheap;
