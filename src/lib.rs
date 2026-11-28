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
//! ## Lock inventory (post-init)
//!
//! After [`init::init`], the per-operation path takes exactly ONE lock: the
//! UCX worker serialization mutex (once per call, required by UCX
//! `Serialized` thread mode). State resolution is a lock-free read of the
//! immutable snapshot published at init (see the `init` module docs); peer
//! lookup is one dense-array index. The lifecycle mutex guards only
//! `init`/`finalize` and the heap-mutating allocation calls; the posted-AMO
//! ledger is serialized by the worker lock itself (no mutex of its own),
//! while the nb-request teardown ledger is a lock-free atomic counter.
//!
//! ## Threading contract
//!
//! SHMEM's model applies: calls from user threads are assumed externally
//! serialized per PE. The remaining locks exist for UCX's `Serialized` mode
//! and for request-drop safety (`PutmemRequest`'s worker clone), not general
//! thread safety. Hot-path snapshot reads are safe under this contract
//! because publication happens-before `init` returns and the snapshot is
//! never freed (deliberately leaked at finalize — see `init::finalize`).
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
