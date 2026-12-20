//! # openshmem
//!
//! An OpenSHMEM-style **partitioned global address space (PGAS)** library for Rust,
//! modeled on the OSSS-UCX reference implementation and built on SedahsDev
//! binding crates:
//!
//! - `pmix` — process bootstrap, rank/size discovery, key/value exchange
//! - one **compile-time-selected transport backend**:
//!   - `ucx-sys` (the default `ucx` feature) — RMA (`put`/`get`), atomic
//!     ops, `fence`/`flush`, symmetric-memory registration and rkey packing
//!   - `libfabric-rs` (the `libfabric` feature) — the same surface over
//!     `fi_write`/`fi_read`/`fi_atomic` with a `tcp;ofi_rxm`-class
//!     provider
//! - `ucc` (optional) — collectives (`barrier`, `broadcast`, `collect`, `reduce`)
//!
//! ## The compile-time transport option
//!
//! The backend is a **compile-time option**: the default `ucx` feature
//! selects `transport::ucx::UcxTransport`, the `libfabric` feature
//! selects `transport::libfabric::FiTransport`, and the crate refuses
//! to build with both or neither (the `compile_error!`s below). Every
//! module above the `transport` surface talks to the selected backend
//! through the sealed `Transport` trait only; the two backends are
//! never linked into one binary, and no runtime selection exists or is
//! planned (the option is a build decision, matching the
//! one-provider-per-process SHMEM model).
//!
//! Phase 1 provides a contiguous registered symmetric heap and address-only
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
//! - every blocking RMA/AMO call — put, get, and the strict, fetching and
//!   posted AMO families — and every `quiet`/`quiet_pe`/`fence` runs **at
//!   least one** round of the backend's progress (UCX: `ucp_worker_progress`;
//!   libfabric: the `FI_PROGRESS_MANUAL` CQ drain), and keeps running
//!   rounds in its completion loop until the posted operation completes.
//!   (A zero-length put or get is the exception: it returns before
//!   posting anything and runs no round.)
//!   That includes a call the backend completes immediately, with no
//!   completion loop at all (UCX `Completion::Immediate`, an inline
//!   flush, `ucp_atomic_post` with no pending request, `ucp_worker_fence`;
//!   libfabric posted AMOs): it runs one non-blocking round before
//!   returning (#102), so a PE spinning on, say, a self-targeted fetch or
//!   cswap keeps applying the peers' operations that need its progress,
//! - the non-blocking request handles' `test`/`wait` methods drive one
//!   round of the backend's progress on every poll of a request that is
//!   still in flight (a poll loop never starves the transport),
//! - the UCC collective wait/test paths drive `ucc_context_progress`
//!   between polls,
//! - the point-to-point waits ([`sync::wait_until`], [`sync::wait`]) run
//!   one transport progress round per poll through the shared
//!   [`sync::progress_until`] loop,
//! - the native barrier engine ([`barrier`]) and the native collectives
//!   ([`collective`]) drive one backend progress round per poll of their
//!   wait loops, and
//! - the FCFS lock waits ([`lock::set_lock`], [`lock::clear_lock`]) run
//!   on [`sync::progress_until`].
//!
//! Application-level polling therefore can never deadlock on a quiet worker.
//! Not covered: [`rma::putmem_nb`]/[`rma::getmem_nb`] when the operation
//! is already complete. Their post step runs no progress round, and a
//! request that completed at post time (UCX inline completion) or on an
//! earlier poll returns from `test`/`wait` at once, without one. A loop
//! of nb posts that complete inline, each followed by `test`/`wait`,
//! therefore never progresses the worker. Nor are the handle-less
//! [`rma::putmem_nbi`]/[`rma::getmem_nbi`] posts: a post runs no progress
//! round of its own (only a bound drain that has to wait does, or, on
//! libfabric, a post retrying `-FI_EAGAIN`); their completion point
//! (`quiet`, a barrier) drives progress.
//!
//! ### Passive-target progress and the `progress-thread` feature
//!
//! The guarantee above covers PEs that are *inside* a library call.
//! OpenSHMEM 1.3 §Execution Model ("Progress of OpenSHMEM Operations") also
//! requires that peers can complete communication with a PE that is
//! computing and makes **no** library calls. With one-sided offload the
//! default build meets that (measured for UCX's one-host `sysv`/`posix` +
//! `cma` selection, C1 in `docs/CONFORMANCE.md`; expected, not measured,
//! for UCX rc/dc). On
//! a transport **without** offload (UCX `tcp`, libfabric `tcp;ofi_rxm`)
//! **the default build does not conform**: a compute-bound target serves
//! nothing until its next library call. Two opt-ins close this gap:
//!
//! - the `progress-thread` feature (NOT the default, either transport)
//!   adds a per-PE background progress thread, at the cost described in
//!   the lock inventory below;
//! - on libfabric, `OPENSHMEM_RS_FI_PROGRESS=auto` asks the provider for
//!   `FI_PROGRESS_AUTO` and keeps it only if an init self-test proves the
//!   provider really progresses without calls (see
//!   `transport::libfabric`).
//!
//! On libfabric, `quiet` is remote completion in every build
//! (`FI_DELIVERY_COMPLETE`, or a read-fence fallback; init fails when the
//! provider offers neither), so a `quiet` towards a compute-bound target
//! without either opt-in waits for that target's next library call.
//!
//! ## Lock inventory (post-init)
//!
//! After [`init::init`], the per-operation path `shmem_init` publishes
//! takes **ZERO locks**: the UCX worker runs `ThreadMode::Single` behind
//! ucx-rs's lock-free `StWorker` (no UCX internal mutex and no binding
//! mutex), and state resolution is a lock-free read of the immutable
//! snapshot published at init (see the `init` module docs); peer lookup
//! is one dense-array index. `init_thread(SERIALIZED)` in the same binary
//! publishes a Serialized UCX worker: every RMA/AMO/quiet takes that one
//! mutex, and quiet holds it for the flush. On libfabric that request
//! changes only the threading hint and grant (`FI_THREAD_DOMAIN` or
//! `FI_THREAD_SAFE`); the libfabric path takes no crate lock at any
//! level. The lifecycle mutex guards
//! only `init`/`finalize` and the heap-mutating allocation calls; posted
//! AMOs are `ucp_atomic_post` calls with no shared state of their own,
//! while the nb-request teardown ledger is a lock-free atomic counter.
//!
//! **Under the opt-in `progress-thread` feature** the UCX worker runs
//! `ThreadMode::Serialized` behind the same mutex on every init, and the
//! advertised level is not raised. The libfabric backend takes NO crate
//! lock in that build: its progress thread only reads a counter through
//! libfabric-rs's `ProgressHandle`, which exists only under a granted
//! `FI_THREAD_SAFE` domain, so the provider serializes that read against
//! the application thread's calls itself. The progress thread is internal
//! and touches only the worker (UCX) or the counter (libfabric).
//!
//! ## Threading contract
//!
//! `shmem_init` provides FUNNELED (decision D1). Other threads may exist
//! and run non-OpenSHMEM code. Only the thread that called `init` or
//! `init_thread` may call the library on that path. The UCX worker is
//! `ThreadMode::Single` behind the lock-free `StWorker`, so a library
//! call from another thread is undefined behavior. `init_thread(SERIALIZED)`
//! provides SERIALIZED when the transport grants it (UCX: a Serialized
//! worker; libfabric: a `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` domain):
//! another thread may call while the first is outside the library, not
//! concurrently. Otherwise it provides FUNNELED and init still succeeds.
//! `init_thread(MULTIPLE)` provides MULTIPLE on both transports when
//! the transport's grant implements it without a crate mutex, and any
//! threads may then call at once:
//! - UCX: when UCX grants `ThreadMode::Multi` (a UCX built
//!   `--enable-mt`), the default context is ucx-rs `MultiWorker` (#150).
//! - libfabric: when the domain grant is `FI_THREAD_SAFE`
//!   (`tcp;ofi_rxm`), init builds the default context and every context
//!   on libfabric-rs's `SafeDomain` handles with `Shareable` state,
//!   chosen at init (#151).
//!
//! Without that grant (a non-MT UCX, a libfabric grant that is not SAFE)
//! a MULTIPLE request gets the SERIALIZED-or-FUNNELED answer above. A
//! FUNNELED or SERIALIZED init keeps the one-thread stack and its
//! `Cell`/`RefCell` hot state, ordered by the program's serialization.
//! The no-ctx put/get path does not load the level and does not take a
//! lock of its own.
//!
//! Under the Single-mode worker the contract is LOAD-BEARING: **every
//! library interaction — posts, gets, quiet, held non-blocking request
//! `test`/`wait`/drop, finalize, collectives — must happen on the init
//! thread**. There is no worker mutex on that path to make cross-thread
//! access safe. Held `PutmemRequest`/`GetmemRequest` stay `!Send` on both
//! paths; this crate does not revive cross-thread request testing. Hot-path
//! snapshot reads are safe because publication happens-before `init`
//! returns and the snapshot is never freed (deliberately leaked at
//! finalize — see `init::finalize`).
//!
// The crate-level `forbid(unsafe_code)` policy is intentionally relaxed for
// the single narrow `SymHeap` Send implementation required by global state;
// all other library code remains safe Rust.

// Pre-existing public docs deliberately cross-reference crate-internal
// items (the `HotContext` snapshot, the `HOT` static, `with_hot`, the
// transport's worker handling) — these are internal architecture notes on
// the public API surface, and the links resolve for any reader of the
// source. Allowed at crate level so a `RUSTDOCFLAGS=-D warnings` doc gate
// reports real breakage (unresolved links, malformed docs) instead of
// these intentional cross-references.
#![allow(rustdoc::private_intra_doc_links)]

// The compile-time transport option's gate: exactly one of `ucx` (the
// default) and `libfabric` must be selected, and the UCC-backed
// `collectives` feature requires the UCX transport (UCC 1.9's only
// team library component, tl/ucp, drives a UCX worker — there is no
// libfabric component to build a UCC context on). These are
// compile-time contract violations, so they fail the build with the
// exact remedy in the message instead of linking a broken surface.
#[cfg(all(feature = "ucx", feature = "libfabric"))]
compile_error!(
    "the `ucx` and `libfabric` features are mutually exclusive: the transport \
     backend is a compile-time option — select exactly one (the default is `ucx`)"
);
#[cfg(not(any(feature = "ucx", feature = "libfabric")))]
compile_error!(
    "no transport backend selected: enable exactly one of the `ucx` (the \
     default) or `libfabric` features — a bare `--no-default-features` \
     build has no backend to serve RMA/AMO on"
);
#[cfg(all(feature = "collectives", feature = "libfabric"))]
compile_error!(
    "the `collectives` feature requires the `ucx` transport: UCC 1.9 drives \
     a UCX worker through its tl/ucp component and has no libfabric \
     component — build with the default `ucx` feature to use collectives"
);

pub mod addr;
// Decision #72's regression guard: a lexical source lint over the library
// that fails `cargo test --lib` on the CPU-atomic read-modify-write shapes
// it lists (see the module for those and its known misses).
#[cfg(test)]
mod amo_guard;
pub mod barrier;
pub mod bootstrap;
#[cfg(feature = "collectives")]
pub mod coll;
pub mod collective;
pub mod ctx;
pub mod dataseg;
#[cfg(feature = "device")]
pub mod device;
pub mod env;
pub mod error;
pub mod exeid;
pub mod init;
pub mod lock;
#[cfg(feature = "progress-thread")]
mod progress;
pub mod reduction;
pub mod rma;
pub mod symheap;
pub mod sync;
pub mod thread;
pub mod transport;
