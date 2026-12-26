# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed (breaking)

- **Communication routines no longer copy user data through a buffer of this
  crate.** The transport works on the caller's memory.
  - `rma::getmem` and `rma::get` write into a slice from the caller instead of
    returning a `Vec`. `getmem_into` and `ctx_getmem_into` are now `getmem` and
    `ctx_getmem`.
  - `rma::putmem_nb` and `getmem_nb` are replaced by the typed `put_nb` and
    `get_nb`, which take symmetric memory (`symheap::SymRef`, `SymMut`) and
    return one request type, `RmaRequest`. Dropping a request waits for its
    transfer.
  - The `coll` routines take a symmetric source and destination.
    `CollectiveRequest::result` is gone, because the result is in the
    destination. `scatter` no longer sends the whole source to every PE. The
    aliases `reduce_scatter_block` and `reduce_scatter_block_nb` are removed.
    `reduce` refuses an empty buffer, as `reduce_nb` did.
  - `finalize` fails while a `CollectiveRequest` is held.
  - `reduction::reduce` accumulates in `dest`, which must be aligned for its
    type.
- On UCX, blocking put and get, and with them the C put and get routines and the
  native collectives, used to copy through a heap buffer. On libfabric, a
  blocking get used to rewrite every byte of the destination after the transfer.
- On libfabric, the process aborts if the completion queue fails while a call
  waits for a transfer. Before, the call returned an error with the transfer
  still using the caller's buffer.
- `alltoalls` with a strided source and a contiguous destination sends one put
  per element instead of packing the block first.

### Added

- `coll::UccReductionOp`, so that a crate can call the `coll` reductions without
  depending on ucc-rs.
- `symheap::SymSlice::sym` and `sym_mut` borrow a part of a symmetric
  allocation.
- **The OpenSHMEM 1.4 conformance claim (#149, slice 22).**
  `SHMEM_MAJOR_VERSION` / `SHMEM_MINOR_VERSION` are now 1 / 4 (the
  `_SHMEM_*` aliases follow), `shmem_info_get_version` returns 1, 4 (a
  unit test checks it against the header), and the `SHMEM_VERSION` /
  `SMA_VERSION` line names OpenSHMEM 1.4. `tools/conformance_run.sh` is the
  1.4 evidence matrix: every matrix configuration (C1-C4, N1, N2) also runs
  the 1.4 specification examples (`SPEC_VERSION=1.4`, suite
  `spec_examples14`) and SOS v1.4.5 `test/unit` (`SOS_SUITE=unit145`, suite
  `sos_unit145`), so the separate recorded `SOS145` configuration is gone
  (`CONFIGS=SOS145` is now refused). M1 and M3 are gated: a MULTIPLE row
  that is NOTRUN, BUILDFAIL or FAIL fails the run. N1 and N2 and the C1/C3
  `serialized` suite stay recorded, not gated. A run on a narrower
  `CONFIGS` or `NPS` says so in its last line, and the metadata records the
  configuration list. SOS v1.4.5 `spec-example/shmem_ctx_pipelined_reduce.c`
  is in scope in `tools/sos_spec_example.tsv` (FUNNELED, as
  `spec/sos145-scope.txt` already classed it). `tools/sos_tests.sh` now
  compiles every suite with `-DSHMEM_NO_DEPRECATION_WARNINGS` (the phase's
  "harnesses pass the opt-out" rule; before, only `unit145` and
  `multiple145` did). The report lists the 1.4
  example run's `shmem_ctx` as `deferred` (it runs in M1/M3's `spec_ctx`).
  The `ctx_rma` scope row clears `OPENSHMEM_RS_FI_PROGRESS` so C4's exported
  `=auto` does not make that row refuse to pass. The run of record is
  `docs/conformance/7c807172790133f9a3afc58792f2dfd554b65e64.md`.

- **Typed symmetric slices (#31).** `symheap::malloc_slice::<T>(n)` (and
  `SymHeap::malloc_slice`) returns a `SymSlice<T>` owning `n` elements from
  the symmetric heap: it derefs to `&[T]`/`&mut [T]`, is aligned to
  `align_of::<T>`, and frees the block to the heap's free list on drop.
  `SymSlice::sym_addr`/`sym_addr_at` hand the symmetric address(es) to
  `rma::put`/`get`/atomics, so an application `Vec<u64>`-style table no
  longer needs `ucx-sys`, `malloc_local_ptr`, or a hand-computed offset.
  The memory is uninitialized on return (initialize before reading); the
  heap segment is registered until `finalize`, after which the mapping is
  reclaimed, as with `shmem_malloc`/`shmem_free` (there is no per-allocation
  unmap). `T` must implement `symheap::UnsafeValidSliceElem` (the ten
  `rma::Pod` scalars do).

- **MULTIPLE claim rows M1 and M3 (#152, slice 27).**
  `tools/conformance_run.sh` records two MULTIPLE configurations, not gated
  until slice 22: M1 is the C2 library (`progress-thread`, `UCX_TLS=tcp,self`)
  loading an `--enable-mt` libucp (`MT_UCX_PREFIX`, default
  `~/.local/ucx-mt`; its version, `ENABLE_MT` and configure flags go into the
  metadata), M3 is the C3 library (libfabric `progress-thread`,
  `FI_PROVIDER='tcp;ofi_rxm'`). Each runs a `thread_level` suite
  (`tests-c/query_thread.c`: `shmem_init` on that same library still provides
  FUNNELED, `init_thread(MULTIPLE)` provides MULTIPLE, the progress thread is
  started; a host that does not grant MULTIPLE records `NOTRUN` with the
  provided level, never a pass, and skips the rest), the specification's
  `shmem_ctx.c` (`SPEC_VERSION=1.4 THREAD_LEVEL=MULTIPLE ONLY=shmem_ctx
  spec_examples.sh`, now built with `-fopenmp`, with an output checker), and
  the new `SOS_SUITE=multiple145` of `sos_tests.sh`: SOS v1.4.5 `mt_a2a`,
  `mt_contention`, `mt_lock_test` (+ `mt_lock.c`), `mt_membar`, `threading`,
  `thread_wait`, `web` and `spec-example/shmem_ctx.c`, with its own list
  `spec/expected-fail-sos-multiple145.txt` (empty: all eight pass at np 2 3 4
  on M1 and M3). An OpenMP program must load libgomp and the compiler must
  define `_OPENMP`, so it cannot pass single-threaded. C1 and C3 also record
  a not-gated `serialized` suite (`init_thread(SERIALIZED)` + `query_thread`).
  The FUNNELED runs are unchanged: `spec_examples.sh` still DEFERs
  `shmem_ctx` below `THREAD_LEVEL=MULTIPLE`.

- **MULTIPLE on both transports (merge of #150 and #151, slices 25 and
  26).** `init_thread(MULTIPLE)` provides MULTIPLE on UCX on a
  `ThreadMode::Multi` grant (`MultiWorker`) and on libfabric on an
  `FI_THREAD_SAFE` grant (`SafeDomain`); anything else gets
  SERIALIZED-or-FUNNELED. A shareable context at MULTIPLE is now
  `CtxThreading::Multi` on both backends: UCX builds its own
  `MultiWorker`, libfabric builds the same `Shareable` `SafeDomain` lane
  it builds for `SHMEM_CTX_SERIALIZED` (a `Multi` context on the raw
  libfabric stack is refused with an internal error; `crate::ctx` never
  asks for one). `dvm_smoke.sh` expects `query_thread/multiple` and
  `init_multiple` to provide MULTIPLE on an `--enable-mt` libucp and on
  libfabric `tcp;ofi_rxm` (`OSH_EXPECT_MULTIPLE=0|1` overrides either).

- **libfabric: `init_thread(MULTIPLE)` provides MULTIPLE on an
  `FI_THREAD_SAFE` grant (#151, slice 26).** A MULTIPLE request hints
  `FI_THREAD_SAFE`; when the domain grant is SAFE (`tcp;ofi_rxm` on Beast)
  init wraps it in libfabric-rs's `SafeDomain` and builds the default
  context and every context on its `Sync` handles (`SafeEp`, `SafeCq`,
  `SafeCntr`, `SafeAv`), with no crate lock. The default context and the
  shareable contexts are `Shareable` lanes (atomic counts, per-context
  tables, and a per-epoch completion ledger, so a quiet waits for exactly
  the operations posted before it even when another thread's later post
  completes first); a PRIVATE context is a one-thread lane on `SafeDomain`
  handles, entered only by its creator. Every context wait also reads the
  default RX counter, so blocking calls on any context progress the
  default endpoint; the progress thread reads that `Sync` counter. A
  grant that is not SAFE (`SafeDomain::new` refuses it) keeps the raw
  stack and provides SERIALIZED (DOMAIN) or FUNNELED, and init succeeds.
  `shmem_init` and `init_thread(SINGLE|FUNNELED|SERIALIZED)` keep the raw
  one-thread stack unchanged (zero-sized ledger and rounds; no lock, no
  atomic RMW). `ThreadLevel::granted` now answers MULTIPLE only on a
  MULTIPLE ceiling, which the libfabric `SafeDomain` stack reports (and,
  since #150 below, a UCX `ThreadMode::Multi` grant). Tests: libfabric unit tests
  (SafeDomain stack data path, four threads on shareable lanes, the epoch
  ledger, non-SAFE fallbacks incl. a real sockets DOMAIN grant), the DVM
  tests `dvm_lf_multiple_private_contexts_run_concurrently` (thread B's
  PRIVATE-context rounds complete while thread A is blocked in
  `ctx_quiet` on a stalled PE) and
  `dvm_lf_multiple_on_a_grant_that_is_not_safe_provides_a_lower_level`,
  and `dvm_smoke.sh` rows `query_thread/multiple` (expects MULTIPLE on
  libfabric) and `lf_thread_level/multiple` (two PRIVATE-context threads
  per PE in C).

### Fixed

- **UCC runs in multi-threaded mode at SERIALIZED and MULTIPLE.** The
  `collectives` feature always asked UCC for single-threaded mode, which UCC
  documents only for programs with one thread. UCC needs a UCX built with
  `--enable-mt` for the multi-threaded mode. At SERIALIZED on any other UCX,
  collectives work as before, in single-threaded mode.
- **Overlapping UCC collective calls are refused (#189).** With the
  `collectives` feature, two threads could enter the same UCC handles through
  `&Runtime` from safe code. `coll::*` calls, and `test`/`wait` on a
  `CollectiveRequest`, now return `Error::Usage` when another thread is inside
  one. The program must order them, as OpenSHMEM requires at SERIALIZED and
  MULTIPLE. The manual `unsafe impl Send + Sync for Runtime` is removed.
  Ordered calls from several threads work as before.
- **Barrier signals are flushed before return (#154).** `shmem_barrier`
  quieted user RMA, posted its dissemination AMOs, and returned. On UCX
  those AMOs are `ucp_atomic_post`, which can return while the operation
  is still queued, and the wait does no further progress when the inbound
  count is already satisfied. The default build has no progress thread, so
  a PE that then left the library (the `peer_failure` leaver's 100 ms
  sleep, then SIGKILL) dropped the signal. At np 4 under the default
  transport that left PE 0 and PE 2 spinning in the opening barrier; PE 1
  had reached the put loop and was aborted inside UCX (`cma_ep.c`
  `process_vm_writev`, rc 134), which is a local fatal handler, not a PMIx
  event, and the wait does not poll PMIx. `barrier` now quiets again after
  the signals, so they are remotely visible before any member returns.
  `sync` is unchanged (it must not complete user RMA).
  `peer_failure_check.sh` repeats the np=4 kill row `NP4_KILL_REPEATS`
  times (default 20), each still under the 120 s timeout.

- **libfabric: contexts no longer stop at 48 per PE (#176).** Every
  counter the libfabric backend opens (the default endpoint's TX and RX
  counters, and each context's) is now `FI_WAIT_NONE`; CQs already were.
  Nothing waits on them: the TX counters are read only by unit tests, and
  the progress thread reads the default RX counter with `fi_cntr_read`,
  which runs provider progress whatever the wait object. With a wait object
  on any bound counter, 1.22.0 rxm nests its internal MSG CQ's wait fd into
  each such counter at `fi_enable`, and that nesting failed with -22 at
  about 100 wait objects per process. On `tcp;ofi_rxm` the 49th
  `shmem_ctx_create` failed and, with 32 live contexts, the first operation
  on the 17th (SOS `many-ctx`). Now all 255 slots can be created and used
  (np 2 and 3, with and without `progress-thread`; with
  `FI_OFI_RXM_MSG_RX_SIZE=16`, see below). The next limit is
  memory: each context endpoint preposts 4096 16 KiB receive buffers, about
  135 MB per context per PE at the provider defaults
  (`FI_OFI_RXM_MSG_RX_SIZE` shrinks it). Under
  `OPENSHMEM_RS_FI_PROGRESS=auto` rxm gives every endpoint's internal MSG
  CQ an fd wait set of its own, and first touch still fails with -22 near
  the 244th context at np 2. `dvm_smoke.sh` now requires the
  `exhaust` row to reach 64 contexts on every PE and runs the ctx rows with
  `FI_OFI_RXM_MSG_RX_SIZE=16` unless the caller set it.

- **Allocation barriers follow the OpenSHMEM 1.4 placement (#137, slice 10
  of #126).** `shmem_free` barriers on entry, before the free, so a peer's
  in-flight default-context put completes before the offset can be reused.
  A moving `shmem_realloc` barriers on entry before the copy, and again on
  exit. `shmem_malloc` and `shmem_align` still barrier only on exit. The
  barrier is `shmem_barrier_all` and quiets only the default context.

- **libfabric default provider no longer calls `setenv` (#140 gate).**
  When `FI_PROVIDER` is unset, `tcp;ofi_rxm` is passed on the `fi_getinfo`
  hints. The process environment is not modified: `SHMEM_THREAD_FUNNELED`
  allows other threads during init, and those threads may call `getenv`.
  An explicit `FI_PROVIDER` is not also hinted, so it still wins.

### Added

- **UCX `init_thread(MULTIPLE)` provides MULTIPLE (#150, slice 25 of
  #126).** On a UCX that grants `ThreadMode::Multi` (a UCX built with
  `--enable-mt`; Beast: `~/.local/ucx-mt`), `init_thread(MULTIPLE)`
  publishes the default worker as ucx-rs `MultiWorker` and provides
  MULTIPLE. That path takes no crate mutex: every wait on it (blocking
  RMA/AMO, `quiet`, the nbi bound drain, the barrier's waits) is a
  progress + poll loop on the calling thread, `fence` is
  `MultiWorker::fence` (a flush; UCX's strong `ucp_worker_fence` waits
  holding its worker lock), and the default context's released-nbi count
  is the `Shareable` atomic. At MULTIPLE a shareable `shmem_ctx_create`
  gets its own Multi worker with `Shareable` state; `SHMEM_CTX_PRIVATE`
  stays a `ThreadMode::Single` `StWorker` on its creator thread and
  `SHMEM_CTX_SERIALIZED` stays Serialized. Every context wait still runs a
  round on the default worker, which at MULTIPLE takes no crate lock, and
  the `progress-thread` thread calls `MultiWorker::progress` and never
  enters a Single worker. A UCX built without `--enable-mt` grants Single
  for a Multi request; init then creates a Serialized worker and provides
  SERIALIZED, as before. `shmem_init` is unchanged (StWorker, FUNNELED):
  the release `shmem_putmem`, `shmem_getmem`, `shmem_putmem_nbi`,
  `shmem_getmem_nbi`, `shmem_quiet`, `shmem_fence` and the `long` AMOs
  disassemble identically to main's, callees included; the wait/test
  family's progress loop gained one predicted compare for the third
  worker arm (no lock, no atomic). This slice leaves libfabric unchanged
  (libfabric's MULTIPLE is #151, above). Evidence: unit tests (Multi handle published,
  two threads on the Multi default and on a shareable context, a quiet
  blocked on a silent tcp peer does not stop another thread, the progress
  source is the `MultiWorker`), the DVM test
  `dvm_ctx_multiple_private_contexts_run_concurrently` (two PRIVATE
  contexts on two threads; B's put + quiet rounds complete inside A's
  quiets) and `tests-c/init_multiple.c` with `dvm_smoke.sh` rows. The
  `query_thread multiple` and `init_multiple` rows expect MULTIPLE exactly
  when the loaded libucp's `ucx_info -b` says `ENABLE_MT 1`
  (`OSH_EXPECT_MULTIPLE=0|1` overrides the probe).
- **C API context RMA (#146, slice 19 of #126).** `libopenshmem` exports
  every v1.4 `shmem_ctx_*` routine of §shmem_put, §shmem_get,
  §shmem_put_nbi, §shmem_get_nbi, §shmem_iput, §shmem_iget, §shmem_p and
  §shmem_g: `shmem_ctx_TYPENAME_{put,get,put_nbi,get_nbi,iput,iget,p,g}`
  for the 24 types of Table stdrmatypes, the sized
  `shmem_ctx_{put,get,iput,iget}{8,16,32,64,128}` and
  `shmem_ctx_{put,get}{8,16,32,64,128}_nbi`, and
  `shmem_ctx_{put,get}mem[_nbi]` (226 symbols; symbol audit 757/901).
  They are generated in `openshmem-c/src/rma/ctx.rs` from one typed and one
  sized row table, pinned row for row by unit tests to slice 06's tables
  (`rma.rs`, `rma/nbi.rs`, `strided.rs`) and to the inventory's prototypes.
  `SHMEM_CTX_DEFAULT` runs the no-ctx routine's own shim, so
  `shmem_ctx_int_put(SHMEM_CTX_DEFAULT, ...)` is `shmem_int_put`; the
  no-ctx routines are unchanged (`shmem_int_p`, `shmem_putmem`,
  `shmem_uint64_put`, `shmem_int_put_nbi`, `shmem_int_g` and
  `shmem_getmem` disassemble identically to main's, callees included). A
  created context's transfer runs on that context's worker (UCX) or
  endpoint (libfabric), and its remote completion is that context's
  `shmem_ctx_quiet` (or `shmem_ctx_destroy`); `shmem_quiet` and the
  barriers complete the default context only. A destroyed or invalid
  handle is refused exactly as `shmem_ctx_quiet` refuses it (a fatal usage
  error with the same text), zero counts included. Strides below 1 stay
  fatal on the context `iput` and `iget`. `shmem_ctx_longdouble_p` / `_g`
  are naked ABI shims like their no-ctx twins (`longdouble_abi_check.sh`
  now checks all four). Rust: `rma::ctx_putmem`, `ctx_getmem_into`,
  `ctx_putmem_nbi` and `ctx_getmem_nbi` are public, and they resolve a
  non-default context even for an empty transfer. New
  `tests-c/ctx_rma.c` with dvm_smoke rows: `ok` (every routine on three
  contexts, the C11 ctx-arity generics, `shmem_uint64_put`), `scope-tcp`
  (with a stalled target, ctx A's put_nbi is not completed by
  `shmem_quiet()` and is completed by `shmem_ctx_quiet(A)`; a mutant whose
  `shmem_quiet` flushes every context fails it) and ten fatal rows. The 1.4
  spec example `shmem_ctx_pipelined_reduce` now passes and leaves the
  derived xfail list (its checker expects no output); the four SOS 1.4.5
  `c11_test_shmem_{g,get,p,put}` rows of `expected-fail-sos145.txt` are
  gone (unit145 72/82 + 10 expected-fail).
- **C API context AMOs (#147, slice 20 of #126).** `libopenshmem` exports
  the 144 `shmem_ctx_TYPENAME_atomic_*` routines: Table stdamotypes ×
  compare_swap / fetch_add / fetch_inc / add / inc, Table extamotypes ×
  fetch / set / swap, and Table bitamotypes × and / or / xor and the
  fetching forms (`openshmem-c/src/amo/ctx.rs`). They are generated from
  the same row lists as the non-ctx names: each table in `amo.rs` is now
  one row macro expanded by both forms, and the non-ctx routines'
  machine code is unchanged. `SHMEM_CTX_DEFAULT` takes the no-ctx path. A
  created context runs the AMO on its own worker (UCX) or endpoint
  (libfabric). Fetching routines complete in the call. A non-fetching
  `add` / `inc` / `and` / `or` / `xor` is complete at `shmem_ctx_quiet` on
  that context, not at `shmem_quiet` or a barrier (`tests-c/ctx_amo.c`
  shows both halves on `UCX_TLS=tcp,self` and `tcp;ofi_rxm`). On UCX
  the context's posted AMO stays locally blocking (#170). `set` is the
  strict swap, as without a context. Invalid and destroyed handles are
  fatal usage errors with `shmem_ctx_quiet`'s messages. The core adds
  one public wrapper per operation, `rma::ctx_atomic_{add,xor,and,or}_post`,
  `ctx_atomic_swap_post`, `ctx_atomic_{fadd,fxor,fswap,fand,for}` and
  `ctx_atomic_fcswap`.

- **Per-context state model for MULTIPLE, Rust internals (#148, slice 21
  of #126).** Context bookkeeping is typed by a state model chosen by a
  type parameter (`transport::state`): `OneThread` keeps `Cell` /
  `RefCell` / `OnceCell`, and `Shareable` uses `AtomicU64`, a
  per-context `Mutex` and `OnceLock`. This covers UCX's released-nbi
  count and endpoint slots, and libfabric's posted and drained counts,
  completion inbox and read-fence tables (one mutex per lane). Every
  context this build creates, including the default one, is `OneThread`.
  MULTIPLE is still not provided, and the release code of the FUNNELED
  put/nbi/quiet path is unchanged (UCX instruction streams are identical
  to main's). A table borrow is never held across a post or a wait. Test
  builds panic if one is, and also panic if any data-plane wait (quiet,
  barrier signal wait, `progress_until`, `ctx_destroy`'s quiet) runs
  with the lifecycle mutex held. Context first touch on libfabric now
  reads a frozen address table instead of the transport's `RefCell`.
  A `Shareable` count's retirement saturates at zero, so two concurrent
  quiets on one shareable context cannot wrap UCX's released-nbi count.
  SAFETY and threading text that named a "single-thread contract" now
  cites the finalize ordering rule (`shmem_finalize.tex`).

- **C API context management (#145, slice 18 of #126).** `libopenshmem`
  exports `shmem_ctx_create`, `shmem_ctx_destroy`, `shmem_ctx_quiet`,
  `shmem_ctx_fence` and the `SHMEM_CTX_DEFAULT` handle object (symbol
  audit 531/901, handles 1/1). A failed `shmem_ctx_create` (unknown
  option bits, a full context table, a worker or endpoint the transport
  cannot create, a call before init, a NULL `ctx`) returns nonzero,
  writes nothing, and never takes the fatal path; the library stays
  usable. With `SHMEM_DEBUG` set, the reason is printed as a debug line.
  `shmem_ctx_destroy(SHMEM_CTX_DEFAULT)`, and a destroyed or
  malformed handle passed to destroy, quiet or fence, are fatal usage
  errors like the other usage errors. Destroy of a live context quiets it,
  then frees it. `shmem_ctx_quiet` / `shmem_ctx_fence` on
  `SHMEM_CTX_DEFAULT` are `shmem_quiet` / `shmem_fence`. A `shmem_ctx_t`
  is a pointer-sized token that is never dereferenced: the default is
  `1`, and a created context is `generation << 32 | slot << 1 | 1`, which
  the shim decodes with arithmetic only. The core then resolves it with
  one `Acquire` load and a generation compare, so the context RMA/AMO
  shims of slices 19 and 20 take no lock on the FUNNELED path. `shmem.h`
  also defines `SHMEM_CTX_DEFAULT` as a macro for that token
  (`((shmem_ctx_t) (uintptr_t) 1)`, generated): an `extern const` object
  is not a constant expression in C, so the handle was not usable in a
  file-scope static initializer. `header_namespace.py` accepts a macro
  named after a spec handle and requires one per handle; `header_matrix.py`'s
  1.4 TU initializes file-scope statics with it. Rust: `ctx` is now a
  public module (`CtxHandle`, `ctx_create`, `ctx_destroy`,
  `MAX_CONTEXTS`, `CtxHandle::{into,from}_raw_parts`), and `rma::ctx_quiet`
  / `ctx_fence` are public; the context RMA/AMO entries stay
  crate-internal. New `tests-c/ctx_create.c` (dvm_smoke rows `ok` and
  `exhaust`) and `tools/ctx_usage_check.sh` (the usage fatals, also run
  by `dvm_smoke.sh`). No context RMA or AMO symbols yet (slices 19, 20):
  `shmem_ctx_pipelined_reduce` stays a 1.4 spec-example xfail (the derived
  list now names only `shmem_ctx_int_put_nbi`), and the 14 `expected-fail-sos145.txt`
  rows stay link failures with their reasons narrowed to the context RMA
  and AMO names the unit145 run still reports.
- **libfabric communication contexts, Rust side (#144, slice 17 of
  #126).** The context methods #143 added to the transport trait are
  implemented for libfabric. Each context is one more endpoint on the
  process domain, opened from the same negotiated `fi_info` record, with
  its own CQs, TX/RX counters, posted count and read-fence tables. The
  domain, the heap and data-segment MRs, and the address vector are
  shared. A context reaches each peer at the `fi_addr_t` of init's one
  `fi_av_insert`, and rxm connects it lazily to the peer's default
  endpoint. The peer needs no record of the new endpoint, so there is no
  exchange or collective at create. Context quiet and fence wait only on
  that context's own posted count. Under
  `OPENSHMEM_RS_FI_QUIET=read-fence` they fence only that context's
  dirty peers, on its own endpoint. `FI_DELIVERY_COMPLETE`, the
  read-fence choice and the init-time error rule are unchanged per
  endpoint. Every context wait also drains the default endpoint's CQs,
  because incoming traffic lands there. The progress thread stays on the
  default endpoint (the `SMA_DEBUG` line now says "progress thread
  started on the default context only"). The option mapping is the same
  as UCX's, and no lock is added. The address vector is now leaked for
  the process lifetime like the domain (an AV with bound endpoints
  cannot close). `Error::CtxUnsupported` is gone. The default no-ctx
  path posts and waits as before, through the default lane.
- **UCX communication contexts, Rust side (#143, slice 16 of #126).**
  `crate::ctx` creates and destroys non-default contexts
  (§shmem_ctx_create, §shmem_ctx_destroy); `crate::rma::ctx_*` issue
  put/get/nbi/AMOs, quiet and fence on one. Each UCX context has its
  own `ucp_worker` on the process `ucp_context` and connects lazily, on
  first touch of a PE, to that PE's default worker from the peer
  records kept from bootstrap (no exchange after init). Context quiet
  flushes that context's endpoints only, and context fence is the same
  flush, not `ucp_worker_fence`. Each context has its own nbi count.
  Every wait on a context also progresses the default worker, because
  traffic to this PE lands there. PRIVATE maps to a Single worker
  usable only by its creator thread. SERIALIZED, or a shareable context
  at SERIALIZED, maps to a Serialized worker. A shareable context at
  FUNNELED maps to Single. Unknown option bits and a failed worker
  create return a recoverable `Err`. Destroy quiets, then closes the
  endpoints and drops the worker; destroying the default context is
  refused. `finalize` destroys every remaining context.
  `rma::quiet`/`fence` and the barriers still touch only the default
  context, and the no-ctx path is unchanged. The transport trait gains
  the context methods; libfabric implements them in #144. A posted
  (non-fetching) AMO on a UCX context is locally blocking: it is the
  request-based AMO, driven to local completion with the default worker
  progressed each round, not `ucp_atomic_post` (whose inner wait
  progresses only the context worker). The default context's posted AMO
  is unchanged. There are no C symbols yet (slice 18).
- **Libfabric thread level follows the request (#142, slice 15 of #126),
  on the same provided-level path as UCX.** `init_thread(SERIALIZED)`
  hints `FI_THREAD_DOMAIN` and provides `SERIALIZED` when the grant is
  `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` (stronger; `tcp;ofi_rxm` 1.22.0
  returns SAFE for a DOMAIN hint with no data-progress hint). If neither
  is granted, the call provides `FUNNELED` and still succeeds; a DOMAIN
  hint no provider matches is retried unhinted. `SINGLE` and `FUNNELED`
  keep today's grant. `shmem_init` stays `FUNNELED`.
  `init_thread(MULTIPLE)` provides that SERIALIZED answer when the grant
  allows, otherwise `FUNNELED`, never `MULTIPLE`. The `progress-thread`
  feature still hints and requires `FI_THREAD_SAFE` and still takes no
  crate lock. No `Cell`/`RefCell` is replaced. Both backends now
  implement `Transport::new_with_thread_level` and
  `provided_thread_level` (no default bodies), reduce their grant to a
  ceiling, and share one decision, `ThreadLevel::granted`. The public
  `ThreadLevel::provide` (the pre-transport FUNNELED floor) is removed.
  `tests-c/init_serialized.c` now has its second thread put, quiet and
  get, and runs on both transports. Version macros stay 1/3.
- **UCX worker mode follows the requested thread level (#141, slice 14 of
  #126).** `init_thread(SERIALIZED)` creates the UCX worker
  `ThreadMode::Serialized`, wraps it in `LockedWorker`, and provides
  SERIALIZED. `shmem_init` and `init_thread(SINGLE|FUNNELED)` keep
  `ThreadMode::Single` and `StWorker` when `progress-thread` is off, so
  that hot path takes no lock. `init_thread(MULTIPLE)` provides
  SERIALIZED, not MULTIPLE. A grant of only Single is reported as
  FUNNELED; init does not fail. The `progress-thread` feature still
  creates a Serialized worker internally and does not raise the
  advertised level. Quiet holds the worker mutex for the flush at
  SERIALIZED. The default build does not switch to an `--enable-mt`
  UCX: Serialized is granted without it; Multi is not.
- **UCX fetching bitwise AND/OR (#135, slice 08a of #126).** `FetchAmoOp::And`
  and `Or` on UCX call ucx-rs `Ep::amo_fand32/64` and `amo_for32/64`
  (explicit arms, not a xor, not `ucp_atomic_op_t` from this crate).
  `Error::FetchBitwiseUnwired` is removed. The UCX DVM test asserts the
  pre-op return and the post-op word at np 2 and np 3.

- **Fetching bitwise AMOs (#134, slice 08 of #126).** `FetchAmoOp::And`
  and `Or`. libfabric maps them to `fi_fetch_atomic` `FI_BAND` / `FI_BOR`
  (1.22.0 `tcp;ofi_rxm` accepts those on the 32/64-bit integer types;
  `FI_FLOAT` / `FI_DOUBLE` return `-FI_EOPNOTSUPP` and are not posted).
  UCX fetch-and/or is wired in #135. Non-ctx `shmem_TYPENAME_atomic_{and,or,xor}` and
  `fetch_{and,or,xor}` for the 7 bitwise types (v1.4 Table bitamotypes),
  42 symbols. Non-fetching ops are the post family (complete at quiet).
  No `shmem_ctx_*` (slice 20).
- **`shmem_<TYPENAME>_atomic_*` names and extended AMO types (#133, slice
  07 of #126).** Non-ctx `shmem_TYPENAME_atomic_{fetch,set,swap}` for the
  14 extended AMO types (v1.4 Table extamotypes: stdamotypes plus float
  and double) and `shmem_TYPENAME_atomic_{compare_swap,fetch_inc,inc,fetch_add,add}`
  for the 12 standard AMO types (Table stdamotypes). 102 symbols, each a
  call into the existing transport AMO (`openshmem-c/src/amo.rs`). On
  LP64 `unsigned int` / `int32_t` / `uint32_t` are 32-bit and `unsigned
  long` / `size_t` / `ptrdiff_t` are 64-bit; unsigned words are not
  sign-extended. `set` still folds onto a strict swap. The 1.3 names
  (`shmem_int_fadd` and the rest) keep their symbols, type set, and core
  call. No `shmem_ctx_*` (slice 20) and no bitwise and/or/xor (slice 08).
  The six v1.4 `shmem_atomic_*_example` programs now run; their output
  checkers are in `tools/spec_examples_check.py` (the 1.3 checkers where
  the printed text is unchanged).
- **`shmem_calloc` (#137, slice 10 of #126).** Collective, zeroed, over the
  existing allocator (not a second heap path). NULL if either argument is
  0, if `count * size` overflows, or if the allocation fails, and the exit
  barrier still runs on those paths so every PE participates. Version
  macros stay 1/3. With `shmem_long_test` (#136) also exported, the v1.4
  `shmem_test_example1` now links and runs; it gets an output checker
  (exactly one PE 0 line naming a PE in 1..np-1).
- **`shmem_TYPENAME_test` and widened `wait_until` (#136, slice 09 of #126).**
  `shmem_<TYPENAME>_test` for the 14 point-to-point types (Table
  p2psynctypes), returning 1 or 0, and `shmem_<TYPENAME>_wait_until` for
  the 10 types 1.3 did not wait on (ushort, uint, ulong, ulonglong,
  int32, int64, uint32, uint64, size, ptrdiff). The C11 `shmem_test` /
  `shmem_wait_until` macros were already in `shmem.h` (#128); this slice
  exports the typed symbols they call. `shmem_test` is one progress round,
  one `Acquire` load and one compare; it does not spin. Unsigned cells
  compare as unsigned (`AtomicU16` / `U32` / `U64` / `Usize`): a `>` on
  `uint64_t` does not go through `i64`. The compare is `sync::cmp_cell`
  (`pub(crate)`, not a C export) so a later 1.5 pointwise form can call
  it per element. Deprecated `shmem_wait*` stay. No thread sentence was
  added to the wait path: v1.4 `shmem_wait_until.tex` has none. SOS
  `c11_test_shmem_test` and `c11_test_shmem_wait_until` link and run;
  `unit/shmem_test.c` still needs `shmem_calloc` (slice 10).

- **`shmem_sync` / `shmem_sync_all` (#138, slice 11 of #126).**
  The barrier arrival without a quiet. `shmem_barrier` and
  `shmem_barrier_all` still quiet the default context first.
  `shmem_sync_all` and `shmem_sync` do not call `quiet`: previously
  issued memory stores are ordered by the arrival fence, and remote
  updates are not completed. `pSync` is accepted and not read (internal
  counters, same rule as the other collectives); the same pointer may
  be reused when the set is unchanged. A non-member call, a negative
  argument, and a set that does not fit are usage errors, matching
  `shmem_barrier`. Version macros stay 1/3.

- **`shmem_init_thread` / `shmem_query_thread` and the default context
  (#140, slice 13 of #126).** `shmem_init` provides `SHMEM_THREAD_FUNNELED`
  (decision D1) and still creates today's worker. `shmem_init_thread`
  provides `SINGLE` or `FUNNELED` as requested. `SERIALIZED` and
  `MULTIPLE` return 0 and provide `FUNNELED` — the honest lower level
  this build actually provides — until slices 14/15 and 25/26 raise it.
  `shmem_query_thread` reports exactly that level. The level is an
  `AtomicI32` off the hot path; the no-ctx put/get path does not load
  it, does not take a lock, and does not look up the context registry.
  A Rust context registry holds exactly one context, the default, whose
  resources are the existing transport (not a second worker, not a new
  leak). `ctx_create` returns a recoverable error until slices 16/17.
  `shmem_ctx_create` and `SHMEM_CTX_DEFAULT` are not exported. Version
  macros stay 1/3. `WORKER_THREAD_MODE` is unchanged.

- **Extended non-ctx RMA type table (#132, slice 06 of #126).**
  `shmem_<TYPENAME>_{put,get,p,g,iput,iget,put_nbi,get_nbi}` for the sixteen
  standard RMA types v1.4 Table stdrmatypes adds to the 1.3 eight: schar,
  uchar, ushort, uint, ulong, ulonglong, int8/16/32/64, uint8/16/32/64,
  size, ptrdiff. 128 symbols, generated from the same type-table macros as
  the 1.3 rows (`openshmem-c/src/rma.rs`, `rma/nbi.rs`, `strided.rs`), each
  a byte shim onto `putmem` / `getmem` / nbi / strided. `size_t` and
  `ptrdiff_t` are 8 bytes on LP64 (compile-time asserts). No `shmem_ctx_*`
  export (slice 19). The C11 generic arms were already in `shmem.h` (#128);
  exact-width, `size_t` and `ptrdiff_t` stay omitted from `_Generic` where
  they alias a listed standard type. `tests-c/rma_types.c` puts, gets, and
  runs the other six operations on every new type.

- **v1.4 spec-example harness (#129, slice 03 of #126).**
  `SPEC_VERSION=1.4 tools/spec_examples.sh` builds the 30 C programs in
  specification tag `v1.4` (`bc79f9a`), sha256-pinned in
  `tools/spec_examples14.tsv` and read with `git show` from `SPEC_DIR`.
  It never fetches (`GIT_NO_LAZY_FETCH=1`; no local clone is exit 2). The
  default stays 1.3, the set the 1.3 claim was measured on, until slice 22.
  Examples that use an unimplemented 1.4 symbol are listed in
  `spec/expected-fail-examples14.txt`, generated by
  `tools/spec_examples14_xfail.py`. Against the 1.4 `shmem.h` (#128) every
  entry is at the link stage: the script compiles each example with `oshcc
  -c` and the harness's flags and lists the object's undefined symbols
  (`nm -u`) that are v1.4 inventory symbols `libopenshmem` does not
  export, each of which must be in `spec/expected-missing.txt`; a name the
  header does not declare would still be a compile-stage entry. So the
  check needs a compiler and the built library. Today 20/30 pass at np 2 3,
  9 are expected-fail at link and 1 is deferred. A listed example that
  passes is `STALE` and fails the run; so does an unlisted failure.
  `shmem_ctx` is tagged `MULTIPLE` and deferred by the default FUNNELED run
  (slice 27 builds it). The compile line passes
  `-DSHMEM_NO_DEPRECATION_WARNINGS -Werror=deprecated-declarations`, which
  a deprecated call (`shmem_int_fadd`) shows to discriminate. v1.4 removed
  `shmem_add_example`, so the 1.4 ignore list is empty; the 1.3 ignore
  entry stays.

- **`shmem.h` declares the OpenSHMEM 1.4 C surface (#128, slice 02 of
  #126).** `tools/gen_header.py` renders the whole v1.4 inventory
  (`spec/shmem14-api.json`): all 901 prototypes in their 1.4 spelling (the
  wait and lock routines lose `volatile`, the complex reductions take
  `_Complex`, 13 parameters are renamed), `SHMEM_THREAD_*` = 0..3,
  `SHMEM_CTX_{SERIALIZED,PRIVATE,NOSTORE}` = 1L/2L/4L, `SHMEM_SYNC_SIZE` =
  16, `typedef struct shmem_ctx_opaque *shmem_ctx_t`, the declaration
  `extern const shmem_ctx_t SHMEM_CTX_DEFAULT` (the object is #145's; it
  stays in `expected-missing.txt`), `_Noreturn shmem_global_exit` under
  C11, and the 32 C11 generics, the RMA and `shmem_atomic_*` ones in both
  arities (`shmem_put(ctx, ...)`). The `long` `shmem_wait_until` routine is
  declared before its generic, so `#undef shmem_wait_until` reaches it.
  The 49 deprecated routines are declared `SHMEM_DEPRECATED`
  (`__attribute__((deprecated))`, or `[[deprecated]]` in C23 / C++14,
  decision D3); defining `SHMEM_NO_DEPRECATION_WARNINGS` before the include
  removes it. A 1.3 program that calls a deprecated name now gets a
  warning. The `_SHMEM_*` constants stay plain aliases. Adds
  `<mpp/shmem.h>` and `<mpp/shmemx.h>`. No new symbol is exported; a 1.4
  routine is a link error until its slice lands. Version macros stay 1/3.
  `header_namespace.py` classifies the typedef, the handle, the
  deprecation attribute (exactly the deprecated routines carry it, none
  under the opt-out) and `_Noreturn`, allowlists `SHMEM_DEPRECATED`,
  `SHMEM_NO_DEPRECATION_WARNINGS` and the C11-only argument splitter
  `_OSHRS_C11_FIRST`, checks the `mpp/` wrappers, and gains an opt-out C11
  mode and C++14. `header_matrix.py` gains C++14 and TUs for the 1.4
  constants, a `shmem_int_fadd` call that must fail under
  `-Werror=deprecated-declarations`, per-routine deprecation coverage, the
  opt-out, the `shmem_wait_until` address after `#undef`, `_Noreturn`, the
  context-arity generics and `<mpp/shmem.h>`; its `_SHMEM_*` list now
  rejects a deprecated constant that is not a `_SHMEM_` spelling.
  `symbol_audit.py` fails on a routine exported as data or a handle as code,
  and on a non-spec `SHMEM_*` code or `shmem_*` data symbol.
  `inventory.check_surface` also compares the context selection tables.
  Our examples and tests that call deprecated names on purpose define the
  opt-out.

- **SOS v1.4.5 recorded unit rows (#131, slice 05 of #126).**
  `SOS_SUITE=unit145 tools/sos_tests.sh` runs the in-scope class of
  `spec/sos145-scope.txt` from the cached v1.4.5 tarball (82 of 118 unit
  files). Other classes are sha-verified and not built. The v1.3.5 `unit`
  suite is unchanged, and its expected-fail list is not used. Tests that
  do not link yet are in `spec/expected-fail-sos145.txt` (31 link entries; 32 before #140);
  a stale line fails the run. The compile line passes
  `-DSHMEM_NO_DEPRECATION_WARNINGS`, and `query_thread.c` is built with
  `-DENABLE_THREADS` (SOS's `query_thread_funneled` target; the plain
  `query_thread` target is not built). `conformance_run.sh` records the
  result as `SOS145` and does not gate it. Slice 22 adds the gated row.
  The one in-scope spec-example file stays on `SOS_SUITE=spec-example`.

- **SOS v1.4.5 scope list (#130, slice 04 of #126).**
  `openshmem-c/spec/sos145-scope.txt` classes all 134 files under
  `test/unit/` (118) and `test/spec-example/` (16) of the cached Sandia
  OpenSHMEM v1.4.5 tarball. Each line gives the file's sha256 and one of
  the classes `in-scope`, `needs-multiple`, `needs-shmemx`, `cxx`,
  `fortran`, `not-a-test` or `non-conforming`, with a reason. unit: 82
  in-scope, 8 needs-multiple, 5 needs-shmemx, 16 cxx, 4 fortran, 2
  not-a-test, 1 non-conforming (`asym_alloc.c`, differing `shmem_malloc`
  sizes, v1.4 §shmem_malloc). spec-example: 1 in-scope
  (`shmem_ctx_pipelined_reduce.c`), 1 needs-multiple (`shmem_ctx.c`), 13
  needs-shmemx, 1 not-a-test. `tools/sos145_scope_check.py` reads the
  tarball in memory, never downloads it, and verifies it against the
  v1.4.5 pin in `tools/sos_tests.sh`. The list must cover exactly the
  files the tarball has, with matching sha256s, and every mechanical
  class is re-derived from the source: file suffix, live `shmemx` use,
  `shmem_init_thread(SHMEM_THREAD_MULTIPLE)`, `main()` or `_SOURCES`
  membership, and v1.4 names only for in-scope files. `non-conforming`
  is not re-derived: it is a judgement the rules cannot make, accepted
  only where the rules would say in-scope, and pinned for
  `unit/asym_alloc.c`. CI runs
  `--self-test` (a synthetic tarball plus mutations) and `--no-tarball`.
  No harness change: slice 05 wires the list into `sos_tests.sh`.

- **OpenSHMEM 1.4 API inventory and the audit switch (#127, slice 01 of
  #126).** `openshmem-c/spec/shmem14-api.json` is the v1.4 C inventory,
  generated by a rewritten `tools/extract_spec.py` from tag `v1.4`
  (bc79f9a) of openshmem-org/specification: 901 linkable routines (49
  deprecated, 374 `shmem_ctx_*`), 32 C11 generics (8 deprecated), 42
  constant names (16 deprecated `_SHMEM_*`), the `SHMEM_CTX_DEFAULT`
  handle and the five type tables, all parsed from the spec text
  (`@\FuncDecl{}@` synopses, the `\TYPE & \TYPENAME` tables, the "where
  TYPE/SIZE is one of" sentences, `DeprecateBlock`, `\LibConstDecl`,
  `\LibHandleDecl`, the Annex's Deprecated API table); nothing is
  transcribed. The extractor reads a blobless clone with `--ref` and never
  fetches. `tools/test_extract_spec.py` re-derives the JSON byte for byte
  when `OPENSHMEM_SPEC_GIT` names a clone, and pins the counts and the
  parser's hard failures (CI runs the spec-free part).
  `tools/symbol_audit.py` now audits against the v1.4 inventory and the
  frozen v1.3 baseline (`spec/shmem13-api.json`): a v1.3 routine that is
  not exported or appears in `expected-missing.txt` fails it.
  `spec/expected-missing.txt` lists the 676 v1.4 symbols not exported yet
  (675 routines and the handle); output is `226/901 implemented (v1.4),
  handles 0/1, v1.3 baseline 226/226`. `gen_header.py`,
  `header_namespace.py` and `header_matrix.py` check the header against
  the v1.4 names (`tools/inventory.py`); `shmem.h` is unchanged and still
  declares the v1.3 surface with its 1.3 prototypes (#128 renders 1.4).
  The required `_SHMEM_*` alias list in `header_matrix.py` now comes from
  the v1.4 `library_constants.tex` instead of a hand copy of the v1.2 set.
  Version macros stay 1/3.

- **libfabric conformance claim configurations C3 and C4; N2 recorded.**
  The OpenSHMEM 1.3 C-language claim (`docs/CONFORMANCE.md`) now covers
  four measured configurations, on one host under PRRTE: C1 and C2 (UCX,
  unchanged), C3 = the `libfabric,progress-thread` build on libfabric
  1.22.0 `FI_PROVIDER='tcp;ofi_rxm'`, and C4 = the libfabric default build
  on `tcp;ofi_rxm` with `OPENSHMEM_RS_FI_PROGRESS=auto`. N2 (the libfabric
  default build on `tcp;ofi_rxm` with manual progress) is recorded and
  documented NOT conformant for the same §Progress reason as N1; it
  replaces the smoke-only L1 (`LF_NPS` is gone). `conformance_run.sh`
  runs the full suites at np 2 3 4 for all six configurations, adds a
  gated `init_mode` suite to the libfabric ones (every PE's `SMA_DEBUG`
  init lines must show the configuration's progress and quiet mode; PE 0's
  lines go into the metadata), checks the `libfabric-progress-thread`
  build's identity, records libfabric's version from `fi_info`, and runs
  `progress_matrix.sh` with both transports as the one gated P row. Run of
  record: `docs/conformance/6a4f0ff...` (every gated row OK, 2856 rows).
  libfabric CXI, verbs and other providers are expected, not claimed. The
  openshmem-c blocking-put rustdoc (`shmem_putmem`, the `rma` module) now
  names §shmem_quiet as the spec's completion point and says a granted
  `FI_DELIVERY_COMPLETE` already makes the blocking put's completion
  delivery-complete.

- **libfabric passive progress: `OPENSHMEM_RS_FI_PROGRESS` and the
  progress thread (#59).** `OPENSHMEM_RS_FI_PROGRESS=manual|auto`
  (default `manual`, Matthew's decision; an unknown value is a fatal init
  error). `auto` asks for `FI_PROGRESS_AUTO`, requires the grant, and
  verifies it with an init self-test: a loopback write into this PE's own
  heap must land within 200 ms with no libfabric call (plain `tcp` grants
  AUTO and never progresses, so a grant alone is not trusted). The
  `progress-thread` feature now builds on libfabric (the `compile_error!`
  is gone): `src/progress.rs`'s thread drives a libfabric-rs
  `ProgressHandle` (`fi_cntr_read` on the endpoint's RX counter, never a
  CQ) with the same `OPENSHMEM_RS_PROGRESS_THREAD` /
  `OPENSHMEM_RS_PROGRESS_INTERVAL_US` knobs, takes no crate lock (the
  handle exists only under a granted `FI_THREAD_SAFE` domain; without one
  init fails), and is not started when a verified `auto` grant exists.
  `tests-c/remote_completion.c` (targets that make no library call check a
  put after the writer's quiet) and libfabric rows in
  `tools/progress_matrix.sh` (`FI_PROVIDER='tcp;ofi_rxm'`: default FAIL,
  `auto` PASS, `progress-thread` PASS, runtime-off FAIL) are the evidence.
  libfabric was outside the conformance claim when this landed; its claim
  configurations (C3, C4) are the entry above. Requires libfabric-rs main
  856f36e or later.

- **OpenSHMEM 1.3 C-language conformance statement (#58).**
  `docs/CONFORMANCE.md` states the claim: `libopenshmem` conforms to
  OpenSHMEM 1.3 with respect to the C language in two configurations: the
  default build with UCX's default transport selection on one host (shared
  memory, C1), and the `progress-thread` build on UCX `tcp,self` (C2). It also covers the not-conformant
  configuration (default build without offload, N1), libfabric's exclusion
  (#59), and the evidence run of record (`docs/conformance/9a8adbd...`,
  every gated row OK). It lists the one ignored spec example, the 25
  out-of-scope SOS unit tests and the all-out-of-scope SOS 1.4.5
  spec-example suite, each with its reason, the implementation-defined
  behaviour, and the 1.4+ features that are not part of the claim (the 1.3
  portion of #32). The top-level and `openshmem-c` READMEs now carry the
  statement, and the Rust crate is described as OpenSHMEM-style with no
  conformance claim.
- **`docs/DESIGN.md`: teardown sequence (#30).** Documents
  `init::finalize`'s order: completion barrier, snapshot detach (finalize is
  idempotent), request drain with a nothing-torn-down refusal, progress
  thread stop, UCC drop, flush-ordered `close_peers`, the
  progress-driving PMIx fence, resource release, and PMIx disconnect last.
  `examples/finalize_put.c` is its end-to-end test.

- **Conformance evidence matrix, part 1 (#58).**
  `openshmem-c/tools/conformance_run.sh` runs the symbol audit,
  `spec_examples.sh`, both SOS suites and `dvm_smoke.sh` at np 2/3/4 for
  the default build on UCX's default transports (C1), the
  `progress-thread` build on `UCX_TLS=tcp,self` (C2) and, recorded but not
  gated, the default build on `UCX_TLS=tcp,self` (N1), plus the libfabric
  `tcp;ofi_rxm` build and smoke (L1), with `progress_matrix.sh` as N1's
  passive-progress evidence. It checks that every test binary
  links the library of its configuration, and writes TSV/JSON/markdown
  results to `docs/conformance/<sha>.*` (`tools/conformance_report.py`).
  `sos_tests.sh` gains `SOS_SUITE=spec-example`. That suite is SOS
  `test/spec-example/` at v1.4.5, the first release that has the directory
  (no 1.3.x release does). The archive is sha256- and commit-pinned like
  v1.3.5. All 16 files are inspected and listed in
  `tools/sos_spec_example.tsv`, and all are out of scope for 1.3 (1.4
  contexts, 1.5 teams and multi-element wait/test). `TABLE` overrides the table.
  `tools/sos_tests_negative.sh` checks the harness's refusal and verdict
  rules for both suites.
- **Deprecated cache-management no-ops (#109, 1.3 §Cache Management).**
  The C API exports `shmem_set_cache_inv`, `shmem_set_cache_line_inv`,
  `shmem_clear_cache_inv`, `shmem_clear_cache_line_inv`,
  `shmem_udcflush` and `shmem_udcflush_line` as no-ops (symbol audit +6;
  `examples/deprecated.c` calls each). `tools/header_matrix.py` now checks
  at compile time that the 16 deprecated `_SHMEM_*` aliases are defined
  and equal their 1.3 names, with self-test mutations for a missing and
  a drifted alias.
- **`long double` and complex reductions (#84, §Reductions).** The C API
  exports `shmem_longdouble_{max,min,sum,prod}_to_all` and
  `shmem_complex{f,d}_{sum,prod}_to_all` (symbol audit +8, all 44
  reductions) on the #82 engine. The core's `ReduceElement` is now a
  public `unsafe trait` with `supports(op)` and `combine` (breaking: it
  was sealed), so openshmem-c implements it for #71's `LongDouble` and
  `[f32; 2]` / `[f64; 2]` complex newtypes whose combine calls a small C
  helper (`openshmem-c/src/reductions/combine.c`, built by the new
  `build.rs` with the `cc` crate): the platform's own `long double`
  (x87 80-bit on x86_64, binary128 on aarch64) and C's `_Complex`
  arithmetic, complex `prod` with C11 Annex G recovery. Tests: the C DVM
  example `examples/reductions_ext.c` and the launcher-less
  `tools/reduce_combine_check.sh` (new CI step; also run on aarch64).
  SOS `to_all` now passes.
- **Native alltoall and alltoalls (#81, §shmem_alltoall,
  §shmem_alltoalls).** `collective::alltoall` and
  `collective::alltoalls` (with the public `AlltoallLayout`: element
  size, `nelems`, `dst`/`sst` element strides) run on the #80 framework as
  a direct exchange: each member copies its own block into its own `dest`
  locally, puts block `j` straight into member `j`'s `dest` (one put per
  pair when `dst == 1`, packing a strided `source`; one put per element
  otherwise), signals it, and waits once per other member — one signal per
  ordered pair per call, so `pSync` is never read and back-to-back calls
  need no barrier. Usage errors (stride < 1, short `source`, `dest`
  outside its region, any byte of the `source` slice overlapping `dest`)
  are raised before anything is posted. The C API exports
  `shmem_alltoall32/64` and `shmem_alltoalls32/64` (symbol audit
  +4); the spec's alltoall and alltoalls examples now pass, and so do
  the SOS unit tests `alltoall`, `alltoalls` and `self_collectives`.
  SOS `nop_collectives` now links and fails at run: the C collectives
  reject NULL buffers with a zero count (#108).
- **Non-blocking-implicit RMA (#77, §shmem_put_nbi / §shmem_get_nbi).**
  New core `rma::putmem_nbi` / `rma::getmem_nbi` (`unsafe`: they move
  caller memory in place) and the 28 C exports
  `shmem_<TYPENAME>_{put,get}_nbi`, `shmem_{put,get}{8,16,32,64,128}_nbi`,
  `shmem_{put,get}mem_nbi` (symbol audit +28), generated from the
  #71 row tables. Handle-less and flush-driven like `atomic_*_post`: UCX
  posts `ucp_put_nbx`/`ucp_get_nbx` on the caller's buffer and releases
  any request at once (`ucp_request_free`); libfabric posts
  `fi_write`/`fi_read` with a NULL context. `quiet` (so the barriers and
  `finalize`) is the completion point. The only state is a bounded
  count (`transport::NBI_OUTSTANDING_BOUND` = 1024): reaching it drains
  (UCX worker flush / libfabric drain-count wait) before the next post,
  so a failed drain returns with that post not made. Tests:
  UCX + libfabric loopback unit tests for the bound and the completion
  point, and the C DVM example `examples/nbi_rma.c` (puts to and gets
  from every PE completed by quiet, by a barrier alone, a burst past the
  bound); `tests-c/nbi_rate.c` measures the message rate. SOS `get_nbi`,
  `put_nbi`, `rma_coverage` and `zero_comm` now pass.
- **Reductions on the native collective framework (#82, §Reductions).**
  New core module `reduction`: one generic engine `reduce::<T>(op, ..)`
  over `ReduceOp` (`And`/`Or`/`Xor` for integers, `Max`/`Min`/`Sum`/`Prod`
  for all) and `ReduceElement` (`i16`/`i32`/`i64`/`f32`/`f64`), in 1 KiB
  chunks: reduce up a binomial tree whose subtrees are contiguous member
  ranges, then broadcast the root's bytes down it. Every member gets a
  bit-identical result in a documented combine order (member order with
  halving brackets); integer sums/products wrap; `source == dest` works
  in place (`None` source in Rust) and partial overlap is refused. The
  partials go through a per-global-PE slot grown into `CollState`'s
  reserved block, so `pWrk`/`pSync` are never touched and back-to-back
  calls need no barrier. The C API exports the 36 `shmem_*_to_all`
  routines for short/int/long/long long/float/double (symbol audit
  +36); long double and complex stay with #84. SOS `big_reduction`,
  `max_reduction` and `reduce_active_set` now pass.
- **C API: strided RMA (#78, §shmem_iput, §shmem_iget).**
  `shmem_<TYPENAME>_iput` / `_iget` for the eight 1.3 TYPENAMEs and
  `shmem_iput/iget{8,16,32,64,128}` (26 routines; the C11 `shmem_iput` /
  `shmem_iget` generics now resolve). They are generated from one table in the
  new `openshmem-c/src/strided.rs`, and a unit test checks that table against
  the spec inventory. A stride below 1 is a fatal usage error. The symmetric
  extent `((nelems - 1) * stride + 1) * sizeof(TYPE)` is computed with checked
  arithmetic and resolved through `symmetric_address` before the first
  transfer. `dst == sst == 1` reuses the contiguous put/get shim. Other strides
  run one blocking core `putmem` / `getmem_into` per element. New DVM example
  `examples/strided_rma.c` covers every routine, strides {1,2,7}², nelems
  0/1/1000, self and remote, heap and static, and stride-1 equivalence to
  put/get. New `tools/strided_usage_check.sh` covers the fatal cases.
  `shmem_iput_example` now passes, and so do the SOS unit tests `ipgm`,
  `iput-iget`, the nine `iput*` tests and `strided_put`.
- **Sandia OpenSHMEM 1.3-era unit tests as a local conformance gate
  (#83).** `openshmem-c/tools/sos_tests.sh` downloads the SOS `v1.3.5`
  tag archive (commit 8dd35dc) and checks its pinned sha256 and commit
  on every run. It never runs SOS's build system. It builds the 66
  `test/unit/` C tests that use only the 1.3 API with `oshcc`, verifying
  each file against the sha256 of the inspected bytes in
  `tools/sos_tests.tsv`. The table also gives the reason for each of the
  25 excluded files. The results are compared with
  `spec/expected-fail-sos.txt` (stale entries fail the run). Today 63
  tests pass at np 2/3/4 and 1 fails to link for routines that a later
  slice adds. `shmemalign` is a flaky conformance failure:
  `shmem_align` returns NULL when the PEs' ASLR-placed heap bases are not
  congruent modulo the alignment (#101), and `nop_collectives` fails at
  run because the C collectives reject NULL buffers with a zero count
  (#108).
- **Native broadcast, collect and fcollect on a reusable collective
  framework (#80, §shmem_broadcast, §shmem_collect).** New core module
  `collective`: a `Team` (validated active set + member index) with three
  primitives — blocking `put`, `signal` (fence, then a posted transport AMO
  add into a per-pair cumulative counter) and a progress-driving `wait` —
  plus a binomial-tree schedule and a Bruck-style `allgather` over the
  barrier's dissemination schedule. `broadcast` leaves the root's `dest`
  untouched; `collect` exchanges per-PE counts through a per-global-PE
  scratch slot and places blocks at their exclusive prefix sums. A PE's
  own block (and its own count) is a local copy, never a self-put, and a
  `source` overlapping `dest` (no meaning in §shmem_collect) is a usage
  error. The framework's counters and scratch live in the internal block
  `SyncState` already reserves past the user heap (separate from the
  barrier's counters), so `pSync` is never read and back-to-back calls
  need no barrier. The C API exports `shmem_broadcast32/64`,
  `shmem_collect32/64` and `shmem_fcollect32/64`; the spec's broadcast and
  collect examples now pass. The module docs include a "how to add a
  collective" section for alltoall (#81) and the reductions (#82).
- **FCFS distributed locks (#79, §shmem_lock).** New core module `lock`:
  `lock::set_lock` / `clear_lock` / `test_lock` on a symmetric 8-byte
  object, and the C exports `shmem_set_lock`, `shmem_clear_lock`,
  `shmem_test_lock` (symbol audit +3; `shmem_lock_example` now passes).
  The algorithm is an MCS queue lock whose whole state lives in the user's
  zero-initialized `long`: a 32-bit queue tail in PE 0's copy and a 32-bit
  successor link + hand-over bit in each PE's own copy, updated only by
  strict transport AMOs (decision #72), waits on `sync::progress_until`.
  `clear_lock` quiets before releasing. The module docs carry the
  encoding and the mutual-exclusion / FCFS / no-lost-wakeup argument; a
  threaded model test runs the protocol functions themselves (with a
  negative control), plus the DVM test
  `lock::tests::dvm_lock_counter_stress_and_test_lock` (counter stress,
  test_lock, and a posted-AMO check that catches a release without the
  quiet) and the C example `examples/locks.c` (counter + payload stress,
  test_lock, staggered FCFS order in both directions).
- **`shmem_ptr`, `shmem_addr_accessible`, `shmem_pe_accessible` with
  same-executable (MPMD) semantics (#76).** `init` now exchanges an
  executable identity (new `exeid` module: the main program's GNU build ID,
  else a hash of `/proc/self/exe`) and records per peer whether it runs
  this PE's executable. A peer running a different executable is connected
  for the symmetric heap only: RMA/AMO to a data-segment address on it fail
  with a usage error, and the data-segment size check now applies only
  between PEs of the same executable (it used to fail `init` for any MPMD
  job with unequal segment sizes). New core queries
  `addr::{pe_accessible, addr_accessible, local_pointer}`; `local_pointer` /
  `shmem_ptr` return the object itself for the calling PE and NULL for
  peers. New C example `ptr_accessible.c`; `tools/data_segment_checks.sh`
  now covers MPMD jobs of equal, different, and equal-size-but-different
  executables.
- **The full OpenSHMEM 1.3 AMO matrix in the C API (#73).** The 30
  routines of §Atomic Memory Operations — `shmem_{int,long,longlong}_{cswap,
  fadd,finc,add,inc}` and `shmem_{int,long,longlong,float,double}_{swap,
  fetch,set}` (plus the existing C11 generics that select them) — are
  generated by two macros in `openshmem-c/src/amo.rs` onto the core
  `rma::atomic_*` families, so every one of them, self-targeted included,
  goes through the transport (#72). `int` runs at 32 bits, `long`/`long
  long` at 64; `float`/`double` are bit-cast onto the same-width integer
  AMO. `fetch` is a fetch-add of 0; `add`/`inc` use the flush-driven
  `_post` family (complete at quiet/barrier); `set` folds onto the strict
  swap. New DVM example `amo_matrix.c` (every routine x type, self and
  remote, exact contention totals from every PE, bit-exact `-0.0`/NaN
  payloads); the cswap, fadd, finc, inc and swap spec examples now pass.
- **C API: typed and sized contiguous RMA (#71).** `shmem_<TYPENAME>_put`,
  `_get`, `_p`, `_g` for the eight 1.3 TYPENAMEs and `shmem_put/get{8,16,32,64,128}`
  (42 routines; the C11 generics now resolve), generated from one table in
  `openshmem-c/src/rma.rs` that a unit test checks against the spec
  inventory. Every routine is a shim onto `putmem`/`getmem_into` through
  `symmetric_address`, so heap and static targets both work; element-count
  overflow is a fatal usage error (now also a length past `isize::MAX` in
  `shmem_putmem`/`shmem_getmem`, which share the shim). `long double` moves as 16 opaque bytes;
  its by-value `_p`/`_g` are naked-function ABI shims (x86_64 SysV, AArch64),
  checked by `tools/longdouble_abi_check.sh` (now a CI step), and the C
  crate's `rust-version` is 1.88 for naked functions. `amo_guard` gains an
  `ASM_ALLOWLIST` for `naked_asm!` in that file only, with every template
  audited for atomic instructions. `examples/typed_rma.c` checks every
  routine byte-exact on the DVM; nine spec examples now pass.

- **One atomic domain: every AMO, self-targeted included, goes through
  the transport (#72).** The decision is now enforced and tested: a
  lexical source lint (`amo_guard`, run by `cargo test --lib`) fails on
  the CPU-atomic read-modify-write shapes it lists (std `Atomic*` RMW
  methods incl. `swap`, atomic builtins, path-qualified intrinsics,
  inline assembly) in the library sources outside an internal-counter
  allowlist, and documents the shapes it cannot see; the DVM test
  `rma::tests::dvm_amo_contention_every_pe_including_owner` has every PE,
  the owner included, fetch-add and post-add one 64-bit and one 32-bit
  counter and asserts the exact totals and distinct fetched values. The
  test surfaced that the UCX context never requested `UCP_FEATURE_AMO32`,
  so every 32-bit AMO failed with `UCS_ERR_INVALID_PARAM`; the context
  now requests it. The invariant is documented in the `rma` module docs.
  The UCX loopback AMO test is no longer `#[ignore]`d: the `self`
  transport does execute atomics (UCX 1.20.1 and Ubuntu 24.04's 1.16.0).
- **Static and global C variables are symmetric data objects (#69,
  §Memory Model).** `init` registers the main executable's `.data` +
  `.bss`, located with `dl_iterate_phdr` (writable `PT_LOAD` minus RELRO,
  page-aligned; DSOs are excluded). It is registered in place with UCX
  (`ucp_mem_map` without `ALLOCATE`) or libfabric (`fi_mr_regattr`, its own
  job-wide key), and its base, size and rkey are exchanged next to the
  heap's. A data-segment size mismatch between PEs is a fatal `init` error.
  The new core resolver `addr::resolve` (heap first, one range check; then
  the data segment) replaces the C shim's heap-only `heap_offset`. It
  translates a local address to an `addr::SymAddr` (region + offset).
  BREAKING (core): RMA/AMO routines and the transport data plane now take
  `impl Into<SymAddr>` / `SymAddr`; a `usize` still means a heap offset.
  New C example `static_data.c`, plus `tests-c/data_segment_checks.c` +
  `tools/data_segment_checks.sh` and the `tests-c/putmem_rate.c`
  microbenchmark.
- **Native active-set barrier engine (#75).** New `barrier` module:
  `barrier::barrier(PE_start, logPE_stride, PE_size)` and
  `barrier::barrier_all()` — quiet, then a dissemination barrier whose
  signals are transport AMO adds into per-PE-pair sequence counters held
  in one internal symmetric block reserved at `init` (registered right
  past the user-visible heap capacity, so `SMA_SYMMETRIC_SIZE` bytes stay
  allocatable; one `u64` per sender PE on every PE, i.e. `n_pes * 8`
  bytes per PE). No PMIx, no UCC; every wait drives one
  transport progress round per poll. The C API exports `shmem_barrier` (`pSync`
  accepted, never touched) and switches `shmem_barrier_all` and the
  implicit barriers of `shmem_malloc`/`shmem_free` and (#70)
  `shmem_realloc`/`shmem_align` to the engine;
  `init::barrier_all_oob` remains only as `finalize`'s opening barrier.
  New example `examples/barrier_active_set.c`; `dvm_smoke.sh` now fails
  `global_exit` if any survivor reports passing the barrier PE 0 never
  entered.
- **`shmem_realloc` / `shmem_align` (+ deprecated `shrealloc` /
  `shmemalign`) and the symmetric-allocator determinism contract (#70).**
  The core heap gains `SymHeap::realloc` (shrink in place, grow in place
  when the following free range covers the growth, else move + copy;
  unchanged on failure) and `SymHeap::align` (power-of-two alignment,
  honored at one common offset on every PE up to the job-wide heap-base
  congruence agreed at init), plus `symheap::realloc` / `symheap::align`.
  Capacity exhaustion is now its own `Error::HeapExhausted` (BREAKING: was
  `Error::Usage("symmetric heap exhausted")`; oversized requests too), and
  the C allocation routines map ONLY that to NULL — every other core error
  (e.g. a poisoned lock, a foreign pointer) is fatal instead of a
  local-only NULL. The `symheap` module docs state the determinism
  invariant; `realloc_align.c` (smoke) and
  `symheap::tests::dvm_allocator_offsets_are_identical_on_every_pe` check
  it across PEs.
- **OpenSHMEM 1.3 `SMA_*` environment variables (#68).** The heap is
  sized by `SMA_SYMMETRIC_SIZE` (1.3 §Environment Variables);
  `SHMEM_SYMMETRIC_SIZE` stays an alias that is read only when
  `SMA_SYMMETRIC_SIZE` is unset. A `K`/`M`/`G` suffix is an extension.
  An invalid, overflowing, or non-UTF-8 value is now an `init` error that
  names the variable (`shmem_init` aborts with it), detected before PMIx
  is contacted. It no longer falls back silently to 64 MiB. New
  `symheap::HeapConfig` / `parse_symmetric_size`. `SMA_VERSION` and
  `SMA_INFO` print once on PE 0 at init, and `SMA_DEBUG` enables new
  init/finalize trace lines on every PE (new `env` module). Evidence:
  `openshmem-c/tools/sma_env_check.sh` + `tests-c/sma_symmetric_size.c`,
  and two new DVM tests in `init`.
- **Spec example conformance harness (#66).** `openshmem-c/tools/spec_examples.sh`
  builds the 26 C programs in the 1.3 specification's `example_code/`
  (pinned to 74902a8, sha256-verified) with `oshcc`, runs each through
  `oshrun` at the PE counts, timeout and job status in
  `tools/spec_examples.tsv`, checks the printed output
  (`tools/spec_examples_check.py`), and compares the result with
  `spec/expected-fail-examples.txt`; a listed example that passes fails
  the run. `spec/ignored-examples.txt` permanently skips examples that are
  wrong in the spec itself (`shmem_add_example` assigns a void result). On
  UCX and libfabric: hello, mype, npes and global_exit pass; 21 are listed
  as expected-fail and 1 is ignored.
- **`shmem.h` header hygiene + C/C++ compile-matrix gate (#67).** Per
  Language Bindings and Conformance, the generated `shmem.h` now leaves
  only spec names (plus its include guard) in a translation unit: the
  `_OSHRS_COMPLEXF`/`_OSHRS_COMPLEXD` helpers are `#undef`'d after the
  prototypes, and `<complex.h>` is no longer included, so `complex` / `I`
  stay out of user code. C declares the complex reductions with
  `float _Complex` / `double _Complex`. **Breaking:** a C program that used
  `complex` or `I` without including `<complex.h>` itself must now include
  it. `shmem.h` now includes `<stdint.h>`, so the fixed-width integer types
  are visible after `#include <shmem.h>` alone, which the spec's alltoall and
  alltoalls examples rely on. `spec/shmem13-api.json` gains the 18 C constant names
  (`extract_spec.py`), and `gen_header.py` fails if its constants drift
  from them. There are two new gates, both run in CI under gcc and clang,
  and each takes a `--self-test` that seeds leaks and asserts the check
  fails. `tools/header_namespace.py` diffs the compiler's view of the
  header's macros, prototypes and included headers against a libc
  baseline and the spec inventory. `tools/header_matrix.py` compiles
  header-only TUs with `-Wall -Wextra -Werror -pedantic` under `-std=c99`,
  `c11`, `c17` and `c++11`; it calls every C11 generic with every
  selectable type, and asserts that the generics are absent in C99 and
  C++.
- **Post-merge review follow-ups (#63; grok-4.7 reviews of #60/#62).**
  - **`shmem_global_exit` now terminates every PE cleanly.** `init`
    registers a PMIx notification handler for a private exit-event code
    family (derived from `PMIX_EXTERNAL_ERR_BASE` + exit status);
    `shmem_global_exit` notifies the job first, so each PE's handler
    completes the PMIx event chain and runs `exit(3)` with the aborting
    PE's status — stdio flushed, `atexit` handlers run, the
    implicit-finalize handler skipped via the new `init::is_exiting`
    flag — and only then falls back to `PMIx_Abort` for PEs the event
    did not reach. The originator's self-delivery is ignored while its
    own notify is in flight (exiting there would kill the PMIx progress
    thread with the peers' notification still queued). The aborting
    PE's status is latched job-wide, so a survivor's fatal path exits
    with THAT status instead of overriding it, and a partial-success
    fence error latches the same dying flag. `finalize` deregisters
    the handler before the PMIx client disconnects.
  - **`shmem_finalize` completes pending communication before it tears
    down.** A progress-aware barrier runs first, while every PE's worker
    still serves its peers, and the post-close teardown fence is now
    `fence_nb` + a yield loop (driving the worker, which a peer still
    inside its own endpoint close needs) instead of the blocking
    `PMIx_Fence`. The fence wait loops `yield_now` (not a pure spin) so
    PMIx's own progress thread is not starved under a single-core
    binding. New example `examples/finalize_put.c` drives a put into
    finalize with no quiet/barrier of its own and asserts the whole job
    finalizes cleanly.
  - **`shmem_malloc` returns `max_align_t`-aligned memory** (16 bytes on
    x86_64/aarch64, per 1.3 "suitably aligned for any use"). The private
    heap backing is now 16-aligned (`symheap::HeapUnit`), and the
    UCX-allocated mode checks the returned base.
  - The progress-thread spawn-failure path now drops the boot state in
    teardown order (peers → heap → transport) explicitly, fixing the
    UCX-context-before-`ucp_mem_unmap` use-after-free grok-4.7 found in
    the #62 review.
  - `shmem_putmem`/`shmem_getmem` validate the PE argument before the
    zero-count early return (a negative PE is an error even with nothing
    to transfer); the putmem doc now states the local-vs-remote
    completion contract accurately per transport.
  - `tools/dvm_smoke.sh` now fails `global_exit` on teardown noise,
    checks that every PE flushed its buffered stdout (the exit-event
    handler ran), and counts the endpoint close-drain timeout as noise.
    `tools/progress_matrix.sh` exits non-zero unless every row matches
    its expected verdict (a FAIL row is satisfied only by the designed
    rc=2 no-passive-progress signal). CI runs `cargo test --doc` and
    `cargo test --doc --features progress-thread` (the `!Send`/`!Sync`
    `compile_fail` gates included).

- **Opt-in dedicated progress thread: the `progress-thread` feature (#61, NOT
  the default).** It closes OpenSHMEM 1.3 §Execution Model *Progress of
  OpenSHMEM Operations* on transports without hardware one-sided offload
  (UCX `tcp`). In the default build such a transport serves peers only
  while the target is inside a library call, so a compute-bound target
  stalls a peer's quiet. **That non-conformance is now documented** in the
  README and `openshmem-c/README.md`. Transports with one-sided offload
  serve such a target without it: the default build conforms on UCX's
  one-host shared-memory selection (`sysv`/`posix`, with `cma` as the RMA
  lane; C1 in `docs/CONFORMANCE.md`), and UCX rc/dc are expected to, not
  measured.
  - Under the feature, the UCX worker is created `ThreadMode::Serialized`
    and stored behind ucx-rs's `MtWorker` mutex, wrapped in a private
    `LockedWorker` that keeps `UcxTransport` and the nb request handles
    `!Send + !Sync`. Every backend ucp call already runs inside the
    worker's `with` closure, so the application thread and the progress
    thread serialize on that one lock.
  - `init` spawns one `openshmem-progress` thread per PE once all
    endpoints exist. It runs `ucp_worker_progress` every
    `OPENSHMEM_RS_PROGRESS_INTERVAL_US` µs (default 100; `0` = yield-spin;
    at most 60000000, larger values fail `init`). It drains the worker
    each round and parks on a condvar, so `stop`/`finalize` never wait
    out the remaining interval. `finalize` stops and joins it at the
    start of the committed teardown, before any endpoint, rkey,
    registration or worker release; the held-request refusal path
    leaves it running (the PMIx-fence error path has already joined it —
    a later `finalize` retry re-runs the teardown as a no-op drain).
    `OPENSHMEM_RS_PROGRESS_THREAD=0` disables the thread at runtime in a
    feature build, and a malformed interval fails `init`. A panic inside
    the thread aborts the process loudly instead of dying silently.
  - The default build is unchanged: the Single-mode `StWorker`, with zero
    locks on the hot path.
  - `progress-thread` + `libfabric` is a `compile_error!` for now:
    libfabric-rs has no FI_THREAD_SAFE threading hint or `Send` progress
    handle yet.
  - `openshmem-c` forwards the feature. `tests-c/passive_progress.c` and
    `tools/progress_matrix.sh` are the evidence: PE 0 spins on a local
    flag with no library calls while its peers put and quiet.

- **The OpenSHMEM 1.3 C API, phase 0 (`openshmem-c`, #52; tracking #51).**
  The repo is now a cargo workspace (the root package stays the default
  member, so root `cargo build`/`test` are unchanged). The new
  `openshmem-c` member builds `libopenshmem.{so,a}`, and the crate also
  ships `include/shmem.h`/`shmemx.h`, `bin/oshcc` and `bin/oshrun`.
  - `shmem.h` is GENERATED (`tools/gen_header.py`) from
    `spec/shmem13-api.json`, which holds 226 C routines and 16 C11
    generics. That inventory was extracted by `tools/extract_spec.py`
    from the v1.3 specification's LaTeX synopses (tag `v1.3`, 74902a8).
    CI checks that the header is fresh and that it compiles as C99, C11
    and C++11.
  - `tools/symbol_audit.py` compares the library's exports against the
    inventory minus `spec/expected-missing.txt`. It fails on
    regressions, on stale list entries and on non-spec `shmem_*` exports.
    Current count: **19/226**.
  - Implemented routines: `shmem_init`, `shmem_finalize` (with the
    implicit finalize at exit), `shmem_my_pe`, `shmem_n_pes`,
    `shmem_info_get_version`, `shmem_info_get_name`,
    `shmem_global_exit`, `shmem_malloc`/`shmem_free` (each with its
    barrier), `shmem_putmem`/`shmem_getmem` on symmetric-heap pointers,
    `shmem_fence`, `shmem_quiet` and `shmem_barrier_all`. The
    deprecated `start_pes`, `_my_pe`, `_num_pes`, `shmalloc` and
    `shfree` are also provided.
  - Core additions used by the shim:
    - `rma::getmem_into`, an allocation-free get into a caller buffer;
    - `symheap::heap_capacity`;
    - `SymPtr::as_addr` and `SymPtr::from_addr`;
    - `init::is_initialized`;
    - `init::barrier_all_oob`, which runs quiet and then a non-blocking
      PMIx fence (`fence_nb`), driving transport progress until the
      fence callback fires. A PE waiting in the barrier therefore still
      serves its peers' RMA (UCX tcp flush acks, libfabric
      manual-progress writes). It is the interim barrier that the native
      collectives (#56) will replace;
    - `init::global_exit`, which calls `PMIx_Abort` on the whole
      namespace.

- **The compile-time transport option: UCX *or* libfabric.** The transport
  backend is now a cargo feature choice: the default `ucx` feature selects
  `transport::ucx::UcxTransport`, the new `libfabric` feature selects the new
  `transport::libfabric::FiTransport`, and a build with both or neither is a
  `compile_error!` with the remedy in the message (the `collectives` feature
  additionally requires `ucx` — UCC 1.9's only team component drives a UCX
  worker). The gates are CI-probed: the libfabric job asserts the
  both/neither/collectives+libfabric builds fail with the intended messages.
  - `FiTransport` maps the sealed `Transport` surface onto libfabric's
    one-sided API over the env-overridable `tcp;ofi_rxm` provider default
    (probed on 1.22.0): the bootstrap blob is `fi_getname` bytes + the
    job-wide heap MR key + base (`fi_mr_regattr` with `requested_key`,
    asserted honored on the probed mr_mode-0 provider), peers address
    `(fi_addr, key, offset)`, put/get are `fi_write`/`fi_read` with per-op
    context correlation against BOTH bound CQs (an initiator-side read
    completes as a receive event — probed), the AMO families map onto
    `fi_atomic`/`fi_fetch_atomic`/`fi_compare_atomic` at 32/64-bit widths,
    and `quiet`/`quiet_ep`/`fence` wait the CQ drain count out to the
    posted count. Probed caveat, stated honestly: the bound FI_SEND
    **counter** never increments on 1.22.0 `tcp;ofi_rxm` (libfabric-rs's
    own counter coverage is sockets-only), so the drain count — not the
    counter — is the completion ledger.
  - Known limitation, reported honestly: on `tcp;ofi_rxm` a one-sided
    operation needs the *target* PE's application-side progress; a PE
    blocked outside the library's progress loops (for example inside
    `finalize`'s PMIx fence) serves nothing. Same-host UCX jobs hide this
    physics behind the `sm` transport's passive service. The DVM suite's
    settle barrier was hardened (a quiet-completed exit-witness phase) so
    no PE finalizes while a peer still holds traffic for it — the same
    discipline real applications must follow: quiet + barrier before
    finalize.
  - `!Send + !Sync` stays pinned by compile_fail doctests on both
    backends; no safe handle gained an auto-trait impl.
  - New CI job: the libfabric-feature path against libfabric 1.22.0 built
    from the sha256-pinned release tarball (mirroring libfabric-rs's own
    recipe); the existing jobs keep the UCX default.
- **Point-to-point waits (#74).** New core module `sync`: `wait_until` /
  `wait` poll a local `AtomicI16/I32/I64/U32/U64` with an `Acquire` load
  through `progress_until`, the shared wait loop (per poll: one transport
  progress round, then the predicate, both inside one `with_worker`
  closure; one worker-lock acquisition per poll under `progress-thread`).
  The C library exports `shmem_{short,int,long,longlong}_wait[_until]` and
  `shmem_wait[_until]` (10 routines). The module docs record, per transport,
  whether an ivar-sized put is single-copy atomic at the target (none of
  the gated paths guarantee it architecturally; 0 tears observed on
  Beast). New examples `wait_pingpong.c` (6 operators x 4 types + untyped)
  and `wait_serves_peers.c`, and the `tests-c/wait_tear_probe.c` probe.

### Removed

- **The slice-13 context placeholders in `openshmem::thread` (#144).**
  `thread::ctx_create` (which always returned `Usage`), `thread::CtxHandle`
  and the default-only `thread::CtxRegistry` are gone; `crate::ctx` (#143)
  is the context API, and its C symbols come in slice 18. Nothing in the
  crate or the C shim called them.

### Changed

- **`SHMEM_*` environment variables win over `SMA_*` (#139, slice 12 of
  #126).** `SHMEM_VERSION`, `SHMEM_INFO`, `SHMEM_SYMMETRIC_SIZE` and
  `SHMEM_DEBUG` are read, and so are their deprecated 1.3 names
  `SMA_VERSION`, `SMA_INFO`, `SMA_SYMMETRIC_SIZE` and `SMA_DEBUG`. When both
  names of a variable are set, the `SHMEM_` one wins (1.4
  §Environment Variables); before, `SMA_SYMMETRIC_SIZE` beat
  `SHMEM_SYMMETRIC_SIZE`, and `SHMEM_VERSION`/`SHMEM_INFO`/`SHMEM_DEBUG`
  were not read at all. One helper decides it for all four
  (`env::SpecVar::select`). The ignored `SMA_` value is never parsed, so a
  malformed one next to a valid `SHMEM_` value is not an error. The
  `SHMEM_DEBUG` trace prints one `init: SMA_<X> is ignored: SHMEM_<X> takes
  precedence` line per variable set under both names, and the `SHMEM_INFO`
  text lists the `SHMEM_` names first and the `SMA_` names as deprecated
  aliases. Breaking (Rust API): `symheap::SYMMETRIC_SIZE_ENV`,
  `symheap::SYMMETRIC_SIZE_ALIAS_ENV` and `env::{VERSION,INFO,DEBUG}_ENV`
  are replaced by the `env::SpecVar` constants `env::{VERSION, INFO,
  SYMMETRIC_SIZE, DEBUG}`; `SizeSource` is `Shmem | Sma | Default` (was
  `Sma | Alias | Default`); `HeapConfig::from_values` takes the `SHMEM_`
  value first. `docs/CONFORMANCE.md`'s environment sentence and
  `openshmem-c/README.md` state the new rule; `tools/sma_env_check.sh`
  covers both names of all four variables. Version macros stay 1/3.

- **Pure refactor, extraction for the upcoming compile-time transport option**:
  the transport surface (`UcxTransport` and the operations the crate's modules
  perform on it) moved into a sealed internal abstraction,
  `openshmem::transport::Transport` (`pub(crate)`, closed to the crate). The
  existing UCX implementation now lives at
  `openshmem::transport::ucx::UcxTransport` and implements the trait; every
  other module (`rma`, `bootstrap`, `symheap`, `init`, `coll`) talks to the
  backend through the trait only. Zero behavior change: no API surface beyond
  internal paths changed, no completion or locking semantics changed, all
  tests unchanged.
  - The reason for the extraction is the upcoming **libfabric backend** (the
    next PR lands the cargo feature switch plus the backend): the trait's
    startup hook owns its own address-blob format — UCX packs its worker
    address, a libfabric backend would publish its own opaque blob
    (`fi_getname` string + memory-region key + heap base) — exchanged
    byte-for-byte through the same PMIx bootstrap channel.
  - `UcxTransport` stays `pub` at its new path, and its `!Send + !Sync` pin
    moves with it: the compile_fail doctest now references
    `openshmem::transport::ucx::UcxTransport`. The trait's safety docs state
    the `SHMEM_THREAD_SINGLE` threading contract is the consumer's; the
    concrete type keeps the soundness audits.
  - `OutstandingRequests` (the nb-request teardown ledger) and
    `TransportCapabilities` moved to `openshmem::transport`; the
    `openshmem::rma::TransportCapabilities` path no longer exists.
- `RUSTDOCFLAGS=-D warnings cargo doc --no-deps` now passes: the crate's
  public docs intentionally cross-reference internal architecture items
  (`HotContext`, `HOT`, `with_hot`, ...), now allowed at crate level via
  `rustdoc::private_intra_doc_links`, and one redundant explicit doc link
  was collapsed.

### Fixed

- **`shmem_global_exit` follow-ups from the #116 review (#117).**
  - Endpoint-teardown diagnostics now wait for the global-exit window.
    `finalize`'s `Transport::close_peers` printed `endpoint close failed
    at finalize`, `endpoint close drain timed out at finalize` (UCX) and
    `libfabric teardown completion failed` at once. Those prints ran
    inside `finalize`, before the C API's implicit-finalize handler
    reached the #114 deferral. The backends now hand each failure back to
    `finalize`. `finalize` writes them only after waiting up to
    `OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS` for a peer's exit event. Every
    such failure waits, whatever its error variant: libfabric returns a
    peer's CQ error completion as `Error::Internal`, which is not a
    communication failure. If the event arrives, the PE exits
    quietly with the exiting PE's status.
  - `OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS=0` now also covers a PMIx
    connect failure in `shmem_init`. The parsed window used to be stored
    only after `connect_new` succeeded, so a failed connect was deferred
    for the 1000 ms default (measured on Beast without a launcher: 1212
    ms before, 175 ms now).
  - `shmem_global_exit` checks `sigaction`'s result before it drains. If
    the SIGTERM handler cannot be installed, it prints one `openshmem:`
    line and exits without the drain, the `0`-window behavior. Draining
    without the handler would let the runtime's SIGTERM kill it with
    status 143 and no `exit` flush.
  - `tools/peer_failure_check.sh` is tighter. A survivor that UCX aborts
    (rc 134 plus a UCX line) counts as a report only when UCX may use its
    shared-memory transports (C1's `sysv`/`posix` + `cma`). With a
    tcp-only `UCX_TLS` the library itself must print the `openshmem:`
    line. Each report must also arrive one window after the leaver's
    SIGKILL, between `W - 50 ms` and `W + 750 ms`. The script stamps every
    rank's stderr lines (`rank<N>.ts`). Before any launch it self-tests
    `transport_abort_ok` on a table of `UCX_TLS` values and its kill-row
    judge on synthetic rank files, each case judged with the real
    classifier's verdict for its `UCX_TLS` (`--self-test` runs only
    that).
  - Docs: the #114 entry's latency figures (below), the drain figure in
    `init::global_exit`'s rustdoc (1.1-251 ms, not 1-290 ms), the fence
    failure step of `docs/DESIGN.md`'s teardown sequence (the hot
    snapshot is not restored), the C1 label in `conformance_report.py`
    (`sysv`/`posix` + `cma`, not "sm/cma"; the committed run-of-record
    `docs/conformance/6a4f0ff....md` keeps its generated text), and the
    scope of `docs/CONFORMANCE.md`'s linkage and `init_mode` sentences.
    The "offload transports (UCX sm/cma, rc/dc) conform" sentences (the
    #61 entry, `docs/DESIGN.md`, the crate and `progress` module docs,
    `Cargo.toml`, `tests-c/passive_progress.c`) now name the measured C1
    selection and call rc/dc expected, not measured.
- **Wave A review follow-ups (#94).**
  - **Breaking (Rust API): every `rma::*` routine bounds a raw heap
    offset by the user heap.** `[offset, offset + len)` must lie inside
    `symheap::heap_capacity()` bytes (or the data segment for a data
    address), or the call returns `Error::Usage` before the transport is
    reached. Before, only the `_nbi` routines checked; the blocking, `_nb`,
    typed and AMO routines checked only that `offset + len` did not
    overflow, so `getmem(pe, heap_capacity()?, 1)` read (and `putmem`
    wrote) the library's internal barrier and collective block registered
    right past the user capacity. The C API was already bounded by
    `addr::resolve`.
  - **`SMA_SYMMETRIC_SIZE` at the largest accepted value now gets past
    the heap geometry.** `symheap::MAX_SYMMETRIC_SIZE` is `isize::MAX`
    minus a 16 TiB headroom for the internal block (16-byte rounded,
    9223354444668731376). Before, the largest accepted value failed every
    `shmem_init` with "symmetric heap size overflow", because capacity plus
    reserve overflowed the bound. `sma_env_check.sh` checks both sides of
    the new value.
  - **`shmem_collect32/64` rejects a `source`/`dest` overlap on every PE,
    including PEs that contribute zero elements.** The C wrapper replaced a
    zero-length `source` with `&[]`, so a zero-contributing PE tested a
    dangling address and could return while the contributors failed. A
    non-null zero-length `source` now keeps its address; only NULL becomes
    `&[]`. New `zero_length_usage_check.sh` row `collect_overlap_n0`.
  - Tests: a transport-independent unit test counts the worker progress
    rounds of every blocking UCX call (#102's rule), through a
    test-build-only counter in the progress call. Unlike the existing
    two-worker test, it cannot be skipped on a lane that applies AMOs
    without the target's progress. `amo_guard` derives its non-vacuity
    list from both crates' module trees instead of a fixed list.
    `header_matrix.py` probes the include-guard macros directly, with a
    self-test mutation that drops the guard's `#define`.
  - `examples/realloc_align.c` computes its record offsets on `uintptr_t`
    values instead of subtracting pointers into different objects (UB in
    C).
  - Docs: `barrier.rs` / `collective.rs` / `lock.rs` now say that
    `progress-thread` closes the passive-progress gap on both backends
    (libfabric since #119), not "out of scope". The C README no longer says
    "no barrier uses PMIx" (finalize still opens with the PMIx-fence
    `barrier_all_oob`). `SymHeap::capacity`, `heap_capacity` and
    `HotContext::heap_capacity` say "user-visible" capacity (the
    registration is capacity + reserve). The README, `docs/DESIGN.md`, the
    `addr`/`rma` module docs and the C shim's resolver docs name the
    routines that go through `addr::resolve` (waits and free/realloc do
    not). The libfabric put and peer-record comments describe the heap and
    data-segment MR keys with raw offsets. The README's const-object note
    covers `.data.rel.ro`. The DESIGN mapping table lists 32-bit AMOs and
    the real allocator. The `sync.rs` tear-probe text says the probe
    samples after the wait returns, its `tcp_ep.c` citations are corrected
    (UCX v1.20.1), and libfabric is marked not measured. `memory.rs` no
    longer attributes `shmem_align`'s barrier to a sentence that does not
    name it. `collective.rs`'s "how to add a collective" names #82 as
    done. `expected-missing.txt` and `symbol_audit.py` say an empty list
    means every routine is exported, not that the library conforms.

- **A failed libfabric read fence keeps its peers dirty (#120).** The
  read-fence `quiet` (`OPENSHMEM_RS_FI_QUIET=read-fence`, or a provider
  without `FI_DELIVERY_COMPLETE`) took the dirty peers off its list before
  posting the fence reads, and put them back only when a post failed: an
  error from the wait for those reads dropped them, so a retried `quiet`
  returned `Ok` without fencing. Every failure now re-marks every peer and
  kind the fence took (a peer whose read did complete costs one extra
  round trip). A unit test injects the wait failure through a
  `cfg(test)`-only flag and checks that the retried `quiet` re-posts both
  fence reads. Also: the rustdoc of `rma.rs`, `reduction.rs`, the
  libfabric backend, `barrier.rs`, `collective.rs` and `lock.rs`, and the
  C API's `shmem_putmem` / blocking-put docs (`openshmem-c/src/lib.rs`,
  `openshmem-c/src/rma.rs`), no longer describe libfabric `quiet` as a
  transmit-counter wait or as origin-side completion only; it is the CQ
  drain-count wait (remote under the granted `FI_DELIVERY_COMPLETE`)
  plus, in read-fence mode, the read fence (#59).

- **libfabric `shmem_quiet` is remote completion (#59).** It waited only
  for origin-side transmit completions, which on `tcp;ofi_rxm` arrive
  before the target holds the data. Init now requests
  `FI_DELIVERY_COMPLETE` as the tx default and checks the grant (rxm
  grants it). Without it, quiet falls back to a read fence (after the
  drain, one 8-byte read or atomic read to each peer written since the
  last quiet), which needs a granted `RMA_RAW|RMA_WAW|ATOMIC_RAW`
  msg_order; with neither, init fails naming the provider and both
  missing grants. `OPENSHMEM_RS_FI_QUIET=read-fence` forces the fallback.
  `SMA_DEBUG` prints the selected mode. Cost of DC on rxm: blocking puts
  about 2x latency, pipelined puts about +18 %, AMOs unchanged.
- **The libfabric TX counter counts RMA and AMO completions (#59).** It was
  bound `FI_SEND` only and never incremented; it is now bound
  `FI_SEND|FI_WRITE|FI_READ` (libfabric-rs `endpoint_cntr_with`), pinned
  by a unit test. The quiet ledger stays the CQ drain count.

- **`shmem_global_exit` no longer makes the survivors report the exiting
  PE's disappearance on UCX `tcp` (#114).** The survivors printed
  `openshmem: implicit shmem_finalize at exit` / `shmem_barrier_all: ucx
  error: ... UCS_ERR_ENDPOINT_TIMEOUT` and UCX's own `connect(...) failed:
  Connection refused` lines when the exiting PE's process (and its tcp
  listener) was gone before OpenPMIx delivered the exit event to them.
  The exit status was always right. Now the calling PE, after notifying
  the job and calling `PMIx_Abort`, stays alive (idle: its tcp listener
  and shared-memory segments remain, so a survivor's connect or send to
  it stays pending instead of failing) until the runtime's job teardown
  sends it SIGTERM (it then exits normally, stdio flushed and `atexit`
  handlers run) or a bound expires; the survivors still exit at once on
  the event. On a survivor,
  a communication error seen before the event arrives is deferred for up
  to the same bound: if the event comes, the PE exits quietly with the
  caller's status; if not, the error is reported as before, so a real
  peer failure is still fatal and reported (`tools/peer_failure_check.sh`,
  `tests-c/peer_failure.c`). The bound is
  `OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS` (milliseconds, default 1000,
  `0..=60000`, `0` restores the old behavior; a malformed value fails
  `shmem_init`). The calling PE now leaves up to that bound later
  (default 1000 ms). Under PRRTE, whose teardown sends SIGTERM about
  250 ms after the abort, the drain measured 1.1-251 ms on Beast (median
  38 ms, 136 launches). Median launch wall times, measured: the spec
  `shmem_global_exit` example went from about 180 ms to about 430 ms,
  because the calling PE now waits for PRRTE's SIGTERM, which follows a
  fixed 250 ms teardown sleep (it used to exit before that sleep ended);
  SOS `global_exit` was unchanged at np2 and about 40 ms
  slower at np3 and np4. A real peer failure is reported up to one bound
  later. Library diagnostics on the fatal paths are now written with one
  `write` each.

- **`shmem_align` no longer depends on ASLR (#101, 1.3 §shmem_align).**
  Every PE's symmetric-heap base is now a multiple of the heap's base
  alignment `symheap::base_alignment_for(capacity)` (the capacity rounded
  up to a power of two, clamped to 16 B .. `MAX_BASE_ALIGNMENT` = 1 GiB;
  64 MiB for the default heap), so `shmem_align` honors every
  power-of-two alignment up to it whenever a free range fits, and returns
  NULL on every PE and every launch above it. The private heap is a new
  `PrivateRegion` (over-mapped `PROT_NONE` reservation trimmed to an
  aligned base, replacing the `HeapUnit` `Vec`; pages now zero-fill on
  first touch); the UCX-allocated heap asks UCX for base-alignment more
  bytes and starts at the segment's first aligned address (crate-internal
  `Transport::register_heap` takes the base alignment). New public
  `symheap::{base_alignment_for, heap_base_alignment, MAX_BASE_ALIGNMENT}`. SOS `shmemalign` passes 50/50
  launches at np 2/3/4 (its flaky entry is deleted); `examples/realloc_align.c`
  checks every alignment up to the base alignment and NULL above it.
- **Zero-length calls with NULL buffers (#108, 1.3 Annex C: "len is 0,
  pointer is NULL: supported").** `addr::resolve` accepts a zero-length
  range at any address: inside a symmetric region it resolves as before,
  anywhere else (NULL, stack, private memory) to the empty address one
  past the end of the user heap, which the collective framework's bounds
  check accepts for zero bytes and rejects for any other length. The C
  collectives therefore no longer terminate the job on `(NULL, NULL, 0)`;
  NULL with a non-zero count is still fatal. SOS `nop_collectives` passes
  (its expected-fail entry is deleted); new `examples/zero_length.c` and
  `tools/zero_length_usage_check.sh`.
- **Blocking RMA/AMO calls that complete immediately, and `fence`, now
  drive progress (#102, §Execution Model, progress of OpenSHMEM
  operations).** On UCX a `Completion::Immediate` (blocking put/get,
  strict and fetching AMOs, cswap), an inline endpoint flush
  (`quiet`/`quiet_pe`), `ucp_atomic_post` (posted AMOs) and
  `ucp_worker_fence` (`fence`) returned without a `ucp_worker_progress`
  round, so a PE spinning on a self-targeted fetch or cswap never applied
  its peers' AMOs: SOS `set_fetch` hung at every np,
  `test_lock`/`test_lock_cswap` on most np3/np4 launches (default build).
  Each such call now runs one non-blocking progress round before
  returning (once per `quiet`, not per endpoint); libfabric
  posted AMOs now run one CQ drain round after the post (its blocking
  ops and `fence` already drained before their first check). New unit test
  `transport::ucx::tests::immediately_completing_ops_still_progress_the_worker`
  and C example `examples/progress_self_amo.c` (run by `dvm_smoke.sh`); the
  #102 caveats in the `lock` docs and the C README are gone, and SOS
  `set_fetch`, `test_lock` and `test_lock_cswap` now pass (their
  `spec/expected-fail-sos.txt` entries are deleted).
