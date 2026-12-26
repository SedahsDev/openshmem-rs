# openshmem-rs — Design

An OpenSHMEM-style partitioned global address space (PGAS) library for Rust, modeled
on the OSSS-UCX reference implementation and built on the SedahsDev Rust bindings.

## Architecture

| Layer | Binding | Role |
|-------|---------|------|
| Bootstrap | `pmix` | `init`/`finalize`, PE rank & size, symmetric KVS (worker addr, rkey, heap base) |
| RMA data plane | `ucx-sys` | `put`/`get`, atomics, `fence`/`flush`, memory registration + rkey packing |
| Collectives | `ucc` (optional) | `barrier`, `broadcast`, `collect`, `reduce`/`to_all` |

The mapping mirrors how `osss-ucx/src/shmemc/ucx/*` wires the same three C libraries.

## OpenSHMEM API → Rust mapping

| OpenSHMEM | Rust (this crate) | Underlying |
|-----------|-------------------|------------|
| `shmem_init` / `shmem_finalize` | `init::init()` / `init::finalize()` | `pmix::init` / finalize |
| `shmem_my_pe` / `shmem_n_pes` | `init::my_pe()` / `init::n_pes()` | PMIx rank / universe size |
| `shmem_malloc` / `shmem_free` | `symheap::malloc` / `symheap::free`, or the typed `symheap::malloc_slice` / `SymSlice` | first-fit free list over the one registered heap (UCX `MemHandle::map` or a libfabric MR) |
| `shmem_<t>_put` / `shmem_<t>_get` | `rma::put<T>` / `rma::get<T>` | UCX `ucp_put_nbx` / `ucp_get_nbx` |
| `shmem_putmem` / `shmem_getmem` | `rma::putmem` / `rma::getmem` | UCX byte RMA |
| `shmem_atomic_*` / fetch ops | `rma::atomic_*` | UCX `amo_*32` / `amo_*64` (32-bit since PR #88, issue #72; the `_post` forms for `atomic_*_post`) |
| `shmem_fence` / `shmem_quiet` | `rma::fence()` / `rma::quiet()` | `ucp_ep_fence_nbx` / `ucp_ep_flush_nbx` |
| `shmem_barrier` / `shmem_barrier_all` | `barrier::barrier` / `barrier::barrier_all` | native dissemination engine over transport AMOs (#75) |
| other collectives | `coll::*` and `coll::*_nb` (feature `collectives`) | UCC team + collective builders |

## Conventions

- **Safe-Rust-only at the crate boundary.** No `unsafe` in app-facing code; all FFI
  `unsafe` lives in the binding crates.
- **No backward compat.** Simplest correct implementation first; grow in layers.
- **Path deps** to sibling crates `../pmix-rs`, `../ucx-rs`, `../ucc-rs`.
- `ucc` is **feature-gated** (no system UCC is installed). `cargo check --lib` must
  stay green without it.

## No buffering

Communication routines do not copy user data through a buffer of this crate. The
transport gets the caller's pointer. If it needs a bounce buffer, that is its job.

- Blocking put and get wait for the transfer, so the local side may be any memory.
- `put_nb`, `get_nb` and all `coll` routines take symmetric memory (`SymRef`,
  `SymMut`). It stays mapped even if a request is leaked, so these can be safe
  functions. For other memory there are the `unsafe` `putmem_nbi` and
  `getmem_nbi`.
- Results go into the caller's memory. No routine returns a new `Vec`.

Still copied: a PE's own block in a native collective, from source to
destination; and each child's partial result in a native reduction, out of its
1 KiB slot in the work area.

## Bootstrap sequence (per PE)

1. `pmix::init(None)` → rank, nspace, universe size.
2. Create UCX worker; `MemHandle::map` the symmetric heap.
3. `pmix::put_value` worker addr + packed rkey + heap base; `commit`; `fence`.
4. `pmix::get_value` each peer PE → unpack rkey → `RemoteKey`, build per-PE endpoint.
5. RMA/atomics now addressable on the peer's symmetric heap.

`bootstrap::handshake` implements steps 3–4. It publishes the worker address,
framed heap rkey, and heap base, then performs `commit` and a PMIx `fence`
before any peer `get`. Each peer address creates a UCX endpoint and its complete
framed rkey is passed to `RemoteKey::unpack`; the framed bytes and base are also
retained in `PeerRkeys`.

### Non-blocking collectives

The `_nb` APIs post a UCC collective and return a `CollectiveRequest`. `test()`
polls without waiting and `wait()` progresses UCC until completion. The result is
in the caller's destination.

The APIs are available only with `--features collectives`. A UCX tag-matching
fallback for default builds is deliberately future work, rather than an
emulated or silently blocking implementation.

## Symmetric addressing (`SymPtr`)

Allocations from the symmetric heap are wrapped in a private `usize` ([`SymPtr`]
in `src/symheap.rs`) rather than exposed as raw pointers, because the same virtual
offset maps to different physical addresses on different PEs. The mapping follows
OSSS-UCX's `comms.c` `translate_address` / `get_remote_key_and_addr` flow:

- `SymPtr::offset_from(local_heap_base) -> u64` — the allocation's virtual offset.
- `SymPtr::to_remote_addr(local_heap_base, peer_heap_base) -> u64` — the UCX
  remote pointer for a target PE, computed as `peer_heap_base + (local_address -
  local_heap_base)` so every PE preserves the same virtual offset.
- `rma::put/get` pass this `u64` plus the peer's unpacked `RemoteKey` to UCX.

Typed RMA supports the ten scalar `Pod` types (`u8/i8/u16/i16/u32/i32/u64/i64`
and `f32/f64`). `put` reinterprets `&[T]` as native-endian bytes and calls
`putmem` with no intermediate `Vec`; `get` still materializes a `Vec<u8>` and
decodes after UCX completion. Safe wrappers wait for UCX requests with the
serialized worker progress loop and free them; `get` never reads its destination
buffer before completion. Empty operations are no-ops.

Application code cannot build a `SymPtr` from a raw pointer; only `SymAlloc`
produces them, and only the crate converts them to remote addresses.

### Static and global data, and the resolver (#69)

OpenSHMEM 1.3 §Memory Model also makes global and static variables
symmetric, as long as they are not defined in a DSO. `src/dataseg.rs`
registers the main executable's writable data. It finds that data with
`dl_iterate_phdr`: the writable `PT_LOAD` minus `PT_GNU_RELRO`,
page-widened. The GNU linker symbols are not used, because inside
`libopenshmem.so` they would name the DSO's own data. The bootstrap
publishes `shmem.data.{base,size,rkey}` next to an executable identity
(`src/exeid.rs`, #76: the main program's GNU build ID, else a hash of
`/proc/self/exe`). Static data is symmetric only between PEs running the
same executable (§shmem_addr_accessible), so a peer with a different
identity is connected for the heap only: `shmem_pe_accessible` reports 0
for it, `shmem_addr_accessible` reports its statics as 0, and RMA/AMO to a
data-segment address on it is refused. Two PEs with the same identity but
different segment sizes fail `init`. The rule is documented in
`src/addr.rs`.

Every RMA/AMO routine takes an `addr::SymAddr`, a region (`Heap` | `Data`)
plus an offset from that region's base. A plain `usize` converts as a
heap offset, so heap-offset callers do not change. `addr::resolve(addr, len)`
maps a local address to a `SymAddr`: it checks the heap first (one range
check against the snapshot geometry), then the data segment. The C shim
calls it for the symmetric argument of every routine that communicates
(RMA, AMOs, locks, the collectives' `dest`); the waits poll `ivar` in
place and `shmem_free`/`shmem_realloc` look their pointer up in the
allocator, so they do not. Every `rma::*` routine bounds a raw offset by
the user-visible region (heap capacity or data-segment size) before the
transport is reached (#94). Each backend maps the region
to its own addressing:

- UCX: the region's base plus the offset, with that region's rkey.
- libfabric: the region's job-wide MR key, with the offset taken directly.

## Completion and progress (UCX and libfabric)

`quiet` is remote completion on both transports, and every blocking library
call drives progress (`src/lib.rs`, *Progress guarantee*). What differs is
how a PE that computes without calling the library (OpenSHMEM 1.3
§Execution Model, *Progress of OpenSHMEM Operations*) gets served. On a
transport with one-sided offload the hardware or kernel serves it:
measured for UCX's one-host shared-memory selection (`sysv`/`posix`, with
`cma` as the RMA lane; C1 in `docs/CONFORMANCE.md`), expected, not
measured, for UCX rc/dc and libfabric CXI/verbs. Without offload (UCX
`tcp`, libfabric `tcp;ofi_rxm`) the options are:

| | UCX | libfabric (#59) |
|---|---|---|
| `quiet` | `ucp_worker_flush`/`ucp_ep_flush` (remote by UCX's contract) | CQ drain of every posted op, sent with `FI_DELIVERY_COMPLETE` as the tx default when the provider grants it (`tcp;ofi_rxm` does); else drain + one 8-byte read (puts) / atomic read (AMOs) per peer written since the last quiet, which needs a granted `RMA_RAW\|RMA_WAW\|ATOMIC_RAW` msg_order; else init fails, naming the provider and both grants. `OPENSHMEM_RS_FI_QUIET=read-fence` forces the fallback |
| `fence` | `ucp_worker_fence`; at MULTIPLE the default context's fence is ucx-rs `MultiWorker::fence`, a flush waited on with no lock held (UCX's strong fence waits holding its worker lock) | DC: the same drain (every earlier op delivered). Read fence: the full quiet (no granted bit orders RMA against AMO) |
| default build | at SINGLE/FUNNELED: progress only inside library calls (`ThreadMode::Single`, no lock). `init_thread(SERIALIZED)` uses a Serialized worker and the worker mutex, including across quiet's flush. `init_thread(MULTIPLE)` on a UCX that grants `ThreadMode::Multi` (`--enable-mt`) uses ucx-rs `MultiWorker`: no crate mutex, every wait is a progress + poll loop on the calling thread, and MULTIPLE is provided (#150); without that grant it gets the SERIALIZED worker | `FI_PROGRESS_MANUAL`: progress only inside library calls (no lock). `init_thread(SERIALIZED)` hints `FI_THREAD_DOMAIN` and accepts a DOMAIN or SAFE grant; still no crate lock. `init_thread(MULTIPLE)` hints `FI_THREAD_SAFE`; a SAFE grant builds the default context and every context on libfabric-rs's `SafeDomain` handles (`Shareable` lanes with a per-epoch completion ledger, PRIVATE contexts one-thread lanes), provides MULTIPLE and takes no crate lock (#151); any other grant falls back to the raw stack and SERIALIZED/FUNNELED |
| provider progress | none | `OPENSHMEM_RS_FI_PROGRESS=auto`: `FI_PROGRESS_AUTO` must be granted AND pass an init self-test (a loopback write must land within 200 ms with no libfabric call; plain `tcp` grants AUTO and never progresses). Cost on `tcp;ofi_rxm`: about 2.5x per blocking op, 35-60 % of a core under load, 0 % idle |
| `progress-thread` feature | thread runs `ucp_worker_progress` on a `Serialized` worker; every op takes the worker mutex. At MULTIPLE (a Multi grant) the thread calls `MultiWorker::progress` on the default worker, with no crate mutex, and never enters a PRIVATE context's `ThreadMode::Single` worker | thread calls `fi_cntr_read` on the RX counter through libfabric-rs's `ProgressHandle` (at MULTIPLE: the `Sync` `SafeCntr` itself), which exists only under a granted `FI_THREAD_SAFE` domain (else init fails); the provider serializes, so the hot path takes NO crate lock. The thread never reads a CQ. Not started when a verified `auto` grant exists |
| runtime switch | `OPENSHMEM_RS_PROGRESS_THREAD=0`, `OPENSHMEM_RS_PROGRESS_INTERVAL_US` (default 100) | the same two variables |
| conformance | default build without offload: not conformant (N1); `progress-thread` on `tcp,self`: claimed (C2); that same library at `init_thread(MULTIPLE)` on an `--enable-mt` UCX: claimed MULTIPLE (M1) | default build: not conformant on `tcp;ofi_rxm` (N2, the same decision); on `tcp;ofi_rxm`, the `progress-thread` build (C3) and the default build with `OPENSHMEM_RS_FI_PROGRESS=auto` (C4) are claimed, and the C3 library at `init_thread(MULTIPLE)` is claimed MULTIPLE (M3) (`docs/CONFORMANCE.md`, the OpenSHMEM 1.4 claim) |

Why the libfabric thread needs no crate lock when the UCX one does: the UCX
progress thread and the application share one worker whose Serialized mode
requires the caller to serialize, so the crate holds a mutex. The libfabric
thread shares no crate state at all: it reads a counter that is leaked for
the process lifetime (as is the domain), and `FI_THREAD_SAFE` makes the
provider serialize that read against the application's posts and CQ reads.

The first operation to a peer this PE has not contacted yet pays rxm's lazy
connection setup: 1-20 ms on Beast, scaling with
`FI_OFI_RXM_CM_PROGRESS_INTERVAL` (default 10 ms). It is connection setup,
not an atomic-path cost: a first get pays it the same way, and an AMO after
that get is cheap. The first `shmem_barrier_all` connects each PE with its
dissemination partners (at np <= 4 that is every peer). There is no eager
all-peer warm-up at init: it would open O(npes) connections per PE.

## Teardown sequence (`init::finalize`)

`finalize` is the full SHMEM teardown, not just `PMIx_Finalize`. It runs in
this order (`src/init.rs`, `pub fn finalize`):

1. **Completion barrier.** `barrier_all_oob` runs while every PE's worker
   is still serving its peers. 1.3 `shmem_finalize` must complete pending
   communication, and a PE that blocked later would strand a peer that is
   still completing its own flush.
2. **Detach the hot snapshot.** After this, per-operation calls report
   `NotInitialized`, so nothing races the teardown. Calling `finalize` with
   no state (never initialized, or already finalized) returns `Ok(())`, so
   finalize is idempotent.
3. **Request drain.** Outstanding non-blocking requests must drain within
   `FINALIZE_REQUEST_DRAIN_TIMEOUT` (5 s). Otherwise `finalize` returns
   `Error::Usage` with **nothing torn down**: the snapshot and the state are
   restored, and the library keeps working (#42).
4. **Committed teardown:**
   1. Stop and join the progress thread, if there is one (#61; on libfabric
      since #59 the thread holds a progress handle on the leaked RX
      counter, so the join keeps provider progress from running inside the
      teardown, while the counter itself is never closed).
   2. Drop the UCC runtime. It holds this worker's endpoint handles.
   3. `Transport::close_peers`: flush and close every peer endpoint. The
      flush completes every outstanding operation remotely, an implicit
      quiet for posted AMOs. The backend prints nothing: its failures come
      back to `finalize`, which reports them after the survivor's
      global-exit deferral (#117). Every `close_peers` failure waits,
      including libfabric's `Error::Internal` for a peer's CQ error
      completion. The deferral does not drive the worker; at the
      default 1000 ms window that is latency before the fence, not a
      hang.
   4. PMIx fence (`fence_nb` plus a loop that keeps driving the worker).
      No PE destroys its worker before every PE has closed its endpoints.
      On UCX tcp, a peer's close handshake needs this PE's progress. If the
      fence fails, the state is put back and a retried `finalize` re-attempts
      it. The hot snapshot is NOT restored (`leak_hot` in `pub fn
      finalize`), so this is not step 3's nothing-torn-down refusal (#42):
      the endpoints are already closed, every hot call reports
      `NotInitialized`, and a retried `finalize` skips step 1, because
      `is_initialized()` loads the (now null) hot snapshot.
   5. Release resources in order: peer rkeys, peers, heap, data segment,
      transport. The leaked snapshot keeps the UCX context or libfabric
      domain alive until process exit, so the heap unmap happens before the
      domain is destroyed.
   6. Deregister the `shmem_global_exit` event handler, then call
      `client.disconnect`, the PMIx disconnect, **last**.

`openshmem-c/examples/finalize_put.c`, run by `tools/dvm_smoke.sh`, is the
end-to-end regression test of steps 1 and 4.4. PE 0 puts to PE 1 and calls
`shmem_finalize` with no `shmem_quiet` or barrier of its own. The job must
finish cleanly, with no hang, fault or teardown noise. The target does not
read the payload after `shmem_finalize`, because the heap has been released
by then. Remote visibility before finalize returns is carried by the step-1
barrier, which is a 1.3 completion point.

## Native libs

System PMIx 5.0.7, system UCX 1.19.0, **no system UCC**. PMIx daemon/DVM tests need
the PRRTE scratch install env (`LD_LIBRARY_PATH` / `PATH`). RMA unit tests can run on
single-PE loopback (`self`/`cma`) without a DVM.
