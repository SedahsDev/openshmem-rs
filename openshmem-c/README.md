# openshmem-c — the OpenSHMEM 1.3 C API for openshmem-rs

`libopenshmem.so` / `libopenshmem.a` + `shmem.h` / `shmemx.h` + `oshcc` /
`oshrun`. The C library sits on top of the `openshmem` Rust crate in this
repository. Every routine translates its C arguments and calls the crate, so
the Rust and C surfaces share one implementation.

**Target:** OpenSHMEM **1.3**, **C language conformance**. No Fortran
bindings are provided, and the specification's *Language Bindings and
Conformance* section allows a C-only claim when it is documented.
Progress is tracked in #51. Until `spec/expected-missing.txt` is empty, the
library implements only part of 1.3 (see the symbol audit below).

## Conformance and progress (read this)

OpenSHMEM 1.3 §Execution Model, *Progress of OpenSHMEM Operations*, has
one requirement this library meets only under certain conditions. A PE
that is **computing and makes no OpenSHMEM calls** must still let its peers
complete puts, gets, and AMOs that target it.

- **Transports with hardware or kernel one-sided offload** conform in the
  default build: UCX sm/cma, rc/dc (InfiniBand/RoCE), and later libfabric
  CXI (Slingshot) and verbs. The NIC or kernel serves remote RMA without
  the target's help.
- **Transports without offload are NOT 1.3-conformant in the default
  build.** Examples are UCX `tcp` (RMA emulated over active messages) and
  libfabric `tcp;ofi_rxm` (manual progress). On these, a target makes
  progress only while it is inside a library call. Every blocking routine
  (quiet, barrier, waits) drives progress while it waits, so programs that
  synchronize through the library work. A target that computes without
  calling the library, however, stalls a peer's `shmem_quiet` until its
  next call, and it never sees data that arrives while it spins on a plain
  load.
- **The opt-in progress thread makes the no-offload case conformant.**
  Build with `--features progress-thread` (UCX transport only for now).
  Each PE gets a background thread that progresses the UCX worker every
  `OPENSHMEM_RS_PROGRESS_INTERVAL_US` microseconds (default 100; `0` spins
  with `yield`). `OPENSHMEM_RS_PROGRESS_THREAD=0` switches the thread off
  at runtime in such a build.
- **The progress thread is not the default** because the UCX worker then
  runs in `ThreadMode::Serialized` behind a mutex: every RMA/AMO/quiet
  takes that lock, and the thread contends for it. The default build keeps
  the lock-free single-thread hot path. In practice, production systems
  have offload and programs synchronize through the library, so this
  option is for the rare case that needs it.
- **libfabric:** `progress-thread` + `libfabric` is a compile error for
  now. libfabric-rs does not yet expose the FI_THREAD_SAFE threading hint
  or a thread-safe progress handle.

`tools/progress_matrix.sh` demonstrates all of the above with
`tests-c/passive_progress.c`. In that test PE 0 spins on a local flag with
no library calls while its peers put data and quiet.

## Build

```sh
cargo build -p openshmem-c --release                 # UCX transport (default)
cargo build -p openshmem-c --release \
    --no-default-features --features libfabric       # libfabric transport
```

The transport is a compile-time choice, the same option the core crate
offers. Pick exactly one. For the opt-in passive-progress thread, add
`--features progress-thread` (UCX only; see *Conformance and progress*).

## Compile and run a C program

```sh
openshmem-c/bin/oshcc -O2 -o ring openshmem-c/examples/ring_putmem.c
openshmem-c/bin/oshrun -np 4 ./ring
```

- `oshcc` wraps `cc` and adds `-I include`, `-L <libdir> -lopenshmem` and
  an rpath. The libdir defaults to the workspace `target/release`, falling
  back to `target/debug`. Override with `OSHMEM_INCDIR`, `OSHMEM_LIBDIR`
  and `OSHCC_CC`.
- `oshrun` passes its arguments through to PRRTE's `prterun`, which
  provides the PMIx bootstrap. Override the launcher with
  `OSHRUN_LAUNCHER`.
- Runtime libraries (UCX or libfabric, and the PRRTE build's libpmix) must
  be resolvable. On Beast, put the PRRTE lib dir first in
  `LD_LIBRARY_PATH`.

## The header is generated from the specification

`spec/shmem13-api.json` is the v1.3 inventory: 226 linkable C routines and
16 C11 type-generic interfaces. It was extracted by
`tools/extract_spec.py` from the specification's own LaTeX synopses
(openshmem-org/specification tag `v1.3`, commit 74902a8). The extractor
expands `<TYPENAME>` and `<SIZE>` from the spec's type tables.

`tools/gen_header.py` renders `include/shmem.h` from that inventory. The
generated header contains:

- every prototype in the inventory,
- the library constants, the `SHMEM_CMP_*` constants and the deprecated
  `_SHMEM_*` spellings,
- `extern "C"` guards and C++ `std::complex` mapping for the complex
  reductions,
- the C11 `_Generic` interfaces.

CI runs `gen_header.py --check`, so a hand edit of the header fails the
build. The header declares the **whole** 1.3 surface. A routine that is not
implemented yet causes a link error, never a silent stub.

## Symbol audit

```sh
python3 openshmem-c/tools/symbol_audit.py target/release/libopenshmem.so
# 19/226 implemented (v1.3)
```

The audit fails on any of these:

- a spec routine that is missing and not listed in
  `spec/expected-missing.txt` (a regression),
- a listed routine that is actually exported (the list is stale; delete
  the line in the change that implements the routine),
- a non-spec `shmem_*` export (extensions belong in `shmemx.h` with the
  `shmemx_` prefix).

## Semantics notes

- **Errors.** 1.3 routines have no error returns, apart from the NULL
  returned by the allocation routines. A core error therefore prints
  `openshmem: <routine>: <error>` and terminates the job with
  `shmem_global_exit(1)` semantics.
- **Implicit finalize.** `shmem_init` registers an `atexit` handler that
  finalizes if the program never calls `shmem_finalize`, as the 1.3 notes
  require. The handler is skipped during a `shmem_global_exit` — this
  PE's or a peer's (the exit-event handler sets the same flag).
- **Symmetric objects.** Phase 0 handles symmetric **heap** objects only.
  Static and global C data, which 1.3 also makes symmetric, comes with the
  core address resolver (#53).
- **`shmem_barrier_all`** currently runs quiet, then a non-blocking PMIx
  fence over the whole job while the waiting thread keeps driving
  transport progress, so peers' RMA into this PE still completes. This is the transport-independent interim barrier.
  The native collectives engine (#56) will replace it.
- **`shmem_finalize`** is collective: it completes this PE's pending
  communication (a progress-aware barrier runs while every PE's worker
  still serves its peers), then closes endpoints, waits on a
  non-blocking PMIx fence for every PE to finish closing, and only then
  releases resources.
- **`shmem_global_exit`** notifies every PE first (a PMIx event whose
  handler on each PE exits cleanly with the caller's status — stdio
  flushed, `atexit` handlers run), then falls back to the runtime's
  abort path for any PE the event did not reach.
- **Threading.** 1.3 has no thread-support API. The core's
  SHMEM_THREAD_SINGLE contract applies: all calls on one thread per PE.

## Environment variables

The four 1.3 variables (§Environment Variables) are implemented in the
core crate, so the Rust and C surfaces read them identically:

| Variable | Value | Effect |
|---|---|---|
| `SMA_SYMMETRIC_SIZE` | non-negative integer | symmetric heap size in bytes (default 64 MiB = 67108864) |
| `SMA_VERSION` | any | PE 0 prints the library version line to stdout at `shmem_init` |
| `SMA_INFO` | any | PE 0 prints help text about these variables to stdout at `shmem_init` |
| `SMA_DEBUG` | any | every PE prints init/finalize trace lines (`openshmem[debug] pe <n>: ...`) to stderr |

- "Any" means *set*: an empty value enables `SMA_VERSION`, `SMA_INFO` and
  `SMA_DEBUG`; only unsetting disables them. They print once per process.
- `SMA_SYMMETRIC_SIZE` is a decimal byte count. **Extension:** a single
  `K`, `M` or `G` suffix (case-insensitive) multiplies it by 2^10, 2^20 or
  2^30. The capacity is the value rounded up to the heap's 16-byte
  allocation unit, and a value below 16 (including `0`) gives the
  16-byte minimum heap.
- **`SHMEM_SYMMETRIC_SIZE`** (the 1.4 name) is accepted as an alias with
  the same syntax. It is read only when `SMA_SYMMETRIC_SIZE` is unset.
  When both are set, `SMA_SYMMETRIC_SIZE` wins and the alias is not
  parsed at all.
- A malformed value (empty, signed, fractional, any other suffix), an
  overflowing one (above the largest heap size, `isize::MAX` rounded
  down to 16 bytes, or a suffix product that overflows),
  or a non-UTF-8 value of the variable in effect is a fatal `shmem_init`
  error that names the variable, for example
  `openshmem: shmem_init: usage error: SMA_SYMMETRIC_SIZE is not a
  non-negative integer byte count (optional K/M/G suffix)`. There is no
  fallback to the default. The value is checked before PMIx is contacted,
  so every PE fails on its own and none waits for a peer. Under its
  default policy prterun terminates the job when the first PE exits
  non-zero, so a slower PE may be killed before it prints the message.
- A value that parses but is larger than the host can provide fails at
  heap registration. For the UCX-allocated heap that is a UCX error. For
  the private heap, a failed allocation aborts the process (or the
  kernel's OOM killer ends it while the heap is zeroed).
- Every PE must use the same size. The bootstrap exchange checks this and
  fails `shmem_init` on a mismatch.

`tools/sma_env_check.sh [np ...]` (default `2 3`) runs
`tests-c/sma_symmetric_size.c` under each configuration: sizes, the
suffix, rounding, precedence, the alias, the default, the abort cases
(it checks every rank's exit status and stderr), and the three
informational variables.

## Local DVM smoke

```sh
export LD_LIBRARY_PATH=$HOME/projects/prrte/scratch/install/lib:$HOME/.local/ucx/lib
export OSHRUN_LAUNCHER=$HOME/projects/prrte/scratch/install/bin/prterun
openshmem-c/tools/dvm_smoke.sh 2 3 4
```

The smoke script builds and runs every example at np 2, 3 and 4 and checks:

- every example except `global_exit` exits with rc 0 (including
  `finalize_put`, which drives a put issued with no quiet or barrier of
  its own into `shmem_finalize` and asserts the whole job finalizes
  cleanly — no hang, no teardown noise),
- `global_exit` terminates the whole job with exactly status 3 (no hang),
  with every PE's buffered stdout flushed — the exit-event handler ran on
  each PE — and no teardown noise,
- the runs produce zero teardown-noise lines (including the endpoint
  close-drain timeout).
