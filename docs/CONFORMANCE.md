# OpenSHMEM 1.4 conformance

## Statement

**`libopenshmem` (the `openshmem-c` workspace member of openshmem-rs) conforms
to the OpenSHMEM 1.4 specification with respect to the C language**, under the
configurations and conditions listed below.

Specification reference: openshmem-org/specification tag `v1.4`, commit
`bc79f9a`. This claim supersedes the earlier OpenSHMEM 1.3 claim (decision
D6 of the 1.4 phase, #126). The 1.3 suites still run in the same matrix,
because 1.3 is a subset of the 1.4 surface, and they still pass (see
[Evidence](#evidence)). The 1.3 runs of record stay in `docs/conformance/`.

No Fortran or C++ bindings are provided, so this is a C-language claim only.
OpenSHMEM 1.4 §Language Bindings and Conformance
(`content/language_bindings_and_conformance.tex` at `bc79f9a`) permits exactly
this. The quote is that file's text with the specification's macros expanded
to their short forms (`\Cstd` expands to "ISO C", so the sentence reads
"ISO C and Fortran 90"; `\Fortran[90]` is Fortran 90;
`\shmemprefix` is `SHMEM_`; `\shmemprefixC` is `_SHMEM_`; `\ac{API}` /
`\acp{API}` are API / APIs; the `Section~\ref{...}` is left unexpanded):

> OpenSHMEM provides ISO C and Fortran 90 language bindings. As of OpenSHMEM
> 1.4, the Fortran API is deprecated. For rationale and considerations of
> future Fortran use of OpenSHMEM, see Section \ref{subsec:deprecate-fortran}.
>
> Any implementation that provides both C and Fortran bindings can claim
> conformance to the specification. Alternatively, an implementation may
> claim conformance only with respect to one of those languages. For
> example, an implementation that provides only a C interface may claim to
> conform to the OpenSHMEM specification with respect to the C language, but
> not to Fortran, and should make this clear in its documentation. The
> OpenSHMEM header files `shmem.h` for C and `shmem.fh` for Fortran must
> contain only the interfaces and constant names defined in this
> specification.
>
> OpenSHMEM APIs can be implemented as either routines or macros. However,
> implementing the interfaces using macros is strongly discouraged as this
> could severely limit the use of external profiling tools and high-level
> compiler optimizations. An OpenSHMEM program should avoid defining routine
> names, variables, or identifiers with the prefix `SHMEM_` (for C and
> Fortran), `_SHMEM_` (for C) or with OpenSHMEM API names.
>
> All OpenSHMEM extension APIs that are not part of this specification must
> be defined in the `shmemx.h` and `shmemx.fh` include files for C and
> Fortran language bindings, respectively. These header files must exist,
> even if no extensions are provided. Any extensions shall use the `shmemx_`
> prefix for all routine, variable, and constant names.

In short, the claim states:

- **C only.** No Fortran (1.4 deprecates the Fortran API) and no C++. The
  header still compiles as C++11 and later with the C11 generics absent
  (`tools/header_matrix.py`), but the SOS `cxx_test_*` programs are not run
  and C++ is not claimed (decision D4).
- **Thread levels.** `shmem_init` provides `SHMEM_THREAD_FUNNELED`.
  `shmem_init_thread(SHMEM_THREAD_SERIALIZED)` provides
  `SHMEM_THREAD_SERIALIZED`. `shmem_init_thread(SHMEM_THREAD_MULTIPLE)`
  provides `SHMEM_THREAD_MULTIPLE` on the M1 and M3 configurations below,
  that is, when the transport grants it (UCX built `--enable-mt`; libfabric
  `FI_THREAD_SAFE`). Elsewhere it returns 0 and reports the lower level it
  provided through `*provided`, as §shmem_init_thread allows. The details
  are under **Threading** below.
- **Deprecated names.** Every routine 1.4 deprecates (49 of the 901) is
  still declared and exported, and each is declared `SHMEM_DEPRECATED`
  (`__attribute__((deprecated))`, or `[[deprecated]]` in C23 and C++14).
  A program that defines `SHMEM_NO_DEPRECATION_WARNINGS` before
  `#include <shmem.h>` gets no attribute; the specification-example and SOS
  harnesses define it. The 16 `_SHMEM_*` constant spellings are plain macro
  aliases of the current names and carry no attribute (an object-like macro
  cannot), so they do not warn.
- **Headers.** `shmem.h` and `shmemx.h` are provided, and so are
  `<mpp/shmem.h>` and `<mpp/shmemx.h>` (the deprecated `mpp` header
  directory, which only includes them). The Fortran `shmem.fh`, `shmemx.fh`
  and `mpp/*.fh` are not provided.
- **One host.** The evidence is from one host; multi-node runs and RDMA NIC
  transports are not measured (UCX `rc`/`dc`, libfabric CXI and verbs are
  expected to behave like the measured configurations, not claimed).
- `SHMEM_MAJOR_VERSION` / `SHMEM_MINOR_VERSION` are 1 / 4, and
  `shmem_info_get_version` returns 1, 4 (checked by the unit test
  `version_tests` in `openshmem-c/src/lib.rs` and by `tools/header_matrix.py`;
  `examples/hello.c` checks at run time that the routine agrees with the
  macros).

The Rust crate's own API (`openshmem::...`) is an OpenSHMEM-style Rust
interface and is **not** part of this claim (see
[Not part of the 1.4 claim](#not-part-of-the-14-claim)).

## Configurations

| id | build | transport | status |
|---|---|---|---|
| **C1** | default (`cargo build -p openshmem-c --release`) | UCX, default transport selection with `UCX_TLS` unset: on one host UCX selects its shared-memory transports (`sysv`/`posix`, with `cma` as the RMA lane) | **conformant** (claim) |
| **C2** | `--features progress-thread` | UCX, `UCX_TLS=tcp,self` (no one-sided offload) | **conformant** (claim) |
| **C3** | `--no-default-features --features libfabric,progress-thread` | libfabric, `FI_PROVIDER='tcp;ofi_rxm'` (no one-sided offload; the provider grants `FI_PROGRESS_MANUAL`, and the library's progress thread serves peers); `OPENSHMEM_RS_FI_PROGRESS` and `OPENSHMEM_RS_PROGRESS_THREAD` unset | **conformant** (claim) |
| **C4** | `--no-default-features --features libfabric` | libfabric, `FI_PROVIDER='tcp;ofi_rxm'`, `OPENSHMEM_RS_FI_PROGRESS=auto` (the provider's own progress, `FI_PROGRESS_AUTO`, verified by an init self-test) | **conformant** (claim) |
| **M1** | the C2 library | UCX 1.20.1 built `--enable-mt` (its `libucp` first on `LD_LIBRARY_PATH`), `UCX_TLS=tcp,self`, programs that call `shmem_init_thread(SHMEM_THREAD_MULTIPLE)` | **conformant at MULTIPLE** (claim) |
| **M3** | the C3 library | libfabric, `FI_PROVIDER='tcp;ofi_rxm'` (an `FI_THREAD_SAFE` grant), programs that call `shmem_init_thread(SHMEM_THREAD_MULTIPLE)` | **conformant at MULTIPLE** (claim) |
| N1 | default | UCX, `UCX_TLS=tcp,self` | **not conformant**: recorded, never gated |
| N2 | `--no-default-features --features libfabric` | libfabric, `FI_PROVIDER='tcp;ofi_rxm'`, `OPENSHMEM_RS_FI_PROGRESS` unset (manual progress, the default) | **not conformant**: recorded, never gated |

M1 and M3 use the same `libopenshmem.so` as C2 and C3 (decision D5: one
binary, the thread level is chosen at init, not at build time). Their
`thread_level` suite also checks that `shmem_init` on that library still
provides FUNNELED.

Why N1 and N2 are not conformant: OpenSHMEM 1.4 §Execution Model, *Progress
of OpenSHMEM Operations*, requires that a PE's operations complete even while
the target PE computes without calling the library ("One-sided OpenSHMEM
communication calls involving that PE should progress regardless of when
that PE next engages in an OpenSHMEM call"; 1.3 has the same requirement).
Without one-sided offload, the default build serves its peers only from
inside library calls: on UCX `tcp` and, with manual progress (the libfabric
default, #59), on libfabric `tcp;ofi_rxm`. N1 and N2 pass every suite below,
because none of those programs computes outside the library while a peer
waits on it. The passive-progress matrix (row P) is the evidence that they
fail §Progress: its default-build `UCX_TLS=tcp,self` row (N1) and its
default-build libfabric `tcp;ofi_rxm` row (N2) must **fail** with the test's
designed no-progress status, and they do. What makes the no-offload case
conformant is the opt-in progress thread (C2 on UCX, C3 on libfabric) or, on
libfabric, the verified provider progress of `OPENSHMEM_RS_FI_PROGRESS=auto`
(C4). M1 and M3 keep the progress thread on for the same reason. Details:
[`openshmem-c/README.md` → Conformance and progress](../openshmem-c/README.md#conformance-and-progress-read-this).

Conditions of the libfabric configurations, as checked at `shmem_init` and
as the run measured them:

- `shmem_quiet` is remote completion: `FI_DELIVERY_COMPLETE` when the
  provider grants it (`tcp;ofi_rxm` does), else a read-fence fallback, else
  `shmem_init` fails. Every PE of every C3, C4 and N2 launch of the run's
  `init_mode` suite reports `quiet = FI_DELIVERY_COMPLETE`, so the claim
  covers that mode (the read-fence fallback is not measured here).
- C3: the progress thread needs an `FI_THREAD_SAFE` domain (`tcp;ofi_rxm`
  grants it); without the grant `shmem_init` fails. Every PE of the C3
  `init_mode` launches reports data progress `Manual` and `progress thread
  started` (PE 0's recorded line: `interval 100µs`, the default).
- C4: `auto` requires the granted data progress to be `FI_PROGRESS_AUTO`
  and then a loopback write into the PE's own heap to land within 200 ms
  with no libfabric call; otherwise `shmem_init` fails. Every PE of the C4
  `init_mode` launches reports data progress `Auto` and `FI_PROGRESS_AUTO
  verified`, and no progress thread (C4 is the default build).
- N2: every PE of the N2 `init_mode` launches reports data progress
  `Manual`, with neither line.

Each run records which mode init actually selected: the `init_mode` suite
runs `examples/hello.c` with `SMA_DEBUG=1` at np 2, 3 and 4. The suite
fails unless every PE's init lines show that configuration's mode (a gated
failure for C3 and C4), and PE 0's lines at np 2 are copied into the run's
metadata table (`init_mode_C3`, `init_mode_C4`, `init_mode_N2`).

Conditions of the MULTIPLE configurations, as the run measured them:

- M1: the C2 library must resolve `libucp` to the `--enable-mt` UCX
  (`MT_UCX_PREFIX`, default `~/.local/ucx-mt`); the run checks that and
  records its `ucx_info` version, `ENABLE_MT 1` and configure flags in the
  metadata (`ucx_M1`). On a UCX built without `--enable-mt`, UCX grants the
  worker `ThreadMode::Single` for a Multi request and the library provides
  SERIALIZED: such a host is not an M1 host, and the run records the M1
  rows as NOTRUN, which fails the run.
- M3: `tcp;ofi_rxm` grants `FI_THREAD_SAFE`, so the library builds the
  default context and every context on libfabric-rs's `SafeDomain` handles.
- In both, every PE of every `thread_level` launch prints `provided=3` for
  `init_thread(MULTIPLE)` and `provided=1` for `shmem_init`, and its debug
  lines name the provided and requested levels and the started progress
  thread.
- The OpenMP programs run with `OMP_NUM_THREADS` unset (libgomp's default:
  one thread per online CPU, 16 on this host); the metadata records it.

### What the evidence does and does not cover

- **One host only.** Every run below is on one 16-CPU x86_64 host (Beast)
  under PRRTE. Multi-node runs and RDMA NIC transports are not part of this
  evidence: UCX `rc`/`dc`, and libfabric CXI, verbs or any provider other
  than `tcp;ofi_rxm`. Those with hardware one-sided offload are expected to
  behave like C1, and libfabric providers that grant what C3, C4 or M3
  check are expected to behave like them. That is expected, not claimed:
  none of it is measured here.
- **MULTIPLE is measured on no-offload transports with the progress thread
  on.** M1 is UCX `tcp,self` and M3 is libfabric `tcp;ofi_rxm`. MULTIPLE on
  UCX shared memory with an `--enable-mt` UCX, on the C4 build, or with the
  progress thread off is not a measured configuration.
- **Toolchain of record:** PRRTE 4.1.0, OpenPMIx 6.1.0, UCX 1.20.1 (and the
  `--enable-mt` UCX 1.20.1 build for M1), libfabric 1.22.0, rustc 1.96.0,
  gcc 14.2.0, Linux x86_64. The run's metadata table records the PRRTE, gcc,
  rustc and libfabric (`fi_info --version`) versions, M1's UCX version and
  build flags, and the library paths. The OpenPMIx version and C1-C2's UCX
  version were read from the libraries those paths resolve to (`pmix_info`,
  `ucx_info -v`).

## Evidence

The evidence run of record is
[`docs/conformance/7c807172790133f9a3afc58792f2dfd554b65e64.md`](conformance/7c807172790133f9a3afc58792f2dfd554b65e64.md)
(machine-readable: `.tsv`, `.json` next to it, 6880 rows). It was
produced by `openshmem-c/tools/conformance_run.sh` at `7c80717`, from a
clean checkout of that commit, so the label names exactly the code that
ran. That commit's tree has the version macros at 1 / 4, gates M1 and M3,
and clears `OPENSHMEM_RS_FI_PROGRESS` on the `ctx_rma` scope row (C4
exports `=auto` for the whole configuration; provider progress would
otherwise complete the put before the stalled target, and the row refuses
to pass). The parent `7d070f6` is the version-macro and matrix commit.
The results commit on top of `7c80717` adds only `docs/conformance/`; the
docs commit on top of that changes `docs/`, `README.md`,
`openshmem-c/README.md` and `CHANGELOG.md`.
Every gated row is OK, and the report's "Tests that did not pass" section is
empty. Earlier runs of record stay in `docs/conformance/` (the 1.3 claim:
[`6a4f0ff`](conformance/6a4f0ff940b6e2f95ae956bbb6aeb23bcbca8bec.md)).

| suite | C1 | C2 | C3 | C4 | N1 | N2 |
|---|---|---|---|---|---|---|
| symbol audit (`tools/symbol_audit.py`) | 901/901, handles 1/1, v1.3 baseline 226/226 | same | same | same | same | same |
| 1.3 specification `example_code` (`tools/spec_examples.sh`), np 2 3 4 | 25/26 pass, 1 ignored | same | same | same | same | same |
| 1.4 specification `example_code` (`SPEC_VERSION=1.4`), np 2 3 4 | 29/30 pass, 1 deferred | same | same | same | same | same |
| SOS v1.3.5 `test/unit`, np 2 3 4 | 66/66 in scope | same | same | same | same | same |
| SOS v1.4.5 `test/unit` (`SOS_SUITE=unit145`), np 2 3 4 | 82/82 in scope | same | same | same | same | same |
| SOS v1.4.5 `test/spec-example` | 1/1 in scope, 15 out | same | same | same | same | same |
| `openshmem-c/examples` (`tools/dvm_smoke.sh`), np 2 3 4 | 72/72 | 72/72 | 75/75 | 75/75 | 72/72 | 75/75 |
| libfabric init mode (`examples/hello.c`, `SMA_DEBUG=1`) | — | — | 1/1 | 1/1 | — | 1/1 |
| SERIALIZED smoke (`query_thread` `serialized`; recorded, not gated) | 1/1 | — | 1/1 | — | — | — |

| suite | M1 | M3 |
|---|---|---|
| thread level (`query_thread` `init` + `multiple`, `SMA_DEBUG=1`) | 2/2 (`shmem_init` provides 1, `init_thread(MULTIPLE)` provides 3) | 2/2, the same |
| 1.4 `shmem_ctx.c` (`THREAD_LEVEL=MULTIPLE`, OpenMP), np 2 3 4 | 1/1 selected, pass | 1/1 selected, pass |
| SOS v1.4.5 needs-multiple (`SOS_SUITE=multiple145`), np 2 3 4 | 8/8 | 8/8 |

Some programs only run at some PE counts, the same in every configuration:
the 1.3 and 1.4 specification examples `shmem_barrier_example` (even np
only), `shmem_fence_example` and `shmem_quiet_example` (np 3 or more), and
the 1.4 example `shmem_sync_example` (even np only); and the SOS tests
`micro_unit_shmem` and `strided_put` (np 2 only, in both the v1.3.5 and
the v1.4.5 unit suites). Each of them passed at every np it runs at.

Two rows outside the matrix, both OK:

- **H**: `tools/sos_tests_negative.sh`, 19/19 checks. The SOS harness's
  refusal and verdict rules hold: a tampered, missing or unlisted test fails
  the run instead of being skipped.
- **P**: `tools/progress_matrix.sh` with its UCX and libfabric rows, at
  np 2 3 4: 11/11 rows (33/33 launches) match their expected verdicts. P builds its own
  four libraries, with the same features as the configurations' builds.
  - UCX: the default build passes on the default transport selection and
    FAILs, as designed (rc 2, no passive progress), on `UCX_TLS=tcp,self`
    (N1's evidence); the `progress-thread` build passes on both, and FAILs
    as designed on `UCX_TLS=tcp,self` with the thread switched off at
    runtime (`OPENSHMEM_RS_PROGRESS_THREAD=0`).
  - libfabric `tcp;ofi_rxm`: the default build FAILs as designed (N2's
    evidence); the default build with `OPENSHMEM_RS_FI_PROGRESS=auto` (C4)
    and the `progress-thread` build (C3) pass; the `progress-thread` build
    with the thread switched off at runtime FAILs as designed.
  - `tests-c/remote_completion.c` (targets that make no library call find a
    put in their memory once the writer's `shmem_quiet` has returned)
    passes under C4's `auto` and C3's progress thread.

Every binary of the matrix suites (C1-C4, N1, N2, M1, M3, `init_mode` and
`thread_level` included) and of H is also checked to link against that
configuration's `libopenshmem.so` (RUNPATH plus `ldd` resolution), and each
of the four libraries they use is checked to be the build it claims to be.
P is not: `progress_matrix.sh` builds and links its own libraries, so its
row records no linkage (`-`).

Recorded and not gated: N1, N2 (every suite OK in this run, see the table),
and the `serialized` suite of C1 and C3: `tests-c/query_thread.c` with
`init_thread(SERIALIZED)` at np 2 3 4, where every PE reports
`provided=2` and `shmem_query_thread` agrees (1/1 pass on C1 and on C3).

### Ignored, deferred and out-of-scope tests

Nothing is expected to fail: every `spec/expected-fail-*.txt` list
(`expected-fail-examples.txt`, `expected-fail-examples14.txt`,
`expected-fail-sos.txt`, `expected-fail-sos145.txt`,
`expected-fail-sos-spec-example.txt`, `expected-fail-sos-multiple145.txt`)
is empty, and so is `spec/expected-missing.txt`. The tools reject a stale
entry.

**1.4 specification examples: 1 deferred in the FUNNELED configurations.**
`shmem_ctx` calls `shmem_init_thread(SHMEM_THREAD_MULTIPLE)` and
`shmem_global_exit(1)` when MULTIPLE is not provided, so the FUNNELED runs
verify its sha256 but neither build nor run it (`deferred`). M1 and M3 run
it (`spec_ctx`, built with `-fopenmp`). `spec/ignored-examples14.txt` is
empty.

**1.3 specification examples: 1 ignored** (`spec/ignored-examples.txt`):
`shmem_add_example` assigns `old = shmem_add(...)`, but §shmem_add returns
`void`, so no conforming library can compile it (1.4 replaces it with
`shmem_atomic_add_example`, which passes).

**SOS v1.4.5 `test/unit`: 36 of 118 files outside the `unit145` suite**
(`spec/sos145-scope.txt`, each with its reason; `tools/sos145_scope_check.py`
re-derives every class from the source):

- 8 needs-multiple files, 7 programs (`mt_a2a`, `mt_contention`,
  `mt_lock_test` with its second source `mt_lock.c`, `mt_membar`,
  `threading`, `thread_wait`, `web`): they run in M1 and M3 (`sos_multiple145`, with
  `spec-example/shmem_ctx.c`), not in the FUNNELED suite.
- 16 C++ and 4 Fortran files: no C++ or Fortran claim.
- 5 programs that need `shmemx` extensions (`bcast_flood`, `bigget`,
  `bigput`, `lfinc`, `spam`).
- `asym_alloc`: asymmetric `shmem_malloc` sizes, which v1.4 §shmem_malloc
  does not allow (non-conforming usage).
- 2 files that are not tests: `Makefile.am` and `mt_lock.h`.

**SOS v1.4.5 `test/spec-example`: 1 of 16 in the FUNNELED suite**
(`tools/sos_spec_example.tsv`): `shmem_ctx_pipelined_reduce`.
`shmem_ctx` needs MULTIPLE and runs in `sos_multiple145`. The 13 `shmemx_*`
programs use 1.5 features through `shmemx` (teams, pointwise test/wait), and
`Makefile.am` is not a test.

**SOS v1.3.5 `test/unit`: 25 of 91 files out of scope**
(`tools/sos_tests.tsv`, the 1.3 selection, unchanged): 4 Fortran and 9 C++
tests; 5 `shmemx_wtime` users; `atomic_bitwise` and `mt_a2a` (1.4
features, covered here by their v1.4.5 versions in `sos_unit145` and
`sos_multiple145`), `pcontrol` (1.5), `shmem_ct` (a Portals4-only
extension), `asym_alloc` (non-conforming); `Makefile.am` and
`pthread_barrier.h`.

## Implementation-defined behaviour and documented limits

None of these is a deviation from 1.4. They are the choices the specification
leaves to the implementation, plus the limits a C-language claim must
document. Each is specified in full in
[`openshmem-c/README.md` → Semantics notes](../openshmem-c/README.md#semantics-notes):

- **Errors.** Most routines have no error returns. A library failure prints
  one `openshmem: <routine>: <error>` line and terminates the job with
  `shmem_global_exit(1)`. The two 1.4 routines that return an error code do
  so instead: `shmem_init_thread` (nonzero when init fails) and
  `shmem_ctx_create` (nonzero, and the library stays usable, as
  §shmem_ctx_create requires; `shmem_ctx_destroy(SHMEM_CTX_DEFAULT)` and a
  destroyed or malformed handle are fatal usage errors).
- **Symmetric data objects** are the symmetric heap plus the main
  executable's global and static data. Data in shared libraries (DSOs) is
  not symmetric, and the data-segment correspondence holds between PEs that
  run the same executable.
- **`shmem_global_exit`** notifies every PE with a PMIx event. Each PE that
  receives it exits normally with the given status, after flushing its
  stdio. `PMIx_Abort` then terminates any PE the event did not reach (for
  example, one that never called `shmem_init`). The calling PE waits a
  bounded window (`OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS`,
  default 1000 ms) so that the survivors on a transport without offload leave
  quietly (#114).
- **Threading.** `shmem_init` provides FUNNELED: other threads may exist,
  and only the init thread calls the library; that path's UCX worker is
  `ThreadMode::Single` with no lock (decision D1). `shmem_init_thread`
  provides the level the transport's grant supports, and reports it through
  `*provided` and `shmem_query_thread`:
  - SINGLE and FUNNELED: provided as requested, on `shmem_init`'s
    lock-free path.
  - SERIALIZED: UCX, a Serialized worker; libfabric, a `FI_THREAD_DOMAIN`
    or `FI_THREAD_SAFE` domain (`tcp;ofi_rxm` grants SAFE). Without such a
    grant it provides FUNNELED, without failing init. At SERIALIZED another
    thread may call, not concurrently.
  - MULTIPLE: UCX, when UCX grants the worker `ThreadMode::Multi`, which
    needs a UCX built with `--enable-mt` (#150; the default context is then
    a ucx-rs `MultiWorker`, shareable contexts get `MultiWorker`s of their
    own, and PRIVATE contexts stay `ThreadMode::Single` on their creator
    thread); libfabric, on a granted `FI_THREAD_SAFE` domain (#151): the
    default context and every context are built on libfabric-rs's
    `SafeDomain` handles. Neither takes a crate lock. Otherwise (a non-MT
    UCX, any other libfabric grant) it provides the SERIALIZED-or-FUNNELED
    answer above.

  A blocking call on any context also drives one progress round on the
  default context. The opt-in progress thread is internal and does not
  raise the advertised level.
- **Communication contexts.** `shmem_ctx_create` fails (nonzero) for
  unknown option bits, when all 255 non-default slots are in use, or when
  the transport cannot create the context's worker or endpoint. Both
  transports reach the 255-slot table (#176, #177); on `tcp;ofi_rxm` each
  context endpoint takes about 135 MB of receive buffers per PE at rxm's
  defaults, so a program with many contexts there should lower
  `FI_OFI_RXM_MSG_RX_SIZE` (the library does not set it). A non-fetching AMO or an
  nbi operation on a created context completes at `shmem_ctx_quiet` on that
  context; `shmem_quiet` and the barriers complete the default context only.
- **Header contents.** `shmem.h` contains only names defined by the
  specification, apart from a reviewed set of implementation macros: its
  include guard `OPENSHMEM_RS_SHMEM_H`, the deprecation attribute macro
  `SHMEM_DEPRECATED` (with the `SHMEM_NO_DEPRECATION_WARNINGS` opt-out it
  tests) and, in C11 and later, `_OSHRS_C11_FIRST`, the argument splitter
  of the context-arity generics. It declares the whole 1.4 surface (901
  routines, 32 generics, the `SHMEM_CTX_DEFAULT` handle), and the library
  exports every routine and the handle. This is checked by
  `tools/header_namespace.py`, which allowlists exactly those macros, and by
  `tools/symbol_audit.py`. `shmemx.h` exists and declares no extensions.
- **Environment.** The four variables are read under their 1.4 names
  (`SHMEM_VERSION`, `SHMEM_INFO`, `SHMEM_SYMMETRIC_SIZE`, `SHMEM_DEBUG`) and
  their deprecated `SMA_` names. When both spellings are set, the `SHMEM_`
  one wins, which is 1.4's rule.
- **Deprecated surface.** The cache-management routines are no-ops, as the
  specification allows. See the statement above for the deprecation
  attribute and the `_SHMEM_*` aliases.

## Not part of the 1.4 claim

- teams, `shmem_team_*` (1.5); put-with-signal, `shmem_put_signal*` (1.5);
  non-blocking AMOs (1.5); the pointwise `shmem_test_{all,any,some}[_vector]`
  and `shmem_wait_until_{all,any,some}[_vector]` routines (1.5);
- later additions such as sessions, scans and re-initialization (1.6);
- Fortran and C++ bindings.

None of these is declared in `shmem.h`.

The Rust crate (`openshmem`) is an OpenSHMEM-*style* library for Rust. It has
one job-wide team. Its public context API is `ctx::ctx_create` /
`ctx::ctx_destroy` and `rma::ctx_quiet` / `rma::ctx_fence` (#145), the
context RMA entries `rma::ctx_putmem` / `ctx_getmem_into` / `ctx_putmem_nbi`
/ `ctx_getmem_nbi` (#146), and one context AMO entry per operation,
`rma::ctx_atomic_*` (#147). `init` provides FUNNELED; `init_thread` and
`query_thread` follow the **Threading** bullet above. It makes no claim of
conformance to any OpenSHMEM version.

## Reproducing the run

```sh
export LD_LIBRARY_PATH=<PRRTE/OpenPMIx lib dir>:<UCX lib dir>   # PRRTE's lib dir FIRST
export PKG_CONFIG_PATH=<UCX>/lib/pkgconfig
export OSHRUN_LAUNCHER=<PRRTE>/bin/prterun
export FI_PREFIX=<libfabric 1.22 prefix>                       # C3, C4, N2, M3 and P's libfabric rows
export MT_UCX_PREFIX=<a UCX built --enable-mt>                 # M1 (default ~/.local/ucx-mt)
export SPEC_DIR=<openshmem-org/specification clone with v1.3 and v1.4>
openshmem-c/tools/conformance_run.sh                           # exit 0 = every gated row OK
```

It writes `docs/conformance/<sha>.{tsv,json,md}` for the checked-out commit,
and refuses to run on a dirty tree unless `ALLOW_DIRTY=1` is set, which labels
the results `<sha>-dirty`. `NPS`, `CONFIGS` and `SUITE_TIMEOUT` narrow or
bound the run (see the script's header); a narrowed run says so in its last
line, so it cannot be mistaken for a claim run. The run of record took
41 minutes of wall time on Beast (02:41:03Z to 03:22:02Z; the four
libraries were already built, so this is the suite time, not a cold
build). The SOS tarballs and the
specification examples are pinned. Before anything is built, every file's
sha256 must match the inspected per-test tables (`tools/sos_tests.tsv`,
`tools/sos_spec_example.tsv`, `spec/sos145-scope.txt`,
`tools/spec_examples.tsv`, `tools/spec_examples14.tsv`).

## Known open issues that do not affect the claim

- #125: a nested `exit()` race when the `shmem_global_exit` event arrives
  while the application thread is already inside `exit()`'s atexit
  finalize. No suite reaches it, and none of this run's launches showed it.
  The issue notes that multithreaded programs make it more reachable; it is
  an implementation defect on that teardown path, not a gap in the
  specified surface.
- #154: an intermittent np 4 hang of `tools/peer_failure_check.sh`'s
  kill row under UCX's default transport (failure injection: a peer
  process is killed). Behaviour after a PE is killed is outside the
  specification; that tool is not part of the matrix.
- OpenPMIx 6.1.0 server assertion (`pmix_server.c:3833`, `_mdxcbfunc`):
  occasionally reproducible when a job is torn down while peers sit in a PMIx
  fence (#93 mode 1). Since the native barrier (#75) no PE waits in a PMIx
  fence at exit. During the 1.4 phase, prterun aborted with this signature
  in about 2 of 30 `shmem_global_exit_example` launches at np 4 on a loaded
  host, on main and on candidate branches alike (#152's report). A matrix
  at `7d070f6` recorded one rc=134 at np 3 on C3 (np 2 and np 4 of that
  launch were rc=1). Relooping that same binary was 30/30 rc=1 at np 3 and
  10/10 rc=1 at np 2 and np 4. It did not occur in this run of record.
