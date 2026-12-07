# OpenSHMEM 1.3 conformance

## Statement

**`libopenshmem` (the `openshmem-c` workspace member of openshmem-rs) conforms
to the OpenSHMEM 1.3 specification with respect to the C language**, under the
configurations and conditions listed below.

No Fortran (or C++) bindings are provided, so this is a C-language claim only.
OpenSHMEM 1.3 §Language Bindings and Conformance permits exactly this:

> An implementation that provides e.g. only a C interface may claim to conform
> to the OpenSHMEM specification with respect to the C language, but not to
> Fortran, and should make this clear in its documentation.

Specification reference: openshmem-org/specification tag `v1.3`, commit
`74902a8`. The Rust crate's own API (`openshmem::...`) is an OpenSHMEM-style
Rust interface and is **not** part of this claim (see
[Not part of a 1.3 claim](#not-part-of-a-13-claim)).

## Configurations

| id | build | transport | status |
|---|---|---|---|
| **C1** | default (`cargo build -p openshmem-c --release`) | UCX, default transport selection with `UCX_TLS` unset: on one host UCX selects its shared-memory transports (`sysv`/`posix`, with `cma` as the RMA lane) | **conformant** (claim) |
| **C2** | `--features progress-thread` | UCX, `UCX_TLS=tcp,self` (no one-sided offload) | **conformant** (claim) |
| N1 | default | UCX, `UCX_TLS=tcp,self` | **not conformant**: recorded, never gated |
| L1 | `--no-default-features --features libfabric` | libfabric, `FI_PROVIDER='tcp;ofi_rxm'` | outside the claim: build + smoke only |

Why N1 is not conformant: OpenSHMEM 1.3 §Execution Model, *Progress of
OpenSHMEM Operations*, requires that a PE's operations complete even while
the target PE computes without calling the library. Without one-sided
offload, the default build serves its peers only from inside library calls.
N1 passes every suite below, because none of those programs computes outside
the library while a peer waits on it. The passive-progress matrix (row P) is
the evidence that N1 fails §Progress: its default-build `tcp,self` row must
**fail** with the test's designed no-progress status, and it does. The opt-in
progress thread (C2) is what makes the no-offload case conformant. Details:
[`openshmem-c/README.md` → Conformance and progress](../openshmem-c/README.md#conformance-and-progress-read-this).

Why libfabric is outside the claim: when the claim was made, its
`shmem_quiet` was origin-side completion on `tcp;ofi_rxm`, not remote
completion, and there was no libfabric progress thread (#59). #59 has since
landed: `shmem_quiet` on libfabric is remote completion
(`FI_DELIVERY_COMPLETE`, or a read-fence fallback), and passive progress is
available through `OPENSHMEM_RS_FI_PROGRESS=auto` or the `progress-thread`
build. The claim above is unchanged; a libfabric claim configuration (with
its own evidence run) is a follow-up.

### What the evidence does and does not cover

- **One host only.** Every run below is on one 16-CPU x86_64 host (Beast)
  under PRRTE. Multi-node runs and RDMA NIC transports (UCX `rc`/`dc`, CXI)
  are not part of this evidence. They are expected to behave like C1
  (hardware one-sided offload), but that is not measured here.
- **Toolchain of record:** PRRTE 4.1.0, OpenPMIx 6.1.0, UCX 1.20.1,
  libfabric 1.22.0, rustc 1.96.0, gcc 14.2.0, Linux x86_64. The run's
  metadata table records the PRRTE, gcc and rustc versions and the library
  paths. The OpenPMIx, UCX and libfabric versions were read from the
  libraries those paths resolve to (`pmix_info`, `ucx_info -v`, `fi_info`).

## Evidence

The evidence run of record is
[`docs/conformance/9a8adbdf236fae5ba9900b3a77db6b00196dce7d.md`](conformance/9a8adbdf236fae5ba9900b3a77db6b00196dce7d.md)
(machine-readable: `.tsv`, `.json` next to it, 1498 rows). It was produced by
`openshmem-c/tools/conformance_run.sh` on `main` at `9a8adbd`, from a clean
tree (the label names exactly the code that ran). Every gated row is OK, and
the report's "Tests that did not pass" section is empty.

| suite | C1 | C2 | N1 | L1 |
|---|---|---|---|---|
| symbol audit vs the 226-routine v1.3 inventory (`tools/symbol_audit.py`) | 226/226 | 226/226 | 226/226 | — |
| 1.3 specification `example_code/`, unmodified (`tools/spec_examples.sh`), np 2 3 4 | 25/26 pass, 1 ignored | 25/26 pass, 1 ignored | 25/26 pass, 1 ignored | — |
| Sandia OpenSHMEM v1.3.5 `test/unit`, unmodified (`tools/sos_tests.sh`), np 2 3 4 | 66/66 in scope | 66/66 in scope | 66/66 in scope | — |
| Sandia OpenSHMEM v1.4.5 `test/spec-example` (`SOS_SUITE=spec-example`) | 0 in scope (16 out) | 0 in scope | 0 in scope | — |
| `openshmem-c/examples` (`tools/dvm_smoke.sh`), np 2 3 4 (L1: np 2 3) | 23/23 | 23/23 | 23/23 | 23/23 |

Two rows outside the matrix, both OK:

- **H**: `tools/sos_tests_negative.sh`, 17/17 checks. The SOS harness's
  refusal and verdict rules hold: a tampered, missing or unlisted test fails
  the run instead of being skipped.
- **P**: `tools/progress_matrix.sh`, 5/5 rows match their expected verdicts,
  including the designed FAIL of the default build on `tcp,self`.

Every binary in every suite is also checked to link against that
configuration's `libopenshmem.so` (RUNPATH plus `ldd` resolution). Each
library is checked to be the build it claims to be.

### Ignored and out-of-scope tests

Nothing is expected to fail: `spec/expected-fail-examples.txt`,
`spec/expected-fail-sos.txt` and `spec/expected-fail-sos-spec-example.txt`
are all empty. The tools reject a stale entry.

**Specification examples: 1 ignored** (`spec/ignored-examples.txt`):

- `shmem_add_example`: a bug in the specification's example. It assigns
  `old = shmem_add(...)`, but §shmem_add returns `void`, so no conforming
  library can compile it.

**SOS v1.3.5 `test/unit`: 25 of 91 files out of scope**
(`tools/sos_tests.tsv`, each with its reason):

- 4 Fortran tests and 9 C++ tests: no Fortran or C++ bindings.
- 5 tests use the `shmemx_wtime` extension (`bcast_flood`, `bigget`,
  `bigput`, `lfinc`, `spam`).
- 5 tests use features outside OpenSHMEM 1.3:
  - `atomic_bitwise`: bitwise AMOs (1.4)
  - `mt_a2a`: thread levels (1.4)
  - `pcontrol`: `shmem_pcontrol` (1.5)
  - `shmem_ct`: a Portals4-only counting-put extension
  - `asym_alloc`: asymmetric `shmem_malloc` sizes, undefined behaviour under §shmem_malloc
- 2 files are not tests: `Makefile.am`, and `pthread_barrier.h` (a helper header).

**SOS v1.4.5 `test/spec-example`: all 16 files out of scope**
(`tools/sos_spec_example.tsv`). None of them uses only the 1.3 API, so
**this suite contributes no 1.3 evidence**:

- 2 programs use communication contexts (1.4): `shmem_ctx`, which also uses
  `shmem_init_thread` (1.4), and `shmem_ctx_pipelined_reduce`, which also
  uses `shmem_sync_all` (1.4).
- 7 programs use `shmemx` teams (1.5): the `shmemx_team_*` files.
- 6 programs use the `shmemx` pointwise test/wait routines (1.5), plus
  `shmem_calloc` and `shmem_*_atomic_set` (1.4): `shmemx_test_{any,some}`
  and `shmemx_wait_until_{all,any,any_vector,some}`.
- 1 file is the automake script, `Makefile.am`.

 Each file was read in full and is pinned
by sha256. The suite stays in the matrix as a guard: if a future SOS pin adds
a 1.3-only program, the table check fails until that program is classified.

## Implementation-defined behaviour and documented limits

None of these is a deviation from 1.3. They are the choices the specification
leaves to the implementation, plus the limits a C-language claim must
document. Each is specified in full in
[`openshmem-c/README.md` → Semantics notes](../openshmem-c/README.md#semantics-notes):

- **Errors.** 1.3 routines have no error returns. A library failure prints
  one `openshmem: <routine>: <error>` line and terminates the job with
  `shmem_global_exit(1)`.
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
- **Threading.** 1.3 has no thread-support API. The C library assumes the
  1.3 model: one application thread calls OpenSHMEM. The opt-in progress
  thread is internal.
- **Header contents.** `shmem.h` contains only names defined by the 1.3
  specification, apart from its include guard `OPENSHMEM_RS_SHMEM_H`. This
  is checked by `tools/header_namespace.py`, which allowlists the guard. `shmemx.h` exists
  and declares no extensions.
- **Environment.** The four 1.3 variables (`SMA_VERSION`, `SMA_INFO`,
  `SMA_SYMMETRIC_SIZE`, `SMA_DEBUG`) are implemented. `SHMEM_SYMMETRIC_SIZE`
  (the 1.4 spelling) is accepted as an alias, read only when
  `SMA_SYMMETRIC_SIZE` is unset. When both are set, `SMA_SYMMETRIC_SIZE`
  wins, which is the reverse of 1.4's rule. That is fine for a 1.3 claim,
  since 1.3 defines only the `SMA_` name.
- **Deprecated 1.3 surface.** The cache-management routines are no-ops, as
  1.3 allows. The `_SHMEM_*` constant spellings equal their 1.3 names.

## Not part of a 1.3 claim

These are OpenSHMEM 1.4 and later features. They are not declared in
`shmem.h`, and the claim above neither requires nor includes them. (Similar
1.3 names are in the claim. For example, `shmem_test_lock` is a 1.3 routine,
one of the 226, and it is declared in `shmem.h`.)

- thread levels and `shmem_init_thread` / `shmem_query_thread` (1.4)
- communication contexts, `shmem_ctx_*` (1.4)
- `shmem_sync` / `shmem_sync_all`, `shmem_test`, `shmem_calloc`, the
  `shmem_atomic_*` names and bitwise AMOs (1.4)
- teams, `shmem_team_*` (1.5); put-with-signal, `shmem_put_signal*` (1.5);
  and the pointwise `shmem_test_{all,any,some}[_vector]` and
  `shmem_wait_until_{all,any,some}[_vector]` routines (1.5)
- later additions such as sessions and scans (1.6)

The Rust crate (`openshmem`) is an OpenSHMEM-*style* library for Rust. It has
one job-wide team, no contexts and no thread-level API, and it makes no claim
of conformance to any OpenSHMEM version. Any future 1.4+ work is tracked
separately (#32).

## Reproducing the run

```sh
export LD_LIBRARY_PATH=<PRRTE/OpenPMIx lib dir>:<UCX lib dir>   # PRRTE's lib dir FIRST
export PKG_CONFIG_PATH=<UCX>/lib/pkgconfig
export OSHRUN_LAUNCHER=<PRRTE>/bin/prterun
export FI_PREFIX=<libfabric 1.22 prefix>                       # L1 only
openshmem-c/tools/conformance_run.sh                           # exit 0 = every gated row OK
```

It writes `docs/conformance/<sha>.{tsv,json,md}` for the checked-out commit,
and refuses to run on a dirty tree unless `ALLOW_DIRTY=1` is set, which labels
the results `<sha>-dirty`. `NPS`, `LF_NPS`, `CONFIGS` and `SUITE_TIMEOUT`
narrow or bound the run (see the script's header). The SOS tarballs and the
specification examples are pinned. Before anything is built, every file's
sha256 must match the inspected per-test tables (`tools/sos_tests.tsv`,
`tools/sos_spec_example.tsv`, `tools/spec_examples.tsv`).

## Known open issues that do not affect the claim

- #117: deferral gaps and test tightening from the #114 review
  (non-blocking).
- #94: Wave A review follow-ups (documentation and tests).
- libfabric claim configuration: #59 (remote-completion quiet, provider
  auto progress, the progress thread on libfabric) has landed; libfabric
  stays outside the claim until a claim configuration for it is added.
- OpenPMIx 6.1.0 server assertion (`pmix_server.c:3833`, `_mdxcbfunc`):
  occasionally reproducible when a job is torn down while peers sit in a PMIx
  fence (#93 mode 1). Since the native barrier (#75) no PE waits in a PMIx
  fence at exit, and it has not occurred in any evidence run since.
