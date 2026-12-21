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
| **C3** | `--no-default-features --features libfabric,progress-thread` | libfabric, `FI_PROVIDER='tcp;ofi_rxm'` (no one-sided offload; the provider grants `FI_PROGRESS_MANUAL`, and the library's progress thread serves peers); `OPENSHMEM_RS_FI_PROGRESS` and `OPENSHMEM_RS_PROGRESS_THREAD` unset | **conformant** (claim) |
| **C4** | `--no-default-features --features libfabric` | libfabric, `FI_PROVIDER='tcp;ofi_rxm'`, `OPENSHMEM_RS_FI_PROGRESS=auto` (the provider's own progress, `FI_PROGRESS_AUTO`, verified by an init self-test) | **conformant** (claim) |
| N1 | default | UCX, `UCX_TLS=tcp,self` | **not conformant**: recorded, never gated |
| N2 | `--no-default-features --features libfabric` | libfabric, `FI_PROVIDER='tcp;ofi_rxm'`, `OPENSHMEM_RS_FI_PROGRESS` unset (manual progress, the default) | **not conformant**: recorded, never gated |

Why N1 and N2 are not conformant: OpenSHMEM 1.3 §Execution Model, *Progress
of OpenSHMEM Operations*, requires that a PE's operations complete even while
the target PE computes without calling the library. Without one-sided
offload, the default build serves its peers only from inside library calls:
on UCX `tcp` and, with manual progress (the libfabric default, #59), on
libfabric `tcp;ofi_rxm`. N1 and N2 pass every suite below, because none of
those programs computes outside the library while a peer waits on it. The
passive-progress matrix (row P) is the evidence that they fail §Progress:
its default-build `UCX_TLS=tcp,self` row (N1) and its default-build libfabric
`tcp;ofi_rxm` row (N2) must **fail** with the test's designed no-progress
status, and they do. What makes the no-offload case conformant is the opt-in
progress thread (C2 on UCX, C3 on libfabric) or, on libfabric, the verified
provider progress of `OPENSHMEM_RS_FI_PROGRESS=auto` (C4). Details:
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

### What the evidence does and does not cover

- **One host only.** Every run below is on one 16-CPU x86_64 host (Beast)
  under PRRTE. Multi-node runs and RDMA NIC transports are not part of this
  evidence: UCX `rc`/`dc`, and libfabric CXI, verbs or any provider other
  than `tcp;ofi_rxm`. Those with hardware one-sided offload are expected to
  behave like C1, and libfabric providers that grant what C3 or C4 check
  are expected to behave like them. That is expected, not claimed: none of
  it is measured here.
- **Toolchain of record:** PRRTE 4.1.0, OpenPMIx 6.1.0, UCX 1.20.1,
  libfabric 1.22.0, rustc 1.96.0, gcc 14.2.0, Linux x86_64. The run's
  metadata table records the PRRTE, gcc, rustc and libfabric (`fi_info
  --version`) versions and the library paths. The OpenPMIx and UCX versions
  were read from the libraries those paths resolve to (`pmix_info`,
  `ucx_info -v`).

## Evidence

The evidence run of record is
[`docs/conformance/6a4f0ff940b6e2f95ae956bbb6aeb23bcbca8bec.md`](conformance/6a4f0ff940b6e2f95ae956bbb6aeb23bcbca8bec.md)
(machine-readable: `.tsv`, `.json` next to it, 2856 rows). It was produced by
`openshmem-c/tools/conformance_run.sh` at `6a4f0ff` (the commit that added
C3, C4 and N2), from a clean tree, so the label names exactly the code that
ran. The commit that adds these results and this text on top of it changes
only `docs/`, `README.md`, `openshmem-c/README.md` and `CHANGELOG.md`. Every
gated row is OK, and the report's "Tests that did not pass" section is
empty. Earlier runs of record stay in `docs/conformance/` (C1, C2 and N1,
with the libfabric smoke row L1 this run replaces:
[`9a8adbd`](conformance/9a8adbdf236fae5ba9900b3a77db6b00196dce7d.md)).

| suite | C1 | C2 | C3 | C4 | N1 | N2 |
|---|---|---|---|---|---|---|
| libfabric init mode (`examples/hello.c`, `SMA_DEBUG=1`), np 2 3 4 | — | — | 3/3 launches | 3/3 launches | — | 3/3 launches |
| symbol audit vs the 226-routine v1.3 inventory (`tools/symbol_audit.py`) | 226/226 | 226/226 | 226/226 | 226/226 | 226/226 | 226/226 |
| 1.3 specification `example_code/`, unmodified (`tools/spec_examples.sh`), np 2 3 4 | 25/26 pass, 1 ignored | 25/26 pass, 1 ignored | 25/26 pass, 1 ignored | 25/26 pass, 1 ignored | 25/26 pass, 1 ignored | 25/26 pass, 1 ignored |
| Sandia OpenSHMEM v1.3.5 `test/unit`, unmodified (`tools/sos_tests.sh`), np 2 3 4 | 66/66 in scope | 66/66 in scope | 66/66 in scope | 66/66 in scope | 66/66 in scope | 66/66 in scope |
| Sandia OpenSHMEM v1.4.5 `test/spec-example` (`SOS_SUITE=spec-example`) | 0 in scope (16 out) | 0 in scope | 0 in scope | 0 in scope | 0 in scope | 0 in scope |
| `openshmem-c/examples` (`tools/dvm_smoke.sh`), np 2 3 4 | 23/23 | 23/23 | 23/23 | 23/23 | 23/23 | 23/23 |

Some programs only run at some PE counts, the same in every configuration:
3 spec examples (`shmem_barrier_example` at even np only; `shmem_fence_example`
and `shmem_quiet_example` at np 3 or more) and 2 SOS tests
(`micro_unit_shmem` and `strided_put`, np 2 only). Each of them passed at
every np it runs at.

Two rows outside the matrix, both OK:

- **H**: `tools/sos_tests_negative.sh`, 17/17 checks. The SOS harness's
  refusal and verdict rules hold: a tampered, missing or unlisted test fails
  the run instead of being skipped.
- **P**: `tools/progress_matrix.sh` with its UCX and libfabric rows, at
  np 2 3 4: 11/11 rows (33/33 launches) match their expected verdicts. P
  builds its own four libraries, with the same features as the
  configurations' builds.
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

Every binary of the matrix suites (C1-C4, N1, N2, `init_mode` included)
and of H is also checked to link against that configuration's
`libopenshmem.so` (RUNPATH plus `ldd` resolution), and each of the four
libraries they use is checked to be the build it claims to be. P is not:
`progress_matrix.sh` builds and links its own libraries, so its row
records no linkage (`-`).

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
- **Threading.** 1.3 defines no thread-support requirement, and this 1.3
  claim does not cover one (slice 22 rewrites the claim). The library
  exports `shmem_init_thread` and `shmem_query_thread`; `shmem_init`
  provides FUNNELED (only the init thread calls the library; that path's
  UCX worker is `ThreadMode::Single`). `init_thread(SERIALIZED)` provides
  SERIALIZED when the transport's grant supports it — UCX: a Serialized
  worker; libfabric: a `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` domain
  (`tcp;ofi_rxm` grants SAFE) — and FUNNELED otherwise, without failing
  init. At SERIALIZED another thread may call, not concurrently.
  `init_thread(MULTIPLE)` provides MULTIPLE on both transports when the
  grant implements it without a crate lock:
  - UCX, when UCX grants the worker `ThreadMode::Multi`, which needs a UCX
    built with `--enable-mt` (#150; the default context is then a ucx-rs
    `MultiWorker`, shareable contexts get `MultiWorker`s of their own, and
    PRIVATE contexts stay `ThreadMode::Single` on their creator thread);
  - libfabric, on a GRANTED `FI_THREAD_SAFE` domain (#151; `tcp;ofi_rxm`
    grants it): the default context and every context are built on
    libfabric-rs's `SafeDomain` handles with no crate lock.

  Otherwise (a non-MT UCX, any other libfabric grant) it gets the
  SERIALIZED-or-FUNNELED answer above. This is behaviour, not a claim:
  this 1.3 claim's runs neither use nor measure MULTIPLE. The MULTIPLE
  tests are `conformance_run.sh`'s M1 and M3 rows (#152), recorded and not
  gated until the 1.4 claim (slice 22). The opt-in progress thread is internal and
  does not raise the advertised level.
- **Header contents.** `shmem.h` contains only names defined by the
  specification, apart from a reviewed set of implementation macros: its
  include guard `OPENSHMEM_RS_SHMEM_H`, the deprecation attribute macro
  `SHMEM_DEPRECATED` (with the `SHMEM_NO_DEPRECATION_WARNINGS` opt-out it
  tests) and, in C11 and later, `_OSHRS_C11_FIRST`, the argument splitter
  of the context-arity generics. Since #128 it declares the whole 1.4
  surface, a superset of the 226 1.3 routines; the 1.4-only routines are not
  exported yet (see below). This is checked by `tools/header_namespace.py`,
  which allowlists exactly those macros. `shmemx.h` exists
  and declares no extensions.
- **Environment.** The four 1.3 variables (`SMA_VERSION`, `SMA_INFO`,
  `SMA_SYMMETRIC_SIZE`, `SMA_DEBUG`) are implemented, and each is also read
  under its 1.4 `SHMEM_` spelling. When both spellings are set, the
  `SHMEM_` one wins, which is 1.4's rule; `SMA_` is still accepted. That is
  fine for a 1.3 claim, since 1.3 defines only the `SMA_` names.
- **Deprecated 1.3 surface.** The cache-management routines are no-ops, as
  1.3 allows. The `_SHMEM_*` constant spellings equal their 1.3 names.
  Since #128 every routine 1.4 deprecates (including 1.3 names such as
  `shmem_int_fadd` and `shmem_long_wait`) is declared with a deprecation
  attribute, so a 1.3 program that calls one gets a compiler warning (an
  error under `-Werror`); the symbols are still exported. Defining
  `SHMEM_NO_DEPRECATION_WARNINGS` before `#include <shmem.h>` removes the
  attribute.

## Not part of a 1.3 claim

These are OpenSHMEM 1.4 and later features. The 1.4 ones are declared in
`shmem.h` (#128). Apart from `shmem_init_thread` / `shmem_query_thread`
(#140), `shmem_sync` / `shmem_sync_all` (#138), `shmem_TYPENAME_test` and the
widened `wait_until` types (#136), `shmem_calloc` (#137), the non-ctx
`shmem_TYPENAME_atomic_*` names other than the bitwise ones (#133),
the non-ctx bitwise `shmem_TYPENAME_atomic_{and,or,xor}` /
`fetch_{and,or,xor}` names (#134), and `shmem_ctx_create` /
`shmem_ctx_destroy` / `shmem_ctx_quiet` / `shmem_ctx_fence` with the
`SHMEM_CTX_DEFAULT` handle (#145), the context RMA routines (#146), and the
context AMOs `shmem_ctx_TYPENAME_atomic_*` (#147), they are
not exported by `libopenshmem` yet
(`openshmem-c/spec/expected-missing.txt`), so a program that calls one does
not link. The claim above neither requires nor includes any of them. The later
ones are not declared. (Similar
1.3 names are in the claim. For example, `shmem_test_lock` is a 1.3 routine,
one of the 226, and it is declared in `shmem.h`.)

- `shmem_init_thread` / `shmem_query_thread` are exported (#140);
  `shmem_init` provides FUNNELED. They are 1.4 and not part of this 1.3 claim.
- `shmem_sync` / `shmem_sync_all` are exported (#138). They are 1.4 and
  not part of this 1.3 claim. `shmem_sync_all` does not quiet;
  `shmem_barrier_all` still does.
- `shmem_TYPENAME_test` and the ten new `wait_until` types are exported
  (#136). They are 1.4 and not part of this 1.3 claim.
- `shmem_calloc` is exported (#137). It is 1.4 and not part of this 1.3 claim.
- communication contexts, `shmem_ctx_*` (1.4): `shmem_ctx_create`,
  `shmem_ctx_destroy`, `shmem_ctx_quiet`, `shmem_ctx_fence` and the
  `SHMEM_CTX_DEFAULT` handle are exported (#145). A failed
  `shmem_ctx_create` returns nonzero and the library stays usable;
  `shmem_ctx_destroy(SHMEM_CTX_DEFAULT)` is a fatal usage error. The
  context RMA routines are exported (#146): `shmem_ctx_TYPENAME_{put,get,
  put_nbi,get_nbi,iput,iget,p,g}` over Table stdrmatypes, the sized
  `shmem_ctx_{put,get,iput,iget}SIZE` / `shmem_ctx_{put,get}SIZE_nbi`, and
  `shmem_ctx_{put,get}mem[_nbi]`. On a created context their remote
  completion is that context's `shmem_ctx_quiet`; `shmem_quiet` and the
  barriers complete the default context only.
- the context AMOs, `shmem_ctx_TYPENAME_atomic_*` over the same three type
  tables as the non-ctx names (144 routines), are exported (#147): a
  non-fetching one on a created context is complete at
  `shmem_ctx_quiet` on that context, not at `shmem_quiet` or a barrier
  (`set` is the strict swap and is complete on return). Both families are
  1.4 and not part of this 1.3 claim.
- the non-ctx `shmem_TYPENAME_atomic_*` names for fetch, set, compare_swap,
  swap, fetch_inc, inc, fetch_add and add are exported (#133). They are 1.4
  and not part of this 1.3 claim.
- the non-ctx bitwise AMOs, `shmem_TYPENAME_atomic_{and,or,xor}` and
  `shmem_TYPENAME_atomic_fetch_{and,or,xor}` over Table bitamotypes, are
  exported (#134). UCX `fetch_and` / `fetch_or` call ucx-rs `amo_fand*` /
  `amo_for*` (#135); they no longer terminate the job. They are 1.4 and
  not part of this 1.3 claim. The tcp iface has no atomic operations;
  under `UCX_TLS=tcp,self` UCP completes these fetches by software
  emulation over active messages. `UCX_ATOMIC_MODE` (`cpu`, `device`,
  `guess`) does not add atomics to a transport that has none. The context
  forms are exported with the other context AMOs (#147).
- teams, `shmem_team_*` (1.5); put-with-signal, `shmem_put_signal*` (1.5);
  and the pointwise `shmem_test_{all,any,some}[_vector]` and
  `shmem_wait_until_{all,any,some}[_vector]` routines (1.5)
- later additions such as sessions and scans (1.6)

The Rust crate (`openshmem`) is an OpenSHMEM-*style* library for Rust. It has
one job-wide team. Its public context API is `ctx::ctx_create` /
`ctx::ctx_destroy` and `rma::ctx_quiet` / `rma::ctx_fence` (#145), the
context RMA entries `rma::ctx_putmem` / `ctx_getmem_into` / `ctx_putmem_nbi`
/ `ctx_getmem_nbi` (#146), and one context AMO entry per operation,
`rma::ctx_atomic_*` (#147). `init` provides FUNNELED;
`init_thread` and `query_thread` follow the **Threading** bullet above
(SERIALIZED when the transport grants it; MULTIPLE on UCX with a
`ThreadMode::Multi` grant and on libfabric with an `FI_THREAD_SAFE` grant).
It makes no claim
of conformance to any OpenSHMEM version. Any future 1.4+ work is tracked
separately (#32).

## Reproducing the run

```sh
export LD_LIBRARY_PATH=<PRRTE/OpenPMIx lib dir>:<UCX lib dir>   # PRRTE's lib dir FIRST
export PKG_CONFIG_PATH=<UCX>/lib/pkgconfig
export OSHRUN_LAUNCHER=<PRRTE>/bin/prterun
export FI_PREFIX=<libfabric 1.22 prefix>                       # C3, C4, N2 and P's libfabric rows
openshmem-c/tools/conformance_run.sh                           # exit 0 = every gated row OK
```

It writes `docs/conformance/<sha>.{tsv,json,md}` for the checked-out commit,
and refuses to run on a dirty tree unless `ALLOW_DIRTY=1` is set, which labels
the results `<sha>-dirty`. `NPS`, `CONFIGS` and `SUITE_TIMEOUT`
narrow or bound the run (see the script's header). The run of record took
16 min 43 s of wall time on Beast, builds included. The SOS tarballs and the
specification examples are pinned. Before anything is built, every file's
sha256 must match the inspected per-test tables (`tools/sos_tests.tsv`,
`tools/sos_spec_example.tsv`, `tools/spec_examples.tsv`).

## Known open issues that do not affect the claim

- #117: deferral gaps and test tightening from the #114 review
  (non-blocking).
- #94: Wave A review follow-ups (documentation and tests).
- OpenPMIx 6.1.0 server assertion (`pmix_server.c:3833`, `_mdxcbfunc`):
  occasionally reproducible when a job is torn down while peers sit in a PMIx
  fence (#93 mode 1). Since the native barrier (#75) no PE waits in a PMIx
  fence at exit, and it has not occurred in any evidence run since.
