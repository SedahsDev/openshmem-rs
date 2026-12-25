# openshmem-c — the OpenSHMEM 1.4 C API for openshmem-rs

`libopenshmem.so` / `libopenshmem.a` + `shmem.h` / `shmemx.h` + `oshcc` /
`oshrun`. The C library sits on top of the `openshmem` Rust crate in this
repository. Every routine with communication semantics translates its C
arguments and calls the crate, so the Rust and C surfaces share one
implementation (the exceptions: the deprecated cache-management no-ops,
and the C combine helper of the `long double` / complex reductions).

**Conformance:** `libopenshmem` **conforms to OpenSHMEM 1.4 with respect to
the C language** (#149) in four configurations, measured on one host: the
default build with UCX's default transport selection (shared memory:
`sysv`/`posix` + `cma`; C1), the `progress-thread` build on UCX
`UCX_TLS=tcp,self` (C2), the libfabric `progress-thread` build on libfabric
1.22.0 `FI_PROVIDER='tcp;ofi_rxm'` (C3), and the libfabric default build on
`tcp;ofi_rxm` with `OPENSHMEM_RS_FI_PROGRESS=auto` (C4). In those four,
`shmem_init` provides `SHMEM_THREAD_FUNNELED`. `SHMEM_THREAD_MULTIPLE` is
provided on request (`shmem_init_thread`) and measured in two more
configurations: M1 (the C2 library on an `--enable-mt` UCX, `UCX_TLS=tcp,self`)
and M3 (the C3 library). No Fortran or C++ bindings are provided. The
specification's *Language Bindings and Conformance* section allows a C-only
claim when it is documented. The claim, its conditions, the evidence run of
record and the ignored or out-of-scope tests are in
[`docs/CONFORMANCE.md`](../docs/CONFORMANCE.md). The default build on a
transport without offload (UCX `tcp`, or libfabric `tcp;ofi_rxm` with its
default manual progress) is **not** conformant: see the progress caveat
below. Every v1.4 routine is exported (the symbol audit reads
`901/901 implemented (v1.4), handles 1/1, v1.3 baseline 226/226`), and
`spec/expected-missing.txt` holds no symbol. `SHMEM_MAJOR_VERSION` /
`SHMEM_MINOR_VERSION` are 1 / 4, and `shmem_info_get_version` returns them.

## Conformance and progress (read this)

OpenSHMEM §Execution Model, *Progress of OpenSHMEM Operations* (the same
requirement in 1.3 and 1.4), has
one requirement this library meets only under certain conditions. A PE
that is **computing and makes no OpenSHMEM calls** must still let its peers
complete puts, gets, and AMOs that target it.

- **Transports with hardware or kernel one-sided offload** satisfy this
  requirement in the default build by design, because the NIC or kernel
  serves remote RMA without the target's help. Only UCX shared memory on one
  host (`sysv`/`posix` + `cma`) is measured and part of the conformance claim.
  UCX rc/dc (InfiniBand/RoCE) and libfabric CXI (Slingshot) and verbs are
  expected to satisfy it too, but they are **not** part of the claim. See
  [`docs/CONFORMANCE.md`](../docs/CONFORMANCE.md#configurations).
- **Transports without offload are NOT conformant in the default
  build.** Examples are UCX `tcp` (RMA emulated over active messages) and
  libfabric `tcp;ofi_rxm` (manual progress). On these, a target makes
  progress only while it is inside a library call. Every blocking routine
  (quiet, barrier, waits) drives progress while it waits, and every
  blocking put/get and every AMO call runs at least one progress round
  even when the transport completes it at once (a self-targeted fetch
  or cswap, #102; a zero-length put or get is a no-op and runs none;
  an `_nbi` post need not run one, its completion point does), so
  programs
  that synchronize through the library work, spin loops on such calls
  included. A target that computes without
  calling the library, however, stalls a peer's `shmem_quiet` until its
  next call, and it never sees data that arrives while it spins on a plain
  load.
- **The opt-in progress thread makes the no-offload case conformant**
  (measured: C2 on UCX `tcp,self`, C3 on libfabric `tcp;ofi_rxm`).
  Build with `--features progress-thread` (UCX or, since #59, libfabric).
  Each PE gets a background thread that progresses the transport every
  `OPENSHMEM_RS_PROGRESS_INTERVAL_US` microseconds (default 100; `0` spins
  with `yield`): the UCX worker, or, on libfabric, the provider's progress
  engine through a counter read (`fi_cntr_read`). `OPENSHMEM_RS_PROGRESS_THREAD=0`
  switches the thread off at runtime in such a build.
- **The progress thread is not the default** because the UCX worker then
  runs in `ThreadMode::Serialized` behind a mutex: every RMA/AMO/quiet
  takes that lock, and the thread contends for it. The default build keeps
  the lock-free single-thread hot path. In practice, production systems
  have offload and programs synchronize through the library, so this
  option is for the rare case that needs it. On libfabric the thread adds
  no library lock (the provider must grant `FI_THREAD_SAFE`, or `shmem_init`
  fails), but it costs CPU: about 1 % of a core idle at the default
  interval, about half a core under load.
- **libfabric:** `shmem_quiet` is remote completion (`FI_DELIVERY_COMPLETE`,
  which `tcp;ofi_rxm` grants; else a read fence; `shmem_init` fails if the
  provider offers neither). Besides the progress thread, the default build
  can use the provider's own progress with `OPENSHMEM_RS_FI_PROGRESS=auto`
  (see *Environment variables*). The default stays manual progress, so the
  default libfabric build is not conformant on `tcp;ofi_rxm` (N2), the same
  decision as UCX `tcp` (N1). Both libfabric options are claim
  configurations on `tcp;ofi_rxm`: the `progress-thread` build (C3) and the
  default build with `OPENSHMEM_RS_FI_PROGRESS=auto` (C4). Other libfabric
  providers are expected to behave like them when they grant what C3/C4
  check at init; that is expected, not claimed.

`tools/progress_matrix.sh` demonstrates all of the above with
`tests-c/passive_progress.c`. In that test PE 0 spins on a local flag with
no library calls while its peers put data and quiet. Its libfabric rows
also run `tests-c/remote_completion.c`, in which the targets check, with
plain loads and no library calls, that a put is in their memory once the
writer's `shmem_quiet` has returned.

## Build

```sh
cargo build -p openshmem-c --release                 # UCX transport (default)
cargo build -p openshmem-c --release \
    --no-default-features --features libfabric       # libfabric transport
```

The transport is a compile-time choice, the same option the core crate
offers. Pick exactly one. For the opt-in passive-progress thread, add
`--features progress-thread` (UCX or libfabric; see *Conformance and progress*).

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

Two inventories are committed, both extracted from the specification's own
LaTeX (openshmem-org/specification):

- `spec/shmem14-api.json` is the v1.4 inventory (tag `v1.4`, commit
  bc79f9a): 901 linkable C routines (49 deprecated, 374 `shmem_ctx_*`),
  32 C11 type-generic interfaces (8 deprecated), 42 C constant names (16 of
  them the deprecated `_SHMEM_*` spellings), the handle
  `SHMEM_CTX_DEFAULT`, and the five type tables. `tools/extract_spec.py`
  produces it (`tools/extract_spec.py <spec-clone> --ref v1.4`, which reads
  the tag with `git show` and never fetches). It expands `<TYPENAME>` and
  `<SIZE>` from the tables and sentences in the spec text itself, takes
  deprecation from the spec's `DeprecateBlock`s, and cross-checks both
  against the Annex's Deprecated API table. `tools/test_extract_spec.py`
  re-derives it from a clone named by `OPENSHMEM_SPEC_GIT` and compares it
  byte for byte.
- `spec/shmem13-api.json` is the frozen v1.3 inventory (tag `v1.3`, commit
  74902a8): 226 linkable C routines, 16 C11 type-generic interfaces and 18
  C constant names, produced by the v1.3 version of `extract_spec.py` (in
  git history). The v1.3 conformance claim was measured against it.

`tools/gen_header.py` renders `include/shmem.h` from the header surface,
which is the whole v1.4 inventory (`tools/inventory.py`), with the 1.4
prototypes. The generated header contains:

- every prototype in the inventory, in its 1.4 spelling: the wait and lock
  routines take `TYPE *` / `long *` without `volatile`, and the complex
  reductions take `float _Complex` / `double _Complex`,
- the library constants, `SHMEM_THREAD_{SINGLE,FUNNELED,SERIALIZED,MULTIPLE}`
  (0, 1, 2, 3), `SHMEM_CTX_{SERIALIZED,PRIVATE,NOSTORE}` (1L, 2L, 4L),
  `SHMEM_SYNC_SIZE` (16, like every other pSync size), the `SHMEM_CMP_*`
  constants and the deprecated `_SHMEM_*` spellings,
- `typedef struct shmem_ctx_opaque *shmem_ctx_t;`,
  `extern const shmem_ctx_t SHMEM_CTX_DEFAULT;`, and
  `#define SHMEM_CTX_DEFAULT ((shmem_ctx_t) (uintptr_t) 1)`: the macro
  makes the handle a constant expression, so it works in a file-scope
  static initializer (an `extern const` object does not in C); the
  exported object holds the same value (#145),
- `extern "C"` guards and C++ `std::complex` mapping for the complex
  reductions,
- `_Noreturn` on `shmem_global_exit` in C11 and later (its C11 synopsis),
- the C11 `_Generic` interfaces (C11 and later only; absent in C99 and
  C++), each RMA and `shmem_atomic_*` generic in both arities: `shmem_put(dest,
  source, nelems, pe)` and `shmem_put(ctx, dest, source, nelems, pe)`.
  `shmem_wait_until` is both the generic and the deprecated `long` routine:
  the routine is declared first and is reachable after
  `#undef shmem_wait_until`.

`SHMEM_MAJOR_VERSION` / `SHMEM_MINOR_VERSION` are 1 / 4 since the 1.4
claim (#149): they name the version the library claims
(`docs/CONFORMANCE.md`), and `shmem_info_get_version` returns the same pair
(a unit test in `src/lib.rs` checks both). The `_SHMEM_MAJOR_VERSION` /
`_SHMEM_MINOR_VERSION` spellings are plain aliases of them.

CI runs `gen_header.py --check`, so a hand edit of the header fails the
build. The header declares the **whole** 1.4 surface, and the library
exports all of it (`tools/symbol_audit.py`); a routine on
`spec/expected-missing.txt` would be a link error, never a silent stub.

`<mpp/shmem.h>` and `<mpp/shmemx.h>` (the deprecated but still required
`mpp` header directory) only include `shmem.h` / `shmemx.h`. There is no
`<mpp/shmem.fh>`: the claim is C only.

### Deprecated routines

The 49 routines 1.4 deprecates (the old AMO names, `shmem_wait`,
`shmem_TYPE_wait`, the `long` `shmem_wait_until`, the cache routines,
`start_pes`, `shmalloc` and friends) are still declared and exported, and
each is declared `SHMEM_DEPRECATED`. That is `__attribute__((deprecated))`
with GCC and Clang, `[[deprecated]]` in C23 and C++14, and nothing when the
program defines `SHMEM_NO_DEPRECATION_WARNINGS` before including
`shmem.h`:

```c
#define SHMEM_NO_DEPRECATION_WARNINGS   /* this program calls 1.3 names */
#include <shmem.h>
```

The spec requires the deprecated symbols and says nothing about warnings.
The deprecated C11 generics (`shmem_fadd`, ...) warn through the routine
they select. The `_SHMEM_*` constants are plain macros, which cannot carry
an attribute, so they do not warn. Our own examples and tests that call
deprecated names on purpose define the opt-out.

### Header namespace

Per Language Bindings and Conformance, `shmem.h` contains only spec
names. The other identifiers it leaves defined are reviewed one by one:
its include guard `OPENSHMEM_RS_SHMEM_H`, the deprecation macro
`SHMEM_DEPRECATED` (and `SHMEM_NO_DEPRECATION_WARNINGS`, which it only
tests), and in C11 and later `_OSHRS_C11_FIRST`, which the context-arity
generics expand to: it picks the first argument out of `__VA_ARGS__`,
because one macro serves `shmem_g(source, pe)` and `shmem_g(ctx, source,
pe)`, and C11 does not allow a variadic macro to name more parameters than
the shortest call passes. The complex-type helpers `_OSHRS_COMPLEXF` /
`_OSHRS_COMPLEXD` are `#undef`'d after the prototypes. The struct tag
`shmem_ctx_opaque` is in the `shmem_` space the spec reserves.

`shmem.h` does **not** include `<complex.h>`, because that header defines
`complex` and `I` in your program. C99 and later declare the complex
reductions with `float _Complex` / `double _Complex`, which need no header.
If you want the `float complex` spelling, include `<complex.h>` yourself,
before or after `shmem.h`; the types are identical. In C++ the reductions
take `std::complex<float>` / `std::complex<double>`, so `shmem.h` includes
`<complex>`, whose names live in namespace `std`.

`shmem.h` **does** include `<stdint.h>`, so `int64_t` and the other
fixed-width types are available after `#include <shmem.h>` alone. The 1.4
prototypes use them (`shmem_int64_put`, ...), and the 1.3 spec's own
alltoall/alltoalls examples already relied on it. Those are C standard
library names, so the namespace check treats `<stdint.h>` as part of the
baseline.

The C11 selection tables leave out a `<stdint.h>` type, `size_t` or
`ptrdiff_t` when the table already lists every standard integer type it can
be a typedef of (on LP64, ILP32 and LLP64): `_Generic` rejects two
compatible association types, and such a call selects the standard type's
routine, of the same width and signedness. The bitwise AMO tables keep
`int32_t` and `int64_t`, which no standard type of theirs covers.

Two tools check this, and CI runs both with gcc and clang:

```sh
python3 openshmem-c/tools/header_namespace.py   # identifiers vs the spec inventory
python3 openshmem-c/tools/header_matrix.py      # -std=c99/-c11/-c17 + c++11/c++14, -Wall -Wextra -Werror -pedantic
```

`header_namespace.py` uses the compiler (`-dM -E`, `-E`, `-M`) to list
what a translation unit sees after `#include <shmem.h>`, minus a
`<stddef.h>` + `<stdint.h>` baseline (plus `<complex>` in C++), in C99,
C11, C17, C11 with `SHMEM_NO_DEPRECATION_WARNINGS`, C++11 and C++14. Every
name it adds must be a v1.4 spec name (`spec/shmem14-api.json`) or one of
the reviewed implementation macros above (a spec handle may also be a
macro, and every handle must be one), and every name of the header
surface must be present. Every declaration must be a spec prototype, the
`shmem_ctx_t` typedef or the `SHMEM_CTX_DEFAULT` handle in exactly the form
above; exactly the deprecated routines carry the deprecation attribute
(none of them under the opt-out), and only `shmem_global_exit` is
`_Noreturn`, in C11 and later. It fails on any non-spec macro or
declaration, an extra system header, or a missing surface name. `shmemx.h`
may add only `shmemx_` / `SHMEMX_` names, and the `mpp/` wrappers may add
nothing. `header_matrix.py` compiles header-only translation units: it
calls every non-deprecated C11 generic with every type of the spec's
selection table, in both arities; checks that a call to `shmem_int_fadd`
fails under `-Werror=deprecated-declarations`, that every deprecated
routine (and no other) warns, and that the opt-out compiles every
deprecated routine and generic clean; takes the address of the
`shmem_wait_until` routine after `#undef shmem_wait_until`; checks that a
non-void function ending in `shmem_global_exit` compiles under `-Werror`
in C11; compiles the 1.4 constants and types and `<mpp/shmem.h>`; checks a
program that declares its own `complex` / `I`; and checks at compile time
that each of the 16 deprecated `_SHMEM_*` aliases the v1.4
library_constants.tex lists (the v1.2 set) is defined and equals its plain
name. The vendor string's bytes are compared only in C++ (constexpr); C
modes compare its length. Both tools take `--self-test`, which seeds leaks
into a copy of the headers and asserts that the check fails.

## Symbol audit

```sh
python3 openshmem-c/tools/symbol_audit.py target/release/libopenshmem.so
# 901/901 implemented (v1.4), handles 1/1, v1.3 baseline 226/226
```

The audit compares the library's exports with the v1.4 inventory and fails
on any of these:

- a spec routine or handle that is missing and not listed in
  `spec/expected-missing.txt` (a regression),
- a listed symbol that is actually exported (the list is stale; delete
  the line in the change that implements the routine),
- a listed name that is not a v1.4 symbol, or one listed twice,
- a non-spec `shmem_*` or `SHMEM_*` export, code or data (extensions belong
  in `shmemx.h` with the `shmemx_` prefix),
- a spec symbol exported with the wrong kind: a routine as a data symbol,
  or a handle (`SHMEM_CTX_DEFAULT`) as a code symbol,
- a v1.3 routine (`spec/shmem13-api.json`) that is not exported, is listed
  in `expected-missing.txt`, or is missing from the v1.4 inventory.

`tools/test_symbol_audit.py` pins each rule without a library.

## Semantics notes

- **Errors.** 1.3 routines have no error returns, apart from the NULL
  returned by the allocation routines. A core error therefore prints
  `openshmem: <routine>: <error>` and terminates the job with
  `shmem_global_exit(1)` semantics.
- **Implicit finalize.** `shmem_init` registers an `atexit` handler that
  finalizes if the program never calls `shmem_finalize`, as the 1.3 notes
  require. The handler is skipped during a `shmem_global_exit` — this
  PE's or a peer's (the exit-event handler sets the same flag).
- **Symmetric objects (§Memory Model).** Both kinds of C symmetric data
  object work: `shmem_malloc` data and **global and static variables**
  (`.data` and `.bss`, file- and function-scope `static` included). At
  `shmem_init` the library registers the executable's writable data
  segment with the transport and exchanges its base, size and remote key
  next to the heap's. Every routine that communicates (RMA, AMOs, locks,
  the collectives' `dest`) resolves its symmetric argument through one
  core function (`openshmem::addr::resolve`): symmetric heap first, data
  segment second. The point-to-point waits poll `ivar` in place without a
  lookup, and `shmem_free`/`shmem_realloc` find their pointer in the
  allocator's table of live allocations, so neither goes through it.
  Limits:
  - **Shared libraries (DSOs) are excluded.** 1.3 says symmetric global and
    static objects "must not be defined in a DSO", so only the main
    executable's segment is registered. A variable defined in a shared
    library (or on the stack, in thread-local storage, or in `malloc`
    memory) is not symmetric; passing one is a fatal error.
  - **Same-executable rule (#76).** A variable has the same data-segment
    offset on two PEs only when they run the same executable; 1.3 makes
    static objects symmetric only "between processes running from the same
    executable file" (§shmem_addr_accessible). `shmem_init` exchanges an
    executable identity: the main program's GNU build ID, or, without one, a
    hash of `/proc/self/exe`. In an MPMD job a PE running a different
    executable is reachable for symmetric-heap data only:
    `shmem_pe_accessible` returns 0 for it, `shmem_addr_accessible` returns
    0 for a static object on it, and an RMA or AMO to a static object on it
    is a fatal error. Byte-identical copies of one executable count as the
    same executable. Two different files that share a build ID (for
    example one edited by a tool that keeps the note) are not detected.
  - `const` objects are not symmetric. Plain ones live in `.rodata`.
    `const` objects that need a load-time relocation, such as
    `int *const p = &x;` or a `const char *const names[]` table, go to
    `.data.rel.ro` in a PIE: inside the `PT_GNU_RELRO` range, which the
    dynamic linker makes read-only after relocation and which the
    registered segment drops. `writable_data_range` removes the leading
    RELRO part of the writable `PT_LOAD` and rounds the remaining start
    down to a page boundary, so whether any RELRO byte is registered
    depends on the layout: when RELRO is a prefix of that `PT_LOAD` and
    its end is not page-aligned, the round-down can pull in trailing RELRO
    bytes; when RELRO ends on a page boundary (gcc 14 `-fPIE -pie -z relro`
    does this) no RELRO byte is registered; and when RELRO is its own
    writable `PT_LOAD` it is skipped whole and the round-down applies to
    the next segment's start, leaving a gap that is not RELRO. See
    `src/dataseg.rs` tests `gnu_ld_layout_drops_the_leading_relro_part`
    and `lld_layout_skips_the_relro_segment`. A writable pointer such as
    `int *p = &x;` stays in `.data` and is
    symmetric. (Section placement checked with gcc 14, `-fPIE -pie
    -z relro`.)
  - The segment is registered in place, never UCX-allocated. Under
    `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx`, static data is therefore reachable
    only where a private registration is reachable: RDMA, or cma on one
    host.

  `tools/data_segment_checks.sh` (with `tests-c/data_segment_checks.c`)
  checks these in MPMD jobs (same executable, different executables with
  different and with equal segment sizes, and a three-context mix), plus
  the two fatal contracts: a put to a static object on a different
  executable, and a put to a stack address.
- **`shmem_ptr`** returns `dest` itself for the calling PE (when `dest` is
  symmetric) and NULL for every other PE: neither backend maps a peer's
  symmetric memory into the process yet, and §shmem_ptr requires NULL
  when load/store access is not available. `shmem_addr_accessible` and
  `shmem_ptr` are queries: a non-symmetric address or an out-of-range PE
  gives 0 / NULL, not an error.
- **`shmem_align` / `shmemalign`** honor every power-of-two alignment up
  to the heap's *base alignment* A: the heap size (`SMA_SYMMETRIC_SIZE`,
  16-byte rounded) rounded up to a power of two, clamped to
  [16 B, 1 GiB] (64 MiB for the default heap). Every PE's heap base is a
  multiple of A in both heap modes, whatever address ASLR gave the
  mapping (#101), so such a request fails only when no free range fits
  it. An alignment above A returns NULL on every PE, on every launch: a
  block at one common offset is aligned on every PE only when every base
  is congruent modulo the alignment, which A is the guarantee for.
  `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx` pays for this with A extra bytes of
  UCX-allocated segment per PE (address space: the pages are populated on
  first touch, unless UCX backs the segment with huge pages, which the
  kernel reserves up front); the private heap trims its over-mapped
  reservation and costs nothing beyond the heap itself.
- **`shmem_barrier` / `shmem_barrier_all`** (and the implicit barrier of
  `shmem_malloc`/`shmem_free`/`shmem_realloc`/`shmem_align`) run the core's native active-set barrier
  (#75): quiet, then a dissemination barrier built from transport AMOs
  only, whose waits drive one transport progress round per poll. Its
  sequence state is internal (one symmetric block reserved at init), so
  `pSync` is accepted but never read or written, and needs no
  alternation between consecutive or overlapping-set barriers. No
  user-visible barrier (`shmem_barrier`, `shmem_barrier_all` or an
  allocation routine's implicit one) uses PMIx any more. `shmem_finalize`
  still opens with a PMIx-fence barrier (`barrier_all_oob`, driving
  transport progress while it waits), and PMIx remains for init and the
  `shmem_global_exit` event below.
- **`shmem_broadcast32/64`, `shmem_collect32/64`, `shmem_fcollect32/64`**
  run on the core's native collective framework (#80, `shmem::collective`):
  a binomial tree for broadcast (the root's `dest` is not written) and a
  Bruck-style allgather for the collects (`collect` first exchanges the
  per-PE counts for the prefix-sum offsets), built from transport puts,
  `fence` and AMO signals whose waits drive transport progress. `pSync` is
  accepted but never read or written, so back-to-back calls need no
  barrier or alternation (`dest` must still be ready on every PE, as the
  specification requires). `source` is read only locally; `dest` must be
  symmetric (checked).
- **`shmem_alltoall32/64`, `shmem_alltoalls32/64`** run on the same
  framework (#81) as a direct exchange: block `j` goes straight into
  member `j`'s `dest` with blocking puts (per element when `dst > 1`) and
  one AMO signal per ordered pair per call; the own block is a local copy.
  `pSync` is accepted but never used; `dest` must be symmetric over the
  whole strided range (checked) and must not overlap `source` (checked).
- **`long double` and complex reductions** (`shmem_longdouble_*_to_all`,
  `shmem_complex{f,d}_{sum,prod}_to_all`, #84) run on the same engine as
  the other reductions: every parent combines its subtree (each child's
  partial folded into its own accumulator), and the root's accumulator is
  the result, copied to every member, so every member gets bit-identical
  bytes; only the combine step is C
  (`src/reductions/combine.c`, built by `build.rs`), so the arithmetic is
  the platform's own `long double` (x87 80-bit on x86_64, binary128 on
  aarch64) and C's `_Complex` `+` / `*`. Complex `prod` is C11's multiply
  with the Annex G infinity recovery (§Reductions defines none of its
  own); `long double` `max`/`min` keep the left (lower members') value on
  ties and on a right NaN, as for `float`/`double`. On x86_64 the six
  padding bytes of each result are the root's.
  `tools/reduce_combine_check.sh` checks the helper against a C reference
  without a launcher (CI on x86_64; by hand on aarch64).
- **Zero-length calls (1.3 Annex C).** "len is 0, pointer is NULL:
  supported", and so is a zero length with any other pointer. Every
  routine that translates a symmetric argument for communication does so
  through the one resolver (`openshmem::addr::resolve`), which accepts a
  zero-length range at any address: the collectives (`shmem_broadcast*`,
  `shmem_[f]collect*`, `shmem_*_to_all`, `shmem_alltoall[s]*`) accept
  `(NULL, NULL, 0)` and still run as collectives (active-set arguments
  checked; broadcast, collect, fcollect and alltoall[s] keep their signal
  schedule, a zero-count reduction posts nothing). The RMA routines
  (blocking, `_nbi` and strided) return on a zero count before they
  translate any pointer, so they never reach the resolver. A NULL or other
  non-symmetric pointer with a non-zero count is still a fatal usage
  error, and so is a `shmem_collect` whose zero-length `dest` is NULL when
  the exchanged total is not zero. `examples/zero_length.c` (run by
  `dvm_smoke.sh`) and `tools/zero_length_usage_check.sh` (with
  `tests-c/zero_length_usage.c`) check both sides.
- **`shmem_finalize`** is collective: it completes this PE's pending
  communication (a progress-aware barrier runs while every PE's worker
  still serves its peers), then closes endpoints, waits on a
  non-blocking PMIx fence for every PE to finish closing, and only then
  releases resources.
- **`shmem_global_exit`** notifies every PE first (a PMIx event whose
  handler on each PE exits cleanly with the caller's status — stdio
  flushed, `atexit` handlers run), then falls back to the runtime's
  abort path for any PE the event did not reach. The calling PE then
  stays alive, idle, until the runtime's job teardown sends it SIGTERM
  (it then exits normally) or
  `OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS` (default 1000; `0` disables)
  expires, and only then exits (#114). On a connection-based transport
  (UCX `tcp`) a survivor whose event is still in flight would otherwise
  reconnect to a PE that is gone. In the same window a survivor defers
  a communication error it sees before its event arrives: if the event
  comes, it exits quietly with the caller's status; if not, the error
  is reported as usual (`tools/peer_failure_check.sh` checks both sides).
- **`shmem_*_wait` / `shmem_*_wait_until`** poll `ivar` with an atomic
  acquire load and drive one transport progress round per poll (one
  worker-lock acquisition per poll under `progress-thread`), so a waiting
  PE keeps serving its peers. `ivar` is polled in place (heap or static).
  Whether a peer's ivar-sized put can be observed half-applied depends on
  the writer's transport: see the core `sync` module docs (§shmem_wait
  implementation notes).
- **`shmem_set_lock` / `shmem_clear_lock` / `shmem_test_lock`** are an
  FCFS MCS queue lock kept entirely inside the user's symmetric `long`
  (bytes 0-3: the queue tail, used on PE 0 only; bytes 4-7: each PE's own
  successor link and hand-over bit), updated only by transport AMOs —
  see the core `lock` module docs for the encoding and the correctness
  argument. The `long` must be zero on every PE before first use and be
  touched only by the lock routines (§shmem_lock); every lock is homed on
  PE 0. `shmem_clear_lock` quiets before it releases; waits drive progress.
  FCFS order is the order in which PE 0's transport applies the arrival
  AMOs. On transports without passive-target progress (UCX `tcp`,
  libfabric `tcp;ofi_rxm`; #59) a PE 0 computing outside the library
  applies them only at its next call, so that order can differ from
  wall-clock call order; the `progress-thread` build closes the gap (on
  libfabric `OPENSHMEM_RS_FI_PROGRESS=auto` does too).
  A transport error inside a lock routine terminates the job (the lock
  state could not be repaired).
- **Strided RMA** (`shmem_*_iput` / `shmem_*_iget`, `shmem_iput*` /
  `shmem_iget*`, #78): strides count elements of the routine's type.
  `dst` or `sst` below 1 is a fatal usage error in both families, even
  with `nelems == 0`; §shmem_iput states the rule, §shmem_iget does not,
  and the library applies it there too (see `src/strided.rs`). The
  symmetric side's whole extent, `((nelems - 1) * stride + 1)` elements,
  must lie in one symmetric region (the heap or the data segment) and is
  checked before anything moves;
  an extent that overflows is fatal. `dst == sst == 1` is one contiguous
  transfer, the same as `shmem_put` / `shmem_get`. Other strides run one
  blocking transport operation per element, so `iput` returns once every
  element has been copied out of `source`, and `iget` returns with every
  element in `dest`. `tools/strided_usage_check.sh` (with
  `tests-c/strided_usage.c`) checks the fatal cases.
- **AMOs** (`shmem_*_cswap/fadd/finc/add/inc/swap/fetch/set`, all 30
  1.3 routines) always go through the transport, self-targeted ones
  included: no CPU-atomic fast path on the local copy (#72). `int` is a
  32-bit AMO, `long`/`long long` 64-bit; `float`/`double` swap/fetch/set
  move the IEEE bit pattern unchanged (NaN payloads, `-0.0`).
  `shmem_*_fetch` is an atomic fetch-add of 0. `shmem_*_add`/`_inc` may
  return before the update is visible and are complete at `shmem_quiet` /
  `shmem_barrier[_all]`; `shmem_*_set` is a strict swap that returns after
  the backend's per-operation completion (the transports' posted-AMO
  surfaces have no store opcode). `dest`
  must be a naturally aligned symmetric object (heap or global/static).
- **Threading.** `shmem_init` provides FUNNELED. `shmem_init_thread` and
  `shmem_query_thread` are exported. After `shmem_init`, other threads may
  exist; only the init thread may call the library. This is not
  `SHMEM_THREAD_SINGLE` (that level forbids other threads).
  `shmem_init_thread(SHMEM_THREAD_SERIALIZED)` provides `SERIALIZED` when
  the transport's grant supports it (UCX: a Serialized worker; libfabric:
  a `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` domain) and `FUNNELED`
  otherwise. `shmem_init_thread(SHMEM_THREAD_MULTIPLE)` provides
  `MULTIPLE` on UCX when UCX grants the worker `ThreadMode::Multi` (a UCX
  built with `--enable-mt`, #150) and on libfabric when the domain grant
  is `FI_THREAD_SAFE` (`tcp;ofi_rxm`; the `SafeDomain` stack, #151), and
  the `SERIALIZED`-or-`FUNNELED` answer on any other grant (a non-MT UCX,
  a libfabric grant that is not SAFE; see `docs/CONFORMANCE.md`,
  **Threading**). The 1.4 claim measures MULTIPLE in
  `tools/conformance_run.sh`'s gated M1 and M3 rows (#152, #149; see
  "Conformance evidence run" below).
- **Communication contexts** (1.4, #145-#147). `shmem_ctx_create`,
  `shmem_ctx_destroy`, `shmem_ctx_quiet`, `shmem_ctx_fence`,
  `SHMEM_CTX_DEFAULT`, the context RMA routines (#146) and the context AMOs
  (#147) are exported. A failed create returns nonzero, writes nothing to `*ctx`, and
  leaves the library usable: unknown option bits, all 255 non-default
  slots in use, a worker (UCX) or endpoint (libfabric) the transport
  cannot create, a call before init, or a NULL `ctx`. Destroy quiets the
  context, then frees it. `shmem_ctx_destroy(SHMEM_CTX_DEFAULT)` and a
  destroyed or malformed handle passed to destroy, quiet or fence are
  fatal usage errors. `shmem_ctx_quiet` / `shmem_ctx_fence` on
  `SHMEM_CTX_DEFAULT` are `shmem_quiet` / `shmem_fence`; on another
  context they wait only for that context's operations. A handle is a
  token, never a pointer to memory (`src/ctx.rs`). `tests-c/ctx_create.c`
  (dvm_smoke) and `tools/ctx_usage_check.sh` cover them.
  On libfabric 1.22 `tcp;ofi_rxm` the 255 slots are reachable since #176
  (before it, the 49th create failed with -22: every counter had a wait
  object, and rxm nests a wait fd into each one). Memory is the cost to
  plan for there: each context endpoint preposts 4096 receive buffers of
  16 KiB, about 135 MB per context per PE at the provider defaults;
  `FI_OFI_RXM_MSG_RX_SIZE` (fewer buffers) shrinks it, to about 18 MB at
  16.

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
- **The 1.4 `SHMEM_` names** (`SHMEM_SYMMETRIC_SIZE`, `SHMEM_VERSION`,
  `SHMEM_INFO`, `SHMEM_DEBUG`) are read too, with the same syntax. When
  both spellings of a variable are set, the `SHMEM_` one wins (1.4's
  rule) and the `SMA_` value is not parsed at all.
- A malformed value (empty, signed, fractional, any other suffix), an
  overflowing one (above the largest heap size, 9223354444668731376 =
  `isize::MAX` minus 16 TiB, rounded down to 16 bytes, or a suffix
  product that overflows),
  or a non-UTF-8 value of the variable in effect is a fatal `shmem_init`
  error that names the variable, for example
  `openshmem: shmem_init: usage error: SMA_SYMMETRIC_SIZE is not a
  non-negative integer byte count (optional K/M/G suffix)`. There is no
  fallback to the default. The value is checked before PMIx is contacted,
  so every PE fails on its own and none waits for a peer. Under its
  default policy prterun terminates the job when the first PE exits
  non-zero, so a slower PE may be killed before it prints the message.
- Every accepted value also leaves room below `isize::MAX` for the
  library's internal block, which is registered right past the user heap
  (#94; before, the largest value failed with "symmetric heap size
  overflow"). A value that parses but is larger than the host can provide
  fails at heap registration. For the private heap (the default) that is
  a fatal `shmem_init` usage error, `could not reserve address space for
  the symmetric heap` or `could not commit memory for the symmetric heap`
  (the pages are filled on first touch, so under memory overcommit a heap
  the host cannot back can still pass init, and the kernel's OOM killer
  then ends a PE that touches too much of it). For the UCX-allocated heap
  it is a UCX error. `sma_env_check.sh` checks both sides of the largest
  value.
- Every PE must use the same size. The bootstrap exchange checks this and
  fails `shmem_init` on a mismatch.

`tools/sma_env_check.sh [np ...]` (default `2 3`) runs
`tests-c/sma_symmetric_size.c` under each configuration: sizes, the
suffix, rounding, precedence, the `SHMEM_` names, the default, the abort cases
(it checks every rank's exit status and stderr), and the three
informational variables under both names.

The library's own variables (not 1.3 names; read at `shmem_init`, and a
malformed value is a fatal `shmem_init` usage error naming the variable):

| Variable | Value | Effect |
|---|---|---|
| `OPENSHMEM_RS_PROGRESS_THREAD` | `0`/`off`/`false`/`no` | `progress-thread` builds (UCX or libfabric): do not start the progress thread (any other value, or unset: start it) |
| `OPENSHMEM_RS_PROGRESS_INTERVAL_US` | 0..60000000 | the progress thread's interval (default 100; `0` spins with `yield`) |
| `OPENSHMEM_RS_FI_PROGRESS` | `manual` (default) / `auto` | libfabric only. `auto` asks the provider for `FI_PROGRESS_AUTO`, requires the grant, and runs an init self-test (a loopback write must land in this PE's heap within 200 ms with no libfabric call); either failing is a fatal init error. Costs on `tcp;ofi_rxm`: about 2.5x per blocking op, 35-60 % of a core under load, 0 % idle. In a `progress-thread` build a verified `auto` grant leaves the thread unstarted |
| `OPENSHMEM_RS_FI_QUIET` | `auto` (default) / `read-fence` | libfabric only. `auto`: `FI_DELIVERY_COMPLETE` when granted, else the read-fence quiet; `read-fence` forces the fallback (for testing it on a provider that grants DC) |
| `OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS` | non-negative integer | how long a `shmem_global_exit` caller stays alive for the runtime's teardown (default 1000; `0` = exit at once) |
| `FI_PROVIDER` | libfabric provider list | libfabric's own variable; when unset the library passes `tcp;ofi_rxm` on the `fi_getinfo` hints and does not set the variable. An explicit value wins |

With `SMA_DEBUG` set, the libfabric init line names the provider, the
negotiated quiet mode (`FI_DELIVERY_COMPLETE` or the read fence), the
granted data progress and threading, and whether the progress thread
started.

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

## Spec example conformance run

```sh
export LD_LIBRARY_PATH=$HOME/projects/prrte/scratch/install/lib:$HOME/.local/ucx/lib
export OSHRUN_LAUNCHER=$HOME/projects/prrte/scratch/install/bin/prterun
openshmem-c/tools/spec_examples.sh 2 3 4       # SPEC_DIR=<spec checkout> optional
```

`tools/spec_examples.sh` is a local gate like the DVM smoke (CI has no
DVM). It runs the 26 C programs in the specification's `example_code/`
(tag `v1.3`, commit 74902a8) unmodified:

- **Sources.** The script reads the programs with `git show 74902a8:...`
  from `SPEC_DIR` (default `~/projects/openshmem-spec`). Without a usable
  checkout it fetches that commit into `SPEC_CACHE`. Each file's sha256
  must match `tools/spec_examples.tsv`, so only the inspected bytes are
  ever built.
- **Per-example table.** `tools/spec_examples.tsv` gives each program's
  PE-count rule (for example `3+` for the fence and quiet examples, `even`
  for the barrier example), timeout, expected job status and output
  check. Three examples `return 1` from `main`. The global_exit example
  runs in an empty directory, so it calls
  `shmem_global_exit(EXIT_FAILURE)`.
- **A pass** means the program compiled and linked, and every launch
  matched the expected status with no hang. The launch must also print no
  teardown noise and no `openshmem:` diagnostics, and its stdout must
  match the example's documented result. That result is the `.output`
  listing or the values stated in the comments; otherwise it is the lines
  the routine semantics fix (`tools/spec_examples_check.py`, which
  self-tests before every run). These are black-box output checks: each
  checker states what it does not prove. For example, the lock check shows
  that no PE deadlocked, not mutual exclusion. The cswap check shows that
  exactly one swap won, not that every PE swapped. The `shmem_ptr` check
  accepts the conforming NULL result.
- **`spec/expected-fail-examples.txt`** lists every example that does not
  pass yet, with the stage that fails (compile, link or run) and why. An
  unlisted failure fails the run. So does a listed example that passes
  (a stale entry): delete its line in the change that makes it pass, as
  with `expected-missing.txt`.
- **`spec/ignored-examples.txt`** lists examples that are wrong in the spec
  itself, so no conforming library can pass them (today only
  `shmem_add_example`, which assigns `shmem_add`'s void result). They are
  sha256-verified but never built or run, are reported as `IGNORE`, and do
  not count toward the pass/expected-fail totals.
- **Environment.** `oshcc`/`oshrun` are the `openshmem-c/bin` wrappers
  (see *Compile and run a C program*). `OUT` sets the work directory
  (default `${TMPDIR:-/tmp}/oshmem-c-spec-examples`; sources, logs and one run
  directory per launch, kept after the run). `EXPECTED_FAIL` and `IGNORED`
  point at alternative lists, for example to try a list edit before
  committing it.

For the libfabric leg, point `OSHMEM_LIBDIR` at the libfabric build and
put the libfabric lib dir on `LD_LIBRARY_PATH`, as in the DVM smoke. Then
`unset OSHMEM_LIBDIR` again.

`SPEC_VERSION=1.4` runs the v1.4 programs (30 C files, tag `v1.4` /
`bc79f9a`, `tools/spec_examples14.tsv`). The default stays the 1.3 set;
the 1.4 claim's `tools/conformance_run.sh` runs both in every matrix
configuration (suites `spec_examples` and `spec_examples14`). In a FUNNELED
run 29 of the 30 pass at np 2 3 4 and none is expected-fail; `shmem_ctx` is
deferred: it asks for `SHMEM_THREAD_MULTIPLE` and is not built by the
default FUNNELED run. `THREAD_LEVEL=MULTIPLE` builds it, with `-fopenmp`
(#152), and `tools/conformance_run.sh`'s M1 and M3 rows run it there.

The 1.4 expected-fail list (`spec/expected-fail-examples14.txt`) is
generated by `tools/spec_examples14_xfail.py`, and the harness runs its
`--check` before it builds and runs the examples, so a drifted list stops
the run (exit 2). An
example that uses a v1.4 name `shmem.h` does not declare is listed at
`compile` with that name. Since `shmem.h` declares the whole 1.4 surface
(#128) none does, so every entry is at `link`. For those the script
compiles each pinned example with `oshcc -c` and the harness's own
flags, reads the object's undefined symbols (`nm -u`, so the compiler's
own generic selection: `shmem_atomic_swap` on a `long` is
`shmem_long_atomic_swap`), and lists the v1.4 inventory symbols among them
that the library does not export. Each must be in `expected-missing.txt`.
So `--check` needs a C compiler, `nm` and a built `libopenshmem`, found as
`oshcc` finds it (`OSHMEM_LIBDIR`, else `target/release`, else
`target/debug`). It never fetches the specification. A change that
implements a routine deletes it from `expected-missing.txt` and
regenerates the list (`--write`) in the same commit.

## Sandia OpenSHMEM (SOS) unit-test run

```sh
export LD_LIBRARY_PATH=$HOME/projects/prrte/scratch/install/lib:$HOME/.local/ucx/lib
export OSHRUN_LAUNCHER=$HOME/projects/prrte/scratch/install/bin/prterun
openshmem-c/tools/sos_tests.sh 2 3 4
```

`tools/sos_tests.sh` is the second local conformance gate (#83, feeding
#58). It builds the C tests in `test/unit/` of Sandia OpenSHMEM tag
`v1.3.5` (commit 8dd35dc), unmodified, with `oshcc`. That tag is the
newest release of the SOS 1.3.x series, which targets OpenSHMEM 1.3.
Tag v1.4.0 and later target 1.4.

- **Pinned and inspected.** The GitHub tag archive is downloaded once
  into `SOS_CACHE` (default `~/.cache/openshmem-rs/sos-v1.3.5`). Its
  sha256, and the commit id `git archive` embedded in it, are checked on
  every run (`git` must be on `PATH`, or the run stops). Nothing in the
  archive is executed: SOS's `autogen.sh`/`configure`/`make` never run.
  Only the `test/unit/` files are extracted. `tools/sos_tests.tsv` must
  list exactly those files, each with the sha256 of the inspected bytes,
  or nothing is built.
- **Selection.** The 66 in-scope rows are the C tests that use only the
  1.3 API. Each row gives a PE-count rule (`2+`, or exactly `2` for the
  two tests that test nothing at other counts), a timeout, the expected
  job status, and an optional failure pattern. The pattern is for tests
  that print an error but still return 0, such as `set_lock`'s
  `bad lock_cnt`. The 25 `out` rows give the reason each file is out of
  scope: C++ or Fortran, a `shmemx_*` extension, a 1.4+ feature, or
  asymmetric `shmem_malloc` sizes. They are verified but never built.
- **A pass** means the test compiled and linked, and every launch
  matched the expected status with no hang. The launch must also print no
  teardown noise, no `openshmem:` diagnostics and no failure-pattern
  match. The default C dialect must be C11 or later, or the
  `c11_test_*` programs compile to empty `main`s, so an older dialect
  stops the run.
- **`spec/expected-fail-sos.txt`** follows the discipline of
  `expected-fail-examples.txt`. An unlisted failure fails the run, and so
  does a listed test that passes. A stage of `flaky` marks a failure
  that only some launches hit. Such a test is launched `FLAKY_RUNS`
  (default 5) times per np, and its entry goes stale only when every
  launch passes. Trust a flaky STALE only at the default np set
  (`2 3 4`) against the default build (no `progress-thread`): a
  single-np run can pass every launch by chance, and a
  `progress-thread` library hides progress bugs that only the default
  build hits. Run and
  flaky entries are conformance bugs, not missing routines, and each
  names its issue.
  A stage mismatch is only a NOTE, and a `link` entry that still fails
  to link for other symbols is not even that, so read the `LDFAIL` line
  when a slice lands. A malformed table row or list entry (duplicate
  name, unknown stage, missing reason) stops the run with exit 2.
- **Environment.** `OUT` sets the work directory (default
  `${TMPDIR:-/tmp}/oshmem-c-sos-tests`). `SOS_TARBALL` uses an
  already-downloaded archive, which is verified the same way.
  `EXPECTED_FAIL` points at an alternative list and `TABLE` at an
  alternative table. `ONLY="t1 t2"` runs a subset. The libfabric leg
  works as for the spec examples.
- **`SOS_SUITE=spec-example`** runs SOS's `test/spec-example/` the same
  way, from tag `v1.4.5` (commit 1f89a0f), which has its own pinned
  sha256 and cache directory (`~/.cache/openshmem-rs/sos-v1.4.5`). No
  1.3.x release has that directory. SOS created it in 2019 from its 1.4
  context tests and its `shmemx` team and multi-element wait/test tests,
  and v1.4.5 is the first release that ships it. `tools/sos_spec_example.tsv`
  lists its 16 files. Each was read in full. One is in scope for the 1.4
  claim: `shmem_ctx_pipelined_reduce.c`, which calls `shmem_init` (#149).
  `shmem_ctx.c` needs MULTIPLE and runs in `SOS_SUITE=multiple145`; the
  rest use `shmemx` teams or pointwise waits (1.5) or are not tests. Its
  expected-fail list is `spec/expected-fail-sos-spec-example.txt` (empty).
  The specification's own examples are the `spec_examples.sh` suite.
- **`SOS_SUITE=unit145`** runs SOS v1.4.5 `test/unit` (the same tarball):
  the in-scope class of `spec/sos145-scope.txt` (82 programs), with
  `spec/expected-fail-sos145.txt` (empty). **`SOS_SUITE=multiple145`** runs
  the `needs-multiple` class (8 programs) and is meaningful only where
  `init_thread(MULTIPLE)` provides MULTIPLE (M1/M3). Every suite compiles
  with `-DSHMEM_NO_DEPRECATION_WARNINGS`.
- **Negative checks.** `tools/sos_tests_negative.sh` runs `sos_tests.sh`
  on broken copies of its inputs, for both suites. It asserts the refusal
  (exit 2) for an unknown suite, a tampered archive, a table that is
  missing a file or lists an extra one, a changed file sha256, an
  out-of-scope row with no reason, and an unknown stage. It asserts the
  verdict FAIL (exit 1) for an entry that names no in-scope test, a stale
  entry, and an unlisted failure. The last two launch `hello`, so they
  need the launcher environment.

## Conformance evidence run

```sh
export LD_LIBRARY_PATH=$HOME/projects/prrte/scratch/install/lib:$HOME/.local/ucx/lib
export OSHRUN_LAUNCHER=$HOME/projects/prrte/scratch/install/bin/prterun
export FI_PREFIX=$HOME/opt/libfabric       # the libfabric configurations
export MT_UCX_PREFIX=$HOME/.local/ucx-mt  # M1: an --enable-mt UCX (the default)
openshmem-c/tools/conformance_run.sh      # NPS="2 3 4" CONFIGS="C1 C2 N1 C3 C4 N2 M1 M3"
```

`tools/conformance_run.sh` (#58; the 1.4 matrix since #149) builds the
library four times (default, `progress-thread`, libfabric, libfabric +
`progress-thread`) and runs the existing tools unchanged. The symbol audit,
`spec_examples.sh` (the 1.3 set, and `SPEC_VERSION=1.4`), `sos_tests.sh`
(`unit`, `unit145` and `spec-example`) and `dvm_smoke.sh` run at np 2, 3 and
4 in each of these configurations:

| id | build | transport | role |
|---|---|---|---|
| C1 | default | UCX, `UCX_TLS` unset (shared memory on one host: `sysv`/`posix` + `cma`) | claim, gated |
| C2 | `progress-thread` | `UCX_TLS=tcp,self` | claim, gated |
| N1 | default | `UCX_TLS=tcp,self` | documented non-conformant: recorded, not gated |
| C3 | libfabric + `progress-thread` | `FI_PROVIDER='tcp;ofi_rxm'` | claim, gated |
| C4 | libfabric | `FI_PROVIDER='tcp;ofi_rxm'`, `OPENSHMEM_RS_FI_PROGRESS=auto` | claim, gated |
| N2 | libfabric | `FI_PROVIDER='tcp;ofi_rxm'`, manual progress (env unset) | documented non-conformant: recorded, not gated |
| M1 | `progress-thread` (the C2 library) | `UCX_TLS=tcp,self`, an `--enable-mt` libucp first on `LD_LIBRARY_PATH` (`MT_UCX_PREFIX`, default `~/.local/ucx-mt`), `shmem_init_thread(SHMEM_THREAD_MULTIPLE)` | MULTIPLE claim, gated |
| M3 | libfabric + `progress-thread` (the C3 library) | `FI_PROVIDER='tcp;ofi_rxm'` (an `FI_THREAD_SAFE` grant), `shmem_init_thread(SHMEM_THREAD_MULTIPLE)` | MULTIPLE claim, gated |

The M1 and M3 rows (#152) are the exception: instead of those suites they run `thread_level`
(`tests-c/query_thread.c`: `shmem_init` on that same library still provides
FUNNELED, decision D5; `init_thread(MULTIPLE)` provides MULTIPLE and the
progress thread starts), the specification's `shmem_ctx.c` (`SPEC_VERSION=1.4
THREAD_LEVEL=MULTIPLE ONLY=shmem_ctx tools/spec_examples.sh`, built with
`-fopenmp`) and `SOS_SUITE=multiple145 tools/sos_tests.sh`, the SOS v1.4.5
`needs-multiple` programs (`mt_a2a`, `mt_contention`, `mt_lock_test` with
`mt_lock.c`, `mt_membar`, `threading`, `thread_wait`, `web`,
`spec-example/shmem_ctx.c`) with their own expected-fail list. On a host whose
transport does not grant MULTIPLE, `thread_level` is `NOTRUN` with the
provided level and the other two are `NOTRUN` too; none of that counts as a
pass, and since #149 it fails the run. OpenMP is a test dependency only. C1 and C3 also record a
`serialized` suite (`init_thread(SERIALIZED)` + `shmem_query_thread`), not
gated.

The libfabric configurations first run an `init_mode` suite:
`examples/hello.c` with `SMA_DEBUG=1` at the same nps, where every PE's init
lines must show the configuration's progress and quiet mode (C3: manual
data progress + "progress thread started on the default context only"; C4:
auto data progress + "FI_PROGRESS_AUTO verified"; N2: manual, neither; all:
`quiet = FI_DELIVERY_COMPLETE`). PE 0's lines go into the run's metadata.

Two rows run outside the matrix and are gated too. H is
`sos_tests_negative.sh`. P is `tools/progress_matrix.sh` at the same nps
with both transports (`TRANSPORTS="ucx libfabric"`), one gated row. P has
its own four builds; its default-build `UCX_TLS=tcp,self` row and its
default-build libfabric `tcp;ofi_rxm` row must fail with the
passive-progress test's designed status. None of the suites above has a PE
compute outside the library while a peer waits on it, so P is the evidence
for N1's and N2's non-conformance, and its progress-thread and
`FI_PROGRESS=auto` rows (with their `remote_completion.c` rows) are the
§Progress evidence for C2, C3 and C4. Each matrix suite, and H, runs
with `OSHMEM_LIBDIR` set to its configuration's build, because `oshcc`
fixes the library in each binary's RUNPATH at link time. Afterwards every
binary the suite built is checked with `readelf -d` and `ldd`, and a
binary that resolves `libopenshmem.so` anywhere else fails the suite.
Each library the matrix suites and H use is also checked to be the build
it claims to be. P is the exception to all three: it builds and links its
own libraries, so its row records no linkage (`-`).
The results go to `docs/conformance/<sha>.{tsv,json,md}`, named by the
HEAD commit, and the worktree must be clean outside `docs/conformance/`
(`ALLOW_DIRTY=1` runs anyway and labels the results `<sha>-dirty`). The
TSV has one row per suite, per test verdict and per launch. The markdown
(`tools/conformance_report.py`) has the suite matrix, every test that did
not pass with its failing launches, and a per-test pass list (a test
DEFERred for its thread level is listed as `deferred`). The script
exits 0 only when every H, P, C1, C2, C3, C4, M1 and M3 row is OK (the
C1/C3 `serialized` suites excepted); a run on a narrower `CONFIGS` or `NPS`
says so in its last line. Full logs stay in
`OUT` (default `${TMPDIR:-/tmp}/oshmem-conformance/<sha>`).
