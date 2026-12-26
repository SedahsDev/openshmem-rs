# openshmem-rs

An OpenSHMEM-style PGAS library for Rust, built on the SedahsDev `pmix-rs`,
`ucx-rs`, `libfabric-rs`, and optional `ucc-rs` bindings, plus an OpenSHMEM
1.4 C library (`openshmem-c`, see below).

The Rust API is OpenSHMEM-*style*: one job-wide team, with communication
contexts (`ctx::ctx_create`, the `rma::ctx_*` routines). `init` provides
FUNNELED. `init_thread(SERIALIZED)` provides
SERIALIZED when the transport's grant supports it (UCX: a Serialized worker;
libfabric: a `FI_THREAD_DOMAIN` or `FI_THREAD_SAFE` domain) and FUNNELED
otherwise. `init_thread(MULTIPLE)` provides MULTIPLE on UCX when UCX grants
the worker `ThreadMode::Multi` (a UCX built with `--enable-mt`; the default
context is then a ucx-rs `MultiWorker`, with no crate mutex, #150) and on
libfabric when the domain grant is `FI_THREAD_SAFE` (`tcp;ofi_rxm`; the
`SafeDomain` stack, #151), and the SERIALIZED-or-FUNNELED answer otherwise (a
non-MT UCX, any other libfabric grant; see the threading bullet in
`docs/CONFORMANCE.md`). `query_thread` reports the level provided. It makes no
claim of conformance to any OpenSHMEM version. The conformance claim belongs
to the C library, and it is for OpenSHMEM **1.4**. Teams and the other 1.5+
features are not provided (see
[`docs/CONFORMANCE.md`](docs/CONFORMANCE.md#not-part-of-the-14-claim)).

The multi-repo layout, default branches, CI-pinned native versions, feature
flags, licenses, and the lifecycle-ownership rule are in
[`docs/STACK.md`](docs/STACK.md).

## The compile-time transport option: UCX or libfabric

The transport backend is a **compile-time option**: the default `ucx` feature
selects the UCX backend (`transport::ucx::UcxTransport`), the `libfabric`
feature selects the libfabric backend (`transport::libfabric::FiTransport`),
and the crate refuses to build with both or neither (the `compile_error!`s in
`src/lib.rs`). Every module above the sealed `Transport` surface talks to the
selected backend through that trait only; the two backends are never linked
into one binary.

```bash
# UCX backend (the default; unchanged behavior)
cargo build

# libfabric backend (libfabric 1.22.x; set FI_PREFIX when not in
# pkg-config, and FI_PROVIDER to override the tcp;ofi_rxm default)
FI_PREFIX=/path/to/libfabric cargo build --no-default-features --features libfabric
```

The libfabric backend serves the private-heap mode
(`SHMEM_SYMMETRIC_HEAP_ALLOCATE` unset); the UCX-allocated heap mode and the
`collectives` feature are UCX-only and refuse under `libfabric` with clear
errors.

## C API (OpenSHMEM 1.4)

The `openshmem-c` workspace member builds `libopenshmem.{so,a}` with a
spec-generated `shmem.h`, plus the `oshcc` and `oshrun` wrappers.
**`libopenshmem` conforms to OpenSHMEM 1.4 with respect to the C language**
(no Fortran, no C++) in four configurations, measured on one host: the default
build with UCX's default transport selection (shared memory, C1), the
`progress-thread` build on UCX `UCX_TLS=tcp,self` (C2), the libfabric
`progress-thread` build on libfabric 1.22.0 `FI_PROVIDER='tcp;ofi_rxm'`
(C3), and the libfabric default build on `tcp;ofi_rxm` with
`OPENSHMEM_RS_FI_PROGRESS=auto` (C4). `shmem_init` provides
`SHMEM_THREAD_FUNNELED`, `shmem_init_thread(SHMEM_THREAD_SERIALIZED)`
provides SERIALIZED, and `shmem_init_thread(SHMEM_THREAD_MULTIPLE)` provides
MULTIPLE where the transport grants it, measured as M1 (the C2 library on
an `--enable-mt` UCX) and M3 (the C3 library). The version macros and
`shmem_info_get_version` say 1.4. The claim,
its conditions and the evidence run are in
[`docs/CONFORMANCE.md`](docs/CONFORMANCE.md). Usage is described in
[`openshmem-c/README.md`](openshmem-c/README.md).

**Progress.** Without hardware one-sided offload (e.g. UCX `tcp`, libfabric
`tcp;ofi_rxm`), the default build does **not** conform to OpenSHMEM
§Progress: a PE that computes without calling the library does not serve
its peers. The opt-in `progress-thread` feature adds a per-PE progress
thread that fixes this, at the cost of a worker mutex per operation on UCX
(on libfabric it adds no lock, #59). It is **not the default**. On
libfabric, `OPENSHMEM_RS_FI_PROGRESS=auto` (provider progress, verified at
init) is the other option. Transports with one-sided offload satisfy
§Progress without it, but only UCX shared memory on one host is measured
and part of the claim. UCX rc/dc and libfabric CXI/verbs are expected to
behave the same way, and libfabric providers other than `tcp;ofi_rxm` are
expected to behave like C3/C4 when they grant what those configurations
check at init; all of that is expected, not claimed.

## Native libraries

The crate requires native PMIx (>= 5.0 for the base API) and, per the
compile-time option, either UCX or libfabric. Set `PMIX_PREFIX` to the PMIx
installation, or leave it unset to use `pkg-config`, and make UCX discoverable
through `pkg-config` (or the binding's normal build configuration). For a
custom PMIx installation:

```bash
export PMIX_PREFIX=/path/to/openpmix
export LD_LIBRARY_PATH="$PMIX_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

Collectives are optional: enable `--features collectives` when UCC 1.8.0 is
installed and set `UCC_INCLUDE_DIR` and `UCC_LIB_DIR` (or set `UCC_PREFIX`). The
`ucc` dependency is feature-gated because there is no system `pkg-config` UCC
entry.

The source and destination of a collective are symmetric memory from
`symheap::malloc_slice`, and UCC works on it directly. Blocking collectives wait
before returning. The feature-gated `coll::*_nb`
variants return a `CollectiveRequest`; call `test()` to poll or `wait()` to
drive UCC progress to completion. Collective calls must be ordered across
threads: one that overlaps another thread's returns `Error::Usage`. A program
that calls them from several threads should use a UCX built with `--enable-mt`,
because UCC supports only single-threaded programs on any other UCX. UCX
tag-matching fallback collectives are not included yet and remain future work.

The CI checks compile and test the library without requiring a PMIx DVM or
daemon. DVM-backed integration tests require a PRRTE installation and its
corresponding `PATH` and `LD_LIBRARY_PATH` exports.

## Examples

Both examples require a live PMIx/PRRTE DVM and are intended for multi-PE runs.
See [docs/RDMA-RUNNING.md](docs/RDMA-RUNNING.md) for the environment checklist.

```bash
# Two-PE symmetric RMA put/get demonstration
prterun -np 2 -x PMIX_SIZE=2 cargo run --example ping_put_get

# N-PE UCC barrier demonstration
prterun -np 4 -x PMIX_SIZE=4 cargo run --features collectives --example barrier
```

The examples deliberately fail with a clear message when launched with the
wrong PE count or without the required `collectives` feature. Build them
without a DVM using `cargo check --examples`; use the collectives feature for
`barrier`'s full implementation.

See [docs/DESIGN.md](docs/DESIGN.md) for architecture and the implementation roadmap. For the manual multi-PE procedure on RDMA-capable hardware, see [docs/RDMA-RUNNING.md](docs/RDMA-RUNNING.md).
