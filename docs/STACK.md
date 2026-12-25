# The SedahsDev Rust HPC stack — layout, versions, and ownership

This is the contract for the six (seven) repositories that make up the
OpenSHMEM-for-Rust stack. `openshmem-rs` is the façade: it depends on the
sibling crates by path and is the only place that owns process lifecycle.
Consumers should clone all of them together; do not assume a sibling is at a
fixed relative path if you pin versions yourself.

## Clone layout

CI and the development workspace check the siblings out as subdirectories of
the workspace root (the names below are the clone/checkout names):

```
openshmem-rs/            <- this repo (façade; workspace root)
  openshmem-c/           <- C API (libopenshmem) workspace member
pmix-rs/                 <- PMIx client (dependency by path ../pmix-rs)
ucx-rs/                  <- UCX bindings + MultiWorker (dependency ../ucx-rs)
ucc-rs/                  <- UCC bindings (optional, `collectives` feature)
libfabric-rs/            <- libfabric bindings (dependency ../libfabric-rs)
gups-rs/                 <- GUPS micro-benchmark (separate; consumes openshmem)
osu-micro-benchmarks-rs/ <- OSU micro-benchmarks (separate; consumes openshmem)
```

`openshmem-rs`'s workspace is `[".", "openshmem-c"]`; the siblings are path
dependencies resolved from `../<repo>` at build time.

## Default branches

| Repo | Default branch |
|---|---|
| pmix-rs | `main` |
| ucx-rs | `master` |
| ucc-rs | `master` |
| openshmem-rs | `main` |
| gups-rs | `main` |
| osu-micro-benchmarks-rs | `master` |
| libfabric-rs | `main` |

Note: not every repo uses `main`. Clone the default branch per repo; do not
assume `main` everywhere. (Unifying these is a separate chore.)

## Native versions CI actually builds

Pinned in `openshmem-rs/.github/workflows/ci.yml`:

| Component | Version | Note |
|---|---|---|
| OpenPMIx | 5.0.7 | built from source in CI (Ubuntu 24.04 ships 4.x); pmix-rs requires >= 5 |
| UCC | 1.9.0 | pinned by sha256; ucc-rs committed bindings generated from it |
| libfabric | 1.22.0 | `FI_PREFIX=/opt/libfabric-1.22.0` |
| UCX | distro `libucx-dev` (1.16 on 24.04) | transports selected positively (`UCX_TLS=self,sm,tcp`) |

`pmix-rs` main requires PMIx >= 5; UCC's UCX dependency is >= 1.11.

## Feature flags

`openshmem-rs` (core):

- default = `ucx` (UCX backend via `ucx-sys`)
- `ucx` — UCX transport
- `libfabric` — libfabric transport (`transport::libfabric`)
- `collectives` — UCC collectives (UCX-only; refuses under libfabric)
- `device` — device support
- `openshmem-c` — the C API workspace member (builds `libopenshmem.{so,a}`)

`ucx-rs`: the root crate is `ucx-sys` (low-level bindings, no feature flags);
the `ucx-rs` wrapper layer is the thread-mode-aware worker/context API.

## License

- `openshmem-rs` — MIT
- `pmix-rs`, `ucx-rs`, `ucc-rs`, `gups-rs`, `osu-micro-benchmarks-rs` — BSD-3-Clause
- `libfabric-rs` — Apache-2.0

Exception to reconcile: `openshmem-rs` is MIT while its siblings are
BSD-3-Clause (and `libfabric-rs` is Apache-2.0). Either relicense `openshmem-rs`
to match or record why the façade differs. (See #34.)

## Lifecycle ownership

Only `openshmem::init` / `openshmem::finalize` (the openshmem-rs façade) may
call `PMIx_Init`/`PMIx_Finalize`, `ucp_init`/`ucp_cleanup`, or `ucc_init`/
`ucc_cleanup` in a process. Sibling crates expose their primitives but must not
initialize the process-level UCX/PMIx/UCC runtime on their own — that is what
keeps a single-process, single-runtime model true across the stack and what
makes the MULTIPLE / thread-mode story (#148-#152) coherent.

## Linking

This document is referenced from the façade README and, where a repo documents
its siblings, from that repo's README. The CI checkout tables should match the
branches and versions above.
