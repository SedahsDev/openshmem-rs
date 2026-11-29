# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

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
