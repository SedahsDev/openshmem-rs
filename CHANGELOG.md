# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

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
