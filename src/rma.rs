//! Typed RMA and AMO operations over the transport surface.
//!
//! The transport itself is a sealed internal abstraction
//! ([`crate::transport`], implemented by the compile-time-selected
//! backend — UCX under the default `ucx` feature, libfabric under
//! `libfabric`); this module is the crate's RMA/AMO API on top of it
//! and talks to the backend through that trait only.
//!
//! ## Atomic operations
//!
//! The typed atomic API follows the AMO surface the backends expose:
//! 32-bit and 64-bit integer families (`u32`/`i32` and `u64`/`i64`)
//! support add, xor, and, or, swap, and compare-and-swap. Fetch add,
//! xor, and, or, swap, and compare-and-swap are also provided.
//! Signed values preserve their two's-complement bit pattern when
//! converted to the unsigned backend operation.
//!
//! Neither backend exposes 8/16-bit or floating-point AMOs, nor
//! increment/decrement or fetch-only operations. Those operations are
//! deliberately not represented rather than emulated with non-atomic RMA.
//!
//! ### One atomic domain: every AMO goes through the transport (#72)
//!
//! Every AMO in this module — the strict, posted and fetching families
//! alike, **self-targeted ones included** — is issued through the
//! selected backend (UCX `ucp_atomic_*`; libfabric `fi_atomic`/
//! `fi_fetch_atomic`/`fi_compare_atomic`) on the endpoint the bootstrap
//! created for the target PE, which for the calling PE is the endpoint to
//! its own address. This crate never issues a CPU read-modify-write on
//! the local symmetric copy itself, whatever the PE, transport or
//! negotiated atomic mode. The transport may still implement the
//! operation as a CPU atomic (UCX's `self` and shared-memory lanes do,
//! see below); that stays one atomic domain only because every AMO on
//! the object takes the transport path. A CPU read-modify-write issued
//! by this crate beside the transport is not atomic with a NIC atomic
//! on the same word (UCX `UCX_ATOMIC_MODE=device` on rc/dc, libfabric
//! CXI), so a local fast path would split one object across two atomic
//! domains (§Execution Model, Atomicity Guarantees). An
//! RMA-to-self short-circuit (#64) may bypass the transport for put/get;
//! the AMO self path may not, and neither may AMO-built operations
//! (locks, collectives). The crate's `amo_guard` test (plain
//! `cargo test --lib`) is a lexical lint over the library sources: it
//! fails on the CPU-atomic read-modify-write shapes it lists (the std
//! `Atomic*` RMW methods, atomic builtins, path-qualified intrinsics,
//! inline assembly) outside its internal-counter allowlist, and its
//! module docs list the shapes it cannot see. Atomic loads of local
//! symmetric memory (wait/wait_until polling) are not AMOs and stay
//! allowed.
//!
//! ## Completion semantics: `atomic_*` vs `atomic_*_post`
//!
//! The `atomic_*` family is the strict surface: every call completes
//! its operation at the backend's strict completion point before
//! returning. That is over-strict for SHMEM, which only guarantees an
//! AMO is complete at the next `quiet`/`quiet_pe` — and the
//! per-operation wait it costs is real (it is the gap behind this
//! crate's GUPS shootout loss; see the `atomic_*_post` family).
//!
//! The `atomic_*_post` family has the SHMEM semantics: the operand
//! travels BY VALUE — the backend copies it before returning, so there
//! are no operand buffers to keep alive — and no per-operation wait
//! runs (UCX's `ucp_atomic_post` completes locally inside the call,
//! exactly OSHMEM's own per-op mechanism; libfabric's `fi_atomic`
//! queues the operation; its completion advances the CQ drain count
//! `quiet` waits out). Remote visibility is guaranteed at
//! `quiet`/`quiet_pe`: the backend's completion mechanism there (UCX:
//! the `ucp_ep_flush_nbx` + wait each endpoint performs; libfabric: the
//! wait for the CQ drain count to cover every posted operation, plus the
//! read fence when the provider lacks `FI_DELIVERY_COMPLETE`) completes
//! every outstanding posted operation, so after quiet returns every
//! posted AMO is remotely complete. There is nothing to track, poll,
//! or drain: no request ledger, no high-water bound, and `finalize`
//! needs no implicit posted-AMO quiet beyond the completion its
//! peer-close sequence already performs.
//!
//! `atomic_swap_post`/`atomic_cswap_post` are the exception: fetch
//! opcodes are not expressible with the fire-and-forget post surface,
//! so they fold onto the strict waiting family (`atomic_swap`/
//! `atomic_cswap` — complete-in-call, stricter than the post contract)
//! rather than keeping operand/reply-slot tracking machinery alive for
//! two rare operations outside the GUPS hot path.
//!
//! ## Non-blocking-implicit RMA: `putmem_nbi` / `getmem_nbi` (#77)
//!
//! §shmem_put_nbi / §shmem_get_nbi, handle-less and flush-driven like the
//! `atomic_*_post` family: the post returns no request and keeps none per
//! operation; [`quiet`] (and the barriers and `finalize`, which run one)
//! is the completion point — for a get, the point after which the bytes
//! are in the destination. [`fence`] orders the puts (§shmem_put_nbi:
//! "unless a call to `shmem_fence` is introduced between the two calls")
//! and is not their completion point. Unlike the post AMOs these move
//! caller memory without copying it, so the entry points are `unsafe`:
//! the source must stay unmodified, and the destination untouched, until
//! that completion point. The backends bound what may accumulate without
//! a quiet ([`crate::transport::NBI_OUTSTANDING_BOUND`]: reaching it
//! drains before the next post; only a failed drain is an error, and then
//! that post did not happen).
//!
//! Self-targeted AMOs run on the bootstrap's self endpoint like any
//! other (see "One atomic domain" above): with UCX 1.20 on a single
//! host, `UCX_PROTO_INFO=y` shows them on the `self` transport's 4- and
//! 8-byte atomic lane (`self/memory`; Ubuntu 24.04's UCX 1.16 picks the
//! same lane), and intra-node peers' AMOs on the `sysv`/`posix` UCT
//! atomic lane (`amo(sysv/memory posix/memory)`, measured with
//! `UCX_LOG_LEVEL=info` on UCX 1.20.1) — CPU atomics inside UCX in both
//! cases; the libfabric
//! loopback runs them through the provider. Atomic operations on
//! `ib`/`rc`-class transports require an AMO-capable transport.
//! Cross-PE atomic tests are DVM-gated.
//!
//! ## Addressing
//!
//! Every RMA and AMO routine names its remote object with a
//! [`SymAddr`] (taken as `impl Into<SymAddr>`): a symmetric region — the
//! heap or the executable's data segment — plus the byte offset from that
//! region's base. A plain `usize` converts as a **symmetric-heap offset**
//! (the addressing this module has always used, e.g.
//! `SymPtr::offset_from(heap_base)`); a local address — of a
//! `shmem_malloc` block or of a global/static variable — is translated by
//! [`crate::addr::resolve`], which is what the C API does for the remote
//! argument of every RMA and AMO routine (OpenSHMEM 1.3 §Memory Model).
//!
//! Every routine here bounds its range by the region the address names:
//! `[offset, offset + len)` must lie inside the user-visible heap
//! ([`crate::symheap::heap_capacity`] bytes) or inside the registered
//! data segment, or the call fails with [`Error::Usage`] before the
//! transport is reached. A raw heap offset therefore cannot reach the
//! library's internal block that is registered right past the user
//! capacity (the barrier and collective counters, #75/#80), which only
//! the library's own engines address, through the transport directly.
use crate::addr::SymAddr;
use crate::error::{Error, Result};
use crate::transport::{
    AmoOp, AmoPostOp, AmoWidth, Backend, FetchAmoOp, GetOpHandle, OutstandingRequests, PutOpHandle,
    Transport,
};
use std::sync::Arc;

#[cfg(test)]
mod tests {
    use super::*;
    // The progress call below needs the worker surface's trait in
    // scope under libfabric; under ucx the worker's INHERENT progress
    // method wins resolution, leaving this import unused there.
    #[allow(unused_imports)]
    use crate::transport::WorkerProgress;

    /// Run under a PMIx DVM: posts several concurrent putmem_nb/getmem_nb
    /// windows against a peer's symmetric heap — the concurrency the osu
    /// bandwidth bins measure — and verifies every window completes with the
    /// right bytes.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 PEs"]
    fn dvm_nb_rma_posts_concurrent_windows() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let peer = (pe + 1) % n;
        const WINDOWS: usize = 8;
        const WINDOW_BYTES: usize = 256;

        let ptr = crate::symheap::malloc(WINDOWS * WINDOW_BYTES).expect("symmetric window");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");

        // Post all put windows before completing any of them.
        let mut puts = (0..WINDOWS)
            .map(|window| {
                let payload = vec![window as u8; WINDOW_BYTES];
                crate::rma::putmem_nb(peer, &payload, offset + window * WINDOW_BYTES)
                    .expect("post put window")
            })
            .collect::<Vec<_>>();
        for (window, request) in puts.iter_mut().enumerate() {
            request.wait().expect("put window completes");
            assert_eq!(
                crate::rma::getmem(peer, offset + window * WINDOW_BYTES, WINDOW_BYTES).unwrap(),
                vec![window as u8; WINDOW_BYTES],
                "put window {window} must land in the peer's heap"
            );
        }

        // Post all get windows (reading back the blocks this PE put into the
        // peer's heap; put completion implies remote visibility, so the
        // content is deterministic) before completing any of them.
        let mut gets = (0..WINDOWS)
            .map(|window| {
                crate::rma::getmem_nb(peer, offset + window * WINDOW_BYTES, WINDOW_BYTES)
                    .expect("post get window")
            })
            .collect::<Vec<_>>();
        for (window, request) in gets.iter_mut().enumerate() {
            let observed = request.wait().expect("get window completes");
            assert_eq!(
                observed,
                vec![window as u8; WINDOW_BYTES],
                "get window {window} must read back this PE's put"
            );
        }
        // finalize() requires every nb request to be dropped first: a live
        // request co-owns the UCX worker through its `StWorker` clone, and
        // finalize tears the transport (worker, then context) down. Dropping
        // these AFTER finalize was the live-found SEGV: the last clone ran
        // `ucp_worker_destroy` against the freed context
        // (`uct_mm_iface_query`).
        drop(puts);
        drop(gets);
        crate::init::finalize().expect("PMIx finalize");
    }

    /// #42 second fix round: a completed nb request dropped before
    /// `finalize` must not SEGV. Every request co-owns the UCX worker via an
    /// `StWorker` clone; `finalize` waits for the teardown ledger to drain
    /// and then destroys worker before context, so a request dropped ahead
    /// of it can no longer run `ucp_worker_destroy` on a freed context (the
    /// live-found SEGV in `uct_mm_iface_query`). Single-rank loopback is
    /// sufficient: the crash was teardown-local, not peer-dependent.
    #[test]
    #[ignore = "requires a PMIx DVM (single-rank loopback is fine)"]
    fn dvm_finalize_after_completed_nb_request_does_not_segv() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let ptr = crate::symheap::malloc(8).expect("symmetric allocation");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        let mut put = crate::rma::putmem_nb(pe, &[0xAB; 8], offset).expect("post nb put");
        put.wait().expect("nb put completes");
        let observed = crate::rma::getmem(pe, offset, 8).expect("nb-free getmem still works");
        assert_eq!(observed, vec![0xAB; 8]);
        // The completed request's worker clone must be gone BEFORE the
        // transport drops — this is the contract finalize enforces.
        drop(put);
        crate::init::finalize().expect("finalize after a dropped nb request");
    }

    /// #94: a raw heap offset is bounded by the USER heap capacity on
    /// every offset-addressed entry point. The library's internal block
    /// (barrier and collective counters, #75/#80) is registered right past
    /// the capacity under the same remote key, so before #94 a Rust caller
    /// could read it with `getmem(pe, capacity, 1)` and write it with
    /// `putmem(pe, &[x], capacity)`; only the C path (through
    /// `addr::resolve`) was bounded.
    ///
    /// Asserts, on every PE against its ring successor (itself at np1):
    /// a range one byte past the capacity, or straddling it, is
    /// `Error::Usage` for blocking, nb and nbi RMA, typed get and the
    /// strict, posted and fetching AMOs; the last user byte and a
    /// zero-length range at the capacity (the resolver's empty address)
    /// still work; and the barrier engine, which addresses the internal
    /// block through the transport directly, still runs afterwards. The
    /// reads come first, so on a tree without the bound the test fails
    /// before any write lands in a peer's internal block.
    #[test]
    #[ignore = "requires a PMIx DVM (single-rank loopback is fine)"]
    fn dvm_raw_heap_offset_past_capacity_is_refused() {
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let peer = (me + 1) % n;
        let cap = crate::symheap::heap_capacity().expect("heap capacity");
        let usage = |what: &str, result: Result<()>| match result {
            Err(Error::Usage(_)) => {}
            other => panic!("{what}: expected Error::Usage, got {other:?}"),
        };
        // Reads first: harmless on a tree that lacks the bound.
        usage("getmem one byte past", getmem(peer, cap, 1).map(drop));
        usage("getmem straddling", getmem(peer, cap - 1, 2).map(drop));
        usage(
            "getmem_into one byte past",
            getmem_into(peer, cap, &mut [0_u8; 1]),
        );
        usage("getmem_nb one byte past", getmem_nb(peer, cap, 1).map(drop));
        usage(
            "typed get straddling",
            get::<u64>(peer, cap - 4, 1).map(drop),
        );
        usage(
            "offset overflowing usize",
            getmem(peer, usize::MAX, 1).map(drop),
        );
        let mut sink = [0_u8; 1];
        // SAFETY: `sink` outlives the quiet below; the call is refused
        // before anything is posted anyway.
        usage("getmem_nbi one byte past", unsafe {
            getmem_nbi(peer, cap, sink.as_mut_ptr(), 1)
        });
        usage(
            "atomic_fadd straddling",
            atomic_fadd::<u64>(peer, cap - 4, 1).map(drop),
        );
        // Writes: each refused before the transport is reached.
        usage("putmem one byte past", putmem(peer, &[0xEE], cap));
        usage("putmem straddling", putmem(peer, &[0xEE; 2], cap - 1));
        usage(
            "putmem_nb one byte past",
            putmem_nb(peer, &[0xEE], cap).map(drop),
        );
        let byte = [0xEE_u8];
        // SAFETY: `byte` outlives the quiet below; refused before posting.
        usage("putmem_nbi one byte past", unsafe {
            putmem_nbi(peer, byte.as_ptr(), 1, cap)
        });
        usage("atomic_add one byte past", atomic_add::<u64>(peer, cap, 1));
        usage(
            "atomic_add_post one byte past",
            atomic_add_post::<u64>(peer, cap, 1),
        );
        // In range: the last user byte and the empty range at the end.
        crate::barrier::barrier_all().expect("barrier before in-range access");
        putmem(peer, &[0x5A], cap - 1).expect("put the last user byte");
        quiet().expect("quiet");
        crate::barrier::barrier_all().expect("barrier after the put");
        assert_eq!(
            getmem(me, cap - 1, 1).expect("get the last user byte"),
            vec![0x5A]
        );
        assert!(
            getmem(peer, cap, 0)
                .expect("zero-length at the end")
                .is_empty()
        );
        putmem(peer, &[], cap).expect("zero-length put at the end");
        // The internal block is untouched and still serves the engine.
        crate::barrier::barrier_all().expect("barrier engine after refused calls");
        crate::init::finalize().expect("finalize");
    }

    /// #42 second fix round: `finalize` refuses to tear down while an nb
    /// request is still held, with a clear error and nothing destroyed —
    /// instead of racing the request's later `StWorker` drop against the
    /// freed UCX context. After the request is dropped, finalize succeeds.
    #[test]
    #[ignore = "requires a PMIx DVM (single-rank loopback is fine)"]
    fn dvm_finalize_rejects_a_held_nb_request_without_tearing_down() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let ptr = crate::symheap::malloc(8).expect("symmetric allocation");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        let mut put = crate::rma::putmem_nb(pe, &[0xCD; 8], offset).expect("post nb put");
        put.wait().expect("nb put completes");
        // finalize with the completed request still held: the bounded drain
        // times out (a single-threaded holder can never drop it while
        // finalize blocks), finalize reports a clear usage error, and the
        // state is left intact.
        let error = crate::init::finalize().expect_err("finalize must refuse a held request");
        assert!(
            matches!(error, crate::error::Error::Usage(_)),
            "finalize must name the held-request contract, got {error:?}"
        );
        // Nothing was torn down: the transport still serves RMA.
        let observed = crate::rma::getmem(pe, offset, 8).expect("state survived the refusal");
        assert_eq!(observed, vec![0xCD; 8]);
        drop(put);
        crate::init::finalize().expect("finalize after dropping the request");
    }

    /// Drive one UCX progress round while a test polls, as any active
    /// SHMEM program would (every SHMEM API call progresses the transport).
    ///
    /// A PE that only sleeps never services its incoming transport queues,
    /// and on this stack a quiescent PE stalls its PEERS: operations the
    /// transport could not complete inline wait for the destination to
    /// progress, so a sleeping poller deadlocks a predecessor's quiet or
    /// completion spin
    /// (observed on the 3-PE same-node DVM: one PE starved in its sleep
    /// loop held another PE's posted batch at zero for the whole 30 s
    /// deadline). The strict family has the same physics — `complete_amo`'s
    /// spin and `quiet`'s flush also wait for peer progress.
    fn progress_transport_once() {
        crate::init::with_hot(|hot| {
            hot.transport.with_worker(|worker| worker.progress());
            Ok(())
        })
        .expect("lifecycle state");
    }

    /// Distributed barrier over the library's own surface: every PE adds 1
    /// to PE0's counter slot and quiets, then polls the counter (with
    /// transport progress) until all `n_pes` increments are visible.
    ///
    /// A test must not let one PE reach `finalize` while a slower PE still
    /// holds operations addressed to it: `finalize` blocks this PE in the
    /// PMIx fence, and on a backend whose one-sided operations need the
    /// TARGET PE's application-side progress (the libfabric backend on
    /// `tcp;ofi_rxm` — same-host UCX jobs hide the same physics behind
    /// the sm transport's passive service) a fenced PE serves nothing,
    /// so the slower peer's pending operations can never complete. This
    /// barrier is where every PE proves it owes nothing AND that no peer
    /// still owes it anything before any PE tears down.
    ///
    /// Two phases, and the second is what makes the exit safe:
    ///
    /// 1. every PE adds 1 to PE0's counter and quiets, then polls the
    ///    counter (each `get` drives the transport) until all `n`
    ///    increments are visible — the classic settle round; every PE
    ///    is inside a progress-driving loop here, so peers' in-flight
    ///    operations complete;
    /// 2. every PE posts an "exiting" add to every OTHER PE's MARKS
    ///    slot — the 8 bytes at `counter_offset + 8`, a separate slot
    ///    so a slow PE's phase-1 polling can never observe phase-2
    ///    marks — and quiets (the marks are remotely applied), then
    ///    polls its OWN marks slot — through a self-`get`, which
    ///    drives progress but needs no peer's service — until it holds
    ///    all `n - 1` marks. A PE only proceeds to `finalize` once
    ///    every peer has proven (by a quiet-completed,
    ///    remotely-visible mark) that it is done with ALL of its
    ///    traffic, including the phase-1 reads: no peer can still be
    ///    waiting on this PE's progress when the finalize fence blocks
    ///    it.
    ///
    /// Callers allocate the counter as 16 bytes (the phase-1 counter
    /// plus the phase-2 marks slot).
    fn dvm_all_pes_settled(counter_offset: usize) {
        let marks_offset = counter_offset + 8;
        let n = crate::init::n_pes().expect("size") as usize;
        let pe = crate::init::my_pe().expect("rank") as usize;
        // Phase 1.
        crate::rma::atomic_add::<u64>(0, counter_offset, 1).expect("barrier counter add");
        crate::rma::quiet().expect("barrier quiet completes the counter add");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        loop {
            let count = crate::rma::get::<u64>(0, counter_offset, 1).expect("barrier counter")[0];
            if count >= n as u64 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "barrier never reached {n} (saw {count})"
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // Phase 2: the exit witness (every mark quiet-complete and
        // remotely visible before this PE starts watching for it).
        for peer in 0..n {
            if peer != pe {
                crate::rma::atomic_add::<u64>(peer, marks_offset, 1)
                    .expect("exit-witness mark add");
            }
        }
        crate::rma::quiet().expect("exit-witness quiet completes the marks");
        let expected = n as u64 - 1;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        loop {
            // A self-get: drives this PE's transport progress (it is
            // still serving peers that are posting marks) and observes
            // the marks in this PE's OWN slot — no peer's service is
            // needed, so the poll cannot strand on a fenced peer.
            let count = crate::rma::get::<u64>(pe, marks_offset, 1).expect("exit witness")[0];
            if count >= expected {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "exit witness never reached {expected} (saw {count})"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Run under a PMIx DVM with at least 2 AMO-capable PEs (e.g.
    /// `prterun -np 2 ... cargo test -- --ignored dvm_atomic_posts`).
    ///
    /// Posts a batch of AMOs with NO quiet between posts, then makes
    /// `quiet` the remote-visibility point and verifies the VALUES:
    /// every PE posts `AMOS` adds of 1 to its successor's slot, so after
    /// quiet each PE's own slot must read exactly `AMOS` (remote
    /// completion from the predecessor, observed locally) and a `get` from the
    /// successor's slot must read exactly `AMOS` too (this PE's posts are
    /// remotely complete). This is the SHMEM contract the `_post` family
    /// exists for: with the flush-driven design (`ucp_atomic_post` +
    /// quiet's `ucp_ep_flush_nbx`) there is no ledger to inspect — the
    /// test asserts the quiet semantics itself, the values.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs"]
    fn dvm_atomic_posts_complete_at_quiet() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let peer = (pe + 1) % n;
        const AMOS: usize = 4_096;
        let ptr = crate::symheap::malloc(8).expect("symmetric target");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        // Barrier counter (see `dvm_all_pes_settled`); allocated in the same
        // sequence on every PE so the offsets match.
        let counter = crate::symheap::malloc(16)
            .expect("symmetric barrier counter (phase-1 counter + phase-2 marks)");
        let counter_offset =
            crate::symheap::SymPtr::offset_from(counter, crate::symheap::heap_base().unwrap())
                .expect("counter offset");

        // The batch: every post is a `ucp_atomic_post` (locally complete
        // inside the call, no request handle, nothing to track) and remote
        // visibility stays deferred until quiet — no completion wait the
        // caller can observe happens between posts.
        for _ in 0..AMOS {
            crate::rma::atomic_add_post::<u64>(peer, offset, 1).expect("post AMO");
        }

        // Completion point: quiet's endpoint flushes complete every posted
        // AMO remotely (origin AND target — the flush contract).
        crate::rma::quiet().expect("quiet completes the posted AMOs");

        // My own slot received the predecessor's AMOS adds; quiet on the
        // predecessor guarantees they are remotely complete, so the local
        // read is deterministic (poll only against a slow predecessor).
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local target pointer");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let observed = unsafe { *(local as *const u64) };
            if observed == AMOS as u64 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "predecessor's posted adds never landed (saw {observed})"
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        // And my own posts are remotely complete: a get from the successor's
        // slot reads exactly what quiet guaranteed.
        let observed = crate::rma::get::<u64>(peer, offset, 1).expect("read successor slot");
        assert_eq!(observed, vec![AMOS as u64]);
        // No PE may finalize while a peer still holds ops for it.
        dvm_all_pes_settled(counter_offset);
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Decision #72 contention test (§Execution Model, Atomicity
    /// Guarantees). Run under a PMIx DVM with at least 2 AMO-capable PEs
    /// (gated at np2, np3 and np4).
    ///
    /// Every PE — PE 0, the counters' OWNER, included, so PE 0's AMOs are
    /// self-targeted — interleaves `ROUNDS` strict fetch-adds
    /// (`atomic_fadd`) and `ROUNDS` posted adds (`atomic_add_post`) of 1
    /// on ONE 64-bit counter on PE 0, and the same on ONE 32-bit counter
    /// on PE 0, then quiets and meets the others in a barrier.
    ///
    /// What it ASSERTS, per width:
    /// * the exact total `2 * n_pes * ROUNDS`, read by every PE through
    ///   the library (PE 0's read is a self-`get`) and by PE 0 from its
    ///   local copy;
    /// * every fetch-add returned a distinct pre-value below the total
    ///   (all `n_pes * ROUNDS` fetched values are gathered on PE 0) and
    ///   each PE's own fetches strictly increase — a lost or doubled
    ///   update from a non-atomic path shows up as a short total or a
    ///   duplicate fetch;
    /// * the 32-bit adds never carry into the neighbouring 32 bits.
    ///
    /// What it does NOT prove: that the owner's AMOs were routed through
    /// the transport. On Beast's default UCX 1.20 every one of these AMOs
    /// already executes as a CPU atomic on PE 0's memory
    /// (`UCX_PROTO_INFO=y`: the self endpoint's atomics take the `self`
    /// transport's `self/memory` lane, the intra-node peers' take the
    /// `amo(sysv/memory posix/memory)` UCT lane, whose mm transports apply
    /// CPU atomics to the mapped peer segment; under
    /// `UCX_ATOMIC_MODE=device` they move to `amo_am(sysv/memory)`, whose
    /// target-side handler applies `ucs_atomic_*` — ucx
    /// `src/ucp/rma/amo_sw.c`), so a CPU-atomic owner
    /// fast path would sit in the SAME atomic domain and still pass here;
    /// that bypass is what the `amo_guard` source lint forbids. A domain
    /// split is only observable with NIC atomics (`UCX_ATOMIC_MODE=device`
    /// on rc/dc hardware), and a non-atomic bypass is caught
    /// probabilistically (it needs a racing interleaving), not
    /// deterministically.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs"]
    fn dvm_amo_contention_every_pe_including_owner() {
        const ROUNDS: usize = 2_048;
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        // At np1 every AMO is self-targeted and nothing contends: that
        // would be a pass that proves nothing about contention.
        assert!(n >= 2, "contention test needs at least 2 PEs, got {n}");
        let base = || crate::symheap::heap_base().unwrap();
        let offset_of = |ptr| crate::symheap::SymPtr::offset_from(ptr, base()).expect("offset");
        // Same allocation sequence on every PE, so the offsets match.
        // counters: [u64 counter][u32 counter][u32 guard word]
        let counters = crate::symheap::malloc(16).expect("symmetric counters");
        let c64 = offset_of(counters);
        let c32 = c64 + 8;
        let guard32 = c64 + 12;
        // PE 0 gathers every PE's fetched values: PE p writes its ROUNDS
        // values at index p * ROUNDS (u64 for both widths).
        let gather_bytes = n * ROUNDS * 8;
        let fetched64 = crate::symheap::malloc(gather_bytes).expect("symmetric gather (64)");
        let fetched32 = crate::symheap::malloc(gather_bytes).expect("symmetric gather (32)");
        // Three barriers (see `dvm_all_pes_settled`): start, end, exit.
        let barriers: Vec<usize> = (0..3)
            .map(|_| offset_of(crate::symheap::malloc(16).expect("symmetric barrier counter")))
            .collect();

        // Zero the owner's counters before anyone adds (the start barrier
        // orders this before every PE's first AMO).
        let local = crate::symheap::malloc_local_ptr(counters).expect("local counters");
        unsafe { std::ptr::write_bytes(local, 0, 16) };
        dvm_all_pes_settled(barriers[0]);

        let mut mine64 = Vec::with_capacity(ROUNDS);
        let mut mine32 = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            mine64.push(atomic_fadd::<u64>(0, c64, 1).expect("fetch-add 64"));
            atomic_add_post::<u64>(0, c64, 1).expect("posted add 64");
            mine32.push(u64::from(
                atomic_fadd::<u32>(0, c32, 1).expect("fetch-add 32"),
            ));
            atomic_add_post::<u32>(0, c32, 1).expect("posted add 32");
        }
        // Each fetch-add completes in-call before the next is issued and
        // the counter only grows, so a PE's own fetches strictly increase.
        for (width, mine) in [(64, &mine64), (32, &mine32)] {
            if let Some(i) = mine.windows(2).position(|w| w[0] >= w[1]) {
                panic!(
                    "PE {pe}: {width}-bit fetch {} = {} is not above fetch {} = {}",
                    i + 1,
                    mine[i + 1],
                    i,
                    mine[i]
                );
            }
        }
        put::<u64>(0, &mine64, offset_of(fetched64) + pe * ROUNDS * 8).expect("gather 64");
        put::<u64>(0, &mine32, offset_of(fetched32) + pe * ROUNDS * 8).expect("gather 32");
        // Completes this PE's posted adds and gathers remotely before the
        // barrier; after it every PE's traffic to PE 0 is complete.
        quiet().expect("quiet completes the contention batch");
        dvm_all_pes_settled(barriers[1]);

        let total = (2 * n * ROUNDS) as u64;
        assert_eq!(
            get::<u64>(0, c64, 1).expect("read 64")[0],
            total,
            "PE {pe}: 64-bit total"
        );
        assert_eq!(
            get::<u32>(0, c32, 1).expect("read 32")[0] as u64,
            total,
            "PE {pe}: 32-bit total"
        );
        assert_eq!(
            get::<u32>(0, guard32, 1).expect("read guard")[0],
            0,
            "32-bit add carried"
        );
        if pe == 0 {
            // The owner's local copy agrees with what the transport reads.
            let local64 = unsafe { std::ptr::read_volatile(local as *const u64) };
            let local32 = unsafe { std::ptr::read_volatile(local.add(8) as *const u32) };
            assert_eq!(local64, total, "owner's local 64-bit copy");
            assert_eq!(u64::from(local32), total, "owner's local 32-bit copy");
            for (width, gathered) in [(64, fetched64), (32, fetched32)] {
                let ptr = crate::symheap::malloc_local_ptr(gathered).expect("local gather");
                let mut values =
                    unsafe { std::slice::from_raw_parts(ptr as *const u64, n * ROUNDS) }.to_vec();
                values.sort_unstable();
                if let Some(i) = values.windows(2).position(|w| w[0] == w[1]) {
                    panic!(
                        "{width}-bit: two fetch-adds returned the same value {}",
                        values[i]
                    );
                }
                let max = values.last().copied().unwrap_or(0);
                assert!(
                    max < total,
                    "{width}-bit: fetched {max}, total is only {total}"
                );
            }
            eprintln!(
                "dvm_amo_contention_every_pe_including_owner: n_pes={n} rounds={ROUNDS} \
                 total={total} (64- and 32-bit), {} distinct fetches per width",
                n * ROUNDS
            );
        }
        // No PE may finalize while a peer still holds ops for it.
        dvm_all_pes_settled(barriers[2]);
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Run under a PMIx DVM with at least 2 AMO-capable PEs. Verifies
    /// `quiet_pe` as a scoped completion point: after posting a batch to
    /// the successor only, `quiet_pe(peer)` must flush that endpoint so
    /// every posted update is remotely complete — with the flush-driven
    /// design the proof is the VALUE: the predecessor's batch must be
    /// fully visible in my own slot (nothing else would flush it).
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs"]
    fn dvm_quiet_pe_completes_posted_amos() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let peer = (pe + 1) % n;
        const AMOS: usize = 1_024;
        let ptr = crate::symheap::malloc(8).expect("symmetric target");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        // Barrier counter (see `dvm_all_pes_settled`).
        let counter = crate::symheap::malloc(16)
            .expect("symmetric barrier counter (phase-1 counter + phase-2 marks)");
        let counter_offset =
            crate::symheap::SymPtr::offset_from(counter, crate::symheap::heap_base().unwrap())
                .expect("counter offset");
        // Zero the local target first so the expected value is exact.
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local target pointer");
        unsafe { (local as *mut u64).write(0) };

        for _ in 0..AMOS {
            crate::rma::atomic_xor_post::<u64>(peer, offset, 0x55).expect("post AMO");
        }
        crate::rma::quiet_pe(peer).expect("quiet_pe flushes and completes");
        // The predecessor's xor posts landed in my slot: AMOS xors of
        // 0x55 into 0. Quiet_pe on the predecessor guarantees completion.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let expected = if AMOS % 2 == 0 { 0 } else { 0x55 };
        loop {
            let observed = unsafe { *(local as *const u64) };
            if observed == expected {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "predecessor's posted xors never landed (saw {observed:#x})"
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // No PE may finalize while a peer still holds ops for it.
        dvm_all_pes_settled(counter_offset);
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Run under a PMIx DVM with at least 3 AMO-capable PEs. Exercises
    /// `quiet_pe`'s scoping with MIXED-PE posted work: PE0 posts a burst
    /// to PE1 and then ONE post to PE2, then `quiet_pe(2)` must complete
    /// the PE2 work. What this test ASSERTS is the scoped value contract:
    /// a get of PE2's slot returns the posted add immediately after
    /// `quiet_pe(2)`, and both PEs' slots hold their exact expected
    /// values after the later full `quiet`.
    ///
    /// What it does NOT assert: that PE1's burst was still incomplete
    /// when `quiet_pe(2)` returned. On this host's sm transport every post
    /// completes inline inside `ucp_atomic_post`, and any flush wait
    /// progresses the whole worker (retiring other endpoints' ops as a
    /// side effect), so incompleteness is not observable here. The
    /// non-coupling property is STRUCTURAL — `ucp_ep_flush_nbx` waits on
    /// that one endpoint's outstanding set and there is no shared queue
    /// to couple PEs (the #45 front-only-drain failure mode). A coupling
    /// regression manifests as `quiet_pe(2)` hanging on PE1's in-flight
    /// work; on an inline-completing transport that hang detector is
    /// vacuous, and this test then proves only the value contract above.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 3 AMO-capable PEs"]
    fn dvm_quiet_pe_completes_only_its_target() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        if n < 3 {
            // The mixed-PE case needs two distinct foreign PEs; below 3
            // every post is same-PE or loopback, so skip instead of
            // proving a weaker claim.
            eprintln!(
                "dvm_quiet_pe_completes_only_its_target: needs >= 3 PEs, \
                 skipping (saw {n})"
            );
            crate::init::finalize().expect("PMIx finalize");
            return;
        }
        const BURST: usize = 4_096;
        // Same allocation sequence on every PE so the offsets match.
        let ptr = crate::symheap::malloc(8).expect("symmetric target");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        let counter = crate::symheap::malloc(16)
            .expect("symmetric barrier counter (phase-1 counter + phase-2 marks)");
        let counter_offset =
            crate::symheap::SymPtr::offset_from(counter, crate::symheap::heap_base().unwrap())
                .expect("counter offset");
        // Zero the local slot first so the expected values are exact.
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local target pointer");
        unsafe { (local as *mut u64).write(0) };

        if pe == 0 {
            // Burst to PE1 first, then ONE post to PE2.
            for _ in 0..BURST {
                crate::rma::atomic_add_post::<u64>(1, offset, 1).expect("burst post to PE1");
            }
            crate::rma::atomic_add_post::<u64>(2, offset, 1).expect("post to PE2");
            // The assertion under test: quiet_pe(2) flushes ONLY PE2's
            // endpoint. A design that coupled quiet_pe(2) to PE1's
            // in-flight work (the #45 front-only-drain failure mode)
            // hangs HERE; the flush-driven design returns as soon as
            // PE2's own outstanding set is empty.
            let started = std::time::Instant::now();
            crate::rma::quiet_pe(2).expect("quiet_pe(2) ignores PE1's burst");
            eprintln!("quiet_pe(2) returned in {:?}", started.elapsed());
            // Remote completion of the single post: quiet_pe(2)'s flush
            // guarantees it, so a get through the library must see it.
            let observed = crate::rma::get::<u64>(2, offset, 1).expect("read PE2 slot");
            assert_eq!(observed[0], 1, "PE2's posted add landed remotely");
        }

        // Every PE settles: full quiet completes the remaining burst and
        // proves where the adds landed. After the settled barrier all
        // posts are complete everywhere, so the local reads are
        // deterministic: PE1's slot received the BURST, PE2's slot the
        // single add, PE0's nothing.
        crate::rma::quiet().expect("quiet completes the rest");
        dvm_all_pes_settled(counter_offset);
        let expected: u64 = if pe == 1 {
            BURST as u64
        } else if pe == 2 {
            1
        } else {
            0
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let observed = unsafe { *(local as *const u64) };
            if observed == expected {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "posted adds never landed on PE{pe} (saw {observed}, want {expected})"
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // No PE may finalize while a peer still holds ops for it.
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Micro-benchmark for the PR's claim: the per-operation spin in the
    /// strict `atomic_*` family is the cost, the `_post` family removes it.
    /// Run under a PMIx DVM with 2 PEs and `--nocapture`:
    ///
    /// ```text
    /// prterun -np 2 ... cargo test dvm_atomic_post_vs_waiting -- --ignored --nocapture
    /// ```
    ///
    /// Times the post loop and its `quiet` separately for both families, so
    /// the completion cost each family cannot skip is measured honestly:
    /// with the flush-driven design the posted family's per-op cost is
    /// the `ucp_atomic_post` call itself (libucp's internal local-completion
    /// wait), and remote completion is the single `quiet` flush; the strict
    /// family pays the per-operation request wait wherever UCX does not
    /// complete the AMO inline. Not a committed probe: it also asserts the
    /// posted values, so it fails rather than silently producing numbers.
    ///
    /// Transport caveat, learned on the 2-PE same-node DVM: over the sm
    /// transport both families complete locally without a spin, so the
    /// posted family's win there is the removed request/ledger bookkeeping
    /// (see the PR body for the measured numbers). The wait the design
    /// removes is real where the AMO does not complete inline — the
    /// transports and batch sizes the GUPS shootout exercises.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs"]
    fn dvm_atomic_post_vs_waiting_microbenchmark() {
        use std::time::Instant;
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let peer = (pe + 1) % n;
        // 100k per batch is the two-PE number the PR quotes. At 3+ PEs on
        // one node the same flood trips a PRE-EXISTING sm-transport stall
        // that is not this family's regression: a control run with the
        // strict family in BOTH batches stalls identically, a rank's
        // `quiet` flush never completing while its peers progress. 10k
        // per batch keeps the 3-PE ring green (verified over repeated
        // runs).
        let ops = if n > 2 { 10_000 } else { 100_000 };
        // The two PEs' loops couple through the shared transport, so a
        // single-shot comparison is order-biased (measured: whichever
        // family runs first is slower). Alternate the order for a few
        // rounds and report every round; the medians are the number to
        // quote.
        const ROUNDS: usize = 3;
        // Two slots: [0] for the posted family, [8] for the waiting family.
        let ptr = crate::symheap::malloc(16).expect("symmetric targets");
        let offset = crate::symheap::SymPtr::offset_from(ptr, crate::symheap::heap_base().unwrap())
            .expect("offset");
        // Barrier counter (see `dvm_all_pes_settled`).
        let counter = crate::symheap::malloc(16)
            .expect("symmetric barrier counter (phase-1 counter + phase-2 marks)");
        let counter_offset =
            crate::symheap::SymPtr::offset_from(counter, crate::symheap::heap_base().unwrap())
                .expect("counter offset");
        let target = crate::symheap::malloc_local_ptr(ptr).expect("local targets pointer");
        let slots = unsafe { std::slice::from_raw_parts(target as *const u64, 2) };

        for round in 0..ROUNDS {
            // Round 0 warms up; later rounds alternate which family goes
            // first so the order bias cancels in the medians.
            let posted_first = round % 2 == 1;
            let run_strict = || {
                let start = Instant::now();
                for _ in 0..ops {
                    crate::rma::atomic_add::<u64>(peer, offset + 8, 1).expect("waiting AMO");
                }
                let posts = start.elapsed();
                let start = Instant::now();
                crate::rma::quiet().expect("quiet completes the waiting batch");
                (posts, start.elapsed())
            };
            let run_posted = || {
                let start = Instant::now();
                for _ in 0..ops {
                    crate::rma::atomic_add_post::<u64>(peer, offset, 1).expect("post AMO");
                }
                let posts = start.elapsed();
                let start = Instant::now();
                crate::rma::quiet().expect("quiet completes the batch");
                (posts, start.elapsed())
            };
            let (strict, posted) = if posted_first {
                let posted = run_posted();
                let strict = run_strict();
                (strict, posted)
            } else {
                let strict = run_strict();
                let posted = run_posted();
                (strict, posted)
            };
            println!(
                "PE {pe} round {round} ({} first): \
                 {ops} atomic_add_post = {:.0} ns/op + quiet {:?} | \
                 {ops} atomic_add = {:.0} ns/op + quiet {:?}",
                if posted_first { "posted" } else { "strict" },
                posted.0.as_nanos() as f64 / ops as f64,
                posted.1,
                strict.0.as_nanos() as f64 / ops as f64,
                strict.1,
            );
        }
        println!(
            "PE {pe}: posted family = ucp_atomic_post per op (local completion inside libucp) \
             + one flush at quiet; no ledger exists"
        );

        // Correctness under measurement: my own slots each received
        // ROUNDS × OPS adds from the predecessor (every batch was
        // quiet-completed).
        let expected = (ROUNDS * ops) as u64;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if slots[0] == expected && slots[1] == expected {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "measured adds never landed (saw [{}, {}], expected {expected})",
                slots[0],
                slots[1]
            );
            progress_transport_once();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // No PE may finalize while a peer still holds ops for it.
        dvm_all_pes_settled(counter_offset);
        crate::init::finalize().expect("PMIx finalize");
    }
}

/// Private sealing marker so the impl set of [`Pod`] is closed to this crate.
///
/// Soundness of [`pod_as_bytes`] — reinterpreting `&[T]` as `&[u8]` and sending
/// the object representation over the wire — depends on every `Pod` being one of
/// the ten native-endian scalars below (no padding, `encode` == object
/// representation). A non-sealed `Pod` could be implemented downstream for a
/// struct with internal padding, making the raw-byte view read uninitialized
/// bytes from safe code (UB), or for a type whose `encode` differs from its
/// in-memory layout (silent data corruption). Sealing closes that set.
mod private {
    pub trait Sealed {}
}

/// Plain-old-data supported by the typed RMA interface.
///
/// **Sealed** — implementations are closed to the crate (the ten scalar types
/// `u8/i8/u16/i16/u32/i32/u64/i64/f32/f64`). This is what lets `put` view
/// `&[T]` as native-endian wire bytes soundly.
pub trait Pod: Copy + Sized + private::Sealed {
    const SIZE: usize;
    fn encode(self, dst: &mut Vec<u8>);
    fn decode(src: &[u8]) -> Result<Self>;
    #[cfg(feature = "collectives")]
    fn ucc_datatype() -> ucc::collective::DataType;
    #[cfg(feature = "collectives")]
    fn reduction_supported(op: ucc::collective::UccReductionOp) -> bool;
}

macro_rules! pod_types {
    ($($ty:ty => $size:expr => $ucc:expr => $reduce:expr),+ $(,)?) => {$ (
        impl private::Sealed for $ty {}
        impl Pod for $ty {
            const SIZE: usize = $size;
            fn encode(self, dst: &mut Vec<u8>) { dst.extend_from_slice(&self.to_ne_bytes()); }
            fn decode(src: &[u8]) -> Result<Self> {
                let bytes: [u8; $size] = src.try_into().map_err(|_| Error::Internal("invalid typed RMA byte count"))?;
                Ok(<$ty>::from_ne_bytes(bytes))
            }
            #[cfg(feature = "collectives")]
            fn ucc_datatype() -> ucc::collective::DataType { $ucc }
            #[cfg(feature = "collectives")]
            fn reduction_supported(op: ucc::collective::UccReductionOp) -> bool { $reduce(op) }
        }
    )+ };
}

pod_types!(
    u8 => 1 => ucc::collective::DataType::Uint8 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    i8 => 1 => ucc::collective::DataType::Int8 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    u16 => 2 => ucc::collective::DataType::Uint16 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    i16 => 2 => ucc::collective::DataType::Int16 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    u32 => 4 => ucc::collective::DataType::Uint32 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    i32 => 4 => ucc::collective::DataType::Int32 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    u64 => 8 => ucc::collective::DataType::Uint64 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    i64 => 8 => ucc::collective::DataType::Int64 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max | ucc::collective::UccReductionOp::Band | ucc::collective::UccReductionOp::Bor | ucc::collective::UccReductionOp::Bxor),
    f32 => 4 => ucc::collective::DataType::Float32 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max),
    f64 => 8 => ucc::collective::DataType::Float64 => |op| matches!(op, ucc::collective::UccReductionOp::Sum | ucc::collective::UccReductionOp::Min | ucc::collective::UccReductionOp::Max),
);

/// Resolve a PE and symmetric address to a peer connection and the
/// [`SymAddr`] the transport's data-plane methods take, through the
/// immutable hot snapshot.
///
/// Peer lookup is ONE dense-array index (the snapshot's `peers` table is
/// indexed by PE number), not a `BTreeMap` walk — this helper runs on every
/// RMA/AMO call. The address is passed to the backend UNtranslated (how a
/// peer's region is addressed from an offset is backend-owned; see the
/// `crate::transport` module docs); the range check here is the
/// backend-independent geometry guarantee: `[offset, offset + len)` lies
/// inside the region the address names — the user-visible heap
/// (`heap_capacity`, which excludes the internal block registered past
/// it) or the data segment (`data_size`) — see [`in_region`]. It replaced
/// the overflow-only check this helper made before #94 (the cost of the
/// added region-size compare is recorded in the #94 PR).
///
/// A data-segment address on a peer that runs a different executable is
/// refused here, before the transport is reached: static and global
/// variables are symmetric only between PEs of the same executable
/// (§shmem_addr_accessible; the bootstrap records the per-peer
/// [`crate::bootstrap::PeerConnection::same_executable`] flag, #76).
#[inline]
fn hot_peer_and_target(
    hot: &crate::init::HotContext,
    pe: usize,
    target: SymAddr,
    len: usize,
) -> Result<(&crate::bootstrap::PeerConnection<Backend>, SymAddr)> {
    let pe = u32::try_from(pe).map_err(|_| Error::Usage("PE number is out of range"))?;
    let peer = hot
        .peers
        .get(pe as usize)
        .and_then(|peer| peer.as_ref())
        .ok_or(Error::Usage("PE number is not in the job"))?;
    if !crate::addr::segment_accessible(target.segment(), peer.same_executable) {
        return Err(Error::Usage(
            "the target PE runs a different executable: global and static \
             variables are symmetric only between PEs running the same \
             executable file (OpenSHMEM 1.3 shmem_addr_accessible); use \
             symmetric-heap memory for cross-executable access",
        ));
    }
    if !in_region(hot, target, len) {
        return Err(Error::Usage(
            "RMA range lies outside the symmetric heap or data segment",
        ));
    }
    Ok((peer, target))
}

/// Whether the symmetric range `[target, + len)` lies inside this PE's
/// user-visible region for `target`'s segment: `heap_capacity` bytes of
/// heap (NOT the internal block registered past it) or `data_size` bytes
/// of data segment — the bound [`crate::addr::resolve`] applies to the C
/// shim's pointers. Every PE has the same region sizes (the bootstrap
/// checks the heap capacity; PEs of one executable register equal data
/// segments), so the bound holds on the target too.
///
/// An offset that does not fit in `usize`, or an end that overflows, is
/// outside. A zero-length range at the region's end (the resolver's
/// "empty address", `SymAddr::heap(capacity)`) is inside.
#[inline(always)]
fn in_region(hot: &crate::init::HotContext, target: SymAddr, len: usize) -> bool {
    let size = match target.segment() {
        crate::addr::Segment::Heap => hot.heap_capacity,
        crate::addr::Segment::Data => hot.data_size,
    };
    usize::try_from(target.offset())
        .ok()
        .and_then(|offset| offset.checked_add(len))
        .is_some_and(|end| end <= size)
}

/// Put raw bytes at the symmetric address `dst` (heap or data segment;
/// see the module's *Addressing*) on PE `dst_pe`.
///
/// The backend completes the transfer before returning (its blocking
/// window: the source borrow ends at return — the UCX owned-RMA API
/// takes the source by value, so the borrowed slice is copied for the
/// duration; libfabric posts `fi_write` and waits the per-op
/// completion).
///
/// Lock cost: zero on the path `shmem_init` publishes. This function
/// does not load the thread level, does not take a lock, and does not
/// look up the context registry. One `Acquire` load of the hot snapshot,
/// then the existing transport call. That call is lock-free when the
/// published worker is `StWorker`. A Serialized worker, published only
/// by `init_thread(SERIALIZED)` / `init_thread(MULTIPLE)` or by the
/// `progress-thread` feature, takes the worker mutex inside the
/// transport; this function does not. `shmem_init` (FUNNELED) must not
/// grow a lock, an atomic RMW, or a thread here. The default context's
/// bookkeeping is `OneThread` state (`crate::transport::state`: plain
/// `Cell` loads and stores, chosen by type, not by a runtime branch); the
/// `Shareable` model's atomics and mutexes are never instantiated on
/// this path.
pub fn putmem(dst_pe: usize, bytes: &[u8], dst: impl Into<SymAddr>) -> Result<()> {
    // No-ctx hot path (D1): do not load the thread level, do not take a
    // lock, do not consult the context registry. One snapshot load.
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, dst_pe, dst.into(), bytes.len())?;
        hot.transport.put_blocking(&peer.ep, bytes, target)
    })
}

/// Get raw bytes from the symmetric address `src` on PE `src_pe`.
///
/// The bytes are in the returned buffer when this returns (the
/// backend's blocking window completes the transfer first).
pub fn getmem(src_pe: usize, src: impl Into<SymAddr>, len: usize) -> Result<Vec<u8>> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, src_pe, src.into(), len)?;
        let mut bytes = vec![0_u8; len];
        if bytes.is_empty() {
            return Ok(bytes);
        }
        hot.transport.get_blocking(&peer.ep, &mut bytes, target)?;
        Ok(bytes)
    })
}

/// Get raw bytes from the symmetric address `src` on PE `src_pe` into a
/// caller buffer.
///
/// The allocation-free form of [`getmem`] (the C `shmem_getmem` surface
/// writes into caller memory, so a returned `Vec` would cost a copy and an
/// allocation per call). `dst.len()` bytes are read starting at
/// `src`; the bytes are in `dst` when this returns (the backend's
/// blocking window completes the transfer first).
pub fn getmem_into(src_pe: usize, src: impl Into<SymAddr>, dst: &mut [u8]) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, src_pe, src.into(), dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        hot.transport.get_blocking(&peer.ep, dst, target)
    })
}

/// A teardown-ledger slot released by its own `Drop`.
///
/// Stored as the **last** field of a non-blocking request (declared after
/// `worker`), so the drop order is: the in-flight fail-safe (in
/// `Drop::drop`, while the worker is alive), then the request's `StWorker`
/// clone is destroyed, and only then does the slot release. A zero ledger
/// count therefore guarantees that no request worker clone can outlive the
/// UCX context — the invariant `crate::init::finalize`'s drain relies on.
/// (Releasing inside `Drop::drop` instead would publish count == 0 while
/// the clone is still in the field: a finalize on the owning thread would
/// tear the context down and the field drop would then run
/// `ucp_worker_destroy` on freed memory.)
#[derive(Debug)]
struct LedgerSlot(Arc<OutstandingRequests>);

impl Drop for LedgerSlot {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// A posted non-blocking `putmem`, owning its in-flight source buffer.
///
/// Posted by [`putmem_nb`]. The request holds two things:
///
/// * the backend's posted-put handle
///   ([`Transport::PutOp`](crate::transport::Transport) — the raw UCX
///   request plus the owned source buffer and worker clone, or
///   libfabric's context-correlated `fi_write`), and
/// * a clone of the transport's `OutstandingRequests` teardown ledger,
///   released in `Drop` so [`crate::init::finalize`] can prove no
///   request outlives the backend resources it was posted on.
///
/// ## Single-thread contract on the FUNNELED worker
///
/// On the FUNNELED / SINGLE path the handle is only ever touched **on
/// the PE's init thread**: that worker is UCX `ThreadMode::Single` with
/// no mutex, so testing or dropping this request from another thread is
/// **undefined behavior**. The pre-Single review invariant that a held
/// request could be tested or dropped from any thread no longer holds
/// on that path. At SERIALIZED the worker mutex would cover a worker
/// touch, but this handle stays `!Send` and must still be polled on the
/// thread that holds it. This slice does not revive cross-thread
/// request testing. Poll with [`Self::test`] or drive to completion
/// with [`Self::wait`].
///
/// ## Progress guarantee
///
/// [`Self::test`] drives one round of backend progress before polling,
/// so a plain `while !request.test()? {}` loop can never starve the
/// transport (the SOS `complete_op` model; see the crate-level docs).
///
/// ## Dropping in flight
///
/// Dropping an incomplete request runs the backend handle's own
/// fail-safe on the owning thread: UCX cancels the request and
/// bounded-progresses the worker, leaking both on timeout; libfabric
/// leaks the source buffer (the provider may still read it). Completing
/// requests with [`Self::wait`] is the supported pattern.
pub struct PutmemRequest {
    /// The backend's posted put, owning the source buffer while the
    /// operation may be in flight.
    op: <Backend as Transport>::PutOp,
    /// Teardown ledger slot; its `Drop` runs AFTER the `op` field drop
    /// (declaration order), so a zero count means every request handle
    /// is gone (see [`LedgerSlot`]). Never read directly — the field
    /// exists for its drop side effect.
    #[allow(dead_code)]
    outstanding: LedgerSlot,
}

impl PutmemRequest {
    /// Assemble a request and register it with the transport's teardown
    /// ledger — every construction path (posted, inline-complete, and
    /// the empty short-circuit alike) holds backend state and must be
    /// counted for [`crate::init::finalize`]'s drain.
    pub(crate) fn new(
        op: <Backend as Transport>::PutOp,
        outstanding: Arc<OutstandingRequests>,
    ) -> Self {
        outstanding.register();
        Self {
            op,
            outstanding: LedgerSlot(outstanding),
        }
    }

    /// Poll once. A request still in flight drives one round of backend
    /// progress first; a request that is already complete (at post time
    /// or on an earlier poll) returns at once, without a round.
    ///
    /// Returns `true` when the put has completed. Polling is safe to call
    /// after completion — from the owning thread (see the type-level
    /// single-thread contract).
    pub fn test(&mut self) -> Result<bool> {
        self.op.poll()
    }

    /// Drive progress until the put completes.
    pub fn wait(&mut self) -> Result<()> {
        while !self.test()? {}
        Ok(())
    }
}

impl Drop for PutmemRequest {
    /// Fail-safe for an in-flight put: the backend handle's own
    /// `abandon` discipline runs on the owning thread (see the type
    /// docs). This is the path a panic during [`Self::wait`] unwinds
    /// into.
    fn drop(&mut self) {
        // The ledger slot is NOT released here: it lives in the
        // `outstanding` field, whose own Drop runs after the `op` field
        // drop (declaration order). Releasing here would publish
        // count == 0 while this request's backend handle is still
        // alive, and a finalize on the owning thread could tear the
        // backend down before the handle dies.
        self.op.abandon();
    }
}

/// A posted non-blocking `getmem`, owning its in-flight destination buffer.
///
/// Posted by [`getmem_nb`]. The request owns the destination buffer
/// until the backend has filled it; [`Self::wait`] hands the bytes
/// back. Poll-only consumers can use [`Self::test`] and retrieve the
/// data with [`Self::wait`] (which returns immediately once complete).
///
/// Same FUNNELED-worker contract, progress-guarantee, and drop-in-flight
/// fail-safe as [`PutmemRequest`] (which this type shares): the handle
/// is only ever touched on the PE's one owning thread — cross-thread
/// `test`/`wait`/drop is undefined behavior.
pub struct GetmemRequest {
    /// The backend's posted get, owning the destination buffer while the
    /// operation may be in flight.
    op: <Backend as Transport>::GetOp,
    /// The received bytes, present once the request completes.
    data: Option<Vec<u8>>,
    /// Whether the operation has completed (success or error) — an
    /// error poll completes the request, and later polls must keep
    /// reporting completion instead of re-issuing in-flight semantics.
    completed: bool,
    /// Teardown ledger slot; its `Drop` runs AFTER the `op` field drop
    /// (declaration order); see [`LedgerSlot`].
    #[allow(dead_code)]
    outstanding: LedgerSlot,
}

impl GetmemRequest {
    /// Assemble a request and register it with the transport's teardown
    /// ledger — as [`PutmemRequest::new`].
    pub(crate) fn new(
        op: <Backend as Transport>::GetOp,
        outstanding: Arc<OutstandingRequests>,
    ) -> Self {
        outstanding.register();
        Self {
            op,
            data: None,
            completed: false,
            outstanding: LedgerSlot(outstanding),
        }
    }

    /// Poll once. A request still in flight drives one round of backend
    /// progress first; a request that is already complete (at post time
    /// or on an earlier poll) returns at once, without a round.
    ///
    /// Returns `true` when the get has completed and [`Self::wait`] can
    /// hand back the bytes. Polling is safe to call after completion —
    /// from the owning thread (the single-thread contract shared with
    /// [`PutmemRequest`]).
    pub fn test(&mut self) -> Result<bool> {
        if self.completed {
            return Ok(true);
        }
        match self.op.poll() {
            Ok(Some(bytes)) => {
                self.completed = true;
                self.data = Some(bytes);
                Ok(true)
            }
            // Still in flight.
            Ok(None) => Ok(false),
            // An error completes the operation; the buffer is dropped
            // by the backend, not kept (the handle contract). The
            // error surfaces exactly once, and later polls report the
            // completed state.
            Err(error) => {
                self.completed = true;
                Err(error)
            }
        }
    }

    /// Drive progress until the get completes, then return the bytes.
    pub fn wait(&mut self) -> Result<Vec<u8>> {
        while !self.test()? {}
        self.data
            .take()
            .ok_or(Error::Internal("completed getmem request lost its buffer"))
    }
}

impl Drop for GetmemRequest {
    /// Fail-safe for an in-flight get: the backend handle's own
    /// `abandon` on the owning thread; the ledger slot releases via its
    /// own field Drop, after the handle dies — as `PutmemRequest::drop`
    /// (see [`LedgerSlot`]).
    fn drop(&mut self) {
        self.op.abandon();
    }
}

/// Put raw bytes at the symmetric address `dst` on PE `dst_pe` without blocking.
///
/// This is the [`putmem`] window entry point: like the blocking form it
/// copies the borrowed slice into an owned buffer, but it posts the UCX
/// operation and returns immediately with a [`PutmemRequest`]. Posting
/// several requests before completing them is what lets bandwidth-style
/// callers keep concurrent transfers in flight (the blocking form measures
/// latency-in-a-loop instead of bandwidth).
///
/// An empty `bytes` yields an already-complete request, mirroring `putmem`'s
/// empty no-op.
pub fn putmem_nb(dst_pe: usize, bytes: &[u8], dst: impl Into<SymAddr>) -> Result<PutmemRequest> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, dst_pe, dst.into(), bytes.len())?;
        let op = hot.transport.put_nb(&peer.ep, bytes.to_vec(), target)?;
        Ok(PutmemRequest::new(op, hot.transport.outstanding_requests()))
    })
}

/// Get raw bytes from the symmetric address `src` on PE `src_pe` without blocking.
///
/// This is the [`getmem`] window entry point: the request owns the
/// destination buffer and [`GetmemRequest::wait`] hands the bytes back once
/// the transfer completes. A zero `len` yields an already-complete request
/// holding an empty buffer, mirroring `getmem`.
pub fn getmem_nb(src_pe: usize, src: impl Into<SymAddr>, len: usize) -> Result<GetmemRequest> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, src_pe, src.into(), len)?;
        let op = hot.transport.get_nb(&peer.ep, len, target)?;
        Ok(GetmemRequest::new(op, hot.transport.outstanding_requests()))
    })
}

/// Non-blocking-implicit put (§shmem_put_nbi): post a put of the `len`
/// bytes at `source` into the symmetric address `dst` on PE `dst_pe` and
/// return without waiting for it.
///
/// Handle-less, like the `atomic_*_post` family: no request is returned
/// and none is kept per operation. The put is complete after the next
/// [`quiet`] — or [`crate::barrier::barrier`] / `barrier_all`, which open
/// with one, or `finalize`, whose completion barrier does. [`fence`]
/// orders it before later puts (§shmem_put_nbi) but is not a completion
/// point the caller may rely on (libfabric's fence happens to wait for
/// completion, which is stronger). What the backends do (see
/// [`crate::transport::NBI_OUTSTANDING_BOUND`] for the bound on what they
/// let accumulate):
///
/// - **UCX:** `ucp_put_nbx` from `source` itself (no copy); a request UCX
///   returns is released at once with `ucp_request_free` (the operation
///   continues inside UCX), and `quiet`'s per-endpoint
///   `ucp_ep_flush_nbx` completes it at the origin and the target.
/// - **libfabric:** `fi_write` from `source` with a NULL context; `quiet`
///   waits its completion out with every other transmit: the CQ
///   drain-count wait, which is remote completion under the granted
///   `FI_DELIVERY_COMPLETE`, plus the read fence when that flag was not
///   granted (the backend's module docs, *Remote completion*).
///
/// A zero `len` is a no-op after the PE and address checks.
///
/// # Errors
///
/// [`Error::Usage`] for a PE outside the job, a data-segment address on
/// a PE running another executable, or a range outside the symmetric
/// region; a transport error from the post, or from the bound drain that
/// runs before it. Every `Err` means this operation was NOT posted:
/// `source` was never handed to the transport and may be reused at once
/// (operations posted by earlier calls are unaffected and still complete
/// at the next completion point). A failure of the transfer itself is not attributed to this call: a
/// released UCX request reports no status to anyone (only an error the
/// completion point's flush itself returns is reported); on libfabric the
/// completion point's drain-count wait reports that some transmit failed.
///
/// # Safety
///
/// `source` must be valid for `len` byte reads, and those bytes must stay
/// valid and unmodified until the next completion point (above) returns:
/// the transport may read them at any time until then (§shmem_put_nbi
/// puts the reuse point at `shmem_quiet`).
pub unsafe fn putmem_nbi(
    dst_pe: usize,
    source: *const u8,
    len: usize,
    dst: impl Into<SymAddr>,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, dst_pe, dst.into(), len)?;
        if len == 0 {
            return Ok(());
        }
        // SAFETY: forwarded caller contract; `len > 0`.
        unsafe { hot.transport.put_nbi(&peer.ep, source, len, target) }
    })
}

/// Non-blocking-implicit get (§shmem_get_nbi): post a get of `len` bytes
/// from the symmetric address `src` on PE `src_pe` into `dest` and return
/// without waiting for it.
///
/// Handle-less, as [`putmem_nbi`]. The data is in `dest` once the next
/// completion point ([`quiet`], a barrier, `finalize`) has returned —
/// §shmem_get_nbi: "the data has been delivered to the dest array on the
/// local PE" at the completion of `shmem_quiet`. Before that, `dest`
/// may hold old bytes, new bytes or a mix; nothing may rely on either.
/// UCX posts `ucp_get_nbx` into `dest` and releases the request (the
/// flush completes it); libfabric posts `fi_read` into `dest` with a NULL
/// context (the CQ drain-count wait completes it).
///
/// # Errors
///
/// As [`putmem_nbi`].
///
/// # Safety
///
/// `dest` must be valid for `len` byte writes until the next completion
/// point returns, and nothing else may read or write it until then.
pub unsafe fn getmem_nbi(
    src_pe: usize,
    src: impl Into<SymAddr>,
    dest: *mut u8,
    len: usize,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, src_pe, src.into(), len)?;
        if len == 0 {
            return Ok(());
        }
        // SAFETY: forwarded caller contract; `len > 0`.
        unsafe { hot.transport.get_nbi(&peer.ep, dest, len, target) }
    })
}

/// View a `Pod` slice as the native-endian bytes `putmem` already transfers.
///
/// Every `Pod` impl is a scalar whose `encode` is `to_ne_bytes`, so the
/// in-memory representation is the wire format. No padding: `SIZE` equals
/// `size_of::<T>()` for the ten impls.
fn pod_as_bytes<T: Pod>(src: &[T]) -> Result<&[u8]> {
    if T::SIZE != std::mem::size_of::<T>() {
        return Err(Error::Internal("Pod SIZE does not match size_of"));
    }
    let len = src
        .len()
        .checked_mul(T::SIZE)
        .ok_or(Error::Usage("typed RMA length overflow"))?;
    // SAFETY: `Pod` is sealed (see `private::Sealed`), so `T` is one of the ten
    // scalar types below. They are `Copy`, have no padding (`SIZE == size_of`),
    // and `encode` writes `to_ne_bytes()`, which is exactly the object
    // representation. The returned slice borrows `src` for the duration of the
    // blocking `putmem` (which waits for the UCX request), so the origin remains
    // valid for the transfer.
    Ok(unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), len) })
}

/// Put typed POD values in native-endian representation.
///
/// The source slice is passed through to UCX without an intermediate
/// encode buffer. Completion still waits inside `putmem` so the borrow
/// remains valid for the transfer.
pub fn put<T: Pod>(dst_pe: usize, src: &[T], dst: impl Into<SymAddr>) -> Result<()> {
    putmem(dst_pe, pod_as_bytes(src)?, dst)
}

/// Get typed POD values after the underlying UCX request has completed.
pub fn get<T: Pod>(src_pe: usize, src: impl Into<SymAddr>, len_elems: usize) -> Result<Vec<T>> {
    let len = len_elems
        .checked_mul(T::SIZE)
        .ok_or(Error::Usage("typed RMA length overflow"))?;
    getmem(src_pe, src, len)?
        .chunks_exact(T::SIZE)
        .map(T::decode)
        .collect()
}

/// The AMO width a typed atomic runs at, from the operand's size.
fn width_of<T: AtomicValue>() -> AmoWidth {
    if T::SIZE == 4 {
        AmoWidth::W32
    } else {
        AmoWidth::W64
    }
}

/// Typed AMO operations supported by the backends' 32/64-bit integer
/// surfaces.
///
/// The `T` type parameter is public so callers can use the generated API
/// with `u32`, `i32`, `u64`, or `i64`; implementations are closed to
/// those four scalar types. Signed values preserve their two's-complement
/// bit pattern: `bits`/`from_bits` are bit-pattern conversions, and the
/// backends apply the operand as the unsigned element whose bits ARE
/// the SHMEM operand (SUM on two's-complement bits is the same sum;
/// bitwise ops are identical on either signedness reading).
pub trait AtomicValue: Copy + 'static {
    /// The operand size in bytes (4 or 8) — selects the AMO width.
    const SIZE: usize;
    /// The operand's bit pattern in the `u64` the transport surface
    /// exchanges (32-bit values occupy the low 32 bits).
    fn bits(self) -> u64;
    /// Rebuild the value from the bit pattern the transport surface
    /// exchanged (a 32-bit result occupies the low 32 bits).
    fn from_bits(bits: u64) -> Self;
}

impl AtomicValue for u32 {
    const SIZE: usize = std::mem::size_of::<u32>();
    fn bits(self) -> u64 {
        self as u64
    }
    fn from_bits(bits: u64) -> Self {
        bits as u32
    }
}

impl AtomicValue for i32 {
    const SIZE: usize = std::mem::size_of::<i32>();
    fn bits(self) -> u64 {
        self as u32 as u64
    }
    fn from_bits(bits: u64) -> Self {
        bits as u32 as i32
    }
}

impl AtomicValue for u64 {
    const SIZE: usize = std::mem::size_of::<u64>();
    fn bits(self) -> u64 {
        self
    }
    fn from_bits(bits: u64) -> Self {
        bits
    }
}

impl AtomicValue for i64 {
    const SIZE: usize = std::mem::size_of::<i64>();
    fn bits(self) -> u64 {
        self as u64
    }
    fn from_bits(bits: u64) -> Self {
        bits as i64
    }
}

macro_rules! atomic_op {
    ($name:ident, $variant:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Completes at the backend's strict completion point before
        /// returning (stricter than SHMEM's "complete at quiet" lower
        /// bound — the guarantee the strict family makes).
        pub fn $name<T: AtomicValue>(
            pe: usize,
            target: impl Into<SymAddr>,
            value: T,
        ) -> Result<()> {
            crate::init::with_hot(|hot| {
                let (peer, target) = hot_peer_and_target(hot, pe, target.into(), T::SIZE)?;
                hot.transport.amo(
                    &peer.ep,
                    AmoOp::$variant,
                    width_of::<T>(),
                    value.bits(),
                    target,
                )
            })
        }
    };
}
atomic_op!(
    atomic_add,
    Add,
    "Atomically add `value` into the 32/64-bit target at `pe`:`target`."
);
atomic_op!(
    atomic_xor,
    Xor,
    "Atomically xor `value` into the 32/64-bit target at `pe`:`target`."
);
atomic_op!(
    atomic_swap,
    Swap,
    "Atomically replace the 32/64-bit target at `pe`:`target` with `value` (the old value is discarded)."
);
atomic_op!(
    atomic_and,
    And,
    "Atomically and `value` into the 32/64-bit target at `pe`:`target`."
);
atomic_op!(
    atomic_or,
    Or,
    "Atomically or `value` into the 32/64-bit target at `pe`:`target`."
);

/// Atomically replace the 32/64-bit target at `pe`:`target` with
/// `replacement` only when it equals `expected`; the pre-operation
/// value is discarded (the fetching form is [`atomic_fcswap`]).
///
/// Completes at the backend's strict completion point before returning.
pub fn atomic_cswap<T: AtomicValue>(
    pe: usize,
    target: impl Into<SymAddr>,
    expected: T,
    replacement: T,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, pe, target.into(), T::SIZE)?;
        hot.transport
            .amo_cswap(
                &peer.ep,
                width_of::<T>(),
                expected.bits(),
                replacement.bits(),
                target,
            )
            .map(|_| ())
    })
}

// ── SHMEM post-semantics AMOs ──
//
// The `atomic_*` family above is over-strict: SHMEM only guarantees an AMO
// is complete at the next `quiet`/`quiet_pe`, and the per-operation wait
// the strict family performs is measurable (the GUPS gap). The `_post`
// family maps onto the backend's fire-and-forget post surface (UCX:
// `ucp_atomic_post` — since UCX 1.13 libucp internally waits for the
// operation's LOCAL completion before returning, exactly OSHMEM's own
// per-op mechanism; libfabric: a context-less `fi_atomic`, counted in the
// backend's posted count and waited out by quiet's CQ drain count): the
// operand travels BY VALUE (no operand slots to
// keep alive), no request handle exists, and remote completion stays
// where SHMEM puts it — the next `quiet`/`quiet_pe`, whose backend
// mechanism completes every outstanding posted operation (see the
// module docs). Nothing is tracked: no ledger, no front-poll, no
// high-water bound, no drain — the entire #45 ledger subsystem stays
// deleted.

macro_rules! atomic_op_post {
    ($name:ident, $variant:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Post semantics: the call returns without a per-operation wait
        /// (the operand is copied by value at post time); the operation is
        /// guaranteed remotely complete at the next
        /// [`quiet`]/[`quiet_pe`](crate::rma::quiet_pe). `Err` covers
        /// immediate rejection (unsupported operation, invalid key, ...)
        /// and the backend's local-completion status; remote errors
        /// surface at the next `quiet`/`quiet_pe`. One non-blocking
        /// progress round follows the post (the crate-level progress
        /// guarantee, #102); it is not a wait for this operation.
        ///
        /// **Do not call from a UCX callback.** The UCX arm re-enters
        /// `ucp_worker_progress` inside libucp, and UCX forbids driving a
        /// worker's progress from a callback already running in that
        /// worker's progress context (the crate-level callback rules).
        /// Under the Single-mode worker there is no binding lock to
        /// deadlock on — the rule is UCX's own re-entrancy contract, not
        /// a mutex side effect.
        pub fn $name<T: AtomicValue>(
            pe: usize,
            target: impl Into<SymAddr>,
            value: T,
        ) -> Result<()> {
            crate::init::with_hot(|hot| {
                let (peer, target) = hot_peer_and_target(hot, pe, target.into(), T::SIZE)?;
                hot.transport.amo_post(
                    &peer.ep,
                    AmoPostOp::$variant,
                    width_of::<T>(),
                    value.bits(),
                    target,
                )
            })
        }
    };
}
atomic_op_post!(
    atomic_add_post,
    Add,
    "Post an atomic add of `value` into the 32/64-bit target at `pe`:`target` with SHMEM post semantics."
);
atomic_op_post!(
    atomic_xor_post,
    Xor,
    "Post an atomic xor of `value` into the 32/64-bit target at `pe`:`target` with SHMEM post semantics."
);
atomic_op_post!(
    atomic_and_post,
    And,
    "Post an atomic and of `value` into the 32/64-bit target at `pe`:`target` with SHMEM post semantics."
);
atomic_op_post!(
    atomic_or_post,
    Or,
    "Post an atomic or of `value` into the 32/64-bit target at `pe`:`target` with SHMEM post semantics."
);

/// Post a swap with SHMEM post semantics; see [`atomic_add_post`].
///
/// The fire-and-forget post surface supports no fetch opcodes, so this
/// folds onto the strict [`atomic_swap`]: the call completes the swap
/// in-full before returning, which is STRICTER than the post contract
/// (a guarantee, not a violation — "complete at quiet" is a lower
/// bound). Swap is rare and outside the GUPS hot path, so this is the
/// least-machinery choice: it deletes the operand/reply-slot tracking
/// the #45 ledger existed to provide for the fetch family. The old
/// value is discarded, same as the strict `atomic_swap`.
pub fn atomic_swap_post<T: AtomicValue>(
    pe: usize,
    target: impl Into<SymAddr>,
    value: T,
) -> Result<()> {
    atomic_swap(pe, target, value)
}

/// Post a compare-and-swap with SHMEM post semantics; see
/// [`atomic_swap_post`] for why this folds onto the strict family.
/// The remote value is replaced with `replacement` only when it equals
/// `expected`; the old value is discarded (as the strict
/// `atomic_cswap`).
pub fn atomic_cswap_post<T: AtomicValue>(
    pe: usize,
    target: impl Into<SymAddr>,
    expected: T,
    replacement: T,
) -> Result<()> {
    atomic_cswap(pe, target, expected, replacement)
}

macro_rules! atomic_fetch {
    ($name:ident, $variant:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// The pre-operation value is returned (trustworthy at the
        /// backend's strict completion point the call waits out).
        pub fn $name<T: AtomicValue>(
            pe: usize,
            target: impl Into<SymAddr>,
            operand: T,
        ) -> Result<T> {
            crate::init::with_hot(|hot| {
                let (peer, target) = hot_peer_and_target(hot, pe, target.into(), T::SIZE)?;
                let old = hot.transport.amo_fetch(
                    &peer.ep,
                    FetchAmoOp::$variant,
                    width_of::<T>(),
                    operand.bits(),
                    target,
                )?;
                Ok(T::from_bits(old))
            })
        }
    };
}
atomic_fetch!(
    atomic_fadd,
    Add,
    "Atomically add `operand` into the 32/64-bit target at `pe`:`target`, returning the pre-operation value."
);
atomic_fetch!(
    atomic_fxor,
    Xor,
    "Atomically xor `operand` into the 32/64-bit target at `pe`:`target`, returning the pre-operation value."
);
atomic_fetch!(
    atomic_fswap,
    Swap,
    "Atomically replace the 32/64-bit target at `pe`:`target` with `operand`, returning the pre-operation value."
);
atomic_fetch!(
    atomic_fand,
    And,
    "Atomically and `operand` into the 32/64-bit target at `pe`:`target`, returning the pre-operation value."
);
atomic_fetch!(
    atomic_for,
    Or,
    "Atomically or `operand` into the 32/64-bit target at `pe`:`target`, returning the pre-operation value."
);

/// Atomically replace the 32/64-bit target at `pe`:`target` with
/// `replacement` only when it equals `expected`, returning the
/// pre-operation value (trustworthy at the backend's strict completion
/// point the call waits out).
pub fn atomic_fcswap<T: AtomicValue>(
    pe: usize,
    target: impl Into<SymAddr>,
    expected: T,
    replacement: T,
) -> Result<T> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, pe, target.into(), T::SIZE)?;
        let old = hot.transport.amo_cswap(
            &peer.ep,
            width_of::<T>(),
            expected.bits(),
            replacement.bits(),
            target,
        )?;
        Ok(T::from_bits(old))
    })
}

/// Order RMA operations issued before this call before RMA operations issued afterward.
///
/// This is the backend's fence: UCX's worker-scoped `ucp_worker_fence`
/// (ucx-rs exposes no per-endpoint fence wrapper — process-wide
/// ordering, stronger than per-PE ordering); libfabric's
/// remote-completion wait (the CQ drain-count wait plus, without
/// `FI_DELIVERY_COMPLETE`, the read fence: strictly stronger than
/// ordering — a completion wait implies order; see the backend's docs).
/// OpenSHMEM defines `shmem_fence` on the default context, so this
/// process-wide ordering is the honest mapping. It is not a completion
/// operation: use [`quiet`] when remote data must be complete before
/// proceeding.
///
/// Every call drives at least one backend progress round (#102): UCX runs
/// one non-blocking `ucp_worker_progress` round after `ucp_worker_fence`;
/// libfabric's drain-count wait drains the CQ before its first check.
///
/// Snapshot read + the backend fence call. On the path `shmem_init`
/// publishes, no lock is taken. At SERIALIZED, and with the
/// `progress-thread` feature, the backend's worker touch takes the
/// worker mutex.
pub fn fence() -> Result<()> {
    crate::init::with_hot(|hot| hot.transport.fence())
}

/// Complete all outstanding RMA operations on every connected PE.
///
/// This is completion, not merely ordering: the backend's quiet waits
/// until prior RMA has completed remotely (UCX: each endpoint's
/// `ucp_ep_flush_nbx` + wait, which completes every outstanding
/// operation at the origin AND the target — the posted-AMO completion
/// point; libfabric: the TX-CQ drain count waited out to the posted
/// count, which is remote completion under the granted
/// `FI_DELIVERY_COMPLETE`, plus one read fence per dirty peer when that
/// flag was not granted — see the backend's docs for why it is a drain
/// count and not the bound counter). It is also the completion point of
/// [`putmem_nbi`] / [`getmem_nbi`] (§shmem_quiet). In contrast,
/// [`fence`] only orders RMA before and
/// after the call. Use quiet before observing remote results or
/// reusing data that was the source of a put. The endpoint list is
/// resolved from the snapshot's dense peer table.
///
/// Lock cost: zero on the path `shmem_init` publishes — one lock-free
/// snapshot read; this function does not load the thread level and does
/// not consult the context registry. The backend's own wait drives its
/// progress mechanism. At UCX SERIALIZED, and with the `progress-thread`
/// feature on UCX, the backend's flush holds the worker mutex for the
/// whole wait. That hold is conformant at SERIALIZED and is not dropped.
/// libfabric takes no crate lock at any level. The feature does not
/// change the level `shmem_init` advertises (still FUNNELED).
///
/// Test builds count entries on a thread-local cell (`quiet_calls`).
/// That cell is not in the release binary: no atomic, no branch, no
/// trace call on this path.
pub fn quiet() -> Result<()> {
    // Count the entry, including a call that then fails, so a sync that
    // quieted and then returned Usage would still move the counter.
    #[cfg(test)]
    QUIET_CALLS.with(|calls| calls.set(calls.get().wrapping_add(1)));
    // No process mutex is held across this wait: barrier_all, the
    // allocation barriers and `clear_lock` reach it with the lifecycle
    // mutex released (test builds check; nothing in release).
    crate::init::assert_lifecycle_released("rma::quiet");
    crate::init::with_hot(|hot| {
        let endpoints: Vec<&<Backend as Transport>::Ep> =
            hot.peers.iter().flatten().map(|peer| &peer.ep).collect();
        hot.transport.quiet(&endpoints)
    })
}

// Test-only entry count for `quiet`. Documented on `quiet_calls`:
// rustdoc does not attach to a `thread_local!` invocation, and this
// item is not in the release binary.
#[cfg(test)]
thread_local! {
    static QUIET_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How many times this thread has entered [`quiet`] since process start.
///
/// Test builds only. The count is thread-local because the FUNNELED
/// contract is one library thread per PE; a progress thread does not
/// call [`quiet`]. `sync` / `sync_all` must not move it; `barrier` /
/// `barrier_all` must. A visibility check cannot stand in for this —
/// on several transports a put is applied by target progress alone, so
/// "the put showed up" does not mean quiet ran, and "it did not" does
/// not mean quiet was skipped.
#[cfg(test)]
pub(crate) fn quiet_calls() -> u64 {
    QUIET_CALLS.with(std::cell::Cell::get)
}

/// Complete outstanding RMA operations for one PE.
///
/// As [`quiet`], this is the completion point for AMOs posted to `pe`.
/// The backend scopes the wait to that peer where its mechanism allows
/// (UCX: the per-endpoint flush waits only on that endpoint's
/// outstanding set); libfabric's CQ drain count is shared by every
/// peer and cannot be scoped per peer, so its `quiet_ep` waits a
/// SUPERSET (all posted transmits, every read-fence-dirty peer) —
/// strictly stricter than the scoped contract, and the
/// documented limitation of that young path (see the backend's docs).
///
/// Lock cost: as [`quiet`] — one snapshot read and zero locks on the
/// path `shmem_init` publishes; on the UCX SERIALIZED path, and with the
/// `progress-thread` feature, the endpoint flush holds the worker mutex
/// for the wait. libfabric takes no crate lock at any level.
pub fn quiet_pe(pe: usize) -> Result<()> {
    crate::init::assert_lifecycle_released("rma::quiet_pe");
    crate::init::with_hot(|hot| {
        let pe = u32::try_from(pe).map_err(|_| Error::Usage("PE number is out of range"))?;
        let peer = hot
            .peers
            .get(pe as usize)
            .and_then(|peer| peer.as_ref())
            .ok_or(Error::Usage("PE number is not in the job"))?;
        hot.transport.quiet_ep(&peer.ep)
    })
}

/// Alias for [`quiet`], completing RMA operations for all PEs.
pub fn quiet_all() -> Result<()> {
    quiet()
}

// ── Context-scoped entries (OpenSHMEM 1.4 contexts, slice 16 of #126) ──
//
// One internal entry per operation, with the context as a parameter.
// `CtxHandle::DEFAULT` routes to the no-ctx function above, which is
// unchanged: the no-ctx path still does not load the thread level, take
// a lock, or look at the context table. A non-default handle runs the
// same geometry check (`hot_peer_and_target`: the PE is in the job, the
// range lies in the region, a data-segment address is reachable), then
// resolves the context ([`crate::ctx::with_ctx`]: one `Acquire` load, no
// lock) and calls the transport's `ctx_*` method on the context's own
// connection to that PE. `ctx_quiet` / `ctx_fence` are public since slice
// 18 (the C shim, #145), the four RMA entries since slice 19 (the C
// context RMA routines, #146). The generic AMO entries take the transport's
// crate-private op enums, so slice 20 (#147) exports one public wrapper per
// operation instead (`ctx_atomic_fadd`, `ctx_atomic_add_post`, ... below).
//
// The RMA entries resolve a non-default context even when there is
// nothing to transfer: an empty transfer runs the geometry check and
// `with_ctx`, then returns without touching the transport. So a
// destroyed or stale handle fails with the same `Error::Usage` as
// `ctx_quiet` on it, whatever the length.

/// [`putmem`] on the context `ctx` (§shmem_put with its `ctx` argument).
///
/// [`CtxHandle::DEFAULT`](crate::ctx::CtxHandle::DEFAULT) is [`putmem`]
/// itself. Any other handle is resolved (one `Acquire` load of its slot
/// and a generation compare; for a single-threaded context also a
/// creator-thread compare; no lock), and the put runs on that context's
/// own connection to `dst_pe`: UCX, the context's worker; libfabric, its
/// endpoint. The source may be reused when this returns, as for
/// [`putmem`]. The completion point for remote visibility is
/// [`ctx_quiet`] on the same context (or `ctx_destroy`). [`quiet`] and
/// the barriers complete the default context only. An empty `bytes`
/// transfers nothing, but the PE, the address and the context are still
/// checked.
///
/// # Errors
///
/// As [`putmem`], plus the context errors of [`ctx_quiet`]:
/// [`Error::Usage`] for a destroyed or stale handle, or a single-threaded
/// context entered from a thread other than its creator.
pub fn ctx_putmem(
    ctx: crate::ctx::CtxHandle,
    dst_pe: usize,
    bytes: &[u8],
    dst: impl Into<SymAddr>,
) -> Result<()> {
    if ctx.is_default() {
        return putmem(dst_pe, bytes, dst);
    }
    crate::init::with_hot(|hot| {
        let (_, target) = hot_peer_and_target(hot, dst_pe, dst.into(), bytes.len())?;
        crate::ctx::with_ctx(ctx, |object| {
            if bytes.is_empty() {
                return Ok(());
            }
            hot.transport
                .ctx_put_blocking(object.resources(), dst_pe as u32, bytes, target)
        })
    })
}

/// [`getmem_into`] on the context `ctx` (§shmem_get with its `ctx`
/// argument): `dst` holds the bytes when this returns.
///
/// [`CtxHandle::DEFAULT`](crate::ctx::CtxHandle::DEFAULT) is
/// [`getmem_into`]; any other handle is resolved as in [`ctx_putmem`] and
/// the get runs on that context's connection to `src_pe`. An empty `dst`
/// transfers nothing, but the PE, the address and the context are still
/// checked.
///
/// # Errors
///
/// As [`ctx_putmem`].
pub fn ctx_getmem_into(
    ctx: crate::ctx::CtxHandle,
    src_pe: usize,
    src: impl Into<SymAddr>,
    dst: &mut [u8],
) -> Result<()> {
    if ctx.is_default() {
        return getmem_into(src_pe, src, dst);
    }
    crate::init::with_hot(|hot| {
        let (_, target) = hot_peer_and_target(hot, src_pe, src.into(), dst.len())?;
        crate::ctx::with_ctx(ctx, |object| {
            if dst.is_empty() {
                return Ok(());
            }
            hot.transport
                .ctx_get_blocking(object.resources(), src_pe as u32, dst, target)
        })
    })
}

/// [`putmem_nbi`] on the context `ctx` (§shmem_put_nbi with its `ctx`
/// argument). It is complete at [`ctx_quiet`] on the same context, or at
/// its `ctx_destroy`. A barrier or [`quiet`] does NOT complete it: they
/// quiet the default context only.
///
/// [`CtxHandle::DEFAULT`](crate::ctx::CtxHandle::DEFAULT) is
/// [`putmem_nbi`]; any other handle is resolved as in [`ctx_putmem`]. A
/// zero `len` posts nothing, but the PE, the address and the context are
/// still checked.
///
/// # Errors
///
/// As [`putmem_nbi`], plus the context errors of [`ctx_putmem`]. Every
/// `Err` means the operation was not posted.
///
/// # Safety
///
/// As [`putmem_nbi`], with the completion point being the next
/// `ctx_quiet(ctx)` or `ctx_destroy(ctx)`.
pub unsafe fn ctx_putmem_nbi(
    ctx: crate::ctx::CtxHandle,
    dst_pe: usize,
    source: *const u8,
    len: usize,
    dst: impl Into<SymAddr>,
) -> Result<()> {
    if ctx.is_default() {
        // SAFETY: forwarded caller contract.
        return unsafe { putmem_nbi(dst_pe, source, len, dst) };
    }
    crate::init::with_hot(|hot| {
        let (_, target) = hot_peer_and_target(hot, dst_pe, dst.into(), len)?;
        crate::ctx::with_ctx(ctx, |object| {
            if len == 0 {
                return Ok(());
            }
            // SAFETY: forwarded caller contract; `len > 0`.
            unsafe {
                hot.transport
                    .ctx_put_nbi(object.resources(), dst_pe as u32, source, len, target)
            }
        })
    })
}

/// [`getmem_nbi`] on the context `ctx` (§shmem_get_nbi with its `ctx`
/// argument): `dest` holds the bytes once [`ctx_quiet`] on the same
/// context (or its `ctx_destroy`) has returned.
///
/// [`CtxHandle::DEFAULT`](crate::ctx::CtxHandle::DEFAULT) is
/// [`getmem_nbi`]; any other handle is resolved as in [`ctx_putmem`]. A
/// zero `len` posts nothing, but the PE, the address and the context are
/// still checked.
///
/// # Errors
///
/// As [`ctx_putmem_nbi`].
///
/// # Safety
///
/// As [`getmem_nbi`], with the completion point of [`ctx_putmem_nbi`].
pub unsafe fn ctx_getmem_nbi(
    ctx: crate::ctx::CtxHandle,
    src_pe: usize,
    src: impl Into<SymAddr>,
    dest: *mut u8,
    len: usize,
) -> Result<()> {
    if ctx.is_default() {
        // SAFETY: forwarded caller contract.
        return unsafe { getmem_nbi(src_pe, src, dest, len) };
    }
    crate::init::with_hot(|hot| {
        let (_, target) = hot_peer_and_target(hot, src_pe, src.into(), len)?;
        crate::ctx::with_ctx(ctx, |object| {
            if len == 0 {
                return Ok(());
            }
            // SAFETY: forwarded caller contract; `len > 0`.
            unsafe {
                hot.transport
                    .ctx_get_nbi(object.resources(), src_pe as u32, dest, len, target)
            }
        })
    })
}

/// A strict AMO (the `atomic_*` family) on `ctx`.
pub(crate) fn ctx_atomic<T: AtomicValue>(
    ctx: crate::ctx::CtxHandle,
    op: AmoOp,
    pe: usize,
    target: impl Into<SymAddr>,
    value: T,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, pe, target.into(), T::SIZE)?;
        if ctx.is_default() {
            return hot
                .transport
                .amo(&peer.ep, op, width_of::<T>(), value.bits(), target);
        }
        crate::ctx::with_ctx(ctx, |object| {
            hot.transport.ctx_amo(
                object.resources(),
                pe as u32,
                op,
                width_of::<T>(),
                value.bits(),
                target,
            )
        })
    })
}

/// A posted AMO (the `atomic_*_post` family) on `ctx`: complete at
/// [`ctx_quiet`] on the same context.
pub(crate) fn ctx_atomic_post<T: AtomicValue>(
    ctx: crate::ctx::CtxHandle,
    op: AmoPostOp,
    pe: usize,
    target: impl Into<SymAddr>,
    value: T,
) -> Result<()> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, pe, target.into(), T::SIZE)?;
        if ctx.is_default() {
            return hot
                .transport
                .amo_post(&peer.ep, op, width_of::<T>(), value.bits(), target);
        }
        crate::ctx::with_ctx(ctx, |object| {
            hot.transport.ctx_amo_post(
                object.resources(),
                pe as u32,
                op,
                width_of::<T>(),
                value.bits(),
                target,
            )
        })
    })
}

/// A fetching AMO on `ctx`; returns the pre-operation value.
pub(crate) fn ctx_atomic_fetch<T: AtomicValue>(
    ctx: crate::ctx::CtxHandle,
    op: FetchAmoOp,
    pe: usize,
    target: impl Into<SymAddr>,
    value: T,
) -> Result<T> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, pe, target.into(), T::SIZE)?;
        let bits = if ctx.is_default() {
            hot.transport
                .amo_fetch(&peer.ep, op, width_of::<T>(), value.bits(), target)?
        } else {
            crate::ctx::with_ctx(ctx, |object| {
                hot.transport.ctx_amo_fetch(
                    object.resources(),
                    pe as u32,
                    op,
                    width_of::<T>(),
                    value.bits(),
                    target,
                )
            })?
        };
        Ok(T::from_bits(bits))
    })
}

/// A fetching compare-and-swap on `ctx`; returns the pre-operation value.
///
/// [`atomic_fcswap`] on a context (slice 20, #147). `CtxHandle::DEFAULT`
/// is exactly [`atomic_fcswap`] (the same transport call on the default
/// endpoint); any other handle runs on that context's own worker (UCX)
/// or endpoint (libfabric). Complete when it returns, like every fetching
/// AMO (§atomics_intro: it returns after the old value is delivered).
///
/// # Errors
///
/// As [`ctx_quiet`] for the handle ([`Error::Usage`] for a destroyed or
/// stale one, or a single-threaded context entered from another thread),
/// plus the geometry errors of the no-ctx call and transport errors.
pub fn ctx_atomic_fcswap<T: AtomicValue>(
    ctx: crate::ctx::CtxHandle,
    pe: usize,
    target: impl Into<SymAddr>,
    expected: T,
    replacement: T,
) -> Result<T> {
    crate::init::with_hot(|hot| {
        let (peer, target) = hot_peer_and_target(hot, pe, target.into(), T::SIZE)?;
        let bits = if ctx.is_default() {
            hot.transport.amo_cswap(
                &peer.ep,
                width_of::<T>(),
                expected.bits(),
                replacement.bits(),
                target,
            )?
        } else {
            crate::ctx::with_ctx(ctx, |object| {
                hot.transport.ctx_amo_cswap(
                    object.resources(),
                    pe as u32,
                    width_of::<T>(),
                    expected.bits(),
                    replacement.bits(),
                    target,
                )
            })?
        };
        Ok(T::from_bits(bits))
    })
}

// ── Public context AMO entries (slice 20, #147) ──
//
// One per operation the C shim (`openshmem-c/src/amo/ctx.rs`) exports,
// named after the no-ctx public entry with a `ctx_` prefix. Each is a
// one-line call of the generic crate-internal entry above, so
// `CtxHandle::DEFAULT` runs the same transport call as the no-ctx
// function, and the no-ctx functions themselves are untouched.

macro_rules! ctx_atomic_op_post {
    ($name:ident, $plain:ident, $variant:ident) => {
        #[doc = concat!("[`", stringify!($plain), "`] on `ctx` (slice 20, #147).")]
        ///
        /// Non-fetching. On a non-default context the operation is complete
        /// at the next [`ctx_quiet`] on the same context (or its
        /// `ctx_destroy`, whose implicit quiet covers it), and only then:
        /// [`quiet`], [`fence`] and the barriers act on the default context
        /// and do not complete it. On UCX the context posts the
        /// request-based AMO and drives the request to its local completion
        /// inside the call (the context's worker plus one default-worker
        /// round per wait round), not `ucp_atomic_post`, whose internal wait
        /// would progress only the context's worker; remote completion is
        /// the context quiet's endpoint flush. On libfabric it is the same
        /// NULL-context `fi_atomic` as the default context's, posted and
        /// counted on the context's own endpoint, and the context's quiet
        /// waits it out. `CtxHandle::DEFAULT` is
        #[doc = concat!("[`", stringify!($plain), "`].")]
        ///
        /// # Errors
        ///
        /// As [`ctx_atomic_fcswap`].
        pub fn $name<T: AtomicValue>(
            ctx: crate::ctx::CtxHandle,
            pe: usize,
            target: impl Into<SymAddr>,
            value: T,
        ) -> Result<()> {
            ctx_atomic_post(ctx, AmoPostOp::$variant, pe, target, value)
        }
    };
}
ctx_atomic_op_post!(ctx_atomic_add_post, atomic_add_post, Add);
ctx_atomic_op_post!(ctx_atomic_xor_post, atomic_xor_post, Xor);
ctx_atomic_op_post!(ctx_atomic_and_post, atomic_and_post, And);
ctx_atomic_op_post!(ctx_atomic_or_post, atomic_or_post, Or);

/// [`atomic_swap_post`] on `ctx` (slice 20, #147): like it, the strict swap
/// with the old value discarded, so it is complete when it returns (the
/// post surfaces have no swap opcode). `CtxHandle::DEFAULT` is
/// [`atomic_swap_post`].
///
/// # Errors
///
/// As [`ctx_atomic_fcswap`].
pub fn ctx_atomic_swap_post<T: AtomicValue>(
    ctx: crate::ctx::CtxHandle,
    pe: usize,
    target: impl Into<SymAddr>,
    value: T,
) -> Result<()> {
    ctx_atomic(ctx, AmoOp::Swap, pe, target, value)
}

macro_rules! ctx_atomic_fetch_op {
    ($name:ident, $plain:ident, $variant:ident) => {
        #[doc = concat!("[`", stringify!($plain), "`] on `ctx` (slice 20, #147): returns the")]
        /// pre-operation value, so the operation is complete when it returns.
        /// `CtxHandle::DEFAULT` is the no-ctx call; any other handle runs on
        /// that context's own worker (UCX) or endpoint (libfabric).
        ///
        /// # Errors
        ///
        /// As [`ctx_atomic_fcswap`].
        pub fn $name<T: AtomicValue>(
            ctx: crate::ctx::CtxHandle,
            pe: usize,
            target: impl Into<SymAddr>,
            operand: T,
        ) -> Result<T> {
            ctx_atomic_fetch(ctx, FetchAmoOp::$variant, pe, target, operand)
        }
    };
}
ctx_atomic_fetch_op!(ctx_atomic_fadd, atomic_fadd, Add);
ctx_atomic_fetch_op!(ctx_atomic_fxor, atomic_fxor, Xor);
ctx_atomic_fetch_op!(ctx_atomic_fswap, atomic_fswap, Swap);
ctx_atomic_fetch_op!(ctx_atomic_fand, atomic_fand, And);
ctx_atomic_fetch_op!(ctx_atomic_for, atomic_for, Or);

/// §shmem_ctx_quiet: complete the operations issued on `ctx`, and only
/// those. [`CtxHandle::DEFAULT`](crate::ctx::CtxHandle::DEFAULT) is
/// [`quiet`]. A non-default context's quiet does not flush the default
/// context or any other context.
///
/// # Errors
///
/// [`Error::Usage`] for a destroyed or stale handle, or a
/// single-threaded context entered from another thread
/// ([`crate::ctx::with_ctx`]); [`Error::NotInitialized`]; a transport
/// error from the flush.
pub fn ctx_quiet(ctx: crate::ctx::CtxHandle) -> Result<()> {
    if ctx.is_default() {
        return quiet();
    }
    crate::init::assert_lifecycle_released("rma::ctx_quiet");
    crate::init::with_hot(|hot| {
        crate::ctx::with_ctx(ctx, |object| hot.transport.ctx_quiet(object.resources()))
    })
}

/// §shmem_ctx_fence: order delivery of the operations issued on `ctx`.
/// [`CtxHandle::DEFAULT`](crate::ctx::CtxHandle::DEFAULT) is [`fence`].
///
/// # Errors
///
/// As [`ctx_quiet`].
pub fn ctx_fence(ctx: crate::ctx::CtxHandle) -> Result<()> {
    if ctx.is_default() {
        return fence();
    }
    crate::init::with_hot(|hot| {
        crate::ctx::with_ctx(ctx, |object| hot.transport.ctx_fence(object.resources()))
    })
}

#[cfg(test)]
mod pod_tests {
    use super::*;

    fn roundtrip<T: Pod + PartialEq + std::fmt::Debug>(value: T) {
        let mut bytes = Vec::new();
        value.encode(&mut bytes);
        assert_eq!(T::decode(&bytes).unwrap(), value);
        assert_eq!(bytes.len(), T::SIZE);
        assert_eq!(pod_as_bytes(std::slice::from_ref(&value)).unwrap(), bytes);
    }

    #[test]
    fn pod_covers_all_supported_scalar_types() {
        roundtrip(1_u8);
        roundtrip(-1_i8);
        roundtrip(2_u16);
        roundtrip(-2_i16);
        roundtrip(3_u32);
        roundtrip(-3_i32);
        roundtrip(4_u64);
        roundtrip(-4_i64);
        roundtrip(1.5_f32);
        roundtrip(-2.5_f64);
    }

    #[test]
    fn typed_length_overflow_is_rejected_before_state_lookup() {
        assert!(matches!(get::<u64>(0, 0, usize::MAX), Err(Error::Usage(_))));
    }

    #[test]
    fn atomic_value_dispatch_preserves_signed_bit_patterns() {
        // The bit-pattern round trips the transport surface exchanges:
        // 32-bit values occupy the low 32 bits of the u64 operand.
        assert_eq!(<i32 as AtomicValue>::from_bits(u32::MAX as u64), -1);
        assert_eq!(<i64 as AtomicValue>::from_bits(u64::MAX), -1);
        assert_eq!(<i32 as AtomicValue>::bits(-1), u32::MAX as u64);
        assert_eq!(<i64 as AtomicValue>::bits(-1), u64::MAX);
        assert_eq!(<u32 as AtomicValue>::bits(5), 5);
        assert_eq!(<u32 as AtomicValue>::from_bits(0x1_0000_0005), 5);
        assert_eq!(<i32 as AtomicValue>::SIZE, std::mem::size_of::<i32>());
        assert_eq!(<u64 as AtomicValue>::SIZE, std::mem::size_of::<u64>());
        // The width selector maps the operand size onto the transport's
        // two AMO widths.
        assert_eq!(width_of::<u32>(), AmoWidth::W32);
        assert_eq!(width_of::<i64>(), AmoWidth::W64);
    }

    /// libfabric DVM: `fetch_and` / `fetch_or` return the pre-op value and
    /// leave the post-op value. Patterns distinguish and, or, and xor
    /// (a Band arm wired to Bxor fails). Non-fetch `or` is visible after
    /// quiet. Values after quiet prove the SHMEM lower bound, not that
    /// quiet caused the store (on some paths a post lands in-call).
    #[cfg(feature = "libfabric")]
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 PEs; libfabric tcp;ofi_rxm"]
    fn dvm_bitwise_fetch_and_or() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        assert!(n >= 2, "need np >= 2");
        let peer = (pe + 1) % n;
        let ptr = crate::symheap::malloc(16).expect("symmetric slot");
        let base = crate::symheap::heap_base().unwrap();
        let off64 = crate::symheap::SymPtr::offset_from(ptr, base).expect("64-bit offset");
        let off32 = off64 + 8;
        crate::barrier::barrier_all().expect("slots exist on every PE");

        let pre = 0xF0F0_F0F0_F0F0_F0F0u64;
        let opnd = 0xFF00_FF00_FF00_FF00u64;
        crate::rma::atomic_fswap::<u64>(peer, off64, pre).expect("plant");
        let old = crate::rma::atomic_fand::<u64>(peer, off64, opnd).expect("fetch and");
        assert_eq!(old, pre, "fetch-and pre-op");
        let post = crate::rma::get::<u64>(peer, off64, 1).expect("read and")[0];
        assert_eq!(post, pre & opnd, "fetch-and post-op");
        assert_ne!(post, pre ^ opnd, "fetch-and must not be a xor");
        assert_ne!(post, pre | opnd, "fetch-and must not be an or");

        crate::rma::atomic_fswap::<u64>(peer, off64, pre).expect("plant");
        let old = crate::rma::atomic_for::<u64>(peer, off64, opnd).expect("fetch or");
        assert_eq!(old, pre, "fetch-or pre-op");
        let post = crate::rma::get::<u64>(peer, off64, 1).expect("read or")[0];
        assert_eq!(post, pre | opnd, "fetch-or post-op");
        assert_ne!(post, pre ^ opnd, "fetch-or must not be a xor");

        crate::rma::atomic_fswap::<u64>(peer, off64, pre).expect("plant");
        let old = crate::rma::atomic_fxor::<u64>(peer, off64, opnd).expect("fetch xor");
        assert_eq!(old, pre, "fetch-xor pre-op");
        let post = crate::rma::get::<u64>(peer, off64, 1).expect("read xor")[0];
        assert_eq!(post, pre ^ opnd, "fetch-xor post-op");

        // 32-bit alternating pattern, bit 31 set. These asserts check
        // the 32-bit word's values only: nothing here reads the bytes
        // past `off32 + 4`, so a 64-bit spill is not caught by this test
        // (the C test's tail bytes in tests-c/atomic_bitwise.c do that).
        let pre32 = 0xA5A5_A5A5u32;
        let opnd32 = 0x0F0F_0F0Fu32;
        crate::rma::atomic_fswap::<u32>(peer, off32, pre32).expect("plant32");
        let old = crate::rma::atomic_fand::<u32>(peer, off32, opnd32).expect("fetch and32");
        assert_eq!(old, pre32, "fetch-and32 pre-op");
        let post32 = crate::rma::get::<u32>(peer, off32, 1).expect("read and32")[0];
        assert_eq!(post32, pre32 & opnd32, "fetch-and32 post-op");
        assert_ne!(post32, pre32 ^ opnd32, "fetch-and32 must not be a xor");

        // Non-fetch or completes at quiet (SHMEM lower bound).
        crate::rma::atomic_fswap::<u64>(peer, off64, pre).expect("plant");
        crate::rma::atomic_or_post::<u64>(peer, off64, opnd).expect("post or");
        crate::rma::quiet().expect("quiet");
        let post = crate::rma::get::<u64>(peer, off64, 1).expect("read posted or")[0];
        assert_eq!(post, pre | opnd, "non-fetch or visible at quiet");

        crate::barrier::barrier_all().expect("drain before finalize");
        crate::init::finalize().expect("finalize");
    }

    /// UCX: `fetch_and` / `fetch_or` return the pre-op value and leave
    /// the post-op value. Patterns distinguish and, or, and xor (an arm
    /// wired to the other opcode fails). Non-fetch `or` is visible after
    /// quiet. Values after the fetching call prove the in-call completion
    /// contract, not which UCX lane ran. On Beast's default TLS the peer
    /// lane is `amo(sysv/memory posix/memory)`, a UCT atomic lane (the
    /// mm transports advertise `atomic_fand` / `atomic_for`; measured with
    /// `UCX_LOG_LEVEL=info`, UCX 1.20.1). `UCX_ATOMIC_MODE=device` with no
    /// device-atomic iface selects `amo_am(sysv/memory)` instead: the
    /// active-message emulation lane, whose target-side handler applies
    /// `ucs_atomic_*` (`src/ucp/rma/amo_sw.c`). `UCX_TLS=tcp,self` has no
    /// UCT atomics; UCP emulates the fetch over `tcp` active messages
    /// (`amo_am`). That is not a native tcp atomic.
    ///
    /// The 08a feature-ignore is gone. This test stays `#[ignore]`d for
    /// the same reason as the other DVM tests: `cargo test` has no PMIx
    /// server, and `--ignored` is how `prterun` selects it. Removing the
    /// attribute would make that launch match nothing.
    #[cfg(feature = "ucx")]
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 AMO-capable PEs"]
    fn dvm_ucx_fetch_and_or() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        assert!(n >= 2, "need np >= 2");
        let peer = (pe + 1) % n;
        let ptr = crate::symheap::malloc(16).expect("symmetric slot");
        let base = crate::symheap::heap_base().unwrap();
        let off64 = crate::symheap::SymPtr::offset_from(ptr, base).expect("64-bit offset");
        let off32 = off64 + 8;
        crate::barrier::barrier_all().expect("slots exist on every PE");

        let pre = 0xF0F0_F0F0_F0F0_F0F0u64;
        let opnd = 0xFF00_FF00_FF00_FF00u64;
        crate::rma::atomic_fswap::<u64>(peer, off64, pre).expect("plant");
        let old = crate::rma::atomic_fand::<u64>(peer, off64, opnd).expect("fetch and");
        assert_eq!(old, pre, "fetch-and pre-op");
        let post = crate::rma::get::<u64>(peer, off64, 1).expect("read and")[0];
        assert_eq!(post, pre & opnd, "fetch-and post-op");
        assert_ne!(post, pre ^ opnd, "fetch-and must not be a xor");
        assert_ne!(post, pre | opnd, "fetch-and must not be an or");

        crate::rma::atomic_fswap::<u64>(peer, off64, pre).expect("plant");
        let old = crate::rma::atomic_for::<u64>(peer, off64, opnd).expect("fetch or");
        assert_eq!(old, pre, "fetch-or pre-op");
        let post = crate::rma::get::<u64>(peer, off64, 1).expect("read or")[0];
        assert_eq!(post, pre | opnd, "fetch-or post-op");
        assert_ne!(post, pre ^ opnd, "fetch-or must not be a xor");
        assert_ne!(post, pre & opnd, "fetch-or must not be an and");

        crate::rma::atomic_fswap::<u64>(peer, off64, pre).expect("plant");
        let old = crate::rma::atomic_fxor::<u64>(peer, off64, opnd).expect("fetch xor");
        assert_eq!(old, pre, "fetch-xor pre-op");
        let post = crate::rma::get::<u64>(peer, off64, 1).expect("read xor")[0];
        assert_eq!(post, pre ^ opnd, "fetch-xor post-op");

        // 32-bit alternating pattern, bit 31 set. These asserts check
        // the 32-bit word's values only: nothing here reads the bytes
        // past `off32 + 4`, so a 64-bit spill is not caught by this test
        // (the C test's tail bytes in tests-c/atomic_bitwise.c do that).
        let pre32 = 0xA5A5_A5A5u32;
        let opnd32 = 0x0F0F_0F0Fu32;
        crate::rma::atomic_fswap::<u32>(peer, off32, pre32).expect("plant32");
        let old = crate::rma::atomic_fand::<u32>(peer, off32, opnd32).expect("fetch and32");
        assert_eq!(old, pre32, "fetch-and32 pre-op");
        let post32 = crate::rma::get::<u32>(peer, off32, 1).expect("read and32")[0];
        assert_eq!(post32, pre32 & opnd32, "fetch-and32 post-op");
        assert_ne!(post32, pre32 ^ opnd32, "fetch-and32 must not be a xor");

        crate::rma::atomic_fswap::<u32>(peer, off32, pre32).expect("plant32");
        let old = crate::rma::atomic_for::<u32>(peer, off32, opnd32).expect("fetch or32");
        assert_eq!(old, pre32, "fetch-or32 pre-op");
        let post32 = crate::rma::get::<u32>(peer, off32, 1).expect("read or32")[0];
        assert_eq!(post32, pre32 | opnd32, "fetch-or32 post-op");
        assert_ne!(post32, pre32 ^ opnd32, "fetch-or32 must not be a xor");

        // Non-fetch or completes at quiet (SHMEM lower bound). On sm a
        // post often lands in-call, so this does not prove quiet caused
        // the store.
        crate::rma::atomic_fswap::<u64>(peer, off64, pre).expect("plant");
        crate::rma::atomic_or_post::<u64>(peer, off64, opnd).expect("post or");
        crate::rma::quiet().expect("quiet");
        let post = crate::rma::get::<u64>(peer, off64, 1).expect("read posted or")[0];
        assert_eq!(post, pre | opnd, "non-fetch or visible at quiet");

        crate::barrier::barrier_all().expect("drain before finalize");
        crate::init::finalize().expect("finalize");
    }
}
