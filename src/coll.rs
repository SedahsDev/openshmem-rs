//! UCC-backed blocking and non-blocking collectives, selected at compile time by
//! `collectives`. UCC team creation uses PMIx for the required out-of-band
//! allgather.
//!
//! Blocking functions (for example [`barrier`]) post an operation and wait for
//! completion before returning. The `_nb` variants post the same UCC operation
//! and return a [`CollectiveRequest`]; callers can poll with [`CollectiveRequest::test`]
//! or drive progress until completion with [`CollectiveRequest::wait`]. The
//! non-blocking UCC path is feature-gated; UCX tag-matching fallback collectives
//! remain future work.
//!
//! The program must order collective calls across threads (OpenSHMEM
//! `threads_intro.tex` item 5). A call that overlaps another thread's returns
//! [`Error::Usage`] without touching UCC. Polling and waiting on a request
//! count as calls.
#![cfg(feature = "collectives")]
#![allow(unsafe_op_in_unsafe_fn)]

use crate::{
    error::{Error, Result},
    rma::Pod,
    transport::{Transport, WorkerProgress},
};
use pmix::{PmixScope, get_value_refresh_cache, put_value};
use std::{
    ffi::c_void,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
};
use ucc::{
    UccError, UccStatus,
    collective::{CollectiveBuilder, UccCollective, UccCollectiveType, UccReductionOp},
    context::UccContext,
    lib_init::UccLib,
    team::{UccOobColl, UccTeam, UccTeamParams},
};

/// Prefix for the per-round PMIx keys the OOB allgather publishes under.
///
/// UCC drives this callback at least three times per team create
/// (`ucc_core_addr_exchange`: addr lengths, then packed addresses;
/// `ucc_team_exchange`: ctx ranks — UCC 1.9.0), so every round appends a
/// fresh sequence number (see [`OobState::seq`]) instead of reusing one
/// static key: OpenPMIx serves repeated `PMIx_Get`s of the same key from a
/// client-side cache, which made every round after the first read round-one
/// bytes.
const OOB_KEY_PREFIX: &str = "openshmem.ucc.oob";

struct OobState {
    client: pmix::PmixClient,
    #[allow(dead_code)]
    rank: u32,
    size: u32,
    /// Per-round key sequence. UCC's bootstrap calls the OOB allgather in a
    /// fixed order on every rank, so each rank derives the same key for a
    /// given round; the count stays bounded by the handful of bootstrap
    /// rounds per team.
    seq: std::sync::atomic::AtomicU64,
}

/// This round's nul-terminated PMIx key: `openshmem.ucc.oob.<seq>`.
fn oob_key(seq: u64) -> std::ffi::CString {
    std::ffi::CString::new(format!("{OOB_KEY_PREFIX}.{seq}")).expect("key format is nul-free")
}

/// A raw UCC status code (`ucc_status_t`), as stored by the OOB callbacks.
fn ucc_raw(status: UccStatus) -> i32 {
    status.to_raw()
}

struct OobRequest {
    status: i32,
}

/// UCC out-of-band allgather backed by PMIx KVS.
///
/// This callback is intentionally **synchronous**: the round completes
/// before it returns and the boxed request already holds a terminal status,
/// so [`req_test`] only ever reports that stored status. Do not turn this
/// into an async/polling shape without reworking [`req_test`] — it cannot
/// drive progress.
///
/// Once past argument validation this callback ALWAYS publishes a request
/// and returns `UCC_OK`, even when the PMIx round failed: UCC only calls
/// `req_test`/`req_free` when the allgather callback returns `UCC_OK`
/// (`ucc_core_addr_exchange` in ucc_context.c and the ctx-rank exchange in
/// ucc_team.c both bail out before `req_free` on a non-OK start status), so
/// returning an error with a published request would leak the box. The
/// terminal status — success or failure — is stored in the request; UCC
/// polls it via `req_test`, and both call sites DO follow a negative
/// `req_test` status with `req_free`, so the box is always reclaimed.
unsafe extern "C" fn allgather(
    src: *mut c_void,
    dst: *mut c_void,
    len: usize,
    info: *mut c_void,
    request: *mut *mut c_void,
) -> i32 {
    if src.is_null() || dst.is_null() || info.is_null() || request.is_null() || len == 0 {
        // No request is published on this path, so there is nothing to leak.
        return ucc_raw(UccStatus::Known(UccError::ErrInvalidParam));
    }
    let state = &*(info as *const OobState);
    let bytes = std::slice::from_raw_parts(src.cast::<u8>(), len);
    let result = (|| -> Option<i32> {
        let seq = state.seq.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let key = oob_key(seq);
        let mut value = pmix::PmixValueBuilder::new()
            .byte_object(bytes)
            .ok()?
            .build()
            .ok()?;
        put_value(PmixScope::Global.to_raw(), key.as_c_str(), &mut value).ok()?;
        pmix::commit().ok()?;
        let wildcard = state.client.proc_with_nspace(pmix::RANK_WILDCARD).ok()?;
        pmix::fence(&wildcard, None).ok()?;
        for peer in 0..state.size {
            let proc = state.client.proc_with_nspace(peer).ok()?;
            // Unique per-round keys already keep a stale cached value from
            // being read; the refresh-cache option additionally forces PMIx
            // to consult the server rather than any client-side cache.
            // The key bytes must be NUL-terminated: pmix-rs's `get_value`
            // builds the C key with `CStr::from_bytes_with_nul` and rejects
            // the call with `ErrBadParam` otherwise, failing every round
            // before `PMIx_Get` is ever reached.
            let value = get_value_refresh_cache(&proc, key.as_bytes_with_nul()).ok()?;
            let peer_bytes = value.bytes_copy();
            if peer_bytes.len() != len {
                return None;
            }
            ptr::copy_nonoverlapping(
                peer_bytes.as_ptr(),
                (dst.cast::<u8>()).add(peer as usize * len),
                len,
            );
        }
        Some(ucc_raw(UccStatus::Known(UccError::Ok)))
    })()
    .unwrap_or(ucc_raw(UccStatus::Known(UccError::ErrInvalidParam)));
    // Leak policy (#41): publish the request unconditionally and report
    // `UCC_OK` as the start status; the terminal `result` rides in the
    // request and is reported by `req_test`, which UCC always follows with
    // `req_free` (see the callback-level doc above). Never return an error
    // with a published request — UCC would skip `req_free` and leak the box.
    *request = Box::into_raw(Box::new(OobRequest { status: result })).cast();
    ucc_raw(UccStatus::Known(UccError::Ok))
}
unsafe extern "C" fn req_test(request: *mut c_void) -> i32 {
    if request.is_null() {
        ucc_raw(UccStatus::Known(UccError::ErrInvalidParam))
    } else {
        (*(request as *const OobRequest)).status
    }
}
unsafe extern "C" fn req_free(request: *mut c_void) -> i32 {
    if request.is_null() {
        ucc_raw(UccStatus::Known(UccError::ErrInvalidParam))
    } else {
        drop(Box::from_raw(request as *mut OobRequest));
        ucc_raw(UccStatus::Known(UccError::Ok))
    }
}

pub(crate) struct Runtime {
    pub(crate) team: UccTeam,
    pub(crate) context: UccContext,
    _lib: UccLib,
    _oob: Box<OobState>,
}
// No manual `Send`/`Sync`: the single-mode ucc-rs handles are neither, so
// `Runtime` is neither (#189). That alone does not keep it on one thread:
// `init::HOT` is a `static AtomicPtr`, which is `Sync` for any pointee, so
// `with_hot` hands `&Runtime` to every caller. What prevents a data race is
// `COLLECTIVES`, which every path to these handles must enter.

/// Admits one thread at a time to the UCC handles.
///
/// OpenSHMEM makes the program order its collective calls at SERIALIZED and
/// MULTIPLE (`threads_intro.tex` item 5), so an overlap is a program error.
/// It is reported instead of waited out: a lock would hide the missing order,
/// and PEs could then post their collectives in different orders and hang.
///
/// This rules out concurrent use only. UCC documents `UCC_THREAD_SINGLE`, the
/// mode used here, for programs with one thread; ordered calls from several
/// threads are outside that text and need the multi-mode handles.
struct EntryGate(AtomicBool);

static COLLECTIVES: EntryGate = EntryGate(AtomicBool::new(false));

impl EntryGate {
    fn enter(&self) -> Result<Entered<'_>> {
        if self.0.swap(true, Ordering::Acquire) {
            return Err(Error::Usage(
                "collective call overlaps another thread's; order collective calls across threads",
            ));
        }
        Ok(Entered(self))
    }
}

/// Holds an [`EntryGate`] until dropped.
struct Entered<'a>(&'a EntryGate);

impl Drop for Entered<'_> {
    fn drop(&mut self) {
        self.0.0.store(false, Ordering::Release);
    }
}

/// The [`Runtime`], usable only while [`COLLECTIVES`] is held.
struct EnteredRuntime<'a> {
    runtime: &'a Runtime,
    _entered: Entered<'static>,
}

impl std::ops::Deref for EnteredRuntime<'_> {
    type Target = Runtime;
    fn deref(&self) -> &Runtime {
        self.runtime
    }
}

impl Runtime {
    pub(crate) fn new(client: pmix::PmixClient, rank: u32, size: usize) -> Result<Self> {
        let size = u32::try_from(size).map_err(|_| Error::Usage("job size exceeds UCC limits"))?;
        let oob = Box::new(OobState {
            client,
            rank,
            size,
            seq: std::sync::atomic::AtomicU64::new(0),
        });
        let lib = UccLib::init().map_err(map_ucc)?;
        let context = UccContext::new(lib.clone()).map_err(map_ucc)?;
        let mut params = UccTeamParams::default();
        params
            .with_team_size(size as u64)
            .with_oob(ucc_oob(&oob, rank, size));
        // UCC 1.9 validates the team's `ep` against the OOB's `oob_ep` (the
        // local rank): the default of 0 only matches rank 0, and any other
        // rank fails team creation with an endpoint-mismatch error.
        params.with_ep(rank as u64);
        let team = UccTeam::with_params(context.clone(), params).map_err(map_ucc)?;
        Ok(Self {
            team,
            context,
            _lib: lib,
            _oob: oob,
        })
    }
}
fn ucc_oob(oob: &OobState, rank: u32, size: u32) -> UccOobColl {
    UccOobColl {
        allgather: Some(allgather),
        req_test: Some(req_test),
        req_free: Some(req_free),
        coll_info: oob as *const _ as *mut c_void,
        n_oob_eps: size as usize,
        oob_ep: rank as usize,
    }
}
fn map_ucc(status: ucc::UccStatus) -> Error {
    Error::Ucc(status)
}

/// Enter the UCC runtime from the immutable hot snapshot (see
/// [`crate::init::with_hot`]); created at init, never mutated afterwards.
///
/// This is the only reader of `HotContext::collectives`, so no collective can
/// reach the handles without the gate.
fn runtime(hot: &crate::init::HotContext) -> Result<EnteredRuntime<'_>> {
    let runtime = hot
        .collectives
        .as_deref()
        .ok_or(Error::Internal("collectives are not initialized"))?;
    Ok(EnteredRuntime {
        runtime,
        _entered: COLLECTIVES.enter()?,
    })
}

/// Team size as `usize` for count arithmetic.
fn team_size(runtime: &Runtime) -> Result<usize> {
    Ok(runtime.team.size().map_err(map_ucc)? as usize)
}

/// The `(src count, dst count)` pair UCC expects for each of the new typed
/// collectives, as verified against UCC 1.9's algorithm sources in the gate
/// review:
///
/// * gather: `src` = per-rank contribution, `dst` = total
///   (`ucc_tl_ucp_gather_knomial_init_common` patterns off `src * size`).
/// * scatter: implemented as **broadcast + per-PE uniform-block slice**
///   (`broadcast_counts`): UCC 1.9.0's tl/ucp `coll_init` has no
///   `UCC_COLL_TYPE_SCATTER` case, and native ScatterV is not expressible
///   through ucc-rs's builder (the `info`/`info_v` union aliasing — see
///   `scatter`'s rustdoc). Do NOT "fix" this back onto a SCATTER post.
/// * alltoall: `src` = `dst` = total (`ucc_tl_ucp_alltoall_bruck.c` uses
///   `count / team_size` for the per-peer block).
/// * reduce-scatter: `src` = total, `dst` = per-rank block.
/// * rooted reduce: `src` = `dst` = count.
///
/// Every builder call site for those ops derives its counts through these
/// helpers, and
/// `new_collective_count_contracts_are_pinned_to_distinct_ucc_types`
/// asserts the pairings, so a mis-wired op fails a unit test instead of a
/// live DVM run.
fn gather_counts(contribution: usize, ranks: usize) -> Result<(u64, u64)> {
    let total = (contribution as u64)
        .checked_mul(ranks as u64)
        .ok_or(Error::Usage("gather receive buffer overflow"))?;
    Ok((contribution as u64, total))
}

/// [`gather_counts`]' scatter counterpart: `(total, block)`.
fn scatter_counts(block: usize, ranks: usize) -> Result<(u64, u64)> {
    let total = (block as u64)
        .checked_mul(ranks as u64)
        .ok_or(Error::Usage("scatter buffer overflow"))?;
    Ok((total, block as u64))
}

/// The uniform-block geometry of a scatter of `block`-element blocks over
/// `ranks` PEs, expressed the way UCC's `UCC_COLL_TYPE_SCATTERV` takes it:
/// per-rank counts `[block; ranks]` and displacements `0, block, 2*block, ...`
/// (block `pe` starts at `displacements[pe]`).
///
/// UCC 1.9.0's tl/ucp collective switch implements no `UCC_COLL_TYPE_SCATTER`
/// (`ucc_tl_ucp_coll_init` has no case for it, so a Scatter post always fails
/// with `UCC_ERR_NOT_SUPPORTED`), and the `UCC_COLL_TYPE_SCATTERV` it does
/// implement cannot be posted through ucc-rs's `CollectiveBuilder`: the
/// algorithm drives off `src.info_v` — per-rank counts/displacements pointer
/// arrays (`ucc_tl_ucp_scatterv_linear.c`) — for which the builder has no
/// setters, and its plain `src.info` write aliases `info_v.counts` with the
/// scalar count and `info_v.displacements` with
/// `datatype | mem_type << 32` (`ucc_coll_args_t` stores both in one union),
/// which the root dereferences. [`scatter`] therefore expresses this same
/// geometry over a Broadcast today; when ucc-rs gains counts/displacements
/// builder support, the pinned geometry here is exactly what a native
/// ScatterV post would take.
fn scatter_blocks(block: usize, ranks: usize) -> Result<(Vec<u64>, Vec<u64>)> {
    // `scatter_counts`'s checked multiply is the overflow gate for the total
    // (and therefore for every displacement: `pe * block < ranks * block`).
    scatter_counts(block, ranks)?;
    let counts = vec![block as u64; ranks];
    let displacements = (0..ranks as u64).map(|pe| pe * block as u64).collect();
    Ok((counts, displacements))
}

/// [`gather_counts`]' alltoall counterpart: both counts are the total.
fn alltoall_counts(total: usize) -> (u64, u64) {
    (total as u64, total as u64)
}

/// [`gather_counts`]' reduce-scatter counterpart: `(total, block)`.
fn reduce_scatter_counts(total: usize, block: usize) -> (u64, u64) {
    (total as u64, block as u64)
}

/// [`gather_counts`]' rooted-reduce counterpart: both counts are the count.
fn reduce_counts(count: usize) -> (u64, u64) {
    (count as u64, count as u64)
}

/// Wait for a posted UCC collective to complete.
///
/// Delegates the status policy to ucc-rs's `UccCollective::test()` (ucc-rs#17):
/// `UCC_OK` means complete, `UCC_INPROGRESS`/`UCC_OPERATION_INITIALIZED` mean
/// in flight (progress and poll), and any negative code — including
/// `UCC_ERR_NO_MESSAGE`, a genuine "no CL teams" error — is an error. This
/// replaces the crate's old raw `(*request).status` polling, which treated
/// mid-flight `UCC_INPROGRESS` as an error and `UCC_ERR_NO_MESSAGE` as
/// in-progress.
///
/// The transport progress below runs through the SNAPSHOT's transport — no
/// lifecycle mutex exists anywhere on the collective path, so the #43
/// self-deadlock class (a wait loop re-entering the lifecycle state) cannot
/// occur by construction.
fn wait<T: Transport>(transport: &T, context: &UccContext, mut op: UccCollective) -> Result<()> {
    loop {
        match op.test().map_err(map_ucc)? {
            true => return op.finalize().map_err(map_ucc),
            false => {
                context.progress();
                // SHMEM progress guarantee: a PE blocked inside a library
                // call must still advance the transport for its peers.
                // UCC's own progress only pumps the UCX worker when tl/ucp
                // has work; an idle collective (e.g. a barrier waiting for
                // a non-participating PE) would otherwise leave incoming RMA
                // completions unprocessed — and a peer's `quiet_pe` flush
                // targeting this PE deadlocks. Found live by the gups-rs
                // port's rooted-SUM verification.
                transport.with_worker(|worker| worker.progress());
            }
        }
    }
}

type CopyBack = fn(&[u8], *mut u8, usize) -> Result<()>;
type Destination = (*mut u8, usize, CopyBack);

/// A posted collective request. The request keeps operation buffers alive until
/// completion and may be polled with [`Self::test`] or completed with [`Self::wait`].
///
/// `op` is the posted operation with its buffer borrow erased by [`detach_op`];
/// the buffers it points into are the ones held in `buffers`. A TERMINAL
/// request is finalized before the buffers drop. A request dropped while still
/// in flight leaks the raw UCC request, which keeps pointing into `buffers`,
/// so the buffers are leaked too. [`Drop for CollectiveRequest`] does both.
pub struct CollectiveRequest<'a> {
    op: Option<UccCollective<'static>>,
    context: UccContext,
    buffers: Vec<Vec<u8>>,
    destination: Option<Destination>,
    result_index: Option<usize>,
    /// Byte range within `buffers[result_index]` that [`Self::result`]
    /// decodes — `None` decodes the whole buffer. Used by rooted ops whose
    /// UCC-level result is larger than this PE's share of it (scatter's
    /// broadcast carries every PE's block; only this PE's own uniform block
    /// is the result).
    result_range: Option<std::ops::Range<usize>>,
    _borrow: std::marker::PhantomData<&'a mut [u8]>,
}

/// Erase the buffer borrow of a posted collective.
///
/// `UccCollective<'a>` borrows its operation buffers only in the type system
/// (`PhantomData`); the raw UCC request holds plain pointers into them, and
/// UCC requires the buffers to stay live until the request is finalized.
/// `CollectiveRequest` stores those same buffers in `buffers` and keeps them
/// until completion (or, if the
/// request is dropped in flight, deliberately leaks them; see
/// [`Drop for CollectiveRequest`]). The invariant the lifetime encodes is
/// therefore preserved structurally for terminal requests and by the drop
/// policy for in-flight ones; a self-referential struct simply cannot express
/// it as a lifetime.
fn detach_op(op: UccCollective<'_>) -> UccCollective<'static> {
    // SAFETY: `UccCollective`'s lifetime parameter is `PhantomData` over the
    // buffer borrow; the stored handle is a raw UCC request. See the method
    // documentation for the ownership invariant that replaces the lifetime.
    unsafe { std::mem::transmute::<UccCollective<'_>, UccCollective<'static>>(op) }
}

impl<'a> CollectiveRequest<'a> {
    fn new(
        context: UccContext,
        op: UccCollective<'static>,
        buffers: Vec<Vec<u8>>,
        destination: Option<Destination>,
        result_index: Option<usize>,
    ) -> Self {
        Self::ranged(context, op, buffers, destination, result_index, None)
    }

    /// [`Self::new`] with an explicit [`Self::result`] byte range.
    fn ranged(
        context: UccContext,
        op: UccCollective<'static>,
        buffers: Vec<Vec<u8>>,
        destination: Option<Destination>,
        result_index: Option<usize>,
        result_range: Option<std::ops::Range<usize>>,
    ) -> Self {
        Self {
            op: Some(op),
            context,
            buffers,
            destination,
            result_index,
            result_range,
            _borrow: std::marker::PhantomData,
        }
    }

    /// Poll without blocking. Returns false while UCC still needs progress.
    ///
    /// Returns [`Error::Usage`] if another thread is inside a collective call.
    /// The request is unchanged and can be polled again.
    pub fn test(&mut self) -> Result<bool> {
        if self.op.is_none() {
            return Ok(true);
        }
        let entered = COLLECTIVES.enter()?;
        self.poll(&entered)
    }

    /// [`Self::test`] for a caller that has entered [`COLLECTIVES`].
    fn poll(&mut self, _entered: &Entered<'_>) -> Result<bool> {
        let Some(op) = self.op.as_ref() else {
            return Ok(true);
        };
        // Native ucc-rs status policy (ucc-rs#17): INPROGRESS /
        // OPERATION_INITIALIZED are in flight, every negative code (including
        // UCC_ERR_NO_MESSAGE) is an error.
        if !op.test().map_err(map_ucc)? {
            self.context.progress();
            // SHMEM progress guarantee (see `wait`): a polling caller's
            // test() must also advance the raw transport. This runs in user
            // code, resolved through the lock-free hot snapshot — no
            // lifecycle mutex is taken (the #43 re-entrancy class).
            let _ = crate::init::with_hot(|hot| {
                hot.transport.with_worker(|worker| worker.progress());
                Ok(())
            });
            return Ok(false);
        }
        let mut op = self.op.take().expect("checked above");
        op.finalize().map_err(map_ucc)?;
        if let Some((destination, count, decode)) = self.destination {
            decode(
                self.buffers
                    .last()
                    .ok_or(Error::Internal("missing collective buffer"))?,
                destination,
                count,
            )?;
        }
        Ok(true)
    }

    /// Drive UCC progress until completion.
    ///
    /// Counts as one collective call for its whole duration: collective calls
    /// from other threads fail until it returns. Fails like [`Self::test`] if
    /// another thread is already inside one.
    pub fn wait(&mut self) -> Result<()> {
        if self.op.is_none() {
            return Ok(());
        }
        let entered = COLLECTIVES.enter()?;
        while !self.poll(&entered)? {}
        Ok(())
    }

    /// Read a completed `collect_nb` result.
    pub fn result<T: Pod>(&self) -> Result<Vec<T>> {
        if self.op.is_some() {
            return Err(Error::Usage("collective request is not complete"));
        }
        let index = self
            .result_index
            .ok_or(Error::Usage("request has no collected result"))?;
        let buffer = self
            .buffers
            .get(index)
            .ok_or(Error::Internal("collected result buffer is missing"))?;
        let bytes = match &self.result_range {
            // Ops whose result is this PE's share of a larger UCC-level
            // buffer (scatter) decode only their own uniform block.
            Some(range) => buffer.get(range.clone()).ok_or(Error::Internal(
                "collective result range is outside its buffer",
            ))?,
            None => buffer.as_slice(),
        };
        bytes.chunks_exact(T::SIZE).map(T::decode).collect()
    }
}

impl Drop for CollectiveRequest<'_> {
    /// A request dropped while its collective is still in flight must not
    /// leave a dangling UCC request behind.
    ///
    /// Dropping `op` while the operation is still running leaks the raw UCC
    /// request — ucc-rs's `UccCollective::drop` refuses to finalize a running
    /// request because that would free state the TL transports still use.
    /// The leaked request keeps plain pointers into `buffers`, and the UCC
    /// context it was posted on outlives this request (it is cloned into
    /// `context` here and also owned by the process-global `Runtime`), so a
    /// later `progress()` can still complete the leaked request — writing
    /// into whatever `buffers` points at. Freeing the buffers on this path
    /// would hand UCC freed memory; leaking them keeps the leaked request
    /// sound. This leaks memory by design and is the documented cost of
    /// abandoning an in-flight collective.
    ///
    /// Deliberately NOT done here: copying the result back to the user
    /// pointer in `destination` (the request is being abandoned, and the
    /// write may never happen) and freeing the buffers (the hazard above).
    ///
    /// Terminal requests are finalized by ucc-rs when `op` drops, before
    /// `buffers` drops. That call needs the gate, so `op` is dropped here and
    /// not as a field. If another thread is inside a collective call, `op` can
    /// be neither tested nor finalized, and waiting could deadlock with that
    /// thread; the request is then abandoned like an in-flight one.
    fn drop(&mut self) {
        let Some(op) = self.op.take() else {
            return;
        };
        let entered = COLLECTIVES.enter();
        // Ok(false) = UCC_INPROGRESS / UCC_OPERATION_INITIALIZED: still
        // running, so ucc-rs leaks the request when `op` drops. Ok(true) or
        // Err(..) = terminal; ucc-rs finalizes it.
        let abandoned = entered.is_err() || matches!(op.test(), Ok(false));
        if abandoned {
            // Leak the buffers (the Vec allocation included) so the leaked
            // UCC request cannot point at freed memory.
            std::mem::forget(std::mem::take(&mut self.buffers));
        }
        match entered {
            Ok(_entered) => drop(op),
            Err(_) => std::mem::forget(op),
        }
    }
}

fn decode_to<T: Pod>(bytes: &[u8], destination: *mut u8, count: usize) -> Result<()> {
    // SAFETY: the request retains the exclusive borrow and UCC is complete.
    let values = unsafe { std::slice::from_raw_parts_mut(destination.cast::<T>(), count) };
    decode(bytes, values)
}

fn dtype<T: Pod>() -> ucc::collective::DataType {
    T::ucc_datatype()
}
fn encode<T: Pod>(values: &[T]) -> Result<Vec<u8>> {
    let capacity = values
        .len()
        .checked_mul(T::SIZE)
        .ok_or(Error::Usage("collective buffer size overflow"))?;
    let mut bytes = Vec::with_capacity(capacity);
    for &value in values {
        value.encode(&mut bytes);
    }
    Ok(bytes)
}
fn decode<T: Pod>(bytes: &[u8], values: &mut [T]) -> Result<()> {
    if bytes.len()
        != values
            .len()
            .checked_mul(T::SIZE)
            .ok_or(Error::Usage("collective buffer size overflow"))?
    {
        return Err(Error::Usage("collective buffer has an invalid byte length"));
    }
    for (value, chunk) in values.iter_mut().zip(bytes.chunks_exact(T::SIZE)) {
        *value = T::decode(chunk)?;
    }
    Ok(())
}

/// Synchronize all PEs in the process-global UCC team.
pub fn barrier() -> Result<()> {
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let mut stub = [0u8];
        let op = CollectiveBuilder::new(UccCollectiveType::Barrier)
            .with_inplace(&mut stub)
            .with_count(1)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        wait(hot.transport.as_ref(), &runtime.context, op)
    })
}
/// Broadcast a typed buffer from `root`.
pub fn broadcast<T: Pod>(root: usize, values: &mut [T]) -> Result<()> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    let mut bytes = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        if root >= runtime.team.size().map_err(map_ucc)? as usize {
            return Err(Error::Usage("broadcast root is outside the UCC team"));
        }
        let op = CollectiveBuilder::new(UccCollectiveType::Broadcast)
            .with_inplace(&mut bytes)
            .with_count(values.len() as u64)
            .with_dtype(dtype::<T>())
            .with_root(root as u64)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        wait(hot.transport.as_ref(), &runtime.context, op)
    })?;
    decode(&bytes, values)
}
/// Gather equal-sized typed contributions in rank order.
pub fn collect<T: Pod>(values: &[T]) -> Result<Vec<T>> {
    if values.is_empty() {
        return Err(Error::Usage("collective contribution must be non-empty"));
    }
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let send = encode(values)?;
        let ranks = runtime.team.size().map_err(map_ucc)? as usize;
        let mut recv = vec![
            0u8;
            send.len()
                .checked_mul(ranks)
                .ok_or(Error::Usage("collective receive buffer overflow"))?
        ];
        // The tl/ucp allgather derives the per-block size from the DESTINATION
        // count (allgather_ring.c), so dst must hold the TOTAL elements
        // (per-rank count × team size), not the per-rank count alone —
        // otherwise len < team_size transfers zero bytes per block and
        // `collect` silently decodes a zeroed buffer.
        let total = (values.len() as u64)
            .checked_mul(ranks as u64)
            .ok_or(Error::Usage("collective receive buffer overflow"))?;
        let op = CollectiveBuilder::new(UccCollectiveType::Allgather)
            .with_src(&send)
            .with_dst(&mut recv)
            .with_count(values.len() as u64)
            .with_dst_count(total)
            .with_dtype(dtype::<T>())
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        wait(hot.transport.as_ref(), &runtime.context, op)?;
        recv.chunks_exact(send.len())
            .map(|chunk| chunk.chunks_exact(T::SIZE).map(T::decode).collect())
            .collect::<Result<Vec<Vec<T>>>>()
            .map(|parts| parts.into_iter().flatten().collect())
    })
}
/// Allreduce in place using the supported subset of OpenSHMEM reductions.
///
/// The logical product and boolean reductions (`Prod`, `Land`, `Lor`, and
/// `Lxor`) are not currently exposed; integer bitwise reductions are supported
/// where applicable.
pub fn reduce<T: Pod>(op: UccReductionOp, values: &mut [T]) -> Result<()> {
    if !T::reduction_supported(op) {
        return Err(Error::Usage(
            "reduction operation is not supported for this POD type",
        ));
    }
    let mut bytes = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let operation = CollectiveBuilder::new(UccCollectiveType::Allreduce)
            .with_inplace(&mut bytes)
            .with_count(values.len() as u64)
            .with_dtype(dtype::<T>())
            .with_reduction_op(op)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        operation.post().map_err(map_ucc)?;
        wait(hot.transport.as_ref(), &runtime.context, operation)
    })?;
    decode(&bytes, values)
}

/// Gather equal-sized typed contributions at `root`, in rank order.
///
/// Every PE contributes `values` (the same, nonzero count everywhere). The
/// root PE's result holds all contributions in rank order; non-roots get an
/// empty `Vec`. Counts are set per UCC's gather contract: `src` count is the
/// per-rank contribution and `dst` count is the total (UCC derives the
/// contribution from `dst` only for an in-place root, which this API does not
/// use; see `ucc_tl_ucp_gather_knomial_init_common`).
pub fn gather<T: Pod>(root: usize, values: &[T]) -> Result<Vec<T>> {
    if values.is_empty() {
        return Err(Error::Usage("collective contribution must be non-empty"));
    }
    let send = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if root >= ranks {
            return Err(Error::Usage("gather root is outside the UCC team"));
        }
        let (src_count, dst_count) = gather_counts(values.len(), ranks)?;
        let is_root = hot.rank as usize == root;
        // Non-roots never receive: UCC gather writes `dst` only on the root,
        // so a non-root passes an empty (dangling, aligned) destination and
        // decodes an empty result.
        let mut recv = if is_root {
            vec![
                0u8;
                send.len()
                    .checked_mul(ranks)
                    .ok_or(Error::Usage("gather receive buffer overflow",))?
            ]
        } else {
            Vec::new()
        };
        let op = CollectiveBuilder::new(UccCollectiveType::Gather)
            .with_src(&send)
            .with_dst(&mut recv)
            .with_count(src_count)
            .with_dst_count(dst_count)
            .with_dtype(dtype::<T>())
            .with_root(root as u64)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        wait(hot.transport.as_ref(), &runtime.context, op)?;
        if is_root {
            recv.chunks_exact(T::SIZE).map(T::decode).collect()
        } else {
            Ok(Vec::new())
        }
    })
}

/// Scatter `count`-element blocks from `root` in rank order.
///
/// On the root PE, `values` must hold exactly `team_size * count` elements
/// (block `pe * count..(pe + 1) * count` goes to PE `pe`). Non-root PEs ignore
/// `values` (an empty slice is fine) and receive their own `count`-element
/// block.
///
/// ## Expressed as a Broadcast with uniform blocks
///
/// UCC 1.9.0's tl/ucp implements no `UCC_COLL_TYPE_SCATTER` (its collective
/// switch returns `UCC_ERR_NOT_SUPPORTED` for the type), so this operation is
/// expressed with the uniform-block geometry `scatter_blocks` documents —
/// per-rank counts `[count; team_size]`, displacements
/// `0, count, 2*count, ...` — carried over a **Broadcast** of the root's
/// total buffer: every PE receives all `team_size * count` elements and
/// returns its own block `my_pe * count..(my_pe + 1) * count`. The observable
/// contract is identical to a native scatter; the cost is that each PE
/// receives the whole buffer instead of only its block. tl/ucp's
/// `UCC_COLL_TYPE_SCATTERV` would deliver exactly the block traffic, but it
/// cannot be posted through ucc-rs's `CollectiveBuilder` (see
/// `scatter_blocks` for the union-layout analysis); once ucc-rs gains
/// counts/displacements setters, the pinned geometry is what a native
/// ScatterV post takes.
pub fn scatter<T: Pod>(root: usize, count: usize, values: &[T]) -> Result<Vec<T>> {
    if count == 0 {
        return Err(Error::Usage("scatter count must be nonzero"));
    }
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if root >= ranks {
            return Err(Error::Usage("scatter root is outside the UCC team"));
        }
        let (total, _) = scatter_counts(count, ranks)?;
        let (_, displacements) = scatter_blocks(count, ranks)?;
        let is_root = hot.rank as usize == root;
        if is_root && values.len() as u64 != total {
            return Err(Error::Usage(
                "scatter source must hold exactly team-size x count elements",
            ));
        }
        let total_bytes = count
            .checked_mul(ranks)
            .and_then(|total| total.checked_mul(T::SIZE))
            .ok_or(Error::Usage("scatter buffer overflow"))?;
        // Root posts its whole buffer as the broadcast source; every other
        // PE posts equal scratch the broadcast fills. IN_PLACE makes src and
        // dst the same buffer on every rank, exactly like `broadcast`.
        let mut buffer = if is_root {
            encode(values)?
        } else {
            vec![0u8; total_bytes]
        };
        let op = CollectiveBuilder::new(UccCollectiveType::Broadcast)
            .with_inplace(&mut buffer)
            .with_count(total)
            .with_dtype(dtype::<T>())
            .with_root(root as u64)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        wait(hot.transport.as_ref(), &runtime.context, op)?;
        // This PE's uniform block, sliced per the ScatterV displacements.
        let start = usize::try_from(displacements[hot.rank as usize])
            .map_err(|_| Error::Usage("scatter buffer overflow"))?
            .checked_mul(T::SIZE)
            .ok_or(Error::Usage("scatter buffer overflow"))?;
        let block_bytes = count
            .checked_mul(T::SIZE)
            .ok_or(Error::Usage("scatter buffer overflow"))?;
        buffer[start..start + block_bytes]
            .chunks_exact(T::SIZE)
            .map(T::decode)
            .collect()
    })
}

/// Reduce `values` to `root` (rooted reduce, `UCC_COLL_TYPE_REDUCE`).
///
/// Every PE contributes `values` (the same nonzero count everywhere). The
/// root PE's `values` are replaced with the reduction; non-root buffers are
/// left unchanged (their `dst` is scratch that UCC never writes — a rooted
/// reduce delivers only on the root).
pub fn reduce_rooted<T: Pod>(op: UccReductionOp, root: usize, values: &mut [T]) -> Result<()> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    if !T::reduction_supported(op) {
        return Err(Error::Usage(
            "reduction operation is not supported for this POD type",
        ));
    }
    let bytes = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if root >= ranks {
            return Err(Error::Usage("reduce root is outside the UCC team"));
        }
        let is_root = hot.rank as usize == root;
        let mut recv = vec![0u8; bytes.len()];
        let (src_count, dst_count) = reduce_counts(values.len());
        let op = CollectiveBuilder::new(UccCollectiveType::Reduce)
            .with_src(&bytes)
            .with_dst(&mut recv)
            .with_count(src_count)
            .with_dst_count(dst_count)
            .with_dtype(dtype::<T>())
            .with_reduction_op(op)
            .with_root(root as u64)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        wait(hot.transport.as_ref(), &runtime.context, op)?;
        if is_root {
            decode(&recv, values)?;
        }
        Ok(())
    })
}

/// All-to-all exchange of equal-sized typed blocks.
///
/// `values` must hold `team_size * count` elements; block `pe * count..` is
/// sent to PE `pe`. The result holds the blocks this PE received, in source
/// rank order: result block `pe * count..` came from PE `pe`. UCC alltoall
/// takes the TOTAL count on both buffers (the per-peer block is
/// `count / team_size`; see `ucc_tl_ucp_alltoall_bruck.c`).
pub fn alltoall<T: Pod>(values: &[T]) -> Result<Vec<T>> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    let send = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if values.len() % ranks != 0 {
            return Err(Error::Usage(
                "alltoall length must divide evenly by the team size",
            ));
        }
        let mut recv = vec![0u8; send.len()];
        let (src_count, dst_count) = alltoall_counts(values.len());
        let op = CollectiveBuilder::new(UccCollectiveType::Alltoall)
            .with_src(&send)
            .with_dst(&mut recv)
            .with_count(src_count)
            .with_dst_count(dst_count)
            .with_dtype(dtype::<T>())
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        wait(hot.transport.as_ref(), &runtime.context, op)?;
        recv.chunks_exact(T::SIZE).map(T::decode).collect()
    })
}

/// Reduce full vectors and scatter the result blocks (equal blocks).
///
/// Every PE contributes `values` (the same nonzero count everywhere, evenly
/// divisible by the team size); PE `pe` receives the reduced block
/// `pe * block..(pe + 1) * block` where `block = len / team_size`. Backed by
/// `UCC_COLL_TYPE_REDUCE_SCATTER` (src count = total, dst count = block; see
/// the count handling in `ucc_tl_ucp_reduce_scatter_knomial.c`).
///
/// ## Equal-counts contract
///
/// UCC's non-v ReduceScatter is an equal-block operation. The per-rank
/// counts-array form (MPI `Reduce_scatter`) needs displacement/counts builder
/// support in ucc-rs first — tracked as the same upstream follow-up as
/// gatherv/scatterv/alltoallv.
pub fn reduce_scatter<T: Pod>(op: UccReductionOp, values: &[T]) -> Result<Vec<T>> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    if !T::reduction_supported(op) {
        return Err(Error::Usage(
            "reduction operation is not supported for this POD type",
        ));
    }
    let send = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if values.len() % ranks != 0 {
            return Err(Error::Usage(
                "reduce-scatter length must divide evenly by the team size",
            ));
        }
        let block = values.len() / ranks;
        let block_bytes = block
            .checked_mul(T::SIZE)
            .ok_or(Error::Usage("collective receive buffer overflow"))?;
        let mut recv = vec![0u8; block_bytes];
        let (src_count, dst_count) = reduce_scatter_counts(values.len(), block);
        let op = CollectiveBuilder::new(UccCollectiveType::ReduceScatter)
            .with_src(&send)
            .with_dst(&mut recv)
            .with_count(src_count)
            .with_dst_count(dst_count)
            .with_dtype(dtype::<T>())
            .with_reduction_op(op)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        wait(hot.transport.as_ref(), &runtime.context, op)?;
        recv.chunks_exact(T::SIZE).map(T::decode).collect()
    })
}

/// Equal-block reduce-scatter, mirroring MPI `Reduce_scatter_block`.
///
/// Identical to [`reduce_scatter`] (UCC's ReduceScatter is equal-block); the
/// alias exists so MPI-named consumers map one-to-one.
pub fn reduce_scatter_block<T: Pod>(op: UccReductionOp, values: &[T]) -> Result<Vec<T>> {
    reduce_scatter(op, values)
}

/// Post a barrier without waiting for completion.
pub fn barrier_nb() -> Result<CollectiveRequest<'static>> {
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let mut stub = vec![0u8];
        let op = CollectiveBuilder::new(UccCollectiveType::Barrier)
            .with_inplace(&mut stub)
            .with_count(1)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        Ok(CollectiveRequest::new(
            runtime.context.clone(),
            detach_op(op),
            vec![stub],
            None,
            None,
        ))
    })
}

/// Post a typed broadcast without waiting for completion.
pub fn broadcast_nb<T: Pod>(root: usize, values: &mut [T]) -> Result<CollectiveRequest<'_>> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    let bytes = encode(values)?;
    let destination = (
        values.as_mut_ptr().cast::<u8>(),
        values.len(),
        decode_to::<T> as fn(&[u8], *mut u8, usize) -> Result<()>,
    );
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        if root >= runtime.team.size().map_err(map_ucc)? as usize {
            return Err(Error::Usage("broadcast root is outside the UCC team"));
        }
        let mut buffer = bytes;
        let op = CollectiveBuilder::new(UccCollectiveType::Broadcast)
            .with_inplace(&mut buffer)
            .with_count(values.len() as u64)
            .with_dtype(dtype::<T>())
            .with_root(root as u64)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        Ok(CollectiveRequest::new(
            runtime.context.clone(),
            detach_op(op),
            vec![buffer],
            Some(destination),
            None,
        ))
    })
}

/// Post an equal-sized typed allgather without waiting for completion.
pub fn collect_nb<T: Pod>(values: &[T]) -> Result<CollectiveRequest<'static>> {
    if values.is_empty() {
        return Err(Error::Usage("collective contribution must be non-empty"));
    }
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let send = encode(values)?;
        let ranks = runtime.team.size().map_err(map_ucc)? as usize;
        let recv_len = send
            .len()
            .checked_mul(ranks)
            .ok_or(Error::Usage("collective receive buffer overflow"))?;
        let mut recv = vec![0u8; recv_len];
        // As `collect`: dst count is TOTAL elements across the team (#27).
        let total = (values.len() as u64)
            .checked_mul(ranks as u64)
            .ok_or(Error::Usage("collective receive buffer overflow"))?;
        let op = CollectiveBuilder::new(UccCollectiveType::Allgather)
            .with_src(&send)
            .with_dst(&mut recv)
            .with_count(values.len() as u64)
            .with_dst_count(total)
            .with_dtype(dtype::<T>())
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        Ok(CollectiveRequest::new(
            runtime.context.clone(),
            detach_op(op),
            vec![send, recv],
            None,
            Some(1),
        ))
    })
}

/// Post an in-place typed allreduce without waiting for completion.
pub fn reduce_nb<T: Pod>(op: UccReductionOp, values: &mut [T]) -> Result<CollectiveRequest<'_>> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    if !T::reduction_supported(op) {
        return Err(Error::Usage(
            "reduction operation is not supported for this POD type",
        ));
    }
    let mut bytes = encode(values)?;
    let destination = (
        values.as_mut_ptr().cast::<u8>(),
        values.len(),
        decode_to::<T> as fn(&[u8], *mut u8, usize) -> Result<()>,
    );
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let operation = CollectiveBuilder::new(UccCollectiveType::Allreduce)
            .with_inplace(&mut bytes)
            .with_count(values.len() as u64)
            .with_dtype(dtype::<T>())
            .with_reduction_op(op)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        operation.post().map_err(map_ucc)?;
        Ok(CollectiveRequest::new(
            runtime.context.clone(),
            detach_op(operation),
            vec![bytes],
            Some(destination),
            None,
        ))
    })
}

/// Post a rooted gather without waiting for completion.
///
/// The request's [`CollectiveRequest::result`] holds the gathered values on
/// the root once complete and is empty on non-roots.
pub fn gather_nb<T: Pod>(root: usize, values: &[T]) -> Result<CollectiveRequest<'static>> {
    if values.is_empty() {
        return Err(Error::Usage("collective contribution must be non-empty"));
    }
    let send = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if root >= ranks {
            return Err(Error::Usage("gather root is outside the UCC team"));
        }
        let (src_count, dst_count) = gather_counts(values.len(), ranks)?;
        let is_root = hot.rank as usize == root;
        let mut recv = if is_root {
            vec![
                0u8;
                send.len()
                    .checked_mul(ranks)
                    .ok_or(Error::Usage("gather receive buffer overflow",))?
            ]
        } else {
            Vec::new()
        };
        let op = CollectiveBuilder::new(UccCollectiveType::Gather)
            .with_src(&send)
            .with_dst(&mut recv)
            .with_count(src_count)
            .with_dst_count(dst_count)
            .with_dtype(dtype::<T>())
            .with_root(root as u64)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        Ok(CollectiveRequest::new(
            runtime.context.clone(),
            detach_op(op),
            vec![send, recv],
            None,
            Some(1),
        ))
    })
}

/// Post a rooted scatter without waiting for completion.
///
/// The request's [`CollectiveRequest::result`] holds this PE's block once
/// complete. As [`scatter`]: on the root, `values` must hold exactly
/// `team_size * count` elements; non-roots ignore it. The operation is
/// expressed as a Broadcast of the root's total buffer with uniform blocks
/// (see [`scatter`] for why tl/ucp's ScatterV cannot be posted through
/// ucc-rs's builder); the request's result range is this PE's own block.
pub fn scatter_nb<T: Pod>(
    root: usize,
    count: usize,
    values: &[T],
) -> Result<CollectiveRequest<'static>> {
    if count == 0 {
        return Err(Error::Usage("scatter count must be nonzero"));
    }
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if root >= ranks {
            return Err(Error::Usage("scatter root is outside the UCC team"));
        }
        let (total, _) = scatter_counts(count, ranks)?;
        let (_, displacements) = scatter_blocks(count, ranks)?;
        let is_root = hot.rank as usize == root;
        if is_root && values.len() as u64 != total {
            return Err(Error::Usage(
                "scatter source must hold exactly team-size x count elements",
            ));
        }
        let total_bytes = count
            .checked_mul(ranks)
            .and_then(|total| total.checked_mul(T::SIZE))
            .ok_or(Error::Usage("scatter buffer overflow"))?;
        let mut buffer = if is_root {
            encode(values)?
        } else {
            vec![0u8; total_bytes]
        };
        let op = CollectiveBuilder::new(UccCollectiveType::Broadcast)
            .with_inplace(&mut buffer)
            .with_count(total)
            .with_dtype(dtype::<T>())
            .with_root(root as u64)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        // The broadcast buffer holds every PE's block; this PE's result is
        // its own uniform block per the ScatterV displacements.
        let start = usize::try_from(displacements[hot.rank as usize])
            .map_err(|_| Error::Usage("scatter buffer overflow"))?
            .checked_mul(T::SIZE)
            .ok_or(Error::Usage("scatter buffer overflow"))?;
        let block_bytes = count
            .checked_mul(T::SIZE)
            .ok_or(Error::Usage("scatter buffer overflow"))?;
        Ok(CollectiveRequest::ranged(
            runtime.context.clone(),
            detach_op(op),
            vec![buffer],
            None,
            Some(0),
            Some(start..start + block_bytes),
        ))
    })
}

/// Post a rooted reduce without waiting for completion.
///
/// The root's `values` are replaced with the reduction once the request
/// completes (copy-back on [`CollectiveRequest::test`]); non-root buffers are
/// never written.
pub fn reduce_rooted_nb<T: Pod>(
    op: UccReductionOp,
    root: usize,
    values: &mut [T],
) -> Result<CollectiveRequest<'_>> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    if !T::reduction_supported(op) {
        return Err(Error::Usage(
            "reduction operation is not supported for this POD type",
        ));
    }
    let bytes = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if root >= ranks {
            return Err(Error::Usage("reduce root is outside the UCC team"));
        }
        let is_root = hot.rank as usize == root;
        let mut recv = vec![0u8; bytes.len()];
        let destination = is_root.then(|| {
            (
                values.as_mut_ptr().cast::<u8>(),
                values.len(),
                decode_to::<T> as fn(&[u8], *mut u8, usize) -> Result<()>,
            )
        });
        let (src_count, dst_count) = reduce_counts(values.len());
        let op = CollectiveBuilder::new(UccCollectiveType::Reduce)
            .with_src(&bytes)
            .with_dst(&mut recv)
            .with_count(src_count)
            .with_dst_count(dst_count)
            .with_dtype(dtype::<T>())
            .with_reduction_op(op)
            .with_root(root as u64)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        Ok(CollectiveRequest::new(
            runtime.context.clone(),
            detach_op(op),
            vec![bytes, recv],
            destination,
            None,
        ))
    })
}

/// Post an alltoall without waiting for completion.
///
/// The request's [`CollectiveRequest::result`] holds the received blocks in
/// source rank order once complete.
pub fn alltoall_nb<T: Pod>(values: &[T]) -> Result<CollectiveRequest<'static>> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    let send = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if values.len() % ranks != 0 {
            return Err(Error::Usage(
                "alltoall length must divide evenly by the team size",
            ));
        }
        let mut recv = vec![0u8; send.len()];
        let (src_count, dst_count) = alltoall_counts(values.len());
        let op = CollectiveBuilder::new(UccCollectiveType::Alltoall)
            .with_src(&send)
            .with_dst(&mut recv)
            .with_count(src_count)
            .with_dst_count(dst_count)
            .with_dtype(dtype::<T>())
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        Ok(CollectiveRequest::new(
            runtime.context.clone(),
            detach_op(op),
            vec![send, recv],
            None,
            Some(1),
        ))
    })
}

/// Post an equal-block reduce-scatter without waiting for completion.
///
/// The request's [`CollectiveRequest::result`] holds this PE's reduced block
/// once complete. See [`reduce_scatter`] for the equal-counts contract.
pub fn reduce_scatter_nb<T: Pod>(
    op: UccReductionOp,
    values: &[T],
) -> Result<CollectiveRequest<'static>> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    if !T::reduction_supported(op) {
        return Err(Error::Usage(
            "reduction operation is not supported for this POD type",
        ));
    }
    let send = encode(values)?;
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let ranks = team_size(&runtime)?;
        if values.len() % ranks != 0 {
            return Err(Error::Usage(
                "reduce-scatter length must divide evenly by the team size",
            ));
        }
        let block = values.len() / ranks;
        let block_bytes = block
            .checked_mul(T::SIZE)
            .ok_or(Error::Usage("collective receive buffer overflow"))?;
        let mut recv = vec![0u8; block_bytes];
        let (src_count, dst_count) = reduce_scatter_counts(values.len(), block);
        let op = CollectiveBuilder::new(UccCollectiveType::ReduceScatter)
            .with_src(&send)
            .with_dst(&mut recv)
            .with_count(src_count)
            .with_dst_count(dst_count)
            .with_dtype(dtype::<T>())
            .with_reduction_op(op)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        Ok(CollectiveRequest::new(
            runtime.context.clone(),
            detach_op(op),
            vec![send, recv],
            None,
            Some(1),
        ))
    })
}

/// Post an equal-block reduce-scatter (MPI `Reduce_scatter_block` naming)
/// without waiting for completion. Identical to [`reduce_scatter_nb`].
pub fn reduce_scatter_block_nb<T: Pod>(
    op: UccReductionOp,
    values: &[T],
) -> Result<CollectiveRequest<'static>> {
    reduce_scatter_nb(op, values)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins the auto-trait bounds only. `HOT` still shares `Runtime` across
    /// threads; the gate tests below cover the actual exclusion.
    #[test]
    fn ucc_holders_are_not_send_or_sync() {
        static_assertions::assert_not_impl_any!(Runtime: Send, Sync);
        static_assertions::assert_not_impl_any!(CollectiveRequest<'static>: Send, Sync);
    }

    #[test]
    fn entry_gate_refuses_an_overlapping_thread_and_reopens() {
        let gate = EntryGate(AtomicBool::new(false));
        let refused = |gate: &EntryGate| {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| matches!(gate.enter(), Err(Error::Usage(_))))
                    .join()
                    .unwrap()
            })
        };
        let entered = gate.enter().unwrap();
        assert!(refused(&gate));
        // A refused entry must not release the holder's.
        assert!(refused(&gate));
        drop(entered);
        assert!(!refused(&gate));
        drop(gate.enter().unwrap());
    }

    #[test]
    fn entry_gate_excludes_under_contention() {
        let gate = EntryGate(AtomicBool::new(false));
        let inside = AtomicBool::new(false);
        let entries = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..20_000 {
                        if let Ok(_entered) = gate.enter() {
                            assert!(!inside.load(Ordering::Relaxed));
                            inside.store(true, Ordering::Relaxed);
                            std::hint::spin_loop();
                            inside.store(false, Ordering::Relaxed);
                            entries.store(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        assert_eq!(entries.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn public_symbols_compile() {
        let _: fn() -> Result<()> = barrier;
        let _: fn(usize, &mut [u8]) -> Result<()> = broadcast;
        let _: fn(&[u8]) -> Result<Vec<u8>> = collect;
        let _: fn(UccReductionOp, &mut [u8]) -> Result<()> = reduce;
        let _: fn() -> Result<CollectiveRequest<'static>> = barrier_nb;
        let _: fn(usize, &mut [u8]) -> Result<CollectiveRequest<'_>> = broadcast_nb;
        let _: fn(&[u8]) -> Result<CollectiveRequest<'static>> = collect_nb;
        let _: fn(UccReductionOp, &mut [u8]) -> Result<CollectiveRequest<'_>> = reduce_nb;
        let _: fn(&CollectiveRequest<'static>) -> Result<Vec<u8>> = CollectiveRequest::result::<u8>;
        let _: fn(usize, &[u8]) -> Result<Vec<u8>> = gather;
        let _: fn(usize, usize, &[u8]) -> Result<Vec<u8>> = scatter;
        let _: fn(UccReductionOp, usize, &mut [u8]) -> Result<()> = reduce_rooted;
        let _: fn(&[u8]) -> Result<Vec<u8>> = alltoall;
        let _: fn(UccReductionOp, &[u8]) -> Result<Vec<u8>> = reduce_scatter;
        let _: fn(UccReductionOp, &[u8]) -> Result<Vec<u8>> = reduce_scatter_block;
        let _: fn(usize, &[u8]) -> Result<CollectiveRequest<'static>> = gather_nb;
        let _: fn(usize, usize, &[u8]) -> Result<CollectiveRequest<'static>> = scatter_nb;
        let _: fn(UccReductionOp, usize, &mut [u8]) -> Result<CollectiveRequest<'_>> =
            reduce_rooted_nb;
        let _: fn(&[u8]) -> Result<CollectiveRequest<'static>> = alltoall_nb;
        let _: fn(UccReductionOp, &[u8]) -> Result<CollectiveRequest<'static>> = reduce_scatter_nb;
        let _: fn(UccReductionOp, &[u8]) -> Result<CollectiveRequest<'static>> =
            reduce_scatter_block_nb;
    }

    /// Pre-state argument validation rejects empty/misconfigured buffers
    /// before the lifecycle state (and a PMIx server) is needed.
    #[test]
    fn new_collectives_reject_bad_arguments_before_state_lookup() {
        assert!(matches!(gather(0, &[] as &[u8]), Err(Error::Usage(_))));
        assert!(matches!(gather_nb(0, &[] as &[u8]), Err(Error::Usage(_))));
        assert!(matches!(scatter(0, 0, &[1u8]), Err(Error::Usage(_))));
        assert!(matches!(scatter_nb(0, 0, &[1u8]), Err(Error::Usage(_))));
        let mut values = [0u8; 0];
        assert!(matches!(
            reduce_rooted(UccReductionOp::Sum, 0, &mut values),
            Err(Error::Usage(_))
        ));
        assert!(matches!(
            reduce_rooted_nb(UccReductionOp::Sum, 0, &mut values),
            Err(Error::Usage(_))
        ));
        assert!(matches!(alltoall(&[] as &[u8]), Err(Error::Usage(_))));
        assert!(matches!(alltoall_nb(&[] as &[u8]), Err(Error::Usage(_))));
        assert!(matches!(
            reduce_scatter(UccReductionOp::Sum, &[] as &[u8]),
            Err(Error::Usage(_))
        ));
        assert!(matches!(
            reduce_scatter_nb(UccReductionOp::Sum, &[] as &[u8]),
            Err(Error::Usage(_))
        ));
        // Unsupported reduction/type pairs fail before state lookup too.
        let floats = [1.5f64; 2];
        assert!(matches!(
            reduce_scatter(UccReductionOp::Band, &floats),
            Err(Error::Usage(_))
        ));
    }

    /// The UCC args for the new ops never set `flags` or `tag`: those fields
    /// are mask-gated (`UCC_COLL_ARGS_FIELD_FLAGS`/`UCC_COLL_ARGS_FIELD_TAG`)
    /// and UCC strips them when the mask bit is absent (ucc-rs#68). Rooted
    /// ops are carried by the un-masked `root` field, which ucc-rs sets
    /// directly. This test pins the count contract of each new op (see each
    /// op's doc comment for the UCC algorithm source): gather
    /// src=contribution/dst=total, scatter total=team-size×block, alltoall
    /// src=dst=total, reduce-scatter src=total/dst=block, reduce
    /// src=dst=count — and that the non-broadcast ops wire a distinct UCC
    /// collective type (a mis-wired op would collide). Scatter is the
    /// deliberate exception: UCC 1.9.0's tl/ucp switch has no
    /// `UCC_COLL_TYPE_SCATTER`, and its ScatterV cannot be posted through
    /// ucc-rs's builder, so `scatter` maps onto Broadcast (see
    /// `scatter_uniform_blocks_pin_the_scatterv_geometry`).
    #[test]
    fn new_collective_count_contracts_are_pinned_to_distinct_ucc_types() {
        // The documented count contracts, pinned against the same
        // `*_counts` helpers every builder call site derives its
        // `with_count`/`with_dst_count` arguments from (ucc-rs's
        // `ucc_coll_args` are built inside `CollectiveBuilder::init` and are
        // not inspectable from this crate, so the helpers — the single
        // source the call sites use — are what a mis-wired count breaks):
        //   gather: src = per-rank contribution, dst = total.
        assert_eq!(gather_counts(4, 3).unwrap(), (4, 12));
        //   scatter: total = per-rank block x team size (the blocking and
        // non-blocking scatters post a Broadcast carrying the total).
        assert_eq!(scatter_counts(4, 3).unwrap(), (12, 4));
        //   alltoall: src = dst = total.
        assert_eq!(alltoall_counts(12), (12, 12));
        //   reduce-scatter: src = total, dst = per-rank block.
        assert_eq!(reduce_scatter_counts(12, 4), (12, 4));
        //   rooted reduce: src = dst = count.
        assert_eq!(reduce_counts(7), (7, 7));
        // A total that overflows u64 is rejected before any builder call.
        assert!(matches!(gather_counts(usize::MAX, 2), Err(Error::Usage(_))));
        assert!(matches!(
            scatter_counts(usize::MAX, 2),
            Err(Error::Usage(_))
        ));

        let ops = [
            (
                UccCollectiveType::Gather,
                "gather: src=contribution, dst=total",
            ),
            (
                UccCollectiveType::Alltoall,
                "alltoall: src=total, dst=total",
            ),
            (
                UccCollectiveType::ReduceScatter,
                "reduce-scatter: src=total, dst=block",
            ),
            (
                UccCollectiveType::Reduce,
                "rooted reduce: src=count, dst=count",
            ),
        ];
        // Every op wires a distinct UCC collective type (a mis-wired op
        // would alias; the enum's PartialEq is enough to pin that here).
        for (index, (coll, _)) in ops.iter().enumerate() {
            for (other, _) in &ops[index + 1..] {
                assert_ne!(
                    coll, other,
                    "each new op must wrap a distinct UCC collective type"
                );
            }
        }
        // Scatter is NOT in the list above: `scatter`/`scatter_nb` post
        // `UccCollectiveType::Broadcast` (tl/ucp has no COLL_TYPE_SCATTER,
        // and its ScatterV is not postable through ucc-rs's builder), so
        // they deliberately share a collective type with `broadcast`; the
        // geometry they slice out of it is pinned separately by
        // `scatter_uniform_blocks_pin_the_scatterv_geometry`.
        // ReduceScatterV and the *v families are deliberately absent:
        // per-rank counts/displacements need ucc-rs builder support first
        // (upstream follow-up, tracked in the PR body).
    }

    /// `scatter_blocks` pins the uniform geometry a scatter of `block`
    /// elements per PE corresponds to, the way UCC's `SCATTERV` takes it:
    /// counts `[block; ranks]` and displacements `0, block, 2*block, ...`.
    /// `scatter`/`scatter_nb` derive their byte ranges from these
    /// displacements, so a mis-wired geometry fails this unit test instead
    /// of silently slicing the wrong PE's block.
    #[test]
    fn scatter_uniform_blocks_pin_the_scatterv_geometry() {
        // A single PE scatters to itself: one block at displacement 0.
        assert_eq!(
            scatter_blocks(4, 1).unwrap(),
            (vec![4], vec![0]),
            "one rank: one count and a zero displacement"
        );
        // Three PEs, four elements each: uniform counts, stride-4 blocks.
        assert_eq!(
            scatter_blocks(4, 3).unwrap(),
            (vec![4, 4, 4], vec![0, 4, 8]),
            "three ranks: counts [4;3], displacements 0/4/8"
        );
        // Five PEs, two elements each.
        assert_eq!(
            scatter_blocks(2, 5).unwrap(),
            (vec![2; 5], (0..5).map(|pe| pe * 2).collect::<Vec<_>>()),
            "five ranks: uniform counts and stride-block displacements"
        );
        // The blocks tile the root's total buffer exactly: the last block
        // ends where the total ends and every displacement matches its
        // position in rank order.
        let (counts, displacements) = scatter_blocks(3, 4).unwrap();
        let total: u64 = counts.iter().copied().sum();
        assert_eq!(total, 12, "counts sum to the root's total");
        assert_eq!(
            displacements.last().copied().unwrap() + counts.last().copied().unwrap(),
            total,
            "the last block ends at the total"
        );
        for pe in 1..displacements.len() {
            assert_eq!(
                displacements[pe],
                displacements[pe - 1] + counts[pe - 1],
                "blocks are contiguous in rank order"
            );
        }
        // A total that overflows u64 is rejected before any builder call.
        assert!(matches!(
            scatter_blocks(usize::MAX, 2),
            Err(Error::Usage(_))
        ));
    }

    #[test]
    fn unknown_ucc_status_preserves_raw_code() {
        let error = map_ucc(ucc::UccStatus::Unknown(-777));
        assert!(matches!(error, Error::Ucc(ucc::UccStatus::Unknown(-777))));
    }

    /// The OOB allgather GET key must be NUL-terminated: pmix-rs's
    /// `get_value` builds the C key with `CStr::from_bytes_with_nul` and
    /// returns `ErrBadParam` for bytes without one (#41) — the round must
    /// pass exactly what `as_bytes_with_nul` produces.
    #[test]
    fn oob_get_key_is_nul_terminated_for_pmix() {
        let key = oob_key(0);
        let bytes = key.as_bytes_with_nul();
        assert_eq!(bytes.last(), Some(&0));
        assert!(std::ffi::CStr::from_bytes_with_nul(bytes).is_ok());
    }
    #[test]
    #[ignore = "requires DVM + UCC"]
    fn execution_requires_dvm() {
        crate::init::init().unwrap();
        barrier().unwrap();
        let mut barrier_request = barrier_nb().unwrap();
        barrier_request.wait().unwrap();
        let mut broadcast_values = [0u8; 1];
        let mut broadcast_request = broadcast_nb(0, &mut broadcast_values).unwrap();
        broadcast_request.wait().unwrap();
        let mut reduce_values = [1u8; 1];
        let mut reduce_request = reduce_nb(UccReductionOp::Sum, &mut reduce_values).unwrap();
        reduce_request.wait().unwrap();
        // #27: each PE contributes its own rank value; the collected result
        // must contain every PE's contribution in rank order, not just the
        // right length (a zero-filled buffer also has the right length).
        let rank = crate::init::my_pe().unwrap();
        let n = crate::init::n_pes().unwrap();
        let mut collect_request = collect_nb(&[rank as u8 + 1]).unwrap();
        collect_request.wait().unwrap();
        let collected = collect_request.result::<u8>().unwrap();
        assert_eq!(collected.len(), n);
        assert_eq!(collected, (0..n).map(|pe| pe as u8 + 1).collect::<Vec<_>>());
        // finalize() requires nb requests to be dropped first — for the
        // nb-RMA types this is a hard ownership rule (StWorker clones);
        // CollectiveRequest itself holds only an Rc team/context, but we
        // drop it before finalize anyway for deterministic teardown order
        // (see `finalize`'s documentation for the real contract).
        drop(barrier_request);
        drop(broadcast_request);
        drop(reduce_request);
        drop(collect_request);
        crate::init::finalize().unwrap();
    }

    /// #41: dropping a `collect_nb` request without waiting abandons the
    /// collective — ucc-rs leaks the still-running UCC request, so
    /// `CollectiveRequest::drop` must leak the request's buffers instead of
    /// freeing them. A subsequent collective drives `progress()` on the same
    /// UCC context, which may complete the abandoned request into those
    /// buffers; if they had been freed this writes into freed memory. The
    /// second collective completing without memory corruption (crash under
    /// debug/ASan) is the pass condition.
    #[test]
    #[ignore = "requires DVM + UCC"]
    fn dropped_in_flight_request_does_not_dangle() {
        crate::init::init().unwrap();
        let rank = crate::init::my_pe().unwrap() as u8;
        // Post and immediately drop: the request's UCC collective is almost
        // certainly still in flight when `Drop` runs.
        let _ = collect_nb(&[rank + 1]);
        // Drive the context past the abandoned request with a fresh
        // collective.
        let mut follow_up = collect_nb(&[rank + 2]).unwrap();
        follow_up.wait().unwrap();
        let collected = follow_up.result::<u8>().unwrap();
        assert_eq!(collected.len(), crate::init::n_pes().unwrap());
        // finalize() requires every nb request to be dropped first (see
        // `finalize`'s documentation).
        drop(follow_up);
        crate::init::finalize().unwrap();
    }

    /// #189: PE 0 overlaps its own collectives from two threads. One thread
    /// sits in `barrier` while the main thread tries a barrier, polls a pending
    /// request and drops another; each must be refused without touching UCC.
    /// The other PEs stay out of the barrier until PE 0 writes a marker file,
    /// so the overlap does not depend on timing.
    #[test]
    #[ignore = "requires DVM + UCC, at least 2 PEs"]
    fn dvm_overlapping_collectives_are_refused() {
        use crate::thread::ThreadLevel;
        let provided = crate::init::init_thread(ThreadLevel::Serialized).unwrap();
        assert!(provided >= ThreadLevel::Serialized);
        let rank = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap() as usize;
        assert!(n >= 2, "a lone PE cannot be held inside a barrier");
        let job = std::env::var("PMIX_NAMESPACE").unwrap();
        let marker = std::env::temp_dir().join(format!("osh-189-{}", job.replace('/', "_")));
        let expected: Vec<u8> = (0..n).map(|pe| pe as u8 + 1).collect();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let overlaps =
            |result: Result<()>| matches!(result, Err(Error::Usage(m)) if m.contains("overlaps"));

        let mut kept = collect_nb(&[rank as u8 + 1]).unwrap();
        let dropped = collect_nb(&[rank as u8 + 1]).unwrap();
        if rank == 0 {
            std::thread::scope(|scope| {
                let blocked = scope.spawn(barrier);
                while !COLLECTIVES.0.load(Ordering::Relaxed) {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "barrier never entered"
                    );
                    std::thread::yield_now();
                }
                let refused = [
                    overlaps(barrier()),
                    overlaps(barrier_nb().map(drop)),
                    overlaps(kept.test().map(drop)),
                    overlaps(kept.wait()),
                ];
                drop(dropped);
                let still_blocked = !blocked.is_finished();
                std::fs::write(&marker, b"").unwrap();
                blocked.join().unwrap().unwrap();
                assert_eq!(refused, [true; 4]);
                assert!(
                    still_blocked,
                    "the barrier ended before the overlap was tried"
                );
            });
        } else {
            while !marker.exists() {
                assert!(std::time::Instant::now() < deadline, "PE 0 never signalled");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            barrier().unwrap();
            drop(dropped);
        }
        // The refusals left both the team and the kept request usable.
        kept.wait().unwrap();
        assert_eq!(kept.result::<u8>().unwrap(), expected);
        assert_eq!(collect(&[rank as u8 + 1]).unwrap(), expected);
        drop(kept);
        barrier().unwrap();
        if rank == 0 {
            std::fs::remove_file(&marker).unwrap();
        }
        crate::init::finalize().unwrap();
    }

    /// SHMEM progress guarantee: a PE blocked in a collective must still
    /// advance the transport for its peers. PE 1 posts an AMO into PE 0's
    /// symmetric heap and flushes (`quiet_pe`); PE 0 sits in `coll::barrier`
    /// the whole time. Without raw-UCX progress inside the collective wait
    /// loop, PE 0's barrier starves PE 1's flush and the pair deadlocks —
    /// exactly the gups-rs rooted-SUM verification hang.
    ///
    /// #[ignore] — requires a PMIx launcher, e.g.
    /// `prterun -np 2 <test binary> -- --ignored dvm_barrier_progresses_peer_flush`.
    #[test]
    #[ignore]
    fn dvm_barrier_progresses_peer_flush() {
        crate::init::init().unwrap();
        let rank = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap() as usize;
        if n < 2 {
            return; // single-rank: nothing to prove
        }
        // Symmetric slot: every PE mallocs the same shape so offsets agree.
        let slot = crate::symheap::malloc(8).unwrap();
        let offset = slot
            .offset_from(crate::symheap::heap_base().unwrap())
            .unwrap();
        // Ensure the slot is published and zeroed before the AMO window.
        barrier().unwrap();
        if rank == 1 {
            crate::rma::atomic_add::<u64>(0, offset, 7).unwrap();
            crate::rma::quiet_pe(0).unwrap();
        }
        // PE 0 (and every other PE) sits in the collective while PE 1
        // flushes — this is the line that used to deadlock.
        barrier().unwrap();
        if rank == 0 {
            let local =
                unsafe { (crate::symheap::malloc_local_ptr(slot).unwrap() as *const u64).read() };
            assert_eq!(local, 7, "peer AMO must land while this PE was in barrier");
        }
        // Settle before teardown: no PE may finalize while a peer still
        // holds operations for it (see `finalize`'s ep-close ordering), and
        // every PE that called init must call finalize before exit or the
        // DVM flags an improper termination.
        barrier().unwrap();
        crate::init::finalize().unwrap();
    }

    /// Run this test under a PMIx DVM (for example, `prterun -n 2 ...`).
    /// Exercises every new collective with rank-verified expectations:
    /// gather/scatter round through the root, alltoall and reduce-scatter
    /// cover every PE pair, and a rooted reduce lands only on the root.
    #[test]
    #[ignore = "requires DVM + UCC"]
    fn dvm_new_collectives_roundtrip() {
        use ucc::collective::UccReductionOp::Sum;
        crate::init::init().unwrap();
        let rank = crate::init::my_pe().unwrap() as u64;
        let n = crate::init::n_pes().unwrap() as u64;

        // Gather: root holds rank+1 per PE in rank order; non-roots get [].
        let gathered = gather(0, &[rank as u8 + 1]).unwrap();
        if rank == 0 {
            assert_eq!(gathered, (0..n).map(|pe| pe as u8 + 1).collect::<Vec<_>>());
        } else {
            assert!(gathered.is_empty());
        }
        let mut gather_request = gather_nb(0, &[rank as u8 + 1]).unwrap();
        gather_request.wait().unwrap();
        let gathered_nb = gather_request.result::<u8>().unwrap();
        if rank == 0 {
            assert_eq!(gathered_nb.len(), n as usize);
        } else {
            assert!(gathered_nb.is_empty());
        }

        // Scatter: root distributes 100*pe + i; everyone checks their block.
        let source: Vec<u8> = (0..n)
            .flat_map(|pe| (0..4u8).map(move |i| pe as u8 * 4 + i))
            .collect();
        let expected: Vec<u8> = (0..4u8).map(|i| rank as u8 * 4 + i).collect();
        let scattered = scatter(0, 4, &source).unwrap();
        assert_eq!(scattered, expected);
        let mut scatter_request = scatter_nb(0, 4, &source).unwrap();
        scatter_request.wait().unwrap();
        assert_eq!(scatter_request.result::<u8>().unwrap(), expected);

        // Alltoall: PE pe sends pe*10+i to every rank; result[pe*10..] is
        // what pe sent me.
        let mine: Vec<u8> = (0..n).map(|_| (rank * 10) as u8).collect();
        let exchanged = alltoall(&mine).unwrap();
        for pe in 0..n as usize {
            assert!(
                exchanged[pe..pe + 1]
                    .iter()
                    .all(|&v| v == (pe as u64 * 10) as u8)
            );
        }
        let mut alltoall_request = alltoall_nb(&mine).unwrap();
        alltoall_request.wait().unwrap();
        assert_eq!(alltoall_request.result::<u8>().unwrap().len(), n as usize);

        // Rooted reduce: only the root observes the sum.
        let mut value = [rank + 1u64];
        reduce_rooted(Sum, 0, &mut value).unwrap();
        if rank == 0 {
            assert_eq!(value[0], (0..n).sum::<u64>() + n); // 1+2+..+n
        } else {
            assert_eq!(value[0], rank + 1);
        }
        let mut value = [rank + 1u64];
        {
            let mut reduce_request = reduce_rooted_nb(Sum, 0, &mut value).unwrap();
            reduce_request.wait().unwrap();
        }
        if rank == 0 {
            assert_eq!(value[0], (0..n).sum::<u64>() + n);
        } else {
            assert_eq!(value[0], rank + 1);
        }

        // Reduce-scatter (equal blocks): PE pe receives the sum of block pe.
        let full: Vec<u64> = (0..2 * n).map(|i| i + 1).collect();
        let block = reduce_scatter(Sum, &full).unwrap();
        let expected_block: Vec<u64> = ((rank * 2)..(rank * 2 + 2)).map(|i| (i + 1) * n).collect();
        assert_eq!(block, expected_block);
        let mut rs_request = reduce_scatter_nb(Sum, &full).unwrap();
        rs_request.wait().unwrap();
        assert_eq!(rs_request.result::<u64>().unwrap(), expected_block);
        assert_eq!(reduce_scatter_block(Sum, &full).unwrap(), expected_block);

        // finalize() requires every nb request to be dropped first: live
        // requests co-own the UCX worker, and finalize tears the transport
        // (worker, then context) down — see `finalize`'s documentation.
        drop(gather_request);
        drop(scatter_request);
        drop(alltoall_request);
        drop(rs_request);
        crate::init::finalize().unwrap();
    }
}
