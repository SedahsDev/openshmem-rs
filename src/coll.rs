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
#![cfg(feature = "collectives")]
#![allow(unsafe_op_in_unsafe_fn)]

use crate::{
    error::{Error, Result},
    rma::Pod,
};
use pmix::{PmixScope, get_value_refresh_cache, put_value};
use std::{ffi::c_void, ptr};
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
// SAFETY: Blocking collective operations enter `with_state`, which holds the
// lifecycle mutex for the entire operation and therefore serializes UCC ops.
// Non-blocking request progress/testing runs after posting and outside that
// mutex; callers must use `_nb` requests from a single thread for now.
unsafe impl Send for Runtime {}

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
/// Wait for a posted UCC collective to complete.
///
/// Delegates the status policy to ucc-rs's `UccCollective::test()` (ucc-rs#17):
/// `UCC_OK` means complete, `UCC_INPROGRESS`/`UCC_OPERATION_INITIALIZED` mean
/// in flight (progress and poll), and any negative code — including
/// `UCC_ERR_NO_MESSAGE`, a genuine "no CL teams" error — is an error. This
/// replaces the crate's old raw `(*request).status` polling, which treated
/// mid-flight `UCC_INPROGRESS` as an error and `UCC_ERR_NO_MESSAGE` as
/// in-progress.
fn wait(context: &UccContext, mut op: UccCollective) -> Result<()> {
    loop {
        match op.test().map_err(map_ucc)? {
            true => return op.finalize().map_err(map_ucc),
            false => context.progress(),
        }
    }
}

type CopyBack = fn(&[u8], *mut u8, usize) -> Result<()>;
type Destination = (*mut u8, usize, CopyBack);

/// A posted collective request. The request keeps operation buffers alive until
/// completion and may be polled with [`Self::test`] or completed with [`Self::wait`].
///
/// `op` is the posted operation with its buffer borrow erased by [`detach_op`];
/// the buffers it points into are the ones held in `buffers`. Field order
/// (`op` first, `buffers` after) only gives the required sequencing for a
/// TERMINAL request: ucc-rs's `UccCollective::drop` finalizes a terminal
/// request, and only then do the buffers drop. For a request dropped while
/// still in flight, ucc-rs leaks the raw UCC request — which keeps pointing
/// into `buffers` — so the buffers must be leaked too instead of freed;
/// [`Drop for CollectiveRequest`] does exactly that. Field order alone does
/// NOT preserve the invariant in that case.
pub struct CollectiveRequest<'a> {
    op: Option<UccCollective<'static>>,
    context: UccContext,
    buffers: Vec<Vec<u8>>,
    destination: Option<Destination>,
    result_index: Option<usize>,
    _borrow: std::marker::PhantomData<&'a mut [u8]>,
}

/// Erase the buffer borrow of a posted collective.
///
/// `UccCollective<'a>` borrows its operation buffers only in the type system
/// (`PhantomData`); the raw UCC request holds plain pointers into them, and
/// UCC requires the buffers to stay live until the request is finalized.
/// `CollectiveRequest` stores those same buffers in `buffers` — declared after
/// `op` so they outlive it — and keeps them until completion (or, if the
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
        Self {
            op: Some(op),
            context,
            buffers,
            destination,
            result_index,
            _borrow: std::marker::PhantomData,
        }
    }

    /// Poll without blocking. Returns false while UCC still needs progress.
    ///
    /// Non-blocking requests are currently intended for single-threaded use:
    /// this method drives progress outside the lifecycle mutex.
    pub fn test(&mut self) -> Result<bool> {
        let Some(op) = self.op.as_ref() else {
            return Ok(true);
        };
        // Native ucc-rs status policy (ucc-rs#17): INPROGRESS /
        // OPERATION_INITIALIZED are in flight, every negative code (including
        // UCC_ERR_NO_MESSAGE) is an error.
        if !op.test().map_err(map_ucc)? {
            self.context.progress();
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
    pub fn wait(&mut self) -> Result<()> {
        while !self.test()? {}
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
        self.buffers[index]
            .chunks_exact(T::SIZE)
            .map(T::decode)
            .collect()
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
    /// Terminal requests keep the ordinary field drop order: `op` drops
    /// first and ucc-rs finalizes a terminal request there (`completed` or
    /// a non-INPROGRESS raw status), before `buffers` drops.
    fn drop(&mut self) {
        let in_flight = match self.op.as_ref() {
            // Ok(false) = UCC_INPROGRESS / UCC_OPERATION_INITIALIZED: still
            // running, so ucc-rs will leak the request when `op` drops below.
            // Ok(true) or Err(..) = terminal; ucc-rs finalizes it on drop and
            // the ordinary field order below is sound.
            Some(op) => matches!(op.test(), Ok(false)),
            None => false,
        };
        if in_flight {
            // Leak the buffers (the Vec allocation included) so the leaked
            // UCC request cannot point at freed memory.
            std::mem::forget(std::mem::take(&mut self.buffers));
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
    crate::init::with_state(|state| {
        let runtime = state
            .collectives
            .as_ref()
            .ok_or(Error::Internal("collectives are not initialized"))?;
        let mut stub = [0u8];
        let op = CollectiveBuilder::new(UccCollectiveType::Barrier)
            .with_inplace(&mut stub)
            .with_count(1)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        op.post().map_err(map_ucc)?;
        wait(&runtime.context, op)
    })
}
/// Broadcast a typed buffer from `root`.
pub fn broadcast<T: Pod>(root: usize, values: &mut [T]) -> Result<()> {
    if values.is_empty() {
        return Err(Error::Usage("collective buffer must be non-empty"));
    }
    let mut bytes = encode(values)?;
    crate::init::with_state(|state| {
        let runtime = state
            .collectives
            .as_ref()
            .ok_or(Error::Internal("collectives are not initialized"))?;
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
        wait(&runtime.context, op)
    })?;
    decode(&bytes, values)
}
/// Gather equal-sized typed contributions in rank order.
pub fn collect<T: Pod>(values: &[T]) -> Result<Vec<T>> {
    if values.is_empty() {
        return Err(Error::Usage("collective contribution must be non-empty"));
    }
    crate::init::with_state(|state| {
        let runtime = state
            .collectives
            .as_ref()
            .ok_or(Error::Internal("collectives are not initialized"))?;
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
        wait(&runtime.context, op)?;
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
    crate::init::with_state(|state| {
        let runtime = state
            .collectives
            .as_ref()
            .ok_or(Error::Internal("collectives are not initialized"))?;
        let operation = CollectiveBuilder::new(UccCollectiveType::Allreduce)
            .with_inplace(&mut bytes)
            .with_count(values.len() as u64)
            .with_dtype(dtype::<T>())
            .with_reduction_op(op)
            .init(&runtime.team)
            .map_err(map_ucc)?;
        operation.post().map_err(map_ucc)?;
        wait(&runtime.context, operation)
    })?;
    decode(&bytes, values)
}

/// Post a barrier without waiting for completion.
pub fn barrier_nb() -> Result<CollectiveRequest<'static>> {
    crate::init::with_state(|state| {
        let runtime = state
            .collectives
            .as_ref()
            .ok_or(Error::Internal("collectives are not initialized"))?;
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
    crate::init::with_state(|state| {
        let runtime = state
            .collectives
            .as_ref()
            .ok_or(Error::Internal("collectives are not initialized"))?;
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
    crate::init::with_state(|state| {
        let runtime = state
            .collectives
            .as_ref()
            .ok_or(Error::Internal("collectives are not initialized"))?;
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
    crate::init::with_state(|state| {
        let runtime = state
            .collectives
            .as_ref()
            .ok_or(Error::Internal("collectives are not initialized"))?;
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

#[cfg(test)]
mod tests {
    use super::*;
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
        crate::init::finalize().unwrap();
    }
}
