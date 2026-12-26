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
//! As in OpenSHMEM, the source and the destination are symmetric memory
//! ([`SymRef`], [`SymMut`]). UCC works on them directly; nothing is copied
//! through a buffer of this crate. A length that does not match what the
//! routine documents is [`Error::Usage`].
//!
//! The program must order collective calls across threads (OpenSHMEM
//! `threads_intro.tex` item 5). A call that overlaps another thread's returns
//! [`Error::Usage`] without touching UCC. Polling and waiting on a request
//! count as calls.
//!
//! UCC runs in multi-threaded mode when the provided thread level is
//! SERIALIZED or MULTIPLE. UCC supports that mode only on a UCX built with
//! `--enable-mt`. MULTIPLE is provided only on such a UCX. At SERIALIZED on any
//! other UCX, collectives still work, but UCC stays in single-threaded mode,
//! which it documents only for programs with one thread.
#![cfg(feature = "collectives")]

use crate::{
    error::{Error, Result},
    rma::{LedgerSlot, Pod},
    symheap::{SymMut, SymRef},
    thread::ThreadLevel,
    transport::{Transport, WorkerProgress},
};
use pmix::{PmixScope, get_value_refresh_cache, put_value};
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use ucc::{
    UccError, UccStatus,
    collective::{CollectiveBuilder, UccCollective, UccCollectiveType, UccReductionOp},
    context::{UccContext, UccContextParams, UccContextType},
    lib_init::{UccLib, UccLibParams, UccThreadMode},
    team::{UccTeam, UccTeamParams},
};

/// Prefix for the per-round PMIx keys the OOB allgather publishes under.
///
/// UCC exchanges data twice per team create (`ucc_core_addr_exchange`: addr
/// lengths, then packed addresses — UCC 1.9.0), so every round appends a
/// fresh sequence number (see [`OobState::seq`]) instead of reusing one
/// static key: OpenPMIx serves repeated `PMIx_Get`s of the same key from a
/// client-side cache, which made every round after the first read round-one
/// bytes.
const OOB_KEY_PREFIX: &str = "openshmem.ucc.oob";

struct OobState {
    client: pmix::PmixClient,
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

impl OobState {
    /// Blocking allgather over the PMIx KVS: the bytes of every PE, in rank
    /// order. `None` if PMIx fails or a PE sent another number of bytes.
    fn allgather(&self, bytes: &[u8]) -> Option<Vec<u8>> {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst);
        let key = oob_key(seq);
        let mut value = pmix::PmixValueBuilder::new()
            .byte_object(bytes)
            .ok()?
            .build()
            .ok()?;
        put_value(PmixScope::Global.to_raw(), key.as_c_str(), &mut value).ok()?;
        pmix::commit().ok()?;
        let wildcard = self.client.proc_with_nspace(pmix::RANK_WILDCARD).ok()?;
        pmix::fence(&wildcard, None).ok()?;
        let mut all = Vec::with_capacity(bytes.len() * self.size as usize);
        for peer in 0..self.size {
            let proc = self.client.proc_with_nspace(peer).ok()?;
            // Unique per-round keys already keep a stale cached value from
            // being read; the refresh-cache option additionally forces PMIx
            // to consult the server rather than any client-side cache.
            // The key bytes must be NUL-terminated: pmix-rs's `get_value`
            // builds the C key with `CStr::from_bytes_with_nul` and rejects
            // the call with `ErrBadParam` otherwise, failing every round
            // before `PMIx_Get` is ever reached.
            let value = get_value_refresh_cache(&proc, key.as_bytes_with_nul()).ok()?;
            let peer_bytes = value.bytes_copy();
            if peer_bytes.len() != bytes.len() {
                return None;
            }
            all.extend(peer_bytes);
        }
        Some(all)
    }
}

pub(crate) struct Runtime {
    pub(crate) team: UccTeam,
    pub(crate) context: UccContext,
    _lib: UccLib,
}
// No manual `Send`/`Sync`: these ucc-rs handles are neither, so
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
/// This rules out concurrent use only. Ordered calls from several threads also
/// need UCC's multi-threaded mode, which [`Runtime::new`] asks for.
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
    pub(crate) fn new(
        client: pmix::PmixClient,
        rank: u32,
        size: usize,
        level: ThreadLevel,
    ) -> Result<Self> {
        let size = u32::try_from(size).map_err(|_| Error::Usage("job size exceeds UCC limits"))?;
        let oob = OobState {
            client,
            size,
            seq: std::sync::atomic::AtomicU64::new(0),
        };
        let mut lib_params = UccLibParams::default();
        let mut context_params = UccContextParams::default();
        if level >= ThreadLevel::Serialized {
            // UCC reports success even if it grants only single-threaded mode;
            // the module documentation covers that case.
            lib_params.with_thread_mode(UccThreadMode::Multi);
            // An exclusive context, the default, is always single-threaded.
            context_params.with_type(UccContextType::Shared);
        }
        let lib = UccLib::with_params(lib_params).map_err(map_ucc)?;
        let context = UccContext::with_params(lib.clone(), context_params).map_err(map_ucc)?;
        let failed = UccStatus::Known(UccError::ErrInvalidParam);
        let mut params = UccTeamParams::default();
        // SAFETY: all `size` PEs create this team, each with its own rank, and
        // UCC starts the exchanges in the same order on each. `allgather`
        // returns what every PE published for that round, in rank order.
        unsafe {
            params.with_oob(rank, size, move |bytes| {
                std::future::ready(oob.allgather(bytes).ok_or(failed))
            })
        };
        let team = UccTeam::with_params(context.clone(), params).map_err(map_ucc)?;
        Ok(Self {
            team,
            context,
            _lib: lib,
        })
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

/// The memory of every collective that UCC may still use. An entry goes when its
/// collective completes, so it stays for good if the request is leaked or
/// dropped before that.
static IN_USE: Mutex<Vec<Range<usize>>> = Mutex::new(Vec::new());

fn in_use() -> MutexGuard<'static, Vec<Range<usize>>> {
    IN_USE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether UCC may still use part of `memory`, which must then not be reused.
pub(crate) fn may_use<T>(memory: &Range<*const T>) -> bool {
    in_use()
        .iter()
        .any(|used| used.start < memory.end.addr() && memory.start.addr() < used.end)
}

/// Whether UCC may still use any symmetric memory, so that
/// [`crate::init::finalize`] must leave the heap mapped. Finalize runs only when
/// no request is held, so this finds the collectives that were given up.
pub(crate) fn abandoned() -> bool {
    !in_use().is_empty()
}

/// A posted collective.
struct Posted {
    /// `None` once it has completed or was given up.
    op: Option<UccCollective>,
    /// Its entries in [`IN_USE`].
    memory: [Range<usize>; 2],
}

impl Posted {
    /// Track a collective that was just posted on `memory`.
    fn new(op: UccCollective, memory: [Range<usize>; 2]) -> Self {
        in_use().extend(memory.iter().filter(|range| !range.is_empty()).cloned());
        Self {
            op: Some(op),
            memory,
        }
    }

    /// UCC is done with the memory.
    fn release_memory(&self) {
        let mut in_use = in_use();
        for range in &self.memory {
            // Equal entries are interchangeable. An empty range has none.
            if let Some(at) = in_use.iter().position(|used| used == range) {
                in_use.swap_remove(at);
            }
        }
    }

    /// Poll once, and drive progress if the collective is still running.
    ///
    /// The status policy is ucc-rs's: only `UCC_OK` means complete, and every
    /// negative code is an error.
    fn poll<T: Transport>(
        &mut self,
        _entered: &Entered<'_>,
        context: &UccContext,
        transport: &T,
    ) -> Result<bool> {
        let Some(op) = self.op.as_ref() else {
            return Ok(true);
        };
        if !op.test().map_err(map_ucc)? {
            context.progress();
            // SHMEM progress guarantee: a PE inside a library call must still
            // advance the transport for its peers. UCC only progresses its own
            // worker, so without this a peer's `quiet_pe` flush that targets
            // this PE could deadlock.
            transport.with_worker(|worker| worker.progress());
            return Ok(false);
        }
        self.release_memory();
        let op = self.op.take().expect("checked above");
        op.finalize().map_err(map_ucc)?;
        Ok(true)
    }

    /// Release a collective that may not have completed. ucc-rs leaks a
    /// running one, because UCC cannot cancel it.
    fn give_up(&mut self, _entered: &Entered<'_>) {
        if let Some(op) = self.op.take() {
            if op.test() == Ok(true) {
                self.release_memory();
            }
            drop(op);
        }
    }
}

impl Drop for Posted {
    /// If another thread is inside a collective call, the collective can be
    /// neither tested nor finalized, and waiting could deadlock with that
    /// thread. It is then leaked like a running one.
    fn drop(&mut self) {
        if self.op.is_none() {
            return;
        }
        match COLLECTIVES.enter() {
            Ok(entered) => self.give_up(&entered),
            Err(_) => std::mem::forget(self.op.take()),
        }
    }
}

/// Post a collective and wait for it.
fn blocking(post: impl FnOnce(&Runtime) -> Result<Posted>) -> Result<()> {
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let entered = &runtime._entered;
        let mut posted = post(&runtime)?;
        let outcome = loop {
            match posted.poll(entered, &runtime.context, hot.transport.as_ref()) {
                Ok(false) => {}
                Ok(true) => break Ok(()),
                Err(error) => break Err(error),
            }
        };
        posted.give_up(entered);
        outcome
    })
}

/// Post a collective and return its request. The caller picks `'a` so that it
/// covers every buffer `post` uses.
fn nonblocking<'a>(
    post: impl FnOnce(&Runtime) -> Result<Posted> + 'a,
) -> Result<CollectiveRequest<'a>> {
    crate::init::with_hot(|hot| {
        let runtime = runtime(hot)?;
        let posted = post(&runtime)?;
        Ok(CollectiveRequest {
            posted,
            context: runtime.context.clone(),
            _outstanding: LedgerSlot::new(hot.transport.outstanding_requests()),
            _buffers: PhantomData,
        })
    })
}

/// A posted collective, which may be polled with [`Self::test`] or completed
/// with [`Self::wait`].
///
/// UCC works on the caller's symmetric memory, so the request keeps it
/// borrowed. The result is in the destination once [`Self::test`] returns
/// `true` or [`Self::wait`] returns.
///
/// Complete every request. UCC cannot cancel a collective, and waiting for it in
/// `drop` could deadlock. So dropping a request in flight, or leaking it with
/// `mem::forget`, ends the borrow while UCC may still use the memory. That is the
/// same as a remote PE accessing this memory without synchronization. The memory
/// is never used for another allocation, not even after it is freed, so later
/// symmetric allocations can then differ between PEs. A held or leaked request
/// makes [`crate::init::finalize`] fail.
#[must_use = "complete the request with `wait`"]
pub struct CollectiveRequest<'a> {
    posted: Posted,
    context: UccContext,
    _outstanding: LedgerSlot,
    _buffers: PhantomData<&'a mut [u8]>,
}

impl CollectiveRequest<'_> {
    /// Poll without blocking. Returns false while UCC still needs progress.
    ///
    /// Returns [`Error::Usage`] if another thread is inside a collective call.
    /// The request is unchanged and can be polled again.
    pub fn test(&mut self) -> Result<bool> {
        if self.posted.op.is_none() {
            return Ok(true);
        }
        let entered = COLLECTIVES.enter()?;
        self.poll(&entered)
    }

    /// [`Self::test`] for a caller that has entered [`COLLECTIVES`].
    fn poll(&mut self, entered: &Entered<'_>) -> Result<bool> {
        crate::init::with_hot(|hot| {
            self.posted
                .poll(entered, &self.context, hot.transport.as_ref())
        })
    }

    /// Drive UCC progress until completion.
    ///
    /// Counts as one collective call for its whole duration: collective calls
    /// from other threads fail until it returns. Fails like [`Self::test`] if
    /// another thread is already inside one.
    pub fn wait(&mut self) -> Result<()> {
        if self.posted.op.is_none() {
            return Ok(());
        }
        let entered = COLLECTIVES.enter()?;
        while !self.poll(&entered)? {}
        Ok(())
    }
}

fn check(ok: bool, message: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::Usage(message))
    }
}

fn check_not_empty(len: usize) -> Result<()> {
    check(len != 0, "collective buffer must be non-empty")
}

fn check_reduction<T: Pod>(op: UccReductionOp) -> Result<()> {
    check(
        T::reduction_supported(op),
        "reduction operation is not supported for this POD type",
    )
}

/// The buffers of one collective on this PE. `None` for one that UCC does not
/// use here.
enum Data<'a, T> {
    /// Source and destination.
    Separate(Option<SymRef<'a, T>>, Option<SymMut<'a, T>>),
    /// One buffer for both.
    InPlace(SymMut<'a, T>),
}

impl Runtime {
    fn size(&self) -> Result<usize> {
        Ok(self.team.size().map_err(map_ucc)? as usize)
    }

    /// Whether this PE is `root`, which must be in the team.
    fn is_root(&self, root: usize) -> Result<bool> {
        check(root < self.size()?, "root is outside the UCC team")?;
        Ok(self.team.ep().map_err(map_ucc)? == root as u64)
    }

    /// `total == block * n_pes`, without overflow.
    fn is_total(&self, total: usize, block: usize) -> Result<bool> {
        Ok(block.checked_mul(self.size()?) == Some(total))
    }

    /// Post `builder` on `data`. The lengths of the buffers are the counts.
    fn post<T: Pod>(&self, builder: CollectiveBuilder, data: Data<'_, T>) -> Result<Posted> {
        let mut builder = builder.with_dtype(T::ucc_datatype());
        let range = |memory: &[T]| {
            let ends = memory.as_ptr_range();
            ends.start.addr()..ends.end.addr()
        };
        let memory = match &data {
            Data::Separate(source, dest) => [
                source.as_ref().map_or(0..0, |source| range(source)),
                dest.as_ref().map_or(0..0, |dest| range(dest)),
            ],
            Data::InPlace(values) => [range(values), 0..0],
        };
        // SAFETY: `SymRef` and `SymMut` point to the symmetric heap, which is
        // host memory. The lengths are the counts, and ucc-rs checks that the
        // counts agree. The caller waits for the collective or keeps the
        // buffers borrowed. If the request is dropped or leaked before that,
        // `IN_USE` keeps the memory mapped and out of new allocations. UCC
        // writes to a source only in a broadcast, which `broadcast_op` passes
        // as the destination.
        unsafe {
            match data {
                Data::Separate(source, dest) => {
                    if let Some(source) = source {
                        let pointer = source.as_ptr().cast_mut().cast();
                        builder = builder
                            .with_src_ptr(pointer)
                            .with_count(source.len() as u64);
                    }
                    if let Some(mut dest) = dest {
                        builder = builder
                            .with_dst_ptr(dest.as_mut_ptr().cast())
                            .with_dst_count(dest.len() as u64);
                    }
                }
                Data::InPlace(mut values) => {
                    builder = builder
                        .with_inplace_ptr(values.as_mut_ptr().cast())
                        .with_count(values.len() as u64);
                }
            }
        }
        let op = builder.init_and_post(&self.team).map_err(map_ucc)?;
        Ok(Posted::new(op, memory))
    }
}

// One function per collective checks its arguments and returns the function
// that posts it, for `blocking` or `nonblocking`.

fn barrier_op(runtime: &Runtime) -> Result<Posted> {
    let op = CollectiveBuilder::new(UccCollectiveType::Barrier)
        .init_and_post(&runtime.team)
        .map_err(map_ucc)?;
    Ok(Posted::new(op, [0..0, 0..0]))
}

fn broadcast_op<'a, T: Pod>(
    root: usize,
    values: SymMut<'a, T>,
) -> Result<impl FnOnce(&Runtime) -> Result<Posted> + use<'a, T>> {
    check_not_empty(values.len())?;
    Ok(move |runtime: &Runtime| {
        runtime.is_root(root)?;
        let builder = CollectiveBuilder::new(UccCollectiveType::Broadcast);
        runtime.post(builder.with_root(root as u64), Data::InPlace(values))
    })
}

fn collect_op<'a, T: Pod>(
    source: SymRef<'a, T>,
    dest: SymMut<'a, T>,
) -> Result<impl FnOnce(&Runtime) -> Result<Posted> + use<'a, T>> {
    check_not_empty(source.len())?;
    Ok(move |runtime: &Runtime| {
        check(
            runtime.is_total(dest.len(), source.len())?,
            "collect needs a dest of n_pes times the source length",
        )?;
        let builder = CollectiveBuilder::new(UccCollectiveType::Allgather);
        runtime.post(builder, Data::Separate(Some(source), Some(dest)))
    })
}

fn reduce_op<'a, T: Pod>(
    op: UccReductionOp,
    values: SymMut<'a, T>,
) -> Result<impl FnOnce(&Runtime) -> Result<Posted> + use<'a, T>> {
    check_not_empty(values.len())?;
    check_reduction::<T>(op)?;
    Ok(move |runtime: &Runtime| {
        let builder = CollectiveBuilder::new(UccCollectiveType::Allreduce);
        runtime.post(builder.with_reduction_op(op), Data::InPlace(values))
    })
}

fn gather_op<'a, T: Pod>(
    root: usize,
    source: SymRef<'a, T>,
    dest: SymMut<'a, T>,
) -> Result<impl FnOnce(&Runtime) -> Result<Posted> + use<'a, T>> {
    check_not_empty(source.len())?;
    Ok(move |runtime: &Runtime| {
        let is_root = runtime.is_root(root)?;
        check(
            !is_root || runtime.is_total(dest.len(), source.len())?,
            "gather needs a dest of n_pes times the source length on the root",
        )?;
        let builder = CollectiveBuilder::new(UccCollectiveType::Gather);
        runtime.post(
            builder.with_root(root as u64),
            Data::Separate(Some(source), is_root.then_some(dest)),
        )
    })
}

fn scatter_op<'a, T: Pod>(
    root: usize,
    source: SymRef<'a, T>,
    dest: SymMut<'a, T>,
) -> Result<impl FnOnce(&Runtime) -> Result<Posted> + use<'a, T>> {
    check_not_empty(dest.len())?;
    Ok(move |runtime: &Runtime| {
        let is_root = runtime.is_root(root)?;
        // UCC 1.9.0 has no Scatter on host memory, only ScatterV.
        let mut builder =
            CollectiveBuilder::new(UccCollectiveType::ScatterV).with_root(root as u64);
        if is_root {
            let block = dest.len();
            check(
                runtime.is_total(source.len(), block)?,
                "scatter needs a source of n_pes times the dest length on the root",
            )?;
            let blocks = 0..runtime.size()?;
            builder = builder.with_src_blocks(
                blocks.clone().map(|_| block as u64).collect(),
                blocks.map(|pe| (pe * block) as u64).collect(),
            );
        }
        runtime.post(
            builder,
            Data::Separate(is_root.then_some(source), Some(dest)),
        )
    })
}

fn reduce_rooted_op<'a, T: Pod>(
    op: UccReductionOp,
    root: usize,
    values: SymMut<'a, T>,
) -> Result<impl FnOnce(&Runtime) -> Result<Posted> + use<'a, T>> {
    check_not_empty(values.len())?;
    check_reduction::<T>(op)?;
    Ok(move |runtime: &Runtime| {
        let builder = CollectiveBuilder::new(UccCollectiveType::Reduce)
            .with_reduction_op(op)
            .with_root(root as u64);
        let data = if runtime.is_root(root)? {
            Data::InPlace(values)
        } else {
            Data::Separate(Some(SymRef(values.0)), None)
        };
        runtime.post(builder, data)
    })
}

fn alltoall_op<'a, T: Pod>(
    source: SymRef<'a, T>,
    dest: SymMut<'a, T>,
) -> Result<impl FnOnce(&Runtime) -> Result<Posted> + use<'a, T>> {
    check_not_empty(source.len())?;
    check(
        source.len() == dest.len(),
        "alltoall needs a source and a dest of the same length",
    )?;
    Ok(move |runtime: &Runtime| {
        check(
            source.len() % runtime.size()? == 0,
            "alltoall length must divide evenly by the team size",
        )?;
        let builder = CollectiveBuilder::new(UccCollectiveType::Alltoall);
        runtime.post(builder, Data::Separate(Some(source), Some(dest)))
    })
}

fn reduce_scatter_op<'a, T: Pod>(
    op: UccReductionOp,
    source: SymRef<'a, T>,
    dest: SymMut<'a, T>,
) -> Result<impl FnOnce(&Runtime) -> Result<Posted> + use<'a, T>> {
    check_not_empty(source.len())?;
    check_reduction::<T>(op)?;
    Ok(move |runtime: &Runtime| {
        check(
            runtime.is_total(source.len(), dest.len())?,
            "reduce-scatter needs a source of n_pes times the dest length",
        )?;
        let builder = CollectiveBuilder::new(UccCollectiveType::ReduceScatter);
        runtime.post(
            builder.with_reduction_op(op),
            Data::Separate(Some(source), Some(dest)),
        )
    })
}

/// Synchronize all PEs in the process-global UCC team.
pub fn barrier() -> Result<()> {
    blocking(barrier_op)
}

/// Post a [`barrier`] without waiting for completion.
pub fn barrier_nb() -> Result<CollectiveRequest<'static>> {
    nonblocking(barrier_op)
}

/// Broadcast `values` from `root` into `values` on every other PE.
pub fn broadcast<'a, T: Pod>(root: usize, values: impl Into<SymMut<'a, T>>) -> Result<()> {
    blocking(broadcast_op(root, values.into())?)
}

/// Post a [`broadcast`] without waiting for completion.
pub fn broadcast_nb<'a, T: Pod>(
    root: usize,
    values: impl Into<SymMut<'a, T>>,
) -> Result<CollectiveRequest<'a>> {
    nonblocking(broadcast_op(root, values.into())?)
}

/// Collect the `source` of every PE into `dest` on every PE, in rank order.
///
/// `source` has the same length on every PE, and `dest` holds `n_pes` times as
/// many elements.
pub fn collect<'a, T: Pod>(
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<()> {
    blocking(collect_op(source.into(), dest.into())?)
}

/// Post a [`collect`] without waiting for completion.
pub fn collect_nb<'a, T: Pod>(
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<CollectiveRequest<'a>> {
    nonblocking(collect_op(source.into(), dest.into())?)
}

/// Reduce `values` over all PEs, in place on every PE.
///
/// The logical product and boolean reductions (`Prod`, `Land`, `Lor`, and
/// `Lxor`) are not currently exposed; integer bitwise reductions are supported
/// where applicable.
pub fn reduce<'a, T: Pod>(op: UccReductionOp, values: impl Into<SymMut<'a, T>>) -> Result<()> {
    blocking(reduce_op(op, values.into())?)
}

/// Post a [`reduce`] without waiting for completion.
pub fn reduce_nb<'a, T: Pod>(
    op: UccReductionOp,
    values: impl Into<SymMut<'a, T>>,
) -> Result<CollectiveRequest<'a>> {
    nonblocking(reduce_op(op, values.into())?)
}

/// Gather the `source` of every PE into `dest` on `root`, in rank order.
///
/// `source` has the same length on every PE, and the root's `dest` holds
/// `n_pes` times as many elements. The other PEs do not use `dest`, and its
/// length does not matter there.
pub fn gather<'a, T: Pod>(
    root: usize,
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<()> {
    blocking(gather_op(root, source.into(), dest.into())?)
}

/// Post a [`gather`] without waiting for completion.
pub fn gather_nb<'a, T: Pod>(
    root: usize,
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<CollectiveRequest<'a>> {
    nonblocking(gather_op(root, source.into(), dest.into())?)
}

/// Scatter equal blocks of the root's `source` into `dest` on every PE, in rank
/// order.
///
/// `dest` has the same length on every PE, and the root's `source` holds
/// `n_pes` times as many elements. The other PEs do not use `source`, and its
/// length does not matter there.
pub fn scatter<'a, T: Pod>(
    root: usize,
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<()> {
    blocking(scatter_op(root, source.into(), dest.into())?)
}

/// Post a [`scatter`] without waiting for completion.
pub fn scatter_nb<'a, T: Pod>(
    root: usize,
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<CollectiveRequest<'a>> {
    nonblocking(scatter_op(root, source.into(), dest.into())?)
}

/// Reduce `values` over all PEs, in place on `root`. `values` is unchanged on
/// the other PEs.
pub fn reduce_rooted<'a, T: Pod>(
    op: UccReductionOp,
    root: usize,
    values: impl Into<SymMut<'a, T>>,
) -> Result<()> {
    blocking(reduce_rooted_op(op, root, values.into())?)
}

/// Post a [`reduce_rooted`] without waiting for completion.
pub fn reduce_rooted_nb<'a, T: Pod>(
    op: UccReductionOp,
    root: usize,
    values: impl Into<SymMut<'a, T>>,
) -> Result<CollectiveRequest<'a>> {
    nonblocking(reduce_rooted_op(op, root, values.into())?)
}

/// Exchange equal blocks between all pairs of PEs.
///
/// Block `i` of `source` goes to PE `i`, and block `i` of `dest` comes from PE
/// `i`. Both have the same length on every PE, a multiple of `n_pes`.
pub fn alltoall<'a, T: Pod>(
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<()> {
    blocking(alltoall_op(source.into(), dest.into())?)
}

/// Post an [`alltoall`] without waiting for completion.
pub fn alltoall_nb<'a, T: Pod>(
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<CollectiveRequest<'a>> {
    nonblocking(alltoall_op(source.into(), dest.into())?)
}

/// Reduce `source` over all PEs and scatter the result in equal blocks: PE `i`
/// receives block `i` in `dest`.
///
/// `dest` has the same length on every PE, and `source` holds `n_pes` times as
/// many elements.
pub fn reduce_scatter<'a, T: Pod>(
    op: UccReductionOp,
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<()> {
    blocking(reduce_scatter_op(op, source.into(), dest.into())?)
}

/// Post a [`reduce_scatter`] without waiting for completion.
pub fn reduce_scatter_nb<'a, T: Pod>(
    op: UccReductionOp,
    source: impl Into<SymRef<'a, T>>,
    dest: impl Into<SymMut<'a, T>>,
) -> Result<CollectiveRequest<'a>> {
    nonblocking(reduce_scatter_op(op, source.into(), dest.into())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symheap::{SymSlice, malloc_slice};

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
    fn bad_arguments_are_refused_before_state_lookup() {
        fn refused<R>(result: Result<R>) {
            assert!(matches!(result, Err(Error::Usage(_))));
        }
        use UccReductionOp::{Band, Sum};
        // No symmetric heap exists here, and nothing uses the memory.
        let (one, two) = (&[1.5f64], &mut [0.0; 2]);
        refused(broadcast(0, SymMut::<u8>(&mut [])));
        refused(collect(SymRef(&[]), SymMut(two)));
        refused(reduce(Sum, SymMut::<u8>(&mut [])));
        refused(reduce(Band, SymMut(two)));
        refused(gather(0, SymRef(&[]), SymMut(two)));
        refused(scatter(0, SymRef(one), SymMut(&mut [])));
        refused(reduce_rooted(Sum, 0, SymMut::<u8>(&mut [])));
        refused(reduce_rooted(Band, 0, SymMut(two)));
        refused(alltoall(SymRef::<u8>(&[]), SymMut(&mut [])));
        refused(alltoall(SymRef(one), SymMut(two)));
        refused(reduce_scatter(Sum, SymRef(&[]), SymMut(two)));
        refused(reduce_scatter(Band, SymRef(one), SymMut(two)));
        refused(alltoall_nb(SymRef(one), SymMut(two)));
        assert!(matches!(
            collect(SymRef(one), SymMut(two)),
            Err(Error::NotInitialized)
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
        let rank = crate::init::my_pe().unwrap();
        let n = crate::init::n_pes().unwrap();
        let mut values = malloc_slice::<u8>(1).unwrap();
        values[0] = 7 * u8::from(rank == 0);
        broadcast_nb(0, &mut values).unwrap().wait().unwrap();
        assert_eq!(values[0], 7);
        values[0] = 1;
        reduce_nb(UccReductionOp::Sum, &mut values)
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(values[0] as usize, n);
        // #27: each PE contributes its own rank, so a zero-filled or misplaced
        // block shows.
        values[0] = rank as u8 + 1;
        let mut all = malloc_slice::<u8>(n).unwrap();
        collect_nb(&values, &mut all).unwrap().wait().unwrap();
        assert_eq!(all[..], (0..n).map(|pe| pe as u8 + 1).collect::<Vec<_>>());
        // finalize() requires requests to be dropped first.
        drop(barrier_request);
        crate::init::finalize().unwrap();
    }

    /// A request that is held makes `finalize` fail without harm. One dropped
    /// in flight does not, but the heap stays mapped, because UCC may still
    /// write to it. PE 0 stays out of the broadcast, so it cannot complete.
    #[test]
    #[ignore = "requires DVM + UCC, at least 2 PEs"]
    fn dvm_finalize_with_an_unfinished_collective() {
        crate::init::init().unwrap();
        let rank = crate::init::my_pe().unwrap();
        let mut held = barrier_nb().unwrap();
        held.wait().unwrap();
        assert!(matches!(crate::init::finalize(), Err(Error::Usage(_))));
        drop(held);
        assert!(!abandoned());

        let mut values = malloc_slice::<u64>(4).unwrap();
        values.fill(rank as u64 + 5);
        let address = values.as_ptr();
        if rank != 0 {
            let mut request = broadcast_nb(0, &mut values).unwrap();
            assert!(!request.test().unwrap());
            drop(request);
            assert!(abandoned());
        }
        // The block UCC may still write to is not allocated again.
        drop(values);
        let again = malloc_slice::<u64>(4).unwrap();
        assert_eq!(again.as_ptr() == address, rank == 0);
        drop(again);
        crate::init::finalize().unwrap();
        if rank != 0 {
            // SAFETY: the heap is still mapped, which this checks.
            let value = unsafe { address.read_volatile() };
            assert_eq!(value, rank as u64 + 5);
        }
    }

    /// #189: PE 0 overlaps its own collectives from two threads. One thread
    /// sits in `barrier` while the main thread tries a barrier, polls a pending
    /// request and drops another; each must be refused without touching UCC.
    /// The other PEs stay out of the barrier until PE 0 writes a marker file,
    /// so the overlap does not depend on timing.
    #[test]
    #[ignore = "requires DVM + UCC, at least 2 PEs"]
    fn dvm_overlapping_collectives_are_refused() {
        let provided = crate::init::init_thread(ThreadLevel::Serialized).unwrap();
        assert!(provided >= ThreadLevel::Serialized);
        let rank = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap() as usize;
        assert!(n >= 2, "a lone PE cannot be held inside a barrier");
        let job = std::env::var("PMIX_NAMESPACE").unwrap();
        let marker = std::env::temp_dir().join(format!("osh-189-{}", job.replace('/', "_")));
        let expected: Vec<u8> = (0..n).map(|pe| pe as u8 + 1).collect();
        let mut source = malloc_slice::<u8>(1).unwrap();
        source[0] = rank as u8 + 1;
        let mut dest = malloc_slice::<u8>(2 * n).unwrap();
        let (kept_dest, dropped_dest) = dest.sym_mut(..).split_at_mut(n);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let overlaps =
            |result: Result<()>| matches!(result, Err(Error::Usage(m)) if m.contains("overlaps"));

        let mut kept = collect_nb(&source, kept_dest).unwrap();
        let dropped = collect_nb(&source, dropped_dest).unwrap();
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
        drop(kept);
        assert_eq!(dest[..n], expected);
        // Not `dest`: the dropped collective may still write to its half.
        let mut again = malloc_slice::<u8>(n).unwrap();
        collect(&source, &mut again).unwrap();
        assert_eq!(again[..], expected);
        barrier().unwrap();
        if rank == 0 {
            std::fs::remove_file(&marker).unwrap();
        }
        crate::init::finalize().unwrap();
    }

    /// Threads take turns in collectives. UCC must run in multi-threaded mode
    /// exactly when UCX supports it, which a MULTIPLE grant shows.
    #[test]
    #[ignore = "requires DVM + UCC"]
    fn dvm_threads_take_turns_in_collectives() {
        use ucc::lib_init::UccLibAttrField;
        const ROUNDS: usize = 300;
        let provided = crate::init::init_thread(ThreadLevel::Multiple).unwrap();
        assert!(provided >= ThreadLevel::Serialized);
        let granted = crate::init::with_hot(|hot| {
            let fields = UccLibAttrField::THREAD_MODE | UccLibAttrField::COLL_TYPES;
            runtime(hot)?._lib.get_attr(fields).map_err(map_ucc)
        });
        let multi = granted.unwrap().thread_mode() == UccThreadMode::Multi;
        assert_eq!(multi, provided == ThreadLevel::Multiple);

        let rank = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap() as usize;
        let source = malloc_slice::<u64>(1).unwrap();
        let dest = malloc_slice::<u64>(n).unwrap();
        let next = std::sync::Mutex::new((0, source, dest));
        std::thread::scope(|scope| {
            for thread in 0..3 {
                let next = &next;
                scope.spawn(move || {
                    loop {
                        let mut turn = next.lock().unwrap();
                        let (round, source, dest) = &mut *turn;
                        if *round >= ROUNDS {
                            break;
                        }
                        if *round % 3 == thread {
                            let expected: Vec<u64> =
                                (0..n).map(|pe| (pe + *round) as u64).collect();
                            source[0] = (rank + *round) as u64;
                            collect(&*source, &mut *dest).unwrap();
                            assert_eq!(dest[..], expected);
                            *round += 1;
                        }
                        drop(turn);
                        std::thread::yield_now();
                    }
                });
            }
        });
        barrier().unwrap();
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

    /// Every collective, blocking and non-blocking, for 1, 3 and 1000 elements
    /// per PE and each root: the values, and that nothing past the end of the
    /// destination or on a PE that is not the root is written.
    #[test]
    #[ignore = "requires DVM + UCC"]
    fn dvm_every_collective_moves_the_right_data() {
        use UccReductionOp::Sum;
        const GUARD: u64 = u64::MAX;
        const LONGEST: usize = 1000;
        crate::init::init().unwrap();
        let me = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap() as usize;
        let mut source = malloc_slice::<u64>(n * LONGEST).unwrap();
        let mut dest = malloc_slice::<u64>(n * LONGEST + 1).unwrap();
        // Element `k` of PE `pe`.
        let value = |pe: usize, k: usize| (pe * 1_000_000 + k) as u64;
        let sum = |k: usize| (0..n).map(|pe| value(pe, k)).sum::<u64>();
        for (k, slot) in source.iter_mut().enumerate() {
            *slot = value(me, k);
        }

        for len in [1, 3, LONGEST] {
            let all = n * len;
            for nonblocking in [false, true] {
                // Run one collective on `dest` and compare all of it. `touched`
                // is the part it may write, and `expect` gives its values.
                let mut run = |name: &str,
                               before: &dyn Fn(usize) -> u64,
                               op: &dyn Fn(&mut SymSlice<u64>) -> Result<()>,
                               touched: usize,
                               expect: &dyn Fn(usize) -> u64| {
                    for (k, slot) in dest.iter_mut().enumerate() {
                        *slot = before(k);
                    }
                    op(&mut dest).unwrap();
                    for (k, got) in dest.iter().enumerate() {
                        let want = if k < touched { expect(k) } else { before(k) };
                        assert_eq!(*got, want, "{name} len {len} nb {nonblocking} at {k}");
                    }
                };
                let guard = |_: usize| GUARD;
                let own = |k: usize| value(me, k);
                macro_rules! call {
                    ($blocking:ident, $nb:ident, $($arg:expr),+) => {
                        if nonblocking { $nb($($arg),+)?.wait() } else { $blocking($($arg),+) }
                    };
                }
                run(
                    "collect",
                    &guard,
                    &|dest| call!(collect, collect_nb, source.sym(..len), dest.sym_mut(..all)),
                    all,
                    &|k| value(k / len, k % len),
                );
                run(
                    "alltoall",
                    &guard,
                    &|dest| {
                        call!(
                            alltoall,
                            alltoall_nb,
                            source.sym(..all),
                            dest.sym_mut(..all)
                        )
                    },
                    all,
                    &|k| value(k / len, me * len + k % len),
                );
                run(
                    "reduce",
                    &own,
                    &|dest| call!(reduce, reduce_nb, Sum, dest.sym_mut(..len)),
                    len,
                    &sum,
                );
                run(
                    "reduce_scatter",
                    &guard,
                    &|dest| {
                        let (source, dest) = (source.sym(..all), dest.sym_mut(..len));
                        call!(reduce_scatter, reduce_scatter_nb, Sum, source, dest)
                    },
                    len,
                    &|k| sum(me * len + k),
                );
                for root in 0..n {
                    let on_root = |len| if me == root { len } else { 0 };
                    run(
                        "broadcast",
                        &own,
                        &|dest| call!(broadcast, broadcast_nb, root, dest.sym_mut(..len)),
                        len,
                        &|k| value(root, k),
                    );
                    run(
                        "reduce_rooted",
                        &own,
                        &|dest| {
                            let values = dest.sym_mut(..len);
                            call!(reduce_rooted, reduce_rooted_nb, Sum, root, values)
                        },
                        on_root(len),
                        &sum,
                    );
                    run(
                        "gather",
                        &guard,
                        &|dest| {
                            let (source, dest) = (source.sym(..len), dest.sym_mut(..on_root(all)));
                            call!(gather, gather_nb, root, source, dest)
                        },
                        on_root(all),
                        &|k| value(k / len, k % len),
                    );
                    run(
                        "scatter",
                        &guard,
                        &|dest| {
                            let (source, dest) = (source.sym(..on_root(all)), dest.sym_mut(..len));
                            call!(scatter, scatter_nb, root, source, dest)
                        },
                        len,
                        &|k| value(root, me * len + k),
                    );
                }
            }
        }

        // Lengths that do not match are refused on every PE, before UCC runs.
        let refused = |result: Result<()>| assert!(matches!(result, Err(Error::Usage(_))));
        refused(collect(source.sym(..2), dest.sym_mut(..2 * n + 1)));
        refused(reduce_scatter(Sum, source.sym(..n), dest.sym_mut(..2)));
        refused(gather(me, source.sym(..2), dest.sym_mut(..n)));
        refused(scatter(me, source.sym(..n), dest.sym_mut(..2)));
        refused(broadcast(n, dest.sym_mut(..1)));
        if n > 1 {
            refused(alltoall(source.sym(..n + 1), dest.sym_mut(..n + 1)));
        }
        barrier().unwrap();
        assert!(!abandoned(), "a completed collective still holds memory");
        crate::init::finalize().unwrap();
    }
}
