//! Symmetric heap allocation, registration, and per-PE descriptors.
//!
//! The heap is one contiguous process-local region registered once with
//! the transport backend (UCX `ucp_mem_map` or libfabric
//! `fi_mr_regattr`, per the compile-time option). A small free-list
//! allocator returns [`SymPtr`] values, which are deliberately not raw
//! pointers: a symmetric pointer is an address-like private token whose
//! offset is translated to a peer's heap before an RMA operation.
//!
//! # Determinism contract (symmetric allocation without communication)
//!
//! 1.3 §shmem_malloc makes the caller responsible for issuing the
//! allocation routines with identical arguments on every PE. Under that
//! precondition the allocator below is a **deterministic function of the
//! job-wide call sequence**: the offset each [`SymHeap::malloc`],
//! [`SymHeap::align`] and [`SymHeap::realloc`] returns (relative to this
//! PE's heap base), and whether it fails with [`Error::HeapExhausted`],
//! depend only on
//!
//! 1. the heap capacity — identical on every PE, published and checked by
//!    [`crate::bootstrap::handshake`];
//! 2. the job-wide heap-base congruence ([`SymHeap::agree_base_congruence`])
//!    — computed from the set of every PE's heap base, which every PE reads
//!    from the same bootstrap exchange, so it is identical on every PE;
//! 3. the sequence of allocation calls and their arguments.
//!
//! Nothing else enters a placement decision: the free list is a sorted
//! vector of offset ranges, placement is first-fit by ascending offset,
//! and no address-, time- or thread-dependent state is consulted (the
//! local base enters only modulo an alignment the congruence guarantees
//! is common to every PE). Consequently the returned offsets — and
//! NULL-on-exhaustion in the C API — are identical on every PE without
//! any extra communication. Errors that are NOT a function of that
//! sequence (a poisoned lock, a pointer this heap never returned) are
//! never folded into [`Error::HeapExhausted`]; the C API treats them as
//! fatal rather than returning a local-only NULL.

use std::collections::BTreeMap;

use crate::{
    error::{Error, Result},
    transport::{Backend, HeapSegment, Transport},
};

/// The symmetric heap size when neither [`SYMMETRIC_SIZE_ENV`] nor
/// [`SYMMETRIC_SIZE_ALIAS_ENV`] is set: 64 MiB.
pub const DEFAULT_HEAP_SIZE: usize = 64 * 1024 * 1024;

/// The 1.3 heap-size variable (§Environment Variables): a non-negative
/// integer number of bytes for the symmetric heap.
pub const SYMMETRIC_SIZE_ENV: &str = "SMA_SYMMETRIC_SIZE";

/// The 1.4+ spelling of [`SYMMETRIC_SIZE_ENV`], accepted as an alias.
/// It is consulted only when [`SYMMETRIC_SIZE_ENV`] is unset: when both
/// are set, the 1.3 name wins and the alias is ignored (not parsed).
pub const SYMMETRIC_SIZE_ALIAS_ENV: &str = "SHMEM_SYMMETRIC_SIZE";

/// The largest accepted heap-size value: the largest multiple of
/// [`HEAP_ALIGNMENT`] that is at most `isize::MAX`, the largest
/// allocation Rust can describe (a private heap is one `Vec`). A larger
/// value is reported as an overflow of the variable, not truncated.
pub const MAX_SYMMETRIC_SIZE: usize = (isize::MAX as usize) & !(HEAP_ALIGNMENT - 1);

/// The heap's 16-byte allocation alignment: `shmem_malloc` must return
/// memory "suitably aligned for any use" (1.3 `shmem_malloc`), i.e.
/// `alignof(max_align_t)` — 16 on x86_64 (`long double`) and aarch64
/// (pub(crate) so the backends' registration paths enforce the same
/// minimum size). A plain `Vec<u64>` backing is only 8-aligned, so the
/// backends allocate the private heap in [`HeapUnit`]s.
pub(crate) const HEAP_ALIGNMENT: usize = 16;

/// The private symmetric heap's 16-byte-aligned backing unit: a
/// `Vec<HeapUnit>` has a 16-aligned base, which is what makes
/// base-relative 16-byte offsets yield `max_align_t`-aligned addresses
/// on every PE.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(crate) struct HeapUnit(pub(crate) [u64; 2]);

/// Environment variable selecting the symmetric-heap allocation mode.
pub const SYMMETRIC_HEAP_ALLOCATE_ENV: &str = "SHMEM_SYMMETRIC_HEAP_ALLOCATE";

/// How the symmetric heap's backing memory is obtained and registered.
///
/// The mode is a job-wide property: every PE must select the same mode *and*
/// the same size, or symmetric offsets stop meaning the same address range on
/// every PE. [`crate::bootstrap::handshake`] publishes each PE's mode and
/// capacity under `shmem.heap.alloc` / `shmem.heap.size` and fails the
/// bootstrap when any PE disagrees (see its docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocMode {
    /// Register a private heap `Vec` with the backend (the original
    /// behavior, and the only mode the libfabric backend serves).
    /// Works on RDMA-capable hosts, where the registered pages are
    /// directly reachable by peers.
    Private,
    /// Have UCX allocate the segment (`UCP_MEM_MAP_ALLOCATE |
    /// UCP_MEM_MAP_SYMMETRIC_RKEY`, null address) and expose the
    /// UCX-returned base as the local heap base. Required for
    /// cross-process reachability on no-RDMA (sysv/posix) hosts: a
    /// private `Vec` registration fails cross-process there.
    /// **UCX-only** — the libfabric backend refuses it (it has no
    /// symmetric-mapping equivalent) with a clear usage error.
    Allocate,
}

impl AllocMode {
    /// Discriminant published in the bootstrap exchange.
    pub(crate) fn as_u64(self) -> u64 {
        match self {
            AllocMode::Private => 0,
            AllocMode::Allocate => 1,
        }
    }

    /// Parse one `SHMEM_SYMMETRIC_HEAP_ALLOCATE` value.
    ///
    /// Unset or empty selects [`AllocMode::Private`]; `ucx` selects
    /// [`AllocMode::Allocate`] **under the `ucx` transport feature**
    /// (the UCX-allocated segment is a UCX concept; the libfabric
    /// backend serves the private heap only and refuses the mode at
    /// registration). Any other value is an error rather than a silent
    /// default: a typo'd mode would break the every-PE-same-mode
    /// contract asymmetrically.
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim() {
            "" => Ok(AllocMode::Private),
            #[cfg(feature = "ucx")]
            "ucx" => Ok(AllocMode::Allocate),
            _ => Err(Error::Usage(
                "SHMEM_SYMMETRIC_HEAP_ALLOCATE must be 'ucx' or unset (private heap)",
            )),
        }
    }

    /// Read the mode from [`SYMMETRIC_HEAP_ALLOCATE_ENV`].
    pub fn from_env() -> Result<Self> {
        match std::env::var(SYMMETRIC_HEAP_ALLOCATE_ENV) {
            Ok(value) => Self::parse(&value),
            Err(std::env::VarError::NotPresent) => Ok(AllocMode::Private),
            Err(std::env::VarError::NotUnicode(_)) => Err(Error::Usage(
                "SHMEM_SYMMETRIC_HEAP_ALLOCATE is not valid UTF-8",
            )),
        }
    }
}

/// Where a [`HeapConfig`]'s size came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeSource {
    /// [`SYMMETRIC_SIZE_ENV`] (`SMA_SYMMETRIC_SIZE`, the 1.3 name).
    Sma,
    /// [`SYMMETRIC_SIZE_ALIAS_ENV`] (`SHMEM_SYMMETRIC_SIZE`), because
    /// `SMA_SYMMETRIC_SIZE` was unset.
    Alias,
    /// Neither variable was set: [`DEFAULT_HEAP_SIZE`].
    Default,
}

impl SizeSource {
    /// The variable name (or `"default"`), for diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            SizeSource::Sma => SYMMETRIC_SIZE_ENV,
            SizeSource::Alias => SYMMETRIC_SIZE_ALIAS_ENV,
            SizeSource::Default => "default",
        }
    }
}

/// Why a heap-size value was refused (see [`parse_symmetric_size`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeError {
    /// Not a non-negative decimal integer with an optional `K`/`M`/`G`
    /// suffix.
    Invalid,
    /// A well-formed value above [`MAX_SYMMETRIC_SIZE`] (including one
    /// whose suffix multiplication overflows `usize`).
    Overflow,
}

/// Parse one heap-size value: the 1.3 §Environment Variables form, a
/// non-negative decimal integer number of bytes, plus one
/// **implementation extension**: an optional single-letter binary suffix
/// `K`/`M`/`G` (case-insensitive; ×2¹⁰ / ×2²⁰ / ×2³⁰). Surrounding ASCII
/// whitespace is ignored; anything else — an empty value, a sign, a
/// fraction, any other suffix — is [`SizeError::Invalid`], and a value
/// above [`MAX_SYMMETRIC_SIZE`] is [`SizeError::Overflow`]. Neither ever
/// falls back to a default.
pub fn parse_symmetric_size(value: &str) -> std::result::Result<usize, SizeError> {
    let value = value.trim();
    let (digits, multiplier) = match value.as_bytes().last() {
        Some(b'k' | b'K') => (&value[..value.len() - 1], 1usize << 10),
        Some(b'm' | b'M') => (&value[..value.len() - 1], 1usize << 20),
        Some(b'g' | b'G') => (&value[..value.len() - 1], 1usize << 30),
        _ => (value, 1),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SizeError::Invalid);
    }
    // All-digit input can only fail to parse by exceeding `usize`.
    digits
        .parse::<usize>()
        .ok()
        .and_then(|count| count.checked_mul(multiplier))
        .filter(|&bytes| bytes <= MAX_SYMMETRIC_SIZE)
        .ok_or(SizeError::Overflow)
}

/// The symmetric-heap configuration [`crate::init::init`] reads from the
/// environment before it connects anything.
///
/// Both fields are job-wide properties; every PE must agree, and the
/// bootstrap exchange enforces it (see [`crate::bootstrap::handshake`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapConfig {
    /// The requested heap size in bytes (before the 16-byte rounding
    /// [`SymHeap::capacity`] reports). A value below [`HEAP_ALIGNMENT`]
    /// (including the non-negative `0`) is raised to that minimum: the
    /// heap is never smaller than one allocation unit.
    pub size: usize,
    /// Which variable supplied [`Self::size`].
    pub size_source: SizeSource,
    /// The allocation mode (`SHMEM_SYMMETRIC_HEAP_ALLOCATE`).
    pub mode: AllocMode,
}

impl HeapConfig {
    /// Read the configuration from the process environment.
    ///
    /// The size comes from [`SYMMETRIC_SIZE_ENV`] (`SMA_SYMMETRIC_SIZE`,
    /// 1.3 §Environment Variables); [`SYMMETRIC_SIZE_ALIAS_ENV`]
    /// (`SHMEM_SYMMETRIC_SIZE`) is consulted only when it is unset, and
    /// [`DEFAULT_HEAP_SIZE`] only when both are. An invalid, overflowing,
    /// or non-UTF-8 value of the variable in effect is an
    /// [`Error::Usage`] naming that variable — never a silent default.
    pub fn from_env() -> Result<Self> {
        Self::from_values(
            std::env::var_os(SYMMETRIC_SIZE_ENV).as_deref(),
            std::env::var_os(SYMMETRIC_SIZE_ALIAS_ENV).as_deref(),
            AllocMode::from_env()?,
        )
    }

    /// [`Self::from_env`] over explicit values (`None` = unset), so the
    /// precedence and error rules are testable without mutating the
    /// process environment.
    pub fn from_values(
        sma: Option<&std::ffi::OsStr>,
        alias: Option<&std::ffi::OsStr>,
        mode: AllocMode,
    ) -> Result<Self> {
        let (size, size_source) = match (sma, alias) {
            (Some(value), _) => (
                Self::size_value(
                    value,
                    "SMA_SYMMETRIC_SIZE is not valid UTF-8",
                    "SMA_SYMMETRIC_SIZE is not a non-negative integer byte count \
                     (optional K/M/G suffix)",
                    "SMA_SYMMETRIC_SIZE overflows the largest symmetric heap size",
                )?,
                SizeSource::Sma,
            ),
            (None, Some(value)) => (
                Self::size_value(
                    value,
                    "SHMEM_SYMMETRIC_SIZE is not valid UTF-8",
                    "SHMEM_SYMMETRIC_SIZE is not a non-negative integer byte count \
                     (optional K/M/G suffix)",
                    "SHMEM_SYMMETRIC_SIZE overflows the largest symmetric heap size",
                )?,
                SizeSource::Alias,
            ),
            (None, None) => (DEFAULT_HEAP_SIZE, SizeSource::Default),
        };
        Ok(Self {
            size: size.max(HEAP_ALIGNMENT),
            size_source,
            mode,
        })
    }

    /// Parse one variable's value, mapping each failure to the message
    /// that names it (the error type carries `&'static str`).
    fn size_value(
        value: &std::ffi::OsStr,
        not_utf8: &'static str,
        invalid: &'static str,
        overflow: &'static str,
    ) -> Result<usize> {
        let value = value.to_str().ok_or(Error::Usage(not_utf8))?;
        parse_symmetric_size(value).map_err(|error| match error {
            SizeError::Invalid => Error::Usage(invalid),
            SizeError::Overflow => Error::Usage(overflow),
        })
    }
}

/// An address in the symmetric heap; application code cannot dereference it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SymPtr(pub(crate) usize);

impl SymPtr {
    /// The allocation's local virtual address (this PE's copy).
    ///
    /// The C API hands this address to the application as the
    /// `shmem_malloc` result; [`Self::from_addr`] is the inverse used by
    /// `shmem_free`. Dereferencing it is the consumer's `unsafe` surface.
    pub fn as_addr(self) -> usize {
        self.0
    }

    /// Rebuild a handle from a local address previously returned by
    /// [`Self::as_addr`].
    ///
    /// No validation happens here: [`free`] rejects addresses that are not
    /// live allocations of this heap.
    pub fn from_addr(addr: usize) -> Self {
        Self(addr)
    }

    /// Return this allocation's byte offset from a symmetric heap base.
    ///
    /// Returns an error when `local_base` is above the allocation address.
    pub fn offset_from(self, local_base: u64) -> Result<usize> {
        self.0
            .checked_sub(local_base as usize)
            .ok_or(Error::Usage("pointer is below symmetric heap base"))
    }

    /// Return the virtual offset from a local heap base.
    #[allow(dead_code)]
    pub(crate) fn offset_from_u64(self, local_base: u64) -> Result<u64> {
        self.offset_from(local_base).map(|offset| offset as u64)
    }

    /// Translate this allocation's offset to a target PE's heap address.
    #[allow(dead_code)]
    pub(crate) fn to_remote_addr(self, local_base: u64, peer_base: u64) -> Result<u64> {
        peer_base
            .checked_add(self.offset_from_u64(local_base)?)
            .ok_or(Error::Usage("remote symmetric address overflow"))
    }
}

#[derive(Debug, Clone, Copy)]
struct Block {
    start: usize,
    len: usize,
}

/// Heap base and remote-access descriptor advertised by one PE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerRkey {
    pub heap_base: u64,
    pub rkey: Vec<u8>,
}

/// Per-PE heap metadata, populated by the later PMIx exchange.
#[derive(Debug, Default, Clone)]
pub struct PeerRkeys(BTreeMap<u32, PeerRkey>);

impl PeerRkeys {
    /// Insert or replace a peer's heap metadata.
    pub fn insert(&mut self, pe: u32, heap_base: u64, rkey: Vec<u8>) {
        self.0.insert(pe, PeerRkey { heap_base, rkey });
    }

    /// Look up a peer's heap metadata.
    pub fn get(&self, pe: u32) -> Option<&PeerRkey> {
        self.0.get(&pe)
    }
}

/// A contiguous backend-registered symmetric heap and its free-list
/// allocator.
///
/// The registration itself is the backend's heap segment
/// ([`Backend::Heap`] — UCX's `MemHandle` + packed rkey, or
/// libfabric's `Mr` + job-wide key); this struct owns that segment
/// plus the allocator metadata on top of it.
pub struct SymHeap {
    /// The backend registration. Declared first so it deregisters
    /// before the allocator metadata becomes meaningless (the backend
    /// segment owns the backing region).
    segment: <Backend as Transport>::Heap,
    /// Registered capacity in bytes (identical on every PE; published and
    /// validated by the bootstrap exchange).
    capacity: usize,
    /// How the backing memory was obtained and registered.
    alloc_mode: AllocMode,
    /// Free ranges as heap offsets, sorted by `start`, never adjacent
    /// (released ranges are coalesced with their neighbors).
    free: Vec<Block>,
    /// Live allocations: local address -> length in bytes (a multiple of
    /// [`HEAP_ALIGNMENT`]).
    allocations: BTreeMap<usize, usize>,
    local_base: u64,
    /// The largest power of two modulo which every PE's heap base is
    /// congruent (see [`Self::agree_base_congruence`]). Alignments up to
    /// this value yield the same offset on every PE.
    base_congruence: usize,
    /// Bytes registered past [`Self::capacity`] for library-internal
    /// symmetric state (a multiple of [`HEAP_ALIGNMENT`]; 0 = none). The
    /// allocator never hands them out and [`Self::capacity`] excludes
    /// them, so the user-visible heap stays exactly the requested size
    /// (see [`Self::with_reserve`]).
    reserved: usize,
}

// SAFETY: After construction, the backend segment is dormant until
// Drop; malloc and free operate only on the Rust allocator metadata
// and never touch it (realloc's move copies bytes inside the backing
// region the segment maps, on the PE's one thread, but never touches
// the backend handles). The backend segments embed `!Send`/`!Sync`
// handles by the bindings' own pins, and the owning transport
// (context/domain) outlives this heap because `ShmemState` declares
// heap BEFORE transport. Send is required because the process-global
// OnceLock<Mutex<Option<ShmemState>>> requires ShmemState: Send. There
// is no unsafe-free alternative that preserves the symmetric-heap
// semantics. (As before the transport option — the consumer-boundary
// assertion for the crate's SHMEM_THREAD_SINGLE contract, not a
// license for cross-thread heap access.)
unsafe impl Send for SymHeap {}

impl SymHeap {
    /// Create, register, and pack a heap using the transport backend.
    ///
    /// The size and allocation mode come from the environment
    /// ([`HeapConfig::from_env`]: `SMA_SYMMETRIC_SIZE`, its alias
    /// `SHMEM_SYMMETRIC_SIZE`, or the 64 MiB default; and
    /// `SHMEM_SYMMETRIC_HEAP_ALLOCATE`, see [`AllocMode`]). A malformed
    /// value is an error naming the variable. Both are job-wide
    /// properties; every PE must agree, and the bootstrap exchange
    /// enforces it.
    // Sealed crate-internal bound on a `pub` constructor: the backend
    // trait is `pub(crate)`, so externally this was never callable
    // with a caller-chosen type — the reachable surface is unchanged.
    #[allow(private_bounds)]
    pub fn new(transport: &Backend) -> Result<Self> {
        let config = HeapConfig::from_env()?;
        Self::with_mode(transport, config.size, config.mode)
    }

    /// Create a heap of exactly `size` bytes in [`AllocMode::Private`].
    /// Primarily useful for tests.
    #[allow(private_bounds)]
    pub fn with_size(transport: &Backend, size: usize) -> Result<Self> {
        Self::with_mode(transport, size, AllocMode::Private)
    }

    /// Create a heap of exactly `size` bytes using the given allocation
    /// mode — the backend's registration path owns the mode's mapping
    /// semantics (UCX's two modes; libfabric serves
    /// [`AllocMode::Private`] only and refuses [`AllocMode::Allocate`]).
    ///
    /// The free-list capacity is the requested (16-byte rounded) size;
    /// a backend may map a larger region, but allocations must yield
    /// identical offsets on every PE, so the allocator works in requested
    /// bytes and the bootstrap publishes this capacity for the symmetry
    /// check.
    #[allow(private_bounds)]
    pub fn with_mode(transport: &Backend, size: usize, mode: AllocMode) -> Result<Self> {
        Self::with_reserve(transport, size, mode, 0)
    }

    /// [`Self::with_mode`] plus `reserve` bytes (rounded up to
    /// [`HEAP_ALIGNMENT`]) registered right after the allocatable
    /// capacity, for library-internal symmetric state such as the native
    /// barrier engine's counter block (#75).
    ///
    /// The reserved range starts at offset [`Self::reserved_offset`] (=
    /// [`Self::capacity`], identical on every PE because the capacity is)
    /// and is covered by the same backend registration and remote key as
    /// the heap, so peers reach it with ordinary heap-relative AMOs. It
    /// is outside the allocator's free list and outside [`Self::capacity`]
    /// (hence outside the published geometry the address resolver checks),
    /// so a user allocation can never alias it and the user-visible heap
    /// keeps exactly the size `SMA_SYMMETRIC_SIZE` requested.
    #[allow(private_bounds)]
    pub(crate) fn with_reserve(
        transport: &Backend,
        size: usize,
        mode: AllocMode,
        reserve: usize,
    ) -> Result<Self> {
        if size < HEAP_ALIGNMENT {
            return Err(Error::Usage("symmetric heap is too small"));
        }
        let units = size
            .checked_add(HEAP_ALIGNMENT - 1)
            .ok_or(Error::Usage("symmetric heap size overflow"))?
            / HEAP_ALIGNMENT;
        let capacity = units
            .checked_mul(HEAP_ALIGNMENT)
            .ok_or(Error::Usage("symmetric heap size overflow"))?;
        let reserved = reserve
            .checked_next_multiple_of(HEAP_ALIGNMENT)
            .ok_or(Error::Usage("symmetric heap size overflow"))?;
        let registered = capacity
            .checked_add(reserved)
            .filter(|&registered| registered <= MAX_SYMMETRIC_SIZE)
            .ok_or(Error::Usage("symmetric heap size overflow"))?;
        let segment = transport.register_heap(registered, mode)?;
        Ok(Self {
            local_base: segment.local_base(),
            capacity,
            alloc_mode: mode,
            free: vec![Block {
                start: 0,
                len: capacity,
            }],
            allocations: BTreeMap::new(),
            // Conservative until the bootstrap reports every PE's base:
            // every backend's base is HEAP_ALIGNMENT-aligned, so all bases
            // are congruent modulo it.
            base_congruence: HEAP_ALIGNMENT,
            reserved,
            segment,
        })
    }

    /// Heap offset of the internal reserved range ([`Self::with_reserve`]):
    /// the first byte past the allocatable capacity.
    pub(crate) fn reserved_offset(&self) -> usize {
        self.capacity
    }

    /// Length in bytes of the internal reserved range (0 = none).
    pub(crate) fn reserved_len(&self) -> usize {
        self.reserved
    }

    /// Record the job-wide heap-base congruence from every PE's heap base
    /// (this PE's included), as published in the bootstrap exchange.
    ///
    /// [`Self::align`] can return one common OFFSET on every PE only for
    /// an alignment modulo which every heap base is congruent: then
    /// `base + offset` is aligned on one PE exactly when it is aligned on
    /// all of them. Every PE reads the same set of bases, so the result —
    /// and with it every aligned placement — is identical job-wide
    /// (determinism input 2 in the module docs). [`crate::init::init`]
    /// calls this once after the handshake, before any allocation; until
    /// then the congruence is the conservative [`HEAP_ALIGNMENT`].
    pub(crate) fn agree_base_congruence<I>(&mut self, bases: I)
    where
        I: IntoIterator<Item = u64>,
    {
        self.base_congruence = base_congruence(self.local_base, bases);
    }

    /// Allocate at least `size` bytes, aligned to [`HEAP_ALIGNMENT`]
    /// (16: `max_align_t`, per the 1.3 "suitably aligned for any use"
    /// requirement, §shmem_malloc).
    ///
    /// Fails with [`Error::HeapExhausted`] when no free range fits (a size
    /// too large to round up included); a zero `size` is
    /// [`Error::Usage`].
    pub fn malloc(&mut self, size: usize) -> Result<SymPtr> {
        self.place(size, HEAP_ALIGNMENT)
    }

    /// Allocate at least `size` bytes whose local address is a multiple of
    /// `alignment` (1.3 §shmem_align).
    ///
    /// `alignment` must be a power of two ([`Error::Usage`] otherwise);
    /// values below [`HEAP_ALIGNMENT`] are raised to it (a 16-aligned block
    /// satisfies every smaller power of two). An alignment above the
    /// job-wide base congruence ([`Self::agree_base_congruence`]) cannot
    /// be honored at one common offset on every PE, so it fails with
    /// [`Error::HeapExhausted`] — on every PE alike, because the
    /// congruence is job-wide. Leading padding stays on the free list.
    pub fn align(&mut self, alignment: usize, size: usize) -> Result<SymPtr> {
        if !alignment.is_power_of_two() {
            return Err(Error::Usage(
                "symmetric allocation alignment must be a power of two",
            ));
        }
        self.place(size, alignment.max(HEAP_ALIGNMENT))
    }

    /// Resize the live allocation `ptr` to at least `size` bytes
    /// (1.3 §shmem_realloc), keeping its contents up to the lesser of the
    /// old and new sizes.
    ///
    /// Placement, in order — each step depends on the allocator state
    /// only, so the outcome is identical on every PE:
    ///
    /// 1. not larger (after rounding to [`HEAP_ALIGNMENT`]): shrink in
    ///    place, returning the tail to the free list;
    /// 2. the free range starting right after the block covers the
    ///    growth: grow in place (the pointer does not change);
    /// 3. otherwise move: first-fit a new [`HEAP_ALIGNMENT`]-aligned block
    ///    while the old one is still allocated (so the two cannot
    ///    overlap), copy the old block's bytes into it, then free the old
    ///    block. A moved block is 16-aligned even when `ptr` came from
    ///    [`Self::align`].
    ///
    /// On [`Error::HeapExhausted`] the allocation is unchanged (same
    /// address, length and contents). `size` must be nonzero: the spec's
    /// NULL-`ptr` (behaves as malloc) and zero-`size` (frees) cases are
    /// [`Self::malloc`] and [`Self::free`], dispatched by the caller. An
    /// address that is not a live allocation of this heap is
    /// [`Error::Usage`].
    pub fn realloc(&mut self, ptr: SymPtr, size: usize) -> Result<SymPtr> {
        if size == 0 {
            return Err(Error::Usage("symmetric reallocation size must be nonzero"));
        }
        let Some(&len) = self.allocations.get(&ptr.0) else {
            return Err(Error::Usage("invalid symmetric pointer"));
        };
        let start = self.live_start(ptr, len)?;
        let requested = heap_stride(size)?;
        if requested <= len {
            if requested < len {
                self.allocations.insert(ptr.0, requested);
                self.release(Block {
                    start: start + requested,
                    len: len - requested,
                });
            }
            return Ok(ptr);
        }
        let end = start + len;
        let growth = requested - len;
        let next = self.free.partition_point(|block| block.start < end);
        if let Some(block) = self
            .free
            .get(next)
            .copied()
            .filter(|block| block.start == end && block.len >= growth)
        {
            if block.len == growth {
                self.free.remove(next);
            } else {
                self.free[next] = Block {
                    start: block.start + growth,
                    len: block.len - growth,
                };
            }
            self.allocations.insert(ptr.0, requested);
            return Ok(ptr);
        }
        let moved = self.place(size, HEAP_ALIGNMENT)?;
        // SAFETY: `ptr` (`len` bytes) and `moved` (`requested > len`
        // bytes) are live allocations of this heap, so both ranges lie
        // inside `[local_base, local_base + capacity)`, which the backend
        // segment maps as initialized, readable and writable process
        // memory for as long as `self` lives (the private `HeapUnit`
        // region or the UCX-allocated segment). They are disjoint:
        // `place` chose `moved` from the free list while `ptr` was still
        // allocated. Remote writes into the old block during the
        // collective reallocation would be a program error (1.3
        // §shmem_realloc requires every PE to call it, and the implicit
        // barrier has not yet released anyone).
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.0 as *const u8, moved.0 as *mut u8, len);
        }
        self.free(ptr)?;
        Ok(moved)
    }

    /// Return an allocation to the free list; double/foreign frees are errors.
    pub fn free(&mut self, ptr: SymPtr) -> Result<()> {
        let Some(&len) = self.allocations.get(&ptr.0) else {
            return Err(Error::Usage("invalid symmetric pointer"));
        };
        let start = self.live_start(ptr, len)?;
        self.allocations.remove(&ptr.0);
        self.release(Block { start, len });
        Ok(())
    }

    /// First-fit placement by ascending offset: the deterministic core of
    /// every allocation routine (see the module's determinism contract).
    /// `alignment` is a power of two `>= HEAP_ALIGNMENT`.
    fn place(&mut self, size: usize, alignment: usize) -> Result<SymPtr> {
        if size == 0 {
            return Err(Error::Usage("symmetric allocation size must be nonzero"));
        }
        if alignment > self.base_congruence {
            return Err(Error::HeapExhausted);
        }
        let requested = heap_stride(size)?;
        let base = self.local_base as usize;
        let (index, offset) = self
            .free
            .iter()
            .enumerate()
            .find_map(|(index, block)| {
                // The first offset in `block` whose local address is
                // aligned. The base enters only modulo `alignment`, which
                // the congruence makes common to every PE, so the offset
                // is identical job-wide.
                let misalign = (base + block.start) & (alignment - 1);
                let pad = (alignment - misalign) & (alignment - 1);
                pad.checked_add(requested)
                    .is_some_and(|need| need <= block.len)
                    .then_some((index, block.start + pad))
            })
            .ok_or(Error::HeapExhausted)?;
        let block = self.free[index];
        let head = Block {
            start: block.start,
            len: offset - block.start,
        };
        let tail = Block {
            start: offset + requested,
            len: block.start + block.len - (offset + requested),
        };
        match (head.len > 0, tail.len > 0) {
            (false, false) => {
                self.free.remove(index);
            }
            (true, false) => self.free[index] = head,
            (false, true) => self.free[index] = tail,
            (true, true) => {
                self.free[index] = head;
                self.free.insert(index + 1, tail);
            }
        }
        let ptr = SymPtr(base + offset);
        self.allocations.insert(ptr.0, requested);
        Ok(ptr)
    }

    /// Validate a live allocation's geometry and return its heap offset.
    fn live_start(&self, ptr: SymPtr, len: usize) -> Result<usize> {
        let start = ptr
            .0
            .checked_sub(self.local_base as usize)
            .ok_or(Error::Usage("invalid symmetric pointer"))?;
        if start
            .checked_add(len)
            .filter(|&end| end <= self.capacity)
            .is_none()
            || start % HEAP_ALIGNMENT != 0
        {
            return Err(Error::Usage("invalid symmetric pointer"));
        }
        Ok(start)
    }

    /// Insert `block` into the sorted free list, coalescing it with the
    /// adjacent ranges.
    fn release(&mut self, block: Block) {
        let index = self.free.partition_point(|b| b.start < block.start);
        self.free.insert(index, block);
        if index + 1 < self.free.len()
            && self.free[index].start + self.free[index].len == self.free[index + 1].start
        {
            self.free[index].len += self.free[index + 1].len;
            self.free.remove(index + 1);
        }
        if index > 0
            && self.free[index - 1].start + self.free[index - 1].len == self.free[index].start
        {
            self.free[index - 1].len += self.free[index].len;
            self.free.remove(index);
        }
    }

    /// The free list as `(offset, len)` pairs (test introspection). Gated
    /// like [`Self::local_ptr`]: its only callers are the allocator tests,
    /// which construct a heap on the UCX backend.
    #[cfg(all(test, feature = "ucx"))]
    fn free_ranges(&self) -> Vec<(usize, usize)> {
        self.free.iter().map(|b| (b.start, b.len)).collect()
    }

    pub fn local_base(&self) -> u64 {
        self.local_base
    }
    pub fn packed_rkey(&self) -> &[u8] {
        self.segment.packed_descriptor()
    }
    /// The registered capacity in bytes (the requested size rounded up to the
    /// 16-byte [`HEAP_ALIGNMENT`]), identical on every PE.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// The allocation mode this heap was created with.
    pub fn alloc_mode(&self) -> AllocMode {
        self.alloc_mode
    }

    /// The process-local write pointer of a symmetric allocation.
    ///
    /// Test-only twin of the free [`malloc_local_ptr`], which validates the
    /// same geometry against the immutable hot snapshot; these unit tests
    /// construct a `SymHeap` directly (no init), so the geometry check
    /// lives on here, cfg(test)-gated.
    #[cfg(all(test, feature = "ucx"))]
    fn local_ptr(&self, ptr: SymPtr) -> Result<*mut u8> {
        let address = ptr.0;
        if address < self.local_base as usize || address % HEAP_ALIGNMENT != 0 {
            return Err(Error::Usage("invalid symmetric pointer"));
        }
        let offset = address - self.local_base as usize;
        if offset >= self.capacity {
            return Err(Error::Usage("symmetric pointer is outside the heap"));
        }
        Ok(address as *mut u8)
    }
}

/// Round an allocation request up to the [`HEAP_ALIGNMENT`] stride. A size
/// too large to round fits no heap, so it is exhaustion — deterministic on
/// every PE — rather than a usage error.
fn heap_stride(size: usize) -> Result<usize> {
    size.checked_add(HEAP_ALIGNMENT - 1)
        .map(|padded| padded & !(HEAP_ALIGNMENT - 1))
        .ok_or(Error::HeapExhausted)
}

/// The largest power of two `P` such that every base in `bases` is
/// congruent to `local_base` modulo `P` — the lowest bit in which any two
/// bases differ (capped at `usize`'s top bit when all bases are equal,
/// e.g. a single-PE job). Since congruence is an equivalence relation,
/// every PE computes the same `P` from the same set of bases.
fn base_congruence<I>(local_base: u64, bases: I) -> usize
where
    I: IntoIterator<Item = u64>,
{
    let differing = bases
        .into_iter()
        .fold(0u64, |acc, base| acc | (base ^ local_base));
    1usize << differing.trailing_zeros().min(usize::BITS - 1)
}

/// Allocate a symmetric buffer from this PE's registered heap, mirroring
/// `shmem_malloc`.
///
/// Requires [`crate::init::init`] to have completed; returns
/// [`Error::NotInitialized`] before it does.
///
/// Lifecycle call (the heap ALLOCATOR is mutable state — the free list —
/// and lives in `ShmemState`): `malloc`/`free` are the two hot-path-adjacent
/// entry points that still take the lifecycle mutex. They are not
/// per-operation calls (the gups pattern allocates once, outside the timed
/// loop), and the immutable heap GEOMETRY they allocate within is what the
/// snapshot publishes (`heap_base`/`capacity` below).
pub fn malloc(size: usize) -> Result<SymPtr> {
    crate::init::with_state_mut(|state| state.heap.malloc(size))
}

/// Return this process's symmetric heap base address, mirroring the base of a
/// `shmem_malloc` region.
///
/// Snapshot read (immutable heap geometry): no lifecycle lock.
pub fn heap_base() -> Result<u64> {
    crate::init::with_hot(|hot| Ok(hot.heap_base))
}

/// Return the registered symmetric heap capacity in bytes.
///
/// Snapshot read (immutable heap geometry): no lifecycle lock. Together
/// with [`heap_base`] this bounds the address range a symmetric heap
/// pointer may fall in.
pub fn heap_capacity() -> Result<usize> {
    crate::init::with_hot(|hot| Ok(hot.heap_capacity))
}

/// Free a buffer previously returned by [`malloc`], mirroring `shmem_free`.
///
/// Lifecycle call, as [`malloc`].
pub fn free(ptr: SymPtr) -> Result<()> {
    crate::init::with_state_mut(|state| state.heap.free(ptr))
}

/// Resize a buffer previously returned by [`malloc`], [`align`] or
/// [`realloc`], mirroring `shmem_realloc` (see [`SymHeap::realloc`] for the
/// in-place / move rules and the unchanged-on-failure guarantee).
///
/// Lifecycle call, as [`malloc`]. Like [`malloc`] this is the LOCAL
/// allocator step only: the implicit `shmem_barrier_all` is the caller's
/// (the C API performs it).
pub fn realloc(ptr: SymPtr, size: usize) -> Result<SymPtr> {
    crate::init::with_state_mut(|state| state.heap.realloc(ptr, size))
}

/// Allocate a symmetric buffer whose local address is a multiple of
/// `alignment`, mirroring `shmem_align` (see [`SymHeap::align`]).
///
/// Lifecycle call, as [`malloc`].
pub fn align(alignment: usize, size: usize) -> Result<SymPtr> {
    crate::init::with_state_mut(|state| state.heap.align(alignment, size))
}

/// Return the process-local write pointer of a symmetric allocation.
///
/// Given a pointer from [`malloc`], this validates it against the registered
/// heap (base, capacity, alignment) and returns the raw local address for
/// direct reads and writes into this PE's copy of the allocation — the
/// gups-style pattern of updating one's own table locally instead of paying a
/// remote atomic against `my_pe()`.
///
/// Snapshot read: the validation uses the immutable heap geometry the
/// snapshot publishes, so this hot helper takes no lifecycle lock.
///
/// The pointer is valid only while the library state lives (until
/// [`crate::init::finalize`]); writing through it afterward is undefined
/// behavior. Creating it is safe — the consumer's writes are the `unsafe`
/// surface.
pub fn malloc_local_ptr(ptr: SymPtr) -> Result<*mut u8> {
    crate::init::with_hot(|hot| {
        // Same validation as `SymHeap::local_ptr`, against the snapshot's
        // immutable geometry (base/capacity never change between init and
        // finalize, so the snapshot copy is exact).
        let address = ptr.0;
        if address < hot.heap_base as usize || address % HEAP_ALIGNMENT != 0 {
            return Err(Error::Usage("invalid symmetric pointer"));
        }
        let offset = address - hot.heap_base as usize;
        if offset >= hot.heap_capacity {
            return Err(Error::Usage("symmetric pointer is outside the heap"));
        }
        Ok(address as *mut u8)
    })
}

/// Thin handle for allocations from a stored symmetric heap.
pub struct SymAlloc(std::sync::Mutex<SymHeap>);

impl SymAlloc {
    // Sealed crate-internal bound on a `pub` constructor: see the matching
    // note on `crate::bootstrap::handshake`. Reachability is unchanged.
    #[allow(private_bounds)]
    pub fn new(transport: &Backend) -> Result<Self> {
        Ok(Self(std::sync::Mutex::new(SymHeap::new(transport)?)))
    }
    pub fn malloc(&self, size: usize) -> Result<SymPtr> {
        self.0
            .lock()
            .map_err(|_| Error::Internal("symmetric heap lock poisoned"))?
            .malloc(size)
    }
    pub fn free(&self, ptr: SymPtr) -> Result<()> {
        self.0
            .lock()
            .map_err(|_| Error::Internal("symmetric heap lock poisoned"))?
            .free(ptr)
    }
    pub fn local_base(&self) -> Result<u64> {
        Ok(self
            .0
            .lock()
            .map_err(|_| Error::Internal("symmetric heap lock poisoned"))?
            .local_base())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_mode_parses_the_documented_values() {
        assert_eq!(AllocMode::parse("").unwrap(), AllocMode::Private);
        assert_eq!(AllocMode::parse("  ").unwrap(), AllocMode::Private);
        #[cfg(feature = "ucx")]
        {
            assert_eq!(AllocMode::parse("ucx").unwrap(), AllocMode::Allocate);
            assert_eq!(AllocMode::parse(" ucx ").unwrap(), AllocMode::Allocate);
        }
        assert!(matches!(AllocMode::parse("malloc"), Err(Error::Usage(_))));
        assert!(matches!(AllocMode::parse("UCX"), Err(Error::Usage(_))));
    }

    #[test]
    fn alloc_mode_discriminants_are_stable_for_the_bootstrap_exchange() {
        assert_eq!(AllocMode::Private.as_u64(), 0);
        assert_eq!(AllocMode::Allocate.as_u64(), 1);
    }

    #[test]
    fn symmetric_size_parses_integers_and_the_documented_suffixes() {
        assert_eq!(parse_symmetric_size("0"), Ok(0));
        assert_eq!(parse_symmetric_size("1048576"), Ok(1 << 20));
        assert_eq!(parse_symmetric_size(" 4096 "), Ok(4096));
        assert_eq!(parse_symmetric_size("007"), Ok(7));
        assert_eq!(parse_symmetric_size("2k"), Ok(2 << 10));
        assert_eq!(parse_symmetric_size("2K"), Ok(2 << 10));
        assert_eq!(parse_symmetric_size("3m"), Ok(3 << 20));
        assert_eq!(parse_symmetric_size("3M"), Ok(3 << 20));
        assert_eq!(parse_symmetric_size("1g"), Ok(1 << 30));
        assert_eq!(parse_symmetric_size("1G"), Ok(1 << 30));
        assert_eq!(
            parse_symmetric_size(&MAX_SYMMETRIC_SIZE.to_string()),
            Ok(MAX_SYMMETRIC_SIZE)
        );
    }

    #[test]
    fn symmetric_size_rejects_malformed_values() {
        for value in [
            "", " ", "garbage", "-1", "+1", "1.5", "1e6", "0x10", "K", "1KB", "1KiB", "1T", "1 M",
            "12 34", "1kk", "１２", // full-width digits are not ASCII digits
        ] {
            assert_eq!(
                parse_symmetric_size(value),
                Err(SizeError::Invalid),
                "{value:?}"
            );
        }
    }

    #[test]
    fn symmetric_size_reports_overflow_instead_of_wrapping() {
        // One past the bound, usize::MAX, more digits than usize holds, and
        // a suffix multiplication that overflows usize.
        for value in [
            (MAX_SYMMETRIC_SIZE + 1).to_string(),
            usize::MAX.to_string(),
            "99999999999999999999999".to_string(),
            format!("{}G", usize::MAX >> 29),
            "17179869184G".to_string(), // 2^34 GiB = 2^64 bytes
        ] {
            assert_eq!(
                parse_symmetric_size(&value),
                Err(SizeError::Overflow),
                "{value:?}"
            );
        }
        assert_eq!(MAX_SYMMETRIC_SIZE % HEAP_ALIGNMENT, 0);
    }

    #[test]
    fn heap_config_precedence_sma_then_alias_then_default() {
        use std::ffi::OsStr;
        let mode = AllocMode::Private;
        // SMA_SYMMETRIC_SIZE alone.
        let config = HeapConfig::from_values(Some(OsStr::new("1M")), None, mode).unwrap();
        assert_eq!(
            (config.size, config.size_source),
            (1 << 20, SizeSource::Sma)
        );
        // The alias alone.
        let config = HeapConfig::from_values(None, Some(OsStr::new("2097152")), mode).unwrap();
        assert_eq!(
            (config.size, config.size_source),
            (2 << 20, SizeSource::Alias)
        );
        // Both: the 1.3 name wins, and the alias is not even parsed (a
        // malformed alias next to a valid SMA value is not an error).
        let config =
            HeapConfig::from_values(Some(OsStr::new("4096")), Some(OsStr::new("2097152")), mode)
                .unwrap();
        assert_eq!((config.size, config.size_source), (4096, SizeSource::Sma));
        let config =
            HeapConfig::from_values(Some(OsStr::new("4096")), Some(OsStr::new("junk")), mode)
                .unwrap();
        assert_eq!(config.size, 4096);
        // Neither: the 64 MiB default.
        let config = HeapConfig::from_values(None, None, mode).unwrap();
        assert_eq!(
            (config.size, config.size_source),
            (DEFAULT_HEAP_SIZE, SizeSource::Default)
        );
        assert_eq!(config.mode, mode);
        // A non-negative value below one allocation unit (including 0) is
        // raised to the 16-byte minimum heap.
        let config = HeapConfig::from_values(Some(OsStr::new("0")), None, mode).unwrap();
        assert_eq!(config.size, HEAP_ALIGNMENT);
    }

    #[test]
    fn heap_config_errors_name_the_variable_in_effect() {
        use std::ffi::OsStr;
        let mode = AllocMode::Private;
        let usage = |result: Result<HeapConfig>| match result {
            Err(Error::Usage(message)) => message,
            other => panic!("expected a usage error, got {other:?}"),
        };
        // An invalid SMA value is fatal even when a valid alias is set:
        // SMA wins, and there is no fallback.
        let message = usage(HeapConfig::from_values(
            Some(OsStr::new("garbage")),
            Some(OsStr::new("4096")),
            mode,
        ));
        assert!(message.starts_with("SMA_SYMMETRIC_SIZE "), "{message}");
        assert!(message.contains("non-negative integer"), "{message}");
        let message = usage(HeapConfig::from_values(
            Some(OsStr::new("99999999999999999999999")),
            None,
            mode,
        ));
        assert!(message.starts_with("SMA_SYMMETRIC_SIZE "), "{message}");
        assert!(message.contains("overflows"), "{message}");
        let message = usage(HeapConfig::from_values(None, Some(OsStr::new("-5")), mode));
        assert!(message.starts_with("SHMEM_SYMMETRIC_SIZE "), "{message}");
        let message = usage(HeapConfig::from_values(
            None,
            Some(OsStr::new("17179869184G")),
            mode,
        ));
        assert!(message.starts_with("SHMEM_SYMMETRIC_SIZE "), "{message}");
        assert!(message.contains("overflows"), "{message}");
    }

    #[cfg(unix)]
    #[test]
    fn heap_config_rejects_non_utf8_values_naming_the_variable() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let bad = OsStr::from_bytes(b"64\xff");
        let mode = AllocMode::Private;
        assert_eq!(
            HeapConfig::from_values(Some(bad), None, mode),
            Err(Error::Usage("SMA_SYMMETRIC_SIZE is not valid UTF-8"))
        );
        assert_eq!(
            HeapConfig::from_values(None, Some(bad), mode),
            Err(Error::Usage("SHMEM_SYMMETRIC_SIZE is not valid UTF-8"))
        );
    }

    #[test]
    fn peer_rkeys_insert_and_update() {
        let mut keys = PeerRkeys::default();
        keys.insert(2, 9, vec![1]);
        keys.insert(2, 10, vec![2]);
        assert_eq!(keys.get(2).unwrap().heap_base, 10);
        assert_eq!(keys.get(3), None);
    }

    #[test]
    fn symmetric_address_translation_preserves_offset() {
        let ptr = SymPtr(0x2234);
        assert_eq!(ptr.to_remote_addr(0x1000, 0x9000).unwrap(), 0xa234);
    }

    /// The allocator-behavior tests below run on the UCX backend (the
    /// transport registration is the only backend-dependent piece; the
    /// free-list logic above is identical under either backend).
    #[cfg(feature = "ucx")]
    #[test]
    fn allocator_alignment_distinct_and_reuses_freed_space() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 128).unwrap();
        assert_eq!(heap.alloc_mode(), AllocMode::Private);
        let a = heap.malloc(1).unwrap();
        let b = heap.malloc(8).unwrap();
        assert_eq!(a.0 % HEAP_ALIGNMENT, 0);
        assert_eq!(b.0 % HEAP_ALIGNMENT, 0);
        assert_ne!(a, b);
        heap.free(a).unwrap();
        assert_eq!(heap.malloc(8).unwrap(), a);
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn frees_allocation_at_end_of_multimegabyte_heap() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 2 * 1024 * 1024).unwrap();
        let capacity = heap.capacity();
        let _prefix = heap.malloc(capacity - HEAP_ALIGNMENT).unwrap();
        let tail = heap.malloc(HEAP_ALIGNMENT).unwrap();
        assert_eq!(
            tail.0 - heap.local_base() as usize,
            capacity - HEAP_ALIGNMENT
        );
        heap.free(tail).unwrap();
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn registration_and_rkey_pack_succeed() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let heap = SymHeap::with_size(&transport, 4096).unwrap();
        assert_ne!(heap.local_base(), 0);
        assert!(!heap.packed_rkey().is_empty());
    }

    /// 1.3 `shmem_malloc` must return memory "suitably aligned for any
    /// use": the heap base AND every allocation are `max_align_t`-aligned
    /// (16 on x86_64/aarch64; post-merge review of #60, blocker 4). The
    /// private backing is `HeapUnit`-based precisely so the base is
    /// 16-aligned.
    #[cfg(feature = "ucx")]
    #[test]
    fn heap_base_and_allocations_are_max_align_t_aligned() {
        assert_eq!(HEAP_ALIGNMENT, 16);
        assert_eq!(std::mem::align_of::<HeapUnit>(), 16);
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 4096).unwrap();
        assert_eq!(heap.local_base() as usize % 16, 0);
        let a = heap.malloc(1).unwrap();
        let b = heap.malloc(9).unwrap();
        let c = heap.malloc(24).unwrap();
        assert_eq!(a.0 % 16, 0);
        assert_eq!(b.0 % 16, 0);
        assert_eq!(c.0 % 16, 0);
        // Odd sizes round up to 16-byte strides, so the allocations do
        // not overlap (each stride is the previous allocation's rounded
        // size: 16 and 16).
        assert_eq!(b.0 - a.0, 16);
        assert_eq!(c.0 - b.0, 16);
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn ucx_allocated_heap_reports_the_ucx_base_and_packs_a_rkey() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_mode(&transport, 64 * 1024, AllocMode::Allocate).unwrap();
        assert_eq!(heap.alloc_mode(), AllocMode::Allocate);
        // The UCX-returned base is exposed as the local base, and the same
        // base backs the local write pointer.
        assert_ne!(heap.local_base(), 0);
        assert!(!heap.packed_rkey().is_empty());
        let ptr = heap.malloc(64).unwrap();
        let local = heap.local_ptr(ptr).unwrap();
        assert_eq!(local as u64, ptr.0 as u64);
        // The allocator works identically on the UCX-allocated segment.
        heap.free(ptr).unwrap();
        assert_eq!(heap.malloc(64).unwrap(), ptr);
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn local_ptr_rejects_out_of_heap_and_unaligned_pointers() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 128).unwrap();
        let ptr = heap.malloc(16).unwrap();
        assert!(heap.local_ptr(ptr).is_ok());
        // Below the base.
        assert!(matches!(
            heap.local_ptr(SymPtr(heap.local_base() as usize - HEAP_ALIGNMENT)),
            Err(Error::Usage(_))
        ));
        // Past the end of the registered capacity.
        assert!(matches!(
            heap.local_ptr(SymPtr(heap.local_base() as usize + heap.capacity())),
            Err(Error::Usage(_))
        ));
        // Unaligned.
        assert!(matches!(
            heap.local_ptr(SymPtr(ptr.0 + 1)),
            Err(Error::Usage(_))
        ));
    }

    #[test]
    fn base_congruence_is_the_lowest_bit_in_which_any_base_differs() {
        // A single PE (or identical bases): unbounded (capped at the top bit).
        assert_eq!(
            base_congruence(0x1010, [0x1010]),
            1usize << (usize::BITS - 1)
        );
        // Bases 0x1010 and 0x3010 agree on bits 0..13, differ at bit 13.
        assert_eq!(base_congruence(0x1010, [0x1010, 0x3010]), 0x2000);
        // The result does not depend on which PE computes it.
        assert_eq!(base_congruence(0x3010, [0x1010, 0x3010]), 0x2000);
        // The lowest differing bit over ALL pairs wins.
        assert_eq!(base_congruence(0x10010, [0x10010, 0x30010, 0x10110]), 0x100);
    }

    #[test]
    fn oversized_requests_are_exhaustion_not_usage_errors() {
        assert_eq!(heap_stride(1).unwrap(), HEAP_ALIGNMENT);
        assert_eq!(heap_stride(17).unwrap(), 2 * HEAP_ALIGNMENT);
        assert_eq!(heap_stride(usize::MAX), Err(Error::HeapExhausted));
    }

    /// Fill `len` bytes at `ptr` with `seed, seed+1, ...` (wrapping).
    #[cfg(feature = "ucx")]
    fn fill(ptr: SymPtr, len: usize, seed: u8) {
        for i in 0..len {
            // SAFETY: test-only; `ptr` is a live allocation of at least
            // `len` bytes in a heap the test owns.
            unsafe { (ptr.0 as *mut u8).add(i).write(seed.wrapping_add(i as u8)) }
        }
    }

    /// Whether `len` bytes at `ptr` still hold the [`fill`] pattern.
    #[cfg(feature = "ucx")]
    fn holds(ptr: SymPtr, len: usize, seed: u8) -> bool {
        // SAFETY: as in `fill`.
        (0..len)
            .all(|i| unsafe { (ptr.0 as *const u8).add(i).read() } == seed.wrapping_add(i as u8))
    }

    /// The internal reserve (#75's barrier block) is registered past the
    /// capacity and never allocatable: the user still gets every requested
    /// byte (#68), and the reserved range starts at the capacity.
    #[cfg(feature = "ucx")]
    #[test]
    fn reserve_is_outside_the_allocatable_capacity() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_reserve(&transport, 128, AllocMode::Private, 24).unwrap();
        assert_eq!(heap.capacity(), 128);
        assert_eq!(heap.reserved_offset(), 128);
        assert_eq!(heap.reserved_len(), 32, "rounded to HEAP_ALIGNMENT");
        let whole = heap.malloc(128).expect("the whole requested size");
        assert_eq!(whole.offset_from(heap.local_base()).unwrap(), 0);
        assert_eq!(heap.malloc(HEAP_ALIGNMENT), Err(Error::HeapExhausted));
        let plain = SymHeap::with_mode(&transport, 128, AllocMode::Private).unwrap();
        assert_eq!(plain.reserved_len(), 0);
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn capacity_exhaustion_is_heap_exhausted_and_misuse_is_usage() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 128).unwrap();
        assert_eq!(heap.malloc(129), Err(Error::HeapExhausted));
        assert_eq!(heap.malloc(usize::MAX), Err(Error::HeapExhausted));
        assert!(matches!(heap.malloc(0), Err(Error::Usage(_))));
        let a = heap.malloc(128).unwrap();
        assert_eq!(heap.malloc(1), Err(Error::HeapExhausted));
        assert!(matches!(
            heap.realloc(SymPtr(a.0 + 16), 8),
            Err(Error::Usage(_))
        ));
        assert!(matches!(heap.realloc(a, 0), Err(Error::Usage(_))));
        heap.free(a).unwrap();
        assert!(matches!(heap.free(a), Err(Error::Usage(_))));
        assert_eq!(heap.free_ranges(), vec![(0, 128)]);
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn realloc_grows_in_place_when_the_following_range_is_free() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 4096).unwrap();
        let a = heap.malloc(32).unwrap();
        fill(a, 32, 7);
        let grown = heap.realloc(a, 100).unwrap();
        assert_eq!(grown, a, "the following range was free: grow in place");
        assert!(holds(grown, 32, 7));
        assert_eq!(heap.free_ranges(), vec![(112, 4096 - 112)]);
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn realloc_moves_and_copies_when_the_following_range_is_allocated() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 4096).unwrap();
        let base = heap.local_base() as usize;
        let a = heap.malloc(32).unwrap();
        let _blocker = heap.malloc(16).unwrap();
        fill(a, 32, 11);
        let moved = heap.realloc(a, 64).unwrap();
        // First fit after [a 0..32][blocker 32..48]: offset 48.
        assert_eq!(moved.0 - base, 48);
        assert!(holds(moved, 32, 11));
        // The old block is free again; double free of it is rejected.
        assert_eq!(heap.free_ranges(), vec![(0, 32), (112, 4096 - 112)]);
        assert!(matches!(heap.free(a), Err(Error::Usage(_))));
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn realloc_shrinks_in_place_and_coalesces_the_tail() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 4096).unwrap();
        let a = heap.malloc(256).unwrap();
        fill(a, 256, 3);
        let shrunk = heap.realloc(a, 20).unwrap();
        assert_eq!(shrunk, a);
        assert!(holds(shrunk, 20, 3));
        // The released tail [32, 256) coalesced with the free remainder.
        assert_eq!(heap.free_ranges(), vec![(32, 4096 - 32)]);
        // Same rounded size: a no-op.
        assert_eq!(heap.realloc(a, 32).unwrap(), a);
        assert_eq!(heap.free_ranges(), vec![(32, 4096 - 32)]);
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn failed_realloc_leaves_the_block_unchanged() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 128).unwrap();
        let a = heap.malloc(32).unwrap();
        let _blocker = heap.malloc(16).unwrap();
        fill(a, 32, 5);
        let free_before = heap.free_ranges();
        assert_eq!(heap.realloc(a, 200), Err(Error::HeapExhausted));
        assert_eq!(heap.free_ranges(), free_before);
        assert!(holds(a, 32, 5));
        // Still live with its old length: freeing it restores [0, 32).
        heap.free(a).unwrap();
        assert_eq!(heap.free_ranges()[0], (0, 32));
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn align_honors_the_alignment_and_keeps_the_padding_free() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 64 * 1024).unwrap();
        // Before the bootstrap agreement only HEAP_ALIGNMENT is common.
        assert_eq!(heap.align(32, 8), Err(Error::HeapExhausted));
        assert!(matches!(heap.align(0, 8), Err(Error::Usage(_))));
        assert!(matches!(heap.align(48, 8), Err(Error::Usage(_))));
        // Alignments below 16 are raised to 16.
        let small = heap.align(4, 8).unwrap();
        assert_eq!(small.0 % HEAP_ALIGNMENT, 0);
        heap.agree_base_congruence([heap.local_base()]);
        for alignment in [32usize, 256, 4096] {
            let p = heap.align(alignment, 100).unwrap();
            assert_eq!(p.0 % alignment, 0, "alignment {alignment}");
        }
        // Padding: on a fresh heap, a lead block whose end is NOT 4096-
        // aligned forces padding before the aligned block, and that padding
        // stays allocatable.
        let mut fresh = SymHeap::with_size(&transport, 64 * 1024).unwrap();
        fresh.agree_base_congruence([fresh.local_base()]);
        let base = fresh.local_base() as usize;
        let lead_len = if (base + 16) % 4096 == 0 { 32 } else { 16 };
        let _lead = fresh.malloc(lead_len).unwrap();
        let aligned = fresh.align(4096, 100).unwrap();
        let aligned_off = aligned.0 - base;
        assert_eq!(aligned.0 % 4096, 0);
        assert!(aligned_off > lead_len && aligned_off <= lead_len + 4096);
        assert_eq!(fresh.free_ranges()[0], (lead_len, aligned_off - lead_len));
        assert_eq!(fresh.malloc(16).unwrap().0 - base, lead_len);
    }

    /// The determinism contract, locally: two heaps with DIFFERENT bases
    /// (two registrations on one context), agreed on the same congruence,
    /// return identical offsets — and identical exhaustion — for one call
    /// sequence. The DVM twin `dvm_allocator_offsets_are_identical_on_every_pe`
    /// checks the same across real PEs.
    #[cfg(feature = "ucx")]
    #[test]
    fn identical_call_sequences_yield_identical_offsets_on_distinct_bases() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut one = SymHeap::with_size(&transport, 64 * 1024).unwrap();
        let mut two = SymHeap::with_size(&transport, 64 * 1024).unwrap();
        assert_ne!(one.local_base(), two.local_base());
        let bases = [one.local_base(), two.local_base()];
        one.agree_base_congruence(bases);
        two.agree_base_congruence(bases);
        assert_eq!(one.base_congruence, two.base_congruence);
        let alignment = one.base_congruence.min(4096);
        let trace = |heap: &mut SymHeap| -> Vec<Result<usize>> {
            let base = heap.local_base() as usize;
            let off = |r: Result<SymPtr>| r.map(|p| p.0 - base);
            let mut out = Vec::new();
            let a = heap.malloc(40).unwrap();
            let b = heap.malloc(24).unwrap();
            out.push(Ok(a.0 - base));
            out.push(Ok(b.0 - base));
            let a = heap.realloc(a, 300).unwrap(); // moves (b follows a)
            out.push(Ok(a.0 - base));
            let c = heap.align(alignment, 72).unwrap();
            out.push(Ok(c.0 - base));
            let b = heap.realloc(b, 8).unwrap(); // shrinks in place
            out.push(Ok(b.0 - base));
            heap.free(c).unwrap();
            let d = heap.malloc(16).unwrap();
            out.push(Ok(d.0 - base));
            out.push(off(heap.realloc(d, 48))); // grows in place or moves
            out.push(off(heap.malloc(64 * 1024)));
            out.push(off(heap.align(alignment, 64 * 1024)));
            out.push(off(heap.malloc(1000)));
            out
        };
        let first = trace(&mut one);
        assert_eq!(first, trace(&mut two));
        assert!(first.contains(&Err(Error::HeapExhausted)));
    }

    /// Run under a PMIx DVM, one test per launch, e.g.
    /// `prterun -np 3 <test binary> --ignored --nocapture
    /// symheap::tests::dvm_allocator_offsets_are_identical_on_every_pe`.
    ///
    /// Every PE runs one malloc/align/realloc(move, shrink, grow)/free
    /// sequence plus two exhausting requests through the core allocator,
    /// records each result as a heap OFFSET (or an exhaustion marker),
    /// then reads every peer's record over RMA and asserts it equals its
    /// own. Asserts the determinism contract across real PEs (distinct
    /// heap bases); it does not exercise the C barrier (the C API's
    /// `realloc_align.c` smoke example does).
    #[test]
    #[ignore = "requires a PMIx DVM"]
    fn dvm_allocator_offsets_are_identical_on_every_pe() {
        const EXHAUSTED: u64 = u64::MAX;
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let base = heap_base().expect("heap base");
        let capacity = heap_capacity().expect("heap capacity");
        let off = |r: Result<SymPtr>| match r {
            Ok(p) => p.offset_from(base).expect("offset") as u64,
            Err(Error::HeapExhausted) => EXHAUSTED,
            Err(error) => panic!("unexpected allocator error: {error}"),
        };
        const SLOTS: usize = 12;
        let table = malloc(SLOTS * 8).expect("record table");
        let mut record = vec![off(Ok(table))];
        let a = malloc(40).unwrap();
        let b = malloc(24).unwrap();
        record.extend([off(Ok(a)), off(Ok(b))]);
        let a = realloc(a, 300).unwrap();
        record.push(off(Ok(a)));
        let c = align(4096, 72);
        record.push(off(c.clone()));
        let b = realloc(b, 8).unwrap();
        record.push(off(Ok(b)));
        if let Ok(c) = c {
            free(c).unwrap();
        }
        let d = malloc(16).unwrap();
        record.push(off(Ok(d)));
        let d = realloc(d, 48).unwrap();
        record.push(off(Ok(d)));
        record.push(off(malloc(capacity)));
        record.push(off(realloc(a, capacity)));
        record.push(off(align(256, 1000)));
        record.push(n as u64);
        assert_eq!(record.len(), SLOTS);
        let local = malloc_local_ptr(table).expect("local table") as *mut u64;
        for (i, value) in record.iter().enumerate() {
            // SAFETY: `table` is a live SLOTS*8-byte allocation, 16-aligned.
            unsafe { local.add(i).write(*value) }
        }
        crate::init::barrier_all_oob().expect("barrier");
        let table_offset = table.offset_from(base).unwrap();
        for peer in (0..n).filter(|&peer| peer != me) {
            let mut bytes = vec![0u8; SLOTS * 8];
            crate::rma::getmem_into(peer, table_offset, &mut bytes).expect("getmem");
            let theirs: Vec<u64> = bytes
                .chunks_exact(8)
                .map(|chunk| u64::from_ne_bytes(chunk.try_into().unwrap()))
                .collect();
            assert_eq!(theirs, record, "PE {me} vs PE {peer}");
        }
        println!("PE {me}/{n}: {SLOTS} allocator results identical on every PE: {record:x?}");
        crate::init::barrier_all_oob().expect("barrier");
        crate::init::finalize().expect("finalize");
    }
}

#[cfg(test)]
mod legacy_tests {
    use super::SymPtr;
    #[test]
    fn symmetric_peers_compute_consistent_remote_addresses() {
        let a = SymPtr(0x2234);
        let b = SymPtr(0xa234);
        assert_eq!(a.to_remote_addr(0x1000, 0x9000).unwrap(), 0xa234);
        assert_eq!(b.to_remote_addr(0x9000, 0x1000).unwrap(), 0x2234);
    }
}
