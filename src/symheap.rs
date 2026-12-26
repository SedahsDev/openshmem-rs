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
//! job-wide call sequence**: the offset each `malloc`, `malloc_slice`,
//! `align` and `realloc` returns (relative to this PE's heap base), and
//! whether it fails with [`Error::HeapExhausted`], depend only on
//!
//! 1. the heap capacity — identical on every PE, published and checked by
//!    [`crate::bootstrap::handshake`];
//! 2. the heap's base alignment [`base_alignment_for`]`(capacity)` — a
//!    function of input 1 alone, so identical on every PE (and on every
//!    launch);
//! 3. the sequence of allocation calls and their arguments.
//!
//! Every backend places the heap base at a multiple of the base alignment
//! (the private heap trims an over-mapped reservation to an aligned base,
//! the UCX-allocated heap offsets into an over-allocated segment; see
//! [`PrivateRegion`] and [`SymHeap::with_reserve`]), so every PE's base is
//! congruent modulo it regardless of where ASLR or the allocator put the
//! mapping. [`SymHeap::align`] therefore honors every power-of-two
//! alignment up to the base alignment and refuses every larger one, on
//! every PE alike (#101). [`SymHeap::agree_base_congruence`] verifies the
//! published bases against that guarantee at init; it never widens the
//! limit past the base alignment, since a wider congruence that ASLR
//! happens to produce would make the outcome launch-dependent.
//!
//! Nothing else enters a placement decision: the free list is a sorted
//! vector of offset ranges, placement is first-fit by ascending offset,
//! and no address-, time- or thread-dependent state is consulted (the
//! local base enters only modulo an alignment that is at most the base
//! alignment, which every PE's base is a multiple of). Consequently the
//! returned offsets — and NULL-on-exhaustion in the C API — are identical
//! on every PE without any extra communication. Errors that are NOT a
//! function of that sequence (a poisoned lock, a pointer this heap never
//! returned) are never folded into [`Error::HeapExhausted`]; the C API
//! treats them as fatal rather than returning a local-only NULL.

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::slice::SliceIndex;
use std::sync::Arc;

use crate::{
    addr::SymAddr,
    error::{Error, Result},
    transport::{Backend, HeapSegment, Transport},
};

/// The symmetric heap size when neither name of
/// [`crate::env::SYMMETRIC_SIZE`] (`SHMEM_SYMMETRIC_SIZE`, or its
/// deprecated `SMA_SYMMETRIC_SIZE`) is set: 64 MiB.
pub const DEFAULT_HEAP_SIZE: usize = 64 * 1024 * 1024;

/// The largest accepted heap-size value: the largest multiple of
/// [`HEAP_ALIGNMENT`] that leaves room, below `isize::MAX` (the largest
/// allocation Rust can describe; a private heap is one mapping that a
/// slice spans), for the library's internal block of up to
/// [`MAX_INTERNAL_RESERVE`] bytes that [`crate::init::init`] registers
/// right past the user capacity (#94: before, this was `isize::MAX`
/// rounded down, and that value failed every init with "symmetric heap
/// size overflow" because capacity + reserve overflowed). A larger value
/// is reported as an overflow of the variable, not truncated. A value
/// that is accepted can still be more than the host can map; that fails
/// at heap registration (see the heap-size variable in the C API README).
pub const MAX_SYMMETRIC_SIZE: usize =
    ((isize::MAX as usize) - MAX_INTERNAL_RESERVE) & !(HEAP_ALIGNMENT - 1);

/// The most internal-state bytes [`SymHeap::with_reserve`] registers past
/// the user capacity: 16 TiB, above the native barrier and collective
/// block for a job of `u32::MAX` PEs (PMIx ranks are 32-bit): 1048 bytes
/// per PE, just under 4.1 TiB in all (pinned by a unit test in
/// `crate::symheap`). Reserving this much headroom below `isize::MAX` is
/// what lets [`MAX_SYMMETRIC_SIZE`] be a value init can actually use.
pub(crate) const MAX_INTERNAL_RESERVE: usize = 1 << 44;

/// The heap's 16-byte allocation alignment: `shmem_malloc` must return
/// memory "suitably aligned for any use" (1.3 `shmem_malloc`), i.e.
/// `alignof(max_align_t)` — 16 on x86_64 (`long double`) and aarch64
/// (pub(crate) so the backends' registration paths enforce the same
/// minimum size). Every heap base is a multiple of the much larger
/// [`base_alignment_for`] value, which is itself a multiple of this.
pub(crate) const HEAP_ALIGNMENT: usize = 16;

/// The cap on a heap's base alignment ([`base_alignment_for`]): 1 GiB,
/// the largest huge-page size of x86_64 and of aarch64 with 4 KiB pages,
/// so the base of a heap larger than 512 MiB suits every huge-page size
/// there.
///
/// `shmem_align` (1.3 §shmem_align) honors every power-of-two alignment
/// up to the heap's base alignment, so never more than this; a larger
/// alignment returns NULL on every PE.
pub const MAX_BASE_ALIGNMENT: usize = 1 << 30;

/// The alignment of the symmetric heap's base on every PE, for a heap of
/// `capacity` allocatable bytes: `capacity` rounded up to a power of two,
/// clamped to `[HEAP_ALIGNMENT, MAX_BASE_ALIGNMENT]`.
///
/// A function of the capacity alone, which the bootstrap checks is
/// identical on every PE, so the limit it puts on [`SymHeap::align`] is
/// the same on every PE and on every launch. Honoring an alignment above
/// the capacity rounded up to a power of two could only ever place a
/// block at offset 0 (a heap shorter than the alignment holds at most one
/// aligned address), so bounding the base alignment by the capacity keeps
/// the over-allocation of the UCX-allocated heap mode, which costs this
/// many extra bytes of segment (see [`SymHeap::with_reserve`]),
/// proportional to the heap.
pub fn base_alignment_for(capacity: usize) -> usize {
    capacity
        .checked_next_power_of_two()
        .unwrap_or(MAX_BASE_ALIGNMENT)
        .clamp(HEAP_ALIGNMENT, MAX_BASE_ALIGNMENT)
}

/// The first `alignment`-aligned address `base` inside the span
/// `[start, start + span)` such that `[base, base + len)` still fits in
/// the span, or `None` when no such address exists (or the arithmetic
/// overflows). `alignment` must be a power of two.
///
/// The trim rule of the over-map-and-trim placement: a span of
/// `len + alignment` bytes at any `start` always fits one (the padding
/// before `base` is at most `alignment - 1` bytes).
pub(crate) fn aligned_base_within(
    start: usize,
    span: usize,
    len: usize,
    alignment: usize,
) -> Option<usize> {
    debug_assert!(alignment.is_power_of_two());
    let base = start.checked_next_multiple_of(alignment)?;
    let end = start.checked_add(span)?;
    (base.checked_add(len)? <= end).then_some(base)
}

/// The host page size (`sysconf(_SC_PAGESIZE)`), a power of two.
fn page_size() -> Result<usize> {
    // SAFETY: sysconf has no memory-safety preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(page)
        .ok()
        .filter(|page| page.is_power_of_two())
        .ok_or(Error::Internal(
            "sysconf(_SC_PAGESIZE) returned an invalid page size",
        ))
}

/// A private, zero-filled anonymous mapping whose base is a multiple of a
/// requested power-of-two alignment: the backing of the private heap mode
/// ([`AllocMode::Private`]), which each backend registers in place.
///
/// Built by over-mapping and trimming (#101): reserve `len + alignment`
/// bytes of address space with `PROT_NONE` (an inaccessible mapping is not
/// charged against the commit limit and has no pages), unmap the
/// misaligned lead and the tail past `len`, then make the kept, aligned
/// `[base, base + len)` readable and writable. What remains costs exactly
/// `len` bytes (the size rounded up to the page size), as a `Vec` of the
/// same size would; unlike a `Vec`, the pages are zero-filled on first
/// touch instead of written at creation.
pub(crate) struct PrivateRegion {
    base: std::ptr::NonNull<u8>,
    len: usize,
}

impl PrivateRegion {
    /// Map at least `size` bytes at a multiple of `alignment` (a power of
    /// two; values below the page size are raised to it).
    ///
    /// A failed reservation or commit (address space or memory the host
    /// cannot supply, typically an oversized `SHMEM_SYMMETRIC_SIZE`) is
    /// [`Error::Usage`].
    pub(crate) fn map(size: usize, alignment: usize) -> Result<Self> {
        if !alignment.is_power_of_two() {
            return Err(Error::Internal(
                "symmetric heap base alignment is not a power of two",
            ));
        }
        let page = page_size()?;
        let overflow = Error::Usage("symmetric heap size overflow");
        let len = size
            .max(1)
            .checked_next_multiple_of(page)
            .ok_or(overflow.clone())?;
        let alignment = alignment.max(page);
        let span = len.checked_add(alignment).ok_or(overflow)?;
        // SAFETY: a new anonymous mapping at a kernel-chosen address (null
        // hint, no MAP_FIXED) cannot alias or replace any existing memory.
        let start = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                span,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if start == libc::MAP_FAILED {
            return Err(Error::Usage(
                "could not reserve address space for the symmetric heap",
            ));
        }
        let start = start as usize;
        // `start` is page-aligned and `alignment` a page multiple, so the
        // base, the lead and the tail are all page-aligned.
        let base = aligned_base_within(start, span, len, alignment)
            .expect("a span of len + alignment bytes holds an aligned len-byte range");
        let (lead, tail) = (base - start, start + span - (base + len));
        // SAFETY (all three calls below): every range lies inside the
        // reservation made above, which nothing else references yet; on
        // failure exactly the part this function still owns is unmapped.
        // Trimming a prefix or a suffix never splits a mapping, so the
        // munmap calls cannot hit the map-count limit in practice.
        if lead > 0 && unsafe { libc::munmap(start as *mut libc::c_void, lead) } != 0 {
            unsafe { libc::munmap(start as *mut libc::c_void, span) };
            return Err(Error::Internal(
                "munmap of the heap reservation lead failed",
            ));
        }
        if tail > 0 && unsafe { libc::munmap((base + len) as *mut libc::c_void, tail) } != 0 {
            unsafe { libc::munmap(base as *mut libc::c_void, len + tail) };
            return Err(Error::Internal(
                "munmap of the heap reservation tail failed",
            ));
        }
        if unsafe {
            libc::mprotect(
                base as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        } != 0
        {
            unsafe { libc::munmap(base as *mut libc::c_void, len) };
            return Err(Error::Usage(
                "could not commit memory for the symmetric heap",
            ));
        }
        Ok(Self {
            base: std::ptr::NonNull::new(base as *mut u8)
                .ok_or(Error::Internal("mmap returned a null heap base"))?,
            len,
        })
    }

    /// The region's first byte: a multiple of the requested alignment.
    pub(crate) fn base(&self) -> *mut u8 {
        self.base.as_ptr()
    }
}

impl Drop for PrivateRegion {
    fn drop(&mut self) {
        // SAFETY: `[base, base + len)` is the mapping `map` created, owned
        // by this value alone. The backends declare their registration
        // before the region, so it is deregistered before this unmaps it.
        unsafe { libc::munmap(self.base.as_ptr().cast(), self.len) };
    }
}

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
    /// `SHMEM_SYMMETRIC_SIZE` ([`crate::env::SYMMETRIC_SIZE`]'s name).
    Shmem,
    /// The deprecated `SMA_SYMMETRIC_SIZE`, because
    /// `SHMEM_SYMMETRIC_SIZE` was unset.
    Sma,
    /// Neither name was set: [`DEFAULT_HEAP_SIZE`].
    Default,
}

impl SizeSource {
    /// The variable name (or `"default"`), for diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            SizeSource::Shmem => crate::env::SYMMETRIC_SIZE.name,
            SizeSource::Sma => crate::env::SYMMETRIC_SIZE.deprecated,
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
    /// The size comes from [`crate::env::SYMMETRIC_SIZE`], whose
    /// precedence rule is [`crate::env::SpecVar::select`] (the one shared
    /// by all four OpenSHMEM variables): `SHMEM_SYMMETRIC_SIZE` when it is
    /// set, else the deprecated `SMA_SYMMETRIC_SIZE`, else
    /// [`DEFAULT_HEAP_SIZE`]. The ignored `SMA_` value is not parsed. An
    /// invalid, overflowing, or non-UTF-8 value of the variable in effect
    /// is an [`Error::Usage`] naming that variable — never a fallback to
    /// the other name or to the default.
    pub fn from_env() -> Result<Self> {
        let var = crate::env::SYMMETRIC_SIZE;
        Self::from_values(
            std::env::var_os(var.name).as_deref(),
            std::env::var_os(var.deprecated).as_deref(),
            AllocMode::from_env()?,
        )
    }

    /// [`Self::from_env`] over explicit values (`None` = unset), so the
    /// error rules are testable without mutating the process environment.
    pub fn from_values(
        shmem: Option<&std::ffi::OsStr>,
        sma: Option<&std::ffi::OsStr>,
        mode: AllocMode,
    ) -> Result<Self> {
        use crate::env::{Setting, Spelling};
        let (size, size_source) = match crate::env::SYMMETRIC_SIZE.select(shmem, sma) {
            Some(Setting {
                value,
                spelling: Spelling::Shmem,
                ..
            }) => (
                Self::size_value(
                    value,
                    "SHMEM_SYMMETRIC_SIZE is not valid UTF-8",
                    "SHMEM_SYMMETRIC_SIZE is not a non-negative integer byte count \
                     (optional K/M/G suffix)",
                    "SHMEM_SYMMETRIC_SIZE overflows the largest symmetric heap size",
                )?,
                SizeSource::Shmem,
            ),
            Some(Setting {
                value,
                spelling: Spelling::Sma,
                ..
            }) => (
                Self::size_value(
                    value,
                    "SMA_SYMMETRIC_SIZE is not valid UTF-8",
                    "SMA_SYMMETRIC_SIZE is not a non-negative integer byte count \
                     (optional K/M/G suffix)",
                    "SMA_SYMMETRIC_SIZE overflows the largest symmetric heap size",
                )?,
                SizeSource::Sma,
            ),
            None => (DEFAULT_HEAP_SIZE, SizeSource::Default),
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

/// The byte geometry of a heap of `size` requested bytes plus `reserve`
/// internal bytes ([`heap_geometry`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeapGeometry {
    /// The user-visible capacity: `size` rounded up to [`HEAP_ALIGNMENT`].
    pub(crate) capacity: usize,
    /// The internal reserve rounded up to [`HEAP_ALIGNMENT`].
    pub(crate) reserved: usize,
    /// `capacity + reserved`: what the backend registers.
    pub(crate) registered: usize,
}

/// The geometry [`SymHeap::with_reserve`] registers, or the error it
/// reports, before any backend call.
///
/// A `size` below [`HEAP_ALIGNMENT`] is "too small"; one above
/// [`MAX_SYMMETRIC_SIZE`] is an overflow (the parser never produces one).
/// A `reserve` above [`MAX_INTERNAL_RESERVE`] is [`Error::Internal`]: the
/// headroom between [`MAX_SYMMETRIC_SIZE`] and `isize::MAX` is sized for
/// the largest internal block init can ask for, so every capacity the
/// size variables accept plus every reserve init asks for fits in
/// `isize::MAX` (#94).
pub(crate) fn heap_geometry(size: usize, reserve: usize) -> Result<HeapGeometry> {
    if size < HEAP_ALIGNMENT {
        return Err(Error::Usage("symmetric heap is too small"));
    }
    if size > MAX_SYMMETRIC_SIZE {
        return Err(Error::Usage("symmetric heap size overflow"));
    }
    if reserve > MAX_INTERNAL_RESERVE {
        return Err(Error::Internal(
            "the library's internal symmetric block exceeds its reserved headroom",
        ));
    }
    // Neither rounding can overflow: both values are bounded above, far
    // below usize::MAX.
    let capacity = size.next_multiple_of(HEAP_ALIGNMENT);
    let reserved = reserve.next_multiple_of(HEAP_ALIGNMENT);
    let registered = capacity + reserved;
    debug_assert!(registered <= isize::MAX as usize);
    Ok(HeapGeometry {
        capacity,
        reserved,
        registered,
    })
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
    /// User-visible capacity in bytes: what the allocator hands out
    /// (identical on every PE; published and validated by the bootstrap
    /// exchange). The backend registers [`Self::reserved`] more bytes past
    /// it for library-internal state.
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
    /// [`base_alignment_for`]`(capacity)`: every PE's heap base is a
    /// multiple of it (the backends place it so).
    base_alignment: usize,
    /// The largest alignment [`Self::align`] honors: [`HEAP_ALIGNMENT`]
    /// until [`Self::agree_base_congruence`] has checked every PE's base,
    /// [`Self::base_alignment`] after. Alignments up to this value yield
    /// the same offset on every PE.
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
// assertion for the crate's threading contract (FUNNELED: only the
// init thread may call the library; SERIALIZED: another thread may
// call when the first is outside, not concurrently), not a license
// for concurrent heap access.
unsafe impl Send for SymHeap {}

impl SymHeap {
    /// Create, register, and pack a heap using the transport backend.
    ///
    /// The size and allocation mode come from the environment
    /// ([`HeapConfig::from_env`]: `SHMEM_SYMMETRIC_SIZE`, its deprecated
    /// alias `SMA_SYMMETRIC_SIZE`, or the 64 MiB default; and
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
    /// check. The heap base is a multiple of
    /// [`base_alignment_for`]`(capacity)` (see [`Self::with_reserve`]).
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
    /// keeps exactly the size the heap-size variable requested.
    ///
    /// The backend places the base at a multiple of
    /// [`base_alignment_for`]`(capacity)` — the capacity, not the
    /// registered length, so the reserve never changes the alignment
    /// limit the user sees: the private heap trims an over-mapped
    /// reservation ([`PrivateRegion`]); the UCX-allocated heap asks UCX for
    /// `base alignment` more bytes than it registers and starts the heap
    /// at the first aligned address of the segment (UCX picks the
    /// segment's address, so the padding is the cost of this mode). A base
    /// that is not a multiple of it is [`Error::Internal`].
    #[allow(private_bounds)]
    pub(crate) fn with_reserve(
        transport: &Backend,
        size: usize,
        mode: AllocMode,
        reserve: usize,
    ) -> Result<Self> {
        let HeapGeometry {
            capacity,
            reserved,
            registered,
        } = heap_geometry(size, reserve)?;
        let base_alignment = base_alignment_for(capacity);
        let segment = transport.register_heap(registered, mode, base_alignment)?;
        if segment.local_base() % base_alignment as u64 != 0 {
            return Err(Error::Internal(
                "the backend placed the symmetric heap base off its base alignment",
            ));
        }
        Ok(Self {
            local_base: segment.local_base(),
            capacity,
            alloc_mode: mode,
            free: vec![Block {
                start: 0,
                len: capacity,
            }],
            allocations: BTreeMap::new(),
            base_alignment,
            // Conservative until the bootstrap reports every PE's base.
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

    /// Check every PE's heap base (this PE's included), as published in
    /// the bootstrap exchange, against the base alignment, and enable
    /// [`Self::align`] up to it.
    ///
    /// [`Self::align`] can return one common OFFSET on every PE only for
    /// an alignment modulo which every heap base is congruent: then
    /// `base + offset` is aligned on one PE exactly when it is aligned on
    /// all of them (no common offset exists otherwise, so no offset scan
    /// can do better). Every backend places the base at a multiple of
    /// [`Self::base_alignment`], so the bases are congruent modulo it;
    /// the limit is capped there even when the bases happen to agree on
    /// more (always, in a single-PE job), so that it does not depend on
    /// where the kernel mapped them. The limit is the smaller of the two,
    /// so a base off the base alignment (which [`Self::with_reserve`]
    /// already refuses on the PE that owns it) could only lower it, never
    /// break offset symmetry: every PE reads the same set of bases.
    /// [`crate::init::init`] calls this once after the handshake, before
    /// any allocation; until then the limit is the conservative
    /// [`HEAP_ALIGNMENT`].
    pub(crate) fn agree_base_congruence<I>(&mut self, bases: I)
    where
        I: IntoIterator<Item = u64>,
    {
        self.base_congruence = base_congruence(self.local_base, bases).min(self.base_alignment);
    }

    /// The alignment every PE's heap base is a multiple of:
    /// [`base_alignment_for`]`(`[`Self::capacity`]`)`.
    pub fn base_alignment(&self) -> usize {
        self.base_alignment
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
    /// satisfies every smaller power of two). Every alignment up to
    /// [`Self::base_alignment`] is honored whenever a free range fits the
    /// padded block; an alignment above it fails with
    /// [`Error::HeapExhausted`], on every PE alike and on every launch,
    /// because the base alignment is a function of the capacity (and
    /// before [`Self::agree_base_congruence`] has run, so does every
    /// alignment above [`HEAP_ALIGNMENT`]). Leading padding stays on the
    /// free list.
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
        // allocated. The C API barriers on entry before calling this
        // (1.4 §shmem_malloc: a moving realloc barriers before the copy),
        // so a default-context put to the old block has completed. A
        // remote write into the old block during the copy — another
        // context, or a PE that is not in this realloc — is a program
        // error.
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
    /// The user-visible capacity in bytes (the requested size rounded up
    /// to the 16-byte [`HEAP_ALIGNMENT`]), identical on every PE: the bytes
    /// the allocator can hand out. The backend registration is larger by
    /// the internal reserve ([`Self::with_reserve`]), which this excludes.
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

/// Opt-in bound for [`SymSlice`].
///
/// # Safety
///
/// Every bit pattern of `size_of::<T>()` bytes must be a valid `T`: `T`
/// has no padding and no niche, so any byte string of that length can be
/// viewed as `&T`/`&mut T` (and a slice of them as `&[T]`/`&mut [T]`).
///
/// `SymSlice` returns a block whose bytes are whatever it last held — zero
/// on a fresh private page, stale after a `free`/reuse — and hands out
/// `&[T]`/`&mut [T]` and the byte views over it, so safe code must not be
/// able to create such a reference for a type with invalid bit patterns.
/// Implement this only for types where the invariant holds: the ten
/// `rma::Pod` scalars, and crate-internal types like over-aligned
/// `repr(align)` structs that hold nothing but such scalars. Do not
/// implement it for `bool`, `char`, `NonZero*`, references, or enums with
/// niches: those have restricted bit patterns, so arbitrary bytes would
/// not be valid `T`.
///
/// This is an `unsafe` trait so the opt-in is explicit: a downstream type
/// implements it only after checking that its layout has no padding and no
/// niche.
pub unsafe trait UnsafeValidSliceElem: Sized {}

macro_rules! impl_unsafe_valid_slice_elem {
    ($($ty:ty),* $(,)?) => {
        $(
            unsafe impl UnsafeValidSliceElem for $ty {}
        )*
    };
}

impl_unsafe_valid_slice_elem!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64,);

/// A typed view of a symmetric-heap allocation that owns it.
///
/// Allocate with the free [`malloc_slice`] (crate-internal
/// `SymHeap::malloc_slice` serves a local heap); the memory is uninitialized
/// when the slice is returned, so initialize every element before reading
/// it (through `DerefMut`, or by [`crate::rma::put`]ting a local buffer
/// into it). The slice keeps the allocation alive and returns it to the
/// heap's free list when dropped, so the block is reusable; the heap
/// segment itself is registered until [`crate::init::finalize`] (there is no
/// per-allocation unmap, and `finalize` reclaims the mapping).
///
/// `T` must implement [`UnsafeValidSliceElem`]: the block's bytes are
/// whatever it last held — zero on a fresh private page, stale after a
/// `free`/reuse — and a `&[T]`/`&mut [T]` over them is sound only when
/// every bit pattern of `size_of::<T>()` bytes is a valid `T`. The bound is
/// what makes the deref and byte constructors safe; it is not implied by
/// `T: Copy` or by `T: 'static`.
///
/// Symmetric allocations have the same offset on every PE, so
/// [`Self::sym_addr`] and [`Self::sym_addr_at`] name this PE's bytes and the
/// peer's bytes at the same offset: [`crate::rma::put`]/[`crate::rma::get`]
/// and the atomic families can target the slice, or one element of it,
/// without the caller touching a transport.
///
/// The slice is not a `Vec` and does not run element destructors; `T` is
/// typically one of the `rma::Pod` scalars (or an over-aligned type you
/// impl the trait for).
pub struct SymSlice<T: UnsafeValidSliceElem> {
    /// Byte offset of the first element from the symmetric heap base.
    offset: usize,
    /// Number of elements (and the allocation length in elements).
    len: usize,
    /// The allocation itself; `Drop` returns it to the heap.
    ptr: SymPtr,
    /// Every request that uses this memory holds a clone. They borrow the
    /// slice, so if `Drop` finds one, its request was leaked.
    users: Users,
    /// Tracks `T` for drop check and variance. `PhantomData<T>` is
    /// covariant, which is what an owned buffer wants (same as `Vec<T>`);
    /// the slice is invariant only through the `T` in its API, not through
    /// this field.
    _element: PhantomData<T>,
}

impl<T: UnsafeValidSliceElem> SymSlice<T> {
    /// The byte offset of the first element from the symmetric heap base.
    ///
    /// Identical on every PE (symmetric allocation); pass it to
    /// [`crate::addr::SymAddr::heap`] to build a symmetric address.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The symmetric address of the first element.
    ///
    /// The same address denotes the same offset on every PE, so it can be
    /// passed directly to any `rma`/`lock` routine taking
    /// `impl Into<SymAddr>`.
    pub fn sym_addr(&self) -> SymAddr {
        SymAddr::heap(self.offset)
    }

    /// The symmetric address of element `index`.
    ///
    /// Panics if `index >= self.len()`, like slice indexing.
    pub fn sym_addr_at(&self, index: usize) -> SymAddr {
        assert!(
            index < self.len,
            "symmetric slice index {index} out of range for len {}",
            self.len
        );
        SymAddr::heap(self.offset + index * std::mem::size_of::<T>())
    }

    /// The process-local address of the first element.
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_addr() as *const T
    }

    /// The process-local address of the first element for writes.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_addr() as *mut T
    }

    /// The allocation as bytes, for `rma::putmem`/`getmem`.
    ///
    /// The bytes are whatever the block last held — zero on a fresh private
    /// page, stale after a `free`/reuse — so treat them as raw data, not as
    /// initialized `T` values; the `T` view is sound only through the
    /// [`UnsafeValidSliceElem`] bound.
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: the allocation is `len * size_of::<T>()` bytes and is
        // owned by this slice until drop; `u8` is valid for every bit
        // pattern, so the byte slice is sound over whatever the block last
        // held. The bound on `T` is what makes the same block viewable as
        // `[T]` through `Deref`/`DerefMut`; this byte view alone does not
        // require the elements to be initialized.
        unsafe {
            std::slice::from_raw_parts(
                self.ptr.as_addr() as *const u8,
                self.len * std::mem::size_of::<T>(),
            )
        }
    }

    /// The allocation as mutable bytes, for `rma::getmem`.
    ///
    /// Same byte semantics as [`Self::as_bytes`]; the mutable borrow keeps
    /// the allocation exclusively owned for its duration.
    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        // SAFETY: as in [`Self::as_bytes`], with a unique mutable borrow for
        // the duration of the returned slice.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.ptr.as_addr() as *mut u8,
                self.len * std::mem::size_of::<T>(),
            )
        }
    }
}

impl<T: UnsafeValidSliceElem> Deref for SymSlice<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: `self.ptr` is a live allocation of `self.len` elements,
        // owned by this slice until drop. The bytes are whatever the block
        // last held (zero on a fresh private page, stale after a `free`/
        // reuse), but `UnsafeValidSliceElem for T` guarantees every bit
        // pattern of `size_of::<T>()` bytes is a valid `T`, so the `&[T]`
        // is sound. The borrow keeps the allocation alive.
        unsafe { std::slice::from_raw_parts(self.ptr.as_addr() as *const T, self.len) }
    }
}

impl<T: UnsafeValidSliceElem> DerefMut for SymSlice<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in [`Deref::deref`], with a unique mutable borrow for
        // the duration of the returned slice.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_addr() as *mut T, self.len) }
    }
}

impl<T: UnsafeValidSliceElem> SymSlice<T> {
    /// Borrow the elements in `range` as symmetric memory. Panics if the range
    /// is out of bounds, like slice indexing.
    pub fn sym(&self, range: impl SliceIndex<[T], Output = [T]>) -> SymRef<'_, T> {
        SymRef {
            values: &self[range],
            users: &self.users,
        }
    }

    /// Mutably borrow the elements in `range` as symmetric memory. Panics if
    /// the range is out of bounds, like slice indexing.
    pub fn sym_mut(&mut self, range: impl SliceIndex<[T], Output = [T]>) -> SymMut<'_, T> {
        let Self {
            ptr, len, users, ..
        } = self;
        // SAFETY: as `deref_mut`, whose borrow would also cover `users`.
        let values = unsafe { std::slice::from_raw_parts_mut(ptr.as_addr() as *mut T, *len) };
        SymMut {
            values: &mut values[range],
            users,
        }
    }
}

/// Counts the requests that use a [`SymSlice`], as clones of one `Arc`.
pub(crate) type Users = Arc<()>;

/// A borrowed part of a [`SymSlice`].
///
/// Operations that may outlive a call take this instead of `&[T]`. While an
/// operation can still use symmetric memory, that memory stays mapped and is not
/// allocated again, even if the request is leaked. So the transport can work on
/// it without a copy.
///
/// Get one with [`SymSlice::sym`], or pass `&SymSlice` for all of it.
#[derive(Debug)]
pub struct SymRef<'a, T> {
    pub(crate) values: &'a [T],
    pub(crate) users: &'a Users,
}

/// A mutably borrowed part of a [`SymSlice`], see [`SymRef`].
///
/// Get one with [`SymSlice::sym_mut`], or pass `&mut SymSlice` for all of it.
#[derive(Debug)]
pub struct SymMut<'a, T> {
    pub(crate) values: &'a mut [T],
    pub(crate) users: &'a Users,
}

impl<T> Clone for SymRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SymRef<'_, T> {}

impl<'a, T> SymMut<'a, T> {
    /// Split into the elements before `mid` and the rest, for example to post
    /// several gets into one allocation. Panics if `mid` is out of bounds.
    pub fn split_at_mut(self, mid: usize) -> (SymMut<'a, T>, SymMut<'a, T>) {
        let users = self.users;
        let (head, tail) = self.values.split_at_mut(mid);
        let part = |values| SymMut { values, users };
        (part(head), part(tail))
    }
}

impl<T> Deref for SymRef<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.values
    }
}

impl<T> Deref for SymMut<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.values
    }
}

impl<T> DerefMut for SymMut<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.values
    }
}

impl<'a, T: UnsafeValidSliceElem> From<&'a SymSlice<T>> for SymRef<'a, T> {
    fn from(slice: &'a SymSlice<T>) -> Self {
        slice.sym(..)
    }
}

impl<'a, T: UnsafeValidSliceElem> From<&'a mut SymSlice<T>> for SymMut<'a, T> {
    fn from(slice: &'a mut SymSlice<T>) -> Self {
        slice.sym_mut(..)
    }
}

impl<T: UnsafeValidSliceElem> Drop for SymSlice<T> {
    fn drop(&mut self) {
        // A leaked request may still use this memory, so do not reuse it.
        if Arc::get_mut(&mut self.users).is_none() {
            return;
        }
        // Best-effort: after `finalize` the library state is gone and the
        // heap segment is reclaimed by the OS; dropping must not panic.
        let _ = free(self.ptr);
    }
}

impl SymHeap {
    /// Allocate `len` consecutive `T` values from this heap and return a
    /// typed slice that owns them (see [`SymSlice`]).
    ///
    /// Crate-internal: the slice's `Drop` frees through the process-global
    /// heap, so public callers use the free [`malloc_slice`], which is
    /// backed by the global heap. A local [`SymHeap`] needs its blocks
    /// freed through that heap explicitly.
    ///
    /// The allocation is `len * size_of::<T>()` bytes, aligned to
    /// `align_of::<T>()` (raised to [`HEAP_ALIGNMENT`] when smaller). `T`
    /// must implement [`UnsafeValidSliceElem`]: the block's bytes are
    /// whatever it last held (zero on a fresh private page, stale after a
    /// `free`/reuse), and the slice derefs to `&[T]`/`&mut [T]` only when
    /// every bit pattern of that many bytes is a valid `T`. It fails with
    /// [`Error::Usage`] for a zero length, a zero-sized element, or a size
    /// that overflows `usize`, and with [`Error::HeapExhausted`] when the
    /// heap cannot hold the bytes or the element alignment exceeds the
    /// heap's base alignment.
    pub(crate) fn malloc_slice<T: UnsafeValidSliceElem>(
        &mut self,
        len: usize,
    ) -> Result<SymSlice<T>> {
        if len == 0 {
            return Err(Error::Usage("symmetric slice length must be nonzero"));
        }
        let element = std::mem::size_of::<T>();
        if element == 0 {
            return Err(Error::Usage(
                "symmetric slice elements must have nonzero size",
            ));
        }
        let bytes = len
            .checked_mul(element)
            .ok_or(Error::Usage("symmetric slice size overflows usize"))?;
        let ptr = self.align(std::mem::align_of::<T>(), bytes)?;
        let offset = ptr.offset_from(self.local_base())?;
        Ok(SymSlice {
            offset,
            len,
            ptr,
            users: Users::default(),
            _element: PhantomData,
        })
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

/// Allocate a typed symmetric slice: `len` consecutive `T` values owned by
/// the returned [`SymSlice`], which frees them when dropped (see
/// [`SymSlice`]).
///
/// Requires [`crate::init::init`] to have completed; returns
/// [`Error::NotInitialized`] before it does. The allocation is
/// `len * size_of::<T>()` bytes, aligned to `align_of::<T>()` (raised to
/// [`HEAP_ALIGNMENT`] when smaller); it fails with [`Error::Usage`] for a
/// zero length, a zero-sized element, or a size that overflows `usize`, and
/// with [`Error::HeapExhausted`] when the heap cannot hold the bytes or the
/// element alignment exceeds the heap's base alignment.
///
/// `T` must implement [`UnsafeValidSliceElem`]: the block's bytes are
/// whatever it last held (zero on a fresh private page, stale after a
/// `free`/reuse), and the returned slice derefs to `&[T]`/`&mut [T]` only
/// when every bit pattern of that many bytes is a valid `T`.
///
/// Applications normally allocate the table once, outside the timed loop,
/// and address it with the slice's symmetric addresses:
///
/// ```no_run
/// use openshmem::rma::atomic_xor;
/// use openshmem::symheap::malloc_slice;
///
/// # openshmem::init::init().expect("init");
/// let table = malloc_slice::<u64>(1024).expect("symmetric table");
/// atomic_xor::<u64>(1, table.sym_addr_at(0), 1).expect("remote atomic xor");
/// # openshmem::init::finalize().expect("finalize");
/// ```
///
/// A type without the bound does not compile, so safe code cannot obtain a
/// `&[bool]`/`&mut [bool]` over bytes holding a non-`bool` bit pattern:
///
/// ```compile_fail
/// use openshmem::symheap::malloc_slice;
///
/// let _slice = malloc_slice::<bool>(1);
/// ```
pub fn malloc_slice<T: UnsafeValidSliceElem>(len: usize) -> Result<SymSlice<T>> {
    crate::init::with_state_mut(|state| state.heap.malloc_slice::<T>(len))
}

/// Return this process's symmetric heap base address, mirroring the base of a
/// `shmem_malloc` region.
///
/// Snapshot read (immutable heap geometry): no lifecycle lock.
pub fn heap_base() -> Result<u64> {
    crate::init::with_hot(|hot| Ok(hot.heap_base))
}

/// Return the user-visible symmetric heap capacity in bytes
/// ([`SymHeap::capacity`]: what the allocator can hand out, excluding the
/// library's internal block registered past it).
///
/// Snapshot read (immutable heap geometry): no lifecycle lock. Together
/// with [`heap_base`] this bounds the address range a symmetric heap
/// pointer may fall in, and it is the bound every [`crate::rma`] routine
/// applies to a raw heap offset.
pub fn heap_capacity() -> Result<usize> {
    crate::init::with_hot(|hot| Ok(hot.heap_capacity))
}

/// Return the alignment every PE's symmetric heap base is a multiple of
/// ([`base_alignment_for`] of [`heap_capacity`]): [`align`] honors every
/// power-of-two alignment up to it and fails with
/// [`Error::HeapExhausted`] above it.
///
/// Snapshot read (immutable heap geometry): no lifecycle lock.
pub fn heap_base_alignment() -> Result<usize> {
    crate::init::with_hot(|hot| Ok(base_alignment_for(hot.heap_capacity)))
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
/// `alignment`, mirroring `shmem_align` (see [`SymHeap::align`]; every
/// alignment up to [`heap_base_alignment`] is honored, larger ones fail
/// with [`Error::HeapExhausted`]).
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

    /// #94: `SMA_SYMMETRIC_SIZE == MAX_SYMMETRIC_SIZE` used to fail every
    /// init with "symmetric heap size overflow" (capacity + the internal
    /// block overflowed the bound). Now the largest value the parser
    /// accepts plus the internal block of the largest job (`u32::MAX`
    /// PEs) has a geometry, and both sides of each bound are pinned.
    #[test]
    fn max_symmetric_size_leaves_room_for_the_internal_block() {
        let largest_job = crate::barrier::SyncState::block_bytes(u32::MAX as usize)
            .expect("block size of the largest job");
        assert!(
            largest_job <= MAX_INTERNAL_RESERVE,
            "{largest_job} > {MAX_INTERNAL_RESERVE}"
        );
        let max = parse_symmetric_size(&MAX_SYMMETRIC_SIZE.to_string()).expect("largest value");
        for n_pes in [1, 2, 4096, u32::MAX as usize] {
            let reserve = crate::barrier::SyncState::block_bytes(n_pes).unwrap();
            let geometry = heap_geometry(max, reserve)
                .unwrap_or_else(|error| panic!("MAX + the np{n_pes} block: {error:?}"));
            assert_eq!(geometry.capacity, MAX_SYMMETRIC_SIZE);
            assert_eq!(geometry.reserved, reserve.next_multiple_of(HEAP_ALIGNMENT));
            assert!(geometry.registered <= isize::MAX as usize);
        }
        let usage = |result: Result<HeapGeometry>| matches!(result, Err(Error::Usage(_)));
        assert!(
            usage(heap_geometry(MAX_SYMMETRIC_SIZE + 1, 0)),
            "one past MAX"
        );
        assert!(
            usage(heap_geometry(HEAP_ALIGNMENT - 1, 0)),
            "below one unit"
        );
        assert!(heap_geometry(MAX_SYMMETRIC_SIZE - 1, MAX_INTERNAL_RESERVE).is_ok());
        assert!(matches!(
            heap_geometry(HEAP_ALIGNMENT, MAX_INTERNAL_RESERVE + 1),
            Err(Error::Internal(_))
        ));
        assert_eq!(
            heap_geometry(17, 1).unwrap(),
            HeapGeometry {
                capacity: 32,
                reserved: 16,
                registered: 48
            }
        );
    }

    #[test]
    fn heap_config_precedence_shmem_then_sma_then_default() {
        use std::ffi::OsStr;
        let mode = AllocMode::Private;
        // SHMEM_SYMMETRIC_SIZE alone.
        let config = HeapConfig::from_values(Some(OsStr::new("1M")), None, mode).unwrap();
        assert_eq!(
            (config.size, config.size_source),
            (1 << 20, SizeSource::Shmem)
        );
        // The deprecated SMA_SYMMETRIC_SIZE alone.
        let config = HeapConfig::from_values(None, Some(OsStr::new("2097152")), mode).unwrap();
        assert_eq!(
            (config.size, config.size_source),
            (2 << 20, SizeSource::Sma)
        );
        // Both: the SHMEM_ name wins (1.4 §Environment Variables), and the
        // SMA_ value is not even parsed (a malformed SMA_ value next to a
        // valid SHMEM_ one is not an error).
        let config =
            HeapConfig::from_values(Some(OsStr::new("1M")), Some(OsStr::new("2M")), mode).unwrap();
        assert_eq!(
            (config.size, config.size_source),
            (1 << 20, SizeSource::Shmem)
        );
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
        // An invalid SHMEM_ value is fatal even when a valid SMA_ value is
        // set: SHMEM_ wins, and there is no fallback.
        let message = usage(HeapConfig::from_values(
            Some(OsStr::new("garbage")),
            Some(OsStr::new("4096")),
            mode,
        ));
        assert!(message.starts_with("SHMEM_SYMMETRIC_SIZE "), "{message}");
        assert!(message.contains("non-negative integer"), "{message}");
        let message = usage(HeapConfig::from_values(
            Some(OsStr::new("99999999999999999999999")),
            None,
            mode,
        ));
        assert!(message.starts_with("SHMEM_SYMMETRIC_SIZE "), "{message}");
        assert!(message.contains("overflows"), "{message}");
        let message = usage(HeapConfig::from_values(None, Some(OsStr::new("-5")), mode));
        assert!(message.starts_with("SMA_SYMMETRIC_SIZE "), "{message}");
        let message = usage(HeapConfig::from_values(
            None,
            Some(OsStr::new("17179869184G")),
            mode,
        ));
        assert!(message.starts_with("SMA_SYMMETRIC_SIZE "), "{message}");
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
            Err(Error::Usage("SHMEM_SYMMETRIC_SIZE is not valid UTF-8"))
        );
        assert_eq!(
            HeapConfig::from_values(None, Some(bad), mode),
            Err(Error::Usage("SMA_SYMMETRIC_SIZE is not valid UTF-8"))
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
    /// base is a multiple of the base alignment, which is at least 16.
    #[cfg(feature = "ucx")]
    #[test]
    fn heap_base_and_allocations_are_max_align_t_aligned() {
        assert_eq!(HEAP_ALIGNMENT, 16);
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
        // Past the end of the user capacity.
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

    /// The base-alignment rule (#101): the capacity rounded up to a power
    /// of two, never below [`HEAP_ALIGNMENT`] and never above
    /// [`MAX_BASE_ALIGNMENT`], including capacities whose next power of
    /// two does not fit in `usize`.
    #[test]
    fn base_alignment_is_the_capacity_rounded_up_to_a_bounded_power_of_two() {
        const MIB: usize = 1 << 20;
        for (capacity, expected) in [
            (0, HEAP_ALIGNMENT),
            (HEAP_ALIGNMENT, HEAP_ALIGNMENT),
            (32, 32),
            (48, 64),
            (4096, 4096),
            (4096 + HEAP_ALIGNMENT, 8192),
            (DEFAULT_HEAP_SIZE, DEFAULT_HEAP_SIZE),
            (DEFAULT_HEAP_SIZE + HEAP_ALIGNMENT, 2 * DEFAULT_HEAP_SIZE),
            (512 * MIB, 512 * MIB),
            (512 * MIB + HEAP_ALIGNMENT, MAX_BASE_ALIGNMENT),
            (MAX_BASE_ALIGNMENT, MAX_BASE_ALIGNMENT),
            (MAX_BASE_ALIGNMENT + HEAP_ALIGNMENT, MAX_BASE_ALIGNMENT),
            (MAX_SYMMETRIC_SIZE, MAX_BASE_ALIGNMENT),
            (usize::MAX, MAX_BASE_ALIGNMENT),
        ] {
            assert_eq!(
                base_alignment_for(capacity),
                expected,
                "capacity {capacity}"
            );
        }
        // SOS `shmemalign` asks for up to 2^23 (8 MiB) on the default heap.
        assert!(base_alignment_for(DEFAULT_HEAP_SIZE) >= 8 * MIB);
    }

    /// The trim rule: the first aligned base whose `len` bytes fit in the
    /// span, `None` when they do not, and a `len + alignment` span fits
    /// one from every page-aligned start (the padding is below
    /// `alignment`).
    #[test]
    fn aligned_base_within_finds_the_first_aligned_fit() {
        assert_eq!(
            aligned_base_within(0x1000, 0x3000, 0x1000, 0x2000),
            Some(0x2000)
        );
        // An aligned start needs no padding.
        assert_eq!(
            aligned_base_within(0x4000, 0x1000, 0x1000, 0x4000),
            Some(0x4000)
        );
        // The aligned base exists, but `len` overruns the span by a byte.
        assert_eq!(aligned_base_within(0x1000, 0x2000, 0x1001, 0x2000), None);
        // Arithmetic overflow is a miss, not a wrap.
        assert_eq!(aligned_base_within(usize::MAX - 10, 100, 1, 16), None);
        let (page, alignment, len) = (4096usize, 1usize << 21, 3 * 4096 + 4096);
        for start in (0..2 * alignment).step_by(page) {
            let base = aligned_base_within(start, len + alignment, len, alignment)
                .expect("len + alignment always fits");
            assert_eq!(base % alignment, 0);
            assert!(
                base >= start && base - start < alignment,
                "start {start:#x}"
            );
            assert!(base + len <= start + len + alignment);
        }
    }

    /// A [`PrivateRegion`] is aligned as requested (1 GiB included, the
    /// cap), zero-filled and writable over its whole requested size.
    /// What this does NOT prove: that the lead and tail of the
    /// reservation were unmapped (other test threads map memory next to
    /// it concurrently, so `/proc/self/maps` cannot attribute neighbors);
    /// the trim arithmetic is covered by
    /// `aligned_base_within_finds_the_first_aligned_fit`.
    #[test]
    fn private_region_is_aligned_zeroed_and_writable() {
        for (size, alignment) in [
            (HEAP_ALIGNMENT, HEAP_ALIGNMENT),
            (3 * 4096 + 1, 1 << 21),
            (64 * 1024, MAX_BASE_ALIGNMENT),
        ] {
            let region = PrivateRegion::map(size, alignment).expect("map");
            let base = region.base();
            assert_eq!(base as usize % alignment, 0, "alignment {alignment}");
            // SAFETY: `[base, base + size)` is inside the live mapping.
            unsafe {
                assert_eq!(base.read(), 0);
                assert_eq!(base.add(size - 1).read(), 0);
                base.write(0xa5);
                base.add(size - 1).write(0x5a);
                assert_eq!((base.read(), base.add(size - 1).read()), (0xa5, 0x5a));
            }
        }
        assert!(matches!(
            PrivateRegion::map(4096, 48),
            Err(Error::Internal(_))
        ));
    }

    /// Every heap's base is a multiple of `base_alignment_for(capacity)`
    /// in both allocation modes; the alignment follows the 16-byte
    /// rounded capacity, not the registered length (the internal reserve
    /// does not change it).
    #[cfg(feature = "ucx")]
    #[test]
    fn heap_base_is_a_multiple_of_the_base_alignment_in_both_modes() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        for (size, mode, reserve, alignment) in [
            (4096, AllocMode::Private, 0, 4096),
            // 4097 rounds to a 4112-byte capacity: the next power of two
            // is 8 KiB.
            (4097, AllocMode::Private, 0, 8192),
            (64 * 1024, AllocMode::Private, 24, 64 * 1024),
            (3 << 20, AllocMode::Private, 0, 4 << 20),
            (4096, AllocMode::Allocate, 0, 4096),
            (64 * 1024, AllocMode::Allocate, 24, 64 * 1024),
            (3 << 20, AllocMode::Allocate, 0, 4 << 20),
        ] {
            let heap = SymHeap::with_reserve(&transport, size, mode, reserve).unwrap();
            assert_eq!(heap.base_alignment(), alignment, "{size} {mode:?}");
            assert_eq!(heap.base_alignment(), base_alignment_for(heap.capacity()));
            assert_eq!(
                heap.local_base() % alignment as u64,
                0,
                "{size} {mode:?} base {:#x}",
                heap.local_base()
            );
        }
    }

    /// `align` honors every power of two up to the base alignment (the
    /// largest one at offset 0 of a fresh heap) and refuses the next one
    /// with `HeapExhausted`, in both modes — even in a single-PE agreement,
    /// whose bases agree on every bit: the limit is the base alignment,
    /// not the luck of the mapping (#101).
    #[cfg(feature = "ucx")]
    #[test]
    fn align_honors_every_power_of_two_up_to_the_base_alignment() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        for mode in [AllocMode::Private, AllocMode::Allocate] {
            let mut heap = SymHeap::with_mode(&transport, 256 * 1024, mode).unwrap();
            heap.agree_base_congruence([heap.local_base()]);
            let limit = heap.base_alignment();
            assert_eq!(limit, 256 * 1024);
            assert_eq!(heap.base_congruence, limit);
            let base = heap.local_base() as usize;
            let mut alignment = 1;
            while alignment <= limit {
                let p = heap.align(alignment, 64).unwrap();
                assert_eq!(
                    p.0 % alignment.max(HEAP_ALIGNMENT),
                    0,
                    "{mode:?} {alignment}"
                );
                assert_eq!(p.0, base, "a fresh heap places it at offset 0");
                heap.free(p).unwrap();
                alignment <<= 1;
            }
            assert_eq!(heap.align(2 * limit, 64), Err(Error::HeapExhausted));
            assert_eq!(
                heap.align(MAX_BASE_ALIGNMENT << 1, 64),
                Err(Error::HeapExhausted)
            );
            // With offset 0 taken, the largest alignment that still fits is
            // half the limit, at offset limit / 2.
            let _first = heap.malloc(16).unwrap();
            assert_eq!(heap.align(limit, 64), Err(Error::HeapExhausted));
            let half = heap.align(limit / 2, 64).unwrap();
            assert_eq!(half.0 - base, limit / 2);
        }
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
        // Both bases are multiples of the base alignment, so the agreed
        // limit is exactly it, whatever addresses the mappings got.
        assert_eq!(one.base_congruence, one.base_alignment());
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
            crate::rma::getmem(peer, table_offset, &mut bytes).expect("getmem");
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

    /// Run under a PMIx DVM, one test per launch, in either heap mode
    /// (export `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx` to every PE for the
    /// UCX-allocated one), e.g. `prterun -np 3 <test binary> --ignored
    /// --nocapture
    /// symheap::tests::dvm_align_honors_every_power_of_two_up_to_the_base_alignment`.
    ///
    /// Asserts on every PE (#101, 1.3 §shmem_align): the heap base is a
    /// multiple of `heap_base_alignment()`; on the fresh heap, every
    /// power-of-two alignment up to it succeeds at offset 0 and twice it
    /// is `HeapExhausted`; then, with a record table at offset 0, every
    /// alignment from 16 up to the base alignment succeeds exactly when
    /// the first-fit model says a block fits (`max(alignment, table) + 64
    /// <= capacity`) and is aligned; and every PE's record of those
    /// offsets (read over RMA) equals its own. Because the bases come from
    /// separate processes, this is the ASLR case the issue hit (one
    /// launch; the SOS `shmemalign` 50-launch loops are the statistical
    /// evidence). It does not exercise the C API's implicit barrier.
    #[test]
    #[ignore = "requires a PMIx DVM"]
    fn dvm_align_honors_every_power_of_two_up_to_the_base_alignment() {
        const EXHAUSTED: u64 = u64::MAX;
        const SLOTS: usize = 64;
        const TABLE: usize = SLOTS * 8;
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let base = heap_base().expect("heap base");
        let capacity = heap_capacity().expect("heap capacity");
        let limit = heap_base_alignment().expect("base alignment");
        assert_eq!(limit, base_alignment_for(capacity));
        assert_eq!(
            base % limit as u64,
            0,
            "PE {me}: base {base:#x} limit {limit:#x}"
        );
        let off = |r: Result<SymPtr>| match r {
            Ok(p) => p.offset_from(base).expect("offset") as u64,
            Err(Error::HeapExhausted) => EXHAUSTED,
            Err(error) => panic!("unexpected allocator error: {error}"),
        };
        let mut alignment = HEAP_ALIGNMENT;
        while alignment <= limit {
            let p = align(alignment, 64).expect("fresh-heap align up to the limit");
            assert_eq!(off(Ok(p)), 0, "PE {me}: alignment {alignment:#x}");
            free(p).unwrap();
            alignment <<= 1;
        }
        assert_eq!(align(2 * limit, 64), Err(Error::HeapExhausted));
        let table = malloc(TABLE).expect("record table");
        assert_eq!(off(Ok(table)), 0);
        let mut record = Vec::new();
        let mut alignment = HEAP_ALIGNMENT;
        while alignment <= limit {
            let result = align(alignment, 64);
            let fits = alignment.max(TABLE) + 64 <= capacity;
            assert_eq!(result.is_ok(), fits, "PE {me}: alignment {alignment:#x}");
            if let Ok(p) = result {
                assert_eq!(
                    p.as_addr() % alignment,
                    0,
                    "PE {me}: alignment {alignment:#x}"
                );
                free(p).unwrap();
            }
            record.push(off(result));
            alignment <<= 1;
        }
        record.push(off(align(2 * limit, 64)));
        assert!(record.len() <= SLOTS);
        let local = malloc_local_ptr(table).expect("local table") as *mut u64;
        for (i, value) in record.iter().enumerate() {
            // SAFETY: `table` is a live TABLE-byte allocation, 16-aligned.
            unsafe { local.add(i).write(*value) }
        }
        crate::init::barrier_all_oob().expect("barrier");
        for peer in (0..n).filter(|&peer| peer != me) {
            let mut bytes = vec![0u8; record.len() * 8];
            crate::rma::getmem(peer, 0, &mut bytes).expect("getmem");
            let theirs: Vec<u64> = bytes
                .chunks_exact(8)
                .map(|chunk| u64::from_ne_bytes(chunk.try_into().unwrap()))
                .collect();
            assert_eq!(theirs, record, "PE {me} vs PE {peer}");
        }
        println!(
            "PE {me}/{n}: base {base:#x} is a multiple of {limit:#x}; {} aligned \
             placements identical on every PE",
            record.len()
        );
        crate::init::barrier_all_oob().expect("barrier");
        crate::init::finalize().expect("finalize");
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn malloc_slice_roundtrips_and_free_returns_the_block() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 64 * 1024).unwrap();
        heap.agree_base_congruence([heap.local_base()]);

        let mut slice = heap.malloc_slice::<u64>(16).expect("malloc_slice");
        assert_eq!(slice.len(), 16);
        assert!(!slice.is_empty());
        assert_eq!(slice.offset(), 0, "the first slice starts at the heap base");
        assert_eq!(slice.as_bytes().len(), 16 * std::mem::size_of::<u64>());
        assert_eq!(slice.as_mut_bytes().len(), 16 * std::mem::size_of::<u64>());
        for (index, slot) in slice.iter_mut().enumerate() {
            *slot = index as u64 * 2;
        }
        assert_eq!(
            (0..16).map(|index| slice[index]).collect::<Vec<_>>(),
            (0..16).map(|index| index as u64 * 2).collect::<Vec<_>>()
        );
        let offset = slice.offset();
        // `Drop` frees through the process-global heap, which this test-local
        // `SymHeap` is not; free the block through the owning heap instead
        // (the 2-PE integration test exercises the real `Drop`).
        let ptr = SymPtr(slice.as_ptr() as usize);
        std::mem::forget(slice);
        heap.free(ptr).expect("free the slice");
        assert_eq!(heap.free_ranges(), vec![(0, 64 * 1024)]);

        // The block went back to the free list; the next same-size slice
        // reuses it (first-fit ascending offset).
        let reused = heap.malloc_slice::<u64>(16).expect("reallocate after free");
        assert_eq!(reused.offset(), offset);
        drop(reused);
    }

    #[cfg(feature = "ucx")]
    #[repr(align(64))]
    struct Aligned64 {
        _value: u64,
    }

    #[cfg(feature = "ucx")]
    #[repr(align(1048576))]
    struct Aligned1MiB {
        _value: u64,
    }

    // The over-aligned test types hold a single `u64` with no padding, so
    // they satisfy `UnsafeValidSliceElem` (the opt-in for a type whose
    // alignment exceeds the heap's base alignment).
    #[cfg(feature = "ucx")]
    unsafe impl UnsafeValidSliceElem for Aligned64 {}
    #[cfg(feature = "ucx")]
    unsafe impl UnsafeValidSliceElem for Aligned1MiB {}

    /// Zero-sized type used to exercise the zero-sized-element rejection.
    #[cfg(feature = "ucx")]
    #[repr(transparent)]
    struct Zst;

    // A zero-sized type has no padding and no niche; `malloc_slice` rejects
    // it on the zero-sized-element check before allocating anything.
    #[cfg(feature = "ucx")]
    unsafe impl UnsafeValidSliceElem for Zst {}

    #[cfg(feature = "ucx")]
    #[test]
    fn malloc_slice_honors_element_alignment() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 1 << 20).unwrap();
        heap.agree_base_congruence([heap.local_base()]);
        let _filler = heap.malloc(100).expect("filler");
        let slice = heap.malloc_slice::<Aligned64>(8).expect("aligned slice");
        assert!(
            slice.offset() > 0,
            "the filler pushed the slice off offset 0"
        );
        assert_eq!(slice.offset() % 64, 0);
        assert_eq!(slice.as_ptr() as usize % 64, 0);
        assert_eq!(slice.len(), 8);
        drop(slice);

        // An element alignment above the heap base alignment is exhaustion,
        // not a silent misaligned allocation.
        let mut tiny = SymHeap::with_size(&transport, 64 * 1024).unwrap();
        tiny.agree_base_congruence([tiny.local_base()]);
        assert!(matches!(
            tiny.malloc_slice::<Aligned1MiB>(1),
            Err(Error::HeapExhausted)
        ));
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn malloc_slice_rejects_zero_length_zero_sized_and_overflowing_sizes() {
        let transport = crate::transport::ucx::UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(&transport, 4096).unwrap();
        heap.agree_base_congruence([heap.local_base()]);

        assert!(matches!(heap.malloc_slice::<u64>(0), Err(Error::Usage(_))));
        assert!(matches!(heap.malloc_slice::<Zst>(4), Err(Error::Usage(_))));
        // usize::MAX * size_of::<u64>() overflows usize before the heap is
        // asked, so it is a usage error, not an allocator overflow.
        assert!(matches!(
            heap.malloc_slice::<u64>(usize::MAX),
            Err(Error::Usage(_))
        ));
        // Large but representable: the heap refuses it with exhaustion.
        assert!(matches!(
            heap.malloc_slice::<u64>(1024),
            Err(Error::HeapExhausted)
        ));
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
