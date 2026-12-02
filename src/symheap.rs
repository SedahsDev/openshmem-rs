//! Symmetric heap allocation, registration, and per-PE descriptors.
//!
//! The heap is one contiguous process-local region registered once with
//! the transport backend (UCX `ucp_mem_map` or libfabric
//! `fi_mr_regattr`, per the compile-time option). A small free-list
//! allocator returns [`SymPtr`] values, which are deliberately not raw
//! pointers: a symmetric pointer is an address-like private token whose
//! offset is translated to a peer's heap before an RMA operation.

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
    free: Vec<Block>,
    allocations: BTreeMap<usize, usize>,
    local_base: u64,
}

// SAFETY: After construction, the backend segment is dormant until
// Drop; malloc and free operate only on the Rust allocator metadata
// and never touch it. The backend segments embed `!Send`/`!Sync`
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
        let segment = transport.register_heap(size, mode)?;
        Ok(Self {
            local_base: segment.local_base(),
            capacity,
            alloc_mode: mode,
            free: vec![Block {
                start: 0,
                len: capacity,
            }],
            allocations: BTreeMap::new(),
            segment,
        })
    }

    /// Allocate at least `size` bytes, aligned to [`HEAP_ALIGNMENT`]
    /// (16: `max_align_t`, per the 1.3 "suitably aligned for any use"
    /// requirement).
    pub fn malloc(&mut self, size: usize) -> Result<SymPtr> {
        if size == 0 {
            return Err(Error::Usage("symmetric allocation size must be nonzero"));
        }
        let requested = size
            .checked_add(HEAP_ALIGNMENT - 1)
            .ok_or(Error::Usage("symmetric allocation size overflow"))?
            & !(HEAP_ALIGNMENT - 1);
        let index = self
            .free
            .iter()
            .position(|b| b.len >= requested)
            .ok_or(Error::Usage("symmetric heap exhausted"))?;
        let block = self.free[index];
        let ptr = SymPtr(self.local_base as usize + block.start);
        if block.len == requested {
            self.free.remove(index);
        } else {
            self.free[index] = Block {
                start: block.start + requested,
                len: block.len - requested,
            };
        }
        self.allocations.insert(ptr.0, requested);
        Ok(ptr)
    }

    /// Return an allocation to the free list; double/foreign frees are errors.
    pub fn free(&mut self, ptr: SymPtr) -> Result<()> {
        let Some(len) = self.allocations.remove(&ptr.0) else {
            return Err(Error::Usage("invalid symmetric pointer"));
        };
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
        self.free.push(Block { start, len });
        self.free.sort_by_key(|b| b.start);
        let mut merged: Vec<Block> = Vec::with_capacity(self.free.len());
        for block in self.free.drain(..) {
            if let Some(last) = merged.last_mut() {
                if last.start + last.len == block.start {
                    last.len += block.len;
                    continue;
                }
            }
            merged.push(block);
        }
        self.free = merged;
        Ok(())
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
