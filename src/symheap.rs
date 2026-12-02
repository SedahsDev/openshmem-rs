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

const DEFAULT_HEAP_SIZE: usize = 64 * 1024 * 1024;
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
    /// The size comes from `SHMEM_SYMMETRIC_SIZE` (or the 64 MiB default) and
    /// the allocation mode from `SHMEM_SYMMETRIC_HEAP_ALLOCATE` (see
    /// [`AllocMode`]). Both are job-wide properties; every PE must agree, and
    /// the bootstrap exchange enforces it.
    // Sealed crate-internal bound on a `pub` constructor: the backend
    // trait is `pub(crate)`, so externally this was never callable
    // with a caller-chosen type — the reachable surface is unchanged.
    #[allow(private_bounds)]
    pub fn new(transport: &Backend) -> Result<Self> {
        let size = std::env::var("SHMEM_SYMMETRIC_SIZE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_HEAP_SIZE);
        let mode = AllocMode::from_env()?;
        Self::with_mode(transport, size, mode)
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
