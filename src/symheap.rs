//! Symmetric heap allocation, UCX registration, and per-PE rkeys.
//!
//! The heap is one contiguous process-local region registered once with UCX. A
//! small free-list allocator returns [`SymPtr`] values, which are deliberately
//! not raw pointers: a symmetric pointer is an address-like private token whose
//! offset is translated to a peer's heap base before an RMA operation.

use std::collections::BTreeMap;

use ucx_sys::{context::Context, memh};

use crate::{
    error::{Error, Result},
    transport::Transport,
};

const DEFAULT_HEAP_SIZE: usize = 64 * 1024 * 1024;
const ALIGNMENT: usize = 8;

/// `UCP_MEM_MAP_ALLOCATE` (`ucp_mem_map` flag; value 2, UCP 1.x ABI): UCX
/// allocates the region instead of registering caller memory.
///
/// Defined locally because ucx-sys does not re-export the flag constants;
/// gups-rs passes the same literal (`flags(2 | 8)`).
const UCP_MEM_MAP_ALLOCATE: u32 = 2;
/// `UCP_MEM_MAP_SYMMETRIC_RKEY` (value 8): rkeys packed for this region are
/// symmetric, so peers can reach a UCX-allocated (shared) segment on
/// transports without RDMA registration, via sysv/posix.
const UCP_MEM_MAP_SYMMETRIC_RKEY: u32 = 8;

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
    /// Register a private heap `Vec` with UCX (the original behavior). Works
    /// on RDMA-capable hosts, where the registered pages are directly
    /// reachable by peers.
    Private,
    /// Have UCX allocate the segment (`UCP_MEM_MAP_ALLOCATE |
    /// UCP_MEM_MAP_SYMMETRIC_RKEY`, null address) and expose the UCX-returned
    /// base as the local heap base. Required for cross-process reachability
    /// on no-RDMA (sysv/posix) hosts: a private `Vec` registration fails
    /// cross-process there.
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
    /// [`AllocMode::Allocate`]. Any other value is an error rather than a
    /// silent default: a typo'd mode would break the every-PE-same-mode
    /// contract asymmetrically.
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim() {
            "" => Ok(AllocMode::Private),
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

/// Heap base and packed rkey advertised by one PE.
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

/// A contiguous UCX-registered symmetric heap and its free-list allocator.
pub struct SymHeap {
    /// Declared first so UCX unmaps before the backing region is dropped.
    /// In [`AllocMode::Allocate`] UCX owns the memory and `region` is `None`;
    /// the handle is what unmaps (and frees) the segment.
    #[allow(dead_code)]
    memh: memh::MemHandle,
    /// The registered backing storage. `None` in [`AllocMode::Allocate`],
    /// where UCX allocated the segment and owns the pages. Never read: the
    /// field exists to own (and keep at a stable address) the registered
    /// memory until the heap drops, after `memh` unmaps it.
    #[allow(dead_code)]
    region: Option<Vec<u64>>,
    /// Registered capacity in bytes (identical on every PE; published and
    /// validated by the bootstrap exchange).
    capacity: usize,
    /// How the backing memory was obtained and registered.
    alloc_mode: AllocMode,
    free: Vec<Block>,
    allocations: BTreeMap<usize, usize>,
    packed_rkey: Vec<u8>,
    local_base: u64,
}

// SAFETY: After construction, the MemHandle is dormant until Drop; malloc and
// free operate only on the Rust allocator metadata and never touch it. The
// owning UCX Context is unsafe impl Send + Sync in ucx-rs (context.rs:273-280),
// and the Context outlives this MemHandle because ShmemState declares heap
// before transport. Send is required because the process-global
// OnceLock<Mutex<Option<ShmemState>>> requires ShmemState: Send. There is no
// unsafe-free alternative that preserves the symmetric-heap semantics.
unsafe impl Send for SymHeap {}

impl SymHeap {
    /// Create, register, and rkey-pack a heap using the transport's UCX context.
    ///
    /// The size comes from `SHMEM_SYMMETRIC_SIZE` (or the 64 MiB default) and
    /// the allocation mode from `SHMEM_SYMMETRIC_HEAP_ALLOCATE` (see
    /// [`AllocMode`]). Both are job-wide properties; every PE must agree, and
    /// the bootstrap exchange enforces it.
    // Sealed crate-internal bound on a `pub` constructor: see the matching
    // note on `crate::bootstrap::handshake`. Reachability is unchanged.
    #[allow(private_bounds)]
    pub fn new<T: Transport>(transport: &T) -> Result<Self> {
        let size = std::env::var("SHMEM_SYMMETRIC_SIZE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_HEAP_SIZE);
        let mode = AllocMode::from_env()?;
        Self::with_mode(transport.context(), size, mode)
    }

    /// Create a heap of exactly `size` bytes in [`AllocMode::Private`].
    /// Primarily useful for tests.
    pub fn with_size(context: &Context, size: usize) -> Result<Self> {
        Self::with_mode(context, size, AllocMode::Private)
    }

    /// Create a heap of exactly `size` bytes using the given allocation mode.
    ///
    /// ## Modes
    ///
    /// - [`AllocMode::Private`] (the original behavior): the heap is a private
    ///   `Vec` registered with UCX at its own address. RDMA transports reach
    ///   it through the packed rkey.
    /// - [`AllocMode::Allocate`]: the segment is mapped with
    ///   `UCP_MEM_MAP_ALLOCATE | UCP_MEM_MAP_SYMMETRIC_RKEY` and a null
    ///   address, so UCX allocates the memory and hands the base back through
    ///   `MemHandle::query` (`field_mask = ADDRESS | LENGTH | MEM_TYPE`,
    ///   set by ucx-rs's `query`). That UCX-returned base becomes
    ///   `local_base()` — the local write pointer for direct table updates and
    ///   the address peers address through `heap_base + offset`. On
    ///   no-RDMA hosts UCX backs such segments with sysv/posix shared memory,
    ///   which is what makes cross-process RMA work where a private `Vec`
    ///   registration cannot.
    ///
    /// The free-list capacity is the requested (8-byte rounded) size in both
    /// modes; UCX may return a larger mapping, but allocations must yield
    /// identical offsets on every PE, so the allocator works in requested
    /// bytes and the bootstrap publishes this capacity for the symmetry
    /// check.
    pub fn with_mode(context: &Context, size: usize, mode: AllocMode) -> Result<Self> {
        if size < ALIGNMENT {
            return Err(Error::Usage("symmetric heap is too small"));
        }
        let words = size
            .checked_add(std::mem::size_of::<u64>() - 1)
            .ok_or(Error::Usage("symmetric heap size overflow"))?
            / std::mem::size_of::<u64>();
        let capacity = words * std::mem::size_of::<u64>();
        let (memh, local_base, region) = match mode {
            AllocMode::Private => {
                let mut region = vec![0_u64; words];
                let local_base = region.as_mut_ptr() as u64;
                let mut params = memh::MemMapParamsBuilder::new();
                params
                    .address(region.as_mut_ptr() as *mut std::ffi::c_void)
                    .length(capacity);
                let memh = memh::MemHandle::map(context, &mut params).map_err(Error::from)?;
                (memh, local_base, Some(region))
            }
            AllocMode::Allocate => {
                let mut params = memh::MemMapParamsBuilder::new();
                params
                    .address(std::ptr::null_mut())
                    .length(capacity)
                    .flags(UCP_MEM_MAP_ALLOCATE | UCP_MEM_MAP_SYMMETRIC_RKEY);
                let memh = memh::MemHandle::map(context, &mut params).map_err(Error::from)?;
                // MemHandle::query sets field_mask = ADDRESS | LENGTH |
                // MEM_TYPE, so this reads the UCX-returned base, the actual
                // mapped length, and the memory type in one call.
                let attr = memh.query().map_err(Error::from)?;
                let base = attr.address();
                if base.is_null() {
                    return Err(Error::Internal(
                        "UCX returned a null base for the allocated symmetric heap",
                    ));
                }
                if attr.length() < capacity {
                    return Err(Error::Internal(
                        "UCX allocated less than the requested symmetric heap size",
                    ));
                }
                if attr.mem_type() != ucx_sys::MemoryType::Host {
                    return Err(Error::Internal(
                        "UCX allocated the symmetric heap in non-host memory",
                    ));
                }
                (memh, base as u64, None)
            }
        };
        let packed_rkey = memh::pack_rkey(context, &memh)
            .map_err(Error::from)?
            .as_bytes()
            .to_vec();
        Ok(Self {
            memh,
            region,
            capacity,
            alloc_mode: mode,
            free: vec![Block {
                start: 0,
                len: capacity,
            }],
            allocations: BTreeMap::new(),
            packed_rkey,
            local_base,
        })
    }

    /// Allocate at least `size` bytes, aligned to eight bytes.
    pub fn malloc(&mut self, size: usize) -> Result<SymPtr> {
        if size == 0 {
            return Err(Error::Usage("symmetric allocation size must be nonzero"));
        }
        let requested = size
            .checked_add(ALIGNMENT - 1)
            .ok_or(Error::Usage("symmetric allocation size overflow"))?
            & !(ALIGNMENT - 1);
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
            || start % ALIGNMENT != 0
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
        &self.packed_rkey
    }
    /// The registered capacity in bytes (the requested size rounded up to the
    /// 8-byte alignment), identical on every PE.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// The allocation mode this heap was created with.
    pub fn alloc_mode(&self) -> AllocMode {
        self.alloc_mode
    }

    /// The process-local write pointer of a symmetric allocation.
    ///
    /// The pointer is validated against the registered heap (base, capacity,
    /// alignment) but remains valid only while the library state lives:
    /// writing through it after [`crate::init::finalize`] is undefined
    /// behavior. This is the seam for consumers that update their own
    /// symmetric tables locally (gups-style local XORs) instead of paying a
    /// remote atomic against `my_pe()`.
    ///
    /// Test-only twin of the free [`malloc_local_ptr`], which validates the
    /// same geometry against the immutable hot snapshot; these unit tests
    /// construct a `SymHeap` directly (no init), so the geometry check
    /// lives on here, cfg(test)-gated.
    #[cfg(test)]
    fn local_ptr(&self, ptr: SymPtr) -> Result<*mut u8> {
        let address = ptr.0;
        if address < self.local_base as usize || address % ALIGNMENT != 0 {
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
/// gups-style pattern of updating one's own table locally instead of paying
/// a remote atomic against `my_pe()`. In [`AllocMode::Allocate`] this is a
/// pointer into the UCX-allocated shared segment; in [`AllocMode::Private`]
/// it points into the registered `Vec`.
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
        if address < hot.heap_base as usize || address % ALIGNMENT != 0 {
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
    pub fn new<T: Transport>(transport: &T) -> Result<Self> {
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
    use crate::transport::ucx::UcxTransport;

    #[test]
    fn alloc_mode_parses_the_documented_values() {
        assert_eq!(AllocMode::parse("").unwrap(), AllocMode::Private);
        assert_eq!(AllocMode::parse("  ").unwrap(), AllocMode::Private);
        assert_eq!(AllocMode::parse("ucx").unwrap(), AllocMode::Allocate);
        assert_eq!(AllocMode::parse(" ucx ").unwrap(), AllocMode::Allocate);
        assert!(matches!(AllocMode::parse("malloc"), Err(Error::Usage(_))));
        assert!(matches!(AllocMode::parse("UCX"), Err(Error::Usage(_))));
    }

    #[test]
    fn alloc_mode_discriminants_are_stable_for_the_bootstrap_exchange() {
        assert_eq!(AllocMode::Private.as_u64(), 0);
        assert_eq!(AllocMode::Allocate.as_u64(), 1);
    }

    #[test]
    fn allocator_alignment_distinct_and_reuses_freed_space() {
        let transport = UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(transport.context(), 128).unwrap();
        assert_eq!(heap.alloc_mode(), AllocMode::Private);
        let a = heap.malloc(1).unwrap();
        let b = heap.malloc(8).unwrap();
        assert_eq!(a.0 % ALIGNMENT, 0);
        assert_eq!(b.0 % ALIGNMENT, 0);
        assert_ne!(a, b);
        heap.free(a).unwrap();
        assert_eq!(heap.malloc(8).unwrap(), a);
    }

    #[test]
    fn frees_allocation_at_end_of_multimegabyte_heap() {
        let transport = UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(transport.context(), 2 * 1024 * 1024).unwrap();
        let capacity = heap.capacity();
        let _prefix = heap.malloc(capacity - ALIGNMENT).unwrap();
        let tail = heap.malloc(ALIGNMENT).unwrap();
        assert_eq!(tail.0 - heap.local_base() as usize, capacity - ALIGNMENT);
        heap.free(tail).unwrap();
    }

    #[test]
    fn registration_and_rkey_pack_succeed() {
        let transport = UcxTransport::new(1).unwrap();
        let heap = SymHeap::with_size(transport.context(), 4096).unwrap();
        assert_ne!(heap.local_base(), 0);
        assert!(!heap.packed_rkey().is_empty());
    }

    #[test]
    fn ucx_allocated_heap_reports_the_ucx_base_and_packs_a_rkey() {
        let transport = UcxTransport::new(1).unwrap();
        let mut heap =
            SymHeap::with_mode(transport.context(), 64 * 1024, AllocMode::Allocate).unwrap();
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

    #[test]
    fn local_ptr_rejects_out_of_heap_and_unaligned_pointers() {
        let transport = UcxTransport::new(1).unwrap();
        let mut heap = SymHeap::with_size(transport.context(), 128).unwrap();
        let ptr = heap.malloc(16).unwrap();
        assert!(heap.local_ptr(ptr).is_ok());
        // Below the base.
        assert!(matches!(
            heap.local_ptr(SymPtr(heap.local_base() as usize - ALIGNMENT)),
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
