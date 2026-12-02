//! Symmetric addresses and the local-address resolver (#69).
//!
//! OpenSHMEM 1.3 §Memory Model makes two kinds of C data objects
//! symmetric: data allocated by `shmem_malloc` (the **symmetric heap**)
//! and global and static variables (the **data segment** — see
//! [`crate::dataseg`]). A [`SymAddr`] names a byte in either region by
//! `(segment, offset)`; the offset is measured from the region's base,
//! which is what makes it meaningful on every PE (the heap base and the
//! executable's load address may differ per PE, the offsets do not). Every
//! RMA and AMO routine in [`crate::rma`] takes its remote address as a
//! [`SymAddr`] (through `impl Into<SymAddr>`), and the transport backends
//! translate it into the peer's `(address or offset, rkey)` pair.
//!
//! [`resolve`] is the ONE function that turns a local virtual address into
//! a [`SymAddr`]: the C shim calls it for every pointer-addressed routine.
//! It checks the symmetric heap first — a single range check against the
//! immutable heap geometry in the hot snapshot — and only then the data
//! segment.
//!
//! ## What is not symmetric
//!
//! - Objects defined in a shared library (DSO): §Memory Model says
//!   symmetric global/static objects "must not be defined in a DSO", and
//!   only the executable's own data segment is registered.
//! - Stack and `malloc` memory, thread-local storage, and read-only data
//!   (`const` objects live in `.rodata`, outside the writable segment).
//!
//! [`resolve`] reports such an address as [`Error::Usage`].
//!
//! ## The same-executable assumption
//!
//! The data-segment offset of a global variable is the same on every PE
//! only when every PE runs the same executable (SPMD). The bootstrap
//! checks that every PE registered a data segment of the same size and
//! fails initialization otherwise, but it cannot prove two different
//! executables with equal-sized segments lay their variables out
//! identically. MPMD jobs must therefore run one executable on every PE
//! for static/global symmetric data to be meaningful.

use crate::error::{Error, Result};

/// The symmetric region a [`SymAddr`] lies in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Segment {
    /// The symmetric heap (`shmem_malloc` / [`crate::symheap::malloc`]).
    Heap,
    /// The executable's data segment (`.data` + `.bss`: global and static
    /// variables; see [`crate::dataseg`]).
    Data,
}

/// A symmetric address: a region plus the byte offset from that region's
/// base.
///
/// The same `SymAddr` denotes the corresponding object on every PE.
/// Heap addresses can be built directly from an offset ([`Self::heap`], or
/// the `From<usize>` conversion every heap-offset caller of [`crate::rma`]
/// uses); data-segment addresses come only from [`resolve`], which checks
/// them against this PE's registered segment (every PE registered the same
/// size — the bootstrap enforces it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SymAddr {
    segment: Segment,
    offset: u64,
}

impl SymAddr {
    /// A symmetric-heap address `offset` bytes from the heap base.
    ///
    /// The offset is not checked against the heap capacity here (it never
    /// was for the offset-addressed [`crate::rma`] API); [`resolve`] does
    /// check, so pointer-addressed callers get the bound.
    pub const fn heap(offset: usize) -> Self {
        Self {
            segment: Segment::Heap,
            offset: offset as u64,
        }
    }

    /// A data-segment address; only [`resolve`] (and the crate's tests)
    /// construct these, after checking the range.
    pub(crate) const fn data(offset: u64) -> Self {
        Self {
            segment: Segment::Data,
            offset,
        }
    }

    /// The region this address lies in.
    pub const fn segment(self) -> Segment {
        self.segment
    }

    /// The byte offset from the region's base.
    pub const fn offset(self) -> u64 {
        self.offset
    }
}

/// A `usize` is a **symmetric-heap byte offset** (the addressing
/// [`crate::rma`] used before static data existed), so heap-offset
/// callers keep passing plain offsets. It is never a local address:
/// translate a local address with [`resolve`].
impl From<usize> for SymAddr {
    fn from(offset: usize) -> Self {
        Self::heap(offset)
    }
}

/// Resolve the local address range `[addr, addr + len)` to the symmetric
/// address of the corresponding object on every PE.
///
/// The symmetric heap is checked first with one range check against the
/// snapshot's immutable heap geometry (the hot path for `shmem_malloc`
/// data); the executable's data segment second. A range that lies in
/// neither region — or straddles a region boundary — is not a symmetric
/// object and is reported as [`Error::Usage`] (see the module docs for
/// what is excluded and why).
///
/// Snapshot read, no lock. Returns [`Error::NotInitialized`] before
/// [`crate::init::init`] and after [`crate::init::finalize`].
#[inline]
pub fn resolve(addr: usize, len: usize) -> Result<SymAddr> {
    crate::init::with_hot(|hot| {
        locate(
            addr,
            len,
            Region {
                base: hot.heap_base as usize,
                size: hot.heap_capacity,
            },
            Region {
                base: hot.data_base as usize,
                size: hot.data_size,
            },
        )
        .ok_or(Error::Usage(
            "address range is not a symmetric data object: it lies in neither \
             the symmetric heap nor the executable's data segment (objects in \
             shared libraries, on the stack, or in private heap memory are not \
             symmetric — OpenSHMEM 1.3 Memory Model)",
        ))
    })
}

/// One registered region's local geometry: `[base, base + size)`.
#[derive(Debug, Clone, Copy)]
struct Region {
    base: usize,
    size: usize,
}

impl Region {
    /// The offset of `[addr, addr + len)` inside this region, or `None`.
    ///
    /// One range check: the wrapping subtraction turns "below the base"
    /// into a huge offset, so `offset < size` alone rejects both sides,
    /// and `len <= size - offset` (no overflow — `offset < size`) bounds
    /// the end. An empty region (`size == 0`) contains nothing.
    #[inline(always)]
    fn offset_of(self, addr: usize, len: usize) -> Option<u64> {
        let offset = addr.wrapping_sub(self.base);
        (offset < self.size && len <= self.size - offset).then_some(offset as u64)
    }
}

/// The resolver's pure core: heap first, data segment second.
#[inline(always)]
fn locate(addr: usize, len: usize, heap: Region, data: Region) -> Option<SymAddr> {
    if let Some(offset) = heap.offset_of(addr, len) {
        return Some(SymAddr {
            segment: Segment::Heap,
            offset,
        });
    }
    data.offset_of(addr, len).map(SymAddr::data)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAP: Region = Region {
        base: 0x10_0000,
        size: 0x1000,
    };
    const DATA: Region = Region {
        base: 0x40_0000,
        size: 0x2000,
    };

    #[test]
    fn heap_ranges_resolve_to_heap_offsets() {
        assert_eq!(locate(0x10_0000, 8, HEAP, DATA), Some(SymAddr::heap(0)));
        assert_eq!(locate(0x10_0ff8, 8, HEAP, DATA), Some(SymAddr::heap(0xff8)));
        // The whole heap is one valid range.
        assert_eq!(
            locate(0x10_0000, 0x1000, HEAP, DATA),
            Some(SymAddr::heap(0))
        );
    }

    #[test]
    fn data_ranges_resolve_to_data_offsets() {
        assert_eq!(locate(0x40_0010, 16, HEAP, DATA), Some(SymAddr::data(0x10)));
        assert_eq!(
            locate(0x40_1ff0, 16, HEAP, DATA),
            Some(SymAddr::data(0x1ff0))
        );
        assert_eq!(SymAddr::data(4).segment(), Segment::Data);
    }

    #[test]
    fn ranges_outside_or_straddling_a_region_are_rejected() {
        // Below / above both regions.
        assert_eq!(locate(0x0f_fff8, 8, HEAP, DATA), None);
        assert_eq!(locate(0x10_1000, 8, HEAP, DATA), None);
        assert_eq!(locate(0x40_2000, 1, HEAP, DATA), None);
        // Straddling the heap end and the data start.
        assert_eq!(locate(0x10_0ffc, 8, HEAP, DATA), None);
        assert_eq!(locate(0x3f_fffc, 8, HEAP, DATA), None);
        // A length that would overflow the address space.
        assert_eq!(locate(0x10_0008, usize::MAX, HEAP, DATA), None);
        // An address far below the base wraps to a huge offset.
        assert_eq!(locate(0, 8, HEAP, DATA), None);
    }

    #[test]
    fn an_empty_data_segment_contains_nothing() {
        let empty = Region { base: 0, size: 0 };
        assert_eq!(locate(0, 0, HEAP, empty), None);
        assert_eq!(locate(0x40_0000, 8, HEAP, empty), None);
        assert_eq!(locate(0x10_0000, 8, HEAP, empty), Some(SymAddr::heap(0)));
    }

    #[test]
    fn usize_converts_as_a_heap_offset() {
        let addr: SymAddr = 0x40_usize.into();
        assert_eq!(addr, SymAddr::heap(0x40));
        assert_eq!(addr.segment(), Segment::Heap);
        assert_eq!(addr.offset(), 0x40);
    }

    #[test]
    fn resolve_fails_before_init() {
        assert!(matches!(resolve(0x1000, 8), Err(Error::NotInitialized)));
    }
}

#[cfg(test)]
mod dvm_tests {
    use super::*;

    /// Initialized (non-zero) statics land in `.data`, zeroed ones in
    /// `.bss`: one of each, plus an AMO target.
    static mut IN_DATA: [u64; 16] = [u64::MAX; 16];
    static mut IN_BSS: [u64; 16] = [0; 16];
    static mut COUNTER: u64 = 0;

    fn read_static(ptr: *const u64, len: usize) -> Vec<u64> {
        // SAFETY: `ptr` is one of the statics above, valid for `len`
        // elements; the volatile reads observe peers' transport writes.
        (0..len)
            .map(|i| unsafe { std::ptr::read_volatile(ptr.add(i)) })
            .collect()
    }

    /// Run under a PMIx DVM with at least 2 PEs (np 3 exercises distinct
    /// left/right neighbours). Asserts that a `.data` static, a `.bss`
    /// static and a heap block resolve to the expected regions; that a
    /// stack address does not resolve; that `put` into the right
    /// neighbour's statics is visible locally on that neighbour after the
    /// barrier, and `get` reads this PE's own data back; and that a strict
    /// AMO (`atomic_add`) on PE 0's static counter from every PE sums to
    /// `n(n+1)/2`. What it does NOT prove: anything about DSO data (not
    /// registered by design), or AMO behaviour on a transport other than
    /// the one the DVM runs.
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 PEs"]
    fn dvm_static_data_put_get_and_amo() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let right = (pe + 1) % n;
        let left = (pe + n - 1) % n;
        const LEN: usize = 16;
        let bytes = LEN * std::mem::size_of::<u64>();

        let data_ptr = (&raw mut IN_DATA).cast::<u64>();
        let bss_ptr = (&raw mut IN_BSS).cast::<u64>();
        let counter_ptr = &raw mut COUNTER;
        let data_addr = resolve(data_ptr as usize, bytes).expect(".data static resolves");
        let bss_addr = resolve(bss_ptr as usize, bytes).expect(".bss static resolves");
        let counter_addr = resolve(counter_ptr as usize, 8).expect("counter resolves");
        assert_eq!(data_addr.segment(), Segment::Data);
        assert_eq!(bss_addr.segment(), Segment::Data);
        let heap = crate::symheap::malloc(bytes).expect("heap block");
        let heap_addr = resolve(heap.as_addr(), bytes).expect("heap block resolves");
        let heap_offset = heap
            .offset_from(crate::symheap::heap_base().expect("heap base"))
            .expect("offset");
        assert_eq!(heap_addr, SymAddr::heap(heap_offset));
        let on_stack = [0_u64; 4];
        assert!(matches!(
            resolve(on_stack.as_ptr() as usize, 32),
            Err(Error::Usage(_))
        ));
        // Every PE's targets are initialized before any put lands.
        crate::init::barrier_all_oob().expect("setup barrier");

        let pattern: Vec<u64> = (0..LEN).map(|i| (pe * 1000 + i) as u64).collect();
        crate::rma::put(right, &pattern, data_addr).expect("put into .data static");
        crate::rma::put(right, &pattern, bss_addr).expect("put into .bss static");
        crate::rma::put(right, &pattern, heap_addr).expect("put into heap block");
        crate::rma::atomic_add::<u64>(0, counter_addr, pe as u64 + 1).expect("AMO on a static");
        // quiet + all-PE fence, driving transport progress while waiting.
        crate::init::barrier_all_oob().expect("completion barrier");

        let expected: Vec<u64> = (0..LEN).map(|i| (left * 1000 + i) as u64).collect();
        assert_eq!(read_static(data_ptr, LEN), expected, ".data static");
        assert_eq!(read_static(bss_ptr, LEN), expected, ".bss static");
        let heap_local = crate::symheap::malloc_local_ptr(heap).expect("heap pointer");
        assert_eq!(
            read_static(heap_local.cast::<u64>(), LEN),
            expected,
            "heap block"
        );
        assert_eq!(
            crate::rma::get::<u64>(right, data_addr, LEN).expect("get .data"),
            pattern
        );
        assert_eq!(
            crate::rma::get::<u64>(right, bss_addr, LEN).expect("get .bss"),
            pattern
        );
        if pe == 0 {
            let total = (n * (n + 1) / 2) as u64;
            assert_eq!(read_static(counter_ptr, 1), vec![total], "AMO sum");
        }
        crate::init::barrier_all_oob().expect("exit barrier");
        crate::init::finalize().expect("PMIx finalize");
    }
}
