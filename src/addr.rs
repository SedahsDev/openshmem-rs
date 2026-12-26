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
//! a [`SymAddr`]: the C shim calls it for the symmetric argument of every
//! routine that communicates — RMA (blocking, `_nbi`, strided), AMOs,
//! locks and the collectives' `dest`. Routines that only touch local
//! memory or the allocator do not: the point-to-point waits poll `ivar`
//! where it is, and `shmem_free` / `shmem_realloc` look their pointer up
//! in the allocator's live-allocation table; the query routines
//! (`shmem_addr_accessible`, `shmem_ptr`) use the same region lookup as a
//! query, without the usage error.
//! It checks the symmetric heap first — a single range check against the
//! immutable heap geometry in the hot snapshot — and only then the data
//! segment.
//!
//! ## What is not symmetric
//!
//! - Objects defined in a shared library (DSO): §Memory Model says
//!   symmetric global/static objects "must not be defined in a DSO", and
//!   only the executable's own data segment is registered.
//! - Stack and `malloc` memory, thread-local storage, and read-only data:
//!   `const` objects live in `.rodata`, or in `.data.rel.ro` when they
//!   need a load-time relocation (`int *const p = &x;`), and that section
//!   lies in the `PT_GNU_RELRO` range [`crate::dataseg`] drops. That range
//!   is removed from the writable `PT_LOAD` and its start is rounded down
//!   to a page boundary, so whether any RELRO byte is registered depends on
//!   the layout: when RELRO is a prefix of that `PT_LOAD` and its end is not
//!   page-aligned, the round-down can include trailing RELRO bytes; when
//!   RELRO ends page-aligned (gcc 14 `-fPIE -pie -z relro` does this) no
//!   RELRO byte is registered; and when RELRO is its own writable `PT_LOAD`
//!   it is skipped whole and the round-down applies to the next segment's
//!   start, so the extra bytes are a gap that is not RELRO (see
//!   `src/dataseg.rs` tests `gnu_ld_layout_drops_the_leading_relro_part`
//!   and `lld_layout_skips_the_relro_segment`; `openshmem-c/README.md`
//!   "const objects are not symmetric" has the same text).
//!
//! [`resolve`] reports such an address as [`Error::Usage`].
//!
//! ## Zero-length ranges (1.3 Annex C)
//!
//! Annex C, "Use of NULL pointers with non-zero len specified": "len is 0,
//! pointer is NULL: supported" and "len is 0, pointer is not NULL:
//! supported". So [`resolve`] accepts a zero-length range at ANY address.
//! Inside a region it resolves as usual (a `shmem_collect` member that
//! contributes zero elements still receives into its `dest`); anywhere
//! else — NULL, the stack, private memory — it resolves to the **empty
//! address**, one past the end of the user-visible symmetric heap
//! (`SymAddr::heap(capacity)`), where no user byte lies. The collective
//! framework's bounds check against the user heap capacity accepts that
//! address for zero bytes and rejects it for any non-zero length, so a
//! zero-length `dest` whose call later turns out to need bytes (a
//! `shmem_collect` whose exchanged total is non-zero) is a usage error
//! raised before anything is written. A non-zero length at an address
//! outside both regions, NULL included, stays [`Error::Usage`] (Annex C:
//! "len is not 0, pointer is NULL: undefined behavior").
//!
//! ## Same-executable symmetry (#76)
//!
//! The data-segment offset of a global variable is the same on two PEs
//! only when they run the same executable: static objects are symmetric
//! "between processes running from the same executable file", heap
//! objects "across the same or different executable files"
//! (§shmem_addr_accessible). The bootstrap exchanges each PE's
//! [`crate::exeid::ExecutableId`] and records per peer whether it matches
//! this PE's. Under an MPMD launch a peer running a different executable
//! is reachable for symmetric-heap addresses only: [`pe_accessible`]
//! reports it as 0 (§shmem_pe_accessible), [`addr_accessible`] reports a
//! data-segment address on it as 0, and RMA/AMO to a data-segment address
//! on it fail with [`Error::Usage`] (see `crate::rma`). What the identity
//! does and does not detect is listed in [`crate::exeid`].
//!
//! ## Query routines
//!
//! [`pe_accessible`], [`addr_accessible`] and [`local_pointer`] back the C
//! `shmem_pe_accessible`, `shmem_addr_accessible` and `shmem_ptr`. They
//! are queries: an address that is not symmetric or a PE that is not in
//! the job yields `false` / `None`, never an error.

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
/// A heap `SymAddr` denotes the corresponding object on every PE of the
/// job. A data-segment `SymAddr` denotes it only on PEs running this
/// PE's executable (§shmem_addr_accessible; see the module docs): on any
/// other PE the offset is meaningless, and [`crate::rma`] refuses it.
/// Heap addresses can be built directly from an offset ([`Self::heap`], or
/// the `From<usize>` conversion every heap-offset caller of [`crate::rma`]
/// uses); data-segment addresses come only from [`resolve`], which checks
/// them against this PE's registered segment (PEs of one executable
/// registered the same size — the bootstrap enforces it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SymAddr {
    segment: Segment,
    offset: u64,
}

impl SymAddr {
    /// A symmetric-heap address `offset` bytes from the heap base.
    ///
    /// The offset is not checked against the heap capacity here; every
    /// [`crate::rma`] routine bounds `[offset, + len)` by the user-visible
    /// heap at the call (an offset into the library's internal block past
    /// the capacity is refused there), and [`resolve`] bounds the
    /// pointer-addressed callers.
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

/// Resolve the local address range `[addr, addr + len)` to its symmetric
/// address: for a heap range, the corresponding object on every PE; for a
/// data-segment range, the corresponding object on the PEs running this
/// executable only (see [`SymAddr`]).
///
/// The symmetric heap is checked first with one range check against the
/// snapshot's immutable heap geometry (the hot path for `shmem_malloc`
/// data); the executable's data segment second. A range that lies in
/// neither region — or straddles a region boundary — is not a symmetric
/// object and is reported as [`Error::Usage`] (see the module docs for
/// what is excluded and why), except a zero-length one: `len == 0` is
/// valid at any address, NULL included (1.3 Annex C), and resolves to the
/// empty address past the user heap when `addr` is outside both regions
/// (module docs, "Zero-length ranges").
///
/// Snapshot read, no lock. Returns [`Error::NotInitialized`] before
/// [`crate::init::init`] and after [`crate::init::finalize`].
#[inline]
pub fn resolve(addr: usize, len: usize) -> Result<SymAddr> {
    crate::init::with_hot(|hot| {
        locate_in(hot, addr, len).ok_or(Error::Usage(
            "address range is not a symmetric data object: it lies in neither \
             the symmetric heap nor the executable's data segment (objects in \
             shared libraries, on the stack, or in private heap memory are not \
             symmetric — OpenSHMEM 1.3 Memory Model)",
        ))
    })
}

/// [`locate`] against this PE's registered regions in the hot snapshot.
#[inline(always)]
fn locate_in(hot: &crate::init::HotContext, addr: usize, len: usize) -> Option<SymAddr> {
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
}

/// Whether an address in `segment` is accessible on a peer, given
/// whether that peer runs this PE's executable: heap objects always,
/// data-segment (static) objects only within one executable
/// (§shmem_addr_accessible). The one rule both [`addr_accessible`] and the
/// RMA/AMO guard in `crate::rma` apply.
#[inline(always)]
pub(crate) fn segment_accessible(segment: Segment, same_executable: bool) -> bool {
    segment == Segment::Heap || same_executable
}

/// The peer-connection flag for `pe`, or `None` when `pe` is not in the
/// job.
#[inline]
fn same_executable(hot: &crate::init::HotContext, pe: usize) -> Option<bool> {
    hot.peers
        .get(pe)
        .and_then(Option::as_ref)
        .map(|peer| peer.same_executable)
}

/// §shmem_pe_accessible: `true` iff `pe` is in the job and runs the same
/// executable as this PE (always `true` for this PE itself).
///
/// Every PE in the job has a connected endpoint after the bootstrap (init
/// fails otherwise), so "in the job" is also "reachable". The executable
/// comparison is [`crate::exeid::ExecutableId`] equality, with the
/// detection limits that module lists.
///
/// Snapshot read, no lock. Returns [`Error::NotInitialized`] before
/// [`crate::init::init`] and after [`crate::init::finalize`].
pub fn pe_accessible(pe: usize) -> Result<bool> {
    crate::init::with_hot(|hot| Ok(same_executable(hot, pe) == Some(true)))
}

/// §shmem_addr_accessible: `true` iff the byte at local address `addr`
/// lies in a symmetric region ([`resolve`]: the heap, or the executable's
/// data segment) AND `pe` is in the job AND that region is accessible on
/// `pe` ([`crate::addr`] module docs: a data-segment address only when
/// `pe` runs this executable).
///
/// The routine has no length argument, so only the byte at `addr` is
/// checked. A non-symmetric address (stack, private heap, a DSO's data,
/// NULL) is `false`, not an error.
///
/// Snapshot read, no lock. Returns [`Error::NotInitialized`] before
/// [`crate::init::init`] and after [`crate::init::finalize`].
pub fn addr_accessible(addr: usize, pe: usize) -> Result<bool> {
    crate::init::with_hot(|hot| {
        Ok(match (same_executable(hot, pe), locate_in(hot, addr, 1)) {
            (Some(same), Some(target)) => segment_accessible(target.segment(), same),
            _ => false,
        })
    })
}

/// §shmem_ptr: the local address through which ordinary loads and stores
/// reach the symmetric object at local address `addr` on PE `pe`, or
/// `None` when there is none.
///
/// - `pe` is this PE and the byte at `addr` is symmetric ([`resolve`]):
///   `Some(addr)` — the object itself.
/// - `pe` is a peer: `None`. Neither backend maps a peer's registered
///   regions into this process (UCX `ucp_rkey_ptr` mapping of
///   shared-memory-backed heaps is a follow-up), and §shmem_ptr requires
///   NULL whenever load/store access is not available.
/// - `addr` not symmetric, or `pe` not in the job: `None` (a query, never
///   an error).
///
/// The returned address is this PE's own object, so nothing is mapped or
/// needs releasing at finalize.
///
/// Snapshot read, no lock. Returns [`Error::NotInitialized`] before
/// [`crate::init::init`] and after [`crate::init::finalize`].
pub fn local_pointer(addr: usize, pe: usize) -> Result<Option<usize>> {
    crate::init::with_hot(|hot| {
        if pe != hot.rank as usize {
            return Ok(None);
        }
        Ok(locate_in(hot, addr, 1).map(|_| addr))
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

/// The resolver's pure core: heap first, data segment second, then the
/// zero-length rule (1.3 Annex C; module docs): an empty range outside
/// both regions is the empty address one past the end of `heap`.
#[inline(always)]
fn locate(addr: usize, len: usize, heap: Region, data: Region) -> Option<SymAddr> {
    if let Some(offset) = heap.offset_of(addr, len) {
        return Some(SymAddr {
            segment: Segment::Heap,
            offset,
        });
    }
    if let Some(offset) = data.offset_of(addr, len) {
        return Some(SymAddr::data(offset));
    }
    (len == 0).then_some(SymAddr::heap(heap.size))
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
        // The top of the address space: `addr + len` is never computed.
        assert_eq!(locate(usize::MAX, 1, HEAP, DATA), None);
    }

    #[test]
    fn an_empty_data_segment_contains_nothing() {
        let empty = Region { base: 0, size: 0 };
        assert_eq!(locate(0, 1, HEAP, empty), None);
        assert_eq!(locate(0x40_0000, 8, HEAP, empty), None);
        assert_eq!(locate(0x10_0000, 8, HEAP, empty), Some(SymAddr::heap(0)));
    }

    /// 1.3 Annex C: "len is 0, pointer is NULL: supported" and "len is 0,
    /// pointer is not NULL: supported". A zero-length range inside a
    /// region keeps its real address (heap end-of-region included: the
    /// one-past-the-end address IS the empty address); anywhere else —
    /// NULL, between or past the regions, the top of the address space —
    /// it is the empty address `heap(HEAP.size)`; a non-zero length there
    /// is still rejected ("len is not 0, pointer is NULL: undefined").
    #[test]
    fn zero_length_ranges_resolve_at_any_address() {
        let end = SymAddr::heap(HEAP.size);
        assert_eq!(locate(0x10_0010, 0, HEAP, DATA), Some(SymAddr::heap(0x10)));
        assert_eq!(locate(0x40_0010, 0, HEAP, DATA), Some(SymAddr::data(0x10)));
        assert_eq!(locate(0x10_1000, 0, HEAP, DATA), Some(end));
        for outside in [0, 0x20_0000, 0x40_2000, usize::MAX] {
            assert_eq!(locate(outside, 0, HEAP, DATA), Some(end), "{outside:#x}");
            assert_eq!(locate(outside, 1, HEAP, DATA), None, "{outside:#x}");
        }
        let no_data = Region { base: 0, size: 0 };
        assert_eq!(locate(0, 0, HEAP, no_data), Some(end));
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

    #[test]
    fn heap_is_accessible_across_executables_static_data_only_within_one() {
        assert!(segment_accessible(Segment::Heap, true));
        assert!(segment_accessible(Segment::Heap, false));
        assert!(segment_accessible(Segment::Data, true));
        assert!(!segment_accessible(Segment::Data, false));
    }

    #[test]
    fn queries_fail_before_init() {
        assert!(matches!(pe_accessible(0), Err(Error::NotInitialized)));
        assert!(matches!(
            addr_accessible(0x1000, 0),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(
            local_pointer(0x1000, 0),
            Err(Error::NotInitialized)
        ));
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
            crate::rma::fetch::<u64>(right, data_addr, LEN).expect("get .data"),
            pattern
        );
        assert_eq!(
            crate::rma::fetch::<u64>(right, bss_addr, LEN).expect("get .bss"),
            pattern
        );
        if pe == 0 {
            let total = (n * (n + 1) / 2) as u64;
            assert_eq!(read_static(counter_ptr, 1), vec![total], "AMO sum");
        }
        crate::init::barrier_all_oob().expect("exit barrier");
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Run under a PMIx DVM with at least 2 PEs, SPMD (one executable).
    /// Asserts the query answers of [`pe_accessible`], [`addr_accessible`]
    /// and [`local_pointer`] for every PE of the job: every PE (this one
    /// included) runs the same executable, so every in-range PE is
    /// accessible and out-of-range PE numbers are not; a heap block and a
    /// `.data` static are accessible on every PE, a stack array and address
    /// 0 on none; `local_pointer` returns the object itself for this PE and
    /// `None` for every peer and for non-symmetric addresses. What it does
    /// NOT prove: the different-executable answers (MPMD; covered by
    /// `openshmem-c/tools/data_segment_checks.sh`).
    #[test]
    #[ignore = "requires a PMIx DVM with at least 2 PEs"]
    fn dvm_access_queries_spmd() {
        crate::init::init().expect("PMIx init");
        let pe = crate::init::my_pe().expect("rank") as usize;
        let n = crate::init::n_pes().expect("size");
        let data = (&raw mut IN_DATA) as usize;
        let heap = crate::symheap::malloc(64).expect("heap block").as_addr();
        let on_stack = [0_u64; 4];
        let stack = on_stack.as_ptr() as usize;
        for other in 0..n {
            assert!(pe_accessible(other).expect("query"), "PE {other}");
            assert!(
                addr_accessible(data, other).expect("query"),
                "static on {other}"
            );
            assert!(
                addr_accessible(heap, other).expect("query"),
                "heap on {other}"
            );
            assert!(
                !addr_accessible(stack, other).expect("query"),
                "stack on {other}"
            );
            assert!(
                !addr_accessible(0, other).expect("query"),
                "NULL on {other}"
            );
            let expected = |addr| (other == pe).then_some(addr);
            assert_eq!(local_pointer(heap, other).expect("query"), expected(heap));
            assert_eq!(local_pointer(data, other).expect("query"), expected(data));
            assert_eq!(local_pointer(stack, other).expect("query"), None);
        }
        for out_of_range in [n, n + 1, usize::MAX] {
            assert!(!pe_accessible(out_of_range).expect("query"));
            assert!(!addr_accessible(heap, out_of_range).expect("query"));
            assert_eq!(local_pointer(heap, out_of_range).expect("query"), None);
        }
        crate::init::barrier_all_oob().expect("exit barrier");
        crate::init::finalize().expect("PMIx finalize");
    }
}
