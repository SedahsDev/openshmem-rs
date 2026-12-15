//! Symmetric heap routines beyond malloc/free: `shmem_realloc`,
//! `shmem_align`, `shmem_calloc` and the deprecated aliases
//! (1.4 §shmem_malloc, §shmem_calloc).
//!
//! Barrier placement is the 1.4 text, not 1.3's "call `shmem_barrier_all`
//! before returning" (v1.3 `shmem_malloc.tex`, which did not say whether
//! the barrier was on entry, on exit, or both). v1.4 `shmem_malloc.tex`
//! (the paragraph that begins "Each of these routines includes at least
//! one call"):
//!
//! - `shmem_malloc` and `shmem_align` call a barrier on **exit**
//!   ([`crate::malloc_impl`], [`align_impl`] — unchanged code path).
//! - `shmem_free` calls a barrier on **entry**, before the free
//!   ([`crate::free_impl`]), so a peer's in-flight default-context put
//!   completes before the offset can be reused.
//! - `shmem_realloc` may call barriers on both entry and exit, depending
//!   on whether an existing allocation is modified and whether new memory
//!   is allocated. A NULL `ptr` is malloc (exit only). A zero `size` with
//!   a non-NULL `ptr` is free (entry only). Every other call modifies an
//!   existing allocation, so it barriers on entry **before** the core
//!   resize — a moving realloc copies there, and the copy must see puts
//!   the entry barrier completed — and on exit, so new memory is usable
//!   on other PEs when the call returns (the malloc reason for an exit
//!   barrier; `examples/realloc_align.c` reads the peer's block with no
//!   further barrier). The entry barrier is not conditional on the move:
//!   the move decision is inside the core, after the copy, and every PE
//!   must take the same barrier count from the arguments alone.
//!
//! `shmem_calloc` barriers on **exit** (§shmem_calloc), including the NULL
//! paths (either argument 0, `count * size` overflow, exhaustion). v1.5
//! later skips the barrier when an argument is 0; this slice is 1.4, and
//! the barrier on every path is what keeps the collective consistent
//! (issue #137). Overflow is `checked_mul`, never a wrapped size passed
//! to the allocator: a wrapped size would allocate on this PE while a PE
//! that took the NULL path barriered or skipped differently.
//!
//! The barrier is `shmem::barrier::barrier_all`. It quiets only the
//! default context (there is one context until slice 18). The user must
//! have no pending operation on another context against a block passed to
//! `shmem_free` or `shmem_realloc` (1.4 §shmem_malloc).
//!
//! NULL symmetry rests on the core allocator's determinism contract (see
//! the `openshmem::symheap` module docs): given identical call sequences on
//! every PE, a request either succeeds at the same offset everywhere or
//! fails with `Error::HeapExhausted` everywhere. That is the ONLY error
//! mapped to NULL; any other core error (not initialized, an address that
//! is not a live allocation, an invalid alignment, a poisoned lock) is
//! fatal, never a local-only NULL.

use std::ffi::c_void;

use shmem::error::{Error, Result};
use shmem::symheap::SymPtr;

use crate::{check, fatal, free_impl, malloc_impl};

/// Map a core allocation result to the C return value: the address,
/// NULL for [`Error::HeapExhausted`] only, fatal for every other error.
pub(crate) fn allocation(routine: &str, result: Result<SymPtr>) -> *mut c_void {
    match result {
        Ok(ptr) => ptr.as_addr() as *mut c_void,
        Err(Error::HeapExhausted) => std::ptr::null_mut(),
        Err(error) => fatal(routine, error),
    }
}

/// §shmem_realloc. Each branch's barrier count is a function of the
/// arguments alone (see the module docs), so every PE takes the same
/// barriers.
fn realloc_impl(routine: &str, ptr: *mut c_void, size: usize) -> *mut c_void {
    if ptr.is_null() {
        // Behaves as malloc: exit barrier only, inside malloc_impl.
        return malloc_impl(routine, size);
    }
    if size == 0 {
        // Frees: entry barrier only, inside free_impl.
        free_impl(routine, ptr);
        return std::ptr::null_mut();
    }
    // Existing allocation is modified. Entry barrier before the core
    // call, which may copy the old block and then free it.
    check(routine, shmem::barrier::barrier_all());
    let result = allocation(
        routine,
        shmem::symheap::realloc(SymPtr::from_addr(ptr as usize), size),
    );
    // Exit barrier: new memory (a move or a growth), and the shrunk
    // block, are done on every PE when this returns.
    check(routine, shmem::barrier::barrier_all());
    result
}

/// §shmem_align: a block of at least `size` bytes whose address is a
/// multiple of `alignment`, then the exit barrier. A zero `size` yields
/// NULL, as `shmem_malloc(0)` does, and still barriers. `alignment` must
/// be a power of two (fatal otherwise); an alignment above the heap's
/// base alignment (`shmem::symheap::base_alignment_for` of the capacity,
/// at most 1 GiB), which every PE's heap base is a multiple of, is
/// exhaustion (NULL on every PE, #101) — see `SymHeap::align` in the core.
fn align_impl(routine: &str, alignment: usize, size: usize) -> *mut c_void {
    let ptr = if size == 0 {
        std::ptr::null_mut()
    } else {
        allocation(routine, shmem::symheap::align(alignment, size))
    };
    check(routine, shmem::barrier::barrier_all());
    ptr
}

/// `void *shmem_calloc(size_t count, size_t size)` (1.4 §shmem_calloc).
///
/// Collective. The block is `count * size` bytes, all bits zero, aligned
/// as `shmem_malloc` is (suitable for any type). NULL if either argument
/// is 0, if the product overflows, or if the allocation fails. The exit
/// barrier runs on those paths too.
fn calloc_impl(count: usize, size: usize) -> *mut c_void {
    let ptr = match count.checked_mul(size) {
        // Either argument is 0 (product 0) or the product overflows.
        // Do not call the allocator: a wrapped size is a different
        // allocation, and `malloc(0)` is a fatal usage error in the core.
        Some(0) | None => std::ptr::null_mut(),
        Some(nbytes) => {
            let ptr = allocation("shmem_calloc", shmem::symheap::malloc(nbytes));
            if !ptr.is_null() {
                // SAFETY: `malloc` returned a live block of at least
                // `nbytes` bytes in this PE's heap, mapped writable for
                // the life of the heap. Zeroing is a local store of the
                // user-visible object; no second heap path and no scratch
                // taken from the user heap. It happens before the exit
                // barrier, so a peer that reads after calloc returns sees
                // zeros. Count is in bytes (`*mut u8`), not `c_void`s.
                unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, nbytes) };
            }
            ptr
        }
    };
    check("shmem_calloc", shmem::barrier::barrier_all());
    ptr
}

/// `void *shmem_realloc(void *ptr, size_t size)`.
///
/// # Safety
///
/// `ptr` must be NULL or a live pointer returned by a symmetric heap
/// allocation routine on this PE (a non-live address terminates the job);
/// every PE must pass its corresponding pointer and the same `size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    realloc_impl("shmem_realloc", ptr, size)
}

/// `void *shmem_align(size_t alignment, size_t size)`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_align(alignment: usize, size: usize) -> *mut c_void {
    align_impl("shmem_align", alignment, size)
}

/// `void *shmem_calloc(size_t count, size_t size)`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_calloc(count: usize, size: usize) -> *mut c_void {
    calloc_impl(count, size)
}

/// `void *shrealloc(void *ptr, size_t size)` — deprecated since 1.2.
///
/// # Safety
///
/// As [`shmem_realloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shrealloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    realloc_impl("shrealloc", ptr, size)
}

/// `void *shmemalign(size_t alignment, size_t size)` — deprecated since 1.2.
#[unsafe(no_mangle)]
pub extern "C" fn shmemalign(alignment: usize, size: usize) -> *mut c_void {
    align_impl("shmemalign", alignment, size)
}
