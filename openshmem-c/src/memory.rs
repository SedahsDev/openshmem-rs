//! Symmetric heap routines beyond malloc/free: `shmem_realloc`,
//! `shmem_align` and their deprecated aliases (1.3 §shmem_malloc).
//!
//! Every routine here performs the implicit `shmem_barrier_all` before
//! returning, through the same native engine `shmem_malloc` uses
//! (`shmem::barrier::barrier_all`, #75). For `shmem_realloc` that is
//! §shmem_malloc's own rule ("The shmem_malloc, shmem_free, and
//! shmem_realloc routines ... Each of these routines call the
//! shmem_barrier_all routine before returning"). That sentence does not
//! name `shmem_align`; `shmem_align` barriers too because #70 requires it
//! ("malloc/free/realloc (and align) each call `shmem_barrier_all`").
//! The barrier runs on every path — NULL results included — so every PE
//! participates.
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

/// §shmem_realloc: NULL `ptr` behaves as malloc; zero `size` with a
/// non-NULL `ptr` frees (returning NULL); otherwise resize, possibly
/// moving, with the block unchanged when NULL is returned. Each branch
/// ends in exactly one implicit barrier.
fn realloc_impl(routine: &str, ptr: *mut c_void, size: usize) -> *mut c_void {
    if ptr.is_null() {
        return malloc_impl(routine, size);
    }
    if size == 0 {
        free_impl(routine, ptr);
        return std::ptr::null_mut();
    }
    let result = allocation(
        routine,
        shmem::symheap::realloc(SymPtr::from_addr(ptr as usize), size),
    );
    check(routine, shmem::barrier::barrier_all());
    result
}

/// §shmem_align: a block of at least `size` bytes whose address is a
/// multiple of `alignment`, then the implicit barrier. A zero `size`
/// yields NULL, as `shmem_malloc(0)` does. `alignment` must be a power of
/// two (fatal otherwise); an alignment above the heap's base alignment
/// (`shmem::symheap::base_alignment_for` of the capacity, at most 1 GiB),
/// which every PE's heap base is a multiple of, is exhaustion (NULL on
/// every PE, #101) — see `SymHeap::align` in the core.
fn align_impl(routine: &str, alignment: usize, size: usize) -> *mut c_void {
    let ptr = if size == 0 {
        std::ptr::null_mut()
    } else {
        allocation(routine, shmem::symheap::align(alignment, size))
    };
    check(routine, shmem::barrier::barrier_all());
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
