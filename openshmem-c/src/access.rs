//! Accessibility queries and direct pointers: `shmem_pe_accessible`,
//! `shmem_addr_accessible` and `shmem_ptr` (1.3 §shmem_pe_accessible,
//! §shmem_addr_accessible, §shmem_ptr).
//!
//! All three are thin translations onto the core queries in
//! `shmem::addr` (`pe_accessible`, `addr_accessible`, `local_pointer`),
//! which answer from the bootstrap's per-peer executable identity (#76):
//! heap objects are accessible on every PE, static objects only on PEs
//! running the same executable. They are queries: a negative or
//! out-of-range PE, or an address that is not symmetric, yields 0 / NULL
//! instead of terminating the job. Calling them outside
//! `shmem_init`..`shmem_finalize` is fatal, like every other routine.

use std::ffi::{c_int, c_void};

use crate::check;

/// A C PE number as the core's `usize`; a negative PE maps to
/// `usize::MAX`, which is never in the job, so the queries answer 0/NULL
/// for it.
fn query_pe(pe: c_int) -> usize {
    usize::try_from(pe).unwrap_or(usize::MAX)
}

/// `int shmem_pe_accessible(int pe)`.
///
/// 1 iff `pe` is a PE of the job running the same executable as the
/// calling PE (§shmem_pe_accessible), else 0.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_pe_accessible(pe: c_int) -> c_int {
    c_int::from(check(
        "shmem_pe_accessible",
        shmem::addr::pe_accessible(query_pe(pe)),
    ))
}

/// `int shmem_addr_accessible(const void *addr, int pe)`.
///
/// 1 iff `addr` is a symmetric data object on the calling PE (heap, or a
/// global/static variable of the executable) that is accessible on `pe`
/// (§shmem_addr_accessible: heap objects across executables, static
/// objects only within the same executable), else 0. Only the byte at
/// `addr` is checked; `addr` is never dereferenced.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_addr_accessible(addr: *const c_void, pe: c_int) -> c_int {
    c_int::from(check(
        "shmem_addr_accessible",
        shmem::addr::addr_accessible(addr as usize, query_pe(pe)),
    ))
}

/// `void *shmem_ptr(const void *dest, int pe)`.
///
/// §shmem_ptr: non-NULL only when the object is reachable by ordinary
/// loads and stores. That is `dest` itself when `pe` is the calling PE and
/// `dest` is symmetric; NULL for every peer (no backend maps a peer's
/// symmetric regions into this process yet) and for non-symmetric `dest`
/// or a PE not in the job. Nothing is mapped, so finalize has nothing to
/// release. `dest` is never dereferenced.
///
/// The returned pointer is the core's answer (`local_pointer`'s address),
/// not `dest` re-derived here, so a core that maps peer memory returns
/// the mapped address unchanged.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_ptr(dest: *const c_void, pe: c_int) -> *mut c_void {
    match check(
        "shmem_ptr",
        shmem::addr::local_pointer(dest as usize, query_pe(pe)),
    ) {
        Some(addr) => std::ptr::with_exposed_provenance_mut(addr),
        None => std::ptr::null_mut(),
    }
}
