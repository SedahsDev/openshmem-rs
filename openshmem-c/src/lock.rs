//! Distributed locks (§shmem_lock): `shmem_set_lock`, `shmem_clear_lock`,
//! `shmem_test_lock` on a symmetric `long`.
//!
//! Each routine resolves `lock` through [`crate::symmetric_address`] (heap
//! or data segment; anything else terminates the job) and calls the core
//! [`shmem::lock`] module, which documents the FCFS queue-lock algorithm,
//! the lock-word encoding (home PE 0) and its correctness argument. The
//! lock must be zero on every PE before its first use and be accessed only
//! by these routines (§shmem_lock notes).

use std::ffi::{c_int, c_long, c_void};

use crate::{check, symmetric_address};

// The lock is a C `long`, which the core encodes as two 32-bit words
// (LP64: the only data model the library builds for).
const _: () = assert!(size_of::<c_long>() == shmem::lock::LOCK_BYTES);

/// Resolve `lock` to its symmetric address (fatal when it is not an
/// 8-byte symmetric object).
fn lock_address(routine: &str, lock: *mut c_long) -> shmem::addr::SymAddr {
    symmetric_address(routine, lock.cast::<c_void>(), size_of::<c_long>())
}

/// `void shmem_set_lock(volatile long *lock)` — waits until the lock is
/// free and sets it; waiting PEs acquire it first-come, first-served
/// (§shmem_set_lock).
///
/// # Safety
///
/// `lock` must be a naturally aligned symmetric `long` (heap or a
/// global/static variable; checked, a violation terminates the job) that
/// is zero on every PE before its first use and is accessed only through
/// the lock routines while any PE uses it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_set_lock(lock: *mut c_long) {
    const ROUTINE: &str = "shmem_set_lock";
    let lock = lock_address(ROUTINE, lock);
    check(ROUTINE, shmem::lock::set_lock(lock));
}

/// `void shmem_clear_lock(volatile long *lock)` — completes this PE's
/// outstanding puts and AMOs (a quiet) and then releases the lock
/// (§shmem_clear_lock).
///
/// # Safety
///
/// As [`shmem_set_lock`]; the lock must be held by this PE.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_clear_lock(lock: *mut c_long) {
    const ROUTINE: &str = "shmem_clear_lock";
    let lock = lock_address(ROUTINE, lock);
    check(ROUTINE, shmem::lock::clear_lock(lock));
}

/// `int shmem_test_lock(volatile long *lock)` — sets the lock only if it
/// is clear, without waiting: returns `0` when this call set it and `1`
/// when it was already set (§shmem_test_lock).
///
/// # Safety
///
/// As [`shmem_set_lock`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_test_lock(lock: *mut c_long) -> c_int {
    const ROUTINE: &str = "shmem_test_lock";
    let lock = lock_address(ROUTINE, lock);
    if check(ROUTINE, shmem::lock::test_lock(lock)) {
        0
    } else {
        1
    }
}
