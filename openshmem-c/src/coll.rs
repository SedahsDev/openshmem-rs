//! Collective routines (1.3 §Collective Routines) over the core's native
//! engine (`shmem::barrier`, #75).
//!
//! The work arrays (`pSync`) are accepted and never read or written: the
//! engine keeps its sequence state in an internal symmetric block (see the
//! core `barrier` module docs), so a `pSync` that was never initialized,
//! or that is reused without alternation, is harmless.

use std::ffi::{c_int, c_long};

use shmem::error::Error;

use crate::{check, fatal, pe_index};

/// `void shmem_barrier(int PE_start, int logPE_stride, int PE_size,
/// long *pSync)`.
///
/// §shmem_barrier: returns once every PE of the active set has called it,
/// with every store, RMA and AMO issued by any member before its call
/// complete. `pSync` is not dereferenced. A negative argument, a set that
/// does not fit in the job, or a call from a PE outside the set (undefined
/// behavior in the specification) terminates the job.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_barrier(
    pe_start: c_int,
    log_pe_stride: c_int,
    pe_size: c_int,
    _p_sync: *mut c_long,
) {
    const ROUTINE: &str = "shmem_barrier";
    let start = pe_index(ROUTINE, pe_start);
    let Ok(log_stride) = u32::try_from(log_pe_stride) else {
        fatal(ROUTINE, Error::Usage("logPE_stride is negative"));
    };
    let Ok(size) = usize::try_from(pe_size) else {
        fatal(ROUTINE, Error::Usage("PE_size is negative"));
    };
    check(ROUTINE, shmem::barrier::barrier(start, log_stride, size));
}

/// `void shmem_sync(int PE_start, int logPE_stride, int PE_size, long *pSync)`.
///
/// OpenSHMEM 1.4 §shmem_sync: the active-set arrival of
/// [`shmem_barrier`] without the quiet. Previously issued memory stores
/// are complete and visible; remote updates are not. `pSync` is accepted
/// and not dereferenced — the engine keeps its own counters, so the array
/// is not required to be initialized, and the same pointer may be passed
/// on a later call with the same active set (the spec's reuse rule). A
/// null `pSync` is accepted. A negative argument, a set that does not fit
/// in the job, or a call from a PE outside the set terminates the job,
/// matching [`shmem_barrier`].
#[unsafe(no_mangle)]
pub extern "C" fn shmem_sync(
    pe_start: c_int,
    log_pe_stride: c_int,
    pe_size: c_int,
    _p_sync: *mut c_long,
) {
    const ROUTINE: &str = "shmem_sync";
    let start = pe_index(ROUTINE, pe_start);
    let Ok(log_stride) = u32::try_from(log_pe_stride) else {
        fatal(ROUTINE, Error::Usage("logPE_stride is negative"));
    };
    let Ok(size) = usize::try_from(pe_size) else {
        fatal(ROUTINE, Error::Usage("PE_size is negative"));
    };
    check(ROUTINE, shmem::barrier::sync(start, log_stride, size));
}

/// `void shmem_sync_all(void)`.
///
/// OpenSHMEM 1.4 §shmem_sync_all: `shmem_barrier_all` without the quiet.
/// Only the calling thread blocks. Does not complete remote updates.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_sync_all() {
    check("shmem_sync_all", shmem::barrier::sync_all());
}
