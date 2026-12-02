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
