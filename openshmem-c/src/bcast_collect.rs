//! Broadcast and concatenation collectives (1.3 §shmem_broadcast,
//! §shmem_collect) over the core's native collective framework
//! (`shmem::collective`, #80).
//!
//! `pSync` is accepted and never read or written: the framework keeps its
//! sequence state and scratch in an internal symmetric block (see the
//! core `collective` module docs), so §shmem_broadcast's "pSync is
//! restored" holds trivially, and an uninitialized or reused `pSync` is
//! harmless. `source` is read only on the PE that contributes it, through
//! its local address, so its symmetry is not checked; `dest` must be a
//! symmetric data object (checked: anything else terminates the job).
//! A zero-length call accepts any `dest` and `source`, NULL included (1.3
//! Annex C, through `symmetric_address` and `source_bytes`): no data
//! moves, but the call is still a full collective — the active-set
//! arguments are validated and the framework's signal schedule runs.
//!
//! A negative argument, a set that does not fit in the job, a caller
//! outside the set (undefined behavior in §Collective Routines), a
//! `PE_root` outside `[0, PE_size)`, a `dest` range outside its
//! symmetric region, or (collect/fcollect) a `source` that overlaps this
//! PE's `dest` range (§shmem_collect gives overlapping arrays no
//! meaning) terminates the job.

use std::ffi::{c_int, c_long, c_void};

use shmem::error::Error;

use crate::{check, fatal, pe_index, symmetric_address};

/// The validated `(PE_start, logPE_stride, PE_size)` triple (shared with
/// the reductions and the alltoall routines).
pub(crate) fn active_set(
    routine: &str,
    pe_start: c_int,
    log_pe_stride: c_int,
    pe_size: c_int,
) -> (usize, u32, usize) {
    let start = pe_index(routine, pe_start);
    let Ok(log_stride) = u32::try_from(log_pe_stride) else {
        fatal(routine, Error::Usage("logPE_stride is negative"));
    };
    let Ok(size) = usize::try_from(pe_size) else {
        fatal(routine, Error::Usage("PE_size is negative"));
    };
    (start, log_stride, size)
}

/// `nelems` elements of `width` bytes, in bytes.
pub(crate) fn byte_count(routine: &str, nelems: usize, width: usize) -> usize {
    match nelems.checked_mul(width) {
        Some(bytes) => bytes,
        None => fatal(routine, Error::Usage("nelems is too large")),
    }
}

/// The `len`-byte `source` as a slice. A zero `len` touches no byte; it
/// keeps a non-null `source` as the slice's address (an empty slice at
/// that pointer) and uses `&[]` only for a null one.
///
/// The address matters even with no bytes: `collect` tests every
/// member's `[source, + the largest member count)` against its `dest`, so
/// a member that contributes zero elements must test the pointer the
/// caller passed (the same symmetric `source` as everyone else) for the
/// overlap rejection to be uniform (#94). Replacing it with `&[]`'s
/// dangling address made that member pass the check while the
/// contributors failed it.
///
/// # Safety
///
/// For `len > 0`, `source` must be valid for `len` byte reads for the
/// duration of the call. For `len == 0` any pointer is accepted (Annex
/// C): a non-null one is only used as an address, never read.
pub(crate) unsafe fn source_bytes<'a>(source: *const c_void, len: usize) -> &'a [u8] {
    if len == 0 && source.is_null() {
        &[]
    } else {
        // SAFETY: caller contract above for `len > 0`; for `len == 0` the
        // pointer is non-null and a `u8` slice needs no alignment, and a
        // zero-length slice reads nothing.
        unsafe { std::slice::from_raw_parts(source.cast::<u8>(), len) }
    }
}

#[allow(clippy::too_many_arguments)]
fn broadcast(
    routine: &str,
    width: usize,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    pe_root: c_int,
    (pe_start, log_pe_stride, pe_size): (c_int, c_int, c_int),
) {
    let (start, log_stride, size) = active_set(routine, pe_start, log_pe_stride, pe_size);
    let root = pe_index(routine, pe_root);
    let len = byte_count(routine, nelems, width);
    let target = symmetric_address(routine, dest, len);
    // SAFETY: the exported routines' contract — `source` is valid for
    // `nelems` elements (the same symmetric object on every PE).
    let bytes = unsafe { source_bytes(source, len) };
    check(
        routine,
        shmem::collective::broadcast(target, bytes, root, start, log_stride, size),
    );
}

#[derive(Clone, Copy)]
enum Concat {
    Fixed,
    Variable,
}

fn concatenate(
    routine: &str,
    kind: Concat,
    width: usize,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    (pe_start, log_pe_stride, pe_size): (c_int, c_int, c_int),
) {
    let (start, log_stride, size) = active_set(routine, pe_start, log_pe_stride, pe_size);
    let len = byte_count(routine, nelems, width);
    // SAFETY: the exported routines' contract — `source` is valid for
    // `nelems` elements.
    let bytes = unsafe { source_bytes(source, len) };
    let result = match kind {
        Concat::Fixed => {
            // The whole concatenation is known up front: check it here.
            let total = byte_count(routine, len, size);
            let target = symmetric_address(routine, dest, total);
            shmem::collective::fcollect(target, bytes, start, log_stride, size)
        }
        Concat::Variable => {
            // The total is known only after the count exchange; the core
            // bounds-checks it against `dest`'s region then. A `dest`
            // outside both regions (NULL, Annex C) resolves to the empty
            // address, which that check rejects for any non-zero total.
            let target = symmetric_address(routine, dest, 0);
            shmem::collective::collect(target, bytes, start, log_stride, size)
        }
    };
    check(routine, result);
}

macro_rules! broadcast_routine {
    ($name:ident, $width:literal) => {
        #[doc = concat!(
                    "`void ", stringify!($name), "(void *dest, const void *source, size_t nelems, ",
                    "int PE_root, int PE_start, int logPE_stride, int PE_size, long *pSync)`."
                )]
        ///
        /// §shmem_broadcast: copies `nelems` elements of `source` on the
        /// active-set member with index `PE_root` to `dest` on every other
        /// member; the root's `dest` is not written. Returns once this
        /// PE's `dest` is updated (non-root) and `source` is reusable.
        ///
        /// # Safety
        ///
        /// `source` must be valid for `nelems` element reads (it is read
        /// on the root only); `dest` must be the address of a symmetric
        /// data object of at least `nelems` elements (checked) that no
        /// other access touches during the call.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            dest: *mut c_void,
            source: *const c_void,
            nelems: usize,
            pe_root: c_int,
            pe_start: c_int,
            log_pe_stride: c_int,
            pe_size: c_int,
            _p_sync: *mut c_long,
        ) {
            broadcast(
                stringify!($name),
                $width,
                dest,
                source,
                nelems,
                pe_root,
                (pe_start, log_pe_stride, pe_size),
            );
        }
    };
}

macro_rules! concat_routine {
    ($name:ident, $kind:expr, $width:literal, $what:literal) => {
        #[doc = concat!(
                    "`void ", stringify!($name), "(void *dest, const void *source, size_t nelems, ",
                    "int PE_start, int logPE_stride, int PE_size, long *pSync)`."
                )]
        ///
        #[doc = $what]
        ///
        /// # Safety
        ///
        /// `source` must be valid for `nelems` element reads and must not
        /// overlap this PE's `dest` range (checked); `dest` must be the
        /// address of a symmetric data object large enough for the whole
        /// concatenation (checked) that no other access touches during
        /// the call.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            dest: *mut c_void,
            source: *const c_void,
            nelems: usize,
            pe_start: c_int,
            log_pe_stride: c_int,
            pe_size: c_int,
            _p_sync: *mut c_long,
        ) {
            concatenate(
                stringify!($name),
                $kind,
                $width,
                dest,
                source,
                nelems,
                (pe_start, log_pe_stride, pe_size),
            );
        }
    };
}

broadcast_routine!(shmem_broadcast32, 4);
broadcast_routine!(shmem_broadcast64, 8);
concat_routine!(
    shmem_collect32,
    Concat::Variable,
    4,
    "§shmem_collect: concatenates every member's `nelems` 32-bit elements \
     (`nelems` may differ per PE, zero included) into `dest` on every \
     member, in active-set order. Returns once this PE's `dest` is complete."
);
concat_routine!(
    shmem_collect64,
    Concat::Variable,
    8,
    "§shmem_collect: as `shmem_collect32`, with 64-bit elements."
);
concat_routine!(
    shmem_fcollect32,
    Concat::Fixed,
    4,
    "§shmem_collect: concatenates every member's `nelems` 32-bit elements \
     (`nelems` equal on every PE) into `dest` on every member, in \
     active-set order. Returns once this PE's `dest` is complete."
);
concat_routine!(
    shmem_fcollect64,
    Concat::Fixed,
    8,
    "§shmem_collect: as `shmem_fcollect32`, with 64-bit elements."
);

#[cfg(test)]
mod tests {
    use super::source_bytes;
    use std::ffi::c_void;

    /// #94: a zero-length `source` keeps the caller's (non-null) address,
    /// so `collect`'s overlap test on a zero-contributing member tests the
    /// same range as on the contributors; only NULL becomes `&[]`.
    #[test]
    fn zero_length_source_keeps_a_non_null_address() {
        let buffer = [0_u8; 16];
        let at = buffer[4..].as_ptr().cast::<c_void>();
        // SAFETY: zero length; the pointer is only kept as an address.
        let empty = unsafe { source_bytes(at, 0) };
        assert!(empty.is_empty());
        assert_eq!(empty.as_ptr().cast::<c_void>(), at);
        // SAFETY: zero length with NULL (Annex C).
        let null = unsafe { source_bytes(std::ptr::null(), 0) };
        assert!(null.is_empty());
        // SAFETY: `buffer` is valid for 8 reads at `at`.
        let bytes = unsafe { source_bytes(at, 8) };
        assert_eq!((bytes.as_ptr().cast::<c_void>(), bytes.len()), (at, 8));
    }
}
