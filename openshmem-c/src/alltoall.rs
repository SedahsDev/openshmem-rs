//! All-to-all exchange collectives (1.3 §shmem_alltoall,
//! §shmem_alltoalls) over the core's native collective framework
//! (`shmem::collective`, #80, #81).
//!
//! `pSync` is accepted and never read or written: the framework keeps its
//! sequence state in an internal symmetric block (see the core
//! `collective` module docs), so "the values in the pSync array are
//! restored to the original values" holds trivially, and an
//! uninitialized or reused `pSync` is harmless. `source` is read only on
//! the PE that contributes it, through its local address, so its symmetry
//! is not checked; `dest` must be a symmetric data object covering the
//! whole (strided) range the call writes (checked: anything else
//! terminates the job).
//!
//! A negative argument, a stride below 1, a set that does not fit in the
//! job, a caller outside the set (undefined behavior in §Collective
//! Routines), a `dest` range outside its symmetric region, or a `source`
//! range that overlaps this PE's `dest` range terminates the job.

use std::ffi::{c_int, c_long, c_void};

use shmem::collective::AlltoallLayout;
use shmem::error::Error;

use crate::bcast_collect::{active_set, byte_count, source_bytes};
use crate::{check, fatal, symmetric_address};

fn alltoall(
    routine: &str,
    width: usize,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    (pe_start, log_pe_stride, pe_size): (c_int, c_int, c_int),
) {
    let (start, log_stride, size) = active_set(routine, pe_start, log_pe_stride, pe_size);
    let len = byte_count(routine, byte_count(routine, nelems, width), size);
    let target = symmetric_address(routine, dest, len);
    // SAFETY: the exported routines' contract — `source` is valid for
    // `nelems * PE_size` elements.
    let bytes = unsafe { source_bytes(source, len) };
    check(
        routine,
        shmem::collective::alltoall(target, bytes, start, log_stride, size),
    );
}

/// A `ptrdiff_t` stride as the core's `usize` (§shmem_alltoalls: at least
/// 1; zero is rejected by the core, a negative stride here).
fn stride(routine: &str, stride: isize) -> usize {
    match usize::try_from(stride) {
        Ok(stride) => stride,
        Err(_) => fatal(
            routine,
            Error::Usage("alltoalls strides must be at least 1"),
        ),
    }
}

fn alltoalls(
    routine: &str,
    width: usize,
    dest: *mut c_void,
    source: *const c_void,
    (dst, sst): (isize, isize),
    nelems: usize,
    (pe_start, log_pe_stride, pe_size): (c_int, c_int, c_int),
) {
    let (start, log_stride, size) = active_set(routine, pe_start, log_pe_stride, pe_size);
    let layout = AlltoallLayout {
        elem_bytes: width,
        nelems,
        dst: stride(routine, dst),
        sst: stride(routine, sst),
    };
    let dest_len = check(routine, layout.dest_extent(size));
    let source_len = check(routine, layout.source_extent(size));
    let target = symmetric_address(routine, dest, dest_len);
    // SAFETY: the exported routines' contract — `source` is valid for
    // every strided element the call reads, i.e. the first
    // `source_extent` bytes.
    let bytes = unsafe { source_bytes(source, source_len) };
    check(
        routine,
        shmem::collective::alltoalls(target, bytes, layout, start, log_stride, size),
    );
}

macro_rules! alltoall_routine {
    ($name:ident, $width:literal, $bits:literal) => {
        #[doc = concat!(
                    "`void ", stringify!($name), "(void *dest, const void *source, size_t nelems, ",
                    "int PE_start, int logPE_stride, int PE_size, long *pSync)`."
                )]
        ///
        #[doc = concat!(
                    "§shmem_alltoall: block `j` (`nelems` ", $bits, "-bit elements) of `source` on ",
                    "active-set member `i` is placed in block `i` of `dest` on member `j`. Returns ",
                    "once this PE's `dest` is completely updated and `source` has been copied out."
                )]
        ///
        /// # Safety
        ///
        /// `source` must be valid for `nelems * PE_size` element reads
        /// and must not overlap `dest` (checked); `dest` must be the
        /// address of a symmetric data object of at least `nelems *
        /// PE_size` elements (checked) that no other access touches
        /// during the call.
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
            alltoall(
                stringify!($name),
                $width,
                dest,
                source,
                nelems,
                (pe_start, log_pe_stride, pe_size),
            );
        }
    };
}

macro_rules! alltoalls_routine {
    ($name:ident, $width:literal, $bits:literal) => {
        #[doc = concat!(
                    "`void ", stringify!($name), "(void *dest, const void *source, ptrdiff_t dst, ",
                    "ptrdiff_t sst, size_t nelems, int PE_start, int logPE_stride, int PE_size, ",
                    "long *pSync)`."
                )]
        ///
        #[doc = concat!(
                    "§shmem_alltoalls: the strided `shmem_alltoall` on ", $bits, "-bit elements. ",
                    "Element `e` of block `j` of `source` on member `i`, at element ",
                    "`(j * nelems + e) * sst`, is placed at element `(i * nelems + e) * dst` of ",
                    "`dest` on member `j`; elements in between are not touched. Returns once this ",
                    "PE's `dest` is completely updated and `source` has been copied out."
                )]
        ///
        /// # Safety
        ///
        /// `dst` and `sst` must be at least 1 (checked). `source` must be
        /// valid for reads up to its last strided element and must not
        /// overlap the `dest` range (checked); `dest` must be the address
        /// of a symmetric data object covering every strided element
        /// written (checked) that no other access touches during the
        /// call.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            dest: *mut c_void,
            source: *const c_void,
            dst: isize,
            sst: isize,
            nelems: usize,
            pe_start: c_int,
            log_pe_stride: c_int,
            pe_size: c_int,
            _p_sync: *mut c_long,
        ) {
            alltoalls(
                stringify!($name),
                $width,
                dest,
                source,
                (dst, sst),
                nelems,
                (pe_start, log_pe_stride, pe_size),
            );
        }
    };
}

alltoall_routine!(shmem_alltoall32, 4, "32");
alltoall_routine!(shmem_alltoall64, 8, "64");
alltoalls_routine!(shmem_alltoalls32, 4, "32");
alltoalls_routine!(shmem_alltoalls64, 8, "64");
