//! Reductions (1.3 §Reductions: `shmem_<type>_<op>_to_all`) over the
//! core's native reduction engine (`shmem::reduction`, #82): `and`, `or`,
//! `xor` over `short`/`int`/`long`/`long long`, and `max`, `min`, `sum`,
//! `prod` over those and `float`/`double`. The long double and complex
//! variants (#84) are in the child module `reductions/extended.rs`, on the
//! same wrapper.
//!
//! `pWrk` and `pSync` are accepted and never read or written: the engine
//! keeps its scratch and sequence state in the framework's internal
//! symmetric block (see the core `reduction` and `collective` module
//! docs), so §Reductions' "pSync is restored" holds trivially. `dest`
//! must be a symmetric data object (checked: anything else terminates the
//! job); `source` is read only on the PE that contributes it, through its
//! local address, so its symmetry is not checked. `source == dest` is the
//! in-place reduction §Reductions allows; partially overlapping arrays
//! terminate the job. Every member gets a bit-identical `dest`, with the
//! combine order and the real `max`/`min`, integer-overflow behavior the
//! core module documents.
//!
//! With `nreduce == 0` any `dest` and `source` are accepted, NULL included
//! (1.3 Annex C, through `symmetric_address`): the active set is still
//! validated, nothing is read or written, and — as the core engine
//! documents — nothing is posted on any member.
//!
//! A negative argument, a set that does not fit in the job, a caller
//! outside the set (undefined behavior in §Collective Routines), a `dest`
//! range outside its symmetric region, or a misaligned `source`
//! terminates the job.

use std::ffi::{c_double, c_float, c_int, c_long, c_longlong, c_short};

use shmem::error::Error;
use shmem::reduction::{ReduceElement, ReduceOp};

use crate::bcast_collect::active_set;
use crate::{check, fatal, symmetric_address};

fn reduce<T: ReduceElement>(
    routine: &str,
    op: ReduceOp,
    dest: *mut T,
    source: *const T,
    nreduce: c_int,
    (pe_start, log_pe_stride, pe_size): (c_int, c_int, c_int),
) {
    let (start, log_stride, size) = active_set(routine, pe_start, log_pe_stride, pe_size);
    let Ok(count) = usize::try_from(nreduce) else {
        fatal(routine, Error::Usage("nreduce is negative"));
    };
    let Some(bytes) = count.checked_mul(size_of::<T>()) else {
        fatal(routine, Error::Usage("nreduce is too large"));
    };
    let target = symmetric_address(routine, dest.cast_const().cast(), bytes);
    let contribution: Option<&[T]> = if source == dest.cast_const() {
        None
    } else if count == 0 {
        Some(&[])
    } else if !source.is_aligned() {
        fatal(routine, Error::Usage("source is not aligned for its type"));
    } else {
        // SAFETY: the exported routines' contract — `source` is valid for
        // `nreduce` element reads and not written during the call (the
        // core refuses a `source` that overlaps `dest` before anything is
        // written); just checked aligned and non-empty.
        Some(unsafe { std::slice::from_raw_parts(source, count) })
    };
    check(
        routine,
        shmem::reduction::reduce(op, target, contribution, count, start, log_stride, size),
    );
}

macro_rules! reduction {
    ($name:ident, $t:ty, $ctype:literal, $op:ident) => {
        #[doc = concat!(
                    "`void ", stringify!($name), "(", $ctype, " *dest, const ", $ctype,
                    " *source, int nreduce, int PE_start, int logPE_stride, int PE_size, ",
                    $ctype, " *pWrk, long *pSync)`."
                )]
        ///
        #[doc = concat!(
                    "§Reductions: the element-wise `", stringify!($op), "` of every active-set ",
                    "member's `nreduce` elements of `source`, into `dest` on every member. ",
                    "Returns once this PE's `dest` holds the result."
                )]
        ///
        /// # Safety
        ///
        /// `source` must be valid for `nreduce` element reads (or equal
        /// `dest`); `dest` must be the address of a symmetric data object
        /// of at least `nreduce` elements (checked) that no other access
        /// touches during the call.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            dest: *mut $t,
            source: *const $t,
            nreduce: c_int,
            pe_start: c_int,
            log_pe_stride: c_int,
            pe_size: c_int,
            _p_wrk: *mut $t,
            _p_sync: *mut c_long,
        ) {
            reduce(
                stringify!($name),
                ReduceOp::$op,
                dest,
                source,
                nreduce,
                (pe_start, log_pe_stride, pe_size),
            );
        }
    };
}

reduction!(shmem_short_and_to_all, c_short, "short", And);
reduction!(shmem_short_or_to_all, c_short, "short", Or);
reduction!(shmem_short_xor_to_all, c_short, "short", Xor);
reduction!(shmem_short_max_to_all, c_short, "short", Max);
reduction!(shmem_short_min_to_all, c_short, "short", Min);
reduction!(shmem_short_sum_to_all, c_short, "short", Sum);
reduction!(shmem_short_prod_to_all, c_short, "short", Prod);
reduction!(shmem_int_and_to_all, c_int, "int", And);
reduction!(shmem_int_or_to_all, c_int, "int", Or);
reduction!(shmem_int_xor_to_all, c_int, "int", Xor);
reduction!(shmem_int_max_to_all, c_int, "int", Max);
reduction!(shmem_int_min_to_all, c_int, "int", Min);
reduction!(shmem_int_sum_to_all, c_int, "int", Sum);
reduction!(shmem_int_prod_to_all, c_int, "int", Prod);
reduction!(shmem_long_and_to_all, c_long, "long", And);
reduction!(shmem_long_or_to_all, c_long, "long", Or);
reduction!(shmem_long_xor_to_all, c_long, "long", Xor);
reduction!(shmem_long_max_to_all, c_long, "long", Max);
reduction!(shmem_long_min_to_all, c_long, "long", Min);
reduction!(shmem_long_sum_to_all, c_long, "long", Sum);
reduction!(shmem_long_prod_to_all, c_long, "long", Prod);
reduction!(shmem_longlong_and_to_all, c_longlong, "long long", And);
reduction!(shmem_longlong_or_to_all, c_longlong, "long long", Or);
reduction!(shmem_longlong_xor_to_all, c_longlong, "long long", Xor);
reduction!(shmem_longlong_max_to_all, c_longlong, "long long", Max);
reduction!(shmem_longlong_min_to_all, c_longlong, "long long", Min);
reduction!(shmem_longlong_sum_to_all, c_longlong, "long long", Sum);
reduction!(shmem_longlong_prod_to_all, c_longlong, "long long", Prod);
reduction!(shmem_float_max_to_all, c_float, "float", Max);
reduction!(shmem_float_min_to_all, c_float, "float", Min);
reduction!(shmem_float_sum_to_all, c_float, "float", Sum);
reduction!(shmem_float_prod_to_all, c_float, "float", Prod);
reduction!(shmem_double_max_to_all, c_double, "double", Max);
reduction!(shmem_double_min_to_all, c_double, "double", Min);
reduction!(shmem_double_sum_to_all, c_double, "double", Sum);
reduction!(shmem_double_prod_to_all, c_double, "double", Prod);

// After `reduction!`: the child module invokes it (textual macro scope).
mod extended;
