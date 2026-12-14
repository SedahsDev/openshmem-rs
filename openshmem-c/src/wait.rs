//! Point-to-point synchronization (§shmem_wait): `shmem_<TYPE>_wait`,
//! `shmem_<TYPE>_wait_until` for `short`, `int`, `long`, `long long`, and
//! the untyped `shmem_wait` / `shmem_wait_until` (`long`).
//!
//! Each routine turns the C `TYPE *ivar` (1.3 declared it `volatile TYPE *`;
//! 1.4 and `shmem.h` since #128 do not) into the matching
//! `Atomic*` cell and calls the core's [`shmem::sync::wait_until`], the
//! shared progress-driving wait loop: an `Acquire` load per poll, one
//! transport progress round per poll, and under the `progress-thread`
//! feature one worker-lock acquisition per poll (never across the wait).
//! The core module docs record the per-transport partial-update guarantee
//! (§shmem_wait implementation notes).
//!
//! `ivar` is polled where it is: no symmetric-heap lookup is made, so a
//! wait works on heap and static objects alike; symmetry (that peers can
//! address `ivar`) is the caller's precondition. A NULL or misaligned
//! `ivar`, or a `cmp` that is not one of the `SHMEM_CMP_*` constants,
//! terminates the job (the 1.3 error model, see the crate docs).

use std::ffi::{c_int, c_long, c_longlong, c_short};
use std::sync::atomic::{AtomicI16, AtomicI32, AtomicI64};

use shmem::error::Error;
use shmem::sync::Cmp;

use crate::{check, fatal};

// The C types map onto the core's cells by size AND alignment (LP64: the
// only data model the library builds for). A target where these differ
// fails here instead of polling the wrong width.
const _: () = {
    assert!(size_of::<c_short>() == size_of::<i16>());
    assert!(align_of::<c_short>() == align_of::<AtomicI16>());
    assert!(size_of::<c_int>() == size_of::<i32>());
    assert!(align_of::<c_int>() == align_of::<AtomicI32>());
    assert!(size_of::<c_long>() == size_of::<i64>());
    assert!(align_of::<c_long>() == align_of::<AtomicI64>());
    assert!(size_of::<c_longlong>() == size_of::<i64>());
    assert!(align_of::<c_longlong>() == align_of::<AtomicI64>());
};

/// Map a C `SHMEM_CMP_*` value (the generated header's constants:
/// EQ 0, NE 1, GT 2, LE 3, LT 4, GE 5) onto the core operator.
fn cmp_from_c(routine: &str, cmp: c_int) -> Cmp {
    match cmp {
        0 => Cmp::Eq,
        1 => Cmp::Ne,
        2 => Cmp::Gt,
        3 => Cmp::Le,
        4 => Cmp::Lt,
        5 => Cmp::Ge,
        _ => fatal(
            routine,
            Error::Usage("cmp is not one of the SHMEM_CMP_* constants"),
        ),
    }
}

/// Generate the typed wait pair for one C type.
macro_rules! wait_routines {
    ($ctype:ty, $cname:literal, $atomic:ty, $wait:ident, $wait_until:ident) => {
        #[doc = concat!("`void ", stringify!($wait), "(", $cname,
                    " *ivar, ", $cname, " cmp_value)` — returns once `*ivar != cmp_value`.")]
        ///
        /// # Safety
        ///
        /// `ivar` must point to a naturally aligned object of the routine's
        /// type in this PE's memory that stays valid for the call (NULL or
        /// misalignment is checked and terminates the job). It may be
        /// written concurrently only by remote puts/AMOs, never by a
        /// non-atomic store from another thread of this process.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $wait(ivar: *mut $ctype, cmp_value: $ctype) {
            const ROUTINE: &str = stringify!($wait);
            // SAFETY: forwarded caller contract.
            let cell = unsafe { cell::<$ctype, $atomic>(ROUTINE, ivar) };
            check(ROUTINE, shmem::sync::wait(cell, cmp_value));
        }

        #[doc = concat!("`void ", stringify!($wait_until), "(", $cname,
                    " *ivar, int cmp, ", $cname,
                    " cmp_value)` — returns once `*ivar <cmp> cmp_value` holds.")]
        ///
        /// # Safety
        ///
        #[doc = concat!("As [`", stringify!($wait), "`].")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $wait_until(ivar: *mut $ctype, cmp: c_int, cmp_value: $ctype) {
            const ROUTINE: &str = stringify!($wait_until);
            let cmp = cmp_from_c(ROUTINE, cmp);
            // SAFETY: forwarded caller contract.
            let cell = unsafe { cell::<$ctype, $atomic>(ROUTINE, ivar) };
            check(ROUTINE, shmem::sync::wait_until(cell, cmp, cmp_value));
        }
    };
}

/// View `ivar` as the atomic cell `A` (same size as `T`, asserted above),
/// terminating the job on NULL or misalignment.
///
/// # Safety
///
/// A non-NULL, aligned `ivar` must be valid for reads of `T` for the
/// returned lifetime. While it is borrowed, the only concurrent writers
/// may be remote PEs' puts/AMOs that the transport lands in this PE's
/// memory (whether such a put is single-copy atomic is the writer path's
/// property, see the core `sync` module docs); no thread of this process
/// may store to it non-atomically.
unsafe fn cell<'a, T, A>(routine: &str, ivar: *mut T) -> &'a A {
    const { assert!(size_of::<T>() == size_of::<A>()) };
    let ptr = ivar.cast::<A>();
    if ptr.is_null() || !ptr.is_aligned() {
        fatal(
            routine,
            Error::Usage("ivar is NULL or not naturally aligned"),
        );
    }
    // SAFETY: non-NULL and aligned for `A` (checked), `A` has `T`'s size
    // (the const assertions), and validity/concurrency are the caller's
    // contract above.
    unsafe { &*ptr }
}

wait_routines!(
    c_short,
    "short",
    AtomicI16,
    shmem_short_wait,
    shmem_short_wait_until
);
wait_routines!(
    c_int,
    "int",
    AtomicI32,
    shmem_int_wait,
    shmem_int_wait_until
);
wait_routines!(
    c_long,
    "long",
    AtomicI64,
    shmem_long_wait,
    shmem_long_wait_until
);
wait_routines!(
    c_longlong,
    "long long",
    AtomicI64,
    shmem_longlong_wait,
    shmem_longlong_wait_until
);
// The untyped forms operate on `long` (§shmem_wait synopsis). They are
// current, not deprecated, in 1.3 (the inventory's `deprecated: false`;
// 1.4 deprecates them).
wait_routines!(c_long, "long", AtomicI64, shmem_wait, shmem_wait_until);

#[cfg(test)]
mod tests {
    use super::*;

    /// The operator mapping must match the generated header's
    /// `SHMEM_CMP_*` values (gen_header.py owns those numbers).
    #[test]
    fn cmp_mapping_matches_the_generated_header() {
        let header = include_str!("../include/shmem.h");
        let expected = [
            ("SHMEM_CMP_EQ", Cmp::Eq),
            ("SHMEM_CMP_NE", Cmp::Ne),
            ("SHMEM_CMP_GT", Cmp::Gt),
            ("SHMEM_CMP_LE", Cmp::Le),
            ("SHMEM_CMP_LT", Cmp::Lt),
            ("SHMEM_CMP_GE", Cmp::Ge),
        ];
        for (name, cmp) in expected {
            let prefix = format!("#define {name} ");
            let value: c_int = header
                .lines()
                .find_map(|line| line.strip_prefix(prefix.as_str()))
                .unwrap_or_else(|| panic!("{name} is not defined in shmem.h"))
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} is not an integer"));
            assert_eq!(cmp_from_c("test", value), cmp, "{name} = {value}");
        }
    }
}
