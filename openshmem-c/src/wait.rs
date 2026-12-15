//! Point-to-point synchronization (§shmem_wait, §shmem_test).
//!
//! 1.3, still required and (for the `shmem_wait` names and the `long`
//! `shmem_wait_until`) deprecated in 1.4: `shmem_<TYPE>_wait` and
//! `shmem_<TYPE>_wait_until` for `short`, `int`, `long`, `long long`, and
//! the untyped `shmem_wait` / `shmem_wait_until` (`long`).
//!
//! 1.4 adds `shmem_<TYPENAME>_test` for all 14 point-to-point types
//! (Table p2psynctypes) and widens `wait_until` by the 10 names 1.3 did
//! not have (ushort, uint, ulong, ulonglong, int32, int64, uint32, uint64,
//! size, ptrdiff). `short` / `unsigned short` test and wait_until are
//! required in 1.4; 1.5 deprecates them, and this slice does not mark
//! them deprecated. There is no C `shmem_test` function: under C11 the
//! header macro selects one of these typed symbols. No context form
//! exists in 1.4.
//!
//! Each routine turns the C `TYPE *ivar` into the matching `Atomic*` cell
//! and calls the core. A wait calls [`shmem::sync::wait_until`], the
//! shared progress-driving wait loop. A test calls [`shmem::sync::test()`]:
//! one transport progress round, one `Acquire` load, one compare, no spin.
//! Under `progress-thread` that is one worker-lock acquisition per call,
//! released before return — the same shape as one iteration of the wait
//! loop. Unsigned cells compare as unsigned (`AtomicU16` / `U32` / `U64` /
//! `Usize`); a `>` on `uint64_t` does not go through `i64`. The operator
//! table is [`shmem::sync::Cmp::holds`] on the cell's own integer.
//! [`shmem::sync::test()`] calls [`shmem::sync::cmp_cell`] (that load plus
//! compare); [`shmem::sync::wait_until`] calls the same `Cmp::holds` and
//! does not grow a second table. `cmp_cell` is `pub(crate)`, not a C
//! export, so a later 1.5 pointwise form can call it per element.
//!
//! `ivar` is polled where it is: no symmetric-heap lookup is made, so a
//! wait or test works on heap and static objects alike; symmetry (that
//! peers can address `ivar`) is the caller's precondition. A NULL or
//! misaligned `ivar`, or a `cmp` that is not one of the `SHMEM_CMP_*`
//! constants, terminates the job (the 1.3 error model, see the crate docs).
//! The partial-update rule on `wait_until` is unchanged (core `sync` module
//! docs). v1.4's annex mentions a multithreaded revision of the wait text;
//! the tagged `shmem_wait_until.tex` has no thread sentence, and this file
//! does not invent one.

use std::ffi::{c_int, c_long, c_longlong, c_short, c_uint, c_ulong, c_ulonglong, c_ushort};
use std::sync::atomic::{
    AtomicI16, AtomicI32, AtomicI64, AtomicIsize, AtomicU16, AtomicU32, AtomicU64, AtomicUsize,
};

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
    // 1.4 point-to-point types. LP64: the only data model this library
    // builds for. A target where these differ fails here instead of
    // polling the wrong width or the wrong signedness.
    assert!(size_of::<c_ushort>() == 2);
    assert!(align_of::<c_ushort>() == align_of::<AtomicU16>());
    assert!(size_of::<c_uint>() == 4);
    assert!(align_of::<c_uint>() == align_of::<AtomicU32>());
    assert!(size_of::<c_ulong>() == 8);
    assert!(align_of::<c_ulong>() == align_of::<AtomicU64>());
    assert!(size_of::<c_ulonglong>() == 8);
    assert!(align_of::<c_ulonglong>() == align_of::<AtomicU64>());
    assert!(size_of::<i32>() == 4 && align_of::<i32>() == align_of::<AtomicI32>());
    assert!(size_of::<i64>() == 8 && align_of::<i64>() == align_of::<AtomicI64>());
    assert!(size_of::<u32>() == 4 && align_of::<u32>() == align_of::<AtomicU32>());
    assert!(size_of::<u64>() == 8 && align_of::<u64>() == align_of::<AtomicU64>());
    assert!(size_of::<usize>() == 8 && align_of::<usize>() == align_of::<AtomicUsize>());
    assert!(size_of::<isize>() == 8 && align_of::<isize>() == align_of::<AtomicIsize>());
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

/// `int shmem_TYPENAME_test` — one progress round, one load, one compare.
///
/// The C type and the atomic's `Value` are the same type on LP64 (asserted
/// above), so the compare is not a cast. Unsigned C types use unsigned
/// atomics.
macro_rules! p2p_test {
    ($ctype:ty, $atomic:ty, $test:ident) => {
        #[doc = concat!(
                    "`int ",
                    stringify!($test),
                    "(TYPE *ivar, int cmp, TYPE cmp_value)` — 1 if the compare holds, else 0. ",
                    "One progress round; does not spin."
                )]
        ///
        /// # Safety
        ///
        /// `ivar` must point to a naturally aligned object of the routine's
        /// type in this PE's memory that stays valid for the call (NULL or
        /// misalignment is checked and terminates the job). It may be
        /// written concurrently only by remote puts/AMOs, never by a
        /// non-atomic store from another thread of this process.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $test(ivar: *mut $ctype, cmp: c_int, cmp_value: $ctype) -> c_int {
            const ROUTINE: &str = stringify!($test);
            let cmp = cmp_from_c(ROUTINE, cmp);
            // SAFETY: forwarded caller contract.
            let cell = unsafe { cell::<$ctype, $atomic>(ROUTINE, ivar) };
            c_int::from(check(ROUTINE, shmem::sync::test(cell, cmp, cmp_value)))
        }
    };
}

/// `void shmem_TYPENAME_wait_until` for a 1.4 type 1.3 did not wait on.
///
/// Same loop as the 1.3 waits. Not generated for `short`/`int`/`long`/
/// `long long`: those symbols already exist above, and the untyped
/// `shmem_wait_until` must stay the deprecated `long` function.
macro_rules! p2p_wait_until {
    ($ctype:ty, $atomic:ty, $wait_until:ident) => {
        #[doc = concat!(
                    "`void ",
                    stringify!($wait_until),
                    "(TYPE *ivar, int cmp, TYPE cmp_value)` — returns once the compare holds."
                )]
        ///
        /// # Safety
        ///
        /// As the typed `shmem_*_test` of the same width and signedness.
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

// Table p2psynctypes, non-ctx. The 1.5 `_all`/`_any`/`_some` forms are
// not in shmem14-api.json and are not generated here.
p2p_test!(c_short, AtomicI16, shmem_short_test);
p2p_test!(c_int, AtomicI32, shmem_int_test);
p2p_test!(c_long, AtomicI64, shmem_long_test);
p2p_test!(c_longlong, AtomicI64, shmem_longlong_test);
p2p_test!(c_ushort, AtomicU16, shmem_ushort_test);
p2p_test!(c_uint, AtomicU32, shmem_uint_test);
p2p_test!(c_ulong, AtomicU64, shmem_ulong_test);
p2p_test!(c_ulonglong, AtomicU64, shmem_ulonglong_test);
p2p_test!(i32, AtomicI32, shmem_int32_test);
p2p_test!(i64, AtomicI64, shmem_int64_test);
p2p_test!(u32, AtomicU32, shmem_uint32_test);
p2p_test!(u64, AtomicU64, shmem_uint64_test);
p2p_test!(usize, AtomicUsize, shmem_size_test);
p2p_test!(isize, AtomicIsize, shmem_ptrdiff_test);

p2p_wait_until!(c_ushort, AtomicU16, shmem_ushort_wait_until);
p2p_wait_until!(c_uint, AtomicU32, shmem_uint_wait_until);
p2p_wait_until!(c_ulong, AtomicU64, shmem_ulong_wait_until);
p2p_wait_until!(c_ulonglong, AtomicU64, shmem_ulonglong_wait_until);
p2p_wait_until!(i32, AtomicI32, shmem_int32_wait_until);
p2p_wait_until!(i64, AtomicI64, shmem_int64_wait_until);
p2p_wait_until!(u32, AtomicU32, shmem_uint32_wait_until);
p2p_wait_until!(u64, AtomicU64, shmem_uint64_wait_until);
p2p_wait_until!(usize, AtomicUsize, shmem_size_wait_until);
p2p_wait_until!(isize, AtomicIsize, shmem_ptrdiff_wait_until);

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

    /// `tests-c/test_wait.c` lists Table p2psynctypes in order and calls
    /// test, wait_until and p for every row, plus the uint64/ushort
    /// literals that distinguish a signed cast.
    #[test]
    fn test_wait_c_covers_the_p2p_table() {
        let src = include_str!("../tests-c/test_wait.c");
        let start = src.find("#define P2P_TYPES").expect("P2P_TYPES");
        let rows: Vec<String> = src[start..]
            .lines()
            .skip(1)
            .take_while(|line| !line.starts_with("_Static_assert"))
            .filter(|line| line.contains("X("))
            .map(|line| {
                let after = line.split("X(").nth(1).expect("X(");
                let parts: Vec<&str> = after.split(',').map(str::trim).collect();
                assert!(parts.len() >= 4, "{line}");
                parts[3].to_string()
            })
            .collect();
        assert_eq!(
            rows,
            [
                "short",
                "int",
                "long",
                "longlong",
                "ushort",
                "uint",
                "ulong",
                "ulonglong",
                "int32",
                "int64",
                "uint32",
                "uint64",
                "size",
                "ptrdiff",
            ]
        );
        for needle in [
            "shmem_##NAME##_test",
            "shmem_##NAME##_wait_until",
            "shmem_##NAME##_p",
            "shmem_uint64_test",
            "shmem_ushort_test",
            "0xFFFFFFFFFFFFFFF0",
            "0xFFFF",
            "0xFFF0",
            "WAIT_GT(uint64_t",
            "WAIT_GT(unsigned short",
            "UINT64_MAX",
        ] {
            assert!(src.contains(needle), "test_wait.c dropped {needle}");
        }
        assert!(
            !src.contains("shmem_ctx_"),
            "test_wait.c must not call a context routine"
        );
    }
}
