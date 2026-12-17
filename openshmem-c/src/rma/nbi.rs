//! Non-blocking-implicit contiguous RMA (#77, extended by #132):
//! `shmem_<TYPENAME>_put_nbi` / `_get_nbi` for every standard RMA type in
//! v1.4 Table stdrmatypes, the sized `shmem_put{8,16,32,64,128}_nbi` /
//! `shmem_get{8,16,32,64,128}_nbi`, and `shmem_putmem_nbi` /
//! `shmem_getmem_nbi` (§shmem_put_nbi, §shmem_get_nbi). The `shmem_ctx_*`
//! forms are `rma/ctx.rs` (slice 19), which calls this module's shims for
//! `SHMEM_CTX_DEFAULT`. The C11 `shmem_put_nbi` / `shmem_get_nbi` generics
//! are macros in the generated `shmem.h` that dispatch onto these.
//!
//! ## The #71 tables
//!
//! The routines come from one invocation each of [`typed_nbi!`] and
//! [`sized_nbi!`], rows in the parent module's (#71) table format. Unit
//! tests require the rows to be exactly the parent's `TYPED` / `SIZED`
//! rows (same C types, element sizes and bit widths, in order), and the
//! rendered prototypes plus the two `_mem` routines to be exactly the
//! non-ctx `spec/shmem14-api.json` functions from `shmem_put_nbi.tex` and
//! `shmem_get_nbi.tex` (context forms: `rma/ctx.rs`). The symbol audit
//! checks the export.
//!
//! ## Semantics
//!
//! Each routine is the shim of its blocking twin with the core call
//! swapped: the same element-count check ([`super::byte_len`]), PE check
//! before the zero-count no-op, and `symmetric_address` translation; then
//! `shmem::rma::putmem_nbi` / `getmem_nbi`, which post and return. Nothing
//! is returned or kept per operation. The completion point is
//! `shmem_quiet` (§shmem_put_nbi, §shmem_get_nbi) — and
//! `shmem_barrier_all` / `shmem_barrier`, which open with the core quiet
//! (§shmem_barrier_all), and `shmem_finalize`. Until then the `source` of
//! a put must not be modified (the transport reads it in place, no copy)
//! and the `dest` of a get holds unspecified bytes. `shmem_fence` orders
//! the puts (§shmem_put_nbi) and is not a completion point. What the
//! transports do underneath, and the bound on what may accumulate between
//! quiets, are documented on the core functions.

use std::ffi::{
    c_char, c_int, c_long, c_longlong, c_schar, c_short, c_uchar, c_uint, c_ulong, c_ulonglong,
    c_ushort, c_void,
};
use std::mem::size_of;

use super::{LongDouble, byte_len};
use crate::{check, pe_index, symmetric_address};

/// Non-blocking-implicit put of `nelems` elements of `elem_size` bytes
/// (§shmem_put_nbi); also the body of `shmem_putmem_nbi` and of every
/// `shmem_ctx_*_put_nbi` on `SHMEM_CTX_DEFAULT` (`rma/ctx.rs`).
///
/// # Safety
///
/// `source` must be valid for `nelems * elem_size` byte reads and stay
/// unmodified until the next `shmem_quiet` / barrier; `dest` must be a
/// symmetric data object whose range covers the transfer (checked).
pub(super) unsafe fn put_nbi_elems(
    routine: &str,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let pe = pe_index(routine, pe);
    if nelems == 0 {
        return;
    }
    let len = byte_len(routine, nelems, elem_size);
    let target = symmetric_address(routine, dest, len);
    // SAFETY: forwarded caller contract; `len <= isize::MAX` (`byte_len`).
    check(routine, unsafe {
        shmem::rma::putmem_nbi(pe, source.cast(), len, target)
    });
}

/// Non-blocking-implicit get of `nelems` elements of `elem_size` bytes
/// (§shmem_get_nbi); also the body of `shmem_getmem_nbi` and of every
/// `shmem_ctx_*_get_nbi` on `SHMEM_CTX_DEFAULT` (`rma/ctx.rs`).
///
/// # Safety
///
/// `dest` must be valid for `nelems * elem_size` byte writes and not be
/// accessed until the next `shmem_quiet` / barrier; `source` must be a
/// symmetric data object whose range covers the transfer (checked).
pub(super) unsafe fn get_nbi_elems(
    routine: &str,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let pe = pe_index(routine, pe);
    if nelems == 0 {
        return;
    }
    let len = byte_len(routine, nelems, elem_size);
    let target = symmetric_address(routine, source, len);
    // SAFETY: forwarded caller contract; `len <= isize::MAX`.
    check(routine, unsafe {
        shmem::rma::getmem_nbi(pe, target, dest.cast(), len)
    });
}

/// Generate `shmem_<TYPENAME>_{put,get}_nbi` from one row per TYPENAME:
/// `"<C type>" => <Rust element type>, put_nbi, get_nbi;`.
macro_rules! typed_nbi {
    ($($ctype:literal => $elem:ty, $put:ident, $get:ident;)+) => {
        $(
            #[doc = concat!("`void ", stringify!($put), "(", $ctype, " *dest, const ", $ctype,
                            " *source, size_t nelems, int pe)` (§shmem_put_nbi).")]
            ///
            /// # Safety
            ///
            /// `source` must be valid for `nelems` element reads and stay
            /// unmodified until the next `shmem_quiet`; `dest` must be a
            /// symmetric data object covering `nelems` elements (checked).
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $put(dest: *mut $elem, source: *const $elem, nelems: usize, pe: c_int) {
                // SAFETY: forwarded caller contract.
                unsafe {
                    put_nbi_elems(stringify!($put), dest.cast(), source.cast(), nelems, size_of::<$elem>(), pe)
                }
            }

            #[doc = concat!("`void ", stringify!($get), "(", $ctype, " *dest, const ", $ctype,
                            " *source, size_t nelems, int pe)` (§shmem_get_nbi).")]
            ///
            /// # Safety
            ///
            /// `dest` must be valid for `nelems` element writes and not be
            /// accessed until the next `shmem_quiet`; `source` must be a
            /// symmetric data object covering `nelems` elements (checked).
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $get(dest: *mut $elem, source: *const $elem, nelems: usize, pe: c_int) {
                // SAFETY: forwarded caller contract.
                unsafe {
                    get_nbi_elems(stringify!($get), dest.cast(), source.cast(), nelems, size_of::<$elem>(), pe)
                }
            }
        )+

        /// Every typed row `(C type, element size, put, get)`, for the tests
        /// (here and `rma/ctx.rs`).
        #[cfg(test)]
        pub(super) const TYPED_NBI: &[(&str, usize, &str, &str)] =
            &[$(($ctype, size_of::<$elem>(), stringify!($put), stringify!($get)),)+];
    };
}

/// Generate `shmem_put<BITS>_nbi` / `shmem_get<BITS>_nbi` from one row per
/// size: `<BITS> => <element bytes>, put_nbi, get_nbi;`.
macro_rules! sized_nbi {
    ($($bits:literal => $bytes:literal, $put:ident, $get:ident;)+) => {
        $(
            #[doc = concat!("`void ", stringify!($put),
                            "(void *dest, const void *source, size_t nelems, int pe)` — `nelems` ",
                            stringify!($bits), "-bit elements (§shmem_put_nbi).")]
            ///
            /// # Safety
            ///
            /// As the typed nbi puts, with elements of the routine's width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $put(dest: *mut c_void, source: *const c_void, nelems: usize, pe: c_int) {
                // SAFETY: forwarded caller contract.
                unsafe { put_nbi_elems(stringify!($put), dest, source, nelems, $bytes, pe) }
            }

            #[doc = concat!("`void ", stringify!($get),
                            "(void *dest, const void *source, size_t nelems, int pe)` — `nelems` ",
                            stringify!($bits), "-bit elements (§shmem_get_nbi).")]
            ///
            /// # Safety
            ///
            /// As the typed nbi gets, with elements of the routine's width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $get(dest: *mut c_void, source: *const c_void, nelems: usize, pe: c_int) {
                // SAFETY: forwarded caller contract.
                unsafe { get_nbi_elems(stringify!($get), dest, source, nelems, $bytes, pe) }
            }
        )+

        /// Every sized row `(bits, bytes, put, get)`, for the tests (here
        /// and `rma/ctx.rs`).
        #[cfg(test)]
        pub(super) const SIZED_NBI: &[(u32, usize, &str, &str)] =
            &[$(($bits, $bytes, stringify!($put), stringify!($get)),)+];
    };
}

// v1.4 Table stdrmatypes, row for row the parent module's `typed_rma!`
// table. The sixteen rows past the 1.3 eight are #132. No ctx rows.
typed_nbi! {
    "float"              => f32,         shmem_float_put_nbi,      shmem_float_get_nbi;
    "double"             => f64,         shmem_double_put_nbi,     shmem_double_get_nbi;
    "long double"        => LongDouble,  shmem_longdouble_put_nbi, shmem_longdouble_get_nbi;
    "char"               => c_char,      shmem_char_put_nbi,       shmem_char_get_nbi;
    "signed char"        => c_schar,     shmem_schar_put_nbi,      shmem_schar_get_nbi;
    "short"              => c_short,     shmem_short_put_nbi,      shmem_short_get_nbi;
    "int"                => c_int,       shmem_int_put_nbi,        shmem_int_get_nbi;
    "long"               => c_long,      shmem_long_put_nbi,       shmem_long_get_nbi;
    "long long"          => c_longlong,  shmem_longlong_put_nbi,   shmem_longlong_get_nbi;
    "unsigned char"      => c_uchar,     shmem_uchar_put_nbi,      shmem_uchar_get_nbi;
    "unsigned short"     => c_ushort,    shmem_ushort_put_nbi,     shmem_ushort_get_nbi;
    "unsigned int"       => c_uint,      shmem_uint_put_nbi,       shmem_uint_get_nbi;
    "unsigned long"      => c_ulong,     shmem_ulong_put_nbi,      shmem_ulong_get_nbi;
    "unsigned long long" => c_ulonglong, shmem_ulonglong_put_nbi,  shmem_ulonglong_get_nbi;
    "int8_t"             => i8,          shmem_int8_put_nbi,       shmem_int8_get_nbi;
    "int16_t"            => i16,         shmem_int16_put_nbi,      shmem_int16_get_nbi;
    "int32_t"            => i32,         shmem_int32_put_nbi,      shmem_int32_get_nbi;
    "int64_t"            => i64,         shmem_int64_put_nbi,      shmem_int64_get_nbi;
    "uint8_t"            => u8,          shmem_uint8_put_nbi,      shmem_uint8_get_nbi;
    "uint16_t"           => u16,         shmem_uint16_put_nbi,     shmem_uint16_get_nbi;
    "uint32_t"           => u32,         shmem_uint32_put_nbi,     shmem_uint32_get_nbi;
    "uint64_t"           => u64,         shmem_uint64_put_nbi,     shmem_uint64_get_nbi;
    "size_t"             => usize,       shmem_size_put_nbi,       shmem_size_get_nbi;
    "ptrdiff_t"          => isize,       shmem_ptrdiff_put_nbi,    shmem_ptrdiff_get_nbi;
}

// §shmem_put_nbi / §shmem_get_nbi: the sized forms.
sized_nbi! {
    8   => 1,  shmem_put8_nbi,   shmem_get8_nbi;
    16  => 2,  shmem_put16_nbi,  shmem_get16_nbi;
    32  => 4,  shmem_put32_nbi,  shmem_get32_nbi;
    64  => 8,  shmem_put64_nbi,  shmem_get64_nbi;
    128 => 16, shmem_put128_nbi, shmem_get128_nbi;
}

/// `void shmem_putmem_nbi(void *dest, const void *source, size_t nelems,
/// int pe)` — `nelems` bytes (§shmem_put_nbi).
///
/// # Safety
///
/// As the typed nbi puts, with 1-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_putmem_nbi(
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    pe: c_int,
) {
    // SAFETY: forwarded caller contract (1-byte elements).
    unsafe { put_nbi_elems("shmem_putmem_nbi", dest, source, nelems, 1, pe) }
}

/// `void shmem_getmem_nbi(void *dest, const void *source, size_t nelems,
/// int pe)` — `nelems` bytes (§shmem_get_nbi).
///
/// # Safety
///
/// As the typed nbi gets, with 1-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_getmem_nbi(
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    pe: c_int,
) {
    // SAFETY: forwarded caller contract (1-byte elements).
    unsafe { get_nbi_elems("shmem_getmem_nbi", dest, source, nelems, 1, pe) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The inventory's `(name, prototype)` pairs for the non-ctx nbi family
    /// (`tools/inventory.py`'s `spec/shmem14-api.json`; context forms are
    /// slice 19).
    fn inventory() -> Vec<(String, String)> {
        let json = include_str!("../../spec/shmem14-api.json");
        let functions = json
            .split("\"functions\":")
            .nth(1)
            .and_then(|rest| rest.split("\"generics\":").next())
            .expect("inventory has a functions section");
        let value = |line: &str, key: &str| {
            line.trim()
                .strip_prefix(&format!("\"{key}\": \""))
                .map(|rest| rest.trim_end_matches(',').trim_end_matches('"').to_owned())
        };
        let mut out = Vec::new();
        let (mut name, mut prototype) = (None, None);
        for line in functions.lines() {
            if let Some(v) = value(line, "name") {
                name = Some(v);
            } else if let Some(v) = value(line, "prototype") {
                prototype = Some(v);
            } else if let Some(source) = value(line, "source") {
                let (name, prototype) = (name.take().unwrap(), prototype.take().unwrap());
                if (source == "shmem_put_nbi.tex" || source == "shmem_get_nbi.tex")
                    && !name.starts_with("shmem_ctx_")
                {
                    out.push((name, prototype));
                }
            }
        }
        out.sort();
        out
    }

    /// The C prototype of every routine this module exports.
    fn rendered() -> Vec<(String, String)> {
        let proto = |name: &str, t: &str| {
            format!("void {name}({t} *dest, const {t} *source, size_t nelems, int pe);")
        };
        let mut out = Vec::new();
        for &(ctype, _, put, get) in TYPED_NBI {
            out.push((put.to_owned(), proto(put, ctype)));
            out.push((get.to_owned(), proto(get, ctype)));
        }
        for name in SIZED_NBI
            .iter()
            .flat_map(|&(_, _, put, get)| [put, get])
            .chain(["shmem_putmem_nbi", "shmem_getmem_nbi"])
        {
            out.push((name.to_owned(), proto(name, "void")));
        }
        out.sort();
        out
    }

    #[test]
    fn table_matches_the_spec_inventory() {
        let inventory = inventory();
        // 24 TYPENAMEs x {put, get} + 5 sizes x {put, get} + {putmem, getmem}.
        assert_eq!(inventory.len(), 60, "inventory nbi family size");
        assert_eq!(rendered(), inventory);
    }

    /// The nbi rows are the #71 rows: same C types with the same element
    /// sizes in the same order, and the same bit widths, named after
    /// their blocking twin plus `_nbi`.
    #[test]
    fn rows_are_the_blocking_tables() {
        assert_eq!(TYPED_NBI.len(), super::super::TYPED.len());
        for (&(ctype, elem_size, put, get), row) in TYPED_NBI.iter().zip(super::super::TYPED) {
            assert_eq!((ctype, elem_size), (row.ctype, row.elem_size));
            assert_eq!(put, format!("{}_nbi", row.put));
            assert_eq!(get, format!("{}_nbi", row.get));
        }
        assert_eq!(SIZED_NBI.len(), super::super::SIZED.len());
        for (&(bits, bytes, put, get), &(b_bits, b_bytes, b_put, b_get)) in
            SIZED_NBI.iter().zip(super::super::SIZED)
        {
            assert_eq!((bits, bytes), (b_bits, b_bytes));
            assert_eq!(put, format!("{b_put}_nbi"));
            assert_eq!(get, format!("{b_get}_nbi"));
        }
    }

    /// The C DVM test (`examples/nbi_rma.c`) generates its per-type body
    /// from X-macro tables; they must list exactly this module's rows, so
    /// the C coverage cannot silently drop one.
    #[test]
    fn c_test_tables_cover_every_row() {
        let src = include_str!("../../examples/nbi_rma.c");
        let rows = |macro_name: &str| -> Vec<String> {
            let start = src
                .find(&format!("#define {macro_name}(X)"))
                .unwrap_or_else(|| panic!("nbi_rma.c lost {macro_name}"));
            src[start..]
                .lines()
                .skip(1)
                .take_while(|line| line.trim_start().starts_with("X("))
                .map(|line| line.trim().trim_end_matches('\\').trim().to_owned())
                .collect()
        };
        let typed: Vec<String> = TYPED_NBI
            .iter()
            .map(|&(ctype, _, put, _)| {
                let typename = put
                    .strip_prefix("shmem_")
                    .and_then(|s| s.strip_suffix("_put_nbi"))
                    .unwrap_or_else(|| panic!("{put}"));
                format!("X({ctype}, {typename})")
            })
            .collect();
        assert_eq!(rows("NBI_TYPES"), typed);
        let sized: Vec<String> = SIZED_NBI
            .iter()
            .map(|&(bits, bytes, _, _)| format!("X({bits}, {bytes})"))
            .collect();
        assert_eq!(rows("NBI_SIZES"), sized);
    }
}
