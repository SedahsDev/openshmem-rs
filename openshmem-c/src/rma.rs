//! Typed and sized contiguous blocking RMA (#71): `shmem_<TYPENAME>_put`,
//! `_get`, `_p`, `_g` for the eight 1.3 TYPENAMEs (§shmem_put, §shmem_get,
//! §shmem_p, §shmem_g; float, double, longdouble, char, short, int, long,
//! longlong) and the sized `shmem_put{8,16,32,64,128}` /
//! `shmem_get{8,16,32,64,128}`. The C11 `_Generic` forms (`shmem_put`,
//! `shmem_get`, `shmem_p`, `shmem_g`) are macros in the generated
//! `shmem.h` that dispatch onto these symbols.
//!
//! ## One table, checked against the inventory
//!
//! Every routine comes from ONE invocation of [`typed_rma!`] or
//! [`sized_rma!`] (a row per TYPENAME / size), never a hand-written copy.
//! The unit test `table_matches_the_spec_inventory` renders each row's C
//! prototype and requires the set to equal exactly the
//! `spec/shmem13-api.json` functions from `shmem_put.tex`, `shmem_get.tex`,
//! `shmem_p.tex` and `shmem_g.tex` (minus `shmem_putmem`/`shmem_getmem`,
//! which live in `lib.rs`), so a missing, extra or mistyped row fails
//! `cargo test`. The symbol audit then checks they are exported.
//!
//! ## Shims onto the byte surface
//!
//! Each routine is a thin translation onto the core's `putmem` /
//! `getmem_into`: `nelems * sizeof(TYPE)` bytes, both pointers through the
//! shared `symmetric_address` translation (heap first, then the
//! executable's data segment, §Memory Model), the PE through `pe_index`.
//! So the typed routines inherit exactly the byte routines' semantics:
//!
//! - **Element count → byte length** is checked: a product that overflows
//!   `size_t` or exceeds `isize::MAX` terminates the job with a usage
//!   error instead of wrapping into a short transfer.
//! - **Zero elements** is a no-op after the PE check (as `shmem_putmem`):
//!   no address is translated and nothing is transferred.
//! - **Put completion (§shmem_put):** the routine returns once `source`
//!   may be reused, because the core's blocking put returns only after
//!   the transport completes the operation. On UCX the source is copied
//!   into an owned buffer and the core waits for `ucp_put_nbx` request
//!   completion, which UCX defines as *local* completion (`ucp.h`,
//!   `ucp_put_nbx` note: "the completion of a put operation signals the
//!   local buffer can be reused"; remote completion needs a flush). On
//!   libfabric the core posts `fi_write` from the source and waits for its
//!   completion (delivery-complete under a granted `FI_DELIVERY_COMPLETE`,
//!   origin-complete in read-fence mode; the default build's
//!   passive-progress limit (#59) applies). The specification's
//!   completion point for remote visibility is `shmem_quiet` /
//!   `shmem_barrier_all` (§shmem_quiet), which flush every endpoint; that
//!   is the portable guarantee. When the libfabric provider granted
//!   `FI_DELIVERY_COMPLETE`, the blocking put's own completion is already
//!   delivery-complete, so the data is at the target when the routine
//!   returns (stricter than §shmem_put requires).
//! - **`shmem_<T>_p` (§shmem_p)** is the same blocking put of one element.
//!   It returns only after that transport completion, which §shmem_p
//!   permits (it does not require an earlier return); as for put, the
//!   spec's completion point is quiet, and a granted
//!   `FI_DELIVERY_COMPLETE` makes the return itself delivery-complete.
//! - **Get / `_g` (§shmem_get, §shmem_g):** return with the data in the
//!   local array / as the return value (the core's blocking get waits for
//!   the transport's get completion before copying out).
//! - **Ordering:** deliveries to different addresses are unordered
//!   without `shmem_fence` (§shmem_fence); these shims add no ordering of
//!   their own.
//!
//! ## `shmem_<T>_p` and `shmem_wait` (open question from #74)
//!
//! An aligned `shmem_<T>_p` is delivered as ONE transport put of exactly
//! `sizeof(T)` bytes — the shim never splits it. That does NOT make the
//! remote store single-copy atomic: how the bytes land is the writer
//! path's property, and the core `sync` module records (§shmem_wait,
//! implementation notes) that none of the gated paths guarantees it
//! architecturally (UCX cma: a kernel `rep movsb` copy; sysv: `memcpy`;
//! tcp: possibly split across target progress rounds). So no untorn-value
//! guarantee is claimed for a `_p`-updated wait variable; an untorn
//! update needs an AMO (#72/#73).
//!
//! ## `long double`
//!
//! `long double` is 16 bytes on both supported LP64 Linux targets: on
//! x86_64 an 80-bit x87 value plus 6 padding bytes, on aarch64 an IEEE
//! binary128. The library treats it as 16 opaque bytes ([`LongDouble`])
//! and transfers `sizeof(long double)`, padding included (the put/get
//! routines move the caller's bytes verbatim; `_p` moves the 16-byte
//! argument slot, whose x86_64 padding bytes are unspecified, as C
//! leaves padding). Rust has no type with C's by-value `long double`
//! ABI (x87 stack on x86_64, a q register on aarch64), so
//! `shmem_longdouble_p` / `_g` are naked-function shims in
//! `rma/longdouble_abi.rs` that hand the value over by address.

use std::ffi::{c_char, c_int, c_long, c_longlong, c_short, c_void};
use std::mem::{MaybeUninit, size_of};

use shmem::error::Error;

use crate::{check, fatal, pe_index, symmetric_address};

mod longdouble_abi;
mod nbi;

/// C `long double` as 16 opaque bytes with its alignment (see the module
/// docs). Only ever handled through pointers or copied as bytes (the
/// reductions' C combine helper reads and writes it as `long double`,
/// reductions/extended.rs).
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(crate) struct LongDouble(pub(crate) [u8; 16]);

// The C TYPENAME types map onto these Rust types by size (LP64 Linux, the
// only data model the library builds for; `longdouble_abi` refuses other
// targets).
const _: () = {
    assert!(size_of::<c_char>() == 1);
    assert!(size_of::<c_short>() == 2);
    assert!(size_of::<c_int>() == 4);
    assert!(size_of::<c_long>() == 8);
    assert!(size_of::<c_longlong>() == 8);
    assert!(size_of::<f32>() == 4);
    assert!(size_of::<f64>() == 8);
    // sizeof(long double) on x86_64 and aarch64 Linux.
    assert!(size_of::<LongDouble>() == 16);
    assert!(align_of::<LongDouble>() == 16);
};

/// Types whose every bit pattern is a valid value, so a `_g` may return
/// whatever bytes the transport delivered.
///
/// # Safety
///
/// Implement only for types with no padding and no invalid bit patterns.
unsafe trait AnyBits: Copy {}
// SAFETY: primitive integers and floats: no padding, every bit pattern valid
// (`c_char` is `i8` or `u8`, `c_long`/`c_longlong` are `i64` on LP64).
unsafe impl AnyBits for i8 {}
// SAFETY: as above.
unsafe impl AnyBits for u8 {}
// SAFETY: as above.
unsafe impl AnyBits for i16 {}
// SAFETY: as above.
unsafe impl AnyBits for i32 {}
// SAFETY: as above.
unsafe impl AnyBits for i64 {}
// SAFETY: as above.
unsafe impl AnyBits for f32 {}
// SAFETY: as above.
unsafe impl AnyBits for f64 {}
// SAFETY: a `[u8; 16]` wrapper whose size equals its alignment (16): no
// padding, every bit pattern valid.
unsafe impl AnyBits for LongDouble {}

/// `nelems * elem_size` if it is a valid in-memory length (no `usize`
/// overflow, at most `isize::MAX`, the bound `slice::from_raw_parts`
/// requires), else `None`.
fn transfer_len(nelems: usize, elem_size: usize) -> Option<usize> {
    nelems
        .checked_mul(elem_size)
        .filter(|&len| isize::try_from(len).is_ok())
}

/// [`transfer_len`], or terminate the job with a usage error.
fn byte_len(routine: &str, nelems: usize, elem_size: usize) -> usize {
    transfer_len(nelems, elem_size).unwrap_or_else(|| {
        fatal(
            routine,
            Error::Usage("nelems * element size overflows the address space"),
        )
    })
}

/// Blocking put of `nelems` elements of `elem_size` bytes (§shmem_put);
/// also the body of `shmem_putmem` (`elem_size == 1`).
///
/// # Safety
///
/// `source` must be valid for `nelems * elem_size` byte reads; `dest` must
/// be a symmetric data object whose range covers the transfer (checked by
/// the translation: a violation terminates the job).
pub(crate) unsafe fn put_elems(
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
    // SAFETY: caller contract — `source` is valid for `len` reads; `len`
    // is at most `isize::MAX` (`byte_len`).
    let bytes = unsafe { std::slice::from_raw_parts(source.cast::<u8>(), len) };
    check(routine, shmem::rma::putmem(pe, bytes, target));
}

/// Blocking get of `nelems` elements of `elem_size` bytes (§shmem_get);
/// also the body of `shmem_getmem` (`elem_size == 1`).
///
/// # Safety
///
/// `dest` must be valid for `nelems * elem_size` byte writes and must not
/// overlap the symmetric range read on this PE; `source` must be a
/// symmetric data object whose range covers the transfer (checked).
pub(crate) unsafe fn get_elems(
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
    // SAFETY: caller contract — `dest` is valid for `len` writes and not
    // otherwise borrowed during the call; `len <= isize::MAX`.
    let bytes = unsafe { std::slice::from_raw_parts_mut(dest.cast::<u8>(), len) };
    check(routine, shmem::rma::getmem_into(pe, target, bytes));
}

/// `shmem_<T>_p`: one blocking put of exactly `size_of::<T>()` bytes
/// (§shmem_p; see the module docs on what this does and does not give a
/// concurrent `shmem_wait`).
fn put_value<T: AnyBits>(routine: &str, dest: *mut T, value: &T, pe: c_int) {
    let pe = pe_index(routine, pe);
    let target = symmetric_address(routine, dest.cast(), size_of::<T>());
    // SAFETY: `value` is a live `T` (`AnyBits`: no padding, so every byte
    // is initialized) viewed as its `size_of::<T>()` bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(std::ptr::from_ref(value).cast::<u8>(), size_of::<T>())
    };
    check(routine, shmem::rma::putmem(pe, bytes, target));
}

/// `shmem_<T>_g`: one blocking get of `size_of::<T>()` bytes (§shmem_g).
fn get_value<T: AnyBits>(routine: &str, addr: *const T, pe: c_int) -> T {
    let pe = pe_index(routine, pe);
    let target = symmetric_address(routine, addr.cast(), size_of::<T>());
    let mut value = MaybeUninit::<T>::zeroed();
    // SAFETY: the zeroed `MaybeUninit<T>` is `size_of::<T>()` initialized
    // bytes, exclusively borrowed here.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<T>()) };
    check(routine, shmem::rma::getmem_into(pe, target, bytes));
    // SAFETY: fully initialized (zeroed, then overwritten by the get), and
    // every bit pattern is a valid `T` (`AnyBits`).
    unsafe { value.assume_init() }
}

/// Generate `shmem_<TYPENAME>_{put,get,p,g}` from one row per TYPENAME.
///
/// Row: `"<C type>" => <Rust element type>, <p/g kind>, put, get, p, g;`.
/// The p/g kind is `by_value` (the Rust type has the C type's by-value
/// ABI) or `abi_shim` (the pair is defined in `longdouble_abi`; the row
/// still names it for the inventory test).
macro_rules! typed_rma {
    ($($ctype:literal => $elem:ty, $kind:ident, $put:ident, $get:ident, $p:ident, $g:ident;)+) => {
        $(
            typed_rma!(@put_get $ctype, $elem, $put, $get);
            typed_rma!(@p_g $kind, $ctype, $elem, $p, $g);
        )+

        /// Every typed row, for the inventory test.
        #[cfg(test)]
        const TYPED: &[TypedRow] = &[$(TypedRow {
            ctype: $ctype,
            elem_size: size_of::<$elem>(),
            put: stringify!($put),
            get: stringify!($get),
            p: stringify!($p),
            g: stringify!($g),
        },)+];
    };

    (@put_get $ctype:literal, $elem:ty, $put:ident, $get:ident) => {
        #[doc = concat!("`void ", stringify!($put), "(", $ctype, " *dest, const ", $ctype,
                        " *source, size_t nelems, int pe)` (§shmem_put).")]
        ///
        /// # Safety
        ///
        /// `source` must be valid for `nelems` element reads; `dest` must be
        /// a symmetric data object covering `nelems` elements (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $put(dest: *mut $elem, source: *const $elem, nelems: usize, pe: c_int) {
            // SAFETY: forwarded caller contract.
            unsafe {
                put_elems(stringify!($put), dest.cast(), source.cast(), nelems, size_of::<$elem>(), pe)
            }
        }

        #[doc = concat!("`void ", stringify!($get), "(", $ctype, " *dest, const ", $ctype,
                        " *source, size_t nelems, int pe)` (§shmem_get).")]
        ///
        /// # Safety
        ///
        /// `dest` must be valid for `nelems` element writes and must not
        /// overlap the symmetric source range on this PE; `source` must be a
        /// symmetric data object covering `nelems` elements (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $get(dest: *mut $elem, source: *const $elem, nelems: usize, pe: c_int) {
            // SAFETY: forwarded caller contract.
            unsafe {
                get_elems(stringify!($get), dest.cast(), source.cast(), nelems, size_of::<$elem>(), pe)
            }
        }
    };

    (@p_g by_value, $ctype:literal, $elem:ty, $p:ident, $g:ident) => {
        #[doc = concat!("`void ", stringify!($p), "(", $ctype, " *dest, ", $ctype,
                        " value, int pe)` (§shmem_p).")]
        ///
        /// # Safety
        ///
        /// `dest` must be a symmetric data object of the routine's type
        /// (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $p(dest: *mut $elem, value: $elem, pe: c_int) {
            put_value(stringify!($p), dest, &value, pe);
        }

        #[doc = concat!("`", $ctype, " ", stringify!($g), "(const ", $ctype,
                        " *addr, int pe)` (§shmem_g).")]
        ///
        /// # Safety
        ///
        /// `addr` must be a symmetric data object of the routine's type
        /// (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $g(addr: *const $elem, pe: c_int) -> $elem {
            get_value(stringify!($g), addr, pe)
        }
    };

    (@p_g abi_shim, $ctype:literal, $elem:ty, $p:ident, $g:ident) => {};
}

/// Generate `shmem_put<BITS>` / `shmem_get<BITS>` from one row per size:
/// `<BITS> => <element bytes>, put, get;`.
macro_rules! sized_rma {
    ($($bits:literal => $bytes:literal, $put:ident, $get:ident;)+) => {
        $(
            #[doc = concat!("`void ", stringify!($put),
                            "(void *dest, const void *source, size_t nelems, int pe)` — `nelems` ",
                            stringify!($bits), "-bit elements (§shmem_put).")]
            ///
            /// # Safety
            ///
            /// As the typed puts, with elements of the routine's width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $put(dest: *mut c_void, source: *const c_void, nelems: usize, pe: c_int) {
                // SAFETY: forwarded caller contract.
                unsafe { put_elems(stringify!($put), dest, source, nelems, $bytes, pe) }
            }

            #[doc = concat!("`void ", stringify!($get),
                            "(void *dest, const void *source, size_t nelems, int pe)` — `nelems` ",
                            stringify!($bits), "-bit elements (§shmem_get).")]
            ///
            /// # Safety
            ///
            /// As the typed gets, with elements of the routine's width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $get(dest: *mut c_void, source: *const c_void, nelems: usize, pe: c_int) {
                // SAFETY: forwarded caller contract.
                unsafe { get_elems(stringify!($get), dest, source, nelems, $bytes, pe) }
            }
        )+

        /// Every sized row `(bits, bytes, put, get)`, for the inventory test.
        #[cfg(test)]
        const SIZED: &[(u32, usize, &str, &str)] =
            &[$(($bits, $bytes, stringify!($put), stringify!($get)),)+];
    };
}

#[cfg(test)]
struct TypedRow {
    ctype: &'static str,
    elem_size: usize,
    put: &'static str,
    get: &'static str,
    p: &'static str,
    g: &'static str,
}

// The 1.3 RMA TYPENAME table (§shmem_put Table "RMA types and names").
typed_rma! {
    "float"       => f32,        by_value, shmem_float_put,      shmem_float_get,      shmem_float_p,      shmem_float_g;
    "double"      => f64,        by_value, shmem_double_put,     shmem_double_get,     shmem_double_p,     shmem_double_g;
    "long double" => LongDouble, abi_shim, shmem_longdouble_put, shmem_longdouble_get, shmem_longdouble_p, shmem_longdouble_g;
    "char"        => c_char,     by_value, shmem_char_put,       shmem_char_get,       shmem_char_p,       shmem_char_g;
    "short"       => c_short,    by_value, shmem_short_put,      shmem_short_get,      shmem_short_p,      shmem_short_g;
    "int"         => c_int,      by_value, shmem_int_put,        shmem_int_get,        shmem_int_p,        shmem_int_g;
    "long"        => c_long,     by_value, shmem_long_put,       shmem_long_get,       shmem_long_p,       shmem_long_g;
    "long long"   => c_longlong, by_value, shmem_longlong_put,   shmem_longlong_get,   shmem_longlong_p,   shmem_longlong_g;
}

// §shmem_put / §shmem_get: the sized forms.
sized_rma! {
    8   => 1,  shmem_put8,   shmem_get8;
    16  => 2,  shmem_put16,  shmem_get16;
    32  => 4,  shmem_put32,  shmem_get32;
    64  => 8,  shmem_put64,  shmem_get64;
    128 => 16, shmem_put128, shmem_get128;
}

/// Body of `shmem_longdouble_p`, called by its ABI shim with the address
/// of the by-value argument.
///
/// # Safety
///
/// `value` must be valid for one 16-byte read; `dest` as for `_p`.
unsafe extern "C" fn longdouble_p_impl(dest: *mut LongDouble, pe: c_int, value: *const LongDouble) {
    // SAFETY: the shim passes the argument's 16-byte slot (x86_64: the
    // caller's stack argument area; aarch64: its own frame's copy of q0),
    // live for this call. Read unaligned: no alignment is assumed.
    let value = unsafe { value.read_unaligned() };
    put_value("shmem_longdouble_p", dest, &value, pe);
}

/// Body of `shmem_longdouble_g`, called by its ABI shim with a 16-byte
/// scratch slot the shim then loads into the return register.
///
/// # Safety
///
/// `out` must be valid for one 16-byte write; `addr` as for `_g`.
unsafe extern "C" fn longdouble_g_impl(addr: *const LongDouble, pe: c_int, out: *mut LongDouble) {
    let value = get_value("shmem_longdouble_g", addr, pe);
    // SAFETY: the shim passes a 16-byte slot in its own frame, live until it
    // returns; unaligned write, no alignment assumed.
    unsafe { out.write_unaligned(value) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The inventory's prototypes for the contiguous blocking RMA family,
    /// parsed from `spec/shmem13-api.json` (no JSON crate: the file is
    /// generated with one `"key": "value"` per line).
    fn inventory() -> Vec<(String, String)> {
        let json = include_str!("../spec/shmem13-api.json");
        // Only the `functions` array; the `generics` that follow it have
        // the same keys with TYPE prototypes.
        let functions = json
            .split("\"generics\":")
            .next()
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
                let family = [
                    "shmem_put.tex",
                    "shmem_get.tex",
                    "shmem_p.tex",
                    "shmem_g.tex",
                ];
                if family.contains(&source.as_str())
                    && name != "shmem_putmem"
                    && name != "shmem_getmem"
                {
                    out.push((name, prototype));
                }
            }
        }
        out.sort();
        out
    }

    /// The C prototype of every routine the two tables generate.
    fn rendered() -> Vec<(String, String)> {
        let mut out = Vec::new();
        for row in TYPED {
            let t = row.ctype;
            for (name, proto) in [
                (
                    row.put,
                    format!(
                        "void {}({t} *dest, const {t} *source, size_t nelems, int pe);",
                        row.put
                    ),
                ),
                (
                    row.get,
                    format!(
                        "void {}({t} *dest, const {t} *source, size_t nelems, int pe);",
                        row.get
                    ),
                ),
                (
                    row.p,
                    format!("void {}({t} *dest, {t} value, int pe);", row.p),
                ),
                (row.g, format!("{t} {}(const {t} *addr, int pe);", row.g)),
            ] {
                out.push((name.to_owned(), proto));
            }
        }
        for &(_, _, put, get) in SIZED {
            for name in [put, get] {
                out.push((
                    name.to_owned(),
                    format!("void {name}(void *dest, const void *source, size_t nelems, int pe);"),
                ));
            }
        }
        out.sort();
        out
    }

    #[test]
    fn table_matches_the_spec_inventory() {
        let inventory = inventory();
        // 8 TYPENAMEs x {put, get, p, g} + 5 sizes x {put, get}.
        assert_eq!(inventory.len(), 42, "inventory RMA family size");
        assert_eq!(rendered(), inventory);
    }

    #[test]
    fn sized_rows_match_their_bit_widths() {
        for &(bits, bytes, put, get) in SIZED {
            assert_eq!(bits as usize, bytes * 8, "{put}");
            assert_eq!(put, format!("shmem_put{bits}"));
            assert_eq!(get, format!("shmem_get{bits}"));
        }
    }

    #[test]
    fn typed_rows_name_their_typename() {
        for row in TYPED {
            let typename = row.ctype.replace(' ', "");
            assert_eq!(row.put, format!("shmem_{typename}_put"));
            assert_eq!(row.get, format!("shmem_{typename}_get"));
            assert_eq!(row.p, format!("shmem_{typename}_p"));
            assert_eq!(row.g, format!("shmem_{typename}_g"));
            assert!(row.elem_size > 0);
        }
    }

    /// The C DVM test (`examples/typed_rma.c`) is generated from an
    /// X-macro type table; it must list exactly this module's TYPENAMEs and
    /// sizes, so the C coverage cannot silently drop a row.
    #[test]
    fn c_test_tables_cover_every_row() {
        let src = include_str!("../examples/typed_rma.c");
        let rows = |macro_name: &str| -> Vec<String> {
            let start = src
                .find(&format!("#define {macro_name}(X)"))
                .unwrap_or_else(|| panic!("typed_rma.c lost {macro_name}"));
            src[start..]
                .lines()
                .skip(1)
                .take_while(|line| line.trim_start().starts_with("X("))
                .map(|line| line.trim().trim_end_matches('\\').trim().to_owned())
                .collect()
        };
        let typed: Vec<String> = TYPED
            .iter()
            .map(|row| format!("X({}, {})", row.ctype, row.ctype.replace(' ', "")))
            .collect();
        assert_eq!(rows("RMA_TYPES"), typed);
        let sized: Vec<String> = SIZED
            .iter()
            .map(|&(bits, bytes, _, _)| format!("X({bits}, {bytes})"))
            .collect();
        assert_eq!(rows("RMA_SIZES"), sized);
    }

    #[test]
    fn element_count_overflow_is_rejected() {
        assert_eq!(transfer_len(0, 16), Some(0));
        assert_eq!(transfer_len(3, 8), Some(24));
        assert_eq!(transfer_len(usize::MAX, 2), None);
        assert_eq!(transfer_len(usize::MAX / 16 + 1, 16), None);
        // No usize overflow, but past isize::MAX (from_raw_parts' bound).
        assert_eq!(transfer_len(isize::MAX as usize / 8 + 1, 8), None);
        assert_eq!(
            transfer_len(isize::MAX as usize, 1),
            Some(isize::MAX as usize)
        );
    }
}
