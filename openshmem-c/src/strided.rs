//! Strided blocking RMA (#78, extended by #132): `shmem_<TYPENAME>_iput` /
//! `_iget` for every standard RMA type in v1.4 Table stdrmatypes and the
//! sized `shmem_iput{8,16,32,64,128}` / `shmem_iget{8,16,32,64,128}`
//! (§shmem_iput, §shmem_iget). The `shmem_ctx_*` forms are generated in
//! `rma/ctx.rs` (slice 19) onto [`ctx_iput_elems`] / [`ctx_iget_elems`]
//! here ("Context forms" below). The C11
//! `_Generic` forms `shmem_iput` / `shmem_iget` are macros in the generated
//! `shmem.h` that dispatch onto the typed symbols.
//!
//! ## One table, checked against the inventory
//!
//! As in `rma.rs`: every routine comes from ONE invocation of
//! [`typed_strided!`] or [`sized_strided!`], and the unit test
//! `table_matches_the_spec_inventory` requires the rendered prototypes to
//! equal exactly the non-ctx `spec/shmem14-api.json` functions from
//! `shmem_iput.tex` and `shmem_iget.tex` (context forms: `rma/ctx.rs`).
//!
//! ## Semantics
//!
//! - **Strides** `dst` / `sst` are in elements of the routine's type
//!   (§shmem_iput, §shmem_iget: "scaled by the element size"); element `k`
//!   of the transfer is `dest[k * dst]` / `source[k * sst]` for
//!   `k < nelems`.
//! - **Stride ≥ 1.** §shmem_iput: "Both strides, dst and sst, must be
//!   greater than or equal to 1." A stride below 1 terminates the job with
//!   a usage error, checked before the zero-count return (the requirement
//!   has no `nelems` exemption). §shmem_iget does not restate the rule; it
//!   defines `dst` / `sst` with the same words, and this library applies
//!   the same check to `iget` (see "iget strides" below).
//! - **Zero elements** is a no-op after the PE and stride checks: no
//!   address is translated and nothing is transferred (as `shmem_putmem`).
//! - **Bounds.** The byte extent of each side, `((nelems - 1) * stride + 1)
//!   * sizeof(TYPE)`, is computed with checked arithmetic
//!   ([`strided_extent`]); a `usize` overflow or an extent above
//!   `isize::MAX` is a usage fatal, the same fatal path as the contiguous
//!   routines' `nelems * sizeof(TYPE)` (#71). The symmetric side's whole
//!   extent is translated through `symmetric_address` once BEFORE the
//!   first transfer, so an extent that does not lie inside one symmetric
//!   region (the heap, or the executable's data segment: the resolver's
//!   granularity, not the individual object) terminates the job with
//!   nothing transferred. The local side's extent
//!   must not wrap the address space (checked); its validity is the
//!   caller's contract, as for `shmem_put`'s source.
//! - **iput completion (§shmem_iput):** "return when the data has been
//!   copied out of the source array on the local PE but not necessarily
//!   before the data has been delivered". Each element is one core
//!   blocking `putmem`, which returns after the transport's local
//!   completion of that put (see `rma.rs`, "Put completion"); so when the
//!   loop ends every element has been copied out of `source`. Remote
//!   visibility is guaranteed at `shmem_quiet` / `shmem_barrier_all`.
//! - **iget completion (§shmem_iget):** "return when the data has been
//!   copied into the local dest array": each element is one core blocking
//!   `getmem_into`, complete before the next is issued.
//! - **Ordering:** none beyond the contiguous routines'. Element deliveries
//!   of one `iput` are unordered with respect to each other without
//!   `shmem_fence` (§shmem_fence), like any two puts to different
//!   addresses.
//!
//! ## Transfer path
//!
//! `dst == sst == 1` is a contiguous transfer and takes the contiguous
//! routines' shim (`rma::put_elems` / `rma::get_elems`: ONE transport
//! operation of `nelems * sizeof(TYPE)` bytes), which is what makes a
//! stride-1 `iput` / `iget` byte-for-byte a `put` / `get`. Any other stride
//! pair is an element loop of `nelems` blocking transport operations of
//! `sizeof(TYPE)` bytes each, as #78 specifies for the first version: no
//! coalescing of contiguous runs and no UCX iov / batched posting (later
//! optimizations once these semantics are proven).
//!
//! ## iget strides
//!
//! §shmem_iget states no constraint on the stride values (only §shmem_iput
//! does). This library still rejects `dst < 1` / `sst < 1` in `iget`
//! because: the argument definitions are word-for-word those of
//! §shmem_iput ("the stride between consecutive elements ... A value of 1
//! indicates contiguous data"); issue #78 requires strides ≥ 1 for every
//! strided routine; and the 1.3 reference implementation (Sandia
//! OpenSHMEM 1.3.5, `src/data_c.c4`, `SHMEM_DEF_IGET`) applies the same
//! positive-stride check to `iget` as to `iput`. Relaxing it later (e.g.
//! to allow `sst == 0`, one remote element replicated locally) would not
//! break any program that runs today.
//!
//! ## Context forms
//!
//! `shmem_ctx_<TYPENAME>_iput` / `_iget` and `shmem_ctx_iput<SIZE>` /
//! `_iget<SIZE>` (§shmem_iput, §shmem_iget with their `ctx` argument; no
//! `mem` form) keep every rule above: strides below 1 are fatal on both,
//! before the zero-count return; the symmetric extent is translated
//! before the first transfer. For `SHMEM_CTX_DEFAULT` they are the no-ctx
//! routine. On a created context each transfer is the core's context
//! put / get. An `iput`'s remote completion is then at
//! `shmem_ctx_quiet(ctx)`, not `shmem_quiet` / `shmem_barrier_all`. A
//! handle that `shmem_ctx_quiet` would reject terminates the job the same
//! way (`rma/ctx.rs`, "The context argument").
//!
//! ## `long double`
//!
//! 16 opaque bytes per element ([`LongDouble`], see `rma.rs`), padding
//! included; strides scale by 16.

use std::ffi::{
    c_char, c_int, c_long, c_longlong, c_schar, c_short, c_uchar, c_uint, c_ulong, c_ulonglong,
    c_ushort, c_void,
};
use std::mem::size_of;

use shmem::error::Error;

use crate::ctx::{ShmemCtx, ctx_handle};
use crate::rma::{LongDouble, get_elems, put_elems};
use crate::{check, fatal, pe_index, symmetric_address};

/// Bytes spanned by `nelems` elements of `elem_size` bytes placed `stride`
/// elements apart, first element to last inclusive:
/// `((nelems - 1) * stride + 1) * elem_size`, and 0 for no elements.
/// `None` when that overflows `usize` or exceeds `isize::MAX` (the bound
/// `slice::from_raw_parts` and pointer offsets require).
///
/// Every element offset `k * stride * elem_size` (`k < nelems`) is below
/// a `Some` extent, so it cannot overflow either.
fn strided_extent(nelems: usize, stride: usize, elem_size: usize) -> Option<usize> {
    if nelems == 0 {
        return Some(0);
    }
    (nelems - 1)
        .checked_mul(stride)?
        .checked_add(1)?
        .checked_mul(elem_size)
        .filter(|&len| isize::try_from(len).is_ok())
}

/// [`strided_extent`], or terminate the job with a usage error.
fn extent(routine: &str, nelems: usize, stride: usize, elem_size: usize) -> usize {
    strided_extent(nelems, stride, elem_size).unwrap_or_else(|| {
        fatal(
            routine,
            Error::Usage("(nelems - 1) * stride + 1 elements overflow the address space"),
        )
    })
}

/// A `ptrdiff_t` stride as a `usize`, `None` below 1 (§shmem_iput).
fn positive_stride(stride: isize) -> Option<usize> {
    usize::try_from(stride).ok().filter(|&s| s >= 1)
}

/// The two strides, or terminate the job with a usage error naming the
/// one that is below 1.
fn strides(routine: &str, dst: isize, sst: isize) -> (usize, usize) {
    let Some(dst) = positive_stride(dst) else {
        fatal(
            routine,
            Error::Usage(
                "dst (the dest stride) must be >= 1 (OpenSHMEM 1.3 shmem_iput; also applied to iget)",
            ),
        );
    };
    let Some(sst) = positive_stride(sst) else {
        fatal(
            routine,
            Error::Usage(
                "sst (the source stride) must be >= 1 (OpenSHMEM 1.3 shmem_iput; also applied to iget)",
            ),
        );
    };
    (dst, sst)
}

/// Require the local range `[addr, addr + len)` not to wrap the address
/// space, else terminate the job.
fn local_range(routine: &str, addr: *const c_void, len: usize) {
    if (addr as usize).checked_add(len).is_none() {
        fatal(
            routine,
            Error::Usage("the strided local range wraps the address space"),
        );
    }
}

/// Blocking strided put (§shmem_iput) of `nelems` elements of `elem_size`
/// bytes: `source[k * sst]` to `dest[k * dst]` on `pe`.
///
/// # Safety
///
/// `source` must be valid for reads of every element `source[k * sst]`,
/// `k < nelems` (in particular of its whole extent when the elements lie
/// in one allocation); `dest` must be a symmetric data object whose range
/// covers `((nelems - 1) * dst + 1)` elements (checked: a violation
/// terminates the job before anything is transferred).
// The C signature's six arguments plus the routine name and element size.
#[allow(clippy::too_many_arguments)]
unsafe fn iput_elems(
    routine: &str,
    dest: *mut c_void,
    source: *const c_void,
    dst: isize,
    sst: isize,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let pe_num = pe_index(routine, pe);
    let (dst, sst) = strides(routine, dst, sst);
    if dst == 1 && sst == 1 {
        // SAFETY: forwarded caller contract; with both strides 1 the
        // elements are one contiguous range of `nelems * elem_size` bytes.
        return unsafe { put_elems(routine, dest, source, nelems, elem_size, pe) };
    }
    if nelems == 0 {
        return;
    }
    let dest_extent = extent(routine, nelems, dst, elem_size);
    let source_extent = extent(routine, nelems, sst, elem_size);
    local_range(routine, source, source_extent);
    // The whole destination extent lies in one symmetric region, or the
    // job ends here with nothing written.
    symmetric_address(routine, dest, dest_extent);
    for k in 0..nelems {
        // No overflow: both offsets are below their extents (see
        // `strided_extent`).
        let (dest_off, source_off) = (k * dst * elem_size, k * sst * elem_size);
        let target = symmetric_address(routine, dest.wrapping_byte_add(dest_off), elem_size);
        // SAFETY: caller contract — `source[k * sst]` is valid for
        // `elem_size` reads; the offset is below `source_extent`, which is
        // at most `isize::MAX` and does not wrap (`local_range`).
        let bytes =
            unsafe { std::slice::from_raw_parts(source.cast::<u8>().add(source_off), elem_size) };
        check(routine, shmem::rma::putmem(pe_num, bytes, target));
    }
}

/// Blocking strided get (§shmem_iget) of `nelems` elements of `elem_size`
/// bytes: `source[k * sst]` on `pe` to the local `dest[k * dst]`.
///
/// # Safety
///
/// `dest` must be valid for writes of every element `dest[k * dst]`,
/// `k < nelems`, and must not overlap the symmetric elements read on this
/// PE; `source` must be a symmetric data object whose range covers
/// `((nelems - 1) * sst + 1)` elements (checked before anything is
/// transferred).
// The C signature's six arguments plus the routine name and element size.
#[allow(clippy::too_many_arguments)]
unsafe fn iget_elems(
    routine: &str,
    dest: *mut c_void,
    source: *const c_void,
    dst: isize,
    sst: isize,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let pe_num = pe_index(routine, pe);
    let (dst, sst) = strides(routine, dst, sst);
    if dst == 1 && sst == 1 {
        // SAFETY: forwarded caller contract (one contiguous range).
        return unsafe { get_elems(routine, dest, source, nelems, elem_size, pe) };
    }
    if nelems == 0 {
        return;
    }
    let dest_extent = extent(routine, nelems, dst, elem_size);
    let source_extent = extent(routine, nelems, sst, elem_size);
    local_range(routine, dest, dest_extent);
    symmetric_address(routine, source, source_extent);
    for k in 0..nelems {
        // No overflow: both offsets are below their extents.
        let (dest_off, source_off) = (k * dst * elem_size, k * sst * elem_size);
        let target = symmetric_address(routine, source.wrapping_byte_add(source_off), elem_size);
        // SAFETY: caller contract — `dest[k * dst]` is valid for
        // `elem_size` writes and not otherwise borrowed during the call;
        // the offset is below `dest_extent` (at most `isize::MAX`, no
        // wrap).
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(dest.cast::<u8>().add(dest_off), elem_size) };
        check(routine, shmem::rma::getmem_into(pe_num, target, bytes));
    }
}

/// Blocking strided put (§shmem_iput) on the context `ctx`: the body of
/// every `shmem_ctx_*iput*` (generated in `rma/ctx.rs`).
///
/// `SHMEM_CTX_DEFAULT` is [`iput_elems`] itself. A created context gets
/// the checks of [`iput_elems`] in the same order (PE, strides with no
/// zero-count exemption, extents, the whole destination extent translated
/// before the first transfer), and its transfers go through the core's
/// context put. Both strides 1, or a zero count, is the contiguous
/// context put (`rma::ctx::put_elems_on`), which resolves the context even
/// for zero elements. Any other stride pair is the element loop of
/// [`iput_elems`] with one context put per element. The loop is repeated
/// here rather than shared with [`iput_elems`], so the no-ctx routines'
/// code is unchanged.
///
/// # Safety
///
/// As [`iput_elems`].
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn ctx_iput_elems(
    routine: &str,
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    dst: isize,
    sst: isize,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let handle = ctx_handle(routine, ctx);
    if handle.is_default() {
        // SAFETY: forwarded caller contract.
        return unsafe { iput_elems(routine, dest, source, dst, sst, nelems, elem_size, pe) };
    }
    let pe_num = pe_index(routine, pe);
    let (dst, sst) = strides(routine, dst, sst);
    if (dst == 1 && sst == 1) || nelems == 0 {
        // SAFETY: forwarded caller contract (one contiguous range, or none).
        return unsafe {
            crate::rma::ctx::put_elems_on(routine, handle, dest, source, nelems, elem_size, pe)
        };
    }
    let dest_extent = extent(routine, nelems, dst, elem_size);
    let source_extent = extent(routine, nelems, sst, elem_size);
    local_range(routine, source, source_extent);
    symmetric_address(routine, dest, dest_extent);
    for k in 0..nelems {
        // No overflow: both offsets are below their extents.
        let (dest_off, source_off) = (k * dst * elem_size, k * sst * elem_size);
        let target = symmetric_address(routine, dest.wrapping_byte_add(dest_off), elem_size);
        // SAFETY: as in `iput_elems`.
        let bytes =
            unsafe { std::slice::from_raw_parts(source.cast::<u8>().add(source_off), elem_size) };
        check(
            routine,
            shmem::rma::ctx_putmem(handle, pe_num, bytes, target),
        );
    }
}

/// Blocking strided get (§shmem_iget) on the context `ctx`: the body of
/// every `shmem_ctx_*iget*`. [`iget_elems`] for `SHMEM_CTX_DEFAULT`;
/// otherwise its checks with the core's context get, as
/// [`ctx_iput_elems`] is to [`iput_elems`].
///
/// # Safety
///
/// As [`iget_elems`].
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn ctx_iget_elems(
    routine: &str,
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    dst: isize,
    sst: isize,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let handle = ctx_handle(routine, ctx);
    if handle.is_default() {
        // SAFETY: forwarded caller contract.
        return unsafe { iget_elems(routine, dest, source, dst, sst, nelems, elem_size, pe) };
    }
    let pe_num = pe_index(routine, pe);
    let (dst, sst) = strides(routine, dst, sst);
    if (dst == 1 && sst == 1) || nelems == 0 {
        // SAFETY: forwarded caller contract (one contiguous range, or none).
        return unsafe {
            crate::rma::ctx::get_elems_on(routine, handle, dest, source, nelems, elem_size, pe)
        };
    }
    let dest_extent = extent(routine, nelems, dst, elem_size);
    let source_extent = extent(routine, nelems, sst, elem_size);
    local_range(routine, dest, dest_extent);
    symmetric_address(routine, source, source_extent);
    for k in 0..nelems {
        // No overflow: both offsets are below their extents.
        let (dest_off, source_off) = (k * dst * elem_size, k * sst * elem_size);
        let target = symmetric_address(routine, source.wrapping_byte_add(source_off), elem_size);
        // SAFETY: as in `iget_elems`.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(dest.cast::<u8>().add(dest_off), elem_size) };
        check(
            routine,
            shmem::rma::ctx_getmem_into(handle, pe_num, target, bytes),
        );
    }
}

/// Generate `shmem_<TYPENAME>_{iput,iget}` from one row per TYPENAME:
/// `"<C type>" => <Rust element type>, iput, iget;`.
macro_rules! typed_strided {
    ($($ctype:literal => $elem:ty, $iput:ident, $iget:ident;)+) => {
        $(
            #[doc = concat!("`void ", stringify!($iput), "(", $ctype, " *dest, const ", $ctype,
                            " *source, ptrdiff_t dst, ptrdiff_t sst, size_t nelems, int pe)` \
                            (§shmem_iput).")]
            ///
            /// # Safety
            ///
            /// `source` must be valid for reads of `source[k * sst]`,
            /// `k < nelems`; `dest` must be a symmetric data object covering
            /// `(nelems - 1) * dst + 1` elements (checked).
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $iput(
                dest: *mut $elem,
                source: *const $elem,
                dst: isize,
                sst: isize,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe {
                    iput_elems(stringify!($iput), dest.cast(), source.cast(), dst, sst, nelems,
                               size_of::<$elem>(), pe)
                }
            }

            #[doc = concat!("`void ", stringify!($iget), "(", $ctype, " *dest, const ", $ctype,
                            " *source, ptrdiff_t dst, ptrdiff_t sst, size_t nelems, int pe)` \
                            (§shmem_iget).")]
            ///
            /// # Safety
            ///
            /// `dest` must be valid for writes of `dest[k * dst]`,
            /// `k < nelems`, not overlapping the symmetric source on this
            /// PE; `source` must be a symmetric data object covering
            /// `(nelems - 1) * sst + 1` elements (checked).
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $iget(
                dest: *mut $elem,
                source: *const $elem,
                dst: isize,
                sst: isize,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe {
                    iget_elems(stringify!($iget), dest.cast(), source.cast(), dst, sst, nelems,
                               size_of::<$elem>(), pe)
                }
            }
        )+

        /// Every typed row `(C type, element bytes, iput, iget)`, for the
        /// inventory test (and `rma/ctx.rs`'s).
        #[cfg(test)]
        pub(crate) const TYPED: &[(&str, usize, &str, &str)] =
            &[$(($ctype, size_of::<$elem>(), stringify!($iput), stringify!($iget)),)+];
    };
}

/// Generate `shmem_iput<BITS>` / `shmem_iget<BITS>` from one row per size:
/// `<BITS> => <element bytes>, iput, iget;`.
macro_rules! sized_strided {
    ($($bits:literal => $bytes:literal, $iput:ident, $iget:ident;)+) => {
        $(
            #[doc = concat!("`void ", stringify!($iput),
                            "(void *dest, const void *source, ptrdiff_t dst, ptrdiff_t sst, \
                            size_t nelems, int pe)` — ", stringify!($bits),
                            "-bit elements (§shmem_iput).")]
            ///
            /// # Safety
            ///
            /// As the typed iputs, with elements of the routine's width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $iput(
                dest: *mut c_void,
                source: *const c_void,
                dst: isize,
                sst: isize,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe { iput_elems(stringify!($iput), dest, source, dst, sst, nelems, $bytes, pe) }
            }

            #[doc = concat!("`void ", stringify!($iget),
                            "(void *dest, const void *source, ptrdiff_t dst, ptrdiff_t sst, \
                            size_t nelems, int pe)` — ", stringify!($bits),
                            "-bit elements (§shmem_iget).")]
            ///
            /// # Safety
            ///
            /// As the typed igets, with elements of the routine's width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $iget(
                dest: *mut c_void,
                source: *const c_void,
                dst: isize,
                sst: isize,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe { iget_elems(stringify!($iget), dest, source, dst, sst, nelems, $bytes, pe) }
            }
        )+

        /// Every sized row `(bits, bytes, iput, iget)`, for the inventory test
        /// (and `rma/ctx.rs`'s).
        #[cfg(test)]
        pub(crate) const SIZED: &[(u32, usize, &str, &str)] =
            &[$(($bits, $bytes, stringify!($iput), stringify!($iget)),)+];
    };
}

// v1.4 Table stdrmatypes (§rma_intro), as `rma.rs` (the same Rust element
// types, sized by the asserts there). The sixteen rows past the 1.3 eight
// are #132. No ctx rows.
typed_strided! {
    "float"              => f32,         shmem_float_iput,      shmem_float_iget;
    "double"             => f64,         shmem_double_iput,     shmem_double_iget;
    "long double"        => LongDouble,  shmem_longdouble_iput, shmem_longdouble_iget;
    "char"               => c_char,      shmem_char_iput,       shmem_char_iget;
    "signed char"        => c_schar,     shmem_schar_iput,      shmem_schar_iget;
    "short"              => c_short,     shmem_short_iput,      shmem_short_iget;
    "int"                => c_int,       shmem_int_iput,        shmem_int_iget;
    "long"               => c_long,      shmem_long_iput,       shmem_long_iget;
    "long long"          => c_longlong,  shmem_longlong_iput,   shmem_longlong_iget;
    "unsigned char"      => c_uchar,     shmem_uchar_iput,      shmem_uchar_iget;
    "unsigned short"     => c_ushort,    shmem_ushort_iput,     shmem_ushort_iget;
    "unsigned int"       => c_uint,      shmem_uint_iput,       shmem_uint_iget;
    "unsigned long"      => c_ulong,     shmem_ulong_iput,      shmem_ulong_iget;
    "unsigned long long" => c_ulonglong, shmem_ulonglong_iput,  shmem_ulonglong_iget;
    "int8_t"             => i8,          shmem_int8_iput,       shmem_int8_iget;
    "int16_t"            => i16,         shmem_int16_iput,      shmem_int16_iget;
    "int32_t"            => i32,         shmem_int32_iput,      shmem_int32_iget;
    "int64_t"            => i64,         shmem_int64_iput,      shmem_int64_iget;
    "uint8_t"            => u8,          shmem_uint8_iput,      shmem_uint8_iget;
    "uint16_t"           => u16,         shmem_uint16_iput,     shmem_uint16_iget;
    "uint32_t"           => u32,         shmem_uint32_iput,     shmem_uint32_iget;
    "uint64_t"           => u64,         shmem_uint64_iput,     shmem_uint64_iget;
    "size_t"             => usize,       shmem_size_iput,       shmem_size_iget;
    "ptrdiff_t"          => isize,       shmem_ptrdiff_iput,    shmem_ptrdiff_iget;
}

// §shmem_iput / §shmem_iget: the sized forms (SIZE one of 8, 16, 32, 64, 128).
sized_strided! {
    8   => 1,  shmem_iput8,   shmem_iget8;
    16  => 2,  shmem_iput16,  shmem_iget16;
    32  => 4,  shmem_iput32,  shmem_iget32;
    64  => 8,  shmem_iput64,  shmem_iget64;
    128 => 16, shmem_iput128, shmem_iget128;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The inventory's prototypes from `shmem_iput.tex` / `shmem_iget.tex`,
    /// parsed from `spec/shmem14-api.json` (one `"key": "value"` per line,
    /// as `rma::tests::inventory`; only the `functions` array; no ctx).
    fn inventory() -> Vec<(String, String)> {
        let json = include_str!("../spec/shmem14-api.json");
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
                if (source == "shmem_iput.tex" || source == "shmem_iget.tex")
                    && !name.starts_with("shmem_ctx_")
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
        let args = "ptrdiff_t dst, ptrdiff_t sst, size_t nelems, int pe";
        let mut out = Vec::new();
        for &(t, _, iput, iget) in TYPED {
            for name in [iput, iget] {
                out.push((
                    name.to_owned(),
                    format!("void {name}({t} *dest, const {t} *source, {args});"),
                ));
            }
        }
        for &(_, _, iput, iget) in SIZED {
            for name in [iput, iget] {
                out.push((
                    name.to_owned(),
                    format!("void {name}(void *dest, const void *source, {args});"),
                ));
            }
        }
        out.sort();
        out
    }

    #[test]
    fn table_matches_the_spec_inventory() {
        let inventory = inventory();
        // 24 TYPENAMEs x {iput, iget} + 5 sizes x {iput, iget}.
        assert_eq!(inventory.len(), 58, "inventory strided family size");
        assert_eq!(rendered(), inventory);
    }

    #[test]
    fn rows_name_their_typename_and_width() {
        for &(ctype, bytes, iput, iget) in TYPED {
            let typename = iput
                .strip_prefix("shmem_")
                .and_then(|s| s.strip_suffix("_iput"))
                .unwrap_or_else(|| panic!("{iput}"));
            assert_eq!(iget, format!("shmem_{typename}_iget"), "{ctype}");
            assert!(bytes > 0);
        }
        for &(bits, bytes, iput, iget) in SIZED {
            assert_eq!(bits as usize, bytes * 8, "{iput}");
            assert_eq!(iput, format!("shmem_iput{bits}"));
            assert_eq!(iget, format!("shmem_iget{bits}"));
        }
    }

    /// The C DVM test (`examples/strided_rma.c`) is generated from X-macro
    /// tables; they must list exactly this module's rows.
    #[test]
    fn c_test_tables_cover_every_row() {
        let src = include_str!("../examples/strided_rma.c");
        let rows = |macro_name: &str| -> Vec<String> {
            let start = src
                .find(&format!("#define {macro_name}(X)"))
                .unwrap_or_else(|| panic!("strided_rma.c lost {macro_name}"));
            src[start..]
                .lines()
                .skip(1)
                .take_while(|line| line.trim_start().starts_with("X("))
                .map(|line| line.trim().trim_end_matches('\\').trim().to_owned())
                .collect()
        };
        let typed: Vec<String> = TYPED
            .iter()
            .map(|&(ctype, _, iput, _)| {
                let typename = iput
                    .strip_prefix("shmem_")
                    .and_then(|s| s.strip_suffix("_iput"))
                    .unwrap_or_else(|| panic!("{iput}"));
                format!("X({ctype}, {typename})")
            })
            .collect();
        assert_eq!(rows("STRIDED_TYPES"), typed);
        let sized: Vec<String> = SIZED
            .iter()
            .map(|&(bits, bytes, _, _)| format!("X({bits}, {bytes})"))
            .collect();
        assert_eq!(rows("STRIDED_SIZES"), sized);
    }

    #[test]
    fn extent_of_stride_one_is_the_contiguous_length() {
        for elem in [1, 2, 4, 8, 16] {
            for n in [0, 1, 2, 37, 4096] {
                assert_eq!(
                    strided_extent(n, 1, elem),
                    Some(n * elem),
                    "n={n} elem={elem}"
                );
            }
        }
    }

    #[test]
    fn extent_spans_first_to_last_element() {
        // Nothing, then one element whatever the stride.
        assert_eq!(strided_extent(0, 7, 8), Some(0));
        assert_eq!(strided_extent(0, usize::MAX, 16), Some(0));
        assert_eq!(strided_extent(1, 7, 8), Some(8));
        assert_eq!(strided_extent(1, usize::MAX, 16), Some(16));
        // The spec example: 5 shorts with sst = 2 read source[0..=8].
        assert_eq!(strided_extent(5, 2, 2), Some(9 * 2));
        assert_eq!(strided_extent(3, 7, 4), Some(15 * 4));
        // A large stride that still fits: two elements 2^40 elements apart.
        assert_eq!(strided_extent(2, 1 << 40, 8), Some(((1 << 40) + 1) * 8));
    }

    #[test]
    fn extent_overflow_is_rejected() {
        // (nelems - 1) * stride overflows.
        assert_eq!(strided_extent(3, usize::MAX / 2 + 1, 1), None);
        assert_eq!(strided_extent(usize::MAX, 2, 1), None);
        // ... + 1 overflows.
        assert_eq!(strided_extent(2, usize::MAX, 1), None);
        // ... * elem_size overflows.
        assert_eq!(strided_extent(2, usize::MAX / 4, 16), None);
        // No usize overflow, but past isize::MAX.
        assert_eq!(strided_extent(2, isize::MAX as usize, 1), None);
        assert_eq!(strided_extent(isize::MAX as usize / 8 + 1, 1, 8), None);
        // The largest valid one-byte extent.
        assert_eq!(
            strided_extent(2, isize::MAX as usize - 1, 1),
            Some(isize::MAX as usize)
        );
    }

    #[test]
    fn every_element_offset_is_inside_the_extent() {
        for (n, stride, elem) in [(5, 2, 2), (37, 7, 16), (4096, 3, 1), (2, 1 << 40, 8)] {
            let extent = strided_extent(n, stride, elem).unwrap();
            let last = (n - 1) * stride * elem;
            assert_eq!(last + elem, extent, "n={n} stride={stride} elem={elem}");
        }
    }

    #[test]
    fn strides_below_one_are_rejected() {
        assert_eq!(positive_stride(1), Some(1));
        assert_eq!(positive_stride(7), Some(7));
        assert_eq!(positive_stride(isize::MAX), Some(isize::MAX as usize));
        assert_eq!(positive_stride(0), None);
        assert_eq!(positive_stride(-1), None);
        assert_eq!(positive_stride(isize::MIN), None);
    }
}
