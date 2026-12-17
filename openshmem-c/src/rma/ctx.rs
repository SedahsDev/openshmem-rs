//! Context RMA (OpenSHMEM 1.4 communication contexts, slice 19 of #126):
//! every `shmem_ctx_*` routine of §shmem_put, §shmem_get, §shmem_put_nbi,
//! §shmem_get_nbi, §shmem_iput, §shmem_iget, §shmem_p and §shmem_g. That is
//! the typed forms for every standard RMA type of v1.4 Table stdrmatypes,
//! the sized forms (`SIZE` 8, 16, 32, 64, 128) of all six array families,
//! and the `mem` forms of put, get, put_nbi and get_nbi (§shmem_iput and
//! §shmem_iget have no `mem` form): 226 symbols. The C11 ctx-arity
//! generics (`shmem_put(ctx, dest, source, nelems, pe)`, ...) are macros
//! in the generated `shmem.h` (#128) that dispatch onto these symbols.
//!
//! ## One table
//!
//! The typed routines come from ONE invocation of [`typed_ctx_rma!`],
//! one row per TYPENAME naming all eight context routines of that type,
//! and the sized ones from one invocation of [`sized_ctx_rma!`]; the four
//! `mem` routines are written out below, as the non-ctx ones are in
//! `lib.rs` and `nbi.rs`. Unit tests pin the rows to slice 06's tables
//! row for row: the same C types, element sizes, order and bit widths as
//! `rma::TYPED` / `SIZED`, `nbi::TYPED_NBI` / `SIZED_NBI` and
//! `strided::TYPED` / `SIZED`, and every context name is its non-ctx
//! twin's with `shmem_` replaced by `shmem_ctx_`. A further test requires
//! the rendered prototypes to equal exactly the `shmem_ctx_*` functions
//! `spec/shmem14-api.json` lists for those eight `.tex` files, and the
//! symbol audit checks the exports.
//!
//! ## The context argument
//!
//! Every routine decodes `ctx` with [`ctx_handle`], the decode
//! `shmem_ctx_quiet` uses, before it looks at any other argument.
//!
//! - **`SHMEM_CTX_DEFAULT`** runs the no-ctx routine's own shim
//!   (`rma::put_elems`, `nbi::put_nbi_elems`, `strided::iput_elems`,
//!   `rma::put_value`, ...): §shmem_put, "When this argument is not
//!   provided, the operation is performed on SHMEM_CTX_DEFAULT". From
//!   there on `shmem_ctx_int_put(SHMEM_CTX_DEFAULT, ...)` and
//!   `shmem_int_put(...)` are one code path. The no-ctx routines
//!   themselves are not changed by this module and never consult it.
//! - **A created context**: the same checks as the no-ctx shim (PE,
//!   element count, address translation), then the core's context entry
//!   (`shmem::rma::ctx_putmem`, `ctx_getmem_into`, `ctx_putmem_nbi`,
//!   `ctx_getmem_nbi`). That entry resolves the handle (one `Acquire`
//!   load of its slot, a generation compare and, for a single-threaded
//!   context, a creator-thread compare; no lock, so the FUNNELED path
//!   stays lock-free) and runs the transfer on the context's own
//!   connection: UCX, the context's worker; libfabric, its endpoint.
//!   Completion follows the routine's section, on that context: a
//!   blocking put returns once `source` may be reused, a get once `dest`
//!   holds the data, and the remote completion of a put, `put_nbi`,
//!   `iput` or `p`, and the delivery of a `get_nbi`, are guaranteed at
//!   `shmem_ctx_quiet(ctx)` (or `shmem_ctx_destroy(ctx)`). `shmem_quiet`,
//!   `shmem_barrier_all`, `shmem_barrier` and the allocation barriers
//!   complete the default context only (§shmem_quiet "on the given
//!   context", §shmem_barrier_all), so a program must `shmem_ctx_quiet`
//!   a context before a barrier that publishes its puts.
//! - **Any other handle** gets exactly what `shmem_ctx_quiet` gives it: a
//!   value no `shmem_ctx_create` returned fails the decode, and a
//!   destroyed or stale handle (or a PRIVATE context used off its creator
//!   thread) fails the core's resolution, with the same `openshmem:
//!   <routine>: usage error: ...` text, and the job terminates. A zero
//!   count is no exemption: on a created context it still goes to the
//!   core, which runs its PE, address and context checks and transfers
//!   nothing. (For `SHMEM_CTX_DEFAULT` a zero count is the no-ctx
//!   routine's no-op.)
//!
//! A strided routine keeps the no-ctx rules (`strided.rs`): strides below
//! 1 are a fatal usage error on `iput` and `iget` alike, before the zero
//! count return; the whole symmetric extent is translated before the
//! first transfer.
//!
//! ## `long double`
//!
//! As in `rma.rs`: 16 opaque bytes. `shmem_ctx_longdouble_p` / `_g` are
//! naked-function shims in `rma/longdouble_abi.rs` that pass the
//! by-value argument (or the result) through memory to
//! [`ctx_longdouble_p_impl`] / [`ctx_longdouble_g_impl`].

use std::ffi::{
    c_char, c_int, c_long, c_longlong, c_schar, c_short, c_uchar, c_uint, c_ulong, c_ulonglong,
    c_ushort, c_void,
};
use std::mem::{MaybeUninit, size_of};

use shmem::ctx::CtxHandle;

use super::{AnyBits, LongDouble, byte_len, get_elems, get_value, put_elems, put_value};
use crate::ctx::{ShmemCtx, ctx_handle};
use crate::{check, pe_index, symmetric_address};

/// The created context `ctx` names for `routine`, or `None` for
/// `SHMEM_CTX_DEFAULT`. A token no `shmem_ctx_create` returned terminates
/// the job here ([`ctx_handle`], as in `shmem_ctx_quiet`).
#[inline]
fn created(routine: &str, ctx: ShmemCtx) -> Option<CtxHandle> {
    let handle = ctx_handle(routine, ctx);
    (!handle.is_default()).then_some(handle)
}

/// Blocking put of `nelems` elements of `elem_size` bytes on `ctx`
/// (§shmem_put); the body of every context put (typed, sized, `mem`).
///
/// # Safety
///
/// As [`put_elems`]: `source` valid for `nelems * elem_size` byte reads;
/// `dest` a symmetric data object covering the transfer (checked).
unsafe fn put_elems_ctx(
    routine: &str,
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    match created(routine, ctx) {
        // SAFETY: forwarded caller contract.
        None => unsafe { put_elems(routine, dest, source, nelems, elem_size, pe) },
        // SAFETY: forwarded caller contract.
        Some(handle) => unsafe {
            put_elems_on(routine, handle, dest, source, nelems, elem_size, pe)
        },
    }
}

/// [`put_elems_ctx`] on a created context `handle`, also the contiguous
/// (and zero-count) case of a context `iput` (`strided.rs`): the no-ctx
/// shim's PE, element-count and address checks, then the core's context
/// put. A zero count reaches the core too, which resolves the context and
/// transfers nothing (module docs).
///
/// # Safety
///
/// As [`put_elems_ctx`].
pub(crate) unsafe fn put_elems_on(
    routine: &str,
    handle: CtxHandle,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let pe = pe_index(routine, pe);
    let len = byte_len(routine, nelems, elem_size);
    let target = symmetric_address(routine, dest, len);
    let bytes: &[u8] = if len == 0 {
        &[]
    } else {
        // SAFETY: caller contract — `source` is valid for `len` reads; `len`
        // is at most `isize::MAX` (`byte_len`).
        unsafe { std::slice::from_raw_parts(source.cast::<u8>(), len) }
    };
    check(routine, shmem::rma::ctx_putmem(handle, pe, bytes, target));
}

/// Blocking get of `nelems` elements of `elem_size` bytes on `ctx`
/// (§shmem_get); the body of every context get.
///
/// # Safety
///
/// As [`get_elems`]: `dest` valid for `nelems * elem_size` byte writes and
/// not overlapping the symmetric range read on this PE; `source` a
/// symmetric data object covering the transfer (checked).
unsafe fn get_elems_ctx(
    routine: &str,
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    match created(routine, ctx) {
        // SAFETY: forwarded caller contract.
        None => unsafe { get_elems(routine, dest, source, nelems, elem_size, pe) },
        // SAFETY: forwarded caller contract.
        Some(handle) => unsafe {
            get_elems_on(routine, handle, dest, source, nelems, elem_size, pe)
        },
    }
}

/// [`get_elems_ctx`] on a created context `handle`, also the contiguous
/// (and zero-count) case of a context `iget` (see [`put_elems_on`]).
///
/// # Safety
///
/// As [`get_elems_ctx`].
pub(crate) unsafe fn get_elems_on(
    routine: &str,
    handle: CtxHandle,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let pe = pe_index(routine, pe);
    let len = byte_len(routine, nelems, elem_size);
    let target = symmetric_address(routine, source, len);
    let bytes: &mut [u8] = if len == 0 {
        &mut []
    } else {
        // SAFETY: caller contract — `dest` is valid for `len` writes and not
        // otherwise borrowed during the call; `len <= isize::MAX`.
        unsafe { std::slice::from_raw_parts_mut(dest.cast::<u8>(), len) }
    };
    check(
        routine,
        shmem::rma::ctx_getmem_into(handle, pe, target, bytes),
    );
}

/// Non-blocking-implicit put on `ctx` (§shmem_put_nbi); the body of every
/// context `put_nbi`. On a created context it is complete at
/// `shmem_ctx_quiet(ctx)`, not at `shmem_quiet`.
///
/// # Safety
///
/// `source` must be valid for `nelems * elem_size` byte reads and stay
/// unmodified until the context's next `shmem_ctx_quiet` (for
/// `SHMEM_CTX_DEFAULT`: the next `shmem_quiet` / barrier); `dest` a
/// symmetric data object covering the transfer (checked).
unsafe fn put_nbi_elems_ctx(
    routine: &str,
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let Some(handle) = created(routine, ctx) else {
        // SAFETY: forwarded caller contract.
        return unsafe { super::nbi::put_nbi_elems(routine, dest, source, nelems, elem_size, pe) };
    };
    let pe = pe_index(routine, pe);
    let len = byte_len(routine, nelems, elem_size);
    let target = symmetric_address(routine, dest, len);
    // SAFETY: forwarded caller contract (nothing is read when `len` is 0);
    // `len <= isize::MAX`.
    check(routine, unsafe {
        shmem::rma::ctx_putmem_nbi(handle, pe, source.cast(), len, target)
    });
}

/// Non-blocking-implicit get on `ctx` (§shmem_get_nbi); the body of every
/// context `get_nbi`. On a created context `dest` holds the data once
/// `shmem_ctx_quiet(ctx)` has returned.
///
/// # Safety
///
/// `dest` must be valid for `nelems * elem_size` byte writes and not be
/// accessed until that completion point; `source` a symmetric data object
/// covering the transfer (checked).
unsafe fn get_nbi_elems_ctx(
    routine: &str,
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    elem_size: usize,
    pe: c_int,
) {
    let Some(handle) = created(routine, ctx) else {
        // SAFETY: forwarded caller contract.
        return unsafe { super::nbi::get_nbi_elems(routine, dest, source, nelems, elem_size, pe) };
    };
    let pe = pe_index(routine, pe);
    let len = byte_len(routine, nelems, elem_size);
    let target = symmetric_address(routine, source, len);
    // SAFETY: forwarded caller contract (nothing is written when `len` is
    // 0); `len <= isize::MAX`.
    check(routine, unsafe {
        shmem::rma::ctx_getmem_nbi(handle, pe, target, dest.cast(), len)
    });
}

/// `shmem_ctx_<T>_p`: one blocking put of exactly `size_of::<T>()` bytes
/// on `ctx` (§shmem_p; `rma.rs` on what that gives a concurrent
/// `shmem_wait`).
fn put_value_ctx<T: AnyBits>(routine: &str, ctx: ShmemCtx, dest: *mut T, value: &T, pe: c_int) {
    let Some(handle) = created(routine, ctx) else {
        return put_value(routine, dest, value, pe);
    };
    let pe = pe_index(routine, pe);
    let target = symmetric_address(routine, dest.cast(), size_of::<T>());
    // SAFETY: `value` is a live `T` (`AnyBits`: no padding, so every byte
    // is initialized) viewed as its `size_of::<T>()` bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(std::ptr::from_ref(value).cast::<u8>(), size_of::<T>())
    };
    check(routine, shmem::rma::ctx_putmem(handle, pe, bytes, target));
}

/// `shmem_ctx_<T>_g`: one blocking get of `size_of::<T>()` bytes on `ctx`
/// (§shmem_g).
fn get_value_ctx<T: AnyBits>(routine: &str, ctx: ShmemCtx, addr: *const T, pe: c_int) -> T {
    let Some(handle) = created(routine, ctx) else {
        return get_value(routine, addr, pe);
    };
    let pe = pe_index(routine, pe);
    let target = symmetric_address(routine, addr.cast(), size_of::<T>());
    let mut value = MaybeUninit::<T>::zeroed();
    // SAFETY: the zeroed `MaybeUninit<T>` is `size_of::<T>()` initialized
    // bytes, exclusively borrowed here.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<T>()) };
    check(
        routine,
        shmem::rma::ctx_getmem_into(handle, pe, target, bytes),
    );
    // SAFETY: fully initialized (zeroed, then overwritten by the get), and
    // every bit pattern is a valid `T` (`AnyBits`).
    unsafe { value.assume_init() }
}

/// Generate every typed context routine from one row per TYPENAME.
///
/// Row: `"<C type>" => <Rust element type>, <p/g kind>, put, get, put_nbi,
/// get_nbi, iput, iget, p, g;`. The p/g kind is `by_value` (the Rust type
/// has the C type's by-value ABI) or `abi_shim` (the pair is defined in
/// `longdouble_abi`; the row still names it for the tests).
macro_rules! typed_ctx_rma {
    ($($ctype:literal => $elem:ty, $kind:ident, $put:ident, $get:ident, $put_nbi:ident,
       $get_nbi:ident, $iput:ident, $iget:ident, $p:ident, $g:ident;)+) => {
        $(
            typed_ctx_rma!(@contiguous $ctype, $elem, $put, $get, $put_nbi, $get_nbi);
            typed_ctx_rma!(@strided $ctype, $elem, $iput, $iget);
            typed_ctx_rma!(@p_g $kind, $ctype, $elem, $p, $g);
        )+

        /// Every typed row, for the tests.
        #[cfg(test)]
        const TYPED_CTX: &[TypedCtxRow] = &[$(TypedCtxRow {
            ctype: $ctype,
            elem_size: size_of::<$elem>(),
            names: [
                stringify!($put), stringify!($get), stringify!($put_nbi), stringify!($get_nbi),
                stringify!($iput), stringify!($iget), stringify!($p), stringify!($g),
            ],
        },)+];
    };

    (@contiguous $ctype:literal, $elem:ty, $put:ident, $get:ident, $put_nbi:ident, $get_nbi:ident) => {
        #[doc = concat!("`void ", stringify!($put), "(shmem_ctx_t ctx, ", $ctype, " *dest, const ",
                        $ctype, " *source, size_t nelems, int pe)` (§shmem_put).")]
        ///
        /// # Safety
        ///
        /// `source` must be valid for `nelems` element reads; `dest` must be
        /// a symmetric data object covering `nelems` elements (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $put(
            ctx: ShmemCtx,
            dest: *mut $elem,
            source: *const $elem,
            nelems: usize,
            pe: c_int,
        ) {
            // SAFETY: forwarded caller contract.
            unsafe {
                put_elems_ctx(stringify!($put), ctx, dest.cast(), source.cast(), nelems,
                              size_of::<$elem>(), pe)
            }
        }

        #[doc = concat!("`void ", stringify!($get), "(shmem_ctx_t ctx, ", $ctype, " *dest, const ",
                        $ctype, " *source, size_t nelems, int pe)` (§shmem_get).")]
        ///
        /// # Safety
        ///
        /// `dest` must be valid for `nelems` element writes and must not
        /// overlap the symmetric source range on this PE; `source` must be a
        /// symmetric data object covering `nelems` elements (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $get(
            ctx: ShmemCtx,
            dest: *mut $elem,
            source: *const $elem,
            nelems: usize,
            pe: c_int,
        ) {
            // SAFETY: forwarded caller contract.
            unsafe {
                get_elems_ctx(stringify!($get), ctx, dest.cast(), source.cast(), nelems,
                              size_of::<$elem>(), pe)
            }
        }

        #[doc = concat!("`void ", stringify!($put_nbi), "(shmem_ctx_t ctx, ", $ctype,
                        " *dest, const ", $ctype, " *source, size_t nelems, int pe)` \
                        (§shmem_put_nbi).")]
        ///
        /// # Safety
        ///
        /// `source` must be valid for `nelems` element reads and stay
        /// unmodified until the context's next `shmem_ctx_quiet`; `dest`
        /// must be a symmetric data object covering `nelems` elements
        /// (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $put_nbi(
            ctx: ShmemCtx,
            dest: *mut $elem,
            source: *const $elem,
            nelems: usize,
            pe: c_int,
        ) {
            // SAFETY: forwarded caller contract.
            unsafe {
                put_nbi_elems_ctx(stringify!($put_nbi), ctx, dest.cast(), source.cast(), nelems,
                                  size_of::<$elem>(), pe)
            }
        }

        #[doc = concat!("`void ", stringify!($get_nbi), "(shmem_ctx_t ctx, ", $ctype,
                        " *dest, const ", $ctype, " *source, size_t nelems, int pe)` \
                        (§shmem_get_nbi).")]
        ///
        /// # Safety
        ///
        /// `dest` must be valid for `nelems` element writes and not be
        /// accessed until the context's next `shmem_ctx_quiet`; `source`
        /// must be a symmetric data object covering `nelems` elements
        /// (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $get_nbi(
            ctx: ShmemCtx,
            dest: *mut $elem,
            source: *const $elem,
            nelems: usize,
            pe: c_int,
        ) {
            // SAFETY: forwarded caller contract.
            unsafe {
                get_nbi_elems_ctx(stringify!($get_nbi), ctx, dest.cast(), source.cast(), nelems,
                                  size_of::<$elem>(), pe)
            }
        }
    };

    (@strided $ctype:literal, $elem:ty, $iput:ident, $iget:ident) => {
        #[doc = concat!("`void ", stringify!($iput), "(shmem_ctx_t ctx, ", $ctype, " *dest, const ",
                        $ctype, " *source, ptrdiff_t dst, ptrdiff_t sst, size_t nelems, int pe)` \
                        (§shmem_iput).")]
        ///
        /// # Safety
        ///
        /// `source` must be valid for reads of `source[k * sst]`,
        /// `k < nelems`; `dest` must be a symmetric data object covering
        /// `(nelems - 1) * dst + 1` elements (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $iput(
            ctx: ShmemCtx,
            dest: *mut $elem,
            source: *const $elem,
            dst: isize,
            sst: isize,
            nelems: usize,
            pe: c_int,
        ) {
            // SAFETY: forwarded caller contract.
            unsafe {
                crate::strided::ctx_iput_elems(stringify!($iput), ctx, dest.cast(), source.cast(),
                                               dst, sst, nelems, size_of::<$elem>(), pe)
            }
        }

        #[doc = concat!("`void ", stringify!($iget), "(shmem_ctx_t ctx, ", $ctype, " *dest, const ",
                        $ctype, " *source, ptrdiff_t dst, ptrdiff_t sst, size_t nelems, int pe)` \
                        (§shmem_iget).")]
        ///
        /// # Safety
        ///
        /// `dest` must be valid for writes of `dest[k * dst]`,
        /// `k < nelems`, not overlapping the symmetric source on this PE;
        /// `source` must be a symmetric data object covering
        /// `(nelems - 1) * sst + 1` elements (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $iget(
            ctx: ShmemCtx,
            dest: *mut $elem,
            source: *const $elem,
            dst: isize,
            sst: isize,
            nelems: usize,
            pe: c_int,
        ) {
            // SAFETY: forwarded caller contract.
            unsafe {
                crate::strided::ctx_iget_elems(stringify!($iget), ctx, dest.cast(), source.cast(),
                                               dst, sst, nelems, size_of::<$elem>(), pe)
            }
        }
    };

    (@p_g by_value, $ctype:literal, $elem:ty, $p:ident, $g:ident) => {
        #[doc = concat!("`void ", stringify!($p), "(shmem_ctx_t ctx, ", $ctype, " *dest, ", $ctype,
                        " value, int pe)` (§shmem_p).")]
        ///
        /// # Safety
        ///
        /// `dest` must be a symmetric data object of the routine's type
        /// (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $p(ctx: ShmemCtx, dest: *mut $elem, value: $elem, pe: c_int) {
            put_value_ctx(stringify!($p), ctx, dest, &value, pe);
        }

        #[doc = concat!("`", $ctype, " ", stringify!($g), "(shmem_ctx_t ctx, const ", $ctype,
                        " *source, int pe)` (§shmem_g).")]
        ///
        /// # Safety
        ///
        /// `source` must be a symmetric data object of the routine's type
        /// (checked).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $g(ctx: ShmemCtx, source: *const $elem, pe: c_int) -> $elem {
            get_value_ctx(stringify!($g), ctx, source, pe)
        }
    };

    (@p_g abi_shim, $ctype:literal, $elem:ty, $p:ident, $g:ident) => {};
}

/// Generate the sized context routines from one row per size:
/// `<BITS> => <element bytes>, put, get, put_nbi, get_nbi, iput, iget;`.
macro_rules! sized_ctx_rma {
    ($($bits:literal => $bytes:literal, $put:ident, $get:ident, $put_nbi:ident, $get_nbi:ident,
       $iput:ident, $iget:ident;)+) => {
        $(
            #[doc = concat!("`void ", stringify!($put),
                            "(shmem_ctx_t ctx, void *dest, const void *source, size_t nelems, \
                            int pe)` — `nelems` ", stringify!($bits), "-bit elements (§shmem_put).")]
            ///
            /// # Safety
            ///
            /// As the typed context puts, with elements of the routine's
            /// width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $put(
                ctx: ShmemCtx,
                dest: *mut c_void,
                source: *const c_void,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe { put_elems_ctx(stringify!($put), ctx, dest, source, nelems, $bytes, pe) }
            }

            #[doc = concat!("`void ", stringify!($get),
                            "(shmem_ctx_t ctx, void *dest, const void *source, size_t nelems, \
                            int pe)` — `nelems` ", stringify!($bits), "-bit elements (§shmem_get).")]
            ///
            /// # Safety
            ///
            /// As the typed context gets, with elements of the routine's
            /// width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $get(
                ctx: ShmemCtx,
                dest: *mut c_void,
                source: *const c_void,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe { get_elems_ctx(stringify!($get), ctx, dest, source, nelems, $bytes, pe) }
            }

            #[doc = concat!("`void ", stringify!($put_nbi),
                            "(shmem_ctx_t ctx, void *dest, const void *source, size_t nelems, \
                            int pe)` — `nelems` ", stringify!($bits),
                            "-bit elements (§shmem_put_nbi).")]
            ///
            /// # Safety
            ///
            /// As the typed context nbi puts, with elements of the routine's
            /// width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $put_nbi(
                ctx: ShmemCtx,
                dest: *mut c_void,
                source: *const c_void,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe {
                    put_nbi_elems_ctx(stringify!($put_nbi), ctx, dest, source, nelems, $bytes, pe)
                }
            }

            #[doc = concat!("`void ", stringify!($get_nbi),
                            "(shmem_ctx_t ctx, void *dest, const void *source, size_t nelems, \
                            int pe)` — `nelems` ", stringify!($bits),
                            "-bit elements (§shmem_get_nbi).")]
            ///
            /// # Safety
            ///
            /// As the typed context nbi gets, with elements of the routine's
            /// width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $get_nbi(
                ctx: ShmemCtx,
                dest: *mut c_void,
                source: *const c_void,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe {
                    get_nbi_elems_ctx(stringify!($get_nbi), ctx, dest, source, nelems, $bytes, pe)
                }
            }

            #[doc = concat!("`void ", stringify!($iput),
                            "(shmem_ctx_t ctx, void *dest, const void *source, ptrdiff_t dst, \
                            ptrdiff_t sst, size_t nelems, int pe)` — ", stringify!($bits),
                            "-bit elements (§shmem_iput).")]
            ///
            /// # Safety
            ///
            /// As the typed context iputs, with elements of the routine's
            /// width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $iput(
                ctx: ShmemCtx,
                dest: *mut c_void,
                source: *const c_void,
                dst: isize,
                sst: isize,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe {
                    crate::strided::ctx_iput_elems(stringify!($iput), ctx, dest, source, dst, sst,
                                                   nelems, $bytes, pe)
                }
            }

            #[doc = concat!("`void ", stringify!($iget),
                            "(shmem_ctx_t ctx, void *dest, const void *source, ptrdiff_t dst, \
                            ptrdiff_t sst, size_t nelems, int pe)` — ", stringify!($bits),
                            "-bit elements (§shmem_iget).")]
            ///
            /// # Safety
            ///
            /// As the typed context igets, with elements of the routine's
            /// width.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $iget(
                ctx: ShmemCtx,
                dest: *mut c_void,
                source: *const c_void,
                dst: isize,
                sst: isize,
                nelems: usize,
                pe: c_int,
            ) {
                // SAFETY: forwarded caller contract.
                unsafe {
                    crate::strided::ctx_iget_elems(stringify!($iget), ctx, dest, source, dst, sst,
                                                   nelems, $bytes, pe)
                }
            }
        )+

        /// Every sized row `(bits, bytes, [put, get, put_nbi, get_nbi,
        /// iput, iget])`, for the tests.
        #[cfg(test)]
        const SIZED_CTX: &[(u32, usize, [&str; 6])] = &[$((
            $bits,
            $bytes,
            [
                stringify!($put), stringify!($get), stringify!($put_nbi), stringify!($get_nbi),
                stringify!($iput), stringify!($iget),
            ],
        ),)+];
    };
}

#[cfg(test)]
struct TypedCtxRow {
    ctype: &'static str,
    elem_size: usize,
    /// put, get, put_nbi, get_nbi, iput, iget, p, g.
    names: [&'static str; 8],
}

// v1.4 Table stdrmatypes (§rma_intro), in table order: row for row the
// tables of `rma.rs` (#71, #132), `nbi.rs` and `strided.rs` (pinned by
// `rows_are_slice_06_tables`).
typed_ctx_rma! {
    "float"              => f32,         by_value, shmem_ctx_float_put,      shmem_ctx_float_get,      shmem_ctx_float_put_nbi,      shmem_ctx_float_get_nbi,      shmem_ctx_float_iput,      shmem_ctx_float_iget,      shmem_ctx_float_p,      shmem_ctx_float_g;
    "double"             => f64,         by_value, shmem_ctx_double_put,     shmem_ctx_double_get,     shmem_ctx_double_put_nbi,     shmem_ctx_double_get_nbi,     shmem_ctx_double_iput,     shmem_ctx_double_iget,     shmem_ctx_double_p,     shmem_ctx_double_g;
    "long double"        => LongDouble,  abi_shim, shmem_ctx_longdouble_put, shmem_ctx_longdouble_get, shmem_ctx_longdouble_put_nbi, shmem_ctx_longdouble_get_nbi, shmem_ctx_longdouble_iput, shmem_ctx_longdouble_iget, shmem_ctx_longdouble_p, shmem_ctx_longdouble_g;
    "char"               => c_char,      by_value, shmem_ctx_char_put,       shmem_ctx_char_get,       shmem_ctx_char_put_nbi,       shmem_ctx_char_get_nbi,       shmem_ctx_char_iput,       shmem_ctx_char_iget,       shmem_ctx_char_p,       shmem_ctx_char_g;
    "signed char"        => c_schar,     by_value, shmem_ctx_schar_put,      shmem_ctx_schar_get,      shmem_ctx_schar_put_nbi,      shmem_ctx_schar_get_nbi,      shmem_ctx_schar_iput,      shmem_ctx_schar_iget,      shmem_ctx_schar_p,      shmem_ctx_schar_g;
    "short"              => c_short,     by_value, shmem_ctx_short_put,      shmem_ctx_short_get,      shmem_ctx_short_put_nbi,      shmem_ctx_short_get_nbi,      shmem_ctx_short_iput,      shmem_ctx_short_iget,      shmem_ctx_short_p,      shmem_ctx_short_g;
    "int"                => c_int,       by_value, shmem_ctx_int_put,        shmem_ctx_int_get,        shmem_ctx_int_put_nbi,        shmem_ctx_int_get_nbi,        shmem_ctx_int_iput,        shmem_ctx_int_iget,        shmem_ctx_int_p,        shmem_ctx_int_g;
    "long"               => c_long,      by_value, shmem_ctx_long_put,       shmem_ctx_long_get,       shmem_ctx_long_put_nbi,       shmem_ctx_long_get_nbi,       shmem_ctx_long_iput,       shmem_ctx_long_iget,       shmem_ctx_long_p,       shmem_ctx_long_g;
    "long long"          => c_longlong,  by_value, shmem_ctx_longlong_put,   shmem_ctx_longlong_get,   shmem_ctx_longlong_put_nbi,   shmem_ctx_longlong_get_nbi,   shmem_ctx_longlong_iput,   shmem_ctx_longlong_iget,   shmem_ctx_longlong_p,   shmem_ctx_longlong_g;
    "unsigned char"      => c_uchar,     by_value, shmem_ctx_uchar_put,      shmem_ctx_uchar_get,      shmem_ctx_uchar_put_nbi,      shmem_ctx_uchar_get_nbi,      shmem_ctx_uchar_iput,      shmem_ctx_uchar_iget,      shmem_ctx_uchar_p,      shmem_ctx_uchar_g;
    "unsigned short"     => c_ushort,    by_value, shmem_ctx_ushort_put,     shmem_ctx_ushort_get,     shmem_ctx_ushort_put_nbi,     shmem_ctx_ushort_get_nbi,     shmem_ctx_ushort_iput,     shmem_ctx_ushort_iget,     shmem_ctx_ushort_p,     shmem_ctx_ushort_g;
    "unsigned int"       => c_uint,      by_value, shmem_ctx_uint_put,       shmem_ctx_uint_get,       shmem_ctx_uint_put_nbi,       shmem_ctx_uint_get_nbi,       shmem_ctx_uint_iput,       shmem_ctx_uint_iget,       shmem_ctx_uint_p,       shmem_ctx_uint_g;
    "unsigned long"      => c_ulong,     by_value, shmem_ctx_ulong_put,      shmem_ctx_ulong_get,      shmem_ctx_ulong_put_nbi,      shmem_ctx_ulong_get_nbi,      shmem_ctx_ulong_iput,      shmem_ctx_ulong_iget,      shmem_ctx_ulong_p,      shmem_ctx_ulong_g;
    "unsigned long long" => c_ulonglong, by_value, shmem_ctx_ulonglong_put,  shmem_ctx_ulonglong_get,  shmem_ctx_ulonglong_put_nbi,  shmem_ctx_ulonglong_get_nbi,  shmem_ctx_ulonglong_iput,  shmem_ctx_ulonglong_iget,  shmem_ctx_ulonglong_p,  shmem_ctx_ulonglong_g;
    "int8_t"             => i8,          by_value, shmem_ctx_int8_put,       shmem_ctx_int8_get,       shmem_ctx_int8_put_nbi,       shmem_ctx_int8_get_nbi,       shmem_ctx_int8_iput,       shmem_ctx_int8_iget,       shmem_ctx_int8_p,       shmem_ctx_int8_g;
    "int16_t"            => i16,         by_value, shmem_ctx_int16_put,      shmem_ctx_int16_get,      shmem_ctx_int16_put_nbi,      shmem_ctx_int16_get_nbi,      shmem_ctx_int16_iput,      shmem_ctx_int16_iget,      shmem_ctx_int16_p,      shmem_ctx_int16_g;
    "int32_t"            => i32,         by_value, shmem_ctx_int32_put,      shmem_ctx_int32_get,      shmem_ctx_int32_put_nbi,      shmem_ctx_int32_get_nbi,      shmem_ctx_int32_iput,      shmem_ctx_int32_iget,      shmem_ctx_int32_p,      shmem_ctx_int32_g;
    "int64_t"            => i64,         by_value, shmem_ctx_int64_put,      shmem_ctx_int64_get,      shmem_ctx_int64_put_nbi,      shmem_ctx_int64_get_nbi,      shmem_ctx_int64_iput,      shmem_ctx_int64_iget,      shmem_ctx_int64_p,      shmem_ctx_int64_g;
    "uint8_t"            => u8,          by_value, shmem_ctx_uint8_put,      shmem_ctx_uint8_get,      shmem_ctx_uint8_put_nbi,      shmem_ctx_uint8_get_nbi,      shmem_ctx_uint8_iput,      shmem_ctx_uint8_iget,      shmem_ctx_uint8_p,      shmem_ctx_uint8_g;
    "uint16_t"           => u16,         by_value, shmem_ctx_uint16_put,     shmem_ctx_uint16_get,     shmem_ctx_uint16_put_nbi,     shmem_ctx_uint16_get_nbi,     shmem_ctx_uint16_iput,     shmem_ctx_uint16_iget,     shmem_ctx_uint16_p,     shmem_ctx_uint16_g;
    "uint32_t"           => u32,         by_value, shmem_ctx_uint32_put,     shmem_ctx_uint32_get,     shmem_ctx_uint32_put_nbi,     shmem_ctx_uint32_get_nbi,     shmem_ctx_uint32_iput,     shmem_ctx_uint32_iget,     shmem_ctx_uint32_p,     shmem_ctx_uint32_g;
    "uint64_t"           => u64,         by_value, shmem_ctx_uint64_put,     shmem_ctx_uint64_get,     shmem_ctx_uint64_put_nbi,     shmem_ctx_uint64_get_nbi,     shmem_ctx_uint64_iput,     shmem_ctx_uint64_iget,     shmem_ctx_uint64_p,     shmem_ctx_uint64_g;
    "size_t"             => usize,       by_value, shmem_ctx_size_put,       shmem_ctx_size_get,       shmem_ctx_size_put_nbi,       shmem_ctx_size_get_nbi,       shmem_ctx_size_iput,       shmem_ctx_size_iget,       shmem_ctx_size_p,       shmem_ctx_size_g;
    "ptrdiff_t"          => isize,       by_value, shmem_ctx_ptrdiff_put,    shmem_ctx_ptrdiff_get,    shmem_ctx_ptrdiff_put_nbi,    shmem_ctx_ptrdiff_get_nbi,    shmem_ctx_ptrdiff_iput,    shmem_ctx_ptrdiff_iget,    shmem_ctx_ptrdiff_p,    shmem_ctx_ptrdiff_g;
}

// §shmem_put, §shmem_get, §shmem_put_nbi, §shmem_get_nbi, §shmem_iput,
// §shmem_iget: the sized forms.
sized_ctx_rma! {
    8   => 1,  shmem_ctx_put8,   shmem_ctx_get8,   shmem_ctx_put8_nbi,   shmem_ctx_get8_nbi,   shmem_ctx_iput8,   shmem_ctx_iget8;
    16  => 2,  shmem_ctx_put16,  shmem_ctx_get16,  shmem_ctx_put16_nbi,  shmem_ctx_get16_nbi,  shmem_ctx_iput16,  shmem_ctx_iget16;
    32  => 4,  shmem_ctx_put32,  shmem_ctx_get32,  shmem_ctx_put32_nbi,  shmem_ctx_get32_nbi,  shmem_ctx_iput32,  shmem_ctx_iget32;
    64  => 8,  shmem_ctx_put64,  shmem_ctx_get64,  shmem_ctx_put64_nbi,  shmem_ctx_get64_nbi,  shmem_ctx_iput64,  shmem_ctx_iget64;
    128 => 16, shmem_ctx_put128, shmem_ctx_get128, shmem_ctx_put128_nbi, shmem_ctx_get128_nbi, shmem_ctx_iput128, shmem_ctx_iget128;
}

/// `void shmem_ctx_putmem(shmem_ctx_t ctx, void *dest, const void *source,
/// size_t nelems, int pe)` — `nelems` bytes (§shmem_put).
///
/// # Safety
///
/// As the typed context puts, with 1-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_ctx_putmem(
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    pe: c_int,
) {
    // SAFETY: forwarded caller contract (1-byte elements).
    unsafe { put_elems_ctx("shmem_ctx_putmem", ctx, dest, source, nelems, 1, pe) }
}

/// `void shmem_ctx_getmem(shmem_ctx_t ctx, void *dest, const void *source,
/// size_t nelems, int pe)` — `nelems` bytes (§shmem_get).
///
/// # Safety
///
/// As the typed context gets, with 1-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_ctx_getmem(
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    pe: c_int,
) {
    // SAFETY: forwarded caller contract (1-byte elements).
    unsafe { get_elems_ctx("shmem_ctx_getmem", ctx, dest, source, nelems, 1, pe) }
}

/// `void shmem_ctx_putmem_nbi(shmem_ctx_t ctx, void *dest, const void
/// *source, size_t nelems, int pe)` — `nelems` bytes (§shmem_put_nbi).
///
/// # Safety
///
/// As the typed context nbi puts, with 1-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_ctx_putmem_nbi(
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    pe: c_int,
) {
    // SAFETY: forwarded caller contract (1-byte elements).
    unsafe { put_nbi_elems_ctx("shmem_ctx_putmem_nbi", ctx, dest, source, nelems, 1, pe) }
}

/// `void shmem_ctx_getmem_nbi(shmem_ctx_t ctx, void *dest, const void
/// *source, size_t nelems, int pe)` — `nelems` bytes (§shmem_get_nbi).
///
/// # Safety
///
/// As the typed context nbi gets, with 1-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_ctx_getmem_nbi(
    ctx: ShmemCtx,
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    pe: c_int,
) {
    // SAFETY: forwarded caller contract (1-byte elements).
    unsafe { get_nbi_elems_ctx("shmem_ctx_getmem_nbi", ctx, dest, source, nelems, 1, pe) }
}

/// Body of `shmem_ctx_longdouble_p`, called by its ABI shim
/// (`longdouble_abi.rs`) with the address of the by-value argument.
///
/// # Safety
///
/// `value` must be valid for one 16-byte read; `dest` as for `_p`.
pub(super) unsafe extern "C" fn ctx_longdouble_p_impl(
    ctx: ShmemCtx,
    dest: *mut LongDouble,
    pe: c_int,
    value: *const LongDouble,
) {
    // SAFETY: the shim passes the argument's 16-byte slot (x86_64: the
    // caller's stack argument area; aarch64: its own frame's copy of q0),
    // live for this call. Read unaligned: no alignment is assumed.
    let value = unsafe { value.read_unaligned() };
    put_value_ctx("shmem_ctx_longdouble_p", ctx, dest, &value, pe);
}

/// Body of `shmem_ctx_longdouble_g`, called by its ABI shim with a
/// 16-byte scratch slot the shim then loads into the return register.
///
/// # Safety
///
/// `out` must be valid for one 16-byte write; `addr` as for `_g`.
pub(super) unsafe extern "C" fn ctx_longdouble_g_impl(
    ctx: ShmemCtx,
    addr: *const LongDouble,
    pe: c_int,
    out: *mut LongDouble,
) {
    let value = get_value_ctx("shmem_ctx_longdouble_g", ctx, addr, pe);
    // SAFETY: the shim passes a 16-byte slot in its own frame, live until it
    // returns; unaligned write, no alignment assumed.
    unsafe { out.write_unaligned(value) };
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAMILIES: [&str; 8] = [
        "shmem_put.tex",
        "shmem_get.tex",
        "shmem_put_nbi.tex",
        "shmem_get_nbi.tex",
        "shmem_iput.tex",
        "shmem_iget.tex",
        "shmem_p.tex",
        "shmem_g.tex",
    ];

    /// The inventory's `(name, prototype)` pairs for the context forms of
    /// the eight RMA families, parsed from `spec/shmem14-api.json` as
    /// `rma::tests::inventory` does (one `"key": "value"` per line; only
    /// the `functions` array).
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
                if FAMILIES.contains(&source.as_str()) && name.starts_with("shmem_ctx_") {
                    out.push((name, prototype));
                }
            }
        }
        out.sort();
        out
    }

    /// The C prototype of every routine this module exports.
    fn rendered() -> Vec<(String, String)> {
        let contiguous = |name: &str, t: &str| {
            format!(
                "void {name}(shmem_ctx_t ctx, {t} *dest, const {t} *source, size_t nelems, int pe);"
            )
        };
        let strided = |name: &str, t: &str| {
            format!(
                "void {name}(shmem_ctx_t ctx, {t} *dest, const {t} *source, ptrdiff_t dst, \
                 ptrdiff_t sst, size_t nelems, int pe);"
            )
        };
        let mut out = Vec::new();
        for row in TYPED_CTX {
            let t = row.ctype;
            let [put, get, put_nbi, get_nbi, iput, iget, p, g] = row.names;
            for name in [put, get, put_nbi, get_nbi] {
                out.push((name.to_owned(), contiguous(name, t)));
            }
            for name in [iput, iget] {
                out.push((name.to_owned(), strided(name, t)));
            }
            out.push((
                p.to_owned(),
                format!("void {p}(shmem_ctx_t ctx, {t} *dest, {t} value, int pe);"),
            ));
            out.push((
                g.to_owned(),
                format!("{t} {g}(shmem_ctx_t ctx, const {t} *source, int pe);"),
            ));
        }
        for &(_, _, [put, get, put_nbi, get_nbi, iput, iget]) in SIZED_CTX {
            for name in [put, get, put_nbi, get_nbi] {
                out.push((name.to_owned(), contiguous(name, "void")));
            }
            for name in [iput, iget] {
                out.push((name.to_owned(), strided(name, "void")));
            }
        }
        for name in [
            "shmem_ctx_putmem",
            "shmem_ctx_getmem",
            "shmem_ctx_putmem_nbi",
            "shmem_ctx_getmem_nbi",
        ] {
            out.push((name.to_owned(), contiguous(name, "void")));
        }
        out.sort();
        out
    }

    #[test]
    fn table_matches_the_spec_inventory() {
        let inventory = inventory();
        // 24 TYPENAMEs x 8 routines + 5 sizes x 6 routines + 4 mem forms.
        assert_eq!(inventory.len(), 226, "inventory ctx RMA family size");
        assert_eq!(rendered(), inventory);
    }

    /// The non-ctx twin of a context routine name.
    fn twin(name: &str) -> String {
        name.strip_prefix("shmem_ctx_")
            .map(|rest| format!("shmem_{rest}"))
            .unwrap_or_else(|| panic!("{name} is not a context routine"))
    }

    /// Slice 06's three tables, row for row: same C types, element sizes,
    /// order and bit widths, and every context name is the non-ctx name
    /// with `shmem_ctx_` for `shmem_`.
    #[test]
    fn rows_are_slice_06_tables() {
        use super::super::nbi::{SIZED_NBI, TYPED_NBI};
        use super::super::{SIZED, TYPED};
        use crate::strided::{SIZED as SIZED_STRIDED, TYPED as TYPED_STRIDED};

        assert_eq!(TYPED_CTX.len(), TYPED.len());
        assert_eq!(TYPED_CTX.len(), TYPED_NBI.len());
        assert_eq!(TYPED_CTX.len(), TYPED_STRIDED.len());
        for (i, row) in TYPED_CTX.iter().enumerate() {
            let blocking = &TYPED[i];
            let (nbi_ctype, nbi_size, nbi_put, nbi_get) = TYPED_NBI[i];
            let (st_ctype, st_size, st_iput, st_iget) = TYPED_STRIDED[i];
            assert_eq!(
                (row.ctype, row.elem_size),
                (blocking.ctype, blocking.elem_size)
            );
            assert_eq!((row.ctype, row.elem_size), (nbi_ctype, nbi_size));
            assert_eq!((row.ctype, row.elem_size), (st_ctype, st_size));
            let [put, get, put_nbi, get_nbi, iput, iget, p, g] = row.names.map(twin);
            assert_eq!(
                [put, get, p, g],
                [blocking.put, blocking.get, blocking.p, blocking.g],
                "{}",
                row.ctype
            );
            assert_eq!([put_nbi, get_nbi], [nbi_put, nbi_get], "{}", row.ctype);
            assert_eq!([iput, iget], [st_iput, st_iget], "{}", row.ctype);
        }
        assert_eq!(SIZED_CTX.len(), SIZED.len());
        for (i, &(bits, bytes, names)) in SIZED_CTX.iter().enumerate() {
            let (b_bits, b_bytes, b_put, b_get) = SIZED[i];
            let (n_bits, n_bytes, n_put, n_get) = SIZED_NBI[i];
            let (s_bits, s_bytes, s_iput, s_iget) = SIZED_STRIDED[i];
            assert_eq!((bits, bytes), (b_bits, b_bytes));
            assert_eq!((bits, bytes), (n_bits, n_bytes));
            assert_eq!((bits, bytes), (s_bits, s_bytes));
            assert_eq!(bits as usize, bytes * 8);
            let [put, get, put_nbi, get_nbi, iput, iget] = names.map(twin);
            assert_eq!(
                [put, get, put_nbi, get_nbi, iput, iget],
                [b_put, b_get, n_put, n_get, s_iput, s_iget]
            );
        }
    }

    /// `tests-c/ctx_rma.c` generates its per-type and per-size bodies from
    /// X-macro tables; they must list exactly this module's rows, and the
    /// bodies must call every context routine, so the DVM coverage cannot
    /// silently drop one.
    #[test]
    fn c_test_tables_cover_every_row() {
        let src = include_str!("../../tests-c/ctx_rma.c");
        let rows = |macro_name: &str| -> Vec<String> {
            let start = src
                .find(&format!("#define {macro_name}(X)"))
                .unwrap_or_else(|| panic!("ctx_rma.c lost {macro_name}"));
            src[start..]
                .lines()
                .skip(1)
                .take_while(|line| line.trim_start().starts_with("X("))
                .map(|line| line.trim().trim_end_matches('\\').trim().to_owned())
                .collect()
        };
        let typed: Vec<String> = TYPED_CTX
            .iter()
            .map(|row| {
                let typename = row.names[0]
                    .strip_prefix("shmem_ctx_")
                    .and_then(|s| s.strip_suffix("_put"))
                    .unwrap_or_else(|| panic!("{}", row.names[0]));
                format!("X({}, {})", row.ctype, typename)
            })
            .collect();
        assert_eq!(rows("CTX_TYPES"), typed);
        let sized: Vec<String> = SIZED_CTX
            .iter()
            .map(|&(bits, bytes, _)| format!("X({bits}, {bytes})"))
            .collect();
        assert_eq!(rows("CTX_SIZES"), sized);
        let body = |marker: &str| {
            src.split(&format!("#define {marker}"))
                .nth(1)
                .unwrap_or_else(|| panic!("ctx_rma.c lost {marker}"))
                .split("\n\n")
                .next()
                .unwrap()
        };
        let typed_body = body("TYPE_CASE");
        for suffix in [
            "_put(",
            "_get(",
            "_put_nbi(",
            "_get_nbi(",
            "_iput(",
            "_iget(",
            "_p(",
            "_g(",
        ] {
            assert!(
                typed_body.contains(&format!("shmem_ctx_##NAME##{suffix}")),
                "ctx_rma.c TYPE_CASE dropped {suffix}"
            );
        }
        let sized_body = body("SIZE_CASE");
        for routine in [
            "shmem_ctx_put##BITS(",
            "shmem_ctx_get##BITS(",
            "shmem_ctx_put##BITS##_nbi(",
            "shmem_ctx_get##BITS##_nbi(",
            "shmem_ctx_iput##BITS(",
            "shmem_ctx_iget##BITS(",
        ] {
            assert!(
                sized_body.contains(routine),
                "ctx_rma.c SIZE_CASE dropped {routine}"
            );
        }
        for routine in [
            "shmem_ctx_putmem(",
            "shmem_ctx_getmem(",
            "shmem_ctx_putmem_nbi(",
            "shmem_ctx_getmem_nbi(",
        ] {
            assert!(src.contains(routine), "ctx_rma.c dropped {routine}");
        }
    }
}
