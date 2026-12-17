//! Communication-context management: `shmem_ctx_create`,
//! `shmem_ctx_destroy`, `shmem_ctx_quiet`, `shmem_ctx_fence` and the
//! `SHMEM_CTX_DEFAULT` handle (OpenSHMEM 1.4 §shmem_ctx_create,
//! §shmem_ctx_destroy, the context forms of §shmem_quiet and §shmem_fence,
//! §Library Handles; slice 18 of #126).
//!
//! ## The C handle
//!
//! `shmem_ctx_t` is `struct shmem_ctx_opaque *` (`include/shmem.h`). The
//! pointer is never dereferenced, by C or here: it is a pointer-sized token
//! that carries a core [`CtxHandle`] (slot index + generation) by value.
//!
//! - `SHMEM_CTX_DEFAULT` is the token [`DEFAULT_TOKEN`] (`1`). The header
//!   defines the macro `SHMEM_CTX_DEFAULT` as that integer constant cast to
//!   `shmem_ctx_t`, which makes it an address constant: it compares equal to
//!   every copy of itself and is usable in a file-scope static initializer
//!   (library_handles.tex: handles "can be used in initialization
//!   expressions"; an `extern const` object alone is not a constant
//!   expression in C). The exported `SHMEM_CTX_DEFAULT` object (the
//!   spec's handle symbol, read by a program that `#undef`s the macro or
//!   looks it up by name) holds the same value.
//! - A created context is `generation << 32 | index << 1 | 1`. The low bit
//!   is set and the index (1..[`shmem::ctx::MAX_CONTEXTS`]) is nonzero, so
//!   no created token is NULL, the default's `1`, or an aligned address.
//!   The generation makes a token for a destroyed context differ from any
//!   later one in the same slot.
//! - Decoding ([`ctx_handle`]) is arithmetic only; the core then resolves
//!   the handle with one `Acquire` load of its slot and a generation
//!   compare (`shmem::ctx::with_ctx`). No lock and no registry search: the
//!   context AMO shims (`amo/ctx.rs`, slice 20) and the context RMA shims
//!   of slice 19 call [`ctx_handle`] on every operation and stay lock-free
//!   at FUNNELED, as the no-ctx routines are.
//!
//! Rejected: a pointer to a heap object per context, or the address of a
//! static for the default. A stale pointer would have to be dereferenced to
//! be checked. An address for the default would make `==` depend on symbol
//! binding: under a copy relocation the program's `&SHMEM_CTX_DEFAULT` is
//! the executable's copy, which the library compares against only if it
//! also binds the symbol through the GOT. An integer token has neither
//! problem.
//!
//! ## Errors
//!
//! A failed `shmem_ctx_create` is not an error (§shmem_ctx_create: "An
//! unsuccessful context creation call is not treated as an error and the
//! OpenSHMEM library remains in a correct state"): every core error, and a
//! NULL `ctx` pointer, returns nonzero, writes nothing, and never reaches
//! [`crate::fatal`]. Everything else follows the crate's usage-error model:
//! `shmem_ctx_destroy(SHMEM_CTX_DEFAULT)` ("It is invalid to pass
//! SHMEM_CTX_DEFAULT to this routine"), a token that is not
//! `SHMEM_CTX_DEFAULT` or a live context, and a transport error terminate
//! the job through [`crate::fatal`].

use std::ffi::{c_int, c_long};

use shmem::ctx::CtxHandle;
use shmem::error::{Error, Result};

use crate::{check, fatal};

// The token packs a 32-bit generation above bit 32, so it needs 64-bit
// pointers; a 32-bit target would need a narrower encoding.
const _: () = assert!(
    usize::BITS == 64,
    "shmem_ctx_t tokens assume 64-bit pointers"
);
const _: () = assert!(shmem::ctx::MAX_CONTEXTS <= 1 << 31);

/// The pointee of the C `shmem_ctx_t`. Never defined in C and never
/// dereferenced here.
#[repr(C)]
pub struct ShmemCtxOpaque {
    _private: [u8; 0],
}

/// The C `shmem_ctx_t`.
pub type ShmemCtx = *mut ShmemCtxOpaque;

/// The value of `SHMEM_CTX_DEFAULT`. `tools/gen_header.py` emits the same
/// integer in the header's macro (`HANDLE_TOKENS` there); the unit test
/// below reads the committed header to keep the two equal.
pub const DEFAULT_TOKEN: usize = 1;

/// The type of the exported `SHMEM_CTX_DEFAULT` object: a `shmem_ctx_t`
/// (same size, alignment and ABI) that can sit in a `static`.
#[repr(transparent)]
pub struct CtxHandleObject(ShmemCtx);

// SAFETY: `Sync` is required for a `static`. The only value of this type is
// the immutable `SHMEM_CTX_DEFAULT` object below, whose pointer is a token
// with no provenance (`without_provenance_mut`): nothing dereferences it, in
// Rust or C, so sharing it between threads shares only an integer.
unsafe impl Sync for CtxHandleObject {}

/// `extern const shmem_ctx_t SHMEM_CTX_DEFAULT;` (§Library Handles).
#[unsafe(no_mangle)]
pub static SHMEM_CTX_DEFAULT: CtxHandleObject =
    CtxHandleObject(std::ptr::without_provenance_mut(DEFAULT_TOKEN));

/// The C token for `handle` (see the module docs).
fn ctx_token(handle: CtxHandle) -> ShmemCtx {
    if handle.is_default() {
        return std::ptr::without_provenance_mut(DEFAULT_TOKEN);
    }
    let (index, generation) = handle.into_raw_parts();
    let token = ((generation as usize) << 32) | ((index as usize) << 1) | 1;
    std::ptr::without_provenance_mut(token)
}

/// Decode a C token into the core handle; [`Error::Usage`] when it is
/// neither `SHMEM_CTX_DEFAULT` nor shaped like a `shmem_ctx_create` result.
/// The core still checks that a well-shaped token names a live context.
fn decode(ctx: ShmemCtx) -> Result<CtxHandle> {
    let token = ctx.addr();
    if token == DEFAULT_TOKEN {
        return Ok(CtxHandle::DEFAULT);
    }
    let index = ((token & 0xFFFF_FFFF) >> 1) as u32;
    if token & 1 == 0 || index == 0 {
        return Err(Error::Usage(
            "invalid communication-context handle (neither SHMEM_CTX_DEFAULT nor a \
             shmem_ctx_create result)",
        ));
    }
    Ok(CtxHandle::from_raw_parts(index, (token >> 32) as u32))
}

/// The core handle for a C `shmem_ctx_t` argument of `routine`, or
/// terminate the job (usage error) for a token no create returned. Every
/// routine with a `shmem_ctx_t` argument goes through this.
#[inline]
pub(crate) fn ctx_handle(routine: &str, ctx: ShmemCtx) -> CtxHandle {
    check(routine, decode(ctx))
}

/// `int shmem_ctx_create(long options, shmem_ctx_t *ctx)`.
///
/// Returns 0 and stores the new handle in `*ctx`, or returns nonzero and
/// leaves `*ctx` unchanged: unknown option bits, a full context table, a
/// transport that cannot create the context's worker or endpoint, a call
/// before `shmem_init`, or a NULL `ctx`. The library stays usable after a
/// nonzero return and the call may be retried (§shmem_ctx_create).
///
/// # Safety
///
/// `ctx` is NULL or points to writable storage for one `shmem_ctx_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_ctx_create(options: c_long, ctx: *mut ShmemCtx) -> c_int {
    if ctx.is_null() {
        return 1;
    }
    // `c_long` is `i64` on every supported (64-bit Unix) target.
    match shmem::ctx::ctx_create(options) {
        Ok(handle) => {
            // SAFETY: non-null, and the caller provides storage for one
            // `shmem_ctx_t` (the function contract).
            unsafe { ctx.write(ctx_token(handle)) };
            0
        }
        Err(_) => 1,
    }
}

/// `void shmem_ctx_destroy(shmem_ctx_t ctx)`: an implicit quiet on `ctx`,
/// then its worker (UCX) or endpoint (libfabric) is released
/// (§shmem_ctx_destroy). `SHMEM_CTX_DEFAULT`, a destroyed context, and a
/// PRIVATE context destroyed off its creator thread are usage errors.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_ctx_destroy(ctx: ShmemCtx) {
    const ROUTINE: &str = "shmem_ctx_destroy";
    let handle = ctx_handle(ROUTINE, ctx);
    if handle.is_default() {
        // Rejected here, before the core is entered at all.
        fatal(
            ROUTINE,
            Error::Usage("it is invalid to pass SHMEM_CTX_DEFAULT to this routine"),
        );
    }
    check(ROUTINE, shmem::ctx::ctx_destroy(handle));
}

/// `void shmem_ctx_quiet(shmem_ctx_t ctx)`: complete the operations issued
/// on `ctx`, and only those (§shmem_quiet). `SHMEM_CTX_DEFAULT` is
/// `shmem_quiet`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_ctx_quiet(ctx: ShmemCtx) {
    const ROUTINE: &str = "shmem_ctx_quiet";
    check(ROUTINE, shmem::rma::ctx_quiet(ctx_handle(ROUTINE, ctx)));
}

/// `void shmem_ctx_fence(shmem_ctx_t ctx)`: order delivery of the
/// operations issued on `ctx` per target PE (§shmem_fence; both transports
/// implement it as that context's endpoint flushes, a stronger guarantee
/// the spec allows). `SHMEM_CTX_DEFAULT` is `shmem_fence`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_ctx_fence(ctx: ShmemCtx) {
    const ROUTINE: &str = "shmem_ctx_fence";
    check(ROUTINE, shmem::rma::ctx_fence(ctx_handle(ROUTINE, ctx)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(bits: usize) -> ShmemCtx {
        std::ptr::without_provenance_mut(bits)
    }

    #[test]
    fn default_object_holds_the_default_token() {
        assert_eq!(SHMEM_CTX_DEFAULT.0.addr(), DEFAULT_TOKEN);
        assert_eq!(decode(SHMEM_CTX_DEFAULT.0).unwrap(), CtxHandle::DEFAULT);
        assert_eq!(ctx_token(CtxHandle::DEFAULT).addr(), DEFAULT_TOKEN);
        assert_eq!(
            std::mem::size_of::<CtxHandleObject>(),
            std::mem::size_of::<*mut std::ffi::c_void>()
        );
    }

    #[test]
    fn header_macro_is_the_default_token() {
        // The committed, generated header (gen_header.py --check in CI
        // keeps it equal to the generator).
        let header = include_str!("../include/shmem.h");
        let want = format!("#define SHMEM_CTX_DEFAULT ((shmem_ctx_t) (uintptr_t) {DEFAULT_TOKEN})");
        assert_eq!(
            header.lines().filter(|line| line.trim() == want).count(),
            1,
            "shmem.h must define SHMEM_CTX_DEFAULT exactly as {want:?}"
        );
        assert!(header.contains("extern const shmem_ctx_t SHMEM_CTX_DEFAULT;"));
    }

    #[test]
    fn created_tokens_round_trip_and_never_collide() {
        for index in [1_u32, 2, 7, 128, (shmem::ctx::MAX_CONTEXTS - 1) as u32] {
            for generation in [2_u32, 3, 0x8000_0000, u32::MAX] {
                let handle = CtxHandle::from_raw_parts(index, generation);
                let token = ctx_token(handle);
                let bits = token.addr();
                assert_eq!(bits & 1, 1);
                assert_ne!(bits, DEFAULT_TOKEN);
                assert!(!token.is_null());
                assert_eq!(decode(token).unwrap(), handle);
                // A different generation in the same slot is a different
                // token (a destroyed handle never equals a later one).
                let next = CtxHandle::from_raw_parts(index, generation.wrapping_add(1).max(2));
                assert_ne!(ctx_token(next).addr(), bits);
            }
        }
    }

    #[test]
    fn malformed_tokens_are_usage_errors() {
        // NULL, aligned addresses, an even value, and odd values with
        // slot index 0 (index 0 + generation 1 would otherwise alias the
        // default's raw parts).
        for bits in [
            0_usize,
            2,
            8,
            0x7fff_0000_1000,
            (1 << 32) | 1,
            (5 << 32) | 1,
        ] {
            assert!(
                matches!(decode(token(bits)), Err(Error::Usage(_))),
                "{bits:#x}"
            );
        }
    }

    #[test]
    fn null_ctx_pointer_returns_nonzero_without_init() {
        // SAFETY: NULL is allowed by the contract.
        assert_ne!(unsafe { shmem_ctx_create(0, std::ptr::null_mut()) }, 0);
    }

    #[test]
    fn create_before_init_and_bad_options_return_nonzero() {
        for options in [0, 8, -1, c_long::MIN] {
            let mut out = token(DEFAULT_TOKEN);
            // SAFETY: `out` is one writable `shmem_ctx_t`.
            assert_ne!(unsafe { shmem_ctx_create(options, &mut out) }, 0);
            assert_eq!(
                out.addr(),
                DEFAULT_TOKEN,
                "a failed create wrote the handle"
            );
        }
    }
}
