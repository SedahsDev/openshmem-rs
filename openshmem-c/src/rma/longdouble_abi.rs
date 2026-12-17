//! By-value `long double` ABI shims: `shmem_longdouble_p`,
//! `shmem_longdouble_g` (§shmem_p, §shmem_g) and their context forms
//! `shmem_ctx_longdouble_p` / `shmem_ctx_longdouble_g` (slice 19).
//!
//! No Rust type has C's by-value `long double` calling convention, so
//! these routines are naked functions that move the value between its
//! ABI location and memory, then call the ordinary Rust bodies in the
//! parent module (`longdouble_p_impl(dest, pe, &value)`,
//! `longdouble_g_impl(addr, pe, &mut out)`, and the context bodies
//! `ctx_longdouble_p_impl(ctx, dest, pe, &value)` /
//! `ctx_longdouble_g_impl(ctx, addr, pe, &mut out)` from `rma/ctx.rs`),
//! which go through the same `putmem` / `getmem_into` path (or its
//! context form) as every other typed routine. The assembly touches only
//! the shim's own stack frame and argument registers: no symmetric
//! memory, no atomic instruction (`amo_guard::ASM_ALLOWLIST` audits these
//! templates for that).
//!
//! - **x86_64 System V** (`long double` = x87 80-bit in 16 bytes): an
//!   argument of class X87 is passed in memory and takes no integer
//!   register, so for `shmem_longdouble_p(dest, value, pe)` `dest` is in
//!   `rdi`, `pe` in `rsi` and `value` in the caller's argument area at
//!   `[rsp + 8]` on entry; the shim puts that address in `rdx` and
//!   tail-calls the body (the argument area stays live until the caller
//!   regains control). With the leading `ctx` of the context form
//!   (`shmem_ctx_longdouble_p(ctx, dest, value, pe)`) every integer
//!   argument moves one register up (`rdi` = ctx, `rsi` = dest, `rdx` =
//!   pe) and the value's address goes in `rcx`; `value` is still the
//!   first memory argument, at `[rsp + 8]`. A `long double` result is
//!   returned in `st(0)`: the `_g` shims reserve a 16-byte slot, call the
//!   body with its address (`rdx`, or `rcx` for the context form), and
//!   load it with `fld tbyte`. An `m80fp` load converts nothing, and the
//!   Intel SDM FLD entry says its `#IA` (SNaN source) "does not occur if
//!   the source operand is in double extended-precision floating-point
//!   format (FLD m80fp ...)", so the 10 delivered payload bytes reach
//!   `st(0)` unchanged, an SNaN still signalling and no invalid flag
//!   raised (`tools/longdouble_abi_driver.c` checks an SNaN and a
//!   pseudo-NaN). What the C caller then does with `st(0)` (arithmetic
//!   quiets an SNaN) is the caller's, as for any `long double` return.
//! - **AArch64 AAPCS64** (`long double` = IEEE binary128): the value is
//!   passed and returned in `q0` (the context form's `ctx` takes `x0`,
//!   shifting the integer arguments up by one); the shims spill / reload
//!   it through a 16-byte slot of their own frame (frame record first,
//!   `sp` kept 16-byte aligned).
//!
//! All four are checked against a C caller on both architectures by
//! `tools/longdouble_abi_check.sh` (also a CI step), which builds THIS
//! file (`#[path]`) with recording bodies, so the shims are tested
//! without a DVM; the DVM paths are `examples/typed_rma.c` and
//! `tests-c/ctx_rma.c`.

#[cfg(not(any(
    all(target_arch = "x86_64", target_os = "linux"),
    all(target_arch = "aarch64", target_os = "linux")
)))]
compile_error!(
    "shmem_longdouble_p/_g: the by-value long double ABI shims exist only for x86_64 and \
     aarch64 Linux (16-byte long double); add the target's calling convention here"
);

/// `void shmem_longdouble_p(long double *dest, long double value, int pe)`.
///
/// # Safety
///
/// Called from C with exactly that prototype; `dest` must be a symmetric
/// `long double` object (checked).
#[cfg(target_arch = "x86_64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn shmem_longdouble_p() {
    core::arch::naked_asm!(
        // rdi = dest, esi = pe; value lives at [rsp + 8] (class X87, memory).
        "lea rdx, [rsp + 8]",
        "jmp {p_impl}",
        p_impl = sym super::longdouble_p_impl,
    )
}

/// `long double shmem_longdouble_g(const long double *addr, int pe)`.
///
/// # Safety
///
/// Called from C with exactly that prototype; `addr` must be a symmetric
/// `long double` object (checked).
#[cfg(target_arch = "x86_64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn shmem_longdouble_g() {
    core::arch::naked_asm!(
        // Entry rsp is 8 mod 16; 24 bytes realign it for the call and give
        // a 16-byte, 16-aligned slot at [rsp].
        "sub rsp, 24",
        "mov rdx, rsp",
        "call {g_impl}",
        "fld tbyte ptr [rsp]",
        "add rsp, 24",
        "ret",
        g_impl = sym super::longdouble_g_impl,
    )
}

/// `void shmem_ctx_longdouble_p(shmem_ctx_t ctx, long double *dest, long
/// double value, int pe)`.
///
/// # Safety
///
/// Called from C with exactly that prototype; `ctx` must be
/// `SHMEM_CTX_DEFAULT` or a live context (checked), `dest` a symmetric
/// `long double` object (checked).
#[cfg(target_arch = "x86_64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn shmem_ctx_longdouble_p() {
    core::arch::naked_asm!(
        // rdi = ctx, rsi = dest, edx = pe; value lives at [rsp + 8].
        "lea rcx, [rsp + 8]",
        "jmp {p_impl}",
        p_impl = sym super::ctx_longdouble_p_impl,
    )
}

/// `long double shmem_ctx_longdouble_g(shmem_ctx_t ctx, const long double
/// *source, int pe)`.
///
/// # Safety
///
/// Called from C with exactly that prototype; `ctx` must be
/// `SHMEM_CTX_DEFAULT` or a live context (checked), `source` a symmetric
/// `long double` object (checked).
#[cfg(target_arch = "x86_64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn shmem_ctx_longdouble_g() {
    core::arch::naked_asm!(
        // rdi = ctx, rsi = source, edx = pe. Same 24-byte frame as
        // shmem_longdouble_g; the slot's address is the fourth argument.
        "sub rsp, 24",
        "mov rcx, rsp",
        "call {g_impl}",
        "fld tbyte ptr [rsp]",
        "add rsp, 24",
        "ret",
        g_impl = sym super::ctx_longdouble_g_impl,
    )
}

/// `void shmem_longdouble_p(long double *dest, long double value, int pe)`.
///
/// # Safety
///
/// Called from C with exactly that prototype; `dest` must be a symmetric
/// `long double` object (checked).
#[cfg(target_arch = "aarch64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn shmem_longdouble_p() {
    core::arch::naked_asm!(
        // x0 = dest, w1 = pe, q0 = value.
        "stp x29, x30, [sp, #-32]!",
        "mov x29, sp",
        "str q0, [sp, #16]",
        "add x2, sp, #16",
        "bl {p_impl}",
        "ldp x29, x30, [sp], #32",
        "ret",
        p_impl = sym super::longdouble_p_impl,
    )
}

/// `long double shmem_longdouble_g(const long double *addr, int pe)`.
///
/// # Safety
///
/// Called from C with exactly that prototype; `addr` must be a symmetric
/// `long double` object (checked).
#[cfg(target_arch = "aarch64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn shmem_longdouble_g() {
    core::arch::naked_asm!(
        // x0 = addr, w1 = pe; the result goes back in q0.
        "stp x29, x30, [sp, #-32]!",
        "mov x29, sp",
        "add x2, sp, #16",
        "bl {g_impl}",
        "ldr q0, [sp, #16]",
        "ldp x29, x30, [sp], #32",
        "ret",
        g_impl = sym super::longdouble_g_impl,
    )
}

/// `void shmem_ctx_longdouble_p(shmem_ctx_t ctx, long double *dest, long
/// double value, int pe)`.
///
/// # Safety
///
/// Called from C with exactly that prototype; `ctx` must be
/// `SHMEM_CTX_DEFAULT` or a live context (checked), `dest` a symmetric
/// `long double` object (checked).
#[cfg(target_arch = "aarch64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn shmem_ctx_longdouble_p() {
    core::arch::naked_asm!(
        // x0 = ctx, x1 = dest, w2 = pe, q0 = value.
        "stp x29, x30, [sp, #-32]!",
        "mov x29, sp",
        "str q0, [sp, #16]",
        "add x3, sp, #16",
        "bl {p_impl}",
        "ldp x29, x30, [sp], #32",
        "ret",
        p_impl = sym super::ctx_longdouble_p_impl,
    )
}

/// `long double shmem_ctx_longdouble_g(shmem_ctx_t ctx, const long double
/// *source, int pe)`.
///
/// # Safety
///
/// Called from C with exactly that prototype; `ctx` must be
/// `SHMEM_CTX_DEFAULT` or a live context (checked), `source` a symmetric
/// `long double` object (checked).
#[cfg(target_arch = "aarch64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn shmem_ctx_longdouble_g() {
    core::arch::naked_asm!(
        // x0 = ctx, x1 = source, w2 = pe; the result goes back in q0.
        "stp x29, x30, [sp, #-32]!",
        "mov x29, sp",
        "add x3, sp, #16",
        "bl {g_impl}",
        "ldr q0, [sp, #16]",
        "ldp x29, x30, [sp], #32",
        "ret",
        g_impl = sym super::ctx_longdouble_g_impl,
    )
}
