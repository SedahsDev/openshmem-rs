#!/usr/bin/env bash
# longdouble_abi_check.sh — check the by-value `long double` ABI shims of
# shmem_longdouble_p / shmem_longdouble_g (src/rma/longdouble_abi.rs, #71)
# and of their context forms shmem_ctx_longdouble_p / _g (#146) against a C
# caller, on the host architecture, without a launcher.
#
# Usage: openshmem-c/tools/longdouble_abi_check.sh
#
# Builds a throwaway cdylib in $OUT (default $TMPDIR/oshmem-longdouble-abi)
# that includes the library's shim file VERBATIM (`#[path]`) with recording
# bodies in place of the real put/get, links tools/longdouble_abi_driver.c
# against it at -O0 and -O2, and runs it. Needs only cargo (>= 1.88) and a
# C compiler — no UCX/PMIx — so it runs on any x86_64 or aarch64 Linux box
# (e.g. Spark, which has no PRRTE). Exit 0 when both builds pass.
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-longdouble-abi}
cc=${CC:-cc}
mkdir -p "$out/src"

cat > "$out/Cargo.toml" <<'EOF'
[package]
name = "longdouble-abi-check"
version = "0.0.0"
edition = "2024"
publish = false

[lib]
crate-type = ["cdylib"]

[workspace]
EOF

cat > "$out/src/lib.rs" <<EOF
//! Recording stand-ins for openshmem-c's longdouble_p_impl / _g_impl.
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct LongDouble([u8; 16]);

#[path = "$here/src/rma/longdouble_abi.rs"]
mod longdouble_abi;

static LAST_PE: AtomicI32 = AtomicI32::new(-1);
static LAST_ADDR: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn longdouble_p_impl(dest: *mut LongDouble, pe: c_int, value: *const LongDouble) {
    LAST_PE.store(pe, Ordering::Relaxed);
    LAST_ADDR.store(dest as usize, Ordering::Relaxed);
    unsafe { dest.write_unaligned(value.read_unaligned()) };
}

unsafe extern "C" fn longdouble_g_impl(addr: *const LongDouble, pe: c_int, out: *mut LongDouble) {
    LAST_PE.store(pe, Ordering::Relaxed);
    LAST_ADDR.store(addr as usize, Ordering::Relaxed);
    unsafe { out.write_unaligned(addr.read_unaligned()) };
}

// The context forms (#146): the shim must also hand the leading ctx
// argument through unchanged.
unsafe extern "C" fn ctx_longdouble_p_impl(
    ctx: *mut c_void,
    dest: *mut LongDouble,
    pe: c_int,
    value: *const LongDouble,
) {
    LAST_CTX.store(ctx as usize, Ordering::Relaxed);
    unsafe { longdouble_p_impl(dest, pe, value) };
}

unsafe extern "C" fn ctx_longdouble_g_impl(
    ctx: *mut c_void,
    addr: *const LongDouble,
    pe: c_int,
    out: *mut LongDouble,
) {
    LAST_CTX.store(ctx as usize, Ordering::Relaxed);
    unsafe { longdouble_g_impl(addr, pe, out) };
}

static LAST_CTX: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
pub extern "C" fn abi_last_ctx() -> *const c_void {
    LAST_CTX.load(Ordering::Relaxed) as *const c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn abi_last_pe() -> c_int {
    LAST_PE.load(Ordering::Relaxed)
}

#[unsafe(no_mangle)]
pub extern "C" fn abi_last_addr() -> *const c_void {
    LAST_ADDR.load(Ordering::Relaxed) as *const c_void
}
EOF

(cd "$out" && CARGO_TARGET_DIR="$out/target" cargo build --release --quiet)
lib="$out/target/release"
nm -D --defined-only "$lib/liblongdouble_abi_check.so" | grep -q ' T shmem_longdouble_p$'
nm -D --defined-only "$lib/liblongdouble_abi_check.so" | grep -q ' T shmem_longdouble_g$'
nm -D --defined-only "$lib/liblongdouble_abi_check.so" | grep -q ' T shmem_ctx_longdouble_p$'
nm -D --defined-only "$lib/liblongdouble_abi_check.so" | grep -q ' T shmem_ctx_longdouble_g$'

fail=0
for opt in -O0 -O2; do
    "$cc" -std=c11 -Wall -Wextra -Werror "$opt" -I "$here/include" -o "$out/check$opt" \
        "$here/tools/longdouble_abi_driver.c" -L "$lib" -llongdouble_abi_check -lm -Wl,-rpath,"$lib"
    if "$out/check$opt"; then
        echo "PASS $(uname -m) $opt"
    else
        echo "FAIL $(uname -m) $opt"
        fail=1
    fi
done
exit "$fail"
