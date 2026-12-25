//! # openshmem-c — the OpenSHMEM 1.4 C API over openshmem-rs
//!
//! This crate builds `libopenshmem.so` / `libopenshmem.a`: `extern "C"`
//! entry points with the exact names and signatures `include/shmem.h`
//! declares (generated from the v1.4 specification's own synopses, see
//! `tools/gen_header.py`). Every routine with communication semantics is a
//! thin translation onto the `openshmem` core crate — C pointers and ints
//! in, core calls out — so those semantics live in ONE place (the Rust
//! core) and the two surfaces cannot drift. Two exceptions are local by
//! design: the deprecated cache-management routines (`cache.rs`) are no-ops
//! that never call the core (1.3 §Cache Management notes allow it), and the
//! `long double` / complex reductions run on the core engine but combine
//! elements in a small C helper (`reductions/combine.c`), because Rust has
//! no type for that arithmetic.
//!
//! ## Conformance scope
//!
//! C language only (the specification's Language Bindings and Conformance
//! section allows a C-only claim when documented); no Fortran bindings.
//! The header declares the whole 1.4 surface (#128), and the version
//! macros and `shmem_info_get_version` say 1.4 (the 1.4 claim, #149;
//! `docs/CONFORMANCE.md`); `tools/symbol_audit.py` checks that this
//! library exports every routine the header declares.
//!
//! ## Error model
//!
//! The 1.3 routines have no error returns (beyond the allocation routines'
//! NULL), so a core error is a fatal condition: the routine prints
//! `openshmem: <routine>: <error>` to stderr and terminates the whole job
//! through `shmem_global_exit(1)` semantics. No Rust panic crosses the ABI
//! (`extern "C"` functions abort on unwind). Two 1.4 routines return an
//! error code instead: `shmem_init_thread`, and `shmem_ctx_create`, whose
//! failure leaves the library usable (§shmem_ctx_create; `ctx.rs`).
//!
//! ## Threading
//!
//! `shmem_init` provides `SHMEM_THREAD_FUNNELED` (decision D1): other
//! threads may exist, but only the thread that called `shmem_init` or
//! `shmem_init_thread(SHMEM_THREAD_SINGLE|SHMEM_THREAD_FUNNELED)` may call
//! the library, and in the default build that path takes no lock. `shmem_init_thread(SHMEM_THREAD_SERIALIZED)`
//! provides `SHMEM_THREAD_SERIALIZED` when the transport's grant supports
//! it — UCX: a Serialized worker; libfabric: a `FI_THREAD_DOMAIN` or
//! `FI_THREAD_SAFE` domain (`tcp;ofi_rxm` grants SAFE) — and
//! `SHMEM_THREAD_FUNNELED` otherwise, still returning 0. At SERIALIZED
//! another thread may call while the first is outside the library, not
//! concurrently. `shmem_init_thread(SHMEM_THREAD_MULTIPLE)` returns 0 and
//! provides `SHMEM_THREAD_MULTIPLE` on UCX when UCX grants the worker
//! `ThreadMode::Multi` (a UCX built `--enable-mt`, #150) and on libfabric
//! when the domain grant is `FI_THREAD_SAFE` (the `SafeDomain` stack,
//! #151), and that same SERIALIZED-or-FUNNELED level otherwise (a non-MT
//! UCX, any other libfabric grant).
//! `shmem_query_thread` reports exactly the level that was provided.
//! The `progress-thread` feature does not raise the advertised level.

use std::ffi::{c_char, c_int, c_void};
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

use shmem::error::Error;

mod access;
mod alltoall;
mod amo;
mod bcast_collect;
mod cache;
mod coll;
mod ctx;
mod lock;
mod memory;
mod reductions;
mod rma;
mod strided;
mod wait;

/// `SHMEM_VENDOR_STRING` (NUL-terminated), kept identical to the header's.
const VENDOR_STRING: &[u8] = b"openshmem-rs\0";
/// `SHMEM_MAJOR_VERSION` / `SHMEM_MINOR_VERSION`: the version the library
/// claims conformance to (1.4 since #149), kept identical to the header's
/// (`version_tests` checks both).
const SPEC_MAJOR: c_int = 1;
const SPEC_MINOR: c_int = 4;

/// Set before any job-terminating exit so the implicit-finalize `atexit`
/// handler does not run a COLLECTIVE finalize on a dying job (it would wait
/// in the PMIx fence for PEs that are being torn down).
static EXITING: AtomicBool = AtomicBool::new(false);
static ATEXIT: Once = Once::new();

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> c_int;
}

/// The implicit `shmem_finalize` at the end of `main` (shmem_init /
/// shmem_finalize notes: "there is an implicit shmem_finalize at the end of
/// main"). Core finalize is idempotent, so a program that already called
/// `shmem_finalize` makes this a no-op.
///
/// A communication error here can be a peer's `shmem_global_exit` whose
/// event has not arrived yet (the peer is gone, #114): it is deferred to
/// that event first (`shmem::init::defer_to_global_exit`, which does not
/// return when the event arrives), and reported only when none does.
extern "C" fn finalize_at_exit() {
    if shmem::init::is_exiting()
        || EXITING.load(Ordering::Acquire)
        || !shmem::init::is_initialized()
    {
        return;
    }
    // #125: mark that the atexit handler is on the stack before any path
    // that can terminate, so a concurrent PMIx exit-event terminate (or a
    // re-entrant wait_for_exit_event) takes the `_exit` bypass instead of
    // re-entering `exit`/atexit.
    shmem::init::atexit_begin();
    if let Err(error) = shmem::init::finalize() {
        shmem::init::defer_to_global_exit(&error);
        report(&format!(
            "openshmem: implicit shmem_finalize at exit: {error}\n"
        ));
    }
}

/// Write one library diagnostic line to stderr with ONE `write_all`
/// (`eprintln!` writes each format piece separately, and `prterun
/// --output tag` then attributes pieces from concurrently exiting ranks
/// to the wrong rank).
fn report(line: &str) {
    use std::io::Write as _;
    let _ = std::io::stderr().write_all(line.as_bytes());
}

/// Report a core error for `routine` and terminate the job.
///
/// A communication error is first deferred to a `shmem_global_exit`
/// event that may still be in flight (#114): if one arrives within the
/// global-exit window, this PE exits quietly with that status instead;
/// see `shmem::init::defer_to_global_exit`.
#[cold]
fn fatal(routine: &str, error: Error) -> ! {
    // NOT atexit_begin(): this is the ordinary C error path, which must
    // keep normal exit() semantics (flush I/O, run atexit). Only
    // finalize_at_exit arms the bypass (#125).
    shmem::init::defer_to_global_exit(&error);
    report(&format!("openshmem: {routine}: {error}\n"));
    EXITING.store(true, Ordering::Release);
    shmem::init::global_exit(1)
}

/// Unwrap a core result or terminate the job via [`fatal`].
#[inline]
fn check<T>(routine: &str, result: shmem::error::Result<T>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => fatal(routine, error),
    }
}

/// Translate a local address range `[addr, addr + len)` into its symmetric
/// address (a heap object on every PE; a static object on the PEs running
/// this executable only, see `shmem::addr::SymAddr`), or terminate the job
/// when the range is not a symmetric data object.
///
/// The symmetric argument of every routine that communicates (RMA, AMOs,
/// locks, the collectives' `dest`) goes through this one function, which
/// is the core resolver (`shmem::addr::resolve`). The point-to-point
/// waits poll `ivar` in place (`wait.rs`) and `shmem_free` /
/// `shmem_realloc` look their pointer up in the allocator, so they do not
/// come here. The resolver checks the symmetric heap first (one
/// range check), then the executable's data segment — global and static
/// variables, §Memory Model. Objects in shared libraries are not symmetric
/// (§Memory Model: they "must not be defined in a DSO").
///
/// A zero-length range (`len == 0`) is valid at any address, NULL
/// included (1.3 Annex C: "len is 0, pointer is NULL: supported"; the
/// core resolver's "Zero-length ranges" docs): every routine that
/// translates through here — the collectives' `dest` above all — accepts
/// `(NULL, 0)` with no per-routine code, and a NULL (or otherwise
/// non-symmetric) pointer with `len > 0` still terminates the job.
#[inline]
fn symmetric_address(routine: &str, addr: *const c_void, len: usize) -> shmem::addr::SymAddr {
    check(routine, shmem::addr::resolve(addr as usize, len))
}

/// Convert a C PE number to the core's `usize`, rejecting negatives.
fn pe_index(routine: &str, pe: c_int) -> usize {
    match usize::try_from(pe) {
        Ok(pe) => pe,
        Err(_) => fatal(routine, Error::Usage("PE number is negative")),
    }
}

// ───────────────────────────── Library setup / query ─────────────────────────

/// `void shmem_init(void)`.
///
/// Initializes the library and registers the implicit `shmem_finalize` at
/// program exit. A repeated call is a no-op (the specification leaves it
/// undefined; the no-op is the `start_pes` behavior).
#[unsafe(no_mangle)]
pub extern "C" fn shmem_init() {
    match shmem::init::init() {
        Ok(()) | Err(Error::AlreadyInitialized) => {}
        Err(error) => fatal("shmem_init", error),
    }
    register_implicit_finalize();
}

/// Register the implicit `shmem_finalize` at program exit. Both
/// `shmem_init` and a successful `shmem_init_thread` do this; `Once`
/// makes a second call a no-op.
fn register_implicit_finalize() {
    ATEXIT.call_once(|| {
        // SAFETY: `atexit` is the C library routine with exactly this
        // signature; the handler is a plain `extern "C" fn` with no
        // captured state.
        if unsafe { atexit(finalize_at_exit) } != 0 {
            eprintln!("openshmem: shmem_init: could not register the implicit shmem_finalize");
        }
    });
}

/// `int shmem_init_thread(int requested, int *provided)`.
///
/// Initializes like [`shmem_init`] and writes the level actually
/// provided. 0 on success, including when the provided level is lower
/// than requested. `SINGLE` and `FUNNELED` are provided as requested.
/// `SERIALIZED` provides `SERIALIZED` when the transport's grant supports
/// it (UCX: a Serialized worker; libfabric: a `FI_THREAD_DOMAIN` or
/// `FI_THREAD_SAFE` domain) and `FUNNELED` otherwise. `MULTIPLE`
/// provides `MULTIPLE` on UCX when UCX grants the worker
/// `ThreadMode::Multi` (a UCX built `--enable-mt`) and on libfabric with
/// an `FI_THREAD_SAFE` grant (#151), and the `SERIALIZED`-or-`FUNNELED`
/// answer otherwise (a non-MT UCX, any other libfabric grant). The
/// `progress-thread` feature does not raise the level. Nonzero is a real
/// init failure or a `requested`/`provided` the spec does not allow;
/// the library is left uninitialized and `*provided` is not written.
/// A second init is the current `AlreadyInitialized` no-op: return 0
/// and write the level the first init provided.
///
/// # Safety
///
/// `provided` must be NULL or valid for one `int` write. NULL returns
/// nonzero and does not initialize. A non-NULL pointer is written only
/// on success.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_init_thread(requested: c_int, provided: *mut c_int) -> c_int {
    if provided.is_null() {
        return 1;
    }
    let Some(requested) = shmem::thread::ThreadLevel::from_raw(requested) else {
        return 1;
    };
    match shmem::init::init_thread(requested) {
        Ok(level) => {
            // SAFETY: `provided` is non-null. The caller owns the `int`.
            unsafe { *provided = level.as_raw() };
            register_implicit_finalize();
            0
        }
        Err(Error::AlreadyInitialized) => match shmem::init::query_thread() {
            Ok(level) => {
                // SAFETY: as above. The no-op reports the level the first
                // init provided, not the level this call requested.
                unsafe { *provided = level.as_raw() };
                0
            }
            Err(_) => 1,
        },
        Err(_) => 1,
    }
}

/// `void shmem_query_thread(int *provided)`.
///
/// Writes the level the last successful init provided. After
/// `shmem_init` that is `SHMEM_THREAD_FUNNELED`. After `shmem_init_thread`
/// it is the value that call wrote to `*provided`.
///
/// # Safety
///
/// `provided` must be NULL or valid for one `int` write. NULL is a
/// fatal usage error (the routine has no return code). A non-NULL
/// pointer is written only when the library is initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_query_thread(provided: *mut c_int) {
    if provided.is_null() {
        fatal(
            "shmem_query_thread",
            Error::Usage("provided pointer is NULL"),
        );
    }
    let level = check("shmem_query_thread", shmem::init::query_thread());
    // SAFETY: `provided` is non-null. The caller owns the `int`.
    unsafe { *provided = level.as_raw() };
}

/// `void start_pes(int npes)` — deprecated since 1.2. `npes` is ignored,
/// subsequent calls are no-ops.
#[unsafe(no_mangle)]
pub extern "C" fn start_pes(_npes: c_int) {
    shmem_init();
}

/// `void shmem_finalize(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_finalize() {
    check("shmem_finalize", shmem::init::finalize());
}

/// `int shmem_my_pe(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_my_pe() -> c_int {
    check("shmem_my_pe", shmem::init::my_pe()) as c_int
}

/// `int shmem_n_pes(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_n_pes() -> c_int {
    check("shmem_n_pes", shmem::init::n_pes()) as c_int
}

/// `int _my_pe(void)` — deprecated since 1.2.
#[unsafe(no_mangle)]
pub extern "C" fn _my_pe() -> c_int {
    shmem_my_pe()
}

/// `int _num_pes(void)` — deprecated since 1.2.
#[unsafe(no_mangle)]
pub extern "C" fn _num_pes() -> c_int {
    shmem_n_pes()
}

/// `void shmem_info_get_version(int *major, int *minor)`.
///
/// # Safety
///
/// `major` and `minor` must each be NULL or valid for one `int` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_info_get_version(major: *mut c_int, minor: *mut c_int) {
    // SAFETY: caller contract above; NULL is tolerated (nothing written).
    unsafe {
        if let Some(major) = major.as_mut() {
            *major = SPEC_MAJOR;
        }
        if let Some(minor) = minor.as_mut() {
            *minor = SPEC_MINOR;
        }
    }
}

/// `void shmem_info_get_name(char *name)`.
///
/// Writes the NUL-terminated `SHMEM_VENDOR_STRING`.
///
/// # Safety
///
/// `name` must be NULL or valid for `SHMEM_MAX_NAME_LEN` (256) byte writes,
/// as the specification requires of the caller.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_info_get_name(name: *mut c_char) {
    if name.is_null() {
        return;
    }
    // SAFETY: caller contract above; VENDOR_STRING (13 bytes incl. NUL) is
    // well under SHMEM_MAX_NAME_LEN and cannot overlap caller memory.
    unsafe {
        std::ptr::copy_nonoverlapping(VENDOR_STRING.as_ptr().cast(), name, VENDOR_STRING.len());
    }
}

/// `void shmem_global_exit(int status)` — terminates every PE with
/// `status`; never returns.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_global_exit(status: c_int) -> ! {
    EXITING.store(true, Ordering::Release);
    shmem::init::global_exit(status)
}

// ───────────────────────────── Memory management ─────────────────────────────

/// Allocate `size` symmetric bytes, then the exit barrier (1.4
/// §shmem_malloc: `shmem_malloc` and `shmem_align` call a barrier on
/// exit). The barrier is the native engine
/// `shmem::barrier::barrier_all`, which quiets only the default context.
/// Heap exhaustion (or a zero size) yields NULL — the specification's
/// only error report for these routines — after the barrier, so every PE
/// still participates; every other core error is fatal (see
/// [`memory::allocation`]). This path is unchanged from the 1.3 placement
/// (barrier after the allocation, before return).
fn malloc_impl(routine: &str, size: usize) -> *mut c_void {
    let ptr = if size == 0 {
        std::ptr::null_mut()
    } else {
        memory::allocation(routine, shmem::symheap::malloc(size))
    };
    check(routine, shmem::barrier::barrier_all());
    ptr
}

/// Free `ptr` after the entry barrier (1.4 §shmem_malloc: `shmem_free`
/// calls a barrier on entry, before the free). The barrier quiets the
/// default context, so a peer's in-flight put to the block completes
/// before the offset returns to the free list. A NULL `ptr` does not
/// free, but still barriers: the call is collective, and skipping the
/// barrier here would hang every PE that did not pass NULL.
fn free_impl(routine: &str, ptr: *mut c_void) {
    check(routine, shmem::barrier::barrier_all());
    if !ptr.is_null() {
        check(
            routine,
            shmem::symheap::free(shmem::symheap::SymPtr::from_addr(ptr as usize)),
        );
    }
}

/// `void *shmem_malloc(size_t size)`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_malloc(size: usize) -> *mut c_void {
    malloc_impl("shmem_malloc", size)
}

/// `void shmem_free(void *ptr)`.
///
/// # Safety
///
/// `ptr` must be NULL or a live pointer returned by a symmetric heap
/// allocation routine on this PE (`shmem_malloc`, `shmem_calloc`,
/// `shmem_align`, `shmem_realloc`, or a deprecated alias) that has not
/// been freed; every PE must pass its corresponding pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_free(ptr: *mut c_void) {
    free_impl("shmem_free", ptr);
}

/// `void *shmalloc(size_t size)` — deprecated since 1.2.
#[unsafe(no_mangle)]
pub extern "C" fn shmalloc(size: usize) -> *mut c_void {
    malloc_impl("shmalloc", size)
}

/// `void shfree(void *ptr)` — deprecated since 1.2.
///
/// # Safety
///
/// As [`shmem_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shfree(ptr: *mut c_void) {
    free_impl("shfree", ptr);
}

// ───────────────────────────── RMA ───────────────────────────────────────────

/// `void shmem_putmem(void *dest, const void *source, size_t nelems, int pe)`.
///
/// Blocking put of `nelems` bytes: `source` may be reused when this
/// returns (§shmem_put, local completion). The specification's completion
/// point for remote visibility — the value being visible at `dest` on
/// `pe` — is `shmem_quiet` / `shmem_barrier_all` (§shmem_quiet); that is
/// the portable guarantee. The core's blocking put waits for transport
/// completion; the spec requires only local completion. UCX
/// `ucp_put_nbx` request completion means the source buffer may be reused
/// (remote completion needs a flush). A libfabric `fi_write` completion is
/// delivery-complete when the provider granted `FI_DELIVERY_COMPLETE`
/// (`tcp;ofi_rxm` does), so the put's own completion already puts the
/// value at `dest` when this returns; in read-fence mode it is
/// origin-complete, and remote visibility comes at `shmem_quiet`. The
/// same shim as the sized/typed puts (`rma::put_elems`, 1-byte elements),
/// so a length past `isize::MAX` is a fatal usage error.
///
/// # Safety
///
/// `source` must be valid for `nelems` byte reads; `dest` must be the
/// address of a symmetric data object on this PE — in the symmetric heap
/// or a global/static variable of the executable — whose `nelems`-byte
/// range lies inside that region (checked: a violation terminates the
/// job).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_putmem(
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    pe: c_int,
) {
    // `put_elems` validates the PE before the zero-count early return (a
    // negative PE is an error even with nothing to transfer; post-merge
    // review of #60), then bounds the length before translation.
    // SAFETY: forwarded caller contract (1-byte elements).
    unsafe { rma::put_elems("shmem_putmem", dest, source, nelems, 1, pe) }
}

/// `void shmem_getmem(void *dest, const void *source, size_t nelems, int pe)`.
///
/// Blocking get: the data is in `dest` when this returns (§shmem_get).
/// The same shim as the sized/typed gets (`rma::get_elems`, 1-byte
/// elements): a length past `isize::MAX` is a fatal usage error.
///
/// # Safety
///
/// `dest` must be valid for `nelems` byte writes and must not overlap the
/// symmetric range being read on this PE; `source` must be the address of
/// a symmetric data object (heap or a global/static variable) whose
/// `nelems`-byte range lies inside that region (checked).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shmem_getmem(
    dest: *mut c_void,
    source: *const c_void,
    nelems: usize,
    pe: c_int,
) {
    // PE validated before the zero-count early return, as in
    // `shmem_putmem`.
    // SAFETY: forwarded caller contract (1-byte elements).
    unsafe { rma::get_elems("shmem_getmem", dest, source, nelems, 1, pe) }
}

// ───────────────────────────── Ordering / completion / sync ──────────────────

/// `void shmem_fence(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_fence() {
    check("shmem_fence", shmem::rma::fence());
}

/// `void shmem_quiet(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_quiet() {
    check("shmem_quiet", shmem::rma::quiet());
}

/// `void shmem_barrier_all(void)`.
///
/// §shmem_barrier_all: quiet, then synchronization of every PE, on the
/// core's native AMO-signalled barrier engine (#75; the active set
/// `(0, 0, n_pes)` of `shmem_barrier`). No user-visible barrier uses
/// PMIx; PMIx remains in init, in the PMIx-fence barrier `shmem_finalize`
/// opens with (`shmem::init::barrier_all_oob`), and in the
/// `shmem_global_exit` event.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_barrier_all() {
    check("shmem_barrier_all", shmem::barrier::barrier_all());
}

#[cfg(test)]
mod version_tests {
    use super::*;

    /// The value of `#define <name> <value>` in the generated header.
    fn header_define(header: &str, name: &str) -> Option<String> {
        header.lines().find_map(|l| {
            let rest = l.strip_prefix("#define ")?.strip_prefix(name)?;
            let value = rest.strip_prefix(' ')?;
            Some(value.trim().to_owned())
        })
    }

    /// 1.4 §shmem_info_get_version: the routine returns the version the
    /// library conforms to, and it must equal `SHMEM_MAJOR_VERSION` /
    /// `SHMEM_MINOR_VERSION` in `shmem.h` (#149, the 1.4 claim).
    #[test]
    fn info_get_version_is_1_4_and_matches_the_header() {
        let (mut major, mut minor): (c_int, c_int) = (-1, -1);
        // SAFETY: both pointers are valid for one int write.
        unsafe { shmem_info_get_version(&mut major, &mut minor) };
        assert_eq!((major, minor), (1, 4), "shmem_info_get_version");

        let header = include_str!("../include/shmem.h");
        assert_eq!(
            header_define(header, "SHMEM_MAJOR_VERSION").as_deref(),
            Some("1")
        );
        assert_eq!(
            header_define(header, "SHMEM_MINOR_VERSION").as_deref(),
            Some("4")
        );
        // The deprecated spellings are aliases of the same macros.
        assert_eq!(
            header_define(header, "_SHMEM_MAJOR_VERSION").as_deref(),
            Some("SHMEM_MAJOR_VERSION")
        );
        assert_eq!(
            header_define(header, "_SHMEM_MINOR_VERSION").as_deref(),
            Some("SHMEM_MINOR_VERSION")
        );
    }

    /// NULL arguments are tolerated (nothing is written).
    #[test]
    fn info_get_version_tolerates_null() {
        let mut minor: c_int = -1;
        // SAFETY: NULL is allowed by the contract; `minor` is valid.
        unsafe { shmem_info_get_version(std::ptr::null_mut(), &mut minor) };
        assert_eq!(minor, SPEC_MINOR);
    }
}
