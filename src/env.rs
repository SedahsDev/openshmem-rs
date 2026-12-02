//! The OpenSHMEM 1.3 informational environment variables
//! (§Environment Variables): `SMA_VERSION`, `SMA_INFO`, and `SMA_DEBUG`.
//!
//! The fourth 1.3 variable, `SMA_SYMMETRIC_SIZE`, configures the heap and
//! lives with it ([`crate::symheap::HeapConfig`]).
//!
//! All three variables take "any" value (§Environment Variables): each is
//! enabled by being **set**, to anything (an empty value included), and
//! disabled only by being unset.
//!
//! - `SMA_VERSION`: [`crate::init::init`] prints one version line on PE 0
//!   to stdout.
//! - `SMA_INFO`: [`crate::init::init`] prints help text about these
//!   variables (and this implementation's own) on PE 0 to stdout.
//! - `SMA_DEBUG`: the crate had no debugging diagnostics to enable, so
//!   this gates a small set of init/finalize trace lines, printed on
//!   EVERY PE to stderr with an `openshmem[debug] pe <n>:` prefix. The
//!   crate's unconditional warnings (for example a refused exit-event
//!   handler registration) are printed whether or not it is set.
//!
//! The version and help text are printed once per process, after PMIx
//! has reported this PE's identity and before the transport and heap are
//! created. A heap-size error is detected earlier still (before PMIx is
//! contacted, so every PE fails the same way without waiting on a peer),
//! so a job whose `SMA_SYMMETRIC_SIZE` is malformed reports that error
//! instead of printing the help text.

use std::io::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// Print the library version at start-up (on PE 0).
pub const VERSION_ENV: &str = "SMA_VERSION";
/// Print help text about the environment variables at start-up (on PE 0).
pub const INFO_ENV: &str = "SMA_INFO";
/// Enable debugging messages (on every PE, to stderr).
pub const DEBUG_ENV: &str = "SMA_DEBUG";

/// The version line `SMA_VERSION` prints.
pub fn version_line() -> String {
    format!(
        "openshmem-rs {} (OpenSHMEM 1.3, {} transport)",
        env!("CARGO_PKG_VERSION"),
        TRANSPORT
    )
}

#[cfg(feature = "ucx")]
const TRANSPORT: &str = "ucx";
#[cfg(feature = "libfabric")]
const TRANSPORT: &str = "libfabric";

/// The help text `SMA_INFO` prints: one entry per variable, the four 1.3
/// variables first, then this implementation's own.
pub fn info_text() -> String {
    let default_size = format!(
        "non-negative integer: bytes for the symmetric heap (default {}), \
         rounded up to a multiple of {unit} (minimum {unit} bytes, so 0 gives \
         {unit}); extension: a K/M/G suffix multiplies by 2^10/2^20/2^30; a \
         malformed or overflowing value fails shmem_init",
        crate::symheap::DEFAULT_HEAP_SIZE,
        unit = crate::symheap::HEAP_ALIGNMENT,
    );
    let spec: [(&str, &str); 4] = [
        (
            VERSION_ENV,
            "any value: print the library version at start-up (PE 0)",
        ),
        (INFO_ENV, "any value: print this text at start-up (PE 0)"),
        (crate::symheap::SYMMETRIC_SIZE_ENV, &default_size),
        (
            DEBUG_ENV,
            "any value: init/finalize trace lines on every PE (stderr)",
        ),
    ];
    let mut own: Vec<(&str, &str)> = vec![
        (
            crate::symheap::SYMMETRIC_SIZE_ALIAS_ENV,
            "alias of SMA_SYMMETRIC_SIZE (the 1.4 name); ignored when \
             SMA_SYMMETRIC_SIZE is set",
        ),
        (
            crate::symheap::SYMMETRIC_HEAP_ALLOCATE_ENV,
            "'ucx' = UCX-allocated heap (UCX transport only); unset or empty = \
             private heap",
        ),
    ];
    if cfg!(feature = "progress-thread") {
        own.push((
            "OPENSHMEM_RS_PROGRESS_THREAD",
            "0/off/false/no = do not start the progress thread",
        ));
        own.push((
            "OPENSHMEM_RS_PROGRESS_INTERVAL_US",
            "progress-thread interval in microseconds (default 100; 0 = spin \
             with yield; at most 60000000)",
        ));
    }
    let mut text = String::from(
        "openshmem-rs environment variables (OpenSHMEM 1.3 \u{a7}Environment Variables):\n",
    );
    for (name, purpose) in spec {
        text.push_str(&format!("  {name}\n      {purpose}\n"));
    }
    text.push_str("implementation-defined:\n");
    for (name, purpose) in own {
        text.push_str(&format!("  {name}\n      {purpose}\n"));
    }
    text
}

/// Print the `SMA_VERSION` / `SMA_INFO` output for this PE, at most once
/// per process (a retried `init` does not repeat it). Only PE 0 prints.
pub(crate) fn print_startup(rank: u32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if rank != 0 {
            return;
        }
        let version = std::env::var_os(VERSION_ENV).is_some();
        let info = std::env::var_os(INFO_ENV).is_some();
        if !version && !info {
            return;
        }
        // One locked write + flush: the lines land before anything the
        // program prints afterwards (C stdio is a separate buffer).
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        if version {
            let _ = writeln!(out, "{}", version_line());
        }
        if info {
            let _ = write!(out, "{}", info_text());
        }
        let _ = out.flush();
    });
}

/// Whether `SMA_DEBUG` is set (read once, then cached).
pub fn debug_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os(DEBUG_ENV).is_some())
}

/// This PE's rank for the debug prefix (`u32::MAX` until init knows it).
static DEBUG_PE: AtomicU32 = AtomicU32::new(u32::MAX);

/// Record this PE's rank for the [`debug`] prefix.
pub(crate) fn set_debug_pe(rank: u32) {
    DEBUG_PE.store(rank, Ordering::Relaxed);
}

/// Print one `SMA_DEBUG` trace line to stderr (a no-op when unset).
///
/// The line is formatted first and written with ONE `write_all`: an
/// `eprintln!` issues one `write(2)` per format piece on the unbuffered
/// stderr, and PRRTE's output forwarding was seen attributing a split
/// line's tail to another rank's tag.
pub(crate) fn debug(message: std::fmt::Arguments<'_>) {
    if !debug_enabled() {
        return;
    }
    let line = match DEBUG_PE.load(Ordering::Relaxed) {
        u32::MAX => format!("openshmem[debug] pe ?: {message}\n"),
        pe => format!("openshmem[debug] pe {pe}: {message}\n"),
    };
    let _ = std::io::stderr().write_all(line.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_line_names_the_library_spec_and_transport() {
        let line = version_line();
        assert!(line.starts_with("openshmem-rs "), "{line}");
        assert!(line.contains(env!("CARGO_PKG_VERSION")), "{line}");
        assert!(line.contains("OpenSHMEM 1.3"), "{line}");
        assert!(line.contains(TRANSPORT), "{line}");
        assert!(!line.contains('\n'));
    }

    #[test]
    fn info_text_documents_all_four_variables_and_the_alias() {
        let text = info_text();
        for name in [
            VERSION_ENV,
            INFO_ENV,
            crate::symheap::SYMMETRIC_SIZE_ENV,
            DEBUG_ENV,
            crate::symheap::SYMMETRIC_SIZE_ALIAS_ENV,
            crate::symheap::SYMMETRIC_HEAP_ALLOCATE_ENV,
        ] {
            assert!(text.contains(name), "{name} missing from:\n{text}");
        }
        assert!(text.contains(&crate::symheap::DEFAULT_HEAP_SIZE.to_string()));
        assert!(text.contains("K/M/G"));
        // The capacity rounding and the minimum for values below one
        // allocation unit (including the spec-valid `0`) are documented.
        let unit = crate::symheap::HEAP_ALIGNMENT;
        assert!(
            text.contains(&format!("rounded up to a multiple of {unit}")),
            "{text}"
        );
        assert!(text.contains(&format!("minimum {unit} bytes")), "{text}");
        assert!(text.ends_with('\n'));
    }
}
