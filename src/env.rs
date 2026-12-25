//! The four OpenSHMEM environment variables (§Environment Variables):
//! `SHMEM_VERSION`, `SHMEM_INFO`, `SHMEM_SYMMETRIC_SIZE`, and
//! `SHMEM_DEBUG`, plus their deprecated `SMA_*` spellings.
//!
//! The `SHMEM_*` names are 1.4's; the 1.3 `SMA_*` names are deprecated
//! there "but currently supported for backwards compatibility", and "if
//! both `SHMEM_`- and `SMA_`-prefixed environment variables are set, then
//! the value in the `SHMEM_`-prefixed environment variable establishes the
//! controlling value" (1.4 `environment_variables.tex`). Both names are
//! read. [`SpecVar::select`] is the ONE place that rule is decided: every
//! read of the four variables goes through it ([`SpecVar::get`]), so the
//! heap size and the three informational variables cannot diverge.
//!
//! The heap-size variable is parsed with the heap
//! ([`crate::symheap::HeapConfig`]). The other three take "any" value:
//! each is enabled by being **set** under either name, to anything (an
//! empty value included), and disabled only when both names are unset.
//!
//! - [`VERSION`]: [`crate::init::init`] prints one version line on PE 0
//!   to stdout.
//! - [`INFO`]: [`crate::init::init`] prints help text about these
//!   variables (and this implementation's own) on PE 0 to stdout.
//! - [`DEBUG`]: the crate had no debugging diagnostics to enable, so
//!   this gates a small set of init/finalize trace lines, printed on
//!   EVERY PE to stderr with an `openshmem[debug] pe <n>:` prefix. The
//!   crate's unconditional warnings (for example a refused exit-event
//!   handler registration) are printed whether or not it is set.
//!
//! The version and help text are printed once per process, after PMIx
//! has reported this PE's identity and before the transport and heap are
//! created. A heap-size error is detected earlier still (before PMIx is
//! contacted, so every PE fails the same way without waiting on a peer),
//! so a job whose heap size is malformed reports that error instead of
//! printing the help text.

use std::ffi::OsString;
use std::io::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// One of the four OpenSHMEM environment variables, under its two names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecVar {
    /// The `SHMEM_*` name (1.4), which wins when both are set.
    pub name: &'static str,
    /// The deprecated `SMA_*` name (1.3), read only when [`Self::name`]
    /// is unset.
    pub deprecated: &'static str,
}

/// Which of a [`SpecVar`]'s two names supplied a [`Setting`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spelling {
    /// The `SHMEM_*` name.
    Shmem,
    /// The deprecated `SMA_*` name (the `SHMEM_*` one was unset).
    Sma,
}

/// The value in effect for one [`SpecVar`] ([`SpecVar::select`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Setting<V> {
    /// The controlling value.
    pub value: V,
    /// Which name supplied it.
    pub spelling: Spelling,
    /// That name, for diagnostics.
    pub name: &'static str,
    /// The deprecated name when it was ALSO set and is therefore ignored
    /// (never parsed); `None` otherwise.
    pub ignored: Option<&'static str>,
}

impl SpecVar {
    /// The precedence rule, for values already looked up (`None` = unset):
    /// the `SHMEM_*` value when it is set, whatever the `SMA_*` one is;
    /// else the `SMA_*` value; else `None`.
    pub fn select<V>(self, shmem: Option<V>, sma: Option<V>) -> Option<Setting<V>> {
        match (shmem, sma) {
            (Some(value), sma) => Some(Setting {
                value,
                spelling: Spelling::Shmem,
                name: self.name,
                ignored: sma.map(|_| self.deprecated),
            }),
            (None, Some(value)) => Some(Setting {
                value,
                spelling: Spelling::Sma,
                name: self.deprecated,
                ignored: None,
            }),
            (None, None) => None,
        }
    }

    /// [`Self::select`] over the process environment.
    pub fn get(self) -> Option<Setting<OsString>> {
        self.select(
            std::env::var_os(self.name),
            std::env::var_os(self.deprecated),
        )
    }

    /// Whether either name is set (to anything).
    pub fn is_set(self) -> bool {
        self.get().is_some()
    }
}

/// Print the library version at start-up (on PE 0).
pub const VERSION: SpecVar = SpecVar {
    name: "SHMEM_VERSION",
    deprecated: "SMA_VERSION",
};
/// Print help text about the environment variables at start-up (on PE 0).
pub const INFO: SpecVar = SpecVar {
    name: "SHMEM_INFO",
    deprecated: "SMA_INFO",
};
/// The symmetric heap size in bytes ([`crate::symheap::HeapConfig`]).
pub const SYMMETRIC_SIZE: SpecVar = SpecVar {
    name: "SHMEM_SYMMETRIC_SIZE",
    deprecated: "SMA_SYMMETRIC_SIZE",
};
/// Enable debugging messages (on every PE, to stderr).
pub const DEBUG: SpecVar = SpecVar {
    name: "SHMEM_DEBUG",
    deprecated: "SMA_DEBUG",
};

/// The four variables, in the spec's table order.
pub const ALL: [SpecVar; 4] = [VERSION, INFO, SYMMETRIC_SIZE, DEBUG];

/// The version line [`VERSION`] prints.
pub fn version_line() -> String {
    format!(
        "openshmem-rs {} (OpenSHMEM 1.4, {} transport)",
        env!("CARGO_PKG_VERSION"),
        TRANSPORT
    )
}

#[cfg(feature = "ucx")]
const TRANSPORT: &str = "ucx";
#[cfg(feature = "libfabric")]
const TRANSPORT: &str = "libfabric";

/// The help text [`INFO`] prints: one entry per variable, the four
/// `SHMEM_*` names first, then their deprecated `SMA_*` aliases, then
/// this implementation's own variables.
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
            VERSION.name,
            "any value: print the library version at start-up (PE 0)",
        ),
        (INFO.name, "any value: print this text at start-up (PE 0)"),
        (SYMMETRIC_SIZE.name, &default_size),
        (
            DEBUG.name,
            "any value: init/finalize trace lines on every PE (stderr)",
        ),
    ];
    let mut own: Vec<(&str, &str)> = vec![(
        crate::symheap::SYMMETRIC_HEAP_ALLOCATE_ENV,
        "'ucx' = UCX-allocated heap (UCX transport only); unset or empty = \
         private heap",
    )];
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
        "openshmem-rs environment variables (OpenSHMEM \u{a7}Environment Variables):\n",
    );
    for (name, purpose) in spec {
        text.push_str(&format!("  {name}\n      {purpose}\n"));
    }
    text.push_str(
        "deprecated aliases (still accepted; read only when the SHMEM_ name is unset):\n",
    );
    for var in ALL {
        text.push_str(&format!(
            "  {}\n      deprecated alias of {}\n",
            var.deprecated, var.name
        ));
    }
    text.push_str("implementation-defined:\n");
    for (name, purpose) in own {
        text.push_str(&format!("  {name}\n      {purpose}\n"));
    }
    text
}

/// Print the [`VERSION`] / [`INFO`] output for this PE, at most once per
/// process (a retried `init` does not repeat it). Only PE 0 prints.
pub(crate) fn print_startup(rank: u32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if rank != 0 {
            return;
        }
        let version = VERSION.is_set();
        let info = INFO.is_set();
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

/// Whether [`DEBUG`] is set under either name (read once, then cached).
pub fn debug_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| DEBUG.is_set())
}

/// This PE's rank for the debug prefix (`u32::MAX` until init knows it).
static DEBUG_PE: AtomicU32 = AtomicU32::new(u32::MAX);

/// Record this PE's rank for the [`debug`] prefix.
pub(crate) fn set_debug_pe(rank: u32) {
    DEBUG_PE.store(rank, Ordering::Relaxed);
}

/// Print one [`DEBUG`] trace line to stderr (a no-op when unset).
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
        // The version libopenshmem's shmem.h and shmem_info_get_version name
        // (the 1.4 claim, #149).
        assert!(line.contains("OpenSHMEM 1.4,"), "{line}");
        assert!(line.contains(TRANSPORT), "{line}");
        assert!(!line.contains('\n'));
    }

    #[test]
    fn the_four_variables_have_both_spec_names() {
        let names: Vec<(&str, &str)> = ALL.iter().map(|v| (v.name, v.deprecated)).collect();
        assert_eq!(
            names,
            [
                ("SHMEM_VERSION", "SMA_VERSION"),
                ("SHMEM_INFO", "SMA_INFO"),
                ("SHMEM_SYMMETRIC_SIZE", "SMA_SYMMETRIC_SIZE"),
                ("SHMEM_DEBUG", "SMA_DEBUG"),
            ]
        );
    }

    /// The rule itself, on every variable: `SHMEM_` wins, `SMA_` is the
    /// fallback, and the ignored `SMA_` name is reported.
    #[test]
    fn select_prefers_shmem_then_sma_for_every_variable() {
        for var in ALL {
            assert_eq!(
                var.select(Some("a"), Some("b")),
                Some(Setting {
                    value: "a",
                    spelling: Spelling::Shmem,
                    name: var.name,
                    ignored: Some(var.deprecated),
                }),
                "{var:?}"
            );
            assert_eq!(
                var.select(Some("a"), None),
                Some(Setting {
                    value: "a",
                    spelling: Spelling::Shmem,
                    name: var.name,
                    ignored: None,
                }),
                "{var:?}"
            );
            assert_eq!(
                var.select(None, Some("b")),
                Some(Setting {
                    value: "b",
                    spelling: Spelling::Sma,
                    name: var.deprecated,
                    ignored: None,
                }),
                "{var:?}"
            );
            assert_eq!(var.select::<&str>(None, None), None, "{var:?}");
        }
    }

    #[test]
    fn info_text_lists_shmem_names_first_then_the_sma_aliases() {
        let text = info_text();
        let at = |needle: &str| {
            text.find(&format!("\n  {needle}\n"))
                .unwrap_or_else(|| panic!("{needle} missing from:\n{text}"))
        };
        let aliases = text
            .find("\ndeprecated aliases")
            .unwrap_or_else(|| panic!("no alias section in:\n{text}"));
        for var in ALL {
            assert!(at(var.name) < aliases, "{} after the aliases", var.name);
            assert!(
                at(var.deprecated) > aliases,
                "{} not an alias",
                var.deprecated
            );
            assert!(
                text.contains(&format!(
                    "  {}\n      deprecated alias of {}\n",
                    var.deprecated, var.name
                )),
                "{text}"
            );
        }
        assert!(at(crate::symheap::SYMMETRIC_HEAP_ALLOCATE_ENV) > aliases);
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

    // ---- Real-environment tests, each in a fresh child process ----
    //
    // `debug_enabled` caches its answer and the environment is
    // process-global, so setting variables in this process would race
    // every other test (and could not be undone for the cache). Each case
    // re-runs this test binary on `env_child` alone, with the variables
    // under test set on the CHILD's command only; this process never
    // mutates its own environment.

    /// Set in the child's environment by [`run_child`]; `env_child` is a
    /// no-op without it.
    const CHILD_ENV: &str = "OPENSHMEM_RS_TEST_ENV_CHILD";

    /// Run `env_child` with ONLY `vars` of the variables under test set
    /// (every other name of the four, and the allocation mode, removed).
    /// Returns (stdout, stderr); panics unless the child ran and passed.
    fn run_child(vars: &[(&str, &str)]) -> (String, String) {
        let exe = std::env::current_exe().expect("test binary path");
        let mut command = std::process::Command::new(exe);
        command.args([
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
            "env::tests::env_child",
        ]);
        for var in ALL {
            command.env_remove(var.name).env_remove(var.deprecated);
        }
        command
            .env_remove(crate::symheap::SYMMETRIC_HEAP_ALLOCATE_ENV)
            .env(CHILD_ENV, "1");
        for (name, value) in vars {
            command.env(name, value);
        }
        let out = command.output().expect("spawn the env child");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            out.status.success() && stdout.contains("env-child: done"),
            "env child failed or did not run ({vars:?}):\n{stdout}\n{stderr}"
        );
        (stdout, stderr)
    }

    /// The child: reports what the library reads from its environment.
    #[test]
    #[ignore = "spawned in a fresh process by the env::tests run_child cases"]
    fn env_child() {
        if std::env::var_os(CHILD_ENV).is_none() {
            return;
        }
        match crate::symheap::HeapConfig::from_env() {
            Ok(config) => println!(
                "env-child: heap size {} via {}",
                config.size,
                config.size_source.name()
            ),
            Err(error) => println!("env-child: heap error {error:?}"),
        }
        println!("env-child: debug_enabled {}", debug_enabled());
        debug(format_args!("env-child probe"));
        print_startup(0);
        println!("env-child: done");
    }

    /// The red test of #139: with both heap-size names set, the heap
    /// follows `SHMEM_SYMMETRIC_SIZE` (before, `SMA_SYMMETRIC_SIZE` won).
    #[test]
    fn heap_size_follows_shmem_when_both_names_are_set() {
        let (stdout, _) =
            run_child(&[("SHMEM_SYMMETRIC_SIZE", "1M"), ("SMA_SYMMETRIC_SIZE", "2M")]);
        assert!(
            stdout.contains("env-child: heap size 1048576 via SHMEM_SYMMETRIC_SIZE\n"),
            "{stdout}"
        );
    }

    /// The ignored `SMA_` value is not parsed, and a malformed controlling
    /// `SHMEM_` value is an error naming it, with no fallback to `SMA_`.
    #[test]
    fn heap_size_never_falls_back_to_the_ignored_sma_value() {
        let (stdout, _) = run_child(&[
            ("SHMEM_SYMMETRIC_SIZE", "4096"),
            ("SMA_SYMMETRIC_SIZE", "junk"),
        ]);
        assert!(
            stdout.contains("env-child: heap size 4096 via SHMEM_SYMMETRIC_SIZE\n"),
            "{stdout}"
        );
        let (stdout, _) = run_child(&[
            ("SHMEM_SYMMETRIC_SIZE", "junk"),
            ("SMA_SYMMETRIC_SIZE", "4096"),
        ]);
        assert!(
            stdout.contains("env-child: heap error Usage(\"SHMEM_SYMMETRIC_SIZE is not"),
            "{stdout}"
        );
    }

    #[test]
    fn sma_symmetric_size_alone_still_works() {
        let (stdout, _) = run_child(&[("SMA_SYMMETRIC_SIZE", "2M")]);
        assert!(
            stdout.contains("env-child: heap size 2097152 via SMA_SYMMETRIC_SIZE\n"),
            "{stdout}"
        );
        let (stdout, _) = run_child(&[]);
        assert!(
            stdout.contains(&format!(
                "env-child: heap size {} via default\n",
                crate::symheap::DEFAULT_HEAP_SIZE
            )),
            "{stdout}"
        );
    }

    /// `SHMEM_DEBUG` alone (empty = "any value") enables the trace lines,
    /// `SMA_DEBUG` alone still does, and unset means off.
    #[test]
    fn debug_follows_either_name_and_unset_means_off() {
        let probe = "openshmem[debug] pe ?: env-child probe\n";
        for vars in [[("SHMEM_DEBUG", "")], [("SMA_DEBUG", "1")]] {
            let (stdout, stderr) = run_child(&vars);
            assert!(
                stdout.contains("env-child: debug_enabled true\n"),
                "{vars:?}: {stdout}"
            );
            assert_eq!(stderr.matches(probe).count(), 1, "{vars:?}: {stderr}");
        }
        let (stdout, stderr) = run_child(&[]);
        assert!(
            stdout.contains("env-child: debug_enabled false\n"),
            "{stdout}"
        );
        assert!(!stderr.contains("openshmem[debug]"), "{stderr}");
    }

    /// `SHMEM_VERSION` / `SHMEM_INFO` print under either name; unset
    /// prints nothing.
    #[test]
    fn version_and_info_follow_either_name() {
        let version = format!("{}\n", version_line());
        let info = "openshmem-rs environment variables";
        for name in ["SHMEM_VERSION", "SMA_VERSION"] {
            let (stdout, _) = run_child(&[(name, "")]);
            assert_eq!(stdout.matches(&version).count(), 1, "{name}: {stdout}");
            assert!(!stdout.contains(info), "{name}: {stdout}");
        }
        for name in ["SHMEM_INFO", "SMA_INFO"] {
            let (stdout, _) = run_child(&[(name, "1")]);
            assert_eq!(stdout.matches(info).count(), 1, "{name}: {stdout}");
            assert!(!stdout.contains(&version), "{name}: {stdout}");
        }
        let (stdout, _) = run_child(&[]);
        assert!(
            !stdout.contains(&version) && !stdout.contains(info),
            "{stdout}"
        );
    }
}
