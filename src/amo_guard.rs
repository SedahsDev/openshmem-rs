//! Regression guard for decision #72: every AMO, self-targeted ones
//! included, goes through the transport.
//!
//! §Execution Model (Atomicity Guarantees) gives exclusivity only among
//! OpenSHMEM AMOs in ONE atomic domain. A CPU read-modify-write on the
//! local symmetric copy (a self-targeted "fast path") is not atomic with
//! a NIC atomic on the same word, so the crate never executes an AMO
//! with CPU atomics — see the `crate::rma` module docs ("One atomic
//! domain").
//!
//! ## What this guard checks
//!
//! A source-level lint run by plain `cargo test --lib` (and so by CI's
//! `test (lib)` job on every push; no DVM needed). It lexes every library
//! source — `src/**/*.rs`, `openshmem-c/src/**/*.rs` (+ any `.c`/`.h`
//! there) and the shipped `openshmem-c/include/*.h` — with comments and
//! string/char literals blanked, and fails on:
//!
//! * any CPU atomic read-modify-write method (`fetch_add`, `fetch_sub`,
//!   `fetch_and`, `fetch_nand`, `fetch_or`, `fetch_xor`, `fetch_max`,
//!   `fetch_min`, `fetch_update`, `compare_exchange[_weak]`,
//!   `compare_and_swap`, and `swap` called with an atomic `Ordering`)
//!   reached as `.name` or `::name`, unless the line is on the
//!   [`ALLOWLIST`] of internal counters (none of which lives in
//!   symmetric memory);
//! * raw atomic primitives with no allowlist at all: `intrinsics::atomic_*`,
//!   inline assembly (`asm!`/`global_asm!`/`naked_asm!`/`llvm_asm!`),
//!   `__atomic_*`/`__sync_*` builtins, `_Interlocked*`, `cmpxchg*`; and in
//!   C sources/headers additionally `atomic_fetch_*`, `atomic_exchange*`,
//!   `atomic_compare_exchange*`, `_Atomic`, `asm`/`__asm__`.
//!
//! The pattern is a choke point: an AMO executed with CPU atomics needs
//! one of these operations whatever pointer it starts from, so a
//! self-targeted fast path cannot be written in the library without
//! tripping the lint (or adding an allowlist line a reviewer sees).
//!
//! ## What it does NOT check
//!
//! * Atomic **loads/stores** — a wait/wait_until poll's acquire load of
//!   a local symmetric variable is not an AMO, and OpenSHMEM 1.3 has no
//!   atomic set/fetch AMO a store or load could implement.
//! * A NON-atomic bypass (e.g. a self AMO emulated with a plain local
//!   read + write, or with get + put). That is not an atomicity-domain
//!   split but a plain lost-update bug; the DVM contention test
//!   `rma::tests::dvm_amo_contention_every_pe_including_owner` is the
//!   (probabilistic) detector for it.
//! * Code outside the library (tests/, examples/, dependency crates —
//!   the transports themselves are where AMOs are SUPPOSED to execute).
//! * Routing: it does not prove a self AMO reaches the backend's AMO
//!   entry point, only that the library contains no CPU-atomic way
//!   around it. A runtime call counter in the backends' AMO entry would
//!   prove routing for the exercised paths, but it needs a test-only
//!   hook in every backend's hot path and a DVM to run (CI has none), and
//!   it is blind to paths the test does not exercise — the lint covers
//!   every library file, including modules added later.

use std::path::{Path, PathBuf};

/// Internal counters that ARE CPU atomics and are allowed to be: none of
/// them lives in symmetric memory (they are Rust-owned process-private
/// statics or struct fields). Each entry is `(path relative to the repo
/// root, needle the stripped source line must contain, why)`. Every
/// entry must still match a hit (stale entries fail the guard), so the
/// list is exactly the current set of CPU-atomic RMWs in the library.
const ALLOWLIST: &[(&str, &str, &str)] = &[
    (
        "src/transport/mod.rs",
        "self.count.fetch_add(",
        "OutstandingRequests nb-request teardown ledger (process-private AtomicUsize)",
    ),
    (
        "src/transport/mod.rs",
        "self.count.fetch_sub(",
        "OutstandingRequests nb-request teardown ledger (process-private AtomicUsize)",
    ),
    (
        "src/init.rs",
        "HOT.swap(",
        "finalize takes the hot-snapshot pointer out of its process-private static",
    ),
    (
        "src/init.rs",
        "DYING.swap(",
        "process-private global-exit latch",
    ),
    (
        "src/coll.rs",
        "state.seq.fetch_add(",
        "process-private collective sequence counter",
    ),
];

/// CPU atomic read-modify-write method names (Rust `Atomic*` API).
/// `swap` is handled separately: it is only atomic when called with an
/// `Ordering` (slice/`Cell` swaps take none).
const RMW_METHODS: &[&str] = &[
    "fetch_add",
    "fetch_sub",
    "fetch_and",
    "fetch_nand",
    "fetch_or",
    "fetch_xor",
    "fetch_max",
    "fetch_min",
    "fetch_update",
    "compare_exchange",
    "compare_exchange_weak",
    "compare_and_swap",
];

/// Identifiers whose presence in an argument list marks an atomic
/// `Ordering` (qualified or imported variant names).
const ORDERING_WORDS: &[&str] = &[
    "Ordering", "SeqCst", "AcqRel", "Acquire", "Release", "Relaxed",
];

/// Raw-primitive identifier PREFIXES, forbidden in Rust sources.
const RUST_RAW_PREFIXES: &[&str] = &["__atomic_", "__sync_", "_Interlocked", "cmpxchg"];

/// Inline-assembly macros, forbidden in Rust sources (`name!`).
const ASM_MACROS: &[&str] = &["asm", "global_asm", "naked_asm", "llvm_asm"];

/// Identifier PREFIXES forbidden in C sources/headers.
const C_RAW_PREFIXES: &[&str] = &[
    "__atomic_",
    "__sync_",
    "_Interlocked",
    "cmpxchg",
    "atomic_fetch_",
    "atomic_exchange",
    "atomic_compare_exchange",
];

/// Whole C identifiers forbidden in C sources/headers.
const C_RAW_WORDS: &[&str] = &["_Atomic", "asm", "__asm__", "__asm"];

/// One lint finding.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Hit {
    /// 1-based line number in the scanned text.
    line: usize,
    /// What matched (`.fetch_add`, `asm!`, `__atomic_fetch_add_8`, ...).
    what: String,
    /// The stripped source line, trimmed — what allowlist needles match.
    text: String,
}

/// Blank comments, string literals (incl. raw/byte strings) and char
/// literals with spaces, keeping newlines so line numbers survive.
/// `nested` selects Rust's nesting block comments (C's do not nest).
fn strip(src: &str, nested: bool) -> String {
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let blank = |c: char| if c == '\n' { '\n' } else { ' ' };
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        let prev_ident = i > 0 && is_ident(chars[i - 1]);
        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                out.push(' ');
                i += 1;
            }
        } else if c == '/' && next == Some('*') {
            let mut depth = 0usize;
            loop {
                if i >= chars.len() {
                    break;
                }
                if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
                    depth += 1;
                    out.push_str("  ");
                    i += 2;
                    if !nested {
                        depth = 1;
                    }
                } else if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
                    out.push_str("  ");
                    i += 2;
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                } else {
                    out.push(blank(chars[i]));
                    i += 1;
                }
            }
        } else if !prev_ident && (c == 'r' || (c == 'b' && next == Some('r'))) && nested && {
            // Rust raw string: r"..", r#".."#, br#".."#.
            let mut j = i + if c == 'b' { 2 } else { 1 };
            while chars.get(j) == Some(&'#') {
                j += 1;
            }
            chars.get(j) == Some(&'"')
        } {
            let mut j = i + if c == 'b' { 2 } else { 1 };
            let mut hashes = 0;
            while chars.get(j) == Some(&'#') {
                hashes += 1;
                j += 1;
            }
            // Keep the prefix/delimiters visible as spaces too.
            while i <= j {
                out.push(' ');
                i += 1;
            }
            // Scan to `"` followed by `hashes` `#`s.
            while i < chars.len() {
                if chars[i] == '"' && (0..hashes).all(|k| chars.get(i + 1 + k) == Some(&'#')) {
                    for _ in 0..=hashes {
                        out.push(' ');
                    }
                    i += 1 + hashes;
                    break;
                }
                out.push(blank(chars[i]));
                i += 1;
            }
        } else if c == '"' {
            out.push(' ');
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' {
                    out.push(' ');
                    if let Some(&escaped) = chars.get(i + 1) {
                        out.push(blank(escaped));
                    }
                    i += 2;
                } else if chars[i] == '"' {
                    out.push(' ');
                    i += 1;
                    break;
                } else {
                    out.push(blank(chars[i]));
                    i += 1;
                }
            }
        } else if c == '\'' {
            // Char literal ('x', '\n', '\u{..}') vs Rust lifetime/label
            // ('a): a literal is an escape, or one char then a quote.
            let literal = next == Some('\\') || chars.get(i + 2) == Some(&'\'');
            if literal {
                out.push(' ');
                i += 1;
                while i < chars.len() {
                    if chars[i] == '\\' {
                        out.push_str("  ");
                        i += 2;
                    } else if chars[i] == '\'' {
                        out.push(' ');
                        i += 1;
                        break;
                    } else {
                        out.push(blank(chars[i]));
                        i += 1;
                    }
                }
            } else {
                out.push(c);
                i += 1;
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// The identifiers of `line` with their char-start positions.
fn identifiers(line: &str) -> Vec<(usize, String)> {
    let chars: Vec<char> = line.chars().collect();
    let mut found = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_alphabetic() || chars[i] == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            found.push((start, chars[start..i].iter().collect()));
        } else {
            i += 1;
        }
    }
    found
}

/// Text of the parenthesized argument list opening at char `open` of
/// `stripped` (which may span lines), or `None` if there is no `(`.
fn call_args(stripped: &[char], mut open: usize) -> Option<String> {
    while open < stripped.len() && stripped[open].is_whitespace() {
        open += 1;
    }
    if stripped.get(open) != Some(&'(') {
        return None;
    }
    let mut depth = 0usize;
    let mut args = String::new();
    for &c in &stripped[open..] {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(args);
                }
            }
            _ => {}
        }
        args.push(c);
    }
    Some(args)
}

/// Whether the identifier starting at char `start` of `chars` is reached
/// as a method or path segment (`.name` / `::name`, whitespace allowed).
fn reached_as_member(chars: &[char], start: usize) -> bool {
    let mut j = start;
    while j > 0 && chars[j - 1].is_whitespace() {
        j -= 1;
    }
    j > 0 && (chars[j - 1] == '.' || (j > 1 && chars[j - 1] == ':' && chars[j - 2] == ':'))
}

/// Lint one Rust source text.
fn scan_rust(src: &str) -> Vec<Hit> {
    let stripped = strip(src, true);
    let all: Vec<char> = stripped.chars().collect();
    let mut hits = Vec::new();
    // Char offset of each line start within `all`.
    let mut line_start = 0usize;
    for (index, line) in stripped.split('\n').enumerate() {
        let chars: Vec<char> = line.chars().collect();
        let push = |hits: &mut Vec<Hit>, what: String| {
            hits.push(Hit {
                line: index + 1,
                what,
                text: line.trim().to_owned(),
            });
        };
        for (start, ident) in identifiers(line) {
            let end = start + ident.chars().count();
            let member = reached_as_member(&chars, start);
            if member && RMW_METHODS.contains(&ident.as_str()) {
                push(&mut hits, format!(".{ident}"));
            } else if member && ident == "swap" {
                let args = call_args(&all, line_start + end).unwrap_or_default();
                let ordered = identifiers(&args)
                    .iter()
                    .any(|(_, word)| ORDERING_WORDS.contains(&word.as_str()));
                if ordered {
                    push(&mut hits, ".swap(.., Ordering)".to_owned());
                }
            } else if ident.starts_with("atomic_") {
                // `intrinsics::atomic_*` (core/std intrinsics module).
                let before: String = chars[..start].iter().collect();
                if before.trim_end().ends_with("intrinsics::") {
                    push(&mut hits, format!("intrinsics::{ident}"));
                }
            } else if RUST_RAW_PREFIXES.iter().any(|p| ident.starts_with(p)) {
                push(&mut hits, ident.clone());
            } else if ASM_MACROS.contains(&ident.as_str()) {
                let mut j = end;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                if chars.get(j) == Some(&'!') {
                    push(&mut hits, format!("{ident}!"));
                }
            }
        }
        line_start += chars.len() + 1;
    }
    hits
}

/// Lint one C source/header text.
fn scan_c(src: &str) -> Vec<Hit> {
    let stripped = strip(src, false);
    let mut hits = Vec::new();
    for (index, line) in stripped.split('\n').enumerate() {
        for (_, ident) in identifiers(line) {
            if C_RAW_PREFIXES.iter().any(|p| ident.starts_with(p))
                || C_RAW_WORDS.contains(&ident.as_str())
            {
                hits.push(Hit {
                    line: index + 1,
                    what: ident,
                    text: line.trim().to_owned(),
                });
            }
        }
    }
    hits
}

/// The repository root (this crate's manifest dir — the workspace root).
fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Every file under `dir` (recursively) whose extension is in `exts`.
fn files_under(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("amo_guard: cannot read {}: {error}", dir.display()));
    for entry in entries {
        let path = entry.expect("amo_guard: directory entry").path();
        if path.is_dir() {
            files_under(&path, exts, out);
        } else if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| exts.contains(&ext))
        {
            out.push(path);
        }
    }
}

/// `(relative path, hit)` for every finding in the library sources, and
/// the list of scanned relative paths.
fn scan_library() -> (Vec<(String, Hit)>, Vec<String>) {
    let root = repo_root();
    let mut rust = Vec::new();
    files_under(&root.join("src"), &["rs"], &mut rust);
    files_under(&root.join("openshmem-c/src"), &["rs"], &mut rust);
    let mut c = Vec::new();
    files_under(&root.join("openshmem-c/src"), &["c", "h"], &mut c);
    files_under(&root.join("openshmem-c/include"), &["h"], &mut c);
    let relative = |path: &Path| {
        path.strip_prefix(&root)
            .expect("scanned path is under the repo root")
            .to_string_lossy()
            .replace('\\', "/")
    };
    let mut hits = Vec::new();
    let mut scanned = Vec::new();
    for (paths, scan) in [
        (&rust, scan_rust as fn(&str) -> Vec<Hit>),
        (&c, scan_c as fn(&str) -> Vec<Hit>),
    ] {
        for path in paths {
            let rel = relative(path);
            let src = std::fs::read_to_string(path)
                .unwrap_or_else(|error| panic!("amo_guard: cannot read {rel}: {error}"));
            hits.extend(scan(&src).into_iter().map(|hit| (rel.clone(), hit)));
            scanned.push(rel);
        }
    }
    (hits, scanned)
}

#[test]
fn no_cpu_atomic_rmw_on_symmetric_memory_outside_the_allowlist() {
    let (hits, scanned) = scan_library();

    // Not vacuous: the files where a self-AMO fast path would go were
    // actually read (a wrong root or glob would otherwise pass).
    for required in [
        "src/rma.rs",
        "src/init.rs",
        "src/transport/mod.rs",
        "src/transport/ucx.rs",
        "src/transport/libfabric.rs",
        "openshmem-c/src/lib.rs",
        "openshmem-c/include/shmem.h",
    ] {
        assert!(
            scanned.iter().any(|path| path == required),
            "amo_guard did not scan {required} (scanned {} files)",
            scanned.len()
        );
    }

    let mut violations = Vec::new();
    let mut used = vec![false; ALLOWLIST.len()];
    for (path, hit) in &hits {
        let allowed = ALLOWLIST
            .iter()
            .position(|(file, needle, _)| file == path && hit.text.contains(needle));
        match allowed {
            Some(index) => used[index] = true,
            None => violations.push(format!(
                "  {path}:{}: `{}` in `{}`",
                hit.line, hit.what, hit.text
            )),
        }
    }
    assert!(
        violations.is_empty(),
        "decision #72: no AMO may run with CPU atomics on symmetric memory — every AMO, \
         self-targeted ones included, goes through the transport (see the crate::rma \
         \"One atomic domain\" docs). CPU-atomic operations found outside the \
         internal-counter allowlist:\n{}\nIf this is a process-private counter (NOT \
         symmetric memory), add it to amo_guard::ALLOWLIST with the reason.",
        violations.join("\n")
    );

    // No stale allowlist entries: each still names a live internal
    // counter, which also proves the RMW detector fires on the real tree.
    let stale: Vec<_> = ALLOWLIST
        .iter()
        .zip(&used)
        .filter(|(_, used)| !**used)
        .map(|((file, needle, _), _)| format!("  {file}: `{needle}`"))
        .collect();
    assert!(
        stale.is_empty(),
        "amo_guard::ALLOWLIST entries match nothing (remove them):\n{}",
        stale.join("\n")
    );
}

#[test]
fn guard_flags_every_cpu_atomic_self_amo_shape() {
    // Each snippet is a way to write a self-targeted AMO with CPU
    // atomics; every one must be flagged.
    let rust_bad = [
        "unsafe { AtomicU64::from_ptr(local) }.fetch_add(1, Ordering::SeqCst);",
        "let old = (*(p as *const AtomicU32)).fetch_add(v, SeqCst);",
        "a.fetch_sub(1, Relaxed)",
        "a.fetch_xor(m, o)",
        "a.fetch_and(m, o)",
        "a.fetch_or(m, o)",
        "a.compare_exchange(e, r, AcqRel, Acquire)",
        "a.compare_exchange_weak(e, r, AcqRel, Acquire)",
        "a.fetch_update(SeqCst, SeqCst, |x| Some(x + 1))",
        "AtomicI64::fetch_add(&*p.cast::<AtomicI64>(), 1, SeqCst)",
        "let f = AtomicU64::fetch_add;",
        "cell\n    .fetch_add(1, SeqCst)",
        "atom.swap(v, Ordering::AcqRel)",
        "atom.swap(\n    v,\n    std::sync::atomic::Ordering::SeqCst,\n)",
        "core::intrinsics::atomic_xadd_seqcst(p, 1)",
        "std::intrinsics::atomic_cxchg_seqcst_seqcst(p, e, r)",
        "asm!(\"lock xadd [{p}], {v}\", p = in(reg) p, v = inout(reg) v)",
        "core::arch::global_asm!(\"\")",
        "unsafe extern \"C\" { fn __atomic_fetch_add_8(p: *mut u64, v: u64, o: i32) -> u64; }",
        "__sync_fetch_and_add(p, 1)",
        "_InterlockedExchangeAdd64(p, 1)",
        "core::arch::x86_64::cmpxchg16b(p, e, r, o, o)",
    ];
    for snippet in rust_bad {
        assert!(!scan_rust(snippet).is_empty(), "guard missed: {snippet}");
    }
    let c_bad = [
        "static inline long f(long *p) { return __atomic_fetch_add(p, 1, 5); }",
        "__sync_fetch_and_add(p, 1);",
        "atomic_fetch_add_explicit(p, 1, memory_order_seq_cst);",
        "atomic_compare_exchange_strong(p, &e, r);",
        "atomic_exchange(p, v);",
        "_Atomic long *a;",
        "__asm__ volatile(\"lock xaddq %0, %1\");",
        "asm(\"lock xadd\");",
    ];
    for snippet in c_bad {
        assert!(!scan_c(snippet).is_empty(), "guard missed (C): {snippet}");
    }
}

#[test]
fn guard_ignores_non_rmw_atomics_transport_calls_and_prose() {
    // The guard must not fire on: internal counter construction, atomic
    // loads/stores (not AMOs — wait/wait_until polls), the transport's
    // own AMO entry points, this crate's `atomic_*` API, non-atomic
    // swaps, and any mention inside comments/strings/char literals.
    let rust_ok = [
        "static FLAG: AtomicBool = AtomicBool::new(false);",
        "let v = unsafe { AtomicI32::from_ptr(ivar) }.load(Ordering::Acquire);",
        "FLAG.store(true, Ordering::Release);",
        "self.ep.atomic::<u64>(op, &operand, offset)",
        "self.ep.fetch_atomic::<u32>(op, &operand, &mut results, offset)",
        "self.ep.compare_atomic::<u64>(op, &e, &r, &mut out, offset)",
        "peer.endpoint.amo_fadd64(worker, operand, addr, &peer.rkey)",
        "crate::rma::atomic_fadd::<u64>(0, offset, 1)",
        "crate::rma::atomic_add_post::<u32>(pe, offset, 1)",
        "slots.swap(0, 1); std::mem::swap(&mut a, &mut b);",
        "// a.fetch_add(1, SeqCst) in a line comment",
        "/* outer /* nested a.fetch_add(1, SeqCst) */ still a comment */ let x = 1;",
        "/// docs: `AtomicU64::from_ptr(p).fetch_add(1, SeqCst)` and asm!(..)",
        "let s = \"x.fetch_add(1, SeqCst) asm!()\";",
        "let s = r#\"x.fetch_add(1, SeqCst) \"quoted\" __atomic_load\"#;",
        "let c = '\"'; let d = '\\''; fn f<'a>(x: &'a u8) -> &'a u8 { x }",
        "let fetch_added = 3; let compare_exchanged = fetch_added;",
    ];
    for snippet in rust_ok {
        let hits = scan_rust(snippet);
        assert!(hits.is_empty(), "false positive on `{snippet}`: {hits:?}");
    }
    let c_ok = [
        "void shmem_long_atomic_fetch_add(long *dest, long value, int pe);",
        "long shmem_long_fadd(long *target, long value, int pe);",
        "/* __atomic_fetch_add(p, 1, 5) in a comment */",
        "const char *s = \"_Atomic asm\";",
    ];
    for snippet in c_ok {
        let hits = scan_c(snippet);
        assert!(
            hits.is_empty(),
            "false positive (C) on `{snippet}`: {hits:?}"
        );
    }
}

#[test]
fn stripping_preserves_line_numbers() {
    let src = "/* a\n b */ x\n\"s\ns\"\nAtomicU64::from_ptr(p).fetch_add(1, SeqCst);\n";
    let hits = scan_rust(src);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].line, 5);
    assert_eq!(hits[0].what, ".fetch_add");
}
