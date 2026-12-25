//! Regression guard for decision #72: every AMO, self-targeted ones
//! included, goes through the transport.
//!
//! §Execution Model (Atomicity Guarantees) gives exclusivity only among
//! OpenSHMEM AMOs in ONE atomic domain. A CPU read-modify-write on the
//! local symmetric copy (a self-targeted "fast path") is not atomic with
//! a NIC atomic on the same word, so the crate never issues a CPU
//! read-modify-write for an AMO itself (the transport may implement one
//! as a CPU atomic; every AMO then shares that path) — see the
//! `crate::rma` module docs ("One atomic domain").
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
//!   `compare_and_swap`) reached as `.name` or `::name` (method call,
//!   UFCS call or fn pointer), unless an [`ALLOWLIST`] needle of an
//!   internal counter (none of which lives in symmetric memory) covers
//!   that very call;
//! * `swap`, which slices, `Cell` and `mem::swap` share, when reached as
//!   `.swap`/`::swap` and any of: its arguments name an `Ordering`
//!   (`SeqCst`, `Ordering::AcqRel`, ...); its path runs through an
//!   `Atomic*` type (`AtomicU64::swap`, `<AtomicI64>::swap`, with or
//!   without arguments); or it is a two-argument `.swap` whose second
//!   argument is not an integer literal (an order held in a variable,
//!   field or call — a slice swap with a non-literal second index is
//!   flagged too and needs an allowlist entry);
//! * raw atomic primitives with no allowlist at all: `intrinsics::atomic_*`,
//!   inline assembly (`asm!`/`global_asm!`/`naked_asm!`/`llvm_asm!`),
//!   `__atomic_*`/`__sync_*` builtins, `_Interlocked*`, `cmpxchg*`; and in
//!   C sources/headers additionally `atomic_fetch_*`, `atomic_exchange*`,
//!   `atomic_compare_exchange*`, `_Atomic`, `asm`/`__asm__`. The one
//!   exception is `naked_asm!` in an [`ASM_ALLOWLIST`] file (C calling-
//!   convention shims that no Rust type can express, e.g. by-value
//!   `long double`): every template string of every asm macro in such a
//!   file is audited instead, and an atomic or locked instruction mnemonic
//!   ([`ATOMIC_MNEMONICS`]) fails the guard.
//!
//! A CPU-atomic self AMO written with the std `Atomic*` RMW API, a C11/GCC
//! atomic builtin, a path-qualified intrinsic or inline assembly trips
//! the lint (or needs an allowlist line a reviewer sees). The lint is a
//! lexical pattern match, not name resolution, so it is not a complete
//! choke point; the shapes below are KNOWN misses, pinned by
//! `known_residual_misses_stay_documented` so closing one forces this
//! list to be updated.
//!
//! ## Known residual misses (shapes the lexer cannot see)
//!
//! * An intrinsic reached through a glob or grouped import
//!   (`use core::intrinsics::*;` or `use core::intrinsics::{atomic_xadd_seqcst};`
//!   then a bare `atomic_xadd_seqcst(..)`); only a direct
//!   `intrinsics::atomic_*` path segment is flagged. The atomic
//!   intrinsics are unstable (`#![feature(core_intrinsics)]`), so this
//!   also needs a feature gate in the crate root.
//! * A method name passed to a macro (`m!(fetch_add)` expanding to
//!   `atom.$a(..)`): the RMW name never follows `.`/`::` in the source.
//! * An `Atomic*` type reached through an alias or renamed import
//!   (`type A = AtomicU64; A::swap(&a, v, o)`, `use AtomicU64 as A`):
//!   the `Atomic` path test sees only `A`. (`A::fetch_add` is still
//!   flagged — only `swap` depends on the type name.)
//! * A call into a dependency that performs the RMW internally (a free
//!   function whose name is none of the above).
//!
//! ## What it does NOT check
//!
//! * Atomic **loads/stores** — a wait/wait_until poll's acquire load of
//!   a local symmetric variable is not an AMO. The 1.3 `shmem_*_fetch` /
//!   `shmem_*_set` AMOs are not loads/stores either: the C shim issues
//!   them through the transport (a fetch-add of 0 and a swap,
//!   `openshmem-c/src/amo.rs`, #73); a self-targeted one implemented as a
//!   plain local load or store would be the non-atomic bypass below.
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
/// root, needle, why)`; the needle blesses a hit only where one of its
/// occurrences on the stripped line covers that hit's method name. Every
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
        "src/coll.rs",
        "self.0.swap(",
        "process-private collective entry gate (#189)",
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
        "src/init.rs",
        "TERMINATING.swap(",
        "process-private exit-once latch (global-exit termination, #114)",
    ),
    (
        "src/coll.rs",
        "state.seq.fetch_add(",
        "process-private collective sequence counter",
    ),
    (
        "src/transport/state.rs",
        "self.fetch_add(1, Ordering::Release);",
        "Shareable context bookkeeping count (process-private AtomicU64: posted/completed/released \
         ops; never instantiated on the FUNNELED path)",
    ),
    (
        "src/transport/state.rs",
        "match self.compare_exchange_weak(count, next, Ordering::Release, Ordering::Relaxed) {",
        "Shareable context bookkeeping count retirement, saturating (process-private AtomicU64)",
    ),
];

/// Files whose `naked_asm!` uses are allowed, `(path, why)`: C ABI shims,
/// not AMOs. Only `naked_asm!` is exempt (an `asm!`/`global_asm!` in the
/// same file is still a violation), every asm template in the file is
/// audited for [`ATOMIC_MNEMONICS`], and every entry must still match a
/// `naked_asm!` hit (stale entries fail the guard).
const ASM_ALLOWLIST: &[(&str, &str)] = &[(
    "openshmem-c/src/rma/longdouble_abi.rs",
    "by-value long double C ABI shims of shmem_longdouble_p/_g and shmem_ctx_longdouble_p/_g \
     (no Rust type has that ABI); they only move the value between its ABI location and the \
     shim's own frame",
)];

/// Atomic / locked instruction mnemonics (x86_64 and AArch64, lowercase),
/// matched as a PREFIX of every word of an allowlisted asm template
/// (`cas` covers `casal`/`casp`, `ldadd` covers `ldaddal`, ...).
const ATOMIC_MNEMONICS: &[&str] = &[
    // x86_64: the lock prefix and the implicitly locked / RMW forms.
    "lock", "xchg", "cmpxchg", "xadd", // AArch64: exclusives and LSE atomics.
    "ldxr", "ldaxr", "stxr", "stlxr", "ldxp", "ldaxp", "stxp", "stlxp", "cas", "swp", "ldadd",
    "ldclr", "ldeor", "ldset", "ldsmax", "ldsmin", "ldumax", "ldumin", "stadd", "stclr", "steor",
    "stset", "stsmax", "stsmin", "stumax", "stumin",
];

/// CPU atomic read-modify-write method names (Rust `Atomic*` API).
/// `swap` is handled separately (slice, `Cell` and `mem::swap` share the
/// name; see `scan_rust`).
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
    /// The stripped source line, trimmed (for messages).
    text: String,
    /// The stripped source line, untrimmed — what allowlist needles match.
    raw: String,
    /// Char span of the matched identifier within `raw`: an allowlist
    /// needle blesses a hit only if one occurrence of the needle covers
    /// this span, so a second RMW on an allowlisted line is not blessed.
    span: (usize, usize),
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

/// How the identifier starting at char `start` of `chars` is reached:
/// `Some('.')` as a method/field (`.name`), `Some(':')` as a path segment
/// (`::name`), `None` otherwise (whitespace allowed before the name).
fn member_kind(chars: &[char], start: usize) -> Option<char> {
    let mut j = start;
    while j > 0 && chars[j - 1].is_whitespace() {
        j -= 1;
    }
    if j > 0 && chars[j - 1] == '.' {
        Some('.')
    } else if j > 1 && chars[j - 1] == ':' && chars[j - 2] == ':' {
        Some(':')
    } else {
        None
    }
}

/// The identifiers of the path in front of the `::name` whose name
/// starts at char `start` of `chars` (may span lines): `a::B::name`
/// gives `[B, a]`, `<A as T>::name` gives `[A, as, T]`.
fn path_before(chars: &[char], start: usize) -> Vec<String> {
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let skip_ws = |mut j: usize| {
        while j > 0 && chars[j - 1].is_whitespace() {
            j -= 1;
        }
        j
    };
    let mut segments = Vec::new();
    let mut j = skip_ws(start);
    while j > 1 && chars[j - 1] == ':' && chars[j - 2] == ':' {
        j = skip_ws(j - 2);
        if j > 0 && chars[j - 1] == '>' {
            // Qualified path `<...>`: take every identifier inside.
            let close = j - 1;
            let mut depth = 0usize;
            let mut k = close + 1;
            while k > 0 {
                k -= 1;
                match chars[k] {
                    '>' => depth += 1,
                    '<' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let inner: String = chars[k + 1..close].iter().collect();
            segments.extend(identifiers(&inner).into_iter().map(|(_, word)| word));
            j = skip_ws(k);
        } else {
            let end = j;
            while j > 0 && is_ident(chars[j - 1]) {
                j -= 1;
            }
            if j == end {
                break;
            }
            segments.push(chars[j..end].iter().collect());
            j = skip_ws(j);
        }
    }
    segments
}

/// Top-level comma-separated arguments of a `call_args` text (which
/// starts with the opening `(`), trimmed, trailing empty one dropped.
fn split_args(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut current = String::new();
    for c in args.chars().skip(1) {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(current.trim().to_owned());
                current.clear();
                continue;
            }
            _ => {}
        }
        current.push(c);
    }
    if !current.trim().is_empty() {
        out.push(current.trim().to_owned());
    }
    out
}

/// Whether `arg` is an integer literal (`1`, `0usize`, `1_000`).
fn is_int_literal(arg: &str) -> bool {
    arg.starts_with(|c: char| c.is_ascii_digit())
        && arg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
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
        for (start, ident) in identifiers(line) {
            let end = start + ident.chars().count();
            let push = |hits: &mut Vec<Hit>, what: String| {
                hits.push(Hit {
                    line: index + 1,
                    what,
                    text: line.trim().to_owned(),
                    raw: line.to_owned(),
                    span: (start, end),
                });
            };
            let member = member_kind(&chars, start);
            if member.is_some() && RMW_METHODS.contains(&ident.as_str()) {
                push(&mut hits, format!(".{ident}"));
            } else if member.is_some() && ident == "swap" {
                // Atomic `swap(val, order)` vs slice `swap(i, j)`, `Cell`/
                // `RefCell` `swap(&other)` and `mem::swap(a, b)`. Flag:
                // * any `swap` whose arguments name an `Ordering`;
                // * `::swap` on a path through an `Atomic*` type (UFCS
                //   call or fn pointer, with or without arguments);
                // * a two-argument `.swap` whose second argument is not an
                //   integer literal — an atomic's order may sit in a
                //   variable/field/call; a slice swap with a non-literal
                //   second index is flagged too (allowlist it).
                let args = call_args(&all, line_start + end);
                let ordered = args.as_deref().is_some_and(|args| {
                    identifiers(args)
                        .iter()
                        .any(|(_, word)| ORDERING_WORDS.contains(&word.as_str()))
                });
                let atomic_path = member == Some(':')
                    && path_before(&all, line_start + start)
                        .iter()
                        .any(|segment| segment.starts_with("Atomic"));
                let order_arg = member == Some('.')
                    && args.as_deref().is_some_and(|args| {
                        let args = split_args(args);
                        args.len() == 2 && !is_int_literal(&args[1])
                    });
                if ordered {
                    push(&mut hits, "swap(.., Ordering)".to_owned());
                } else if atomic_path {
                    push(&mut hits, "Atomic*::swap".to_owned());
                } else if order_arg {
                    push(&mut hits, ".swap(_, <non-literal>)".to_owned());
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
        for (start, ident) in identifiers(line) {
            if C_RAW_PREFIXES.iter().any(|p| ident.starts_with(p))
                || C_RAW_WORDS.contains(&ident.as_str())
            {
                let end = start + ident.chars().count();
                hits.push(Hit {
                    line: index + 1,
                    what: ident,
                    text: line.trim().to_owned(),
                    raw: line.to_owned(),
                    span: (start, end),
                });
            }
        }
    }
    hits
}

/// The string-literal contents of every asm-macro invocation
/// (`asm!`/`global_asm!`/`naked_asm!`/`llvm_asm!`) in a Rust source, with
/// the 1-based line each literal starts on. Comments inside the argument
/// list are skipped; operands outside literals (`sym f`, `in(reg) x`) are
/// not templates.
fn asm_templates(src: &str) -> Vec<(usize, String)> {
    let raw: Vec<char> = src.chars().collect();
    let stripped: Vec<char> = strip(src, true).chars().collect();
    // `strip` maps every char to exactly one char (blanks keep positions).
    assert_eq!(raw.len(), stripped.len(), "strip changed the char count");
    let line_of = |at: usize| raw[..at].iter().filter(|&&c| c == '\n').count() + 1;
    let stripped_text: String = stripped.iter().collect();
    let mut templates = Vec::new();
    let mut offset = 0usize;
    for line in stripped_text.split('\n') {
        let chars: Vec<char> = line.chars().collect();
        for (start, ident) in identifiers(line) {
            if !ASM_MACROS.contains(&ident.as_str()) {
                continue;
            }
            let mut j = start + ident.chars().count();
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if chars.get(j) != Some(&'!') {
                continue;
            }
            // The `(...)` after `!`, matched on the stripped text (so a
            // parenthesis inside a template cannot end it).
            let Some(args) = call_args(&stripped, offset + j + 1) else {
                continue;
            };
            let open = offset
                + j
                + 1
                + stripped[offset + j + 1..]
                    .iter()
                    .position(|&c| c == '(')
                    .expect("call_args found a parenthesis");
            let close = open + args.chars().count();
            let mut i = open;
            while i < close {
                if raw[i] == '/' && raw.get(i + 1) == Some(&'/') {
                    while i < close && raw[i] != '\n' {
                        i += 1;
                    }
                } else if raw[i] == '/' && raw.get(i + 1) == Some(&'*') {
                    while i + 1 < close && !(raw[i] == '*' && raw[i + 1] == '/') {
                        i += 1;
                    }
                    i += 2;
                } else if raw[i] == '"' {
                    let first = i;
                    let mut text = String::new();
                    i += 1;
                    while i < close && raw[i] != '"' {
                        if raw[i] == '\\' {
                            i += 1;
                        }
                        if let Some(&c) = raw.get(i) {
                            text.push(c);
                        }
                        i += 1;
                    }
                    i += 1;
                    templates.push((line_of(first), text));
                } else {
                    i += 1;
                }
            }
        }
        offset += chars.len() + 1;
    }
    templates
}

/// `(line, word)` for every word of an asm template in `src` that starts
/// with an [`ATOMIC_MNEMONICS`] entry (case-insensitive).
fn atomic_mnemonics_in_asm(src: &str) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    for (line, template) in asm_templates(src) {
        for (_, word) in identifiers(&template) {
            let lower = word.to_ascii_lowercase();
            if ATOMIC_MNEMONICS.iter().any(|m| lower.starts_with(m)) {
                found.push((line, word));
            }
        }
    }
    found
}

/// Split off the `naked_asm!` hits in [`ASM_ALLOWLIST`] files (audited by
/// [`atomic_mnemonics_in_asm`] instead); every other hit stays for the
/// RMW allowlist. Returns `(remaining hits, per-entry used)`.
fn take_allowlisted_asm(
    hits: Vec<(String, Hit)>,
    allowlist: &[(&str, &str)],
) -> (Vec<(String, Hit)>, Vec<bool>) {
    let mut used = vec![false; allowlist.len()];
    let mut remaining = Vec::new();
    for (path, hit) in hits {
        let entry = allowlist.iter().position(|(file, _)| *file == path);
        match entry {
            Some(index) if hit.what == "naked_asm!" => used[index] = true,
            _ => remaining.push((path, hit)),
        }
    }
    (remaining, used)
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

/// Whether an occurrence of `needle` in the hit's line covers the hit's
/// own identifier span (not merely appears somewhere on the line).
fn needle_covers(hit: &Hit, needle: &str) -> bool {
    let line: Vec<char> = hit.raw.chars().collect();
    let needle: Vec<char> = needle.chars().collect();
    let (start, end) = hit.span;
    (0..=line.len().saturating_sub(needle.len()))
        .any(|at| line[at..].starts_with(&needle) && at <= start && end <= at + needle.len())
}

/// Split `hits` into violations (formatted) and, per `allowlist` entry,
/// whether it blessed at least one hit.
fn check_allowlist(
    hits: &[(String, Hit)],
    allowlist: &[(&str, &str, &str)],
) -> (Vec<String>, Vec<bool>) {
    let mut violations = Vec::new();
    let mut used = vec![false; allowlist.len()];
    for (path, hit) in hits {
        let allowed = allowlist
            .iter()
            .position(|(file, needle, _)| file == path && needle_covers(hit, needle));
        match allowed {
            Some(index) => used[index] = true,
            None => violations.push(format!(
                "  {path}:{}: `{}` in `{}`",
                hit.line, hit.what, hit.text
            )),
        }
    }
    (violations, used)
}

/// The source files of the crate whose root module is `root_rel`
/// (relative to the repo root), derived from its module tree the way the
/// compiler finds them: every out-of-line `mod name;` declaration (with
/// any visibility and attributes, `#[cfg(..)]`-gated ones included) in a
/// file maps to `name.rs` or `name/mod.rs` next to a `lib.rs`/`mod.rs`,
/// or inside the declaring file's own directory otherwise. Inline
/// `mod name { .. }` blocks have no file of their own. Independent of the
/// directory walk [`scan_library`] does, so it can tell when that walk
/// misses a module.
fn module_files(root_rel: &str) -> Vec<String> {
    let root = repo_root();
    let mut out = Vec::new();
    let mut pending = vec![PathBuf::from(root_rel)];
    while let Some(file) = pending.pop() {
        let src = std::fs::read_to_string(root.join(&file))
            .unwrap_or_else(|error| panic!("amo_guard: cannot read {}: {error}", file.display()));
        let parent = file.parent().expect("a module file has a parent dir");
        let stem = file
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("");
        let child_dir = if matches!(stem, "lib" | "mod" | "main") {
            parent.to_path_buf()
        } else {
            parent.join(stem)
        };
        for line in src.lines() {
            // Strip a leading `#[..]` attribute and a visibility, then
            // require exactly `mod <ident>;`.
            let mut rest = line.trim();
            while rest.starts_with("#[") {
                match rest.find(']') {
                    Some(end) => rest = rest[end + 1..].trim_start(),
                    None => break,
                }
            }
            if let Some(after) = rest.strip_prefix("pub") {
                rest = match after.trim_start().strip_prefix('(') {
                    Some(scope) => scope.split_once(')').map_or("", |(_, r)| r).trim_start(),
                    None => after.trim_start(),
                };
            }
            let Some(decl) = rest.strip_prefix("mod ") else {
                continue;
            };
            let Some(name) = decl.trim().strip_suffix(';') else {
                continue;
            };
            let name = name.trim();
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                continue;
            }
            let flat = child_dir.join(format!("{name}.rs"));
            let nested = child_dir.join(name).join("mod.rs");
            let found = if root.join(&flat).is_file() {
                flat
            } else if root.join(&nested).is_file() {
                nested
            } else {
                panic!(
                    "amo_guard: {} declares `mod {name};` but neither {} nor {} exists",
                    file.display(),
                    flat.display(),
                    nested.display()
                );
            };
            pending.push(found);
        }
        out.push(file.to_string_lossy().replace('\\', "/"));
    }
    out.sort();
    out
}

#[test]
fn module_files_follows_the_module_tree() {
    let core = module_files("src/lib.rs");
    let c_api = module_files("openshmem-c/src/lib.rs");
    // Files at each kind of position: a crate root, a flat module, a
    // `mod.rs` directory module and its children, a cfg-gated module, and
    // a child of a non-mod.rs file (openshmem-c's rma.rs -> rma/nbi.rs).
    for expected in [
        "src/lib.rs",
        "src/rma.rs",
        "src/transport/mod.rs",
        "src/transport/ucx.rs",
        "src/transport/libfabric.rs",
        "src/progress.rs",
        "src/amo_guard.rs",
    ] {
        assert!(
            core.iter().any(|f| f == expected),
            "{expected} not in {core:?}"
        );
    }
    for expected in [
        "openshmem-c/src/lib.rs",
        "openshmem-c/src/rma.rs",
        "openshmem-c/src/rma/nbi.rs",
        "openshmem-c/src/rma/longdouble_abi.rs",
        "openshmem-c/src/reductions/extended.rs",
    ] {
        assert!(
            c_api.iter().any(|f| f == expected),
            "{expected} not in {c_api:?}"
        );
    }
}

#[test]
fn no_cpu_atomic_rmw_on_symmetric_memory_outside_the_allowlist() {
    let (hits, scanned) = scan_library();

    // Not vacuous: every file of both crates' module trees, the shipped
    // header and the cc-built C helper were actually read (a wrong root,
    // glob or extension filter would otherwise pass). The list is derived
    // from the module declarations, so a new module is covered without
    // editing this test.
    let mut required = module_files("src/lib.rs");
    required.extend(module_files("openshmem-c/src/lib.rs"));
    required.push("openshmem-c/include/shmem.h".to_owned());
    required.push("openshmem-c/src/reductions/combine.c".to_owned());
    for required in &required {
        assert!(
            scanned.iter().any(|path| path == required),
            "amo_guard did not scan {required} (scanned {} files)",
            scanned.len()
        );
    }

    let (hits, asm_used) = take_allowlisted_asm(hits, ASM_ALLOWLIST);
    let (mut violations, used) = check_allowlist(&hits, ALLOWLIST);
    for (file, _) in ASM_ALLOWLIST {
        let src = std::fs::read_to_string(repo_root().join(file))
            .unwrap_or_else(|error| panic!("amo_guard: cannot read {file}: {error}"));
        for (line, word) in atomic_mnemonics_in_asm(&src) {
            violations.push(format!(
                "  {file}:{line}: atomic instruction `{word}` in an allowlisted asm template"
            ));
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
    let stale_asm: Vec<_> = ASM_ALLOWLIST
        .iter()
        .zip(&asm_used)
        .filter(|(_, used)| !**used)
        .map(|((file, _), _)| format!("  {file}"))
        .collect();
    assert!(
        stale_asm.is_empty(),
        "amo_guard::ASM_ALLOWLIST entries have no naked_asm! (remove them):\n{}",
        stale_asm.join("\n")
    );
}

#[test]
fn asm_allowlist_audits_templates_and_exempts_only_naked_asm() {
    // Atomic / locked instructions in a template are found, whatever the
    // macro, on the line of their literal; comments are not templates.
    let bad = [
        (
            "core::arch::naked_asm!(\"lock xadd [rdi], rax\", \"ret\")",
            "lock",
        ),
        (
            "naked_asm!(\n    \"mov rax, 1\",\n    \"xchg [rdi], rax\",\n)",
            "xchg",
        ),
        ("naked_asm!(\"cmpxchg16b [rdi]\")", "cmpxchg16b"),
        ("naked_asm!(\"ldaddal x1, x0, [x2]\")", "ldaddal"),
        (
            "naked_asm!(\"1: ldaxr x0, [x1]\", \"stlxr w2, x0, [x1]\")",
            "ldaxr",
        ),
        ("naked_asm!(\"casal x0, x1, [x2]\")", "casal"),
        ("asm!(\"swpal x0, x1, [x2]\", options(nostack))", "swpal"),
    ];
    for (src, word) in bad {
        let found = atomic_mnemonics_in_asm(src);
        assert!(
            found.iter().any(|(_, w)| w == word),
            "missed `{word}` in `{src}`: {found:?}"
        );
    }
    let multi = "naked_asm!(\n    \"mov rax, 1\",\n    \"lock inc qword ptr [rdi]\",\n)";
    assert_eq!(atomic_mnemonics_in_asm(multi)[0].0, 3);
    let ok = "naked_asm!(\n    // lock xchg cas in a comment\n    \"lea rdx, [rsp + 8]\",\n    \
              \"jmp {f}\",\n    f = sym super::f,\n)";
    assert!(atomic_mnemonics_in_asm(ok).is_empty());
    // The shipped shims hold no atomic instruction.
    let shims = include_str!("../openshmem-c/src/rma/longdouble_abi.rs");
    assert_eq!(atomic_mnemonics_in_asm(shims), []);
    assert!(
        asm_templates(shims).len() >= 4,
        "the shim templates were not found"
    );

    // Only `naked_asm!` in a listed file is exempt.
    const LIST: &[(&str, &str)] = &[("src/x.rs", "test")];
    let hits = |path: &str, src: &str| -> Vec<(String, Hit)> {
        scan_rust(src)
            .into_iter()
            .map(|hit| (path.to_owned(), hit))
            .collect()
    };
    let (rest, used) = take_allowlisted_asm(hits("src/x.rs", "naked_asm!(\"ret\")"), LIST);
    assert!(rest.is_empty());
    assert_eq!(used, [true]);
    let (rest, used) =
        take_allowlisted_asm(hits("src/x.rs", "asm!(\"nop\"); global_asm!(\"\")"), LIST);
    assert_eq!(rest.len(), 2, "{rest:?}");
    assert_eq!(used, [false]);
    let (rest, _) = take_allowlisted_asm(hits("src/y.rs", "naked_asm!(\"ret\")"), LIST);
    assert_eq!(rest.len(), 1);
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
        // `swap` with an Ordering held in a variable / field / call, and
        // `swap` named as a path on an `Atomic*` type (fn pointer, UFCS).
        "let o = Ordering::SeqCst;\nunsafe { AtomicU64::from_ptr(p).swap(1, o) };",
        "atom.swap(v, self.order)",
        "atom.swap(v, order())",
        "let f = AtomicU64::swap;\nf(atom, v, o);",
        "AtomicU32::swap(&*p.cast::<AtomicU32>(), v, o)",
        "core::sync::atomic::AtomicPtr::swap(&a, q, o)",
        "<AtomicI64>::swap(&a, v, o)",
        "core::intrinsics::atomic_xadd_seqcst(p, 1)",
        "std::intrinsics::atomic_cxchg_seqcst_seqcst(p, e, r)",
        "asm!(\"lock xadd [{p}], {v}\", p = in(reg) p, v = inout(reg) v)",
        "core::arch::global_asm!(\"\")",
        "unsafe extern \"C\" { fn __atomic_fetch_add_8(p: *mut u64, v: u64, o: i32) -> u64; }",
        "__sync_fetch_and_add(p, 1)",
        "_InterlockedExchangeAdd64(p, 1)",
        "core::arch::x86_64::cmpxchg16b(p, e, r, o, o)",
    ];
    let missed: Vec<_> = rust_bad
        .iter()
        .filter(|snippet| scan_rust(snippet).is_empty())
        .collect();
    assert!(missed.is_empty(), "guard missed: {missed:#?}");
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
        "core::mem::swap(x, y); mem::swap(&mut a, &mut b); swap(&mut a, &mut b);",
        "cell.swap(&other); ring.swap(3, 7);",
        "let f = std::mem::swap::<u64>;",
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

#[test]
fn allowlist_blesses_only_the_rmw_its_needle_names() {
    const LIST: &[(&str, &str, &str)] = &[("src/x.rs", "self.count.fetch_add(", "test")];
    let scan = |src: &str| -> Vec<(String, Hit)> {
        scan_rust(src)
            .into_iter()
            .map(|hit| ("src/x.rs".to_owned(), hit))
            .collect()
    };
    // The allowlisted counter alone: blessed, entry used.
    let (violations, used) = check_allowlist(&scan("self.count.fetch_add(1, Relaxed);"), LIST);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(used, [true]);
    // A second RMW on the SAME line as the allowlisted counter is not
    // blessed by it.
    let (violations, _) = check_allowlist(
        &scan("self.count.fetch_add(1, Relaxed); local.fetch_or(m, SeqCst);"),
        LIST,
    );
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert!(violations[0].contains(".fetch_or"), "{violations:?}");
    // Same counter name, different method: not blessed either.
    let (violations, used) = check_allowlist(&scan("self.count.fetch_xor(1, Relaxed);"), LIST);
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(used, [false]);
}

#[test]
fn known_residual_misses_stay_documented() {
    // The module docs list these as shapes the lexical lint does NOT
    // flag. If one starts being flagged, update "Known residual misses".
    let residual = [
        "use core::intrinsics::*;\nunsafe { atomic_xadd_seqcst(p, 1) }",
        "use core::intrinsics::{atomic_xadd_seqcst};\nunsafe { atomic_xadd_seqcst(p, 1) }",
        "macro_rules! m { ($a:ident) => { atom.$a(1, o) }; }\nm!(fetch_add);",
        "type A = AtomicU64;\nA::swap(&a, v, o);",
        "use std::sync::atomic::AtomicU64 as A;\nA::swap(&a, v, o);",
    ];
    for snippet in residual {
        let hits = scan_rust(snippet);
        assert!(
            hits.is_empty(),
            "now flagged — update the module's residual-miss list: `{snippet}`: {hits:?}"
        );
    }
    // ... and the module docs must still list every one of them, so deleting
    // the "Known residual misses" bullets turns this test red too.
    let docs: String = include_str!("amo_guard.rs")
        .lines()
        .take_while(|line| line.starts_with("//!"))
        .collect::<Vec<_>>()
        .join("\n");
    let section = docs
        .split("## Known residual misses")
        .nth(1)
        .expect("module docs lost the \"Known residual misses\" section");
    for documented in [
        "use core::intrinsics::*;",
        "use core::intrinsics::{atomic_xadd_seqcst};",
        "m!(fetch_add)",
        "type A = AtomicU64;",
        "use AtomicU64 as A",
        "dependency that performs the RMW",
    ] {
        assert!(
            section.contains(documented),
            "\"Known residual misses\" no longer documents `{documented}`"
        );
    }
}
