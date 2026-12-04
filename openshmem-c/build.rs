//! Build script: compiles the C combine helper of the `long double` and
//! complex reductions (#84, `src/reductions/combine.c`) into a static
//! library linked into libopenshmem. The compiler flags come from
//! `src/reductions/combine.flags`, which `tools/reduce_combine_check.sh`
//! reads too. The cc crate adds its own target/opt-level flags and honors
//! `CC` / `CFLAGS`; a `CFLAGS` that enables `-ffast-math` changes the
//! documented max/min, sum and complex-product semantics.

use std::fs;

const DIR: &str = "src/reductions";

fn main() {
    let flags_file = format!("{DIR}/combine.flags");
    let source = format!("{DIR}/combine.c");
    println!("cargo:rerun-if-changed={flags_file}");
    println!("cargo:rerun-if-changed={source}");
    let flags = fs::read_to_string(&flags_file)
        .unwrap_or_else(|error| panic!("reading {flags_file}: {error}"));
    let mut build = cc::Build::new();
    build.file(&source);
    for flag in flags
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        build.flag(flag);
    }
    build.compile("openshmem_rs_combine");
}
