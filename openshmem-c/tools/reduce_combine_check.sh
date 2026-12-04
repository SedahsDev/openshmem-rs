#!/usr/bin/env bash
# reduce_combine_check.sh — check the C combine helper of the long double
# and complex reductions (src/reductions/combine.c, #84) against a C
# reference on the host architecture, without a launcher.
#
# Usage: openshmem-c/tools/reduce_combine_check.sh
#
# Compiles combine.c with the library's own flags (src/reductions/
# combine.flags, the file build.rs reads) and tools/reduce_combine_driver.c
# at -O0 and -O2 into $OUT (default $TMPDIR/oshmem-reduce-combine), and runs
# the driver. Needs only a C compiler — no Rust, UCX or PMIx — so it runs on
# any x86_64 (x87 80-bit long double) or aarch64 (IEEE binary128) Linux box,
# e.g. Spark, which has no PRRTE. Exit 0 when both builds pass.
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-reduce-combine}
cc=${CC:-cc}
mkdir -p "$out"

flags=()
while read -r flag; do
    case $flag in '' | '#'*) continue ;; esac
    flags+=("$flag")
done < "$here/src/reductions/combine.flags"
[ "${#flags[@]}" -gt 0 ] || { echo "no flags read from combine.flags" >&2; exit 1; }

fail=0
for opt in -O0 -O2; do
    "$cc" "${flags[@]}" "$opt" -c -o "$out/combine$opt.o" "$here/src/reductions/combine.c"
    "$cc" -std=c11 -ffp-contract=off -Wall -Wextra -Werror "$opt" -o "$out/check$opt" \
        "$here/tools/reduce_combine_driver.c" "$out/combine$opt.o" -lm
    if "$out/check$opt"; then
        echo "PASS $(uname -m) $opt"
    else
        echo "FAIL $(uname -m) $opt"
        fail=1
    fi
done
exit "$fail"
