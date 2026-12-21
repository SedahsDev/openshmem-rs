#!/usr/bin/env bash
# sos_tests_negative.sh — negative checks of tools/sos_tests.sh's refusal and
# verdict rules (#58). Each check runs sos_tests.sh on a deliberately broken
# input and asserts the exit status and the message that names the problem:
#
#   suite      unknown SOS_SUITE                        -> exit 2
#   tarball    archive with one byte appended            -> exit 2 (pinned sha256)
#   missing    table row deleted                         -> exit 2 (table != directory)
#   extra      table row for a file the directory lacks  -> exit 2 (table != directory)
#   filesha    one file's sha256 changed in the table    -> exit 2 (inspected sha256)
#   noreason   out-of-scope row without a reason         -> exit 2
#   badstage   expected-fail entry with an unknown stage -> exit 2
#   unknown    expected-fail entry naming no in-scope test -> exit 1
# for SOS_SUITE=multiple145 (#152), before anything is built:
#   multiple145-noomp      a cc whose -fopenmp does not define _OPENMP -> exit 2
#   multiple145-badstage   expected-fail entry with an unknown stage    -> exit 2
# and, for the unit suite only (they launch `hello` through oshrun, so they
# need the launcher environment and a built libopenshmem):
#   stale      expected-fail entry for a test that passes -> exit 1, STALE
#   unlisted   table rc changed so a passing run fails     -> exit 1, FAIL
#
# Every check runs for both suites (unit and spec-example) unless noted. Only
# copies are mutated, in $OUT (default $TMPDIR/oshmem-c-sos-negative); the
# committed table, lists and the cached archives are read, never written.
#
# Usage: openshmem-c/tools/sos_tests_negative.sh     (exit 0 = every check held)
# Environment: as for sos_tests.sh (OSHRUN_LAUNCHER, LD_LIBRARY_PATH,
# OSHMEM_LIBDIR, SOS_CACHE).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
sos=$here/tools/sos_tests.sh
out=${OUT:-${TMPDIR:-/tmp}/oshmem-c-sos-negative}
rm -rf "$out"
mkdir -p "$out"
fail=0

# expect <label> <want rc> <want grep -E pattern> <env assignments...>
expect() {
    local label=$1 want=$2 pat=$3 log
    shift 3
    log=$out/$label.log
    env "$@" OUT="$out/run-$label" "$sos" 2 > "$log" 2>&1 < /dev/null
    local rc=$?
    if [ "$rc" -eq "$want" ] && grep -q -E -- "$pat" "$log"; then
        printf 'ok   %-26s rc=%s  %s\n' "$label" "$rc" "$(grep -m1 -E -- "$pat" "$log")"
    else
        fail=1
        printf 'BAD  %-26s rc=%s (want %s and /%s/)  (%s)\n' "$label" "$rc" "$want" "$pat" "$log"
    fi
}

expect suite-unknown 2 "SOS_SUITE='bogus'" SOS_SUITE=bogus

# multiple145 (#152): two refusals that stop the run before anything is built
# or launched. A compiler whose -fopenmp does not define _OPENMP (here a cc
# wrapper that drops the flag) would build shmem_ctx single-threaded: exit 2.
# An expected-fail entry with an unknown stage: exit 2, as for the other
# suites (the list is the suite's own, spec/expected-fail-sos-multiple145.txt).
mkdir -p "$out/multiple145"
cat > "$out/multiple145/cc-noomp" << 'EOF'
#!/bin/sh
# Test-only cc wrapper: drop -fopenmp, keep every other argument.
for a in "$@"; do
    shift
    [ "$a" = -fopenmp ] || set -- "$@" "$a"
done
exec cc "$@"
EOF
chmod +x "$out/multiple145/cc-noomp"
expect multiple145-noomp 2 "does not define _OPENMP" SOS_SUITE=multiple145 OSHCC_CC="$out/multiple145/cc-noomp"
echo "web bogus reason" > "$out/multiple145/badstage.txt"
expect multiple145-badstage 2 "entry 'web' has stage 'bogus'" SOS_SUITE=multiple145 \
    EXPECTED_FAIL="$out/multiple145/badstage.txt"

for suite in unit spec-example; do
    if [ "$suite" = unit ]; then
        table=$here/tools/sos_tests.tsv tag=v1.3.5
    else
        table=$here/tools/sos_spec_example.tsv tag=v1.4.5
    fi
    tarball=${SOS_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/openshmem-rs/sos-$tag}/SOS-$tag.tar.gz
    if [ ! -f "$tarball" ]; then
        # Let sos_tests.sh download and verify it once (it refuses a bad one).
        SOS_SUITE=$suite OUT="$out/run-fetch-$suite" "$sos" 2 > "$out/fetch-$suite.log" 2>&1 < /dev/null
        [ -f "$tarball" ] || { echo "BAD  cannot obtain $tarball ($out/fetch-$suite.log)"; exit 1; }
    fi
    m=$out/$suite
    mkdir -p "$m"

    cp "$tarball" "$m/tarball.tar.gz" && printf 'x' >> "$m/tarball.tar.gz"
    expect "$suite-tarball" 2 "does not match the pinned" SOS_SUITE=$suite SOS_TARBALL="$m/tarball.tar.gz"

    # The first data row (any scope) is deleted; then a row is invented.
    first=$(grep -v -E '^(#|$)' "$table" | head -1 | cut -d' ' -f1)
    grep -v -E "^$first " "$table" > "$m/missing.tsv"
    expect "$suite-missing" 2 "does not list exactly the files" SOS_SUITE=$suite TABLE="$m/missing.tsv"
    { cat "$table"; echo "no_such_test.c $(printf '0%.0s' {1..64}) out invented row"; } > "$m/extra.tsv"
    expect "$suite-extra" 2 "does not list exactly the files" SOS_SUITE=$suite TABLE="$m/extra.tsv"

    # One file's sha256 changed (its first hex digit flipped).
    awk -v f="$first" '$1 == f { c = substr($2, 1, 1); $2 = (c == "0" ? "1" : "0") substr($2, 2) } { print }' \
        "$table" > "$m/filesha.tsv"
    expect "$suite-filesha" 2 "$first sha256 .* does not match the inspected" SOS_SUITE=$suite TABLE="$m/filesha.tsv"

    # An out-of-scope row loses its reason.
    oos=$(awk '!/^#/ && $3 == "out" { print $1; exit }' "$table")
    awk -v f="$oos" '$1 == f { $0 = $1 " " $2 " out" } { print }' "$table" > "$m/noreason.tsv"
    expect "$suite-noreason" 2 "out-of-scope row $oos gives no reason" SOS_SUITE=$suite TABLE="$m/noreason.tsv"

    echo "hello bogus reason" > "$m/badstage.txt"
    expect "$suite-badstage" 2 "entry 'hello' has stage 'bogus'" SOS_SUITE=$suite EXPECTED_FAIL="$m/badstage.txt"

    echo "no_such_test run reason" > "$m/unknown.txt"
    expect "$suite-unknown-entry" 1 "lists 'no_such_test', which is not an in-scope SOS $suite test" \
        SOS_SUITE=$suite EXPECTED_FAIL="$m/unknown.txt"
done

# Verdict rules on a real launch (unit suite, `hello` only).
echo "hello run listed only to prove the stale rule" > "$out/stale.txt"
expect unit-stale 1 "^STALE +hello" SOS_SUITE=unit ONLY=hello EXPECTED_FAIL="$out/stale.txt"
awk '$1 == "hello.c" { $5 = 7 } { print }' "$here/tools/sos_tests.tsv" > "$out/unlisted.tsv"
: > "$out/empty.txt"
expect unit-unlisted 1 "^FAIL +hello +<- run failure, not listed: np2: rc=0 want 7" \
    SOS_SUITE=unit ONLY=hello TABLE="$out/unlisted.tsv" EXPECTED_FAIL="$out/empty.txt"

[ "$fail" -eq 0 ] && echo "sos_tests_negative: OK" || echo "sos_tests_negative: FAIL"
exit "$fail"
