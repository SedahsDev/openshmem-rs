#!/usr/bin/env bash
# spec_examples_negative.sh — the v1.4 harness refuses a stale expected-fail
# entry and an unlisted failure (#129). Each check runs spec_examples.sh on a
# deliberately wrong list and asserts the exit status and the message.
#
#   planted pass   hello-openshmem listed as expected-fail, but it passes
#                  -> exit 1, a STALE line
#   missing xfail  hello-openshmem's expected status planted as 7 in a table
#                  copy (no example fails to link any more), with an empty
#                  expected-fail list
#                  -> exit 1, an unlisted FAIL
#   funneled-defers-ctx  the default FUNNELED run DEFERs shmem_ctx (it
#                  requests MULTIPLE) and builds no object for it (#152)
#                  -> exit 0, a DEFER line, no shmem_ctx.o
#   multiple-noomp THREAD_LEVEL=MULTIPLE with a cc whose -fopenmp does not
#                  define _OPENMP -> exit 2 (#152)
#
# The first two run with a planted EXPECTED_FAIL, which skips the
# spec_examples14_xfail.py --check (a planted list is not the derivation);
# the #152 checks run the --check, so they need a built libopenshmem.
# SPEC_DIR must be a local clone that has tag v1.4 (nothing is fetched).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
# Own log dir: an ambient OUT belongs to whatever suite ran last.
unset OUT
out=${TMPDIR:-/tmp}/oshmem-c-spec-examples-negative
mkdir -p "$out"
fail=0

expect() { # <name> <want-rc> <pattern> [env...]
    local name=$1 want=$2 pattern=$3
    shift 3
    local log=$out/$name.log
    # Capture the status directly. `if ! cmd; then got=$?` records the
    # inverted status (0), which hid both of these failures.
    env "$@" SPEC_VERSION=1.4 "$here/tools/spec_examples.sh" 2 > "$log" 2>&1
    local got=$?
    if [ "$got" -ne "$want" ] || ! grep -qE "$pattern" "$log"; then
        echo "BAD  $name: exit $got (want $want), pattern /$pattern/ ($log)"
        fail=1
    else
        echo "ok   $name: exit $got, /$pattern/"
    fi
}

# A passing example planted in the expected-fail list must fail the run.
plant=$out/plant-pass.txt
printf 'hello-openshmem compile shmem_init planted: this example passes\n' > "$plant"
expect planted-pass 1 "^STALE +hello-openshmem" \
    ONLY=hello-openshmem EXPECTED_FAIL="$plant" OUT=$out/plant-pass

# An unlisted failure must fail the run. Since every v1.4 routine is
# exported (#146/#147) no example fails to link any more, so the failure is
# planted in a table copy: hello-openshmem's expected status becomes 7.
awk '$1 == "hello-openshmem.c" { $4 = 7 } { print }' "$here/tools/spec_examples14.tsv" > "$out/unlisted.tsv"
: > "$out/empty-xfail.txt"
expect missing-xfail 1 "^FAIL +hello-openshmem +<- run failure, not listed: np2: rc=0 want 7" \
    ONLY=hello-openshmem TABLE="$out/unlisted.tsv" EXPECTED_FAIL="$out/empty-xfail.txt" OUT=$out/drop-xfail

# #152: the default (FUNNELED) run must not build shmem_ctx.c, which
# requests SHMEM_THREAD_MULTIPLE: it is DEFERred and no object is made.
expect funneled-defers-ctx 0 "^DEFER +shmem_ctx +requests SHMEM_THREAD_MULTIPLE" \
    ONLY=shmem_ctx OUT=$out/funneled-defer THREAD_LEVEL=FUNNELED
if [ -e "$out/funneled-defer/obj/shmem_ctx.o" ] || [ -e "$out/funneled-defer/bin/shmem_ctx" ]; then
    echo "BAD  funneled-defers-ctx: the FUNNELED run built shmem_ctx"
    fail=1
else
    echo "ok   funneled-defers-ctx: no shmem_ctx object or binary"
fi

# #152: under THREAD_LEVEL=MULTIPLE shmem_ctx.c (an OpenMP program) is built
# with -fopenmp; a compiler whose -fopenmp does not define _OPENMP (a cc
# wrapper that drops the flag) would build it single-threaded: exit 2.
cat > "$out/cc-noomp" << 'EOF'
#!/bin/sh
# Test-only cc wrapper: drop -fopenmp, keep every other argument.
for a in "$@"; do
    shift
    [ "$a" = -fopenmp ] || set -- "$@" "$a"
done
exec cc "$@"
EOF
chmod +x "$out/cc-noomp"
expect multiple-noomp 2 "does not define _OPENMP; shmem_ctx would run single-threaded" \
    ONLY=shmem_ctx THREAD_LEVEL=MULTIPLE OSHCC_CC="$out/cc-noomp" OUT=$out/multiple-noomp

[ "$fail" -eq 0 ] && echo "spec_examples_negative: OK" || echo "spec_examples_negative: FAIL"
exit "$fail"
