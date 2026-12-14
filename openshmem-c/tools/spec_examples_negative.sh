#!/usr/bin/env bash
# spec_examples_negative.sh — the v1.4 harness refuses a stale expected-fail
# entry and an unlisted failure (#129). Each check runs spec_examples.sh on a
# deliberately wrong list and asserts the exit status and the message.
#
#   planted pass   hello-openshmem listed as expected-fail, but it passes
#                  -> exit 1, a STALE line
#   missing xfail  shmem_atomic_add_example dropped from the list, and it
#                  fails to link (shmem_int_atomic_add is not exported)
#                  -> exit 1, an unlisted FAIL
#
# Both run with a planted EXPECTED_FAIL, which skips the
# spec_examples14_xfail.py --check (a planted list is not the derivation).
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

# An example that fails to link, with its line removed, must fail the run.
drop=$out/drop-xfail.txt
grep -v '^shmem_atomic_add_example ' "$here/spec/expected-fail-examples14.txt" > "$drop"
expect missing-xfail 1 "^FAIL +shmem_atomic_add_example +<- link failure, not listed" \
    ONLY=shmem_atomic_add_example EXPECTED_FAIL="$drop" OUT=$out/drop-xfail

[ "$fail" -eq 0 ] && echo "spec_examples_negative: OK" || echo "spec_examples_negative: FAIL"
exit "$fail"
