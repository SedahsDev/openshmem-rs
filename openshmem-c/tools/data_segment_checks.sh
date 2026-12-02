#!/usr/bin/env bash
# data_segment_checks.sh — the failure contracts of static/global symmetric
# data (#69), with tests-c/data_segment_checks.c:
#
#   control   same executable on 2 PEs (MPMD form)       -> rc 0, both "init ok"
#   mismatch  executables whose data segments differ in   -> rc != 0, the
#             size, one PE each (MPMD)                       bootstrap's size
#                                                            diagnostic, no "init ok"
#   stack     shmem_putmem to a stack address (np 2)      -> rc 1, the resolver's
#                                                            "not a symmetric data
#                                                            object" diagnostic
#
# Environment: OSHRUN_LAUNCHER / LD_LIBRARY_PATH as for dvm_smoke.sh;
# OSHMEM_LIBDIR selects the library oshcc links (unset = workspace target).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-data-segment-checks}
mkdir -p "$out"
src="$here/tests-c/data_segment_checks.c"
cc_flags=(-std=c11 -Wall -Wextra -Werror -O2)
"$here/bin/oshcc" "${cc_flags[@]}" -o "$out/same" "$src" || { echo "BUILD FAIL same"; exit 1; }
"$here/bin/oshcc" "${cc_flags[@]}" -DEXTRA_BSS=1048576 -o "$out/bigger" "$src" ||
    { echo "BUILD FAIL bigger"; exit 1; }

fail=0
run() { # label expected_rc_test grep_required grep_forbidden -- launch args...
    local label=$1 want=$2 need=$3 forbid=$4
    shift 5
    local log="$out/$label.log"
    timeout 120 "$here/bin/oshrun" "$@" > "$log" 2>&1 < /dev/null
    local rc=$?
    local verdict=PASS
    case $want in
        zero) [ "$rc" -eq 0 ] || verdict=FAIL ;;
        one) [ "$rc" -eq 1 ] || verdict=FAIL ;;
        nonzero) { [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ]; } || verdict=FAIL ;;
    esac
    if [ -n "$need" ] && ! grep -q -- "$need" "$log"; then verdict=FAIL; fi
    if [ -n "$forbid" ] && grep -q -- "$forbid" "$log"; then verdict=FAIL; fi
    [ "$verdict" = PASS ] || fail=1
    printf '%-4s %-9s rc=%-3s (%s)\n' "$verdict" "$label" "$rc" "$log"
}

run control zero "PE 1: init ok" "" -- -np 1 "$out/same" init : -np 1 "$out/same" init
run mismatch nonzero "data segment of a different size" "init ok" -- \
    -np 1 "$out/same" init : -np 1 "$out/bigger" init
run stack one "not a symmetric data object" "UNEXPECTED" -- -np 2 "$out/same" stack
exit "$fail"
