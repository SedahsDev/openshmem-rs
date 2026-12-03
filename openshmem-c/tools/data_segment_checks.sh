#!/usr/bin/env bash
# data_segment_checks.sh — the contracts of static/global symmetric data
# (#69) and its same-executable rule (#76), with tests-c/data_segment_checks.c.
# Executables: `same` (plain), `bigger` (+1 MiB .bss: a different data-segment
# size) and `variant` (different code, same data-segment size). The number
# after `mpmd` is the app context's executable group (same file = same group).
#
#   control    same:same (MPMD form)                -> rc 0, every PE "mpmd ok":
#                                                      all PEs accessible
#   different  same:bigger                          -> rc 0, every PE "mpmd ok":
#                                                      peer not pe_accessible, its
#                                                      statics not accessible, heap is
#   variant    same:variant (equal segment sizes)   -> as `different`: the identity,
#                                                      not the size, decides
#   mixed      same:same:bigger (np 3)              -> rc 0, both answers in one job
#   static-put PE 0 puts into a static on PE 1,     -> rc 1, the RMA guard's
#              same:bigger                             "runs a different executable"
#                                                      diagnostic
#   static-get PE 0 gets from a static on PE 1,     -> as static-put
#              same:bigger
#   static-amo PE 0 shmem_long_fadd's a static on    -> as static-put (the AMOs
#              PE 1, same:bigger                       share the guard)
#   stack      shmem_putmem to a stack address      -> rc 1, the resolver's
#              (np 2)                                  "not a symmetric data object"
#                                                      diagnostic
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
"$here/bin/oshcc" "${cc_flags[@]}" -DVARIANT=1 -o "$out/variant" "$src" ||
    { echo "BUILD FAIL variant"; exit 1; }

fail=0
run() { # label expected_rc ok_lines grep_required grep_forbidden -- launch args...
    local label=$1 want=$2 oks=$3 need=$4 forbid=$5
    shift 6
    local log="$out/$label.log"
    timeout 120 "$here/bin/oshrun" "$@" > "$log" 2>&1 < /dev/null
    local rc=$?
    local verdict=PASS
    case $want in
        zero) [ "$rc" -eq 0 ] || verdict=FAIL ;;
        one) [ "$rc" -eq 1 ] || verdict=FAIL ;;
    esac
    local got
    got=$(grep -c "mpmd ok" "$log")
    [ "$got" -eq "$oks" ] || verdict=FAIL
    if [ -n "$need" ] && ! grep -q -- "$need" "$log"; then verdict=FAIL; fi
    if [ -n "$forbid" ] && grep -q -- "$forbid" "$log"; then verdict=FAIL; fi
    [ "$verdict" = PASS ] || fail=1
    printf '%-4s %-10s rc=%-3s ok=%s (%s)\n' "$verdict" "$label" "$rc" "$got" "$log"
}

run control zero 2 "" "FAIL" -- -np 1 "$out/same" mpmd 0 : -np 1 "$out/same" mpmd 0
run different zero 2 "" "FAIL" -- -np 1 "$out/same" mpmd 0 : -np 1 "$out/bigger" mpmd 1
run variant zero 2 "variant 1" "FAIL" -- -np 1 "$out/same" mpmd 0 : -np 1 "$out/variant" mpmd 2
run mixed zero 3 "" "FAIL" -- \
    -np 1 "$out/same" mpmd 0 : -np 1 "$out/same" mpmd 0 : -np 1 "$out/bigger" mpmd 1
run static-put one 0 "runs a different executable" "UNEXPECTED" -- \
    -np 1 "$out/same" static-put : -np 1 "$out/bigger" static-put
run static-get one 0 "shmem_getmem: usage error: the target PE runs a different executable" \
    "UNEXPECTED" -- -np 1 "$out/same" static-get : -np 1 "$out/bigger" static-get
run static-amo one 0 "shmem_long_fadd: usage error: the target PE runs a different executable" \
    "UNEXPECTED" -- -np 1 "$out/same" static-amo : -np 1 "$out/bigger" static-amo
run stack one 0 "not a symmetric data object" "UNEXPECTED" -- -np 2 "$out/same" stack
exit "$fail"
