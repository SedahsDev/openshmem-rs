#!/usr/bin/env bash
# zero_length_usage_check.sh — the usage fatals next to the 1.3 Annex C
# zero-length rule (#108).
#
# Builds tests-c/zero_length_usage.c with oshcc and runs every mode through
# oshrun at every np given. Checks per row:
#   control   rc 0, PE 0 printed its "returned" line, no "openshmem:" error;
#   any other rc != 0 and != 124 (the job was terminated, it did not hang),
#             the merged output carries the expected
#             "openshmem: <routine>: usage error: ..." line (exactly once
#             when PE 0 alone made the call; at least once for
#             collect_null_n1 and collect_overlap_n0, which every PE calls
#             and every PE rejects),
#             and no PE printed "returned" (the fatal fired inside the
#             call; only PE 0 prints the line, except in
#             collect_overlap_n0, where every PE does — so a PE that passes
#             zero elements and wrongly returns is caught there, #94).
# The positive side (zero-length calls with NULL, stack and heap pointers
# succeed and leave the collectives usable) is examples/zero_length.c, run
# by dvm_smoke.sh.
#
# Usage: openshmem-c/tools/zero_length_usage_check.sh [np ...]   (default: 2 3 4)
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (PRRTE lib
# dir FIRST), the usual UCX/libfabric env; OUT overrides the scratch dir and
# OSHMEM_LIBDIR the library oshcc links (as for dvm_smoke.sh).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-zero-length-usage}
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3 4)
mkdir -p "$out"

bin="$out/zero_length_usage"
"$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$bin" \
    "$here/tests-c/zero_length_usage.c" || { echo "BUILD FAIL zero_length_usage"; exit 1; }

nsy='address range is not a symmetric data object'
fit='collective destination does not fit in its symmetric region'
# mode | expected line count (1 = exactly one, + = at least one) | stderr ERE
rows=(
    "control|0|"
    "bcast_null_n1|1|openshmem: shmem_broadcast32: usage error: $nsy"
    "fcollect_null_n1|1|openshmem: shmem_fcollect64: usage error: $nsy"
    "collect_null_n1|+|openshmem: shmem_collect32: usage error: $fit"
    "collect_overlap_n0|+|openshmem: shmem_collect32: usage error: collect source and dest overlap"
    "reduce_null_n1|1|openshmem: shmem_int_sum_to_all: usage error: $nsy"
    "alltoall_null_n1|1|openshmem: shmem_alltoall32: usage error: $nsy"
    "alltoalls_null_n1|1|openshmem: shmem_alltoalls64: usage error: $nsy"
    "bcast_n0_bad_root|1|openshmem: shmem_broadcast32: usage error: PE_root is not a member index of the active set"
    "reduce_n0_neg_size|1|openshmem: shmem_int_sum_to_all: usage error: PE_size is negative"
    "alltoall_n0_nonmember|1|openshmem: shmem_alltoall32: usage error: the calling PE is not in the active set"
)

fail=0
for np in "${nps[@]}"; do
    for row in "${rows[@]}"; do
        mode=${row%%|*}
        rest=${row#*|}
        count=${rest%%|*}
        want=${rest#*|}
        log="$out/$mode.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$bin" "$mode" > "$log" 2>&1 < /dev/null
        rc=$?
        returned=$(grep -cE "PE [0-9]+ returned from $mode" "$log")
        errs=$(grep -c "openshmem: " "$log")
        ok=1
        if [ -z "$want" ]; then
            { [ "$rc" -eq 0 ] && [ "$returned" -eq 1 ] && [ "$errs" -eq 0 ]; } || ok=0
            hit=-
        else
            hit=$(grep -c -E -- "$want" "$log")
            { [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && [ "$returned" -eq 0 ]; } || ok=0
            if [ "$count" = + ]; then
                [ "$hit" -ge 1 ] || ok=0
            else
                [ "$hit" -eq "$count" ] || ok=0
            fi
        fi
        v=PASS
        [ "$ok" -eq 1 ] || { v=FAIL; fail=1; }
        printf '%-4s np%-2s %-22s rc=%-3s expected-line=%s returned=%s  (%s)\n' \
            "$v" "$np" "$mode" "$rc" "$hit" "$returned" "$log"
    done
done
exit "$fail"
