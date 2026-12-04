#!/usr/bin/env bash
# strided_usage_check.sh — the strided RMA usage fatals (#78).
#
# Builds tests-c/strided_usage.c with oshcc and runs every mode through
# oshrun at every np given. Checks per row:
#   control   rc 0, PE 0 printed its "returned" line, no "openshmem:" error;
#   any other rc != 0 (the job was terminated), the merged output carries
#             exactly the expected "openshmem: <routine>: usage error: ..."
#             line, and PE 0 never printed "returned" (the fatal fired
#             inside the call, before any transfer was reported done).
#
# Usage: openshmem-c/tools/strided_usage_check.sh [np ...]   (default: 2 3)
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (PRRTE lib
# dir FIRST), the usual UCX/libfabric env; OUT overrides the scratch dir and
# OSHMEM_LIBDIR the library oshcc links (as for dvm_smoke.sh).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-strided-usage}
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3)
mkdir -p "$out"

bin="$out/strided_usage"
"$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$bin" \
    "$here/tests-c/strided_usage.c" || { echo "BUILD FAIL strided_usage"; exit 1; }

dst='dst \(the dest stride\) must be >= 1'
sst='sst \(the source stride\) must be >= 1'
ovf='\(nelems - 1\) \* stride \+ 1 elements overflow the address space'
nsy='address range is not a symmetric data object'
# mode | expected stderr ERE (empty for the control row)
rows=(
    "control|"
    "iput_dst0|openshmem: shmem_int_iput: usage error: $dst"
    "iput_sst_neg|openshmem: shmem_int_iput: usage error: $sst"
    "iput_dst0_n0|openshmem: shmem_int_iput: usage error: $dst"
    "iget_dst_neg|openshmem: shmem_long_iget: usage error: $dst"
    "iget_sst0|openshmem: shmem_iget64: usage error: $sst"
    "iget_sst0_n0|openshmem: shmem_iget64: usage error: $sst"
    "iput_overflow|openshmem: shmem_iput128: usage error: $ovf"
    "iget_overflow|openshmem: shmem_longdouble_iget: usage error: $ovf"
    "iput_outside|openshmem: shmem_int_iput: usage error: $nsy"
    "iget_outside|openshmem: shmem_double_iget: usage error: $nsy"
    "iput_not_symm|openshmem: shmem_short_iput: usage error: $nsy"
)

fail=0
for np in "${nps[@]}"; do
    for row in "${rows[@]}"; do
        mode=${row%%|*}
        want=${row#*|}
        log="$out/$mode.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$bin" "$mode" > "$log" 2>&1 < /dev/null
        rc=$?
        returned=$(grep -c "PE 0 returned from $mode" "$log")
        errs=$(grep -c "openshmem: " "$log")
        ok=1
        if [ -z "$want" ]; then
            { [ "$rc" -eq 0 ] && [ "$returned" -eq 1 ] && [ "$errs" -eq 0 ]; } || ok=0
            hit=-
        else
            hit=$(grep -c -E -- "$want" "$log")
            { [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && [ "$returned" -eq 0 ] && [ "$hit" -eq 1 ]; } || ok=0
        fi
        v=PASS
        [ "$ok" -eq 1 ] || { v=FAIL; fail=1; }
        printf '%-4s np%-2s %-15s rc=%-3s expected-line=%s returned=%s  (%s)\n' \
            "$v" "$np" "$mode" "$rc" "$hit" "$returned" "$log"
    done
done
exit "$fail"
