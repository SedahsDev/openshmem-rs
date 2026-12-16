#!/usr/bin/env bash
# ctx_usage_check.sh — the communication-context usage fatals (#145).
#
# Builds tests-c/ctx_create.c with oshcc and runs every mode through oshrun
# at every np given. Checks per row:
#   ok        rc 0, one "ctx_create ok: PE <n>" line per PE, no "openshmem:"
#             line (shmem_ctx_create's failures are nonzero returns, never
#             reports);
#   any other rc != 0 and != 124 (the job was terminated, not timed out),
#             the merged output carries exactly one expected
#             "openshmem: <routine>: usage error: ..." line, and PE 0 never
#             printed its "returned" line (the fatal fired inside the call).
#             The other PEs wait in shmem_barrier_all meanwhile.
#
# Usage: openshmem-c/tools/ctx_usage_check.sh [np ...]   (default: 2 3)
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (PRRTE lib
# dir FIRST), the usual UCX/libfabric env (FI_PROVIDER='tcp;ofi_rxm' for a
# libfabric build); OUT overrides the scratch dir and OSHMEM_LIBDIR the
# library oshcc links (as for dvm_smoke.sh).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-ctx-usage}
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3)
mkdir -p "$out"

bin="$out/ctx_create"
"$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$bin" \
    "$here/tests-c/ctx_create.c" || { echo "BUILD FAIL ctx_create"; exit 1; }

gone='the communication context was destroyed \(or never created\)'
bad='invalid communication-context handle \(neither SHMEM_CTX_DEFAULT nor a shmem_ctx_create result\)'
# mode | expected stderr ERE (empty for the control row)
rows=(
    "ok|"
    "destroy_default|openshmem: shmem_ctx_destroy: usage error: it is invalid to pass SHMEM_CTX_DEFAULT to this routine"
    "destroy_twice|openshmem: shmem_ctx_destroy: usage error: $gone"
    "quiet_destroyed|openshmem: shmem_ctx_quiet: usage error: $gone"
    "fence_destroyed|openshmem: shmem_ctx_fence: usage error: $gone"
    "quiet_garbage|openshmem: shmem_ctx_quiet: usage error: $bad"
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
            got=$(grep -c "ctx_create ok: PE " "$log")
            { [ "$rc" -eq 0 ] && [ "$got" -eq "$np" ] && [ "$errs" -eq 0 ]; } || ok=0
            hit="ok-lines=$got"
        else
            hit=$(grep -c -E -- "$want" "$log")
            { [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && [ "$returned" -eq 0 ] && [ "$hit" -eq 1 ] \
                && [ "$errs" -eq 1 ]; } || ok=0
            hit="expected-line=$hit"
        fi
        v=PASS
        [ "$ok" -eq 1 ] || { v=FAIL; fail=1; }
        printf '%-4s np%-2s %-16s rc=%-3s %s returned=%s errors=%s  (%s)\n' \
            "$v" "$np" "$mode" "$rc" "$hit" "$returned" "$errs" "$log"
    done
done
exit "$fail"
