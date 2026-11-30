#!/usr/bin/env bash
# dvm_smoke.sh — run the C examples on a PRRTE launch (local gate for #52+).
#
# Usage: openshmem-c/tools/dvm_smoke.sh [np ...]        (default: 2 3 4)
#
# Builds every examples/*.c with oshcc into $OUT (default $TMPDIR/oshmem-c-smoke),
# runs each at every np through oshrun, and checks:
#   * rc == 0 for every example except global_exit.c,
#   * global_exit.c terminates the whole job (no hang) with exactly the
#     status PE 0 passed to shmem_global_exit (3),
#   * zero teardown noise lines (endpoint close failed / Connection reset /
#     exited improperly) — the openshmem-dvm-gates criterion.
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (the PRRTE
# lib dir FIRST so its libpmix wins), and the usual UCX/libfabric env.
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-c-smoke}
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3 4)
mkdir -p "$out"

fail=0
for src in "$here"/examples/*.c; do
    name=$(basename "$src" .c)
    if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/$name" "$src"; then
        echo "BUILD FAIL $name"; fail=1
    fi
done
[ "$fail" -eq 0 ] || exit 1

for np in "${nps[@]}"; do
    for src in "$here"/examples/*.c; do
        name=$(basename "$src" .c)
        log="$out/$name.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$out/$name" > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly" "$log")
        verdict=PASS
        if [ "$name" = global_exit ]; then
            # Exactly the shmem_global_exit status; 124 would be timeout(1)
            # firing — the job hung instead of terminating.
            if [ "$rc" -ne 3 ]; then verdict=FAIL; fi
        else
            if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ]; then verdict=FAIL; fi
        fi
        [ "$verdict" = PASS ] || fail=1
        printf '%-4s np%-2s %-20s rc=%-3s noise=%s  (%s)\n' "$verdict" "$np" "$name" "$rc" "$noise" "$log"
    done
done
exit "$fail"
