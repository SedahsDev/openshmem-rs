#!/usr/bin/env bash
# dvm_smoke.sh — run the C examples on a PRRTE launch (local gate for #52+).
#
# Usage: openshmem-c/tools/dvm_smoke.sh [np ...]        (default: 2 3 4)
#
# Builds every examples/*.c with oshcc into $OUT (default $TMPDIR/oshmem-c-smoke),
# runs each at every np through oshrun, and checks:
#   * rc == 0 and zero teardown noise for every example except global_exit.c,
#   * global_exit.c terminates the whole job (no hang) with exactly the
#     status PE 0 passed to shmem_global_exit (3), with every PE's buffered
#     stdout flushed (the exit-event handler ran on each PE), no PE
#     reporting that it passed the barrier PE 0 never entered, and zero
#     teardown noise,
#   * zero teardown noise lines (endpoint close failed / Connection reset /
#     exited improperly / endpoint close drain timed out) — the
#     openshmem-dvm-gates criterion.
#   * tests-c/query_thread.c, every mode (init, single, funneled, serialized,
#     multiple, bad), at every np. CI only links tests-c; this is the DVM run.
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
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
        waiting=0
        verdict=PASS
        if [ "$name" = global_exit ]; then
            # Exactly the shmem_global_exit status; 124 would be timeout(1)
            # firing — the job hung instead of terminating. Every non-0 PE
            # must also have flushed its buffered stdout line on the way
            # out (the exit-event handler ran), and teardown noise is a
            # failure here too (post-merge review of #60).
            waiting=$(grep -c "is waiting in the barrier" "$log")
            # A survivor returning from a barrier PE 0 never entered is a
            # barrier-semantics violation (#75), even when the job status
            # still happens to be 3.
            passed=$(grep -c "passed a barrier PE 0 never entered" "$log")
            if [ "$rc" -ne 3 ] || [ "$noise" -ne 0 ] || [ "$waiting" -ne $((np - 1)) ] \
                || [ "$passed" -ne 0 ]; then
                verdict=FAIL
            fi
        else
            if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ]; then verdict=FAIL; fi
        fi
        [ "$verdict" = PASS ] || fail=1
        printf '%-4s np%-2s %-20s rc=%-3s noise=%-3s waiting=%s  (%s)\n' "$verdict" "$np" "$name" "$rc" "$noise" "${waiting:-0}" "$log"
    done
done

# query_thread.c (#140): one process per mode (PMIx cannot re-init). Each
# PE prints "query_thread <mode> provided=<level>" and exits 0. The bad
# mode's follow-up is init_thread(SINGLE), so a secret FUNNELED init fails
# inside the binary (rc != 0), not only in this grep.
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/query_thread" \
    "$here/tests-c/query_thread.c"; then
    echo "BUILD FAIL query_thread"
    exit 1
fi
qt_modes=(init single funneled serialized multiple bad)
for np in "${nps[@]}"; do
    for mode in "${qt_modes[@]}"; do
        name="query_thread/$mode"
        log="$out/query_thread.$mode.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$out/query_thread" "$mode" \
            > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
        got=$(grep -c "query_thread $mode provided=" "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done

# calloc.c (#137): basic at every np; realloc-move is the 1.4 entry-barrier
# discriminator (also under UCX_TLS=tcp,self — sm often completes the put
# in-call and does not prove the order); barrier-null checks the NULL
# paths still take the exit barrier (the tcp row is the one with teeth).
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/calloc" \
    "$here/tests-c/calloc.c"; then
    echo "BUILD FAIL calloc"
    exit 1
fi
calloc_modes=(basic realloc-move barrier-null)
for np in "${nps[@]}"; do
    for mode in "${calloc_modes[@]}"; do
        name="calloc/$mode"
        log="$out/calloc.$mode.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$out/calloc" "$mode" \
            > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
        got=$(grep -c "calloc $mode ok" "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done
# Discriminating rows. Inline UCX_TLS so the rest of this script, and a
# libfabric caller that exported FI_PROVIDER, is unchanged. On a libfabric
# build UCX_TLS is ignored; the entry barrier still makes realloc-move pass.
for np in "${nps[@]}"; do
    for mode in realloc-move barrier-null; do
        name="calloc/$mode-tcp"
        log="$out/calloc.$mode-tcp.np$np.log"
        UCX_TLS=tcp,self timeout 180 "$here/bin/oshrun" -np "$np" "$out/calloc" "$mode" \
            > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
        got=$(grep -c "calloc $mode ok" "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done
exit "$fail"
