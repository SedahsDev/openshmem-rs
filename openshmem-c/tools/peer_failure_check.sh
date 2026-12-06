#!/usr/bin/env bash
# peer_failure_check.sh — a PE leaves the job while the others talk to it
# (#114): a real peer failure must still be reported; a genuine
# shmem_global_exit must not be.
#
# Builds tests-c/peer_failure.c with oshcc and runs both modes through
# oshrun at every np given, with prterun's RECOVERABLE runtime option (the
# runtime must not tear the job down when the leaver dies, or the others
# are killed before they can report) and a per-rank wrapper that writes
# each rank's stdout/stderr/exit status to rank<N>.{out,err,rc}: prterun's
# own status does not carry per-rank results under that option, and merged
# output can misattribute lines across ranks. The leaver is the last PE.
#
# Per row:
#   kill  the leaver's rc is 137 (SIGKILL); every other PE ("survivor")
#         terminated nonzero (never 0, never the 124 of a hang) and never
#         printed its "survived" line; each survivor is classified as
#           reported   it printed an "openshmem: <routine>: " line,
#           follower   rc 1 with no diagnostic, after another survivor
#                      reported (that survivor's shmem_global_exit(1)),
#           transport  rc 134 with a UCX line in its stderr: the
#                      transport aborted the process itself before the
#                      library saw an error (UCX sm/cma to a dead PE);
#         and at least one survivor is "reported" or "transport". A
#         survivor that exits quietly with no reporter, or exits 0, FAILs
#         the row: that is the regression #114's deferral must not cause.
#   exit  every PE's rc is 5 (the leaver's shmem_global_exit(5)); zero
#         "openshmem:" lines, zero "UCX ... ERROR" lines and zero
#         teardown-noise lines (the dvm_smoke.sh patterns) in any rank's
#         output; no "survived" line.
# The wall time of every launch is printed; a launch is bounded by
# timeout(1) at 120 s (rc 124 = it hung).
#
# Usage: openshmem-c/tools/peer_failure_check.sh [np ...]   (default: 2 3)
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (PRRTE lib
# dir FIRST), the usual UCX/libfabric env (e.g. UCX_TLS=tcp,self); OUT
# overrides the scratch dir and OSHMEM_LIBDIR the library oshcc links (as
# for dvm_smoke.sh); MODES overrides the mode list (default "kill exit").
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-peer-failure}
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3)
read -r -a modes <<< "${MODES:-kill exit}"
mkdir -p "$out"

bin="$out/peer_failure"
"$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$bin" \
    "$here/tests-c/peer_failure.c" || { echo "BUILD FAIL peer_failure"; exit 1; }
wrap="$out/rank_wrap.sh"
cat > "$wrap" <<'EOF'
#!/bin/sh
"$@" > "rank$PMIX_RANK.out" 2> "rank$PMIX_RANK.err"
echo $? > "rank$PMIX_RANK.rc"
EOF
chmod +x "$wrap"

noise='endpoint close failed|Connection reset|exited improperly|exiting improperly|endpoint close drain timed out'

fail=0
for np in "${nps[@]}"; do
    for mode in "${modes[@]}"; do
        dir="$out/$mode.np$np"
        rm -rf "$dir"
        mkdir -p "$dir"
        start=$(date +%s%N)
        (cd "$dir" && timeout 120 "$here/bin/oshrun" --rtos recoverable=true -np "$np" \
            "$wrap" "$bin" "$mode" > launcher.log 2>&1 < /dev/null)
        rc=$?
        # Under RECOVERABLE, prterun can return while a rank is still in
        # its bounded exit path (its wrapper is then orphaned but still
        # writes rank<N>.rc): wait up to 30 s for every rank's status.
        for ((w = 0; w < 300; w++)); do
            n_rc=$(ls "$dir"/rank*.rc 2>/dev/null | wc -l)
            [ "$n_rc" -ge "$np" ] && break
            sleep 0.1
        done
        ms=$(( ($(date +%s%N) - start) / 1000000 ))
        leaver=$((np - 1))
        ok=1
        detail=""
        [ "$rc" -ne 124 ] || ok=0
        survived=$(cat "$dir"/rank*.err 2>/dev/null | grep -c "survived the departure")
        [ "$survived" -eq 0 ] || ok=0
        if [ "$mode" = kill ]; then
            lrc=$(cat "$dir/rank$leaver.rc" 2>/dev/null || echo missing)
            [ "$lrc" = 137 ] || ok=0
            reporters=0
            classes=()
            for ((pe = 0; pe < leaver; pe++)); do
                prc=$(cat "$dir/rank$pe.rc" 2>/dev/null || echo missing)
                err="$dir/rank$pe.err"
                if grep -q -E '^openshmem: shmem_[a-z_]+: ' "$err" 2>/dev/null; then
                    class=reported
                elif [ "$prc" = 134 ] && grep -q 'UCX\|cma_ep\.c' "$err" 2>/dev/null; then
                    class=transport
                elif [ "$prc" = 1 ]; then
                    class=follower
                else
                    class=quiet
                fi
                case $class in reported|transport) reporters=$((reporters + 1)) ;; esac
                { [ "$prc" != missing ] && [ "$prc" -ne 0 ] && [ "$class" != quiet ]; } || ok=0
                classes+=("pe$pe=$class/rc$prc")
            done
            [ "$reporters" -ge 1 ] || ok=0
            detail="leaver_rc=$lrc ${classes[*]}"
        else
            rcs=()
            for ((pe = 0; pe < np; pe++)); do
                prc=$(cat "$dir/rank$pe.rc" 2>/dev/null || echo missing)
                [ "$prc" = 5 ] || ok=0
                rcs+=("pe$pe=rc$prc")
            done
            diag=$(cat "$dir"/rank*.err "$dir"/rank*.out "$dir/launcher.log" | grep -c "openshmem:")
            ucx=$(cat "$dir"/rank*.err "$dir"/rank*.out "$dir/launcher.log" | grep -c -E "UCX +ERROR")
            nl=$(cat "$dir"/rank*.err "$dir"/rank*.out "$dir/launcher.log" | grep -c -E "$noise")
            { [ "$diag" -eq 0 ] && [ "$ucx" -eq 0 ] && [ "$nl" -eq 0 ]; } || ok=0
            detail="${rcs[*]} openshmem=$diag ucx_error=$ucx noise=$nl"
        fi
        v=PASS
        [ "$ok" -eq 1 ] || { v=FAIL; fail=1; }
        printf '%-4s np%-2s %-4s launcher_rc=%-3s %6sms survived=%s %s  (%s)\n' \
            "$v" "$np" "$mode" "$rc" "$ms" "$survived" "$detail" "$dir"
    done
done
exit "$fail"
