#!/usr/bin/env bash
# peer_failure_check.sh — a PE leaves the job while the others talk to it
# (#114): a real peer failure must still be reported; a genuine
# shmem_global_exit must not be.
#
# Builds tests-c/peer_failure.c with oshcc and runs both modes through
# oshrun at every np given, with prterun's RECOVERABLE runtime option (the
# runtime must not tear the job down when the leaver dies, or the others
# are killed before they can report) and a per-rank wrapper that writes
# each rank's stdout/stderr/exit status to rank<N>.{out,err,rc}, plus
# rank<N>.ts, the same stderr with each line prefixed by the wall-clock
# time the wrapper read it ($EPOCHREALTIME, seconds.microseconds):
# prterun's own status does not carry per-rank results under that option,
# and merged output can misattribute lines across ranks. The leaver is the
# last PE.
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
#                      library saw an error. Accepted ONLY when UCX may
#                      use its shared-memory transports (UCX_TLS unset, a
#                      "^" exclusion list, or naming one of sm, shm,
#                      posix, sysv, cma, xpmem, knem, mm, all): that is
#                      C1's sysv/posix + cma lane to a dead PE. With a
#                      tcp-only UCX_TLS such a survivor is "quiet" and
#                      fails the row (#117): there the library must
#                      report. (A libfabric build prints no UCX lines, so
#                      the class never matches there either);
#         and at least one survivor is "reported" or "transport". A
#         survivor that exits quietly with no reporter, or exits 0, FAILs
#         the row: that is the regression #114's deferral must not cause.
#         Each reporter's delay, from the leaver's "sending itself SIGKILL"
#         line to the reporter's first "openshmem: <routine>: " line, must
#         lie in [W - DELAY_TOLERANCE_MS, W + DELAY_SLACK_MS], where W is
#         OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS (default 1000). The error is
#         held for one window: never reported early (no deferral) and
#         never a second window late (#117).
#   exit  every PE's rc is 5 (the leaver's shmem_global_exit(5)); zero
#         "openshmem:" lines, zero "UCX ... ERROR" lines and zero
#         teardown-noise lines (the dvm_smoke.sh patterns) in any rank's
#         output; no "survived" line.
# The wall time of every launch is printed; a launch is bounded by
# timeout(1) at 120 s (rc 124 = it hung).
#
# Before any launch, the self-test runs (--self-test runs only that, with
# W = 1000 ms). It first checks transport_abort_ok on a table of
# UCX_TLS / PEER_FAILURE_TRANSPORT values (tcp-only lists, with or
# without a `:suffix`, must refuse a UCX abort). It then runs the kill-row
# judge on synthetic rank files, each case with the abort_ok that the
# real transport_abort_ok gives for its UCX_TLS. A tcp "transport"
# survivor, an early report, a report one window late, a missing leaver
# line, a quiet survivor next to a reporter and an rc-0 survivor must
# FAIL. A shared-memory "transport" survivor, an in-window report and a
# reporter plus follower must PASS.
#
# Usage: openshmem-c/tools/peer_failure_check.sh [--self-test] [np ...]
#        (default nps: 2 3)
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (PRRTE lib
# dir FIRST), the usual UCX/libfabric env (e.g. UCX_TLS=tcp,self); OUT
# overrides the scratch dir and OSHMEM_LIBDIR the library oshcc links (as
# for dvm_smoke.sh); MODES overrides the mode list (default "kill exit");
# PEER_FAILURE_TRANSPORT=shm|tcp overrides the UCX_TLS detection;
# DELAY_TOLERANCE_MS (default 50) and DELAY_SLACK_MS (default 750; keep it
# below W, or a second window passes) bound the report delay.
# NP4_KILL_REPEATS (default 20) is the #154 regression: the np=4 kill row
# is launched that many times, each still bounded by the 120 s timeout.
# Set it to 1 for a single pass. It does not apply to other np or to exit.
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-peer-failure}
self_test_only=0
if [ "${1:-}" = --self-test ]; then
    self_test_only=1
    shift
fi
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3)
read -r -a modes <<< "${MODES:-kill exit}"
window_ms=${OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS:-1000}
window_ms=${window_ms// /}
tolerance_ms=${DELAY_TOLERANCE_MS:-50}
slack_ms=${DELAY_SLACK_MS:-750}
mkdir -p "$out"

# Whether a UCX "transport" abort (rc 134 + a UCX line, no library line)
# counts as a report: only when UCX may pick a shared-memory transport.
transport_abort_ok() {
    case ${PEER_FAILURE_TRANSPORT:-auto} in
        shm) return 0 ;;
        tcp) return 1 ;;
    esac
    local tls=${UCX_TLS:-} token
    local -a tokens
    [ -n "$tls" ] || return 0
    case $tls in ^*) return 0 ;; esac
    IFS=, read -r -a tokens <<< "$tls"
    for token in "${tokens[@]}"; do
        # A suffix (`cma:0`, `rc:aux`) does not change the transport.
        case ${token%%:*} in sm|shm|posix|sysv|cma|xpmem|knem|mm|all) return 0 ;; esac
    done
    return 1
}

# The timestamp of the first line in stamped rank file $1 that matches
# the ERE $2 (after the stamp), or nothing.
first_stamp() {
    grep -m1 -E "^[0-9]+\.[0-9]+ $2" "$1" 2>/dev/null | cut -d' ' -f1
}

# judge_kill DIR NP ABORT_OK(0|1): sets kill_ok (1 or 0) and kill_detail.
judge_kill() {
    local dir=$1 np=$2 abort_ok=$3
    local leaver=$((np - 1)) reporters=0 pe prc err class lrc kill_t rep_t delay
    local lo=$((window_ms - tolerance_ms)) hi=$((window_ms + slack_ms))
    local -a classes=()
    kill_ok=1
    lrc=$(cat "$dir/rank$leaver.rc" 2>/dev/null || echo missing)
    [ "$lrc" = 137 ] || kill_ok=0
    kill_t=$(first_stamp "$dir/rank$leaver.ts" "peer_failure: PE [0-9]+ sending itself SIGKILL")
    for ((pe = 0; pe < leaver; pe++)); do
        prc=$(cat "$dir/rank$pe.rc" 2>/dev/null || echo missing)
        err="$dir/rank$pe.err"
        if grep -q -E '^openshmem: shmem_[a-z_]+: ' "$err" 2>/dev/null; then
            class=reported
        elif [ "$abort_ok" = 1 ] && [ "$prc" = 134 ] && grep -q 'UCX\|cma_ep\.c' "$err" 2>/dev/null; then
            class=transport
        elif [ "$prc" = 1 ]; then
            class=follower
        else
            class=quiet
        fi
        case $class in reported|transport) reporters=$((reporters + 1)) ;; esac
        { [ "$prc" != missing ] && [ "$prc" -ne 0 ] && [ "$class" != quiet ]; } || kill_ok=0
        if [ "$class" = reported ]; then
            rep_t=$(first_stamp "$dir/rank$pe.ts" "openshmem: shmem_[a-z_]+: ")
            if [ -n "$kill_t" ] && [ -n "$rep_t" ]; then
                delay=$(awk -v a="$kill_t" -v b="$rep_t" 'BEGIN { printf "%d", (b - a) * 1000 }')
                { [ "$delay" -ge "$lo" ] && [ "$delay" -le "$hi" ]; } || kill_ok=0
                class="$class+${delay}ms"
            else
                kill_ok=0
                class="$class+no-delay"
            fi
        fi
        classes+=("pe$pe=$class/rc$prc")
    done
    [ "$reporters" -ge 1 ] || kill_ok=0
    kill_detail="leaver_rc=$lrc ${classes[*]} delay_bounds=[$lo,$hi]ms"
}

# ── Self-test of judge_kill on synthetic rank files ─────────────────────
# synth DIR PE RC [MS LINE]...: rank PE's rc, and its stderr lines, each
# stamped MS milliseconds after a fixed t0.
synth() {
    local dir=$1 pe=$2 rc=$3
    shift 3
    mkdir -p "$dir"
    echo "$rc" > "$dir/rank$pe.rc"
    : > "$dir/rank$pe.ts"
    : > "$dir/rank$pe.err"
    while [ $# -ge 2 ]; do
        awk -v ms="$1" -v line="$2" 'BEGIN { printf "%.6f %s\n", 1000 + ms / 1000, line }' \
            >> "$dir/rank$pe.ts"
        printf '%s\n' "$2" >> "$dir/rank$pe.err"
        shift 2
    done
}

self_test() {
    # Fixed parameters: the self-test checks the judge, not the run's env.
    local window_ms=1000 tolerance_ms=50 slack_ms=750
    local st="$out/self-test" bad=0 name want abort_ok np got tls
    local w=$window_ms
    local talk="peer_failure: PE 0 communicating with PE 1"
    local kill1="peer_failure: PE 1 sending itself SIGKILL"
    local kill2="peer_failure: PE 2 sending itself SIGKILL"
    local report="openshmem: shmem_quiet: ucx error: Endpoint timeout"
    local ucx="[1733600000.123456] cma_ep.c:81 UCX ERROR process_vm_writev failed"
    rm -rf "$st"
    # abort_ok_for TLS [TRANSPORT]: the real transport_abort_ok's verdict
    # (1 or 0) for UCX_TLS=TLS (`-` = unset) and PEER_FAILURE_TRANSPORT,
    # in a subshell so the run's own environment is untouched.
    abort_ok_for() {
        if (
            if [ "$1" = - ]; then unset UCX_TLS; else export UCX_TLS=$1; fi
            export PEER_FAILURE_TRANSPORT=${2:-auto}
            transport_abort_ok
        ); then echo 1; else echo 0; fi
    }
    # The classifier itself: tcp-only lists must not accept a UCX abort.
    local spec
    for spec in "- auto 1" "tcp auto 0" "tcp,self auto 0" "self,tcp auto 0" \
        "^tcp auto 1" "sm,self auto 1" "posix,cma,self auto 1" "cma:0,tcp auto 1" \
        "all auto 1" "tcp:aux,self auto 0" "- tcp 0" "tcp,self shm 1"; do
        read -r tls name want <<< "$spec"
        got=$(abort_ok_for "$tls" "$name")
        if [ "$got" = "$want" ]; then
            printf 'self-test ok  transport_abort_ok UCX_TLS=%-14s PEER_FAILURE_TRANSPORT=%-4s -> %s\n' \
                "$tls" "$name" "$got"
        else
            printf 'self-test BAD transport_abort_ok UCX_TLS=%-14s PEER_FAILURE_TRANSPORT=%-4s -> %s, expected %s\n' \
                "$tls" "$name" "$got" "$want"
            bad=1
        fi
    done
    # run_case NAME TLS NP WANT: judge the synthetic row with the
    # abort_ok the real classifier gives for UCX_TLS=TLS.
    run_case() {
        name=$1 tls=$2 np=$3 want=$4
        abort_ok=$(abort_ok_for "$tls")
        judge_kill "$st/$name" "$np" "$abort_ok"
        got=FAIL
        [ "$kill_ok" -eq 1 ] && got=PASS
        if [ "$got" = "$want" ]; then
            printf 'self-test ok  %-22s %s as expected (UCX_TLS=%s; %s)\n' "$name" "$got" "$tls" "$kill_detail"
        else
            printf 'self-test BAD %-22s %s, expected %s (UCX_TLS=%s; %s)\n' "$name" "$got" "$want" "$tls" "$kill_detail"
            bad=1
        fi
    }
    synth "$st/in-window" 1 137 0 "$kill1"
    synth "$st/in-window" 0 1 5 "$talk" $((w + 40)) "$report"
    run_case in-window tcp,self 2 PASS
    # The #117 case: on tcp, UCX aborts the survivor and the library
    # never reports. The pre-#117 judge counted it as a "transport" report.
    synth "$st/tcp-transport-abort" 1 137 0 "$kill1"
    synth "$st/tcp-transport-abort" 0 134 5 "$talk" 30 "$ucx"
    run_case tcp-transport-abort tcp,self 2 FAIL
    cp -r "$st/tcp-transport-abort" "$st/shm-transport-abort"
    run_case shm-transport-abort - 2 PASS
    synth "$st/early-report" 1 137 0 "$kill1"
    synth "$st/early-report" 0 1 $((w / 2)) "$report"
    run_case early-report tcp,self 2 FAIL
    synth "$st/late-report" 1 137 0 "$kill1"
    synth "$st/late-report" 0 1 $((2 * w + 40)) "$report"
    run_case late-report tcp,self 2 FAIL
    synth "$st/no-leaver-line" 1 137
    synth "$st/no-leaver-line" 0 1 $((w + 40)) "$report"
    run_case no-leaver-line tcp,self 2 FAIL
    synth "$st/quiet-rc0" 1 137 0 "$kill1"
    synth "$st/quiet-rc0" 0 0
    run_case quiet-rc0 - 2 FAIL
    synth "$st/np3-follower" 2 137 0 "$kill2"
    synth "$st/np3-follower" 0 1 3 "peer_failure: PE 0 communicating with PE 2"
    synth "$st/np3-follower" 1 1 $((w + 60)) "$report"
    run_case np3-follower tcp,self 3 PASS
    synth "$st/np3-tcp-abort" 2 137 0 "$kill2"
    synth "$st/np3-tcp-abort" 0 134 30 "$ucx"
    synth "$st/np3-tcp-abort" 1 1 $((w + 60)) "$report"
    run_case np3-tcp-abort tcp,self 3 FAIL
    return "$bad"
}

if ! self_test; then
    echo "SELF-TEST FAIL: transport_abort_ok or the kill-row judge does not discriminate"
    exit 1
fi
[ "$self_test_only" -eq 0 ] || exit 0

if transport_abort_ok; then
    abort_ok=1
    echo "UCX transport aborts count as reports (shared-memory transports possible); W = ${window_ms} ms"
else
    abort_ok=0
    echo "UCX transport aborts do NOT count as reports (tcp-only UCX_TLS or override); W = ${window_ms} ms"
fi

bin="$out/peer_failure"
"$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$bin" \
    "$here/tests-c/peer_failure.c" || { echo "BUILD FAIL peer_failure"; exit 1; }
wrap="$out/rank_wrap.sh"
cat > "$wrap" <<'EOF'
#!/usr/bin/env bash
# One rank: stdout to rank<N>.out; stderr to rank<N>.err and, each line
# stamped with $EPOCHREALTIME, to rank<N>.ts; the exit status (written
# once both are complete) to rank<N>.rc.
stamp() {
    local line
    while IFS= read -r line || [ -n "$line" ]; do
        printf '%s %s\n' "$EPOCHREALTIME" "$line" >&4
        printf '%s\n' "$line" >&5
    done 4> "rank$PMIX_RANK.ts" 5> "rank$PMIX_RANK.err"
}
{ "$@" 2>&1 >&3 3>&- | stamp; echo "${PIPESTATUS[0]}" > "rank$PMIX_RANK.rc"; } 3> "rank$PMIX_RANK.out"
EOF
chmod +x "$wrap"

noise='endpoint close failed|Connection reset|exited improperly|exiting improperly|endpoint close drain timed out'

fail=0
np4_kill_repeats=${NP4_KILL_REPEATS:-20}
for np in "${nps[@]}"; do
    for mode in "${modes[@]}"; do
        repeats=1
        # #154: the np4 kill row hung in the opening barrier when a
        # signal was still queued at return. Repeat it so that race
        # fails the gate. The 120 s timeout is unchanged.
        if [ "$mode" = kill ] && [ "$np" = 4 ]; then
            repeats=$np4_kill_repeats
        fi
        for ((rep = 1; rep <= repeats; rep++)); do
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
        ok=1
        detail=""
        [ "$rc" -ne 124 ] || ok=0
        survived=$(cat "$dir"/rank*.err 2>/dev/null | grep -c "survived the departure")
        [ "$survived" -eq 0 ] || ok=0
        if [ "$mode" = kill ]; then
            judge_kill "$dir" "$np" "$abort_ok"
            [ "$kill_ok" -eq 1 ] || ok=0
            detail=$kill_detail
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
        rep_tag=""
        [ "$repeats" -gt 1 ] && rep_tag=" rep=$rep/$repeats"
        printf '%-4s np%-2s %-4s launcher_rc=%-3s %6sms survived=%s %s%s  (%s)\n' \
            "$v" "$np" "$mode" "$rc" "$ms" "$survived" "$detail" "$rep_tag" "$dir"
        done
    done
done
exit "$fail"
