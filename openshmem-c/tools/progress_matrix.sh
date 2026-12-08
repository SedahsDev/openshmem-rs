#!/usr/bin/env bash
# progress_matrix.sh — 1.3 passive-progress evidence (#61, libfabric rows #59).
#
# UCX rows (#61): builds libopenshmem twice (default, and with the opt-in
# `progress-thread` feature) and runs tests-c/passive_progress.c on two UCX
# transport configurations:
#   - the default UCX transport selection (sysv/posix + cma on one host:
#     shared-memory and kernel one-sided offload),
#   - UCX_TLS=tcp,self (no offload: RMA emulated over active messages).
# The progress-thread build also runs once with the thread switched off at
# runtime (OPENSHMEM_RS_PROGRESS_THREAD=0), which isolates the thread from
# the build's worker lock.
#
# Expected: default build PASSes on offload and FAILs on tcp (the
# documented non-conformance); the progress-thread build PASSes on both,
# and the runtime-off row behaves like the default build.
#
# libfabric rows (#59), FI_PROVIDER='tcp;ofi_rxm' (no offload): two more
# builds (`--no-default-features --features libfabric`, without and with
# `progress-thread`) run passive_progress.c, and the passive-progress
# configurations also run tests-c/remote_completion.c (quiet = remote
# completion, observed by a target that makes no library call):
#   - default build (MANUAL progress): FAIL (the documented
#     non-conformance, the same decision as UCX tcp);
#   - default build + OPENSHMEM_RS_FI_PROGRESS=auto (provider progress,
#     verified by an init self-test): PASS;
#   - progress-thread build: PASS;
#   - progress-thread build with OPENSHMEM_RS_PROGRESS_THREAD=0: FAIL.
# remote_completion runs only where passive progress exists: without it
# the test times out by design (see its header).
#
# Usage: openshmem-c/tools/progress_matrix.sh [np ...]   (default: 2 3)
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (PRRTE lib
# dir FIRST), PKG_CONFIG_PATH for UCX, FI_PREFIX for libfabric (default
# ~/opt/libfabric; its lib dir is prepended to LD_LIBRARY_PATH for the
# libfabric builds and rows). TRANSPORTS (default "ucx libfabric") selects
# the row groups. OUT overrides the scratch dir.
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$here/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-progress-matrix}
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3)
transports=" ${TRANSPORTS:-ucx libfabric} "
fi_prefix=${FI_PREFIX:-$HOME/opt/libfabric}
lf_ldp=$fi_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p "$out"

build() { # build <name> <cargo feature args...>
    local name=$1; shift
    local tgt="$out/target-$name"
    CARGO_TARGET_DIR="$tgt" cargo build --manifest-path "$root/Cargo.toml" \
        -p openshmem-c --release "$@" >"$out/build-$name.log" 2>&1 || {
        echo "BUILD FAIL ($name): see $out/build-$name.log"; exit 1; }
    local prog
    for prog in passive_progress remote_completion; do
        OSHMEM_LIBDIR="$tgt/release" "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 \
            -o "$out/$prog-$name" "$here/tests-c/$prog.c" || {
            echo "COMPILE FAIL ($prog, $name)"; exit 1; }
    done
}

case $transports in *" ucx "*)
    build default
    build progress --features progress-thread ;;
esac
case $transports in *" libfabric "*)
    FI_PREFIX=$fi_prefix LD_LIBRARY_PATH=$lf_ldp build lf-default \
        --no-default-features --features libfabric
    FI_PREFIX=$fi_prefix LD_LIBRARY_PATH=$lf_ldp build lf-progress \
        --no-default-features --features libfabric,progress-thread ;;
esac

run() { # run <label> <expected> <binary-suffix> <env assignments...>
    # `expected` is PASS or FAIL; a FAIL row is satisfied ONLY by the
    # test's designed no-passive-progress signal (rc=2) — a hang (124)
    # or a data error (1) is a matrix failure, not an expected FAIL
    # (post-merge review of #62: the script must exit non-zero unless
    # every row matches its expected verdict).
    # PROG (default passive_progress) selects the test program; with
    # PROG=remote_completion each launch gets a fresh signal directory.
    local label=$1 expected=$2 bin=$3; shift 3
    local prog=${PROG:-passive_progress}
    for np in "${nps[@]}"; do
        local slug
        slug=$(printf '%s' "$label" | tr -cs 'A-Za-z0-9' '_')
        local log="$out/$slug.np$np.log"
        local args=()
        [ "$prog" = remote_completion ] && args=("$(mktemp -d "$out/rc-dir.XXXXXX")")
        env "$@" timeout 90 "$here/bin/oshrun" -np "$np" "$out/$prog-$bin" "${args[@]}" \
            >"$log" 2>&1 </dev/null
        local rc=$?
        local verdict=UNEXPECTED
        if [ "$expected" = PASS ]; then
            [ "$rc" -eq 0 ] && verdict=PASS
        else
            [ "$rc" -eq 2 ] && verdict=PASS
        fi
        [ "$verdict" = PASS ] || fail=1
        printf '%-4s %-44s np%-2s expected=%s rc=%-3s (%s)\n' \
            "$verdict" "$label" "$np" "$expected" "$rc" "$log"
    done
}

fail=0
case $transports in *" ucx "*)
run "default / UCX offload (default TLS)"       PASS default   UCX_TLS=all
run "default / UCX_TLS=tcp,self"                FAIL default   UCX_TLS=tcp,self
run "progress-thread / UCX offload"             PASS progress  UCX_TLS=all
run "progress-thread / UCX_TLS=tcp,self"        PASS progress  UCX_TLS=tcp,self
run "progress-thread (runtime off) / tcp,self"  FAIL progress  UCX_TLS=tcp,self OPENSHMEM_RS_PROGRESS_THREAD=0
;; esac
case $transports in *" libfabric "*)
lf=("LD_LIBRARY_PATH=$lf_ldp" "FI_PROVIDER=tcp;ofi_rxm")
run "default / libfabric tcp;ofi_rxm"           FAIL lf-default  "${lf[@]}"
run "default+FI_PROGRESS=auto / tcp;ofi_rxm"    PASS lf-default  "${lf[@]}" OPENSHMEM_RS_FI_PROGRESS=auto
run "progress-thread / libfabric tcp;ofi_rxm"   PASS lf-progress "${lf[@]}"
run "progress-thread (runtime off) / ofi_rxm"   FAIL lf-progress "${lf[@]}" OPENSHMEM_RS_PROGRESS_THREAD=0
PROG=remote_completion \
run "remote quiet: FI_PROGRESS=auto / ofi_rxm"  PASS lf-default  "${lf[@]}" OPENSHMEM_RS_FI_PROGRESS=auto
PROG=remote_completion \
run "remote quiet: progress-thread / ofi_rxm"   PASS lf-progress "${lf[@]}"
;; esac
exit "$fail"
