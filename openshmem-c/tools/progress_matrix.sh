#!/usr/bin/env bash
# progress_matrix.sh — 1.3 passive-progress evidence (#61).
#
# Builds libopenshmem twice (default, and with the opt-in `progress-thread`
# feature) and runs tests-c/passive_progress.c on two UCX transport
# configurations:
#   - the default UCX transport selection (sm/cma on one host: hardware /
#     kernel one-sided offload),
#   - UCX_TLS=tcp,self (no offload: RMA emulated over active messages).
# The progress-thread build also runs once with the thread switched off at
# runtime (OPENSHMEM_RS_PROGRESS_THREAD=0), which isolates the thread from
# the build's worker lock.
#
# Expected: default build PASSes on offload and FAILs on tcp (the
# documented non-conformance); the progress-thread build PASSes on both,
# and the runtime-off row behaves like the default build.
#
# Usage: openshmem-c/tools/progress_matrix.sh [np ...]   (default: 2 3)
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (PRRTE lib
# dir FIRST), PKG_CONFIG_PATH for UCX. OUT overrides the scratch dir.
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$here/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-progress-matrix}
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3)
mkdir -p "$out"

build() { # build <name> <cargo feature args...>
    local name=$1; shift
    local tgt="$out/target-$name"
    CARGO_TARGET_DIR="$tgt" cargo build --manifest-path "$root/Cargo.toml" \
        -p openshmem-c --release "$@" >"$out/build-$name.log" 2>&1 || {
        echo "BUILD FAIL ($name): see $out/build-$name.log"; exit 1; }
    OSHMEM_LIBDIR="$tgt/release" "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 \
        -o "$out/passive_progress-$name" "$here/tests-c/passive_progress.c" || {
        echo "COMPILE FAIL ($name)"; exit 1; }
}

build default
build progress --features progress-thread

run() { # run <label> <binary-suffix> <env assignments...>
    local label=$1 bin=$2; shift 2
    for np in "${nps[@]}"; do
        local slug
        slug=$(printf '%s' "$label" | tr -cs 'A-Za-z0-9' '_')
        local log="$out/$slug.np$np.log"
        env "$@" timeout 90 "$here/bin/oshrun" -np "$np" "$out/passive_progress-$bin" \
            >"$log" 2>&1 </dev/null
        local rc=$?
        local verdict=FAIL
        [ "$rc" -eq 0 ] && verdict=PASS
        [ "$rc" -eq 124 ] && verdict=HANG
        printf '%-4s %-44s np%-2s rc=%-3s (%s)\n' "$verdict" "$label" "$np" "$rc" "$log"
    done
}

run "default / UCX offload (default TLS)"        default   UCX_TLS=all
run "default / UCX_TLS=tcp,self"                 default   UCX_TLS=tcp,self
run "progress-thread / UCX offload"              progress  UCX_TLS=all
run "progress-thread / UCX_TLS=tcp,self"         progress  UCX_TLS=tcp,self
run "progress-thread (runtime off) / tcp,self"   progress  UCX_TLS=tcp,self OPENSHMEM_RS_PROGRESS_THREAD=0
