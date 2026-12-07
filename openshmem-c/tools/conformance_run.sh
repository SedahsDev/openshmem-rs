#!/usr/bin/env bash
# conformance_run.sh — the OpenSHMEM 1.3 C-language conformance evidence
# matrix (#58) in one command, with its results written under
# docs/conformance/ named by the commit they were produced from.
#
# Usage: openshmem-c/tools/conformance_run.sh       (exit 0 = every gated row OK)
#
# Configurations (Phase 6 decision on the claim; see the issue):
#   C1  claim     default build, UCX default transport selection (UCX_TLS
#                 unset: sm/cma between the PEs of one host)
#   C2  claim     `progress-thread` build, UCX_TLS=tcp,self
#   N1  recorded  default build, UCX_TLS=tcp,self: documented as NOT
#                 conformant (§Execution Model, progress of OpenSHMEM
#                 operations on a transport without one-sided offload).
#                 Results are recorded, never gated; every launch runs under
#                 the suites' own timeout(1) limits.
#   L1  smoke     libfabric build, FI_PROVIDER='tcp;ofi_rxm': build plus
#                 dvm_smoke.sh at $LF_NPS only (libfabric is excluded from the
#                 claim; #59 made its quiet remote completion and added its
#                 passive-progress modes, and a libfabric claim
#                 configuration is a follow-up).
# Suites per C1/C2/N1 configuration, each one an existing tool run unchanged:
#   symbols           tools/symbol_audit.py <that build's libopenshmem.so>
#   spec_examples     tools/spec_examples.sh $NPS
#   sos_unit          tools/sos_tests.sh $NPS                    (SOS v1.3.5 test/unit)
#   sos_spec_example  SOS_SUITE=spec-example tools/sos_tests.sh $NPS (SOS v1.4.5)
#   smoke             tools/dvm_smoke.sh $NPS
# plus two rows outside the matrix:
#   H  tools/sos_tests_negative.sh against the default build (the SOS
#      harness's refusal and verdict rules still hold);
#   P  tools/progress_matrix.sh $NPS (#61, its own two builds; run with
#      TRANSPORTS=ucx, so only its UCX rows: the libfabric rows #59 added
#      belong to the libfabric claim follow-up): the passive
#      progress test, whose default-build UCX_TLS=tcp,self row must FAIL
#      with the test's designed no-progress status. None of the suites
#      above has a PE compute outside the library while a peer waits on
#      it, so this row is the N1 non-conformance evidence.
#
# Linkage. oshcc bakes OSHMEM_LIBDIR into each binary's RUNPATH at link time,
# so every suite of a configuration runs with OSHMEM_LIBDIR set to that
# configuration's build, and every ELF binary the suite produced is then
# checked: its RUNPATH must be exactly that directory and ldd (under the
# suite's own LD_LIBRARY_PATH, which outranks RUNPATH) must resolve
# libopenshmem.so to the file in it. A binary that fails either check fails
# the suite (LINKAGE). Each library is also checked to be the build it claims
# to be: the progress-thread build contains the progress thread's spawn error
# string and the default build does not; the UCX builds load libucp and the
# libfabric build loads libfabric and not libucp.
#
# Builds (cargo build -p openshmem-c --release):
#   default           $CARGO_TARGET_DIR (default <repo>/target)
#   progress-thread   $CARGO_TARGET_DIR/conformance-progress-thread
#   libfabric         $CARGO_TARGET_DIR/conformance-libfabric  (FI_PREFIX)
# A failed build stops that configuration (BUILD FAIL), so no suite can run
# against a library left over from an earlier build.
#
# Results ($RESULTS_DIR, default <repo>/docs/conformance):
#   <label>.tsv   one row per suite, per test verdict and per launch:
#                 config suite test np result detail
#   <label>.json  the same rows nested, plus the run's metadata
#   <label>.md    generated summary and pass list (tools/conformance_report.py)
# <label> is the full HEAD sha. The worktree must be clean outside
# docs/conformance/ (so the label names exactly the code that ran); with
# ALLOW_DIRTY=1 a dirty tree is run and labelled <sha>-dirty.
# Full logs and work directories stay in $OUT/<label> (default
# $TMPDIR/oshmem-conformance/<label>), not in the results.
#
# Environment: OSHRUN_LAUNCHER, LD_LIBRARY_PATH (PRRTE lib dir FIRST),
# PKG_CONFIG_PATH for UCX, FI_PREFIX (default ~/opt/libfabric), NPS (default
# "2 3 4"), LF_NPS (default "2 3"), CONFIGS (default "C1 C2 N1 L1"),
# SUITE_TIMEOUT (seconds per suite run, default 5400; a suite that hits it is
# recorded as TIMEOUT), OUT, RESULTS_DIR, ALLOW_DIRTY. OSHMEM_LIBDIR and
# UCX_TLS from the caller's environment are ignored: each row sets its own.
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$here/.." && pwd)
read -r -a nps <<< "${NPS:-2 3 4}"
read -r -a lf_nps <<< "${LF_NPS:-2 3}"
read -r -a configs <<< "${CONFIGS:-C1 C2 N1 L1}"
suite_timeout=${SUITE_TIMEOUT:-5400}
fi_prefix=${FI_PREFIX:-$HOME/opt/libfabric}
unset OSHMEM_LIBDIR UCX_TLS
# The tools need only Python's standard library. Clear PYTHONPATH and keep
# user site-packages out, so that no start-up hook (a sitecustomize or .pth
# that prints) can write into the checkers' output, which spec_examples.sh
# quotes verbatim in its verdicts.
unset PYTHONPATH
export PYTHONNOUSERSITE=1

sha=$(git -C "$root" rev-parse HEAD) || { echo "FAIL: $root is not a git checkout"; exit 2; }
label=$sha
dirty=$(git -C "$root" status --porcelain -- . ':(exclude)docs/conformance')
if [ -n "$dirty" ]; then
    if [ "${ALLOW_DIRTY:-0}" != 1 ]; then
        echo "FAIL: the worktree has changes outside docs/conformance/ (ALLOW_DIRTY=1 to run anyway):"
        echo "$dirty"
        exit 2
    fi
    label=$sha-dirty
fi
out=${OUT:-${TMPDIR:-/tmp}/oshmem-conformance}/$label
results=${RESULTS_DIR:-$root/docs/conformance}
base_target=${CARGO_TARGET_DIR:-$root/target}
rm -rf "$out"
mkdir -p "$out" "$results"
matrix=$out/matrix.tsv
: > "$matrix"
echo "conformance run $label -> $out (results: $results)"

# ------------------------------------------------------------- metadata
{
    echo "commit	$sha"
    echo "label	$label"
    echo "date	$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host	$(uname -n) $(uname -m) Linux $(uname -r), $(nproc) cpus"
    echo "nps	${nps[*]}"
    echo "lf_nps	${lf_nps[*]}"
    echo "launcher	${OSHRUN_LAUNCHER:-prterun} ($("${OSHRUN_LAUNCHER:-prterun}" --version 2>&1 | grep -m1 .))"
    echo "cc	$(${CC:-cc} --version 2>&1 | head -1)"
    echo "rustc	$(rustc --version 2>&1)"
    echo "ld_library_path	${LD_LIBRARY_PATH:-}"
} > "$out/meta.tsv"

# row <config> <suite> <result> <log> <suite-out> <libdir> <linkage> <summary>
row() { printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >> "$matrix"; }

# build <name> <target-dir> <cargo args...>: sets $libdir, or returns 1.
build() {
    local name=$1 tgt=$2 log=$out/build-$1.log
    shift 2
    echo "== build $name ($tgt)"
    if ! CARGO_TARGET_DIR=$tgt cargo build --manifest-path "$root/Cargo.toml" \
        -p openshmem-c --release "$@" > "$log" 2>&1; then
        echo "BUILD FAIL $name: see $log"; tail -n 5 "$log"
        return 1
    fi
    libdir=$tgt/release
    [ -f "$libdir/libopenshmem.so" ] || { echo "BUILD FAIL $name: no $libdir/libopenshmem.so"; return 1; }
    return 0
}

# identity <name> <lib> <ld path>: the library is the build it claims to be.
identity() {
    local name=$1 lib=$2 ldp=$3 marker deps
    marker=$(grep -c -a 'could not spawn the progress thread' "$lib")
    deps=$(LD_LIBRARY_PATH=$ldp ldd "$lib")
    case $name in
        default) [ "$marker" -eq 0 ] && grep -q libucp <<< "$deps" ;;
        progress-thread) [ "$marker" -gt 0 ] && grep -q libucp <<< "$deps" ;;
        libfabric) grep -q libfabric <<< "$deps" && ! grep -q libucp <<< "$deps" ;;
    esac || { echo "IDENTITY FAIL $name: $lib (progress-thread marker=$marker)"; return 1; }
    echo "identity $name: progress-thread marker=$marker; $(grep -oE '(libucp|libfabric)[^ ]* => [^ ]*' <<< "$deps" | head -1)"
    echo "lib_$name	$lib; $(grep -oE '(libucp|libfabric)[^ ]* => [^ ]*' <<< "$deps" | head -1)" >> "$out/meta.tsv"
}

# linkage <dir> <libdir> <ld path>: prints "<ok>/<total>"; returns 1 on any bad binary.
linkage() {
    local dir=$1 lib=$2 ldp=$3 ok=0 n=0 f rp res
    while IFS= read -r f; do
        readelf -h "$f" > /dev/null 2>&1 || continue
        n=$((n + 1))
        rp=$(readelf -d "$f" | sed -n 's/.*Library runpath: \[\(.*\)\]$/\1/p')
        res=$(LD_LIBRARY_PATH=$ldp ldd "$f" | sed -n 's/^[[:space:]]*libopenshmem\.so => \([^ ]*\) .*/\1/p')
        if [ "$rp" = "$lib" ] && [ "$res" = "$lib/libopenshmem.so" ]; then
            ok=$((ok + 1))
        else
            echo "  linkage BAD: $f runpath='$rp' libopenshmem => '$res'" >&2
        fi
    done < <(find "$dir" -type f -perm -u+x ! -name '*.log' 2> /dev/null)
    echo "$ok/$n"
    [ "$ok" -eq "$n" ]
}

# suite <config> <suite> <libdir> <ld path> <command...>: runs one suite with
# the configuration's environment already exported by the caller.
suite() {
    local cfg=$1 name=$2 lib=$3 ldp=$4
    shift 4
    local sout=$out/$cfg/$name log=$out/$cfg/$name.log rc result link=- link_ok=0 summary
    mkdir -p "$sout"
    echo "-- $cfg $name"
    if [ "$lib" = - ]; then
        # A tool that builds and links its own libraries (progress_matrix.sh).
        OUT=$sout LD_LIBRARY_PATH=$ldp \
            timeout --kill-after=30 "$suite_timeout" "$@" > "$log" 2>&1 < /dev/null
        rc=$?
    else
        OUT=$sout OSHMEM_LIBDIR=$lib LD_LIBRARY_PATH=$ldp \
            timeout --kill-after=30 "$suite_timeout" "$@" > "$log" 2>&1 < /dev/null
        rc=$?
        link=$(linkage "$sout" "$lib" "$ldp" 2>> "$log")
        link_ok=$?
    fi
    case $rc in
        0) result=OK ;;
        124|137) result=TIMEOUT ;;
        *) result=FAIL ;;
    esac
    [ "$link_ok" -eq 0 ] || result=LINKAGE
    summary=$(grep -E '^[0-9]+/[0-9]+ (pass|implemented)|^(spec_examples|sos_tests): ' "$log" | tr '\n' ' ')
    [ -n "$summary" ] || summary="rc=$rc"
    row "$cfg" "$name" "$result" "$log" "$sout" "$lib" "$link" "${summary% }"
    printf '   %-8s %s (rc=%s, linkage %s)\n' "$result" "${summary% }" "$rc" "$link"
}

matrix_suites() { # <config> <libdir> <ld path>
    local cfg=$1 lib=$2 ldp=$3
    suite "$cfg" symbols "$lib" "$ldp" python3 "$here/tools/symbol_audit.py" "$lib/libopenshmem.so"
    suite "$cfg" spec_examples "$lib" "$ldp" "$here/tools/spec_examples.sh" "${nps[@]}"
    suite "$cfg" sos_unit "$lib" "$ldp" env SOS_SUITE=unit "$here/tools/sos_tests.sh" "${nps[@]}"
    suite "$cfg" sos_spec_example "$lib" "$ldp" env SOS_SUITE=spec-example "$here/tools/sos_tests.sh" "${nps[@]}"
    suite "$cfg" smoke "$lib" "$ldp" "$here/tools/dvm_smoke.sh" "${nps[@]}"
}

ucx_ldp=${LD_LIBRARY_PATH:-}
lf_ldp=$fi_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
declare -A libdir_of

want() { [[ " ${configs[*]} " == *" $1 "* ]]; }

if want C1 || want N1; then
    if build default "$base_target" && identity default "$libdir/libopenshmem.so" "$ucx_ldp"; then
        libdir_of[default]=$libdir
    fi
fi
if want C2; then
    if build progress-thread "$base_target/conformance-progress-thread" --features progress-thread &&
        identity progress-thread "$libdir/libopenshmem.so" "$ucx_ldp"; then
        libdir_of[progress-thread]=$libdir
    fi
fi
if want L1; then
    if FI_PREFIX=$fi_prefix LD_LIBRARY_PATH=$lf_ldp build libfabric "$base_target/conformance-libfabric" \
        --no-default-features --features libfabric &&
        identity libfabric "$libdir/libopenshmem.so" "$lf_ldp"; then
        libdir_of[libfabric]=$libdir
    fi
fi

# ------------------------------------------------------------- the rows
if [ -n "${libdir_of[default]:-}" ]; then
    echo "== H harness negative checks"
    suite H sos_negative "${libdir_of[default]}" "$ucx_ldp" env -u UCX_TLS "$here/tools/sos_tests_negative.sh"
else
    row H sos_negative BUILDFAIL - - - - "default build failed"
fi

echo "== P passive-progress matrix"
(unset UCX_TLS; export TRANSPORTS=ucx; suite P progress_matrix - "$ucx_ldp" "$here/tools/progress_matrix.sh" "${nps[@]}")

for cfg in "${configs[@]}"; do
    case $cfg in
        C1|N1)
            lib=${libdir_of[default]:-}
            [ -n "$lib" ] || { row "$cfg" build BUILDFAIL "$out/build-default.log" - - - "default build failed"; continue; }
            echo "== $cfg default build, UCX_TLS=$([ "$cfg" = C1 ] && echo '(unset)' || echo tcp,self)"
            if [ "$cfg" = C1 ]; then
                (unset UCX_TLS; matrix_suites "$cfg" "$lib" "$ucx_ldp")
            else
                (export UCX_TLS=tcp,self; matrix_suites "$cfg" "$lib" "$ucx_ldp")
            fi ;;
        C2)
            lib=${libdir_of[progress-thread]:-}
            [ -n "$lib" ] || { row C2 build BUILDFAIL "$out/build-progress-thread.log" - - - "progress-thread build failed"; continue; }
            echo "== C2 progress-thread build, UCX_TLS=tcp,self"
            (export UCX_TLS=tcp,self; unset OPENSHMEM_RS_PROGRESS_THREAD; matrix_suites C2 "$lib" "$ucx_ldp") ;;
        L1)
            lib=${libdir_of[libfabric]:-}
            [ -n "$lib" ] || { row L1 build BUILDFAIL "$out/build-libfabric.log" - - - "libfabric build failed"; continue; }
            echo "== L1 libfabric build, FI_PROVIDER='tcp;ofi_rxm'"
            (export FI_PROVIDER='tcp;ofi_rxm'
             suite L1 smoke "$lib" "$lf_ldp" "$here/tools/dvm_smoke.sh" "${lf_nps[@]}") ;;
        *) echo "FAIL: unknown configuration '$cfg' in CONFIGS"; exit 2 ;;
    esac
done

# ------------------------------------------------------------ the report
python3 "$here/tools/conformance_report.py" "$out" "$results" || { echo "FAIL: report generation"; exit 2; }

# Gated rows: H, P, C1, C2, L1 (N1 is recorded only).
fail=0
while IFS=$'\t' read -r cfg name result _; do
    [ "$cfg" = N1 ] && continue
    [ "$result" = OK ] || { fail=1; echo "gated row not OK: $cfg $name $result"; }
done < "$matrix"
[ "$fail" -eq 0 ] && echo "conformance_run: OK ($label)" || echo "conformance_run: FAIL ($label)"
exit "$fail"
