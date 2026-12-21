#!/usr/bin/env bash
# conformance_run.sh — the OpenSHMEM 1.4 C-language conformance evidence
# matrix (#58 for 1.3, #149 for 1.4) in one command, with its results written
# under docs/conformance/ named by the commit they were produced from.
#
# Usage: openshmem-c/tools/conformance_run.sh       (exit 0 = every gated row OK)
#
# Configurations (the Phase 6 claim configurations C1-C4, N1, N2, plus the
# MULTIPLE configurations M1 and M3 of slice 27, gated since the 1.4 claim):
#   C1  claim     default build, UCX default transport selection (UCX_TLS
#                 unset: sysv/posix + cma between the PEs of one host)
#   C2  claim     `progress-thread` build, UCX_TLS=tcp,self
#   N1  recorded  default build, UCX_TLS=tcp,self: documented as NOT
#                 conformant (§Execution Model, progress of OpenSHMEM
#                 operations on a transport without one-sided offload).
#                 Results are recorded, never gated; every launch runs under
#                 the suites' own timeout(1) limits.
#   C3  claim     libfabric `progress-thread` build, FI_PROVIDER='tcp;ofi_rxm'
#                 (the provider grants FI_PROGRESS_MANUAL; the library's
#                 progress thread serves peers), OPENSHMEM_RS_FI_PROGRESS and
#                 OPENSHMEM_RS_PROGRESS_THREAD unset.
#   C4  claim     libfabric default build, FI_PROVIDER='tcp;ofi_rxm',
#                 OPENSHMEM_RS_FI_PROGRESS=auto (provider progress, kept only
#                 when init's self-test verifies it).
#   N2  recorded  libfabric default build, FI_PROVIDER='tcp;ofi_rxm', MANUAL
#                 progress (OPENSHMEM_RS_FI_PROGRESS unset): documented as NOT
#                 conformant for the same §Progress reason as N1 (#59
#                 decision). Recorded, never gated.
#   M1  claim     the C2 library (`progress-thread` build), UCX_TLS=tcp,self,
#                 run against an --enable-mt UCX: LD_LIBRARY_PATH starts with
#                 $MT_UCX_PREFIX/lib (default ~/.local/ucx-mt), and the
#                 library must resolve libucp there (BUILD FAIL otherwise; its
#                 ucx_info -v / -b ENABLE_MT and configure flags go into the
#                 metadata). The programs call
#                 shmem_init_thread(SHMEM_THREAD_MULTIPLE) (#152, slice 27).
#                 The progress thread stays on: on tcp a PE whose every user
#                 thread is inside a PRIVATE-context fetch does not progress
#                 incoming AMOs otherwise. Gated (#149).
#   M3  claim     the C3 library (libfabric `progress-thread` build),
#                 FI_PROVIDER='tcp;ofi_rxm' (an FI_THREAD_SAFE grant: the
#                 SafeDomain stack), OPENSHMEM_RS_FI_PROGRESS /
#                 OPENSHMEM_RS_PROGRESS_THREAD unset; the same programs.
#                 Gated (#149).
#   M1 and M3 use the same libopenshmem as C2 and C3 (decision D5: MULTIPLE
#   is a different init, not a different binary), so their thread_level
#   suite also checks that shmem_init on that library still provides
#   FUNNELED. A configuration whose transport does not grant MULTIPLE on
#   this host records thread_level as NOTRUN with the provided level, and
#   its other suites as NOTRUN; a NOTRUN row is never a pass, so a gated M
#   row that could not run fails the run.
#   OMP_NUM_THREADS is the caller's (unset: libgomp's default, one thread
#   per online cpu); the metadata records it.
# Suites per M1/M3 configuration:
#   thread_level      tests-c/query_thread.c with SMA_DEBUG=1 at $NPS, one
#                     process per mode: `init` (shmem_init) must provide
#                     FUNNELED and `multiple` (init_thread(MULTIPLE)) must
#                     provide MULTIPLE; every PE's debug lines must name the
#                     provided and requested levels and show the progress
#                     thread started.
#   spec_ctx          SPEC_VERSION=1.4 THREAD_LEVEL=MULTIPLE ONLY=shmem_ctx
#                     tools/spec_examples.sh $NPS: the specification's
#                     shmem_ctx.c (OpenMP, SHMEM_CTX_PRIVATE,
#                     shmem_atomic_fetch_inc), built with -fopenmp.
#   sos_multiple145   SOS_SUITE=multiple145 tools/sos_tests.sh $NPS: SOS
#                     v1.4.5 mt_a2a, mt_contention, mt_lock_test, mt_membar,
#                     threading, thread_wait, web and spec-example/shmem_ctx
#                     (list spec/expected-fail-sos-multiple145.txt).
# C1 and C3 also run one recorded, not gated suite,
#   serialized        tests-c/query_thread.c `serialized` with SMA_DEBUG=1
#                     at $NPS: init_thread(SERIALIZED) provides SERIALIZED,
#                     shmem_query_thread agrees, and every PE's debug line
#                     names it (decision D5: the same binary as the
#                     FUNNELED claim).
# Suites per C1/C2/N1/C3/C4/N2 configuration, each one an existing tool run
# unchanged (the specification and SOS programs here request at most FUNNELED,
# except a MULTIPLE program, which is DEFERred or out of the suite; the smoke
# also runs its own thread-level probes):
#   symbols           tools/symbol_audit.py <that build's libopenshmem.so>
#                     (the v1.4 inventory, 901 routines, plus the v1.3
#                     baseline of 226)
#   spec_examples     tools/spec_examples.sh $NPS        (1.3 example_code,
#                     still a subset of the 1.4 surface, decision D6)
#   spec_examples14   SPEC_VERSION=1.4 tools/spec_examples.sh $NPS (1.4
#                     example_code; shmem_ctx.c requests MULTIPLE and is
#                     DEFERred here: it runs in M1/M3's spec_ctx)
#   sos_unit          tools/sos_tests.sh $NPS                    (SOS v1.3.5 test/unit)
#   sos_unit145       SOS_SUITE=unit145 tools/sos_tests.sh $NPS  (SOS v1.4.5 test/unit,
#                     the in-scope class of spec/sos145-scope.txt)
#   sos_spec_example  SOS_SUITE=spec-example tools/sos_tests.sh $NPS (SOS v1.4.5)
#   smoke             tools/dvm_smoke.sh $NPS
# The libfabric configurations (C3 C4 N2) first run one more suite,
#   init_mode         examples/hello.c at $NPS with SMA_DEBUG=1: every PE's
#                     init lines must show the progress and quiet mode the
#                     configuration names (C3: data progress Manual + "progress
#                     thread started on the default context only"; C4: data
#                     progress Auto + "FI_PROGRESS_AUTO
#                     verified", no thread; N2: data progress Manual, no thread,
#                     no AUTO; all three: quiet = FI_DELIVERY_COMPLETE). PE 0's
#                     lines at the first np are also recorded in the metadata
#                     (init_mode_<config>), so the results name what really ran.
# plus two rows outside the matrix:
#   H  tools/sos_tests_negative.sh against the default build (the SOS
#      harness's refusal and verdict rules still hold);
#   P  tools/progress_matrix.sh $NPS with TRANSPORTS="ucx libfabric" (#61,
#      #59; its own four builds): one gated row, every one of its rows must
#      match its expected verdict. The UCX rows run on this run's
#      LD_LIBRARY_PATH; progress_matrix.sh itself prepends $FI_PREFIX/lib for
#      its libfabric builds and rows. The default-build UCX_TLS=tcp,self row
#      and the default-build libfabric tcp;ofi_rxm row must FAIL with the
#      test's designed no-progress status. None of the suites above has a PE
#      compute outside the library while a peer waits on it, so these two
#      rows are the N1 and N2 non-conformance evidence, and the
#      progress-thread / FI_PROGRESS=auto libfabric rows (plus their
#      tests-c/remote_completion.c rows) are C3's and C4's §Progress and
#      remote-completion evidence.
#
# Linkage. oshcc bakes OSHMEM_LIBDIR into each binary's RUNPATH at link time,
# so every suite of a configuration runs with OSHMEM_LIBDIR set to that
# configuration's build, and every ELF binary the suite produced is then
# checked: its RUNPATH must be exactly that directory and ldd (under the
# suite's own LD_LIBRARY_PATH, which outranks RUNPATH) must resolve
# libopenshmem.so to the file in it. A binary that fails either check fails
# the suite (LINKAGE). Each library is also checked to be the build it claims
# to be: the progress-thread builds contain the progress thread's spawn error
# string and the default builds do not; the UCX builds load libucp and the
# libfabric builds load libfabric and not libucp.
#
# Builds (cargo build -p openshmem-c --release):
#   default           $CARGO_TARGET_DIR (default <repo>/target)
#   progress-thread   $CARGO_TARGET_DIR/conformance-progress-thread
#   libfabric         $CARGO_TARGET_DIR/conformance-libfabric  (FI_PREFIX;
#                     --no-default-features --features libfabric)
#   libfabric-progress-thread
#                     $CARGO_TARGET_DIR/conformance-libfabric-progress-thread
#                     (FI_PREFIX; --no-default-features
#                     --features libfabric,progress-thread)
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
# SPEC_DIR (a specification checkout holding v1.3 74902a8 and v1.4 bc79f9a,
# default ~/projects/openshmem-spec; tools/spec_examples.sh),
# PKG_CONFIG_PATH for UCX, FI_PREFIX (default ~/opt/libfabric; its lib dir is
# prepended to LD_LIBRARY_PATH for the libfabric builds and rows), NPS
# (default "2 3 4", every configuration), CONFIGS (default
# "C1 C2 N1 C3 C4 N2 M1 M3"; the metadata records the list, and a run on a
# narrower list says so in its last line), SUITE_TIMEOUT (seconds per suite run, default 5400; a
# suite that hits it is recorded as TIMEOUT), OUT, RESULTS_DIR, ALLOW_DIRTY,
# MT_UCX_PREFIX (M1's --enable-mt UCX, default ~/.local/ucx-mt),
# OMP_NUM_THREADS (M1/M3's OpenMP programs; unset = libgomp's default).
# OSHMEM_LIBDIR and UCX_TLS from the caller's environment are ignored: each
# row sets its own; the libfabric rows also set FI_PROVIDER and their own
# OPENSHMEM_RS_FI_PROGRESS / OPENSHMEM_RS_FI_QUIET /
# OPENSHMEM_RS_PROGRESS_THREAD (unset unless the configuration names it).
#
# Gated rows: H, P, C1, C2, C3, C4, M1, M3 (N1 and N2 are recorded only, and
# so is the serialized suite of C1 and C3).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$here/.." && pwd)
read -r -a nps <<< "${NPS:-2 3 4}"
all_configs="C1 C2 N1 C3 C4 N2 M1 M3"
read -r -a configs <<< "${CONFIGS:-$all_configs}"
for c in "${configs[@]}"; do
    [[ " $all_configs " == *" $c "* ]] || { echo "FAIL: unknown configuration '$c' in CONFIGS (want some of: $all_configs)"; exit 2; }
done
suite_timeout=${SUITE_TIMEOUT:-5400}
fi_prefix=${FI_PREFIX:-$HOME/opt/libfabric}
mt_ucx=${MT_UCX_PREFIX:-$HOME/.local/ucx-mt}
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
    echo "configs	${configs[*]}"
    echo "launcher	${OSHRUN_LAUNCHER:-prterun} ($("${OSHRUN_LAUNCHER:-prterun}" --version 2>&1 | grep -m1 .))"
    echo "cc	$(${CC:-cc} --version 2>&1 | head -1)"
    echo "rustc	$(rustc --version 2>&1)"
    echo "fi_info	$fi_prefix/bin/fi_info ($("$fi_prefix/bin/fi_info" --version 2>&1 | grep -m1 '^libfabric:'))"
    echo "ld_library_path	${LD_LIBRARY_PATH:-}"
    echo "omp_num_threads	${OMP_NUM_THREADS:-unset (libgomp default: one thread per online cpu, $(nproc))}"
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
        libfabric) [ "$marker" -eq 0 ] && grep -q libfabric <<< "$deps" && ! grep -q libucp <<< "$deps" ;;
        libfabric-progress-thread)
            [ "$marker" -gt 0 ] && grep -q libfabric <<< "$deps" && ! grep -q libucp <<< "$deps" ;;
        *) false ;;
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
        77) # only thread_probe exits 77: the transport did not grant the level
            case $name in thread_level|serialized) result=NOTRUN ;; *) result=FAIL ;; esac ;;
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
    suite "$cfg" spec_examples14 "$lib" "$ldp" env SPEC_VERSION=1.4 "$here/tools/spec_examples.sh" "${nps[@]}"
    suite "$cfg" sos_unit "$lib" "$ldp" env SOS_SUITE=unit "$here/tools/sos_tests.sh" "${nps[@]}"
    suite "$cfg" sos_unit145 "$lib" "$ldp" env SOS_SUITE=unit145 "$here/tools/sos_tests.sh" "${nps[@]}"
    suite "$cfg" sos_spec_example "$lib" "$ldp" env SOS_SUITE=spec-example "$here/tools/sos_tests.sh" "${nps[@]}"
    suite "$cfg" smoke "$lib" "$ldp" "$here/tools/dvm_smoke.sh" "${nps[@]}"
}

# init_mode_probe <here> <expect> <np...>: the libfabric configurations'
# init_mode suite (run by `suite` under timeout, with OUT, OSHMEM_LIBDIR,
# LD_LIBRARY_PATH and the configuration's environment exported). Builds
# examples/hello.c, runs it with SMA_DEBUG=1 at every np, and requires every
# PE's init lines to show the expected mode:
#   thread  data progress Manual, "progress thread started on the default
#           context only", no AUTO line
#   auto    data progress Auto, "FI_PROGRESS_AUTO verified", no thread line
#   manual  data progress Manual, neither line
# and, in every mode, quiet = FI_DELIVERY_COMPLETE. Prints each PE's lines as
# "MODE np<N> <line>" and one "PASS|FAIL np<N> init_mode <PE 0's lines,
# joined with ' // '>".
init_mode_probe() {
    local here=$1 expect=$2 np pe log rc lines ok fail=0 detail
    shift 2
    "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$OUT/hello" "$here/examples/hello.c" ||
        { echo "BUILD FAIL hello"; return 1; }
    for np in "$@"; do
        log=$OUT/hello.np$np.log
        SMA_DEBUG=1 timeout 120 "$here/bin/oshrun" -np "$np" "$OUT/hello" > "$log" 2>&1 < /dev/null
        rc=$?
        ok=$([ "$rc" -eq 0 ] && echo 1 || echo 0)
        detail=""
        for ((pe = 0; pe < np; pe++)); do
            lines=$(sed -n "s/^.*openshmem\[debug\] pe $pe: \(init: \(libfabric provider\|FI_PROGRESS_AUTO verified\|progress thread\).*\)$/\1/p" "$log")
            while IFS= read -r l; do [ -n "$l" ] && echo "MODE np$np pe$pe: $l"; done <<< "$lines"
            grep -q 'quiet = FI_DELIVERY_COMPLETE,' <<< "$lines" || ok=0
            case $expect in
                thread)
                    grep -q 'data progress Manual (OPENSHMEM_RS_FI_PROGRESS=manual)' <<< "$lines" &&
                        grep -q '^init: progress thread started on the default context only' <<< "$lines" &&
                        ! grep -q 'FI_PROGRESS_AUTO verified' <<< "$lines" || ok=0 ;;
                auto)
                    grep -q 'data progress Auto (OPENSHMEM_RS_FI_PROGRESS=auto)' <<< "$lines" &&
                        grep -q '^init: FI_PROGRESS_AUTO verified' <<< "$lines" &&
                        ! grep -q '^init: progress thread started' <<< "$lines" || ok=0 ;;
                manual)
                    grep -q 'data progress Manual (OPENSHMEM_RS_FI_PROGRESS=manual)' <<< "$lines" &&
                        ! grep -q 'FI_PROGRESS_AUTO verified\|^init: progress thread' <<< "$lines" || ok=0 ;;
                *) ok=0 ;;
            esac
            [ "$pe" -eq 0 ] && detail=$(awk 'NR > 1 { printf " // " } { printf "%s", $0 }' <<< "$lines")
        done
        [ "$ok" -eq 1 ] || fail=1
        echo "$([ "$ok" -eq 1 ] && echo PASS || echo FAIL) np$np init_mode rc=$rc expect=$expect: $detail"
    done
    return "$fail"
}
export -f init_mode_probe

# thread_probe <here> <modes> <pt|nopt> <np...>: the M rows' thread_level
# suite and C1/C3's serialized suite (run by `suite` under timeout, with OUT,
# OSHMEM_LIBDIR, LD_LIBRARY_PATH and the configuration's environment
# exported). Builds tests-c/query_thread.c and runs each "<mode>:<level>" of
# <modes> (init, serialized or multiple; level 1 FUNNELED, 2 SERIALIZED, 3
# MULTIPLE) at every np with SMA_DEBUG=1, one process per mode (PMIx cannot
# re-init). A launch passes when it exits 0, every PE prints
# "query_thread <mode> provided=<level>" (query_thread.c also checks
# shmem_query_thread against it), every PE's debug lines say
# "init: thread level <LEVEL> (requested <REQUESTED>)" and, with pt, "init:
# progress thread started on the default context only". A launch whose
# init_thread provided a LOWER level than <level> (query_thread.c's
# "got=<n> expect=<level>" line, the same n on every PE) is NOTRUN, not FAIL:
# the transport did not grant the level here. Prints one
# "PASS|FAIL|NOTRUN np<N> query_thread/<mode> ..." line per launch; exits 1
# on any FAIL, else 77 on any NOTRUN, else 0.
thread_probe() {
    local here=$1 modes=$2 pt=$3 np spec mode level name req log rc lines dbg prog ok got fail=0 notrun=0
    local -a args
    shift 3
    "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$OUT/query_thread" "$here/tests-c/query_thread.c" ||
        { echo "BUILD FAIL query_thread"; return 1; }
    for np in "$@"; do
        for spec in $modes; do
            mode=${spec%%:*} level=${spec#*:}
            case $level in 1) name=FUNNELED ;; 2) name=SERIALIZED ;; 3) name=MULTIPLE ;; *) return 1 ;; esac
            case $mode in
                init) req=FUNNELED args=(init) ;;
                serialized) req=SERIALIZED args=(serialized "$level") ;;
                multiple) req=MULTIPLE args=(multiple "$level") ;;
                *) echo "FAIL np$np query_thread/$mode unknown mode"; return 1 ;;
            esac
            log=$OUT/query_thread.$mode.np$np.log
            SMA_DEBUG=1 timeout 120 "$here/bin/oshrun" -np "$np" "$OUT/query_thread" "${args[@]}" > "$log" 2>&1 < /dev/null
            rc=$?
            lines=$(grep -c "^query_thread $mode provided=$level\$" "$log")
            dbg=$(grep -c "openshmem\[debug\] pe [0-9]*: init: thread level $name (requested $req)\$" "$log")
            prog=$(grep -c 'openshmem\[debug\] pe [0-9]*: init: progress thread started on the default context only' "$log")
            ok=1
            [ "$rc" -eq 0 ] && [ "$lines" -eq "$np" ] && [ "$dbg" -eq "$np" ] || ok=0
            if [ "$pt" = pt ]; then [ "$prog" -eq "$np" ] || ok=0; else [ "$prog" -eq 0 ] || ok=0; fi
            if [ "$ok" -eq 1 ]; then
                echo "PASS np$np query_thread/$mode provided=$level ($name) on $np/$np PEs, debug $dbg/$np, progress thread $prog/$np"
                continue
            fi
            got=$(sed -n "s/^query_thread: $mode: init_thread rc=0 got=\([0-9]*\) expect=$level\$/\1/p" "$log" | sort -u)
            if [ "$(wc -l <<< "$got")" -eq 1 ] && [ -n "$got" ] && [ "$got" -lt "$level" ] &&
                [ "$(grep -c "^query_thread: $mode: init_thread rc=0 got=$got expect=$level\$" "$log")" -eq "$np" ]; then
                notrun=1
                echo "NOTRUN np$np query_thread/$mode provided=$got, not $level ($name): the transport did not grant it on this host"
            else
                fail=1
                echo "FAIL np$np query_thread/$mode rc=$rc provided-lines=$lines/$np debug=$dbg/$np progress-thread=$prog/$np ($pt) ($log)"
            fi
        done
    done
    [ "$fail" -eq 0 ] || return 1
    [ "$notrun" -eq 0 ] || return 77
    return 0
}
export -f thread_probe

# m_config <config> <libdir> <ld path>: the MULTIPLE rows, in the caller's
# (subshell's) environment. thread_level first; when it is not OK (NOTRUN:
# MULTIPLE not granted here; or FAIL) the other suites are recorded NOTRUN
# with that reason and not run.
m_config() {
    local cfg=$1 lib=$2 ldp=$3 r s
    suite "$cfg" thread_level "$lib" "$ldp" bash -c 'thread_probe "$@"' thread_level "$here" "init:1 multiple:3" pt "${nps[@]}"
    r=$(awk -F'\t' -v c="$cfg" '$1 == c && $2 == "thread_level" { v = $3 } END { print v }' "$matrix")
    if [ "$r" != OK ]; then
        for s in spec_ctx sos_multiple145; do
            row "$cfg" "$s" NOTRUN - - "$lib" - "not run: thread_level is $r"
            echo "-- $cfg $s"
            echo "   NOTRUN   not run: thread_level is $r"
        done
        return
    fi
    suite "$cfg" spec_ctx "$lib" "$ldp" env SPEC_VERSION=1.4 THREAD_LEVEL=MULTIPLE ONLY=shmem_ctx \
        "$here/tools/spec_examples.sh" "${nps[@]}"
    suite "$cfg" sos_multiple145 "$lib" "$ldp" env SOS_SUITE=multiple145 "$here/tools/sos_tests.sh" "${nps[@]}"
}

# lf_config <config> <libdir> <expect>: the init_mode suite, then the matrix
# suites, in the caller's (subshell's) libfabric environment; PE 0's init
# lines at the first np go into the metadata as init_mode_<config>.
lf_config() {
    local cfg=$1 lib=$2 expect=$3 m
    suite "$cfg" init_mode "$lib" "$lf_ldp" bash -c 'init_mode_probe "$@"' init_mode "$here" "$expect" "${nps[@]}"
    m=$(sed -n "s/^[A-Z]* np${nps[0]} init_mode //p" "$out/$cfg/init_mode.log" | head -1)
    echo "init_mode_$cfg	${m:-(no init_mode line)}" >> "$out/meta.tsv"
    matrix_suites "$cfg" "$lib" "$lf_ldp"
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
if want C2 || want M1; then
    if build progress-thread "$base_target/conformance-progress-thread" --features progress-thread &&
        identity progress-thread "$libdir/libopenshmem.so" "$ucx_ldp"; then
        libdir_of[progress-thread]=$libdir
    fi
fi
if want C4 || want N2; then
    if FI_PREFIX=$fi_prefix LD_LIBRARY_PATH=$lf_ldp build libfabric "$base_target/conformance-libfabric" \
        --no-default-features --features libfabric &&
        identity libfabric "$libdir/libopenshmem.so" "$lf_ldp"; then
        libdir_of[libfabric]=$libdir
    fi
fi
if want C3 || want M3; then
    if FI_PREFIX=$fi_prefix LD_LIBRARY_PATH=$lf_ldp build libfabric-progress-thread \
        "$base_target/conformance-libfabric-progress-thread" \
        --no-default-features --features libfabric,progress-thread &&
        identity libfabric-progress-thread "$libdir/libopenshmem.so" "$lf_ldp"; then
        libdir_of[libfabric-progress-thread]=$libdir
    fi
fi

# ------------------------------------------------------------- the rows
if [ -n "${libdir_of[default]:-}" ]; then
    echo "== H harness negative checks"
    suite H sos_negative "${libdir_of[default]}" "$ucx_ldp" env -u UCX_TLS "$here/tools/sos_tests_negative.sh"
else
    row H sos_negative BUILDFAIL - - - - "default build failed"
fi

echo "== P passive-progress matrix (UCX and libfabric rows)"
(unset UCX_TLS FI_PROVIDER OPENSHMEM_RS_FI_PROGRESS OPENSHMEM_RS_FI_QUIET OPENSHMEM_RS_PROGRESS_THREAD
 export TRANSPORTS="ucx libfabric" FI_PREFIX=$fi_prefix
 suite P progress_matrix - "$ucx_ldp" "$here/tools/progress_matrix.sh" "${nps[@]}")

for cfg in "${configs[@]}"; do
    case $cfg in
        C1|N1)
            lib=${libdir_of[default]:-}
            [ -n "$lib" ] || { row "$cfg" build BUILDFAIL "$out/build-default.log" - - - "default build failed"; continue; }
            echo "== $cfg default build, UCX_TLS=$([ "$cfg" = C1 ] && echo '(unset)' || echo tcp,self)"
            if [ "$cfg" = C1 ]; then
                (unset UCX_TLS
                 matrix_suites "$cfg" "$lib" "$ucx_ldp"
                 suite C1 serialized "$lib" "$ucx_ldp" bash -c 'thread_probe "$@"' serialized "$here" "serialized:2" nopt "${nps[@]}")
            else
                (export UCX_TLS=tcp,self; matrix_suites "$cfg" "$lib" "$ucx_ldp")
            fi ;;
        C2)
            lib=${libdir_of[progress-thread]:-}
            [ -n "$lib" ] || { row C2 build BUILDFAIL "$out/build-progress-thread.log" - - - "progress-thread build failed"; continue; }
            echo "== C2 progress-thread build, UCX_TLS=tcp,self"
            (export UCX_TLS=tcp,self; unset OPENSHMEM_RS_PROGRESS_THREAD; matrix_suites C2 "$lib" "$ucx_ldp") ;;
        C3)
            lib=${libdir_of[libfabric-progress-thread]:-}
            [ -n "$lib" ] || { row C3 build BUILDFAIL "$out/build-libfabric-progress-thread.log" - - - "libfabric progress-thread build failed"; continue; }
            echo "== C3 libfabric progress-thread build, FI_PROVIDER='tcp;ofi_rxm'"
            (export FI_PROVIDER='tcp;ofi_rxm'
             unset OPENSHMEM_RS_FI_PROGRESS OPENSHMEM_RS_FI_QUIET OPENSHMEM_RS_PROGRESS_THREAD
             lf_config C3 "$lib" thread
             suite C3 serialized "$lib" "$lf_ldp" bash -c 'thread_probe "$@"' serialized "$here" "serialized:2" pt "${nps[@]}") ;;
        C4|N2)
            lib=${libdir_of[libfabric]:-}
            [ -n "$lib" ] || { row "$cfg" build BUILDFAIL "$out/build-libfabric.log" - - - "libfabric build failed"; continue; }
            echo "== $cfg libfabric build, FI_PROVIDER='tcp;ofi_rxm', OPENSHMEM_RS_FI_PROGRESS=$([ "$cfg" = C4 ] && echo auto || echo '(unset: manual)')"
            (export FI_PROVIDER='tcp;ofi_rxm'
             unset OPENSHMEM_RS_FI_PROGRESS OPENSHMEM_RS_FI_QUIET OPENSHMEM_RS_PROGRESS_THREAD
             if [ "$cfg" = C4 ]; then
                 export OPENSHMEM_RS_FI_PROGRESS=auto
                 lf_config C4 "$lib" auto
             else
                 lf_config N2 "$lib" manual
             fi) ;;
        M1)
            lib=${libdir_of[progress-thread]:-}
            [ -n "$lib" ] || { row M1 build BUILDFAIL "$out/build-progress-thread.log" - - - "progress-thread build failed"; continue; }
            m1_ldp=$mt_ucx/lib${ucx_ldp:+:$ucx_ldp}
            # The C2 library, loading the --enable-mt libucp: check it, and
            # record that UCX's version and build flags.
            ucp=$(LD_LIBRARY_PATH=$m1_ldp ldd "$lib/libopenshmem.so" |
                sed -n 's/^[[:space:]]*libucp\.so[^ ]* => \([^ ]*\) .*/\1/p' | head -1)
            case $ucp in
                "$mt_ucx"/lib/*) ;;
                *) row M1 build BUILDFAIL - - "$lib" - "libucp resolves to '${ucp:-?}', not $mt_ucx/lib (MT_UCX_PREFIX)"
                   echo "BUILD FAIL M1: libucp resolves to '${ucp:-?}', not $mt_ucx/lib"; continue ;;
            esac
            mtv=$(LD_LIBRARY_PATH=$mt_ucx/lib "$mt_ucx/bin/ucx_info" -v 2>&1)
            mtb=$(LD_LIBRARY_PATH=$mt_ucx/lib "$mt_ucx/bin/ucx_info" -b 2>&1)
            echo "ucx_M1	$ucp; $(grep -m1 'Library version' <<< "$mtv" | sed 's/^# //'); $(grep -m1 'define ENABLE_MT ' <<< "$mtb" | tr -s ' ' | sed 's/^#define //'); configured with $(grep -m1 'Configured with' <<< "$mtv" | sed 's/^# Configured with: //')" >> "$out/meta.tsv"
            echo "== M1 progress-thread build (the C2 library), UCX_TLS=tcp,self, libucp $ucp, init_thread(MULTIPLE)"
            (export UCX_TLS=tcp,self
             unset FI_PROVIDER OPENSHMEM_RS_PROGRESS_THREAD
             m_config M1 "$lib" "$m1_ldp") ;;
        M3)
            lib=${libdir_of[libfabric-progress-thread]:-}
            [ -n "$lib" ] || { row M3 build BUILDFAIL "$out/build-libfabric-progress-thread.log" - - - "libfabric progress-thread build failed"; continue; }
            echo "== M3 libfabric progress-thread build (the C3 library), FI_PROVIDER='tcp;ofi_rxm', init_thread(MULTIPLE)"
            (export FI_PROVIDER='tcp;ofi_rxm'
             unset UCX_TLS OPENSHMEM_RS_FI_PROGRESS OPENSHMEM_RS_FI_QUIET OPENSHMEM_RS_PROGRESS_THREAD
             m_config M3 "$lib" "$lf_ldp") ;;
        *) echo "FAIL: unknown configuration '$cfg' in CONFIGS"; exit 2 ;;
    esac
done

# ------------------------------------------------------------ the report
python3 "$here/tools/conformance_report.py" "$out" "$results" || { echo "FAIL: report generation"; exit 2; }

# Gated rows: H, P, C1, C2, C3, C4, M1, M3 (N1 and N2 are recorded only, and
# so is the serialized suite of C1 and C3). A NOTRUN, BUILDFAIL, TIMEOUT or
# LINKAGE row of a gated configuration fails the run like a FAIL.
fail=0
while IFS=$'\t' read -r cfg name result _; do
    case $cfg in N1|N2) continue ;; esac
    [ "$name" = serialized ] && continue
    [ "$result" = OK ] || { fail=1; echo "gated row not OK: $cfg $name $result"; }
done < "$matrix"
scope=""
[ "${configs[*]}" = "$all_configs" ] || scope="; partial run, CONFIGS=${configs[*]}: not every claim configuration ran"
[ "${nps[*]}" = "2 3 4" ] || scope="$scope; partial run, NPS=${nps[*]}"
[ "$fail" -eq 0 ] && echo "conformance_run: OK ($label$scope)" || echo "conformance_run: FAIL ($label$scope)"
exit "$fail"
