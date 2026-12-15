#!/usr/bin/env bash
# sos_tests.sh — build the Sandia OpenSHMEM (SOS) C tests with oshcc, run them
# on a PRRTE launch and compare the outcome with an expected-fail list (local
# conformance gate, #83; second evidence leg of #58 next to
# tools/spec_examples.sh).
#
# Usage: [SOS_SUITE=unit|spec-example|unit145] openshmem-c/tools/sos_tests.sh [np ...]
#        (default suite: unit; default nps: 2 3 4)
#
# Suites (SOS_SUITE), each with its own pinned archive, table and list:
#   unit          test/unit/ of SOS tag v1.3.5 (commit 8dd35dc, 2018-01-31),
#                 the newest release of the SOS 1.3.x series, which implements
#                 OpenSHMEM 1.3; SOS 1.4.0 onwards targets OpenSHMEM 1.4
#                 (contexts, thread levels, 1.4 routines in otherwise
#                 1.3-shaped tests). Table tools/sos_tests.tsv, list
#                 spec/expected-fail-sos.txt.
#   spec-example  test/spec-example/ of SOS tag v1.4.5 (commit 1f89a0f,
#                 2020-02-24). No 1.3.x release has that directory: SOS
#                 created it (commit 68512de, 2019-11) from its 1.4 context
#                 tests and its shmemx team and wait/test tests, and v1.4.5
#                 is the first release that ships it. Table
#                 tools/sos_spec_example.tsv, list
#                 spec/expected-fail-sos-spec-example.txt. (The 1.3
#                 specification's own examples run in tools/spec_examples.sh.)
#   unit145       test/unit/ of that same v1.4.5 tarball (the pin in the
#                 spec-example arm is the only copy; repeating it keeps the
#                 set at one pair). The file list is spec/sos145-scope.txt,
#                 not a TSV and not TABLE: every unit/ line is sha256-verified,
#                 and only the in-scope class is built. needs-multiple,
#                 needs-shmemx, cxx, fortran, not-a-test and non-conforming
#                 are out of this suite (verified, never built). The one
#                 in-scope spec-example file stays on SOS_SUITE=spec-example;
#                 this suite is the unit directory, so the v1.3.5 unit suite
#                 is untouched. List spec/expected-fail-sos145.txt (EXPECTED_FAIL
#                 still overrides it). Compiles with -DSHMEM_NO_DEPRECATION_WARNINGS.
#                 query_thread.c is built with -DENABLE_THREADS, SOS's
#                 query_thread_funneled target (HAVE_PTHREADS,
#                 query_thread_funneled_CFLAGS); the plain query_thread target
#                 is not built. A stale expected-fail line fails the run, as
#                 for the other suites.
# The suite's GitHub tag archive is downloaded once into $SOS_CACHE (default
# ~/.cache/openshmem-rs/sos-<tag>) and its sha256 is verified on EVERY run, as
# is the commit id git-archive embedded in it; a mismatch stops the run before
# anything is extracted (exit 2). Nothing in the tarball is executed: SOS's
# autogen.sh/configure/make are never run. Only the files under the suite's
# directory that its table lists are extracted, each one's sha256 must match
# the table (the bytes that were read and inspected), and the table must list
# exactly the files that directory holds, or nothing is built (exit 2).
#
# Per in-scope test (the suite's table gives its PE-count rule, timeout,
# expected job status and failure pattern):
#   1. compile with `oshcc -O2 -c` in the compiler's default C dialect (which
#      must be C11 or later, or the c11_test_* programs compile to no-ops and
#      would pass vacuously: exit 2), no -Werror — the compile stage; then link
#      with `oshcc -lm` (link stage; a routine libopenshmem does not export yet
#      fails here and the missing symbols are printed);
#   2. run it with no arguments (the SOS defaults) through oshrun at every
#      requested np its rule admits (others are SKIPped), each launch in a
#      fresh empty directory, under timeout(1), with MAKELEVEL unset. A run
#      PASSes when the job status equals the table's rc (124 = the job hung),
#      there are zero teardown-noise lines (the dvm_smoke.sh patterns), zero
#      "openshmem:" library diagnostics, and the table's fail_re (if any) does
#      not match stdout/stderr;
#   3. the test passes when it built and every run passed.
# Then, the same discipline as spec_examples.sh / symbol_audit.py:
#   * an unlisted test that fails                          -> FAIL
#   * a listed test that passes (stale entry)              -> FAIL
#     (delete its line in the change that makes it pass)
#   * a listed name that is not an in-scope test           -> FAIL
#   * a listed test that fails at a different stage than its entry records is
#     reported as a NOTE (update the entry), not a failure.
# An entry whose stage is `flaky` (a run that fails on some launches only, the
# cause named in its reason) is launched FLAKY_RUNS (default 5) times per np: it
# is an expected failure while any launch fails and STALE when all of them pass.
# A flaky STALE is evidence only at the default np set (2 3 4, i.e. FLAKY_RUNS
# launches at each of three counts) against the default build (no
# progress-thread feature); a single-np run can pass every launch by chance,
# and a progress-thread library hides progress bugs that only the default
# build hits, so rerun the default build at the default nps before deleting
# the entry.
# A malformed table row or expected-fail entry (bad nps/timeout/rc, missing
# fail_re or reason, unknown stage, duplicate name) stops the run (exit 2).
# Out-of-scope rows (C++, Fortran, shmemx extensions, 1.4+ features,
# non-conforming usage) are sha256-verified but never extracted for building.
#
# Environment: SOS_SUITE, OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (the
# PRRTE lib dir FIRST so its libpmix wins), OSHMEM_LIBDIR (oshcc's library dir,
# e.g. the libfabric target), SOS_CACHE, SOS_TARBALL (use this
# already-downloaded file; it is verified like the cached one), OUT (work dir,
# default $TMPDIR/oshmem-c-sos-tests, with a -spec-example suffix for that
# suite), TABLE and EXPECTED_FAIL (alternative table / list, e.g. for the
# harness's negative checks, tools/sos_tests_negative.sh), FLAKY_RUNS, ONLY (a
# space-separated subset of test names to build and run; verdicts are then
# limited to those tests).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
suite=${SOS_SUITE:-unit}
case $suite in
    unit)
        tag=v1.3.5
        commit=8dd35dc5f101652df88e1a15fbd6c326b032c31c
        tar_sha256=d116c60f57d24efd8a5a0f9acd481dbac6838bb73365a3462835b6d2191daa77
        table_default=$here/tools/sos_tests.tsv
        xfail_default=$here/spec/expected-fail-sos.txt
        out_default=${TMPDIR:-/tmp}/oshmem-c-sos-tests ;;
    spec-example)
        tag=v1.4.5
        commit=1f89a0f04f1e303c09b3f482d1476adab1c21691
        tar_sha256=f30b5740e10b3758e5fc5ef081270f213e90f7e09567752be97287676d2b5fd6
        table_default=$here/tools/sos_spec_example.tsv
        xfail_default=$here/spec/expected-fail-sos-spec-example.txt
        out_default=${TMPDIR:-/tmp}/oshmem-c-sos-tests-spec-example ;;
    unit145)
        # Same pin as spec-example. sos145_scope_check.py requires exactly one
        # distinct (commit, sha256) pair; repeating the same values is that pair.
        tag=v1.4.5
        commit=1f89a0f04f1e303c09b3f482d1476adab1c21691
        tar_sha256=f30b5740e10b3758e5fc5ef081270f213e90f7e09567752be97287676d2b5fd6
        table_default=$here/spec/sos145-scope.txt
        xfail_default=$here/spec/expected-fail-sos145.txt
        out_default=${TMPDIR:-/tmp}/oshmem-c-sos-tests-unit145 ;;
    *)
        echo "FAIL: SOS_SUITE='$suite' (want unit, spec-example or unit145)"; exit 2 ;;
esac
# unit145 reads test/unit of the v1.4.5 tarball, not a test/unit145 directory.
if [ "$suite" = unit145 ]; then
    dir=test/unit
else
    dir=test/$suite
fi
url=https://github.com/Sandia-OpenSHMEM/SOS/archive/refs/tags/$tag.tar.gz
prefix=SOS-${tag#v}/$dir
table=${TABLE:-$table_default}
tname=$(basename "$table")
xfail_file=${EXPECTED_FAIL:-$xfail_default}
xname=$(basename "$xfail_file")
cache=${SOS_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/openshmem-rs/sos-$tag}
out=${OUT:-$out_default}
noise_re="endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out"
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3 4)
only=${ONLY:-}
flaky_runs=${FLAKY_RUNS:-5}

rm -rf "$out/src" "$out/obj" "$out/bin" "$out/log" "$out/run"
mkdir -p "$out/src" "$out/obj" "$out/bin" "$out/log" "$out/run"

# unit145's file list is the scope file. Emit the TSV the parser below already
# understands, so verify/build/verdict stay the path the unit suite uses.
# Non-default nps/timeout/fail_re are the v1.3.5 rules for tests whose PE guard
# or failure text is unchanged in v1.4.5. TABLE is ignored: the scope file is
# the list.
if [ "$suite" = unit145 ]; then
    scope_file=$here/spec/sos145-scope.txt
    [ -f "$scope_file" ] || { echo "FAIL: $scope_file does not exist"; exit 2; }
    unit145_rule() {
        case $1 in
            micro_unit_shmem.c|strided_put.c) printf '%s\n' "2 60 0 -" ;;
            sping.c) printf '%s\n' "2+ 120 0 -" ;;
            atomic_inc.c|set_lock.c) printf '%s\n' "2+ 60 0 bad.lock_cnt" ;;
            cswap.c) printf '%s\n' "2+ 60 0 total.*!=.expected" ;;
            pingpong.c|pingpong-short.c) printf '%s\n' "2+ 60 0 not.accessible" ;;
            shmalloc.c|shrealloc.c) printf '%s\n' "2+ 60 0 not.consistent" ;;
            to_all.c) printf '%s\n' "2+ 60 0 Failed" ;;
            *) printf '%s\n' "2+ 60 0 -" ;;
        esac
    }
    gen=$out/unit145.tsv
    : > "$gen"
    declare -A seen145
    ngen=0
    while read -r path sum cls reason; do
        case $path in ''|'#'*) continue ;; esac
        case $path in
            unit/*) file=${path#unit/} ;;
            *) continue ;;
        esac
        if [ -n "${seen145[$file]:-}" ]; then
            echo "FAIL: sos145-scope.txt lists unit/$file twice"; exit 2
        fi
        seen145[$file]=1
        ngen=$((ngen + 1))
        case $cls in
            in-scope|needs-multiple|needs-shmemx|cxx|fortran|not-a-test|non-conforming) ;;
            *) echo "FAIL: sos145-scope.txt unit/$file has unknown class '$cls'"; exit 2 ;;
        esac
        [ -n "$reason" ] || { echo "FAIL: sos145-scope.txt unit/$file gives no reason"; exit 2; }
        if [ "$cls" = in-scope ]; then
            printf '%s %s %s\n' "$file" "$sum" "$(unit145_rule "$file")" >> "$gen"
        else
            printf '%s %s out %s: %s\n' "$file" "$sum" "$cls" "$reason" >> "$gen"
        fi
    done < "$scope_file"
    [ "$ngen" -gt 0 ] || { echo "FAIL: $scope_file has no unit/ lines"; exit 2; }
    table=$gen
    tname=sos145-scope.txt
    echo "unit145: file list is $scope_file ($ngen unit files; only in-scope will be built)"
fi

# ------------------------------------------------------------ the tarball
tarball=${SOS_TARBALL:-$cache/SOS-$tag.tar.gz}
if [ ! -f "$tarball" ]; then
    if [ -n "${SOS_TARBALL:-}" ]; then
        echo "FAIL: SOS_TARBALL=$SOS_TARBALL does not exist"; exit 2
    fi
    echo "fetching $url into $cache"
    mkdir -p "$cache"
    # Download only; the archive is verified below before anything reads it.
    curl -fsSL --proto '=https' --tlsv1.2 -o "$tarball.part" "$url" &&
        mv "$tarball.part" "$tarball" || {
        rm -f "$tarball.part"; echo "FAIL: cannot download $url"; exit 2; }
fi
got=$(sha256sum "$tarball" | cut -d' ' -f1)
if [ "$got" != "$tar_sha256" ]; then
    echo "FAIL: $tarball sha256 $got does not match the pinned $tar_sha256; refusing to extract"
    exit 2
fi
if ! command -v git > /dev/null; then
    echo "FAIL: git is required to check the commit id $tarball was archived from"; exit 2
fi
id=$(gzip -dc "$tarball" | git get-tar-commit-id 2>/dev/null)
if [ "$id" != "$commit" ]; then
    echo "FAIL: $tarball was archived from commit '${id:-?}', not $commit"; exit 2
fi
echo "sos: $tag @ ${commit:0:7} $dir ($tarball, sha256 verified)"

# --------------------------------------------------------------- the table
names=() files=() rules=() timeouts=() rcs=() fres=()
declare -A in_table sum_of scope
while read -r file sum rule rest; do
    case $file in ''|'#'*) continue ;; esac
    if [ -n "${in_table[$file]:-}" ]; then
        echo "FAIL: $tname lists $file twice"; exit 2
    fi
    in_table[$file]=1 sum_of[$file]=$sum
    if [ "$rule" = out ]; then
        [ -n "$rest" ] || { echo "FAIL: $tname out-of-scope row $file gives no reason"; exit 2; }
        scope[$file]=out
        continue
    fi
    read -r tmo rc fre _ <<< "$rest"
    if ! [[ $rule =~ ^[1-9][0-9]*\+?$ && $tmo =~ ^[1-9][0-9]*$ && $rc =~ ^[0-9]+$ && -n $fre ]]; then
        echo "FAIL: $tname row $file: want <nps N or N+> <timeout s> <rc> <fail_re or ->, got '$rule $rest'"
        exit 2
    fi
    case $file in *.c) ;; *) echo "FAIL: in-scope row $file is not a C file"; exit 2 ;; esac
    scope[$file]=in
    names+=("${file%.c}") files+=("$file") rules+=("$rule") timeouts+=("$tmo")
    rcs+=("$rc") fres+=("$fre")
done < "$table"

# The table must cover exactly the files $dir/ holds at the pinned commit.
sos_files=$(tar -tzf "$tarball" "$prefix/" 2>/dev/null | sed -n "s|^$prefix/||p" | grep -v '/' | grep -v '^$' | sort)
table_files=$(printf '%s\n' "${!in_table[@]}" | sort)
if [ "$sos_files" != "$table_files" ]; then
    echo "FAIL: $tname does not list exactly the files in $dir/:"
    diff <(echo "$sos_files") <(echo "$table_files")
    exit 2
fi

# Extract every listed file (out-of-scope ones too, to verify their bytes) and
# check it against the inspected sha256 before any compiler sees it.
mkdir -p "$out/extract"
rm -rf "${out:?}/extract/"*
members=()
for f in "${!in_table[@]}"; do members+=("$prefix/$f"); done
tar -xzf "$tarball" -C "$out/extract" --no-same-owner --no-same-permissions "${members[@]}" || {
    echo "FAIL: cannot extract $dir from $tarball"; exit 2; }
for f in "${!in_table[@]}"; do
    got=$(sha256sum "$out/extract/$prefix/$f" | cut -d' ' -f1)
    if [ "$got" != "${sum_of[$f]}" ]; then
        echo "FAIL: $dir/$f sha256 $got does not match the inspected ${sum_of[$f]}; refusing to build"
        exit 2
    fi
    [ "${scope[$f]}" = in ] && cp "$out/extract/$prefix/$f" "$out/src/$f"
done
nout=$(printf '%s\n' "${scope[@]}" | grep -c '^out$')
echo "verified ${#in_table[@]} $dir files against $tname: ${#names[@]} in scope, $nout out of scope"

# The c11_test_* programs are empty unless the default dialect is C11+.
stdc=$("$here/bin/oshcc" -dM -E -x c /dev/null 2>/dev/null | sed -n 's/^#define __STDC_VERSION__ \([0-9]*\)L$/\1/p')
if [ -z "$stdc" ] || [ "$stdc" -lt 201112 ]; then
    echo "FAIL: oshcc's default C dialect (__STDC_VERSION__=${stdc:-?}) is older than C11; c11_test_* would pass vacuously"
    exit 2
fi
echo "dialect: __STDC_VERSION__=${stdc}L"

# ------------------------------------------------------ expected-fail list
declare -A xstage xreason
while read -r name stage reason; do
    case $name in ''|'#'*) continue ;; esac
    if [ -n "${xstage[$name]:-}" ]; then
        echo "FAIL: $xname lists '$name' twice"; exit 2
    fi
    case $stage in
        compile|link|run|flaky) ;;
        *) echo "FAIL: $xname entry '$name' has stage '$stage' (want compile, link, run or flaky)"; exit 2 ;;
    esac
    [ -n "$reason" ] || { echo "FAIL: $xname entry '$name' gives no reason"; exit 2; }
    xstage[$name]=$stage
    xreason[$name]=$reason   # only whole-line comments: reasons cite "#NN"
done < "$xfail_file"

fail=0
for name in "${!xstage[@]}"; do
    if [ "${scope[$name.c]:-}" != in ]; then
        echo "FAIL: $xname lists '$name', which is not an in-scope SOS $suite test"
        fail=1
    fi
done
if [ -n "$only" ]; then
    for name in $only; do
        if [ "${scope[$name.c]:-}" != in ]; then
            echo "FAIL: ONLY names '$name', which is not an in-scope SOS $suite test"; exit 2
        fi
    done
fi

admits() { # <rule> <np>
    case $1 in
        *+) [ "$2" -ge "${1%+}" ] ;;
        *) [ "$2" -eq "$1" ] ;;
    esac
}

# launch <row> <np> <rundir>: one oshrun launch in a fresh empty directory;
# sets $why to the reasons it failed ("" = the launch passed).
launch() {
    local i=$1 np=$2 rundir=$3 rc noise diag hits
    mkdir -p "$rundir"
    (cd "$rundir" && env -u MAKELEVEL timeout --kill-after=10 "${timeouts[$i]}" \
        "$here/bin/oshrun" -np "$np" "$out/bin/${names[$i]}" > stdout 2> stderr < /dev/null)
    rc=$?
    noise=$(cat "$rundir/stdout" "$rundir/stderr" | grep -c -E "$noise_re")
    diag=$(cat "$rundir/stdout" "$rundir/stderr" | grep -c "^openshmem:")
    why=""
    [ "$rc" -eq "${rcs[$i]}" ] || why+="rc=$rc want ${rcs[$i]}$([ "$rc" -eq 124 ] && echo ' (hang)'); "
    [ "$noise" -eq 0 ] || why+="noise=$noise; "
    [ "$diag" -eq 0 ] || why+="openshmem diagnostics=$diag; "
    if [ "${fres[$i]}" != - ]; then
        hits=$(cat "$rundir/stdout" "$rundir/stderr" | grep -c -E -- "${fres[$i]}")
        [ "$hits" -eq 0 ] || why+="fail_re '${fres[$i]}' matched $hits line(s); "
    fi
}

# ------------------------------------------------------- build and run
declare -A outcome stage detail
linked_reported=0
for i in "${!names[@]}"; do
    name=${names[$i]} src=$out/src/${files[$i]} bin=$out/bin/${names[$i]}
    if [ -n "$only" ] && ! [[ " $only " == *" $name "* ]]; then
        outcome[$name]=unselected
        continue
    fi
    clog=$out/log/$name.compile.log llog=$out/log/$name.link.log
    # unit and spec-example stay `oshcc -O2 -c`. unit145 adds the D3 opt-out,
    # and builds query_thread as SOS's query_thread_funneled target.
    cflags=(-O2)
    if [ "$suite" = unit145 ]; then
        cflags+=(-DSHMEM_NO_DEPRECATION_WARNINGS)
        [ "$name" = query_thread ] && cflags+=(-DENABLE_THREADS)
    fi
    if ! "$here/bin/oshcc" "${cflags[@]}" -c -o "$out/obj/$name.o" "$src" > "$clog" 2>&1; then
        outcome[$name]=fail stage[$name]=compile
        detail[$name]=$(grep -m1 -E "error:" "$clog" | sed 's/^[^:]*:[0-9]*:[0-9]*: //')
        printf '%-6s %-22s %s (%s)\n' CCFAIL "$name" "compile: ${detail[$name]}" "$clog"
        continue
    fi
    if ! "$here/bin/oshcc" -O2 -o "$bin" "$out/obj/$name.o" -lm > "$llog" 2>&1; then
        outcome[$name]=fail stage[$name]=link
        detail[$name]=$(grep -o "undefined reference to \`[^']*'" "$llog" |
            sed "s/undefined reference to \`//; s/'\$//" | sort -u | tr '\n' ' ')
        printf '%-6s %-22s %s (%s)\n' LDFAIL "$name" "link: undefined ${detail[$name]:-?}" "$llog"
        continue
    fi
    if [ "$linked_reported" -eq 0 ]; then
        # Which libopenshmem the binaries run against (RUNPATH + resolution).
        echo "linkage: $(readelf -d "$bin" | grep -oE 'Library r(un)?path: \[[^]]*\]' | head -1)"
        echo "         $(ldd "$bin" | grep -m1 -oE 'libopenshmem[^ ]* => [^ ]*')"
        linked_reported=1
    fi
    # A `flaky` entry is launched $flaky_runs times per np: it stays an
    # expected failure while at least one launch fails, and goes STALE when
    # every launch passes.
    runs=1
    [ "${xstage[$name]:-}" = flaky ] && runs=$flaky_runs
    ran=0 bad=0 notes=""
    for np in "${nps[@]}"; do
        if ! admits "${rules[$i]}" "$np"; then
            printf '%-6s np%-2s %-19s (needs np %s)\n' SKIP "$np" "$name" "${rules[$i]}"
            continue
        fi
        ran=1
        for ((k = 1; k <= runs; k++)); do
            rundir=$out/run/$name.np$np rtag=""
            if [ "$runs" -gt 1 ]; then rundir+=.run$k rtag=" [run $k/$runs]"; fi
            launch "$i" "$np" "$rundir"
            if [ -n "$why" ]; then
                bad=1 notes+="np$np$rtag: ${why%; } | "
                printf '%-6s np%-2s %-19s %s%s (%s)\n' FAIL "$np" "$name" "${why%; }" "$rtag" "$rundir"
            else
                printf '%-6s np%-2s %-19s rc=0%s (%s)\n' PASS "$np" "$name" "$rtag" "$rundir"
            fi
        done
    done
    if [ "$ran" -eq 0 ]; then
        outcome[$name]=skip
    elif [ "$bad" -eq 0 ]; then
        outcome[$name]=pass
    else
        outcome[$name]=fail stage[$name]=run detail[$name]=${notes% | }
        [ "$runs" -gt 1 ] && stage[$name]=flaky
    fi
done

# ------------------------------------------------------------- verdicts
echo
npass=0 nxfail=0 nskip=0 nsel=0
for name in "${names[@]}"; do
    [ "${outcome[$name]}" = unselected ] && continue
    nsel=$((nsel + 1))
    listed=${xstage[$name]:-}
    case ${outcome[$name]}/${listed:+listed} in
        pass/)
            npass=$((npass + 1))
            printf '%-7s %s\n' pass "$name" ;;
        pass/listed)
            fail=1
            printf '%-7s %s  <- listed in %s but passes: delete the entry\n' STALE "$name" "$xname" ;;
        fail/)
            fail=1
            printf '%-7s %s  <- %s failure, not listed: %s\n' FAIL "$name" "${stage[$name]}" "${detail[$name]}" ;;
        fail/listed)
            nxfail=$((nxfail + 1))
            printf '%-7s %s  (%s: %s)\n' xfail "$name" "$listed" "${xreason[$name]}"
            if [ "${stage[$name]}" != "$listed" ]; then
                printf '%-7s %s  now fails at %s (listed: %s): %s — update the entry\n' NOTE "$name" \
                    "${stage[$name]}" "$listed" "${detail[$name]}"
            fi ;;
        skip/*)
            nskip=$((nskip + 1))
            printf '%-7s %s  (no requested np admitted by its rule)\n' skip "$name" ;;
    esac
done
echo
echo "$npass/$nsel pass, $nxfail expected-fail, $nskip skipped, $nout out of scope (SOS $tag $dir; np ${nps[*]}; logs in $out)"
[ "$fail" -eq 0 ] && echo "sos_tests: OK" || echo "sos_tests: FAIL"
exit "$fail"
