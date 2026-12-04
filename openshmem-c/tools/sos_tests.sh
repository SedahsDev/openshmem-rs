#!/usr/bin/env bash
# sos_tests.sh — build the Sandia OpenSHMEM (SOS) 1.3-era C unit tests with
# oshcc, run them on a PRRTE launch and compare the outcome with
# spec/expected-fail-sos.txt (local conformance gate, #83; second evidence leg
# of #58 next to tools/spec_examples.sh).
#
# Usage: openshmem-c/tools/sos_tests.sh [np ...]     (default: 2 3 4)
#
# Source: SOS tag v1.3.5 (commit 8dd35dc, 2018-01-31), the newest release of
# the SOS 1.3.x series, which implements OpenSHMEM 1.3; SOS 1.4.0 onwards
# targets OpenSHMEM 1.4 (contexts, thread levels, 1.4 routines in otherwise
# 1.3-shaped tests). The GitHub tag archive is downloaded once into $SOS_CACHE
# (default ~/.cache/openshmem-rs/sos-v1.3.5) and its sha256 is verified on
# EVERY run, as is the commit id git-archive embedded in it; a mismatch stops
# the run before anything is extracted (exit 2). Nothing in the tarball is
# executed: SOS's autogen.sh/configure/make are never run. Only the files under
# test/unit/ that tools/sos_tests.tsv lists are extracted, each one's sha256
# must match the table (the bytes that were read and inspected), and the table
# must list exactly the files test/unit/ holds, or nothing is built (exit 2).
#
# Per in-scope test (tools/sos_tests.tsv gives its PE-count rule, timeout,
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
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (the PRRTE lib
# dir FIRST so its libpmix wins), OSHMEM_LIBDIR (oshcc's library dir, e.g. the
# libfabric target), SOS_CACHE, SOS_TARBALL (use this already-downloaded file;
# it is verified like the cached one), OUT (work dir, default
# $TMPDIR/oshmem-c-sos-tests), EXPECTED_FAIL (alternative list), FLAKY_RUNS,
# ONLY (a space-separated subset of test names to build and run; verdicts are
# then limited to those tests).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
tag=v1.3.5
commit=8dd35dc5f101652df88e1a15fbd6c326b032c31c
url=https://github.com/Sandia-OpenSHMEM/SOS/archive/refs/tags/$tag.tar.gz
tar_sha256=d116c60f57d24efd8a5a0f9acd481dbac6838bb73365a3462835b6d2191daa77
prefix=SOS-${tag#v}/test/unit
table=$here/tools/sos_tests.tsv
xfail_file=${EXPECTED_FAIL:-$here/spec/expected-fail-sos.txt}
cache=${SOS_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/openshmem-rs/sos-$tag}
out=${OUT:-${TMPDIR:-/tmp}/oshmem-c-sos-tests}
noise_re="endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out"
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3 4)
only=${ONLY:-}
flaky_runs=${FLAKY_RUNS:-5}

rm -rf "$out/src" "$out/obj" "$out/bin" "$out/log" "$out/run"
mkdir -p "$out/src" "$out/obj" "$out/bin" "$out/log" "$out/run"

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
echo "sos: $tag @ ${commit:0:7} ($tarball, sha256 verified)"

# --------------------------------------------------------------- the table
names=() files=() rules=() timeouts=() rcs=() fres=()
declare -A in_table sum_of scope
while read -r file sum rule rest; do
    case $file in ''|'#'*) continue ;; esac
    if [ -n "${in_table[$file]:-}" ]; then
        echo "FAIL: tools/sos_tests.tsv lists $file twice"; exit 2
    fi
    in_table[$file]=1 sum_of[$file]=$sum
    if [ "$rule" = out ]; then
        [ -n "$rest" ] || { echo "FAIL: tools/sos_tests.tsv out-of-scope row $file gives no reason"; exit 2; }
        scope[$file]=out
        continue
    fi
    read -r tmo rc fre _ <<< "$rest"
    if ! [[ $rule =~ ^[1-9][0-9]*\+?$ && $tmo =~ ^[1-9][0-9]*$ && $rc =~ ^[0-9]+$ && -n $fre ]]; then
        echo "FAIL: tools/sos_tests.tsv row $file: want <nps N or N+> <timeout s> <rc> <fail_re or ->, got '$rule $rest'"
        exit 2
    fi
    case $file in *.c) ;; *) echo "FAIL: in-scope row $file is not a C file"; exit 2 ;; esac
    scope[$file]=in
    names+=("${file%.c}") files+=("$file") rules+=("$rule") timeouts+=("$tmo")
    rcs+=("$rc") fres+=("$fre")
done < "$table"

# The table must cover exactly the files test/unit/ holds at the pinned commit.
sos_files=$(tar -tzf "$tarball" "$prefix/" 2>/dev/null | sed -n "s|^$prefix/||p" | grep -v '/' | grep -v '^$' | sort)
table_files=$(printf '%s\n' "${!in_table[@]}" | sort)
if [ "$sos_files" != "$table_files" ]; then
    echo "FAIL: tools/sos_tests.tsv does not list exactly the files in test/unit/:"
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
    echo "FAIL: cannot extract test/unit from $tarball"; exit 2; }
for f in "${!in_table[@]}"; do
    got=$(sha256sum "$out/extract/$prefix/$f" | cut -d' ' -f1)
    if [ "$got" != "${sum_of[$f]}" ]; then
        echo "FAIL: test/unit/$f sha256 $got does not match the inspected ${sum_of[$f]}; refusing to build"
        exit 2
    fi
    [ "${scope[$f]}" = in ] && cp "$out/extract/$prefix/$f" "$out/src/$f"
done
nout=$(printf '%s\n' "${scope[@]}" | grep -c '^out$')
echo "verified ${#in_table[@]} test/unit files against tools/sos_tests.tsv: ${#names[@]} in scope, $nout out of scope"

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
        echo "FAIL: $xfail_file lists '$name' twice"; exit 2
    fi
    case $stage in
        compile|link|run|flaky) ;;
        *) echo "FAIL: $xfail_file entry '$name' has stage '$stage' (want compile, link, run or flaky)"; exit 2 ;;
    esac
    [ -n "$reason" ] || { echo "FAIL: $xfail_file entry '$name' gives no reason"; exit 2; }
    xstage[$name]=$stage
    xreason[$name]=$reason   # only whole-line comments: reasons cite "#NN"
done < "$xfail_file"

fail=0
for name in "${!xstage[@]}"; do
    if [ "${scope[$name.c]:-}" != in ]; then
        echo "FAIL: expected-fail-sos.txt lists '$name', which is not an in-scope SOS test"
        fail=1
    fi
done
if [ -n "$only" ]; then
    for name in $only; do
        if [ "${scope[$name.c]:-}" != in ]; then
            echo "FAIL: ONLY names '$name', which is not an in-scope SOS test"; exit 2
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
    if ! "$here/bin/oshcc" -O2 -c -o "$out/obj/$name.o" "$src" > "$clog" 2>&1; then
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
            printf '%-7s %s  <- listed in expected-fail-sos.txt but passes: delete the entry\n' STALE "$name" ;;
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
echo "$npass/$nsel pass, $nxfail expected-fail, $nskip skipped, $nout out of scope (SOS $tag; np ${nps[*]}; logs in $out)"
[ "$fail" -eq 0 ] && echo "sos_tests: OK" || echo "sos_tests: FAIL"
exit "$fail"
