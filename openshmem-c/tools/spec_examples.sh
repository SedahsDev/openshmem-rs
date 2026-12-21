#!/usr/bin/env bash
# spec_examples.sh — build and run the OpenSHMEM specification's C example
# programs on a PRRTE launch and compare the outcome with the expected-fail
# list (local conformance gate; 1.3 #66, 1.4 #129).
#
# Usage: openshmem-c/tools/spec_examples.sh [np ...]     (default: 2 3 4)
#        SPEC_VERSION=1.4 openshmem-c/tools/spec_examples.sh [np ...]
#
# SPEC_VERSION picks the example set. The default is 1.3. The 1.4 claim in
# docs/CONFORMANCE.md (#149) runs both sets: tools/conformance_run.sh runs
# the 1.3 set (still a subset of the 1.4 surface, decision D6) and the 1.4
# set in every matrix configuration:
#
#   version  commit   C files  table                      lists (spec/)
#   1.3      74902a8  26       tools/spec_examples.tsv    expected-fail-examples.txt
#                                                         ignored-examples.txt
#   1.4      bc79f9a  30       tools/spec_examples14.tsv  expected-fail-examples14.txt
#                                                         ignored-examples14.txt
#
# Sources: the C programs (and the two documented-output listings) in
# example_code/ of openshmem-org/specification at that commit. They are read
# with `git show <commit>:example_code/<file>` from $SPEC_DIR (default
# ~/projects/openshmem-spec; nothing is checked out there), or copied from
# $SPEC_DIR/example_code/ when SPEC_DIR is not a git checkout holding that
# commit. 1.3 only: with no usable SPEC_DIR the commit is fetched into
# $SPEC_CACHE (default ~/.cache/openshmem-rs/specification-74902a8). 1.4
# never fetches: it sets GIT_NO_LAZY_FETCH=1 (so a blobless clone cannot
# reach the network either) and exits 2 when SPEC_DIR holds neither the
# commit nor an example_code/ directory (a directory without the commit's
# bytes exits 2 at the sha256 check instead). Every file's
# sha256 must match the table before anything is built: the harness only
# ever runs the exact bytes that were inspected. The table must list exactly
# the C files example_code/ holds at that commit, and the output checkers
# must pass their self-test, or nothing runs (exit 2).
#
# Per example (the table gives its PE-count rule, timeout, expected job
# status, output check and, in the 1.4 table, the thread level it requests):
#   0. an example whose `thread` level is above THREAD_LEVEL (the level the
#      run's configuration provides: SINGLE, FUNNELED, SERIALIZED or
#      MULTIPLE; default FUNNELED, what shmem_init provides under decision
#      D1) is DEFERred: sha256-verified, never built or run, and counted as
#      neither pass nor fail. Its expected-fail entry, if any, is judged only
#      by a run that builds it;
#   1. compile with `oshcc -O2 -DSHMEM_NO_DEPRECATION_WARNINGS
#      -Werror=deprecated-declarations -c` in the compiler's default C
#      dialect, under LC_ALL=C (ASCII quotes in the diagnostics). The opt-out
#      macro is decision D3's: shmem.h declares the 49 deprecated routines
#      SHMEM_DEPRECATED (#128) and the examples still call some, so the macro
#      must silence them, and -Werror=deprecated-declarations makes a broken
#      opt-out fail here. The pair discriminates: with this shmem.h a call of
#      shmem_int_fadd fails under -Werror=deprecated-declarations alone and
#      compiles once -DSHMEM_NO_DEPRECATION_WARNINGS is added (gcc 14.2).
#      There is no other -Werror (the sources are the specification's, not
#      ours; warnings stay in the compile log). tools/spec_examples14_xfail.py
#      reads the `cflags` array below, so its objects are built the same
#      way. That is the compile stage;
#      then link with `oshcc -lm` (link stage; a routine libopenshmem does
#      not export yet fails here). An example whose source holds an
#      `#pragma omp` line (1.4: shmem_ctx.c only, which also requests
#      MULTIPLE and is DEFERred below THREAD_LEVEL=MULTIPLE) is compiled
#      and linked with -fopenmp as well (#152). oshcc must define _OPENMP
#      under -fopenmp (exit 2 otherwise) and the linked binary must load
#      libgomp (a link-stage failure otherwise): without OpenMP the pragma
#      is ignored and the program runs on one thread, which would pass
#      vacuously. OpenMP is a test dependency only; libopenshmem never
#      links it;
#   2. run it through oshrun at every requested np its rule admits (others
#      are SKIPped), each launch in a fresh empty directory, under
#      timeout(1). A run PASSes when the job status equals the table's rc
#      (124 = the job hung), there are zero teardown-noise lines (the
#      dvm_smoke.sh patterns), zero "openshmem:" library diagnostics, and the
#      printed stdout passes `tools/spec_examples_check.py --spec <version>`;
#   3. the example passes when it built and every run passed.
# A compile or link failure records the SHMEM names it misses: the quoted
# `shmem_*` / `SHMEM_*` identifiers in the compile errors (the compilers'
# "did you mean" suggestions dropped) or the undefined references at link,
# sorted and comma-joined ("-" for a run failure).
# Then, the same discipline as symbol_audit.py:
#   * an unlisted example that fails                        -> FAIL
#   * a listed example that passes (stale entry)            -> STALE, FAIL
#     (delete its line in the change that makes it pass)
#   * a listed example that fails at another stage, or
#     misses other names, than its entry records           -> FAIL, with a
#     NOTE giving the entry to write instead
#   * a listed name that is not one of the version's
#     examples                                              -> FAIL
#   * an entry with an unknown stage or no reason           -> exit 2
# The ignored list names examples that are permanently out of scope (a bug in
# the spec example itself, so no conforming library can pass it). They are
# sha256-verified like the rest but never built or run, are reported as
# IGNORE, and do not count as pass or expected-fail. A name may not be both
# ignored and expected-fail, and must be one of the version's examples.
#
# Environment: SPEC_VERSION, THREAD_LEVEL, OSHRUN_LAUNCHER (prterun path),
# LD_LIBRARY_PATH (the PRRTE lib dir FIRST so its libpmix wins), OSHMEM_LIBDIR
# (oshcc's library dir; e.g. the libfabric target), SPEC_DIR, SPEC_CACHE, OUT
# (work dir, default $TMPDIR/oshmem-c-spec-examples, "14" appended for 1.4),
# ONLY (space-separated example names: build and judge only those; used by
# tools/spec_examples_negative.sh), TABLE / EXPECTED_FAIL / IGNORED
# (alternative table and lists). The output checker runs with PYTHONPATH
# unset, so no start-up hook can print into the verdicts.
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
spec_version=${SPEC_VERSION:-1.3}
case $spec_version in
    1.3) commit=74902a804a11dd91278eaa36adcf857510aa0c88 suffix= may_fetch=1 ;;
    1.4) commit=bc79f9a13a00452a8d4c87683d59213797722631 suffix=14 may_fetch=0
         export GIT_NO_LAZY_FETCH=1 ;;
    *) echo "FAIL: SPEC_VERSION='$spec_version' is not one of: 1.3 1.4"; exit 2 ;;
esac
remote=https://github.com/openshmem-org/specification
spec_dir=${SPEC_DIR:-$HOME/projects/openshmem-spec}
table=${TABLE:-$here/tools/spec_examples$suffix.tsv}
checker=$here/tools/spec_examples_check.py
xfail_file=${EXPECTED_FAIL:-$here/spec/expected-fail-examples$suffix.txt}
ignored_file=${IGNORED:-$here/spec/ignored-examples$suffix.txt}
xfail_base=$(basename "$xfail_file") ignored_base=$(basename "$ignored_file")
out=${OUT:-${TMPDIR:-/tmp}/oshmem-c-spec-examples$suffix}
only=${ONLY:-}
noise_re="endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out"
cflags=(-O2 -DSHMEM_NO_DEPRECATION_WARNINGS -Werror=deprecated-declarations)
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3 4)

level_rank() { # <level>: the order of the SHMEM_THREAD_* levels (§Thread Support)
    case $1 in
        SINGLE) echo 0 ;;
        FUNNELED) echo 1 ;;
        SERIALIZED) echo 2 ;;
        MULTIPLE) echo 3 ;;
        *) return 1 ;;
    esac
}
thread_level=${THREAD_LEVEL:-FUNNELED}
provided=$(level_rank "$thread_level") || {
    echo "FAIL: THREAD_LEVEL='$thread_level' is not one of: SINGLE FUNNELED SERIALIZED MULTIPLE"; exit 2; }

rm -rf "$out/src" "$out/obj" "$out/bin" "$out/log" "$out/run" "$out/xfail"
mkdir -p "$out/src" "$out/obj" "$out/bin" "$out/log" "$out/run"

# ------------------------------------------------------------- the sources
mode=
if git -C "$spec_dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
    mode=git
elif [ -d "$spec_dir/example_code" ]; then
    # Copy the files from the directory as they are. This includes a git
    # checkout that lacks the pinned commit: it is not refused here, but by
    # the sha256 check below (exit 2) unless its example_code/ holds exactly
    # the pinned bytes. Nothing is fetched on this path either.
    mode=dir
elif [ "$may_fetch" -eq 1 ]; then
    spec_dir=${SPEC_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/openshmem-rs/specification-74902a8}
    if ! git -C "$spec_dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
        echo "fetching $remote @ $commit into $spec_dir"
        mkdir -p "$spec_dir"
        git -C "$spec_dir" init -q &&
            git -C "$spec_dir" fetch -q --depth 1 "$remote" "$commit" || {
            echo "FAIL: cannot fetch the specification at $commit"; exit 2; }
    fi
    mode=git
else
    echo "FAIL: SPEC_DIR=$spec_dir holds neither commit ${commit:0:7} (tag v$spec_version) nor an"
    echo "      example_code/ directory. The $spec_version examples are never fetched: point"
    echo "      SPEC_DIR at a local clone of $remote that has the tag."
    exit 2
fi
echo "examples: $spec_dir ($mode @ ${commit:0:7}, v$spec_version; THREAD_LEVEL=$thread_level)"

fetch() { # <file>: copy example_code/<file> at the pinned commit into $out/src
    local f=$1 try
    for try in 1 2 3; do # retried: ~/projects reads can fail transiently
        if [ "$mode" = git ]; then
            git -C "$spec_dir" show "$commit:example_code/$f" > "$out/src/$f" 2>/dev/null && return 0
        else
            cp "$spec_dir/example_code/$f" "$out/src/$f" 2>/dev/null && return 0
        fi
        sleep 1
    done
    return 1
}

names=() files=() rules=() timeouts=() rcs=() checks=() threads=()
while read -r file rule tmo rc check sum thread _; do
    case $file in ''|'#'*) continue ;; esac
    if ! fetch "$file"; then
        echo "FAIL: cannot read example_code/$file at $commit"; exit 2
    fi
    got=$(sha256sum "$out/src/$file" | cut -d' ' -f1)
    if [ "$got" != "$sum" ]; then
        echo "FAIL: example_code/$file sha256 $got does not match the inspected $sum; refusing to build"
        exit 2
    fi
    case $file in *.c) ;; *) continue ;; esac
    thread=${thread:--}   # the 1.3 table has no thread column
    if [ "$thread" != - ] && ! level_rank "$thread" > /dev/null; then
        echo "FAIL: $file has thread level '$thread' (want - or one of SINGLE FUNNELED SERIALIZED MULTIPLE)"
        exit 2
    fi
    names+=("${file%.c}") files+=("$file") rules+=("$rule") timeouts+=("$tmo")
    rcs+=("$rc") checks+=("$check") threads+=("$thread")
done < "$table"
echo "verified ${#names[@]} C examples + documented outputs against $(basename "$table")"
# The table must cover exactly the C programs the pinned example_code/ holds.
if [ "$mode" = git ]; then
    spec_c=$(git -C "$spec_dir" ls-tree --name-only "$commit" example_code/ | sed -n 's|^example_code/||; /\.c$/p' | sort)
else
    spec_c=$(cd "$spec_dir/example_code" && ls -- *.c | sort)
fi
table_c=$(printf '%s\n' "${files[@]}" | sort)
if [ "$spec_c" != "$table_c" ]; then
    echo "FAIL: $(basename "$table") does not list exactly the C files in example_code/:"
    diff <(echo "$spec_c") <(echo "$table_c")
    exit 2
fi
# The output checkers must accept the outputs they claim and reject
# corrupted ones before their verdicts on real runs mean anything.
env -u PYTHONPATH python3 "$checker" --spec "$spec_version" --self-test "$out/src" ||
    { echo "FAIL: output checker self-test"; exit 2; }
# The 1.4 expected-fail list is generated, not hand-written. The generator
# compiles every example with oshcc and this run's cflags and reads the
# objects' undefined symbols against the libopenshmem oshcc links, so it
# needs the built library. A planted list (EXPECTED_FAIL set,
# tools/spec_examples_negative.sh) skips the check.
if [ "$spec_version" = 1.4 ] && [ -z "${EXPECTED_FAIL:-}" ]; then
    env -u PYTHONPATH SPEC_DIR="$spec_dir" python3 "$here/tools/spec_examples14_xfail.py" \
        --src "$out/src" --work "$out/xfail" --check || {
        echo "FAIL: expected-fail-examples14.txt does not match tools/spec_examples14_xfail.py"
        exit 2
    }
fi

is_example() { # <name>
    local n
    for n in "${names[@]}"; do [ "$n" = "$1" ] && return 0; done
    return 1
}

# ------------------------------------------------------ expected-fail list
# Format: <example> <stage> <names> <reason> (see the list's header).
declare -A xstage xnames xreason
while read -r name stage missing reason; do
    case $name in ''|'#'*) continue ;; esac
    case $stage in
        compile|link|run) ;;
        *) echo "FAIL: $xfail_base: entry '$name' has stage '$stage' (want compile, link or run)"; exit 2 ;;
    esac
    if [ -z "$reason" ]; then
        echo "FAIL: $xfail_base: entry '$name' needs <names> and a <reason> after its stage"; exit 2
    fi
    xstage[$name]=$stage
    xnames[$name]=$missing
    xreason[$name]=$reason   # only whole-line comments: reasons cite "#NN"
done < "$xfail_file"

fail=0
for name in "${!xstage[@]}"; do
    if ! is_example "$name"; then
        echo "FAIL: $xfail_base lists '$name', which is not a $spec_version C example"
        fail=1
    fi
done

# ---------------------------------------------------------- ignored list
declare -A ignored
while read -r name reason; do
    case $name in ''|'#'*) continue ;; esac
    ignored[$name]=$reason
done < "$ignored_file"
for name in "${!ignored[@]}"; do
    if ! is_example "$name"; then
        echo "FAIL: $ignored_base lists '$name', which is not a $spec_version C example"
        fail=1
    fi
    if [ -n "${xstage[$name]:-}" ]; then
        echo "FAIL: '$name' is in both $ignored_base and $xfail_base"
        fail=1
    fi
done

for name in $only; do
    is_example "$name" || { echo "FAIL: ONLY names '$name', which is not a $spec_version C example"; exit 2; }
done

admits() { # <rule> <np>
    case $1 in
        even) [ $(($2 % 2)) -eq 0 ] ;;
        *+) [ "$2" -ge "${1%+}" ] ;;
        *) return 1 ;;
    esac
}

compile_names() { # <compile log>: the SHMEM names quoted in its error lines
    # LC_ALL=C matches spec_examples14_xfail.py's name order.
    grep -E "error:" "$1" | sed -E "s/[;,] did you mean [^?]*\?//g" |
        grep -oE "['\"]_?(shmem|SHMEM)_[A-Za-z0-9_]*['\"]" | tr -d "'\"" |
        LC_ALL=C sort -u | paste -sd, -
}

# ------------------------------------------------------- build and run
declare -A outcome stage detail missed
linked_reported=0
for i in "${!names[@]}"; do
    name=${names[$i]} src=$out/src/${files[$i]} bin=$out/bin/${names[$i]}
    if [ -n "$only" ] && ! [[ " $only " == *" $name "* ]]; then
        outcome[$name]=unselected
        continue
    fi
    if [ -n "${ignored[$name]:-}" ]; then
        outcome[$name]=ignored
        printf '%-6s %-27s %s\n' IGNORE "$name" "${ignored[$name]}"
        continue
    fi
    if [ "${threads[$i]}" != - ] && [ "$(level_rank "${threads[$i]}")" -gt "$provided" ]; then
        outcome[$name]=deferred
        printf '%-6s %-27s %s\n' DEFER "$name" \
            "requests SHMEM_THREAD_${threads[$i]}; this run provides $thread_level (THREAD_LEVEL)"
        continue
    fi
    clog=$out/log/$name.compile.log llog=$out/log/$name.link.log
    # OpenMP examples (see step 1 above): -fopenmp at compile and link.
    ompflags=()
    if grep -q '^[[:space:]]*#[[:space:]]*pragma[[:space:]]\+omp' "$src"; then
        if [ -z "${omp_checked:-}" ]; then
            omp_macros=$(LC_ALL=C "$here/bin/oshcc" -fopenmp -dM -E -x c /dev/null 2>/dev/null)
            if ! grep -q '^#define _OPENMP ' <<< "$omp_macros"; then
                echo "FAIL: oshcc -fopenmp does not define _OPENMP; $name would run single-threaded"
                exit 2
            fi
            omp_checked=1
        fi
        ompflags=(-fopenmp)
    fi
    if ! LC_ALL=C "$here/bin/oshcc" "${cflags[@]}" "${ompflags[@]}" -c -o "$out/obj/$name.o" "$src" > "$clog" 2>&1; then
        outcome[$name]=fail stage[$name]=compile
        missed[$name]=$(compile_names "$clog")
        detail[$name]=$(grep -m1 -E "error:" "$clog" | sed 's/^[^:]*:[0-9]*:[0-9]*: //')
        printf '%-6s %-27s %s (%s)\n' CCFAIL "$name" "compile: missing ${missed[$name]:--}: ${detail[$name]}" "$clog"
        continue
    fi
    if ! LC_ALL=C "$here/bin/oshcc" -O2 "${ompflags[@]}" -o "$bin" "$out/obj/$name.o" -lm > "$llog" 2>&1; then
        outcome[$name]=fail stage[$name]=link
        missed[$name]=$(grep -o "undefined reference to \`[^']*'" "$llog" |
            sed "s/undefined reference to \`//; s/'\$//" | LC_ALL=C sort -u | paste -sd, -)
        detail[$name]="undefined ${missed[$name]:-?}"
        printf '%-6s %-27s %s (%s)\n' LDFAIL "$name" "link: ${detail[$name]}" "$llog"
        continue
    fi
    if [ ${#ompflags[@]} -gt 0 ]; then
        deps=$(ldd "$bin" 2>&1)
        if ! grep -q libgomp <<< "$deps"; then
            outcome[$name]=fail stage[$name]=link missed[$name]=-
            detail[$name]="built with -fopenmp but does not load libgomp"
            printf '%-6s %-27s %s (%s)\n' LDFAIL "$name" "link: ${detail[$name]}" "$llog"
            continue
        fi
    fi
    if [ "$linked_reported" -eq 0 ]; then
        # Which libopenshmem the binaries run against (RUNPATH + resolution).
        echo "linkage: $(readelf -d "$bin" | grep -oE 'Library r(un)?path: \[[^]]*\]' | head -1)"
        echo "         $(ldd "$bin" | grep -m1 -oE 'libopenshmem[^ ]* => [^ ]*')"
        linked_reported=1
    fi
    ran=0 bad=0 notes=""
    for np in "${nps[@]}"; do
        if ! admits "${rules[$i]}" "$np"; then
            printf '%-6s np%-2s %-22s (needs np %s)\n' SKIP "$np" "$name" "${rules[$i]}"
            continue
        fi
        ran=1
        rundir=$out/run/$name.np$np
        mkdir -p "$rundir"
        (cd "$rundir" && timeout --kill-after=10 "${timeouts[$i]}" \
            "$here/bin/oshrun" -np "$np" "$bin" > stdout 2> stderr < /dev/null)
        rc=$?
        noise=$(cat "$rundir/stdout" "$rundir/stderr" | grep -c -E "$noise_re")
        diag=$(cat "$rundir/stdout" "$rundir/stderr" | grep -c "^openshmem:")
        why=""
        [ "$rc" -eq "${rcs[$i]}" ] || why+="rc=$rc want ${rcs[$i]}$([ "$rc" -eq 124 ] && echo ' (hang)'); "
        [ "$noise" -eq 0 ] || why+="noise=$noise; "
        [ "$diag" -eq 0 ] || why+="openshmem diagnostics=$diag; "
        if [ "${checks[$i]}" != none ]; then
            if ! msg=$(env -u PYTHONPATH python3 "$checker" --spec "$spec_version" \
                    "$name" "$np" "$rundir/stdout" "$out/src"); then
                why+="${msg:-output check failed}; "
            fi
        fi
        if [ -n "$why" ]; then
            bad=1 notes+="np$np: ${why%; } | "
            printf '%-6s np%-2s %-22s %s (%s)\n' FAIL "$np" "$name" "${why%; }" "$rundir"
        else
            printf '%-6s np%-2s %-22s rc=%s output=%s (%s)\n' PASS "$np" "$name" "$rc" "${checks[$i]}" "$rundir"
        fi
    done
    if [ "$ran" -eq 0 ]; then
        outcome[$name]=skip
    elif [ "$bad" -eq 0 ]; then
        outcome[$name]=pass
    else
        outcome[$name]=fail stage[$name]=run detail[$name]=${notes% | } missed[$name]=-
    fi
done

# ------------------------------------------------------------- verdicts
echo
npass=0 nxfail=0 nskip=0 nign=0 ndefer=0 nunsel=0
for i in "${!names[@]}"; do
    name=${names[$i]}
    listed=${xstage[$name]:-}
    case ${outcome[$name]}/${listed:+listed} in
        pass/)
            npass=$((npass + 1))
            printf '%-7s %s\n' pass "$name" ;;
        pass/listed)
            fail=1
            printf '%-7s %s  <- listed in %s but passes: delete the entry\n' STALE "$name" "$xfail_base" ;;
        fail/)
            fail=1
            printf '%-7s %s  <- %s failure, not listed: %s\n' FAIL "$name" "${stage[$name]}" "${detail[$name]}" ;;
        fail/listed)
            now=${missed[$name]:--}
            if [ "${stage[$name]}" = "$listed" ] && [ "$now" = "${xnames[$name]}" ]; then
                nxfail=$((nxfail + 1))
                printf '%-7s %s  (%s, missing %s: %s)\n' xfail "$name" "$listed" "$now" "${xreason[$name]}"
            else
                fail=1
                printf '%-7s %s  <- listed as %s missing %s, but fails at %s missing %s: %s\n' FAIL "$name" \
                    "$listed" "${xnames[$name]}" "${stage[$name]}" "$now" "${detail[$name]}"
                printf '%-7s %s  update the entry to: %s %s %s <reason>\n' NOTE "$name" "$name" "${stage[$name]}" "$now"
            fi ;;
        ignored/*)
            nign=$((nign + 1))
            printf '%-7s %s  (%s)\n' ignored "$name" "${ignored[$name]}" ;;
        skip/*)
            nskip=$((nskip + 1))
            printf '%-7s %s  (no requested np admitted by its rule)\n' skip "$name" ;;
        deferred/*)
            ndefer=$((ndefer + 1))
            printf '%-7s %s  (needs THREAD_LEVEL=%s%s)\n' deferred "$name" "${threads[$i]}" \
                "${listed:+; its $xfail_base entry is not judged by this run}" ;;
        unselected/*)
            nunsel=$((nunsel + 1)) ;;
    esac
done
echo
extra=""
[ "$ndefer" -eq 0 ] || extra+=", $ndefer deferred"
[ "$nunsel" -eq 0 ] || extra+=", $nunsel not selected"
echo "$npass/${#names[@]} pass, $nxfail expected-fail, $nign ignored, $nskip skipped$extra (v$spec_version; np ${nps[*]}; logs in $out)"
[ "$fail" -eq 0 ] && echo "spec_examples: OK" || echo "spec_examples: FAIL"
exit "$fail"
