#!/usr/bin/env bash
# spec_examples.sh — build and run the OpenSHMEM 1.3 specification's C
# example programs on a PRRTE launch and compare the outcome with
# spec/expected-fail-examples.txt (local conformance gate, #66).
#
# Usage: openshmem-c/tools/spec_examples.sh [np ...]     (default: 2 3 4)
#
# Sources: the 26 C programs (and the two documented-output listings) in
# example_code/ of openshmem-org/specification at tag v1.3, commit 74902a8.
# They are read with `git show 74902a8:example_code/<file>` from $SPEC_DIR
# (default ~/projects/openshmem-spec; nothing is checked out there), or
# copied from $SPEC_DIR/example_code/ when SPEC_DIR is not a git checkout
# holding that commit. With no usable SPEC_DIR the commit is fetched into
# $SPEC_CACHE (default ~/.cache/openshmem-rs/specification-74902a8). Every
# file's sha256 must match tools/spec_examples.tsv before anything is built:
# the harness only ever runs the exact bytes that were inspected. The table
# must list exactly the C files example_code/ holds at that commit, and the
# output checkers must pass their self-test, or nothing runs (exit 2).
#
# Per example (tools/spec_examples.tsv gives its PE-count rule, timeout,
# expected job status and output check):
#   1. compile with `oshcc -O2 -c` in the compiler's default C dialect, with
#      no -Werror (the sources are the specification's, not ours; warnings
#      stay in the compile log) — the compile stage; then link with
#      `oshcc -lm` (link stage; a routine libopenshmem does not export yet
#      fails here, and the missing symbols are printed);
#   2. run it through oshrun at every requested np its rule admits (others
#      are SKIPped), each launch in a fresh empty directory, under
#      timeout(1). A run PASSes when the job status equals the table's rc
#      (124 = the job hung), there are zero teardown-noise lines (the
#      dvm_smoke.sh patterns), zero "openshmem:" library diagnostics, and the
#      printed stdout passes tools/spec_examples_check.py;
#   3. the example passes when it built and every run passed.
# Then, the same discipline as symbol_audit.py:
#   * an unlisted example that fails                        -> FAIL
#   * a listed example that passes (stale entry)            -> FAIL
#     (delete its line in the change that makes it pass)
#   * a listed name that is not one of the 26 examples      -> FAIL
#   * a listed example that fails at a different stage than its entry
#     records is reported as a NOTE (update the reason), not a failure.
# spec/ignored-examples.txt lists examples that are permanently out of scope
# (a bug in the spec example itself, so no conforming library can pass it).
# They are sha256-verified like the rest but never built or run, are reported
# as IGNORE, and do not count as pass or expected-fail. A name may not be both
# ignored and expected-fail, and must be one of the 26 examples.
#
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (the PRRTE
# lib dir FIRST so its libpmix wins), OSHMEM_LIBDIR (oshcc's library dir;
# e.g. the libfabric target), SPEC_DIR, SPEC_CACHE, OUT (work dir, default
# $TMPDIR/oshmem-c-spec-examples), EXPECTED_FAIL / IGNORED (alternative lists).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
commit=74902a804a11dd91278eaa36adcf857510aa0c88
remote=https://github.com/openshmem-org/specification
spec_dir=${SPEC_DIR:-$HOME/projects/openshmem-spec}
table=$here/tools/spec_examples.tsv
checker=$here/tools/spec_examples_check.py
xfail_file=${EXPECTED_FAIL:-$here/spec/expected-fail-examples.txt}
ignored_file=${IGNORED:-$here/spec/ignored-examples.txt}
out=${OUT:-${TMPDIR:-/tmp}/oshmem-c-spec-examples}
noise_re="endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out"
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3 4)

rm -rf "$out/src" "$out/obj" "$out/bin" "$out/log" "$out/run"
mkdir -p "$out/src" "$out/obj" "$out/bin" "$out/log" "$out/run"

# ------------------------------------------------------------- the sources
mode=
if git -C "$spec_dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
    mode=git
elif [ -d "$spec_dir/example_code" ]; then
    mode=dir
else
    spec_dir=${SPEC_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/openshmem-rs/specification-74902a8}
    if ! git -C "$spec_dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
        echo "fetching $remote @ $commit into $spec_dir"
        mkdir -p "$spec_dir"
        git -C "$spec_dir" init -q &&
            git -C "$spec_dir" fetch -q --depth 1 "$remote" "$commit" || {
            echo "FAIL: cannot fetch the specification at $commit"; exit 2; }
    fi
    mode=git
fi
echo "examples: $spec_dir ($mode @ ${commit:0:7})"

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

names=() files=() rules=() timeouts=() rcs=() checks=()
while read -r file rule tmo rc check sum _; do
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
    names+=("${file%.c}") files+=("$file") rules+=("$rule") timeouts+=("$tmo")
    rcs+=("$rc") checks+=("$check")
done < "$table"
echo "verified ${#names[@]} C examples + documented outputs against tools/spec_examples.tsv"
# The table must cover exactly the C programs the pinned example_code/ holds.
if [ "$mode" = git ]; then
    spec_c=$(git -C "$spec_dir" ls-tree --name-only "$commit" example_code/ | sed -n 's|^example_code/||; /\.c$/p' | sort)
else
    spec_c=$(cd "$spec_dir/example_code" && ls -- *.c | sort)
fi
table_c=$(printf '%s\n' "${files[@]}" | sort)
if [ "$spec_c" != "$table_c" ]; then
    echo "FAIL: tools/spec_examples.tsv does not list exactly the C files in example_code/:"
    diff <(echo "$spec_c") <(echo "$table_c")
    exit 2
fi
# The output checkers must accept the outputs they claim and reject
# corrupted ones before their verdicts on real runs mean anything.
python3 "$checker" --self-test "$out/src" || { echo "FAIL: output checker self-test"; exit 2; }

# ------------------------------------------------------ expected-fail list
declare -A xstage xreason
while read -r name stage reason; do
    case $name in ''|'#'*) continue ;; esac
    xstage[$name]=$stage
    xreason[$name]=$reason   # only whole-line comments: reasons cite "#NN"
done < "$xfail_file"

fail=0
for name in "${!xstage[@]}"; do
    known=0
    for n in "${names[@]}"; do [ "$n" = "$name" ] && known=1; done
    if [ "$known" -eq 0 ]; then
        echo "FAIL: expected-fail-examples.txt lists '$name', which is not a 1.3 C example"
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
    known=0
    for n in "${names[@]}"; do [ "$n" = "$name" ] && known=1; done
    if [ "$known" -eq 0 ]; then
        echo "FAIL: ignored-examples.txt lists '$name', which is not a 1.3 C example"
        fail=1
    fi
    if [ -n "${xstage[$name]:-}" ]; then
        echo "FAIL: '$name' is in both ignored-examples.txt and expected-fail-examples.txt"
        fail=1
    fi
done

admits() { # <rule> <np>
    case $1 in
        even) [ $(($2 % 2)) -eq 0 ] ;;
        *+) [ "$2" -ge "${1%+}" ] ;;
        *) return 1 ;;
    esac
}

# ------------------------------------------------------- build and run
declare -A outcome stage detail
linked_reported=0
for i in "${!names[@]}"; do
    name=${names[$i]} src=$out/src/${files[$i]} bin=$out/bin/${names[$i]}
    if [ -n "${ignored[$name]:-}" ]; then
        outcome[$name]=ignored
        printf '%-6s %-27s %s\n' IGNORE "$name" "${ignored[$name]}"
        continue
    fi
    clog=$out/log/$name.compile.log llog=$out/log/$name.link.log
    if ! "$here/bin/oshcc" -O2 -c -o "$out/obj/$name.o" "$src" > "$clog" 2>&1; then
        outcome[$name]=fail stage[$name]=compile
        detail[$name]=$(grep -m1 -E "error:" "$clog" | sed 's/^[^:]*:[0-9]*:[0-9]*: //')
        printf '%-6s %-27s %s (%s)\n' CCFAIL "$name" "compile: ${detail[$name]}" "$clog"
        continue
    fi
    if ! "$here/bin/oshcc" -O2 -o "$bin" "$out/obj/$name.o" -lm > "$llog" 2>&1; then
        outcome[$name]=fail stage[$name]=link
        detail[$name]=$(grep -o "undefined reference to \`[^']*'" "$llog" |
            sed "s/undefined reference to \`//; s/'\$//" | sort -u | tr '\n' ' ')
        printf '%-6s %-27s %s (%s)\n' LDFAIL "$name" "link: undefined ${detail[$name]:-?}" "$llog"
        continue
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
            if ! msg=$(python3 "$checker" "$name" "$np" "$rundir/stdout" "$out/src"); then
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
        outcome[$name]=fail stage[$name]=run detail[$name]=${notes% | }
    fi
done

# ------------------------------------------------------------- verdicts
echo
npass=0 nxfail=0 nskip=0 nign=0
for name in "${names[@]}"; do
    listed=${xstage[$name]:-}
    case ${outcome[$name]}/${listed:+listed} in
        pass/)
            npass=$((npass + 1))
            printf '%-7s %s\n' pass "$name" ;;
        pass/listed)
            fail=1
            printf '%-7s %s  <- listed in expected-fail-examples.txt but passes: delete the entry\n' STALE "$name" ;;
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
        ignored/*)
            nign=$((nign + 1))
            printf '%-7s %s  (%s)\n' ignored "$name" "${ignored[$name]}" ;;
        skip/*)
            nskip=$((nskip + 1))
            printf '%-7s %s  (no requested np admitted by its rule)\n' skip "$name" ;;
    esac
done
echo
echo "$npass/${#names[@]} pass, $nxfail expected-fail, $nign ignored, $nskip skipped (np ${nps[*]}; logs in $out)"
[ "$fail" -eq 0 ] && echo "spec_examples: OK" || echo "spec_examples: FAIL"
exit "$fail"
