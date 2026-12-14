#!/usr/bin/env bash
# sma_env_check.sh — OpenSHMEM 1.3 §Environment Variables evidence (#68).
#
# Builds tests-c/sma_symmetric_size.c with oshcc and runs it through oshrun
# under each environment configuration below, at every np given.
#
#   capacity rows   the heap holds exactly SMA_TEST_EXPECT_BYTES on every
#                   PE (SHMEM_SYMMETRIC_SIZE and the deprecated
#                   SMA_SYMMETRIC_SIZE, the K/M/G extension, 16-byte
#                   rounding, SHMEM-over-SMA precedence (#139), each name
#                   alone, the 64 MiB default); rc 0; no version/info output.
#   abort rows      a malformed / overflowing / non-UTF-8 size value aborts
#                   shmem_init on EVERY PE: each rank exits rc 1, each
#                   rank's stderr carries the error naming the variable, and
#                   no rank prints its "initialized" line. These rows launch
#                   with `--rtos error-nonzero-status=false` and read each
#                   rank's own captured output: by default prterun terminates the
#                   job as soon as the FIRST rank exits non-zero, which can
#                   kill a slower rank before it reports — the launcher's
#                   policy, not the library's. One extra row per np keeps
#                   the default launcher policy and checks the job fails
#                   (rc != 0) with the error reported and no rank initialized.
#   info rows       SHMEM_VERSION / SHMEM_INFO (and their SMA_ names) print
#                   exactly once, from rank 0 (stdout); SHMEM_DEBUG or
#                   SMA_DEBUG prints init/finalize trace lines on every rank
#                   (stderr), including one "is ignored" line per variable
#                   set under both names.
#
# Usage: openshmem-c/tools/sma_env_check.sh [np ...]   (default: 2 3)
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (PRRTE lib
# dir FIRST), and the usual UCX/libfabric env; OUT overrides the scratch
# dir and OSHMEM_LIBDIR the library oshcc links (as for dvm_smoke.sh).
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-sma-env}
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3)
mkdir -p "$out"

bin="$out/sma_symmetric_size"
"$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$bin" \
    "$here/tests-c/sma_symmetric_size.c" || { echo "BUILD FAIL sma_symmetric_size"; exit 1; }

# Per-rank capture: every rank writes its own stdout, stderr, and exit
# status to $SMA_CHECK_DIR/rank<r>.{out,err,rc}. The checks read those
# files instead of the launcher's merged `--output tag` stream, whose
# per-line rank attribution PRRTE was seen to garble when a line reaches
# it in several write(2) pieces from concurrently exiting ranks.
wrap="$out/rank_capture.sh"
cat >"$wrap" <<'EOF'
#!/bin/sh
d=${SMA_CHECK_DIR:?}
r=${PMIX_RANK:?}
"$@" >"$d/rank$r.out" 2>"$d/rank$r.err"
rc=$?
echo "$rc" >"$d/rank$r.rc"
exit "$rc"
EOF
chmod +x "$wrap"

# The variables under test are cleared for every row, then set per row.
clean=(-u SMA_SYMMETRIC_SIZE -u SHMEM_SYMMETRIC_SIZE -u SMA_VERSION -u SMA_INFO
       -u SMA_DEBUG -u SHMEM_VERSION -u SHMEM_INFO -u SHMEM_DEBUG
       -u SMA_TEST_EXPECT_BYTES)

fail=0
verdict() { # verdict <ok?> <label> <np> <rc> <dir> <detail>
    local v=PASS
    [ "$1" -eq 1 ] || { v=FAIL; fail=1; }
    printf '%-4s np%-2s %-44s rc=%-3s %s (%s)\n' "$v" "$3" "$2" "$4" "$6" "$5"
}
slug() { printf '%s' "$1" | tr -cs 'A-Za-z0-9' '_'; }
# count <ERE> <file>: matching lines (0 for a missing file, e.g. a rank the
# launcher killed before it started).
count() { if [ -f "$2" ]; then grep -c -E -- "$1" "$2"; else echo 0; fi; }
rank_rc() { cat "$1/rank$2.rc" 2>/dev/null || echo none; }

row_dir=
launch() { # launch <label> <np> <extra oshrun args...> -- <env assignments...>
    local label=$1 np=$2; shift 2
    local args=()
    while [ "$1" != "--" ]; do args+=("$1"); shift; done
    shift
    row_dir="$out/$(slug "$label").np$np"
    rm -rf "$row_dir"; mkdir -p "$row_dir"
    env "${clean[@]}" SMA_CHECK_DIR="$row_dir" "$@" timeout 120 "$here/bin/oshrun" \
        "${args[@]}" -np "$np" "$wrap" "$bin" >"$row_dir/launcher.log" 2>&1 </dev/null
}

# Lines any of the informational variables would print.
info_re="openshmem-rs [0-9]|openshmem-rs environment variables|openshmem\[debug\]"

capacity_row() { # capacity_row <label> <expected-bytes> <env assignments...>
    local label=$1 expected=$2; shift 2
    for np in "${nps[@]}"; do
        launch "$label" "$np" -- SMA_TEST_EXPECT_BYTES="$expected" "$@"
        local rc=$? ok=1 r passed=0 extra=0
        [ "$rc" -eq 0 ] || ok=0
        for ((r = 0; r < np; r++)); do
            if [ "$(rank_rc "$row_dir" $r)" = 0 ] &&
               [ "$(count "^PE $r: heap capacity PASS \(expected $expected bytes" "$row_dir/rank$r.out")" -eq 1 ]; then
                passed=$((passed + 1))
            fi
            extra=$((extra + $(count "$info_re" "$row_dir/rank$r.out") + $(count "$info_re" "$row_dir/rank$r.err")))
        done
        { [ "$passed" -eq "$np" ] && [ "$extra" -eq 0 ]; } || ok=0
        verdict "$ok" "$label" "$np" "$rc" "$row_dir" "expect=$expected ranks-pass=$passed/$np info-lines=$extra"
    done
}

abort_row() { # abort_row <label> <error message prefix (ERE)> <env assignments...>
    local label=$1 message=$2; shift 2
    for np in "${nps[@]}"; do
        launch "$label" "$np" --rtos error-nonzero-status=false -- SMA_TEST_EXPECT_BYTES=16 "$@"
        local rc=$? ok=1 r reported=0 inited=0
        [ "$rc" -ne 124 ] || ok=0
        for ((r = 0; r < np; r++)); do
            if [ "$(rank_rc "$row_dir" $r)" = 1 ] &&
               [ "$(count "^openshmem: shmem_init: usage error: $message" "$row_dir/rank$r.err")" -eq 1 ]; then
                reported=$((reported + 1))
            fi
            inited=$((inited + $(count "initialized" "$row_dir/rank$r.out")))
        done
        { [ "$reported" -eq "$np" ] && [ "$inited" -eq 0 ]; } || ok=0
        verdict "$ok" "$label" "$np" "$rc" "$row_dir" "ranks-reported=$reported/$np initialized=$inited"
    done
}

default_launcher_abort_row() { # as abort_row, under prterun's default policy
    local label=$1 message=$2; shift 2
    for np in "${nps[@]}"; do
        launch "$label" "$np" -- SMA_TEST_EXPECT_BYTES=16 "$@"
        local rc=$? ok=1 r reported=0 inited=0
        { [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ]; } || ok=0
        for ((r = 0; r < np; r++)); do
            [ "$(count "^openshmem: shmem_init: usage error: $message" "$row_dir/rank$r.err")" -eq 1 ] &&
                reported=$((reported + 1))
            inited=$((inited + $(count "initialized" "$row_dir/rank$r.out")))
        done
        { [ "$reported" -ge 1 ] && [ "$inited" -eq 0 ]; } || ok=0
        verdict "$ok" "$label" "$np" "$rc" "$row_dir" "ranks-reported=$reported/$np initialized=$inited"
    done
}

info_rows() {
    local np r rc ok name
    for np in "${nps[@]}"; do
        for name in SHMEM_VERSION SMA_VERSION; do
            launch "$name" "$np" -- SMA_TEST_EXPECT_BYTES=67108864 "$name=1"
            rc=$? ok=1
            [ "$rc" -eq 0 ] || ok=0
            local rank0 others=0
            rank0=$(count "^openshmem-rs [0-9]+\.[0-9]+\.[0-9]+ \(OpenSHMEM 1\.3, [a-z]+ transport\)$" "$row_dir/rank0.out")
            for ((r = 1; r < np; r++)); do
                others=$((others + $(count "openshmem-rs [0-9]" "$row_dir/rank$r.out")))
            done
            for ((r = 0; r < np; r++)); do
                others=$((others + $(count "openshmem-rs [0-9]" "$row_dir/rank$r.err")))
            done
            { [ "$rank0" -eq 1 ] && [ "$others" -eq 0 ]; } || ok=0
            verdict "$ok" "$name=1: one version line, rank 0" "$np" "$rc" "$row_dir" "rank0=$rank0 elsewhere=$others"
        done

        # "any" value (§Environment Variables): an empty value enables it.
        # The help text lists the SHMEM_ names, then the SMA_ aliases.
        for name in SHMEM_INFO SMA_INFO; do
            launch "$name" "$np" -- SMA_TEST_EXPECT_BYTES=67108864 "$name="
            rc=$? ok=1
            [ "$rc" -eq 0 ] || ok=0
            local header vars=0 v
            header=$(count "^openshmem-rs environment variables" "$row_dir/rank0.out")
            for v in SHMEM_VERSION SHMEM_INFO SHMEM_SYMMETRIC_SIZE SHMEM_DEBUG \
                     SMA_VERSION SMA_INFO SMA_SYMMETRIC_SIZE SMA_DEBUG; do
                [ "$(count "^  $v$" "$row_dir/rank0.out")" -eq 1 ] && vars=$((vars + 1))
            done
            [ "$(count "^deprecated aliases" "$row_dir/rank0.out")" -eq 1 ] || ok=0
            others=0
            for ((r = 1; r < np; r++)); do
                others=$((others + $(count "openshmem-rs environment|^  SMA_|^  SHMEM_" "$row_dir/rank$r.out")))
            done
            { [ "$header" -eq 1 ] && [ "$vars" -eq 8 ] && [ "$others" -eq 0 ]; } || ok=0
            verdict "$ok" "$name='': help text once, rank 0" "$np" "$rc" "$row_dir" "rank0-header=$header vars=$vars/8 elsewhere=$others"
        done

        # Both names of the size and debug variables set: the SHMEM_ ones
        # win, and the trace says which SMA_ ones were ignored.
        launch "SHMEM_DEBUG + SMA_DEBUG" "$np" -- SMA_TEST_EXPECT_BYTES=1048576 \
            SHMEM_SYMMETRIC_SIZE=1048576 SMA_SYMMETRIC_SIZE=4194304 SHMEM_DEBUG=1 SMA_DEBUG=1
        rc=$? ok=1
        [ "$rc" -eq 0 ] || ok=0
        local traced=0 e
        for ((r = 0; r < np; r++)); do
            e="$row_dir/rank$r.err"
            if [ "$(count "^openshmem\[debug\] pe $r: init: symmetric heap capacity 1048576 bytes \(requested 1048576 via SHMEM_SYMMETRIC_SIZE\)" "$e")" -eq 1 ] &&
               [ "$(count "^openshmem\[debug\] pe $r: init: SMA_SYMMETRIC_SIZE is ignored: SHMEM_SYMMETRIC_SIZE takes precedence$" "$e")" -eq 1 ] &&
               [ "$(count "^openshmem\[debug\] pe $r: init: SMA_DEBUG is ignored: SHMEM_DEBUG takes precedence$" "$e")" -eq 1 ] &&
               [ "$(count "^openshmem\[debug\] pe $r: init: [A-Z_]+ is ignored" "$e")" -eq 2 ] &&
               [ "$(count "^openshmem\[debug\] pe $r: init: complete$" "$e")" -eq 1 ] &&
               [ "$(count "^openshmem\[debug\] pe $r: finalize: complete$" "$e")" -eq 1 ]; then
                traced=$((traced + 1))
            fi
        done
        [ "$traced" -eq "$np" ] || ok=0
        verdict "$ok" "SHMEM_DEBUG=1 SMA_DEBUG=1: trace, SHMEM wins" "$np" "$rc" "$row_dir" "ranks-traced=$traced/$np"

        # Each debug name alone: trace lines, and no "is ignored" line.
        for name in SHMEM_DEBUG SMA_DEBUG; do
            launch "$name alone" "$np" -- SMA_TEST_EXPECT_BYTES=67108864 "$name="
            rc=$? ok=1
            [ "$rc" -eq 0 ] || ok=0
            traced=0
            for ((r = 0; r < np; r++)); do
                e="$row_dir/rank$r.err"
                if [ "$(count "^openshmem\[debug\] pe $r: init: symmetric heap capacity 67108864 bytes \(requested 67108864 via default\)" "$e")" -eq 1 ] &&
                   [ "$(count "is ignored" "$e")" -eq 0 ] &&
                   [ "$(count "^openshmem\[debug\] pe $r: finalize: complete$" "$e")" -eq 1 ]; then
                    traced=$((traced + 1))
                fi
            done
            [ "$traced" -eq "$np" ] || ok=0
            verdict "$ok" "$name='': trace lines on every rank" "$np" "$rc" "$row_dir" "ranks-traced=$traced/$np"
        done
    done
}

capacity_row "SMA_SYMMETRIC_SIZE=1048576"              1048576  SMA_SYMMETRIC_SIZE=1048576
capacity_row "SMA_SYMMETRIC_SIZE=1M (K/M/G extension)" 1048576  SMA_SYMMETRIC_SIZE=1M
capacity_row "SMA_SYMMETRIC_SIZE=1000 (16-byte round)" 1008     SMA_SYMMETRIC_SIZE=1000
capacity_row "SHMEM=1M + SMA=2M: SHMEM wins"           1048576  SHMEM_SYMMETRIC_SIZE=1M SMA_SYMMETRIC_SIZE=2M
capacity_row "SHMEM=4096 + SMA=garbage: SMA not parsed" 4096    SHMEM_SYMMETRIC_SIZE=4096 SMA_SYMMETRIC_SIZE=garbage
capacity_row "SHMEM_SYMMETRIC_SIZE=2097152"            2097152  SHMEM_SYMMETRIC_SIZE=2097152
capacity_row "SHMEM_SYMMETRIC_SIZE=1000 (16-byte round)" 1008   SHMEM_SYMMETRIC_SIZE=1000
capacity_row "neither set: 64 MiB default"             67108864

abort_row "SMA_SYMMETRIC_SIZE=garbage" \
    "SMA_SYMMETRIC_SIZE is not a non-negative integer" SMA_SYMMETRIC_SIZE=garbage
abort_row "SMA_SYMMETRIC_SIZE=-1" \
    "SMA_SYMMETRIC_SIZE is not a non-negative integer" SMA_SYMMETRIC_SIZE=-1
abort_row "SMA_SYMMETRIC_SIZE=99999999999999999999999" \
    "SMA_SYMMETRIC_SIZE overflows" SMA_SYMMETRIC_SIZE=99999999999999999999999
abort_row "SMA_SYMMETRIC_SIZE=17179869184G (2^64)" \
    "SMA_SYMMETRIC_SIZE overflows" SMA_SYMMETRIC_SIZE=17179869184G
# The largest accepted value (symheap::MAX_SYMMETRIC_SIZE, #94) and one
# past it: the value itself passes the parse AND the heap geometry (the
# internal block fits in the headroom below isize::MAX), so it fails only
# where the host cannot reserve the address space; one more byte is an
# overflow of the variable.
abort_row "SMA_SYMMETRIC_SIZE=MAX_SYMMETRIC_SIZE" \
    "could not reserve address space for the symmetric heap" SMA_SYMMETRIC_SIZE=9223354444668731376
abort_row "SMA_SYMMETRIC_SIZE=MAX_SYMMETRIC_SIZE+1" \
    "SMA_SYMMETRIC_SIZE overflows" SMA_SYMMETRIC_SIZE=9223354444668731377
# The value that was the largest accepted before #94 (isize::MAX rounded
# down to 16 bytes): it parsed and then failed every init inside the heap
# geometry ("symmetric heap size overflow"); now the parser rejects it as
# an overflow of the variable.
abort_row "SMA_SYMMETRIC_SIZE=isize::MAX & ~15 (the pre-#94 maximum)" \
    "SMA_SYMMETRIC_SIZE overflows" SMA_SYMMETRIC_SIZE=9223372036854775792
abort_row "SHMEM garbage + valid SMA: no fallback" \
    "SHMEM_SYMMETRIC_SIZE is not a non-negative integer" SHMEM_SYMMETRIC_SIZE=garbage SMA_SYMMETRIC_SIZE=1048576
abort_row "SMA_SYMMETRIC_SIZE non-UTF-8" \
    "SMA_SYMMETRIC_SIZE is not valid UTF-8" "SMA_SYMMETRIC_SIZE=$(printf '64\377')"
abort_row "SHMEM_SYMMETRIC_SIZE non-UTF-8" \
    "SHMEM_SYMMETRIC_SIZE is not valid UTF-8" "SHMEM_SYMMETRIC_SIZE=$(printf '64\377')"
abort_row "SHMEM_SYMMETRIC_SIZE=1.5" \
    "SHMEM_SYMMETRIC_SIZE is not a non-negative integer" SHMEM_SYMMETRIC_SIZE=1.5
default_launcher_abort_row "garbage, default prterun policy" \
    "SMA_SYMMETRIC_SIZE is not a non-negative integer" SMA_SYMMETRIC_SIZE=garbage

info_rows
exit "$fail"
