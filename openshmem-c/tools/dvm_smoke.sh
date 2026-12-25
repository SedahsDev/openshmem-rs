#!/usr/bin/env bash
# dvm_smoke.sh — run the C examples on a PRRTE launch (local gate for #52+).
#
# Usage: openshmem-c/tools/dvm_smoke.sh [np ...]        (default: 2 3 4)
#
# Builds every examples/*.c with oshcc into $OUT (default $TMPDIR/oshmem-c-smoke),
# runs each at every np through oshrun, and checks:
#   * rc == 0 and zero teardown noise for every example except global_exit.c,
#   * global_exit.c terminates the whole job (no hang) with exactly the
#     status PE 0 passed to shmem_global_exit (3), with every PE's buffered
#     stdout flushed (the exit-event handler ran on each PE), no PE
#     reporting that it passed the barrier PE 0 never entered, and zero
#     teardown noise,
#   * zero teardown noise lines (endpoint close failed / Connection reset /
#     exited improperly / endpoint close drain timed out) — the
#     openshmem-dvm-gates criterion.
#   * tests-c/query_thread.c, every mode (init, single, funneled, serialized,
#     multiple, bad), at every np. serialized expects SERIALIZED on both
#     transports: UCX (#141, Serialized worker) and libfabric (#142,
#     FI_THREAD_DOMAIN or FI_THREAD_SAFE grant). multiple expects MULTIPLE
#     on UCX when the loaded libucp is --enable-mt (#150), else SERIALIZED,
#     and on libfabric when the provider is tcp;ofi_rxm (#151, an
#     FI_THREAD_SAFE grant: the SafeDomain stack), else SERIALIZED
#     (OSH_EXPECT_MULTIPLE=0|1 overrides the probe on either transport).
#     CI only links tests-c; this is the DVM run.
#   * tests-c/init_serialized.c (#141, #142), every build: init_thread
#     (SERIALIZED) provides SERIALIZED, and a second thread's put + quiet +
#     get complete and deliver while the first is outside the library.
#   * tests-c/init_multiple.c (#150), every build: init_thread(MULTIPLE)
#     provides the level above; at MULTIPLE, two threads per PE at once on
#     PRIVATE contexts, the default context and a shareable context.
#   * tests-c/lf_thread_level.c (#142, #151), libfabric build only: the
#     level rows plus the grant debug line (tcp;ofi_rxm took the SAFE path);
#     multiple runs two PRIVATE-context threads per PE at once.
#   * tests-c/test_wait.c (#136): every point-to-point type, at every np.
#   * tests-c/atomic_ns.c (#133) at every np: every non-ctx 1.4 AMO name
#     this slice exports, one OK line per PE.
#   * tests-c/atomic_bitwise.c (#134, UCX fetch wired in #135) at every
#     np: non-fetch and/or/xor plus fetch_xor (argv "post"), and
#     fetch_and/or/xor (argv "fetch"). Both modes run on UCX by default.
#   * tests-c/ctx_create.c (#145) at every np: modes ok and exhaust, one
#     line per PE and no "openshmem:" report (exhaust: at least 64
#     contexts on every PE, #176), then the context usage fatals
#     (tools/ctx_usage_check.sh, output in $OUT/ctx_usage).
#   * tests-c/ctx_rma.c (#146) at every np: the context RMA routines. ok
#     (every routine on SHMEM_CTX_DEFAULT and two created contexts, the C11
#     ctx generics, shmem_uint64_put), scope-tcp (context quiet scope with a
#     stalled PE, under UCX_TLS=tcp,self / the caller's libfabric provider,
#     progress thread off), then ten handle and stride fatals.
#   * tests-c/ctx_amo.c (#147) at every np: the context AMOs. types and
#     bitwise (every routine of the three tables on SHMEM_CTX_DEFAULT and on
#     created contexts), scope-strict (a non-fetching context AMO to a
#     stalled PE is not completed by shmem_quiet() and is completed by
#     shmem_ctx_quiet), then the two handle fatals, whose lines must be
#     shmem_ctx_quiet's (ctx_usage_check.sh).
# Environment: OSHRUN_LAUNCHER (prterun path), LD_LIBRARY_PATH (the PRRTE
# lib dir FIRST so its libpmix wins), and the usual UCX/libfabric env.
set -uo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
out=${OUT:-${TMPDIR:-/tmp}/oshmem-c-smoke}
nps=("$@")
[ ${#nps[@]} -gt 0 ] || nps=(2 3 4)
mkdir -p "$out"

fail=0
for src in "$here"/examples/*.c; do
    name=$(basename "$src" .c)
    if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/$name" "$src"; then
        echo "BUILD FAIL $name"; fail=1
    fi
done
[ "$fail" -eq 0 ] || exit 1

for np in "${nps[@]}"; do
    for src in "$here"/examples/*.c; do
        name=$(basename "$src" .c)
        log="$out/$name.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$out/$name" > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
        waiting=0
        verdict=PASS
        if [ "$name" = global_exit ]; then
            # Exactly the shmem_global_exit status; 124 would be timeout(1)
            # firing — the job hung instead of terminating. Every non-0 PE
            # must also have flushed its buffered stdout line on the way
            # out (the exit-event handler ran), and teardown noise is a
            # failure here too (post-merge review of #60).
            waiting=$(grep -c "is waiting in the barrier" "$log")
            # A survivor returning from a barrier PE 0 never entered is a
            # barrier-semantics violation (#75), even when the job status
            # still happens to be 3.
            passed=$(grep -c "passed a barrier PE 0 never entered" "$log")
            if [ "$rc" -ne 3 ] || [ "$noise" -ne 0 ] || [ "$waiting" -ne $((np - 1)) ] \
                || [ "$passed" -ne 0 ]; then
                verdict=FAIL
            fi
        else
            if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ]; then verdict=FAIL; fi
        fi
        [ "$verdict" = PASS ] || fail=1
        printf '%-4s np%-2s %-20s rc=%-3s noise=%-3s waiting=%s  (%s)\n' "$verdict" "$np" "$name" "$rc" "$noise" "${waiting:-0}" "$log"
    done
done

# query_thread.c (#140, levels updated by #141 and #142): one process per
# mode (PMIx cannot re-init). Each PE prints "query_thread <mode>
# provided=<level>" and exits 0. The bad mode's follow-up is
# init_thread(SINGLE), so a secret FUNNELED init fails inside the binary
# (rc != 0), not only in this grep. Both transports provide SERIALIZED for
# serialized (one provided-level path, Transport::provided_thread_level);
# multiple is MULTIPLE or SERIALIZED as probed below (UCX: the loaded
# libucp's ENABLE_MT, #150; libfabric: the provider, #151).
# The linked library is still detected: the libfabric-only rows below need it.
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/query_thread" \
    "$here/tests-c/query_thread.c"; then
    echo "BUILD FAIL query_thread"
    exit 1
fi
osh_lib=$(ldd "$out/query_thread" | sed -n 's/.*libopenshmem\.so[^ ]* => \([^ ]*\).*/\1/p' | head -1)
osh_lf=0
if [ -n "$osh_lib" ] && ldd "$osh_lib" | grep -q 'libfabric\.so'; then
    osh_lf=1
fi
ser_expect=2
# init_thread(MULTIPLE):
# - UCX (#150): MULTIPLE exactly when the libucp this run loads was built
#   --enable-mt (its ucx_info -b says ENABLE_MT 1: UCX then grants
#   ThreadMode::Multi); SERIALIZED on a non-MT UCX.
# - libfabric (#151): MULTIPLE on tcp;ofi_rxm (FI_PROVIDER unset defaults
#   to it), which grants FI_THREAD_SAFE: the SafeDomain stack; SERIALIZED
#   expected on any other provider.
# OSH_EXPECT_MULTIPLE=0|1 overrides the probe on either transport.
mul_expect=$ser_expect
if [ -n "${OSH_EXPECT_MULTIPLE:-}" ]; then
    [ "$OSH_EXPECT_MULTIPLE" = 1 ] && mul_expect=3
    mul_why="OSH_EXPECT_MULTIPLE=$OSH_EXPECT_MULTIPLE"
elif [ "$osh_lf" -eq 1 ]; then
    fi_prov=${FI_PROVIDER:-tcp;ofi_rxm}
    if [ "$fi_prov" = "tcp;ofi_rxm" ]; then
        mul_expect=3
        mul_why="libfabric build, provider $fi_prov (FI_THREAD_SAFE grant)"
    else
        mul_why="libfabric build, provider $fi_prov (not tcp;ofi_rxm; set OSH_EXPECT_MULTIPLE=1 if it grants FI_THREAD_SAFE)"
    fi
else
    ucp_lib=$(ldd "$osh_lib" | sed -n 's/.*libucp\.so[^ ]* => \([^ ]*\).*/\1/p' | head -1)
    ucx_info_bin="$(dirname "$ucp_lib")/../bin/ucx_info"
    if [ -x "$ucx_info_bin" ]; then
        # Read the whole build config first: `ucx_info -b | grep -q` under
        # pipefail fails whenever grep exits before ucx_info finished
        # writing (SIGPIPE), which read as "not --enable-mt" at random.
        ucx_build=$("$ucx_info_bin" -b 2>&1)
        if grep -q 'define ENABLE_MT *1' <<< "$ucx_build"; then
            mul_expect=3
            mul_why="$ucp_lib is --enable-mt"
        else
            mul_why="$ucp_lib is not --enable-mt"
        fi
    else
        echo "FAIL cannot tell whether $ucp_lib is --enable-mt (no $ucx_info_bin); set OSH_EXPECT_MULTIPLE=0|1"
        exit 1
    fi
fi
echo "init_thread(MULTIPLE) expects provided=$mul_expect ($mul_why)"
qt_modes=(init single funneled serialized multiple bad)
for np in "${nps[@]}"; do
    for mode in "${qt_modes[@]}"; do
        name="query_thread/$mode"
        log="$out/query_thread.$mode.np$np.log"
        extra=()
        if [ "$mode" = serialized ]; then
            extra=("$ser_expect")
        elif [ "$mode" = multiple ]; then
            extra=("$mul_expect")
        fi
        timeout 120 "$here/bin/oshrun" -np "$np" "$out/query_thread" "$mode" "${extra[@]}" \
            > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
        got=$(grep -c "query_thread $mode provided=" "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done

# init_serialized.c (#141, #142): every build. The second thread's put +
# quiet + get must complete and the predecessor's put must land.
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -pthread \
    -o "$out/init_serialized" "$here/tests-c/init_serialized.c"; then
    echo "BUILD FAIL init_serialized"
    exit 1
fi
for np in "${nps[@]}"; do
    name="init_serialized"
    log="$out/init_serialized.np$np.log"
    timeout 120 "$here/bin/oshrun" -np "$np" "$out/init_serialized" \
        > "$log" 2>&1 < /dev/null
    rc=$?
    noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
    got=$(grep -c "init_serialized ok pe=" "$log")
    verdict=PASS
    if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
        verdict=FAIL
        fail=1
    fi
    printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
        "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
done

# init_multiple.c (#150): every build. init_thread(MULTIPLE) provides
# $mul_expect; at MULTIPLE two threads per PE run PRIVATE-context puts +
# ctx_quiet, default-context fetch-adds and shareable-context puts at once,
# and every word and the counter land. At SERIALIZED it checks the level
# only.
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -pthread \
    -o "$out/init_multiple" "$here/tests-c/init_multiple.c"; then
    echo "BUILD FAIL init_multiple"
    exit 1
fi
mul_line="init_multiple ok pe="
[ "$mul_expect" -eq 3 ] || mul_line="init_multiple serialized pe="
for np in "${nps[@]}"; do
    name="init_multiple"
    log="$out/init_multiple.np$np.log"
    timeout 120 "$here/bin/oshrun" -np "$np" "$out/init_multiple" "$mul_expect" \
        > "$log" 2>&1 < /dev/null
    rc=$?
    noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
    got=$(grep -c "$mul_line" "$log")
    verdict=PASS
    if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
        verdict=FAIL
        fail=1
    fi
    printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s provided=%s  (%s)\n' \
        "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$mul_expect" "$log"
done

# lf_thread_level.c (#142): libfabric only. init_thread(SERIALIZED) provides
# SERIALIZED. SMA_DEBUG prints the grant. tcp;ofi_rxm raises a DOMAIN request
# to FI_THREAD_SAFE; the row says so. A DOMAIN-only provider (sockets, shm,
# udp;ofi_rxd grant DOMAIN when asked) is not this DVM provider — the unit
# test's fake grant covers that branch, and a sockets child covers the real
# grant when that provider opens.
if [ "$osh_lf" -eq 1 ]; then
    if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -pthread -o "$out/lf_thread_level" \
        "$here/tests-c/lf_thread_level.c"; then
        echo "BUILD FAIL lf_thread_level"
        exit 1
    fi
    for np in "${nps[@]}"; do
        for mode in serialized multiple funneled; do
            name="lf_thread_level/$mode"
            log="$out/lf_thread_level.$mode.np$np.log"
            timeout 120 env SMA_DEBUG=1 SHMEM_DEBUG=1 "$here/bin/oshrun" -np "$np" \
                "$out/lf_thread_level" "$mode" > "$log" 2>&1 < /dev/null
            rc=$?
            got=$(grep -c "lf_thread $mode provided=" "$log")
            grant=$(grep -c "threading Safe" "$log" || true)
            verdict=PASS
            if [ "$rc" -ne 0 ] || [ "$got" -ne "$np" ]; then
                verdict=FAIL
                fail=1
            fi
            if { [ "$mode" = serialized ] || [ "$mode" = multiple ]; } && [ "$grant" -eq 0 ]; then
                verdict=FAIL
                fail=1
            fi
            note=""
            if [ "$mode" = serialized ]; then
                note=" grant=FI_THREAD_SAFE (tcp;ofi_rxm raised a DOMAIN request; sockets unit test covers a real DOMAIN grant)"
            elif [ "$mode" = multiple ]; then
                note=" grant=FI_THREAD_SAFE, MULTIPLE: two PRIVATE-context threads per PE (#151)"
            fi
            printf '%-4s np%-2s %-24s rc=%-3s lines=%s safe=%s%s  (%s)\n' \
                "$verdict" "$np" "$name" "$rc" "$got" "$grant" "$note" "$log"
        done
    done
fi

# sync.c (#138): happy path at every np, plus the usage fatals. Absence
# of quiet is the Rust counter test, not a put-visibility row: on
# UCX_TLS=tcp,self the put was already visible after sync_all.
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/sync" \
    "$here/tests-c/sync.c"; then
    echo "BUILD FAIL sync"
    exit 1
fi
sync_usage=(
    "outside|openshmem: shmem_sync: usage error: the calling PE is not in the active set"
    "neg|openshmem: shmem_sync: usage error: PE number is negative"
    "stride|openshmem: shmem_sync: usage error: logPE_stride is negative"
    "size|openshmem: shmem_sync: usage error: active set size must be at least 1"
    "negsize|openshmem: shmem_sync: usage error: PE_size is negative"
    "fit|openshmem: shmem_sync: usage error: active set does not fit in the job"
)
for np in "${nps[@]}"; do
    log="$out/sync.ok.np$np.log"
    timeout 120 "$here/bin/oshrun" -np "$np" "$out/sync" ok > "$log" 2>&1 < /dev/null
    rc=$?
    noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
    got=$(grep -c "sync ok" "$log")
    verdict=PASS
    if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
        verdict=FAIL
        fail=1
    fi
    printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
        "$verdict" "$np" "sync/ok" "$rc" "$noise" "$got" "$log"
    for row in "${sync_usage[@]}"; do
        mode=${row%%|*}
        want=${row#*|}
        log="$out/sync.$mode.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$out/sync" "$mode" > "$log" 2>&1 < /dev/null
        rc=$?
        returned=$(grep -c "returned from $mode" "$log")
        hit=$(grep -c -F -- "$want" "$log")
        verdict=PASS
        if [ "$rc" -eq 0 ] || [ "$rc" -eq 124 ] || [ "$returned" -ne 0 ] || [ "$hit" -ne 1 ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s line=%s returned=%s  (%s)\n' \
            "$verdict" "$np" "sync/$mode" "$rc" "$hit" "$returned" "$log"
    done
done
# test_wait.c (#136): 14 shmem_TYPENAME_test + widened wait_until. Each PE
# prints "test_wait: PE N OK". A signed compare of the uint64/ushort
# thresholds returns early and the binary exits non-zero; a test loop
# that does not drive progress hangs on UCX tcp (timeout 124).
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/test_wait" \
    "$here/tests-c/test_wait.c"; then
    echo "BUILD FAIL test_wait"
    exit 1
fi
for np in "${nps[@]}"; do
    name="test_wait"
    log="$out/test_wait.np$np.log"
    timeout 120 "$here/bin/oshrun" -np "$np" "$out/test_wait" > "$log" 2>&1 < /dev/null
    rc=$?
    noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
    got=$(grep -c "test_wait: PE .* OK" "$log")
    verdict=PASS
    if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
        verdict=FAIL
        fail=1
    fi
    printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
        "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
done
# calloc.c (#137): basic at every np; realloc-move is the 1.4 entry-barrier
# discriminator (also under UCX_TLS=tcp,self — sm often completes the put
# in-call and does not prove the order); barrier-null checks the NULL
# paths still take the exit barrier (the tcp row is the one with teeth).
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/calloc" \
    "$here/tests-c/calloc.c"; then
    echo "BUILD FAIL calloc"
    exit 1
fi
calloc_modes=(basic realloc-move barrier-null)
for np in "${nps[@]}"; do
    for mode in "${calloc_modes[@]}"; do
        name="calloc/$mode"
        log="$out/calloc.$mode.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$out/calloc" "$mode" \
            > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
        got=$(grep -c "calloc $mode ok" "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done
# Discriminating rows. Inline UCX_TLS so the rest of this script, and a
# libfabric caller that exported FI_PROVIDER, is unchanged. On a libfabric
# build UCX_TLS is ignored; the entry barrier still makes realloc-move pass.
for np in "${nps[@]}"; do
    for mode in realloc-move barrier-null; do
        name="calloc/$mode-tcp"
        log="$out/calloc.$mode-tcp.np$np.log"
        UCX_TLS=tcp,self timeout 180 "$here/bin/oshrun" -np "$np" "$out/calloc" "$mode" \
            > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
        got=$(grep -c "calloc $mode ok" "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done
# atomic_ns.c (#133): every non-ctx 1.4 AMO name, at every np. CI only
# links tests-c; this is the DVM run. One "atomic_ns: PE N OK" line per PE.
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/atomic_ns" \
    "$here/tests-c/atomic_ns.c"; then
    echo "BUILD FAIL atomic_ns"
    exit 1
fi
for np in "${nps[@]}"; do
    name="atomic_ns"
    log="$out/atomic_ns.np$np.log"
    timeout 180 "$here/bin/oshrun" -np "$np" "$out/atomic_ns" \
        > "$log" 2>&1 < /dev/null
    rc=$?
    noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
    got=$(grep -c "atomic_ns: PE .* OK" "$log")
    verdict=PASS
    if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
        verdict=FAIL
        fail=1
    fi
    printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
        "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
done
# atomic_bitwise.c (#134). See the header comment.
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/atomic_bitwise" \
    "$here/tests-c/atomic_bitwise.c"; then
    echo "BUILD FAIL atomic_bitwise"
    exit 1
fi
modes=(post fetch)
for np in "${nps[@]}"; do
    for mode in "${modes[@]}"; do
        name="atomic_bitwise/$mode"
        log="$out/atomic_bitwise.$mode.np$np.log"
        timeout 180 "$here/bin/oshrun" -np "$np" "$out/atomic_bitwise" "$mode" \
            > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out" "$log")
        got=$(grep -c "atomic_bitwise: PE .* OK $mode" "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done
# ctx_create.c (#145): shmem_ctx_create/destroy/quiet/fence and
# SHMEM_CTX_DEFAULT. "ok" and "exhaust" (create until the context table is
# full: a nonzero return, never a fatal) at every np, one line per PE and no
# "openshmem:" report; then the usage fatals through ctx_usage_check.sh.
# "exhaust" must also reach at least 64 contexts on every PE (#176: libfabric
# tcp;ofi_rxm stopped at 48 while its counters had wait objects; UCX and
# libfabric now fill the 255-slot table). libfabric 1.22 rxm preposts 4096
# 16 KiB receive buffers per endpoint (about 135 MB per context per PE), so
# these rows run with FI_OFI_RXM_MSG_RX_SIZE=16 unless the caller set it
# (about 18 MB per context; ignored by UCX); a full table at the defaults
# would need about 34 GB per PE.
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/ctx_create" \
    "$here/tests-c/ctx_create.c"; then
    echo "BUILD FAIL ctx_create"
    exit 1
fi
for np in "${nps[@]}"; do
    for mode in ok exhaust; do
        name="ctx_create/$mode"
        log="$out/ctx_create.$mode.np$np.log"
        FI_OFI_RXM_MSG_RX_SIZE="${FI_OFI_RXM_MSG_RX_SIZE:-16}" \
            timeout 180 "$here/bin/oshrun" -np "$np" "$out/ctx_create" "$mode" \
            > "$log" 2>&1 < /dev/null
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out|openshmem: " "$log")
        got=$(grep -c "ctx_create $mode: PE " "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        if [ "$mode" = exhaust ]; then
            fewest=$(grep -o "ctx_create exhaust: PE [0-9]* created [0-9]*" "$log" |
                awk '{print $NF}' | sort -n | head -1)
            if [ -z "$fewest" ] || [ "$fewest" -lt 64 ]; then
                verdict=FAIL
                fail=1
            fi
            got="$got fewest=${fewest:-none}"
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done
OUT="$out/ctx_usage" "$here/tools/ctx_usage_check.sh" "${nps[@]}" || fail=1
# ctx_rma.c (#146): the context RMA routines. "ok" on the run's transport;
# "scope" (ctx A's put_nbi to a stalled PE is not completed by shmem_quiet()
# and is completed by shmem_ctx_quiet(A); a no-ctx put_nbi the other way
# round) discriminates only where a put needs the target's progress, so it
# runs with UCX_TLS=tcp,self inline (ignored by a libfabric build, whose
# caller exports FI_PROVIDER='tcp;ofi_rxm') and
# OPENSHMEM_RS_PROGRESS_THREAD=0 (ignored without the progress-thread
# feature) and without OPENSHMEM_RS_FI_PROGRESS (manual progress even under
# conformance_run.sh's C4, which exports =auto: provider progress lands the
# put without the target, and the row then refuses to pass, #149); on shared
# memory the put lands in-call and the row refuses to
# pass. Then the handle and stride fatals: a destroyed or invalid handle must
# be refused with shmem_ctx_quiet's text, zero counts included.
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/ctx_rma" \
    "$here/tests-c/ctx_rma.c"; then
    echo "BUILD FAIL ctx_rma"
    exit 1
fi
for np in "${nps[@]}"; do
    for mode in ok scope; do
        log="$out/ctx_rma.$mode.np$np.log"
        if [ "$mode" = scope ]; then
            name="ctx_rma/scope-tcp"
            want="ctx_rma scope: PE [0-9]+ ok"
            env -u OPENSHMEM_RS_FI_PROGRESS UCX_TLS=tcp,self OPENSHMEM_RS_PROGRESS_THREAD=0 timeout 180 \
                "$here/bin/oshrun" -np "$np" "$out/ctx_rma" scope > "$log" 2>&1 < /dev/null
        else
            name="ctx_rma/ok"
            want="ctx_rma ok: PE [0-9]+: "
            timeout 180 "$here/bin/oshrun" -np "$np" "$out/ctx_rma" ok > "$log" 2>&1 < /dev/null
        fi
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out|openshmem: |ctx_rma FAIL" "$log")
        got=$(grep -c -E "$want" "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done
gone='the communication context was destroyed \(or never created\)'
bad='invalid communication-context handle \(neither SHMEM_CTX_DEFAULT nor a shmem_ctx_create result\)'
dstride='dst \(the dest stride\) must be >= 1'
sstride='sst \(the source stride\) must be >= 1'
for np in "${nps[@]}"; do
    for row in "putmem_destroyed|shmem_ctx_putmem: usage error: $gone" \
        "put0_destroyed|shmem_ctx_int_put: usage error: $gone" \
        "get_nbi0_destroyed|shmem_ctx_getmem_nbi: usage error: $gone" \
        "g_destroyed|shmem_ctx_long_g: usage error: $gone" \
        "p_garbage|shmem_ctx_int_p: usage error: $bad" \
        "iget_destroyed|shmem_ctx_iget64: usage error: $gone" \
        "iput_dst0_n0|shmem_ctx_int_iput: usage error: $dstride" \
        "iget_sst0_default|shmem_ctx_iget32: usage error: $sstride" \
        "ldp_destroyed|shmem_ctx_longdouble_p: usage error: $gone" \
        "ldg_garbage|shmem_ctx_longdouble_g: usage error: $bad"; do
        mode=${row%%|*}
        want="openshmem: ${row#*|}"
        name="ctx_rma/$mode"
        log="$out/ctx_rma.$mode.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$out/ctx_rma" "$mode" > "$log" 2>&1 < /dev/null
        rc=$?
        returned=$(grep -c "PE 0 returned from $mode" "$log")
        errs=$(grep -c "openshmem: " "$log")
        hit=$(grep -c -E -- "$want" "$log")
        verdict=PASS
        if [ "$rc" -eq 0 ] || [ "$rc" -eq 124 ] || [ "$returned" -ne 0 ] || [ "$hit" -ne 1 ] \
            || [ "$errs" -ne 1 ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s expected-line=%s returned=%s errors=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$hit" "$returned" "$errs" "$log"
    done
done
# ctx_amo.c (#147). scope-strict discriminates only where the AMO needs the
# stalled PE's progress, so it runs with UCX_TLS=tcp,self inline (ignored by
# a libfabric build, which defaults to tcp;ofi_rxm), with
# OPENSHMEM_RS_PROGRESS_THREAD=0 (no progress thread on the stalled PE in a
# progress-thread build; ignored otherwise) and without
# OPENSHMEM_RS_FI_PROGRESS (manual progress even under conformance_run.sh's
# C4, which exports =auto; provider progress would execute the add).
if ! "$here/bin/oshcc" -std=c11 -Wall -Wextra -Werror -O2 -o "$out/ctx_amo" \
    "$here/tests-c/ctx_amo.c"; then
    echo "BUILD FAIL ctx_amo"
    exit 1
fi
for np in "${nps[@]}"; do
    for mode in types bitwise scope; do
        log="$out/ctx_amo.$mode.np$np.log"
        if [ "$mode" = scope ]; then
            name="ctx_amo/scope-strict"
            env -u OPENSHMEM_RS_FI_PROGRESS UCX_TLS=tcp,self \
                OPENSHMEM_RS_PROGRESS_THREAD=0 timeout 180 \
                "$here/bin/oshrun" -np "$np" "$out/ctx_amo" scope strict \
                > "$log" 2>&1 < /dev/null
        else
            name="ctx_amo/$mode"
            timeout 180 "$here/bin/oshrun" -np "$np" "$out/ctx_amo" "$mode" \
                > "$log" 2>&1 < /dev/null
        fi
        rc=$?
        noise=$(grep -c -E "endpoint close failed|Connection reset|exited improperly|endpoint close drain timed out|openshmem: " "$log")
        got=$(grep -c "ctx_amo $mode: PE .* OK" "$log")
        verdict=PASS
        if [ "$rc" -ne 0 ] || [ "$noise" -ne 0 ] || [ "$got" -ne "$np" ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s noise=%-3s lines=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$noise" "$got" "$log"
    done
done
gone='the communication context was destroyed \(or never created\)'
bad='invalid communication-context handle \(neither SHMEM_CTX_DEFAULT nor a shmem_ctx_create result\)'
for np in "${nps[@]}"; do
    for row in "amo_destroyed|openshmem: shmem_ctx_uint64_atomic_add: usage error: $gone" \
        "fetch_garbage|openshmem: shmem_ctx_int_atomic_fetch: usage error: $bad"; do
        mode=${row%%|*}
        want=${row#*|}
        name="ctx_amo/$mode"
        log="$out/ctx_amo.$mode.np$np.log"
        timeout 120 "$here/bin/oshrun" -np "$np" "$out/ctx_amo" "$mode" > "$log" 2>&1 < /dev/null
        rc=$?
        returned=$(grep -c "PE 0 returned from $mode" "$log")
        errs=$(grep -c "openshmem: " "$log")
        hit=$(grep -c -E -- "$want" "$log")
        verdict=PASS
        if [ "$rc" -eq 0 ] || [ "$rc" -eq 124 ] || [ "$returned" -ne 0 ] || [ "$hit" -ne 1 ] \
            || [ "$errs" -ne 1 ]; then
            verdict=FAIL
            fail=1
        fi
        printf '%-4s np%-2s %-24s rc=%-3s expected-line=%s returned=%s errors=%s  (%s)\n' \
            "$verdict" "$np" "$name" "$rc" "$hit" "$returned" "$errs" "$log"
    done
done
exit "$fail"
