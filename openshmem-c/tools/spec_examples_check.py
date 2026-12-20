#!/usr/bin/env python3
"""Check the printed output of one OpenSHMEM spec example run (#66, #129).

Usage:
    tools/spec_examples_check.py [--spec 1.3|1.4] <example> <np> <stdout-file> <example-src-dir>
    tools/spec_examples_check.py [--spec 1.3|1.4] --self-test <example-src-dir>

`--spec` defaults to 1.3, the set the 1.3 claim was measured on. 1.4 checkers
cover the examples v1.4 still runs on a 1.3 library; examples that fail to
compile are not checked (the harness never calls this for them).

<example> is the example's file stem (`shmem_put_example`), <np> the PE
count it ran at, <stdout-file> the launch's stdout, <example-src-dir> the
directory holding the pinned example_code/ files (for the `.output`
listings). Exit 0 = the output matches, 1 = mismatch (diff printed), 2 =
usage error or no checker for <example>.

PEs print concurrently and the launcher merges their stdout, so every check
compares the MULTISET of lines (trailing whitespace stripped), never their
order. `doc` checks come from the specification itself: the `.output`
listings (Expected Output, 4 processors; compared exactly at np 4 and with
the same lines generalized to other np) and expected values stated in the
example's comments. `derived` checks are the lines the cited routine
semantics fix for that program; each checker names what it does NOT prove.
"""

import os
import re
import sys
from collections import Counter


def lines_of(path):
    with open(path, errors="replace") as f:
        return [l.rstrip() for l in f.read().splitlines()]


def ws(line):
    """Collapse whitespace runs (the writing_shmem example prints tabs)."""
    return " ".join(line.split())


# ---------------------------------------------------------------- checkers
# Each takes (np, stdout_lines, src_dir) and returns the expected multiset
# (a list) or a callable verdict (returns None on success, else a message).

def hello_openshmem(np, out, src):
    # doc: hello-openshmem-c.output (Expected Output, 4 processors).
    expected = ["Hello from %d of %d" % (i, np) for i in range(np)]
    if np == 4:
        expected = [l for l in lines_of(os.path.join(src, "hello-openshmem-c.output")) if l]
    return expected


def shmem_mype_example(np, out, src):
    return ["My PE id is: %d" % i for i in range(np)]


def shmem_npes_example(np, out, src):
    return ["Number of PEs executing this program is: %d" % np]


def shmem_global_exit_example(np, out, src):
    # PE 0 exits before printing anything; the rest never print. The
    # status (EXIT_FAILURE) is checked by the driver.
    return []


def shmem_put_example(np, out, src):
    # §shmem_put + §shmem_barrier_all: PE 0's 10-element put to PE 1 is
    # complete at PE 1 once the barrier returns. Only dest[0] is printed, so
    # elements 1..9 are not checked.
    return ["dest[0] on PE %d is %d" % (i, 1 if i == 1 else 0) for i in range(np)]


def shmem_g_example(np, out, src):
    # §shmem_g: PE 0 reads x (statically 10101) from PE npes-1; at np 1
    # that is PE 0 itself. Proves the value of one remote read of static
    # (data-segment) symmetric memory.
    return ["0: y = 10101"] + ["%d: y = -1" % i for i in range(1, np)]


shmem_finalize_example = shmem_g_example  # same program, shmem_long_g


def shmem_p_example(np, out, src):
    # §shmem_p into a shmem_malloc'd double on PE 1, made visible by the
    # barrier; PE 1 compares against e within 1e-8.
    return ["OK"]


def shmem_iput_example(np, out, src):
    # §shmem_iput(dest, source, tst=1, sst=2, nelems=5, pe=1): dest[0..4]
    # on PE 1 = source[0,2,4,6,8].
    return ["dest on PE 1 is 1 3 5 7 9"]


def shmem_fadd_example(np, out, src):
    # §shmem_fadd: PE 1 adds 44 to PE 0's dst (22) and gets the old value.
    return (["0: old = -1, dst = 66", "1: old = 22, dst = 22"]
            + ["%d: old = -1, dst = 22" % i for i in range(2, np)])


def shmem_finc_example(np, out, src):
    # §shmem_finc: PE 0 increments PE 1's dst (22) and gets the old value.
    return (["0: old = 22, dst = 22", "1: old = -1, dst = 23"]
            + ["%d: old = -1, dst = 22" % i for i in range(2, np)])


def shmem_inc_example(np, out, src):
    # §shmem_inc: PE 0 increments PE 1's dst (74).
    return ["%d: dst = %d" % (i, 75 if i == 1 else 74) for i in range(np)]


def shmem_cswap_example(np, out, src):
    # doc (the example's prose, §shmem_cswap): the first PE to execute the
    # conditional swap writes its number to race_winner on PE 0 -> exactly
    # one "pe K was first" line. Which PE wins is not checked (a race).
    # Does NOT prove that every PE executed the cswap: the losers print
    # nothing, so this shows only that exactly one swap saw -1.
    def verdict():
        winners = [l for l in out if re.fullmatch(r"pe (\d+) was first", l)]
        other = [l for l in out if l not in winners]
        if len(winners) != 1 or other or int(winners[0].split()[1]) >= np:
            return "expected exactly one 'pe K was first' line with 0 <= K < %d" % np
        return None
    return verdict


def shmem_swap_example(np, out, src):
    # §shmem_swap: each odd PE swaps its number into (me+1)%npes, whose
    # dest still holds that PE's number. The odd PE's own dest is printed
    # before shmem_free's barrier; no PE swaps into an odd PE at an even
    # np, and at an odd np the last PE is even, so dest = me.
    return ["%d: dest = %d, swapped = %d" % (i, i, (i + 1) % np)
            for i in range(np) if i & 1]


def shmem_fence_example(np, out, src):
    # §shmem_fence + §shmem_barrier_all: dest[0] = 1 on PEs 1 and 2 after the
    # barrier. The put1-before-put3 ordering the fence guarantees is not
    # observable in this output (the barrier completes everything).
    return ["dest[0] on PE %d is %d" % (i, 1 if i in (1, 2) else 0) for i in range(np)]


def shmem_quiet_example(np, out, src):
    # doc: the example's comments state x: {1,2,3} and y: 90 (§shmem_quiet:
    # put1/put2 complete before PE 0's gets).
    return ["x: {1,2,3}", "y: 90"]


def shmem_barrierall_example(np, out, src):
    # §shmem_barrier_all: every PE's shmem_int_p of 4 into its successor's
    # x is complete when the barrier returns.
    return ["%d: x = 4" % i for i in range(np)]


def shmem_barrier_example(np, out, src):
    # §shmem_barrier over the even PEs (PE_start 0, logPE_stride 1,
    # size ceil(npes/2)); each even PE puts 4 into the next even PE's x.
    # Racy by construction: an even PE's local store x = 1000+me is not
    # ordered against the peer's put into the same x, so either value is
    # a correct result. Odd PEs never synchronize and are never targeted at
    # an even np. At an odd np the last (even) PE puts into PE 1, which is
    # not in the barrier, so PE 1's x is unordered too: the example is only
    # judged at an even np (table rule `even`; any other np is rejected).
    # Does NOT prove the barrier synchronized anything: x is printed by
    # each PE right after its own barrier and either value is accepted.
    def verdict():
        if np % 2:
            return "shmem_barrier_example is only checked at an even np (got %d)" % np
        problems = []
        seen = Counter(out)
        for i in range(np):
            if i % 2:
                want = {"%d: x = 10101" % i}
            else:
                want = {"%d: x = 4" % i, "%d: x = %d" % (i, 1000 + i)}
            hits = sum(seen[l] for l in want)
            if hits != 1:
                problems.append("PE %d: expected one of %s" % (i, sorted(want)))
            for l in want:
                seen.pop(l, None)
        if seen:
            problems.append("unexpected lines: %s" % sorted(seen))
        return "; ".join(problems) or None
    return verdict


def shmem_broadcast_example(np, out, src):
    # §shmem_broadcast: dest on every PE except the root (PE 0) receives
    # source; the root's dest is not updated (stays 0, static storage).
    return ["0: 0, 0, 0, 0"] + ["%d: 0, 1, 2, 3" % i for i in range(1, np)]


def shmem_collect_example(np, out, src):
    # §shmem_collect: dest is the concatenation of every PE's 2 elements
    # in PE order: 0, 1, ..., 2*npes-1 on every PE.
    row = ", ".join(str(v) for v in range(2 * np))
    return ["%d: %s" % (i, row) for i in range(np)]


def shmem_alltoall_example(np, out, src):
    # §shmem_alltoall: the example verifies dest itself and prints an
    # "ERROR" line per wrong element, so a correct run prints nothing.
    return []


shmem_alltoalls_example = shmem_alltoall_example


def shmem_lock_example(np, out, src):
    # §shmem_set_lock/§shmem_clear_lock: every PE takes and releases the
    # lock once. stdout is a pipe (fully buffered per PE) so the merged
    # order cannot show mutual exclusion; this checks only that every PE
    # got through the lock (no deadlock) and printed both lines.
    exp = []
    for i in range(np):
        exp += ["%d: sleeping 1 second..." % i, "%d: sleeping...done" % i]
    return exp


def shmem_ptr_example(np, out, src):
    # §shmem_ptr may return NULL when PE 1's memory is not directly
    # accessible; both outcomes are correct. Non-NULL: PE 1 sees 1..100.
    # NULL: PE 0 says so and PE 1 sees its untouched (zero) array.
    # Does NOT prove shmem_ptr returns non-NULL where direct access is
    # possible (a NULL there is conforming, so it passes).
    tail = [""]
    direct = ["bigd on PE 1 is:"] + [" %d" % (i + 1) for i in range(100)] + tail
    null = (["can't use pointer to directly access PE 1's array", "bigd on PE 1 is:"]
            + [" 0"] * 100 + tail)

    def verdict():
        if Counter(out) in (Counter(direct), Counter(null)):
            return None
        return "neither the direct-access nor the NULL-pointer output (%d lines)" % len(out)
    return verdict


def writing_shmem_example(np, out, src):
    # doc: writing_shmem_example.output (Expected Output, 4 processors),
    # compared with whitespace runs collapsed (the program prints tabs).
    row = " ".join(str(i) for i in range(16))
    expected = ["dest on PE %d is %s" % (i, row) for i in range(1, np)]
    if np == 4:
        expected = [ws(l) for l in lines_of(os.path.join(src, "writing_shmem_example.output")) if l]
    return expected


# --------------------------------------------------------- v1.4 checkers
# Only the examples whose printed text changed, or that v1.4 added. The
# rest reuse the 1.3 functions: a `%ld`/`%hd` of a small integer prints the
# same characters as `%d`.

def shmem_barrier_example_14(np, out, src):
    # v1.4 dropped the unordered local store. After the even-PE barrier each
    # even PE's x is 4 (the predecessor's put); odd PEs are never targeted
    # at an even np and stay 10101. The active set is exactly the even PEs
    # at any np, but at an odd np the last even PE's (me+2)%npes put lands
    # in PE 1, which is outside the barrier, so PE 1's x is unordered (as in
    # the 1.3 checker): the example is not judged there (table rule `even`).
    def verdict():
        if np % 2:
            return "shmem_barrier_example is only checked at an even np (got %d)" % np
        want = ["%d: x = %d" % (i, 4 if i % 2 == 0 else 10101) for i in range(np)]
        if Counter(out) != Counter(want):
            return "expected %s" % want
        return None
    return verdict


def shmem_sync_example_14(np, out, src):
    # Same shape as the v1.4 barrier example: even PEs put 4 to the next
    # even PE, quiet, then shmem_sync on that set. At an even np the last
    # even PE's (me+2)%npes stays inside the set, so even PEs print 4 and
    # odd PEs (never targeted) stay 10101. At an odd np PE 1's x is
    # unordered; the table rule is `even` and this checker rejects there.
    def verdict():
        if np % 2:
            return "shmem_sync_example is only checked at an even np (got %d)" % np
        want = ["%d: x = %d" % (i, 4 if i % 2 == 0 else 10101) for i in range(np)]
        if Counter(out) != Counter(want):
            return "expected %s" % want
        return None
    return verdict


def shmem_test_example1(np, out, src):
    # §shmem_test (v1.4 example 1): wait_vars is shmem_calloc'd (zeroed);
    # every PE k >= 1 puts k into wait_vars[k] on PE 0, and PE 0 polls the
    # slots round-robin with shmem_test(.., SHMEM_CMP_NE, 0) and prints the
    # index of the first slot it sees change. Which PE wins is a race, so
    # the checker accepts exactly one PE 0 line naming any PE 1..np-1 and
    # nothing else. It does not prove polling order or fairness; it proves
    # calloc zeroed slot 0 (else PE 0 would report itself) and that
    # shmem_long_test observed a remote shmem_p.
    def verdict():
        if np < 2:
            return "shmem_test_example1 needs at least 2 PEs (got %d)" % np
        ok = ["PE 0 observed first update from PE %d" % k for k in range(1, np)]
        if len(out) != 1 or out[0] not in ok:
            return "expected exactly one of %s, got %s" % (ok, out[:5])
        return None
    return verdict


def shmem_collect_example_14(np, out, src):
    # §shmem_collect: PE me contributes me+1 elements, the values
    # me*(me+1)/2 .. through the next me elements, which concatenate to
    # 0 .. total-1 on every PE. total = np*(np+1)/2.
    total = np * (np + 1) // 2
    row = ", ".join(str(v) for v in range(total))
    return ["%d: %s" % (i, row) for i in range(np)]


def shmem_init_example_14(np, out, src):
    # receiver = 1 % npes. At np 1 that is PE 0 (a self-put); otherwise PE 1.
    # Only the receiver prints.
    return ["PE %d targ=33 (expect 33)" % (1 % np)]


def shmem_ctx_pipelined_reduce(np, out, src):
    # The §shmem_ctx_destroy example (v1.4 shmem_ctx_destroy.tex:58): two
    # contexts alternate pipeline
    # stages of shmem_put_nbi(ctx, ...), each stage completed by
    # shmem_ctx_quiet(ctx) + shmem_sync_all before it is summed. The program
    # never prints out_buf (or anything else), so the output check is "no
    # stdout at all"; the rest of the evidence is the table's rc 0 inside its
    # timeout (a context quiet that never completes is a timeout FAIL). It
    # does not prove the reduced values.
    return []


def shmem_ctx(np, out, src):
    # The §Thread support / §shmem_ctx_create example (v1.4
    # example_code/shmem_ctx.c): init_thread(MULTIPLE) (shmem_global_exit(1)
    # when it is not provided), an OpenMP region in which every thread
    # creates a SHMEM_CTX_PRIVATE context and shmem_atomic_fetch_inc's task
    # counters on every PE through it, then shmem_long_sum_to_all. It prints
    # only on an error path ("<pe>: Error creating context (<ret>)", followed
    # by shmem_global_exit(2)), so the output check is "no stdout at all";
    # main returns 0 exactly when the reduced task count equals ntasks *
    # npes, which the table's rc 0 checks. Run only under
    # THREAD_LEVEL=MULTIPLE (conformance_run.sh M1/M3, #152).
    return []


def shmem_lock_example_14(np, out, src):
    # §shmem_set_lock: each PE, holding the lock, reads count on PE 0, prints
    # it and puts the incremented value back. A correct run prints each PE
    # once and each count 0..np-1 once. Which PE observes which count is the
    # arrival order and is not checked (not a proof of FCFS, only that the
    # lock serialized the increment).
    def verdict():
        parsed = []
        other = []
        for line in out:
            m = re.fullmatch(r"(\d+): count is (\d+)", line)
            if m:
                parsed.append((int(m.group(1)), int(m.group(2))))
            elif line:
                other.append(line)
        pes = sorted(pe for pe, _ in parsed)
        counts = sorted(c for _, c in parsed)
        if other or pes != list(range(np)) or counts != list(range(np)):
            return "expected each PE once and counts 0..%d once, got %s" % (np - 1, out)
        return None
    return verdict


def shmem_npes_example_14(np, out, src):
    return ["I am #%d of %d PEs executing this program" % (i, np) for i in range(np)]


def shmem_ptr_example_14(np, out, src):
    # §shmem_ptr may return NULL when PE 1 is not directly accessible; both
    # outcomes are conforming. This library returns NULL for a peer (rkey_ptr
    # is not implemented), so the NULL lines are what a run prints today.
    # Does NOT prove a non-NULL return where direct access is possible.
    direct = ["PE 1 dest: 1, 2, 3, 4"]
    null = ["can't use pointer to directly access PE 1's dest array",
            "PE 1 dest: 0, 0, 0, 0"]

    def verdict():
        if Counter(out) in (Counter(direct), Counter(null)):
            return None
        return "neither the direct-access nor the NULL-pointer output (%d lines)" % len(out)
    return verdict


def shmem_quiet_example_14(np, out, src):
    # doc: the example's comments state x: { 1, 2, 3 } and y: 90. v1.4
    # prints spaces inside the braces; the 1.3 listing did not.
    return ["x: { 1, 2, 3 }", "y: 90"]


def shmem_atomic_add_example(np, out, src):
    # §shmem_atomic_add: PE 1 adds 44 to PE 0's dst (22). Non-fetching,
    # so the print is the post-barrier local value only.
    return ["%d: dst = %d" % (i, 66 if i == 0 else 22) for i in range(np)]


def shmem_atomic_compare_swap_example(np, out, src):
    # The first PE whose compare-swap sees -1 on PE 0 prints. Exactly one
    # "PE K was first" line (capital PE; the 1.3 example used "pe"). Which
    # PE wins is arrival order and is not checked. Does NOT prove every PE
    # executed the swap: losers print nothing.
    def verdict():
        winners = [l for l in out if re.fullmatch(r"PE (\d+) was first", l)]
        other = [l for l in out if l not in winners]
        if len(winners) != 1 or other or int(winners[0].split()[1]) >= np:
            return "expected exactly one 'PE K was first' line with 0 <= K < %d" % np
        return None
    return verdict


CHECKERS = {
    "hello-openshmem": hello_openshmem,
    "shmem_alltoall_example": shmem_alltoall_example,
    "shmem_alltoalls_example": shmem_alltoalls_example,
    "shmem_barrier_example": shmem_barrier_example,
    "shmem_barrierall_example": shmem_barrierall_example,
    "shmem_broadcast_example": shmem_broadcast_example,
    "shmem_collect_example": shmem_collect_example,
    "shmem_cswap_example": shmem_cswap_example,
    "shmem_fadd_example": shmem_fadd_example,
    "shmem_fence_example": shmem_fence_example,
    "shmem_finalize_example": shmem_finalize_example,
    "shmem_finc_example": shmem_finc_example,
    "shmem_g_example": shmem_g_example,
    "shmem_global_exit_example": shmem_global_exit_example,
    "shmem_inc_example": shmem_inc_example,
    "shmem_iput_example": shmem_iput_example,
    "shmem_lock_example": shmem_lock_example,
    "shmem_mype_example": shmem_mype_example,
    "shmem_npes_example": shmem_npes_example,
    "shmem_p_example": shmem_p_example,
    "shmem_ptr_example": shmem_ptr_example,
    "shmem_put_example": shmem_put_example,
    "shmem_quiet_example": shmem_quiet_example,
    "shmem_swap_example": shmem_swap_example,
    "writing_shmem_example": writing_shmem_example,
}
# shmem_add_example has no checker: it assigns shmem_add's void result
# (`old = shmem_add(...)`), which no conforming shmem.h compiles, so it
# is never built or run (see spec/ignored-examples.txt).

# v1.4 examples. shmem_ctx (thread column MULTIPLE) is DEFERred by the
# default FUNNELED run, so its checker runs only under THREAD_LEVEL=MULTIPLE
# (#152). shmem_ctx_pipelined_reduce links once the context RMA routines are
# exported (#146). The six
# shmem_atomic_* examples run once the non-ctx names exist (#133); their
# checkers are the 1.3 routines where the printed text is unchanged.
# shmem_sync_example links as of #138 and is checked like the v1.4 barrier
# example; shmem_test_example1 links once shmem_long_test (#136) and
# shmem_calloc (#137) are both exported.
CHECKERS_14 = {
    "hello-openshmem": hello_openshmem,
    "shmem_atomic_add_example": shmem_atomic_add_example,
    "shmem_atomic_compare_swap_example": shmem_atomic_compare_swap_example,
    "shmem_atomic_fetch_add_example": shmem_fadd_example,
    "shmem_atomic_fetch_inc_example": shmem_finc_example,
    "shmem_atomic_inc_example": shmem_inc_example,
    "shmem_atomic_swap_example": shmem_swap_example,
    "shmem_alltoall_example": shmem_alltoall_example,
    "shmem_alltoalls_example": shmem_alltoalls_example,
    "shmem_barrier_example": shmem_barrier_example_14,
    "shmem_barrierall_example": shmem_barrierall_example,
    "shmem_broadcast_example": shmem_broadcast_example,
    "shmem_collect_example": shmem_collect_example_14,
    "shmem_ctx": shmem_ctx,
    "shmem_ctx_pipelined_reduce": shmem_ctx_pipelined_reduce,
    "shmem_fence_example": shmem_fence_example,
    "shmem_finalize_example": shmem_finalize_example,
    "shmem_g_example": shmem_g_example,
    "shmem_global_exit_example": shmem_global_exit_example,
    "shmem_init_example": shmem_init_example_14,
    "shmem_iput_example": shmem_iput_example,
    "shmem_lock_example": shmem_lock_example_14,
    "shmem_npes_example": shmem_npes_example_14,
    "shmem_p_example": shmem_p_example,
    "shmem_ptr_example": shmem_ptr_example_14,
    "shmem_put_example": shmem_put_example,
    "shmem_quiet_example": shmem_quiet_example_14,
    "shmem_sync_example": shmem_sync_example_14,
    "shmem_test_example1": shmem_test_example1,
    "writing_shmem_example": writing_shmem_example,
}

WS_COLLAPSED = {"writing_shmem_example"}
# Checkers whose expected output is defined only at an even np (the table's
# `even` rule); at an odd np they reject every output.
EVEN_NP_ONLY = {"shmem_barrier_example", "shmem_sync_example"}


def tables_for(spec):
    if spec == "1.3":
        return CHECKERS, VERDICT_SAMPLES, VERDICT_WRONG
    if spec == "1.4":
        return CHECKERS_14, VERDICT_SAMPLES_14, VERDICT_WRONG_14
    raise SystemExit("spec %s is not 1.3 or 1.4" % spec)


def check(name, np, out, src, checkers=None):
    """None when `out` (stdout lines) is a correct result, else a message."""
    checkers = CHECKERS if checkers is None else checkers
    if name in WS_COLLAPSED:
        out = [ws(l) for l in out]
    result = checkers[name](np, out, src)
    if callable(result):
        problem = result()
    else:
        want, got = Counter(result), Counter(out)
        problem = None
        if want != got:
            missing = sorted((want - got).elements())
            extra = sorted((got - want).elements())
            problem = "missing %d line(s) %s; unexpected %d line(s) %s" % (
                len(missing), missing[:5], len(extra), extra[:5])
    return problem


# Correct outputs for the checkers that return a verdict instead of a list
# (np -> list of sample outputs, every one of which must pass).
VERDICT_SAMPLES = {
    "shmem_cswap_example": lambda np: [["pe %d was first" % (np - 1)]],
    "shmem_barrier_example": lambda np: [
        ["%d: x = %d" % (i, 10101 if i % 2 else 4) for i in range(np)],
        ["%d: x = %d" % (i, 10101 if i % 2 else 1000 + i) for i in range(np)]],
    "shmem_ptr_example": lambda np: [
        ["bigd on PE 1 is:"] + [" %d" % (i + 1) for i in range(100)] + [""],
        ["can't use pointer to directly access PE 1's array", "bigd on PE 1 is:"]
        + [" 0"] * 100 + [""]],
}
# Wrong outputs for them (each must FAIL).
VERDICT_WRONG = {
    "shmem_cswap_example": lambda np: [[], ["pe 0 was first", "pe 1 was first"],
                                       ["pe %d was first" % np]],
    "shmem_barrier_example": lambda np: [
        ["%d: x = %d" % (i, 10101 if i % 2 else 5) for i in range(np)],
        ["%d: x = 4" % i for i in range(np)]],
    "shmem_ptr_example": lambda np: [
        ["bigd on PE 1 is:"] + [" 0"] * 100 + [""],
        ["bigd on PE 1 is:"] + [" %d" % (i + 1) for i in range(99)] + [""]],
}

VERDICT_SAMPLES_14 = {
    "shmem_atomic_compare_swap_example": lambda np: [
        ["PE 0 was first"],
        ["PE %d was first" % (np - 1)]],
    "shmem_barrier_example": lambda np: [
        ["%d: x = %d" % (i, 4 if i % 2 == 0 else 10101) for i in range(np)]],
    "shmem_sync_example": lambda np: [
        ["%d: x = %d" % (i, 4 if i % 2 == 0 else 10101) for i in range(np)]],
    "shmem_lock_example": lambda np: [
        ["%d: count is %d" % (i, i) for i in range(np)],
        ["%d: count is %d" % (i, (np - 1) - i) for i in range(np)]],
    "shmem_ptr_example": lambda np: [
        ["PE 1 dest: 1, 2, 3, 4"],
        ["can't use pointer to directly access PE 1's dest array",
         "PE 1 dest: 0, 0, 0, 0"]],
    "shmem_test_example1": lambda np: [
        ["PE 0 observed first update from PE %d" % k] for k in range(1, np)],
}
VERDICT_WRONG_14 = {
    "shmem_atomic_compare_swap_example": lambda np: [
        [],
        ["PE 0 was first", "PE 1 was first"],
        ["PE %d was first" % np],
        ["pe 0 was first"]],
    "shmem_barrier_example": lambda np: [
        ["%d: x = 10101" % i for i in range(np)],
        ["%d: x = 4" % i for i in range(np)]],
    "shmem_sync_example": lambda np: [
        ["%d: x = 10101" % i for i in range(np)],
        ["%d: x = 4" % i for i in range(np)]],
    "shmem_lock_example": lambda np: [
        ["%d: count is 0" % i for i in range(np)],
        ["%d: count is %d" % (i, i) for i in range(np)] + ["extra"]],
    "shmem_ptr_example": lambda np: [
        ["PE 1 dest: 0, 0, 0, 0"],
        ["PE 1 dest: 1, 2, 3, 4",
         "can't use pointer to directly access PE 1's dest array"]],
    "shmem_test_example1": lambda np: [
        ["PE 0 observed first update from PE 0"],
        ["PE 0 observed first update from PE %d" % np],
        [],
        ["PE 0 observed first update from PE 1"] * 2],
}


def self_test(src, spec="1.3"):
    """Exercise every checker on correct and corrupted outputs at np 2..4.

    No reference OpenSHMEM implementation is available to produce real
    passing runs of every example, so this proves the checkers accept the
    outputs they claim to and reject a dropped, an added and (for the
    verdict checkers) a wrong-valued line, and that an even-np-only checker
    rejects every output at an odd np. It also proves that at np 4 the
    generalized hello/writing_shmem expectations equal the spec's .output
    listings.
    """
    checkers, samples, wrong = tables_for(spec)
    problems = []
    for name, fn in sorted(checkers.items()):
        for np in (2, 3, 4):
            if name in EVEN_NP_ONLY and np % 2:
                # Undefined at odd np: any output, even an even-np-correct
                # one, must be rejected rather than judged.
                for out in samples[name](np):
                    if check(name, np, out, src, checkers) is None:
                        problems.append("%s np%d accepted an output at an odd np" % (name, np))
                continue
            if name in samples:
                good, bad = samples[name](np), wrong[name](np)
            else:
                exp = fn(np, [], src)
                good = [list(reversed(exp))]  # order must not matter
                bad = [exp + ["unexpected line"]] + ([exp[:-1]] if exp else [])
            for out in good:
                msg = check(name, np, out, src, checkers)
                if msg:
                    problems.append("%s np%d rejected a correct output: %s" % (name, np, msg))
            for out in bad:
                if check(name, np, out, src, checkers) is None:
                    problems.append("%s np%d accepted a wrong output %r" % (name, np, out[:3]))
    for name, gen in (("hello-openshmem", lambda: ["Hello from %d of 4" % i for i in range(4)]),
                      ("writing_shmem_example",
                       lambda: ["dest on PE %d is %s" % (i, " ".join(map(str, range(16))))
                                for i in range(1, 4)])):
        if Counter(checkers[name](4, [], src)) != Counter(gen()):
            problems.append("%s: the np-4 .output listing differs from the generalized lines" % name)
    for p in problems:
        print("self-test FAIL: " + p)
    print("self-test: %d checkers, %s" % (len(checkers), "FAIL" if problems else "ok"))
    return 1 if problems else 0


def main():
    args = sys.argv[1:]
    spec = "1.3"
    if args and args[0] == "--spec":
        if len(args) < 2:
            print(__doc__, file=sys.stderr)
            return 2
        spec = args[1]
        args = args[2:]
    if len(args) == 2 and args[0] == "--self-test":
        return self_test(args[1], spec)
    if len(args) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        checkers, _, _ = tables_for(spec)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2
    name, np, path, src = args[0], int(args[1]), args[2], args[3]
    if name not in checkers:
        print("no output checker for %s" % name, file=sys.stderr)
        return 2
    problem = check(name, np, lines_of(path), src, checkers)
    if problem:
        print("output mismatch: %s" % problem)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
