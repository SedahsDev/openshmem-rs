/* progress_self_amo.c — a PE that loops on self-targeted AMOs keeps serving
 * its peers (§Execution Model, "Progress of OpenSHMEM Operations"; #102).
 *
 * Regression test for #102: on UCX the self endpoint completes a
 * self-targeted AMO immediately, and before the fix such a call returned
 * without a worker progress round. A PE spinning on one then never applied
 * the peers' AMOs that need its progress (software-emulated AMOs on UCX
 * sm/tcp), and the peers hung. The three phases are reduced forms of the
 * SOS v1.3.5 unit tests that hung:
 *
 * 1. set_fetch: PE 0 sets PE 1's word while PE 1 spins on
 *    shmem_TYPE_fetch of its OWN word, then each PE passes the value on
 *    to its successor (a ring), for int (32-bit) and long (64-bit).
 * 2. test_lock_cswap: a cswap lock homed on PE 0. PE 1 takes it before a
 *    barrier; after the barrier PE 0 tells PE 1 it is about to spin, then
 *    spins on shmem_long_cswap of its OWN lock word; PE 1 releases with a
 *    cswap into PE 0 only after that signal. Every other PE also spins on
 *    the (remote) cswap. Each holder checks the lock is exclusive
 *    (a swap of a holder word on PE 0 must return 0) and counts itself in.
 * 3. test_lock: the same shape with shmem_set_lock / shmem_test_lock /
 *    shmem_clear_lock (every lock is homed on PE 0, so PE 0's
 *    shmem_test_lock is a self-targeted cswap).
 *
 * Usage: progress_self_amo [phase]   (1, 2 or 3; default: all three)
 *
 * Asserts: the job completes (dvm_smoke.sh kills it after its timeout, rc
 * 124 => FAIL), the ring values arrive, every PE holds each lock exactly
 * once, and no two PEs hold a lock at once. On the base commit of #102
 * (UCX default TLS on one host, default build) each phase hangs: the peer
 * waits on an AMO only the spinning PE's progress can apply.
 *
 * What it does NOT prove: that a peer's AMO is software-emulated on every
 * transport (with hardware AMOs the peer completes without the spinner's
 * progress and the test passes either way), or anything about a PE that
 * computes OUTSIDE the library (#59; the progress-thread feature). PE 1
 * releases only after PE 0's "spinning" put, i.e. once PE 0 has left the
 * barrier and is about to spin, so on the base commit the hang does not
 * depend on barrier exit order (it hung on every launch on Beast). */
/* Uses 1.3 AMO names (deprecated in 1.4, still required): opt out of
 * shmem.h's deprecation attribute (decision D3, #128). */
#define SHMEM_NO_DEPRECATION_WARNINGS
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>

static int var_int = -1;
static long var_long = -1;
static long cswap_lock;
static long set_lock_word;
static int spinning;
static long holder;
static int held;

static void fail(int me, const char *what, long got, long expected) {
    fprintf(stderr, "progress_self_amo: PE %d: %s: got %ld, expected %ld\n", me, what, got,
            expected);
    shmem_global_exit(1);
}

static void set_fetch_ring(int me, int npes) {
    if (me == 0)
        shmem_int_set(&var_int, npes - 1, me);
    while (shmem_int_fetch(&var_int, me) < 0)
        ;
    shmem_int_set(&var_int, me, (me + 1) % npes);

    if (me == 0)
        shmem_long_set(&var_long, npes - 1, me);
    while (shmem_long_fetch(&var_long, me) < 0)
        ;
    shmem_long_set(&var_long, me, (me + 1) % npes);

    shmem_barrier_all();
    long expected = (me + npes - 1) % npes;
    if (var_int != expected) fail(me, "set_fetch int ring value", var_int, expected);
    if (var_long != expected) fail(me, "set_fetch long ring value", var_long, expected);
}

/* The critical section: exclusive (the holder word on PE 0 is free) and
 * counted (the counter on PE 0). */
static void critical_section(int me) {
    long prev = shmem_long_swap(&holder, me + 1, 0);
    if (prev != 0) fail(me, "lock holder word on entry", prev, 0);
    shmem_int_finc(&held, 0);
    prev = shmem_long_swap(&holder, 0, 0);
    if (prev != me + 1) fail(me, "lock holder word on exit", prev, me + 1);
}

static void check_held(int me, int npes, const char *phase) {
    shmem_barrier_all();
    if (me == 0 && held != npes) fail(me, phase, held, npes);
    shmem_barrier_all();
}

static void cswap_lock_phase(int me, int npes) {
    if (me == 1) {
        long prev = shmem_long_cswap(&cswap_lock, 0, me + 1, 0);
        if (prev != 0) fail(me, "PE 1's first cswap acquire", prev, 0);
        critical_section(me);
    }
    shmem_barrier_all(); /* PE 1 holds the lock */

    if (me == 1) {
        shmem_int_wait_until(&spinning, SHMEM_CMP_EQ, 1);
        long prev = shmem_long_cswap(&cswap_lock, me + 1, 0, 0);
        if (prev != me + 1) fail(me, "cswap release", prev, me + 1);
    } else {
        if (me == 0) shmem_int_p(&spinning, 1, 1);
        while (shmem_long_cswap(&cswap_lock, 0, me + 1, 0) != 0)
            ;
        critical_section(me);
        long prev = shmem_long_cswap(&cswap_lock, me + 1, 0, 0);
        if (prev != me + 1) fail(me, "cswap release", prev, me + 1);
    }
    check_held(me, npes, "cswap lock: holders counted on PE 0");
}

static void set_lock_phase(int me, int npes) {
    if (me == 1) {
        shmem_set_lock(&set_lock_word);
        critical_section(me);
    }
    shmem_barrier_all(); /* PE 1 holds the lock */

    if (me == 1) {
        shmem_int_wait_until(&spinning, SHMEM_CMP_EQ, 1);
        shmem_clear_lock(&set_lock_word);
    } else if (me == 0) {
        shmem_int_p(&spinning, 1, 1);
        while (shmem_test_lock(&set_lock_word) != 0)
            ;
        critical_section(me);
        shmem_clear_lock(&set_lock_word);
    } else {
        shmem_set_lock(&set_lock_word);
        critical_section(me);
        shmem_clear_lock(&set_lock_word);
    }
    check_held(me, npes, "set/test lock: holders counted on PE 0");
}

int main(int argc, char **argv) {
    int phase = argc > 1 ? atoi(argv[1]) : 0;
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    if (npes < 2) {
        printf("progress_self_amo: PE %d OK (needs 2+ PEs; skipped)\n", me);
        shmem_finalize();
        return 0;
    }

    if (phase == 0 || phase == 1) set_fetch_ring(me, npes);
    if (phase == 0 || phase == 2) {
        spinning = 0;
        held = 0;
        shmem_barrier_all();
        cswap_lock_phase(me, npes);
    }
    if (phase == 0 || phase == 3) {
        spinning = 0;
        held = 0;
        shmem_barrier_all();
        set_lock_phase(me, npes);
    }

    printf("progress_self_amo: PE %d OK (phase %s)\n", me, phase ? argv[1] : "all");
    shmem_finalize();
    return 0;
}
