/* locks.c — §shmem_set_lock / §shmem_clear_lock / §shmem_test_lock.
 *
 * Four checks on three independent locks (two static `long`s and one
 * shmem_malloc'd `long`, all zero before first use, as §shmem_lock
 * requires):
 *
 * 1. test_lock semantics: PE 0 takes lock A with shmem_test_lock (returns
 *    0 on the free lock); every PE's shmem_test_lock(A) then returns 1
 *    without waiting (a blocking implementation would hang here: PE 0
 *    releases only after the next barrier), PE 0's own included. Lock B is
 *    independent: the last PE sets and clears it while A is held. After
 *    PE 0 clears A, the last PE's shmem_test_lock(A) returns 0 — which
 *    also shows the failed calls did not join a queue (PE 0's release
 *    would have handed the lock to a queued PE instead).
 * 2. Mutual exclusion: ROUNDS rounds per PE alternating locks A and C (C is
 *    in the symmetric heap). The critical section reads a counter on PE 0
 *    with shmem_getmem, reads a PAYLOAD-byte block on the last PE and
 *    checks that every byte carries the counter's value (the previous
 *    holder's put), then puts the new value into the block and the counter
 *    — all non-atomic, so two overlapping holders lose an update or see a
 *    mixed block. PE 0 asserts the exact totals.
 * 3. A put inside the critical section is visible to the next holder
 *    (§shmem_clear_lock): the block check in 2. It does NOT depend on
 *    clear_lock's quiet on the transports tested here: shmem_putmem
 *    already completes at the target inside the call on UCX, and a
 *    quiet-less mutant also passed on libfabric tcp;ofi_rxm. The check
 *    that does depend on it is the core DVM test's posted-AMO check
 *    (lock::tests::dvm_lock_counter_stress_and_test_lock); the C API has
 *    no posted AMOs yet (#73).
 * 4. FCFS: PE 0 holds lock B while the other PEs call shmem_set_lock(B) at
 *    staggered times (STAGGER_MS apart); each holder appends its PE number
 *    to a list on PE 0. The list must be exactly the arrival order — run
 *    twice, with PEs arriving in increasing and in DECREASING PE order, so
 *    a "lowest PE wins" or random hand-over fails. The stagger is wall
 *    clock: a PE delayed by more than STAGGER_MS on a loaded host would
 *    arrive late and fail the check (no such failure observed).
 *    Every PE waits out its stagger INSIDE the library (a loop of
 *    progress-driving shmem_long_wait_until calls), because on transports without passive progress (UCX tcp,
 *    libfabric tcp;ofi_rxm — #59) a PE that computes outside the library
 *    serves nothing: "arrival" is the moment PE 0's transport applies a
 *    waiter's tail AMO, so a computing PE 0 applies all pending arrivals
 *    later, in whatever order it reads them, and a computing waiter
 *    delays the barrier signals its peers' stagger starts from.
 *    LOCKS_HOME_COMPUTES=1 makes PE 0 sleep instead, which demonstrates
 *    the first effect (fails on default-build UCX tcp, passes with the
 *    progress-thread build).
 *
 * Prints "locks: OK" from PE 0 only when no PE saw an error (every PE's
 * count is gathered on PE 0 first); any failure prints a line and exits
 * nonzero. Does NOT prove anything about a transport the run does not
 * use, or FCFS for arrivals closer together than the stagger (the core's
 * model test covers arbitrary interleavings of the protocol). */
#define _POSIX_C_SOURCE 200809L
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROUNDS 200
#define PAYLOAD 4096
#define STAGGER_MS 150
#define MAX_PES 64

long lock_a, lock_b;
long counters[2];           /* used on PE 0: [0] for lock A, [1] for lock C */
unsigned char block[2][PAYLOAD]; /* used on the last PE */
long order[MAX_PES];        /* used on PE 0 */
long order_len;             /* used on PE 0 */
long pe_errors[MAX_PES];    /* used on PE 0: every PE's error count */

static int errors;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void sleep_ms(long ms) {
    struct timespec ts = {ms / 1000, (ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

static void expect(int ok, const char *what, int me) {
    if (!ok) {
        fprintf(stderr, "locks: PE %d: %s\n", me, what);
        errors++;
    }
}

static void test_lock_semantics(int me, int npes) {
    int last = npes - 1;
    if (me == 0) expect(shmem_test_lock(&lock_a) == 0, "test_lock on a free lock did not set it", me);
    shmem_barrier_all();
    double start = now_s();
    expect(shmem_test_lock(&lock_a) == 1, "test_lock on a held lock did not return 1", me);
    expect(now_s() - start < 5.0, "test_lock waited", me);
    if (me == last) {
        expect(shmem_test_lock(&lock_b) == 0, "lock B is not independent of lock A", me);
        shmem_clear_lock(&lock_b);
    }
    shmem_barrier_all();
    if (me == 0) shmem_clear_lock(&lock_a);
    shmem_barrier_all();
    if (me == last) {
        expect(shmem_test_lock(&lock_a) == 0, "released lock is not free", me);
        shmem_clear_lock(&lock_a);
    }
    shmem_barrier_all();
}

static void stress(int me, int npes, long *lock_c) {
    int last = npes - 1;
    unsigned char buf[PAYLOAD];
    for (int round = 0; round < ROUNDS; round++) {
        int which = (round + me) % 2;
        long *lock = which ? lock_c : &lock_a;
        shmem_set_lock(lock);
        long value;
        shmem_getmem(&value, &counters[which], sizeof value, 0);
        shmem_getmem(buf, block[which], PAYLOAD, last);
        size_t stale = 0;
        for (size_t i = 0; i < PAYLOAD; i++) stale += buf[i] != (unsigned char) value;
        if (stale) {
            fprintf(stderr, "locks: PE %d round %d: %zu of %d block bytes are not the previous "
                    "holder's (counter %ld)\n", me, round, stale, PAYLOAD, value);
            errors++;
        }
        if (round % 16 == 0) sleep_ms(1);
        value++;
        memset(buf, (unsigned char) value, PAYLOAD);
        shmem_putmem(block[which], buf, PAYLOAD, last);
        shmem_putmem(&counters[which], &value, sizeof value, 0);
        shmem_clear_lock(lock);
    }
    shmem_barrier_all();
    if (me == 0) {
        for (int which = 0; which < 2; which++) {
            long expected = (long) npes * ROUNDS / 2;
            if (counters[which] != expected) {
                fprintf(stderr, "locks: lock %c counter %ld, expected %ld\n", which ? 'C' : 'A',
                        counters[which], expected);
                errors++;
            }
        }
    }
    shmem_barrier_all();
}

/* Wait ms milliseconds inside the library, so this PE keeps serving its
 * peers (and delivering its own barrier signals) while it waits: every
 * shmem_long_wait_until call runs at least one transport progress round,
 * even when its condition already holds (the core's sync::progress_until).
 * (A loop of self-gets was not enough on UCX tcp in testing: the waiters'
 * arrival AMOs were not served in call order.) */
long always_zero;
static void library_wait_ms(long ms) {
    double end = now_s() + ms * 1e-3;
    while (now_s() < end) shmem_long_wait_until(&always_zero, SHMEM_CMP_EQ, 0);
}

/* rank = arrival position of this PE among PEs 1..npes-1 (1-based). */
static void fcfs(int me, int npes, int reversed) {
    if (me == 0) order_len = 0;
    shmem_barrier_all();
    if (me == 0) shmem_set_lock(&lock_b);
    shmem_barrier_all();
    int rank = me == 0 ? 0 : (reversed ? npes - me : me);
    if (me == 0) {
        long ms = (long) STAGGER_MS * npes + 300; /* every waiter has queued */
        const char *computes = getenv("LOCKS_HOME_COMPUTES");
        if (computes && computes[0] == '1')
            sleep_ms(ms);
        else
            library_wait_ms(ms);
    } else {
        library_wait_ms((long) STAGGER_MS * rank);
        shmem_set_lock(&lock_b);
    }
    long len;
    shmem_getmem(&len, &order_len, sizeof len, 0);
    long pe = me;
    shmem_putmem(&order[len], &pe, sizeof pe, 0);
    len++;
    shmem_putmem(&order_len, &len, sizeof len, 0);
    shmem_clear_lock(&lock_b);
    shmem_barrier_all();
    if (me == 0) {
        int ok = order_len == npes;
        for (int k = 1; ok && k < npes; k++)
            ok = order[k] == (reversed ? npes - k : k);
        ok = ok && order[0] == 0;
        if (!ok) {
            fprintf(stderr, "locks: FCFS (%s arrivals) acquisition order:", reversed ? "decreasing" : "increasing");
            for (long k = 0; k < order_len; k++) fprintf(stderr, " %ld", order[k]);
            fprintf(stderr, "\n");
            errors++;
        }
    }
    shmem_barrier_all();
}

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    if (npes > MAX_PES) {
        if (me == 0) fprintf(stderr, "locks: at most %d PEs\n", MAX_PES);
        return 1;
    }
    long *lock_c = shmem_malloc(sizeof *lock_c);
    if (lock_c == NULL) {
        fprintf(stderr, "locks: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }
    *lock_c = 0;
    shmem_barrier_all();

    test_lock_semantics(me, npes);
    stress(me, npes, lock_c);
    fcfs(me, npes, 0);
    fcfs(me, npes, 1);

    /* Gather every PE's error count on PE 0, so "locks: OK" covers all PEs. */
    long mine = errors;
    shmem_putmem(&pe_errors[me], &mine, sizeof mine, 0);
    shmem_barrier_all(); /* completes the puts (§shmem_barrier_all) */
    long total = 0;
    if (me == 0) {
        for (int pe = 0; pe < npes; pe++) total += pe_errors[pe];
        if (total == 0)
            printf("locks: OK (np%d)\n", npes);
        else
            fprintf(stderr, "locks: FAILED (%ld errors across PEs)\n", total);
    }

    shmem_free(lock_c);
    shmem_finalize();
    return errors || total ? 1 : 0;
}
