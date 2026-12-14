/* wait_pingpong.c — §shmem_wait: every wait routine x every SHMEM_CMP_*
 * operator, as a ping-pong between PE pairs (0,1), (2,3), ...; with an odd
 * PE count the last PE only joins the barriers.
 *
 * For each type (short, int, long, long long, and the untyped long
 * shmem_wait/shmem_wait_until) there are 7 cases: wait_until with each of
 * the six operators against cmp_value = -2, plus wait (ivar != 7). Every
 * case slot starts at a value for which the condition is FALSE, and the
 * only write to it is one putmem of a value for which it is TRUE:
 *   ping: the even PE puts into the odd PE's ping slot; the odd PE waits;
 *   pong: the odd PE then puts into the even PE's pong slot; the even PE waits.
 * So both PEs call every routine with every operator.
 *
 * Asserts: each wait returns only after the single update landed (the slot
 * holds exactly the put value; a premature return would still show the
 * initial value). A wrong comparison (e.g. unsigned instead of signed: the
 * GT case puts 5 against -2) makes the wait never return — the smoke's
 * timeout reports it as a FAIL. Does NOT test partial updates (see
 * tests-c/wait_tear_probe.c) or passive progress (the waiter is inside the
 * library throughout). */
/* Covers the deprecated shmem_wait / shmem_TYPE_wait / long shmem_wait_until
 * on purpose (1.4 still requires them): opt out of shmem.h's deprecation
 * attribute (decision D3, #128). */
#define SHMEM_NO_DEPRECATION_WARNINGS
#include <shmem.h>
#include <stdio.h>

#define NCASES 7
#define CMPV (-2)

/* wait_until cases: operator, initial (condition false), put (condition true). */
static const int ops[6] = {SHMEM_CMP_EQ, SHMEM_CMP_NE, SHMEM_CMP_GT,
                           SHMEM_CMP_LE, SHMEM_CMP_LT, SHMEM_CMP_GE};
static const long init_v[NCASES] = {0, -2, -3, 0, -2, -3, 7};
static const long put_v[NCASES] = {-2, 3, 5, -3, -100, -2, 8};

struct slots {
    short s_ping[NCASES], s_pong[NCASES];
    int i_ping[NCASES], i_pong[NCASES];
    long l_ping[NCASES], l_pong[NCASES];
    long long ll_ping[NCASES], ll_pong[NCASES];
    long u_ping[NCASES], u_pong[NCASES]; /* untyped shmem_wait[_until] */
};

static int errors;

#define CASES(T, NAME, PING, PONG, WAIT, WAIT_UNTIL)                                 \
    static void NAME(struct slots *sl, int pinger, int partner) {                    \
        for (int k = 0; k < NCASES; k++) {                                           \
            T value = (T) put_v[k];                                                  \
            T *mine = pinger ? &sl->PONG[k] : &sl->PING[k];                          \
            T *theirs = pinger ? &sl->PING[k] : &sl->PONG[k];                        \
            if (pinger) shmem_putmem(theirs, &value, sizeof value, partner);         \
            if (k < 6)                                                               \
                WAIT_UNTIL(mine, ops[k], (T) CMPV);                                  \
            else                                                                     \
                WAIT(mine, (T) 7);                                                   \
            if (*(volatile T *) mine != value) {                                     \
                fprintf(stderr, "wait_pingpong: %s case %d returned on %lld\n",      \
                        #WAIT_UNTIL, k, (long long) *(volatile T *) mine);           \
                errors++;                                                            \
            }                                                                        \
            if (!pinger) shmem_putmem(theirs, &value, sizeof value, partner);        \
        }                                                                            \
    }

CASES(short, run_short, s_ping, s_pong, shmem_short_wait, shmem_short_wait_until)
CASES(int, run_int, i_ping, i_pong, shmem_int_wait, shmem_int_wait_until)
CASES(long, run_long, l_ping, l_pong, shmem_long_wait, shmem_long_wait_until)
CASES(long long, run_longlong, ll_ping, ll_pong, shmem_longlong_wait,
      shmem_longlong_wait_until)
CASES(long, run_untyped, u_ping, u_pong, shmem_wait, shmem_wait_until)

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    struct slots *sl = (struct slots *) shmem_malloc(sizeof *sl);
    if (sl == NULL) {
        fprintf(stderr, "wait_pingpong: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }
    for (int k = 0; k < NCASES; k++) {
        sl->s_ping[k] = sl->s_pong[k] = (short) init_v[k];
        sl->i_ping[k] = sl->i_pong[k] = (int) init_v[k];
        sl->l_ping[k] = sl->l_pong[k] = init_v[k];
        sl->ll_ping[k] = sl->ll_pong[k] = (long long) init_v[k];
        sl->u_ping[k] = sl->u_pong[k] = init_v[k];
    }
    shmem_barrier_all(); /* every slot is initialized before any put lands */

    int partner = me ^ 1;
    int paired = partner < npes;
    if (paired) {
        int pinger = (me % 2) == 0;
        run_short(sl, pinger, partner);
        run_int(sl, pinger, partner);
        run_long(sl, pinger, partner);
        run_longlong(sl, pinger, partner);
        run_untyped(sl, pinger, partner);
    }

    shmem_barrier_all();
    shmem_free(sl);
    if (errors) {
        fprintf(stderr, "wait_pingpong: PE %d: %d failures\n", me, errors);
        shmem_global_exit(1);
    }
    if (paired)
        printf("wait_pingpong: PE %d OK (%d waits with PE %d)\n", me, 5 * NCASES, partner);
    else
        printf("wait_pingpong: PE %d OK (unpaired)\n", me);
    shmem_finalize();
    return 0;
}
