/* wait_tear_probe.c — empirical partial-update probe for §shmem_wait's
 * implementation note ("Partial updates to the memory must not cause
 * shmem_wait or shmem_wait_until to return"). NOT part of the smoke: it
 * measures the writer transport, it is not a pass/fail conformance test.
 *
 * PE 1 is a free-running writer: N putmem's of an ivar-sized (2/4/8-byte),
 * naturally aligned value into PE 0's ivar, alternating two patterns A and
 * B = ~A whose bytes all differ (and none is zero), then a 0 sentinel.
 * PE 0 waits with shmem_<T>_wait(ivar, last) and, after every return,
 * samples the ivar SAMPLES more times; any observed value that is not A, B
 * or the sentinel is a torn (partially applied) write. Other PEs idle.
 *
 * What a run shows: whether a tear was OBSERVED on this transport and host
 * in N writes. Zero tears is evidence, not proof — single-copy atomicity of
 * the writer's store is a property of the transport (see the core's
 * `sync` module docs for the per-transport table).
 * Exit status: 0 (counts are printed by PE 0; tears do not fail the run). */
/* Probes the deprecated shmem_wait / shmem_TYPE_wait routines too (1.4 still
 * requires them): opt out of shmem.h's deprecation attribute (decision D3,
 * #128). */
#define SHMEM_NO_DEPRECATION_WARNINGS
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>

#define SAMPLES 64

struct ivars {
    short s;
    int i;
    long l;
};

static long n_writes(void) {
    const char *env = getenv("WAIT_TEAR_N");
    return env ? atol(env) : 200000;
}

#define PROBE(T, FIELD, WAIT, A)                                                      \
    do {                                                                             \
        const T a = (T) (A), b = (T) ~(A), sentinel = 0;                             \
        long waits = 0, samples = 0, torn = 0;                                       \
        iv->FIELD = a;                                                               \
        shmem_barrier_all();                                                         \
        if (me == 1) {                                                               \
            for (long w = 0; w < n; w++) {                                           \
                const T v = (w & 1) ? a : b;                                         \
                shmem_putmem(&iv->FIELD, &v, sizeof v, 0);                           \
            }                                                                        \
            shmem_putmem(&iv->FIELD, &sentinel, sizeof sentinel, 0);                 \
        } else if (me == 0) {                                                        \
            T last = a;                                                              \
            for (;;) {                                                               \
                WAIT(&iv->FIELD, last);                                              \
                waits++;                                                             \
                T v = a;                                                             \
                for (int s = 0; s < SAMPLES; s++) {                                  \
                    v = *(volatile T *) &iv->FIELD;                                  \
                    samples++;                                                       \
                    if (v != a && v != b && v != sentinel) {                         \
                        if (torn < 5)                                                \
                            fprintf(stderr, "torn %s value 0x%llx\n", #T,            \
                                    (unsigned long long) v);                         \
                        torn++;                                                      \
                    }                                                                \
                }                                                                    \
                if (v == sentinel) break;                                            \
                last = v;                                                            \
            }                                                                        \
            printf("wait_tear_probe: %-5s %zu-byte: %ld writes, %ld waits, %ld samples, " \
                   "%ld torn\n", #T, sizeof(T), n, waits, samples, torn);            \
        }                                                                            \
        shmem_barrier_all();                                                         \
    } while (0)

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    if (shmem_n_pes() < 2) {
        fprintf(stderr, "wait_tear_probe: needs at least 2 PEs\n");
        shmem_global_exit(1);
    }
    long n = n_writes();
    struct ivars *iv = (struct ivars *) shmem_malloc(sizeof *iv);
    if (iv == NULL) shmem_global_exit(1);

    PROBE(short, s, shmem_short_wait, 0x0F5A);
    PROBE(int, i, shmem_int_wait, 0x0123ABCD);
    PROBE(long, l, shmem_long_wait, 0x0123456789ABCDEFL);

    shmem_free(iv);
    shmem_finalize();
    return 0;
}
