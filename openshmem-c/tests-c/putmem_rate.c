/* putmem_rate.c — the shim's pointer-addressed putmem hot path, timed (#69).
 *
 * PE 0 issues ITERS blocking shmem_putmem calls of NBYTES into PE 1 and
 * reports the mean ns per call; every other PE only waits in the barrier.
 * argv[1] selects the target: "heap" (a shmem_malloc block — the resolver's
 * first, one-range-check case) or "static" (a global array — the data
 * segment, resolved second; only meaningful on a library with #69).
 * argv[2] / argv[3] override ITERS / NBYTES.
 *
 * A per-call cost microbenchmark, not a bandwidth test: run base and head
 * builds interleaved on one host and compare medians (absolute numbers are
 * host- and load-dependent). */
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_BYTES 4096
static char global_target[MAX_BYTES];

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "heap";
    long iters = argc > 2 ? atol(argv[2]) : 200000;
    size_t nbytes = argc > 3 ? (size_t) atol(argv[3]) : 8;
    if (nbytes == 0 || nbytes > MAX_BYTES || iters <= 0) return 2;
    shmem_init();
    int me = shmem_my_pe();
    char *heap = (char *) shmem_malloc(MAX_BYTES);
    char *target = strcmp(mode, "static") == 0 ? global_target : heap;
    char src[MAX_BYTES];
    memset(src, me, sizeof src);
    shmem_barrier_all();
    if (me == 0 && shmem_n_pes() > 1) {
        for (long i = 0; i < iters / 10; i++) shmem_putmem(target, src, nbytes, 1); /* warm-up */
        shmem_quiet();
        double start = now_ns();
        for (long i = 0; i < iters; i++) shmem_putmem(target, src, nbytes, 1);
        double elapsed = now_ns() - start;
        shmem_quiet();
        printf("putmem_rate mode=%s bytes=%zu iters=%ld ns_per_op=%.1f\n", mode, nbytes, iters,
               elapsed / (double) iters);
    }
    shmem_barrier_all();
    shmem_free(heap);
    shmem_finalize();
    return 0;
}
