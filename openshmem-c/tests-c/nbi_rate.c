/* nbi_rate.c — message rate of shmem_putmem_nbi vs blocking shmem_putmem (#77).
 *
 * PE 0 issues ITERS puts of NBYTES into PE 1 and reports the rate; every
 * other PE only waits in the barrier. argv[1] selects the mode: "nbi"
 * (ITERS shmem_putmem_nbi then ONE shmem_quiet, the quiet inside the timed
 * region) or "blocking" (ITERS shmem_putmem then one shmem_quiet, timed the
 * same way). argv[2] / argv[3] override ITERS / NBYTES.
 *
 * A same-host message-rate microbenchmark: absolute numbers depend on the
 * transport UCX picks and the host load, so run the two modes interleaved
 * and compare medians. */
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_BYTES 65536

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "nbi";
    long iters = argc > 2 ? atol(argv[2]) : 200000;
    size_t nbytes = argc > 3 ? (size_t) atol(argv[3]) : 8;
    int nbi = strcmp(mode, "nbi") == 0;
    if (nbytes == 0 || nbytes > MAX_BYTES || iters <= 0 || (!nbi && strcmp(mode, "blocking") != 0))
        return 2;
    shmem_init();
    int me = shmem_my_pe();
    char *target = (char *) shmem_malloc(MAX_BYTES);
    static char src[MAX_BYTES];
    memset(src, me + 1, sizeof src);
    shmem_barrier_all();
    if (me == 0 && shmem_n_pes() > 1) {
        for (long i = 0; i < iters / 10; i++) { /* warm-up */
            if (nbi)
                shmem_putmem_nbi(target, src, nbytes, 1);
            else
                shmem_putmem(target, src, nbytes, 1);
        }
        shmem_quiet();
        double start = now_ns();
        if (nbi)
            for (long i = 0; i < iters; i++) shmem_putmem_nbi(target, src, nbytes, 1);
        else
            for (long i = 0; i < iters; i++) shmem_putmem(target, src, nbytes, 1);
        shmem_quiet();
        double elapsed = now_ns() - start;
        printf("nbi_rate mode=%s bytes=%zu iters=%ld ns_per_op=%.1f mops=%.3f\n", mode, nbytes, iters,
               elapsed / (double) iters, (double) iters / elapsed * 1e3);
    }
    shmem_barrier_all();
    shmem_free(target);
    shmem_finalize();
    return 0;
}
