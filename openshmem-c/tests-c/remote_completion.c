/* remote_completion.c — #59: shmem_quiet must mean REMOTE completion.
 *
 * OpenSHMEM 1.3 §shmem_quiet: quiet "ensures completion of Put, AMO, ...
 * operations on symmetric data objects issued by the calling PE"; a put is
 * complete when the data is in the target's memory, not when the source
 * buffer may be reused. This test makes the difference observable.
 *
 * PE 0 (the writer) puts a per-iteration pattern into every other PE's
 * buffer, calls shmem_quiet, and only then signals through a channel that
 * is NOT OpenSHMEM and NOT the fabric: it creates a file in a per-run
 * directory. Every other PE (a target) makes NO OpenSHMEM call between the
 * setup barrier and the end of the loop: it polls for the file with
 * access(2), then checks the pattern with volatile loads, and acknowledges
 * with a file of its own. If quiet waited only for ORIGIN completion (a
 * libfabric transmit completion without FI_DELIVERY_COMPLETE), the file can
 * appear before the data lands, and the target counts a miss.
 *
 * The targets never call the library, so the data can only land through
 * passive progress: run it in a configuration that provides it (the
 * `progress-thread` build, or libfabric with OPENSHMEM_RS_FI_PROGRESS=auto,
 * or a hardware-offload transport). Without passive progress the writer's
 * remote-complete quiet waits for a target that never progresses, and the
 * run times out (exit 2) — that is the documented non-conformance, not a
 * remote-completion failure.
 *
 * Usage: remote_completion <dir> [iterations]   (default 300)
 *        <dir> must exist and be shared by every PE (one host: any tmp dir).
 * Exit:  0 no misses; 3 misses (quiet returned before the data was at a
 *        target); 2 timeout (no passive progress); 1 usage/setup error.
 * Driver: tools/progress_matrix.sh (libfabric rows). */
#define _POSIX_C_SOURCE 200809L /* clock_gettime, nanosleep under -std=c11 */
#include <shmem.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define N 512 /* longs per target per iteration (4 KiB) */
#define WAIT_S 10.0

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + ts.tv_nsec * 1e-9;
}

static long pattern(int iter, int pe, int k) {
    return (long) (iter + 1) * 1000003L + (long) pe * 7919L + k;
}

static void path_of(char *buf, size_t len, const char *dir, const char *what, int pe, int iter) {
    snprintf(buf, len, "%s/%s.%d.%d", dir, what, pe, iter);
}

static int touch(const char *path) {
    int fd = open(path, O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0) return -1;
    return close(fd);
}

/* Poll for `path` without any OpenSHMEM call; 0 = it exists, -1 = timeout. */
static int wait_for(const char *path) {
    double start = now_s();
    while (access(path, F_OK) != 0) {
        if (now_s() - start > WAIT_S) return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    if (argc < 2 || npes < 2) {
        if (me == 0) fprintf(stderr, "usage: remote_completion <shared dir> [iterations] (np >= 2)\n");
        shmem_finalize();
        return 1;
    }
    const char *dir = argv[1];
    int iters = argc > 2 ? atoi(argv[2]) : 300;
    if (iters < 1) iters = 300;

    long *buf = (long *) shmem_malloc(N * sizeof(long));
    long *misses = (long *) shmem_malloc((size_t) npes * sizeof(long));
    long *timeouts = (long *) shmem_malloc((size_t) npes * sizeof(long));
    for (int k = 0; k < N; k++) buf[k] = -1;
    for (int pe = 0; pe < npes; pe++) misses[pe] = timeouts[pe] = 0;
    shmem_barrier_all();

    char path[4096];
    long my_misses = 0, my_timeouts = 0, first_bad_iter = -1;
    double quiet_sum = 0.0, start = now_s();
    if (me == 0) {
        /* One source row per target: an nbi put's source may only be
         * reused after quiet. */
        long *src = (long *) malloc((size_t) npes * N * sizeof(long));
        if (!src) shmem_global_exit(1);
        for (int iter = 0; iter < iters && !my_timeouts; iter++) {
            /* Even iterations: blocking puts (their own completion is only
             * a source-reuse promise). Odd iterations: nbi puts, which
             * leave all of the completion to quiet. */
            for (int pe = 1; pe < npes; pe++) {
                long *row = src + (size_t) pe * N;
                for (int k = 0; k < N; k++) row[k] = pattern(iter, pe, k);
                if (iter % 2 == 0)
                    shmem_putmem(buf, row, N * sizeof(long), pe);
                else
                    shmem_putmem_nbi(buf, row, N * sizeof(long), pe);
            }
            double q = now_s();
            shmem_quiet(); /* must mean: the data is at every target */
            quiet_sum += now_s() - q;
            path_of(path, sizeof path, dir, "ready", 0, iter);
            if (touch(path) != 0) {
                perror("remote_completion: ready file");
                shmem_global_exit(1);
            }
            for (int pe = 1; pe < npes; pe++) {
                path_of(path, sizeof path, dir, "ack", pe, iter);
                if (wait_for(path) != 0) {
                    fprintf(stderr, "remote_completion: PE 0 timed out waiting for PE %d's "
                                    "ack of iteration %d\n", pe, iter);
                    my_timeouts = 1;
                    break;
                }
            }
        }
        free(src);
    } else {
        volatile long *vbuf = buf;
        for (int iter = 0; iter < iters; iter++) {
            path_of(path, sizeof path, dir, "ready", 0, iter);
            if (wait_for(path) != 0) {
                fprintf(stderr, "remote_completion: PE %d timed out waiting for iteration %d "
                                "(no passive progress?)\n", me, iter);
                my_timeouts = 1;
                break;
            }
            /* No OpenSHMEM call since the setup barrier: plain loads only. */
            int bad = 0;
            for (int k = 0; k < N; k++) bad += vbuf[k] != pattern(iter, me, k);
            if (bad) {
                if (first_bad_iter < 0) first_bad_iter = iter;
                my_misses++;
            }
            path_of(path, sizeof path, dir, "ack", me, iter);
            if (touch(path) != 0) {
                perror("remote_completion: ack file");
                my_timeouts = 1;
                break;
            }
        }
    }
    double elapsed = now_s() - start;

    /* Back in the library: collect the verdicts on PE 0. */
    shmem_long_p(&misses[me], my_misses, 0);
    shmem_long_p(&timeouts[me], my_timeouts, 0);
    shmem_barrier_all();
    int rc = 0;
    if (me == 0) {
        long total_misses = 0, total_timeouts = 0;
        for (int pe = 0; pe < npes; pe++) {
            total_misses += misses[pe];
            total_timeouts += timeouts[pe];
        }
        printf("remote_completion: np=%d iterations=%d misses=%ld/%ld timeouts=%ld "
               "elapsed=%.3fs mean_quiet=%.1fus\n",
               npes, iters, total_misses, (long) iters * (npes - 1), total_timeouts, elapsed,
               iters ? quiet_sum / iters * 1e6 : 0.0);
        if (total_timeouts)
            rc = 2;
        else if (total_misses)
            rc = 3;
        printf("remote_completion: %s\n",
               rc == 0 ? "PASS - every target saw the data once quiet had returned"
               : rc == 3 ? "FAIL - quiet returned before the data was at a target"
                         : "FAIL - timed out (no passive progress)");
    } else if (my_misses) {
        printf("remote_completion: PE %d missed %ld/%d (first at iteration %ld)\n", me, my_misses,
               iters, first_bad_iter);
    }
    shmem_barrier_all();
    shmem_free(timeouts);
    shmem_free(misses);
    shmem_free(buf);
    shmem_finalize();
    return rc;
}
