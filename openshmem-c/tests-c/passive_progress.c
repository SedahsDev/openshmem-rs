/* passive_progress.c — OpenSHMEM 1.3 §Execution Model, "Progress of
 * OpenSHMEM Operations": a PE engaged in computation with NO OpenSHMEM calls
 * must not prevent its peers from completing communication with it.
 *
 * PE 0 is the compute-bound target: after the setup barrier it makes no
 * library calls at all, only spinning on a local volatile flag (with a
 * wall-clock deadline). Every other PE puts a data block into PE 0, fences,
 * puts the flag, and quiets — the quiet must complete (the data and the
 * flag are remotely complete) while PE 0 is still not calling the library.
 * PE 0 then checks the data that arrived before the flag.
 *
 * Expected (tools/progress_matrix.sh):
 *   - one-sided offload (the default UCX selection on one host, sysv/posix
 *     + cma): PASS in every build (UCX rc/dc are expected to, not run);
 *   - no offload (UCX tcp): FAIL in the default build (PE 0 times out, or
 *     the putters' quiet stalls until PE 0 next enters the library) — the
 *     documented non-conformance — and PASS with the `progress-thread`
 *     feature.
 * Exit status: 0 pass, 2 PE 0 timed out (no passive progress), 1 bad data. */
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */
#include <shmem.h>
#include <stdio.h>
#include <time.h>

#define N 512
#define DEADLINE_S 10.0

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    if (npes < 2) {
        fprintf(stderr, "passive_progress: needs at least 2 PEs\n");
        shmem_global_exit(1);
    }
    /* One data slot and one flag per putter. */
    long *data = (long *) shmem_malloc((size_t) npes * N * sizeof(long));
    long *flag = (long *) shmem_malloc((size_t) npes * sizeof(long));
    for (int i = 0; i < npes * N; i++) data[i] = -1;
    for (int i = 0; i < npes; i++) flag[i] = 0;
    shmem_barrier_all();

    int rc = 0;
    if (me == 0) {
        /* Compute-bound: no OpenSHMEM call until every flag is seen. */
        volatile long *vflag = flag;
        double start = now_s(), waited = 0.0;
        int seen = 0;
        while (seen < npes - 1 && (waited = now_s() - start) < DEADLINE_S) {
            seen = 0;
            for (int pe = 1; pe < npes; pe++) seen += vflag[pe] == 1;
        }
        if (seen < npes - 1) {
            fprintf(stderr, "passive_progress: FAIL - PE 0 saw %d/%d flags within %.0f s "
                            "without library calls (no passive progress)\n",
                    seen, npes - 1, DEADLINE_S);
            rc = 2;
        } else {
            int bad = 0;
            for (int pe = 1; pe < npes; pe++)
                for (int i = 0; i < N; i++)
                    if (data[pe * N + i] != (long) pe * 100000 + i) bad++;
            if (bad) {
                fprintf(stderr, "passive_progress: FAIL - %d bad words behind the flags\n", bad);
                rc = 1;
            } else {
                printf("passive_progress: PASS - PE 0 served %d putters in %.3f s with no "
                       "library calls\n", npes - 1, waited);
            }
        }
    } else {
        long src[N];
        for (int i = 0; i < N; i++) src[i] = (long) me * 100000 + i;
        long one = 1;
        double start = now_s();
        shmem_putmem(&data[me * N], src, sizeof src, 0);
        shmem_fence(); /* data ordered before the flag */
        shmem_putmem(&flag[me], &one, sizeof one, 0);
        shmem_quiet(); /* must complete while PE 0 makes no calls */
        printf("passive_progress: PE %d put+quiet completed in %.3f s\n", me, now_s() - start);
    }
    /* Everyone (incl. a timed-out PE 0) meets here; PE 0 is back in the
     * library, so a stalled quiet completes now and the job tears down. */
    shmem_barrier_all();
    shmem_free(flag);
    shmem_free(data);
    shmem_finalize();
    return rc;
}
