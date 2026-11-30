/* finalize_put.c — 1.3 shmem_finalize: "all pending communications are
 * complete" when it returns. PE 0 puts to PE 1's symmetric buffer and
 * calls shmem_finalize WITHOUT a quiet or barrier of its own; PE 1 must
 * observe the value after shmem_finalize returns. Exercises the
 * progress-aware barrier finalize performs before it closes endpoints
 * (post-merge review of #60, blocker 2). */
#include <shmem.h>
#include <stdio.h>

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    if (npes < 2) {
        fprintf(stderr, "finalize_put: needs at least 2 PEs\n");
        shmem_global_exit(1);
    }
    long *buf = (long *) shmem_malloc(sizeof(long));
    if (buf == NULL) {
        fprintf(stderr, "finalize_put: shmem_malloc failed on PE %d\n", me);
        shmem_global_exit(1);
    }
    *buf = -1;
    shmem_barrier_all();

    if (me == 0) {
        long value = 42;
        /* No quiet, no barrier: completing this put is finalize's job.
         * (On UCX the core's put already completes at the target inside
         * the call; finalize's progress-aware barrier covers the
         * remote-visibility contract on every transport.) */
        shmem_putmem(buf, &value, sizeof value, 1);
    }
    shmem_finalize();

    if (me == 1) {
        if (*buf != 42) {
            fprintf(stderr, "finalize_put: FAIL - PE 1 saw %ld after finalize\n", *buf);
            return 1;
        }
        printf("finalize_put: PE 1 observed 42 after finalize\n");
    }
    return 0;
}
