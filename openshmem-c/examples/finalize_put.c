/* finalize_put.c — 1.3 shmem_finalize: "all pending communications are
 * complete" when it returns, and finalize is collective — every PE must
 * reach it and the job must terminate cleanly. PE 0 puts to PE 1's
 * symmetric buffer and calls shmem_finalize WITHOUT a quiet or barrier of
 * its own: the barrier finalize performs (while every PE's worker still
 * serves its peers) and the progress-driving teardown fence must carry
 * the put and let every PE finish, on every transport. A job that hangs,
 * faults, or produces teardown noise here is the regression this test
 * exists to catch (post-merge review of #60, blocker 2; pass-2 review of
 * #65: no post-finalize read of symmetric data — the heap is released).
 *
 * (The core's blocking put is only locally complete on return, UCX and
 * libfabric alike; finalize's barrier carries the remote-visibility
 * contract on every transport.) */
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
        /* No quiet, no barrier: completing this put is finalize's job. */
        shmem_putmem(buf, &value, sizeof value, 1);
    }
    shmem_finalize();
    if (me == 0) {
        printf("finalize_put: job finalized cleanly with a put pending\n");
    }
    return 0;
}
