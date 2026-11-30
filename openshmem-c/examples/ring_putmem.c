/* ring_putmem.c — shmem_malloc/putmem/getmem/quiet/barrier_all around a ring. */
#include <shmem.h>
#include <stdio.h>

#define N 64

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    int right = (me + 1) % npes;
    int left = (me + npes - 1) % npes;
    int errors = 0;

    long *buf = (long *) shmem_malloc(N * sizeof(long));
    long src[N], back[N];
    if (buf == NULL) {
        fprintf(stderr, "ring: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }
    for (int i = 0; i < N; i++) {
        buf[i] = -1;
        src[i] = (long) me * 1000 + i;
    }
    shmem_barrier_all(); /* everyone's buf is initialized before any put lands */

    shmem_putmem(buf, src, sizeof src, right);
    shmem_quiet();
    shmem_barrier_all();

    for (int i = 0; i < N; i++)
        if (buf[i] != (long) left * 1000 + i) errors++;

    /* Read the right neighbour's copy back: it holds what *I* put there. */
    shmem_getmem(back, buf, sizeof back, right);
    for (int i = 0; i < N; i++)
        if (back[i] != (long) me * 1000 + i) errors++;

    shmem_barrier_all();
    shmem_free(buf);
    if (errors) {
        fprintf(stderr, "ring: PE %d: %d mismatches\n", me, errors);
        shmem_global_exit(1);
    }
    printf("ring: PE %d OK (from PE %d, %zu bytes)\n", me, left, sizeof src);
    shmem_finalize();
    return 0;
}
