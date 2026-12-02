/* barrier_active_set.c — shmem_barrier over strided and offset active sets.
 *
 * Modelled on the 1.3 shmem_barrier example (which needs static symmetric
 * data and shmem_int_p, not available yet): the even PEs pass a token
 * around the even ring with shmem_putmem and synchronize with
 * shmem_barrier(0, 1, ceil(npes/2)); the odd PEs do the same over
 * (1, 1, npes/2). Then the PEs 1..npes-1 (PE_start != 0) each put their
 * number into PE 1's table and synchronize twice back-to-back with the SAME
 * pSync (no alternation). pSync is passed as the specification requires,
 * but the implementation does not use it. Any mismatch exits the job with
 * status 1. */
#include <shmem.h>
#include <stdio.h>

static long pSync[SHMEM_BARRIER_SYNC_SIZE];

int main(void) {
    for (int i = 0; i < SHMEM_BARRIER_SYNC_SIZE; i++)
        pSync[i] = SHMEM_SYNC_VALUE;
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    int errors = 0;

    int *x = (int *) shmem_malloc(sizeof(int));
    int *table = (int *) shmem_malloc((size_t) npes * sizeof(int));
    if (x == NULL || table == NULL) {
        fprintf(stderr, "barrier_active_set: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }
    *x = -1;
    for (int i = 0; i < npes; i++)
        table[i] = -1;
    shmem_barrier_all(); /* every PE initialized before any put lands */

    /* Even ring over (0, 1, ceil(npes/2)), odd ring over (1, 1, npes/2). */
    int parity = me % 2;
    int start = parity;
    int size = parity == 0 ? (npes + 1) / 2 : npes / 2;
    int index = me / 2;
    int next = start + 2 * ((index + 1) % size);
    int prev = start + 2 * ((index + size - 1) % size);
    int token = 1000 + me;
    shmem_putmem(x, &token, sizeof token, next);
    shmem_barrier(start, 1, size, pSync);
    if (*x != 1000 + prev) {
        fprintf(stderr, "barrier_active_set: PE %d: x = %d, want %d\n", me, *x, 1000 + prev);
        errors++;
    }

    /* PE_start != 0: PEs 1..npes-1, back-to-back with the same pSync. */
    if (npes > 1 && me >= 1) {
        shmem_putmem(&table[me], &me, sizeof me, 1);
        shmem_barrier(1, 0, npes - 1, pSync);
        if (me == 1)
            for (int pe = 1; pe < npes; pe++)
                if (table[pe] != pe) {
                    fprintf(stderr, "barrier_active_set: table[%d] = %d\n", pe, table[pe]);
                    errors++;
                }
        shmem_barrier(1, 0, npes - 1, pSync);
    }

    shmem_barrier_all();
    shmem_free(table);
    shmem_free(x);
    if (errors)
        shmem_global_exit(1);
    printf("barrier_active_set: PE %d OK\n", me);
    shmem_finalize();
    return 0;
}
