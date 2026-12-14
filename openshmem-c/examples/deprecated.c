/* deprecated.c — the deprecated 1.2-era entry points still required by 1.3. */
/* Calls them on purpose (1.4 still requires them): opt out of shmem.h's
 * deprecation attribute (decision D3, #128). */
#define SHMEM_NO_DEPRECATION_WARNINGS
#include <shmem.h>
#include <stdio.h>

int main(void) {
    start_pes(0);
    start_pes(0); /* subsequent start_pes calls are no-ops */
    int me = _my_pe();
    int npes = _num_pes();
    if (me != shmem_my_pe() || npes != shmem_n_pes()) {
        fprintf(stderr, "deprecated: PE %d: _my_pe/_num_pes disagree\n", me);
        shmem_global_exit(1);
    }
    int *p = (int *) shmalloc(sizeof(int));
    if (p == NULL) {
        fprintf(stderr, "deprecated: PE %d: shmalloc returned NULL\n", me);
        shmem_global_exit(1);
    }
    *p = me;
    /* §Cache Management (deprecated since 1.3): no-ops here. They must
     * link through shmem.h's prototypes, return, and leave both a
     * symmetric and a private object unchanged. */
    int local = 2 * me + 1;
    shmem_set_cache_inv();
    shmem_set_cache_line_inv(p);
    shmem_set_cache_line_inv(&local);
    shmem_clear_cache_line_inv(p);
    shmem_clear_cache_line_inv(&local);
    shmem_clear_cache_inv();
    shmem_udcflush();
    shmem_udcflush_line(p);
    shmem_udcflush_line(&local);
    if (*p != me || local != 2 * me + 1) {
        fprintf(stderr, "deprecated: PE %d: a cache routine changed its object\n", me);
        shmem_global_exit(1);
    }
    shmem_barrier_all();
    shfree(p);
    shmem_free(NULL); /* NULL: no action (still a collective barrier) */
    if (shmem_malloc(0) != NULL) {
        fprintf(stderr, "deprecated: PE %d: shmem_malloc(0) not NULL\n", me);
        shmem_global_exit(1);
    }
    printf("deprecated: PE %d of %d OK\n", me, npes);
    shmem_finalize();
    return 0;
}
