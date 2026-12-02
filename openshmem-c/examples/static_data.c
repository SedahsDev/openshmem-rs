/* static_data.c — OpenSHMEM 1.3 §Memory Model: global and static C
 * variables are symmetric data objects, like shmem_malloc data.
 *
 * Every PE puts a pattern into its right neighbour's copy of
 *   - a global array in .data (initialized),
 *   - a global array in .bss (zero-initialized),
 *   - a file-scope static array,
 *   - a function-scope static array,
 *   - a shmem_malloc block,
 * then barriers and checks that its own copies hold the left neighbour's
 * pattern, and reads the right neighbour's copies back with shmem_getmem
 * (they hold its own pattern). Exit status 0 on success; any mismatch
 * terminates the job through shmem_global_exit(1). */
#include <shmem.h>
#include <stdio.h>

#define N 64

long global_data[N] = {1, 2, 3}; /* .data */
long global_bss[N];              /* .bss */
static int file_static[N];       /* file-scope static */

static void check_long(const char *what, const long *got, int base, int *errors) {
    for (int i = 0; i < N; i++)
        if (got[i] != (long) base * 1000 + i) {
            fprintf(stderr, "static_data: %s[%d] = %ld, expected %ld\n", what, i, got[i],
                    (long) base * 1000 + i);
            (*errors)++;
            return;
        }
}

static void check_int(const char *what, const int *got, int base, int *errors) {
    for (int i = 0; i < N; i++)
        if (got[i] != base * 1000 + i) {
            fprintf(stderr, "static_data: %s[%d] = %d, expected %d\n", what, i, got[i],
                    base * 1000 + i);
            (*errors)++;
            return;
        }
}

int main(void) {
    static long fn_static[N]; /* function-scope static */
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    int right = (me + 1) % npes;
    int left = (me + npes - 1) % npes;
    int errors = 0;

    long *heap = (long *) shmem_malloc(N * sizeof(long));
    if (heap == NULL) {
        fprintf(stderr, "static_data: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }
    long lsrc[N], lback[N];
    int isrc[N], iback[N];
    for (int i = 0; i < N; i++) {
        global_data[i] = global_bss[i] = fn_static[i] = heap[i] = -1;
        file_static[i] = -1;
        lsrc[i] = (long) me * 1000 + i;
        isrc[i] = me * 1000 + i;
    }
    shmem_barrier_all(); /* every PE's targets are initialized before any put lands */

    shmem_putmem(global_data, lsrc, sizeof lsrc, right);
    shmem_putmem(global_bss, lsrc, sizeof lsrc, right);
    shmem_putmem(file_static, isrc, sizeof isrc, right);
    shmem_putmem(fn_static, lsrc, sizeof lsrc, right);
    shmem_putmem(heap, lsrc, sizeof lsrc, right);
    shmem_quiet();
    shmem_barrier_all();

    check_long("global_data", global_data, left, &errors);
    check_long("global_bss", global_bss, left, &errors);
    check_int("file_static", file_static, left, &errors);
    check_long("fn_static", fn_static, left, &errors);
    check_long("heap", heap, left, &errors);

    /* The right neighbour's copies hold what *I* put there. */
    shmem_getmem(lback, global_data, sizeof lback, right);
    check_long("get global_data", lback, me, &errors);
    shmem_getmem(lback, global_bss, sizeof lback, right);
    check_long("get global_bss", lback, me, &errors);
    shmem_getmem(iback, file_static, sizeof iback, right);
    check_int("get file_static", iback, me, &errors);
    shmem_getmem(lback, fn_static, sizeof lback, right);
    check_long("get fn_static", lback, me, &errors);
    shmem_getmem(lback, heap, sizeof lback, right);
    check_long("get heap", lback, me, &errors);

    shmem_barrier_all();
    shmem_free(heap);
    if (errors) {
        fprintf(stderr, "static_data: PE %d: %d mismatching objects\n", me, errors);
        shmem_global_exit(1);
    }
    printf("static_data: PE %d OK (global .data/.bss, file/function static, heap; from PE %d)\n",
           me, left);
    shmem_finalize();
    return 0;
}
