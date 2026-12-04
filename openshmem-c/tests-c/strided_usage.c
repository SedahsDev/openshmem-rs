/* strided_usage.c — the strided RMA usage fatals (#78), one per mode.
 *
 * Usage: strided_usage <mode>   (run by tools/strided_usage_check.sh)
 *
 * PE 0 makes the one call the mode names; every other PE waits in
 * shmem_barrier_all. A usage error terminates the whole job from inside the
 * call (shmem_global_exit(1) semantics), so PE 0 must never print the
 * "returned" line; the control mode makes valid calls and exits 0.
 * Modes (routine and argument under test):
 *   control           valid iput/iget (and zero-count calls) -> rc 0
 *   iput_dst0         shmem_int_iput, dst = 0
 *   iput_sst_neg      shmem_int_iput, sst = -1
 *   iput_dst0_n0      shmem_int_iput, dst = 0 with nelems = 0 (no exemption)
 *   iget_dst_neg      shmem_long_iget, dst = -2
 *   iget_sst0         shmem_iget64, sst = 0
 *   iget_sst0_n0      shmem_iget64, sst = 0 with nelems = 0
 *   iput_overflow     shmem_iput128, (3 - 1) * PTRDIFF_MAX + 1 elements overflow
 *   iget_overflow     shmem_longdouble_iget, the same on the source side
 *   iput_outside      shmem_int_iput, dest extent runs past the symmetric heap
 *   iget_outside      shmem_double_iget, source extent runs past the heap
 *   iput_not_symm     shmem_short_iput, dest is a stack array */
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "control";
    shmem_init();
    int me = shmem_my_pe(), right = (me + 1) % shmem_n_pes();
    long *heap = shmem_malloc(64 * sizeof(long));
    long local[64];
    memset(local, 0, sizeof local);
    shmem_barrier_all();
    if (me == 0) {
        int *ih = (int *) heap, *il = (int *) local;
        if (!strcmp(mode, "control")) {
            shmem_int_iput(ih, il, 2, 3, 4, right);
            shmem_long_iget(local, heap, 3, 2, 4, right);
            shmem_int_iput(il, il, 2, 3, 0, right);       /* zero count: no translation */
            shmem_iget64(local, local, 1, 1, 0, right);
        } else if (!strcmp(mode, "iput_dst0")) {
            shmem_int_iput(ih, il, 0, 1, 4, right);
        } else if (!strcmp(mode, "iput_sst_neg")) {
            shmem_int_iput(ih, il, 1, -1, 4, right);
        } else if (!strcmp(mode, "iput_dst0_n0")) {
            shmem_int_iput(ih, il, 0, 1, 0, right);
        } else if (!strcmp(mode, "iget_dst_neg")) {
            shmem_long_iget(local, heap, -2, 1, 4, right);
        } else if (!strcmp(mode, "iget_sst0")) {
            shmem_iget64(local, heap, 1, 0, 4, right);
        } else if (!strcmp(mode, "iget_sst0_n0")) {
            shmem_iget64(local, heap, 1, 0, 0, right);
        } else if (!strcmp(mode, "iput_overflow")) {
            shmem_iput128(heap, local, PTRDIFF_MAX, 1, 3, right);
        } else if (!strcmp(mode, "iget_overflow")) {
            shmem_longdouble_iget((long double *) local, (long double *) heap, 1, PTRDIFF_MAX, 3, right);
        } else if (!strcmp(mode, "iput_outside")) {
            shmem_int_iput(ih, il, (ptrdiff_t) 1 << 30, 1, 2, right);
        } else if (!strcmp(mode, "iget_outside")) {
            shmem_double_iget((double *) local, (double *) heap, 1, (ptrdiff_t) 1 << 30, 2, right);
        } else if (!strcmp(mode, "iput_not_symm")) {
            short on_stack[16] = {0};
            shmem_short_iput(on_stack, (short *) local, 2, 1, 4, right);
        } else {
            fprintf(stderr, "strided_usage: unknown mode %s\n", mode);
            shmem_global_exit(2);
        }
        printf("strided_usage: PE 0 returned from %s\n", mode);
        fflush(stdout);
    }
    shmem_barrier_all();
    shmem_free(heap);
    shmem_finalize();
    return 0;
}
