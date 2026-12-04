/* zero_length_usage.c — the usage fatals next to the 1.3 Annex C zero-length
 * rule (#108), one per mode.
 *
 * Usage: zero_length_usage <mode>   (run by tools/zero_length_usage_check.sh)
 *
 * Annex C: "len is 0, pointer is NULL: supported"; "len is not 0, pointer
 * is NULL: undefined behavior" — which this library reports as a fatal
 * usage error. In every mode but collect_null_n1, PE 0 alone makes the
 * call (its check fires before anything is posted) while the other PEs
 * wait in shmem_barrier_all; collect_null_n1 is called by every PE, since
 * its dest can only be checked after the count exchange. A usage error
 * terminates the job from inside the call (shmem_global_exit(1)
 * semantics), so PE 0 must never print the "returned" line; the control
 * mode makes the valid zero-length calls and exits 0.
 * Modes (routine and argument under test):
 *   control               (NULL, NULL, 0) broadcast32 / collect32 / int_sum -> rc 0
 *   bcast_null_n1         shmem_broadcast32, dest NULL, nelems 1
 *   fcollect_null_n1      shmem_fcollect64, dest NULL, nelems 1
 *   collect_null_n1       shmem_collect32, dest NULL, nelems 1 on every PE
 *   reduce_null_n1        shmem_int_sum_to_all, dest NULL, nreduce 1
 *   alltoall_null_n1      shmem_alltoall32, dest NULL, nelems 1
 *   alltoalls_null_n1     shmem_alltoalls64, dest NULL, nelems 1
 *   bcast_n0_bad_root     shmem_broadcast32 (NULL, NULL, 0), PE_root = PE_size
 *   reduce_n0_neg_size    shmem_int_sum_to_all (NULL, NULL, 0), PE_size = -1
 *   alltoall_n0_nonmember shmem_alltoall32 (NULL, NULL, 0) from PE 0 on the
 *                         set (1, 0, npes - 1), which excludes it */
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static long psync[SHMEM_REDUCE_SYNC_SIZE], psync2[SHMEM_REDUCE_SYNC_SIZE],
    psync3[SHMEM_REDUCE_SYNC_SIZE];
static int wrk[SHMEM_REDUCE_MIN_WRKDATA_SIZE];

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "control";
    for (int i = 0; i < SHMEM_REDUCE_SYNC_SIZE; i++)
        psync[i] = psync2[i] = psync3[i] = SHMEM_SYNC_VALUE;
    shmem_init();
    int me = shmem_my_pe(), npes = shmem_n_pes();
    uint64_t src[64] = {0};
    shmem_barrier_all();
    if (!strcmp(mode, "control")) {
        shmem_broadcast32(NULL, NULL, 0, 0, 0, 0, npes, psync);
        shmem_collect32(NULL, NULL, 0, 0, 0, npes, psync2);
        shmem_int_sum_to_all(NULL, NULL, 0, 0, 0, npes, wrk, psync3);
    } else if (!strcmp(mode, "collect_null_n1")) {
        shmem_collect32(NULL, src, 1, 0, 0, npes, psync);
    } else if (me == 0) {
        if (!strcmp(mode, "bcast_null_n1")) {
            shmem_broadcast32(NULL, src, 1, 0, 0, 0, npes, psync);
        } else if (!strcmp(mode, "fcollect_null_n1")) {
            shmem_fcollect64(NULL, src, 1, 0, 0, npes, psync);
        } else if (!strcmp(mode, "reduce_null_n1")) {
            shmem_int_sum_to_all(NULL, (const int *) src, 1, 0, 0, npes, wrk, psync);
        } else if (!strcmp(mode, "alltoall_null_n1")) {
            shmem_alltoall32(NULL, src, 1, 0, 0, npes, psync);
        } else if (!strcmp(mode, "alltoalls_null_n1")) {
            shmem_alltoalls64(NULL, src, 1, 1, 1, 0, 0, npes, psync);
        } else if (!strcmp(mode, "bcast_n0_bad_root")) {
            shmem_broadcast32(NULL, NULL, 0, npes, 0, 0, npes, psync);
        } else if (!strcmp(mode, "reduce_n0_neg_size")) {
            shmem_int_sum_to_all(NULL, NULL, 0, 0, 0, -1, wrk, psync);
        } else if (!strcmp(mode, "alltoall_n0_nonmember")) {
            shmem_alltoall32(NULL, NULL, 0, 1, 0, npes - 1, psync);
        } else {
            fprintf(stderr, "zero_length_usage: unknown mode %s\n", mode);
            shmem_global_exit(2);
        }
    }
    if (me == 0) {
        printf("zero_length_usage: PE 0 returned from %s\n", mode);
        fflush(stdout);
    }
    shmem_barrier_all();
    shmem_finalize();
    return 0;
}
