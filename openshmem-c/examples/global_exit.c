/* global_exit.c — PE 0 calls shmem_global_exit(3) while the others enter
 * a barrier PE 0 never reaches: the whole job must terminate with status 3,
 * not hang. The smoke script (tools/dvm_smoke.sh) expects exactly rc 3.
 *
 * Interim-barrier caveat (#56): shmem_barrier_all is still the PMIx-fence
 * barrier, and PRRTE completes a fence once a participant has aborted, so
 * the surviving PEs may RETURN from it (or report the fence failure) while
 * the job is being torn down. The native barrier that replaces it does not
 * complete without PE 0; until then this test asserts termination + status
 * only. */
#include <shmem.h>
#include <stdio.h>

int main(void) {
    shmem_init();
    if (shmem_my_pe() == 0) {
        fprintf(stderr, "global_exit: PE 0 calling shmem_global_exit(3)\n");
        shmem_global_exit(3);
    }
    shmem_barrier_all();
    return 0;
}
