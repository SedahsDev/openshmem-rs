/* implicit_finalize.c — no shmem_finalize call: the library's implicit
 * finalize at the end of main (shmem_init/shmem_finalize notes) must run. */
#include <shmem.h>
#include <stdio.h>

int main(void) {
    shmem_init();
    shmem_barrier_all();
    printf("implicit_finalize: PE %d returning from main\n", shmem_my_pe());
    return 0;
}
