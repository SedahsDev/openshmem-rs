/* hello.c - lifecycle + query routines (OpenSHMEM 1.4; the query results
 * must equal the header's SHMEM_MAJOR_VERSION / SHMEM_MINOR_VERSION). */
#include <shmem.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    char name[SHMEM_MAX_NAME_LEN];
    int major = -1, minor = -1;

    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    shmem_info_get_version(&major, &minor);
    shmem_info_get_name(name);

    if (major != SHMEM_MAJOR_VERSION || minor != SHMEM_MINOR_VERSION ||
        strcmp(name, SHMEM_VENDOR_STRING) != 0 || me < 0 || me >= npes) {
        fprintf(stderr, "hello: PE %d: bad query results (%d.%d '%s' npes=%d)\n",
                me, major, minor, name, npes);
        shmem_global_exit(1);
    }
    printf("hello: PE %d of %d - %s, OpenSHMEM %d.%d\n", me, npes, name, major, minor);
    shmem_barrier_all();
    shmem_finalize();
    return 0;
}
