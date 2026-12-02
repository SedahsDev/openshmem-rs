/* data_segment_checks.c — the two failure contracts of the static/global
 * symmetric data support (#69), driven by tools/data_segment_checks.sh.
 *
 *   argv[1] == "init":  shmem_init + shmem_finalize, print "init ok".
 *       Built twice — once plain, once with -DEXTRA_BSS=<bytes> (a larger
 *       .bss) — and launched MPMD so two PEs run executables whose data
 *       segments differ in size. OpenSHMEM 1.3 §Memory Model: a symmetric
 *       object has the same size on every PE, so the bootstrap must make
 *       that job fail shmem_init (fatal) instead of misaddressing. The
 *       same binary on both sides is the control and must pass.
 *   argv[1] == "stack": shmem_putmem to a stack array, which is not a
 *       symmetric data object; the resolver must terminate the job with
 *       the "not a symmetric data object" diagnostic. */
#include <shmem.h>
#include <stdio.h>
#include <string.h>

#ifdef EXTRA_BSS
char extra_bss[EXTRA_BSS]; /* external linkage: kept by the compiler and linker */
#endif

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "init";
    shmem_init();
    int me = shmem_my_pe();
    if (strcmp(mode, "stack") == 0) {
        long on_stack[8] = {0};
        long src[8] = {0};
        shmem_putmem(on_stack, src, sizeof src, (me + 1) % shmem_n_pes());
        printf("data_segment_checks: PE %d: UNEXPECTED: stack put returned\n", me);
        shmem_finalize();
        return 3;
    }
    printf("data_segment_checks: PE %d: init ok\n", me);
    shmem_finalize();
    return 0;
}
