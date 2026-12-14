/* data_segment_checks.c — the static/global symmetric data contracts
 * (#69) and their same-executable rule (#76), driven by
 * tools/data_segment_checks.sh. Built several times (plain, with
 * -DEXTRA_BSS=<bytes> for a larger .bss, with -DVARIANT=<n> for different
 * code with the same data-segment size) and launched MPMD so PEs can run
 * different executables.
 *
 *   argv[1] == "mpmd", argv[2] == <group>: the launcher gives every app
 *       context running the same executable file the same group number
 *       (the test's ground truth). Every PE shmem_putmem's its group into
 *       slot <me> of a heap array on every PE (heap objects are symmetric
 *       across executables, §shmem_addr_accessible), then checks, for every
 *       PE p of the job, with same = (group[p] == my group):
 *         shmem_pe_accessible(p)               == same   (§shmem_pe_accessible)
 *         shmem_addr_accessible(static, p)     == same   (static objects: same
 *                                                          executable only)
 *         shmem_addr_accessible(heap block, p) == 1
 *         shmem_ptr(static / heap, p)          == the object for p == me, else NULL
 *       and prints "PE <n>: mpmd ok". The peer shmem_ptr == NULL expects are
 *       this library's contract today (no backend maps peer memory); a
 *       backend that maps peers (UCX ucp_rkey_ptr) must relax them to "NULL
 *       or a coherent pointer" for same-executable / heap targets.
 *   argv[1] == "static-put" / "static-get" / "static-amo": PE 0
 *       shmem_putmem's into / shmem_getmem's from / shmem_long_fadd's on a
 *       static on PE 1, which must run a different executable; the RMA/AMO
 *       guard (rma::hot_peer_and_target, shared by put, get and every AMO)
 *       must terminate the job with the "runs a different executable"
 *       diagnostic.
 *   argv[1] == "stack": shmem_putmem to a stack array, which is not a
 *       symmetric data object; the resolver must terminate the job with
 *       the "not a symmetric data object" diagnostic. */
/* Uses the 1.3 name shmem_long_fadd (deprecated in 1.4, still required):
 * opt out of shmem.h's deprecation attribute (decision D3, #128). */
#define SHMEM_NO_DEPRECATION_WARNINGS
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef EXTRA_BSS
char extra_bss[EXTRA_BSS]; /* external linkage: kept by the compiler and linker */
#endif
#ifndef VARIANT
#define VARIANT 0
#endif

static long static_target[8];
static int failures;

static void expect(int cond, int me, const char *what, int pe) {
    if (!cond) {
        printf("data_segment_checks: PE %d: FAIL %s (pe %d)\n", me, what, pe);
        failures++;
    }
}

static int mpmd(int me, int npes, int group) {
    int *groups = shmem_malloc(npes * sizeof(int));
    if (groups == NULL) {
        printf("data_segment_checks: PE %d: FAIL shmem_malloc\n", me);
        return 1;
    }
    for (int pe = 0; pe < npes; pe++) shmem_putmem(&groups[me], &group, sizeof group, pe);
    shmem_barrier_all();
    for (int pe = 0; pe < npes; pe++) {
        int same = groups[pe] == group;
        expect(pe != me || same, me, "own group", pe);
        expect(shmem_pe_accessible(pe) == same, me, "pe_accessible", pe);
        expect(shmem_addr_accessible(static_target, pe) == same, me, "addr_accessible(static)",
               pe);
        expect(shmem_addr_accessible(groups, pe) == 1, me, "addr_accessible(heap)", pe);
        void *want_static = pe == me ? (void *)static_target : NULL;
        void *want_heap = pe == me ? (void *)groups : NULL;
        expect(shmem_ptr(static_target, pe) == want_static, me, "shmem_ptr(static)", pe);
        expect(shmem_ptr(groups, pe) == want_heap, me, "shmem_ptr(heap)", pe);
    }
    shmem_barrier_all();
    shmem_free(groups);
    if (failures == 0)
        printf("data_segment_checks: PE %d: mpmd ok (group %d, variant %d)\n", me, group,
               VARIANT);
    return failures == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "mpmd";
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    int rc = 0;
    if (strcmp(mode, "stack") == 0) {
        long on_stack[8] = {0};
        long src[8] = {0};
        shmem_putmem(on_stack, src, sizeof src, (me + 1) % npes);
        printf("data_segment_checks: PE %d: UNEXPECTED: stack put returned\n", me);
        rc = 3;
    } else if (strcmp(mode, "static-put") == 0 || strcmp(mode, "static-get") == 0 ||
               strcmp(mode, "static-amo") == 0) {
        if (me == 0) {
            long buf[8] = {0};
            if (strcmp(mode, "static-put") == 0)
                shmem_putmem(static_target, buf, sizeof buf, 1);
            else if (strcmp(mode, "static-get") == 0)
                shmem_getmem(buf, static_target, sizeof buf, 1);
            else
                (void)shmem_long_fadd(&static_target[0], 1, 1);
            printf("data_segment_checks: PE %d: UNEXPECTED: %s returned\n", me, mode);
            rc = 3;
        }
        shmem_barrier_all();
    } else {
        rc = mpmd(me, npes, argc > 2 ? atoi(argv[2]) : 0);
    }
    shmem_finalize();
    return rc;
}
