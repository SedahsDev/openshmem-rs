/* ptr_accessible.c — shmem_pe_accessible, shmem_addr_accessible and
 * shmem_ptr in an SPMD job (#76; 1.3 §shmem_pe_accessible,
 * §shmem_addr_accessible, §shmem_ptr). Self-checking: any wrong answer
 * prints "ptr_accessible: PE <me>: FAIL ..." and makes main return 1.
 *
 * Asserts, on every PE:
 *   - shmem_pe_accessible: 1 for every PE 0..npes-1 (one executable),
 *     0 for -1 and npes;
 *   - shmem_addr_accessible on every PE: 1 for a shmem_malloc block and a
 *     static array, 0 for a stack array, a malloc block and NULL; 0 for the
 *     heap block with pe -1 / npes;
 *   - shmem_ptr: the object itself for the calling PE (heap and static),
 *     NULL for a stack array and for pe -1 / npes;
 *   - shmem_ptr on the right neighbour is NULL or coherent: a non-NULL
 *     pointer is written through with plain stores, a NULL one falls back
 *     to shmem_putmem; after shmem_barrier_all a THIRD PE (the
 *     neighbour's right neighbour; the writer itself at np 2) reads the
 *     neighbour's block with shmem_getmem and checks the writer's pattern.
 *     Each writer prints whether its pointer was NULL.
 * Does NOT assert: that a peer pointer is non-NULL anywhere (this library
 * returns NULL for every peer), or anything about MPMD jobs (see
 * tests-c/data_segment_checks.c). */
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>

#define LEN 16

static long static_block[LEN];
static int failures;

static void expect(int cond, int me, const char *what, int pe) {
    if (!cond) {
        printf("ptr_accessible: PE %d: FAIL %s (pe %d)\n", me, what, pe);
        failures++;
    }
}

/* Write `me`'s pattern into `sym` on `target`, through shmem_ptr when it
 * is non-NULL (plain stores), else with shmem_putmem. Returns 1 if the
 * pointer path was used. */
static int write_pattern(long *sym, int target, int me) {
    long pattern[LEN];
    for (int i = 0; i < LEN; i++) pattern[i] = me * 1000L + i;
    long *direct = shmem_ptr(sym, target);
    if (direct != NULL) {
        for (int i = 0; i < LEN; i++) direct[i] = pattern[i];
        return 1;
    }
    shmem_putmem(sym, pattern, sizeof pattern, target);
    return 0;
}

static void check_pattern(long *sym, int owner, int writer, int me, const char *what) {
    long got[LEN];
    shmem_getmem(got, sym, sizeof got, owner);
    for (int i = 0; i < LEN; i++) {
        if (got[i] != writer * 1000L + i) {
            printf("ptr_accessible: PE %d: FAIL %s on PE %d: [%d] = %ld, expected %ld\n", me,
                   what, owner, i, got[i], writer * 1000L + i);
            failures++;
            return;
        }
    }
}

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    long *heap_block = shmem_malloc(LEN * sizeof(long));
    long stack_block[LEN] = {0};
    long *private_block = malloc(LEN * sizeof(long));
    if (heap_block == NULL || private_block == NULL) {
        printf("ptr_accessible: PE %d: FAIL allocation\n", me);
        return 1;
    }

    expect(shmem_pe_accessible(-1) == 0, me, "pe_accessible(-1)", -1);
    expect(shmem_pe_accessible(npes) == 0, me, "pe_accessible(npes)", npes);
    for (int pe = 0; pe < npes; pe++) {
        expect(shmem_pe_accessible(pe) == 1, me, "pe_accessible(valid)", pe);
        expect(shmem_addr_accessible(heap_block, pe) == 1, me, "addr_accessible(heap)", pe);
        expect(shmem_addr_accessible(static_block, pe) == 1, me, "addr_accessible(static)", pe);
        expect(shmem_addr_accessible(stack_block, pe) == 0, me, "addr_accessible(stack)", pe);
        expect(shmem_addr_accessible(private_block, pe) == 0, me, "addr_accessible(malloc)", pe);
        expect(shmem_addr_accessible(NULL, pe) == 0, me, "addr_accessible(NULL)", pe);
    }
    expect(shmem_addr_accessible(heap_block, -1) == 0, me, "addr_accessible(heap, -1)", -1);
    expect(shmem_addr_accessible(heap_block, npes) == 0, me, "addr_accessible(heap, npes)", npes);

    expect(shmem_ptr(heap_block, me) == heap_block, me, "shmem_ptr(heap, me)", me);
    expect(shmem_ptr(static_block, me) == static_block, me, "shmem_ptr(static, me)", me);
    expect(shmem_ptr(stack_block, me) == NULL, me, "shmem_ptr(stack, me) != NULL", me);
    expect(shmem_ptr(heap_block, -1) == NULL, me, "shmem_ptr(heap, -1) != NULL", -1);
    expect(shmem_ptr(heap_block, npes) == NULL, me, "shmem_ptr(heap, npes) != NULL", npes);

    /* Every target is initialized before any writer stores into it. */
    shmem_barrier_all();
    int right = (me + 1) % npes;
    int heap_direct = write_pattern(heap_block, right, me);
    int static_direct = write_pattern(static_block, right, me);
    printf("ptr_accessible: PE %d: shmem_ptr(heap, %d) %s, shmem_ptr(static, %d) %s\n", me, right,
           heap_direct ? "mapped" : "NULL", right, static_direct ? "mapped" : "NULL");
    shmem_barrier_all();

    /* PE `writer` wrote into `owner` = writer + 1; PE `me` = owner + 1
     * verifies it, so at np >= 3 the verifier is neither writer nor owner. */
    int owner = (me - 1 + npes) % npes;
    int writer = (me - 2 + 2 * npes) % npes;
    check_pattern(heap_block, owner, writer, me, "heap block");
    check_pattern(static_block, owner, writer, me, "static block");
    shmem_barrier_all();

    free(private_block);
    shmem_free(heap_block);
    if (failures == 0) printf("ptr_accessible: PE %d: OK\n", me);
    shmem_finalize();
    return failures == 0 ? 0 : 1;
}
