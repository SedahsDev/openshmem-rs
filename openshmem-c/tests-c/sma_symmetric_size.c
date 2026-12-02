/* sma_symmetric_size.c — the symmetric heap follows SMA_SYMMETRIC_SIZE
 * (OpenSHMEM 1.3 §Environment Variables; #68).
 *
 * Driven by tools/sma_env_check.sh, which exports the size variables under
 * test plus SMA_TEST_EXPECT_BYTES: the heap capacity the configuration must
 * produce, as a plain byte count (deliberately NOT parsed with the
 * library's own K/M/G rules). It must be a multiple of 16 (the heap's
 * allocation unit).
 *
 * Every PE asserts, through the C API only:
 *   - shmem_malloc(expected) succeeds (the heap holds at least that much),
 *   - a following shmem_malloc(16) returns NULL (it holds no more),
 *   - after freeing, shmem_malloc(expected + 16) returns NULL.
 * A malformed size variable must abort shmem_init on every PE: the
 * "initialized" line below must then never appear.
 *
 * Exit status: 0 = PASS, 1 = capacity mismatch, 2 = usage error.
 */
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    printf("PE %d initialized\n", me);
    fflush(stdout);

    const char *want = getenv("SMA_TEST_EXPECT_BYTES");
    char *end = NULL;
    unsigned long long expected = want ? strtoull(want, &end, 10) : 0;
    if (!want || *want == '\0' || *end != '\0' || expected == 0 || expected % 16 != 0) {
        fprintf(stderr, "PE %d: SMA_TEST_EXPECT_BYTES must be a nonzero multiple of 16\n", me);
        shmem_global_exit(2);
    }

    /* Every PE calls each allocation routine (they are collective). */
    void *whole = shmem_malloc((size_t)expected);
    void *more = shmem_malloc(16);
    int ok = whole != NULL && more == NULL;
    /* `more` (and `over` below) is NULL on a PASS; freeing a null pointer
     * is defined as no action (1.3 §shmem_free), so this is intentional. */
    shmem_free(more);
    shmem_free(whole);
    void *over = shmem_malloc((size_t)expected + 16);
    ok = ok && over == NULL;
    shmem_free(over);

    printf("PE %d: heap capacity %s (expected %llu bytes: whole=%s more=%s over=%s)\n", me,
           ok ? "PASS" : "FAIL", expected, whole ? "ok" : "NULL", more ? "ok" : "NULL",
           over ? "ok" : "NULL");
    fflush(stdout);
    shmem_finalize();
    return ok ? 0 : 1;
}
