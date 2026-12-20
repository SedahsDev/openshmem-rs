/* init_multiple.c — init_thread(MULTIPLE) on UCX (#150, slice 25).
 *
 * argv[1] is the level dvm_smoke expects init_thread(MULTIPLE) to provide:
 * 3 (MULTIPLE) when the loaded UCX is an --enable-mt build, else 2
 * (SERIALIZED). The program checks the provided level against it, and
 * shmem_query_thread against the provided level. At SERIALIZED it stops
 * there ("init_multiple serialized pe=N"): concurrent calls would be
 * undefined.
 *
 * At MULTIPLE two threads per PE run at the same time, under a deadlock
 * bound (alarm(60); dvm_smoke adds timeout 120):
 *   - each creates a PRIVATE context and does ROUNDS rounds of putmem of
 *     one word into its own slot on the successor PE + shmem_ctx_quiet;
 *   - both then fetch-add into one counter on PE 0 on SHMEM_CTX_DEFAULT,
 *     and put a word on one shared (shareable) context + shmem_ctx_quiet;
 *   - each destroys its PRIVATE context on its own thread.
 * After the join the init thread runs a barrier and checks every word from
 * the predecessor and PE 0's counter (2 * ROUNDS * npes).
 *
 * What this asserts: the provided level, and that the C entry points run
 * concurrently on PRIVATE contexts, the default context and a shareable
 * context without failing, hanging or losing an update. What it does not
 * assert: that a thread blocked in shmem_ctx_quiet does not stop another
 * thread (that is the Rust DVM test
 * dvm_ctx_multiple_private_contexts_run_concurrently, UCX_TLS=tcp, which
 * bounds B's round latency against A's quiet), nor the worker mode (the
 * Rust unit test multiple_request_publishes_multiworker_when_ucx_grants_multi).
 *
 * On main the MULTIPLE row fails: init_thread(MULTIPLE) provides
 * SERIALIZED there whatever UCX grants.
 */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define ROUNDS 2000

static int g_pe = -1;
static int g_npes = 0;
static uint64_t *slots;   /* [2] one word per thread, written by the predecessor */
static uint64_t *shared;  /* [2] one word per thread, via the shareable context */
static uint64_t *counter; /* on PE 0 */
static shmem_ctx_t g_shareable;

static void fail(const char *what, long got, long expect) {
    fprintf(stderr, "init_multiple: pe=%d %s got=%ld expect=%ld\n", g_pe, what, got, expect);
    shmem_global_exit(1);
}

static uint64_t word_for(int pe, int thread, int round) {
    return ((uint64_t)0xC0DE << 48) | ((uint64_t)pe << 32) | ((uint64_t)thread << 24) |
           (uint64_t)round;
}

static void *worker(void *arg) {
    int thread = (int)(intptr_t)arg;
    int right = (g_pe + 1) % g_npes;
    shmem_ctx_t ctx;
    if (shmem_ctx_create(SHMEM_CTX_PRIVATE, &ctx) != 0) {
        fail("shmem_ctx_create(PRIVATE)", 1, 0);
    }
    for (int round = 0; round < ROUNDS; round++) {
        uint64_t word = word_for(g_pe, thread, round);
        shmem_ctx_putmem(ctx, &slots[thread], &word, sizeof word, right);
        shmem_ctx_quiet(ctx);
    }
    for (int round = 0; round < ROUNDS; round++) {
        shmem_uint64_atomic_fetch_add(counter, 1, 0);
    }
    uint64_t word = word_for(g_pe, thread, 0xFFFFFF);
    for (int round = 0; round < 100; round++) {
        shmem_ctx_putmem(g_shareable, &shared[thread], &word, sizeof word, right);
        shmem_ctx_quiet(g_shareable);
    }
    shmem_ctx_destroy(ctx);
    return NULL;
}

int main(int argc, char **argv) {
    int expect = argc > 1 ? atoi(argv[1]) : SHMEM_THREAD_MULTIPLE;
    alarm(60);
    int provided = -1;
    int rc = shmem_init_thread(SHMEM_THREAD_MULTIPLE, &provided);
    g_pe = shmem_my_pe();
    g_npes = shmem_n_pes();
    if (rc != 0 || provided != expect) {
        fail("init_thread(MULTIPLE) provided", provided, expect);
    }
    int queried = -1;
    shmem_query_thread(&queried);
    if (queried != provided) {
        fail("query_thread", queried, provided);
    }
    if (provided != SHMEM_THREAD_MULTIPLE) {
        printf("init_multiple serialized pe=%d provided=%d\n", g_pe, provided);
        shmem_finalize();
        return 0;
    }
    slots = shmem_calloc(2, sizeof *slots);
    shared = shmem_calloc(2, sizeof *shared);
    counter = shmem_calloc(1, sizeof *counter);
    if (slots == NULL || shared == NULL || counter == NULL) {
        fail("shmem_calloc", 0, 1);
    }
    if (shmem_ctx_create(0, &g_shareable) != 0) {
        fail("shmem_ctx_create(0)", 1, 0);
    }
    shmem_barrier_all();
    pthread_t threads[2];
    for (int t = 0; t < 2; t++) {
        if (pthread_create(&threads[t], NULL, worker, (void *)(intptr_t)t) != 0) {
            fail("pthread_create", t, -1);
        }
    }
    for (int t = 0; t < 2; t++) {
        pthread_join(threads[t], NULL);
    }
    shmem_barrier_all();
    int left = (g_pe + g_npes - 1) % g_npes;
    for (int t = 0; t < 2; t++) {
        if (slots[t] != word_for(left, t, ROUNDS - 1)) {
            fail("PRIVATE-context word from the predecessor", (long)slots[t],
                 (long)word_for(left, t, ROUNDS - 1));
        }
        if (shared[t] != word_for(left, t, 0xFFFFFF)) {
            fail("shareable-context word from the predecessor", (long)shared[t],
                 (long)word_for(left, t, 0xFFFFFF));
        }
    }
    if (g_pe == 0 && *counter != (uint64_t)2 * ROUNDS * g_npes) {
        fail("counter on PE 0", (long)*counter, (long)2 * ROUNDS * g_npes);
    }
    shmem_barrier_all();
    shmem_ctx_destroy(g_shareable);
    shmem_free(counter);
    shmem_free(shared);
    shmem_free(slots);
    printf("init_multiple ok pe=%d provided=%d\n", g_pe, provided);
    shmem_finalize();
    return 0;
}
