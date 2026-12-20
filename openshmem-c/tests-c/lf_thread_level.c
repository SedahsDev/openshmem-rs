/* lf_thread_level.c — libfabric init_thread level (#142 slice 15, #151 slice 26).
 *
 * One mode per process (PMIx cannot re-init):
 *   serialized  init_thread(SERIALIZED) returns 0, provides SERIALIZED,
 *               query_thread matches. On tcp;ofi_rxm the grant is
 *               FI_THREAD_SAFE, raised from a FI_THREAD_DOMAIN request.
 *               SHMEM_DEBUG prints "threading Safe".
 *   multiple    init_thread(MULTIPLE) returns 0 and provides MULTIPLE
 *               (#151): tcp;ofi_rxm grants FI_THREAD_SAFE, so the default
 *               context is libfabric-rs's SafeDomain stack. Then two
 *               threads per PE at once, with no lock around the library:
 *               each creates a PRIVATE context and runs ROUNDS of
 *               shmem_ctx_putmem + shmem_ctx_quiet to the next PE, plus a
 *               shmem_atomic_fetch_add on the default context. After the
 *               join and a barrier every word and the counter from the
 *               previous PE's two threads have landed. On main this mode
 *               provides SERIALIZED and fails the level check.
 *   funneled    init_thread(FUNNELED) returns 0 and provides FUNNELED.
 *               A SAFE grant must not upgrade the FUNNELED request.
 *
 * dvm_smoke runs this only when libopenshmem links libfabric: the rows
 * also require the libfabric debug line ("threading Safe"). CI only links
 * the file. Beast has no DVM row on a grant that is not SAFE: every
 * provider here (tcp;ofi_rxm, tcp, sockets, shm, udp;ofi_rxd) grants
 * FI_THREAD_SAFE when asked for it. The lower-level branches are the Rust
 * tests' test-build-only knobs: the sockets child forces a DOMAIN hint (a
 * real DOMAIN grant that SafeDomain::new refuses), and the DVM test
 * dvm_lf_multiple_on_a_grant_that_is_not_safe_provides_a_lower_level runs
 * it, and a FID fake grant, across PEs.
 */
#include <pthread.h>
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROUNDS 1000

static void fail(const char *mode, const char *what, int rc, int got, int expect) {
    fprintf(stderr, "lf_thread: %s: %s rc=%d got=%d expect=%d\n", mode, what, rc, got, expect);
    exit(1);
}

static uint64_t words[2];
static uint64_t counter;
static int me;
static int right;

static void *private_rounds(void *arg) {
    uint64_t thread = (uint64_t)(uintptr_t)arg;
    shmem_ctx_t ctx;
    if (shmem_ctx_create(SHMEM_CTX_PRIVATE, &ctx) != 0) {
        fprintf(stderr, "lf_thread: multiple: PE%d thread %d: shmem_ctx_create(PRIVATE) failed\n",
                me, (int)thread);
        exit(1);
    }
    for (uint64_t round = 0; round < ROUNDS; round++) {
        uint64_t word = ((uint64_t)me << 40) | (thread << 32) | round;
        shmem_ctx_putmem(ctx, &words[thread], &word, sizeof word, right);
        shmem_ctx_quiet(ctx);
        (void)shmem_atomic_fetch_add(&counter, 1, right);
    }
    shmem_ctx_destroy(ctx);
    return NULL;
}

static void multiple_rounds(void) {
    int n = shmem_n_pes();
    me = shmem_my_pe();
    right = (me + 1) % n;
    int left = (me + n - 1) % n;
    shmem_barrier_all();
    pthread_t threads[2];
    for (uintptr_t t = 0; t < 2; t++) {
        if (pthread_create(&threads[t], NULL, private_rounds, (void *)t) != 0) {
            fail("multiple", "pthread_create", 0, 0, 0);
        }
    }
    for (int t = 0; t < 2; t++) {
        pthread_join(threads[t], NULL);
    }
    shmem_quiet();
    shmem_barrier_all();
    for (uint64_t t = 0; t < 2; t++) {
        uint64_t want = ((uint64_t)left << 40) | (t << 32) | (ROUNDS - 1);
        if (words[t] != want) {
            fprintf(stderr, "lf_thread: multiple: PE%d word %d is %llx, want %llx\n", me, (int)t,
                    (unsigned long long)words[t], (unsigned long long)want);
            exit(1);
        }
    }
    if (counter != 2 * ROUNDS) {
        fprintf(stderr, "lf_thread: multiple: PE%d counter %llu, want %d\n", me,
                (unsigned long long)counter, 2 * ROUNDS);
        exit(1);
    }
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "serialized";
    int requested;
    int expect;
    if (strcmp(mode, "serialized") == 0) {
        requested = SHMEM_THREAD_SERIALIZED;
        expect = SHMEM_THREAD_SERIALIZED;
    } else if (strcmp(mode, "multiple") == 0) {
        requested = SHMEM_THREAD_MULTIPLE;
        expect = SHMEM_THREAD_MULTIPLE;
    } else if (strcmp(mode, "funneled") == 0) {
        requested = SHMEM_THREAD_FUNNELED;
        expect = SHMEM_THREAD_FUNNELED;
    } else {
        fprintf(stderr, "lf_thread: unknown mode %s\n", mode);
        return 2;
    }
    int provided = -1;
    int rc = shmem_init_thread(requested, &provided);
    if (rc != 0 || provided != expect) {
        fail(mode, "init_thread", rc, provided, expect);
    }
    int queried = -1;
    shmem_query_thread(&queried);
    if (queried != provided) {
        fail(mode, "query_thread", 0, queried, provided);
    }
    if (provided == SHMEM_THREAD_MULTIPLE) {
        multiple_rounds();
    }
    printf("lf_thread %s provided=%d\n", mode, provided);
    fflush(stdout);
    shmem_finalize();
    return 0;
}
