/* init_serialized.c — init_thread(SERIALIZED) on UCX (#141) and
 * libfabric (#142).
 *
 * init_thread(SERIALIZED) returns 0 and provides SERIALIZED. A second
 * thread then makes real communication calls while the first is outside
 * the library (blocked in pthread_join, not in an OpenSHMEM call): a put
 * of (me + 42) into the successor's slot, shmem_quiet, and a get of the
 * successor's rank-check word. The calls do not overlap: that is v1.4
 * threads_intro.tex SERIALIZED, not MULTIPLE. After the join the first
 * thread runs a barrier and checks that the predecessor's put landed.
 *
 * What this asserts: the provided level (FUNNELED on main before the
 * slice), and that put + quiet + get issued from a thread other than the
 * init thread complete and deliver on this transport. What it does not
 * assert: the worker mode. A Single UCX worker driven non-concurrently
 * from a second thread is undefined behavior that usually works, so a
 * mutant that advertises SERIALIZED on StWorker may still pass here. The
 * worker mode is the Rust unit test
 * default_worker_is_stworker_and_serialized_follows_the_request (UCX) and
 * the libfabric grant tests (rxm_serialized_accepts_the_safe_grant,
 * sockets_domain_grant_provides_serialized).
 *
 * dvm_smoke.sh runs this on every build: both transports provide
 * SERIALIZED for this request (UCX Serialized worker; libfabric
 * tcp;ofi_rxm grants FI_THREAD_SAFE for the FI_THREAD_DOMAIN hint).
 */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>

static int g_pe = -1;
static int g_npes = 0;
static int g_rc = 0;
static int *slot;
static int *rank_word;

static void fail(const char *what, int got, int expect) {
    fprintf(stderr, "init_serialized: pe=%d %s got=%d expect=%d\n", g_pe, what, got, expect);
    g_rc = 1;
}

static void *other(void *arg) {
    (void)arg;
    /* The creating thread is in pthread_join, outside the library. */
    int pe = shmem_my_pe();
    if (pe != g_pe) {
        fail("second thread shmem_my_pe", pe, g_pe);
        return NULL;
    }
    int succ = (pe + 1) % g_npes;
    shmem_int_p(slot, pe + 42, succ);
    shmem_quiet();
    int seen = shmem_int_g(rank_word, succ);
    if (seen != succ + 1000) {
        fail("second thread get of the successor's rank word", seen, succ + 1000);
    }
    return NULL;
}

int main(void) {
    int provided = -1;
    int rc = shmem_init_thread(SHMEM_THREAD_SERIALIZED, &provided);
    if (rc != 0 || provided != SHMEM_THREAD_SERIALIZED) {
        fprintf(stderr, "init_serialized: init_thread rc=%d provided=%d expect=%d\n", rc, provided,
                SHMEM_THREAD_SERIALIZED);
        return 1;
    }
    int queried = -1;
    shmem_query_thread(&queried);
    if (queried != SHMEM_THREAD_SERIALIZED) {
        fprintf(stderr, "init_serialized: query_thread got=%d expect=%d\n", queried,
                SHMEM_THREAD_SERIALIZED);
        shmem_finalize();
        return 1;
    }
    g_pe = shmem_my_pe();
    g_npes = shmem_n_pes();
    slot = shmem_malloc(sizeof(int));
    rank_word = shmem_malloc(sizeof(int));
    if (slot == NULL || rank_word == NULL) {
        fprintf(stderr, "init_serialized: shmem_malloc failed\n");
        shmem_finalize();
        return 1;
    }
    *slot = -1;
    *rank_word = g_pe + 1000;
    shmem_barrier_all();

    pthread_t thread;
    if (pthread_create(&thread, NULL, other, NULL) != 0) {
        fprintf(stderr, "init_serialized: pthread_create failed\n");
        shmem_finalize();
        return 1;
    }
    /* Outside the library for the whole join. */
    if (pthread_join(thread, NULL) != 0) {
        fprintf(stderr, "init_serialized: pthread_join failed\n");
        shmem_finalize();
        return 1;
    }

    /* Every PE's second thread has quieted its put before this barrier. */
    shmem_barrier_all();
    int pred = (g_pe + g_npes - 1) % g_npes;
    if (*slot != pred + 42) {
        fail("slot after the predecessor's second-thread put", *slot, pred + 42);
    }
    if (g_rc == 0) {
        printf("init_serialized ok pe=%d put_from=%d\n", g_pe, pred);
    }
    shmem_barrier_all();
    shmem_free(rank_word);
    shmem_free(slot);
    shmem_finalize();
    return g_rc;
}
