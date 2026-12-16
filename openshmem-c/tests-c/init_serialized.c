/* init_serialized.c — init_thread(SERIALIZED) on the UCX build (#141).
 *
 * init_thread(SERIALIZED) returns 0 and provides SERIALIZED. A second
 * thread then calls shmem_my_pe while the first is outside the library
 * (blocked in pthread_join, not in an OpenSHMEM call). The calls do not
 * overlap: that is v1.4 threads_intro.tex SERIALIZED, not MULTIPLE.
 *
 * shmem_my_pe does not touch the worker. The worker mode itself is the
 * Rust unit test default_worker_is_stworker_and_serialized_follows_the_request.
 * This file's teeth are the provided level (FUNNELED after slice 13 and
 * before this slice) and that the second thread's call returns.
 *
 * On a libfabric build this file fails: that transport still provides
 * FUNNELED until slice 15. dvm_smoke.sh runs it only when the linked
 * library is UCX.
 */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>

static int g_pe = -1;
static int g_rc = 0;

static void fail(const char *what, int got, int expect) {
    fprintf(stderr, "init_serialized: %s got=%d expect=%d\n", what, got, expect);
    g_rc = 1;
}

static void *other(void *arg) {
    (void)arg;
    /* The creating thread is in pthread_join, outside the library. */
    int pe = shmem_my_pe();
    if (pe != g_pe) {
        fail("second thread shmem_my_pe", pe, g_pe);
    }
    printf("init_serialized ok pe=%d\n", pe);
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
    if (g_rc != 0) {
        shmem_finalize();
        return g_rc;
    }
    shmem_finalize();
    return 0;
}
