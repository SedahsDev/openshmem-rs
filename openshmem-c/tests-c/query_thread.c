/* query_thread.c — shmem_init / shmem_init_thread / shmem_query_thread (#140).
 *
 * One binary, one mode per fresh process (PMIx cannot re-init):
 *   init        shmem_init; query_thread returns FUNNELED
 *   single      init_thread(SINGLE) returns 0 and provides SINGLE
 *   funneled    init_thread(FUNNELED) returns 0 and provides FUNNELED
 *   serialized  init_thread(SERIALIZED) returns 0. The expected level is
 *               argv[2] when dvm_smoke passes it: SERIALIZED on UCX
 *               (#141, Serialized worker) and on libfabric (#142,
 *               FI_THREAD_DOMAIN or FI_THREAD_SAFE grant). Absent argv[2]
 *               expects FUNNELED, the pre-slice level.
 *   multiple    init_thread(MULTIPLE) returns 0 and provides argv[2]
 *               (dvm_smoke passes it): MULTIPLE on UCX when the loaded
 *               UCX was built --enable-mt (a ThreadMode::Multi grant,
 *               #150) and on libfabric with an FI_THREAD_SAFE grant
 *               (#151), otherwise SERIALIZED (a non-MT UCX). Absent
 *               argv[2] expects FUNNELED.
 *   bad         init_thread(99) and a NULL provided return nonzero, do not
 *               write *provided, and do not initialize. The follow-up
 *               init_thread(SINGLE) is therefore the first init and
 *               provides SINGLE. A mutant that initialized as FUNNELED,
 *               returned nonzero, and left *provided alone no-ops here
 *               and reports FUNNELED.
 *
 * On every success path, shmem_query_thread reports exactly *provided,
 * and a second init_thread is a no-op that still reports that level.
 * On main this file does not link (the two symbols are absent).
 */
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(const char *mode, const char *what, int rc, int got, int expect) {
    fprintf(stderr, "query_thread: %s: %s rc=%d got=%d expect=%d\n", mode, what, rc, got, expect);
    /* Not initialized on the bad path; a plain exit is the failure signal. */
    exit(1);
}

static void check_level(const char *mode, int rc, int provided, int expect) {
    if (rc != 0 || provided != expect) {
        fail(mode, "init_thread", rc, provided, expect);
    }
    int queried = -1;
    shmem_query_thread(&queried);
    if (queried != provided) {
        fail(mode, "query_thread", 0, queried, provided);
    }
    /* A second init is UB in the spec; this library no-ops and still
     * reports the level the first init provided, not the new request. */
    int again = -1;
    int rc2 = shmem_init_thread(SHMEM_THREAD_MULTIPLE, &again);
    if (rc2 != 0 || again != provided) {
        fail(mode, "second init_thread", rc2, again, provided);
    }
    queried = -1;
    shmem_query_thread(&queried);
    if (queried != provided) {
        fail(mode, "query after second init", 0, queried, provided);
    }
    printf("query_thread %s provided=%d\n", mode, provided);
    shmem_finalize();
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "init";
    if (strcmp(mode, "bad") == 0) {
        int provided = 7;
        int rc = shmem_init_thread(99, &provided);
        if (rc == 0 || provided != 7) {
            fail(mode, "invalid requested must not init", rc, provided, 7);
        }
        rc = shmem_init_thread(SHMEM_THREAD_SINGLE, NULL);
        if (rc == 0) {
            fail(mode, "NULL provided must not init", rc, 0, 1);
        }
        /* Still uninitialized: this is the first successful init, so
         * SINGLE is provided. shmem_init() would not discriminate — it
         * provides FUNNELED whether this is the first init or a no-op
         * after a mutant that already initialized as FUNNELED. */
        provided = -1;
        rc = shmem_init_thread(SHMEM_THREAD_SINGLE, &provided);
        if (rc != 0 || provided != SHMEM_THREAD_SINGLE) {
            fail(mode, "rejected init_thread must not initialize", rc, provided,
                 SHMEM_THREAD_SINGLE);
        }
        int queried = -1;
        shmem_query_thread(&queried);
        if (queried != SHMEM_THREAD_SINGLE) {
            fail(mode, "query after first successful init", 0, queried, SHMEM_THREAD_SINGLE);
        }
        printf("query_thread bad provided=%d\n", queried);
        shmem_finalize();
        return 0;
    }
    if (strcmp(mode, "init") == 0) {
        shmem_init();
        int queried = -1;
        shmem_query_thread(&queried);
        if (queried != SHMEM_THREAD_FUNNELED) {
            fail(mode, "query after shmem_init", 0, queried, SHMEM_THREAD_FUNNELED);
        }
        /* Second init is a no-op: the level stays FUNNELED, not SINGLE. */
        int provided = -1;
        int rc = shmem_init_thread(SHMEM_THREAD_SINGLE, &provided);
        if (rc != 0 || provided != SHMEM_THREAD_FUNNELED) {
            fail(mode, "init_thread after shmem_init", rc, provided, SHMEM_THREAD_FUNNELED);
        }
        printf("query_thread init provided=%d\n", queried);
        shmem_finalize();
        return 0;
    }
    int expect;
    int requested;
    if (strcmp(mode, "single") == 0) {
        requested = SHMEM_THREAD_SINGLE;
        expect = SHMEM_THREAD_SINGLE;
    } else if (strcmp(mode, "funneled") == 0) {
        requested = SHMEM_THREAD_FUNNELED;
        expect = SHMEM_THREAD_FUNNELED;
    } else if (strcmp(mode, "serialized") == 0) {
        requested = SHMEM_THREAD_SERIALIZED;
        expect = argc > 2 ? atoi(argv[2]) : SHMEM_THREAD_FUNNELED;
    } else if (strcmp(mode, "multiple") == 0) {
        requested = SHMEM_THREAD_MULTIPLE;
        expect = argc > 2 ? atoi(argv[2]) : SHMEM_THREAD_FUNNELED;
    } else {
        fprintf(stderr, "query_thread: unknown mode %s\n", mode);
        return 2;
    }
    int provided = -1;
    int rc = shmem_init_thread(requested, &provided);
    check_level(mode, rc, provided, expect);
    return 0;
}
