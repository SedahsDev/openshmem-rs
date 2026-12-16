/* lf_thread_level.c — libfabric init_thread level (#142, slice 15).
 *
 * One mode per process (PMIx cannot re-init):
 *   serialized  init_thread(SERIALIZED) returns 0, provides SERIALIZED,
 *               query_thread matches. On tcp;ofi_rxm the grant is
 *               FI_THREAD_SAFE, raised from a FI_THREAD_DOMAIN request.
 *               SHMEM_DEBUG prints "threading Safe".
 *   multiple    init_thread(MULTIPLE) returns 0 and provides SERIALIZED,
 *               never MULTIPLE.
 *   funneled    init_thread(FUNNELED) returns 0 and provides FUNNELED.
 *               A SAFE grant must not upgrade the FUNNELED request.
 *
 * dvm_smoke runs this only when libopenshmem links libfabric: the rows
 * also require the libfabric debug line ("threading Safe"). The level
 * assertions alone pass on UCX too since #141 (Serialized worker). CI only
 * links the file. Beast has no DVM row on a DOMAIN-only provider: sockets,
 * shm and udp;ofi_rxd grant DOMAIN when asked, but the conformance provider
 * is tcp;ofi_rxm, which takes the SAFE path. The DOMAIN-only and refuse
 * branches are the loopback harness's #[cfg(test)] fake grant, and the
 * sockets child test opens a real DOMAIN domain.
 */
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(const char *mode, const char *what, int rc, int got, int expect) {
    fprintf(stderr, "lf_thread: %s: %s rc=%d got=%d expect=%d\n", mode, what, rc, got, expect);
    exit(1);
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
        expect = SHMEM_THREAD_SERIALIZED;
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
    if (provided == SHMEM_THREAD_MULTIPLE) {
        fail(mode, "must not advertise MULTIPLE", rc, provided, expect);
    }
    int queried = -1;
    shmem_query_thread(&queried);
    if (queried != provided) {
        fail(mode, "query_thread", 0, queried, provided);
    }
    printf("lf_thread %s provided=%d\n", mode, provided);
    fflush(stdout);
    shmem_finalize();
    return 0;
}
