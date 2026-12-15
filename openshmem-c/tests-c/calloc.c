/* calloc.c — shmem_calloc and 1.4 allocation-barrier placement (#137).
 *
 * Modes (one per process; PMIx cannot re-init):
 *   basic          zeros, either argument 0, product overflow, too-big,
 *                  alignment, symmetry, free(NULL). On main this file
 *                  does not link (shmem_calloc is absent).
 *   barrier-null   a put issued before a NULL-path calloc is visible
 *                  after it, on every NULL path (zero args, overflow,
 *                  too-big). Proves those paths barrier on exit. On
 *                  UCX sm/cma the put often completes in-call, so this
 *                  row does not prove the barrier; UCX_TLS=tcp,self does
 *                  (a skipped barrier leaves the flag at 0).
 *   realloc-move   the fails-on-main barrier-order test. PE 1 puts to
 *                  PE 0's block and does not quiet; every PE reallocs
 *                  the block to a size that must move. 1.4 barriers on
 *                  entry before the copy, so PE 0's new block contains
 *                  the payload. Main copies first and barriers on exit,
 *                  so on tcp the copy samples the pre-put value.
 *                  sm/cma often completes the put in-call and does not
 *                  prove the order; run with UCX_TLS=tcp,self.
 *
 * A raw read of a block that shmem_free + shmem_malloc reused does NOT
 * discriminate the free barrier order on this allocator: both orders
 * quiet before free returns (main's exit barrier, 1.4's entry barrier),
 * and malloc does not scrub, so the payload is in the reused bytes
 * either way. The moving realloc is the observation that differs.
 *
 * Overflow uses count = SIZE_MAX/2+2, size = 2. The product does not
 * fit in size_t. A wrapping multiply yields 2, which would allocate;
 * NULL is the assertion with teeth. Every PE passes the same count and
 * size, and every NULL path takes the same exit barrier, so no PE can
 * enter a barrier the others skip.
 */
#include <shmem.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 16 };

static void fail(const char *mode, const char *what) {
    fprintf(stderr, "calloc: %s: PE %d: %s\n", mode, shmem_my_pe(), what);
    shmem_global_exit(1);
}

static void expect_null(const char *mode, const char *what, void *p) {
    if (p != NULL) {
        fprintf(stderr, "calloc: %s: PE %d: %s returned %p, want NULL\n", mode, shmem_my_pe(), what,
                p);
        shmem_global_exit(1);
    }
}

static void basic(void) {
    const char *mode = "basic";
    int me = shmem_my_pe();
    int npes = shmem_n_pes();

    int *p = shmem_calloc(4, sizeof(int));
    if (p == NULL) {
        fail(mode, "shmem_calloc(4, sizeof(int)) returned NULL");
    }
    if (((uintptr_t)p % _Alignof(max_align_t)) != 0) {
        fail(mode, "shmem_calloc result is not suitably aligned");
    }
    for (int i = 0; i < 4; i++) {
        if (p[i] != 0) {
            fprintf(stderr, "calloc: basic: PE %d: p[%d]=%d, want 0\n", me, i, p[i]);
            shmem_global_exit(1);
        }
    }
    p[0] = 7;
    shmem_barrier_all();
    if (npes > 1) {
        int remote = shmem_int_g(p, 0);
        if (remote != 7) {
            fprintf(stderr, "calloc: basic: PE %d: peer calloc block is %d, want 7\n", me, remote);
            shmem_global_exit(1);
        }
    }
    /* The get above is not a barrier. Without this one, PE 0 can store
     * the reuse pattern below before PE 1's get of PE 0 has run. */
    shmem_barrier_all();
    /* Dirty every word, free, calloc the same size. Fresh mmap pages are
     * already zero, so the first calloc does not prove the zeroing store.
     * First-fit reuses this offset; without the store the old 0x7fffffff
     * words come back. */
    for (int i = 0; i < 4; i++) {
        p[i] = 0x7fffffff;
    }
    shmem_free(p);
    p = shmem_calloc(4, sizeof(int));
    if (p == NULL) {
        fail(mode, "reused shmem_calloc returned NULL");
    }
    for (int i = 0; i < 4; i++) {
        if (p[i] != 0) {
            fprintf(stderr, "calloc: basic: PE %d: reused p[%d]=%d, want 0\n", me, i, p[i]);
            shmem_global_exit(1);
        }
    }
    shmem_free(p);

    expect_null(mode, "shmem_calloc(0, 4)", shmem_calloc(0, 4));
    expect_null(mode, "shmem_calloc(4, 0)", shmem_calloc(4, 0));
    expect_null(mode, "shmem_calloc(0, 0)", shmem_calloc(0, 0));
    /* Collective: free(NULL) after a zero-arg calloc must not hang. */
    shmem_free(NULL);

    /* Wrapping (SIZE_MAX/2+2)*2 == 2. checked_mul must not allocate. */
    size_t overflow_count = (SIZE_MAX / 2) + 2;
    expect_null(mode, "shmem_calloc(overflow)", shmem_calloc(overflow_count, 2));
    expect_null(mode, "shmem_calloc(SIZE_MAX, SIZE_MAX)", shmem_calloc(SIZE_MAX, SIZE_MAX));

    expect_null(mode, "shmem_calloc(too-big)", shmem_calloc(1, (size_t)1 << 62));

    /* The NULL paths must not have diverged the allocator: a later
     * successful calloc is zero and symmetric on every PE. */
    int *q = shmem_calloc(N, sizeof(int));
    if (q == NULL) {
        fail(mode, "calloc after NULL paths returned NULL");
    }
    for (int i = 0; i < N; i++) {
        if (q[i] != 0) {
            fail(mode, "calloc after NULL paths was not zero");
        }
    }
    q[1] = 9;
    shmem_barrier_all();
    if (npes > 1 && shmem_int_g(&q[1], 0) != 9) {
        fail(mode, "calloc after NULL paths is not symmetric");
    }
    shmem_free(q);

    printf("calloc basic ok\n");
    shmem_finalize();
}

/* Put trial_id to PE 0's flag, then a NULL-path calloc. PE 0 must
 * observe trial_id: the exit barrier quieted the put. A skipped barrier
 * leaves 0 on tcp. */
static void null_trial(const char *mode, const char *what, size_t count, size_t size, int trial) {
    static int *flag;
    static int ready;
    int me = shmem_my_pe();
    if (!ready) {
        flag = shmem_malloc(sizeof(int));
        if (flag == NULL) {
            fail(mode, "flag malloc returned NULL");
        }
        *flag = 0;
        shmem_barrier_all();
        ready = 1;
    }
    if (me == 0) {
        *flag = 0;
    }
    shmem_barrier_all();
    if (me == 1) {
        shmem_int_put(flag, &trial, 1, 0);
    }
    void *p = shmem_calloc(count, size);
    expect_null(mode, what, p);
    if (me == 0 && *flag != trial) {
        fprintf(stderr, "calloc: %s: PE 0: %s left flag=%d, want %d (exit barrier skipped?)\n", mode,
                what, *flag, trial);
        shmem_global_exit(1);
    }
}

static void barrier_null(void) {
    const char *mode = "barrier-null";
    if (shmem_n_pes() < 2) {
        fail(mode, "needs np >= 2");
    }
    size_t overflow_count = (SIZE_MAX / 2) + 2;
    null_trial(mode, "calloc(0, 4)", 0, 4, 1);
    null_trial(mode, "calloc(4, 0)", 4, 0, 2);
    null_trial(mode, "calloc(overflow)", overflow_count, 2, 3);
    null_trial(mode, "calloc(too-big)", 1, (size_t)1 << 62, 4);
    /* Still one collective: a following barrier and a small malloc. */
    shmem_barrier_all();
    int *q = shmem_malloc(sizeof(int));
    if (q == NULL) {
        fail(mode, "malloc after NULL-path callocs returned NULL");
    }
    shmem_free(q);
    printf("calloc barrier-null ok\n");
    shmem_finalize();
}

static void realloc_move(void) {
    const char *mode = "realloc-move";
    int me = shmem_my_pe();
    if (shmem_n_pes() < 2) {
        fail(mode, "needs np >= 2");
    }
    int *a = shmem_malloc(N * sizeof(int));
    int *guard = shmem_malloc(64);
    if (a == NULL || guard == NULL) {
        fail(mode, "malloc returned NULL");
    }
    for (int i = 0; i < N; i++) {
        a[i] = 0x11111111;
    }
    shmem_barrier_all();
    int payload = 0x22222222;
    if (me == 1) {
        /* No quiet. On tcp this is not remotely complete until a barrier
         * or quiet. On sm/cma it often lands in-call, which does not
         * prove that realloc's entry barrier ordered the copy. */
        shmem_int_put(a, &payload, 1, 0);
    }
    int *b = shmem_realloc(a, (N * 4) * sizeof(int));
    if (b == NULL) {
        fail(mode, "realloc returned NULL");
    }
    if (b == a) {
        fail(mode, "realloc did not move; the guard did not block in-place growth");
    }
    int got = b[0];
    int want = (me == 0) ? 0x22222222 : 0x11111111;
    if (got != want) {
        fprintf(stderr, "calloc: realloc-move: PE %d: b[0]=0x%x, want 0x%x\n", me, got, want);
        shmem_global_exit(1);
    }
    /* The other words of PE 0's block were not the put target. */
    if (me == 0 && b[1] != 0x11111111) {
        fail(mode, "realloc copied past the put or lost the old tail");
    }
    shmem_free(b);
    shmem_free(guard);
    printf("calloc realloc-move ok\n");
    shmem_finalize();
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "basic";
    shmem_init();
    if (strcmp(mode, "basic") == 0) {
        basic();
    } else if (strcmp(mode, "barrier-null") == 0) {
        barrier_null();
    } else if (strcmp(mode, "realloc-move") == 0) {
        realloc_move();
    } else {
        fprintf(stderr, "calloc: unknown mode %s\n", mode);
        shmem_global_exit(1);
    }
    return 0;
}
