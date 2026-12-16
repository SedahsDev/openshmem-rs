/* ctx_create.c — shmem_ctx_create / shmem_ctx_destroy / shmem_ctx_quiet /
 * shmem_ctx_fence and SHMEM_CTX_DEFAULT (OpenSHMEM 1.4, #145, slice 18 of
 * #126). Run by tools/dvm_smoke.sh (mode ok, exhaust) and
 * tools/ctx_usage_check.sh (every mode).
 *
 * Usage: ctx_create <mode>
 *
 *   ok       every PE: SHMEM_CTX_DEFAULT compares equal to copies of itself
 *            (a file-scope static initializer, a local, the object read
 *            with the macro #undef'd); shmem_ctx_create(0, &ctx) and each
 *            option combination return 0 and distinct handles that are not
 *            SHMEM_CTX_DEFAULT; shmem_ctx_quiet / shmem_ctx_fence on each of
 *            them and on SHMEM_CTX_DEFAULT return; shmem_ctx_destroy returns;
 *            a handle created after a destroy differs from the destroyed
 *            one; unknown option bits and a NULL ctx pointer return nonzero,
 *            leave the caller's handle alone, and shmem_my_pe() still works.
 *            Prints "ctx_create ok: PE <n>".
 *   exhaust  every PE creates contexts until shmem_ctx_create returns
 *            nonzero (the library's context table is full), checks the
 *            library still works (quiet on a context, barrier), destroys
 *            them all, and creates one more. Prints "ctx_create exhaust:
 *            PE <n> created <k>".
 *
 * Usage modes (PE 0 makes the one bad call, every other PE waits in
 * shmem_barrier_all; the call must terminate the job, so PE 0 never prints
 * its "returned" line):
 *   destroy_default   shmem_ctx_destroy(SHMEM_CTX_DEFAULT)
 *   destroy_twice     shmem_ctx_destroy on a context already destroyed
 *   quiet_destroyed   shmem_ctx_quiet on a destroyed context
 *   fence_destroyed   shmem_ctx_fence on a destroyed context
 *   quiet_garbage     shmem_ctx_quiet on a value no create returned
 *
 * The *_destroyed modes are what shows quiet and fence decode the context
 * argument: an implementation that ignored it and quieted the default
 * context would return normally. No ctx RMA exists yet (slice 19), so this
 * test cannot show which operations a context quiet completes; the Rust
 * DVM tests in src/ctx.rs do that. */
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define FAIL(...)                                                          \
    do {                                                                   \
        fprintf(stderr, "ctx_create: PE %d: ", shmem_my_pe());             \
        fprintf(stderr, __VA_ARGS__);                                      \
        fprintf(stderr, "\n");                                             \
        shmem_global_exit(1);                                              \
    } while (0)

/* A file-scope static initializer: SHMEM_CTX_DEFAULT must be a link-time
 * (here: compile-time) constant (library_handles.tex: handles "can be used
 * in initialization expressions"). */
static shmem_ctx_t static_default = SHMEM_CTX_DEFAULT;
static const shmem_ctx_t static_pair[2] = {SHMEM_CTX_DEFAULT, SHMEM_CTX_DEFAULT};

static shmem_ctx_t default_object(void); /* the object itself, below */

static void check_default_identity(void) {
    shmem_ctx_t copy = SHMEM_CTX_DEFAULT;
    shmem_ctx_t object = default_object();
    if (!(copy == SHMEM_CTX_DEFAULT && static_default == SHMEM_CTX_DEFAULT &&
          static_pair[0] == static_pair[1] && static_pair[1] == copy &&
          object == SHMEM_CTX_DEFAULT && SHMEM_CTX_DEFAULT != (shmem_ctx_t) 0))
        FAIL("SHMEM_CTX_DEFAULT is not equal to its copies (macro %p, object %p, static %p)",
             (void *) SHMEM_CTX_DEFAULT, (void *) object, (void *) static_default);
}

static void check_ok(void) {
    static const long options[] = {
        0, SHMEM_CTX_SERIALIZED, SHMEM_CTX_PRIVATE, SHMEM_CTX_NOSTORE,
        SHMEM_CTX_PRIVATE | SHMEM_CTX_SERIALIZED,
        SHMEM_CTX_SERIALIZED | SHMEM_CTX_PRIVATE | SHMEM_CTX_NOSTORE,
    };
    enum { N = sizeof options / sizeof options[0] };
    shmem_ctx_t ctx[N];
    int me = shmem_my_pe();

    check_default_identity();
    shmem_ctx_quiet(SHMEM_CTX_DEFAULT);
    shmem_ctx_fence(SHMEM_CTX_DEFAULT);

    for (int i = 0; i < N; i++) {
        ctx[i] = SHMEM_CTX_DEFAULT;
        int rc = shmem_ctx_create(options[i], &ctx[i]);
        if (rc != 0)
            FAIL("shmem_ctx_create(%ld) returned %d", options[i], rc);
        if (ctx[i] == SHMEM_CTX_DEFAULT || ctx[i] == (shmem_ctx_t) 0)
            FAIL("shmem_ctx_create(%ld) returned the default or a null handle", options[i]);
        for (int j = 0; j < i; j++)
            if (ctx[j] == ctx[i])
                FAIL("contexts %d and %d share a handle", j, i);
        shmem_ctx_quiet(ctx[i]);
        shmem_ctx_fence(ctx[i]);
    }
    /* Copies of a created handle compare equal and work the same. */
    shmem_ctx_t copy = ctx[0];
    if (copy != ctx[0])
        FAIL("a copy of a context handle compares unequal");
    shmem_ctx_fence(copy);
    shmem_ctx_quiet(copy);

    /* Recoverable failures: nonzero, the out handle untouched, the library
     * still in a correct state (shmem_ctx_create.tex). */
    static const long bad[] = {8L, 16L, (long) 1 << 40, -1L, SHMEM_CTX_PRIVATE | 64L};
    for (unsigned i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        shmem_ctx_t out = SHMEM_CTX_DEFAULT;
        int rc = shmem_ctx_create(bad[i], &out);
        if (rc == 0)
            FAIL("shmem_ctx_create(%#lx) (unknown option bits) returned 0", bad[i]);
        if (out != SHMEM_CTX_DEFAULT)
            FAIL("a failed shmem_ctx_create(%#lx) wrote the handle", bad[i]);
        if (shmem_my_pe() != me)
            FAIL("shmem_my_pe() changed after a failed create");
    }
    if (shmem_ctx_create(0, NULL) == 0)
        FAIL("shmem_ctx_create(0, NULL) returned 0");

    for (int i = N - 1; i >= 0; i--)
        shmem_ctx_destroy(ctx[i]);

    /* A destroyed handle is not handed out again: the next create returns
     * a different value even though it may reuse the same slot. */
    shmem_ctx_t again;
    if (shmem_ctx_create(0, &again) != 0)
        FAIL("shmem_ctx_create after destroy failed");
    for (int i = 0; i < N; i++)
        if (again == ctx[i])
            FAIL("a new context reused destroyed handle %d", i);
    shmem_ctx_quiet(again);
    shmem_ctx_destroy(again);

    shmem_barrier_all();
    printf("ctx_create ok: PE %d\n", me);
}

static void check_exhaust(void) {
    enum { CAP = 4096 };
    static shmem_ctx_t ctx[CAP];
    int made = 0, rc = 0;
    while (made < CAP && (rc = shmem_ctx_create(0, &ctx[made])) == 0)
        made++;
    if (rc == 0)
        FAIL("%d contexts were created without a nonzero return", made);
    if (made < 1)
        FAIL("not even one context could be created");
    /* The library is still correct after the failed create. */
    shmem_ctx_quiet(ctx[made - 1]);
    shmem_barrier_all();
    for (int i = 0; i < made; i++)
        shmem_ctx_destroy(ctx[i]);
    shmem_ctx_t one;
    if (shmem_ctx_create(SHMEM_CTX_PRIVATE, &one) != 0)
        FAIL("shmem_ctx_create after freeing %d contexts failed", made);
    shmem_ctx_destroy(one);
    shmem_barrier_all();
    printf("ctx_create exhaust: PE %d created %d\n", shmem_my_pe(), made);
}

/* PE 0 makes one invalid call; the job must end inside it. */
static void usage(const char *mode) {
    if (shmem_my_pe() == 0) {
        shmem_ctx_t ctx;
        if (shmem_ctx_create(0, &ctx) != 0)
            FAIL("shmem_ctx_create failed");
        if (!strcmp(mode, "destroy_default")) {
            shmem_ctx_destroy(ctx);
            shmem_ctx_destroy(SHMEM_CTX_DEFAULT);
        } else if (!strcmp(mode, "destroy_twice")) {
            shmem_ctx_destroy(ctx);
            shmem_ctx_destroy(ctx);
        } else if (!strcmp(mode, "quiet_destroyed")) {
            shmem_ctx_destroy(ctx);
            shmem_ctx_quiet(ctx);
        } else if (!strcmp(mode, "fence_destroyed")) {
            shmem_ctx_destroy(ctx);
            shmem_ctx_fence(ctx);
        } else if (!strcmp(mode, "quiet_garbage")) {
            static long not_a_context;
            shmem_ctx_destroy(ctx);
            shmem_ctx_quiet((shmem_ctx_t) (void *) &not_a_context);
        } else {
            fprintf(stderr, "ctx_create: unknown mode %s\n", mode);
            shmem_global_exit(2);
        }
        printf("ctx_create: PE 0 returned from %s\n", mode);
        fflush(stdout);
    }
    shmem_barrier_all();
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "ok";
    shmem_init();
    shmem_barrier_all();
    if (!strcmp(mode, "ok"))
        check_ok();
    else if (!strcmp(mode, "exhaust"))
        check_exhaust();
    else
        usage(mode);
    shmem_finalize();
    return 0;
}

/* Read the SHMEM_CTX_DEFAULT object itself, past the header's macro. */
#undef SHMEM_CTX_DEFAULT
static shmem_ctx_t default_object(void) {
    return SHMEM_CTX_DEFAULT;
}
