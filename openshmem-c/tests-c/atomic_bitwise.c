/* atomic_bitwise.c — non-ctx bitwise AMOs (OpenSHMEM 1.4
 * content/atomics_intro.tex, Table bitamotypes).
 *
 * BIT_TYPES, in table order: unsigned int, unsigned long, unsigned long
 * long, int32_t, int64_t, uint32_t, uint64_t. Context forms are slice 20.
 *
 * argv:
 *   (none) or "post" — non-fetch and/or/xor on every type, complete at
 *     quiet, plus fetch_xor (wired on both transports) with the pre-op
 *     return and the post-op word. Does not call fetch_and or fetch_or:
 *     on UCX those terminate the job with FetchBitwiseUnwired until
 *     slice 08a (#135).
 *   "fetch" — fetch_and, fetch_or, and fetch_xor on every type. The
 *     return is the pre-op value; the word is the post-op value.
 *     Libfabric only.
 *
 * Patterns, both widths, chosen so and, or, and xor of the same pair
 * differ, with the high bit set and an alternating byte pattern:
 *   round 1: pre 0xF0F0... operand 0xFF00...
 *     and 0xF000...  or 0xFFF0...  xor 0x0FF0...
 *   round 2: pre 0xA5A5... operand 0x0F0F...
 *     and 0x0505...  or 0xAFAF...  xor 0xAAAA...
 * A 32-bit op that is actually 64-bit spills into the 8 tail bytes
 * (0x5a). A 64-bit op that is actually 32-bit leaves the high half.
 *
 * What a value check after quiet does NOT prove: that quiet caused the
 * store. On UCX sm/cma a post often lands inside the call. The check
 * is the SHMEM lower bound (visible by the time quiet returns).
 *
 * BIT_TYPES rows are pinned by amo::tests::atomic_bitwise_c_covers_bitamotypes.
 * Exit 0 on success. On main this file does not link
 * (shmem_uint64_atomic_and is absent). Needs np >= 2.
 */
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define GUARD64 0xa5a5a5a5a5a5a5a5ull
#define TAIL_BYTE 0x5a

static int errors;
static int checks;

static void note(const char *what, uint64_t got, uint64_t want) {
    checks++;
    if (got != want) {
        fprintf(stderr,
                "atomic_bitwise: PE %d: %s: got 0x%llx want 0x%llx\n",
                shmem_my_pe(), what, (unsigned long long)got,
                (unsigned long long)want);
        errors++;
    }
}

static uint64_t mask_of(size_t n) {
    return n == 8 ? ~0ull : 0xffffffffull;
}

static void store_bits(void *p, uint64_t bits, size_t n) {
    memcpy(p, &bits, n);
}

static uint64_t load_bits(const void *p, size_t n) {
    uint64_t bits = 0;
    memcpy(&bits, p, n);
    return bits;
}

/* Keep the row format "X(<C type>, <TYPENAME>)", table order. */
#define BIT_TYPES(X) \
    X(unsigned int, uint) \
    X(unsigned long, ulong) \
    X(unsigned long long, ulonglong) \
    X(int32_t, int32) \
    X(int64_t, int64) \
    X(uint32_t, uint32) \
    X(uint64_t, uint64)

_Static_assert(sizeof(unsigned int) == 4, "unsigned int is 32-bit");
_Static_assert(sizeof(unsigned long) == 8, "unsigned long is 64-bit on LP64");
_Static_assert(sizeof(unsigned long long) == 8, "unsigned long long");
_Static_assert(sizeof(int32_t) == 4 && sizeof(uint32_t) == 4, "32-bit exact");
_Static_assert(sizeof(int64_t) == 8 && sizeof(uint64_t) == 8, "64-bit exact");

static void round_pair(int which, size_t n, uint64_t *pre, uint64_t *opnd,
                       uint64_t *and_r, uint64_t *or_r, uint64_t *xor_r) {
    uint64_t p, o, m = mask_of(n);
    if (which == 0) {
        p = n == 8 ? 0xF0F0F0F0F0F0F0F0ull : 0xF0F0F0F0ull;
        o = n == 8 ? 0xFF00FF00FF00FF00ull : 0xFF00FF00ull;
    } else {
        p = n == 8 ? 0xA5A5A5A5A5A5A5A5ull : 0xA5A5A5A5ull;
        o = n == 8 ? 0x0F0F0F0F0F0F0F0Full : 0x0F0F0F0Full;
    }
    *pre = p & m;
    *opnd = o & m;
    *and_r = (p & o) & m;
    *or_r = (p | o) & m;
    *xor_r = (p ^ o) & m;
}

#define POST_TEST(T, NAME) \
    static void post_##NAME(int me, int right) { \
        typedef struct { \
            uint64_t pre_guard; \
            T word; \
            unsigned char tail[8]; \
            uint64_t post_guard; \
        } Slot; \
        Slot *s; \
        T tv; \
        uint64_t pre, opnd, and_r, or_r, xor_r; \
        unsigned char remote_tail[8]; \
        int round, i; \
        const size_t n = sizeof(T); \
        _Static_assert(sizeof(T) == 4 || sizeof(T) == 8, #NAME); \
        s = shmem_malloc(sizeof *s); \
        if (s == NULL) { \
            fprintf(stderr, "atomic_bitwise: PE %d: malloc " #NAME "\n", me); \
            shmem_global_exit(1); \
        } \
        s->pre_guard = GUARD64; \
        s->post_guard = GUARD64; \
        memset(s->tail, TAIL_BYTE, sizeof s->tail); \
        store_bits(&s->word, 0, n); \
        shmem_barrier_all(); \
        for (round = 0; round < 2; round++) { \
            round_pair(round, n, &pre, &opnd, &and_r, &or_r, &xor_r); \
            if (and_r == or_r || and_r == xor_r || or_r == xor_r) { \
                fprintf(stderr, "atomic_bitwise: patterns collide\n"); \
                shmem_global_exit(1); \
            } \
            T seen; \
            store_bits(&tv, pre, n); \
            shmem_##NAME##_atomic_set(&s->word, tv, right); \
            store_bits(&tv, opnd, n); \
            shmem_##NAME##_atomic_and(&s->word, tv, right); \
            shmem_quiet(); \
            seen = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " and post", load_bits(&seen, n), and_r); \
            store_bits(&tv, pre, n); \
            shmem_##NAME##_atomic_set(&s->word, tv, right); \
            store_bits(&tv, opnd, n); \
            shmem_##NAME##_atomic_or(&s->word, tv, right); \
            shmem_quiet(); \
            seen = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " or post", load_bits(&seen, n), or_r); \
            store_bits(&tv, pre, n); \
            shmem_##NAME##_atomic_set(&s->word, tv, right); \
            store_bits(&tv, opnd, n); \
            shmem_##NAME##_atomic_xor(&s->word, tv, right); \
            shmem_quiet(); \
            seen = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " xor post", load_bits(&seen, n), xor_r); \
            store_bits(&tv, pre, n); \
            shmem_##NAME##_atomic_set(&s->word, tv, right); \
            store_bits(&tv, opnd, n); \
            seen = shmem_##NAME##_atomic_fetch_xor(&s->word, tv, right); \
            note(#NAME " fetch_xor pre", load_bits(&seen, n), pre); \
            seen = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " fetch_xor post", load_bits(&seen, n), xor_r); \
            shmem_getmem(remote_tail, s->tail, sizeof remote_tail, right); \
            for (i = 0; i < 8; i++) \
                note(#NAME " remote tail", remote_tail[i], TAIL_BYTE); \
        } \
        shmem_barrier_all(); \
        note(#NAME " local guard", s->pre_guard, GUARD64); \
        note(#NAME " local post guard", s->post_guard, GUARD64); \
        for (i = 0; i < 8; i++) \
            note(#NAME " local tail", s->tail[i], TAIL_BYTE); \
        shmem_free(s); \
    }

#define FETCH_TEST(T, NAME) \
    static void fetch_##NAME(int me, int right) { \
        typedef struct { \
            uint64_t pre_guard; \
            T word; \
            unsigned char tail[8]; \
            uint64_t post_guard; \
        } Slot; \
        Slot *s; \
        T tv, old, seen; \
        uint64_t pre, opnd, and_r, or_r, xor_r; \
        unsigned char remote_tail[8]; \
        int round, i; \
        const size_t n = sizeof(T); \
        _Static_assert(sizeof(T) == 4 || sizeof(T) == 8, #NAME); \
        s = shmem_malloc(sizeof *s); \
        if (s == NULL) { \
            fprintf(stderr, "atomic_bitwise: PE %d: malloc " #NAME "\n", me); \
            shmem_global_exit(1); \
        } \
        s->pre_guard = GUARD64; \
        s->post_guard = GUARD64; \
        memset(s->tail, TAIL_BYTE, sizeof s->tail); \
        store_bits(&s->word, 0, n); \
        shmem_barrier_all(); \
        for (round = 0; round < 2; round++) { \
            round_pair(round, n, &pre, &opnd, &and_r, &or_r, &xor_r); \
            if (and_r == or_r || and_r == xor_r || or_r == xor_r) { \
                fprintf(stderr, "atomic_bitwise: patterns collide\n"); \
                shmem_global_exit(1); \
            } \
            store_bits(&tv, pre, n); \
            shmem_##NAME##_atomic_set(&s->word, tv, right); \
            store_bits(&tv, opnd, n); \
            old = shmem_##NAME##_atomic_fetch_and(&s->word, tv, right); \
            note(#NAME " fetch_and pre", load_bits(&old, n), pre); \
            seen = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " fetch_and post", load_bits(&seen, n), and_r); \
            store_bits(&tv, pre, n); \
            shmem_##NAME##_atomic_set(&s->word, tv, right); \
            store_bits(&tv, opnd, n); \
            old = shmem_##NAME##_atomic_fetch_or(&s->word, tv, right); \
            note(#NAME " fetch_or pre", load_bits(&old, n), pre); \
            seen = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " fetch_or post", load_bits(&seen, n), or_r); \
            store_bits(&tv, pre, n); \
            shmem_##NAME##_atomic_set(&s->word, tv, right); \
            store_bits(&tv, opnd, n); \
            old = shmem_##NAME##_atomic_fetch_xor(&s->word, tv, right); \
            note(#NAME " fetch_xor pre", load_bits(&old, n), pre); \
            seen = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " fetch_xor post", load_bits(&seen, n), xor_r); \
            shmem_getmem(remote_tail, s->tail, sizeof remote_tail, right); \
            for (i = 0; i < 8; i++) \
                note(#NAME " remote tail", remote_tail[i], TAIL_BYTE); \
        } \
        shmem_barrier_all(); \
        note(#NAME " local guard", s->pre_guard, GUARD64); \
        for (i = 0; i < 8; i++) \
            note(#NAME " local tail", s->tail[i], TAIL_BYTE); \
        shmem_free(s); \
    }

BIT_TYPES(POST_TEST)
BIT_TYPES(FETCH_TEST)

int main(int argc, char **argv) {
    int fetch_mode = 0;
    int me, npes, right;

    if (argc > 1) {
        if (strcmp(argv[1], "fetch") == 0)
            fetch_mode = 1;
        else if (strcmp(argv[1], "post") != 0) {
            fprintf(stderr, "usage: atomic_bitwise [post|fetch]\n");
            return 2;
        }
    }
    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes < 2) {
        fprintf(stderr, "atomic_bitwise: need np >= 2\n");
        shmem_global_exit(1);
    }
    right = (me + 1) % npes;
    if (fetch_mode) {
#define RUN_FETCH(T, NAME) fetch_##NAME(me, right);
        BIT_TYPES(RUN_FETCH)
#undef RUN_FETCH
    } else {
#define RUN_POST(T, NAME) post_##NAME(me, right);
        BIT_TYPES(RUN_POST)
#undef RUN_POST
    }
    shmem_barrier_all();
    if (errors) {
        fprintf(stderr, "atomic_bitwise: PE %d: %d errors in %d checks\n",
                me, errors, checks);
        shmem_global_exit(1);
    }
    printf("atomic_bitwise: PE %d OK %s\n", me, fetch_mode ? "fetch" : "post");
    fflush(stdout);
    shmem_finalize();
    return 0;
}
