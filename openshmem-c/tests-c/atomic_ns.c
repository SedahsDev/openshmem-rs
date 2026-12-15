/* atomic_ns.c — non-ctx shmem_TYPENAME_atomic_* (OpenSHMEM 1.4
 * content/atomics_intro.tex, Tables stdamotypes and extamotypes).
 *
 * STD_TYPES (12): compare_swap, fetch_inc, inc, fetch_add, add, and also
 * fetch, set, swap (those three are the extended table, which includes
 * the standard types). EXT_ONLY (float, double): fetch, set, swap only.
 * Context forms are slice 20. Bitwise and/or/xor are slice 08.
 *
 * Values that a wrong width or a sign-extending cast gets wrong:
 *   32-bit: bit 31 set. set/add of that pattern must not touch the 4
 *           bytes after the word (a 64-bit op, or a sign-extended
 *           64-bit store of 0x80000001, writes them). fetch_add(1) of
 *           0xFFFFFFFF wraps to 0; a 64-bit add spills 1 into the tail.
 *   64-bit: bits above bit 31 set, so a 32-bit fetch returns a different
 *           value. fetch_add(1) of all-ones wraps to 0; a 32-bit add
 *           leaves the high half as 0xFFFFFFFF. compare_swap whose cond
 *           equals only the low 32 bits must not match.
 *   signed: a high-bit result compares < 0. unsigned: the same bits
 *           compare > 0. float/double: NaN payload and -0.0, by bits
 *           (a numeric cast canonicalizes the NaN and turns -0.0 into
 *           +0.0).
 *
 * What this does NOT prove: that quiet caused a non-fetching op to
 * become visible. Values after quiet prove the SHMEM lower bound. On
 * UCX sm/cma a post often lands inside the call.
 *
 * STD_TYPES / EXT_ONLY rows are pinned by
 * amo::tests::atomic_ns_c_covers_every_v14_row.
 * Exit 0 on success. On main this file does not link
 * (shmem_uint64_atomic_fetch_add is absent). Needs np >= 2.
 *
 * SHMEM_NO_DEPRECATION_WARNINGS is so the one shmem_int_fadd call
 * (the 1.3 name must keep its behaviour) survives -Werror. The new
 * names are not deprecated.
 */
#define SHMEM_NO_DEPRECATION_WARNINGS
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
                "atomic_ns: PE %d: %s: got 0x%llx want 0x%llx\n",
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

static float f32_bits(uint32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static double f64_bits(uint64_t b) {
    double f;
    memcpy(&f, &b, 8);
    return f;
}

static uint32_t f32_to_bits(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}

static uint64_t f64_to_bits(double f) {
    uint64_t b;
    memcpy(&b, &f, 8);
    return b;
}

/* Signed reading of a width-n bit pattern. Used instead of `got < 0`
 * so an unsigned T does not trip -Wtype-limits. */
static int bits_negative(uint64_t bits, size_t n) {
    if (n == 4)
        return (int32_t)(uint32_t)bits < 0;
    return (int64_t)bits < 0;
}

/* Keep the row format "X(<C type>, <TYPENAME>, <1 if signed>)". */
#define STD_TYPES(X) \
    X(int, int, 1) \
    X(long, long, 1) \
    X(long long, longlong, 1) \
    X(unsigned int, uint, 0) \
    X(unsigned long, ulong, 0) \
    X(unsigned long long, ulonglong, 0) \
    X(int32_t, int32, 1) \
    X(int64_t, int64, 1) \
    X(uint32_t, uint32, 0) \
    X(uint64_t, uint64, 0) \
    X(size_t, size, 0) \
    X(ptrdiff_t, ptrdiff, 1)

#define EXT_ONLY(X) \
    X(float, float) \
    X(double, double)

_Static_assert(sizeof(int) == 4, "int is 32-bit");
_Static_assert(sizeof(unsigned int) == 4, "unsigned int is 32-bit");
_Static_assert(sizeof(long) == 8, "long is 64-bit on LP64");
_Static_assert(sizeof(unsigned long) == 8, "unsigned long is 64-bit on LP64");
_Static_assert(sizeof(long long) == 8, "long long");
_Static_assert(sizeof(unsigned long long) == 8, "unsigned long long");
_Static_assert(sizeof(int32_t) == 4 && sizeof(uint32_t) == 4, "32-bit exact");
_Static_assert(sizeof(int64_t) == 8 && sizeof(uint64_t) == 8, "64-bit exact");
_Static_assert(sizeof(size_t) == 8, "LP64 size_t");
_Static_assert(sizeof(ptrdiff_t) == 8, "LP64 ptrdiff_t");
_Static_assert(sizeof(float) == 4 && sizeof(double) == 8, "fp widths");

#define INTEGER_TEST(T, NAME, IS_SIGNED) \
    static void test_##NAME(int me, int right) { \
        typedef struct { \
            uint64_t pre; \
            T word; \
            unsigned char tail[8]; \
            uint64_t post; \
            T self_word; \
        } Slot; \
        const size_t n = sizeof(T); \
        const uint64_t m = mask_of(n); \
        Slot *s; \
        T got, old, tv; \
        uint64_t cur, hi, all_ones, spill; \
        unsigned char remote_tail[8]; \
        int i; \
        _Static_assert(sizeof(T) == 4 || sizeof(T) == 8, #NAME); \
        s = shmem_malloc(sizeof *s); \
        if (s == NULL) { \
            fprintf(stderr, "atomic_ns: PE %d: malloc " #NAME "\n", me); \
            shmem_global_exit(1); \
        } \
        s->pre = GUARD64; \
        s->post = GUARD64; \
        memset(s->tail, TAIL_BYTE, sizeof s->tail); \
        /* 64-bit init has bits above bit 31. A 32-bit fetch returns \
         * only the low half. 32-bit init has bit 31 set. */ \
        hi = (n == 8) ? 0x00000001fffffff0ull : 0x80000001ull; \
        store_bits(&s->word, hi, n); \
        shmem_barrier_all(); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " fetch hi", load_bits(&got, n), hi); \
        /* set a different high-bit pattern, then swap it away. \
         * tv is filled by memcpy so a 32-bit T is not a strict-aliasing \
         * cast of the uint64_t. */ \
        spill = (n == 8) ? 0x0000000200000001ull : 0x7ffffff0ull; \
        store_bits(&tv, spill, n); \
        shmem_##NAME##_atomic_set(&s->word, tv, right); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " after set", load_bits(&got, n), spill & m); \
        store_bits(&tv, hi, n); \
        old = shmem_##NAME##_atomic_swap(&s->word, tv, right); \
        note(#NAME " swap old", load_bits(&old, n), spill & m); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " after swap", load_bits(&got, n), hi); \
        /* fetch_add that wraps the low 32 of a 64-bit word, or wraps \
         * a 32-bit word. 64-bit: 0x1FFFFFFF0 + 0x20 = 0x200000010. \
         * A 32-bit add leaves the high half and yields 0x100000010. \
         * 32-bit: 0x80000001 + 0x7fffffff = 0. A 64-bit add spills. */ \
        if (n == 8) { \
            cur = 0x00000001fffffff0ull; \
            store_bits(&tv, cur, n); \
            shmem_##NAME##_atomic_set(&s->word, tv, right); \
            old = shmem_##NAME##_atomic_fetch_add(&s->word, (T)0x20, right); \
            note(#NAME " fadd old (width)", load_bits(&old, n), cur); \
            got = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " fadd width", load_bits(&got, n), 0x0000000200000010ull); \
            /* cond equal to the low 32 only must not match. */ \
            old = shmem_##NAME##_atomic_compare_swap(&s->word, (T)0x00000010, \
                                                     (T)1, right); \
            note(#NAME " cswap low-only old", load_bits(&old, n), \
                 0x0000000200000010ull); \
            got = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " cswap low-only kept", load_bits(&got, n), \
                 0x0000000200000010ull); \
        } else { \
            cur = 0x80000001ull; \
            store_bits(&tv, cur, n); \
            shmem_##NAME##_atomic_set(&s->word, tv, right); \
            old = shmem_##NAME##_atomic_fetch_add(&s->word, (T)0x7fffffff, right); \
            note(#NAME " fadd old (wrap)", load_bits(&old, n), cur); \
            got = shmem_##NAME##_atomic_fetch(&s->word, right); \
            note(#NAME " fadd wrap", load_bits(&got, n), 0); \
        } \
        /* all-ones + 1 wraps to 0 at this width. */ \
        all_ones = m; \
        store_bits(&tv, all_ones, n); \
        shmem_##NAME##_atomic_set(&s->word, tv, right); \
        old = shmem_##NAME##_atomic_fetch_add(&s->word, (T)1, right); \
        note(#NAME " fadd ones old", load_bits(&old, n), all_ones); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " fadd ones wrap", load_bits(&got, n), 0); \
        /* non-fetching add and inc complete at quiet. */ \
        shmem_##NAME##_atomic_add(&s->word, (T)5, right); \
        shmem_quiet(); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " after add", load_bits(&got, n), 5); \
        old = shmem_##NAME##_atomic_fetch_inc(&s->word, right); \
        note(#NAME " finc old", load_bits(&old, n), 5); \
        shmem_##NAME##_atomic_inc(&s->word, right); \
        shmem_quiet(); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " after inc", load_bits(&got, n), 7); \
        /* failed cswap, then a success that plants the sign bit. */ \
        old = shmem_##NAME##_atomic_compare_swap(&s->word, (T)1, (T)99, right); \
        note(#NAME " cswap fail old", load_bits(&old, n), 7); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " cswap fail kept", load_bits(&got, n), 7); \
        cur = (n == 8) ? 0x8000000000000001ull : 0x80000000ull; \
        store_bits(&tv, cur, n); \
        old = shmem_##NAME##_atomic_compare_swap(&s->word, (T)7, tv, right); \
        note(#NAME " cswap ok old", load_bits(&old, n), 7); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " cswap ok", load_bits(&got, n), cur); \
        checks++; \
        if ((IS_SIGNED) && !bits_negative(load_bits(&got, n), n)) { \
            fprintf(stderr, "atomic_ns: PE %d: " #NAME \
                    " high-bit result was not negative\n", me); \
            errors++; \
        } \
        if (!(IS_SIGNED) && !(got > (T)0)) { \
            fprintf(stderr, "atomic_ns: PE %d: " #NAME \
                    " high-bit result compared <= 0 as unsigned\n", me); \
            errors++; \
        } \
        /* self path: set+fetch on this PE's own endpoint, not a CPU RMW. */ \
        shmem_##NAME##_atomic_set(&s->self_word, (T)0x11, me); \
        got = shmem_##NAME##_atomic_fetch(&s->self_word, me); \
        note(#NAME " self fetch", load_bits(&got, n), 0x11); \
        old = shmem_##NAME##_atomic_fetch_add(&s->self_word, (T)1, me); \
        note(#NAME " self fadd old", load_bits(&old, n), 0x11); \
        /* tail/pre/post: a too-wide op on the 32-bit word writes them. \
         * Read them back from the PE we targeted. */ \
        shmem_quiet(); \
        shmem_getmem(remote_tail, s->tail, sizeof remote_tail, right); \
        for (i = 0; i < 8; i++) { \
            checks++; \
            if (remote_tail[i] != TAIL_BYTE) { \
                fprintf(stderr, "atomic_ns: PE %d: " #NAME \
                        " tail[%d]=0x%02x (width spilled)\n", \
                        me, i, remote_tail[i]); \
                errors++; \
                break; \
            } \
        } \
        { \
            uint64_t pre = 0, post = 0; \
            shmem_getmem(&pre, &s->pre, sizeof pre, right); \
            shmem_getmem(&post, &s->post, sizeof post, right); \
            note(#NAME " pre guard", pre, GUARD64); \
            note(#NAME " post guard", post, GUARD64); \
        } \
        shmem_barrier_all(); \
        shmem_free(s); \
    }

STD_TYPES(INTEGER_TEST)

#define FLOAT_TEST(T, NAME, FROM, TO, NAN_BITS, NEG0_BITS) \
    static void test_##NAME(int me, int right) { \
        typedef struct { \
            uint64_t pre; \
            T word; \
            unsigned char tail[8]; \
            uint64_t post; \
            T self_word; \
        } Slot; \
        Slot *s; \
        T got, old, nanv, neg0; \
        unsigned char remote_tail[8]; \
        int i; \
        s = shmem_malloc(sizeof *s); \
        if (s == NULL) { \
            fprintf(stderr, "atomic_ns: PE %d: malloc " #NAME "\n", me); \
            shmem_global_exit(1); \
        } \
        s->pre = GUARD64; \
        s->post = GUARD64; \
        memset(s->tail, TAIL_BYTE, sizeof s->tail); \
        nanv = FROM(NAN_BITS); \
        neg0 = FROM(NEG0_BITS); \
        s->word = FROM(0x3f800000u); \
        s->self_word = neg0; \
        shmem_barrier_all(); \
        shmem_##NAME##_atomic_set(&s->word, nanv, right); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " nan fetch", (uint64_t)TO(got), (uint64_t)NAN_BITS); \
        old = shmem_##NAME##_atomic_swap(&s->word, neg0, right); \
        note(#NAME " swap old nan", (uint64_t)TO(old), (uint64_t)NAN_BITS); \
        got = shmem_##NAME##_atomic_fetch(&s->word, right); \
        note(#NAME " neg0 fetch", (uint64_t)TO(got), (uint64_t)NEG0_BITS); \
        /* -0.0 compares equal to +0.0; the bit check above is the one \
         * that fails a numeric cast. */ \
        got = shmem_##NAME##_atomic_fetch(&s->self_word, me); \
        note(#NAME " self neg0", (uint64_t)TO(got), (uint64_t)NEG0_BITS); \
        shmem_getmem(remote_tail, s->tail, sizeof remote_tail, right); \
        for (i = 0; i < 8; i++) { \
            checks++; \
            if (remote_tail[i] != TAIL_BYTE) { \
                fprintf(stderr, "atomic_ns: PE %d: " #NAME \
                        " tail[%d]=0x%02x (width spilled)\n", \
                        me, i, remote_tail[i]); \
                errors++; \
                break; \
            } \
        } \
        shmem_barrier_all(); \
        shmem_free(s); \
    }

FLOAT_TEST(float, float, f32_bits, f32_to_bits, 0x7fc0beefu, 0x80000000u)
FLOAT_TEST(double, double, f64_bits, f64_to_bits, 0x7ff8deadbeef1234ull, \
           0x8000000000000000ull)

/* C11 generic arms that do not alias another listed type on LP64. */
static void test_generics(int me, int right) {
    int *gi;
    unsigned int *gu;
    unsigned long *gl;
    float *gf;
    int old;
    unsigned int uold;
    unsigned long lgot;
    float fg;
    gi = shmem_malloc(sizeof *gi);
    gu = shmem_malloc(sizeof *gu);
    gl = shmem_malloc(sizeof *gl);
    gf = shmem_malloc(sizeof *gf);
    if (!gi || !gu || !gl || !gf) {
        fprintf(stderr, "atomic_ns: PE %d: generic malloc\n", me);
        shmem_global_exit(1);
    }
    *gi = 41;
    *gu = 0xffffffffu;
    *gl = 0x00000001fffffff0ul;
    *gf = 0.0f;
    shmem_barrier_all();
    old = shmem_atomic_fetch_add(gi, 7, right);
    note("generic int fadd old", (uint64_t)old, 41);
    note("generic int fadd", (uint64_t)shmem_atomic_fetch(gi, right), 48);
    uold = shmem_atomic_fetch_add(gu, 1u, right);
    note("generic uint fadd old", (uint64_t)uold, 0xffffffffu);
    note("generic uint wrap", (uint64_t)shmem_atomic_fetch(gu, right), 0);
    lgot = shmem_atomic_fetch(gl, right);
    note("generic ulong hi", (uint64_t)lgot, 0x00000001fffffff0ull);
    shmem_atomic_set(gf, f32_bits(0x7fc0beefu), right);
    fg = shmem_atomic_fetch(gf, right);
    note("generic float nan", (uint64_t)f32_to_bits(fg), 0x7fc0beefu);
    shmem_barrier_all();
    shmem_free(gi);
    shmem_free(gu);
    shmem_free(gl);
    shmem_free(gf);
}

/* 1.3 name, 1.3 type set: shmem_int_fadd still adds and returns the
 * prior value. The new name sees the same word. */
static void test_legacy_fadd(int me, int right) {
    int *w;
    int prev, now;
    w = shmem_malloc(sizeof *w);
    if (w == NULL) {
        fprintf(stderr, "atomic_ns: PE %d: legacy malloc\n", me);
        shmem_global_exit(1);
    }
    *w = 41;
    shmem_barrier_all();
    prev = shmem_int_fadd(w, 7, right);
    note("legacy fadd old", (uint64_t)prev, 41);
    now = shmem_int_atomic_fetch(w, right);
    note("legacy fadd seen by atomic_fetch", (uint64_t)now, 48);
    shmem_int_add(w, 2, right);
    shmem_quiet();
    now = shmem_int_fetch(w, right);
    note("legacy add seen by legacy fetch", (uint64_t)now, 50);
    shmem_barrier_all();
    shmem_free(w);
}

int main(void) {
    int me, npes, right;

    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes < 2) {
        fprintf(stderr, "atomic_ns: need np >= 2 (got %d)\n", npes);
        shmem_global_exit(1);
    }
    right = (me + 1) % npes;

#define RUN(T, NAME, IS_SIGNED) test_##NAME(me, right);
    STD_TYPES(RUN)
#undef RUN
#define RUNF(T, NAME) test_##NAME(me, right);
    EXT_ONLY(RUNF)
#undef RUNF
    test_generics(me, right);
    test_legacy_fadd(me, right);

    if (errors) {
        fprintf(stderr, "atomic_ns: PE %d: %d of %d checks failed\n", me, errors,
                checks);
        shmem_global_exit(1);
    }
    printf("atomic_ns: PE %d OK (%d checks)\n", me, checks);
    shmem_finalize();
    return 0;
}
