/* ctx_amo.c — context AMOs, shmem_ctx_TYPENAME_atomic_* (OpenSHMEM 1.4
 * content/atomics_intro.tex, Tables stdamotypes, extamotypes and
 * bitamotypes; #147, slice 20 of #126). Run by tools/dvm_smoke.sh.
 *
 * Usage: ctx_amo <mode> [strict]
 *
 *   types    np >= 2, every PE: every standard and extended context AMO
 *            on every type of both tables (STD_TYPES, EXT_ONLY), then the
 *            C11 context-arity generics, on four contexts in turn:
 *            SHMEM_CTX_DEFAULT and contexts created with options 0,
 *            SHMEM_CTX_PRIVATE and SHMEM_CTX_SERIALIZED. Each PE targets
 *            its right neighbour, and itself for the self path (a context
 *            endpoint to the PE's own default worker or endpoint).
 *            Non-fetching ops are completed with shmem_ctx_quiet(ctx).
 *            Values that a wrong width or a sign-extending cast gets wrong
 *            (as tests-c/atomic_ns.c): 32-bit words have bit 31 set and an
 *            8-byte tail a 64-bit op would overwrite; 64-bit words have
 *            bits above bit 31, so a 32-bit op returns or leaves a
 *            different value; fetch_add(1) of all-ones wraps to 0;
 *            compare_swap whose cond matches only the low half must fail;
 *            a high-bit result reads < 0 signed and > 0 unsigned; float
 *            and double carry a NaN payload and -0.0 by bits.
 *            Prints "ctx_amo types: PE <n> OK".
 *   bitwise  the bitwise table (BIT_TYPES) on the same four contexts:
 *            and/or/xor (completed by shmem_ctx_quiet) and fetch_and /
 *            fetch_or / fetch_xor (the pre-op value returned, the post-op
 *            value fetched), two rounds of patterns chosen so and, or and
 *            xor of the same pair all differ (as atomic_bitwise.c), on the
 *            right neighbour and on the PE itself. Prints
 *            "ctx_amo bitwise: PE <n> OK".
 *   scope    np >= 2: the completion scope of a non-fetching context AMO
 *            (shmem_quiet.tex: shmem_ctx_quiet completes the operations
 *            "issued by the calling PE on the given context").
 *            PE 0 creates context A; shmem_ctx_uint64_atomic_fetch_add on
 *            A to the last PE must return the old value (this also
 *            connects A while every PE still progresses). After a barrier
 *            the last PE makes no library call for STALL_S seconds. PE 0
 *            then issues shmem_ctx_uint64_atomic_add on A to it, and times
 *            shmem_quiet() (the default context) and shmem_ctx_quiet(A).
 *            Asserted in every run: shmem_quiet() returns in under FAST_S
 *            (it did not wait for A's AMO), and after shmem_ctx_quiet(A)
 *            a default-context fetch sees the add. With "strict" (the
 *            discriminating rows: UCX_TLS=tcp,self, or libfabric
 *            tcp;ofi_rxm with manual progress), also: the add returned in
 *            under FAST_S; shmem_ctx_quiet(A) took at least FAST_S (the
 *            add was still outstanding after shmem_quiet() returned); and
 *            the stalled PE, reading its word before its first library
 *            call after the stall, still sees the value before the add,
 *            at a time after PE 0's shmem_quiet() had returned (one host:
 *            CLOCK_MONOTONIC is shared by the PEs). Strict fails, rather
 *            than passing vacuously, when the add executes without the
 *            stalled PE's progress (shmem_ctx_quiet(A) then returns fast).
 *            The rows pin UCX_TLS=tcp,self and tcp;ofi_rxm, where the AMO
 *            travels as a message that only the target's progress
 *            executes. A context add issued on the default context instead
 *            fails both modes: shmem_quiet() then waits out the stall.
 *            Prints "ctx_amo scope: PE <n> OK".
 *
 * Usage modes (PE 0 makes the one bad call, every other PE waits in
 * shmem_barrier_all; the call must terminate the job, so PE 0 never prints
 * its "returned" line). Same handle rules, and the same messages, as
 * shmem_ctx_quiet (tools/ctx_usage_check.sh):
 *   amo_destroyed   shmem_ctx_uint64_atomic_add on a destroyed context
 *   fetch_garbage   shmem_ctx_int_atomic_fetch on a value no create returned
 *
 * STD_TYPES / EXT_ONLY / BIT_TYPES are pinned to the library's tables by
 * amo::ctx::tests::c_test_covers_every_row_and_op. Exit 0 on success. On
 * main this file does not link (shmem_ctx_uint64_atomic_fetch_add is
 * absent). */
#define _POSIX_C_SOURCE 200809L
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define GUARD64 0xa5a5a5a5a5a5a5a5ull
#define TAIL_BYTE 0x5a

#define STALL_S 3.0
#define FAST_S 1.0
#define WINDOW_S 0.3

static int errors;
static int checks;
/* Which context the current pass runs on, for the error lines. */
static const char *ctx_label = "-";

static void note(const char *what, uint64_t got, uint64_t want) {
    checks++;
    if (got != want) {
        fprintf(stderr, "ctx_amo: PE %d: [%s] %s: got 0x%llx want 0x%llx\n",
                shmem_my_pe(), ctx_label, what, (unsigned long long)got,
                (unsigned long long)want);
        errors++;
    }
}

static void expect(int ok, const char *what) {
    checks++;
    if (!ok) {
        fprintf(stderr, "ctx_amo: PE %d: [%s] %s\n", shmem_my_pe(), ctx_label, what);
        errors++;
    }
}

#define FAIL(...)                                                      \
    do {                                                               \
        fprintf(stderr, "ctx_amo: PE %d: ", shmem_my_pe());            \
        fprintf(stderr, __VA_ARGS__);                                  \
        fprintf(stderr, "\n");                                         \
        shmem_global_exit(1);                                          \
    } while (0)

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

/* Signed reading of a width-n bit pattern (no -Wtype-limits on unsigned T). */
static int bits_negative(uint64_t bits, size_t n) {
    if (n == 4)
        return (int32_t)(uint32_t)bits < 0;
    return (int64_t)bits < 0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void sleep_s(double seconds) {
    struct timespec ts;
    ts.tv_sec = (time_t)seconds;
    ts.tv_nsec = (long)((seconds - (double)ts.tv_sec) * 1e9);
    while (nanosleep(&ts, &ts) != 0) {
    }
}

/* Keep the row formats: "X(<C type>, <TYPENAME>, <1 if signed>)" for
 * STD_TYPES, "X(<C type>, <TYPENAME>)" for EXT_ONLY and BIT_TYPES; table
 * order. */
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

#define BIT_TYPES(X) \
    X(unsigned int, uint) \
    X(unsigned long, ulong) \
    X(unsigned long long, ulonglong) \
    X(int32_t, int32) \
    X(int64_t, int64) \
    X(uint32_t, uint32) \
    X(uint64_t, uint64)

_Static_assert(sizeof(int) == 4 && sizeof(unsigned int) == 4, "int is 32-bit");
_Static_assert(sizeof(long) == 8 && sizeof(unsigned long) == 8, "LP64 long");
_Static_assert(sizeof(long long) == 8 && sizeof(unsigned long long) == 8, "long long");
_Static_assert(sizeof(int32_t) == 4 && sizeof(uint32_t) == 4, "32-bit exact");
_Static_assert(sizeof(int64_t) == 8 && sizeof(uint64_t) == 8, "64-bit exact");
_Static_assert(sizeof(size_t) == 8 && sizeof(ptrdiff_t) == 8, "LP64 size_t/ptrdiff_t");
_Static_assert(sizeof(float) == 4 && sizeof(double) == 8, "fp widths");

/* Remote tail / guard check after a type's ops: a too-wide op on the
 * 32-bit word writes the tail; nothing may touch the guards. */
static void check_slot_edges(const char *name, const void *tail, const uint64_t *pre,
                             const uint64_t *post, int right) {
    unsigned char remote_tail[8];
    uint64_t g = 0;
    int i;
    shmem_getmem(remote_tail, tail, sizeof remote_tail, right);
    for (i = 0; i < 8; i++) {
        checks++;
        if (remote_tail[i] != TAIL_BYTE) {
            fprintf(stderr, "ctx_amo: PE %d: [%s] %s tail[%d]=0x%02x (width spilled)\n",
                    shmem_my_pe(), ctx_label, name, i, remote_tail[i]);
            errors++;
            break;
        }
    }
    shmem_getmem(&g, pre, sizeof g, right);
    note("pre guard", g, GUARD64);
    shmem_getmem(&g, post, sizeof g, right);
    note("post guard", g, GUARD64);
}

#define SLOT(T)                \
    struct {                   \
        uint64_t pre;          \
        T word;                \
        unsigned char tail[8]; \
        uint64_t post;         \
        T self_word;           \
    }

#define INTEGER_TEST(T, NAME, IS_SIGNED) \
    static void std_##NAME(shmem_ctx_t ctx, int me, int right) { \
        typedef SLOT(T) Slot; \
        const size_t n = sizeof(T); \
        const uint64_t m = mask_of(n); \
        Slot *s; \
        T got, old, tv; \
        uint64_t cur, hi, spill; \
        _Static_assert(sizeof(T) == 4 || sizeof(T) == 8, #NAME); \
        s = shmem_malloc(sizeof *s); \
        if (s == NULL) \
            FAIL("malloc " #NAME); \
        s->pre = GUARD64; \
        s->post = GUARD64; \
        memset(s->tail, TAIL_BYTE, sizeof s->tail); \
        hi = (n == 8) ? 0x00000001fffffff0ull : 0x80000001ull; \
        store_bits(&s->word, hi, n); \
        store_bits(&s->self_word, 0, n); \
        shmem_barrier_all(); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " fetch hi", load_bits(&got, n), hi); \
        spill = (n == 8) ? 0x0000000200000001ull : 0x7ffffff0ull; \
        store_bits(&tv, spill, n); \
        shmem_ctx_##NAME##_atomic_set(ctx, &s->word, tv, right); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " after set", load_bits(&got, n), spill & m); \
        store_bits(&tv, hi, n); \
        old = shmem_ctx_##NAME##_atomic_swap(ctx, &s->word, tv, right); \
        note(#NAME " swap old", load_bits(&old, n), spill & m); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " after swap", load_bits(&got, n), hi); \
        /* 64-bit: 0x1FFFFFFF0 + 0x20 = 0x200000010 (a 32-bit add leaves \
         * the high half: 0x100000010). 32-bit: 0x80000001 + 0x7fffffff \
         * wraps to 0 (a 64-bit add spills into the tail). */ \
        if (n == 8) { \
            cur = 0x00000001fffffff0ull; \
            store_bits(&tv, cur, n); \
            shmem_ctx_##NAME##_atomic_set(ctx, &s->word, tv, right); \
            old = shmem_ctx_##NAME##_atomic_fetch_add(ctx, &s->word, (T)0x20, right); \
            note(#NAME " fetch_add old (width)", load_bits(&old, n), cur); \
            got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
            note(#NAME " fetch_add width", load_bits(&got, n), 0x0000000200000010ull); \
            old = shmem_ctx_##NAME##_atomic_compare_swap(ctx, &s->word, (T)0x00000010, \
                                                         (T)1, right); \
            note(#NAME " compare_swap low-only old", load_bits(&old, n), \
                 0x0000000200000010ull); \
            got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
            note(#NAME " compare_swap low-only kept", load_bits(&got, n), \
                 0x0000000200000010ull); \
        } else { \
            cur = 0x80000001ull; \
            store_bits(&tv, cur, n); \
            shmem_ctx_##NAME##_atomic_set(ctx, &s->word, tv, right); \
            old = shmem_ctx_##NAME##_atomic_fetch_add(ctx, &s->word, (T)0x7fffffff, right); \
            note(#NAME " fetch_add old (wrap)", load_bits(&old, n), cur); \
            got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
            note(#NAME " fetch_add wrap", load_bits(&got, n), 0); \
        } \
        store_bits(&tv, m, n); \
        shmem_ctx_##NAME##_atomic_set(ctx, &s->word, tv, right); \
        old = shmem_ctx_##NAME##_atomic_fetch_add(ctx, &s->word, (T)1, right); \
        note(#NAME " fetch_add ones old", load_bits(&old, n), m); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " fetch_add ones wrap", load_bits(&got, n), 0); \
        /* Non-fetching add and inc: complete at shmem_ctx_quiet(ctx). */ \
        shmem_ctx_##NAME##_atomic_add(ctx, &s->word, (T)5, right); \
        shmem_ctx_quiet(ctx); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " add, ctx_quiet", load_bits(&got, n), 5); \
        old = shmem_ctx_##NAME##_atomic_fetch_inc(ctx, &s->word, right); \
        note(#NAME " fetch_inc old", load_bits(&old, n), 5); \
        shmem_ctx_##NAME##_atomic_inc(ctx, &s->word, right); \
        shmem_ctx_quiet(ctx); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " inc, ctx_quiet", load_bits(&got, n), 7); \
        /* A failed compare_swap, then a success that plants the high bit. */ \
        old = shmem_ctx_##NAME##_atomic_compare_swap(ctx, &s->word, (T)1, (T)99, right); \
        note(#NAME " compare_swap fail old", load_bits(&old, n), 7); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " compare_swap fail kept", load_bits(&got, n), 7); \
        cur = (n == 8) ? 0x8000000000000001ull : 0x80000000ull; \
        store_bits(&tv, cur, n); \
        old = shmem_ctx_##NAME##_atomic_compare_swap(ctx, &s->word, (T)7, tv, right); \
        note(#NAME " compare_swap ok old", load_bits(&old, n), 7); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " compare_swap ok", load_bits(&got, n), cur); \
        if (IS_SIGNED) \
            expect(bits_negative(load_bits(&got, n), n), \
                   #NAME " high-bit result was not negative"); \
        else \
            expect(got > (T)0, #NAME " high-bit result compared <= 0 as unsigned"); \
        /* Self path: this PE's own word through the context. */ \
        shmem_ctx_##NAME##_atomic_set(ctx, &s->self_word, (T)0x11, me); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->self_word, me); \
        note(#NAME " self fetch", load_bits(&got, n), 0x11); \
        old = shmem_ctx_##NAME##_atomic_fetch_add(ctx, &s->self_word, (T)1, me); \
        note(#NAME " self fetch_add old", load_bits(&old, n), 0x11); \
        shmem_ctx_##NAME##_atomic_add(ctx, &s->self_word, (T)2, me); \
        shmem_ctx_##NAME##_atomic_inc(ctx, &s->self_word, me); \
        shmem_ctx_quiet(ctx); \
        old = shmem_ctx_##NAME##_atomic_fetch_inc(ctx, &s->self_word, me); \
        note(#NAME " self add+inc, ctx_quiet", load_bits(&old, n), 0x15); \
        old = shmem_ctx_##NAME##_atomic_compare_swap(ctx, &s->self_word, (T)0x16, (T)0x21, me); \
        note(#NAME " self compare_swap old", load_bits(&old, n), 0x16); \
        old = shmem_ctx_##NAME##_atomic_swap(ctx, &s->self_word, (T)0x31, me); \
        note(#NAME " self swap old", load_bits(&old, n), 0x21); \
        check_slot_edges(#NAME, s->tail, &s->pre, &s->post, right); \
        shmem_barrier_all(); \
        note(#NAME " self word (local load)", load_bits(&s->self_word, n), 0x31); \
        shmem_free(s); \
    }

STD_TYPES(INTEGER_TEST)

#define FLOAT_TEST(T, NAME, FROM, TO, NAN_BITS, NEG0_BITS) \
    static void ext_##NAME(shmem_ctx_t ctx, int me, int right) { \
        typedef SLOT(T) Slot; \
        Slot *s; \
        T got, old, nanv, neg0; \
        s = shmem_malloc(sizeof *s); \
        if (s == NULL) \
            FAIL("malloc " #NAME); \
        s->pre = GUARD64; \
        s->post = GUARD64; \
        memset(s->tail, TAIL_BYTE, sizeof s->tail); \
        nanv = FROM(NAN_BITS); \
        neg0 = FROM(NEG0_BITS); \
        s->word = (T)1; \
        s->self_word = (T)2; \
        shmem_barrier_all(); \
        shmem_ctx_##NAME##_atomic_set(ctx, &s->word, nanv, right); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " NaN payload fetch", (uint64_t)TO(got), (uint64_t)NAN_BITS); \
        old = shmem_ctx_##NAME##_atomic_swap(ctx, &s->word, neg0, right); \
        note(#NAME " swap old NaN", (uint64_t)TO(old), (uint64_t)NAN_BITS); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->word, right); \
        note(#NAME " -0.0 fetch", (uint64_t)TO(got), (uint64_t)NEG0_BITS); \
        old = shmem_ctx_##NAME##_atomic_swap(ctx, &s->self_word, neg0, me); \
        note(#NAME " self swap old", (uint64_t)TO(old), (uint64_t)TO((T)2)); \
        shmem_ctx_##NAME##_atomic_set(ctx, &s->self_word, nanv, me); \
        got = shmem_ctx_##NAME##_atomic_fetch(ctx, &s->self_word, me); \
        note(#NAME " self NaN fetch", (uint64_t)TO(got), (uint64_t)NAN_BITS); \
        check_slot_edges(#NAME, s->tail, &s->pre, &s->post, right); \
        shmem_barrier_all(); \
        shmem_free(s); \
    }

FLOAT_TEST(float, float, f32_bits, f32_to_bits, 0x7fc0beefu, 0x80000000u)
FLOAT_TEST(double, double, f64_bits, f64_to_bits, 0x7ff8deadbeef1234ull, 0x8000000000000000ull)

/* Two rounds of patterns at the type's width. and, or and xor of the same
 * pair differ; the high bit is set; bytes alternate. */
static void round_pair(int which, size_t n, uint64_t *pre, uint64_t *opnd, uint64_t *and_r,
                       uint64_t *or_r, uint64_t *xor_r) {
    uint64_t p, o, m = mask_of(n);
    if (which == 0) {
        p = 0xF0F0F0F0F0F0F0F0ull;
        o = 0xFF00FF00FF00FF00ull;
    } else {
        p = 0xA5A5A5A5A5A5A5A5ull;
        o = 0x0F0F0F0F0F0F0F0Full;
    }
    *pre = p & m;
    *opnd = o & m;
    *and_r = (p & o) & m;
    *or_r = (p | o) & m;
    *xor_r = (p ^ o) & m;
}

#define BIT_TEST(T, NAME) \
    static void bit_##NAME(shmem_ctx_t ctx, int me, int right) { \
        typedef SLOT(T) Slot; \
        const size_t n = sizeof(T); \
        Slot *s; \
        T tv, pv, old, seen; \
        uint64_t pre, opnd, and_r, or_r, xor_r; \
        int round, who; \
        _Static_assert(sizeof(T) == 4 || sizeof(T) == 8, #NAME); \
        s = shmem_malloc(sizeof *s); \
        if (s == NULL) \
            FAIL("malloc " #NAME); \
        s->pre = GUARD64; \
        s->post = GUARD64; \
        memset(s->tail, TAIL_BYTE, sizeof s->tail); \
        store_bits(&s->word, 0, n); \
        store_bits(&s->self_word, 0, n); \
        shmem_barrier_all(); \
        for (round = 0; round < 2; round++) { \
            round_pair(round, n, &pre, &opnd, &and_r, &or_r, &xor_r); \
            if (and_r == or_r || and_r == xor_r || or_r == xor_r) \
                FAIL("bit patterns collide"); \
            store_bits(&pv, pre, n); \
            store_bits(&tv, opnd, n); \
            for (who = 0; who < 2; who++) { \
                int pe = who == 0 ? right : me; \
                T *w = who == 0 ? &s->word : &s->self_word; \
                shmem_ctx_##NAME##_atomic_set(ctx, w, pv, pe); \
                shmem_ctx_##NAME##_atomic_and(ctx, w, tv, pe); \
                shmem_ctx_quiet(ctx); \
                seen = shmem_ctx_##NAME##_atomic_fetch(ctx, w, pe); \
                note(#NAME " and, ctx_quiet", load_bits(&seen, n), and_r); \
                shmem_ctx_##NAME##_atomic_set(ctx, w, pv, pe); \
                shmem_ctx_##NAME##_atomic_or(ctx, w, tv, pe); \
                shmem_ctx_quiet(ctx); \
                seen = shmem_ctx_##NAME##_atomic_fetch(ctx, w, pe); \
                note(#NAME " or, ctx_quiet", load_bits(&seen, n), or_r); \
                shmem_ctx_##NAME##_atomic_set(ctx, w, pv, pe); \
                shmem_ctx_##NAME##_atomic_xor(ctx, w, tv, pe); \
                shmem_ctx_quiet(ctx); \
                seen = shmem_ctx_##NAME##_atomic_fetch(ctx, w, pe); \
                note(#NAME " xor, ctx_quiet", load_bits(&seen, n), xor_r); \
                shmem_ctx_##NAME##_atomic_set(ctx, w, pv, pe); \
                old = shmem_ctx_##NAME##_atomic_fetch_and(ctx, w, tv, pe); \
                note(#NAME " fetch_and pre", load_bits(&old, n), pre); \
                seen = shmem_ctx_##NAME##_atomic_fetch(ctx, w, pe); \
                note(#NAME " fetch_and post", load_bits(&seen, n), and_r); \
                shmem_ctx_##NAME##_atomic_set(ctx, w, pv, pe); \
                old = shmem_ctx_##NAME##_atomic_fetch_or(ctx, w, tv, pe); \
                note(#NAME " fetch_or pre", load_bits(&old, n), pre); \
                seen = shmem_ctx_##NAME##_atomic_fetch(ctx, w, pe); \
                note(#NAME " fetch_or post", load_bits(&seen, n), or_r); \
                shmem_ctx_##NAME##_atomic_set(ctx, w, pv, pe); \
                old = shmem_ctx_##NAME##_atomic_fetch_xor(ctx, w, tv, pe); \
                note(#NAME " fetch_xor pre", load_bits(&old, n), pre); \
                seen = shmem_ctx_##NAME##_atomic_fetch(ctx, w, pe); \
                note(#NAME " fetch_xor post", load_bits(&seen, n), xor_r); \
            } \
            check_slot_edges(#NAME, s->tail, &s->pre, &s->post, right); \
        } \
        shmem_barrier_all(); \
        note(#NAME " self word (local load)", load_bits(&s->self_word, n), xor_r); \
        shmem_free(s); \
    }

BIT_TYPES(BIT_TEST)

/* The C11 context-arity generics select the shmem_ctx_ symbols. */
static void generics(shmem_ctx_t ctx, int right) {
    unsigned long *gl = shmem_malloc(sizeof *gl);
    int *gi = shmem_malloc(sizeof *gi);
    unsigned int *gu = shmem_malloc(sizeof *gu);
    float *gf = shmem_malloc(sizeof *gf);
    unsigned long lold;
    unsigned int uold;
    if (!gl || !gi || !gu || !gf)
        FAIL("generic malloc");
    *gl = 0x00000001fffffff0ul;
    *gi = 41;
    *gu = 0xF0F0F0F0u;
    *gf = 0.0f;
    shmem_barrier_all();
    lold = shmem_atomic_fetch_add(ctx, gl, 0x20ul, right);
    note("generic ulong fetch_add old", lold, 0x00000001fffffff0ull);
    note("generic ulong fetch", shmem_atomic_fetch(ctx, gl, right), 0x0000000200000010ull);
    shmem_atomic_add(ctx, gi, 2, right);
    shmem_atomic_inc(ctx, gi, right);
    shmem_ctx_quiet(ctx);
    note("generic int add+inc", (uint64_t)shmem_atomic_fetch(ctx, gi, right), 44);
    note("generic int compare_swap old",
         (uint64_t)shmem_atomic_compare_swap(ctx, gi, 44, 45, right), 44);
    note("generic int fetch_inc old", (uint64_t)shmem_atomic_fetch_inc(ctx, gi, right), 45);
    uold = shmem_atomic_fetch_and(ctx, gu, 0xFF00FF00u, right);
    note("generic uint fetch_and pre", uold, 0xF0F0F0F0u);
    shmem_atomic_or(ctx, gu, 0x0000000Fu, right);
    shmem_atomic_xor(ctx, gu, 0x00000001u, right);
    shmem_ctx_quiet(ctx);
    note("generic uint or+xor", shmem_atomic_fetch(ctx, gu, right), 0xF000F00Eu);
    note("generic uint fetch_or pre", shmem_atomic_fetch_or(ctx, gu, 0x1u, right), 0xF000F00Eu);
    note("generic uint fetch_xor pre", shmem_atomic_fetch_xor(ctx, gu, 0xFu, right), 0xF000F00Fu);
    shmem_atomic_set(ctx, gf, f32_bits(0x7fc0beefu), right);
    note("generic float NaN", f32_to_bits(shmem_atomic_fetch(ctx, gf, right)), 0x7fc0beefu);
    note("generic ulong swap old", shmem_atomic_swap(ctx, gl, 7ul, right), 0x0000000200000010ull);
    shmem_barrier_all();
    shmem_free(gl);
    shmem_free(gi);
    shmem_free(gu);
    shmem_free(gf);
}

/* The contexts every types/bitwise pass runs on. -1 = SHMEM_CTX_DEFAULT. */
static const struct {
    long options;
    const char *label;
} kinds[] = {
    {-1, "SHMEM_CTX_DEFAULT"},
    {0, "options 0"},
    {SHMEM_CTX_PRIVATE, "SHMEM_CTX_PRIVATE"},
    {SHMEM_CTX_SERIALIZED, "SHMEM_CTX_SERIALIZED"},
};

static void run_tables(int bitwise, int me, int right) {
    for (unsigned k = 0; k < sizeof kinds / sizeof kinds[0]; k++) {
        shmem_ctx_t ctx = SHMEM_CTX_DEFAULT;
        ctx_label = kinds[k].label;
        if (kinds[k].options >= 0 && shmem_ctx_create(kinds[k].options, &ctx) != 0)
            FAIL("shmem_ctx_create(%s) failed", kinds[k].label);
        if (bitwise) {
#define RUN_BIT(T, NAME) bit_##NAME(ctx, me, right);
            BIT_TYPES(RUN_BIT)
#undef RUN_BIT
        } else {
#define RUN_STD(T, NAME, IS_SIGNED) std_##NAME(ctx, me, right);
            STD_TYPES(RUN_STD)
#undef RUN_STD
#define RUN_EXT(T, NAME) ext_##NAME(ctx, me, right);
            EXT_ONLY(RUN_EXT)
#undef RUN_EXT
            generics(ctx, right);
        }
        if (ctx != SHMEM_CTX_DEFAULT)
            shmem_ctx_destroy(ctx);
    }
    ctx_label = "-";
}

static void scope(int me, int npes, int strict) {
    typedef struct {
        uint64_t word;
        uint64_t quiet_done_ns;
        uint64_t probe;
    } Scope;
    const uint64_t x0 = 0x00000001fffffff0ull, d = 0x20, v = 0x0000000300000005ull;
    const int stalled = npes - 1;
    Scope *s = shmem_malloc(sizeof *s);
    if (s == NULL)
        FAIL("scope malloc");
    s->word = x0;
    s->quiet_done_ns = 0;
    s->probe = 0;
    ctx_label = "scope";
    shmem_barrier_all();
    if (me == 0) {
        shmem_ctx_t a;
        uint64_t old, after;
        double t0, t_post, t_quiet, t_quiet_done, t_ctx_quiet;
        if (shmem_ctx_create(0, &a) != 0)
            FAIL("shmem_ctx_create(0) failed");
        /* The fetching half, and the warm-up: this connects A to the
         * stalled PE while every PE still progresses (in the barrier). */
        old = shmem_ctx_uint64_atomic_fetch_add(a, &s->word, d, stalled);
        note("ctx A fetch_add returns the old value", old, x0);
        shmem_ctx_quiet(a);
        shmem_barrier_all();
        /* Complete this PE's own barrier signals to the stalled PE while it
         * still progresses, then let its window end. */
        shmem_quiet();
        sleep_s(2 * WINDOW_S);
        t0 = now_s();
        shmem_ctx_uint64_atomic_add(a, &s->word, v, stalled);
        t_post = now_s() - t0;
        t0 = now_s();
        shmem_quiet();
        t_quiet_done = now_s();
        t_quiet = t_quiet_done - t0;
        s->quiet_done_ns = (uint64_t)(t_quiet_done * 1e9);
        t0 = now_s();
        shmem_ctx_quiet(a);
        t_ctx_quiet = now_s() - t0;
        after = shmem_uint64_atomic_fetch(&s->word, stalled);
        note("the add is complete after shmem_ctx_quiet(A)", after, x0 + d + v);
        printf("ctx_amo scope: PE 0 add %.3f s, shmem_quiet() %.3f s, shmem_ctx_quiet(A) %.3f s"
               " (stall %.1f s, %s)\n",
               t_post, t_quiet, t_ctx_quiet, STALL_S, strict ? "strict" : "not strict");
        expect(t_quiet < FAST_S,
               "shmem_quiet() on the default context waited for context A's add");
        if (strict) {
            expect(t_post < FAST_S, "the non-fetching context add blocked on the stalled target");
            expect(t_ctx_quiet >= FAST_S,
                   "shmem_ctx_quiet(A) returned fast: the add was not outstanding, so this run "
                   "did not discriminate (UCX_TLS tcp-only? libfabric manual progress, "
                   "OPENSHMEM_RS_PROGRESS_THREAD=0?)");
        }
        shmem_barrier_all();
        shmem_ctx_destroy(a);
    } else if (me == stalled) {
        uint64_t seen, quiet_done_ns;
        double end, t_read;
        shmem_barrier_all();
        /* Progress only (no traffic of this PE's own) for the window, so
         * the other PEs can complete their barrier signals to this one. */
        end = now_s() + WINDOW_S;
        while (now_s() < end)
            (void)shmem_uint64_test(&s->probe, SHMEM_CMP_EQ, 1);
        sleep_s(STALL_S);
        /* No library call since the window: an operation that needs this
         * PE's progress to execute has not executed. */
        seen = *(volatile uint64_t *)&s->word;
        t_read = now_s();
        shmem_barrier_all();
        quiet_done_ns = shmem_uint64_g(&s->quiet_done_ns, 0);
        printf("ctx_amo scope: PE %d word 0x%llx at the end of the stall, %.3f s after PE 0's "
               "shmem_quiet() returned\n",
               me, (unsigned long long)seen, t_read - (double)quiet_done_ns * 1e-9);
        if (strict) {
            note("the add had not executed after shmem_quiet() returned", seen, x0 + d);
            expect(quiet_done_ns != 0 && t_read > (double)quiet_done_ns * 1e-9,
                   "the stall ended before PE 0's shmem_quiet() returned");
        }
        note("the add executed by the final barrier", *(volatile uint64_t *)&s->word, x0 + d + v);
    } else {
        shmem_barrier_all();
        shmem_quiet();
        shmem_barrier_all();
    }
    shmem_barrier_all();
    shmem_free(s);
    ctx_label = "-";
}

/* PE 0 makes one invalid call; the job must end inside it. */
static void usage(const char *mode, int me, int right) {
    static long not_a_context;
    uint64_t *w = shmem_malloc(sizeof *w);
    int *iw = shmem_malloc(sizeof *iw);
    if (w == NULL || iw == NULL)
        FAIL("usage malloc");
    *w = 0;
    *iw = 0;
    shmem_barrier_all();
    if (me == 0) {
        if (!strcmp(mode, "amo_destroyed")) {
            shmem_ctx_t ctx;
            if (shmem_ctx_create(0, &ctx) != 0)
                FAIL("shmem_ctx_create failed");
            shmem_ctx_destroy(ctx);
            shmem_ctx_uint64_atomic_add(ctx, w, 1, right);
        } else if (!strcmp(mode, "fetch_garbage")) {
            (void)shmem_ctx_int_atomic_fetch((shmem_ctx_t)(void *)&not_a_context, iw, right);
        } else {
            fprintf(stderr, "ctx_amo: unknown mode %s\n", mode);
            shmem_global_exit(2);
        }
        printf("ctx_amo: PE 0 returned from %s\n", mode);
        fflush(stdout);
    }
    shmem_barrier_all();
    shmem_free(w);
    shmem_free(iw);
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "types";
    int strict = argc > 2 && !strcmp(argv[2], "strict");
    int me, npes, right;

    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes < 2)
        FAIL("need np >= 2 (got %d)", npes);
    right = (me + 1) % npes;

    if (!strcmp(mode, "types"))
        run_tables(0, me, right);
    else if (!strcmp(mode, "bitwise"))
        run_tables(1, me, right);
    else if (!strcmp(mode, "scope"))
        scope(me, npes, strict);
    else
        usage(mode, me, right);

    shmem_barrier_all();
    if (errors) {
        fprintf(stderr, "ctx_amo: PE %d: %d of %d checks failed\n", me, errors, checks);
        shmem_global_exit(1);
    }
    printf("ctx_amo %s: PE %d OK (%d checks)\n", mode, me, checks);
    fflush(stdout);
    shmem_finalize();
    return 0;
}
