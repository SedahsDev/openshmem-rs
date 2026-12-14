/* amo_matrix.c — the OpenSHMEM 1.3 AMO matrix (§Atomic Memory Operations):
 * every routine x every type of its table (standard: int, long, long long;
 * extended swap/fetch/set: + float, double), self-targeted and remote, then
 * contention from every PE — the owner included — with exact results.
 *
 * Phase A (symmetric heap, one writer per word, deterministic): PE `me`
 * runs a fixed sequence on a word it owns (self target) and on a word of its
 * right neighbour (remote target), once through the typed names and once
 * through the C11 generics. Integers: fetch, fadd, finc, add, inc, cswap
 * failure path (cond mismatch: value unchanged, old returned), cswap success
 * path, swap, set, and a final fadd that crosses the 32-bit boundary (int:
 * -1 + 1 wraps to 0; long/long long: 0xffffffff + 1 = 0x100000000). Every
 * fetched/returned value is checked exactly; non-fetching results are read
 * back with shmem_*_fetch after shmem_quiet (§AMO intro: add/inc/set complete
 * at quiet). float/double: swap and set alternate through -0.0, a quiet NaN
 * with payload, a negative signaling NaN with payload, a denormal, +inf and
 * 1.5; every returned/fetched value is compared BIT-EXACTLY (memcpy to an
 * unsigned word). Each word sits between 8-byte guard bands; after the final
 * barrier the owner checks the final value locally and that no guard byte
 * changed (an AMO of the wrong width would carry into or clobber a guard).
 *
 * Phase B (static/global data segment, contention): for every owner o in
 * 0..npes-1, every PE (o included, i.e. a self-targeted AMO racing remote
 * ones) runs ITERS operations per family against o's counter, then the owner
 * checks after shmem_barrier_all:
 *   fadd/finc  counter == npes*ITERS and every fetched value 0..npes*ITERS-1
 *              was returned exactly once (each fetch bumps o's ledger slot);
 *   add/inc    counter == the exact sum of every PE's operands (64-bit
 *              operands carry into the upper word);
 *   cswap      a fetch+cswap retry loop increments to exactly npes*ITERS, and
 *              a one-shot cswap(-1 -> me) race has exactly one winner whose id
 *              every loser got back as the old value;
 *   swap       every PE swaps in distinct tokens; the returned values plus the
 *              final value are exactly the initial token and every swapped-in
 *              token, each once (no lost or duplicated exchange) — for int,
 *              long, long long, float and double;
 *   fetch/set  from token 0, every PE sets self-checking tokens
 *              ((k << half) | k), each completed by shmem_quiet, and fetches
 *              after each: every fetched value is a whole token (no torn
 *              word) other than 0, and if it is the fetching PE's own token
 *              it is the one just set; the final value is some PE's last
 *              token — for every extended type.
 *
 * What this does NOT prove: that add/inc/set return BEFORE remote completion
 * (on one host UCX completes them inside the call, so "still in flight" is
 * unobservable here); exclusivity against NIC device atomics (on one host
 * UCX runs AMOs as CPU atomics inside its self/shared-memory transports); or
 * the 1.3 §Atomicity Guarantees across different datatypes on one word (not
 * guaranteed by the spec, not tested). */
/* Calls the deprecated 1.3 AMO names on purpose (1.4 still requires them):
 * opt out of shmem.h's deprecation attribute (decision D3, #128). */
#define SHMEM_NO_DEPRECATION_WARNINGS
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAXPE 16
#define ITERS 64
#define NTOK (MAXPE * ITERS + 1)
#define GUARD 0xA5

static int me, npes, errors;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            fprintf(stderr, "amo_matrix: PE %d: %s:%d: ", me, __func__,    \
                    __LINE__);                                             \
            fprintf(stderr, __VA_ARGS__);                                  \
            fputc('\n', stderr);                                           \
            errors++;                                                      \
        }                                                                  \
    } while (0)

/* ───────────────────────────── Phase A ───────────────────────────── */

#define GUARDED(T, N)              \
    struct N {                     \
        unsigned char lo[8];       \
        T w;                       \
        unsigned char hi[8];       \
    }
GUARDED(int, g_int);
GUARDED(long, g_long);
GUARDED(long long, g_ll);
GUARDED(float, g_flt);
GUARDED(double, g_dbl);

/* [pass][which]: pass 0 = typed names, 1 = C11 generics; which 0 = written
 * by the owner itself (self target), 1 = written by the owner's left
 * neighbour (remote target). Every word has exactly one writer. */
struct phase_a {
    struct g_int i[2][2];
    struct g_long l[2][2];
    struct g_ll ll[2][2];
    struct g_flt f[2][2];
    struct g_dbl d[2][2];
};

static long long seq_init(int pass, int which) { return 100 + 10 * pass + which; }

/* One integer word: INIT -> ... -> FINAL (see the header comment). */
#define INT_SEQ(T, NAME, CSWAP, FADD, FINC, ADD, INC, SWAP, FETCH, SET)               \
    static void NAME(T *w, int t, T init, T big, T final) {                           \
        T old;                                                                        \
        CHECK(FETCH(w, t) == init, "fetch != init");                                  \
        old = FADD(w, (T) 7, t);                                                      \
        CHECK(old == init, "fadd old %lld", (long long) old);                         \
        old = FINC(w, t);                                                             \
        CHECK(old == init + 7, "finc old %lld", (long long) old);                     \
        ADD(w, (T) -3, t);                                                            \
        INC(w, t);                                                                    \
        shmem_quiet();                                                                \
        old = FETCH(w, t);                                                            \
        CHECK(old == init + 6, "after add/inc %lld", (long long) old);                \
        old = CSWAP(w, init + 100, (T) 42, t); /* failure path */                     \
        CHECK(old == init + 6, "cswap(fail) old %lld", (long long) old);              \
        old = FETCH(w, t);                                                            \
        CHECK(old == init + 6, "cswap(fail) changed dest to %lld", (long long) old);  \
        old = CSWAP(w, init + 6, (T) 42, t); /* success path */                       \
        CHECK(old == init + 6, "cswap(ok) old %lld", (long long) old);                \
        old = FETCH(w, t);                                                            \
        CHECK(old == 42, "cswap(ok) left dest %lld", (long long) old);                \
        old = SWAP(w, (T) -1, t);                                                     \
        CHECK(old == 42, "swap old %lld", (long long) old);                           \
        old = FETCH(w, t);                                                            \
        CHECK(old == -1, "after swap %lld", (long long) old);                         \
        SET(w, big, t);                                                               \
        shmem_quiet();                                                                \
        old = FETCH(w, t);                                                            \
        CHECK(old == big, "after set %lld", (long long) old);                         \
        old = FADD(w, (T) 1, t);                                                      \
        CHECK(old == big, "carry fadd old %lld", (long long) old);                    \
        old = FETCH(w, t);                                                            \
        CHECK(old == final, "carry result %lld", (long long) old);                    \
    }

INT_SEQ(int, seq_int_typed, shmem_int_cswap, shmem_int_fadd, shmem_int_finc, shmem_int_add,
        shmem_int_inc, shmem_int_swap, shmem_int_fetch, shmem_int_set)
INT_SEQ(long, seq_long_typed, shmem_long_cswap, shmem_long_fadd, shmem_long_finc,
        shmem_long_add, shmem_long_inc, shmem_long_swap, shmem_long_fetch, shmem_long_set)
INT_SEQ(long long, seq_ll_typed, shmem_longlong_cswap, shmem_longlong_fadd,
        shmem_longlong_finc, shmem_longlong_add, shmem_longlong_inc, shmem_longlong_swap,
        shmem_longlong_fetch, shmem_longlong_set)
INT_SEQ(int, seq_int_generic, shmem_cswap, shmem_fadd, shmem_finc, shmem_add, shmem_inc,
        shmem_swap, shmem_fetch, shmem_set)
INT_SEQ(long, seq_long_generic, shmem_cswap, shmem_fadd, shmem_finc, shmem_add, shmem_inc,
        shmem_swap, shmem_fetch, shmem_set)
INT_SEQ(long long, seq_ll_generic, shmem_cswap, shmem_fadd, shmem_finc, shmem_add,
        shmem_inc, shmem_swap, shmem_fetch, shmem_set)

/* Bit patterns: -0.0, qNaN + payload, negative sNaN + payload, the smallest
 * denormal, +inf, 1.5. Even steps use swap, odd steps set. */
#define NPAT 6
static const uint32_t fpat[NPAT] = {0x80000000u, 0x7fc0beefu, 0xff800001u,
                                    0x00000001u, 0x7f800000u, 0x3fc00000u};
static const uint64_t dpat[NPAT] = {0x8000000000000000ull, 0x7ff8deadbeef1234ull,
                                    0xfff0000000000001ull, 0x0000000000000001ull,
                                    0x7ff0000000000000ull, 0x3ff8000000000000ull};
#define FINIT 0x3f800000u          /* 1.0f */
#define DINIT 0x3ff0000000000000ull /* 1.0 */

#define FP_SEQ(T, U, NAME, PAT, SWAP, FETCH, SET)                                      \
    static U NAME##_bits(T v) {                                                        \
        U u;                                                                           \
        memcpy(&u, &v, sizeof u);                                                      \
        return u;                                                                      \
    }                                                                                  \
    static T NAME##_val(U u) {                                                         \
        T v;                                                                           \
        memcpy(&v, &u, sizeof v);                                                      \
        return v;                                                                      \
    }                                                                                  \
    static void NAME(T *w, int t, U init) {                                            \
        U prev = init, got;                                                            \
        got = NAME##_bits(FETCH(w, t));                                                \
        CHECK(got == init, "fetch %#llx != init", (unsigned long long) got);           \
        for (int k = 0; k < NPAT; k++) {                                               \
            if (k % 2 == 0) {                                                          \
                got = NAME##_bits(SWAP(w, NAME##_val(PAT[k]), t));                     \
                CHECK(got == prev, "swap old %#llx, want %#llx",                       \
                      (unsigned long long) got, (unsigned long long) prev);            \
            } else {                                                                   \
                SET(w, NAME##_val(PAT[k]), t);                                         \
                shmem_quiet();                                                         \
            }                                                                          \
            got = NAME##_bits(FETCH(w, t));                                            \
            CHECK(got == PAT[k], "fetch %#llx, want %#llx", (unsigned long long) got,  \
                  (unsigned long long) PAT[k]);                                        \
            prev = PAT[k];                                                             \
        }                                                                              \
    }

FP_SEQ(float, uint32_t, seq_flt_typed, fpat, shmem_float_swap, shmem_float_fetch,
       shmem_float_set)
FP_SEQ(double, uint64_t, seq_dbl_typed, dpat, shmem_double_swap, shmem_double_fetch,
       shmem_double_set)
FP_SEQ(float, uint32_t, seq_flt_generic, fpat, shmem_swap, shmem_fetch, shmem_set)
FP_SEQ(double, uint64_t, seq_dbl_generic, dpat, shmem_swap, shmem_fetch, shmem_set)

static int guards_intact(const unsigned char *lo, const unsigned char *hi) {
    for (int k = 0; k < 8; k++)
        if (lo[k] != GUARD || hi[k] != GUARD) return 0;
    return 1;
}

static void phase_a(struct phase_a *a) {
    memset(a, GUARD, sizeof *a);
    for (int pass = 0; pass < 2; pass++)
        for (int which = 0; which < 2; which++) {
            long long init = seq_init(pass, which);
            a->i[pass][which].w = (int) init;
            a->l[pass][which].w = (long) init;
            a->ll[pass][which].w = init;
            float f;
            double d;
            uint32_t fb = FINIT;
            uint64_t db = DINIT;
            memcpy(&f, &fb, sizeof f);
            memcpy(&d, &db, sizeof d);
            a->f[pass][which].w = f;
            a->d[pass][which].w = d;
        }
    shmem_barrier_all();

    /* which 0: my own word on me; which 1: my right neighbour's word 1. */
    int targets[2] = {me, (me + 1) % npes};
    for (int which = 0; which < 2; which++) {
        int t = targets[which];
        seq_int_typed(&a->i[0][which].w, t, (int) seq_init(0, which), -1, 0);
        seq_long_typed(&a->l[0][which].w, t, (long) seq_init(0, which), 0xffffffffL,
                       0x100000000L);
        seq_ll_typed(&a->ll[0][which].w, t, seq_init(0, which), 0xffffffffLL, 0x100000000LL);
        seq_flt_typed(&a->f[0][which].w, t, FINIT);
        seq_dbl_typed(&a->d[0][which].w, t, DINIT);
        seq_int_generic(&a->i[1][which].w, t, (int) seq_init(1, which), -1, 0);
        seq_long_generic(&a->l[1][which].w, t, (long) seq_init(1, which), 0xffffffffL,
                         0x100000000L);
        seq_ll_generic(&a->ll[1][which].w, t, seq_init(1, which), 0xffffffffLL,
                       0x100000000LL);
        seq_flt_generic(&a->f[1][which].w, t, FINIT);
        seq_dbl_generic(&a->d[1][which].w, t, DINIT);
    }
    shmem_barrier_all();

    /* Owner-side local check: final values and untouched guard bands. */
    for (int pass = 0; pass < 2; pass++)
        for (int which = 0; which < 2; which++) {
            uint32_t fb;
            uint64_t db;
            CHECK(a->i[pass][which].w == 0, "int[%d][%d] final %d", pass, which,
                  a->i[pass][which].w);
            CHECK(a->l[pass][which].w == 0x100000000L, "long[%d][%d] final", pass, which);
            CHECK(a->ll[pass][which].w == 0x100000000LL, "ll[%d][%d] final", pass, which);
            memcpy(&fb, &a->f[pass][which].w, sizeof fb);
            memcpy(&db, &a->d[pass][which].w, sizeof db);
            CHECK(fb == fpat[NPAT - 1], "float[%d][%d] final %#x", pass, which, fb);
            CHECK(db == dpat[NPAT - 1], "double[%d][%d] final", pass, which);
            CHECK(guards_intact(a->i[pass][which].lo, a->i[pass][which].hi), "int guard");
            CHECK(guards_intact(a->l[pass][which].lo, a->l[pass][which].hi), "long guard");
            CHECK(guards_intact(a->ll[pass][which].lo, a->ll[pass][which].hi), "ll guard");
            CHECK(guards_intact(a->f[pass][which].lo, a->f[pass][which].hi), "float guard");
            CHECK(guards_intact(a->d[pass][which].lo, a->d[pass][which].hi), "double guard");
        }
}

/* ───────────────────────────── Phase B ───────────────────────────── */

/* Static (data-segment) symmetric objects. `seen` is the owner's token
 * ledger: a PE that obtains value v from an AMO bumps seen[v] on the owner. */
static long seen[NTOK];
static long winners;
static int c_int;
static long c_long;
static long long c_ll;
static float c_flt;
static double c_dbl;

static void reset_ledger(void) {
    memset(seen, 0, sizeof seen);
    winners = 0;
}

/* Owner: seen[0..n) must all be exactly 1, and nothing past n. */
static void check_ledger(const char *what, int n) {
    for (int v = 0; v < NTOK; v++) {
        long want = v < n ? 1 : 0;
        if (seen[v] != want) {
            CHECK(0, "%s: value %d obtained %ld times (want %ld)", what, v, seen[v], want);
            return;
        }
    }
}

static void note(int v, int o) {
    if (v < 0 || v >= NTOK) {
        CHECK(0, "token %d out of range", v);
        return;
    }
    shmem_long_inc(&seen[v], o);
}

#define CONTEND_STD(T, NAME, C, CSWAP, FADD, FINC, ADD, INC, FETCH, STEP)                    \
    static void NAME(int o) {                                                                \
        int total = npes * ITERS;                                                            \
        T expect;                                                                            \
        /* fadd */                                                                           \
        if (me == o) { C = 0; reset_ledger(); }                                              \
        shmem_barrier_all();                                                                 \
        T last = -1;                                                                         \
        for (int i = 0; i < ITERS; i++) {                                                    \
            T v = FADD(&C, (T) 1, o);                                                        \
            CHECK(v > last, "fadd not monotonic: %lld after %lld", (long long) v,            \
                  (long long) last);                                                         \
            last = v;                                                                        \
            note((int) v, o);                                                                \
        }                                                                                    \
        shmem_barrier_all();                                                                 \
        if (me == o) {                                                                       \
            CHECK(C == (T) total, #FADD " total %lld", (long long) C);                       \
            check_ledger(#FADD, total);                                                      \
            C = 0;                                                                           \
            reset_ledger();                                                                  \
        }                                                                                    \
        shmem_barrier_all();                                                                 \
        /* finc */                                                                           \
        last = -1;                                                                           \
        for (int i = 0; i < ITERS; i++) {                                                    \
            T v = FINC(&C, o);                                                               \
            CHECK(v > last, "finc not monotonic");                                           \
            last = v;                                                                        \
            note((int) v, o);                                                                \
        }                                                                                    \
        shmem_barrier_all();                                                                 \
        if (me == o) {                                                                       \
            CHECK(C == (T) total, #FINC " total %lld", (long long) C);                       \
            check_ledger(#FINC, total);                                                      \
            C = 0;                                                                           \
            reset_ledger();                                                                  \
        }                                                                                    \
        shmem_barrier_all();                                                                 \
        /* add: exact sum of every PE's STEP(p), ITERS times */                              \
        for (int i = 0; i < ITERS; i++) ADD(&C, STEP(me), o);                                \
        shmem_barrier_all();                                                                 \
        if (me == o) {                                                                       \
            expect = 0;                                                                      \
            for (int p = 0; p < npes; p++) expect += (T) ITERS * STEP(p);                    \
            CHECK(C == expect, #ADD " total %lld want %lld", (long long) C,                  \
                  (long long) expect);                                                       \
            C = 0;                                                                           \
        }                                                                                    \
        shmem_barrier_all();                                                                 \
        /* inc */                                                                            \
        for (int i = 0; i < ITERS; i++) INC(&C, o);                                          \
        shmem_barrier_all();                                                                 \
        if (me == o) {                                                                       \
            CHECK(C == (T) total, #INC " total %lld", (long long) C);                        \
            C = 0;                                                                           \
        }                                                                                    \
        shmem_barrier_all();                                                                 \
        /* cswap: fetch + cswap retry loop, ITERS successful increments each */              \
        for (int i = 0; i < ITERS; i++) {                                                    \
            for (;;) {                                                                       \
                T cur = FETCH(&C, o);                                                        \
                if (CSWAP(&C, cur, cur + 1, o) == cur) break;                                \
            }                                                                                \
        }                                                                                    \
        shmem_barrier_all();                                                                 \
        if (me == o) {                                                                       \
            CHECK(C == (T) total, #CSWAP " loop total %lld", (long long) C);                 \
            C = -1;                                                                          \
        }                                                                                    \
        shmem_barrier_all();                                                                 \
        /* cswap race: exactly one winner, every loser sees the winner's id */               \
        T old = CSWAP(&C, (T) -1, (T) me, o);                                                \
        if (old == -1) shmem_long_inc(&winners, o);                                          \
        shmem_barrier_all();                                                                 \
        T winner = FETCH(&C, o);                                                             \
        CHECK(winner >= 0 && winner < npes, #CSWAP " race winner %lld", (long long) winner); \
        CHECK(old == -1 ? winner == me : old == winner,                                      \
              #CSWAP " race: old %lld, winner %lld", (long long) old, (long long) winner);   \
        if (me == o) CHECK(winners == 1, #CSWAP " race: %ld winners", winners);              \
        shmem_barrier_all();                                                                 \
    }

#define STEP_INT(p) ((int) (0x10001 * ((p) + 1)))
#define STEP_LONG(p) ((long) ((1L << 32) + (p) + 1))
#define STEP_LL(p) ((long long) ((1LL << 32) + (p) + 1))

CONTEND_STD(int, contend_int, c_int, shmem_int_cswap, shmem_int_fadd, shmem_int_finc,
            shmem_int_add, shmem_int_inc, shmem_int_fetch, STEP_INT)
CONTEND_STD(long, contend_long, c_long, shmem_long_cswap, shmem_long_fadd, shmem_long_finc,
            shmem_long_add, shmem_long_inc, shmem_long_fetch, STEP_LONG)
CONTEND_STD(long long, contend_ll, c_ll, shmem_longlong_cswap, shmem_longlong_fadd,
            shmem_longlong_finc, shmem_longlong_add, shmem_longlong_inc, shmem_longlong_fetch,
            STEP_LL)

/* Extended types: swap token exchange and set/fetch tearing check. A token
 * k (1..npes*ITERS; 0 = the initial value) is the word (k << HALF) | k, so
 * a torn word fails the halves check. */
#define CONTEND_EXT(T, U, HALF, NAME, C, SWAP, FETCH, SET)                                 \
    static U NAME##_tok(int k) { return ((U) k << HALF) | (U) k; }                         \
    static int NAME##_key(U u) {                                                           \
        U lo = u & ((((U) 1) << HALF) - 1);                                                \
        return (u >> HALF) == lo ? (int) lo : -1;                                          \
    }                                                                                      \
    static U NAME##_get(T v) {                                                             \
        U u;                                                                               \
        memcpy(&u, &v, sizeof u);                                                          \
        return u;                                                                          \
    }                                                                                      \
    static T NAME##_put(U u) {                                                             \
        T v;                                                                               \
        memcpy(&v, &u, sizeof v);                                                          \
        return v;                                                                          \
    }                                                                                      \
    static void NAME(int o) {                                                              \
        int total = npes * ITERS;                                                          \
        /* swap: every token comes back exactly once */                                    \
        if (me == o) { C = NAME##_put(NAME##_tok(0)); reset_ledger(); }                    \
        shmem_barrier_all();                                                               \
        for (int i = 0; i < ITERS; i++) {                                                  \
            int k = me * ITERS + i + 1;                                                    \
            int got = NAME##_key(NAME##_get(SWAP(&C, NAME##_put(NAME##_tok(k)), o)));      \
            CHECK(got >= 0, #SWAP " returned a torn word");                                \
            if (got >= 0) note(got, o);                                                    \
        }                                                                                  \
        shmem_barrier_all();                                                               \
        if (me == o) {                                                                     \
            int fin = NAME##_key(NAME##_get(C));                                           \
            CHECK(fin >= 0 && fin < NTOK, #SWAP " final word torn");                       \
            if (fin >= 0 && fin < NTOK) seen[fin]++; /* no AMO in flight */                \
            check_ledger(#SWAP, total + 1);                                                \
            reset_ledger();                                                                \
            C = NAME##_put(NAME##_tok(0)); /* set phase restarts from token 0 */           \
        }                                                                                  \
        shmem_barrier_all();                                                               \
        /* set + fetch: each set is completed by quiet (§AMO intro), so the fetch          \
         * after it sees a whole token >= 1 (never token 0), and when that token           \
         * is one of mine it is the one just set, never an older one */                    \
        for (int i = 0; i < ITERS; i++) {                                                  \
            int k = me * ITERS + i + 1;                                                    \
            SET(&C, NAME##_put(NAME##_tok(k)), o);                                         \
            shmem_quiet();                                                                 \
            int got = NAME##_key(NAME##_get(FETCH(&C, o)));                                \
            CHECK(got >= 1 && got <= total, #FETCH " after " #SET " observed %d", got);    \
            if (got >= 1 && (got - 1) / ITERS == me)                                       \
                CHECK(got == k, #SET " %d, then " #FETCH " saw my older %d", k, got);      \
        }                                                                                  \
        shmem_barrier_all();                                                               \
        /* the last set in the word's order is some PE's last set */                       \
        if (me == o) {                                                                     \
            int fin = NAME##_key(NAME##_get(C));                                           \
            CHECK(fin >= 1 && fin <= total && fin % ITERS == 0,                            \
                  #SET " final word %d is no PE's last token", fin);                       \
        }                                                                                  \
        shmem_barrier_all();                                                               \
    }

CONTEND_EXT(int, uint32_t, 16, contend_x_int, c_int, shmem_int_swap, shmem_int_fetch,
            shmem_int_set)
CONTEND_EXT(long, uint64_t, 32, contend_x_long, c_long, shmem_long_swap, shmem_long_fetch,
            shmem_long_set)
CONTEND_EXT(long long, uint64_t, 32, contend_x_ll, c_ll, shmem_longlong_swap,
            shmem_longlong_fetch, shmem_longlong_set)
CONTEND_EXT(float, uint32_t, 16, contend_x_flt, c_flt, shmem_float_swap, shmem_float_fetch,
            shmem_float_set)
CONTEND_EXT(double, uint64_t, 32, contend_x_dbl, c_dbl, shmem_double_swap,
            shmem_double_fetch, shmem_double_set)

int main(void) {
    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes > MAXPE) {
        if (me == 0) fprintf(stderr, "amo_matrix: needs at most %d PEs\n", MAXPE);
        shmem_global_exit(1);
    }
    struct phase_a *a = (struct phase_a *) shmem_malloc(sizeof *a);
    if (a == NULL) {
        fprintf(stderr, "amo_matrix: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }
    phase_a(a);
    for (int o = 0; o < npes; o++) {
        contend_int(o);
        contend_long(o);
        contend_ll(o);
        contend_x_int(o);
        contend_x_long(o);
        contend_x_ll(o);
        contend_x_flt(o);
        contend_x_dbl(o);
    }
    shmem_barrier_all();
    shmem_free(a);
    if (errors) {
        fprintf(stderr, "amo_matrix: PE %d: %d failures\n", me, errors);
        shmem_global_exit(1);
    }
    printf("amo_matrix: PE %d OK (30 routines x self+remote, %d-owner contention, "
           "%d ops/family/PE)\n",
           me, npes, ITERS);
    shmem_finalize();
    return 0;
}
