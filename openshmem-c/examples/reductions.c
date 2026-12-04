/* reductions.c — every shmem_<type>_<op>_to_all routine of #82 (and, or,
 * xor over short/int/long/long long; max, min, sum, prod over those and
 * float/double) over strided, offset, size-1 and non-power-of-two active
 * sets, against a serial reference.
 *
 * Each iteration fills a dest arena with a sentinel, synchronizes once
 * (the §Reductions "dest ready" precondition), then runs every routine on
 * every active set this PE belongs to, back-to-back — no barrier between
 * calls, the SAME pSync for every call — each into its own dest region,
 * once with separate source and dest and once in place (source == dest).
 * nreduce rotates over {0, 1, 7, 1500} per (set, routine), so over the
 * four iterations every pair sees each count; 1500 elements is several
 * of the engine's 1 KiB chunks for every type, with a partial last one.
 * Right after each call this PE checks:
 *   - every element against the serial reference: the documented tree
 *     bracketing of the members' values in member order (core
 *     `reduction` module docs) — integer sums/products in wrapping
 *     unsigned arithmetic, real max/min as `b > a ? b : a` /
 *     `b < a ? b : a` with +0/-0 ties in the values, compared bit for bit;
 *   - the two guard elements past nreduce keep the sentinel;
 *   - for float/double: a hash of dest's bytes, gathered from every member
 *     with shmem_fcollect64 into a per-call region, is the same on every
 *     member (bit-identical results across PEs).
 * The float/double sum values mix 1, +-2^24 / +-2^53 and small integers so
 * the result depends on the combine order; the run counts the elements
 * whose reference differs from the reverse-order fold and requires at
 * least one at np >= 3 (the check has teeth).
 * Each iteration ends with a chain of four back-to-back in-place
 * shmem_long_sum_to_all calls on a static (data-segment) array over the
 * whole job, each one's dest the next one's source.
 * pSync is initialized as the specification requires but is never used by
 * the implementation. Any mismatch exits the job with status 1. */
#include <shmem.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAXPES 64
#define LARGE 1500
#define GUARD 2
#define WRK (LARGE / 2 + 1 + SHMEM_REDUCE_MIN_WRKDATA_SIZE)
#define ITERATIONS 4
#define CHAIN_N 300
#define CHAIN_STEPS 4
#define SENTINEL_BYTE 0xEE

typedef long long longlong;

enum { OP_AND, OP_OR, OP_XOR, OP_MAX, OP_MIN, OP_SUM, OP_PROD, NOPS };
static const char *op_name[NOPS] = {"and", "or", "xor", "max", "min", "sum", "prod"};
static const int counts[4] = {0, 1, 7, LARGE};

static long pSync[SHMEM_REDUCE_SYNC_SIZE];
static long pSync_collect[SHMEM_COLLECT_SYNC_SIZE];
static short pWrk_short[WRK];
static int pWrk_int[WRK];
static long pWrk_long[WRK];
static longlong pWrk_longlong[WRK];
static float pWrk_float[WRK];
static double pWrk_double[WRK];
static uint64_t my_hash;
static long chain[CHAIN_N + GUARD];

static int npes, me, errors, checks, order_sensitive;
static unsigned char *source_buf;

struct set { int start, log, size; };

static int member_pe(struct set s, int k) { return s.start + k * (1 << s.log); }

static int index_of(struct set s, int pe) {
    for (int k = 0; k < s.size; k++)
        if (member_pe(s, k) == pe)
            return k;
    return -1;
}

static int fits(struct set s) {
    return s.size >= 1 && s.start >= 0 && member_pe(s, s.size - 1) < npes;
}

static uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static uint64_t hash4(int call, int pe, int i, int op) {
    return mix(mix(mix((uint64_t) call * 131 + (uint64_t) op) ^ (uint64_t) pe) ^ (uint64_t) i);
}

static uint64_t fnv(const void *p, size_t len) {
    const unsigned char *b = p;
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < len; i++)
        h = (h ^ b[i]) * 0x100000001B3ull;
    return h;
}

/* Bump allocation in the per-iteration arena: the same sequence of sizes
 * on every PE (members or not), so every region is symmetric. */
static void *bump(unsigned char **arena, size_t bytes) {
    void *p = *arena;
    *arena += (bytes + 15) & ~(size_t) 15;
    return p;
}

static void fail(const char *what, int call, struct set s, int i) {
    if (errors < 10)
        fprintf(stderr, "reductions: PE %d call %d %s set (%d,%d,%d) elem %d mismatch\n", me, call,
                what, s.start, s.log, s.size, i);
    errors++;
}

/* Integer combine with the engine's semantics: sums and products wrap. U
 * is an unsigned type at least as wide as T and int (no promotion to a
 * signed type can overflow). */
#define DEFINE_INT(T, U)                                                                      \
    static T combine_##T(int op, T a, T b) {                                                  \
        switch (op) {                                                                         \
        case OP_AND: return a & b;                                                            \
        case OP_OR: return a | b;                                                             \
        case OP_XOR: return a ^ b;                                                            \
        case OP_MAX: return b > a ? b : a;                                                    \
        case OP_MIN: return b < a ? b : a;                                                    \
        case OP_SUM: return (T) (U) ((U) a + (U) b);                                          \
        default: return (T) (U) ((U) a * (U) b);                                              \
        }                                                                                     \
    }                                                                                         \
    static T value_##T(int op, int call, int pe, int i) {                                     \
        uint64_t h = hash4(call, pe, i, op);                                                  \
        if (op == OP_PROD && i % 2 == 0)                                                      \
            return (T) ((int) (h % 7) - 3);                                                   \
        return (T) h;                                                                         \
    }                                                                                         \
    static T reverse_##T(int op, const T *vals, int size) {                                   \
        (void) op; (void) vals;                                                               \
        return (T) size; /* order-free: not used */                                           \
    }

/* Real combine as the core documents it: the left operand is the lower
 * members' value; max/min keep it on ties and on a right NaN. */
#define DEFINE_REAL(T, BIG)                                                                   \
    static T combine_##T(int op, T a, T b) {                                                  \
        switch (op) {                                                                         \
        case OP_MAX: return b > a ? b : a;                                                    \
        case OP_MIN: return b < a ? b : a;                                                    \
        case OP_SUM: return a + b;                                                            \
        default: return a * b;                                                                \
        }                                                                                     \
    }                                                                                         \
    static T value_##T(int op, int call, int pe, int i) {                                     \
        uint64_t h = hash4(call, pe, i, op);                                                  \
        switch (op) {                                                                         \
        case OP_SUM: {                                                                        \
            int m = (int) (h % 3);                                                            \
            T x = m == 0 ? (T) 1 : m == 1 ? (T) (BIG) : -(T) (BIG);                           \
            return x * (T) (1 + i % 3) + (T) ((h >> 8) % 4);                                  \
        }                                                                                     \
        case OP_PROD:                                                                         \
            return ((h >> 20) & 1 ? (T) 1 : (T) -1) * ((T) 1 + (T) ((h >> 8) % 1024) / (T) 4096); \
        default:                                                                              \
            if (i % 11 == 0)                                                                  \
                return pe % 2 ? (T) -0.0 : (T) 0.0;                                           \
            return (T) ((int) ((h >> 8) % 2001) - 1000) / (T) 8;                              \
        }                                                                                     \
    }                                                                                         \
    static T reverse_##T(int op, const T *vals, int size) {                                   \
        T acc = vals[size - 1];                                                               \
        for (int k = size - 2; k >= 0; k--)                                                   \
            acc = combine_##T(op, acc, vals[k]);                                              \
        return acc;                                                                           \
    }

/* The serial reference: member i's accumulator over its subtree
 * [i, i + lowbit(i)), children i + 2^k folded in ascending order. */
#define DEFINE_REF(T)                                                                         \
    static T ref_##T(int op, const T *vals, int i, int size) {                                \
        T acc = vals[i];                                                                      \
        int limit = i == 0 ? INT_MAX : (i & -i);                                              \
        for (int d = 1; d < limit && i + d < size; d <<= 1)                                   \
            acc = combine_##T(op, acc, ref_##T(op, vals, i + d, size));                       \
        return acc;                                                                           \
    }

#define DEFINE_RUN(T, IS_REAL)                                                                \
    typedef void (*fn_##T)(T *, const T *, int, int, int, int, T *, long *);                  \
    static void run_##T(fn_##T fn, struct set s, int op, int n, int in_place, int call,       \
                        unsigned char **arena) {                                              \
        T *dest = bump(arena, (size_t) (n + GUARD) * sizeof(T));                              \
        uint64_t *hashes = bump(arena, (size_t) npes * sizeof(uint64_t));                     \
        if (index_of(s, me) < 0)                                                              \
            return;                                                                           \
        T *src = in_place ? dest : (T *) source_buf;                                          \
        for (int i = 0; i < n; i++)                                                           \
            src[i] = value_##T(op, call, me, i);                                              \
        fn(dest, src, n, s.start, s.log, s.size, pWrk_##T, pSync);                            \
        char what[64];                                                                        \
        snprintf(what, sizeof what, "%s_%s%s n=%d", #T, op_name[op],                          \
                 in_place ? "(in place)" : "", n);                                            \
        T vals[MAXPES];                                                                       \
        for (int i = 0; i < n; i++) {                                                         \
            for (int k = 0; k < s.size; k++)                                                  \
                vals[k] = value_##T(op, call, member_pe(s, k), i);                            \
            T want = ref_##T(op, vals, 0, s.size);                                            \
            checks++;                                                                         \
            if (memcmp(&dest[i], &want, sizeof(T)) != 0)                                      \
                fail(what, call, s, i);                                                       \
            if (IS_REAL && op == OP_SUM && s.size >= 3) {                                     \
                T rev = reverse_##T(op, vals, s.size);                                        \
                if (memcmp(&rev, &want, sizeof(T)) != 0)                                      \
                    order_sensitive++;                                                        \
            }                                                                                 \
        }                                                                                     \
        unsigned char guard[GUARD * sizeof(T)];                                               \
        memset(guard, SENTINEL_BYTE, sizeof guard);                                           \
        checks++;                                                                             \
        if (memcmp(&dest[n], guard, sizeof guard) != 0)                                       \
            fail(what, call, s, n);                                                           \
        if (IS_REAL && n > 0) {                                                               \
            my_hash = fnv(dest, (size_t) n * sizeof(T));                                      \
            shmem_fcollect64(hashes, &my_hash, 1, s.start, s.log, s.size, pSync_collect);     \
            for (int k = 0; k < s.size; k++) {                                                \
                checks++;                                                                     \
                if (hashes[k] != my_hash)                                                     \
                    fail("cross-PE bit identity", call, s, k);                                \
            }                                                                                 \
        }                                                                                     \
    }

DEFINE_INT(short, unsigned int)
DEFINE_INT(int, unsigned int)
DEFINE_INT(long, unsigned long)
DEFINE_INT(longlong, unsigned long long)
DEFINE_REAL(float, 16777216.0f)
DEFINE_REAL(double, 9007199254740992.0)
DEFINE_REF(short)
DEFINE_REF(int)
DEFINE_REF(long)
DEFINE_REF(longlong)
DEFINE_REF(float)
DEFINE_REF(double)
DEFINE_RUN(short, 0)
DEFINE_RUN(int, 0)
DEFINE_RUN(long, 0)
DEFINE_RUN(longlong, 0)
DEFINE_RUN(float, 1)
DEFINE_RUN(double, 1)

static const fn_short fns_short[NOPS] = {
    shmem_short_and_to_all, shmem_short_or_to_all,  shmem_short_xor_to_all, shmem_short_max_to_all,
    shmem_short_min_to_all, shmem_short_sum_to_all, shmem_short_prod_to_all};
static const fn_int fns_int[NOPS] = {
    shmem_int_and_to_all, shmem_int_or_to_all,  shmem_int_xor_to_all, shmem_int_max_to_all,
    shmem_int_min_to_all, shmem_int_sum_to_all, shmem_int_prod_to_all};
static const fn_long fns_long[NOPS] = {
    shmem_long_and_to_all, shmem_long_or_to_all,  shmem_long_xor_to_all, shmem_long_max_to_all,
    shmem_long_min_to_all, shmem_long_sum_to_all, shmem_long_prod_to_all};
static const fn_longlong fns_longlong[NOPS] = {
    shmem_longlong_and_to_all, shmem_longlong_or_to_all,  shmem_longlong_xor_to_all,
    shmem_longlong_max_to_all, shmem_longlong_min_to_all, shmem_longlong_sum_to_all,
    shmem_longlong_prod_to_all};
static const fn_float fns_float[NOPS] = {NULL,
                                         NULL,
                                         NULL,
                                         shmem_float_max_to_all,
                                         shmem_float_min_to_all,
                                         shmem_float_sum_to_all,
                                         shmem_float_prod_to_all};
static const fn_double fns_double[NOPS] = {NULL,
                                           NULL,
                                           NULL,
                                           shmem_double_max_to_all,
                                           shmem_double_min_to_all,
                                           shmem_double_sum_to_all,
                                           shmem_double_prod_to_all};

#define NTYPES 6

/* One call of routine (type t, op) on set s. */
static void run(int t, int op, struct set s, int n, int in_place, int call,
                unsigned char **arena) {
    switch (t) {
    case 0: run_short(fns_short[op], s, op, n, in_place, call, arena); break;
    case 1: run_int(fns_int[op], s, op, n, in_place, call, arena); break;
    case 2: run_long(fns_long[op], s, op, n, in_place, call, arena); break;
    case 3: run_longlong(fns_longlong[op], s, op, n, in_place, call, arena); break;
    case 4: run_float(fns_float[op], s, op, n, in_place, call, arena); break;
    default: run_double(fns_double[op], s, op, n, in_place, call, arena); break;
    }
}

static int exists(int t, int op) { return t < 4 || op >= OP_MAX; }

int main(void) {
    for (int i = 0; i < SHMEM_REDUCE_SYNC_SIZE; i++)
        pSync[i] = SHMEM_SYNC_VALUE;
    for (int i = 0; i < SHMEM_COLLECT_SYNC_SIZE; i++)
        pSync_collect[i] = SHMEM_SYNC_VALUE;
    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes > MAXPES) {
        if (me == 0)
            fprintf(stderr, "reductions: needs at most %d PEs\n", MAXPES);
        shmem_global_exit(1);
    }

    struct set all[] = {
        {0, 0, npes},           {1, 0, npes - 1}, {0, 1, (npes + 1) / 2}, {1, 1, npes / 2},
        {0, 0, 2},              {1, 0, 2},        {0, 2, (npes + 3) / 4}, {me, 0, 1},
    };
    int nsets = (int) (sizeof all / sizeof all[0]);
    /* Per call: the largest dest plus guard, and one hash per PE. */
    size_t per_call = (size_t) (LARGE + GUARD) * 8 + 16 + (size_t) npes * 8 + 16;
    size_t arena_bytes = (size_t) nsets * NTYPES * NOPS * 2 * per_call;
    unsigned char *arena0 = shmem_malloc(arena_bytes);
    source_buf = shmem_malloc((size_t) LARGE * 8);
    if (arena0 == NULL || source_buf == NULL) {
        fprintf(stderr, "reductions: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }

    int call = 0;
    for (int iteration = 0; iteration < ITERATIONS; iteration++) {
        memset(arena0, SENTINEL_BYTE, arena_bytes);
        memset(chain, SENTINEL_BYTE, sizeof chain);
        shmem_barrier_all();
        unsigned char *arena = arena0;
        for (int slot = 0; slot < nsets; slot++) {
            struct set s = all[slot];
            if (!fits(s))
                continue;
            int routine = 0;
            for (int t = 0; t < NTYPES; t++)
                for (int op = 0; op < NOPS; op++) {
                    if (!exists(t, op))
                        continue;
                    int n = counts[(iteration + slot + routine++) % 4];
                    for (int in_place = 0; in_place < 2; in_place++)
                        run(t, op, s, n, in_place, call++, &arena);
                }
        }

        /* Back-to-back in-place sums on a static array, whole job. */
        struct set job = {0, 0, npes};
        unsigned long expect[CHAIN_N];
        for (int i = 0; i < CHAIN_N; i++) {
            unsigned long sum = 0;
            for (int pe = 0; pe < npes; pe++)
                sum += (unsigned long) value_long(OP_SUM, call, pe, i);
            expect[i] = sum;
            chain[i] = value_long(OP_SUM, call, me, i);
        }
        for (int step = 0; step < CHAIN_STEPS; step++) {
            shmem_long_sum_to_all(chain, chain, CHAIN_N, 0, 0, npes, pWrk_long, pSync);
            for (int i = 0; i < CHAIN_N; i++) {
                checks++;
                if ((unsigned long) chain[i] != expect[i])
                    fail("long_sum chain (static, in place)", call, job, i);
                expect[i] *= (unsigned long) npes; /* next step: every PE holds the same */
            }
        }
        for (int i = 0; i < GUARD; i++) {
            checks++;
            long guard;
            memset(&guard, SENTINEL_BYTE, sizeof guard);
            if (chain[CHAIN_N + i] != guard)
                fail("long_sum chain guard", call, job, CHAIN_N + i);
        }
        call++;
        shmem_barrier_all();
    }

    if (npes >= 3 && order_sensitive == 0) {
        fprintf(stderr, "reductions: PE %d: no order-sensitive real sum element was checked\n", me);
        errors++;
    }
    shmem_free(source_buf);
    shmem_free(arena0);
    if (errors) {
        fprintf(stderr, "reductions: PE %d: %d of %d checks failed\n", me, errors, checks);
        shmem_global_exit(1);
    }
    printf("reductions: PE %d OK (%d checks, %d order-sensitive real sum elements)\n", me, checks,
           order_sensitive);
    shmem_finalize();
    return 0;
}
