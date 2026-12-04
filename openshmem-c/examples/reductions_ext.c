/* reductions_ext.c — the long double and complex reductions of #84
 * (shmem_longdouble_{max,min,sum,prod}_to_all,
 * shmem_complex{f,d}_{sum,prod}_to_all) over strided, offset, size-1 and
 * non-power-of-two active sets, against a serial reference computed here
 * with the same C `long double` / `_Complex` arithmetic.
 *
 * Same structure as reductions.c: each iteration fills a dest arena with a
 * sentinel, synchronizes once, then runs every routine on every active set
 * this PE belongs to, back-to-back (no barrier between calls, the SAME
 * pSync), each into its own dest region, out of place and in place.
 * nreduce rotates over {0, 1, 7, 1500} per (set, routine); 1500 elements is
 * 24 (long double, complexd) or 12 (complexf) 1 KiB engine chunks with a
 * partial last one. Right after each call this PE checks:
 *   - every element against the serial reference (the documented tree
 *     bracketing of the members' values in member order): long double
 *     compared on its value bytes (10 on x87, all 16 on binary128 — the x87
 *     padding is not a value), complex bit for bit; max/min as
 *     `b > a ? b : a` / `b < a ? b : a` with +0/-0 ties and NaNs in the
 *     values;
 *   - the two guard elements past nreduce keep the sentinel;
 *   - a hash of all of dest's bytes (x87 padding included), gathered from
 *     every member with shmem_fcollect64, is the same on every member
 *     (bit-identical results across PEs).
 * Sum values mix 1, +-2^LDBL_MANT_DIG / 2^24 / 2^53 and small integers so the
 * result depends on the combine order; each type must see at least one
 * element whose reference differs from the reverse-order fold at np >= 3.
 * Then three whole-job anchors that do not depend on the reference:
 *   - long double precision: PE 0 contributes 2^(LDBL_MANT_DIG-1), PE 1
 *     contributes 1: the sum minus 2^(LDBL_MANT_DIG-1) must be exactly 1 (a
 *     combine in double would give 0);
 *   - cross terms: PE 0 contributes 1+2i, PE 1 3+4i, the rest 1+0i: the
 *     complexf and complexd products must be exactly -5+10i;
 *   - C11 Annex G: PE 0 contributes inf+inf*i, PE 1 0+1i, the rest 1+0i:
 *     the complexd product must be an infinity (the plain
 *     (ac-bd)+(ad+bc)i formula gives NaN+NaN*i) and equal the reference.
 * The reference relies on an ISO C build (-std=c11: gcc does not contract
 * a*b-c*d into an FMA), which is how dvm_smoke.sh builds the examples.
 * What it does NOT prove: anything past the PE counts it runs at; on UCX
 * sm a put is complete at the target inside the call, so a missing fence
 * before a signal is not observable here.
 * pSync is initialized as the specification requires but never used by the
 * implementation. Any mismatch exits the job with status 1. */
#include <shmem.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAXPES 64
#define LARGE 1500
#define GUARD 2
#define WRK (LARGE / 2 + 1 + SHMEM_REDUCE_MIN_WRKDATA_SIZE)
#define ITERATIONS 4
#define SENTINEL_BYTE 0xEE
#define NTYPES 3

typedef long double longdouble;
typedef float _Complex complexf;
typedef double _Complex complexd;

/* The value bytes of a long double: x87 extended is 10 bytes + padding. */
#define LD_VALUE_BYTES (LDBL_MANT_DIG == 64 ? 10 : (int) sizeof(long double))

enum { OP_MAX, OP_MIN, OP_SUM, OP_PROD, NOPS };
static const char *op_name[NOPS] = {"max", "min", "sum", "prod"};
static const int counts[4] = {0, 1, 7, LARGE};

static long pSync[SHMEM_REDUCE_SYNC_SIZE];
static long pSync_collect[SHMEM_COLLECT_SYNC_SIZE];
static longdouble pWrk_longdouble[WRK];
static complexf pWrk_complexf[WRK];
static complexd pWrk_complexd[WRK];
static uint64_t my_hash;
static longdouble anchor_ld[2];
static complexf anchor_cf[2];
static complexd anchor_cd[2];

static int npes, me, errors, checks;
static int order_sensitive[NTYPES];
static unsigned char *source_buf;
static longdouble ld_big; /* 2^LDBL_MANT_DIG */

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

static void *bump(unsigned char **arena, size_t bytes) {
    void *p = *arena;
    *arena += (bytes + 15) & ~(size_t) 15;
    return p;
}

static void fail(const char *what, int call, struct set s, int i) {
    if (errors < 10)
        fprintf(stderr, "reductions_ext: PE %d call %d %s set (%d,%d,%d) elem %d mismatch\n", me,
                call, what, s.start, s.log, s.size, i);
    errors++;
}

/* A complex value from its parts (C11 6.2.5p13: an array of two reals). */
#define DEFINE_MAKE(T, R)                                                                     \
    static T make_##T(R re, R im) {                                                           \
        T z;                                                                                  \
        R parts[2] = {re, im};                                                                \
        memcpy(&z, parts, sizeof z);                                                          \
        return z;                                                                             \
    }
DEFINE_MAKE(complexf, float)
DEFINE_MAKE(complexd, double)

/* Element equality as the checks define it. */
static int same_longdouble(const longdouble *a, const longdouble *b) {
    return memcmp(a, b, LD_VALUE_BYTES) == 0;
}
static int same_complexf(const complexf *a, const complexf *b) { return memcmp(a, b, sizeof *a) == 0; }
static int same_complexd(const complexd *a, const complexd *b) { return memcmp(a, b, sizeof *a) == 0; }

/* combine: the left operand is the lower members' value; max/min keep it
 * on ties and on a right NaN (the core's documented real max/min). */
static longdouble combine_longdouble(int op, longdouble a, longdouble b) {
    switch (op) {
    case OP_MAX: return b > a ? b : a;
    case OP_MIN: return b < a ? b : a;
    case OP_SUM: return a + b;
    default: return a * b;
    }
}
static complexf combine_complexf(int op, complexf a, complexf b) { return op == OP_SUM ? a + b : a * b; }
static complexd combine_complexd(int op, complexd a, complexd b) { return op == OP_SUM ? a + b : a * b; }

static longdouble value_longdouble(int op, int call, int pe, int i) {
    uint64_t h = hash4(call, pe, i, op);
    switch (op) {
    case OP_SUM: {
        int m = (int) (h % 3);
        longdouble x = m == 0 ? 1.0L : m == 1 ? ld_big : -ld_big;
        return x * (longdouble) (1 + i % 3) + (longdouble) ((h >> 8) % 4);
    }
    case OP_PROD:
        return ((h >> 20) & 1 ? 1.0L : -1.0L) * (1.0L + (longdouble) ((h >> 8) % 1024) / 4096.0L);
    default:
        if (i % 11 == 0)
            return pe % 2 ? -0.0L : 0.0L;
        if (i % 13 == 0 && pe % 3 == 1)
            return (longdouble) NAN;
        /* + 2^-52: below double's resolution at these magnitudes. */
        return (longdouble) ((int) ((h >> 8) % 2001) - 1000) / 8.0L +
               (longdouble) ((h >> 40) & 1) * 0x1p-52L;
    }
}

#define DEFINE_COMPLEX_VALUE(T, R, BIG)                                                       \
    static R part_##T(int op, uint64_t h, int i) {                                            \
        if (op == OP_SUM) {                                                                   \
            int m = (int) (h % 3);                                                            \
            R x = m == 0 ? (R) 1 : m == 1 ? (R) (BIG) : -(R) (BIG);                           \
            return x * (R) (1 + i % 3) + (R) ((h >> 8) % 4);                                  \
        }                                                                                     \
        return ((h >> 20) & 1 ? (R) 1 : (R) -1) * ((R) 0.5 + (R) ((h >> 8) % 1024) / (R) 4096); \
    }                                                                                         \
    static T value_##T(int op, int call, int pe, int i) {                                     \
        uint64_t h = hash4(call, pe, i, op);                                                  \
        return make_##T(part_##T(op, h, i), part_##T(op, mix(h), i));                         \
    }
DEFINE_COMPLEX_VALUE(complexf, float, 16777216.0f)
DEFINE_COMPLEX_VALUE(complexd, double, 9007199254740992.0)

/* The serial reference: member i's accumulator over its subtree
 * [i, i + lowbit(i)), children i + 2^k folded in ascending order. */
#define DEFINE_REF(T)                                                                         \
    static T ref_##T(int op, const T *vals, int i, int size) {                                \
        T acc = vals[i];                                                                      \
        int limit = i == 0 ? INT_MAX : (i & -i);                                              \
        for (int d = 1; d < limit && i + d < size; d <<= 1)                                   \
            acc = combine_##T(op, acc, ref_##T(op, vals, i + d, size));                       \
        return acc;                                                                           \
    }                                                                                         \
    static T reverse_##T(int op, const T *vals, int size) {                                   \
        T acc = vals[size - 1];                                                               \
        for (int k = size - 2; k >= 0; k--)                                                   \
            acc = combine_##T(op, acc, vals[k]);                                              \
        return acc;                                                                           \
    }
DEFINE_REF(longdouble)
DEFINE_REF(complexf)
DEFINE_REF(complexd)

#define DEFINE_RUN(T, TYPE_INDEX)                                                             \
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
            if (!same_##T(&dest[i], &want))                                                   \
                fail(what, call, s, i);                                                       \
            if (op == OP_SUM && s.size >= 3) {                                                \
                T rev = reverse_##T(op, vals, s.size);                                        \
                if (!same_##T(&rev, &want))                                                   \
                    order_sensitive[TYPE_INDEX]++;                                            \
            }                                                                                 \
        }                                                                                     \
        unsigned char guard[GUARD * sizeof(T)];                                               \
        memset(guard, SENTINEL_BYTE, sizeof guard);                                           \
        checks++;                                                                             \
        if (memcmp(&dest[n], guard, sizeof guard) != 0)                                       \
            fail(what, call, s, n);                                                           \
        if (n > 0) {                                                                          \
            my_hash = fnv(dest, (size_t) n * sizeof(T));                                      \
            shmem_fcollect64(hashes, &my_hash, 1, s.start, s.log, s.size, pSync_collect);     \
            for (int k = 0; k < s.size; k++) {                                                \
                checks++;                                                                     \
                if (hashes[k] != my_hash)                                                     \
                    fail("cross-PE bit identity", call, s, k);                                \
            }                                                                                 \
        }                                                                                     \
    }
DEFINE_RUN(longdouble, 0)
DEFINE_RUN(complexf, 1)
DEFINE_RUN(complexd, 2)

static const fn_longdouble fns_longdouble[NOPS] = {
    shmem_longdouble_max_to_all, shmem_longdouble_min_to_all, shmem_longdouble_sum_to_all,
    shmem_longdouble_prod_to_all};
static const fn_complexf fns_complexf[NOPS] = {NULL, NULL, shmem_complexf_sum_to_all,
                                               shmem_complexf_prod_to_all};
static const fn_complexd fns_complexd[NOPS] = {NULL, NULL, shmem_complexd_sum_to_all,
                                               shmem_complexd_prod_to_all};

static void run(int t, int op, struct set s, int n, int in_place, int call, unsigned char **arena) {
    switch (t) {
    case 0: run_longdouble(fns_longdouble[op], s, op, n, in_place, call, arena); break;
    case 1: run_complexf(fns_complexf[op], s, op, n, in_place, call, arena); break;
    default: run_complexd(fns_complexd[op], s, op, n, in_place, call, arena); break;
    }
}

static int exists(int t, int op) { return t == 0 || op >= OP_SUM; }

/* The whole-job anchors (see the header comment); every PE calls them. */
static void anchors(int call) {
    struct set job = {0, 0, npes};
    if (npes < 2)
        return;
    longdouble half = ld_big / 2; /* 2^(LDBL_MANT_DIG-1) */
    anchor_ld[0] = me == 0 ? half : me == 1 ? 1.0L : 0.0L;
    shmem_longdouble_sum_to_all(anchor_ld, anchor_ld, 1, 0, 0, npes, pWrk_longdouble, pSync);
    checks++;
    if (anchor_ld[0] - half != 1.0L || (double) half + 1.0 != (double) half)
        fail("long double precision anchor", call, job, 0);

    complexf one_f = make_complexf(1, 0);
    complexd one_d = make_complexd(1, 0);
    anchor_cf[0] = me == 0 ? make_complexf(1, 2) : me == 1 ? make_complexf(3, 4) : one_f;
    anchor_cd[0] = me == 0 ? make_complexd(1, 2) : me == 1 ? make_complexd(3, 4) : one_d;
    shmem_complexf_prod_to_all(anchor_cf, anchor_cf, 1, 0, 0, npes, pWrk_complexf, pSync);
    shmem_complexd_prod_to_all(anchor_cd, anchor_cd, 1, 0, 0, npes, pWrk_complexd, pSync);
    complexf want_f = make_complexf(-5, 10);
    complexd want_d = make_complexd(-5, 10);
    checks += 2;
    if (!same_complexf(&anchor_cf[0], &want_f))
        fail("complexf (1+2i)(3+4i) anchor", call, job, 0);
    if (!same_complexd(&anchor_cd[0], &want_d))
        fail("complexd (1+2i)(3+4i) anchor", call, job, 0);

    complexd vals[MAXPES];
    for (int pe = 0; pe < npes; pe++)
        vals[pe] = pe == 0 ? make_complexd(INFINITY, INFINITY) : pe == 1 ? make_complexd(0, 1) : one_d;
    anchor_cd[0] = vals[me];
    shmem_complexd_prod_to_all(anchor_cd, anchor_cd, 1, 0, 0, npes, pWrk_complexd, pSync);
    complexd want = ref_complexd(OP_PROD, vals, 0, npes);
    double parts[2];
    memcpy(parts, &anchor_cd[0], sizeof parts);
    /* The plain formula on (inf+inf*i)(0+1i): both parts NaN. */
    double a = INFINITY, b = INFINITY, c = 0, d = 1;
    volatile double plain_re = a * c - b * d, plain_im = a * d + b * c;
    checks++;
    if (!(isinf(parts[0]) || isinf(parts[1])) || !same_complexd(&anchor_cd[0], &want) ||
        !(isnan(plain_re) && isnan(plain_im)))
        fail("complexd Annex G anchor", call, job, 0);
}

int main(void) {
    for (int i = 0; i < SHMEM_REDUCE_SYNC_SIZE; i++)
        pSync[i] = SHMEM_SYNC_VALUE;
    for (int i = 0; i < SHMEM_COLLECT_SYNC_SIZE; i++)
        pSync_collect[i] = SHMEM_SYNC_VALUE;
    ld_big = 1.0L;
    for (int i = 0; i < LDBL_MANT_DIG; i++)
        ld_big *= 2;
    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes > MAXPES) {
        if (me == 0)
            fprintf(stderr, "reductions_ext: needs at most %d PEs\n", MAXPES);
        shmem_global_exit(1);
    }

    struct set all[] = {
        {0, 0, npes},           {1, 0, npes - 1}, {0, 1, (npes + 1) / 2}, {1, 1, npes / 2},
        {0, 0, 2},              {1, 0, 2},        {0, 2, (npes + 3) / 4}, {me, 0, 1},
    };
    int nsets = (int) (sizeof all / sizeof all[0]);
    size_t per_call = (size_t) (LARGE + GUARD) * 16 + 16 + (size_t) npes * 8 + 16;
    size_t arena_bytes = (size_t) nsets * NTYPES * NOPS * 2 * per_call;
    unsigned char *arena0 = shmem_malloc(arena_bytes);
    source_buf = shmem_malloc((size_t) LARGE * 16);
    if (arena0 == NULL || source_buf == NULL) {
        fprintf(stderr, "reductions_ext: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }

    int call = 0;
    for (int iteration = 0; iteration < ITERATIONS; iteration++) {
        memset(arena0, SENTINEL_BYTE, arena_bytes);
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
        anchors(call++);
        shmem_barrier_all();
    }

    for (int t = 0; t < NTYPES; t++)
        if (npes >= 3 && order_sensitive[t] == 0) {
            fprintf(stderr, "reductions_ext: PE %d: type %d: no order-sensitive sum element\n", me, t);
            errors++;
        }
    shmem_free(source_buf);
    shmem_free(arena0);
    if (errors) {
        fprintf(stderr, "reductions_ext: PE %d: %d of %d checks failed\n", me, errors, checks);
        shmem_global_exit(1);
    }
    printf("reductions_ext: PE %d OK (%d checks, order-sensitive sums: longdouble %d complexf %d "
           "complexd %d, LDBL_MANT_DIG %d)\n",
           me, checks, order_sensitive[0], order_sensitive[1], order_sensitive[2], LDBL_MANT_DIG);
    shmem_finalize();
    return 0;
}
