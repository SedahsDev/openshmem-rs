/* reduce_combine_driver.c — driver of tools/reduce_combine_check.sh (#84).
 *
 * Links against src/reductions/combine.c (built with combine.flags) and
 * checks its three combine functions on the host's own `long double` (x87
 * 80-bit extended on x86_64, IEEE binary128 on aarch64) and `_Complex`
 * arithmetic, with no launcher and no library:
 *   - the reduction engine's combine schedule (core `reduction` module
 *     docs: member i folds in children i + 2^k, 2^k < lowbit(i), ascending,
 *     each call acc = acc op child over the whole chunk), replayed through
 *     the helper for 1..9 members and 0/1/7/1500 elements, against a
 *     scalar C reference of the same bracketing (long double compared on
 *     its value bytes, complex bit for bit), with +0/-0 ties and NaNs in
 *     the max/min values and order-sensitive sums;
 *   - anchors: a sum that is exact only with more than double's 53-bit
 *     significand; (1+2i)(3+4i) == -5+10i (the cross terms) for complexf
 *     and complexd; Annex G: (inf+inf*i)(0+1i) is an infinity where the
 *     plain formula gives NaN+NaN*i; the documented max/min tie and NaN
 *     rules; an undefined op code is refused with -1.
 * What it does NOT check: the transport, the chunking, or the C entry
 * points — those need a DVM (examples/reductions_ext.c).
 * Exit 0 on success. */
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int openshmem_rs_combine_longdouble(int op, long double *acc, const long double *other, size_t n);
int openshmem_rs_combine_complexf(int op, float _Complex *acc, const float _Complex *other,
                                  size_t n);
int openshmem_rs_combine_complexd(int op, double _Complex *acc, const double _Complex *other,
                                  size_t n);

typedef long double longdouble;
typedef float _Complex complexf;
typedef double _Complex complexd;

enum { OP_MAX, OP_MIN, OP_SUM, OP_PROD }; /* combine.c's op codes */
#define LD_VALUE_BYTES (LDBL_MANT_DIG == 64 ? 10 : (int) sizeof(long double))
#define MAXMEMBERS 9
#define LARGE 1500

static int errors, checks, order_sensitive[3];
static longdouble ld_big;

static void fail(const char *what, int members, int n, int k) {
    if (errors < 10)
        fprintf(stderr, "reduce_combine: %s members=%d n=%d elem %d mismatch\n", what, members, n,
                k);
    errors++;
}

static uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

#define DEFINE_MAKE(T, R)                                                                     \
    static T make_##T(R re, R im) {                                                           \
        T z;                                                                                  \
        R parts[2] = {re, im};                                                                \
        memcpy(&z, parts, sizeof z);                                                          \
        return z;                                                                             \
    }
DEFINE_MAKE(complexf, float)
DEFINE_MAKE(complexd, double)

static int same_longdouble(const longdouble *a, const longdouble *b) {
    return memcmp(a, b, LD_VALUE_BYTES) == 0;
}
static int same_complexf(const complexf *a, const complexf *b) { return memcmp(a, b, sizeof *a) == 0; }
static int same_complexd(const complexd *a, const complexd *b) { return memcmp(a, b, sizeof *a) == 0; }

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

static longdouble value_longdouble(int op, uint64_t h, int m, int k) {
    switch (op) {
    case OP_SUM: {
        int s = (int) (h % 3);
        longdouble x = s == 0 ? 1.0L : s == 1 ? ld_big : -ld_big;
        return x * (longdouble) (1 + k % 3) + (longdouble) ((h >> 8) % 4);
    }
    case OP_PROD:
        return ((h >> 20) & 1 ? 1.0L : -1.0L) * (1.0L + (longdouble) ((h >> 8) % 1024) / 4096.0L);
    default:
        if (k % 11 == 0)
            return m % 2 ? -0.0L : 0.0L;
        if (k % 13 == 0 && m % 3 == 1)
            return (longdouble) NAN;
        return (longdouble) ((int) ((h >> 8) % 2001) - 1000) / 8.0L +
               (longdouble) ((h >> 40) & 1) * 0x1p-52L;
    }
}

#define DEFINE_COMPLEX_VALUE(T, R, BIG)                                                       \
    static R part_##T(int op, uint64_t h, int k) {                                            \
        if (op == OP_SUM) {                                                                   \
            int s = (int) (h % 3);                                                            \
            R x = s == 0 ? (R) 1 : s == 1 ? (R) (BIG) : -(R) (BIG);                           \
            return x * (R) (1 + k % 3) + (R) ((h >> 8) % 4);                                  \
        }                                                                                     \
        return ((h >> 20) & 1 ? (R) 1 : (R) -1) * ((R) 0.5 + (R) ((h >> 8) % 1024) / (R) 4096); \
    }                                                                                         \
    static T value_##T(int op, uint64_t h, int m, int k) {                                    \
        (void) m;                                                                             \
        return make_##T(part_##T(op, h, k), part_##T(op, mix(h), k));                         \
    }
DEFINE_COMPLEX_VALUE(complexf, float, 16777216.0f)
DEFINE_COMPLEX_VALUE(complexd, double, 9007199254740992.0)

/* fold_T: the engine's schedule through the helper; ref_T: the scalar
 * reference of the same bracketing; rev_T: the reverse-order fold. */
#define DEFINE_CHECK(T, HELPER, TYPE_INDEX)                                                   \
    static T vals_##T[MAXMEMBERS][LARGE];                                                     \
    static void fold_##T(int op, int i, int size, int n, T *acc) {                            \
        memcpy(acc, vals_##T[i], (size_t) n * sizeof(T));                                     \
        int limit = i == 0 ? INT_MAX : (i & -i);                                              \
        for (int d = 1; d < limit && i + d < size; d <<= 1) {                                 \
            T *child = malloc((size_t) (n ? n : 1) * sizeof(T));                              \
            fold_##T(op, i + d, size, n, child);                                              \
            if (HELPER(op, acc, child, (size_t) n) != 0)                                      \
                fail(#HELPER " refused a defined op", size, n, -1);                           \
            free(child);                                                                      \
        }                                                                                     \
    }                                                                                         \
    static T ref_##T(int op, int i, int size, int k) {                                        \
        T acc = vals_##T[i][k];                                                               \
        int limit = i == 0 ? INT_MAX : (i & -i);                                              \
        for (int d = 1; d < limit && i + d < size; d <<= 1)                                   \
            acc = combine_##T(op, acc, ref_##T(op, i + d, size, k));                          \
        return acc;                                                                           \
    }                                                                                         \
    static void check_##T(int op, int size, int n, uint64_t seed) {                           \
        for (int m = 0; m < size; m++)                                                        \
            for (int k = 0; k < n; k++)                                                       \
                vals_##T[m][k] = value_##T(op, mix(seed ^ (uint64_t) (m * 1000003 + k)), m, k); \
        T *acc = malloc((size_t) (n ? n : 1) * sizeof(T));                                    \
        fold_##T(op, 0, size, n, acc);                                                        \
        for (int k = 0; k < n; k++) {                                                         \
            T want = ref_##T(op, 0, size, k);                                                 \
            checks++;                                                                         \
            if (!same_##T(&acc[k], &want))                                                    \
                fail(#T " tree fold", size, n, k);                                            \
            if (op == OP_SUM && size >= 3) {                                                  \
                T rev = vals_##T[size - 1][k];                                                \
                for (int m = size - 2; m >= 0; m--)                                           \
                    rev = combine_##T(op, rev, vals_##T[m][k]);                               \
                if (!same_##T(&rev, &want))                                                   \
                    order_sensitive[TYPE_INDEX]++;                                            \
            }                                                                                 \
        }                                                                                     \
        free(acc);                                                                            \
    }
DEFINE_CHECK(longdouble, openshmem_rs_combine_longdouble, 0)
DEFINE_CHECK(complexf, openshmem_rs_combine_complexf, 1)
DEFINE_CHECK(complexd, openshmem_rs_combine_complexd, 2)

static void anchors(void) {
    /* More than double's significand: 2^(MANT-1) + 1 is exact. */
    longdouble half = ld_big / 2, a[1] = {half}, b[1] = {1.0L};
    openshmem_rs_combine_longdouble(OP_SUM, a, b, 1);
    checks++;
    if (a[0] - half != 1.0L || (double) half + 1.0 != (double) half)
        fail("long double precision anchor", 2, 1, 0);

    /* max/min: ties and a right NaN keep the left value; a left NaN stays. */
    longdouble l[4] = {0.0L, 1.0L, (longdouble) NAN, -0.0L};
    longdouble r[4] = {-0.0L, (longdouble) NAN, 5.0L, 0.0L};
    longdouble mx[4], mn[4];
    memcpy(mx, l, sizeof l);
    memcpy(mn, l, sizeof l);
    openshmem_rs_combine_longdouble(OP_MAX, mx, r, 4);
    openshmem_rs_combine_longdouble(OP_MIN, mn, r, 4);
    for (int k = 0; k < 4; k++) {
        checks += 2;
        if (!same_longdouble(&mx[k], &l[k]))
            fail("long double max tie/NaN rule", 2, 4, k);
        if (!same_longdouble(&mn[k], &l[k]))
            fail("long double min tie/NaN rule", 2, 4, k);
    }

    /* Cross terms. */
    complexf f[1] = {make_complexf(1, 2)}, g[1] = {make_complexf(3, 4)}, wf = make_complexf(-5, 10);
    complexd d[1] = {make_complexd(1, 2)}, e[1] = {make_complexd(3, 4)}, wd = make_complexd(-5, 10);
    openshmem_rs_combine_complexf(OP_PROD, f, g, 1);
    openshmem_rs_combine_complexd(OP_PROD, d, e, 1);
    checks += 2;
    if (!same_complexf(&f[0], &wf))
        fail("complexf (1+2i)(3+4i) anchor", 2, 1, 0);
    if (!same_complexd(&d[0], &wd))
        fail("complexd (1+2i)(3+4i) anchor", 2, 1, 0);

    /* Annex G. */
    complexd x[1] = {make_complexd(INFINITY, INFINITY)}, y[1] = {make_complexd(0, 1)};
    openshmem_rs_combine_complexd(OP_PROD, x, y, 1);
    double parts[2];
    memcpy(parts, x, sizeof parts);
    volatile double p = INFINITY, q = INFINITY, c = 0, s = 1;
    double plain_re = p * c - q * s, plain_im = p * s + q * c;
    checks++;
    if (!(isinf(parts[0]) || isinf(parts[1])) || !(isnan(plain_re) && isnan(plain_im)))
        fail("complexd Annex G anchor", 2, 1, 0);
    complexf u[1] = {make_complexf(INFINITY, INFINITY)}, v[1] = {make_complexf(0, 1)};
    openshmem_rs_combine_complexf(OP_PROD, u, v, 1);
    float fparts[2];
    memcpy(fparts, u, sizeof fparts);
    checks++;
    if (!(isinf(fparts[0]) || isinf(fparts[1])))
        fail("complexf Annex G anchor", 2, 1, 0);

    /* Undefined op codes are refused. */
    checks++;
    if (openshmem_rs_combine_longdouble(-1, a, b, 1) != -1 ||
        openshmem_rs_combine_longdouble(4, a, b, 1) != -1 ||
        openshmem_rs_combine_complexf(OP_MAX, f, g, 1) != -1 ||
        openshmem_rs_combine_complexd(OP_MIN, d, e, 1) != -1)
        fail("undefined op code accepted", 2, 1, 0);
}

int main(void) {
    static const int counts[4] = {0, 1, 7, LARGE};
    ld_big = 1.0L;
    for (int i = 0; i < LDBL_MANT_DIG; i++)
        ld_big *= 2;
    uint64_t seed = 1;
    for (int size = 1; size <= MAXMEMBERS; size++)
        for (int c = 0; c < 4; c++) {
            for (int op = OP_MAX; op <= OP_PROD; op++)
                check_longdouble(op, size, counts[c], seed++);
            for (int op = OP_SUM; op <= OP_PROD; op++) {
                check_complexf(op, size, counts[c], seed++);
                check_complexd(op, size, counts[c], seed++);
            }
        }
    anchors();
    for (int t = 0; t < 3; t++)
        if (order_sensitive[t] == 0) {
            fprintf(stderr, "reduce_combine: type %d: no order-sensitive sum element\n", t);
            errors++;
        }
    if (errors) {
        fprintf(stderr, "reduce_combine: %d of %d checks failed\n", errors, checks);
        return 1;
    }
    printf("reduce_combine: OK (%d checks, LDBL_MANT_DIG %d, order-sensitive sums: longdouble %d "
           "complexf %d complexd %d)\n",
           checks, LDBL_MANT_DIG, order_sensitive[0], order_sensitive[1], order_sensitive[2]);
    return 0;
}
