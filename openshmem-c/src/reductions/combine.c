/* combine.c — the element-wise combine step of the long double and complex
 * reductions (#84, 1.3 §Reductions: shmem_longdouble_{max,min,sum,prod}_to_all,
 * shmem_complex{f,d}_{sum,prod}_to_all).
 *
 * Rust has no type with C's `long double` arithmetic (x87 80-bit extended on
 * x86_64, IEEE binary128 on aarch64) and none with C's `_Complex` multiply,
 * so the core reduction engine (`shmem::reduction`) calls these functions,
 * through the `ReduceElement` impls in extended.rs, for the one step that
 * does arithmetic: acc[k] = acc[k] op other[k]. Everything else — chunking,
 * the tree, the transfers — is the engine's, unchanged.
 *
 * Built by openshmem-c's build.rs (cc crate) with the flags in combine.flags,
 * which tools/reduce_combine_check.sh reuses to check this file on x86_64 and
 * aarch64 without a launcher. The symbols are internal: the cdylib's version
 * script exports only the Rust `shmem_*` entry points.
 *
 * Semantics (the engine's documented ones, for these types):
 *   - max/min: `b > a ? b : a` / `b < a ? b : a` with `a` the left (lower
 *     members') operand, exactly as the core's f32/f64 max/min: ties
 *     (including +0/-0) keep the left value, a NaN on the right is ignored,
 *     a NaN on the left is kept.
 *   - sum: C `+` (component-wise for complex, C11 6.5.6).
 *   - prod: C `*`. For complex operands that is the C11 multiplication with
 *     the Annex G (G.5.1) infinity/NaN recovery the compiler implements by
 *     default (gcc/clang: -fcx-limited-range is off unless -ffast-math):
 *     1.3 §Reductions defines no complex multiply of its own, so the result
 *     is the one a C program computing `a * b` gets. combine.flags disables
 *     FMA contraction so the plain-formula fast path rounds each product, as
 *     an ISO C (-std=c11) build of the caller's reference does.
 * Each function returns 0, or -1 for an op code it does not define (the
 * Rust side never passes one; it asserts the 0).
 */
#include <stddef.h>

/* The Rust-side element layouts (extended.rs: `LongDouble` is
 * `#[repr(C, align(16))] [u8; 16]`, the complex types are
 * `#[repr(transparent)] [f32; 2]` / `[f64; 2]`, C11 6.2.5p13) must match. */
_Static_assert(sizeof(long double) == 16 && _Alignof(long double) == 16,
               "long double is not 16 bytes with 16-byte alignment");
_Static_assert(sizeof(float _Complex) == 8 && _Alignof(float _Complex) == 4,
               "float _Complex is not two floats");
_Static_assert(sizeof(double _Complex) == 16 && _Alignof(double _Complex) == 8,
               "double _Complex is not two doubles");

/* Op codes; extended.rs `op_code` maps `ReduceOp` onto these. */
enum { OPENSHMEM_RS_MAX = 0, OPENSHMEM_RS_MIN = 1, OPENSHMEM_RS_SUM = 2, OPENSHMEM_RS_PROD = 3 };

int openshmem_rs_combine_longdouble(int op, long double *acc, const long double *other, size_t n);
int openshmem_rs_combine_complexf(int op, float _Complex *acc, const float _Complex *other,
                                  size_t n);
int openshmem_rs_combine_complexd(int op, double _Complex *acc, const double _Complex *other,
                                  size_t n);

int openshmem_rs_combine_longdouble(int op, long double *acc, const long double *other, size_t n) {
    size_t k;
    switch (op) {
    case OPENSHMEM_RS_MAX:
        for (k = 0; k < n; k++)
            if (other[k] > acc[k])
                acc[k] = other[k];
        return 0;
    case OPENSHMEM_RS_MIN:
        for (k = 0; k < n; k++)
            if (other[k] < acc[k])
                acc[k] = other[k];
        return 0;
    case OPENSHMEM_RS_SUM:
        for (k = 0; k < n; k++)
            acc[k] = acc[k] + other[k];
        return 0;
    case OPENSHMEM_RS_PROD:
        for (k = 0; k < n; k++)
            acc[k] = acc[k] * other[k];
        return 0;
    default:
        return -1;
    }
}

#define COMBINE_COMPLEX(NAME, T)                                                                   \
    int NAME(int op, T *acc, const T *other, size_t n) {                                           \
        size_t k;                                                                                  \
        switch (op) {                                                                              \
        case OPENSHMEM_RS_SUM:                                                                     \
            for (k = 0; k < n; k++)                                                                \
                acc[k] = acc[k] + other[k];                                                        \
            return 0;                                                                              \
        case OPENSHMEM_RS_PROD:                                                                    \
            for (k = 0; k < n; k++)                                                                \
                acc[k] = acc[k] * other[k];                                                        \
            return 0;                                                                              \
        default:                                                                                   \
            return -1;                                                                             \
        }                                                                                          \
    }

COMBINE_COMPLEX(openshmem_rs_combine_complexf, float _Complex)
COMBINE_COMPLEX(openshmem_rs_combine_complexd, double _Complex)
