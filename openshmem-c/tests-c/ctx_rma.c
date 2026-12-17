/* ctx_rma.c — the OpenSHMEM 1.4 context RMA routines (slice 19, #146).
 *
 * Every shmem_ctx_* routine of §shmem_put, §shmem_get, §shmem_put_nbi,
 * §shmem_get_nbi, §shmem_iput, §shmem_iget, §shmem_p and §shmem_g: the 24
 * TYPENAMEs of Table stdrmatypes x 8, the sized forms (8/16/32/64/128) x 6
 * and the four mem forms, 226 symbols. On main this file does not link.
 *
 * Modes (argv[1]):
 *
 *   ok     Every routine on SHMEM_CTX_DEFAULT and on two created contexts
 *          (options 0, and PRIVATE|NOSTORE). Each PE writes its right
 *          neighbour's symmetric arrays and reads its right neighbour's
 *          source arrays. The ops go into regions separated by sentinel
 *          elements, with per-byte patterns that differ by PE, type,
 *          context and element. So a wrong width (too few or too many
 *          bytes), a wrong element, PE, context region or stride, or a
 *          mangled by-value argument or result shows up as a byte
 *          mismatch. For long double, p/g compare the value bytes only
 *          (10 on x86_64; the 6 padding bytes do not travel through st(0)).
 *          Zero-count calls with stack pointers must be no-ops. Created
 *          contexts are completed with shmem_ctx_quiet(c), the default
 *          one with shmem_quiet(), before the publishing barrier. Also
 *          covered: the C11 ctx-arity generics (shmem_put(ctx, ...), ...)
 *          compile, link and move the right data, and shmem_uint64_put
 *          (no ctx) still works. Any transport.
 *          It does NOT show that a created context's op travels on that
 *          context. A routine that ignored its ctx would pass "ok", since
 *          the program quiets every context before the barrier. "scope"
 *          is the row that shows it.
 *
 *   scope  The completion scope, with a stalled target (the #170/#171
 *          Rust tests' design): PE n-1 stops making library calls. PE 0
 *          posts shmem_ctx_uint64_put_nbi on ctx A to it and times
 *          shmem_quiet() and then shmem_ctx_quiet(A).
 *          - shmem_quiet() must return fast (< 1 s): the put on ctx A is
 *            not its business. A shmem_quiet that flushed every context
 *            would wait for the stalled PE and fail here.
 *          - shmem_ctx_quiet(A) must wait (>= 1 s) for the stalled PE, so
 *            the put was still incomplete when shmem_quiet() returned.
 *          - The stalled PE, after its stall and before any library call,
 *            must NOT see the value. After shmem_ctx_quiet(A) and a
 *            barrier it must see it.
 *          A second phase does the same with the no-ctx
 *          shmem_uint64_put_nbi. shmem_ctx_quiet(A) must return fast (that
 *          put is not A's), and shmem_quiet() must wait for the stalled PE.
 *          It uses put_nbi, not a blocking put, because a blocking put may
 *          wait for the target inside the call (libfabric delivery
 *          complete), which would leave nothing for either quiet to
 *          discriminate. The blocking shmem_uint64_put "still works" is in
 *          the "ok" row.
 *          The row has teeth only where a put waits for the TARGET's
 *          progress: UCX_TLS=tcp,self, or FI_PROVIDER='tcp;ofi_rxm' with
 *          manual progress, and no progress thread (dvm_smoke.sh runs it
 *          that way). On shared memory (UCX sm/cma) the put lands in-call.
 *          The stalled PE's "not visible yet" check then fails, so the
 *          row refuses to pass vacuously instead of reporting a
 *          meaningless PASS.
 *
 *   <usage mode>  One invalid call on PE 0; the job must end inside it
 *          with one "openshmem: <routine>: usage error: ..." line
 *          (tools/dvm_smoke.sh checks each mode). An invalid or destroyed
 *          handle is refused exactly as shmem_ctx_quiet refuses it, zero
 *          counts included. Strides below 1 are fatal on ctx iput and iget
 *          alike, zero counts and SHMEM_CTX_DEFAULT included.
 */
#define _POSIX_C_SOURCE 200809L /* clock_gettime, nanosleep under -std=c11 */

#include <float.h>
#include <shmem.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* v1.4 Table stdrmatypes, in table order: X(C type, TYPENAME). Pinned to
 * openshmem-c/src/rma/ctx.rs's rows by its unit test. */
#define CTX_TYPES(X) \
    X(float, float) \
    X(double, double) \
    X(long double, longdouble) \
    X(char, char) \
    X(signed char, schar) \
    X(short, short) \
    X(int, int) \
    X(long, long) \
    X(long long, longlong) \
    X(unsigned char, uchar) \
    X(unsigned short, ushort) \
    X(unsigned int, uint) \
    X(unsigned long, ulong) \
    X(unsigned long long, ulonglong) \
    X(int8_t, int8) \
    X(int16_t, int16) \
    X(int32_t, int32) \
    X(int64_t, int64) \
    X(uint8_t, uint8) \
    X(uint16_t, uint16) \
    X(uint32_t, uint32) \
    X(uint64_t, uint64) \
    X(size_t, size) \
    X(ptrdiff_t, ptrdiff)

/* The sized forms: X(BITS, BYTES). */
#define CTX_SIZES(X) \
    X(8, 1) \
    X(16, 2) \
    X(32, 4) \
    X(64, 8) \
    X(128, 16)

#define NCTX 3
#define DST_N 15 /* layout below */
#define SRC_N 12
#define SENT 0xA5
#define GTAG 9 /* pattern tag of the source arrays the gets read */

#if LDBL_MANT_DIG == 64
#define LD_VALUE_BYTES 10 /* x87 80-bit value in a 16-byte object */
#else
#define LD_VALUE_BYTES sizeof(long double)
#endif
/* The bytes of a T that a by-value argument or result carries. */
#define VALUE_BYTES(T) _Generic((T) 0, long double: (size_t) LD_VALUE_BYTES, default: sizeof(T))

static int me, npes, left, right;
static shmem_ctx_t ctxs[NCTX];
static const char *const ctx_name[NCTX] = {"SHMEM_CTX_DEFAULT", "ctx(0)", "ctx(PRIVATE|NOSTORE)"};
static long zero_flag; /* symmetric (data segment), never changed */

#define FAIL(...)                                                   \
    do {                                                            \
        fprintf(stderr, "ctx_rma FAIL: PE %d: ", me);               \
        fprintf(stderr, __VA_ARGS__);                               \
        fprintf(stderr, "\n");                                      \
        fflush(stderr);                                             \
        shmem_global_exit(1);                                       \
    } while (0)

/* Byte b of element k of PE pe's pattern for (salt, tag): differs in every
 * argument, never the sentinel byte. */
static unsigned char pat(int pe, unsigned salt, int tag, int k, size_t b) {
    unsigned v = (unsigned) pe * 0x9e37u + salt * 0x85ebu + (unsigned) tag * 0xc2b3u
                 + (unsigned) k * 0x27d5u + (unsigned) b * 0x1657u;
    v ^= v >> 7;
    v *= 0x2545u;
    v ^= v >> 9;
    unsigned char c = (unsigned char) v;
    return c == SENT ? (unsigned char) ~SENT : c;
}

static void fill_elem(void *e, size_t size, int pe, unsigned salt, int tag, int k) {
    unsigned char *p = e;
    for (size_t b = 0; b < size; b++)
        p[b] = pat(pe, salt, tag, k, b);
}

static unsigned name_salt(const char *s) {
    unsigned h = 2166136261u;
    while (*s)
        h = (h ^ (unsigned char) *s++) * 16777619u;
    return h;
}

/* The p/g value: pattern bytes, except a real number for long double (an
 * arbitrary 80-bit pattern need not be a valid x87 value). */
static void make_bytes(void *out, size_t size, int pe, unsigned salt, int tag) {
    fill_elem(out, size, pe, salt, tag, 99);
}
static void make_ld(void *out, size_t size, int pe, unsigned salt, int tag) {
    long double v = (long double) (pe * 1000 + tag) + (long double) (salt % 1021u) / 1024.0L + 0.125L;
    (void) size;
    memset(out, 0, sizeof v);
    memcpy(out, &v, sizeof v);
}
#define MAKE_VALUE(T, ptr, pe, salt, tag) \
    _Generic((T) 0, long double: make_ld, default: make_bytes)((ptr), sizeof(T), (pe), (salt), (tag))

static void expect_elem(const char *name, int ci, const char *what, const void *got, size_t size,
                        int owner, unsigned salt, int tag, int k) {
    unsigned char want[16];
    fill_elem(want, size, owner, salt, tag, k);
    if (memcmp(got, want, size) != 0) {
        const unsigned char *g = got;
        FAIL("%s on %s: %s: element %d has %02x%02x.. want %02x%02x.. (from PE %d)", name,
             ctx_name[ci], what, k, g[0], size > 1 ? g[1] : 0, want[0], size > 1 ? want[1] : 0,
             owner);
    }
}

static void expect_sentinel(const char *name, int ci, const char *what, const void *got,
                            size_t size) {
    const unsigned char *g = got;
    for (size_t b = 0; b < size; b++)
        if (g[b] != SENT)
            FAIL("%s on %s: %s: a sentinel byte was overwritten (%02x): the transfer "
                 "wrote outside its elements",
                 name, ctx_name[ci], what, g[b]);
}

/* dst layout (elements), per context region, written by the LEFT PE:
 *   [0..4)  put of loc[0..4)        [4]  sentinel
 *   [5]     p                       [6]  sentinel
 *   [7],[9] iput dst=2 sst=3 n=2 of loc[0], loc[3]; [8], [10] sentinels
 *   [11..14) put_nbi of loc[1..4)   [14] sentinel
 * src (owned, read by the LEFT PE): pattern tag GTAG, [4] the g value.
 * gets into local buffers, from the RIGHT PE:
 *   back_g[0..4) = src[0..4), back_g[4] sentinel
 *   back_i[0], back_i[2] = src[5], src[8] (iget dst=2 sst=3 n=2); [1], [3] sentinels
 *   back_n[0..3) = src[9..12) (get_nbi), back_n[3] sentinel */
static void check_dst(const char *name, int ci, const unsigned char *d, size_t size,
                      unsigned salt, const void *pwant, size_t vbytes) {
    for (int k = 0; k < 4; k++)
        expect_elem(name, ci, "put", d + (size_t) k * size, size, left, salt, ci, k);
    expect_sentinel(name, ci, "put", d + 4 * size, size);
    if (pwant != NULL) {
        if (memcmp(d + 5 * size, pwant, vbytes) != 0)
            FAIL("%s on %s: p: wrong value bytes (from PE %d)", name, ctx_name[ci], left);
    } else {
        expect_sentinel(name, ci, "(no p for sized forms)", d + 5 * size, size);
    }
    expect_sentinel(name, ci, "p", d + 6 * size, size);
    expect_elem(name, ci, "iput", d + 7 * size, size, left, salt, ci, 0);
    expect_sentinel(name, ci, "iput (dst stride gap)", d + 8 * size, size);
    expect_elem(name, ci, "iput", d + 9 * size, size, left, salt, ci, 3);
    expect_sentinel(name, ci, "iput", d + 10 * size, size);
    for (int k = 1; k < 4; k++)
        expect_elem(name, ci, "put_nbi", d + (size_t) (10 + k) * size, size, left, salt, ci, k);
    expect_sentinel(name, ci, "put_nbi", d + 14 * size, size);
}

static void check_back(const char *name, int ci, size_t size, unsigned salt,
                       const unsigned char *back_g, const unsigned char *back_i,
                       const unsigned char *back_n) {
    for (int k = 0; k < 4; k++)
        expect_elem(name, ci, "get", back_g + (size_t) k * size, size, right, salt, GTAG, k);
    expect_sentinel(name, ci, "get", back_g + 4 * size, size);
    expect_elem(name, ci, "iget", back_i, size, right, salt, GTAG, 5);
    expect_sentinel(name, ci, "iget (dst stride gap)", back_i + size, size);
    expect_elem(name, ci, "iget", back_i + 2 * size, size, right, salt, GTAG, 8);
    expect_sentinel(name, ci, "iget", back_i + 3 * size, size);
    for (int k = 0; k < 3; k++)
        expect_elem(name, ci, "get_nbi", back_n + (size_t) k * size, size, right, salt, GTAG,
                    9 + k);
    expect_sentinel(name, ci, "get_nbi", back_n + 3 * size, size);
}

/* Complete context ci's operations: shmem_ctx_quiet for a created context,
 * the no-ctx shmem_quiet for SHMEM_CTX_DEFAULT. */
static void complete(int ci) {
    if (ci == 0)
        shmem_quiet();
    else
        shmem_ctx_quiet(ctxs[ci]);
}

/* One typed row: all eight routines on every context. */
#define TYPE_CASE(T, NAME)                                                                   \
    static void case_##NAME(void) {                                                         \
        const char *name = "shmem_ctx_" #NAME;                                              \
        const unsigned salt = name_salt(#NAME);                                             \
        T *dst = shmem_malloc(NCTX * DST_N * sizeof(T));                                    \
        T *src = shmem_malloc(SRC_N * sizeof(T));                                           \
        if (dst == NULL || src == NULL)                                                     \
            FAIL("%s: shmem_malloc failed", name);                                          \
        memset(dst, SENT, NCTX * DST_N * sizeof(T));                                        \
        for (int k = 0; k < SRC_N; k++)                                                     \
            fill_elem(&src[k], sizeof(T), me, salt, GTAG, k);                               \
        MAKE_VALUE(T, &src[4], me, salt, GTAG);                                             \
        shmem_barrier_all();                                                                \
        for (int ci = 0; ci < NCTX; ci++) {                                                 \
            shmem_ctx_t c = ctxs[ci];                                                       \
            T *rdst = &dst[ci * DST_N];                                                     \
            T loc[4], pval, ggot, gwant, back_g[5], back_i[4], back_n[4];                   \
            for (int k = 0; k < 4; k++)                                                     \
                fill_elem(&loc[k], sizeof(T), me, salt, ci, k);                             \
            MAKE_VALUE(T, &pval, me, salt, ci);                                             \
            MAKE_VALUE(T, &gwant, right, salt, GTAG);                                       \
            memset(back_g, SENT, sizeof back_g);                                            \
            memset(back_i, SENT, sizeof back_i);                                            \
            memset(back_n, SENT, sizeof back_n);                                            \
            shmem_ctx_##NAME##_put(c, &rdst[0], loc, 4, right);                             \
            shmem_ctx_##NAME##_p(c, &rdst[5], pval, right);                                 \
            shmem_ctx_##NAME##_iput(c, &rdst[7], loc, 2, 3, 2, right);                      \
            shmem_ctx_##NAME##_put_nbi(c, &rdst[11], &loc[1], 3, right);                    \
            shmem_ctx_##NAME##_get(c, back_g, src, 4, right);                               \
            ggot = shmem_ctx_##NAME##_g(c, &src[4], right);                                 \
            shmem_ctx_##NAME##_iget(c, back_i, &src[5], 2, 3, 2, right);                    \
            shmem_ctx_##NAME##_get_nbi(c, back_n, &src[9], 3, right);                       \
            /* Zero counts: no-ops, whatever the (here non-symmetric) pointers. */          \
            shmem_ctx_##NAME##_put(c, loc, loc, 0, right);                                  \
            shmem_ctx_##NAME##_get(c, loc, loc, 0, right);                                  \
            shmem_ctx_##NAME##_put_nbi(c, loc, loc, 0, right);                              \
            shmem_ctx_##NAME##_get_nbi(c, loc, loc, 0, right);                              \
            shmem_ctx_##NAME##_iput(c, loc, loc, 3, 2, 0, right);                           \
            shmem_ctx_##NAME##_iget(c, loc, loc, 2, 3, 0, right);                           \
            complete(ci);                                                                   \
            check_back(name, ci, sizeof(T), salt, (const unsigned char *) back_g,           \
                       (const unsigned char *) back_i, (const unsigned char *) back_n);     \
            if (memcmp(&ggot, &gwant, VALUE_BYTES(T)) != 0)                                 \
                FAIL("%s on %s: g: wrong value bytes (from PE %d)", name, ctx_name[ci],     \
                     right);                                                                \
        }                                                                                   \
        shmem_barrier_all();                                                                \
        for (int ci = 0; ci < NCTX; ci++) {                                                 \
            T pwant;                                                                        \
            MAKE_VALUE(T, &pwant, left, salt, ci);                                          \
            check_dst(name, ci, (const unsigned char *) &dst[ci * DST_N], sizeof(T), salt,  \
                      &pwant, VALUE_BYTES(T));                                              \
        }                                                                                   \
        shmem_barrier_all();                                                                \
        shmem_free(src);                                                                    \
        shmem_free(dst);                                                                    \
    }

/* One sized row: the six routines on every context (no p/g). */
#define SIZE_CASE(BITS, BYTES)                                                               \
    static void size_##BITS(void) {                                                         \
        const char *name = "shmem_ctx_*" #BITS;                                             \
        const unsigned salt = name_salt("size" #BITS);                                      \
        unsigned char *dst = shmem_malloc(NCTX * DST_N * BYTES);                            \
        unsigned char *src = shmem_malloc(SRC_N * BYTES);                                   \
        if (dst == NULL || src == NULL)                                                     \
            FAIL("%s: shmem_malloc failed", name);                                          \
        memset(dst, SENT, NCTX * DST_N * BYTES);                                            \
        for (int k = 0; k < SRC_N; k++)                                                     \
            fill_elem(src + k * BYTES, BYTES, me, salt, GTAG, k);                           \
        shmem_barrier_all();                                                                \
        for (int ci = 0; ci < NCTX; ci++) {                                                 \
            shmem_ctx_t c = ctxs[ci];                                                       \
            unsigned char *rdst = dst + ci * DST_N * BYTES;                                 \
            unsigned char loc[4 * BYTES], back_g[5 * BYTES], back_i[4 * BYTES],             \
                back_n[4 * BYTES];                                                          \
            for (int k = 0; k < 4; k++)                                                     \
                fill_elem(loc + k * BYTES, BYTES, me, salt, ci, k);                         \
            memset(back_g, SENT, sizeof back_g);                                            \
            memset(back_i, SENT, sizeof back_i);                                            \
            memset(back_n, SENT, sizeof back_n);                                            \
            shmem_ctx_put##BITS(c, rdst, loc, 4, right);                                    \
            shmem_ctx_iput##BITS(c, rdst + 7 * BYTES, loc, 2, 3, 2, right);                 \
            shmem_ctx_put##BITS##_nbi(c, rdst + 11 * BYTES, loc + BYTES, 3, right);         \
            shmem_ctx_get##BITS(c, back_g, src, 4, right);                                  \
            shmem_ctx_iget##BITS(c, back_i, src + 5 * BYTES, 2, 3, 2, right);               \
            shmem_ctx_get##BITS##_nbi(c, back_n, src + 9 * BYTES, 3, right);                \
            shmem_ctx_put##BITS(c, loc, loc, 0, right);                                     \
            shmem_ctx_get##BITS(c, loc, loc, 0, right);                                     \
            shmem_ctx_put##BITS##_nbi(c, loc, loc, 0, right);                               \
            shmem_ctx_get##BITS##_nbi(c, loc, loc, 0, right);                               \
            shmem_ctx_iput##BITS(c, loc, loc, 1, 1, 0, right);                              \
            shmem_ctx_iget##BITS(c, loc, loc, 2, 2, 0, right);                              \
            complete(ci);                                                                   \
            check_back(name, ci, BYTES, salt, back_g, back_i, back_n);                      \
        }                                                                                   \
        shmem_barrier_all();                                                                \
        for (int ci = 0; ci < NCTX; ci++)                                                   \
            check_dst(name, ci, dst + ci * DST_N * BYTES, BYTES, salt, NULL, 0);            \
        shmem_barrier_all();                                                                \
        shmem_free(src);                                                                    \
        shmem_free(dst);                                                                    \
    }

CTX_TYPES(TYPE_CASE)
CTX_SIZES(SIZE_CASE)

/* The mem forms: odd byte counts, so an element-size error shows. */
static void check_mem(void) {
    const char *name = "shmem_ctx_*mem*";
    const unsigned salt = name_salt("mem");
    enum { MEM_N = 32 };
    unsigned char *dst = shmem_malloc(NCTX * MEM_N);
    unsigned char *src = shmem_malloc(MEM_N);
    if (dst == NULL || src == NULL)
        FAIL("%s: shmem_malloc failed", name);
    memset(dst, SENT, NCTX * MEM_N);
    fill_elem(src, MEM_N, me, salt, GTAG, 0);
    shmem_barrier_all();
    for (int ci = 0; ci < NCTX; ci++) {
        shmem_ctx_t c = ctxs[ci];
        unsigned char loc[MEM_N], back[MEM_N], back_n[MEM_N], want[MEM_N];
        fill_elem(loc, MEM_N, me, salt, ci, 0);
        memset(back, SENT, sizeof back);
        memset(back_n, SENT, sizeof back_n);
        shmem_ctx_putmem(c, dst + ci * MEM_N, loc, 13, right);          /* [0..13) */
        shmem_ctx_putmem_nbi(c, dst + ci * MEM_N + 16, loc + 3, 7, right); /* [16..23) */
        shmem_ctx_getmem(c, back, src + 1, 11, right);                   /* back[0..11) */
        shmem_ctx_getmem_nbi(c, back_n, src + 20, 5, right);             /* back_n[0..5) */
        shmem_ctx_putmem(c, loc, loc, 0, right);
        shmem_ctx_getmem(c, loc, loc, 0, right);
        shmem_ctx_putmem_nbi(c, loc, loc, 0, right);
        shmem_ctx_getmem_nbi(c, loc, loc, 0, right);
        complete(ci);
        fill_elem(want, MEM_N, right, salt, GTAG, 0);
        if (memcmp(back, want + 1, 11) != 0 || back[11] != SENT)
            FAIL("%s on %s: shmem_ctx_getmem: wrong bytes", name, ctx_name[ci]);
        if (memcmp(back_n, want + 20, 5) != 0 || back_n[5] != SENT)
            FAIL("%s on %s: shmem_ctx_getmem_nbi: wrong bytes", name, ctx_name[ci]);
    }
    shmem_barrier_all();
    for (int ci = 0; ci < NCTX; ci++) {
        const unsigned char *d = dst + ci * MEM_N;
        unsigned char want[MEM_N];
        fill_elem(want, MEM_N, left, salt, ci, 0);
        if (memcmp(d, want, 13) != 0 || d[13] != SENT)
            FAIL("%s on %s: shmem_ctx_putmem: wrong bytes", name, ctx_name[ci]);
        if (memcmp(d + 16, want + 3, 7) != 0 || d[15] != SENT || d[23] != SENT)
            FAIL("%s on %s: shmem_ctx_putmem_nbi: wrong bytes", name, ctx_name[ci]);
    }
    shmem_barrier_all();
    shmem_free(src);
    shmem_free(dst);
}

/* The C11 ctx-arity generics (shmem.h, #128) on ctx A: each must select
 * the shmem_ctx_<TYPE>_* routine of its second argument's type (a wrong
 * selection does not compile under -Werror: shmem_ctx_t is a distinct
 * pointer type), and the data must arrive. Then the no-ctx
 * shmem_uint64_put on the default context. */
static void check_generics(void) {
    int *ia = shmem_malloc(8 * sizeof(int));
    double *da = shmem_malloc(2 * sizeof(double));
    long double *la = shmem_malloc(2 * sizeof(long double));
    unsigned char *ua = shmem_malloc(8);
    uint64_t *qa = shmem_malloc(sizeof(uint64_t));
    if (!ia || !da || !la || !ua || !qa)
        FAIL("generics: shmem_malloc failed");
    shmem_ctx_t a = ctxs[1];
    for (int k = 0; k < 8; k++)
        ia[k] = -1;
    da[0] = da[1] = -1.0;
    la[0] = la[1] = -1.0L;
    memset(ua, SENT, 8);
    *qa = 0;
    shmem_barrier_all();
    int iv[3] = {1000 * me + 1, -(1000 * me + 2), 1000 * me + 3};
    unsigned char uv[3] = {(unsigned char) (me + 0x40), 0x80, 0xff};
    shmem_put(a, &ia[0], iv, 2, right);                    /* ia[0..2) */
    shmem_iput(a, &ia[3], iv, 2, 2, 2, right);             /* ia[3], ia[5] = iv[0], iv[2] */
    shmem_put_nbi(a, &ia[6], &iv[1], 1, right);            /* ia[6] */
    shmem_p(a, &da[0], 0.5 + me, right);
    shmem_p(a, &la[0], 0.25L + me, right);
    shmem_put(a, ua, uv, 3, right);
    shmem_ctx_quiet(a);
    uint64_t qv = 0xfedcba9876543210ULL ^ (uint64_t) me;
    shmem_uint64_put(qa, &qv, 1, right); /* no ctx: the default context */
    shmem_barrier_all();                 /* completes the default context */
    if (ia[0] != 1000 * left + 1 || ia[1] != -(1000 * left + 2) || ia[2] != -1
        || ia[3] != 1000 * left + 1 || ia[4] != -1 || ia[5] != 1000 * left + 3
        || ia[6] != -(1000 * left + 2) || ia[7] != -1)
        FAIL("generics: shmem_put/shmem_iput/shmem_put_nbi(ctx, int *) wrong data");
    if (da[0] != 0.5 + left || da[1] != -1.0 || la[0] != 0.25L + left || la[1] != -1.0L)
        FAIL("generics: shmem_p(ctx, double / long double) wrong data");
    if (ua[0] != (unsigned char) (left + 0x40) || ua[1] != 0x80 || ua[2] != 0xff
        || ua[3] != SENT)
        FAIL("generics: shmem_put(ctx, unsigned char *) wrong data");
    if (*qa != (0xfedcba9876543210ULL ^ (uint64_t) left))
        FAIL("shmem_uint64_put (no ctx) wrong data");
    int ib[4] = {0, 0, 0, 0}, in[2] = {0, 0};
    shmem_get(a, ib, &ia[0], 2, right);
    shmem_iget(a, &ib[2], &ia[3], 1, 2, 2, right); /* ib[2], ib[3] = ia[3], ia[5] */
    shmem_get_nbi(a, in, &ia[6], 1, right);
    double dg = shmem_g(a, &da[0], right);
    long double lg = shmem_g(a, &la[0], right);
    shmem_ctx_quiet(a);
    /* The right PE's arrays hold what this PE (its left) put. */
    if (ib[0] != 1000 * me + 1 || ib[1] != -(1000 * me + 2) || ib[2] != 1000 * me + 1
        || ib[3] != 1000 * me + 3 || in[0] != -(1000 * me + 2))
        FAIL("generics: shmem_get/shmem_iget/shmem_get_nbi(ctx, int *) wrong data");
    if (dg != 0.5 + me || lg != 0.25L + me)
        FAIL("generics: shmem_g(ctx, double / long double) wrong data");
    shmem_barrier_all();
    shmem_free(qa);
    shmem_free(ua);
    shmem_free(la);
    shmem_free(da);
    shmem_free(ia);
}

static void check_ok(void) {
    ctxs[0] = SHMEM_CTX_DEFAULT;
    if (shmem_ctx_create(0, &ctxs[1]) != 0
        || shmem_ctx_create(SHMEM_CTX_PRIVATE | SHMEM_CTX_NOSTORE, &ctxs[2]) != 0)
        FAIL("shmem_ctx_create failed");
#define RUN_TYPE(T, NAME) case_##NAME();
#define RUN_SIZE(BITS, BYTES) size_##BITS();
    CTX_TYPES(RUN_TYPE)
    CTX_SIZES(RUN_SIZE)
    check_mem();
    check_generics();
    shmem_ctx_destroy(ctxs[2]);
    shmem_ctx_destroy(ctxs[1]);
    printf("ctx_rma ok: PE %d: 24 types x 8 + 5 sizes x 6 + 4 mem routines on 3 contexts, "
           "C11 ctx generics, shmem_uint64_put\n",
           me);
}

/* ---- scope ---------------------------------------------------------- */

#define STALL_S 3.0  /* the stalled PE makes no library call this long */
#define WINDOW_S 0.3 /* ... after progressing this long */
#define FAST_S 1.0   /* a completion that did not wait for the stalled PE */

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + (double) t.tv_nsec / 1e9;
}

static void sleep_s(double s) {
    struct timespec t = {(time_t) s, (long) ((s - (double) (time_t) s) * 1e9)};
    while (nanosleep(&t, &t) != 0) {
    }
}

/* Drive progress (one worker round per shmem_long_test) without issuing an
 * operation of our own. */
static void progress_for(double s) {
    double end = now_s() + s;
    while (now_s() < end)
        (void) shmem_long_test(&zero_flag, SHMEM_CMP_NE, 0);
}

/* The stalled PE's half of one phase: progress, then no library call for
 * STALL_S; the word must not have arrived by then (nothing progressed it). */
static void stall(volatile uint64_t *word, const char *what) {
    progress_for(WINDOW_S);
    sleep_s(STALL_S);
    if (*word != 0)
        FAIL("scope: %s was visible before this (stalled) PE made any library call: "
             "the put completed without the target's progress, so this row cannot tell "
             "completion scopes apart. Run it with UCX_TLS=tcp,self or "
             "FI_PROVIDER='tcp;ofi_rxm' (manual progress) and "
             "OPENSHMEM_RS_PROGRESS_THREAD=0",
             what);
}

static void check_scope(void) {
    if (npes < 2)
        FAIL("scope needs at least 2 PEs");
    const int stalled = npes - 1;
    const uint64_t va = 0xa11ce5c0de000001ULL, vd = 0xdefa017c0de00002ULL;
    uint64_t *slot = shmem_malloc(4 * sizeof(uint64_t));
    if (slot == NULL)
        FAIL("scope: shmem_malloc failed");
    memset(slot, 0, 4 * sizeof(uint64_t));
    shmem_ctx_t a;
    if (shmem_ctx_create(0, &a) != 0)
        FAIL("scope: shmem_ctx_create failed");
    shmem_barrier_all();
    if (me == 0) { /* connect ctx A to the stalled PE while it progresses */
        uint64_t one = 1;
        shmem_ctx_uint64_put(a, &slot[3], &one, 1, stalled);
        shmem_ctx_quiet(a);
    }
    shmem_barrier_all();

    /* Phase 1: a put_nbi on ctx A is not complete at shmem_quiet(), and is
     * complete at shmem_ctx_quiet(A). */
    if (me == stalled) {
        stall(&slot[0], "ctx A's put");
    } else {
        shmem_quiet(); /* this PE's barrier traffic, while the stalled PE progresses */
        if (me == 0) {
            sleep_s(3 * WINDOW_S); /* the stalled PE has stopped progressing */
            shmem_ctx_uint64_put_nbi(a, &slot[0], &va, 1, stalled);
            double t0 = now_s();
            shmem_quiet();
            double tq = now_s() - t0;
            t0 = now_s();
            shmem_ctx_quiet(a);
            double ta = now_s() - t0;
            printf("ctx_rma scope: ctx A put_nbi to the stalled PE: shmem_quiet() %.3f s, "
                   "then shmem_ctx_quiet(A) %.3f s\n",
                   tq, ta);
            if (tq >= FAST_S)
                FAIL("scope: shmem_quiet() took %.3f s: it waited for ctx A's put (it must "
                     "complete the default context only)",
                     tq);
            if (ta < FAST_S)
                FAIL("scope: shmem_ctx_quiet(A) took only %.3f s: ctx A's put was already "
                     "complete, so this row does not discriminate (see the header)",
                     ta);
        }
    }
    shmem_barrier_all();
    if (me == stalled && slot[0] != va)
        FAIL("scope: ctx A's put is not visible after shmem_ctx_quiet(A) and a barrier");
    shmem_barrier_all();

    /* Phase 2: the no-ctx routines stay on the default context. A no-ctx
     * put_nbi is completed by shmem_quiet(), not by shmem_ctx_quiet(A). (A
     * blocking no-ctx put cannot show it: in this configuration it waits for
     * the target inside the call on both transports.) */
    if (me == stalled) {
        stall(&slot[1], "the no-ctx put_nbi");
    } else {
        shmem_quiet();
        if (me == 0) {
            sleep_s(3 * WINDOW_S);
            shmem_uint64_put_nbi(&slot[1], &vd, 1, stalled);
            double t0 = now_s();
            shmem_ctx_quiet(a);
            double tca = now_s() - t0;
            t0 = now_s();
            shmem_quiet();
            double tq = now_s() - t0;
            printf("ctx_rma scope: no-ctx shmem_uint64_put_nbi to the stalled PE: "
                   "shmem_ctx_quiet(A) %.3f s, then shmem_quiet() %.3f s\n",
                   tca, tq);
            if (tca >= FAST_S)
                FAIL("scope: shmem_ctx_quiet(A) took %.3f s: it waited for the no-ctx put_nbi "
                     "(that put must be on the default context)",
                     tca);
            if (tq < FAST_S)
                FAIL("scope: shmem_quiet() took only %.3f s: the no-ctx put_nbi was already "
                     "complete, so this phase does not discriminate",
                     tq);
        }
    }
    shmem_barrier_all();
    if (me == stalled && slot[1] != vd)
        FAIL("scope: the no-ctx put_nbi is not visible after shmem_quiet() and a barrier");
    shmem_barrier_all();
    shmem_ctx_destroy(a);
    shmem_free(slot);
    printf("ctx_rma scope: PE %d ok\n", me);
}

/* ---- usage ---------------------------------------------------------- */

/* PE 0 makes one invalid call; the job must end inside it. */
static void usage(const char *mode) {
    static long not_a_context; /* even address: no create returns it */
    int *ih = shmem_malloc(8 * sizeof(int));
    long *lh = shmem_malloc(sizeof(long));
    uint64_t *qh = shmem_malloc(8 * sizeof(uint64_t));
    long double *ldh = shmem_malloc(sizeof(long double));
    if (!ih || !lh || !qh || !ldh)
        FAIL("usage: shmem_malloc failed");
    shmem_barrier_all();
    if (me == 0) {
        shmem_ctx_t ctx, gone;
        int il[8] = {0};
        uint64_t ql[8] = {0};
        if (shmem_ctx_create(0, &ctx) != 0 || shmem_ctx_create(0, &gone) != 0)
            FAIL("usage: shmem_ctx_create failed");
        shmem_ctx_destroy(gone);
        shmem_ctx_t garbage = (shmem_ctx_t) (void *) &not_a_context;
        if (!strcmp(mode, "putmem_destroyed"))
            shmem_ctx_putmem(gone, ih, il, 8, right);
        else if (!strcmp(mode, "put0_destroyed"))
            shmem_ctx_int_put(gone, NULL, NULL, 0, right);
        else if (!strcmp(mode, "get_nbi0_destroyed"))
            shmem_ctx_getmem_nbi(gone, NULL, NULL, 0, right);
        else if (!strcmp(mode, "g_destroyed"))
            (void) shmem_ctx_long_g(gone, lh, right);
        else if (!strcmp(mode, "p_garbage"))
            shmem_ctx_int_p(garbage, ih, 1, right);
        else if (!strcmp(mode, "iget_destroyed"))
            shmem_ctx_iget64(gone, ql, qh, 2, 2, 3, right);
        else if (!strcmp(mode, "iput_dst0_n0"))
            shmem_ctx_int_iput(ctx, ih, il, 0, 1, 0, right);
        else if (!strcmp(mode, "iget_sst0_default"))
            shmem_ctx_iget32(SHMEM_CTX_DEFAULT, il, ih, 1, 0, 0, right);
        else if (!strcmp(mode, "ldp_destroyed"))
            shmem_ctx_longdouble_p(gone, ldh, 1.5L, right);
        else if (!strcmp(mode, "ldg_garbage"))
            (void) shmem_ctx_longdouble_g(garbage, ldh, right);
        else {
            fprintf(stderr, "ctx_rma: unknown mode %s\n", mode);
            shmem_global_exit(2);
        }
        printf("ctx_rma: PE 0 returned from %s\n", mode);
        fflush(stdout);
        shmem_ctx_destroy(ctx);
    }
    shmem_barrier_all();
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "ok";
    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    left = (me + npes - 1) % npes;
    right = (me + 1) % npes;
    shmem_barrier_all();
    if (!strcmp(mode, "ok"))
        check_ok();
    else if (!strcmp(mode, "scope"))
        check_scope();
    else
        usage(mode);
    shmem_finalize();
    return 0;
}
