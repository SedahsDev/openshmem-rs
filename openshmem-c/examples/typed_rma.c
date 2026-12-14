/* typed_rma.c — every 1.3 contiguous blocking RMA routine (#71):
 * shmem_<TYPENAME>_{put,get,p,g} for the eight TYPENAMEs, the sized
 * shmem_{put,get}{8,16,32,64,128}, and the C11 generic forms, each against
 * a symmetric-heap target AND a static (data-segment) target.
 *
 * Every PE writes into its right neighbour and checks its own copies,
 * byte-exact, after a barrier (so each check is of data a REMOTE PE put):
 *   put   full arrays (heap + static); a sub-range (only elements [3, 8)
 *         change, the rest keep the sentinel); zero-length transfers leave
 *         the target untouched and need no symmetric address;
 *   get   from the right neighbour (heap + static) and from itself;
 *   p/g   K single elements each way (heap + static), compared on the
 *         value bytes (all of sizeof(TYPE), except the x86_64 long double,
 *         whose 6 padding bytes are not part of the value — see below);
 *   generic shmem_put/get/p/g dispatch onto the typed routines.
 * Puts are byte copies, so the put/get patterns are raw bytes (a float
 * pattern may be a NaN; it is still compared bit for bit, padding of
 * long double included). Values for p/g are real numbers.
 *
 * The per-type test body is generated from the RMA_TYPES / RMA_SIZES
 * X-macro tables; the Rust unit test rma::tests::c_test_tables_cover_every_row
 * requires them to list exactly the library's table. Exit 0 on success;
 * any mismatch terminates the job through shmem_global_exit(1). */
#include <float.h>
#include <shmem.h>
#include <stdio.h>
#include <string.h>

/* Keep the row format "X(<C type>, <TYPENAME>)": the Rust test parses it. */
#define RMA_TYPES(X) \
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

/* "X(<bits>, <bytes>)". */
#define RMA_SIZES(X) \
    X(8, 1) \
    X(16, 2) \
    X(32, 4) \
    X(64, 8) \
    X(128, 16)

_Static_assert(sizeof(long double) == 16, "the library transfers 16-byte long doubles");

#if LDBL_MANT_DIG == 64
#define LD_VALUE_BYTES 10 /* x86_64: 80-bit x87 payload + 6 padding bytes */
#else
#define LD_VALUE_BYTES 16 /* aarch64: IEEE binary128 */
#endif
/* Bytes of a VALUE of x's type that carry the value (p/g compare). */
#define VALUE_BYTES(x) _Generic((x), long double: LD_VALUE_BYTES, default: sizeof(x))

#define N 37
#define K 4
#define SENTINEL 0xEE

static int errors;
static int checks;

static unsigned char pattern_byte(int pe, int salt, size_t k) {
    return (unsigned char) (pe * 37 + salt * 11 + (int) (k * 7) + 1);
}

static void fill(void *p, size_t bytes, int pe, int salt) {
    unsigned char *b = p;
    for (size_t k = 0; k < bytes; k++) b[k] = pattern_byte(pe, salt, k);
}

/* bytes [from, to) of p must hold pe's pattern (pattern index k). */
static void expect_pattern(const char *what, const void *p, size_t from, size_t to, int pe,
                           int salt) {
    const unsigned char *b = p;
    checks++;
    for (size_t k = from; k < to; k++)
        if (b[k] != pattern_byte(pe, salt, k)) {
            fprintf(stderr, "typed_rma: PE %d: %s: byte %zu = 0x%02x, expected 0x%02x (from PE %d)\n",
                    shmem_my_pe(), what, k, b[k], pattern_byte(pe, salt, k), pe);
            errors++;
            return;
        }
}

static void expect_sentinel(const char *what, const void *p, size_t from, size_t to) {
    const unsigned char *b = p;
    checks++;
    for (size_t k = from; k < to; k++)
        if (b[k] != SENTINEL) {
            fprintf(stderr, "typed_rma: PE %d: %s: byte %zu = 0x%02x, expected the untouched sentinel\n",
                    shmem_my_pe(), what, k, b[k]);
            errors++;
            return;
        }
}

static void expect_bytes(const char *what, const void *got, const void *want, size_t bytes) {
    checks++;
    if (memcmp(got, want, bytes) != 0) {
        fprintf(stderr, "typed_rma: PE %d: %s: value bytes differ\n", shmem_my_pe(), what);
        errors++;
    }
}

static void *heap_alloc(size_t bytes) {
    void *p = shmem_malloc(bytes);
    if (p == NULL) {
        fprintf(stderr, "typed_rma: PE %d: shmem_malloc(%zu) returned NULL\n", shmem_my_pe(), bytes);
        shmem_global_exit(1);
    }
    return p;
}

/* p/g values: real numbers of every type (char stays below 127 for np <= 6). */
#define VAL(T, pe, k) ((T) ((pe) * 16 + (k) + 1) + (T) 0.25)

/* Static (data-segment) targets, one set per TYPENAME. */
#define STATIC_OBJECTS(T, NAME) \
    static T s_dst_##NAME[N], s_src_##NAME[N], s_part_##NAME[N], s_zero_##NAME[N]; \
    static T s_pdst_##NAME[2 * K], s_gsrc_##NAME[2 * K];
RMA_TYPES(STATIC_OBJECTS)

#define TYPE_TEST(T, NAME) \
    static void test_##NAME(int me, int right, int left) { \
        const size_t bytes = N * sizeof(T); \
        const int salt = (int) sizeof(T) + 3 * (int) (sizeof #NAME); \
        T *h_dst = heap_alloc(bytes), *h_src = heap_alloc(bytes); \
        T *h_pdst = heap_alloc(2 * K * sizeof(T)), *h_gsrc = heap_alloc(2 * K * sizeof(T)); \
        T loc[N], back[N], zero_local[N]; \
        fill(loc, bytes, me, salt); \
        fill(h_src, bytes, me, salt); \
        fill(s_src_##NAME, bytes, me, salt); \
        memset(h_dst, SENTINEL, bytes); \
        memset(s_dst_##NAME, SENTINEL, bytes); \
        memset(s_part_##NAME, SENTINEL, bytes); \
        memset(s_zero_##NAME, SENTINEL, bytes); \
        memset(zero_local, SENTINEL, bytes); \
        memset(h_pdst, SENTINEL, 2 * K * sizeof(T)); \
        memset(s_pdst_##NAME, SENTINEL, 2 * K * sizeof(T)); \
        for (int k = 0; k < 2 * K; k++) h_gsrc[k] = s_gsrc_##NAME[k] = VAL(T, me, k); \
        shmem_barrier_all(); /* every target is initialized before anything lands */ \
        \
        /* put: full arrays, a sub-range, zero-length (also to a non-symmetric address) */ \
        shmem_##NAME##_put(h_dst, loc, N, right); \
        shmem_##NAME##_put(s_dst_##NAME, loc, N, right); \
        shmem_##NAME##_put(s_part_##NAME + 3, loc + 3, 5, right); \
        shmem_##NAME##_put(s_zero_##NAME, loc, 0, right); \
        shmem_##NAME##_put(zero_local, loc, 0, right); \
        shmem_##NAME##_get(zero_local, s_src_##NAME, 0, right); \
        /* p: K elements into heap and static */ \
        for (int k = 0; k < K; k++) { \
            shmem_##NAME##_p(&h_pdst[k], VAL(T, me, k), right); \
            shmem_##NAME##_p(&s_pdst_##NAME[k], VAL(T, me, k), right); \
        } \
        shmem_quiet(); \
        shmem_barrier_all(); \
        expect_pattern(#NAME "_put heap", h_dst, 0, bytes, left, salt); \
        expect_pattern(#NAME "_put static", s_dst_##NAME, 0, bytes, left, salt); \
        expect_sentinel(#NAME "_put sub-range head", s_part_##NAME, 0, 3 * sizeof(T)); \
        expect_pattern(#NAME "_put sub-range", s_part_##NAME, 3 * sizeof(T), 8 * sizeof(T), left, \
                       salt); \
        expect_sentinel(#NAME "_put sub-range tail", s_part_##NAME, 8 * sizeof(T), bytes); \
        expect_sentinel(#NAME "_put zero-length", s_zero_##NAME, 0, bytes); \
        expect_sentinel(#NAME "_put/get zero-length local", zero_local, 0, bytes); \
        for (int k = 0; k < K; k++) { \
            T want = VAL(T, left, k); \
            expect_bytes(#NAME "_p heap", &h_pdst[k], &want, VALUE_BYTES(want)); \
            expect_bytes(#NAME "_p static", &s_pdst_##NAME[k], &want, VALUE_BYTES(want)); \
        } \
        expect_sentinel(#NAME "_p heap tail", &h_pdst[K], 0, K * sizeof(T)); \
        expect_sentinel(#NAME "_p static tail", &s_pdst_##NAME[K], 0, K * sizeof(T)); \
        \
        /* get / g: from the right neighbour and from myself */ \
        memset(back, 0, bytes); \
        shmem_##NAME##_get(back, h_src, N, right); \
        expect_pattern(#NAME "_get heap", back, 0, bytes, right, salt); \
        memset(back, 0, bytes); \
        shmem_##NAME##_get(back, s_src_##NAME, N, right); \
        expect_pattern(#NAME "_get static", back, 0, bytes, right, salt); \
        memset(back, 0, bytes); \
        shmem_##NAME##_get(back, s_src_##NAME, N, me); \
        expect_pattern(#NAME "_get static self", back, 0, bytes, me, salt); \
        for (int k = 0; k < K; k++) { \
            T want = VAL(T, right, k); \
            T got = shmem_##NAME##_g(&h_gsrc[k], right); \
            expect_bytes(#NAME "_g heap", &got, &want, VALUE_BYTES(want)); \
            got = shmem_##NAME##_g(&s_gsrc_##NAME[k], right); \
            expect_bytes(#NAME "_g static", &got, &want, VALUE_BYTES(want)); \
        } \
        \
        /* C11 generic forms dispatch onto the typed routines */ \
        memset(s_dst_##NAME, SENTINEL, bytes); \
        shmem_barrier_all(); /* every PE reset its s_dst before the generic puts land */ \
        shmem_put(s_dst_##NAME, loc, N, right); \
        for (int k = K; k < 2 * K; k++) shmem_p(&s_pdst_##NAME[k], VAL(T, me, k), right); \
        shmem_barrier_all(); \
        expect_pattern(#NAME " generic put", s_dst_##NAME, 0, bytes, left, salt); \
        for (int k = K; k < 2 * K; k++) { \
            T want = VAL(T, left, k); \
            expect_bytes(#NAME " generic p", &s_pdst_##NAME[k], &want, VALUE_BYTES(want)); \
        } \
        memset(back, 0, bytes); \
        shmem_get(back, h_src, N, right); \
        expect_pattern(#NAME " generic get", back, 0, bytes, right, salt); \
        for (int k = K; k < 2 * K; k++) { \
            T want = VAL(T, right, k); \
            T got = shmem_g(&s_gsrc_##NAME[k], right); \
            expect_bytes(#NAME " generic g", &got, &want, VALUE_BYTES(want)); \
        } \
        shmem_barrier_all(); \
        shmem_free(h_gsrc); \
        shmem_free(h_pdst); \
        shmem_free(h_src); \
        shmem_free(h_dst); \
    }
RMA_TYPES(TYPE_TEST)

/* Sized routines: static and heap buffers of N elements of BYTES bytes. */
#define SIZED_OBJECTS(BITS, BYTES) \
    static _Alignas(16) unsigned char z_dst_##BITS[N * BYTES], z_src_##BITS[N * BYTES], \
        z_zero_##BITS[N * BYTES];
RMA_SIZES(SIZED_OBJECTS)

#define SIZED_TEST(BITS, BYTES) \
    static void test_sized_##BITS(int me, int right, int left) { \
        const size_t bytes = N * BYTES; \
        const int salt = 100 + BITS; \
        unsigned char *h_dst = heap_alloc(bytes), *h_src = heap_alloc(bytes); \
        _Alignas(16) unsigned char loc[N * BYTES], back[N * BYTES]; \
        fill(loc, bytes, me, salt); \
        fill(h_src, bytes, me, salt); \
        fill(z_src_##BITS, bytes, me, salt); \
        memset(h_dst, SENTINEL, bytes); \
        memset(z_dst_##BITS, SENTINEL, bytes); \
        memset(z_zero_##BITS, SENTINEL, bytes); \
        shmem_barrier_all(); \
        shmem_put##BITS(h_dst, loc, N, right); \
        shmem_put##BITS(z_dst_##BITS, loc, N, right); \
        shmem_put##BITS(z_zero_##BITS, loc, 0, right); \
        shmem_barrier_all(); \
        expect_pattern("put" #BITS " heap", h_dst, 0, bytes, left, salt); \
        expect_pattern("put" #BITS " static", z_dst_##BITS, 0, bytes, left, salt); \
        expect_sentinel("put" #BITS " zero-length", z_zero_##BITS, 0, bytes); \
        memset(back, 0, bytes); \
        shmem_get##BITS(back, h_src, N, right); \
        expect_pattern("get" #BITS " heap", back, 0, bytes, right, salt); \
        memset(back, 0, bytes); \
        shmem_get##BITS(back, z_src_##BITS, N, right); \
        expect_pattern("get" #BITS " static", back, 0, bytes, right, salt); \
        memset(back, SENTINEL, bytes); \
        shmem_get##BITS(back, z_src_##BITS, 0, right); \
        expect_sentinel("get" #BITS " zero-length", back, 0, bytes); \
        shmem_barrier_all(); \
        shmem_free(h_src); \
        shmem_free(h_dst); \
    }
RMA_SIZES(SIZED_TEST)

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    int right = (me + 1) % npes;
    int left = (me + npes - 1) % npes;

#define RUN_TYPE(T, NAME) test_##NAME(me, right, left);
    RMA_TYPES(RUN_TYPE)
#define RUN_SIZED(BITS, BYTES) test_sized_##BITS(me, right, left);
    RMA_SIZES(RUN_SIZED)

    if (errors) {
        fprintf(stderr, "typed_rma: PE %d: %d of %d checks failed\n", me, errors, checks);
        shmem_global_exit(1);
    }
    printf("typed_rma: PE %d OK (%d checks; long double value bytes %d of %zu)\n", me, checks,
           LD_VALUE_BYTES, sizeof(long double));
    shmem_finalize();
    return 0;
}
