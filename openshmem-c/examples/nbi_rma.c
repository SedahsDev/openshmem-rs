/* nbi_rma.c — every 1.3 non-blocking-implicit RMA routine (#77):
 * shmem_<TYPENAME>_{put,get}_nbi for the eight TYPENAMEs, the sized
 * shmem_{put,get}{8,16,32,64,128}_nbi, shmem_{put,get}mem_nbi and the C11
 * generic shmem_put_nbi / shmem_get_nbi, against symmetric-heap AND static
 * (data-segment) objects, to and from every PE (this PE included).
 *
 * What each phase ASSERTS (every check is byte-exact):
 *   A  quiet completes puts: each PE posts put_nbi of its pattern into its
 *      own slot of EVERY PE's array (all PEs post at once, so the puts to
 *      one target overlap in time), then shmem_quiet, then reads each
 *      target slot back with a blocking get — no barrier between the
 *      quiet and the read, so the read checks what this PE's quiet
 *      completed. After a barrier, each PE also checks every slot of its
 *      own array.
 *   B  quiet completes gets: each PE posts get_nbi from EVERY PE into
 *      private (non-symmetric) buffers, then shmem_quiet, then checks
 *      every buffer.
 *   C  a barrier alone completes them: put_nbi into the right neighbour
 *      and get_nbi from the left neighbour, then shmem_barrier_all (or
 *      shmem_barrier on the whole job, alternating per type) and NO
 *      shmem_quiet; then the landed put and the get buffer are checked.
 *   D  burst: BURST (> the library's 1024-operation nbi bound) putmem_nbi
 *      and getmem_nbi of 8 bytes, round-robin over every PE, then one
 *      quiet, every element checked.
 *   Zero-length calls must leave their targets untouched and need no
 *      symmetric address (a stack buffer is passed).
 *
 * Negative check (NOT asserted): phase B reads each get_nbi destination
 * once BEFORE the quiet and counts how many already hold the final bytes.
 * The count is printed only. A conforming program may not rely on either
 * outcome (§shmem_get_nbi: the data is delivered at the completion of
 * shmem_quiet), and either can happen: whether a get is still in flight
 * when the call returns is the transport's protocol choice.
 *
 * What this test does NOT prove: that the quiet (or the barrier) is what
 * completed a given operation. Values after the completion point prove
 * the SHMEM lower bound (complete by the time it returns), not causation;
 * an operation the transport completed inside the posting call passes
 * either way.
 *
 * The per-type body is generated from the NBI_TYPES / NBI_SIZES X-macro
 * tables; the Rust unit test rma::nbi::tests::c_test_tables_cover_every_row
 * requires them to list exactly the library's rows. Exit 0 on success;
 * any mismatch terminates the job through shmem_global_exit(1). */
#include <shmem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Keep the row format "X(<C type>, <TYPENAME>)": the Rust test parses it. */
#define NBI_TYPES(X) \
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
#define NBI_SIZES(X) \
    X(8, 1) \
    X(16, 2) \
    X(32, 4) \
    X(64, 8) \
    X(128, 16)

#define N 29
#define MAX_PES 8
#define BURST 3000
#define SENTINEL 0xEE

static int errors;
static int checks;
static long early_complete; /* get_nbi destinations already final before quiet */
static long early_total;
static long psync[SHMEM_BARRIER_SYNC_SIZE];

static unsigned char pattern_byte(int pe, int salt, size_t k) {
    return (unsigned char) (pe * 37 + salt * 11 + (int) (k * 7) + 1);
}

static void fill(void *p, size_t bytes, int pe, int salt) {
    unsigned char *b = p;
    for (size_t k = 0; k < bytes; k++) b[k] = pattern_byte(pe, salt, k);
}

static int matches(const void *p, size_t bytes, int pe, int salt) {
    const volatile unsigned char *b = p;
    for (size_t k = 0; k < bytes; k++)
        if (b[k] != pattern_byte(pe, salt, k)) return 0;
    return 1;
}

static void expect_pattern(const char *what, const void *p, size_t bytes, int pe, int salt) {
    const unsigned char *b = p;
    checks++;
    for (size_t k = 0; k < bytes; k++)
        if (b[k] != pattern_byte(pe, salt, k)) {
            fprintf(stderr, "nbi_rma: PE %d: %s: byte %zu = 0x%02x, expected 0x%02x (pattern of PE %d)\n",
                    shmem_my_pe(), what, k, b[k], pattern_byte(pe, salt, k), pe);
            errors++;
            return;
        }
}

static void expect_sentinel(const char *what, const void *p, size_t bytes) {
    const unsigned char *b = p;
    checks++;
    for (size_t k = 0; k < bytes; k++)
        if (b[k] != SENTINEL) {
            fprintf(stderr, "nbi_rma: PE %d: %s: byte %zu = 0x%02x, expected the untouched sentinel\n",
                    shmem_my_pe(), what, k, b[k]);
            errors++;
            return;
        }
}

static void *heap_alloc(size_t bytes) {
    void *p = shmem_malloc(bytes);
    if (p == NULL) {
        fprintf(stderr, "nbi_rma: PE %d: shmem_malloc(%zu) returned NULL\n", shmem_my_pe(), bytes);
        shmem_global_exit(1);
    }
    return p;
}

static void *local_alloc(size_t bytes) {
    void *p = malloc(bytes);
    if (p == NULL) {
        fprintf(stderr, "nbi_rma: PE %d: malloc(%zu) failed\n", shmem_my_pe(), bytes);
        shmem_global_exit(1);
    }
    return p;
}

/* Phase C's completion point: barrier_all, or barrier over the whole job. */
static void barrier_only(int use_active_set) {
    if (use_active_set)
        shmem_barrier(0, 0, shmem_n_pes(), psync);
    else
        shmem_barrier_all();
}

/* Static (data-segment) objects, one set per TYPENAME / size. */
#define STATIC_OBJECTS(T, NAME) static T s_dst_##NAME[MAX_PES * N], s_src_##NAME[N];
NBI_TYPES(STATIC_OBJECTS)

#define TYPE_TEST(T, NAME) \
    static void test_##NAME(int me, int npes, int phase_c_active_set) { \
        const size_t bytes = N * sizeof(T); \
        const int salt = (int) sizeof(T) + 3 * (int) (sizeof #NAME); \
        const int right = (me + 1) % npes, left = (me + npes - 1) % npes; \
        T *h_dst = heap_alloc(MAX_PES * bytes), *h_src = heap_alloc(bytes); \
        T *loc = local_alloc(bytes), *back = local_alloc(bytes); \
        T *gets = local_alloc(MAX_PES * bytes), *sgets = local_alloc(MAX_PES * bytes); \
        T zero_local[N]; \
        fill(loc, bytes, me, salt); \
        fill(h_src, bytes, me, salt); \
        fill(s_src_##NAME, bytes, me, salt); \
        memset(h_dst, SENTINEL, MAX_PES * bytes); \
        memset(s_dst_##NAME, SENTINEL, MAX_PES * bytes); \
        memset(zero_local, SENTINEL, bytes); \
        shmem_barrier_all(); /* every target and source is initialized */ \
        \
        /* A: put_nbi to every PE, quiet, read back what this PE put */ \
        for (int t = 0; t < npes; t++) { \
            shmem_##NAME##_put_nbi(&h_dst[me * N], loc, N, t); \
            shmem_##NAME##_put_nbi(&s_dst_##NAME[me * N], loc, N, t); \
        } \
        shmem_##NAME##_put_nbi(zero_local, loc, 0, right); \
        shmem_##NAME##_get_nbi(zero_local, s_src_##NAME, 0, right); \
        shmem_quiet(); \
        expect_sentinel(#NAME "_put/get_nbi zero-length", zero_local, bytes); \
        for (int t = 0; t < npes; t++) { \
            memset(back, 0, bytes); \
            shmem_getmem(back, &h_dst[me * N], bytes, t); \
            expect_pattern(#NAME "_put_nbi heap, read back after quiet", back, bytes, me, salt); \
            memset(back, 0, bytes); \
            shmem_getmem(back, &s_dst_##NAME[me * N], bytes, t); \
            expect_pattern(#NAME "_put_nbi static, read back after quiet", back, bytes, me, salt); \
        } \
        shmem_barrier_all(); \
        for (int p = 0; p < npes; p++) { \
            expect_pattern(#NAME "_put_nbi heap, own copy", &h_dst[p * N], bytes, p, salt); \
            expect_pattern(#NAME "_put_nbi static, own copy", &s_dst_##NAME[p * N], bytes, p, salt); \
        } \
        \
        /* B: get_nbi from every PE, quiet, check every buffer */ \
        memset(gets, SENTINEL, (size_t) npes * bytes); \
        memset(sgets, SENTINEL, (size_t) npes * bytes); \
        for (int t = 0; t < npes; t++) { \
            shmem_##NAME##_get_nbi(&gets[t * N], h_src, N, t); \
            shmem_##NAME##_get_nbi(&sgets[t * N], s_src_##NAME, N, t); \
        } \
        for (int t = 0; t < npes; t++) { /* negative check: observed, never asserted */ \
            early_complete += matches(&gets[t * N], bytes, t, salt); \
            early_complete += matches(&sgets[t * N], bytes, t, salt); \
            early_total += 2; \
        } \
        shmem_quiet(); \
        for (int t = 0; t < npes; t++) { \
            expect_pattern(#NAME "_get_nbi heap after quiet", &gets[t * N], bytes, t, salt); \
            expect_pattern(#NAME "_get_nbi static after quiet", &sgets[t * N], bytes, t, salt); \
        } \
        \
        /* C: a barrier and no quiet; plus the C11 generic forms */ \
        memset(h_dst, SENTINEL, MAX_PES * bytes); \
        memset(s_dst_##NAME, SENTINEL, MAX_PES * bytes); \
        memset(gets, SENTINEL, 2 * bytes); \
        shmem_barrier_all(); /* every PE reset its targets before the puts land */ \
        shmem_##NAME##_put_nbi(&h_dst[me * N], loc, N, right); \
        shmem_put_nbi(&s_dst_##NAME[me * N], loc, N, right); \
        shmem_##NAME##_get_nbi(&gets[0], h_src, N, left); \
        shmem_get_nbi(&gets[N], s_src_##NAME, N, left); \
        barrier_only(phase_c_active_set); \
        expect_pattern(#NAME "_put_nbi heap after barrier only", &h_dst[left * N], bytes, left, salt); \
        expect_pattern("generic put_nbi static after barrier only (" #NAME ")", \
                       &s_dst_##NAME[left * N], bytes, left, salt); \
        expect_pattern(#NAME "_get_nbi heap after barrier only", &gets[0], bytes, left, salt); \
        expect_pattern("generic get_nbi static after barrier only (" #NAME ")", &gets[N], bytes, \
                       left, salt); \
        \
        shmem_barrier_all(); \
        free(sgets); \
        free(gets); \
        free(back); \
        free(loc); \
        shmem_free(h_src); \
        shmem_free(h_dst); \
    }
NBI_TYPES(TYPE_TEST)

#define SIZED_OBJECTS(BITS, BYTES) \
    static _Alignas(16) unsigned char z_dst_##BITS[MAX_PES * N * BYTES], z_src_##BITS[N * BYTES];
NBI_SIZES(SIZED_OBJECTS)

#define SIZED_TEST(BITS, BYTES) \
    static void test_sized_##BITS(int me, int npes) { \
        const size_t bytes = N * BYTES; \
        const int salt = 100 + BITS; \
        unsigned char *h_dst = heap_alloc(MAX_PES * bytes), *h_src = heap_alloc(bytes); \
        unsigned char *loc = local_alloc(bytes), *back = local_alloc(bytes); \
        unsigned char *gets = local_alloc(2 * (size_t) npes * bytes); \
        fill(loc, bytes, me, salt); \
        fill(h_src, bytes, me, salt); \
        fill(z_src_##BITS, bytes, me, salt); \
        memset(h_dst, SENTINEL, MAX_PES * bytes); \
        memset(z_dst_##BITS, SENTINEL, MAX_PES * bytes); \
        memset(gets, SENTINEL, 2 * (size_t) npes * bytes); \
        shmem_barrier_all(); \
        for (int t = 0; t < npes; t++) { \
            shmem_put##BITS##_nbi(&h_dst[me * bytes], loc, N, t); \
            shmem_put##BITS##_nbi(&z_dst_##BITS[me * bytes], loc, N, t); \
            shmem_get##BITS##_nbi(&gets[(size_t) t * bytes], h_src, N, t); \
            shmem_get##BITS##_nbi(&gets[(size_t) (npes + t) * bytes], z_src_##BITS, N, t); \
        } \
        shmem_quiet(); \
        for (int t = 0; t < npes; t++) { \
            expect_pattern("get" #BITS "_nbi heap after quiet", &gets[(size_t) t * bytes], bytes, t, salt); \
            expect_pattern("get" #BITS "_nbi static after quiet", &gets[(size_t) (npes + t) * bytes], \
                           bytes, t, salt); \
            memset(back, 0, bytes); \
            shmem_getmem(back, &h_dst[me * bytes], bytes, t); \
            expect_pattern("put" #BITS "_nbi heap, read back after quiet", back, bytes, me, salt); \
            memset(back, 0, bytes); \
            shmem_getmem(back, &z_dst_##BITS[me * bytes], bytes, t); \
            expect_pattern("put" #BITS "_nbi static, read back after quiet", back, bytes, me, salt); \
        } \
        shmem_barrier_all(); \
        for (int p = 0; p < npes; p++) { \
            expect_pattern("put" #BITS "_nbi heap, own copy", &h_dst[p * bytes], bytes, p, salt); \
            expect_pattern("put" #BITS "_nbi static, own copy", &z_dst_##BITS[p * bytes], bytes, p, salt); \
        } \
        shmem_barrier_all(); \
        free(gets); \
        free(back); \
        free(loc); \
        shmem_free(h_src); \
        shmem_free(h_dst); \
    }
NBI_SIZES(SIZED_TEST)

/* putmem_nbi / getmem_nbi: phases A-C on bytes, then the burst (D). */
static unsigned char m_dst[MAX_PES * N];

static void test_mem(int me, int npes) {
    const int salt = 77;
    const int right = (me + 1) % npes, left = (me + npes - 1) % npes;
    unsigned char loc[N], back[N], gets[MAX_PES * N], zero_local[N];
    fill(loc, N, me, salt);
    unsigned char *h_src = heap_alloc(N);
    fill(h_src, N, me, salt);
    memset(m_dst, SENTINEL, sizeof m_dst);
    memset(gets, SENTINEL, sizeof gets);
    memset(zero_local, SENTINEL, sizeof zero_local);
    shmem_barrier_all();
    for (int t = 0; t < npes; t++) {
        shmem_putmem_nbi(&m_dst[me * N], loc, N, t);
        shmem_getmem_nbi(&gets[t * N], h_src, N, t);
    }
    shmem_putmem_nbi(zero_local, loc, 0, right);
    shmem_getmem_nbi(zero_local, h_src, 0, right);
    shmem_quiet();
    expect_sentinel("putmem/getmem_nbi zero-length", zero_local, N);
    for (int t = 0; t < npes; t++) {
        expect_pattern("getmem_nbi after quiet", &gets[t * N], N, t, salt);
        memset(back, 0, N);
        shmem_getmem(back, &m_dst[me * N], N, t);
        expect_pattern("putmem_nbi, read back after quiet", back, N, me, salt);
    }
    shmem_barrier_all();
    for (int p = 0; p < npes; p++) expect_pattern("putmem_nbi, own copy", &m_dst[p * N], N, p, salt);

    memset(m_dst, SENTINEL, sizeof m_dst);
    memset(gets, SENTINEL, sizeof gets);
    shmem_barrier_all();
    shmem_putmem_nbi(&m_dst[me * N], loc, N, right);
    shmem_getmem_nbi(gets, h_src, N, left);
    shmem_barrier_all(); /* no quiet */
    expect_pattern("putmem_nbi after barrier only", &m_dst[left * N], N, left, salt);
    expect_pattern("getmem_nbi after barrier only", gets, N, left, salt);

    /* D: a burst past the library's nbi bound, round-robin over every PE.
     * Element i (8 bytes) goes to PE i % npes, slot me * BURST + i. */
    unsigned long long *burst = heap_alloc((size_t) MAX_PES * BURST * sizeof *burst);
    unsigned long long *values = local_alloc(BURST * sizeof *values);
    unsigned long long *fetched = local_alloc(BURST * sizeof *fetched);
    for (int i = 0; i < BURST; i++) {
        values[i] = ((unsigned long long) me << 32) | (unsigned long long) i;
        fetched[i] = 0;
    }
    memset(burst, 0, (size_t) MAX_PES * BURST * sizeof *burst);
    shmem_barrier_all();
    for (int i = 0; i < BURST; i++)
        shmem_putmem_nbi(&burst[me * BURST + i], &values[i], sizeof values[i], i % npes);
    shmem_quiet();
    for (int i = 0; i < BURST; i++)
        shmem_getmem_nbi(&fetched[i], &burst[me * BURST + i], sizeof fetched[i], i % npes);
    shmem_quiet();
    int bad = 0;
    for (int i = 0; i < BURST; i++)
        if (fetched[i] != values[i]) bad++;
    checks++;
    if (bad) {
        fprintf(stderr, "nbi_rma: PE %d: burst: %d of %d elements wrong after quiet\n", me, bad, BURST);
        errors++;
    }
    shmem_barrier_all();
    free(fetched);
    free(values);
    shmem_free(burst);
    shmem_free(h_src);
}

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    if (npes > MAX_PES) {
        if (me == 0) fprintf(stderr, "nbi_rma: at most %d PEs (got %d)\n", MAX_PES, npes);
        shmem_global_exit(1);
    }
    for (int i = 0; i < SHMEM_BARRIER_SYNC_SIZE; i++) psync[i] = SHMEM_SYNC_VALUE;
    shmem_barrier_all();

    int alternate = 0;
#define RUN_TYPE(T, NAME) test_##NAME(me, npes, alternate++ % 2);
    NBI_TYPES(RUN_TYPE)
#define RUN_SIZED(BITS, BYTES) test_sized_##BITS(me, npes);
    NBI_SIZES(RUN_SIZED)
    test_mem(me, npes);

    if (errors) {
        fprintf(stderr, "nbi_rma: PE %d: %d of %d checks failed\n", me, errors, checks);
        shmem_global_exit(1);
    }
    printf("nbi_rma: PE %d OK (%d checks; get_nbi dest already final before quiet: %ld of %ld, "
           "not asserted)\n",
           me, checks, early_complete, early_total);
    shmem_finalize();
    return 0;
}
