/* strided_rma.c — every 1.3 strided RMA routine (#78): shmem_<TYPENAME>_iput
 * / _iget for the eight TYPENAMEs, the sized shmem_iput{8,16,32,64,128} /
 * shmem_iget{8,16,32,64,128}, and the C11 generic shmem_iput / shmem_iget.
 *
 * For every routine, against a symmetric-heap object AND a static
 * (data-segment) object, targeting the right neighbour AND this PE itself:
 *   strides  every (dst, sst) pair from {1, 2, 7} x {1, 2, 7}, nelems 13;
 *   nelems   0 (a no-op: the target keeps its sentinel, and no address is
 *            translated — the zero-count call passes a non-symmetric
 *            pointer), 1, and LARGE (1000, strides (7, 2) and (2, 7));
 *   stride 1 iput(dst = sst = 1) leaves exactly the bytes put() leaves, and
 *            iget(1, 1) returns exactly what get() returns;
 *   generic  shmem_iput / shmem_iget dispatch onto the typed routines.
 * Each check is byte-exact over the destination's whole extent plus a
 * margin: element i holds source element i * sst of the writing PE, and
 * every other byte (the gaps between strided elements, and past the last
 * one) still holds the sentinel.
 *
 * Completion (§shmem_iput, §shmem_iget): iput's local source is clobbered
 * as soon as the call returns, before the barrier, so a target holding the
 * ORIGINAL bytes shows the data had been copied out of the source by the
 * time iput returned; iget's destination is checked immediately after the
 * call, with no quiet or barrier in between. What this does NOT prove: on
 * Beast's UCX sm/cma lanes a put completes inside the call, so an iput that
 * returned before copying out the source cannot be told apart from one
 * that waits; nor is delivery order between the elements observed.
 *
 * The routine tables are X-macros; the Rust unit test
 * strided::tests::c_test_tables_cover_every_row requires them to list
 * exactly the library's rows. Exit 0 on success; any mismatch terminates
 * the job through shmem_global_exit(1). */
#include <shmem.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Keep the row format "X(<C type>, <TYPENAME>)": the Rust test parses it. */
#define STRIDED_TYPES(X) \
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
#define STRIDED_SIZES(X) \
    X(8, 1) \
    X(16, 2) \
    X(32, 4) \
    X(64, 8) \
    X(128, 16)

#define SMALL 13
#define LARGE 1000
/* Covers the largest extent, (LARGE - 1) * 7 + 1 elements of 16 bytes
 * (111904 bytes), plus the checked margin. */
#define MAXB (128 * 1024)
#define MARGIN 64
#define SENTINEL 0xEE
#define CLOBBER 0x5A

_Static_assert((size_t) ((LARGE - 1) * 7 + 1) * 16 + MARGIN <= MAXB, "MAXB covers the extent");

typedef void (*strided_fn)(void *dest, const void *source, ptrdiff_t dst, ptrdiff_t sst,
                           size_t nelems, int pe);
typedef void (*contig_fn)(void *dest, const void *source, size_t nelems, int pe);

struct kind {
    const char *name;
    size_t es; /* element size in bytes */
    strided_fn iput, iget;
    contig_fn put, get;
    strided_fn generic_iput, generic_iget; /* NULL for the sized routines */
};

/* Typed routines take typed pointers; call them through byte-level
 * wrappers so one test body serves every row. */
#define TYPED_WRAPPERS(T, NAME) \
    static void iput_##NAME(void *d, const void *s, ptrdiff_t dst, ptrdiff_t sst, size_t n, int pe) { \
        shmem_##NAME##_iput(d, s, dst, sst, n, pe); \
    } \
    static void iget_##NAME(void *d, const void *s, ptrdiff_t dst, ptrdiff_t sst, size_t n, int pe) { \
        shmem_##NAME##_iget(d, s, dst, sst, n, pe); \
    } \
    static void put_##NAME(void *d, const void *s, size_t n, int pe) { shmem_##NAME##_put(d, s, n, pe); } \
    static void get_##NAME(void *d, const void *s, size_t n, int pe) { shmem_##NAME##_get(d, s, n, pe); } \
    static void giput_##NAME(void *d, const void *s, ptrdiff_t dst, ptrdiff_t sst, size_t n, int pe) { \
        shmem_iput((T *) d, (const T *) s, dst, sst, n, pe); \
    } \
    static void giget_##NAME(void *d, const void *s, ptrdiff_t dst, ptrdiff_t sst, size_t n, int pe) { \
        shmem_iget((T *) d, (const T *) s, dst, sst, n, pe); \
    }
STRIDED_TYPES(TYPED_WRAPPERS)

static const struct kind kinds[] = {
#define TYPED_ROW(T, NAME) \
    {#NAME, sizeof(T), iput_##NAME, iget_##NAME, put_##NAME, get_##NAME, giput_##NAME, giget_##NAME},
    STRIDED_TYPES(TYPED_ROW)
#define SIZED_ROW(BITS, BYTES) \
    {"sized" #BITS, BYTES, shmem_iput##BITS, shmem_iget##BITS, shmem_put##BITS, shmem_get##BITS, NULL, NULL},
    STRIDED_SIZES(SIZED_ROW)
};

_Static_assert(sizeof(long double) == 16, "the library transfers 16-byte long doubles");

static _Alignas(16) unsigned char s_buf[MAXB], s_buf2[MAXB];
static unsigned char *h_buf, *h_buf2; /* symmetric heap, MAXB each */
static unsigned char *l_src, *l_dst, *l_dst2; /* private memory, MAXB each */

static int me, npes, errors, checks;

static unsigned char pattern_byte(int pe, int salt, size_t k) {
    return (unsigned char) (pe * 37 + salt * 11 + (int) (k * 7) + 1);
}

static void fill(unsigned char *p, size_t bytes, int pe, int salt) {
    for (size_t k = 0; k < bytes; k++) p[k] = pattern_byte(pe, salt, k);
}

static size_t extent(size_t n, size_t stride, size_t es) {
    return n == 0 ? 0 : ((n - 1) * stride + 1) * es;
}

/* buf must hold, for i < n, the writer's source element i * sst at element
 * slot i * dst, and the sentinel everywhere else in [0, extent + MARGIN). */
static void expect_strided(const char *what, const struct kind *k, const unsigned char *buf,
                           size_t n, size_t dst, size_t sst, int writer, int salt) {
    size_t end = extent(n, dst, k->es) + MARGIN;
    checks++;
    for (size_t b = 0; b < end; b++) {
        size_t slot = b / k->es, j = b % k->es;
        unsigned char want = SENTINEL;
        if (slot % dst == 0 && slot / dst < n) want = pattern_byte(writer, salt, (slot / dst) * sst * k->es + j);
        if (buf[b] != want) {
            fprintf(stderr,
                    "strided_rma: PE %d: %s %s n=%zu dst=%zu sst=%zu: byte %zu = 0x%02x, expected 0x%02x "
                    "(%s, from PE %d)\n",
                    me, k->name, what, n, dst, sst, b, buf[b], want, want == SENTINEL ? "gap" : "element",
                    writer);
            errors++;
            return;
        }
    }
}

static void expect_same(const char *what, const struct kind *k, const void *a, const void *b, size_t bytes) {
    checks++;
    if (memcmp(a, b, bytes) != 0) {
        fprintf(stderr, "strided_rma: PE %d: %s %s: stride-1 result differs from the contiguous routine\n", me,
                k->name, what);
        errors++;
    }
}

static int case_salt;

/* iput n elements from private l_src (stride sst) into the symmetric obj
 * (stride dst) on `to` (right neighbour or this PE). Every PE does the same
 * call, so this PE's obj is written by `from` (left neighbour or itself). */
static void iput_case(const struct kind *k, strided_fn fn, unsigned char *obj, const char *objname, size_t n,
                      size_t dst, size_t sst, int self) {
    int salt = ++case_salt;
    int to = self ? me : (me + 1) % npes, from = self ? me : (me + npes - 1) % npes;
    char what[64];
    snprintf(what, sizeof what, "iput %s %s", objname, self ? "self" : "remote");
    memset(obj, SENTINEL, MAXB);
    fill(l_src, MAXB, me, salt);
    shmem_barrier_all(); /* every target is reset before anything lands */
    fn(obj, l_src, (ptrdiff_t) dst, (ptrdiff_t) sst, n, to);
    memset(l_src, CLOBBER, MAXB); /* the source is reusable once iput returns */
    shmem_barrier_all(); /* quiet + every PE's iput issued */
    expect_strided(what, k, obj, n, dst, sst, from, salt);
}

/* iget n elements of the symmetric obj (stride sst) on `from` into private
 * l_dst (stride dst), checked immediately after the call. */
static void iget_case(const struct kind *k, strided_fn fn, unsigned char *obj, const char *objname, size_t n,
                      size_t dst, size_t sst, int self) {
    int salt = ++case_salt;
    int from = self ? me : (me + 1) % npes;
    char what[64];
    snprintf(what, sizeof what, "iget %s %s", objname, self ? "self" : "remote");
    fill(obj, MAXB, me, salt);
    memset(l_dst, SENTINEL, MAXB);
    shmem_barrier_all(); /* every source is filled before anyone reads */
    fn(l_dst, obj, (ptrdiff_t) dst, (ptrdiff_t) sst, n, from);
    expect_strided(what, k, l_dst, n, dst, sst, from, salt); /* no sync: iget returned with the data */
    shmem_barrier_all(); /* every reader is done before the next refill */
}

static void zero_count_case(const struct kind *k) {
    int right = (me + 1) % npes;
    memset(s_buf, SENTINEL, MAXB);
    memset(l_dst, SENTINEL, MAXB);
    shmem_barrier_all();
    /* Zero elements: nothing is translated, so a non-symmetric address is fine. */
    k->iput(l_dst, l_src, 2, 7, 0, right);
    k->iput(s_buf, l_src, 7, 2, 0, right);
    k->iget(l_dst, l_src, 7, 2, 0, right);
    k->iget(l_dst, s_buf, 2, 7, 0, right);
    shmem_barrier_all();
    expect_strided("nelems=0 static", k, s_buf, 0, 1, 1, me, 0);
    expect_strided("nelems=0 local", k, l_dst, 0, 1, 1, me, 0);
}

/* iput / iget with dst = sst = 1 against put / get, byte for byte: iput
 * into obj_a and put into obj_b on the right neighbour; iget and get of
 * the right neighbour's src_obj. */
static void stride_one_case(const struct kind *k, size_t n, unsigned char *obj_a, unsigned char *obj_b,
                            unsigned char *src_obj) {
    int salt = ++case_salt, right = (me + 1) % npes;
    size_t bytes = n * k->es + MARGIN;
    memset(obj_a, SENTINEL, MAXB);
    memset(obj_b, SENTINEL, MAXB);
    fill(l_src, MAXB, me, salt);
    fill(src_obj, MAXB, me, salt);
    shmem_barrier_all();
    k->iput(obj_a, l_src, 1, 1, n, right);
    k->put(obj_b, l_src, n, right);
    memset(l_dst, SENTINEL, MAXB);
    memset(l_dst2, SENTINEL, MAXB);
    k->iget(l_dst, src_obj, 1, 1, n, right);
    k->get(l_dst2, src_obj, n, right);
    shmem_barrier_all();
    expect_same("iput(1,1) vs put", k, obj_a, obj_b, bytes);
    expect_same("iget(1,1) vs get", k, l_dst, l_dst2, bytes);
    expect_strided("iput(1,1)", k, obj_a, n, 1, 1, (me + npes - 1) % npes, salt);
    expect_strided("iget(1,1)", k, l_dst, n, 1, 1, right, salt);
}

static void test_kind(const struct kind *k) {
    static const size_t strides[] = {1, 2, 7};
    unsigned char *objs[] = {h_buf, s_buf};
    const char *objnames[] = {"heap", "static"};
    for (int o = 0; o < 2; o++)
        for (int self = 0; self < 2; self++) {
            for (int d = 0; d < 3; d++)
                for (int s = 0; s < 3; s++) {
                    iput_case(k, k->iput, objs[o], objnames[o], SMALL, strides[d], strides[s], self);
                    iget_case(k, k->iget, objs[o], objnames[o], SMALL, strides[d], strides[s], self);
                }
            iput_case(k, k->iput, objs[o], objnames[o], 1, 7, 2, self);
            iget_case(k, k->iget, objs[o], objnames[o], 1, 2, 7, self);
        }
    for (int o = 0; o < 2; o++) {
        iput_case(k, k->iput, objs[o], objnames[o], LARGE, 7, 2, 0);
        iput_case(k, k->iput, objs[o], objnames[o], LARGE, 2, 7, 0);
        iget_case(k, k->iget, objs[o], objnames[o], LARGE, 7, 2, 0);
        iget_case(k, k->iget, objs[o], objnames[o], LARGE, 2, 7, 0);
    }
    zero_count_case(k);
    stride_one_case(k, SMALL, h_buf, h_buf2, s_buf);
    stride_one_case(k, LARGE, s_buf, s_buf2, h_buf);
    if (k->generic_iput) {
        iput_case(k, k->generic_iput, s_buf, "static generic", SMALL, 2, 7, 0);
        iget_case(k, k->generic_iget, h_buf, "heap generic", SMALL, 7, 2, 0);
    }
}

static unsigned char *alloc_or_die(void *p, const char *what) {
    if (p == NULL) {
        fprintf(stderr, "strided_rma: PE %d: %s(%d) returned NULL\n", me, what, MAXB);
        shmem_global_exit(1);
    }
    return p;
}

int main(void) {
    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    h_buf = alloc_or_die(shmem_malloc(MAXB), "shmem_malloc");
    h_buf2 = alloc_or_die(shmem_malloc(MAXB), "shmem_malloc");
    l_src = alloc_or_die(malloc(MAXB), "malloc");
    l_dst = alloc_or_die(malloc(MAXB), "malloc");
    l_dst2 = alloc_or_die(malloc(MAXB), "malloc");

    for (size_t i = 0; i < sizeof kinds / sizeof kinds[0]; i++) test_kind(&kinds[i]);

    if (errors) {
        fprintf(stderr, "strided_rma: PE %d: %d of %d checks failed\n", me, errors, checks);
        shmem_global_exit(1);
    }
    printf("strided_rma: PE %d OK (%d checks, %zu routine rows)\n", me, checks,
           sizeof kinds / sizeof kinds[0]);
    shmem_barrier_all();
    shmem_free(h_buf2);
    shmem_free(h_buf);
    free(l_dst2);
    free(l_dst);
    free(l_src);
    shmem_finalize();
    return 0;
}
