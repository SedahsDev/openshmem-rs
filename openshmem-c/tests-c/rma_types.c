/* rma_types.c — the 16 standard RMA types OpenSHMEM 1.4 adds to Table
 * stdrmatypes (v1.4 content/rma_intro.tex) on the non-ctx routines
 * put, get, p, g, iput, iget, put_nbi, get_nbi. Context forms are
 * slice 19 and are not called here.
 *
 * Each PE writes a byte pattern into its right neighbour and checks the
 * copy its left neighbour wrote, after a barrier, so every check is of
 * data a remote PE produced. nbi calls are quieted before that barrier.
 * Stride-2 iput/iget, a zero-length put/get of a non-symmetric pointer,
 * a self put/get, and a C11 generic call of each operation. On LP64 the
 * exact-width, size_t and ptrdiff_t generic arms are the aliased
 * standard type's symbol (gen_header.c11_types); the six new
 * non-aliasing types (schar, uchar, ushort, uint, ulong, ulonglong)
 * use the arms the 1.4 header already generated.
 *
 * What this does NOT prove: that quiet caused a put to become visible.
 * Values after the completion point prove the SHMEM lower bound. On
 * UCX sm/cma a put often lands inside the call. Stride < 1 stays a
 * fatal usage error; tests-c/strided_usage.c owns that check.
 *
 * The NEW_TYPES X-macro is pinned by rma::tests::rma_types_c_covers_every_new_row.
 * Exit 0 on success. On main this file does not link (shmem_uint64_put
 * is absent). Needs np >= 2. */
#include <shmem.h>
#include <stdio.h>
#include <string.h>

/* Keep the row format "X(<C type>, <TYPENAME>)": the Rust test parses it.
 * Order is Table stdrmatypes, skipping the eight 1.3 types. */
#define NEW_TYPES(X) \
    X(signed char, schar) \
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

_Static_assert(sizeof(signed char) == 1, "schar");
_Static_assert(sizeof(unsigned char) == 1, "uchar");
_Static_assert(sizeof(unsigned short) == 2, "ushort");
_Static_assert(sizeof(unsigned int) == 4, "uint");
_Static_assert(sizeof(unsigned long) == 8, "ulong is 8 on LP64");
_Static_assert(sizeof(unsigned long long) == 8, "ulonglong");
_Static_assert(sizeof(int8_t) == 1 && sizeof(uint8_t) == 1, "8-bit exact");
_Static_assert(sizeof(int16_t) == 2 && sizeof(uint16_t) == 2, "16-bit exact");
_Static_assert(sizeof(int32_t) == 4 && sizeof(uint32_t) == 4, "32-bit exact");
_Static_assert(sizeof(int64_t) == 8 && sizeof(uint64_t) == 8, "64-bit exact");
/* Slice 06 width check: size_t and ptrdiff_t are 8 bytes on LP64, the
 * only data model this library builds for. */
_Static_assert(sizeof(size_t) == 8, "LP64 size_t");
_Static_assert(sizeof(ptrdiff_t) == 8, "LP64 ptrdiff_t");

#define N 8
#define SENTINEL 0xA5

static int errors;
static int checks;

static unsigned char pattern_byte(int pe, int salt, size_t k) {
    return (unsigned char)(pe * 41 + salt * 13 + (int)k + 1);
}

/* Byte `off` of an array fill_bytes'd with (pe, salt). */
static void expect_at(const char *what, const void *got, size_t n, int pe, int salt, size_t off) {
    unsigned char want[64];
    size_t j;
    for (j = 0; j < n; j++)
        want[j] = pattern_byte(pe, salt, off + j);
    checks++;
    if (memcmp(got, want, n) != 0) {
        const unsigned char *g = got;
        fprintf(stderr, "rma_types: PE %d: %s: byte 0 = 0x%02x, expected 0x%02x (%zu bytes at %zu)\n",
                shmem_my_pe(), what, g[0], want[0], n, off);
        errors++;
    }
}

static void expect_sentinel(const char *what, const void *p, size_t n) {
    const unsigned char *b = p;
    size_t k;
    checks++;
    for (k = 0; k < n; k++) {
        if (b[k] != SENTINEL) {
            fprintf(stderr, "rma_types: PE %d: %s: byte %zu = 0x%02x, expected sentinel\n",
                    shmem_my_pe(), what, k, b[k]);
            errors++;
            return;
        }
    }
}

#define TYPE_CASE(T, NAME) \
    static void test_##NAME(int me, int right, int left) { \
        const size_t es = sizeof(T); \
        const int salt = (int)es * 3 + (int)sizeof(#NAME); \
        T *heap = shmem_malloc(3 * N * es); \
        T *sym_dst = heap; \
        T *sym_src = heap + N; \
        T *sym_gen = heap + 2 * N; \
        T loc[N], back[N], pval, ggot, zero_local[N]; \
        T igen[2]; \
        if (heap == NULL) { \
            fprintf(stderr, "rma_types: PE %d: shmem_malloc failed for " #NAME "\n", me); \
            shmem_global_exit(1); \
        } \
        memset(loc, 0, sizeof loc); \
        memset(back, 0, sizeof back); \
        memset(&pval, 0, sizeof pval); \
        memset(&ggot, 0, sizeof ggot); \
        memset(igen, 0, sizeof igen); \
        memset(sym_src, 0, N * es); \
        /* loc and sym_src hold this PE's pattern. Peers read sym_src. */ \
        { \
            size_t k; \
            unsigned char *lb = (unsigned char *)loc; \
            unsigned char *sb = (unsigned char *)sym_src; \
            unsigned char *pb = (unsigned char *)&pval; \
            for (k = 0; k < N * es; k++) \
                lb[k] = sb[k] = pattern_byte(me, salt, k); \
            for (k = 0; k < es; k++) \
                pb[k] = pattern_byte(me, salt + 7, k); \
        } \
        memset(sym_dst, SENTINEL, N * es); \
        memset(sym_gen, SENTINEL, N * es); \
        memset(zero_local, SENTINEL, sizeof zero_local); \
        shmem_barrier_all(); \
        \
        /* put [0,4), p [4], iput stride 2 into [5] and [7] from loc[0] \
         * and loc[1], put_nbi [6]. No overlap. */ \
        shmem_##NAME##_put(sym_dst, loc, 4, right); \
        shmem_##NAME##_p(&sym_dst[4], pval, right); \
        shmem_##NAME##_iput(&sym_dst[5], loc, 2, 1, 2, right); \
        shmem_##NAME##_put_nbi(&sym_dst[6], &loc[6], 1, right); \
        shmem_quiet(); \
        shmem_barrier_all(); \
        expect_at(#NAME "_put", sym_dst, 4 * es, left, salt, 0); \
        { \
            unsigned char want[16]; \
            size_t j; \
            for (j = 0; j < es; j++) \
                want[j] = pattern_byte(left, salt + 7, j); \
            checks++; \
            if (memcmp(&sym_dst[4], want, es) != 0) { \
                fprintf(stderr, "rma_types: PE %d: " #NAME "_p differs\n", me); \
                errors++; \
            } \
        } \
        expect_at(#NAME "_iput0", &sym_dst[5], es, left, salt, 0); \
        expect_at(#NAME "_iput1", &sym_dst[7], es, left, salt, es); \
        expect_at(#NAME "_put_nbi", &sym_dst[6], es, left, salt, 6 * es); \
        \
        /* Gets from the right neighbour's sym_src. */ \
        shmem_##NAME##_get(back, sym_src, 4, right); \
        expect_at(#NAME "_get", back, 4 * es, right, salt, 0); \
        ggot = shmem_##NAME##_g(&sym_src[4], right); \
        expect_at(#NAME "_g", &ggot, es, right, salt, 4 * es); \
        shmem_##NAME##_iget(igen, &sym_src[5], 1, 2, 2, right); \
        expect_at(#NAME "_iget0", &igen[0], es, right, salt, 5 * es); \
        expect_at(#NAME "_iget1", &igen[1], es, right, salt, 7 * es); \
        shmem_##NAME##_get_nbi(&back[6], &sym_src[6], 1, right); \
        shmem_quiet(); \
        expect_at(#NAME "_get_nbi", &back[6], es, right, salt, 6 * es); \
        \
        /* Zero-length: no translation, the sentinel stays. */ \
        shmem_##NAME##_put(zero_local, loc, 0, right); \
        shmem_##NAME##_get(zero_local, zero_local, 0, right); \
        expect_sentinel(#NAME "_zero", zero_local, N * es); \
        \
        /* Self put/get of loc[1] into sym_dst[0]. */ \
        shmem_##NAME##_put(&sym_dst[0], &loc[1], 1, me); \
        shmem_barrier_all(); \
        shmem_##NAME##_get(&back[0], &sym_dst[0], 1, me); \
        expect_at(#NAME "_self", &back[0], es, me, salt, es); \
        \
        /* C11 generics. Reset sym_gen on every PE before the puts land. */ \
        memset(sym_gen, SENTINEL, N * es); \
        shmem_barrier_all(); \
        shmem_put(sym_gen, loc, 2, right); \
        shmem_p(&sym_gen[2], pval, right); \
        shmem_iput(&sym_gen[3], loc, 2, 1, 2, right); \
        shmem_put_nbi(&sym_gen[4], &loc[4], 1, right); \
        shmem_quiet(); \
        shmem_barrier_all(); \
        expect_at(#NAME " generic put", sym_gen, 2 * es, left, salt, 0); \
        { \
            unsigned char want[16]; \
            size_t j; \
            for (j = 0; j < es; j++) \
                want[j] = pattern_byte(left, salt + 7, j); \
            checks++; \
            if (memcmp(&sym_gen[2], want, es) != 0) { \
                fprintf(stderr, "rma_types: PE %d: " #NAME " generic p differs\n", me); \
                errors++; \
            } \
        } \
        expect_at(#NAME " generic iput0", &sym_gen[3], es, left, salt, 0); \
        expect_at(#NAME " generic iput1", &sym_gen[5], es, left, salt, es); \
        expect_at(#NAME " generic put_nbi", &sym_gen[4], es, left, salt, 4 * es); \
        shmem_get(back, sym_src, 2, right); \
        expect_at(#NAME " generic get", back, 2 * es, right, salt, 0); \
        ggot = shmem_g(&sym_src[3], right); \
        expect_at(#NAME " generic g", &ggot, es, right, salt, 3 * es); \
        shmem_iget(igen, &sym_src[1], 1, 1, 2, right); \
        expect_at(#NAME " generic iget", igen, 2 * es, right, salt, es); \
        shmem_get_nbi(&back[0], &sym_src[2], 1, right); \
        shmem_quiet(); \
        expect_at(#NAME " generic get_nbi", &back[0], es, right, salt, 2 * es); \
        shmem_barrier_all(); \
        shmem_free(heap); \
    }

NEW_TYPES(TYPE_CASE)

int main(void) {
    int me, npes, right, left;

    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes < 2) {
        fprintf(stderr, "rma_types: need np >= 2 (got %d)\n", npes);
        shmem_global_exit(1);
    }
    right = (me + 1) % npes;
    left = (me + npes - 1) % npes;

#define RUN(T, NAME) test_##NAME(me, right, left);
    NEW_TYPES(RUN)
#undef RUN

    if (errors) {
        fprintf(stderr, "rma_types: PE %d: %d of %d checks failed\n", me, errors, checks);
        shmem_global_exit(1);
    }
    printf("rma_types: PE %d OK (%d checks)\n", me, checks);
    shmem_finalize();
    return 0;
}
