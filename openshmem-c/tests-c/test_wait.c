/* test_wait.c — OpenSHMEM 1.4 shmem_TYPENAME_test (14 point-to-point
 * types, Table p2psynctypes) and the widened shmem_TYPENAME_wait_until.
 * The C11 shmem_test / shmem_wait_until macros are the header's (#128);
 * this file calls them and the typed names they select.
 *
 * Values that a signed compare or a narrower load get wrong:
 *   unsigned: all-bits-one > 1 is true; 1 > a threshold just below
 *     all-bits-one is false. A signed compare inverts both
 *     (uint64: 1 > 0xFFFFFFFFFFFFFFF0; ushort: 0xFFFF > 1 and
 *     1 > 0xFFF0).
 *   signed: -1 > 1 is false; -1 < 0 is true. An unsigned compare
 *     inverts both.
 *   width: a value with only the upper half set must compare EQ to
 *     itself. A load of half the width sees 0.
 *
 * shmem_uint64_test returns 0, then 1 after a remote put of 1. The
 * wait for that 1 is a loop of shmem_uint64_test, not a spin outside
 * the library. On UCX_TLS=tcp the putter's p completes only when the
 * waiter drives progress inside that loop; a test that did not
 * progress hangs (timeout 124).
 *
 * shmem_uint64_wait_until(GT, 0xFFFFFFFFFFFFFFF0) does not return
 * while the cell is still 1. A signed compare would return immediately
 * (1 > -16). Same shape for ushort and 0xFFF0.
 *
 * What this does NOT prove: partial updates (the waiter's load is one
 * atomic; tests-c/wait_tear_probe.c owns the writer-path probe) or
 * that a put on UCX sm needed the waiter's progress (cma does not).
 * Context forms are not in 1.4. The 1.5 _all/_any/_some forms are not
 * called.
 *
 * On main this file does not link (shmem_uint64_test is absent).
 * Needs np >= 2. Exit 0 on success.
 */
#include <shmem.h>
#include <stdio.h>

typedef long long p2p_longlong;
typedef unsigned short p2p_ushort;
typedef unsigned int p2p_uint;
typedef unsigned long p2p_ulong;
typedef unsigned long long p2p_ulonglong;

/* P2P_TYPES rows are Table p2psynctypes in order. The Rust test
 * test_wait_c_covers_the_p2p_table parses lines that start with X(.
 * Columns: kind, C type (one token), field, TYPENAME, wide, max, thresh.
 * kind S = signed, U = unsigned. wide has only the upper half set.
 * max/thresh are meaningful for U; S passes 0. Multi-word C types are
 * the typedefs above so a cast (TYPE) stays one token. */
#define P2P_TYPES(X)                                                           \
    X(S, short, v_short, short, 0x0100, 0, 0)                                 \
    X(S, int, v_int, int, 0x00010000, 0, 0)                                   \
    X(S, long, v_long, long, 0x100000000L, 0, 0)                              \
    X(S, p2p_longlong, v_longlong, longlong, 0x100000000LL, 0, 0)             \
    X(U, p2p_ushort, v_ushort, ushort, 0x0100, 0xFFFF, 0xFFF0)                \
    X(U, p2p_uint, v_uint, uint, 0x00010000U, 0xFFFFFFFFU, 0xFFFFFFF0U)       \
    X(U, p2p_ulong, v_ulong, ulong, 0x100000000UL, 0xFFFFFFFFFFFFFFFFUL,      \
      0xFFFFFFFFFFFFFFF0UL)                                                   \
    X(U, p2p_ulonglong, v_ulonglong, ulonglong, 0x100000000ULL,               \
      0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFF0ULL)                           \
    X(S, int32_t, v_int32, int32, 0x00010000, 0, 0)                           \
    X(S, int64_t, v_int64, int64, 0x100000000LL, 0, 0)                        \
    X(U, uint32_t, v_uint32, uint32, 0x00010000U, 0xFFFFFFFFU, 0xFFFFFFF0U)   \
    X(U, uint64_t, v_uint64, uint64, 0x100000000ULL, UINT64_MAX,              \
      0xFFFFFFFFFFFFFFF0ULL)                                                  \
    X(U, size_t, v_size, size, 0x100000000ULL, SIZE_MAX,                      \
      0xFFFFFFFFFFFFFFF0ULL)                                                  \
    X(S, ptrdiff_t, v_ptrdiff, ptrdiff, 0x100000000LL, 0, 0)

_Static_assert(sizeof(short) == 2 && sizeof(unsigned short) == 2, "16-bit");
_Static_assert(sizeof(int) == 4 && sizeof(unsigned int) == 4, "32-bit int");
_Static_assert(sizeof(long) == 8 && sizeof(unsigned long) == 8, "LP64 long");
_Static_assert(sizeof(long long) == 8 && sizeof(unsigned long long) == 8, "64-bit");
_Static_assert(sizeof(int32_t) == 4 && sizeof(uint32_t) == 4, "exact 32");
_Static_assert(sizeof(int64_t) == 8 && sizeof(uint64_t) == 8, "exact 64");
_Static_assert(sizeof(size_t) == 8 && sizeof(ptrdiff_t) == 8, "LP64 size/ptrdiff");

struct cells {
    short v_short;
    int v_int;
    long v_long;
    long long v_longlong;
    unsigned short v_ushort;
    unsigned int v_uint;
    unsigned long v_ulong;
    unsigned long long v_ulonglong;
    int32_t v_int32;
    int64_t v_int64;
    uint32_t v_uint32;
    uint64_t v_uint64;
    size_t v_size;
    ptrdiff_t v_ptrdiff;
};

static struct cells sl;
static int ready;
static int me;
static int errors;
static int checks;
static int paired;
static int partner;
static int pinger;

static void expect_test(const char *what, int got, int want) {
    checks++;
    if (got != want) {
        fprintf(stderr, "test_wait: PE %d: %s returned %d, want %d\n", me, what, got, want);
        fflush(stderr);
        errors++;
    }
}

/* Signed: -1 > 1 is false, -1 < 0 is true. A too-narrow load of WIDE is 0. */
#define LOCAL_S(TYPE, FIELD, NAME, WIDE, MAXV, THRESH)                                 \
    do {                                                                               \
        (void)(MAXV);                                                                  \
        (void)(THRESH);                                                                \
        sl.FIELD = (TYPE)-1;                                                           \
        expect_test(#NAME " -1>1", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_GT, (TYPE)1), 0); \
        expect_test(#NAME " -1<0", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_LT, (TYPE)0), 1); \
        sl.FIELD = (TYPE)(WIDE);                                                       \
        expect_test(#NAME " width", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_EQ, (TYPE)(WIDE)), 1); \
        expect_test(#NAME " width!=0", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_EQ, (TYPE)0), 0); \
        sl.FIELD = (TYPE)-1;                                                           \
        if (shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_LT, (TYPE)0) == 1)                \
            shmem_##NAME##_wait_until(&sl.FIELD, SHMEM_CMP_LT, (TYPE)0);               \
        else                                                                           \
            expect_test(#NAME " wait -1<0", 0, 1);                                     \
    } while (0)

/* Unsigned: MAX > 1 is true; 1 > THRESH is false. A signed cast inverts both. */
#define LOCAL_U(TYPE, FIELD, NAME, WIDE, MAXV, THRESH)                                 \
    do {                                                                               \
        sl.FIELD = (TYPE)(MAXV);                                                       \
        expect_test(#NAME " MAX>1", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_GT, (TYPE)1), 1); \
        expect_test(#NAME " MAX>=1", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_GE, (TYPE)1), 1); \
        expect_test(#NAME " MAX<=1", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_LE, (TYPE)1), 0); \
        sl.FIELD = (TYPE)1;                                                            \
        expect_test(#NAME " 1>MAX", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_GT, (TYPE)(MAXV)), 0); \
        expect_test(#NAME " 1>THRESH",                                                     \
                    shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_GT, (TYPE)(THRESH)), 0);  \
        expect_test(#NAME " 1<=MAX", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_LE, (TYPE)(MAXV)), 1); \
        expect_test(#NAME " 1>=MAX", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_GE, (TYPE)(MAXV)), 0); \
        expect_test(#NAME " 1!=MAX", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_NE, (TYPE)(MAXV)), 1); \
        sl.FIELD = (TYPE)(WIDE);                                                       \
        expect_test(#NAME " width", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_EQ, (TYPE)(WIDE)), 1); \
        expect_test(#NAME " width!=0", shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_EQ, (TYPE)0), 0); \
        sl.FIELD = (TYPE)(MAXV);                                                       \
        if (shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_GT, (TYPE)1) == 1)                \
            shmem_##NAME##_wait_until(&sl.FIELD, SHMEM_CMP_GT, (TYPE)1);               \
        else                                                                           \
            expect_test(#NAME " wait MAX>1", 0, 1);                                    \
    } while (0)

#define LOCAL_ROW(KIND, TYPE, FIELD, NAME, WIDE, MAXV, THRESH) \
    LOCAL_##KIND(TYPE, FIELD, NAME, WIDE, MAXV, THRESH);

/* Remote: test returns 0, then a loop of test returns 1 after one put of WIDE.
 * The loop is what serves the putter on a transport without offload. */
#define REMOTE_EQ(KIND, TYPE, FIELD, NAME, WIDE, MAXV, THRESH)                         \
    do {                                                                               \
        (void)sizeof(TYPE);                                                            \
        sl.FIELD = 0;                                                                  \
        ready = 0;                                                                     \
        shmem_barrier_all();                                                           \
        if (paired && !pinger) {                                                       \
            expect_test(#NAME " before put",                                           \
                        shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_EQ, (TYPE)(WIDE)), 0); \
            shmem_int_p(&ready, 1, partner);                                           \
            while (shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_EQ, (TYPE)(WIDE)) == 0)    \
                ;                                                                      \
            checks++;                                                                  \
            if (sl.FIELD != (TYPE)(WIDE)) {                                            \
                fprintf(stderr,                                                        \
                        "test_wait: PE %d: %s test loop returned on a value a narrower load would see\n", \
                        me, #NAME);                                                    \
                fflush(stderr);                                                        \
                errors++;                                                              \
            }                                                                          \
        } else if (paired) {                                                           \
            shmem_int_wait_until(&ready, SHMEM_CMP_EQ, 1);                             \
            shmem_##NAME##_p(&sl.FIELD, (TYPE)(WIDE), partner);                        \
        }                                                                              \
        shmem_barrier_all();                                                           \
    } while (0)

#define REMOTE_ROW(KIND, TYPE, FIELD, NAME, WIDE, MAXV, THRESH) \
    REMOTE_EQ(KIND, TYPE, FIELD, NAME, WIDE, MAXV, THRESH);

/* Wait until GT THRESH. The cell starts at 1, which a signed compare
 * treats as greater than a high unsigned threshold. The waiter signals
 * that it has observed test()==0 before waiting, so a signed wait_until
 * returns while the cell is still 1 and the check fails without hanging.
 * The putter then stores THRESH+1, which is greater unsigned and does
 * not wrap. */
#define WAIT_GT(TYPE, FIELD, NAME, THRESH)                                             \
    do {                                                                               \
        sl.FIELD = (TYPE)1;                                                            \
        ready = 0;                                                                     \
        shmem_barrier_all();                                                           \
        if (paired && !pinger) {                                                       \
            expect_test(#NAME " 1>THRESH",                                             \
                        shmem_##NAME##_test(&sl.FIELD, SHMEM_CMP_GT, (TYPE)(THRESH)), 0); \
            shmem_int_p(&ready, 1, partner);                                           \
            shmem_##NAME##_wait_until(&sl.FIELD, SHMEM_CMP_GT, (TYPE)(THRESH));        \
            checks++;                                                                  \
            if (sl.FIELD == (TYPE)1 || !(sl.FIELD > (TYPE)(THRESH))) {                 \
                fprintf(stderr,                                                        \
                        "test_wait: PE %d: %s wait_until returned on a value that is not greater unsigned\n", \
                        me, #NAME);                                                    \
                fflush(stderr);                                                        \
                errors++;                                                              \
            }                                                                          \
        } else if (paired) {                                                           \
            shmem_int_wait_until(&ready, SHMEM_CMP_EQ, 1);                             \
            shmem_##NAME##_p(&sl.FIELD, (TYPE)(THRESH) + (TYPE)1, partner);            \
        }                                                                              \
        shmem_barrier_all();                                                           \
    } while (0)

int main(void) {
    shmem_init();
    me = shmem_my_pe();
    int npes = shmem_n_pes();
    if (npes < 2) {
        fprintf(stderr, "test_wait: needs np >= 2\n");
        shmem_global_exit(1);
    }
    partner = me ^ 1;
    paired = partner < npes;
    pinger = paired && (me % 2) == 0;

    P2P_TYPES(LOCAL_ROW);

    /* Literals the issue names. uint64 and ushort, every operator whose
     * truth flips under a signed cast, plus the C11 generic (ushort is
     * its own arm; uint64_t aliases unsigned long on LP64, so the
     * generic calls shmem_ulong_test, not shmem_uint64_test — the typed
     * call above is the uint64 symbol). */
    sl.v_uint64 = UINT64_MAX;
    expect_test("uint64 UINT64_MAX>1", shmem_uint64_test(&sl.v_uint64, SHMEM_CMP_GT, 1), 1);
    sl.v_uint64 = 1;
    expect_test("uint64 1>0xFFFFFFFFFFFFFFF0",
                shmem_uint64_test(&sl.v_uint64, SHMEM_CMP_GT, 0xFFFFFFFFFFFFFFF0ULL), 0);
    sl.v_ushort = 0xFFFF;
    expect_test("ushort 0xFFFF>1", shmem_ushort_test(&sl.v_ushort, SHMEM_CMP_GT, 1), 1);
    sl.v_ushort = 1;
    expect_test("ushort 1>0xFFFF", shmem_ushort_test(&sl.v_ushort, SHMEM_CMP_GT, 0xFFFF), 0);
    expect_test("ushort 1>0xFFF0", shmem_ushort_test(&sl.v_ushort, SHMEM_CMP_GT, 0xFFF0), 0);

    sl.v_ushort = 0xFFFF;
    expect_test("c11 ushort 0xFFFF>1", shmem_test(&sl.v_ushort, SHMEM_CMP_GT, (unsigned short)1), 1);
    if (shmem_test(&sl.v_ushort, SHMEM_CMP_GT, (unsigned short)1) == 1)
        shmem_wait_until(&sl.v_ushort, SHMEM_CMP_GT, (unsigned short)1);
    sl.v_uint64 = UINT64_MAX;
    expect_test("c11 uint64 alias MAX>1", shmem_test(&sl.v_uint64, SHMEM_CMP_GT, (uint64_t)1), 1);

    /* Issue: shmem_uint64_test returns 0, then 1 after a put of 1. */
    sl.v_uint64 = 0;
    ready = 0;
    shmem_barrier_all();
    if (paired && !pinger) {
        expect_test("uint64 before put of 1", shmem_uint64_test(&sl.v_uint64, SHMEM_CMP_EQ, 1), 0);
        shmem_int_p(&ready, 1, partner);
        while (shmem_uint64_test(&sl.v_uint64, SHMEM_CMP_EQ, 1) == 0)
            ;
        checks++;
        if (sl.v_uint64 != 1) {
            fprintf(stderr, "test_wait: PE %d: uint64 test loop returned on %llu\n", me,
                    (unsigned long long)sl.v_uint64);
            fflush(stderr);
            errors++;
        }
    } else if (paired) {
        shmem_int_wait_until(&ready, SHMEM_CMP_EQ, 1);
        shmem_uint64_p(&sl.v_uint64, 1, partner);
    }
    shmem_barrier_all();

    P2P_TYPES(REMOTE_ROW);

    WAIT_GT(uint64_t, v_uint64, uint64, 0xFFFFFFFFFFFFFFF0ULL);
    WAIT_GT(unsigned short, v_ushort, ushort, 0xFFF0);

    shmem_barrier_all();
    if (errors) {
        fprintf(stderr, "test_wait: PE %d: %d failures\n", me, errors);
        shmem_global_exit(1);
    }
    printf("test_wait: PE %d OK checks=%d\n", me, checks);
    fflush(stdout);
    shmem_finalize();
    return 0;
}
