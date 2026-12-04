/* zero_length.c — zero-length calls with NULL buffers (#108; OpenSHMEM 1.3
 * Annex C, "Use of NULL pointers with non-zero len specified": "len is 0,
 * pointer is NULL: supported", "len is 0, pointer is not NULL: supported").
 *
 * On the whole job and on a sub-set and a strided set (np >= 3 / np >= 2),
 * every member calls every C collective that has a data buffer —
 * shmem_broadcast32/64, shmem_fcollect32/64, shmem_collect32/64, the seven
 * shmem_int_*_to_all, one sum per other integer/real reduction type, the
 * eight long double and complex reductions (shmem_longdouble_{max,min,sum,
 * prod}_to_all, shmem_complex{f,d}_{sum,prod}_to_all, #84),
 * shmem_alltoall32/64 and shmem_alltoalls32/64 (dst = sst = 1, as SOS
 * nop_collectives) — with
 * zero elements, three times:
 *   1. dest = source = NULL (the SOS nop_collectives shape);
 *   2. dest = source = a stack array (non-NULL, not symmetric);
 *   3. dest = a symmetric heap block pre-filled with a sentinel, source a
 *      heap block: afterwards the sentinel must be intact (nothing written).
 * Then, back-to-back on the same set with no barrier, non-empty control
 * calls (broadcast32 from a non-zero root, fcollect64, collect32 where the
 * even members contribute (NULL, 0) and the odd ones 2 elements,
 * int_sum_to_all, alltoall32, alltoalls64 with dst = 2) whose dest is
 * checked element by element: a zero-length call that left the collective
 * framework's signal counts unmatched would hang a control call (timeout)
 * or let it return with stale data. Zero-count RMA with NULL buffers
 * (putmem, getmem, int_put, iput32, int_iget, putmem_nbi, getmem_nbi) is
 * run once as well (it was already a no-op).
 *
 * Every call gets its own pSync slot (initialized to SHMEM_SYNC_VALUE) and
 * sets are separated by shmem_barrier_all, so no pSync is reused before the
 * collectives that used it completed (§Collective Routines); the
 * implementation never reads pSync anyway. What this does NOT prove: that a
 * zero-count reduction synchronizes (it posts nothing — §Reductions does
 * not ask for synchronization), or anything about NULL with a non-zero
 * count (fatal; tools/zero_length_usage_check.sh). Any mismatch exits the
 * job with status 1. */
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAXPES 64
#define SLOTS 128
#define SENTINEL 0x5A5A5A5A5A5A5A5Aull
#define ZBYTES (8 * MAXPES)

static long psync[SLOTS][SHMEM_REDUCE_SYNC_SIZE];
static int slot;
static short wrk_short[SHMEM_REDUCE_MIN_WRKDATA_SIZE];
static int wrk_int[SHMEM_REDUCE_MIN_WRKDATA_SIZE];
static long wrk_long[SHMEM_REDUCE_MIN_WRKDATA_SIZE];
static long long wrk_longlong[SHMEM_REDUCE_MIN_WRKDATA_SIZE];
static float wrk_float[SHMEM_REDUCE_MIN_WRKDATA_SIZE];
static double wrk_double[SHMEM_REDUCE_MIN_WRKDATA_SIZE];
static long double wrk_longdouble[SHMEM_REDUCE_MIN_WRKDATA_SIZE];
static float _Complex wrk_complexf[SHMEM_REDUCE_MIN_WRKDATA_SIZE];
static double _Complex wrk_complexd[SHMEM_REDUCE_MIN_WRKDATA_SIZE];

static int me, npes, errors;

struct set { int start, log, size; };

static int member_pe(struct set s, int k) { return s.start + k * (1 << s.log); }

static int index_of(struct set s, int pe) {
    for (int k = 0; k < s.size; k++)
        if (member_pe(s, k) == pe)
            return k;
    return -1;
}

static long *next_psync(void) {
    if (slot >= SLOTS) {
        fprintf(stderr, "zero_length: out of pSync slots\n");
        shmem_global_exit(1);
    }
    return psync[slot++];
}

static void fail(const char *what, int i, unsigned long long got, unsigned long long want) {
    if (errors++ < 8)
        fprintf(stderr, "zero_length: PE %d: %s [%d] = %#llx, want %#llx\n", me, what, i, got, want);
}

/* Every buffered collective with zero elements on `dest` / `source`. */
static void zero_calls(struct set s, void *dest, const void *source) {
    int st = s.start, lg = s.log, sz = s.size;
    shmem_broadcast32(dest, source, 0, 0, st, lg, sz, next_psync());
    shmem_broadcast64(dest, source, 0, sz - 1, st, lg, sz, next_psync());
    shmem_fcollect32(dest, source, 0, st, lg, sz, next_psync());
    shmem_fcollect64(dest, source, 0, st, lg, sz, next_psync());
    shmem_collect32(dest, source, 0, st, lg, sz, next_psync());
    shmem_collect64(dest, source, 0, st, lg, sz, next_psync());
    int *di = dest;
    const int *si = source;
    shmem_int_and_to_all(di, si, 0, st, lg, sz, wrk_int, next_psync());
    shmem_int_or_to_all(di, si, 0, st, lg, sz, wrk_int, next_psync());
    shmem_int_xor_to_all(di, si, 0, st, lg, sz, wrk_int, next_psync());
    shmem_int_min_to_all(di, si, 0, st, lg, sz, wrk_int, next_psync());
    shmem_int_max_to_all(di, si, 0, st, lg, sz, wrk_int, next_psync());
    shmem_int_sum_to_all(di, si, 0, st, lg, sz, wrk_int, next_psync());
    shmem_int_prod_to_all(di, si, 0, st, lg, sz, wrk_int, next_psync());
    shmem_short_sum_to_all(dest, source, 0, st, lg, sz, wrk_short, next_psync());
    shmem_long_sum_to_all(dest, source, 0, st, lg, sz, wrk_long, next_psync());
    shmem_longlong_sum_to_all(dest, source, 0, st, lg, sz, wrk_longlong, next_psync());
    shmem_float_sum_to_all(dest, source, 0, st, lg, sz, wrk_float, next_psync());
    shmem_double_sum_to_all(dest, source, 0, st, lg, sz, wrk_double, next_psync());
    shmem_longdouble_max_to_all(dest, source, 0, st, lg, sz, wrk_longdouble, next_psync());
    shmem_longdouble_min_to_all(dest, source, 0, st, lg, sz, wrk_longdouble, next_psync());
    shmem_longdouble_sum_to_all(dest, source, 0, st, lg, sz, wrk_longdouble, next_psync());
    shmem_longdouble_prod_to_all(dest, source, 0, st, lg, sz, wrk_longdouble, next_psync());
    shmem_complexf_sum_to_all(dest, source, 0, st, lg, sz, wrk_complexf, next_psync());
    shmem_complexf_prod_to_all(dest, source, 0, st, lg, sz, wrk_complexf, next_psync());
    shmem_complexd_sum_to_all(dest, source, 0, st, lg, sz, wrk_complexd, next_psync());
    shmem_complexd_prod_to_all(dest, source, 0, st, lg, sz, wrk_complexd, next_psync());
    shmem_alltoall32(dest, source, 0, st, lg, sz, next_psync());
    shmem_alltoall64(dest, source, 0, st, lg, sz, next_psync());
    shmem_alltoalls32(dest, source, 1, 1, 0, st, lg, sz, next_psync());
    shmem_alltoalls64(dest, source, 1, 1, 0, st, lg, sz, next_psync());
}

/* Control calls with data, right after the zero-length ones. */
static void control_calls(struct set s, int idx, uint32_t *b32, uint64_t *f64, uint32_t *c32,
                          int *sum, uint32_t *a32, uint64_t *as64, uint32_t *src32,
                          uint64_t *src64, int *srci) {
    int st = s.start, lg = s.log, sz = s.size, root = sz - 1;
    char what[64];

    for (int i = 0; i < 3; i++) src32[i] = 0xB0000000u + (uint32_t) (member_pe(s, root) * 16 + i);
    shmem_broadcast32(b32, src32, 3, root, st, lg, sz, next_psync());
    for (int i = 0; i < 4; i++) {
        uint32_t want = (idx == root || i == 3) ? (uint32_t) SENTINEL
                                                : 0xB0000000u + (uint32_t) (member_pe(s, root) * 16 + i);
        snprintf(what, sizeof what, "broadcast32 set(%d,%d,%d)", st, lg, sz);
        if (b32[i] != want) fail(what, i, b32[i], want);
    }

    for (int i = 0; i < 2; i++) src64[i] = ((uint64_t) (me + 1) << 40) | (uint64_t) i;
    shmem_fcollect64(f64, src64, 2, st, lg, sz, next_psync());
    for (int k = 0; k < sz; k++)
        for (int i = 0; i < 2; i++) {
            uint64_t want = ((uint64_t) (member_pe(s, k) + 1) << 40) | (uint64_t) i;
            snprintf(what, sizeof what, "fcollect64 set(%d,%d,%d)", st, lg, sz);
            if (f64[k * 2 + i] != want) fail(what, k * 2 + i, f64[k * 2 + i], want);
        }

    /* Even members contribute (NULL, 0) and still receive. */
    for (int i = 0; i < 2; i++) src32[i] = 0xC0000000u + (uint32_t) (me * 16 + i);
    if (idx % 2 == 0)
        shmem_collect32(c32, NULL, 0, st, lg, sz, next_psync());
    else
        shmem_collect32(c32, src32, 2, st, lg, sz, next_psync());
    int at = 0;
    for (int k = 0; k < sz; k++)
        if (k % 2 == 1)
            for (int i = 0; i < 2; i++, at++) {
                uint32_t want = 0xC0000000u + (uint32_t) (member_pe(s, k) * 16 + i);
                snprintf(what, sizeof what, "collect32 set(%d,%d,%d)", st, lg, sz);
                if (c32[at] != want) fail(what, at, c32[at], want);
            }
    snprintf(what, sizeof what, "collect32 tail set(%d,%d,%d)", st, lg, sz);
    if (c32[at] != (uint32_t) SENTINEL) fail(what, at, c32[at], (uint32_t) SENTINEL);

    for (int i = 0; i < 3; i++) srci[i] = me + i;
    shmem_int_sum_to_all(sum, srci, 3, st, lg, sz, wrk_int, next_psync());
    for (int i = 0; i < 3; i++) {
        int want = 0;
        for (int k = 0; k < sz; k++) want += member_pe(s, k) + i;
        snprintf(what, sizeof what, "int_sum set(%d,%d,%d)", st, lg, sz);
        if (sum[i] != want) fail(what, i, (unsigned) sum[i], (unsigned) want);
    }

    for (int j = 0; j < sz; j++)
        for (int e = 0; e < 2; e++) src32[j * 2 + e] = (uint32_t) (me * 1000 + j * 10 + e);
    shmem_alltoall32(a32, src32, 2, st, lg, sz, next_psync());
    for (int i = 0; i < sz; i++)
        for (int e = 0; e < 2; e++) {
            uint32_t want = (uint32_t) (member_pe(s, i) * 1000 + idx * 10 + e);
            snprintf(what, sizeof what, "alltoall32 set(%d,%d,%d)", st, lg, sz);
            if (a32[i * 2 + e] != want) fail(what, i * 2 + e, a32[i * 2 + e], want);
        }

    for (int j = 0; j < sz; j++) src64[j] = (uint64_t) (me * 1000 + j) | (1ull << 50);
    shmem_alltoalls64(as64, src64, 2, 1, 1, st, lg, sz, next_psync());
    for (int i = 0; i < sz; i++) {
        uint64_t want = (uint64_t) (member_pe(s, i) * 1000 + idx) | (1ull << 50);
        snprintf(what, sizeof what, "alltoalls64 set(%d,%d,%d)", st, lg, sz);
        if (as64[i * 2] != want) fail(what, i * 2, as64[i * 2], want);
        if (as64[i * 2 + 1] != SENTINEL) fail(what, i * 2 + 1, as64[i * 2 + 1], SENTINEL);
    }
}

int main(void) {
    for (int k = 0; k < SLOTS; k++)
        for (int i = 0; i < SHMEM_REDUCE_SYNC_SIZE; i++) psync[k][i] = SHMEM_SYNC_VALUE;

    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes > MAXPES) {
        if (me == 0) fprintf(stderr, "zero_length: at most %d PEs\n", MAXPES);
        shmem_global_exit(1);
    }

    /* Zero-count RMA with NULL buffers: no translation, no transfer. */
    int right = (me + 1) % npes;
    shmem_putmem(NULL, NULL, 0, right);
    shmem_getmem(NULL, NULL, 0, right);
    shmem_int_put(NULL, NULL, 0, right);
    shmem_iput32(NULL, NULL, 1, 1, 0, right);
    shmem_int_iget(NULL, NULL, 1, 1, 0, right);
    shmem_putmem_nbi(NULL, NULL, 0, right);
    shmem_getmem_nbi(NULL, NULL, 0, right);
    shmem_quiet();

    /* One block of heap per buffer; every dest starts as the sentinel. */
    enum { ZDEST, ZSRC, B32, F64, C32, SUM, A32, AS64, NBUF };
    unsigned char *heap = shmem_malloc(NBUF * ZBYTES * 2);
    void *buf[NBUF];
    for (int b = 0; b < NBUF; b++) buf[b] = heap + b * ZBYTES * 2;
    uint32_t src32[2 * MAXPES];
    uint64_t src64[2 * MAXPES];
    int srci[3];
    long on_stack[4] = {0};

    struct set sets[3] = {{0, 0, npes}, {1, 0, npes - 1}, {0, 1, (npes + 1) / 2}};
    int nsets = npes >= 3 ? 3 : (npes == 2 ? 2 : 1);
    if (npes == 2) sets[1] = sets[2];   /* {0,1,1}: PE 0 alone, strided */
    int ran = 0;
    for (int n = 0; n < nsets; n++) {
        struct set s = sets[n];
        memset(heap, 0x5A, NBUF * ZBYTES * 2);
        slot = 0;
        shmem_barrier_all();   /* every dest is ready (§shmem_broadcast etc.) */
        int idx = index_of(s, me);
        if (idx >= 0) {
            zero_calls(s, NULL, NULL);
            zero_calls(s, on_stack, on_stack);
            zero_calls(s, buf[ZDEST], buf[ZSRC]);
            control_calls(s, idx, buf[B32], buf[F64], buf[C32], buf[SUM], buf[A32], buf[AS64],
                          src32, src64, srci);
            ran++;
        }
        shmem_barrier_all();   /* every peer's calls are complete */
        const unsigned char *z = buf[ZDEST];
        for (int i = 0; i < ZBYTES * 2; i++)
            if (z[i] != 0x5A) {
                fail("zero-length dest written", i, z[i], 0x5A);
                break;
            }
    }

    shmem_free(heap);
    if (errors) {
        fprintf(stderr, "zero_length: PE %d: %d mismatches\n", me, errors);
        shmem_global_exit(1);
    }
    printf("zero_length: PE %d ok (%d sets)\n", me, ran);
    shmem_finalize();
    return 0;
}
