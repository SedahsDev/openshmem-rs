/* collectives.c — shmem_broadcast32/64, shmem_collect32/64 and
 * shmem_fcollect32/64 over strided, offset, size-1 and non-power-of-two
 * active sets (#80).
 *
 * Each iteration fills every dest region with a sentinel, synchronizes
 * once (the §shmem_broadcast / §shmem_collect "dest ready" precondition),
 * then runs all six routines on every active set this PE belongs to
 * back-to-back — no barrier between calls, the SAME pSync for every
 * broadcast and the same one for every collect — each into its own dest
 * region, and checks this PE's dest right after each call returns:
 *   - broadcast: the root (PE_root != 0 on most steps) still holds the
 *     sentinel everywhere; every other member holds the root's source,
 *     and the sentinel survives past nelems;
 *   - fcollect: every member's nelems elements in active-set order;
 *   - collect: per-PE nelems that differ and are zero on some PEs,
 *     concatenated in active-set order (prefix-sum offsets);
 * plus a collect64 over the whole job into a static (data-segment) dest.
 * pSync is initialized as the specification requires but is never used by
 * the implementation. Any mismatch exits the job with status 1. */
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAXE 9      /* largest per-PE contribution, elements */
#define MAXPES 64   /* static dest capacity */
#define ITERATIONS 10
#define SENTINEL_BYTE 0xEE

static long pSync_bcast[SHMEM_BCAST_SYNC_SIZE];
static long pSync_collect[SHMEM_COLLECT_SYNC_SIZE];
static uint64_t static_dest[MAXE * MAXPES + 2];

static int npes, me, errors, checks;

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

/* The element PE `pe` contributes at position `i` of `step`; 64-bit
 * values also carry bits above 32 so a 32-bit truncation is caught. */
static uint64_t value(int step, int pe, int i, int width) {
    uint64_t v = (uint64_t) step * 1000003u + (uint64_t) pe * 1009u + (uint64_t) i + 1;
    return width == 8 ? v | ((uint64_t) (pe + 1) << 40) : (uint32_t) v;
}

static uint64_t load(const void *base, int i, int width) {
    return width == 8 ? ((const uint64_t *) base)[i] : ((const uint32_t *) base)[i];
}

static void store(void *base, int i, int width, uint64_t v) {
    if (width == 8)
        ((uint64_t *) base)[i] = v;
    else
        ((uint32_t *) base)[i] = (uint32_t) v;
}

static uint64_t sentinel(int width) {
    return width == 8 ? 0xEEEEEEEEEEEEEEEEull : 0xEEEEEEEEull;
}

static void expect(const char *what, int step, struct set s, const void *dest, int i, int width,
                   uint64_t want) {
    checks++;
    uint64_t got = load(dest, i, width);
    if (got != want) {
        if (errors < 10)
            fprintf(stderr,
                    "collectives: PE %d step %d %s set (%d,%d,%d) elem %d: got %#llx want %#llx\n",
                    me, step, what, s.start, s.log, s.size, i, (unsigned long long) got,
                    (unsigned long long) want);
        errors++;
    }
}

static void fill_source(void *source, int step, int n, int width) {
    for (int i = 0; i < n; i++)
        store(source, i, width, value(step, me, i, width));
}

/* Per-member collect counts: zero on every third member (rotating). */
static int collect_count(int step, int k) {
    return (k + step) % 3 == 0 ? 0 : 1 + (k + step) % MAXE;
}

int main(void) {
    for (int i = 0; i < SHMEM_BCAST_SYNC_SIZE; i++)
        pSync_bcast[i] = SHMEM_SYNC_VALUE;
    for (int i = 0; i < SHMEM_COLLECT_SYNC_SIZE; i++)
        pSync_collect[i] = SHMEM_SYNC_VALUE;
    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes > MAXPES) {
        if (me == 0)
            fprintf(stderr, "collectives: needs at most %d PEs\n", MAXPES);
        shmem_global_exit(1);
    }

    struct set all[] = {
        {0, 0, npes},           {1, 0, npes - 1}, {0, 1, (npes + 1) / 2}, {1, 1, npes / 2},
        {0, 0, 2},              {1, 0, 2},        {0, 2, (npes + 3) / 4}, {me, 0, 1},
    };
    int nsets = (int) (sizeof all / sizeof all[0]);
    /* Six dest regions per set: bcast32, bcast64, fcollect32, fcollect64,
     * collect32, collect64 — each the largest concatenation plus a
     * two-element guard, in 64-bit units. */
    size_t region = (size_t) (MAXE * npes + 2) * sizeof(uint64_t);
    size_t dest_bytes = (size_t) nsets * 6 * region;
    unsigned char *dests = shmem_malloc(dest_bytes);
    void *source = shmem_malloc(MAXE * sizeof(uint64_t));
    if (dests == NULL || source == NULL) {
        fprintf(stderr, "collectives: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }

    for (int iteration = 0; iteration < ITERATIONS; iteration++) {
        memset(dests, SENTINEL_BYTE, dest_bytes);
        memset(static_dest, SENTINEL_BYTE, sizeof static_dest);
        shmem_barrier_all();
        for (int slot = 0; slot < nsets; slot++) {
            struct set s = all[slot];
            if (!fits(s))
                continue;
            int index = index_of(s, me);
            if (index < 0)
                continue;
            int step = iteration * nsets + slot;
            for (int w = 0; w < 2; w++) {
                int width = w == 0 ? 4 : 8;
                unsigned char *d;

                /* broadcast */
                int root = (step + 1 + w) % s.size;
                int n = 1 + (step + w) % MAXE;
                d = dests + ((size_t) slot * 6 + 0 + w) * region;
                fill_source(source, step, n, width);
                if (width == 4)
                    shmem_broadcast32(d, source, (size_t) n, root, s.start, s.log, s.size,
                                      pSync_bcast);
                else
                    shmem_broadcast64(d, source, (size_t) n, root, s.start, s.log, s.size,
                                      pSync_bcast);
                for (int i = 0; i < n + 2; i++)
                    expect(index == root ? "broadcast(root dest)" : "broadcast", step, s, d, i,
                           width,
                           index == root || i >= n
                               ? sentinel(width)
                               : value(step, member_pe(s, root), i, width));

                /* fcollect */
                n = (step + w) % 4; /* includes nelems == 0 */
                d = dests + ((size_t) slot * 6 + 2 + w) * region;
                fill_source(source, step, n, width);
                if (width == 4)
                    shmem_fcollect32(d, source, (size_t) n, s.start, s.log, s.size,
                                     pSync_collect);
                else
                    shmem_fcollect64(d, source, (size_t) n, s.start, s.log, s.size,
                                     pSync_collect);
                for (int k = 0; k < s.size; k++)
                    for (int i = 0; i < n; i++)
                        expect("fcollect", step, s, d, k * n + i, width,
                               value(step, member_pe(s, k), i, width));
                for (int i = 0; i < 2; i++)
                    expect("fcollect(guard)", step, s, d, s.size * n + i, width, sentinel(width));

                /* collect: counts differ per member, zero on some */
                d = dests + ((size_t) slot * 6 + 4 + w) * region;
                fill_source(source, step, collect_count(step, index), width);
                if (width == 4)
                    shmem_collect32(d, source, (size_t) collect_count(step, index), s.start,
                                    s.log, s.size, pSync_collect);
                else
                    shmem_collect64(d, source, (size_t) collect_count(step, index), s.start,
                                    s.log, s.size, pSync_collect);
                int at = 0;
                for (int k = 0; k < s.size; k++)
                    for (int i = 0; i < collect_count(step, k); i++)
                        expect("collect", step, s, d, at++, width,
                               value(step, member_pe(s, k), i, width));
                for (int i = 0; i < 2; i++)
                    expect("collect(guard)", step, s, d, at + i, width, sentinel(width));
            }
        }
        /* collect64 into a static (data-segment) dest over the whole job. */
        struct set job = {0, 0, npes};
        int step = iteration;
        fill_source(source, step, collect_count(step, me), 8);
        shmem_collect64(static_dest, source, (size_t) collect_count(step, me), 0, 0, npes,
                        pSync_collect);
        int at = 0;
        for (int k = 0; k < npes; k++)
            for (int i = 0; i < collect_count(step, k); i++)
                expect("collect64(static)", step, job, static_dest, at++, 8, value(step, k, i, 8));
        expect("collect64(static guard)", step, job, static_dest, at, 8, sentinel(8));
        shmem_barrier_all();
    }

    shmem_free(source);
    shmem_free(dests);
    if (errors) {
        fprintf(stderr, "collectives: PE %d: %d of %d checks failed\n", me, errors, checks);
        shmem_global_exit(1);
    }
    printf("collectives: PE %d OK (%d checks)\n", me, checks);
    shmem_finalize();
    return 0;
}
