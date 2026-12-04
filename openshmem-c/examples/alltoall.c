/* alltoall.c — shmem_alltoall32/64 and shmem_alltoalls32/64 over strided,
 * offset, size-1 and non-power-of-two active sets (#81).
 *
 * Each iteration fills every dest region with a sentinel, synchronizes
 * once (the §shmem_alltoall / §shmem_alltoalls "dest ready"
 * precondition), then runs every case on every active set this PE belongs
 * to back-to-back — no barrier between calls, the SAME pSync for every
 * call — each into its own dest region. Cases: alltoall32/64 with nelems
 * 0, 1 and 3; alltoalls32/64 with nelems 0..3 and (dst, sst) in
 * {1, 3} x {1, 3}. Right after each call returns the PE overwrites its
 * whole source (the "copied out of source" guarantee lets it) and checks
 * its dest block by block: element e of block i comes from member i's
 * source block for this PE, strided gaps and a two-element tail guard
 * still hold the sentinel. After a barrier every dest region is checked
 * again (a put that read source after return, or landed late, would show
 * up there). Plus an alltoall64 over the whole job into a static
 * (data-segment) dest. pSync is initialized as the specification requires
 * but is never used by the implementation. Any mismatch exits the job
 * with status 1. */
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAXE 3      /* largest nelems */
#define MAXS 3      /* largest stride */
#define MAXPES 64   /* static dest capacity */
#define ITERATIONS 6
#define SENTINEL_BYTE 0xEE

static long pSync_a2a[SHMEM_ALLTOALL_SYNC_SIZE];
static long pSync_a2as[SHMEM_ALLTOALLS_SYNC_SIZE];
static uint64_t static_dest[MAXE * MAXPES + 2];

static int npes, me, errors, checks;

struct set { int start, log, size; };
/* routine: 0 = alltoall, 1 = alltoalls */
struct kase { int routine, width, nelems, dst, sst; };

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

/* Element `i` of PE `pe`'s source at `step`; 64-bit values also carry
 * bits above 32 so a 32-bit truncation is caught. */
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

/* Elements spanned by `size` blocks of `nelems` at element stride
 * `stride` (0 when nothing is exchanged). */
static int extent(int size, int nelems, int stride) {
    return size * nelems == 0 ? 0 : (size * nelems - 1) * stride + 1;
}

static void expect(const char *what, int step, struct set s, struct kase c, const void *dest,
                   int i, uint64_t want) {
    checks++;
    uint64_t got = load(dest, i, c.width);
    if (got != want) {
        if (errors < 10)
            fprintf(stderr,
                    "alltoall: PE %d step %d %s%d set (%d,%d,%d) nelems %d dst %d sst %d "
                    "elem %d: got %#llx want %#llx\n",
                    me, step, what, c.width * 8, s.start, s.log, s.size, c.nelems, c.dst, c.sst,
                    i, (unsigned long long) got, (unsigned long long) want);
        errors++;
    }
}

/* Check this PE's (member `index` of `s`) dest after case `c` at `step`. */
static void check_dest(const char *what, int step, struct set s, struct kase c, int index,
                       const void *dest) {
    int len = extent(s.size, c.nelems, c.dst);
    for (int i = 0; i < len + 2; i++) {
        uint64_t want = sentinel(c.width);
        if (i < len && i % c.dst == 0) {
            int k = i / c.dst;             /* element k of the dest */
            int from = k / c.nelems;       /* block `from` = member index of the sender */
            int e = k % c.nelems;
            want = value(step, member_pe(s, from), (index * c.nelems + e) * c.sst, c.width);
        }
        expect(what, step, s, c, dest, i, want);
    }
}

int main(void) {
    for (int i = 0; i < SHMEM_ALLTOALL_SYNC_SIZE; i++)
        pSync_a2a[i] = SHMEM_SYNC_VALUE;
    for (int i = 0; i < SHMEM_ALLTOALLS_SYNC_SIZE; i++)
        pSync_a2as[i] = SHMEM_SYNC_VALUE;
    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    if (npes > MAXPES) {
        if (me == 0)
            fprintf(stderr, "alltoall: needs at most %d PEs\n", MAXPES);
        shmem_global_exit(1);
    }

    struct set all[] = {
        {0, 0, npes},           {1, 0, npes - 1}, {0, 1, (npes + 1) / 2}, {1, 1, npes / 2},
        {0, 0, 2},              {1, 0, 2},        {0, 2, (npes + 3) / 4}, {me, 0, 1},
    };
    int nsets = (int) (sizeof all / sizeof all[0]);
    struct kase cases[2 * (3 + 4 * 4)];
    int ncases = 0;
    for (int w = 4; w <= 8; w += 4) {
        for (int n = 0; n <= MAXE; n += (n == 0 ? 1 : 2)) /* 0, 1, 3 */
            cases[ncases++] = (struct kase) {0, w, n, 1, 1};
        for (int n = 0; n <= MAXE; n++)
            for (int dst = 1; dst <= MAXS; dst += 2)
                for (int sst = 1; sst <= MAXS; sst += 2)
                    if (n != 2 || dst != sst) /* trim: 2 elements only with dst != sst */
                        cases[ncases++] = (struct kase) {1, w, n, dst, sst};
    }
    /* One dest region per (set, case): the largest extent plus a
     * two-element guard, in 64-bit units. */
    size_t region = (size_t) (extent(npes, MAXE, MAXS) + 2) * sizeof(uint64_t);
    size_t dest_bytes = (size_t) nsets * ncases * region;
    size_t source_bytes = (size_t) extent(npes, MAXE, MAXS) * sizeof(uint64_t);
    unsigned char *dests = shmem_malloc(dest_bytes);
    unsigned char *source = shmem_malloc(source_bytes);
    if (dests == NULL || source == NULL) {
        fprintf(stderr, "alltoall: PE %d: shmem_malloc returned NULL\n", me);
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
            for (int k = 0; k < ncases; k++) {
                struct kase c = cases[k];
                int step = (iteration * nsets + slot) * ncases + k;
                unsigned char *d = dests + ((size_t) slot * ncases + k) * region;
                for (int i = 0; i < extent(s.size, c.nelems, c.sst); i++)
                    store(source, i, c.width, value(step, me, i, c.width));
                if (c.routine == 0 && c.width == 4)
                    shmem_alltoall32(d, source, (size_t) c.nelems, s.start, s.log, s.size,
                                     pSync_a2a);
                else if (c.routine == 0)
                    shmem_alltoall64(d, source, (size_t) c.nelems, s.start, s.log, s.size,
                                     pSync_a2a);
                else if (c.width == 4)
                    shmem_alltoalls32(d, source, c.dst, c.sst, (size_t) c.nelems, s.start, s.log,
                                      s.size, pSync_a2as);
                else
                    shmem_alltoalls64(d, source, c.dst, c.sst, (size_t) c.nelems, s.start, s.log,
                                      s.size, pSync_a2as);
                /* Reuse source at once: it has been copied out. */
                memset(source, 0, source_bytes);
                check_dest(c.routine == 0 ? "alltoall" : "alltoalls", step, s, c, index, d);
            }
        }
        /* alltoall64 over the whole job into a static (data-segment) dest. */
        struct set job = {0, 0, npes};
        struct kase c = {0, 8, 2, 1, 1};
        int step = -1 - iteration;
        for (int i = 0; i < npes * c.nelems; i++)
            store(source, i, 8, value(step, me, i, 8));
        shmem_alltoall64(static_dest, source, (size_t) c.nelems, 0, 0, npes, pSync_a2a);
        memset(source, 0, source_bytes);
        check_dest("alltoall(static)", step, job, c, me, static_dest);
        shmem_barrier_all();
        /* Every dest again, after every PE returned: nothing changed. */
        for (int slot = 0; slot < nsets; slot++) {
            struct set s = all[slot];
            int index = fits(s) ? index_of(s, me) : -1;
            for (int k = 0; index >= 0 && k < ncases; k++)
                check_dest("recheck ", (iteration * nsets + slot) * ncases + k, s, cases[k], index,
                           dests + ((size_t) slot * ncases + k) * region);
        }
        check_dest("recheck static ", step, job, c, me, static_dest);
        shmem_barrier_all();
    }

    shmem_free(source);
    shmem_free(dests);
    if (errors) {
        fprintf(stderr, "alltoall: PE %d: %d of %d checks failed\n", me, errors, checks);
        shmem_global_exit(1);
    }
    printf("alltoall: PE %d OK (%d checks)\n", me, checks);
    shmem_finalize();
    return 0;
}
