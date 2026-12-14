/* realloc_align.c — shmem_realloc / shmem_align and the deprecated
 * shrealloc / shmemalign (1.3 §shmem_malloc), plus the allocator
 * determinism contract: every PE runs one identical allocation sequence,
 * records each result as an offset (or -1 for NULL), and at the end reads
 * every peer's record and requires it to equal its own. Contents kept by
 * realloc are verified REMOTELY (shmem_getmem from the next PE).
 *
 * shmem_align limit (#101): libopenshmem places every PE's heap base at a
 * multiple of the heap's base alignment A = the heap size rounded up to a
 * power of two, clamped to [16 B, 1 GiB], so every power-of-two alignment
 * up to A succeeds (given room) and every larger one returns NULL on every
 * PE, whatever addresses ASLR gave the heaps. */
/* Also exercises the deprecated shrealloc/shmemalign/shfree on purpose (1.4
 * still requires them): opt out of shmem.h's deprecation attribute
 * (decision D3, #128). */
#define SHMEM_NO_DEPRECATION_WARNINGS
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NREC 64
#define MAX_FILL 4096
#define FILL_CHUNK ((size_t) 4 << 20)

static int me, npes;

static void die(const char *what) {
    fprintf(stderr, "realloc_align: PE %d: %s\n", me, what);
    shmem_global_exit(1);
}

/* The heap size libopenshmem uses: SHMEM_SYMMETRIC_SIZE, else the
 * deprecated SMA_SYMMETRIC_SIZE, else 64 MiB; bytes with an optional K/M/G
 * suffix (the library rejects malformed values at init, so none reach
 * here). */
static size_t heap_size(void) {
    const char *value = getenv("SHMEM_SYMMETRIC_SIZE");
    if (value == NULL) {
        value = getenv("SMA_SYMMETRIC_SIZE");
    }
    if (value == NULL) {
        return (size_t) 64 << 20;
    }
    char *end;
    size_t size = (size_t) strtoull(value, &end, 10);
    switch (*end) {
    case 'k': case 'K': size <<= 10; break;
    case 'm': case 'M': size <<= 20; break;
    case 'g': case 'G': size <<= 30; break;
    default: break;
    }
    return size;
}

/* The documented base alignment for that heap size: the capacity (the
 * size rounded up to 16 bytes, at least 16) rounded up to a power of two,
 * clamped to [16, 1 GiB]. */
static size_t base_alignment(void) {
    size_t capacity = (heap_size() + 15) & ~(size_t) 15;
    size_t a = 16;
    while (a < capacity && a < ((size_t) 1 << 30)) {
        a <<= 1;
    }
    return a;
}

static unsigned char pattern(int pe, int tag, size_t i) {
    return (unsigned char) (pe * 31 + tag * 7 + (int) i);
}

static void fill(unsigned char *p, size_t n, int tag) {
    for (size_t i = 0; i < n; i++) {
        p[i] = pattern(me, tag, i);
    }
}

/* Read `n` bytes of the symmetric object `sym` from `pe` and require that
 * PE's fill pattern. */
static void check_remote(const void *sym, size_t n, int pe, int tag, const char *what) {
    unsigned char buf[4096];
    if (n > sizeof buf) {
        die("check_remote: range too large");
    }
    shmem_getmem(buf, sym, n, pe);
    for (size_t i = 0; i < n; i++) {
        if (buf[i] != pattern(pe, tag, i)) {
            fprintf(stderr, "realloc_align: PE %d: %s (byte %zu from PE %d)\n", me, what, i, pe);
            shmem_global_exit(1);
        }
    }
}

int main(void) {
    shmem_init();
    me = shmem_my_pe();
    npes = shmem_n_pes();
    const int peer = (me + 1) % npes;

    /* 0. On the fresh heap every power-of-two alignment up to the base
     * alignment A succeeds, at the heap's first byte (first fit on an empty
     * heap whose base is A-aligned), and 2A returns NULL: the
     * documented limit, identical on every PE (the record below compares
     * it) and on every launch. */
    const size_t limit = base_alignment();
    unsigned char *first = NULL;
    long fresh = 0;
    for (size_t a = 1; a <= limit; a <<= 1) {
        unsigned char *p = (unsigned char *) shmem_align(a, 64);
        if (p == NULL) {
            fprintf(stderr, "realloc_align: PE %d: shmem_align(%zu) on the fresh heap returned NULL\n",
                    me, a);
            shmem_global_exit(1);
        }
        if ((uintptr_t) p % a != 0 || (first != NULL && p != first)) {
            die("shmem_align on the fresh heap was misaligned or not at the heap start");
        }
        first = p;
        fresh++;
        shmem_free(p);
    }
    void *above = shmem_align(2 * limit, 64);
    if (above != NULL) {
        die("shmem_align(2 * base alignment) did not return NULL");
    }

    /* The record lives in the symmetric heap so peers can read it; offsets
     * are relative to it. */
    long *rec = (long *) shmem_malloc(NREC * sizeof(long));
    if (rec == NULL) {
        die("shmem_malloc(record) returned NULL");
    }
    if ((unsigned char *) rec != first) {
        die("the record is not at the heap start");
    }
    /* Offsets are computed on the integer values: subtracting pointers
     * into different shmem_malloc objects is undefined behaviour in C. */
    const uintptr_t anchor = (uintptr_t) rec;
    int k = 0;
#define REC(p) (rec[k++] = (p) == NULL ? -1L : (long) ((uintptr_t) (p) - anchor))
    rec[k++] = fresh;
    REC(above);

    /* 1. realloc that MOVES: b is allocated right after a. */
    unsigned char *a = (unsigned char *) shmem_malloc(64);
    unsigned char *b = (unsigned char *) shmem_malloc(64);
    if (a == NULL || b == NULL) {
        die("shmem_malloc(64) returned NULL");
    }
    REC(a);
    REC(b);
    fill(a, 64, 1);
    unsigned char *moved = (unsigned char *) shmem_realloc(a, 1024);
    if (moved == NULL) {
        die("shmem_realloc(grow) returned NULL");
    }
    if (moved == a) {
        die("shmem_realloc did not move although the following block is allocated");
    }
    REC(moved);
    /* The implicit barrier ran after every PE copied its block. */
    check_remote(moved, 64, peer, 1, "moved block lost its contents");

    /* 2. realloc that GROWS IN PLACE: freeing b leaves a 128-byte hole
     * (a's old range + b); a 32-byte block lands at its start and the
     * free range after it covers growth to 96. */
    shmem_free(b);
    unsigned char *c = (unsigned char *) shmem_malloc(32);
    if (c == NULL) {
        die("shmem_malloc(32) returned NULL");
    }
    REC(c);
    fill(c, 32, 2);
    unsigned char *grown = (unsigned char *) shmem_realloc(c, 96);
    if (grown != c) {
        die("shmem_realloc did not grow in place although the following range is free");
    }
    REC(grown);
    check_remote(grown, 32, peer, 2, "grown-in-place block lost its contents");

    /* 3. Shrink in place through the deprecated alias. */
    unsigned char *shrunk = (unsigned char *) shrealloc(grown, 16);
    if (shrunk != grown) {
        die("shrealloc(shrink) moved the block");
    }
    REC(shrunk);
    check_remote(shrunk, 16, peer, 2, "shrunk block lost its contents");

    /* 4. NULL ptr behaves as shmem_malloc; size 0 frees. */
    unsigned char *d = (unsigned char *) shmem_realloc(NULL, 48);
    if (d == NULL) {
        die("shmem_realloc(NULL, 48) returned NULL");
    }
    REC(d);
    if (shmem_realloc(d, 0) != NULL) {
        die("shmem_realloc(ptr, 0) did not return NULL");
    }
    if (shmem_realloc(NULL, 0) != NULL) {
        die("shmem_realloc(NULL, 0) did not return NULL");
    }
    /* The heap is back in the state it had before d: same placement. */
    unsigned char *d2 = (unsigned char *) shmem_malloc(48);
    if (d2 != d) {
        die("shmem_realloc(ptr, 0) did not free the block");
    }
    REC(d2);
    shmem_free(d2);

    /* 5. shmem_align / shmemalign: the address is a multiple of the
     * alignment, and the block works for RMA. Up to 2^23 (SOS shmemalign's
     * largest) and half the base alignment — the largest that still fits
     * next to the record at offset 0, when the heap is the whole of A
     * (the default 64 MiB) — whenever they fit below the heap's end. */
    size_t alignments[24];
    size_t nalign = 0;
    for (size_t a = 64; a <= ((size_t) 1 << 23) && a <= limit / 2; a <<= 1) {
        alignments[nalign++] = a;
    }
    if (limit / 2 > ((size_t) 1 << 23)) {
        alignments[nalign++] = limit / 2;
    }
    for (size_t i = 0; i < nalign; i++) {
        if (alignments[i] + 200 > heap_size()) {
            continue;
        }
        unsigned char *p = (unsigned char *) shmem_align(alignments[i], 200);
        if (p == NULL) {
            fprintf(stderr, "realloc_align: PE %d: shmem_align(%zu, 200) returned NULL\n", me,
                    alignments[i]);
            shmem_global_exit(1);
        }
        if ((uintptr_t) p % alignments[i] != 0) {
            die("shmem_align returned a misaligned block");
        }
        REC(p);
        fill(p, 200, 3 + (int) i);
        shmem_barrier_all();
        check_remote(p, 200, peer, 3 + (int) i, "aligned block RMA mismatch");
        shmem_free(p);
    }
    unsigned char *q = (unsigned char *) shmemalign(128, 40);
    if (q == NULL || (uintptr_t) q % 128 != 0) {
        die("shmemalign(128) returned NULL or a misaligned block");
    }
    REC(q);
    shfree(q);
    if (shmem_align(64, 0) != NULL) {
        die("shmem_align(64, 0) did not return NULL");
    }

    /* 6. Exhaustion: NULL on every PE (the record comparison below proves
     * every PE saw the same NULLs), and a failed realloc leaves the block
     * unchanged. */
    const size_t huge = (size_t) 1 << 62;
    void *x = shmem_malloc(huge);
    if (x != NULL) {
        die("shmem_malloc(huge) did not return NULL");
    }
    REC(x);
    x = shmem_align(64, huge);
    if (x != NULL) {
        die("shmem_align(64, huge) did not return NULL");
    }
    REC(x);
    x = shmem_realloc(moved, huge);
    if (x != NULL) {
        die("shmem_realloc(ptr, huge) did not return NULL");
    }
    REC(x);
    check_remote(moved, 64, peer, 1, "failed realloc changed the block");
    /* Fill the heap until the first NULL: the count is part of the
     * record, so it must be identical on every PE. */
    static void *chunks[MAX_FILL];
    int count = 0;
    for (;;) {
        if (count == MAX_FILL) {
            die("heap never exhausted");
        }
        chunks[count] = shmem_malloc(FILL_CHUNK);
        if (chunks[count] == NULL) {
            break;
        }
        count++;
    }
    rec[k++] = count;
    if (count > 0) {
        REC(chunks[count - 1]);
    }
    for (int i = count - 1; i >= 0; i--) {
        shmem_free(chunks[i]);
    }
    shmem_free(moved);
    shmem_free(shrunk);

    /* 7. Every PE's record equals this PE's. */
    if (k > NREC) {
        die("record overflow");
    }
    shmem_barrier_all();
    for (int pe = 0; pe < npes; pe++) {
        long theirs[NREC];
        if (pe == me) {
            continue;
        }
        shmem_getmem(theirs, rec, (size_t) k * sizeof(long), pe);
        for (int i = 0; i < k; i++) {
            if (theirs[i] != rec[i]) {
                fprintf(stderr, "realloc_align: PE %d: record %d is %ld here but %ld on PE %d\n",
                        me, i, rec[i], theirs[i], pe);
                shmem_global_exit(1);
            }
        }
    }
    shmem_barrier_all();
    printf("realloc_align: PE %d of %d OK (%d allocator results identical on every PE, "
           "%ld alignments up to %zu on the fresh heap, NULL above, "
           "%d x 4 MiB until NULL)\n",
           me, npes, k, fresh, limit, count);
    shmem_free(rec);
    shmem_finalize();
    return 0;
}
