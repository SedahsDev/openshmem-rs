/* sync.c — shmem_sync / shmem_sync_all (OpenSHMEM 1.4, #138).
 *
 * Modes (argv[1], default "ok"):
 *   ok       local stores are visible to a peer get after sync_all;
 *            pSync is passed and reused, and also passed as NULL on a
 *            size-1 set (accepted, not required); a non-world set is
 *            called only by its members. A put issued before sync_all is
 *            not asserted invisible: on UCX_TLS=tcp,self the target's
 *            progress inside sync_all applied the put anyway (measured,
 *            np 2), and on sm a put often lands in-call. Neither
 *            observation proves that quiet ran or did not. The proof
 *            that sync_all does not call quiet is the Rust counter test
 *            dvm_sync_does_not_call_quiet. Visibility of that put is
 *            required only after a later quiet. barrier_all still makes
 *            a preceding put visible (lower bound; sm does not prove the
 *            quiet caused it).
 *   outside  PE 0 calls shmem_sync on a set it is not in. Usage, fatal.
 *   neg      PE_start < 0. Usage, fatal.
 *   stride   logPE_stride < 0. Usage, fatal.
 *   size     PE_size < 1. Usage, fatal.
 *   negsize  PE_size < 0. Usage, fatal.
 *   fit      the set does not fit in the job. Usage, fatal.
 *
 * On main this file does not link (shmem_sync and shmem_sync_all are
 * absent). Usage modes: other PEs wait in shmem_barrier_all; PE 0's
 * fatal is shmem_global_exit, so they must not print "returned".
 */
#include <shmem.h>
#include <stdio.h>
#include <string.h>

static long mine;
static long slot;
static long psync[SHMEM_BARRIER_SYNC_SIZE];

static long load_slot(void) {
    long value;
    __atomic_load(&slot, &value, __ATOMIC_ACQUIRE);
    return value;
}

static void returned(const char *mode) {
    printf("PE %d returned from %s\n", shmem_my_pe(), mode);
    fflush(stdout);
}

static void ok_mode(void) {
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    int i;

    for (i = 0; i < SHMEM_BARRIER_SYNC_SIZE; i++) {
        psync[i] = SHMEM_SYNC_VALUE;
    }

    /* Same pSync, same world set, twice. We do not read pSync. */
    shmem_sync(0, 0, npes, psync);
    shmem_sync(0, 0, npes, psync);
    /* Not required: NULL on a set that is only this PE. */
    shmem_sync(me, 0, 1, NULL);

    /* Non-world set: even PEs, stride 2. Non-members do not call. */
    if ((npes + 1) / 2 >= 1 && (me % 2) == 0) {
        shmem_sync(0, 1, (npes + 1) / 2, psync);
        shmem_sync(0, 1, (npes + 1) / 2, psync);
    }
    shmem_sync_all();

    mine = 0x5A000000L | (long)me;
    shmem_sync_all();
    for (i = 0; i < npes; i++) {
        long got = 0;
        if (i == me) {
            continue;
        }
        shmem_long_get(&got, &mine, 1, i);
        if (got != (0x5A000000L | (long)i)) {
            fprintf(stderr, "sync: PE %d missed PE %d's store (got %#lx)\n", me, i, got);
            shmem_global_exit(2);
        }
    }

    if (npes >= 2) {
        /* PE 1 puts and does not quiet. sync_all must not complete it.
         * Visibility is required only after PE 1's later quiet, and a
         * following sync_all so PE 0 knows that quiet has returned
         * (PE 0 is inside that sync_all, driving progress, while PE 1
         * quiets — a quiet on tcp hangs if the target makes no call). */
        if (me == 1) {
            shmem_long_p(&slot, 0x1111L, 0);
        }
        shmem_sync_all();
        /* Recorded, not asserted. On UCX_TLS=tcp,self this load saw
         * 0x1111: sync_all's own progress applied the put. Failing here
         * would reject a correct sync that does not quiet. */
        if (me == 1) {
            shmem_quiet();
        }
        shmem_sync_all();
        /* Observe before PE 1 is allowed to overwrite the slot. A
         * sync_all only orders entry, so without the second sync PE 1
         * can store 0x2222 before PE 0 loads. */
        if (me == 0 && load_slot() != 0x1111L) {
            fprintf(stderr, "sync: put not visible after quiet then sync_all (slot %#lx)\n",
                    (unsigned long)load_slot());
            shmem_global_exit(4);
        }
        shmem_sync_all();

        /* barrier_all still quiets: the put is visible when it returns. */
        if (me == 1) {
            shmem_long_p(&slot, 0x2222L, 0);
        }
        shmem_barrier_all();
        if (me == 0 && load_slot() != 0x2222L) {
            fprintf(stderr, "sync: barrier_all did not complete the put (slot %#lx)\n",
                    (unsigned long)load_slot());
            shmem_global_exit(5);
        }
    }

    printf("sync ok\n");
    fflush(stdout);
    shmem_finalize();
}

static void usage_mode(const char *mode) {
    int me = shmem_my_pe();
    int npes = shmem_n_pes();

    if (me != 0) {
        shmem_barrier_all();
        returned(mode);
        shmem_finalize();
        return;
    }
    if (strcmp(mode, "outside") == 0) {
        if (npes < 2) {
            fprintf(stderr, "sync: outside needs np >= 2\n");
            shmem_global_exit(2);
        }
        shmem_sync(1, 0, npes - 1, NULL);
    } else if (strcmp(mode, "neg") == 0) {
        shmem_sync(-1, 0, 1, NULL);
    } else if (strcmp(mode, "stride") == 0) {
        shmem_sync(0, -1, 1, NULL);
    } else if (strcmp(mode, "size") == 0) {
        shmem_sync(0, 0, 0, NULL);
    } else if (strcmp(mode, "negsize") == 0) {
        shmem_sync(0, 0, -1, NULL);
    } else if (strcmp(mode, "fit") == 0) {
        shmem_sync(0, 0, npes + 1, NULL);
    } else {
        fprintf(stderr, "sync: unknown mode %s\n", mode);
        shmem_global_exit(2);
    }
    returned(mode);
    shmem_finalize();
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "ok";
    shmem_init();
    if (strcmp(mode, "ok") == 0) {
        ok_mode();
    } else {
        usage_mode(mode);
    }
    return 0;
}
