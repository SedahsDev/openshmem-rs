/* global_exit.c — PE 0 calls shmem_global_exit(3) while the others block
 * in a barrier. The whole job must terminate with status 3 (no hang), and
 * every PE must terminate CLEANLY: each survivor's line below is printed
 * to stdout through a pipe (fully buffered) and deliberately NOT flushed,
 * so it only appears in the log if the exit-event handler really ran
 * exit(3) on that PE and flushed its stdio — a SIGKILL from the runtime's
 * abort path would lose it. (Never add an fflush or setvbuf here: the
 * unflushed line is this example's evidence of the clean exit.)
 *
 * Handshake (#93): PE 0 calls shmem_global_exit only after EVERY survivor
 * has executed its printf. Each survivor increments a symmetric counter on
 * PE 0 with a transport AMO right after its printf, and PE 0 waits until
 * the counter reaches npes - 1. Without it, a slow survivor could receive
 * the exit event before it ever reached its printf — a missing line that
 * said nothing about the clean exit (the "mode 2" flake of #93).
 *
 * shmem_barrier_all is the native AMO-signalled barrier (#75): it never
 * completes until every PE has arrived, so no survivor can pass it — the
 * exit-event handler is the only way out. A survivor that did pass would
 * print the line below and exit 1; the smoke script fails the run on that
 * line, on any status other than 3, and on a missing flushed line. */
/* Uses the 1.3 name shmem_long_inc (deprecated in 1.4, still required):
 * opt out of shmem.h's deprecation attribute (decision D3, #128). */
#define SHMEM_NO_DEPRECATION_WARNINGS
#include <shmem.h>
#include <stdio.h>

/* Survivors that have printed their line (incremented on PE 0). */
static long printed;

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    if (me == 0) {
        shmem_long_wait_until(&printed, SHMEM_CMP_EQ, (long)(npes - 1));
        fprintf(stderr, "global_exit: PE 0 calling shmem_global_exit(3)\n");
        shmem_global_exit(3);
    }
    /* Buffered stdout (the smoke redirects to a file): flushed only by a
     * clean exit(3) from the exit-event handler. */
    printf("global_exit: PE %d is waiting in the barrier\n", me);
    shmem_long_inc(&printed, 0);
    shmem_barrier_all(); /* never completes: PE 0 never arrives */
    fprintf(stderr, "global_exit: PE %d passed a barrier PE 0 never entered\n", me);
    return 1;
}
