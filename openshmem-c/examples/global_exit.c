/* global_exit.c — PE 0 calls shmem_global_exit(3) while the others block
 * in a barrier. The whole job must terminate with status 3 (no hang), and
 * every PE must terminate CLEANLY: PE 1's line below is printed to stdout
 * through a pipe (fully buffered), so it only appears in the log if the
 * exit-event handler really ran exit(3) on that PE and flushed its stdio —
 * a SIGKILL from the runtime's abort path would lose it.
 *
 * Interim-barrier caveat (#56): shmem_barrier_all is still the PMIx-fence
 * barrier, so in principle a surviving PE could return from it (or report
 * the fence failure) before the exit event is delivered; whichever of the
 * two exits first wins, and both paths terminate the PE. The smoke script
 * checks the common case: every PE flushed its line and the job status is
 * exactly 3. */
#include <shmem.h>
#include <stdio.h>

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    if (me == 0) {
        fprintf(stderr, "global_exit: PE 0 calling shmem_global_exit(3)\n");
        shmem_global_exit(3);
    }
    /* Buffered stdout (the smoke redirects to a file): flushed only by a
     * clean exit(3) from the exit-event handler. */
    printf("global_exit: PE %d is waiting in the barrier\n", me);
    shmem_barrier_all(); /* never completes: PE 0 never arrives */
    fprintf(stderr, "global_exit: PE %d passed a barrier PE 0 never entered\n", me);
    return 0;
}
