/* peer_failure.c — the last PE leaves the job while every other PE keeps
 * communicating with it (#114).
 *
 * The other PEs loop shmem_putmem + shmem_quiet to the last PE (the
 * "leaver") until the library terminates them; a PE that ever leaves the
 * loop prints a "survived" line and returns 2. The leaver, after a barrier
 * (every endpoint is up) and a short pause (the others are mid-traffic):
 *
 *   kill  sends itself SIGKILL: a real peer failure with NO exit event
 *         behind it. #114 lets a survivor defer a communication error for
 *         a bounded window (OPENSHMEM_RS_GLOBAL_EXIT_TIMEOUT_MS) to an
 *         in-flight shmem_global_exit event; here none arrives, so after
 *         the window the error must still be reported as
 *         "openshmem: <routine>: ..." and terminate the job nonzero —
 *         never a quiet exit, never a hang.
 *   exit  calls shmem_global_exit(5): a genuine global exit while the
 *         others are talking to the exiting PE. Every PE must terminate
 *         with status 5 and NOT report the exiting PE's disappearance
 *         (no "openshmem:" line, no UCX error line).
 *
 * tools/peer_failure_check.sh runs it with prterun's RECOVERABLE runtime
 * option (the runtime must not tear the job down when the leaver dies, or
 * the others are killed before they can report) and captures every rank's
 * stdout, stderr and exit status separately.
 *
 * Usage: peer_failure kill|exit */
#define _POSIX_C_SOURCE 200809L
#include <shmem.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static long sink[64];
/* Never set: the loop below only ends when the library terminates this
 * PE, but the "survived" line stays reachable for the compiler. */
static volatile int stop;

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "";
    int kill_mode = strcmp(mode, "kill") == 0;
    if (!kill_mode && strcmp(mode, "exit") != 0) {
        fprintf(stderr, "usage: peer_failure kill|exit\n");
        return 2;
    }
    long src[64] = {0};
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    int leaver = npes - 1;
    if (npes < 2) {
        fprintf(stderr, "peer_failure: needs at least 2 PEs\n");
        return 2;
    }
    shmem_barrier_all();
    if (me == leaver) {
        /* Let the others get going. */
        struct timespec pause = {0, 100 * 1000 * 1000};
        nanosleep(&pause, NULL);
        if (kill_mode) {
            fprintf(stderr, "peer_failure: PE %d sending itself SIGKILL\n", me);
            raise(SIGKILL);
        }
        fprintf(stderr, "peer_failure: PE %d calling shmem_global_exit(5)\n", me);
        shmem_global_exit(5);
    }
    fprintf(stderr, "peer_failure: PE %d communicating with PE %d\n", me, leaver);
    for (long i = 0; !stop; i++) {
        src[0] = i;
        shmem_putmem(sink, src, sizeof(src), leaver);
        shmem_quiet();
    }
    fprintf(stderr, "peer_failure: PE %d survived the departure of PE %d\n", me, leaver);
    return 2;
}
