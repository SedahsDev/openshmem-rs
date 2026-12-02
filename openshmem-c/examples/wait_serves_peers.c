/* wait_serves_peers.c — a waiting PE keeps serving its peers' puts
 * (§shmem_wait + §Execution Model, "Progress of OpenSHMEM Operations").
 *
 * PE pairs (0,1), (2,3), ... ping-pong ROUNDS times. Each message is a
 * 1 MiB payload putmem, a shmem_fence, then a putmem of the round number
 * into the partner's flag; the receiver is inside
 * shmem_long_wait_until(flag, SHMEM_CMP_GE, round) — i.e. it is BOTH the
 * waiter and the target of the peer's puts the whole time. It then checks
 * the payload ordered before the flag, and answers the same way. With an
 * odd PE count the last PE only joins the barriers.
 *
 * Asserts: the job completes and every payload is intact after the wait.
 * On UCX sm the puts are cma kernel copies that need no target progress,
 * so there this proves completion and fence ordering only. With
 * UCX_TLS=tcp a blocking putmem completes only when the TARGET drives
 * progress, and the target is inside the wait: there a pass shows the wait
 * itself drives progress (a wait that only spins would deadlock both PEs). */
#include <shmem.h>
#include <stdio.h>

#define ROUNDS 20
#define NLONG (1 << 17) /* 1 MiB of long */

int main(void) {
    shmem_init();
    int me = shmem_my_pe();
    int npes = shmem_n_pes();
    long *flag = (long *) shmem_malloc(sizeof(long));
    long *payload = (long *) shmem_malloc(NLONG * sizeof(long));
    static long src[NLONG];
    if (flag == NULL || payload == NULL) {
        fprintf(stderr, "wait_serves_peers: PE %d: shmem_malloc returned NULL\n", me);
        shmem_global_exit(1);
    }
    *flag = 0;
    shmem_barrier_all();

    int partner = me ^ 1;
    int paired = partner < npes;
    int errors = 0;
    if (paired) {
        int pinger = (me % 2) == 0;
        for (long round = 1; round <= ROUNDS; round++) {
            if (pinger) {
                for (long i = 0; i < NLONG; i++) src[i] = round * 1000003L + i + me;
                shmem_putmem(payload, src, sizeof src, partner);
                shmem_fence();
                shmem_putmem(flag, &round, sizeof round, partner);
            }
            shmem_long_wait_until(flag, SHMEM_CMP_GE, round);
            for (long i = 0; i < NLONG; i++)
                if (payload[i] != round * 1000003L + i + partner) errors++;
            if (!pinger) {
                for (long i = 0; i < NLONG; i++) src[i] = round * 1000003L + i + me;
                shmem_putmem(payload, src, sizeof src, partner);
                shmem_fence();
                shmem_putmem(flag, &round, sizeof round, partner);
            }
        }
    }

    shmem_barrier_all();
    shmem_free(payload);
    shmem_free(flag);
    if (errors) {
        fprintf(stderr, "wait_serves_peers: PE %d: %d payload mismatches\n", me, errors);
        shmem_global_exit(1);
    }
    if (paired)
        printf("wait_serves_peers: PE %d OK (%d rounds with PE %d)\n", me, ROUNDS, partner);
    else
        printf("wait_serves_peers: PE %d OK (unpaired)\n", me);
    shmem_finalize();
    return 0;
}
