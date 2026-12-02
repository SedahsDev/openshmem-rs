/* longdouble_abi_driver.c — C caller for tools/longdouble_abi_check.sh (not a
 * tests-c program: it links the check harness, not libopenshmem).
 *
 * Calls shmem_longdouble_p / shmem_longdouble_g through their shmem.h
 * prototypes against the library's naked-function ABI shims
 * (openshmem-c/src/rma/longdouble_abi.rs) linked with RECORDING bodies
 * instead of the real put/get, so the calling convention is checked without
 * a launcher: the body must see the caller's dest/addr pointer, pe and value
 * bytes, and the value the body hands back must arrive as the C return
 * value, usable in arithmetic afterwards (x87 st(0) / AArch64 q0 popped
 * correctly). Exit 0 when every check passes. */
#include <float.h>
#include <shmem.h>
#include <stdio.h>
#include <string.h>

/* Provided by the harness crate's recording bodies. */
int abi_last_pe(void);
const void *abi_last_addr(void);

#if LDBL_MANT_DIG == 64
#define VALUE_BYTES 10 /* x86_64: the 80-bit payload; 6 padding bytes are unspecified */
#else
#define VALUE_BYTES 16
#endif

int main(void) {
    int fails = 0;
    long double values[] = {1.0L / 3.0L, -2.5e300L, LDBL_MAX, LDBL_MIN, 0.0L, -0.0L,
                            12345.678901234567890123L, LDBL_EPSILON};
    int n = (int) (sizeof values / sizeof values[0]);
    for (int k = 0; k < n; k++) {
        long double dest = 0.0L, v = values[k];
        /* p: the body copies *value into *dest. */
        shmem_longdouble_p(&dest, v, 40 + k);
        if (memcmp(&dest, &v, VALUE_BYTES) != 0 || abi_last_pe() != 40 + k
            || abi_last_addr() != (const void *) &dest) {
            printf("longdouble_abi: p value %d: dest/pe/value mismatch\n", k);
            fails++;
        }
        /* g: the body returns *addr. */
        long double got = shmem_longdouble_g(&v, 7 + k);
        if (memcmp(&got, &v, VALUE_BYTES) != 0 || abi_last_pe() != 7 + k
            || abi_last_addr() != (const void *) &v) {
            printf("longdouble_abi: g value %d: addr/pe/return mismatch\n", k);
            fails++;
        }
        long double twice = shmem_longdouble_g(&v, 0) * 2.0L;
        if (twice != v * 2.0L) {
            printf("longdouble_abi: g value %d: return value unusable in arithmetic\n", k);
            fails++;
        }
    }
    printf("longdouble_abi: sizeof(long double)=%zu LDBL_MANT_DIG=%d value bytes=%d, %d values, "
           "%d failures\n",
           sizeof(long double), LDBL_MANT_DIG, VALUE_BYTES, n, fails);
    return fails != 0;
}
