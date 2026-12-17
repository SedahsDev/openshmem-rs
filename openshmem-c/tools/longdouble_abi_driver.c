/* longdouble_abi_driver.c — C caller for tools/longdouble_abi_check.sh (not a
 * tests-c program: it links the check harness, not libopenshmem).
 *
 * Calls shmem_longdouble_p / shmem_longdouble_g and their context forms
 * shmem_ctx_longdouble_p / _g (#146) through their shmem.h
 * prototypes against the library's naked-function ABI shims
 * (openshmem-c/src/rma/longdouble_abi.rs) linked with RECORDING bodies
 * instead of the real put/get, so the calling convention is checked without
 * a launcher: the body must see the caller's dest/addr pointer, pe and value
 * bytes, and the value the body hands back must arrive as the C return
 * value, usable in arithmetic afterwards (x87 st(0) / AArch64 q0 popped
 * correctly), and non-arithmetic payloads (an SNaN, on x86_64 also a
 * pseudo-NaN) must come back from g bit-exact without raising FE_INVALID.
 * Exit 0 when every check passes. */
#include <fenv.h>
#include <float.h>
#include <shmem.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Provided by the harness crate's recording bodies. */
int abi_last_pe(void);
const void *abi_last_addr(void);
const void *abi_last_ctx(void);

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
        /* The context forms (#146): ctx in the first integer register, the
         * other integer arguments one register up, the value still the first
         * memory (x86_64) / q0 (AArch64) argument. A token, never deref'd. */
        shmem_ctx_t ctx = (shmem_ctx_t) (uintptr_t) (0x5eed000000000003ull + 2u * (unsigned) k);
        long double cdest = 0.0L;
        shmem_ctx_longdouble_p(ctx, &cdest, v, 60 + k);
        if (memcmp(&cdest, &v, VALUE_BYTES) != 0 || abi_last_pe() != 60 + k
            || abi_last_addr() != (const void *) &cdest || abi_last_ctx() != (const void *) ctx) {
            printf("longdouble_abi: ctx p value %d: ctx/dest/pe/value mismatch\n", k);
            fails++;
        }
        long double cgot = shmem_ctx_longdouble_g(ctx, &v, 70 + k);
        if (memcmp(&cgot, &v, VALUE_BYTES) != 0 || abi_last_pe() != 70 + k
            || abi_last_addr() != (const void *) &v || abi_last_ctx() != (const void *) ctx) {
            printf("longdouble_abi: ctx g value %d: ctx/addr/pe/return mismatch\n", k);
            fails++;
        }
        if (shmem_ctx_longdouble_g(ctx, &v, 0) * 2.0L != v * 2.0L) {
            printf("longdouble_abi: ctx g value %d: return value unusable in arithmetic\n", k);
            fails++;
        }
    }
    /* Non-arithmetic payloads, as raw bytes (little-endian): the g shim
     * must hand them back unchanged with no invalid-operation flag
     * (x86_64: an m80fp FLD does not quiet an SNaN or raise #IA). Never
     * used in arithmetic here, which would quiet them. */
#if LDBL_MANT_DIG == 64
    /* {mantissa, sign|exponent}: SNaN (integer bit set, quiet bit clear),
     * pseudo-NaN (integer bit clear). */
    const uint64_t raw[][2] = {{0x8000000000000001ull, 0x7fff}, {0x0000000000000001ull, 0x7fff}};
#else
    /* {low, high} of a binary128 SNaN (quiet bit 111 clear). */
    const uint64_t raw[][2] = {{0x0000000000000001ull, 0x7fff000000000000ull}};
#endif
    int n_raw = (int) (sizeof raw / sizeof raw[0]);
    for (int k = 0; k < n_raw; k++) {
        long double v, got;
        memset(&v, 0, sizeof v);
        memcpy(&v, &raw[k][0], 8);
        memcpy((unsigned char *) &v + 8, &raw[k][1], VALUE_BYTES - 8);
        feclearexcept(FE_ALL_EXCEPT);
        got = shmem_longdouble_g(&v, 90 + k);
        int invalid = fetestexcept(FE_INVALID) != 0;
        if (memcmp(&got, &v, VALUE_BYTES) != 0 || invalid) {
            printf("longdouble_abi: g raw payload %d: %s\n", k,
                   invalid ? "invalid-operation raised" : "payload bytes changed");
            fails++;
        }
        feclearexcept(FE_ALL_EXCEPT);
        got = shmem_ctx_longdouble_g((shmem_ctx_t) (uintptr_t) 0x5eed000000000101ull, &v, 95 + k);
        invalid = fetestexcept(FE_INVALID) != 0;
        if (memcmp(&got, &v, VALUE_BYTES) != 0 || invalid) {
            printf("longdouble_abi: ctx g raw payload %d: %s\n", k,
                   invalid ? "invalid-operation raised" : "payload bytes changed");
            fails++;
        }
    }
    printf("longdouble_abi: sizeof(long double)=%zu LDBL_MANT_DIG=%d value bytes=%d, %d values + %d "
           "raw payloads, %d failures\n",
           sizeof(long double), LDBL_MANT_DIG, VALUE_BYTES, n, n_raw, fails);
    return fails != 0;
}
