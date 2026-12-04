//! Cache management: `shmem_set_cache_inv`, `shmem_set_cache_line_inv`,
//! `shmem_clear_cache_inv`, `shmem_clear_cache_line_inv`,
//! `shmem_udcflush` and `shmem_udcflush_line` (1.3 §Cache Management).
//!
//! Deprecated since 1.3 (Annex "OpenSHMEM Specification and Deprecated
//! API": `SHMEM_CACHE`, supported, no replacement). §Cache Management
//! notes: they "are not required to be supported by implementing them as
//! no-ops". Every routine here is a no-op: it reads nothing (not even
//! `dest`), writes nothing, drives no transport progress and does not
//! check that the library is initialized. The header marks them
//! `/* deprecated */`, like the other deprecated routines
//! (`tools/gen_header.py`), not with a compiler attribute: the Annex lists
//! them as still supported, and a `deprecated` attribute would break
//! `-Werror` builds of programs that call them.

use std::ffi::c_void;

/// `void shmem_set_cache_inv(void)` — deprecated no-op (§Cache Management).
#[unsafe(no_mangle)]
pub extern "C" fn shmem_set_cache_inv() {}

/// `void shmem_set_cache_line_inv(void *dest)` — deprecated no-op
/// (§Cache Management); `dest` is not read.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_set_cache_line_inv(_dest: *mut c_void) {}

/// `void shmem_clear_cache_inv(void)` — deprecated no-op (§Cache Management).
#[unsafe(no_mangle)]
pub extern "C" fn shmem_clear_cache_inv() {}

/// `void shmem_clear_cache_line_inv(void *dest)` — deprecated no-op
/// (§Cache Management); `dest` is not read.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_clear_cache_line_inv(_dest: *mut c_void) {}

/// `void shmem_udcflush(void)` — deprecated no-op (§Cache Management).
#[unsafe(no_mangle)]
pub extern "C" fn shmem_udcflush() {}

/// `void shmem_udcflush_line(void *dest)` — deprecated no-op
/// (§Cache Management); `dest` is not read.
#[unsafe(no_mangle)]
pub extern "C" fn shmem_udcflush_line(_dest: *mut c_void) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The no-ops return without an initialized library (a fatal error
    /// would terminate the test process) and leave the `dest` object
    /// unchanged. They do not prove anything about cache state: there is
    /// none to observe.
    #[test]
    fn cache_routines_are_noops_without_init() {
        let mut word = 0x5eed_u64;
        let dest = (&raw mut word).cast::<c_void>();
        shmem_set_cache_inv();
        shmem_set_cache_line_inv(dest);
        shmem_clear_cache_inv();
        shmem_clear_cache_line_inv(dest);
        shmem_udcflush();
        shmem_udcflush_line(dest);
        shmem_set_cache_line_inv(std::ptr::null_mut());
        shmem_clear_cache_line_inv(std::ptr::null_mut());
        shmem_udcflush_line(std::ptr::null_mut());
        assert_eq!(word, 0x5eed);
    }
}
