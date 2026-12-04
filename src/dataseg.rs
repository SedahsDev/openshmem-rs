//! The executable's data segment as a symmetric region (#69).
//!
//! OpenSHMEM 1.3 §Memory Model: global and static C variables are
//! symmetric data objects, and they "must not be defined in a dynamic
//! shared object (DSO)". This module finds the **main executable's**
//! writable data (`.data` + `.bss`), registers it with the transport
//! backend in place (UCX `ucp_mem_map` of existing memory — no
//! `UCP_MEM_MAP_ALLOCATE`; libfabric `fi_mr_regattr` with its own job-wide
//! key), and hands the bootstrap the base, size, and descriptor every PE
//! publishes next to the heap's. Objects in shared libraries — including
//! this library itself when it is loaded as `libopenshmem.so` — are not
//! part of the registered range.
//!
//! ## How the segment is found
//!
//! `dl_iterate_phdr(3)` visits the main program first; its writable
//! `PT_LOAD` program headers, minus the `PT_GNU_RELRO` range (written by
//! the dynamic linker, then made read-only), are the writable data. This
//! is used instead of the GNU linker symbols (`__data_start`, `_end`,
//! `edata`/`end`) because those resolve to the object that references
//! them: compiled into `libopenshmem.so` they would describe the DSO's own
//! data — exactly the memory §Memory Model excludes — while the program
//! headers always describe the executable, under GNU ld and lld (lld puts
//! RELRO in a separate writable `PT_LOAD`, handled by the subtraction).
//! Exactly one writable non-RELRO range is supported; any other layout
//! fails initialization rather than registering a guess.
//!
//! The range is widened to whole pages for registration (the transports
//! register pages). The page under the RELRO end is still writable when
//! that end is not page-aligned (the dynamic linker protects whole pages
//! only), so the widening never covers a read-only page in that case.
//!
//! ## Symmetry
//!
//! Offsets into the segment denote the same variable on two PEs only
//! when they run the same executable (see the [`crate::addr`] module
//! docs): ASLR moves the load address, but by a page multiple, so the
//! page-rounded base keeps every variable's offset identical. The
//! bootstrap connects a peer's segment only when the peer published this
//! PE's [`crate::exeid::ExecutableId`], and fails initialization when two
//! PEs of the same executable report different segment sizes.

use std::ffi::{c_int, c_void};

use crate::error::{Error, Result};
use crate::transport::{Backend, HeapSegment, Transport};

/// The registered data segment of the main executable.
///
/// Owns the backend registration (dropped before the transport, like the
/// heap — `ShmemState` declares it after the heap and before the
/// transport). `registration` is `None` for an empty segment (an
/// executable without writable data; every PE must then agree, which the
/// bootstrap's size check enforces).
pub struct DataSegment {
    registration: Option<<Backend as Transport>::Data>,
    base: u64,
    size: usize,
}

impl DataSegment {
    /// Find the executable's writable data and register it with
    /// `transport`.
    // Sealed crate-internal bound on a `pub` constructor (as
    // `SymHeap::new`): the backend trait is `pub(crate)`, so externally
    // only the compile-time `Backend` alias is reachable.
    #[allow(private_bounds)]
    pub fn register(transport: &Backend) -> Result<Self> {
        let Some((start, end)) = executable_data_range()? else {
            return Ok(Self {
                registration: None,
                base: 0,
                size: 0,
            });
        };
        let size = end - start;
        // SAFETY: `[start, end)` is the main executable's writable
        // `PT_LOAD` memory (page-widened, see the module docs): mapped
        // for the whole process lifetime, so it outlives the
        // registration, which `ShmemState` drops at finalize.
        let registration = unsafe { transport.register_data(start as *mut u8, size)? };
        Ok(Self {
            base: registration.local_base(),
            registration: Some(registration),
            size,
        })
    }

    /// This PE's data-segment base (page-aligned); 0 when empty.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// The registered size in bytes (a page multiple); 0 when empty.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The remote-access descriptor peers address the segment through
    /// (UCX packed rkey / libfabric key), or `None` when empty.
    pub fn packed_descriptor(&self) -> Option<&[u8]> {
        self.registration
            .as_ref()
            .map(HeapSegment::packed_descriptor)
    }
}

/// What the `dl_iterate_phdr` callback collects from the main program.
#[derive(Default)]
struct MainProgram {
    /// Writable `PT_LOAD` ranges `[start, end)` (load bias applied).
    writable: Vec<(usize, usize)>,
    /// The `PT_GNU_RELRO` range, if any.
    relro: Option<(usize, usize)>,
    visited: bool,
}

/// `dl_iterate_phdr` callback: record the FIRST object (the main program,
/// per dl_iterate_phdr(3)) and stop the iteration.
///
/// # Safety
///
/// Called by `dl_iterate_phdr` with a valid `info` and the `data` pointer
/// [`executable_data_range`] passed, which points at a live `MainProgram`.
unsafe extern "C" fn record_main_program(
    info: *mut libc::dl_phdr_info,
    _size: libc::size_t,
    data: *mut c_void,
) -> c_int {
    // SAFETY: see the function contract — both pointers are valid for the
    // duration of the callback and nothing else aliases `data`.
    let (info, out) = unsafe { (&*info, &mut *data.cast::<MainProgram>()) };
    let bias = info.dlpi_addr as usize;
    let phdrs: &[_] = if info.dlpi_phdr.is_null() {
        &[]
    } else {
        // SAFETY: the loader's program-header table for this object holds
        // `dlpi_phnum` entries.
        unsafe { std::slice::from_raw_parts(info.dlpi_phdr, info.dlpi_phnum as usize) }
    };
    for phdr in phdrs {
        let start = bias.wrapping_add(phdr.p_vaddr as usize);
        let end = start.wrapping_add(phdr.p_memsz as usize);
        if phdr.p_type == libc::PT_LOAD && phdr.p_flags & libc::PF_W != 0 {
            out.writable.push((start, end));
        } else if phdr.p_type == libc::PT_GNU_RELRO {
            out.relro = Some((start, end));
        }
    }
    out.visited = true;
    1 // stop: only the main program is symmetric
}

/// The main executable's page-aligned writable data range, or `None` when
/// it has no writable data outside RELRO.
fn executable_data_range() -> Result<Option<(usize, usize)>> {
    let mut main = MainProgram::default();
    // SAFETY: the callback matches dl_iterate_phdr's signature and only
    // dereferences `data` as the `MainProgram` passed here, which outlives
    // the (synchronous) iteration.
    unsafe {
        libc::dl_iterate_phdr(
            Some(record_main_program),
            (&mut main as *mut MainProgram).cast(),
        );
    }
    if !main.visited {
        return Err(Error::Internal(
            "dl_iterate_phdr reported no main program to find the data segment in",
        ));
    }
    // SAFETY: sysconf has no memory-safety preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page = usize::try_from(page)
        .ok()
        .filter(|page| page.is_power_of_two())
        .ok_or(Error::Internal(
            "sysconf(_SC_PAGESIZE) returned an invalid page size",
        ))?;
    writable_data_range(&main.writable, main.relro, page)
}

/// The pure layout rule (unit-tested): subtract RELRO from every writable
/// load segment and page-widen the single remaining range.
///
/// RELRO is the leading part of a writable segment under GNU ld and a
/// whole writable segment under lld; a RELRO range anywhere else would
/// leave writable data on both sides of it and is refused, as is more
/// than one remaining writable range.
fn writable_data_range(
    writable: &[(usize, usize)],
    relro: Option<(usize, usize)>,
    page: usize,
) -> Result<Option<(usize, usize)>> {
    let mut found = None;
    for &(start, end) in writable {
        let mut data_start = start;
        if let Some((relro_start, relro_end)) = relro {
            if relro_start < end && relro_end > start {
                if relro_start > start {
                    return Err(Error::Internal(
                        "unsupported executable layout: PT_GNU_RELRO does not \
                         start its writable PT_LOAD segment",
                    ));
                }
                data_start = relro_end.min(end);
            }
        }
        if data_start >= end {
            continue;
        }
        if found.is_some() {
            return Err(Error::Internal(
                "unsupported executable layout: more than one writable \
                 non-RELRO PT_LOAD segment",
            ));
        }
        let aligned_start = data_start & !(page - 1);
        let aligned_end = end
            .checked_add(page - 1)
            .ok_or(Error::Internal("data segment end overflows"))?
            & !(page - 1);
        found = Some((aligned_start, aligned_end));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = 0x1000;

    #[test]
    fn gnu_ld_layout_drops_the_leading_relro_part() {
        // RW segment 0x3de0..0x4030 with RELRO 0x3de0..0x4000.
        let range = writable_data_range(&[(0x3de0, 0x4030)], Some((0x3de0, 0x4000)), PAGE);
        assert_eq!(range.unwrap(), Some((0x4000, 0x5000)));
    }

    #[test]
    fn lld_layout_skips_the_relro_segment() {
        // lld: RELRO is its own writable PT_LOAD; the data segment follows.
        let range = writable_data_range(
            &[(0x2_0000, 0x2_0800), (0x3_0800, 0x3_1234)],
            Some((0x2_0000, 0x2_0800)),
            PAGE,
        );
        assert_eq!(range.unwrap(), Some((0x3_0000, 0x3_2000)));
    }

    #[test]
    fn no_relro_registers_the_whole_writable_segment() {
        let range = writable_data_range(&[(0x6010, 0x7000)], None, PAGE);
        assert_eq!(range.unwrap(), Some((0x6000, 0x7000)));
    }

    #[test]
    fn a_fully_relro_executable_has_no_data_segment() {
        let range = writable_data_range(&[(0x3000, 0x3800)], Some((0x3000, 0x3800)), PAGE);
        assert_eq!(range.unwrap(), None);
        assert_eq!(writable_data_range(&[], None, PAGE).unwrap(), None);
    }

    #[test]
    fn unsupported_layouts_are_refused() {
        // Two writable data ranges.
        assert!(writable_data_range(&[(0x1000, 0x2000), (0x5000, 0x6000)], None, PAGE).is_err());
        // RELRO in the middle of a writable segment.
        assert!(writable_data_range(&[(0x1000, 0x4000)], Some((0x2000, 0x3000)), PAGE).is_err());
    }

    /// The real executable (this test binary) has exactly one writable
    /// data range, page-aligned, and it contains this crate's own statics.
    #[test]
    fn the_test_executable_has_one_data_range_holding_its_statics() {
        static mut IN_DATA: [u64; 4] = [1, 2, 3, 4];
        static mut IN_BSS: [u64; 4] = [0; 4];
        let (start, end) = executable_data_range()
            .expect("supported layout")
            .expect("a test binary has writable data");
        assert_eq!(start % PAGE, 0);
        assert_eq!(end % PAGE, 0);
        for addr in [&raw const IN_DATA as usize, &raw const IN_BSS as usize] {
            assert!(
                (start..end).contains(&addr),
                "static at {addr:#x} outside [{start:#x}, {end:#x})"
            );
        }
    }
}
