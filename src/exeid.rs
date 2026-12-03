//! The executable identity every PE publishes at bootstrap (#76).
//!
//! OpenSHMEM 1.3 ties static-data symmetry to the executable file:
//! §shmem_pe_accessible returns 1 "only if the remote PE is a process
//! running from the same executable file as the local PE", and
//! §shmem_addr_accessible makes static objects symmetric only "between
//! processes running from the same executable file" (symmetric-heap data
//! is symmetric across executables). Under an MPMD launch (several
//! `prterun` app contexts) that is not every PE, so the bootstrap
//! exchanges an [`ExecutableId`] and records, per peer, whether it runs
//! the same executable (see [`crate::bootstrap::handshake`]).
//!
//! ## What the identity is
//!
//! 1. The main program's GNU build ID (the `NT_GNU_BUILD_ID` note,
//!    found through `dl_iterate_phdr(3)` — the first object it reports is
//!    the main program, the same rule [`crate::dataseg`] uses). The linker
//!    derives it from the linked output (`--build-id`: a SHA-1 by default
//!    under GNU ld, a 64-bit non-cryptographic hash under LLD's default
//!    `fast` style), so equal build IDs mean the same linked output
//!    (barring a hash collision) — and therefore the same data-segment
//!    layout.
//! 2. When the executable carries no build ID: a 64-bit hash of the
//!    contents of `/proc/self/exe` plus its length. This is a
//!    non-cryptographic hash (it guards against accidental mismatches,
//!    not adversarial ones).
//!
//! The two forms are tagged differently, so an executable with a build
//! ID never compares equal to one without.
//!
//! ## What is and is not detected
//!
//! - Detected: different executables (different build IDs or contents),
//!   wherever they are launched from.
//! - Treated as the SAME executable: byte-identical copies at different
//!   paths, and one executable launched as several app contexts with
//!   different arguments. Their data segments have the same layout, so
//!   static data is genuinely symmetric between them.
//! - Not detected: two different files that share a build ID (for
//!   example a binary later modified by a tool that keeps the note), or
//!   a collision of the build-ID hash or of the 64-bit content hash.

use std::ffi::{c_int, c_void};
use std::io::Read as _;

use crate::error::{Error, Result};

/// `NT_GNU_BUILD_ID` (elf.h).
const NT_GNU_BUILD_ID: u32 = 3;
/// The tag prefixed to a build-ID identity.
const BUILD_ID_TAG: &[u8] = b"build-id:";
/// The tag prefixed to a content-hash identity.
const CONTENT_TAG: &[u8] = b"content:";

/// This process's executable identity: opaque bytes, equal on two PEs
/// exactly when they run the same executable (see the module docs for
/// the precise rule).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutableId(Vec<u8>);

impl ExecutableId {
    /// Compute this process's identity: the build ID when the executable
    /// has one, else a hash of `/proc/self/exe`.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] when the executable has no build ID AND
    /// `/proc/self/exe` cannot be opened or read; `init` then fails with
    /// that message (there is no third fallback).
    pub fn current() -> Result<Self> {
        match main_program_build_id() {
            Some(build_id) => Ok(Self::from_build_id(&build_id)),
            None => Self::content_of_proc_self_exe(),
        }
    }

    /// The fallback identity: a hash of the contents of
    /// `/proc/self/exe` plus its length.
    fn content_of_proc_self_exe() -> Result<Self> {
        let mut file = std::fs::File::open("/proc/self/exe").map_err(|_| {
            Error::Internal("cannot open /proc/self/exe to identify the executable")
        })?;
        let mut hasher = ContentHasher::new();
        let mut chunk = vec![0_u8; 1 << 20];
        loop {
            match file.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => hasher.update(&chunk[..n]),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => {
                    return Err(Error::Internal(
                        "cannot read /proc/self/exe to identify the executable",
                    ));
                }
            }
        }
        let len = hasher.len;
        Ok(Self::from_content(len, hasher.finish()))
    }

    fn from_build_id(build_id: &[u8]) -> Self {
        Self([BUILD_ID_TAG, build_id].concat())
    }

    /// The content form: tag, then the length and the hash as
    /// little-endian `u64`s (the hasher also reads the file as
    /// little-endian words), so the bytes do not depend on the host.
    fn from_content(len: u64, hash: u64) -> Self {
        Self([CONTENT_TAG, &len.to_le_bytes(), &hash.to_le_bytes()].concat())
    }

    /// Rebuild an identity a peer published ([`Self::as_bytes`]).
    pub(crate) fn from_published(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    /// The bytes the bootstrap publishes (never empty: always tagged).
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

/// The main program's `NT_GNU_BUILD_ID` descriptor, if it has one.
fn main_program_build_id() -> Option<Vec<u8>> {
    let mut found = BuildIdScan::default();
    // SAFETY: the callback matches dl_iterate_phdr's signature and only
    // dereferences `data` as the `BuildIdScan` passed here, which
    // outlives the (synchronous) iteration.
    unsafe {
        libc::dl_iterate_phdr(
            Some(scan_main_program),
            (&mut found as *mut BuildIdScan).cast(),
        );
    }
    found.build_id
}

#[derive(Default)]
struct BuildIdScan {
    build_id: Option<Vec<u8>>,
}

/// `dl_iterate_phdr` callback: scan the FIRST object's (the main
/// program's, per dl_iterate_phdr(3)) `PT_NOTE` segments, then stop.
///
/// # Safety
///
/// Called by `dl_iterate_phdr` with a valid `info` and the `data` pointer
/// [`main_program_build_id`] passed, which points at a live `BuildIdScan`.
unsafe extern "C" fn scan_main_program(
    info: *mut libc::dl_phdr_info,
    _size: libc::size_t,
    data: *mut c_void,
) -> c_int {
    // SAFETY: see the function contract.
    let (info, out) = unsafe { (&*info, &mut *data.cast::<BuildIdScan>()) };
    let bias = info.dlpi_addr as usize;
    let phdrs: &[_] = if info.dlpi_phdr.is_null() {
        &[]
    } else {
        // SAFETY: the loader's program-header table for this object holds
        // `dlpi_phnum` entries.
        unsafe { std::slice::from_raw_parts(info.dlpi_phdr, info.dlpi_phnum as usize) }
    };
    let headers: Vec<ProgramHeader> = phdrs
        .iter()
        .map(|phdr| ProgramHeader {
            kind: phdr.p_type,
            flags: phdr.p_flags,
            vaddr: phdr.p_vaddr as usize,
            memsz: phdr.p_memsz as usize,
            align: phdr.p_align as usize,
        })
        .collect();
    for note in mapped_notes(&headers) {
        let Some(start) = bias.checked_add(note.vaddr) else {
            continue;
        };
        // SAFETY: `mapped_notes` only yields a PT_NOTE range that lies
        // wholly inside one of this object's readable PT_LOAD segments,
        // which the loader mapped readable for the process lifetime.
        let notes = unsafe { std::slice::from_raw_parts(start as *const u8, note.memsz) };
        if let Some(id) = find_build_id(notes, note.align) {
            out.build_id = Some(id.to_vec());
            break;
        }
    }
    1 // stop: only the main program identifies the executable
}

/// The fields of one program header the note scan uses (link-time
/// addresses, no load bias).
#[derive(Debug, Clone, Copy)]
struct ProgramHeader {
    kind: u32,
    flags: u32,
    vaddr: usize,
    memsz: usize,
    align: usize,
}

/// The non-empty `PT_NOTE` headers whose `[vaddr, vaddr + memsz)` lies
/// wholly inside one readable (`PF_R`) `PT_LOAD` segment. Any other note
/// (not allocated, or malformed headers) is skipped: its bytes are not
/// known to be mapped, so reading them could fault.
fn mapped_notes(headers: &[ProgramHeader]) -> impl Iterator<Item = ProgramHeader> + '_ {
    let end = |h: &ProgramHeader| h.vaddr.checked_add(h.memsz);
    headers
        .iter()
        .filter(|h| h.kind == libc::PT_NOTE && h.memsz != 0)
        .filter(move |note| {
            let Some(note_end) = end(note) else {
                return false;
            };
            headers.iter().any(|load| {
                load.kind == libc::PT_LOAD
                    && load.flags & libc::PF_R != 0
                    && load.vaddr <= note.vaddr
                    && end(load).is_some_and(|load_end| note_end <= load_end)
            })
        })
        .copied()
}

/// Find the GNU build-ID descriptor in a `PT_NOTE` segment's bytes.
///
/// Note entries are `{namesz, descsz, type}` (native-endian `u32`s), the
/// name and the descriptor each padded to the segment alignment (4, or 8
/// for 8-aligned note segments). Malformed or truncated entries end the
/// scan.
fn find_build_id(notes: &[u8], align: usize) -> Option<&[u8]> {
    let align = if align == 8 { 8 } else { 4 };
    let pad = |n: usize| n.checked_add(align - 1).map(|n| n & !(align - 1));
    let word = |at: usize| -> Option<u32> {
        let bytes = notes.get(at..at.checked_add(4)?)?;
        Some(u32::from_ne_bytes(bytes.try_into().ok()?))
    };
    let mut at = 0_usize;
    while at.checked_add(12)? <= notes.len() {
        let namesz = word(at)? as usize;
        let descsz = word(at + 4)? as usize;
        let kind = word(at + 8)?;
        let name_at = at + 12;
        let desc_at = name_at.checked_add(pad(namesz)?)?;
        let next = desc_at.checked_add(pad(descsz)?)?;
        let name = notes.get(name_at..name_at.checked_add(namesz)?)?;
        let desc = notes.get(desc_at..desc_at.checked_add(descsz)?)?;
        if kind == NT_GNU_BUILD_ID && name == b"GNU\0" && !desc.is_empty() {
            return Some(desc);
        }
        at = next;
    }
    None
}

/// A streaming 64-bit content hash (MurmurHash3-style word mixing plus
/// the `fmix64` finalizer). Non-cryptographic; see the module docs.
struct ContentHasher {
    state: u64,
    len: u64,
    tail: Vec<u8>,
}

impl ContentHasher {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;

    fn new() -> Self {
        Self {
            state: 0x9e37_79b9_7f4a_7c15,
            len: 0,
            tail: Vec::with_capacity(8),
        }
    }

    fn mix(&mut self, word: u64) {
        let k = word
            .wrapping_mul(Self::C1)
            .rotate_left(31)
            .wrapping_mul(Self::C2);
        self.state = (self.state ^ k)
            .rotate_left(27)
            .wrapping_mul(5)
            .wrapping_add(0x52dc_e729);
    }

    fn update(&mut self, mut bytes: &[u8]) {
        self.len += bytes.len() as u64;
        if !self.tail.is_empty() {
            let take = (8 - self.tail.len()).min(bytes.len());
            self.tail.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if self.tail.len() < 8 {
                return;
            }
            let word = u64::from_le_bytes(self.tail[..].try_into().expect("8 bytes"));
            self.tail.clear();
            self.mix(word);
        }
        let mut words = bytes.chunks_exact(8);
        for word in &mut words {
            self.mix(u64::from_le_bytes(word.try_into().expect("8 bytes")));
        }
        self.tail.extend_from_slice(words.remainder());
    }

    fn finish(mut self) -> u64 {
        if !self.tail.is_empty() {
            let mut last = [0_u8; 8];
            last[..self.tail.len()].copy_from_slice(&self.tail);
            self.mix(u64::from_le_bytes(last));
        }
        let mut h = self.state ^ self.len;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^ (h >> 33)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One note entry `{namesz, descsz, type}` + padded name + padded desc.
    fn note(name: &[u8], kind: u32, desc: &[u8], align: usize) -> Vec<u8> {
        let pad = |n: usize| (n + align - 1) & !(align - 1);
        let mut out = Vec::new();
        out.extend_from_slice(&(name.len() as u32).to_ne_bytes());
        out.extend_from_slice(&(desc.len() as u32).to_ne_bytes());
        out.extend_from_slice(&kind.to_ne_bytes());
        out.extend_from_slice(name);
        out.resize(12 + pad(name.len()), 0);
        let desc_at = out.len();
        out.extend_from_slice(desc);
        out.resize(desc_at + pad(desc.len()), 0);
        out
    }

    #[test]
    fn the_build_id_is_found_after_other_notes() {
        let id = [0xab_u8; 20];
        for align in [4, 8] {
            let mut notes = note(b"GNU\0", 5, &[1, 2, 3, 4, 5, 6, 7, 8], align); // property
            notes.extend(note(b"stapsdt\0", NT_GNU_BUILD_ID, &[9; 6], align)); // wrong owner
            notes.extend(note(b"GNU\0", NT_GNU_BUILD_ID, &id, align));
            assert_eq!(find_build_id(&notes, align), Some(&id[..]), "align {align}");
        }
    }

    #[test]
    fn missing_or_truncated_notes_yield_none() {
        assert_eq!(find_build_id(&[], 4), None);
        let only_property = note(b"GNU\0", 5, &[0; 8], 4);
        assert_eq!(find_build_id(&only_property, 4), None);
        let mut truncated = note(b"GNU\0", NT_GNU_BUILD_ID, &[7; 20], 4);
        truncated.truncate(truncated.len() - 4);
        assert_eq!(find_build_id(&truncated, 4), None);
        // A descriptor size pointing past the end must not panic.
        let mut bogus = note(b"GNU\0", NT_GNU_BUILD_ID, &[7; 4], 4);
        bogus[4..8].copy_from_slice(&u32::MAX.to_ne_bytes());
        assert_eq!(find_build_id(&bogus, 4), None);
    }

    #[test]
    fn only_notes_inside_a_readable_load_segment_are_scanned() {
        let header = |kind, flags, vaddr, memsz| ProgramHeader {
            kind,
            flags,
            vaddr,
            memsz,
            align: 4,
        };
        let load_r = header(libc::PT_LOAD, libc::PF_R, 0, 0x9e8);
        let load_x = header(libc::PT_LOAD, libc::PF_X, 0x1000, 0x1000);
        let load_rw = header(libc::PT_LOAD, libc::PF_R | libc::PF_W, 0x3000, 0x1000);
        let vaddrs = |headers: &[ProgramHeader]| -> Vec<usize> {
            mapped_notes(headers).map(|note| note.vaddr).collect()
        };
        // The gcc layout: both notes inside the first (R) load segment.
        let inside = [
            load_r,
            header(libc::PT_NOTE, libc::PF_R, 0x350, 0x20),
            header(libc::PT_NOTE, libc::PF_R, 0x370, 0x24),
        ];
        assert_eq!(vaddrs(&inside), [0x350, 0x370]);
        // Ending exactly on the load segment's end is inside.
        assert_eq!(
            vaddrs(&[load_r, header(libc::PT_NOTE, 0, 0x9c8, 0x20)]),
            [0x9c8]
        );
        for note in [
            // Not covered by any load segment (a non-allocated note).
            header(libc::PT_NOTE, 0, 0x5000, 0x24),
            // Straddles the load segment's end.
            header(libc::PT_NOTE, libc::PF_R, 0x9d0, 0x20),
            // Straddles a readable load segment's start.
            header(libc::PT_NOTE, libc::PF_R, 0x2ff0, 0x20),
            // Inside a load segment that is not readable.
            header(libc::PT_NOTE, libc::PF_R, 0x1100, 0x24),
            // `vaddr + memsz` overflows.
            header(libc::PT_NOTE, libc::PF_R, 0x400, usize::MAX),
            // Empty.
            header(libc::PT_NOTE, libc::PF_R, 0x400, 0),
        ] {
            assert_eq!(vaddrs(&[load_r, load_x, load_rw, note]), [], "{note:?}");
        }
        // No load segment at all: nothing is known to be mapped.
        assert_eq!(vaddrs(&[header(libc::PT_NOTE, 0, 0x350, 0x20)]), []);
    }

    #[test]
    fn identity_forms_are_tagged_and_never_collide() {
        let build = ExecutableId::from_build_id(&[1, 2, 3]);
        assert!(build.as_bytes().starts_with(BUILD_ID_TAG));
        let content = ExecutableId::from_content(3, 0x0001_0203);
        assert!(content.as_bytes().starts_with(CONTENT_TAG));
        assert_ne!(build, content);
        assert_eq!(
            ExecutableId::from_published(build.as_bytes().to_vec()),
            build
        );
    }

    #[test]
    fn the_content_hash_is_chunking_independent_and_content_sensitive() {
        let data: Vec<u8> = (0..1000_u32).map(|i| (i * 7 + 3) as u8).collect();
        let whole = {
            let mut h = ContentHasher::new();
            h.update(&data);
            h.finish()
        };
        for split in [1, 3, 8, 13, 999] {
            let mut h = ContentHasher::new();
            for piece in data.chunks(split) {
                h.update(piece);
            }
            assert_eq!(h.finish(), whole, "chunk size {split}");
        }
        let mut flipped = data.clone();
        flipped[500] ^= 1;
        let mut h = ContentHasher::new();
        h.update(&flipped);
        assert_ne!(h.finish(), whole);
        // A trailing zero byte changes the length, hence the hash.
        let mut h = ContentHasher::new();
        h.update(&data);
        h.update(&[0]);
        assert_ne!(h.finish(), whole);
    }

    /// The test executable itself: both identity forms are stable across
    /// calls and carry their tag. (Which form `current` picks depends on
    /// whether the toolchain linked a build ID; both are exercised here.)
    #[test]
    fn the_test_executable_has_stable_identities() {
        let first = ExecutableId::current().expect("identity");
        assert_eq!(first, ExecutableId::current().expect("identity"));
        let content = ExecutableId::content_of_proc_self_exe().expect("content identity");
        assert!(content.as_bytes().starts_with(CONTENT_TAG));
        assert_eq!(
            content,
            ExecutableId::content_of_proc_self_exe().expect("content identity")
        );
        if let Some(build_id) = main_program_build_id() {
            assert_eq!(first, ExecutableId::from_build_id(&build_id));
        } else {
            assert_eq!(first, content);
        }
    }
}
