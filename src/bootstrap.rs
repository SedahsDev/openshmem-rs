//! PMIx KVS bootstrap for transport addresses, symmetric-region records
//! (the heap and the executable's data segment), and the executable
//! identity (#76, see [`crate::exeid`]).

use std::{collections::BTreeMap, ffi::CStr};

use pmix::{PmixClient, PmixScope, PmixValueBuilder, get_value, put_value};

use crate::{
    dataseg::DataSegment,
    error::{Error, Result},
    exeid::ExecutableId,
    symheap::{PeerRkeys, SymHeap},
    transport::{PeerSegment, Transport},
};

pub static WORKER_ADDR_KEY: &CStr = c"shmem.worker.addr";
pub static HEAP_RKEY_KEY: &CStr = c"shmem.heap.rkey";
pub static HEAP_BASE_KEY: &CStr = c"shmem.heap.base";
/// This PE's symmetric-heap allocation mode (0 = private, 1 = UCX-allocated).
pub static HEAP_ALLOC_KEY: &CStr = c"shmem.heap.alloc";
/// This PE's symmetric-heap capacity in bytes.
pub static HEAP_SIZE_KEY: &CStr = c"shmem.heap.size";
/// This PE's data-segment base (the executable's `.data` + `.bss`).
pub static DATA_BASE_KEY: &CStr = c"shmem.data.base";
/// This PE's data-segment size in bytes (0 = no data segment).
pub static DATA_SIZE_KEY: &CStr = c"shmem.data.size";
/// This PE's data-segment remote-access descriptor (published only when
/// the size is nonzero: a PMIx byte object cannot be empty).
pub static DATA_RKEY_KEY: &CStr = c"shmem.data.rkey";
/// This PE's executable identity ([`ExecutableId::as_bytes`]).
pub static EXE_ID_KEY: &CStr = c"shmem.exe.id";

const WORKER_ADDR_GET_KEY: &[u8] = b"shmem.worker.addr\0";
const HEAP_RKEY_GET_KEY: &[u8] = b"shmem.heap.rkey\0";
const HEAP_BASE_GET_KEY: &[u8] = b"shmem.heap.base\0";
const HEAP_ALLOC_GET_KEY: &[u8] = b"shmem.heap.alloc\0";
const HEAP_SIZE_GET_KEY: &[u8] = b"shmem.heap.size\0";
const DATA_BASE_GET_KEY: &[u8] = b"shmem.data.base\0";
const DATA_SIZE_GET_KEY: &[u8] = b"shmem.data.size\0";
const DATA_RKEY_GET_KEY: &[u8] = b"shmem.data.rkey\0";
const EXE_ID_GET_KEY: &[u8] = b"shmem.exe.id\0";

/// One connected peer: the backend's fully-addressed endpoint, the
/// peer's heap base (the geometry the hot path validates offsets
/// against), and whether the peer runs this PE's executable. The
/// endpoint handle owns its own destroy-order discipline (see the
/// backend's `Ep` type); this wrapper is plain composition.
// The sealed crate-internal transport trait bounds a `pub` struct:
// `private_bounds` fires because the bound is not public — externally
// only the compile-time `Backend` alias can ever instantiate this
// type, so the reachable surface is unchanged.
#[allow(private_bounds)]
pub struct PeerConnection<T: Transport> {
    pub(crate) ep: T::Ep,
    pub heap_base: u64,
    /// The peer published the same [`ExecutableId`] as this PE (always
    /// true for this PE itself). When false the peer's data segment is
    /// not connected: static and global variables are not symmetric
    /// between different executables (§shmem_addr_accessible), so RMA and
    /// AMO to a data-segment address on that peer are refused (see
    /// `crate::rma`), and §shmem_pe_accessible reports 0 for it.
    pub(crate) same_executable: bool,
}

// SAFETY: the backend `Ep` handles may embed raw, intentionally
// `!Send` handles (UCX does; libfabric's peer record is plain data).
// A `PeerConnection` is constructed only by `handshake` and is kept
// in the private `ShmemState` (and `Arc`-shared with the immutable
// `HotContext` snapshot, which is why `Sync` is required below); every
// access to those shared references — all RMA/AMO traffic, and the
// eventual drop of these handles — runs under the crate's threading
// contract. FUNNELED (`shmem_init`): only the init thread may call the
// library, the worker is `ThreadMode::Single`, and there is no worker
// mutex. SERIALIZED: another thread may call when the first is outside
// the library, not concurrently; the UCX worker mutex covers the worker.
// This is not MULTIPLE. `ShmemState` declares peers before the heap and
// transport, so endpoints are destroyed while their backend resources
// are still alive. No handle is moved or accessed concurrently with
// another thread while live. `Send` is required because the shared state
// may move between the initializing and finalizing threads (the spec
// requires those two calls on the same thread). There is no safe
// alternative that preserves ownership of these opaque handles and the
// OpenSHMEM process-global lifecycle.
unsafe impl<T: Transport> Send for PeerConnection<T> {}

// SAFETY: sharing a `&PeerConnection` across threads is sound under the
// same invariant that makes the `Send` impl above sound. FUNNELED: only
// the init thread calls the library, and the worker is `ThreadMode::Single`.
// SERIALIZED: another thread may call when the first is outside, not
// concurrently; the UCX worker mutex covers the worker. Nothing
// dereferences the shared references concurrently. This is not MULTIPLE.
// `Sync` is needed because the `HotContext` snapshot `Arc`-shares the
// peer table for lock-free hot-path reads.
unsafe impl<T: Transport> Sync for PeerConnection<T> {}

pub struct Bootstrap {
    pub peer_rkeys: PeerRkeys,
    /// `Arc`-shared with the `HotContext` snapshot: the same live
    /// `PeerConnection` objects (backend endpoint/heap-addressing
    /// records cannot have a second owner), shared for lock-free
    /// dense-peer reads.
    pub peers: BTreeMap<u32, std::sync::Arc<PeerConnection<crate::transport::Backend>>>,
    /// Every PE's exchanged records, indexed by PE: what a non-default
    /// communication context connects from on first touch (see
    /// [`crate::transport::PeerRecord`]). Read from the same PMIx keys
    /// as the default endpoints, once, here; no exchange runs later.
    pub(crate) directory: Vec<crate::transport::PeerRecord>,
}

fn pmix_error(status: i32) -> Error {
    Error::Pmix(pmix::PmixError::from_raw(status).unwrap_or(pmix::PmixError::Error))
}

fn put_bytes(key: &CStr, bytes: &[u8]) -> Result<()> {
    let mut value = PmixValueBuilder::new()
        .byte_object(bytes)
        .map_err(|_| Error::Usage("bootstrap byte value must not be empty"))?
        .build()
        .map_err(|_| Error::Usage("failed to build bootstrap byte value"))?;
    put_value(PmixScope::Global.to_raw(), key, &mut value).map_err(pmix_error)
}

fn put_u64(key: &CStr, value: u64) -> Result<()> {
    let mut value = PmixValueBuilder::new()
        .uint64(value)
        .build()
        .map_err(|_| Error::Usage("failed to build bootstrap uint64 value"))?;
    put_value(PmixScope::Global.to_raw(), key, &mut value).map_err(pmix_error)
}

fn get_u64(peer_proc: &pmix::Proc, get_key: &[u8]) -> Result<u64> {
    Ok(get_value(peer_proc, get_key, None)
        .map_err(Error::from)?
        .uint64())
}

/// Publish metadata, fence, then create one fully-addressed endpoint per PE.
///
/// # Symmetry validation
///
/// Every PE publishes its symmetric-heap allocation mode (`shmem.heap.alloc`)
/// and capacity (`shmem.heap.size`) alongside the address/heap-descriptor/
/// base triple, and each PE verifies every peer published the same values
/// before an endpoint is created. A job that disagrees on
/// `SHMEM_SYMMETRIC_HEAP_ALLOCATE` or the heap size (`SHMEM_SYMMETRIC_SIZE`,
/// or its deprecated alias `SMA_SYMMETRIC_SIZE`; see
/// [`crate::symheap::HeapConfig`]) fails
/// initialization instead of producing a silently misaligned heap: symmetric
/// offsets only denote the same range on every PE when the mode and size
/// match everywhere.
///
/// The data segment (global and static variables, §Memory Model; see
/// [`crate::dataseg`]) is exchanged the same way — base, size, and
/// descriptor under `shmem.data.*` — together with each PE's
/// [`ExecutableId`] (`shmem.exe.id`). Static data is symmetric only
/// between PEs running the same executable (§shmem_addr_accessible,
/// §shmem_pe_accessible), so:
///
/// - a peer with the SAME identity must report the same data-segment size
///   (anything else is an internal inconsistency and fails the
///   bootstrap), and its data segment is connected;
/// - a peer with a DIFFERENT identity (an MPMD job's other app context)
///   is connected for the symmetric heap only: its data-segment record is
///   not read, and [`PeerConnection::same_executable`] is false.
///
/// The bound notes in `SymHeap::new` apply here too: the backend alias is
/// the compile-time-selected concrete type, so this stays backend-agnostic
/// across builds while resolving to one transport per build.
#[allow(private_bounds)]
pub fn handshake(
    client: &PmixClient,
    transport: &crate::transport::Backend,
    heap: &SymHeap,
    data: &DataSegment,
    size: usize,
) -> Result<Bootstrap> {
    if size == 0 {
        return Err(Error::Usage("bootstrap job size must be nonzero"));
    }
    let identity = ExecutableId::current()?;
    put_bytes(EXE_ID_KEY, identity.as_bytes())?;
    put_bytes(WORKER_ADDR_KEY, transport.packed_address()?)?;
    put_bytes(HEAP_RKEY_KEY, heap.packed_rkey())?;
    let mut base = PmixValueBuilder::new()
        .uint64(heap.local_base())
        .build()
        .map_err(|_| Error::Usage("failed to build heap base value"))?;
    put_value(PmixScope::Global.to_raw(), HEAP_BASE_KEY, &mut base).map_err(pmix_error)?;
    put_u64(HEAP_ALLOC_KEY, heap.alloc_mode().as_u64())?;
    put_u64(HEAP_SIZE_KEY, heap.capacity() as u64)?;
    put_u64(DATA_BASE_KEY, data.base())?;
    put_u64(DATA_SIZE_KEY, data.size() as u64)?;
    if let Some(descriptor) = data.packed_descriptor() {
        put_bytes(DATA_RKEY_KEY, descriptor)?;
    }
    pmix::commit().map_err(pmix_error)?;
    let wildcard = client
        .proc_with_nspace(pmix::RANK_WILDCARD)
        .map_err(Error::from)?;
    pmix::fence(&wildcard, None).map_err(pmix_error)?;

    let mut peer_rkeys = PeerRkeys::default();
    let mut peers = BTreeMap::new();
    let mut directory = Vec::with_capacity(size);
    for pe in 0..size as u32 {
        let peer_proc = client.proc_with_nspace(pe).map_err(Error::from)?;
        let address = get_value(&peer_proc, WORKER_ADDR_GET_KEY, None)
            .map_err(Error::from)?
            .bytes_copy();
        let rkey_bytes = get_value(&peer_proc, HEAP_RKEY_GET_KEY, None)
            .map_err(Error::from)?
            .bytes_copy();
        let heap_base = get_value(&peer_proc, HEAP_BASE_GET_KEY, None)
            .map_err(Error::from)?
            .uint64();
        if address.is_empty() || rkey_bytes.len() < 4 || heap_base == 0 {
            return Err(Error::Internal(
                "peer published incomplete bootstrap metadata",
            ));
        }
        // The mode/size symmetry check runs before the endpoint is created so
        // a misconfigured job fails fast, at the first disagreeing PE.
        let peer_alloc = get_u64(&peer_proc, HEAP_ALLOC_GET_KEY)?;
        let peer_heap_size = get_u64(&peer_proc, HEAP_SIZE_GET_KEY)?;
        if peer_alloc != heap.alloc_mode().as_u64() || peer_heap_size != heap.capacity() as u64 {
            return Err(Error::Internal(
                "peer PE bootstrapped a mismatched symmetric heap: every PE \
                 must run with the same SHMEM_SYMMETRIC_SIZE (or deprecated \
                 SMA_SYMMETRIC_SIZE) and SHMEM_SYMMETRIC_HEAP_ALLOCATE",
            ));
        }
        // Executable identity (§shmem_pe_accessible): only a peer running
        // this executable shares the data-segment layout.
        let same_executable = ExecutableId::from_published(
            get_value(&peer_proc, EXE_ID_GET_KEY, None)
                .map_err(Error::from)?
                .bytes_copy(),
        ) == identity;
        // Data-segment symmetry (§Memory Model: a symmetric object has the
        // same size on every PE) — checked, like the heap's, before the
        // endpoint exists, between PEs of the same executable.
        let peer_data_size = get_u64(&peer_proc, DATA_SIZE_GET_KEY)?;
        if same_executable && peer_data_size != data.size() as u64 {
            return Err(Error::Internal(
                "peer PE runs the same executable but bootstrapped a data segment \
                 of a different size",
            ));
        }
        let peer_data = if !same_executable || peer_data_size == 0 {
            None
        } else {
            let descriptor = get_value(&peer_proc, DATA_RKEY_GET_KEY, None)
                .map_err(Error::from)?
                .bytes_copy();
            let base = get_u64(&peer_proc, DATA_BASE_GET_KEY)?;
            if descriptor.is_empty() || base == 0 {
                return Err(Error::Internal(
                    "peer published incomplete data-segment metadata",
                ));
            }
            Some((descriptor, base))
        };
        let ep = transport.create_endpoint(
            &address,
            &rkey_bytes,
            heap_base,
            peer_data.as_ref().map(|(descriptor, base)| PeerSegment {
                descriptor,
                base: *base,
            }),
        )?;
        directory.push(crate::transport::PeerRecord {
            address,
            heap_descriptor: rkey_bytes.clone(),
            heap_base,
            data: peer_data,
        });
        peer_rkeys.insert(pe, heap_base, rkey_bytes);
        peers.insert(
            pe,
            std::sync::Arc::new(PeerConnection {
                ep,
                heap_base,
                same_executable,
            }),
        );
    }
    Ok(Bootstrap {
        peer_rkeys,
        peers,
        directory,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_nul_free_content_and_nul_terminated_for_get() {
        for (put, get) in [
            (WORKER_ADDR_KEY, WORKER_ADDR_GET_KEY),
            (HEAP_RKEY_KEY, HEAP_RKEY_GET_KEY),
            (HEAP_BASE_KEY, HEAP_BASE_GET_KEY),
            (HEAP_ALLOC_KEY, HEAP_ALLOC_GET_KEY),
            (HEAP_SIZE_KEY, HEAP_SIZE_GET_KEY),
            (DATA_BASE_KEY, DATA_BASE_GET_KEY),
            (DATA_SIZE_KEY, DATA_SIZE_GET_KEY),
            (DATA_RKEY_KEY, DATA_RKEY_GET_KEY),
            (EXE_ID_KEY, EXE_ID_GET_KEY),
        ] {
            assert!(!put.to_bytes().contains(&0));
            assert_eq!(get.last(), Some(&0));
            assert_eq!(&get[..get.len() - 1], put.to_bytes());
        }
    }

    #[test]
    fn framed_rkey_roundtrip_is_preserved_in_peer_map() {
        let framed = [3, 0, 0, 0, 9, 8, 7];
        let mut peers = PeerRkeys::default();
        peers.insert(1, 0x1000, framed.to_vec());
        assert_eq!(peers.get(1).unwrap().rkey, framed);
    }

    #[cfg(feature = "ucx")]
    #[test]
    #[ignore = "requires DVM-launched process"]
    fn dvm_exchanges_worker_heap_metadata() {
        use crate::transport::ucx::UcxTransport;
        let client = PmixClient::connect_new(None).expect("PMIx init");
        let transport = UcxTransport::new(2).expect("UCX worker");
        let heap = SymHeap::new(&transport).expect("symmetric heap");
        let data = DataSegment::register(&transport).expect("data segment");
        let size = client
            .proc_with_nspace(pmix::RANK_WILDCARD)
            .ok()
            .and_then(|proc| get_value(&proc, pmix::JOB_SIZE, None).ok())
            .map(|value| value.uint32() as usize)
            .unwrap_or(2);
        let result =
            handshake(&client, &transport, &heap, &data, size).expect("bootstrap handshake");
        assert_eq!(result.peers.len(), size);
        assert!(result.peers.values().all(|peer| peer.heap_base != 0));
        // SPMD launch: every peer (this PE included) runs this executable.
        assert!(result.peers.values().all(|peer| peer.same_executable));
        client.disconnect(None).expect("PMIx finalize");
    }
}
