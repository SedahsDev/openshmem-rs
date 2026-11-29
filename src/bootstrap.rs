//! PMIx KVS bootstrap for UCX worker addresses and symmetric-heap keys.

use std::{collections::BTreeMap, ffi::CStr};

use pmix::{PmixClient, PmixScope, PmixValueBuilder, get_value, put_value};
use ucx_sys::{ep::Ep, rma::RemoteKey};

use crate::{
    error::{Error, Result},
    symheap::{PeerRkeys, SymHeap},
    transport::Transport,
};

pub static WORKER_ADDR_KEY: &CStr = c"shmem.worker.addr";
pub static HEAP_RKEY_KEY: &CStr = c"shmem.heap.rkey";
pub static HEAP_BASE_KEY: &CStr = c"shmem.heap.base";
/// This PE's symmetric-heap allocation mode (0 = private, 1 = UCX-allocated).
pub static HEAP_ALLOC_KEY: &CStr = c"shmem.heap.alloc";
/// This PE's symmetric-heap capacity in bytes.
pub static HEAP_SIZE_KEY: &CStr = c"shmem.heap.size";

const WORKER_ADDR_GET_KEY: &[u8] = b"shmem.worker.addr\0";
const HEAP_RKEY_GET_KEY: &[u8] = b"shmem.heap.rkey\0";
const HEAP_BASE_GET_KEY: &[u8] = b"shmem.heap.base\0";
const HEAP_ALLOC_GET_KEY: &[u8] = b"shmem.heap.alloc\0";
const HEAP_SIZE_GET_KEY: &[u8] = b"shmem.heap.size\0";

pub struct PeerConnection {
    /// Destroyed FIRST: ucx-rs's `RemoteKey::drop` (ucx-rs
    /// `src/rma/remote_key.rs`) calls `ucp_rkey_destroy` under the
    /// assumption that the endpoint the key was unpacked on is still alive —
    /// exactly the borrow its lifetime parameter encodes. The rkey must
    /// therefore be destroyed before `endpoint`, which is why it is declared
    /// first (fields drop in declaration order, mirroring the drop-order rule
    /// `ShmemState` already follows in init.rs).
    pub(crate) rkey: RemoteKey<'static>,
    /// Destroyed SECOND, after `rkey`: UCX requires the endpoint to outlive
    /// every rkey unpacked on it.
    pub(crate) endpoint: Ep,
    pub heap_base: u64,
}

impl Drop for PeerConnection {
    /// Destroy the pair in the required order: `rkey` first, then `endpoint`.
    ///
    /// The sequencing itself is carried by field declaration order — fields
    /// drop after this method returns, in declaration order — but this impl
    /// is required to keep that guarantee: a type with `Drop` cannot be
    /// partially moved out of, so `rkey` and `endpoint` can never be
    /// separated (e.g. moved out and dropped independently), which would
    /// break the destroy-order rule the `RemoteKey<'static>` transmute in
    /// [`PeerConnection::new`] relies on.
    fn drop(&mut self) {
        // Field drop order after this method: `rkey` (destroys the UCX rkey
        // while its endpoint and worker are still alive), then `endpoint`.
    }
}

impl PeerConnection {
    /// Unpack a framed rkey on `endpoint`.
    ///
    /// `RemoteKey` borrows the endpoint it was unpacked on; this struct owns
    /// that endpoint for exactly as long, so the borrow is extended to
    /// `'static` and made sound by the field order above (`rkey` is declared
    /// and destroyed before `endpoint`) plus the `Drop` impl that prevents
    /// the pair from being separated, rather than by a lifetime in the
    /// struct type.
    fn new(endpoint: Ep, rkey_bytes: &[u8], heap_base: u64) -> Result<Self> {
        // SAFETY: the lifetime parameter of `RemoteKey` is `PhantomData` over
        // the endpoint reference — the handle itself is a raw UCX rkey with
        // no stored reference. The endpoint this key borrows is owned by the
        // struct being constructed, which declares `rkey` before `endpoint`
        // and implements `Drop`, so the key is always destroyed before the
        // endpoint (ucx-rs's `RemoteKey::drop` requires its endpoint to be
        // alive when `ucp_rkey_destroy` runs); the UCX destroy-order rule
        // the lifetime encodes cannot be violated.
        let rkey: RemoteKey<'static> = unsafe {
            std::mem::transmute::<RemoteKey<'_>, RemoteKey<'static>>(
                RemoteKey::unpack(&endpoint, rkey_bytes).map_err(Error::from)?,
            )
        };
        Ok(Self {
            rkey,
            endpoint,
            heap_base,
        })
    }
}

// SAFETY: `Ep` and `RemoteKey` contain raw UCX handles and are intentionally
// `!Send`. A `PeerConnection` is constructed only by `handshake` and is kept
// in the private `ShmemState` (and `Arc`-shared with the immutable
// `HotContext` snapshot, which is why `Sync` is required below); every
// access to those shared references — all RMA/AMO traffic, and the eventual
// drop of these handles — runs on the PE's ONE owning thread under the
// crate's single-thread contract (`ThreadMode::Single` worker; see
// `crate::init`'s module docs — there is no worker mutex anymore, the
// contract is the entire serialization story).
// `ShmemState` declares peers before the
// heap and transport, so endpoints and rkeys are destroyed while their UCX
// worker/context are still alive; the heap then unmaps while the context
// remains alive. No handle is moved or accessed concurrently with another
// thread while live. `Send` is required because the shared state may move
// between the initializing and finalizing threads. There is no safe
// alternative that preserves ownership of these opaque UCX handles and the
// OpenSHMEM process-global lifecycle.
unsafe impl Send for PeerConnection {}

// SAFETY: sharing a `&PeerConnection` across threads is sound under the
// same invariant that makes the `Send` impl above sound: the crate's API is
// externally serialized per PE (SHMEM_THREAD_SINGLE semantics — see the
// module docs in `crate::init`). Under the previous `Serialized` mode this
// audit also leaned on every handle touch running inside a `with_worker`
// closure behind the worker mutex; Single mode removes that mutex, so the
// externally-serialized single-thread contract is now the whole
// justification — nothing dereferences the shared references concurrently.
// `Sync` is needed because the `HotContext` snapshot
// `Arc`-shares the peer table for lock-free hot-path reads.
unsafe impl Sync for PeerConnection {}

pub struct Bootstrap {
    pub peer_rkeys: PeerRkeys,
    /// `Arc`-shared with the `HotContext` snapshot: the same live
    /// `PeerConnection` objects (a UCX endpoint/rkey pair cannot have a
    /// second owner), shared for lock-free dense-peer reads.
    pub peers: BTreeMap<u32, std::sync::Arc<PeerConnection>>,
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

/// Publish metadata, fence, then create an endpoint and unpacked rkey per PE.
///
/// # Symmetry validation
///
/// Every PE publishes its symmetric-heap allocation mode (`shmem.heap.alloc`)
/// and capacity (`shmem.heap.size`) alongside the address/rkey/base triple,
/// and each PE verifies every peer published the same values before an
/// endpoint is created. A job that disagrees on
/// `SHMEM_SYMMETRIC_HEAP_ALLOCATE` or `SHMEM_SYMMETRIC_SIZE` fails
/// initialization instead of producing a silently misaligned heap: symmetric
/// offsets only denote the same range on every PE when the mode and size
/// match everywhere.
// The bound is the sealed crate-internal transport trait on purpose: the
// bootstrap must be backend-agnostic, and no backend exists outside this
// crate. `private_bounds` fires because the function is `pub` while the
// bound is not — externally this was never callable with a caller-chosen
// type (the concrete `UcxTransport` parameter was the only option), so the
// reachable surface is unchanged.
#[allow(private_bounds)]
pub fn handshake<T: Transport>(
    client: &PmixClient,
    transport: &T,
    heap: &SymHeap,
    size: usize,
) -> Result<Bootstrap> {
    if size == 0 {
        return Err(Error::Usage("bootstrap job size must be nonzero"));
    }
    put_bytes(WORKER_ADDR_KEY, transport.packed_address())?;
    put_bytes(HEAP_RKEY_KEY, heap.packed_rkey())?;
    let mut base = PmixValueBuilder::new()
        .uint64(heap.local_base())
        .build()
        .map_err(|_| Error::Usage("failed to build heap base value"))?;
    put_value(PmixScope::Global.to_raw(), HEAP_BASE_KEY, &mut base).map_err(pmix_error)?;
    put_u64(HEAP_ALLOC_KEY, heap.alloc_mode().as_u64())?;
    put_u64(HEAP_SIZE_KEY, heap.capacity() as u64)?;
    pmix::commit().map_err(pmix_error)?;
    let wildcard = client
        .proc_with_nspace(pmix::RANK_WILDCARD)
        .map_err(Error::from)?;
    pmix::fence(&wildcard, None).map_err(pmix_error)?;

    let mut peer_rkeys = PeerRkeys::default();
    let mut peers = BTreeMap::new();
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
                 must run with the same SHMEM_SYMMETRIC_SIZE and \
                 SHMEM_SYMMETRIC_HEAP_ALLOCATE",
            ));
        }
        let endpoint = transport.create_endpoint(&address)?;
        peer_rkeys.insert(pe, heap_base, rkey_bytes.clone());
        peers.insert(
            pe,
            std::sync::Arc::new(PeerConnection::new(endpoint, &rkey_bytes, heap_base)?),
        );
    }
    Ok(Bootstrap { peer_rkeys, peers })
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

    /// Compile-time proof that `PeerConnection`'s layout cannot be partially
    /// moved out of once it implements `Drop`: a struct with a `Drop` impl
    /// rejects `let PeerConnection { endpoint, .. } = ..` style separation.
    /// This mirrors the real layout and asserts the runtime half of the rule:
    /// with `rkey` declared first, the rkey is destroyed before the endpoint
    /// (ucx-rs's `RemoteKey::drop` requires its endpoint to still be alive —
    /// see ucx-rs `src/rma/remote_key.rs`).
    #[test]
    fn peer_connection_field_order_destroys_rkey_before_endpoint() {
        use std::cell::RefCell;
        thread_local! {
            static ORDER: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
        }
        struct RkeyProbe;
        struct EndpointProbe;
        impl Drop for RkeyProbe {
            fn drop(&mut self) {
                ORDER.with(|order| order.borrow_mut().push("rkey"));
            }
        }
        impl Drop for EndpointProbe {
            fn drop(&mut self) {
                ORDER.with(|order| order.borrow_mut().push("endpoint"));
            }
        }
        /// Same shape as `PeerConnection`: `Drop` impl, `rkey` declared
        /// before `endpoint`. The fields are only dropped, never read.
        #[allow(dead_code)]
        struct Probe {
            rkey: RkeyProbe,
            endpoint: EndpointProbe,
        }
        impl Drop for Probe {
            fn drop(&mut self) {}
        }
        drop(Probe {
            rkey: RkeyProbe,
            endpoint: EndpointProbe,
        });
        assert_eq!(
            ORDER.with(std::cell::RefCell::take),
            vec!["rkey", "endpoint"]
        );
    }

    #[test]
    #[ignore = "requires DVM-launched process"]
    fn dvm_exchanges_worker_heap_metadata() {
        use crate::transport::ucx::UcxTransport;
        let client = PmixClient::connect_new(None).expect("PMIx init");
        let transport = UcxTransport::new(2).expect("UCX worker");
        let heap = SymHeap::new(&transport).expect("symmetric heap");
        let size = client
            .proc_with_nspace(pmix::RANK_WILDCARD)
            .ok()
            .and_then(|proc| get_value(&proc, pmix::JOB_SIZE, None).ok())
            .map(|value| value.uint32() as usize)
            .unwrap_or(2);
        let result = handshake(&client, &transport, &heap, size).expect("bootstrap handshake");
        assert_eq!(result.peers.len(), size);
        assert!(result.peers.values().all(|peer| peer.heap_base != 0));
        client.disconnect(None).expect("PMIx finalize");
    }
}
