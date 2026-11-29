//! Device-memory seam for future `*_ptr` transfer entry points.
//!
//! Nothing in the crate consumes a [`MemoryType`] yet. The enum exists so
//! device-aware consumers (osu's `cuda-runtime` provider) compile against
//! openshmem as their only comms dependency today, with the mapping into
//! ucx-rs request parameters (for example
//! `RequestParamBuilder::memory_type`) already pinned and tested — the
//! seam future `*_ptr` send/put/get variants will wire through.
//!
//! Enabled by the `device` feature.

/// Where a buffer's bytes live, for the future `*_ptr` transfer parameters.
///
/// A local definition, deliberately **not** a re-export of
/// `ucx_sys::MemoryType`: the public surface stays independent of the
/// binding crate's (larger, `#[non_exhaustive]`) enum, and the mapping below
/// is the only place the two meet. When the `*_ptr` entry points land, this
/// converts into the request parameters internally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryType {
    /// Host memory (regular Rust allocations).
    Host,
    /// CUDA device memory (`cudaMalloc`).
    Cuda,
    /// CUDA managed memory (`cudaMallocManaged`).
    CudaManaged,
}

impl MemoryType {
    /// Map onto the ucx-rs memory type the request parameters take.
    ///
    /// Reserved for the `*_ptr` wiring (nothing calls this yet outside
    /// tests); kept next to the enum so the mapping cannot drift from the
    /// seam's intent. UCX-only: the libfabric backend has no
    /// device-memory seam yet.
    #[cfg(feature = "ucx")]
    #[allow(dead_code)]
    pub(crate) fn to_ucx(self) -> ucx_sys::MemoryType {
        match self {
            MemoryType::Host => ucx_sys::MemoryType::Host,
            MemoryType::Cuda => ucx_sys::MemoryType::Cuda,
            MemoryType::CudaManaged => ucx_sys::MemoryType::CudaManaged,
        }
    }

    /// Map a ucx-rs memory type back onto this seam, when it is one the seam
    /// models. Non-CUDA device types (ROCm, oneAPI, RDMA) and UCX's "unknown"
    /// sentinel return `None` — the seam intentionally models only the
    /// CUDA-host triangle osu uses today. UCX-only, as `to_ucx`.
    #[cfg(feature = "ucx")]
    #[allow(dead_code)]
    pub(crate) fn from_ucx(memory_type: ucx_sys::MemoryType) -> Option<Self> {
        match memory_type {
            ucx_sys::MemoryType::Host => Some(MemoryType::Host),
            ucx_sys::MemoryType::Cuda => Some(MemoryType::Cuda),
            ucx_sys::MemoryType::CudaManaged => Some(MemoryType::CudaManaged),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "ucx")]
    #[test]
    fn memory_type_maps_round_trip_through_ucx() {
        for local in [MemoryType::Host, MemoryType::Cuda, MemoryType::CudaManaged] {
            let wire = local.to_ucx();
            assert_eq!(MemoryType::from_ucx(wire), Some(local));
        }
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn non_cuda_ucx_types_are_outside_the_seam() {
        assert_eq!(MemoryType::from_ucx(ucx_sys::MemoryType::Rocm), None);
        assert_eq!(MemoryType::from_ucx(ucx_sys::MemoryType::Unknown), None);
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn seam_is_local_and_exhaustive() {
        // Every variant is modeled explicitly - no passthrough default.
        assert_eq!(MemoryType::Host.to_ucx(), ucx_sys::MemoryType::Host);
        assert_eq!(
            MemoryType::CudaManaged.to_ucx(),
            ucx_sys::MemoryType::CudaManaged
        );
    }
}
