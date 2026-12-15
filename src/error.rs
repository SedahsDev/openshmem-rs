#! Error types for the openshmem crate.

use std::fmt;

use pmix::PmixError;

/// Unified error type across the crate's bootstrap and transport
/// layers (PMIx, plus UCX or libfabric per the compile-time transport
/// option, plus optional UCC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// An error surfaced from the PMIx bootstrap layer.
    Pmix(PmixError),
    /// An error surfaced from the UCX RMA/atomics layer (the `ucx`
    /// transport feature).
    #[cfg(feature = "ucx")]
    Ucx(ucx_sys::Status),
    /// An error surfaced from the libfabric layer (the `libfabric`
    /// transport feature) — the negative `fi_*` return value.
    #[cfg(feature = "libfabric")]
    Libfabric(libfabric_rs::Error),
    /// An error surfaced from the UCC collective layer.
    #[cfg(feature = "collectives")]
    Ucc(ucc::UccStatus),
    /// A programming error local to this crate.
    Usage(&'static str),
    /// The symmetric heap has no free range that satisfies an allocation
    /// request (its size, and for an aligned request its alignment).
    ///
    /// This is the ONLY allocation failure that is a deterministic
    /// function of the job-wide call sequence (see the determinism
    /// contract in [`crate::symheap`]), so it is the only one the C API's
    /// allocation routines report as a NULL return (1.3 §shmem_malloc,
    /// Return Values); every other allocator error is fatal.
    HeapExhausted,
    /// The library is not initialized.
    NotInitialized,
    /// The library has already been initialized.
    AlreadyInitialized,
    /// A status that cannot represent an operation failure was returned as an error.
    Internal(&'static str),
    /// Fetching bitwise AND or OR is not wired on this transport.
    ///
    /// The UCX arm of [`crate::transport::Transport::amo_fetch`] returns
    /// this for [`crate::transport::FetchAmoOp::And`] and `Or` until slice
    /// 08a (openshmem-rs#135) calls ucx-rs `amo_fand*` / `amo_for*`. It is
    /// a named error, not a wildcard and not a silent xor: `Ok` from
    /// fetch-and on that arm is a bug. Not a communication failure, so
    /// the C shim reports it immediately instead of deferring it to a
    /// global-exit window.
    FetchBitwiseUnwired,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Whether this error came from a communication layer (PMIx, the
    /// transport, UCC) rather than from this crate's own checks.
    ///
    /// Only these can be the side effect of a peer that is already gone
    /// because the job is terminating — the `shmem_global_exit` race
    /// [`crate::init::defer_to_global_exit`] absorbs (#114). Usage
    /// errors, heap exhaustion and lifecycle errors are a function of
    /// this PE's own calls and are never deferred.
    pub fn is_communication_failure(&self) -> bool {
        match self {
            Self::Pmix(_) => true,
            #[cfg(feature = "ucx")]
            Self::Ucx(_) => true,
            #[cfg(feature = "libfabric")]
            Self::Libfabric(_) => true,
            #[cfg(feature = "collectives")]
            Self::Ucc(_) => true,
            Self::Usage(_)
            | Self::HeapExhausted
            | Self::NotInitialized
            | Self::AlreadyInitialized
            | Self::Internal(_)
            | Self::FetchBitwiseUnwired => false,
        }
    }
}

impl From<PmixError> for Error {
    fn from(error: PmixError) -> Self {
        if matches!(error, PmixError::Success) {
            Self::Internal("PMIx success was returned where an error was expected")
        } else {
            Self::Pmix(error)
        }
    }
}

#[cfg(feature = "ucx")]
impl From<ucx_sys::Status> for Error {
    fn from(status: ucx_sys::Status) -> Self {
        if status.is_err() {
            Self::Ucx(status)
        } else {
            Self::Internal("UCX success was returned where an error was expected")
        }
    }
}

#[cfg(feature = "libfabric")]
impl From<libfabric_rs::Error> for Error {
    fn from(error: libfabric_rs::Error) -> Self {
        Self::Libfabric(error)
    }
}

#[cfg(feature = "collectives")]
impl From<ucc::UccError> for Error {
    fn from(error: ucc::UccError) -> Self {
        if error.is_error() {
            Self::Ucc(error.into())
        } else {
            Self::Internal("UCC informational status was returned where an error was expected")
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pmix(error) => write!(f, "pmix error: {error}"),
            #[cfg(feature = "ucx")]
            Self::Ucx(status) => write!(f, "ucx error: {status}"),
            #[cfg(feature = "libfabric")]
            Self::Libfabric(error) => write!(f, "libfabric error: {error}"),
            #[cfg(feature = "collectives")]
            Self::Ucc(error) => write!(f, "ucc error: {error} (code {})", error.to_raw()),
            Self::Usage(message) => write!(f, "usage error: {message}"),
            Self::HeapExhausted => write!(
                f,
                "symmetric heap exhausted: no free range satisfies the request"
            ),
            Self::NotInitialized => write!(f, "openshmem not initialized"),
            Self::AlreadyInitialized => write!(f, "openshmem already initialized"),
            Self::Internal(message) => write!(f, "internal error: {message}"),
            Self::FetchBitwiseUnwired => write!(
                f,
                "fetching bitwise and/or is not wired on UCX until slice 08a (openshmem-rs#135); not a xor"
            ),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pmix_error_converts_and_displays() {
        let error = Error::from(PmixError::Error);
        assert!(matches!(&error, Error::Pmix(PmixError::Error)));
        assert!(error.to_string().contains("pmix error"));
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn ucx_error_converts_and_displays_status_code() {
        let status = ucx_sys::Status::INVALID_PARAM;
        let error = Error::from(status);
        assert!(matches!(&error, Error::Ucx(_)));
        assert!(error.to_string().contains("ucx error"));
    }

    #[cfg(feature = "libfabric")]
    #[test]
    fn libfabric_error_converts_and_displays() {
        let error = Error::from(libfabric_rs::Error(-11));
        assert!(matches!(&error, Error::Libfabric(_)));
        assert!(error.to_string().contains("libfabric error"));
    }

    #[test]
    fn fetch_bitwise_unwired_is_named_and_not_a_communication_failure() {
        let error = Error::FetchBitwiseUnwired;
        assert!(!error.is_communication_failure());
        let text = error.to_string();
        assert!(text.contains("08a"));
        assert!(text.contains("not a xor"), "{text}");
    }
}
