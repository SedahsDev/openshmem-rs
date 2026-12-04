//! The `long double` and complex reductions (#84; 1.3 §Reductions type
//! table: `longdouble` with `max`/`min`/`sum`/`prod`, `complexf` and
//! `complexd` with `sum`/`prod`): `shmem_longdouble_{max,min,sum,prod}_to_all`
//! and `shmem_complex{f,d}_{sum,prod}_to_all`, through the same wrapper
//! (`super::reduce`) and core engine (`shmem::reduction::reduce`) as the
//! other 36 reductions — chunks, a combine tree in which every parent folds
//! each child's partial into its own accumulator, and the root's
//! accumulator (the result) broadcast down, so every member gets a
//! bit-identical `dest`.
//!
//! The element types are byte-layout stand-ins that never cross
//! `extern "C"` by value: [`LongDouble`] (#71's 16 opaque bytes, align 16)
//! and [`ComplexF`] / [`ComplexD`] (`[f32; 2]` / `[f64; 2]`, the layout C11
//! 6.2.5p13 gives `float _Complex` / `double _Complex`). Their
//! [`ReduceElement::combine`] calls the C helper `combine.c` (built by
//! build.rs) with pointers to the element arrays, so the arithmetic is the
//! platform's own: x87 80-bit extended `long double` on x86_64, IEEE
//! binary128 on aarch64, and C's `_Complex` `+` / `*`. Semantics (see
//! combine.c): `max`/`min` keep the left (lower members') value on ties
//! and on a right NaN, as the core's `f32`/`f64` do; complex `prod` is the
//! C11 product with Annex G's infinity recovery (§Reductions defines no
//! complex multiply of its own). The x86_64 padding bytes of a
//! `long double` are the root's: the helper writes values, the engine
//! moves the root's 16 bytes to every member.
//!
//! `tools/reduce_combine_check.sh` checks the helper against a C reference
//! on x86_64 and aarch64 without a launcher; `examples/reductions_ext.c`
//! checks the routines end to end on a DVM.

use std::ffi::{c_int, c_long};

use shmem::reduction::{ReduceElement, ReduceOp};

use super::reduce;
use crate::rma::LongDouble;

/// C `float _Complex`: two `float`s, real part first (C11 6.2.5p13).
#[repr(transparent)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct ComplexF(pub(crate) [f32; 2]);

/// C `double _Complex`: two `double`s, real part first (C11 6.2.5p13).
#[repr(transparent)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct ComplexD(pub(crate) [f64; 2]);

// The layouts combine.c's `_Static_assert`s require of the C types.
const _: () = {
    assert!(size_of::<LongDouble>() == 16 && align_of::<LongDouble>() == 16);
    assert!(size_of::<ComplexF>() == 8 && align_of::<ComplexF>() == 4);
    assert!(size_of::<ComplexD>() == 16 && align_of::<ComplexD>() == 8);
};

unsafe extern "C" {
    fn openshmem_rs_combine_longdouble(
        op: c_int,
        acc: *mut LongDouble,
        other: *const LongDouble,
        n: usize,
    ) -> c_int;
    fn openshmem_rs_combine_complexf(
        op: c_int,
        acc: *mut ComplexF,
        other: *const ComplexF,
        n: usize,
    ) -> c_int;
    fn openshmem_rs_combine_complexd(
        op: c_int,
        acc: *mut ComplexD,
        other: *const ComplexD,
        n: usize,
    ) -> c_int;
}

/// combine.c's op code for `op` (its `OPENSHMEM_RS_*` enum); `-1`, which
/// every helper refuses, for the bitwise operations.
fn op_code(op: ReduceOp) -> c_int {
    match op {
        ReduceOp::Max => 0,
        ReduceOp::Min => 1,
        ReduceOp::Sum => 2,
        ReduceOp::Prod => 3,
        ReduceOp::And | ReduceOp::Or | ReduceOp::Xor => -1,
    }
}

macro_rules! c_element {
    ($t:ty, $helper:ident, [$($op:ident),+]) => {
        // SAFETY: `$t` is a `#[repr(C)]` / `#[repr(transparent)]` wrapper
        // of a `u8`, `f32` or `f64` array whose size is a multiple of its
        // alignment (const asserts above): no padding, and every bit
        // pattern is a valid value (the C type's padding and NaN encodings
        // are just bytes here).
        unsafe impl ReduceElement for $t {
            fn supports(op: ReduceOp) -> bool {
                matches!(op, $(ReduceOp::$op)|+)
            }

            fn combine(op: ReduceOp, acc: &mut [Self], other: &[Self]) {
                assert_eq!(acc.len(), other.len(), "combine lengths differ");
                // SAFETY: both pointers are valid for `acc.len()` elements
                // of a layout identical to the C type's (const asserts
                // above, `_Static_assert`s in combine.c); `acc` is
                // exclusively borrowed, so it does not alias `other`; the
                // helper only reads `other` and writes `acc` within those
                // bounds, and keeps neither pointer.
                let rc = unsafe { $helper(op_code(op), acc.as_mut_ptr(), other.as_ptr(), acc.len()) };
                assert_eq!(rc, 0, "combine helper refused {op:?}");
            }
        }
    };
}

c_element!(
    LongDouble,
    openshmem_rs_combine_longdouble,
    [Max, Min, Sum, Prod]
);
c_element!(ComplexF, openshmem_rs_combine_complexf, [Sum, Prod]);
c_element!(ComplexD, openshmem_rs_combine_complexd, [Sum, Prod]);

reduction!(shmem_longdouble_max_to_all, LongDouble, "long double", Max);
reduction!(shmem_longdouble_min_to_all, LongDouble, "long double", Min);
reduction!(shmem_longdouble_sum_to_all, LongDouble, "long double", Sum);
reduction!(
    shmem_longdouble_prod_to_all,
    LongDouble,
    "long double",
    Prod
);
reduction!(shmem_complexf_sum_to_all, ComplexF, "float _Complex", Sum);
reduction!(shmem_complexf_prod_to_all, ComplexF, "float _Complex", Prod);
reduction!(shmem_complexd_sum_to_all, ComplexD, "double _Complex", Sum);
reduction!(
    shmem_complexd_prod_to_all,
    ComplexD,
    "double _Complex",
    Prod
);

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte holding a `long double`'s sign bit (little endian: the
    /// top of the x87 exponent word, or of the binary128 value).
    const SIGN_BYTE: usize = if cfg!(target_arch = "x86_64") { 9 } else { 15 };

    /// The `long double` encoding of the integer `v` (exact for
    /// `|v| < 2^64` on both formats): x87 extended (64-bit significand
    /// with an explicit integer bit, 15-bit exponent, sign; 6 padding
    /// bytes left zero) on x86_64, IEEE binary128 on aarch64.
    fn ld(v: i128) -> LongDouble {
        let (negative, magnitude) = (v < 0, v.unsigned_abs());
        assert!(magnitude < 1 << 64);
        let mut bytes = [0u8; 16];
        if magnitude != 0 {
            let e = 127 - magnitude.leading_zeros();
            let exponent = 16383 + e;
            #[cfg(target_arch = "x86_64")]
            {
                let significand = (magnitude << (63 - e)) as u64;
                bytes[..8].copy_from_slice(&significand.to_le_bytes());
                bytes[8..10].copy_from_slice(&(exponent as u16).to_le_bytes());
            }
            #[cfg(target_arch = "aarch64")]
            {
                let fraction = (magnitude << (112 - e)) & ((1u128 << 112) - 1);
                let bits = (u128::from(exponent) << 112) | fraction;
                bytes = bits.to_le_bytes();
            }
        }
        if negative {
            bytes[SIGN_BYTE] |= 0x80;
        }
        LongDouble(bytes)
    }

    /// `-0.0L`.
    fn negative_zero() -> LongDouble {
        let mut x = LongDouble::default();
        x.0[SIGN_BYTE] = 0x80;
        x
    }

    /// The value bytes of a `long double` (the x87 padding excluded).
    fn value(x: &LongDouble) -> &[u8] {
        if cfg!(target_arch = "x86_64") {
            &x.0[..10]
        } else {
            &x.0[..]
        }
    }

    fn assert_ld(got: &[LongDouble], want: &[LongDouble], what: &str) {
        assert_eq!(got.len(), want.len());
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(value(g), value(w), "{what} element {k}");
        }
    }

    /// The op-code mapping and the semantics through the real helper:
    /// max/min keep the left value on a +0/-0 tie, sum/prod are C's
    /// (`+0 * -0 == -0`), and `2^63 + 1` (not a `double`) comes out exact,
    /// so the helper computes in `long double`, not `double`.
    #[test]
    fn longdouble_combine_through_the_c_helper() {
        let combine = |op| {
            let mut acc = [ld(3), ld(5), ld(-2), ld(0)];
            LongDouble::combine(op, &mut acc, &[ld(5), ld(3), ld(-7), negative_zero()]);
            acc
        };
        assert_ld(
            &combine(ReduceOp::Max),
            &[ld(5), ld(5), ld(-2), ld(0)],
            "max",
        );
        assert_ld(
            &combine(ReduceOp::Min),
            &[ld(3), ld(3), ld(-7), ld(0)],
            "min",
        );
        assert_ld(
            &combine(ReduceOp::Sum),
            &[ld(8), ld(8), ld(-9), ld(0)],
            "sum",
        );
        assert_ld(
            &combine(ReduceOp::Prod),
            &[ld(15), ld(15), ld(14), negative_zero()],
            "prod",
        );
        let mut exact = [ld(1 << 63)];
        LongDouble::combine(ReduceOp::Sum, &mut exact, &[ld(1)]);
        assert_ld(&exact, &[ld((1 << 63) + 1)], "2^63 + 1");
        assert_eq!(
            2f64.powi(63) + 1.0,
            2f64.powi(63),
            "2^63 + 1 is not a double"
        );
    }

    /// Component-wise sum; the product's `(a+bi)(c+di)` cross terms
    /// (`(1+2i)(3+4i) = -5+10i`); and C11 Annex G: `(inf+inf i)(0+1i)`
    /// is an infinity through C's `*`, where the plain formula gives NaN
    /// in both parts.
    #[test]
    fn complex_combine_through_the_c_helper() {
        let mut a = [ComplexF([1.0, 2.0]), ComplexF([0.5, -1.0])];
        ComplexF::combine(
            ReduceOp::Sum,
            &mut a,
            &[ComplexF([3.0, 4.0]), ComplexF([2.0, 8.0])],
        );
        assert_eq!(a, [ComplexF([4.0, 6.0]), ComplexF([2.5, 7.0])]);
        let mut a = [ComplexF([1.0, 2.0])];
        ComplexF::combine(ReduceOp::Prod, &mut a, &[ComplexF([3.0, 4.0])]);
        assert_eq!(a, [ComplexF([-5.0, 10.0])]);
        let mut a = [ComplexD([1.0, 2.0]), ComplexD([-1.5, 0.25])];
        ComplexD::combine(
            ReduceOp::Prod,
            &mut a,
            &[ComplexD([3.0, 4.0]), ComplexD([2.0, -4.0])],
        );
        assert_eq!(a, [ComplexD([-5.0, 10.0]), ComplexD([-2.0, 6.5])]);

        let (re, im, c, d) = (f64::INFINITY, f64::INFINITY, 0.0f64, 1.0f64);
        let plain = (re * c - im * d, re * d + im * c);
        assert!(plain.0.is_nan() && plain.1.is_nan(), "plain formula");
        let mut a = [ComplexD([re, im])];
        ComplexD::combine(ReduceOp::Prod, &mut a, &[ComplexD([c, d])]);
        assert!(
            a[0].0[0].is_infinite() || a[0].0[1].is_infinite(),
            "Annex G: {a:?}"
        );
        let mut a = [ComplexF([f32::INFINITY, f32::INFINITY])];
        ComplexF::combine(ReduceOp::Prod, &mut a, &[ComplexF([0.0, 1.0])]);
        assert!(
            a[0].0[0].is_infinite() || a[0].0[1].is_infinite(),
            "Annex G: {a:?}"
        );
    }

    #[test]
    fn supported_operations_follow_the_type_table() {
        use ReduceOp::*;
        for op in [And, Or, Xor] {
            assert!(
                !LongDouble::supports(op) && !ComplexF::supports(op) && !ComplexD::supports(op)
            );
        }
        for op in [Max, Min] {
            assert!(LongDouble::supports(op) && !ComplexF::supports(op) && !ComplexD::supports(op));
        }
        for op in [Sum, Prod] {
            assert!(LongDouble::supports(op) && ComplexF::supports(op) && ComplexD::supports(op));
        }
    }
}
