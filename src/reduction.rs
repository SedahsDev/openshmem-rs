//! Reductions (#82): the 1.3 §Reductions routines
//! (`shmem_<type>_<op>_to_all`) for `and`/`or`/`xor` over the integer
//! types and `max`/`min`/`sum`/`prod` over the integer and real types,
//! on the native collective framework of [`crate::collective`].
//!
//! [`reduce`] is one generic engine over `op x type`: the element type is
//! a [`ReduceElement`], the operation a [`ReduceOp`]. This crate
//! implements the element trait for `i16`, `i32`, `i64`, `f32`, `f64` (C
//! `short`, `int`, `long`/`long long`, `float`, `double`). The trait is
//! public and `unsafe` so the C library can add C `long double` and the
//! complex types (#84), whose arithmetic has no Rust type: it implements
//! the combine step in C, and the engine below moves those elements as
//! opaque bytes like any other.
//!
//! ## Algorithm: reduce up a tree, broadcast the root's result down it
//!
//! The `nreduce` elements are processed in chunks of
//! [`crate::collective::REDUCE_SLOT_BYTES`] bytes. For each chunk, over
//! the members of the active set (member index `i`, root = member 0):
//!
//! 1. **Up.** Member `i` starts from its own `source` chunk, then waits
//!    for each tree child in ascending member order and combines the
//!    child's partial into its accumulator (`acc = acc op child`), then
//!    puts the accumulator into its parent's reduction slot for `i` and
//!    signals the parent.
//! 2. **Down.** The root writes its accumulator — the chunk's result —
//!    into its own `dest`; every other member waits for its parent's
//!    signal, which follows the parent's put of the result into this
//!    member's `dest`. Each member then puts the result from its `dest`
//!    to its children (largest subtree first) and signals them.
//!
//! The tree is the binomial tree whose subtrees are contiguous member
//! ranges ([`tree_parent`] / [`tree_children`]): member `i`'s subtree is
//! `[i, i + lowbit(i))` (the root's is the whole set) and its children are
//! `i + 2^k` for `2^k < lowbit(i)`. Depth is at most `ceil(log2 n)`.
//!
//! ### Combine order (floating point)
//!
//! Because each accumulator covers `[i, i + 2^k)` when the child
//! `i + 2^k` (covering `[i + 2^k, i + 2^(k+1))`) is folded in, every
//! combine has the lower-indexed members' value on the left, and the
//! result of each element is the fixed bracketing of
//! `x_0 op x_1 op ... op x_(n-1)` in member order that pairs equal-sized
//! halves: `(x0 op x1) op (x2 op x3)` at four members, `(x0 op x1) op x2`
//! at three, `((x0 op x1) op (x2 op x3)) op ((x4 op x5) op x6)` at seven.
//! It depends only on `PE_size`. Only the root computes the final value
//! and every other member receives the root's bytes, so **every member
//! gets a bit-identical result** — also for `f32`/`f64` sums and products
//! whose value depends on that order, and regardless of each PE's
//! floating-point environment. (§Reductions calls the routine
//! "associative"; IEEE addition and multiplication are not, so this is
//! the order this implementation documents.)
//!
//! Real `max`/`min` are `b > a ? b : a` / `b < a ? b : a` with `a` the
//! left (lower members') operand: on ties (including `+0` / `-0`) the
//! left value is kept; a NaN on the right is ignored and a NaN on the
//! left is kept. §Reductions leaves NaN and signed zero open; this is
//! the documented behavior. Integer `sum` and `prod` wrap (two's
//! complement), as with `-fwrapv`: the specification does not define an
//! overflowing reduction.
//!
//! ### Why the framework's arguments still hold
//!
//! * **Matching counts per call** ([`crate::collective`] fact 1): per
//!   chunk every non-root member signals its parent once and every parent
//!   signals each child once, and the chunk count is
//!   `ceil(nreduce * width / REDUCE_SLOT_BYTES)` — a pure function of
//!   `nreduce`, the type and the active set, which §Reductions requires
//!   to be equal on every member. `nreduce == 0` posts nothing on any
//!   member. `tests::tree_*` checks the schedule exhaustively.
//! * **Reduction slot reuse.** Slot `s` on PE `j` is written only by PE
//!   `s`, only when `j` is `s`'s parent. Within a call, `s` writes chunk
//!   `c + 1` only after it received chunk `c`'s result from `j`, which
//!   `j` sends after it consumed `s`'s chunk-`c` partial. Across calls,
//!   `s` leaves a call only after its last chunk's result arrived from
//!   its parent — after that parent consumed `s`'s last partial — and
//!   (§Collective Routines, as in the framework docs) `s` and `j` issue
//!   their common collective calls in the same order. So a write for a
//!   later call never lands while `j` still reads slot `s` for an earlier
//!   one, back-to-back calls need no synchronization in between, and
//!   overlapping active sets cannot collide (the slot is indexed by the
//!   sender's global PE, not its member index).
//! * **In place** (§Reductions: "source and dest may be the same array"):
//!   a member reads its `source` chunk before it sends its partial, and
//!   its `dest` chunk is written (by its parent, or by itself at the
//!   root) only after that. Partially overlapping arrays (not allowed by
//!   §Reductions) are refused before anything is posted.
//!
//! `pWrk` and `pSync` are accepted by the C API and never touched: the
//! scratch is the framework's reserved block. Waits are
//! [`crate::collective::Team::wait`] (one progress round per poll; under
//! `progress-thread` the worker lock per iteration only). The #59
//! passive-progress and libfabric fence caveats of the framework apply
//! unchanged.
//!
//! ### Cost
//!
//! Each chunk is `2 * depth` signal hops, and a member's next chunk waits
//! for the previous chunk's result, so chunks are not pipelined: large
//! `nreduce` costs `ceil(bytes / REDUCE_SLOT_BYTES)` tree round trips.

use crate::addr::SymAddr;
use crate::collective::{REDUCE_SLOT_BYTES, Team, advance};
use crate::error::{Error, Result};

/// A §Reductions operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    /// Bitwise AND (`shmem_*_and_to_all`, integer types only).
    And,
    /// Bitwise OR (`shmem_*_or_to_all`, integer types only).
    Or,
    /// Bitwise exclusive OR (`shmem_*_xor_to_all`, integer types only).
    Xor,
    /// Maximum (`shmem_*_max_to_all`).
    Max,
    /// Minimum (`shmem_*_min_to_all`).
    Min,
    /// Sum (`shmem_*_sum_to_all`; integers wrap).
    Sum,
    /// Product (`shmem_*_prod_to_all`; integers wrap).
    Prod,
}

impl ReduceOp {
    /// Whether this is one of the bitwise operations, which §Reductions
    /// defines for the integer types only.
    pub const fn is_bitwise(self) -> bool {
        matches!(self, Self::And | Self::Or | Self::Xor)
    }
}

/// An element type the reductions accept, with its element-wise
/// combine. This crate implements it for `i16`, `i32`, `i64` (every
/// operation) and `f32`, `f64` (`max`, `min`, `sum`, `prod`): C `short`,
/// `int`, `long` / `long long`, `float`, `double`. The C library
/// implements it for C `long double` and `float _Complex` /
/// `double _Complex` (#84).
///
/// # Safety
///
/// `Self` must have no padding bytes and no invalid bit patterns:
/// [`reduce`] copies elements as raw bytes — out of `source` and `dest`,
/// between PEs through the transport, and into elements it then hands to
/// [`combine`](Self::combine).
pub unsafe trait ReduceElement: Copy + Default + 'static {
    /// Whether §Reductions defines `op` for this type (the type table of
    /// §Reductions: e.g. no bitwise operations on real or complex types,
    /// only `sum` and `prod` on complex ones). [`reduce`] refuses any
    /// other `op` before anything is posted.
    fn supports(op: ReduceOp) -> bool;

    /// `acc[k] = acc[k] op other[k]` for every `k` (`acc` is the left
    /// operand: the lower members' partial, see the module docs). Called
    /// only with an `op` that [`supports`](Self::supports) accepts and
    /// with `acc.len() == other.len()`. It runs in the middle of a
    /// collective call, so it must not call this crate's communication
    /// routines.
    fn combine(op: ReduceOp, acc: &mut [Self], other: &[Self]);
}

macro_rules! integer_element {
    ($($t:ty),*) => {$(
        // SAFETY: a primitive integer: no padding, every bit pattern valid.
        unsafe impl ReduceElement for $t {
            fn supports(_: ReduceOp) -> bool {
                true
            }
            fn combine(op: ReduceOp, acc: &mut [Self], other: &[Self]) {
                let pairs = acc.iter_mut().zip(other);
                match op {
                    ReduceOp::And => pairs.for_each(|(a, &b)| *a &= b),
                    ReduceOp::Or => pairs.for_each(|(a, &b)| *a |= b),
                    ReduceOp::Xor => pairs.for_each(|(a, &b)| *a ^= b),
                    ReduceOp::Max => pairs.for_each(|(a, &b)| *a = (*a).max(b)),
                    ReduceOp::Min => pairs.for_each(|(a, &b)| *a = (*a).min(b)),
                    ReduceOp::Sum => pairs.for_each(|(a, &b)| *a = a.wrapping_add(b)),
                    ReduceOp::Prod => pairs.for_each(|(a, &b)| *a = a.wrapping_mul(b)),
                }
            }
        }
    )*};
}

macro_rules! real_element {
    ($($t:ty),*) => {$(
        // SAFETY: a primitive float: no padding, every bit pattern valid.
        unsafe impl ReduceElement for $t {
            fn supports(op: ReduceOp) -> bool {
                !op.is_bitwise()
            }
            fn combine(op: ReduceOp, acc: &mut [Self], other: &[Self]) {
                let pairs = acc.iter_mut().zip(other);
                match op {
                    ReduceOp::Max => pairs.for_each(|(a, &b)| {
                        if b > *a {
                            *a = b;
                        }
                    }),
                    ReduceOp::Min => pairs.for_each(|(a, &b)| {
                        if b < *a {
                            *a = b;
                        }
                    }),
                    ReduceOp::Sum => pairs.for_each(|(a, &b)| *a += b),
                    ReduceOp::Prod => pairs.for_each(|(a, &b)| *a *= b),
                    // `reduce` rejects these before any data moves.
                    ReduceOp::And | ReduceOp::Or | ReduceOp::Xor => {
                        debug_assert!(false, "bitwise reduction on a real type")
                    }
                }
            }
        }
    )*};
}

integer_element!(i16, i32, i64);
real_element!(f32, f64);

/// The parent of member `i > 0` in the reduction tree: `i` with its
/// lowest set bit cleared.
pub(crate) fn tree_parent(i: usize) -> usize {
    debug_assert!(i > 0, "the root has no parent");
    i & (i - 1)
}

/// The children of member `i` in a reduction tree of `size` members, in
/// ascending order (the combine order): `i + 2^k` for every `2^k` below
/// `lowbit(i)` (every power of two for the root) with `i + 2^k < size`.
pub(crate) fn tree_children(i: usize, size: usize) -> impl DoubleEndedIterator<Item = usize> {
    let limit = if i == 0 {
        usize::MAX
    } else {
        i & i.wrapping_neg()
    };
    let children: Vec<usize> = std::iter::successors(Some(1usize), |d| d.checked_mul(2))
        .take_while(|&d| d < limit && i.checked_add(d).is_some_and(|child| child < size))
        .map(|d| i + d)
        .collect();
    children.into_iter()
}

/// The bytes of `values` (an element type: no padding).
fn as_bytes<T: ReduceElement>(values: &[T]) -> &[u8] {
    // SAFETY: `ReduceElement` requires a type without padding bytes, so
    // every byte of the slice is initialized; the
    // byte slice covers exactly the elements' memory and borrows it.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) }
}

/// Copy `out.len()` elements from the local address `from` (any
/// alignment) into `out`.
///
/// # Safety
///
/// `[from, from + size_of_val(out))` must be readable and not written
/// concurrently, and must not overlap `out`.
unsafe fn load<T: ReduceElement>(from: usize, out: &mut [T]) {
    // SAFETY: caller contract above; every bit pattern is a valid `T`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            from as *const u8,
            out.as_mut_ptr().cast::<u8>(),
            size_of_val(out),
        );
    }
}

/// Reduce `nreduce` elements with `op` over the active set
/// `(pe_start, log_pe_stride, pe_size)` into `dest` on every member
/// (§Reductions).
///
/// `source` is this PE's contribution (`nreduce` elements), or `None`
/// for an in-place reduction that reads the contribution from `dest`
/// itself ("the source and dest arrays may be the same array"). A
/// `source` slice that overlaps `dest` is [`Error::Usage`] (pass `None`
/// instead). On return this PE's `dest` holds the result — identical in
/// every bit on every member, see the module docs for the combine order
/// — and `source` is reusable; other members may still be running.
///
/// Errors before anything is posted: an `op` the element type does not
/// [support](ReduceElement::supports) (e.g. a bitwise `op` on a real
/// type), a `source` whose length is not `nreduce`, a set that does not fit, a
/// caller outside the set, a `dest` range outside its symmetric region,
/// or an overlapping `source` — all [`Error::Usage`]. A transport `Err`
/// mid-call leaves the framework's pair state undefined; the C API treats
/// every error as fatal to the job.
pub fn reduce<T: ReduceElement>(
    op: ReduceOp,
    dest: impl Into<SymAddr>,
    source: Option<&[T]>,
    nreduce: usize,
    pe_start: usize,
    log_pe_stride: u32,
    pe_size: usize,
) -> Result<()> {
    if !T::supports(op) {
        return Err(Error::Usage(
            "§Reductions does not define this operation for this element type",
        ));
    }
    if source.is_some_and(|source| source.len() != nreduce) {
        return Err(Error::Usage("reduction source length is not nreduce"));
    }
    let dest = dest.into();
    crate::init::with_hot(|hot| {
        let team = Team::new(hot, pe_start, log_pe_stride, pe_size)?;
        let width = size_of::<T>();
        let bytes = nreduce
            .checked_mul(width)
            .ok_or(Error::Usage("nreduce is too large"))?;
        let dest_local = team.local(dest, bytes)?;
        if let Some(source) = source {
            let start = source.as_ptr() as usize;
            if bytes > 0 && start < dest_local + bytes && dest_local < start + bytes {
                return Err(Error::Usage(
                    "reduction source overlaps dest (an in-place reduction passes no source)",
                ));
            }
        }
        let index = team.index();
        let parent = (index != 0).then(|| tree_parent(index));
        let children: Vec<usize> = tree_children(index, team.size()).collect();
        let mine = team.reduce_block(team.pe(index)).addr;
        let per_chunk = REDUCE_SLOT_BYTES / width;
        let mut acc = vec![T::default(); per_chunk.min(nreduce)];
        let mut incoming = acc.clone();
        for first in (0..nreduce).step_by(per_chunk) {
            let count = per_chunk.min(nreduce - first);
            let (acc, incoming) = (&mut acc[..count], &mut incoming[..count]);
            let at = advance(dest, first * width);
            let at_local = dest_local + first * width;
            match source {
                Some(source) => acc.copy_from_slice(&source[first..first + count]),
                // SAFETY: `[at_local, + count * width)` is inside the
                // `dest` range `Team::local` checked; this PE's `dest`
                // chunk is written only after this read (by the parent's
                // put this PE waits for below, or by itself at the root),
                // and the user keeps it untouched during the call.
                None => unsafe { load(at_local, acc) },
            }
            for &child in &children {
                team.wait(child)?;
                // SAFETY: the child's reduction slot lies in the reserved
                // block (`count * width <= REDUCE_SLOT_BYTES`); the
                // child's put of its partial was delivered before the
                // signal `wait` observed, and the child writes the slot
                // again only after this PE sends it this chunk's result
                // (module docs, slot reuse).
                unsafe { load(team.reduce_block(team.pe(child)).local, incoming) };
                T::combine(op, acc, incoming);
            }
            let result: &[u8] = match parent {
                Some(parent) => {
                    team.put(parent, as_bytes(acc), mine)?;
                    team.signal(parent)?;
                    team.wait(parent)?;
                    // SAFETY: inside the checked `dest` range; the
                    // parent's put of this chunk's result was delivered
                    // before the signal `wait` observed, and nothing else
                    // writes this chunk during the call.
                    unsafe { std::slice::from_raw_parts(at_local as *const u8, count * width) }
                }
                None => {
                    let result = as_bytes(acc);
                    // SAFETY: inside the checked `dest` range, which
                    // does not overlap `acc` (a private buffer) or a
                    // `source` slice (checked above); no peer writes the
                    // root's `dest` (it has no parent).
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            result.as_ptr(),
                            at_local as *mut u8,
                            result.len(),
                        );
                    }
                    result
                }
            };
            for &child in children.iter().rev() {
                team.put(child, result, at)?;
                team.signal(child)?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barrier::ActiveSet;

    /// The reduction tree, exhaustively up to 130 members: every
    /// non-root member has exactly one parent, which lists it as a child;
    /// member `i`'s subtree is exactly the contiguous range
    /// `[i, min(i + lowbit(i), n))` (the whole set for the root); depth
    /// is at most `ceil(log2 n)`; children ascend. Consequently the
    /// per-chunk pair counts match (fact 1): `i` signals its parent once
    /// and waits for it once, and the parent waits for and signals each
    /// child once.
    #[test]
    fn tree_subtrees_are_contiguous_member_ranges() {
        for size in 1..=130usize {
            let mut parent_of = vec![None; size];
            for i in 0..size {
                let children: Vec<_> = tree_children(i, size).collect();
                assert!(children.windows(2).all(|w| w[0] < w[1]), "order");
                for child in children {
                    assert!(child > i && child < size);
                    assert_eq!(parent_of[child].replace(i), None, "two parents");
                    assert_eq!(tree_parent(child), i, "size {size}");
                }
            }
            assert_eq!(parent_of[0], None);
            fn subtree(i: usize, size: usize, out: &mut Vec<usize>) {
                out.push(i);
                for child in tree_children(i, size) {
                    subtree(child, size, out);
                }
            }
            for i in 0..size {
                let mut members = Vec::new();
                subtree(i, size, &mut members);
                let end = if i == 0 {
                    size
                } else {
                    (i + (i & i.wrapping_neg())).min(size)
                };
                assert_eq!(members, (i..end).collect::<Vec<_>>(), "size {size} i {i}");
                let mut hops = 0;
                let mut at = i;
                while at != 0 {
                    at = parent_of[at].expect("reachable");
                    hops += 1;
                }
                assert!(hops <= size.next_power_of_two().trailing_zeros() as usize);
            }
        }
    }

    /// The combine order the module docs state, replayed with a
    /// non-associative "operation" (building the bracketed expression):
    /// the root's accumulator is every member once, in member order, with
    /// the documented halving brackets.
    #[test]
    fn tree_combine_order_is_member_order_with_halving_brackets() {
        fn fold(i: usize, size: usize) -> String {
            let mut acc = i.to_string();
            for child in tree_children(i, size) {
                acc = format!("({acc} {})", fold(child, size));
            }
            acc
        }
        assert_eq!(fold(0, 1), "0");
        assert_eq!(fold(0, 2), "(0 1)");
        assert_eq!(fold(0, 3), "((0 1) 2)");
        assert_eq!(fold(0, 4), "((0 1) (2 3))");
        assert_eq!(fold(0, 7), "(((0 1) (2 3)) ((4 5) 6))");
        for size in 1..=130usize {
            let digits: Vec<usize> = fold(0, size)
                .split(|c: char| !c.is_ascii_digit())
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(digits, (0..size).collect::<Vec<_>>(), "size {size}");
        }
    }

    #[test]
    fn combine_semantics() {
        let mut a = [0b1100i16, -5, i16::MAX, 3];
        i16::combine(ReduceOp::And, &mut a, &[0b1010, -1, -1, 1]);
        assert_eq!(a, [0b1000, -5, i16::MAX, 1]);
        let mut a = [i32::MAX, 7];
        i32::combine(ReduceOp::Sum, &mut a, &[1, -9]);
        assert_eq!(a, [i32::MIN, -2], "integer sums wrap");
        let mut a = [i64::MIN, 2];
        i64::combine(ReduceOp::Prod, &mut a, &[-1, 3]);
        assert_eq!(a, [i64::MIN, 6], "integer products wrap");
        let mut a = [1i32, 9];
        i32::combine(ReduceOp::Xor, &mut a, &[3, 9]);
        assert_eq!(a, [2, 0]);
        let mut a = [1i64, 9];
        i64::combine(ReduceOp::Or, &mut a, &[2, 0]);
        assert_eq!(a, [3, 9]);
        let mut a = [1i16, -9];
        i16::combine(ReduceOp::Max, &mut a, &[2, -10]);
        assert_eq!(a, [2, -9]);
        i16::combine(ReduceOp::Min, &mut a, &[0, 0]);
        assert_eq!(a, [0, -9]);
        // Real max/min keep the left operand on ties and on a right NaN.
        let mut a = [0.0f64, -0.0, 1.0, f64::NAN];
        f64::combine(ReduceOp::Max, &mut a, &[-0.0, 0.0, f64::NAN, 5.0]);
        assert_eq!(a[0].to_bits(), 0.0f64.to_bits());
        assert_eq!(a[1].to_bits(), (-0.0f64).to_bits());
        assert_eq!(a[2], 1.0);
        assert!(a[3].is_nan());
        let mut a = [2.0f32, 1.0];
        f32::combine(ReduceOp::Min, &mut a, &[1.5, f32::NAN]);
        assert_eq!(a, [1.5, 1.0]);
        // Order matters for real sums: the left fold of the tree at three
        // members differs from the right-to-left one.
        let x = [1.0f64, 2f64.powi(53), -(2f64.powi(53))];
        assert_eq!((x[0] + x[1]) + x[2], 0.0);
        assert_eq!(x[0] + (x[1] + x[2]), 1.0);
        let mut a = [x[0]];
        f64::combine(ReduceOp::Sum, &mut a, &[x[1]]);
        f64::combine(ReduceOp::Sum, &mut a, &[x[2]]);
        assert_eq!(a, [0.0]);
        let mut a = [3.0f32];
        f32::combine(ReduceOp::Prod, &mut a, &[0.5]);
        assert_eq!(a, [1.5]);
    }

    /// An element type implemented the way a downstream crate does it
    /// (the C library's long double and complex types, #84): only `sum`.
    #[derive(Clone, Copy, Default)]
    struct SumOnly(u32);

    // SAFETY: a `u32` newtype: no padding, every bit pattern valid.
    unsafe impl ReduceElement for SumOnly {
        fn supports(op: ReduceOp) -> bool {
            op == ReduceOp::Sum
        }
        fn combine(_: ReduceOp, acc: &mut [Self], other: &[Self]) {
            acc.iter_mut()
                .zip(other)
                .for_each(|(a, b)| a.0 = a.0.wrapping_add(b.0));
        }
    }

    #[test]
    fn supported_operations() {
        for op in [ReduceOp::And, ReduceOp::Or, ReduceOp::Xor] {
            assert!(i16::supports(op) && i32::supports(op) && i64::supports(op));
            assert!(!f32::supports(op) && !f64::supports(op));
        }
        for op in [ReduceOp::Max, ReduceOp::Min, ReduceOp::Sum, ReduceOp::Prod] {
            assert!(i64::supports(op) && f32::supports(op) && f64::supports(op));
        }
    }

    #[test]
    fn usage_errors_precede_initialization() {
        // Rejected before the hot snapshot is consulted.
        assert!(matches!(
            reduce::<f64>(ReduceOp::Xor, 0, None, 1, 0, 0, 1),
            Err(Error::Usage(_))
        ));
        // An operation a downstream element type does not support.
        assert!(matches!(
            reduce::<SumOnly>(ReduceOp::Max, 0, None, 1, 0, 0, 1),
            Err(Error::Usage(_))
        ));
        assert!(matches!(
            reduce::<SumOnly>(ReduceOp::Sum, 0, None, 1, 0, 0, 1),
            Err(Error::NotInitialized)
        ));
        assert!(matches!(
            reduce(ReduceOp::Sum, 0, Some(&[1i32, 2][..]), 3, 0, 0, 1),
            Err(Error::Usage(_))
        ));
        assert!(matches!(
            reduce::<i32>(ReduceOp::Sum, 0, None, 1, 0, 0, 1),
            Err(Error::NotInitialized)
        ));
    }

    // ── DVM tests: run ONE per prterun invocation, e.g.
    // `prterun -np 3 <lib test binary> --ignored --exact --nocapture
    //  reduction::tests::dvm_reduce_core_matrix` ──

    /// Symmetric allocation of `bytes`; returns the heap offset and this
    /// PE's local pointer. Every PE calls it in the same sequence.
    fn dvm_alloc(bytes: usize) -> (usize, *mut u8) {
        let ptr = crate::symheap::malloc(bytes).expect("symmetric allocation");
        let offset = ptr
            .offset_from(crate::symheap::heap_base().unwrap())
            .expect("offset");
        let local = crate::symheap::malloc_local_ptr(ptr).expect("local pointer");
        (offset, local)
    }

    /// Volatile reads of `n` `i64`s at `local` (written by peers' RMA).
    fn dvm_read_i64(local: *const u8, n: usize) -> Vec<i64> {
        // SAFETY: callers read inside their own allocation.
        (0..n)
            .map(|k| unsafe { local.cast::<i64>().add(k).read_volatile() })
            .collect()
    }

    /// The serial reference: `op` over the members' values in the
    /// documented tree order.
    fn reference(op: ReduceOp, values: &[i64]) -> i64 {
        fn fold(op: ReduceOp, values: &[i64], i: usize) -> i64 {
            let mut acc = [values[i]];
            for child in tree_children(i, values.len()) {
                i64::combine(op, &mut acc, &[fold(op, values, child)]);
            }
            acc[0]
        }
        fold(op, values, 0)
    }

    /// The core engine on every set of the #80 matrix plus each PE's own
    /// size-1 set, every op, `i64`, `nreduce` in {0, 1, one exact chunk,
    /// several chunks plus a partial one}, out of place and in place,
    /// back-to-back with no barrier between calls (each into its own
    /// region): every member checks every element of its `dest` against
    /// the serial reference right after the call returns, and the guard
    /// element past `nreduce` keeps its sentinel. Then the usage errors.
    /// The C example `reductions.c` covers every exported type.
    ///
    /// What it does NOT prove: anything past np4 or interleavings the
    /// scheduler did not produce; on Beast's UCX sm a put is complete at
    /// the target inside the call, so a missing fence before a signal is
    /// not observable here.
    #[test]
    #[ignore = "requires a PMIx DVM (np2/np3/np4)"]
    fn dvm_reduce_core_matrix() {
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().unwrap() as usize;
        let n = crate::init::n_pes().unwrap();
        let mut sets: Vec<(usize, u32, usize)> = [
            (0, 0, n),
            (1, 0, n.saturating_sub(1)),
            (0, 1, n.div_ceil(2)),
            (1, 1, n / 2),
            (0, 0, 2),
            (1, 0, 2),
            (0, 2, n.div_ceil(4)),
        ]
        .into_iter()
        .filter(|&(start, log, size)| ActiveSet::new(start, log, size, n).is_ok())
        .collect();
        sets.push((me, 0, 1));
        let ops = [
            ReduceOp::And,
            ReduceOp::Or,
            ReduceOp::Xor,
            ReduceOp::Max,
            ReduceOp::Min,
            ReduceOp::Sum,
            ReduceOp::Prod,
        ];
        let per_chunk = REDUCE_SLOT_BYTES / 8;
        let counts = [0usize, 1, per_chunk, 3 * per_chunk + 5];
        let largest = counts[3] + 1;
        const SENTINEL: i64 = 0x5EE5_5EE5_5EE5_5EE5;
        let calls = sets.len() * ops.len() * counts.len() * 2;
        let (dests, dests_local) = dvm_alloc(calls * largest * 8);
        let value = |pe: usize, step: usize, k: usize| -> i64 {
            let x = (pe as i64 + 1) * 0x9E37_79B9 + (step as i64) * 131 + k as i64;
            x ^ ((k as i64 % 7) << 40)
        };
        let mut checked = 0usize;
        for iteration in 0..3 {
            for call in 0..calls * largest {
                // SAFETY: inside the allocation, between barriers.
                unsafe { dests_local.cast::<i64>().add(call).write_volatile(SENTINEL) };
            }
            crate::barrier::barrier_all().unwrap();
            let mut call = 0;
            for &(start, log, size) in &sets {
                let set = ActiveSet::new(start, log, size, n).unwrap();
                for &op in &ops {
                    for &count in &counts {
                        for in_place in [false, true] {
                            let region = call * largest;
                            call += 1;
                            let Some(_) = set.index_of(me) else { continue };
                            let step = iteration * calls + call;
                            let mine: Vec<i64> = (0..count).map(|k| value(me, step, k)).collect();
                            let dest = dests + region * 8;
                            // SAFETY: inside this PE's allocation.
                            let local = unsafe { dests_local.add(region * 8) };
                            if in_place {
                                for (k, v) in mine.iter().enumerate() {
                                    // SAFETY: this PE's own region, written
                                    // before the call that reads it.
                                    unsafe { local.cast::<i64>().add(k).write_volatile(*v) };
                                }
                                reduce::<i64>(op, dest, None, count, start, log, size)
                            } else {
                                reduce(op, dest, Some(&mine), count, start, log, size)
                            }
                            .expect("reduce");
                            let observed = dvm_read_i64(local, count + 1);
                            let mismatches = (0..count)
                                .filter(|&k| {
                                    let values: Vec<i64> =
                                        (0..size).map(|m| value(set.member(m), step, k)).collect();
                                    observed[k] != reference(op, &values)
                                })
                                .count();
                            assert_eq!(
                                mismatches, 0,
                                "PE {me} set ({start},{log},{size}) {op:?} n={count} in_place={in_place}"
                            );
                            assert_eq!(observed[count], SENTINEL, "guard");
                            checked += 1;
                        }
                    }
                }
            }
            crate::barrier::barrier_all().unwrap();
        }
        // Usage errors, raised before anything is posted.
        assert!(matches!(
            reduce::<i64>(ReduceOp::Sum, dests, None, 1, 0, 0, n + 1),
            Err(Error::Usage(_))
        ));
        // SAFETY: the first two elements of this PE's dest allocation,
        // only read, to build an overlapping source.
        let overlapping = unsafe { std::slice::from_raw_parts(dests_local.cast::<i64>(), 2) };
        assert!(matches!(
            reduce(ReduceOp::Sum, dests + 8, Some(overlapping), 2, me, 0, 1),
            Err(Error::Usage(_))
        ));
        eprintln!("PE {me}/{n}: {checked} checked reductions");
        crate::barrier::barrier_all().unwrap();
        crate::init::finalize().expect("PMIx finalize");
    }

    /// Latency (not an assertion test; run with `--nocapture`): an `f64`
    /// sum over the whole job at `nreduce` 1, one chunk and 256 chunks,
    /// `barrier_all` between calls (included in the number). Shared-host
    /// numbers are indicative only.
    #[test]
    #[ignore = "requires a PMIx DVM; run with --nocapture"]
    fn dvm_reduce_latency() {
        use std::time::Instant;
        crate::init::init().expect("PMIx init");
        let me = crate::init::my_pe().unwrap();
        let n = crate::init::n_pes().unwrap();
        let per_chunk = REDUCE_SLOT_BYTES / 8;
        for count in [1usize, per_chunk, 256 * per_chunk] {
            let (dest, _) = dvm_alloc(count * 8);
            let source = vec![1.0f64; count];
            let calls = if count > per_chunk { 20 } else { 1000 };
            let mut rounds = Vec::new();
            for _ in 0..5 {
                crate::barrier::barrier_all().unwrap();
                let start = Instant::now();
                for _ in 0..calls {
                    reduce(ReduceOp::Sum, dest, Some(&source), count, 0, 0, n).unwrap();
                    crate::barrier::barrier_all().unwrap();
                }
                rounds.push(start.elapsed().as_nanos() as f64 / calls as f64 / 1_000.0);
            }
            rounds.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if me == 0 {
                println!(
                    "np{n} f64 sum nreduce={count} ({} B): median {:.2} us/call over 5 rounds \
                     (barrier_all per call included) {rounds:.2?}",
                    count * 8,
                    rounds[2]
                );
            }
        }
        crate::barrier::barrier_all().unwrap();
        crate::init::finalize().expect("PMIx finalize");
    }
}
