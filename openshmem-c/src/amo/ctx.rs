//! Context AMOs (OpenSHMEM 1.4, slice 20 of #126, #147): the
//! `shmem_ctx_<TYPENAME>_atomic_<OP>` form of every non-ctx 1.4 AMO the
//! parent module exports. 144 routines: Table stdamotypes (12 types) ×
//! `compare_swap`, `fetch_add`, `fetch_inc`, `add`, `inc`; Table
//! extamotypes (14 types) × `fetch`, `set`, `swap`; Table bitamotypes
//! (7 types) × `and`, `or`, `xor`, `fetch_and`, `fetch_or`, `fetch_xor`.
//! The C11 context-arity generics (`shmem_atomic_fetch_add(ctx, dest,
//! value, pe)`, ...) are `_Generic` macros in the generated `shmem.h` that
//! select these symbols.
//!
//! ## Generated from the parent's tables
//!
//! Nothing here lists a type. The parent's `stdamo_types`, `extamo_types`
//! and `bitamo_types` are each the ONE row list of their table, and the
//! non-ctx names are expanded from them too. One generator per table here
//! turns each row into a module named after the TYPENAME column
//! (`standard::uint64`, `bitwise::int32`, ...) whose functions are
//! exported under `shmem_ctx_` + TYPENAME + `_atomic_` + op ([`ctx_name`]).
//! Unit tests require the exported names and their rendered C prototypes
//! to be exactly the 144 context AMO functions of `spec/shmem14-api.json`;
//! `tools/symbol_audit.py` checks the library's real exports.
//!
//! ## Semantics
//!
//! main_spec.tex §Communication Management Routines: "All OpenSHMEM RMA,
//! AMO, and memory ordering routines are performed on a communication
//! context. The communication context defines an independent ordering and
//! completion environment". atomics_intro.tex: the fetching routines
//! "return after the data has been fetched from the target PE and
//! delivered to the calling PE"; a non-fetching routine "may return before
//! the operation executes on the target PE", and quiet or a barrier forces
//! its completion. shmem_quiet.tex: `shmem_ctx_quiet` "ensures completion
//! of Put, AMO, memory store, and nonblocking Put and Get routines on
//! symmetric data objects issued by the calling PE on the given context".
//!
//! Each routine decodes `ctx` with [`crate::ctx::ctx_handle`] (arithmetic,
//! no lock; the core then resolves the handle with one `Acquire` load),
//! validates `pe` and `dest` exactly as its non-ctx twin
//! (`super::amo_target`: PE sign, natural alignment, symmetry), and calls
//! the core's context entry (`shmem::rma::ctx_atomic_*`):
//!
//! - `SHMEM_CTX_DEFAULT` takes the no-ctx path: the same transport call as
//!   the non-ctx routine, completed by `shmem_quiet` / the barriers.
//! - A created context runs the operation on that context's own worker
//!   (UCX) or endpoint (libfabric), connected on first touch to the target
//!   PE's default worker or endpoint. Every AMO goes through the transport,
//!   self-targeted ones included (decision #72; `amo_guard` scans this
//!   file).
//! - Fetching routines (`fetch`, `compare_swap`, `swap`, `fetch_inc`,
//!   `fetch_add`, `fetch_and`, `fetch_or`, `fetch_xor`) are complete when
//!   they return.
//! - Non-fetching `add`, `inc`, `and`, `or`, `xor` are complete at the next
//!   `shmem_ctx_quiet(ctx)` (or `shmem_ctx_destroy(ctx)`, which quiets
//!   first). `shmem_quiet`, `shmem_barrier` and `shmem_barrier_all` act on
//!   the default context only and do not complete them (design.md §2;
//!   `tests-c/ctx_amo.c` shows it on `UCX_TLS=tcp,self` and `tcp;ofi_rxm`).
//!   UCX: the context does not call `ucp_atomic_post`; it posts the
//!   request-based AMO and waits for the request's LOCAL completion in the
//!   call, driving its own worker plus one default-worker round per wait
//!   round (#170). Over tcp that is the send, not the target's update.
//!   libfabric: the NULL-context `fi_atomic` the default context also uses,
//!   counted on the context's own endpoint.
//! - `set` is the strict swap with the old value discarded, as for the
//!   non-ctx `set`: complete when it returns.
//!
//! ## Errors
//!
//! As the non-ctx routines for `pe` and `dest`, and as `shmem_ctx_quiet`
//! for the handle: a value that is neither `SHMEM_CTX_DEFAULT` nor shaped
//! like a `shmem_ctx_create` result, a destroyed context, and a PRIVATE
//! context used from a thread other than its creator are fatal usage
//! errors (`openshmem: <routine>: usage error: ...`, then the job ends).

use std::ffi::{c_double, c_float, c_int, c_long, c_longlong, c_uint, c_ulong, c_ulonglong};

use shmem::addr::SymAddr;
use shmem::ctx::CtxHandle;
use shmem::rma::AtomicValue;

use super::{Word, amo_target};
use crate::check;
use crate::ctx::{ShmemCtx, ctx_handle};

/// `"shmem_ctx_" TYPENAME "_atomic_" op`: the exported name, the routine
/// name in a usage error, and the unit tests' list are all this one
/// expression.
macro_rules! ctx_name {
    ($tn:ident, $op:literal) => {
        concat!("shmem_ctx_", stringify!($tn), "_atomic_", $op)
    };
}

/// Decode `ctx` (a malformed token terminates the job), then validate `pe`
/// and resolve `dest` the way the non-ctx routines do.
#[inline]
fn ctx_target<T>(
    routine: &str,
    ctx: ShmemCtx,
    dest: *const T,
    pe: c_int,
) -> (CtxHandle, usize, SymAddr) {
    let handle = ctx_handle(routine, ctx);
    let (pe, target) = amo_target(routine, dest, pe);
    (handle, pe, target)
}

/// One Table stdamotypes row (the parent's `stdamo_types`): a module named
/// after the TYPENAME with the five standard context routines. The non-ctx
/// names in the row are not used here.
macro_rules! standard_ctx {
    ($ctype:ty, $cname:literal, $tn:ident, $cswap:ident, $fadd:ident, $finc:ident, $add:ident, $inc:ident) => {
        #[doc = concat!("Table stdamotypes, `", $cname, "`: context forms of `", stringify!($cswap),
                        "` and the rest of its row.")]
        pub mod $tn {
            use super::*;

            /// The names this module exports, in table order.
            #[cfg(test)]
            pub(crate) const NAMES: [&str; 5] = [
                ctx_name!($tn, "compare_swap"),
                ctx_name!($tn, "fetch_add"),
                ctx_name!($tn, "fetch_inc"),
                ctx_name!($tn, "add"),
                ctx_name!($tn, "inc"),
            ];

            #[doc = concat!("`", $cname, " ", ctx_name!($tn, "compare_swap"), "(shmem_ctx_t ctx, ", $cname,
                            " *dest, ", $cname, " cond, ", $cname, " value, int pe)`.")]
            ///
            /// Fetching: replaces `dest` on `pe` with `value` when it equals
            /// `cond`, returns the prior contents; complete on return.
            #[unsafe(export_name = ctx_name!($tn, "compare_swap"))]
            pub extern "C" fn atomic_compare_swap(
                ctx: ShmemCtx,
                dest: *mut $ctype,
                cond: $ctype,
                value: $ctype,
                pe: c_int,
            ) -> $ctype {
                const ROUTINE: &str = ctx_name!($tn, "compare_swap");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                <$ctype>::from_core(check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_fcswap(ctx, pe, target, cond.into_core(), value.into_core()),
                ))
            }

            #[doc = concat!("`", $cname, " ", ctx_name!($tn, "fetch_add"), "(shmem_ctx_t ctx, ", $cname,
                            " *dest, ", $cname, " value, int pe)`.")]
            ///
            /// Fetching add; returns the prior contents, complete on return.
            #[unsafe(export_name = ctx_name!($tn, "fetch_add"))]
            pub extern "C" fn atomic_fetch_add(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) -> $ctype {
                const ROUTINE: &str = ctx_name!($tn, "fetch_add");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                <$ctype>::from_core(check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_fadd(ctx, pe, target, value.into_core()),
                ))
            }

            #[doc = concat!("`", $cname, " ", ctx_name!($tn, "fetch_inc"), "(shmem_ctx_t ctx, ", $cname,
                            " *dest, int pe)`.")]
            ///
            /// Fetching increment (a fetch-add of 1); complete on return.
            #[unsafe(export_name = ctx_name!($tn, "fetch_inc"))]
            pub extern "C" fn atomic_fetch_inc(ctx: ShmemCtx, dest: *mut $ctype, pe: c_int) -> $ctype {
                const ROUTINE: &str = ctx_name!($tn, "fetch_inc");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                <$ctype>::from_core(check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_fadd(ctx, pe, target, (1 as $ctype).into_core()),
                ))
            }

            #[doc = concat!("`void ", ctx_name!($tn, "add"), "(shmem_ctx_t ctx, ", $cname, " *dest, ",
                            $cname, " value, int pe)`.")]
            ///
            /// Non-fetching add: complete at `shmem_ctx_quiet(ctx)`, not at
            /// `shmem_quiet` or a barrier (unless `ctx` is the default).
            #[unsafe(export_name = ctx_name!($tn, "add"))]
            pub extern "C" fn atomic_add(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) {
                const ROUTINE: &str = ctx_name!($tn, "add");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_add_post(ctx, pe, target, value.into_core()),
                );
            }

            #[doc = concat!("`void ", ctx_name!($tn, "inc"), "(shmem_ctx_t ctx, ", $cname, " *dest, int pe)`.")]
            ///
            /// Non-fetching increment (an add of 1); completion as `add`.
            #[unsafe(export_name = ctx_name!($tn, "inc"))]
            pub extern "C" fn atomic_inc(ctx: ShmemCtx, dest: *mut $ctype, pe: c_int) {
                const ROUTINE: &str = ctx_name!($tn, "inc");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_add_post(ctx, pe, target, (1 as $ctype).into_core()),
                );
            }
        }
    };
}

/// One Table extamotypes row (the parent's `extamo_types`): `fetch`,
/// `set`, `swap`. `float` / `double` travel as their bit patterns, as in
/// the non-ctx routines (`super::Word`).
macro_rules! extended_ctx {
    ($ctype:ty, $cname:literal, $tn:ident, $swap:ident, $fetch:ident, $set:ident) => {
        #[doc = concat!("Table extamotypes, `", $cname, "`: context forms of `", stringify!($swap),
                        "` and the rest of its row.")]
        pub mod $tn {
            use super::*;

            /// The names this module exports, in table order.
            #[cfg(test)]
            pub(crate) const NAMES: [&str; 3] =
                [ctx_name!($tn, "swap"), ctx_name!($tn, "fetch"), ctx_name!($tn, "set")];

            #[doc = concat!("`", $cname, " ", ctx_name!($tn, "swap"), "(shmem_ctx_t ctx, ", $cname,
                            " *dest, ", $cname, " value, int pe)`.")]
            ///
            /// Fetching swap; returns the prior contents, complete on return.
            #[unsafe(export_name = ctx_name!($tn, "swap"))]
            pub extern "C" fn atomic_swap(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) -> $ctype {
                const ROUTINE: &str = ctx_name!($tn, "swap");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                <$ctype>::from_core(check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_fswap(ctx, pe, target, value.into_core()),
                ))
            }

            #[doc = concat!("`", $cname, " ", ctx_name!($tn, "fetch"), "(shmem_ctx_t ctx, const ", $cname,
                            " *source, int pe)`.")]
            ///
            /// Atomic fetch: a fetch-add of 0 (see the parent module for
            /// why), complete on return.
            #[unsafe(export_name = ctx_name!($tn, "fetch"))]
            pub extern "C" fn atomic_fetch(ctx: ShmemCtx, source: *const $ctype, pe: c_int) -> $ctype {
                const ROUTINE: &str = ctx_name!($tn, "fetch");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, source, pe);
                let zero = <<$ctype as Word>::Core as AtomicValue>::from_bits(0);
                <$ctype>::from_core(check(ROUTINE, shmem::rma::ctx_atomic_fadd(ctx, pe, target, zero)))
            }

            #[doc = concat!("`void ", ctx_name!($tn, "set"), "(shmem_ctx_t ctx, ", $cname, " *dest, ",
                            $cname, " value, int pe)`.")]
            ///
            /// Atomic set: the strict swap with the old value discarded (as
            /// the non-ctx `set`), complete on return.
            #[unsafe(export_name = ctx_name!($tn, "set"))]
            pub extern "C" fn atomic_set(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) {
                const ROUTINE: &str = ctx_name!($tn, "set");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_swap_post(ctx, pe, target, value.into_core()),
                );
            }
        }
    };
}

/// One Table bitamotypes row (the parent's `bitamo_types`): non-fetching
/// `and`, `or`, `xor` (complete at the context's quiet) and the fetching
/// `fetch_and`, `fetch_or`, `fetch_xor` (complete on return).
macro_rules! bitwise_ctx {
    ($ctype:ty, $cname:literal, $tn:ident, $and:ident, $or:ident, $xor:ident, $fand:ident, $for_:ident, $fxor:ident) => {
        #[doc = concat!("Table bitamotypes, `", $cname, "`: context forms of `", stringify!($and),
                        "` and the rest of its row.")]
        pub mod $tn {
            use super::*;

            /// The names this module exports, in table order.
            #[cfg(test)]
            pub(crate) const NAMES: [&str; 6] = [
                ctx_name!($tn, "and"),
                ctx_name!($tn, "or"),
                ctx_name!($tn, "xor"),
                ctx_name!($tn, "fetch_and"),
                ctx_name!($tn, "fetch_or"),
                ctx_name!($tn, "fetch_xor"),
            ];

            #[doc = concat!("`void ", ctx_name!($tn, "and"), "(shmem_ctx_t ctx, ", $cname, " *dest, ",
                            $cname, " value, int pe)`.")]
            ///
            /// Non-fetching bitwise AND: complete at `shmem_ctx_quiet(ctx)`.
            #[unsafe(export_name = ctx_name!($tn, "and"))]
            pub extern "C" fn atomic_and(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) {
                const ROUTINE: &str = ctx_name!($tn, "and");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_and_post(ctx, pe, target, value.into_core()),
                );
            }

            #[doc = concat!("`void ", ctx_name!($tn, "or"), "(shmem_ctx_t ctx, ", $cname, " *dest, ",
                            $cname, " value, int pe)`.")]
            ///
            /// Non-fetching bitwise OR: complete at `shmem_ctx_quiet(ctx)`.
            #[unsafe(export_name = ctx_name!($tn, "or"))]
            pub extern "C" fn atomic_or(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) {
                const ROUTINE: &str = ctx_name!($tn, "or");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_or_post(ctx, pe, target, value.into_core()),
                );
            }

            #[doc = concat!("`void ", ctx_name!($tn, "xor"), "(shmem_ctx_t ctx, ", $cname, " *dest, ",
                            $cname, " value, int pe)`.")]
            ///
            /// Non-fetching bitwise XOR: complete at `shmem_ctx_quiet(ctx)`.
            #[unsafe(export_name = ctx_name!($tn, "xor"))]
            pub extern "C" fn atomic_xor(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) {
                const ROUTINE: &str = ctx_name!($tn, "xor");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_xor_post(ctx, pe, target, value.into_core()),
                );
            }

            #[doc = concat!("`", $cname, " ", ctx_name!($tn, "fetch_and"), "(shmem_ctx_t ctx, ", $cname,
                            " *dest, ", $cname, " value, int pe)`.")]
            ///
            /// Fetching bitwise AND; returns the value before the operation.
            #[unsafe(export_name = ctx_name!($tn, "fetch_and"))]
            pub extern "C" fn atomic_fetch_and(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) -> $ctype {
                const ROUTINE: &str = ctx_name!($tn, "fetch_and");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                <$ctype>::from_core(check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_fand(ctx, pe, target, value.into_core()),
                ))
            }

            #[doc = concat!("`", $cname, " ", ctx_name!($tn, "fetch_or"), "(shmem_ctx_t ctx, ", $cname,
                            " *dest, ", $cname, " value, int pe)`.")]
            ///
            /// Fetching bitwise OR; returns the value before the operation.
            #[unsafe(export_name = ctx_name!($tn, "fetch_or"))]
            pub extern "C" fn atomic_fetch_or(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) -> $ctype {
                const ROUTINE: &str = ctx_name!($tn, "fetch_or");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                <$ctype>::from_core(check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_for(ctx, pe, target, value.into_core()),
                ))
            }

            #[doc = concat!("`", $cname, " ", ctx_name!($tn, "fetch_xor"), "(shmem_ctx_t ctx, ", $cname,
                            " *dest, ", $cname, " value, int pe)`.")]
            ///
            /// Fetching bitwise XOR; returns the value before the operation.
            #[unsafe(export_name = ctx_name!($tn, "fetch_xor"))]
            pub extern "C" fn atomic_fetch_xor(ctx: ShmemCtx, dest: *mut $ctype, value: $ctype, pe: c_int) -> $ctype {
                const ROUTINE: &str = ctx_name!($tn, "fetch_xor");
                let (ctx, pe, target) = ctx_target(ROUTINE, ctx, dest.cast_const(), pe);
                <$ctype>::from_core(check(
                    ROUTINE,
                    shmem::rma::ctx_atomic_fxor(ctx, pe, target, value.into_core()),
                ))
            }
        }
    };
}

/// Table stdamotypes: 12 modules × 5 routines.
pub mod standard {
    use super::*;
    stdamo_types!(standard_ctx);
}

/// Table extamotypes: 14 modules × 3 routines.
pub mod extended {
    use super::*;
    extamo_types!(extended_ctx);
}

/// Table bitamotypes: 7 modules × 6 routines.
pub mod bitwise {
    use super::*;
    bitamo_types!(bitwise_ctx);
}

#[cfg(test)]
mod tests {
    /// Every exported name, table by table, as the generators spell them.
    fn exported() -> Vec<&'static str> {
        let mut names: Vec<&'static str> = Vec::new();
        macro_rules! std_row {
            ($ctype:ty, $cname:literal, $tn:ident, $($rest:ident),+) => {
                names.extend(super::standard::$tn::NAMES);
            };
        }
        macro_rules! ext_row {
            ($ctype:ty, $cname:literal, $tn:ident, $($rest:ident),+) => {
                names.extend(super::extended::$tn::NAMES);
            };
        }
        macro_rules! bit_row {
            ($ctype:ty, $cname:literal, $tn:ident, $($rest:ident),+) => {
                names.extend(super::bitwise::$tn::NAMES);
            };
        }
        stdamo_types!(std_row);
        extamo_types!(ext_row);
        bitamo_types!(bit_row);
        names
    }

    /// `(C type, TYPENAME)` per row of each table, in table order.
    fn rows() -> [Vec<(&'static str, &'static str)>; 3] {
        let mut tables: [Vec<(&'static str, &'static str)>; 3] = Default::default();
        macro_rules! row {
            ($index:literal; $ctype:ty, $cname:literal, $tn:ident, $($rest:ident),+) => {
                tables[$index].push(($cname, stringify!($tn)));
            };
        }
        macro_rules! std_row {
            ($($row:tt)*) => { row!(0; $($row)*) };
        }
        macro_rules! ext_row {
            ($($row:tt)*) => { row!(1; $($row)*) };
        }
        macro_rules! bit_row {
            ($($row:tt)*) => { row!(2; $($row)*) };
        }
        stdamo_types!(std_row);
        extamo_types!(ext_row);
        bitamo_types!(bit_row);
        tables
    }

    /// The inventory's `(name, prototype)` pairs for every context AMO
    /// (`spec/shmem14-api.json`, written by `tools/extract_spec.py`).
    fn inventory() -> Vec<(String, String)> {
        let json = include_str!("../../spec/shmem14-api.json");
        let functions = json
            .split("\"functions\":")
            .nth(1)
            .and_then(|rest| rest.split("\"generics\":").next())
            .expect("inventory has a functions section");
        let value = |line: &str, key: &str| {
            line.trim()
                .strip_prefix(&format!("\"{key}\": \""))
                .map(|rest| rest.trim_end_matches(',').trim_end_matches('"').to_owned())
        };
        let mut out = Vec::new();
        let (mut name, mut prototype) = (None, None);
        for line in functions.lines() {
            if let Some(v) = value(line, "name") {
                name = Some(v);
            } else if let Some(v) = value(line, "prototype") {
                prototype = Some(v);
            } else if value(line, "source").is_some() {
                let (name, prototype) = (name.take().unwrap(), prototype.take().unwrap());
                if name.starts_with("shmem_ctx_") && name.contains("_atomic_") {
                    out.push((name, prototype));
                }
            }
        }
        out.sort();
        out
    }

    /// The C prototype of every routine this module exports, rendered from
    /// the table rows and each op's synopsis shape (the `Csynopsis` lines
    /// of the `shmem_atomic_*.tex` pages).
    fn rendered() -> Vec<(String, String)> {
        let [standard, extended, bitwise] = rows();
        let mut out = Vec::new();
        let mut push = |tn: &str, op: &str, ret: &str, args: String| {
            let name = format!("shmem_ctx_{tn}_atomic_{op}");
            let proto = format!("{ret} {name}(shmem_ctx_t ctx, {args}int pe);");
            out.push((name, proto));
        };
        for (t, tn) in standard {
            push(
                tn,
                "compare_swap",
                t,
                format!("{t} *dest, {t} cond, {t} value, "),
            );
            push(tn, "fetch_add", t, format!("{t} *dest, {t} value, "));
            push(tn, "fetch_inc", t, format!("{t} *dest, "));
            push(tn, "add", "void", format!("{t} *dest, {t} value, "));
            push(tn, "inc", "void", format!("{t} *dest, "));
        }
        for (t, tn) in extended {
            push(tn, "swap", t, format!("{t} *dest, {t} value, "));
            push(tn, "fetch", t, format!("const {t} *source, "));
            push(tn, "set", "void", format!("{t} *dest, {t} value, "));
        }
        for (t, tn) in bitwise {
            for op in ["and", "or", "xor"] {
                push(tn, op, "void", format!("{t} *dest, {t} value, "));
            }
            for op in ["fetch_and", "fetch_or", "fetch_xor"] {
                push(tn, op, t, format!("{t} *dest, {t} value, "));
            }
        }
        out.sort();
        out
    }

    #[test]
    fn exports_are_the_spec_inventory() {
        let inventory = inventory();
        // 12 × 5 + 14 × 3 + 7 × 6.
        assert_eq!(inventory.len(), 144, "inventory context AMO family size");
        assert_eq!(rendered(), inventory);
        let mut names: Vec<String> = exported().into_iter().map(str::to_owned).collect();
        names.sort();
        let want: Vec<String> = inventory.into_iter().map(|(name, _)| name).collect();
        assert_eq!(names, want, "generated export names");
    }

    #[test]
    fn rows_follow_the_tables() {
        let [standard, extended, bitwise] = rows();
        assert_eq!(standard.len(), 12);
        assert_eq!(extended.len(), 14);
        assert_eq!(bitwise.len(), 7);
        // Table extamotypes is float, double, then Table stdamotypes.
        assert_eq!(&extended[..2], &[("float", "float"), ("double", "double")]);
        assert_eq!(&extended[2..], &standard[..]);
    }

    /// `tests-c/ctx_amo.c` lists the three tables in order and calls every
    /// context AMO, so the C coverage cannot silently drop a row or an op.
    #[test]
    fn c_test_covers_every_row_and_op() {
        let src = include_str!("../../tests-c/ctx_amo.c");
        let table = |marker: &str| -> Vec<String> {
            let start = src
                .find(&format!("#define {marker}(X)"))
                .unwrap_or_else(|| panic!("ctx_amo.c lost {marker}"));
            src[start..]
                .lines()
                .skip(1)
                .take_while(|line| line.trim_start().starts_with("X("))
                .map(|line| line.trim().trim_end_matches('\\').trim().to_owned())
                .collect()
        };
        let [standard, extended, bitwise] = rows();
        let want = |rows: &[(&str, &str)]| -> Vec<String> {
            rows.iter().map(|(t, tn)| format!("X({t}, {tn})")).collect()
        };
        // STD_TYPES carries a third column: 1 for the signed C types.
        let signed =
            |t: &str| !(t.starts_with("unsigned") || t.starts_with("uint") || t == "size_t");
        let want_std: Vec<String> = standard
            .iter()
            .map(|(t, tn)| format!("X({t}, {tn}, {})", u8::from(signed(t))))
            .collect();
        assert_eq!(table("STD_TYPES"), want_std);
        assert_eq!(table("EXT_ONLY"), want(&extended[..2]));
        assert_eq!(table("BIT_TYPES"), want(&bitwise));
        for op in [
            "compare_swap(",
            "fetch_add(",
            "fetch_inc(",
            "add(",
            "inc(",
            "fetch(",
            "set(",
            "swap(",
            "and(",
            "or(",
            "xor(",
            "fetch_and(",
            "fetch_or(",
            "fetch_xor(",
        ] {
            assert!(
                src.contains(&format!("shmem_ctx_##NAME##_atomic_{op}")),
                "ctx_amo.c dropped {op}"
            );
        }
    }
}
