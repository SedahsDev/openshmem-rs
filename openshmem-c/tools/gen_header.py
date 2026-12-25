#!/usr/bin/env python3
"""Generate include/shmem.h from the header surface (tools/inventory.py).

Usage:
    tools/gen_header.py            # rewrite include/shmem.h in place
    tools/gen_header.py --check    # exit 1 if include/shmem.h is stale

The header declares the WHOLE v1.4 C API (every prototype the spec lists,
spec/shmem14-api.json), not only what libopenshmem implements yet: the
header is the specification surface, and tools/symbol_audit.py is what
reports which declared routines the library actually exports. Calling a
not-yet-implemented routine is a link error, never a silent stub. The
version macros are 1/4 since the 1.4 claim (#149, decision D6), and
lib.rs's shmem_info_get_version returns the same pair.

Per the spec (Language Bindings and Conformance) shmem.h carries only the
interfaces and constant names the specification defines; implementation
extensions live in shmemx.h. The non-spec identifiers it leaves defined
are reviewed one by one in tools/header_namespace.py:

  * the include guard OPENSHMEM_RS_SHMEM_H;
  * SHMEM_DEPRECATED, the attribute every deprecated routine is declared
    with (decision D3), and SHMEM_NO_DEPRECATION_WARNINGS, the opt-out a
    program defines before the include (shmem.h only tests it);
  * in C11 and later only, _OSHRS_C11_FIRST, which picks the first
    argument out of a variadic list. The context overloads of the C11
    generics need it: `shmem_g(ctx, source, pe)` and `shmem_g(source, pe)`
    share one macro, and C11 6.10.3p4 forbids an empty `...`, so the macro
    cannot name its second argument itself.

The complex-type helpers (`_OSHRS_COMPLEXF`/`_OSHRS_COMPLEXD`) are
`#undef`'d right after the prototypes that use them. tools/header_matrix.py
compiles the header under every supported language mode.

<complex.h> is NOT included: it would define `complex` and `I` in every
including translation unit, and shmem.h may only add spec names. C99 and
later spell the complex reduction types `float _Complex` / `double
_Complex` (the v1.4 prototypes' own spelling) without it; a program that
wants the `complex` spelling includes <complex.h> itself (the types are
identical). C++ maps the types to `std::complex<float>` /
`std::complex<double>` via <complex>, whose names live in namespace std.

<stdint.h> IS included (project decision, 2026-12-02): the spec's own
example programs (alltoall, alltoalls) use int64_t with only <shmem.h>
included. The names it adds are C-standard library names, not OpenSHMEM
names; tools/header_namespace.py treats <stdint.h> as part of the baseline.

C11 selection tables: the spec's type tables list the <stdint.h>
exact-width types, size_t and ptrdiff_t next to the standard integer types,
but those are typedefs of standard integer types, and `_Generic` rejects
two associations with compatible types. c11_types() therefore leaves a
typedef out of a table that already lists every standard type it can be
on the LP64, ILP32 and LLP64 data models (the typedef's calls then select
the standard type's routine, which has the same width and signedness), and
keeps it when the table lists none of them (`int32_t` / `int64_t` in the
bitwise tables). tools/header_matrix.py calls every generic with every
type of the spec's table, typedefs included, under -Werror.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # importing inventory must not leave tools/__pycache__
import inventory  # noqa: E402

OUT = os.path.join(ROOT, "include", "shmem.h")

# Implementation-defined constant values. pSync/pWrk are accepted by the
# collectives but not required by them (the engine keeps internal sync
# state, #56), so these sizes only have to be valid positive lengths; they
# are generous so a future opportunistic use of pSync stays ABI-compatible
# with binaries compiled against this header. SHMEM_SYNC_SIZE (1.4) is
# "usable with any collective", so it is the same 16.
LIBRARY_CONSTANTS = [
    ("SHMEM_MAJOR_VERSION", "1"),
    ("SHMEM_MINOR_VERSION", "4"),
    ("SHMEM_MAX_NAME_LEN", "256"),
    ("SHMEM_VENDOR_STRING", '"openshmem-rs"'),
    ("SHMEM_SYNC_VALUE", "0L"),
    ("SHMEM_SYNC_SIZE", "16"),
    ("SHMEM_BARRIER_SYNC_SIZE", "16"),
    ("SHMEM_BCAST_SYNC_SIZE", "16"),
    ("SHMEM_COLLECT_SYNC_SIZE", "16"),
    ("SHMEM_REDUCE_SYNC_SIZE", "16"),
    ("SHMEM_ALLTOALL_SYNC_SIZE", "16"),
    ("SHMEM_ALLTOALLS_SYNC_SIZE", "16"),
    ("SHMEM_REDUCE_MIN_WRKDATA_SIZE", "16"),
]
# Thread levels: 1.4 assigns no values; 0..3 is the order 1.6 requires.
THREAD_LEVELS = [
    ("SHMEM_THREAD_SINGLE", "0"),
    ("SHMEM_THREAD_FUNNELED", "1"),
    ("SHMEM_THREAD_SERIALIZED", "2"),
    ("SHMEM_THREAD_MULTIPLE", "3"),
]
# Context options are combined with `|` (shmem_ctx_create takes a long).
CTX_OPTIONS = [
    ("SHMEM_CTX_SERIALIZED", "1L"),
    ("SHMEM_CTX_PRIVATE", "2L"),
    ("SHMEM_CTX_NOSTORE", "4L"),
]
CONSTANTS = LIBRARY_CONSTANTS + THREAD_LEVELS + CTX_OPTIONS
CMP = ["SHMEM_CMP_EQ", "SHMEM_CMP_NE", "SHMEM_CMP_GT", "SHMEM_CMP_LE", "SHMEM_CMP_LT", "SHMEM_CMP_GE"]
# Deprecated: the `_SHMEM_*` spellings v1.4 library_constants.tex lists in
# DeprecateBlocks (the pre-1.3 names). Object-like macros cannot carry a
# deprecation attribute, so they stay plain aliases.
DEPRECATED_ALIASES = [
    "SHMEM_MAJOR_VERSION", "SHMEM_MINOR_VERSION", "SHMEM_MAX_NAME_LEN", "SHMEM_VENDOR_STRING",
    "SHMEM_SYNC_VALUE", "SHMEM_BARRIER_SYNC_SIZE", "SHMEM_BCAST_SYNC_SIZE",
    "SHMEM_COLLECT_SYNC_SIZE", "SHMEM_REDUCE_SYNC_SIZE", "SHMEM_REDUCE_MIN_WRKDATA_SIZE",
] + CMP

# Library handles (library_handles.tex) and their C types.
HANDLES = [("SHMEM_CTX_DEFAULT", "shmem_ctx_t")]
# Each handle is also a macro for its value, an integer token cast to the
# handle type: an address constant, so the handle works in a file-scope
# static initializer (library_handles.tex: handles "can be used in
# initialization expressions"; an `extern const` object is not a constant
# expression in C). The exported object holds the same token. The values
# must equal the library's: DEFAULT_TOKEN in openshmem-c/src/ctx.rs, whose
# unit test reads the committed header (#145).
HANDLE_TOKENS = {"SHMEM_CTX_DEFAULT": 1}
HANDLE_MACRO_COMMENT = ("/* The same handles as constant expressions (usable in static initializers);\n"
                        " * each object above holds the same value. */")
CTX_TYPEDEF = "typedef struct shmem_ctx_opaque *shmem_ctx_t;"

# D3: every deprecated routine is declared with this attribute (design.md
# §4, issue #128). A program defines SHMEM_NO_DEPRECATION_WARNINGS before
# including shmem.h to silence it; a definition of SHMEM_DEPRECATED that is
# already in place wins.
DEPRECATED_MACRO = """\
#ifndef SHMEM_DEPRECATED
#  if defined(SHMEM_NO_DEPRECATION_WARNINGS)
#    define SHMEM_DEPRECATED
#  elif defined(__cplusplus) && __cplusplus >= 201402L
#    define SHMEM_DEPRECATED [[deprecated]]
#  elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
#    define SHMEM_DEPRECATED [[deprecated]]
#  elif defined(__GNUC__) || defined(__clang__)
#    define SHMEM_DEPRECATED __attribute__((deprecated))
#  else
#    define SHMEM_DEPRECATED
#  endif
#endif"""

C11_GUARD = "#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L"
# The argument splitter of the context overloads (see the docstring).
C11_FIRST = "_OSHRS_C11_FIRST"

# shmem_global_exit's C11 synopsis is `_Noreturn void ...`; its C (and so
# C++) synopsis has no specifier.
NORETURN = {"shmem_global_exit"}

PARAM_RE = re.compile(r"\((.*)\)")

# The helper macros c_proto() routes the complex types through; render()
# #undefs each one after the prototypes.
COMPLEX_HELPERS = [
    ("_OSHRS_COMPLEXF", "std::complex<float>", "float _Complex"),
    ("_OSHRS_COMPLEXD", "std::complex<double>", "double _Complex"),
]

# The standard integer types each typedef in the spec's type tables can be
# on the LP64, ILP32 and LLP64 data models (c11_types()). Exact-width types
# of different widths are never the same type.
TYPEDEF_CANDIDATES = {
    "int8_t": {"signed char"},
    "int16_t": {"short"},
    "int32_t": {"int", "long"},
    "int64_t": {"long", "long long"},
    "uint8_t": {"unsigned char"},
    "uint16_t": {"unsigned short"},
    "uint32_t": {"unsigned int", "unsigned long"},
    "uint64_t": {"unsigned long", "unsigned long long"},
    "size_t": {"unsigned int", "unsigned long", "unsigned long long"},
    "ptrdiff_t": {"int", "long", "long long"},
}
EXACT_WIDTH = {"int8_t": 8, "int16_t": 16, "int32_t": 32, "int64_t": 64,
               "uint8_t": 8, "uint16_t": 16, "uint32_t": 32, "uint64_t": 64}


def check_constants(surface):
    """The constant NAMES come from the spec inventory; only their values
    are chosen here. Fail if the two drift apart."""
    plain = {c["name"] for c in surface["constants"] if not c["deprecated"]}
    deprecated = {c["name"] for c in surface["constants"] if c["deprecated"]}
    ours = {k for k, _ in CONSTANTS} | set(CMP)
    if plain != ours:
        sys.exit("gen_header.py constants differ from the header surface (%s): missing %s, extra %s"
                 % (surface["version"], sorted(plain - ours), sorted(ours - plain)))
    stray = sorted(set(DEPRECATED_ALIASES) - ours)
    if stray:
        sys.exit("deprecated _SHMEM_ aliases for non-spec constants: %s" % stray)
    aliases = {"_" + k for k in DEPRECATED_ALIASES}
    if aliases != deprecated:
        sys.exit("_SHMEM_ aliases differ from the deprecated constants %s library_constants.tex lists: "
                 "missing %s, extra %s" % (surface["version"], sorted(deprecated - aliases),
                                           sorted(aliases - deprecated)))
    handles = {h["name"] for h in surface.get("handles", [])}
    if handles != {n for n, _ in HANDLES}:
        sys.exit("gen_header.py handles differ from the header surface: %s vs %s"
                 % (sorted(handles), sorted(n for n, _ in HANDLES)))


def c_proto(proto):
    # C++ has no `_Complex`; route both spellings through an internal macro
    # that is `float _Complex` in C and `std::complex<float>` in C++ (only
    # pointers cross the ABI, and the two are layout-compatible).
    for helper, base in (("_OSHRS_COMPLEXD", "double"), ("_OSHRS_COMPLEXF", "float")):
        proto = re.sub(r"\b%s\s+(?:_Complex|complex)\b" % base, helper, proto)
    return proto


def param_names(proto):
    params = PARAM_RE.search(proto).group(1)
    names = []
    for p in params.split(","):
        p = p.strip()
        if p == "void":
            continue
        names.append(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", p)[-1])
    return names


def c11_types(table, generic):
    """The (type, function) associations a `_Generic` can carry (docstring)."""
    names = {t["type"] for t in table}
    kept = []
    for t in table:
        cands = TYPEDEF_CANDIDATES.get(t["type"])
        if cands is None:
            kept.append(t)
            continue
        covered = cands & names
        if covered == cands:
            continue  # the table already selects whichever type it is
        if covered:
            sys.exit("%s: %s may or may not alias %s depending on the data model; cannot render a "
                     "portable _Generic" % (generic, t["type"], sorted(covered)))
        for k in kept:
            other = TYPEDEF_CANDIDATES.get(k["type"], set())
            if other & cands and not (EXACT_WIDTH.get(k["type"]) and EXACT_WIDTH.get(t["type"])
                                      and EXACT_WIDTH[k["type"]] != EXACT_WIDTH[t["type"]]):
                sys.exit("%s: %s and %s may be the same type" % (generic, k["type"], t["type"]))
        kept.append(t)
    return kept


def associations(table, indent):
    return (", \\\n" + indent).join("%s: %s" % (t["type"], t["function"]) for t in table)


def render_generic(g, w):
    plain = c11_types(g["types"], g["name"])
    if not g["ctx_types"]:
        names = param_names(g["prototype"])
        args = ", ".join(names)
        w("#define %s(%s) \\" % (g["name"], args))
        w("  _Generic(*(%s), \\\n    %s)(%s)" % (names[0], associations(plain, "    "), args))
        return
    # Dispatch on the first argument: a shmem_ctx_t selects the context
    # table by the type the SECOND argument points to, anything else selects
    # the plain table by the type the first points to. Each inner selection
    # dereferences a placeholder pointer of its table's first type in the
    # call form it does not handle, so both arms stay valid expressions.
    ctx = c11_types(g["ctx_types"], g["name"])
    w("#define %s(first, ...) \\" % g["name"])
    w("  _Generic((first), \\")
    w("    shmem_ctx_t: _Generic(*_Generic((first), shmem_ctx_t: (%s(__VA_ARGS__, 0)), "
      "default: (%s *)0), \\" % (C11_FIRST, ctx[0]["type"]))
    w("      %s), \\" % associations(ctx, "      "))
    w("    default: _Generic(*_Generic((first), shmem_ctx_t: (%s *)0, default: (first)), \\"
      % plain[0]["type"])
    w("      %s))(first, __VA_ARGS__)" % associations(plain, "      "))


def render(api):
    L = []
    w = L.append
    w("/*")
    w(" * shmem.h -- OpenSHMEM %s C API for openshmem-rs (libopenshmem)." % api["version"].lstrip("v"))
    w(" *")
    w(" * GENERATED by openshmem-c/tools/gen_header.py from spec/shmem14-api.json")
    w(" * (openshmem-org/specification %s @ %s). Do not edit by hand." % (api["version"], api["spec_commit"][:12]))
    w(" *")
    w(" * Every routine of the specification is declared; a routine libopenshmem")
    w(" * does not export yet is a link error (openshmem-c/spec/expected-missing.txt).")
    w(" * SHMEM_MAJOR_VERSION / SHMEM_MINOR_VERSION name the version the library")
    w(" * claims conformance to, not the version of these declarations.")
    w(" *")
    w(" * Deprecated routines are declared SHMEM_DEPRECATED. Define")
    w(" * SHMEM_NO_DEPRECATION_WARNINGS before including this header to silence")
    w(" * the warnings. The deprecated _SHMEM_* constant spellings are plain")
    w(" * macros and do not warn.")
    w(" *")
    w(" * Conformance: C language only (no Fortran bindings are provided).")
    w(" */")
    w("#ifndef OPENSHMEM_RS_SHMEM_H")
    w("#define OPENSHMEM_RS_SHMEM_H")
    w("")
    w("#include <stddef.h>")
    w("#include <stdint.h>")
    w("")
    w("/*")
    w(" * Complex reduction types. <complex.h> is deliberately not included: it")
    w(" * would define `complex` and `I` in the including program. C99+ spells")
    w(" * the types `float _Complex` / `double _Complex` without it (include")
    w(" * <complex.h> yourself for the `float complex` spelling; the types are")
    w(" * the same). C++ uses std::complex, which is layout-compatible and only")
    w(" * crosses the ABI by pointer. The helpers are #undef'd after the")
    w(" * prototypes.")
    w(" */")
    w("#ifdef __cplusplus")
    w("#include <complex>")
    for name, cxx, _ in COMPLEX_HELPERS:
        w("#define %s %s" % (name, cxx))
    w("#else")
    for name, _, c in COMPLEX_HELPERS:
        w("#define %s %s" % (name, c))
    w("#endif")
    w("")
    w("/* Deprecated routines (decision D3); see the comment at the top. */")
    w(DEPRECATED_MACRO)
    w("")
    w("/* Library constants (library_constants.tex). */")
    for k, v in LIBRARY_CONSTANTS:
        w("#define %s %s" % (k, v))
    w("")
    w("/* Thread support levels (shmem_init_thread.tex). */")
    for k, v in THREAD_LEVELS:
        w("#define %s %s" % (k, v))
    w("")
    w("/* Context creation options (shmem_ctx_create.tex). */")
    for k, v in CTX_OPTIONS:
        w("#define %s %s" % (k, v))
    w("")
    w("/* Point-to-point comparison constants (p2p_sync_intro.tex). */")
    for i, k in enumerate(CMP):
        w("#define %s %d" % (k, i))
    w("")
    w("/* Deprecated: the _SHMEM_* spellings. */")
    for k in DEPRECATED_ALIASES:
        w("#define _%s %s" % (k, k))
    w("")
    w("/* Communication context handle type (shmem_ctx_create.tex). */")
    w(CTX_TYPEDEF)
    w("")
    w("#ifdef __cplusplus")
    w('extern "C" {')
    w("#endif")
    w("")
    w("/* Library handles (library_handles.tex). */")
    for name, ctype in HANDLES:
        w("extern const %s %s;" % (ctype, name))
    w(HANDLE_MACRO_COMMENT)
    for name, ctype in HANDLES:
        w("#define %s ((%s) (uintptr_t) %d)" % (name, ctype, HANDLE_TOKENS[name]))
    w("")
    src = None
    for f in sorted(api["functions"], key=lambda f: (f["source"], f["name"])):
        if f["source"] != src:
            src = f["source"]
            w("/* %s */" % src)
        proto = c_proto(f["prototype"])
        if f["deprecated"]:
            proto = "SHMEM_DEPRECATED " + proto
        if f["name"] in NORETURN:
            w(C11_GUARD)
            w("_Noreturn " + proto)
            w("#else")
            w(proto)
            w("#endif")
        else:
            w(proto)
    w("")
    w("#ifdef __cplusplus")
    w("} /* extern \"C\" */")
    w("#endif")
    w("")
    for name, _, _ in COMPLEX_HELPERS:
        w("#undef %s" % name)
    w("")
    w("/*")
    w(" * C11 type-generic interfaces (C11synopsis blocks). The routine")
    w(" * shmem_wait_until is declared above and stays reachable with")
    w(" * #undef shmem_wait_until. A <stdint.h> type, size_t or ptrdiff_t that a")
    w(" * table leaves out selects the routine of the standard type it is.")
    w(" */")
    w(C11_GUARD)
    w("#define %s(first, ...) first" % C11_FIRST)
    for g in api["generics"]:
        render_generic(g, w)
    w("#endif /* C11 */")
    w("")
    w("#endif /* OPENSHMEM_RS_SHMEM_H */")
    return "\n".join(L) + "\n"


def main():
    api = inventory.header_surface()
    check_constants(api)
    text = render(api)
    if "--check" in sys.argv[1:]:
        current = open(OUT).read() if os.path.exists(OUT) else ""
        if current != text:
            sys.exit("include/shmem.h is stale: run openshmem-c/tools/gen_header.py")
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(text)


if __name__ == "__main__":
    main()
