#!/usr/bin/env python3
"""Generate include/shmem.h from the header surface (tools/inventory.py).

Usage:
    tools/gen_header.py            # rewrite include/shmem.h in place
    tools/gen_header.py --check    # exit 1 if include/shmem.h is stale

The header declares the WHOLE v1.3 C API (every prototype the spec lists),
not only what libopenshmem implements yet: the header is the specification
surface, and tools/symbol_audit.py is what reports which declared routines
the library actually exports. Calling a not-yet-implemented routine is a
link error, never a silent stub.

The surface is still the frozen v1.3 inventory (spec/shmem13-api.json),
rendered with its 1.3 prototypes; the 1.4 declarations are #128's. Every
name it renders is checked against the v1.4 inventory
(spec/shmem14-api.json): the surface's routines, generics and constants
must be 1.4 names, and every deprecated `_SHMEM_*` spelling rendered must
be one the v1.4 library_constants.tex lists.

Per the spec (Language Bindings and Conformance) shmem.h carries only the
interfaces and constant names the specification defines; implementation
extensions live in shmemx.h. The one implementation-internal helper pair
(`_OSHRS_COMPLEXF`/`_OSHRS_COMPLEXD`, reserved `_OSHRS_` prefix) is
`#undef`'d right after the prototypes that use it, so the only non-spec
macro left in a user's translation unit is the include guard.
tools/header_namespace.py checks that property; tools/header_matrix.py
compiles the header under every supported language mode.

<complex.h> is NOT included: it would define `complex` and `I` in every
including translation unit, and shmem.h may only add spec names. C99 and
later spell the complex reduction types `float _Complex` / `double
_Complex` without it; a program that wants the `complex` spelling includes
<complex.h> itself (the types are identical). C++ maps the types to
`std::complex<float>` / `std::complex<double>` via <complex>, whose names
live in namespace std.

<stdint.h> IS included (project decision, 2026-12-02): the spec's own
example programs (alltoall, alltoalls) use int64_t with only <shmem.h>
included. The names it adds are C-standard library names, not OpenSHMEM
names; tools/header_namespace.py treats <stdint.h> as part of the baseline.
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
# with binaries compiled against this header.
CONSTANTS = [
    ("SHMEM_MAJOR_VERSION", "1"),
    ("SHMEM_MINOR_VERSION", "3"),
    ("SHMEM_MAX_NAME_LEN", "256"),
    ("SHMEM_VENDOR_STRING", '"openshmem-rs"'),
    ("SHMEM_SYNC_VALUE", "0L"),
    ("SHMEM_BARRIER_SYNC_SIZE", "16"),
    ("SHMEM_BCAST_SYNC_SIZE", "16"),
    ("SHMEM_COLLECT_SYNC_SIZE", "16"),
    ("SHMEM_REDUCE_SYNC_SIZE", "16"),
    ("SHMEM_ALLTOALL_SYNC_SIZE", "16"),
    ("SHMEM_ALLTOALLS_SYNC_SIZE", "16"),
    ("SHMEM_REDUCE_MIN_WRKDATA_SIZE", "16"),
]
CMP = ["SHMEM_CMP_EQ", "SHMEM_CMP_NE", "SHMEM_CMP_GT", "SHMEM_CMP_LE", "SHMEM_CMP_LT", "SHMEM_CMP_GE"]
# Deprecated (v1.3 backmatter: "_SHMEM_* constants", deprecated since 1.3):
# the pre-1.3 spellings of the constants that existed before 1.3.
DEPRECATED_ALIASES = [
    "SHMEM_MAJOR_VERSION", "SHMEM_MINOR_VERSION", "SHMEM_MAX_NAME_LEN", "SHMEM_VENDOR_STRING",
    "SHMEM_SYNC_VALUE", "SHMEM_BARRIER_SYNC_SIZE", "SHMEM_BCAST_SYNC_SIZE",
    "SHMEM_COLLECT_SYNC_SIZE", "SHMEM_REDUCE_SYNC_SIZE", "SHMEM_REDUCE_MIN_WRKDATA_SIZE",
] + CMP

PARAM_RE = re.compile(r"\((.*)\)")

# The helper macros c_proto() routes the complex types through; render()
# #undefs each one after the prototypes.
COMPLEX_HELPERS = [
    ("_OSHRS_COMPLEXF", "std::complex<float>", "float _Complex"),
    ("_OSHRS_COMPLEXD", "std::complex<double>", "double _Complex"),
]


def check_constants(surface, api):
    """The constant NAMES come from the spec inventory; only their values
    are chosen here. Fail if the two drift apart."""
    spec = {c["name"] for c in surface["constants"]}
    ours = {k for k, _ in CONSTANTS} | set(CMP)
    if spec != ours:
        sys.exit("gen_header.py constants differ from the header surface (spec/shmem13-api.json): "
                 "missing %s, extra %s" % (sorted(spec - ours), sorted(ours - spec)))
    stray = sorted(set(DEPRECATED_ALIASES) - spec)
    if stray:
        sys.exit("deprecated _SHMEM_ aliases for non-spec constants: %s" % stray)
    deprecated = {c["name"] for c in api["constants"] if c["deprecated"]}
    stray = sorted({"_" + k for k in DEPRECATED_ALIASES} - deprecated)
    if stray:
        sys.exit("_SHMEM_ aliases the %s library_constants.tex does not list as deprecated: %s"
                 % (api["version"], stray))


def c_proto(proto):
    # C++ has no `float complex`; route both through an internal macro that
    # is `float _Complex` in C and `std::complex<float>` in C++ (only
    # pointers cross the ABI, and the two are layout-compatible).
    proto = proto.replace("double complex", "_OSHRS_COMPLEXD")
    proto = proto.replace("float complex", "_OSHRS_COMPLEXF")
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


def render(api):
    L = []
    w = L.append
    w("/*")
    w(" * shmem.h -- OpenSHMEM %s C API for openshmem-rs (libopenshmem)." % api["version"].lstrip("v"))
    w(" *")
    w(" * GENERATED by openshmem-c/tools/gen_header.py from spec/shmem13-api.json")
    w(" * (openshmem-org/specification %s @ %s). Do not edit by hand." % (api["version"], api["spec_commit"][:12]))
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
    w("/* Library constants (library_constants.tex). */")
    for k, v in CONSTANTS:
        w("#define %s %s" % (k, v))
    w("")
    w("/* Point-to-point comparison constants (shmem_wait.tex). */")
    for i, k in enumerate(CMP):
        w("#define %s %d" % (k, i))
    w("")
    w("/* Deprecated since 1.3: the _SHMEM_* spellings. */")
    for k in DEPRECATED_ALIASES:
        w("#define _%s %s" % (k, k))
    w("")
    w("#ifdef __cplusplus")
    w('extern "C" {')
    w("#endif")
    w("")
    src = None
    for f in sorted(api["functions"], key=lambda f: (f["source"], f["name"])):
        if f["source"] != src:
            src = f["source"]
            w("/* %s */" % src)
        w(("%s%s" % (c_proto(f["prototype"]), "  /* deprecated */" if f["deprecated"] else "")))
    w("")
    w("#ifdef __cplusplus")
    w("} /* extern \"C\" */")
    w("#endif")
    w("")
    for name, _, _ in COMPLEX_HELPERS:
        w("#undef %s" % name)
    w("")
    w("/* C11 type-generic interfaces (C11synopsis blocks). */")
    w("#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L")
    for g in api["generics"]:
        names = param_names(g["prototype"])
        args = ", ".join(names)
        sel = ", \\\n    ".join("%s: %s" % (t["type"], t["function"]) for t in g["types"])
        w("#define %s(%s) \\" % (g["name"], args))
        w("  _Generic(*(%s), \\\n    %s)(%s)" % (names[0], sel, args))
    w("#endif /* C11 */")
    w("")
    w("#endif /* OPENSHMEM_RS_SHMEM_H */")
    return "\n".join(L) + "\n"


def main():
    api = inventory.header_surface()
    check_constants(api, inventory.inventory())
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
