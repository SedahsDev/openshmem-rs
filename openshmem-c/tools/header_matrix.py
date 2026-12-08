#!/usr/bin/env python3
"""Compile header-only translation units against shmem.h / shmemx.h under
every supported language mode, with -Wall -Wextra -Werror.

Usage:
    tools/header_matrix.py              # run the matrix (exit 1 on any failure)
    tools/header_matrix.py --self-test  # prove the matrix fails on broken headers
    tools/header_matrix.py --include DIR --cc CC --cxx CXX

Modes ($CC, default `cc`; $CXX, default `c++`; all with -pedantic):
    -std=c99    generics must be ABSENT
    -std=c11    generics must be present
    -std=c17    generics must be present
    -std=c++11  generics must be ABSENT (the C11synopsis forms are C only)

Translation units (-fsyntax-only; nothing is linked or run):
  * header: includes shmem.h and shmemx.h twice each (re-inclusion must
    compile) and #errors unless the include-guard macros
    (OPENSHMEM_RS_SHMEM_H, OPENSHMEM_RS_SHMEMX_H) are defined after the
    first include of each; the double include alone would not prove the
    guard, because the header body is idempotent. It also
    #errors if the helper macros `_OSHRS_COMPLEX{F,D}` survive, if C sees
    <complex.h>'s `complex`/`I`, or if a generic is defined in the wrong
    mode; uses every spec constant (and its deprecated `_SHMEM_*`
    spelling); checks at compile time that each deprecated `_SHMEM_*`
    alias 1.3 keeps (REQUIRED_DEPRECATED_ALIASES) is defined and equals
    its 1.3 name (numeric: preprocessor `#if`; the vendor string: equal
    `sizeof` in every mode, byte-for-byte equal via a constexpr compare in
    C++11 only, since C has no constant-expression string compare); calls the four complex reductions with `float _Complex`
    (C) / `std::complex` (C++) arguments; in C11/C17 calls every C11
    generic with every type of its selection table, so a broken
    `_Generic` association is a compile error.
  * user_names (C only): the program declares its own `complex` and `I`
    after including shmem.h, which only compiles if shmem.h does not
    include <complex.h>.
  * complex_h_first / complex_h_after (C only): a program that includes
    <complex.h> itself (before or after shmem.h) passes `float complex`
    arrays to the complex reductions.

What this does NOT prove: that the prototypes match libopenshmem's
exports (tools/symbol_audit.py) or that anything links (oshcc in CI).
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
API = os.path.join(ROOT, "spec", "shmem13-api.json")
INCLUDE = os.path.join(ROOT, "include")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # importing gen_header must not leave tools/__pycache__
import gen_header  # noqa: E402  (constant values and deprecated spellings)

WARN = ["-Wall", "-Wextra", "-Werror", "-pedantic"]
# (mode, language, -std, C11 generics expected)
MODES = [
    ("c99", "c", "c99", False),
    ("c11", "c", "c11", True),
    ("c17", "c", "c17", True),
    ("c++11", "c++", "c++11", False),
]
COMPLEX = [("complexf", "float"), ("complexd", "double")]
# The deprecated `_SHMEM_*` constants 1.3 still provides (§Library
# Constants: "All constants that start with _SHMEM_* are deprecated and
# provided for backwards compatibility"; Annex: "_SHMEM_* constants",
# deprecated since 1.3, supported). 1.3 no longer lists them, so the set is
# the one v1.2 defined: library_constants.tex and the shmem_wait.tex
# comparison constants. Listed here independently of gen_header.py, so a
# generator that drops one fails the matrix.
REQUIRED_DEPRECATED_ALIASES = [
    "SHMEM_BARRIER_SYNC_SIZE", "SHMEM_BCAST_SYNC_SIZE", "SHMEM_COLLECT_SYNC_SIZE",
    "SHMEM_MAJOR_VERSION", "SHMEM_MAX_NAME_LEN", "SHMEM_MINOR_VERSION",
    "SHMEM_REDUCE_MIN_WRKDATA_SIZE", "SHMEM_REDUCE_SYNC_SIZE", "SHMEM_SYNC_VALUE",
    "SHMEM_VENDOR_STRING",
    "SHMEM_CMP_EQ", "SHMEM_CMP_NE", "SHMEM_CMP_GT", "SHMEM_CMP_LE", "SHMEM_CMP_LT", "SHMEM_CMP_GE",
]


def api():
    return json.load(open(API))


def constants_probe():
    strings = {k for k, v in gen_header.CONSTANTS if v.startswith('"')}
    names = [k for k, _ in gen_header.CONSTANTS] + gen_header.CMP
    names += ["_" + k for k in REQUIRED_DEPRECATED_ALIASES]
    nums = [n for n in names if n.lstrip("_") not in strings]
    strs = [n for n in names if n.lstrip("_") in strings]
    w = ["long oshrs_probe_constants(void);", "long oshrs_probe_constants(void) {"]
    w += ["    const char *s_%s = %s;" % (n, n) for n in strs]
    w += ["    (void)s_%s;" % n for n in strs]
    w.append("    return 0L\n%s;" % "\n".join("        + (long)(%s)" % n for n in nums))
    w.append("}")
    return "\n".join(w)


def aliases_probe(lang):
    """Each required `_SHMEM_*` alias is defined and equals its 1.3 name."""
    strings = {k for k, v in gen_header.CONSTANTS if v.startswith('"')}
    w = []
    if lang == "c++":
        w += ["static constexpr bool oshrs_streq(const char *a, const char *b) {",
              "    return *a == *b && (*a == '\\0' || oshrs_streq(a + 1, b + 1));",
              "}"]
    for k in REQUIRED_DEPRECATED_ALIASES:
        w += ["#ifndef _%s" % k, '#error "deprecated alias _%s missing"' % k]
        if k in strings:
            w.append("#endif")
            w.append("typedef char oshrs_alias__%s[sizeof(_%s) == sizeof(%s) ? 1 : -1];" % (k, k, k))
            if lang == "c++":
                w.append('static_assert(oshrs_streq(_%s, %s), "deprecated alias _%s differs from %s");'
                         % (k, k, k, k))
        else:
            w += ["#elif !(_%s == %s)" % (k, k), '#error "deprecated alias _%s differs from %s"' % (k, k),
                  "#endif"]
    return "\n".join(w)


def complex_probe(lang, spelling):
    """Call the four complex reductions; spelling(base) is the element type."""
    w = ["void oshrs_probe_complex(void);", "void oshrs_probe_complex(void) {",
         "    long psync[SHMEM_REDUCE_SYNC_SIZE];",
         "    int i;",
         "    for (i = 0; i < SHMEM_REDUCE_SYNC_SIZE; i++) psync[i] = SHMEM_SYNC_VALUE;"]
    init = "{}" if lang == "c++" else "{0}"
    for tag, base in COMPLEX:
        t = spelling(base)
        w.append("    %s %s_d[1] = %s, %s_s[1] = %s, %s_w[SHMEM_REDUCE_MIN_WRKDATA_SIZE] = %s;"
                 % (t, tag, init, tag, init, tag, init))
        for op in ("sum", "prod"):
            w.append("    shmem_%s_%s_to_all(%s_d, %s_s, 1, 0, 0, 1, %s_w, psync);" % (tag, op, tag, tag, tag))
    w.append("}")
    return "\n".join(w)


def generics_probe(generics):
    w = ["void oshrs_probe_generics(void);", "void oshrs_probe_generics(void) {"]
    for g in generics:
        m = re.search(r"\((.*)\)", g["prototype"])
        assert m, g["prototype"]
        params = m.group(1).split(",")
        for i, t in enumerate(g["types"]):
            args = []
            for p in params:
                p = p.strip()
                if "*" in p:
                    args.append("a%d" % i)
                elif re.search(r"\bTYPE\b", p):
                    args.append("v%d" % i)
                else:
                    args.append("0")
            decl = "%s a%d[1] = {0};" % (t["type"], i)
            if "v%d" % i in args:
                decl = "%s v%d = 0; %s" % (t["type"], i, decl)
            w.append("    { %s (void)%s(%s); }" % (decl, g["name"], ", ".join(args)))
    w.append("}")
    return "\n".join(w)


def header_tu(lang, want_generics, generics):
    w = ["#include <shmem.h>",
         "#ifndef OPENSHMEM_RS_SHMEM_H",
         '#error "shmem.h include guard OPENSHMEM_RS_SHMEM_H not defined"',
         "#endif",
         "#include <shmemx.h>",
         "#ifndef OPENSHMEM_RS_SHMEMX_H",
         '#error "shmemx.h include guard OPENSHMEM_RS_SHMEMX_H not defined"',
         "#endif",
         "#include <shmem.h>", "#include <shmemx.h>", "",
         "#if defined(_OSHRS_COMPLEXF) || defined(_OSHRS_COMPLEXD)",
         '#error "shmem.h leaked its complex helper macros"',
         "#endif"]
    if lang == "c":
        w += ["#if defined(complex) || defined(I)",
              '#error "shmem.h exposed <complex.h> names (complex / I)"',
              "#endif"]
    for g in generics:
        if want_generics:
            w += ["#ifndef %s" % g["name"], '#error "C11 generic %s missing"' % g["name"], "#endif"]
        else:
            w += ["#ifdef %s" % g["name"], '#error "C11 generic %s defined in a non-C11 mode"' % g["name"], "#endif"]
    w += ["", constants_probe(), "", aliases_probe(lang), ""]
    if lang == "c++":
        w.append(complex_probe(lang, lambda b: "std::complex<%s>" % b))
    else:
        w.append(complex_probe(lang, lambda b: "%s _Complex" % b))
    if want_generics:
        w += ["", generics_probe(generics)]
    return "\n".join(w) + "\n"


USER_NAMES_TU = """#include <shmem.h>
/* Only valid if shmem.h did not include <complex.h>. */
int complex = 1;
int I = 2;
int oshrs_probe_user_names(void);
int oshrs_probe_user_names(void) { return complex + I + SHMEM_MAJOR_VERSION; }
"""


# shmem.h provides the <stdint.h> fixed-width types: the spec's own example
# programs (alltoall, alltoalls) use int64_t with only <shmem.h> included.
STDINT_TU = """#include <shmem.h>
int8_t oshrs_i8; int16_t oshrs_i16; int32_t oshrs_i32; int64_t oshrs_i64;
uint8_t oshrs_u8; uint16_t oshrs_u16; uint32_t oshrs_u32; uint64_t oshrs_u64;
"""


def complex_h_tu(first):
    inc = ["#include <complex.h>", "#include <shmem.h>"]
    if not first:
        inc.reverse()
    return "\n".join(inc) + "\n" + complex_probe("c", lambda b: "%s complex" % b) + "\n"


def run_matrix(inc, cc, cxx, quiet=False):
    generics = api()["generics"]
    failures = []
    tmp = tempfile.mkdtemp(prefix="oshrs-matrix-")
    try:
        for mode, lang, std, want_generics in MODES:
            compiler = cxx if lang == "c++" else cc
            ext = ".cpp" if lang == "c++" else ".c"
            tus = [("header", header_tu(lang, want_generics, generics)), ("stdint_types", STDINT_TU)]
            if lang == "c":
                tus += [("user_names", USER_NAMES_TU),
                        ("complex_h_first", complex_h_tu(True)),
                        ("complex_h_after", complex_h_tu(False))]
            for name, src in tus:
                path = os.path.join(tmp, "%s_%s%s" % (name, mode.replace("+", "x"), ext))
                with open(path, "w") as f:
                    f.write(src)
                cmd = compiler + ["-x", lang, "-std=" + std] + WARN + ["-I", inc, "-fsyntax-only", path]
                p = subprocess.run(cmd, capture_output=True, text=True)
                ok = p.returncode == 0
                if not quiet:
                    print("%-6s %-16s %s -> %s" % (mode, name, " ".join(compiler + ["-std=" + std] + WARN),
                                                   "ok" if ok else "FAIL"))
                if not ok:
                    diag = (p.stdout + p.stderr).strip().splitlines()
                    if len(diag) > 40:
                        diag = diag[:40] + ["... (%d more lines)" % (len(diag) - 40)]
                    failures.append("%s %s:\n%s" % (mode, name, "\n".join(diag)))
    finally:
        shutil.rmtree(tmp)
    return failures


C11_GUARD = "#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L"
# (description, old, new, modes that must fail, a failing TU's expected message)
MUTATIONS = [
    ("generics unguarded", C11_GUARD, "#if !defined(__cplusplus)", {"c99"}, "defined in a non-C11 mode"),
    # The body is idempotent, so a header whose guard never defines its
    # macro still compiles twice; only the direct probe catches it.
    ("include guard not defined", "#define OPENSHMEM_RS_SHMEM_H\n", "",
     {"c99", "c11", "c17", "c++11"}, "include guard OPENSHMEM_RS_SHMEM_H not defined"),
    ("<complex.h> included", "#include <stddef.h>\n",
     "#include <stddef.h>\n#ifndef __cplusplus\n#include <complex.h>\n#endif\n",
     {"c99", "c11", "c17"}, "complex"),
    ("helper not #undef'd", "#undef _OSHRS_COMPLEXD\n", "", {"c99", "c11", "c17", "c++11"}, "helper macros"),
    ("broken generic table", "    long long: shmem_longlong_put)(dest, source, nelems, pe)",
     "    long long: shmem_long_put)(dest, source, nelems, pe)", {"c11", "c17"}, "shmem_long_put"),
    ("<stdint.h> not included", "#include <stdint.h>\n", "", {"c99", "c11", "c17", "c++11"}, "int8_t"),
    ("_SHMEM_ alias missing", "#define _SHMEM_BCAST_SYNC_SIZE SHMEM_BCAST_SYNC_SIZE\n", "",
     {"c99", "c11", "c17", "c++11"}, "_SHMEM_BCAST_SYNC_SIZE missing"),
    ("_SHMEM_ alias drift", "#define _SHMEM_CMP_GE SHMEM_CMP_GE\n", "#define _SHMEM_CMP_GE SHMEM_CMP_LT\n",
     {"c99", "c11", "c17", "c++11"}, "_SHMEM_CMP_GE differs from SHMEM_CMP_GE"),
    ("_SHMEM_ string length", "#define _SHMEM_VENDOR_STRING SHMEM_VENDOR_STRING\n",
     "#define _SHMEM_VENDOR_STRING \"openshmem\"\n", {"c99", "c11", "c17", "c++11"}, "_SHMEM_VENDOR_STRING"),
    # Same length: only the C++11 constexpr compare can see it (see the docstring).
    ("_SHMEM_ string bytes", "#define _SHMEM_VENDOR_STRING SHMEM_VENDOR_STRING\n",
     "#define _SHMEM_VENDOR_STRING \"openshmem-rx\"\n", {"c++11"}, "_SHMEM_VENDOR_STRING differs"),
]


def self_test(cc, cxx):
    failures = []
    pristine = run_matrix(INCLUDE, cc, cxx, quiet=True)
    if pristine:
        failures.append("pristine headers fail:\n" + "\n".join(pristine))
    tmp = tempfile.mkdtemp(prefix="oshrs-matrix-self-")
    try:
        for desc, old, new, expect, needle in MUTATIONS:
            inc = os.path.join(tmp, re.sub(r"\W+", "_", desc))
            shutil.copytree(INCLUDE, inc)
            path = os.path.join(inc, "shmem.h")
            text = open(path).read()
            if old not in text:
                failures.append("%s: mutation anchor not found" % desc)
                continue
            open(path, "w").write(text.replace(old, new, 1))
            got = run_matrix(inc, cc, cxx, quiet=True)
            modes = {g.split(" ", 1)[0] for g in got}
            ok = modes == expect and all(needle in g for g in got)
            print("self-test %-24s -> %s (failed in %s)" % (desc, "ok" if ok else "FAIL",
                                                           ", ".join(sorted(modes)) or "none"))
            if not ok:
                failures.append("%s: expected failures in %s mentioning %r, got:\n%s"
                                % (desc, sorted(expect), needle, "\n".join(got)))
    finally:
        shutil.rmtree(tmp)
    return failures


def main():
    args = sys.argv[1:]

    def opt(name, default):
        if name in args:
            return args[args.index(name) + 1]
        return default

    global INCLUDE
    INCLUDE = os.path.abspath(opt("--include", INCLUDE))
    cc = shlex.split(opt("--cc", os.environ.get("CC", "cc")))
    cxx = shlex.split(opt("--cxx", os.environ.get("CXX", "c++")))
    failures = self_test(cc, cxx) if "--self-test" in args else run_matrix(INCLUDE, cc, cxx)
    for f in failures:
        print("FAIL: " + f)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
