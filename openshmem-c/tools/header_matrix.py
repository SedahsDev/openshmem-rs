#!/usr/bin/env python3
"""Compile header-only translation units against shmem.h / shmemx.h under
every supported language mode, with -Wall -Wextra -Werror -pedantic.

Usage:
    tools/header_matrix.py              # run the matrix (exit 1 on any failure)
    tools/header_matrix.py --self-test  # prove the matrix fails on broken headers
    tools/header_matrix.py --include DIR --cc CC --cxx CXX

Modes ($CC, default `cc`; $CXX, default `c++`; all with -pedantic):
    -std=c99    generics must be ABSENT
    -std=c11    generics must be present
    -std=c17    generics must be present
    -std=c++11  generics must be ABSENT (the C11synopsis forms are C only);
                SHMEM_DEPRECATED is the GNU attribute
    -std=c++14  as C++11, but SHMEM_DEPRECATED is [[deprecated]]

Translation units (-fsyntax-only; nothing is linked or run). Unless noted,
each must compile clean under -Wall -Wextra -Werror -pedantic:
  * header: includes shmem.h and shmemx.h twice each (re-inclusion must
    compile) and #errors unless the include-guard macros
    (OPENSHMEM_RS_SHMEM_H, OPENSHMEM_RS_SHMEMX_H) are defined after the
    first include of each; the double include alone would not prove the
    guard, because the header body is idempotent. It also
    #errors if the helper macros `_OSHRS_COMPLEX{F,D}` survive, if C sees
    <complex.h>'s `complex`/`I`, or if a generic is defined in the wrong
    mode; uses every spec constant (and its deprecated `_SHMEM_*`
    spelling); checks at compile time that each deprecated `_SHMEM_*`
    alias v1.4 lists (REQUIRED_DEPRECATED_ALIASES, from spec/shmem14-api.json)
    is defined and equals its plain name (numeric: preprocessor `#if`; the vendor string: equal
    `sizeof` in every mode, byte-for-byte equal via a constexpr compare in
    C++ only, since C has no constant-expression string compare); calls the four complex reductions with `float _Complex`
    (C) / `std::complex` (C++) arguments; in C11/C17 calls every
    non-deprecated C11 generic with every type of the spec's selection
    table (the <stdint.h> types, size_t and ptrdiff_t included), in both
    arities where the generic has a context form (`shmem_put(ctx, ...)`),
    so a broken `_Generic` association is a compile error. The
    deprecation attribute is active in this TU.
  * stdint_types: the <stdint.h> types are usable after shmem.h alone.
  * constants_14: the 1.4 constants and types. SHMEM_THREAD_* are 0..3,
    SHMEM_CTX_* are 1L, 2L, 4L, SHMEM_SYNC_SIZE is an integer constant
    expression at least as large as every other pSync size, the version is
    still 1.3 (decision D6), the thread levels work as `case` labels,
    shmem_ctx_t / SHMEM_CTX_DEFAULT work in a declaration, an initializer
    and a file-scope static initializer (SHMEM_CTX_DEFAULT is a constant
    expression, #145), and shmem_ctx_create / shmem_init_thread accept them.
  * deprecated_warns (must FAIL, compiled with only
    -Werror=deprecated-declarations): calls shmem_int_fadd. The diagnostic
    must name it as deprecated.
  * deprecated_each (must compile, with -Wdeprecated-declarations as a
    warning): takes the address of every deprecated routine of the
    surface; the diagnostics must name each one as deprecated.
  * not_deprecated: takes the address of every other routine under
    -Werror, so none of them carries the attribute.
  * deprecated_optout: defines SHMEM_NO_DEPRECATION_WARNINGS before the
    include, calls shmem_int_fadd, takes the address of every deprecated
    routine and, in C11/C17, calls every deprecated generic with every
    type of its table; must compile clean under -Werror.
  * wait_until_addr: in C11/C17 shmem_wait_until is a generic macro;
    `#undef shmem_wait_until` must leave the deprecated routine reachable
    (its address taken, and a call), in every mode.
  * noreturn_global_exit (C11/C17): a non-void function whose last
    statement is shmem_global_exit(1) compiles under -Werror only if the
    routine is _Noreturn.
  * mpp: <mpp/shmem.h> and <mpp/shmemx.h> with only `-I include`.
  * user_names (C only): the program declares its own `complex` and `I`
    after including shmem.h, which only compiles if shmem.h does not
    include <complex.h>.
  * complex_h_first / complex_h_after (C only): a program that includes
    <complex.h> itself (before or after shmem.h) passes `float complex`
    arrays to the complex reductions.

What this does NOT prove: that the prototypes match libopenshmem's
exports (tools/symbol_audit.py) or that anything links (oshcc in CI). A
context-arity generic call selects a `shmem_ctx_*` routine that is not
exported until the context slices land, so such a call compiles and does
not link yet.
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INCLUDE = os.path.join(ROOT, "include")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # importing gen_header must not leave tools/__pycache__
import gen_header  # noqa: E402  (constant values and deprecated spellings)
import inventory  # noqa: E402  (spec/shmem14-api.json and the header surface)

WARN = ["-Wall", "-Wextra", "-Werror", "-pedantic"]
# A TU flag that compiles to an object file instead of -fsyntax-only.
COMPILE = "<compile>"
OPT_OUT = "SHMEM_NO_DEPRECATION_WARNINGS"
# (mode, language, -std, C11 generics expected)
MODES = [
    ("c99", "c", "c99", False),
    ("c11", "c", "c11", True),
    ("c17", "c", "c17", True),
    ("c++11", "c++", "c++11", False),
    ("c++14", "c++", "c++14", False),
]
ALL = {m[0] for m in MODES}
C = {m[0] for m in MODES if m[1] == "c"}
CXX = ALL - C
C11 = {m[0] for m in MODES if m[3]}
COMPLEX = [("complexf", "float"), ("complexd", "double")]


def deprecated_aliases(constants):
    """The deprecated `_SHMEM_*` constants the library must still provide,
    as their plain names: the v1.4 library_constants.tex lists each one in a
    DeprecateBlock next to its name (\\LibConstDecl[\\CorCpp]{\\_SHMEM\\_...}),
    and the Annex says they are supported. Taken from spec/shmem14-api.json,
    independently of gen_header.py, so a generator that drops one fails the
    matrix. Every deprecated constant must be spelled `_SHMEM_<name>`."""
    out = []
    for c in constants:
        if not c["deprecated"]:
            continue
        if not c["name"].startswith("_SHMEM_"):
            raise SystemExit("header_matrix.py: deprecated constant %r is not a _SHMEM_* spelling" % c["name"])
        out.append(c["name"][1:])
    return out


REQUIRED_DEPRECATED_ALIASES = deprecated_aliases(inventory.inventory()["constants"])


def api():
    return inventory.header_surface()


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
    """Each required `_SHMEM_*` alias is defined and equals its plain name."""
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


def generics_probe(generics, fname):
    """Call each generic with every type of its table, in both arities when
    it has a context form."""
    w = ["void %s(void);" % fname, "void %s(void) {" % fname,
         "    shmem_ctx_t ctx = SHMEM_CTX_DEFAULT;", "    (void)ctx;"]
    for g in generics:
        m = re.search(r"\((.*)\)", g["prototype"])
        assert m, g["prototype"]
        params = m.group(1).split(",")
        forms = [("", g["types"])]
        if g["ctx_types"]:
            forms.append(("ctx, ", g["ctx_types"]))
        for prefix, table in forms:
            for i, t in enumerate(table):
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
                w.append("    { %s (void)%s(%s%s); }" % (decl, g["name"], prefix, ", ".join(args)))
    w.append("}")
    return "\n".join(w)


def address_probe(functions, fname):
    """Take the address of each routine (no call, no argument types)."""
    w = ["void %s(void);" % fname, "void %s(void) {" % fname]
    w += ["    (void)&%s;" % f for f in sorted(functions)]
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
        w += ["", generics_probe([g for g in generics if not g["deprecated"]], "oshrs_probe_generics")]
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

# The 1.4 names a program uses with only <shmem.h> (issue #128's first
# acceptance item; main's header has none of them).
CONSTANTS_14_TU = """#include <shmem.h>
#if SHMEM_THREAD_SINGLE != 0 || SHMEM_THREAD_FUNNELED != 1 || SHMEM_THREAD_SERIALIZED != 2 \\
    || SHMEM_THREAD_MULTIPLE != 3
#error "thread levels are not 0, 1, 2, 3"
#endif
#if SHMEM_CTX_SERIALIZED != 1L || SHMEM_CTX_PRIVATE != 2L || SHMEM_CTX_NOSTORE != 4L
#error "context options are not 1L, 2L, 4L"
#endif
#if SHMEM_SYNC_SIZE < SHMEM_BARRIER_SYNC_SIZE || SHMEM_SYNC_SIZE < SHMEM_BCAST_SYNC_SIZE \\
    || SHMEM_SYNC_SIZE < SHMEM_COLLECT_SYNC_SIZE || SHMEM_SYNC_SIZE < SHMEM_REDUCE_SYNC_SIZE \\
    || SHMEM_SYNC_SIZE < SHMEM_ALLTOALL_SYNC_SIZE || SHMEM_SYNC_SIZE < SHMEM_ALLTOALLS_SYNC_SIZE
#error "SHMEM_SYNC_SIZE is smaller than a collective's pSync size"
#endif
#if SHMEM_MAJOR_VERSION != 1 || SHMEM_MINOR_VERSION != 4
#error "SHMEM_MAJOR_VERSION / SHMEM_MINOR_VERSION are not the 1.4 claim's 1/4"
#endif
#if _SHMEM_MAJOR_VERSION != SHMEM_MAJOR_VERSION || _SHMEM_MINOR_VERSION != SHMEM_MINOR_VERSION
#error "_SHMEM_MAJOR_VERSION / _SHMEM_MINOR_VERSION differ from the 1.4 names"
#endif
long oshrs_psync[SHMEM_SYNC_SIZE];
static shmem_ctx_t oshrs_static_ctx = SHMEM_CTX_DEFAULT;
static const shmem_ctx_t oshrs_static_ctxs[2] = {SHMEM_CTX_DEFAULT, SHMEM_CTX_DEFAULT};
int oshrs_probe_14(shmem_ctx_t ctx, int requested);
int oshrs_probe_14(shmem_ctx_t ctx, int requested) {
    shmem_ctx_t made = SHMEM_CTX_DEFAULT;
    long options = SHMEM_CTX_SERIALIZED | SHMEM_CTX_PRIVATE | SHMEM_CTX_NOSTORE;
    int provided = SHMEM_THREAD_SINGLE, rc;
    switch (requested) {
    case SHMEM_THREAD_SINGLE: case SHMEM_THREAD_FUNNELED:
    case SHMEM_THREAD_SERIALIZED: case SHMEM_THREAD_MULTIPLE:
        break;
    default:
        return -1;
    }
    rc = shmem_init_thread(requested, &provided) + shmem_ctx_create(options, &made);
    shmem_query_thread(&provided);
    return rc + provided + (made == ctx) + (oshrs_static_ctx == SHMEM_CTX_DEFAULT)
        + (oshrs_static_ctxs[1] == ctx) + (int)oshrs_psync[0];
}
"""

DEPRECATED_CALL_TU = """#include <shmem.h>
int oshrs_probe_deprecated(int *dest);
int oshrs_probe_deprecated(int *dest) { return shmem_int_fadd(dest, 1, 0); }
"""

NORETURN_TU = """#include <shmem.h>
int oshrs_probe_noreturn(int status);
int oshrs_probe_noreturn(int status) {
    if (status == 0)
        return 0;
    shmem_global_exit(status);
}
"""

WAIT_UNTIL_TU = """#define SHMEM_NO_DEPRECATION_WARNINGS
#include <shmem.h>
#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#  ifndef shmem_wait_until
#    error "C11 generic shmem_wait_until missing"
#  endif
#endif
#undef shmem_wait_until
void (*oshrs_wait_until_fn)(long *, int, long) = &shmem_wait_until;
void oshrs_probe_wait_until(long *ivar);
void oshrs_probe_wait_until(long *ivar) { shmem_wait_until(ivar, SHMEM_CMP_EQ, 0L); }
"""

MPP_TU = """#include <mpp/shmem.h>
#include <mpp/shmemx.h>
#ifndef OPENSHMEM_RS_SHMEM_H
#error "<mpp/shmem.h> did not include shmem.h"
#endif
#ifndef OPENSHMEM_RS_SHMEMX_H
#error "<mpp/shmemx.h> did not include shmemx.h"
#endif
int oshrs_probe_mpp(void);
int oshrs_probe_mpp(void) { return shmem_my_pe() + SHMEM_THREAD_FUNNELED; }
"""


def complex_h_tu(first):
    inc = ["#include <complex.h>", "#include <shmem.h>"]
    if not first:
        inc.reverse()
    return "\n".join(inc) + "\n" + complex_probe("c", lambda b: "%s complex" % b) + "\n"


def deprecated_names(surface):
    return {f["name"] for f in surface["functions"] if f["deprecated"]}


def tus(lang, want_generics, surface):
    """(name, source, flags, expect) for one mode. expect is None (compile
    clean), ("fail", needles) or ("warn", needles): every needle must
    appear in the diagnostics."""
    generics = surface["generics"]
    deprecated = deprecated_names(surface)
    others = {f["name"] for f in surface["functions"]} - deprecated
    optout = ["#define %s" % OPT_OUT, "#include <shmem.h>", DEPRECATED_CALL_TU.split("\n", 1)[1],
              address_probe(deprecated, "oshrs_probe_deprecated_addresses")]
    if want_generics:
        optout.append(generics_probe([g for g in generics if g["deprecated"]], "oshrs_probe_deprecated_generics"))
    each = "#include <shmem.h>\n" + address_probe(deprecated, "oshrs_probe_deprecated_addresses") + "\n"
    out = [("header", header_tu(lang, want_generics, generics), WARN, None),
           ("stdint_types", STDINT_TU, WARN, None),
           ("constants_14", CONSTANTS_14_TU, WARN, None),
           ("deprecated_warns", DEPRECATED_CALL_TU, ["-Werror=deprecated-declarations"],
            ("fail", ["shmem_int_fadd", "deprecated"])),
           ("deprecated_each", each, ["-Wdeprecated-declarations"],
            ("warn", sorted(deprecated))),
           ("not_deprecated", "#include <shmem.h>\n" + address_probe(others, "oshrs_probe_addresses") + "\n",
            WARN, None),
           ("deprecated_optout", "\n".join(optout) + "\n", WARN + ["-Werror=deprecated-declarations"], None),
           ("wait_until_addr", WAIT_UNTIL_TU, WARN, None),
           ("mpp", MPP_TU, WARN, None)]
    if want_generics:
        # -c, not -fsyntax-only: gcc's -Wreturn-type runs after parsing.
        out.append(("noreturn_global_exit", NORETURN_TU, WARN + [COMPILE], None))
    if lang == "c":
        out += [("user_names", USER_NAMES_TU, WARN, None),
                ("complex_h_first", complex_h_tu(True), WARN, None),
                ("complex_h_after", complex_h_tu(False), WARN, None)]
    return out


def run_matrix(inc, cc, cxx, quiet=False):
    surface = api()
    failures = []
    tmp = tempfile.mkdtemp(prefix="oshrs-matrix-")
    try:
        for mode, lang, std, want_generics in MODES:
            compiler = cxx if lang == "c++" else cc
            ext = ".cpp" if lang == "c++" else ".c"
            for name, src, flags, expect in tus(lang, want_generics, surface):
                path = os.path.join(tmp, "%s_%s%s" % (name, mode.replace("+", "x"), ext))
                with open(path, "w") as f:
                    f.write(src)
                out = ["-fsyntax-only"]
                if COMPILE in flags:
                    flags = [x for x in flags if x != COMPILE]
                    out = ["-c", "-o", path + ".o"]
                cmd = compiler + ["-x", lang, "-std=" + std] + flags + ["-I", inc] + out + [path]
                p = subprocess.run(cmd, capture_output=True, text=True)
                diag = (p.stdout + p.stderr).strip()
                # Compilers quote with ' or with typographic quotes.
                norm = diag.replace("\u2018", "'").replace("\u2019", "'")
                problem = None
                if expect is None:
                    if p.returncode != 0:
                        problem = "does not compile"
                else:
                    kind, needles = expect
                    if kind == "fail" and p.returncode == 0:
                        problem = "compiled, but must fail (%s under -Werror=deprecated-declarations)" \
                                  % ", ".join(needles)
                    elif kind == "warn" and p.returncode != 0:
                        problem = "does not compile"
                    else:
                        lost = [n for n in needles if n not in norm]
                        if kind == "warn":
                            # gcc's C++ front end quotes the declaration
                            # ('int _my_pe()'), the others the name.
                            warned = set()
                            for line in norm.splitlines():
                                if "is deprecated" in line:
                                    for q in re.findall(r"'([^']*)'", line):
                                        warned |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", q))
                            lost = [n for n in needles if n not in warned]
                        if lost:
                            problem = "diagnostics lack %d expected deprecation note(s): %s" % (
                                len(lost), ", ".join(lost[:8]) + (" ..." if len(lost) > 8 else ""))
                if not quiet:
                    verdict = "FAIL" if problem else "ok"
                    if expect and not problem:
                        verdict += (" (fails, as required)" if expect[0] == "fail"
                                    else " (%d deprecation warnings, as required)" % len(expect[1]))
                    print("%-6s %-20s %s -> %s" % (mode, name, " ".join(compiler + ["-std=" + std] + flags), verdict))
                if problem:
                    # The TU's own errors first, then other errors: the
                    # self-test's needles are in them.
                    lines = diag.splitlines()
                    lines.sort(key=lambda x: (not (x.startswith(path) and "error" in x), "error" not in x))
                    if len(lines) > 40:
                        lines = lines[:40] + ["... (%d more lines)" % (len(lines) - 40)]
                    failures.append("%s %s: %s:\n%s" % (mode, name, problem, "\n".join(lines)))
    finally:
        shutil.rmtree(tmp)
    return failures


# The generics' guard (shmem_global_exit's _Noreturn has the same #if line).
C11_GUARD = ("#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L\n"
             "#define _OSHRS_C11_FIRST(first, ...) first\n")
GNU_ATTR = "#    define SHMEM_DEPRECATED __attribute__((deprecated))\n"
CXX14_ATTR = "#  elif defined(__cplusplus) && __cplusplus >= 201402L\n#    define SHMEM_DEPRECATED [[deprecated]]\n"
# (description, file, old, new or None to delete the file, modes that must
# fail, substring every failure must contain[, COLLATERAL: substring each
# failing mode must show at least once])
COLLATERAL = "collateral"
MUTATIONS = [
    ("generics unguarded", "shmem.h", C11_GUARD, C11_GUARD.replace(C11_GUARD.split("\n")[0], "#if !defined(__cplusplus)"),
     {"c99"}, "defined in a non-C11 mode"),
    # The body is idempotent in C11 and C++, so there a header whose guard
    # never defines its macro still compiles twice; only the direct probe
    # catches it. (C99 also rejects the repeated shmem_ctx_t typedef.)
    ("include guard not defined", "shmem.h", "#define OPENSHMEM_RS_SHMEM_H\n", "",
     ALL, "include guard OPENSHMEM_RS_SHMEM_H not defined", COLLATERAL),
    ("<complex.h> included", "shmem.h", "#include <stddef.h>\n",
     "#include <stddef.h>\n#ifndef __cplusplus\n#include <complex.h>\n#endif\n",
     C, "complex"),
    ("helper not #undef'd", "shmem.h", "#undef _OSHRS_COMPLEXD\n", "", ALL, "helper macros"),
    ("broken generic table", "shmem.h", "      long long: shmem_longlong_put, \\\n",
     "      long long: shmem_long_put, \\\n", C11, "shmem_long_put"),
    ("broken ctx generic table", "shmem.h", "      long long: shmem_ctx_longlong_put, \\\n",
     "      long long: shmem_ctx_long_put, \\\n", C11, "shmem_ctx_long_put"),
    ("ctx dispatch on the wrong argument", "shmem.h", "#define _OSHRS_C11_FIRST(first, ...) first\n",
     "#define _OSHRS_C11_FIRST(first, ...) 0\n", C11, "header"),
    # The header's own fixed-width prototypes fail first now (clang stops
    # after 20 errors), so the needle is any <stdint.h> type name.
    ("<stdint.h> not included", "shmem.h", "#include <stdint.h>\n", "", ALL,
     re.compile(r"\bu?int(?:8|16|32|64)_t\b"), COLLATERAL),
    ("_SHMEM_ alias missing", "shmem.h", "#define _SHMEM_BCAST_SYNC_SIZE SHMEM_BCAST_SYNC_SIZE\n", "",
     ALL, "_SHMEM_BCAST_SYNC_SIZE missing"),
    ("_SHMEM_ alias drift", "shmem.h", "#define _SHMEM_CMP_GE SHMEM_CMP_GE\n", "#define _SHMEM_CMP_GE SHMEM_CMP_LT\n",
     ALL, "_SHMEM_CMP_GE differs from SHMEM_CMP_GE"),
    ("_SHMEM_ string length", "shmem.h", "#define _SHMEM_VENDOR_STRING SHMEM_VENDOR_STRING\n",
     "#define _SHMEM_VENDOR_STRING \"openshmem\"\n", ALL, "_SHMEM_VENDOR_STRING"),
    # Same length: only the C++ constexpr compare can see it (see the docstring).
    ("_SHMEM_ string bytes", "shmem.h", "#define _SHMEM_VENDOR_STRING SHMEM_VENDOR_STRING\n",
     "#define _SHMEM_VENDOR_STRING \"openshmem-rx\"\n", CXX, "_SHMEM_VENDOR_STRING differs"),
    ("thread level value", "shmem.h", "#define SHMEM_THREAD_MULTIPLE 3\n", "#define SHMEM_THREAD_MULTIPLE 4\n",
     ALL, "thread levels are not 0, 1, 2, 3"),
    ("version not 1.4", "shmem.h", "#define SHMEM_MINOR_VERSION 4\n", "#define SHMEM_MINOR_VERSION 3\n",
     ALL, "are not the 1.4 claim's 1/4"),
    ("_SHMEM_ version alias stale", "shmem.h", "#define _SHMEM_MINOR_VERSION SHMEM_MINOR_VERSION\n",
     "#define _SHMEM_MINOR_VERSION 3\n", ALL, "_SHMEM_MINOR_VERSION"),
    ("GNU deprecation attribute empty", "shmem.h", GNU_ATTR, "#    define SHMEM_DEPRECATED\n",
     ALL - {"c++14"}, "deprecated"),
    ("C++14 deprecation attribute empty", "shmem.h", CXX14_ATTR, CXX14_ATTR.replace(" [[deprecated]]", ""),
     {"c++14"}, "deprecated"),
    ("one routine not deprecated", "shmem.h", "SHMEM_DEPRECATED int shmem_int_fadd(", "int shmem_int_fadd(",
     ALL, "shmem_int_fadd"),
    ("1.4 routine deprecated", "shmem.h", "\nvoid shmem_sync_all(void);", "\nSHMEM_DEPRECATED void shmem_sync_all(void);",
     ALL, "not_deprecated"),
    ("opt-out ignored", "shmem.h", "#  if defined(SHMEM_NO_DEPRECATION_WARNINGS)", "#  if 0", ALL, "deprecated"),
    ("_Noreturn dropped", "shmem.h", "_Noreturn void shmem_global_exit(", "void shmem_global_exit(",
     C11, "noreturn_global_exit"),
    ("wait_until routine dropped", "shmem.h",
     "SHMEM_DEPRECATED void shmem_wait_until(long *ivar, int cmp, long cmp_value);\n", "", ALL, "shmem_wait_until"),
    ("mpp/shmem.h missing", "mpp/shmem.h", "#include <shmem.h>\n", None, ALL, "mpp"),
    ("mpp/shmemx.h wraps the wrong header", "mpp/shmemx.h", "#include <shmemx.h>\n", "#include <shmem.h>\n",
     ALL, "mpp"),
]


def mentions(text, needle):
    """A self-test needle is a substring or a compiled regex."""
    if isinstance(needle, re.Pattern):
        return needle.search(text) is not None
    return needle in text


def self_test(cc, cxx):
    failures = []
    # #153 gate note 2: a deprecated constant must be a `_SHMEM_*` spelling,
    # and the plain name is the spelling minus exactly one underscore.
    if deprecated_aliases([{"name": "_SHMEM_CMP_EQ", "deprecated": True},
                           {"name": "SHMEM_CMP_EQ", "deprecated": False}]) != ["SHMEM_CMP_EQ"]:
        failures.append("deprecated_aliases() does not strip exactly one leading underscore")
    for bad in ("__SHMEM_CMP_EQ", "SHMEM_OLD_NAME", "_shmem_cmp_eq"):
        try:
            deprecated_aliases([{"name": bad, "deprecated": True}])
            failures.append("deprecated_aliases() accepted %r" % bad)
            print("self-test %-34s -> FAIL (accepted)" % ("alias spelling " + bad))
        except SystemExit:
            print("self-test %-34s -> ok (rejected)" % ("alias spelling " + bad))
    pristine = run_matrix(INCLUDE, cc, cxx, quiet=True)
    if pristine:
        failures.append("pristine headers fail:\n" + "\n".join(pristine))
    tmp = tempfile.mkdtemp(prefix="oshrs-matrix-self-")
    try:
        for mutation in MUTATIONS:
            desc, fname, old, new, expect, needle = mutation[:6]
            # A mutation that breaks the header itself also breaks TUs other
            # than the probe aimed at it; then each mode must still show the
            # needle, in at least one of its failures.
            collateral = len(mutation) > 6 and mutation[6] == COLLATERAL
            inc = os.path.join(tmp, re.sub(r"\W+", "_", desc))
            shutil.copytree(INCLUDE, inc)
            path = os.path.join(inc, fname)
            text = open(path).read()
            if text.count(old) != 1:
                failures.append("%s: mutation anchor found %d times in %s" % (desc, text.count(old), fname))
                continue
            if new is None:
                os.remove(path)
            else:
                open(path, "w").write(text.replace(old, new, 1))
            got = run_matrix(inc, cc, cxx, quiet=True)
            modes = {g.split(" ", 1)[0] for g in got}
            if collateral:
                ok = modes == expect and all(any(mentions(g, needle) for g in got if g.split(" ", 1)[0] == m)
                                             for m in expect)
            else:
                ok = modes == expect and all(mentions(g, needle) for g in got)
            print("self-test %-34s -> %s (failed in %s)" % (desc, "ok" if ok else "FAIL",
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
