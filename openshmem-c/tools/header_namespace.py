#!/usr/bin/env python3
"""Check that shmem.h / shmemx.h expose only specification names.

Usage:
    tools/header_namespace.py              # check include/ (exit 1 on a leak)
    tools/header_namespace.py --self-test  # prove the check fails on leaks
    tools/header_namespace.py --include DIR --cc CC --cxx CXX

Language Bindings and Conformance: the C header "must contain only the
interfaces and constant names defined in this specification"; extensions
go in shmemx.h with the shmemx_ prefix. Under each language mode (C99,
C11, C17 and C11 with SHMEM_NO_DEPRECATION_WARNINGS defined, with $CC,
default `cc`; C++11 and C++14 with $CXX, default `c++`) the compiler itself
lists what a translation unit sees after `#include <shmem.h>`, and that is
diffed against a baseline TU that includes only the system headers shmem.h
is allowed to pull in (the mode's -D flags apply to both):

  * macros: `-dM -E` of both TUs. Every macro the header adds must be a
    spec constant, a deprecated `_SHMEM_*` spelling of one (deprecated
    since 1.3, library_constants.tex), a spec handle (each handle is also
    a macro for its value, so it works in a static initializer; #145), a
    C11 type-generic name (C11 and C17 only; absent in C99 and C++), or
    one of the reviewed implementation macros below. Every spec constant
    and handle must be defined. A baseline (libc) macro the header
    undefines or redefines also fails.
  * declarations: the header's own lines of the `-E` output, split into
    top-level declarations. Each must be one of
      - a plain function prototype whose name is a spec routine,
        optionally led by the deprecation attribute SHMEM_DEPRECATED
        expands to (`__attribute__((deprecated))`, or `[[deprecated]]` in
        C++14 / C23) or, for shmem_global_exit under C11, `_Noreturn`;
      - exactly `typedef struct shmem_ctx_opaque *shmem_ctx_t` (the spec
        type the context routines take; a distinct pointer type, so a C11
        generic can tell a context from a `TYPE *`);
      - exactly `extern const shmem_ctx_t <handle>` for a spec handle
        (library_handles.tex: link-time constants).
    Every routine, handle and type of the header surface must be declared;
    exactly the deprecated routines carry the attribute (none of them when
    SHMEM_NO_DEPRECATION_WARNINGS is defined); and exactly
    shmem_global_exit is `_Noreturn`, in C11 and later only.
    Anything else (another typedef, struct, enum, object, definition,
    attribute, ...) fails as unclassified, so a new kind of declaration has
    to be reviewed here before it can land.
  * headers: `-M` of both TUs. shmem.h may reach only the baseline's
    system headers, so a new #include of a libc header fails even when
    it would define no new macro.

Implementation macros (not spec names, allowed by review):
  * OPENSHMEM_RS_SHMEM_H, the include guard;
  * SHMEM_DEPRECATED and SHMEM_NO_DEPRECATION_WARNINGS (decision D3): the
    attribute macro on every deprecated routine and the program's opt-out;
  * in C11 modes only, _OSHRS_C11_FIRST, the argument splitter the context
    overloads of the C11 generics need (tools/gen_header.py says why).

shmemx.h is held to the same bar relative to shmem.h: everything it adds
starts with shmemx_ / SHMEMX_, apart from its include guard. The
<mpp/shmem.h> and <mpp/shmemx.h> wrappers must add nothing at all to what
shmem.h / shmemx.h define and declare.

Not checked: parameter names in the prototypes. They have prototype
scope and declare nothing a program can refer to, although a program
macro of the same name still expands inside them.

The spec names are the v1.4 inventory, spec/shmem14-api.json (functions,
generics, constants including the deprecated `_SHMEM_*` spellings the v1.4
library_constants.tex lists, handles), extracted from the v1.4 LaTeX by
tools/extract_spec.py. What shmem.h MUST define and declare is the header
surface (tools/inventory.py), which is that whole inventory since #128.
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
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # importing inventory must not leave tools/__pycache__
import inventory  # noqa: E402

INCLUDE = os.path.join(ROOT, "include")

# Names that are neither spec names nor reserved, allowed by review.
ALLOWLIST = {
    "OPENSHMEM_RS_SHMEM_H",  # include guard
    "SHMEM_DEPRECATED",  # D3: the attribute on every deprecated routine
    "SHMEM_NO_DEPRECATION_WARNINGS",  # D3: the program's opt-out (shmem.h only tests it)
}
# Allowed in the C11 modes only, next to the generics that expand to it.
C11_ALLOWLIST = {"_OSHRS_C11_FIRST"}
SHMEMX_ALLOWLIST = {"OPENSHMEM_RS_SHMEMX_H"}
OPT_OUT = "SHMEM_NO_DEPRECATION_WARNINGS"

# (mode, language, -std, baseline system headers, C11 generics expected, -D flags)
C_BASE = ["stddef.h", "stdint.h"]
CXX_BASE = ["stddef.h", "stdint.h", "complex"]
MODES = [
    ("c99", "c", "c99", C_BASE, False, []),
    ("c11", "c", "c11", C_BASE, True, []),
    ("c17", "c", "c17", C_BASE, True, []),
    ("c11-optout", "c", "c11", C_BASE, True, ["-D" + OPT_OUT]),
    ("c++11", "c++", "c++11", CXX_BASE, False, []),
    ("c++14", "c++", "c++14", CXX_BASE, False, []),
]
C_MODES = {m[0] for m in MODES if m[1] == "c"}
C11_MODES = {m[0] for m in MODES if m[4]}
ALL_MODES = {m[0] for m in MODES}
OPTOUT_MODES = {m[0] for m in MODES if "-D" + OPT_OUT in m[5]}

DEFINE_RE = re.compile(r"^#define ([A-Za-z_][A-Za-z0-9_]*)(\(.*?\))?(?: (.*))?$")
LINEMARK_RE = re.compile(r'^# \d+ "(.*)"')
PROTO_RE = re.compile(r"^(?P<ret>[A-Za-z_][A-Za-z0-9_\s\*]*?)\s*\b(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
                      r"\s*\((?P<params>[^()]*)\)$")
NOT_A_PROTO = re.compile(r"\b(typedef|struct|union|enum|static|inline|extern|__attribute__|_Static_assert"
                         r"|_Noreturn)\b|[{}=\[]")
# What SHMEM_DEPRECATED expands to (GNU attribute; C++14 / C23 attribute).
DEPRECATION_PREFIX = re.compile(r"^(?:__attribute__\s*\(\(\s*deprecated\s*\)\)|\[\[\s*deprecated\s*\]\])\s*")
NORETURN_PREFIX = re.compile(r"^_Noreturn\s+")
# The only typedef and handle declarations shmem.h may make.
TYPEDEFS = {"typedef struct shmem_ctx_opaque *shmem_ctx_t": "shmem_ctx_t"}
HANDLE_RE = re.compile(r"^extern const shmem_ctx_t (?P<name>[A-Za-z_][A-Za-z0-9_]*)$")


def spec_names():
    """(allowed, required): the 1.4 spec names, and the header surface.

    Each is a dict of name sets: functions / generics / constants /
    deprecated (the `_SHMEM_*` spellings) / handles; `required` also has
    deprecated_functions and types."""
    api = inventory.inventory()
    deprecated = {c["name"] for c in api["constants"] if c["deprecated"]}
    allowed = {"functions": {f["name"] for f in api["functions"]},
               "generics": {g["name"] for g in api["generics"]},
               "constants": {c["name"] for c in api["constants"]} - deprecated,
               "deprecated": deprecated,
               "handles": {h["name"] for h in api.get("handles", [])}}
    surface = inventory.header_surface()
    required = {"functions": {f["name"] for f in surface["functions"]},
                "deprecated_functions": {f["name"] for f in surface["functions"] if f["deprecated"]},
                "generics": {g["name"] for g in surface["generics"]},
                "constants": {c["name"] for c in surface["constants"]},
                "handles": {h["name"] for h in surface.get("handles", [])},
                "types": set(TYPEDEFS.values())}
    return allowed, required


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("%s failed (%d):\n%s" % (" ".join(cmd), p.returncode, p.stderr))
    return p.stdout


class TU:
    """One translation unit under one language mode."""

    def __init__(self, compiler, lang, std, inc, tmp, name, includes, defines=()):
        self.path = os.path.join(tmp, name + (".cpp" if lang == "c++" else ".c"))
        with open(self.path, "w") as f:
            f.write("".join("#include <%s>\n" % h for h in includes))
        self.base = compiler + ["-x", lang, "-std=" + std] + list(defines) + ["-I", inc]

    def macros(self):
        out = {}
        for line in run(self.base + ["-dM", "-E", self.path]).splitlines():
            m = DEFINE_RE.match(line)
            if m:
                out[m.group(1)] = (m.group(2) or "") + " " + (m.group(3) or "")
        return out

    def deps(self):
        text = run(self.base + ["-M", self.path]).replace("\\\n", " ")
        files = text.split(":", 1)[1].split()
        return {os.path.realpath(f) for f in files} - {os.path.realpath(self.path)}

    def own_text(self, header):
        """The -E output lines that came from `header` itself."""
        want = os.path.realpath(header)
        keep, cur = [], None
        for line in run(self.base + ["-E", self.path]).splitlines():
            m = LINEMARK_RE.match(line)
            if m:
                cur = os.path.realpath(m.group(1)) if not m.group(1).startswith("<") else None
                continue
            if cur == want:
                keep.append(line)
        return "\n".join(keep)


class Decls:
    """The classified top-level declarations of one header's text."""

    def __init__(self):
        self.names = []  # prototype names
        self.deprecated = set()  # prototypes led by the deprecation attribute
        self.noreturn = set()  # prototypes led by _Noreturn
        self.types = set()  # TYPEDEFS matched
        self.handles = set()  # HANDLE_RE matched
        self.odd = []  # unclassified


def declarations(text):
    """Split a header's preprocessed text into top-level declarations."""
    opened = len(re.findall(r'extern\s+"C"\s*\{', text))
    text = re.sub(r'extern\s+"C"\s*\{', " ", text)
    for _ in range(opened):  # drop the matching closers, last first
        i = text.rfind("}")
        if i >= 0:
            text = text[:i] + " " + text[i + 1:]
    d = Decls()
    depth, cur = 0, []

    def classify(decl):
        if decl in TYPEDEFS:
            d.types.add(TYPEDEFS[decl])
            return
        m = HANDLE_RE.match(decl)
        if m:
            d.handles.add(m.group("name"))
            return
        deprecated = noreturn = False
        m = DEPRECATION_PREFIX.match(decl)
        if m:
            deprecated, decl = True, decl[m.end():]
        m = NORETURN_PREFIX.match(decl)
        if m:
            noreturn, decl = True, decl[m.end():]
        m = PROTO_RE.match(decl)
        if m and not NOT_A_PROTO.search(decl):
            d.names.append(m.group("name"))
            if deprecated:
                d.deprecated.add(m.group("name"))
            if noreturn:
                d.noreturn.add(m.group("name"))
        else:
            d.odd.append(("__attribute__((deprecated)) " if deprecated else "")
                         + ("_Noreturn " if noreturn else "") + decl)

    for ch in text:
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        if ch == ";" and depth == 0:
            decl = re.sub(r"\s+", " ", "".join(cur)).strip()
            cur = []
            if decl:
                classify(decl)
            continue
        cur.append(ch)
    tail = re.sub(r"\s+", " ", "".join(cur)).strip()
    if tail:
        d.odd.append(tail)
    return d


def check(inc, cc, cxx, quiet=False):
    """Return the list of problems found for the headers in `inc`."""
    allowed_names, required = spec_names()
    functions, generics = allowed_names["functions"], allowed_names["generics"]
    constants, deprecated = allowed_names["constants"], allowed_names["deprecated"]
    handles = allowed_names["handles"]
    shmem_h = os.path.join(inc, "shmem.h")
    shmemx_h = os.path.join(inc, "shmemx.h")
    mpp = [(os.path.join(inc, "mpp", "shmem.h"), "mpp/shmem.h", "shmem.h"),
           (os.path.join(inc, "mpp", "shmemx.h"), "mpp/shmemx.h", "shmemx.h")]
    problems = []
    tmp = tempfile.mkdtemp(prefix="oshrs-ns-")
    try:
        for mode, lang, std, baseline, want_generics, defines in MODES:
            compiler = cxx if lang == "c++" else cc
            optout = "-D" + OPT_OUT in defines

            def tu(name, includes):
                return TU(compiler, lang, std, inc, tmp, "%s_%s" % (name, re.sub(r"\W", "x", mode)), includes,
                          defines)

            base, hdr, ext = tu("base", baseline), tu("shmem", ["shmem.h"]), tu("shmemx", ["shmemx.h"])
            try:
                bm, hm, xm = base.macros(), hdr.macros(), ext.macros()
                bd, hd, xd = base.deps(), hdr.deps(), ext.deps()
                h_text, x_text = hdr.own_text(shmem_h), ext.own_text(shmemx_h)
            except RuntimeError as e:
                problems.append("%s: preprocessing failed: %s" % (mode, e))
                continue
            p = []

            # shmem.h vs the libc baseline.
            added = set(hm) - set(bm)
            allowed = constants | deprecated | handles | ALLOWLIST
            if want_generics:
                allowed |= generics | C11_ALLOWLIST
            leaked = sorted(added - allowed)
            if leaked:
                p.append("shmem.h defines non-spec macros: %s" % ", ".join(leaked))
            missing = sorted((required["constants"] | required["handles"]
                              | (required["generics"] if want_generics else set()))
                             - added)
            if missing:
                p.append("shmem.h does not define spec names: %s" % ", ".join(missing))
            if not want_generics and added & generics:
                p.append("C11 generics defined outside C11+: %s" % ", ".join(sorted(added & generics)))
            gone = sorted(set(bm) - set(hm))
            if gone:
                p.append("shmem.h undefines baseline macros: %s" % ", ".join(gone))
            changed = sorted(k for k in set(bm) & set(hm) if bm[k] != hm[k])
            if changed:
                p.append("shmem.h redefines baseline macros: %s" % ", ".join(changed))
            extra_deps = sorted(hd - bd - {os.path.realpath(shmem_h)})
            if extra_deps:
                p.append("shmem.h includes headers beyond %s: %s" % (baseline, ", ".join(extra_deps)))
            d = declarations(h_text)
            nonspec = sorted(set(d.names) - functions)
            if nonspec:
                p.append("shmem.h declares non-spec routines: %s" % ", ".join(nonspec))
            undeclared = sorted(required["functions"] - set(d.names))
            if undeclared:
                p.append("shmem.h does not declare spec routines: %s" % ", ".join(undeclared))
            want_deprecated = set() if optout else required["deprecated_functions"]
            unmarked = sorted(want_deprecated - d.deprecated)
            if unmarked:
                p.append("deprecated routines declared without SHMEM_DEPRECATED: %s" % ", ".join(unmarked))
            wrongly = sorted(d.deprecated - want_deprecated)
            if wrongly:
                p.append("routines declared deprecated %s: %s"
                         % ("although %s is defined" % OPT_OUT if optout else "that the spec does not deprecate",
                            ", ".join(wrongly)))
            want_noreturn = {"shmem_global_exit"} if want_generics else set()
            if want_noreturn - d.noreturn:
                p.append("not declared _Noreturn under C11: %s" % ", ".join(sorted(want_noreturn - d.noreturn)))
            if d.noreturn - want_noreturn:
                p.append("declared _Noreturn %s: %s" % ("outside C11" if not want_generics else "against the spec",
                                                       ", ".join(sorted(d.noreturn - want_noreturn))))
            nonspec = sorted(d.handles - allowed_names["handles"])
            if nonspec:
                p.append("shmem.h declares non-spec handles: %s" % ", ".join(nonspec))
            undeclared = sorted(required["handles"] - d.handles)
            if undeclared:
                p.append("shmem.h does not declare spec handles: %s" % ", ".join(undeclared))
            undeclared = sorted(required["types"] - d.types)
            if undeclared:
                p.append("shmem.h does not declare spec types: %s" % ", ".join(undeclared))
            for decl in d.odd:
                p.append("shmem.h has an unclassified declaration (not a plain prototype): %s" % decl[:160])

            # shmemx.h vs shmem.h.
            def ext_name(n):
                return n.startswith(("shmemx_", "SHMEMX_")) or n in SHMEMX_ALLOWLIST

            x_added = sorted(n for n in set(xm) - set(hm) if not ext_name(n))
            if x_added:
                p.append("shmemx.h defines macros without the shmemx_ prefix: %s" % ", ".join(x_added))
            if set(hm) - set(xm):
                p.append("shmemx.h undefines shmem.h macros: %s" % ", ".join(sorted(set(hm) - set(xm))))
            x_deps = sorted(xd - hd - {os.path.realpath(shmemx_h)})
            if x_deps:
                p.append("shmemx.h includes headers beyond shmem.h: %s" % ", ".join(x_deps))
            xd_ = declarations(x_text)
            bad = sorted(n for n in xd_.names if not ext_name(n))
            if bad:
                p.append("shmemx.h declares routines without the shmemx_ prefix: %s" % ", ".join(bad))
            for decl in xd_.odd + sorted(xd_.types | xd_.handles):
                p.append("shmemx.h has an unclassified declaration: %s" % decl[:160])

            # <mpp/shmem.h>, <mpp/shmemx.h> vs what they wrap.
            for path, name, wrapped in mpp:
                if not os.path.exists(path):
                    p.append("%s does not exist" % name)
                    continue
                wm, wd = (hm, hd) if wrapped == "shmem.h" else (xm, xd)
                try:
                    w = tu(name.replace("/", "_").replace(".", "_"), [name])
                    mm, md, mt = w.macros(), w.deps(), w.own_text(path)
                except RuntimeError as e:
                    p.append("%s: preprocessing failed: %s" % (name, e))
                    continue
                if mm != wm:
                    p.append("%s defines macros %s does not (or not the same): %s"
                             % (name, wrapped, ", ".join(sorted(set(mm) ^ set(wm)) or
                                                       sorted(k for k in mm if mm[k] != wm.get(k)))))
                extra = sorted(md - wd - {os.path.realpath(path)})
                if extra or os.path.realpath(os.path.join(inc, wrapped)) not in md:
                    p.append("%s does not include exactly %s: extra %s" % (name, wrapped, ", ".join(extra)))
                if mt.strip():
                    p.append("%s has declarations of its own: %s" % (name, re.sub(r"\s+", " ", mt)[:160]))

            if not quiet:
                print("%-10s %s: %d prototypes (%d deprecated), %d macros added (%d constants, %d deprecated, "
                      "%d handles, %d generics, %d implementation) -> %s"
                      % (mode, " ".join(compiler + list(defines)), len(d.names), len(d.deprecated), len(added),
                         len(added & constants), len(added & deprecated), len(added & handles),
                         len(added & generics),
                         len(added & (ALLOWLIST | C11_ALLOWLIST)), "FAIL" if p else "ok"))
            problems += ["%s: %s" % (mode, x) for x in p]
    finally:
        shutil.rmtree(tmp)
    return problems


# (description, file, old, new, substring every resulting problem list must contain, modes)
GUARD = "#endif /* OPENSHMEM_RS_SHMEM_H */"
# The generics' guard (shmem_global_exit's _Noreturn has the same #if line).
C11_GUARD = ("#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L\n"
             "#define _OSHRS_C11_FIRST(first, ...) first\n")
NON_OPTOUT = ALL_MODES - OPTOUT_MODES
MUTATIONS = [
    ("non-spec macro", "shmem.h", GUARD, "#define OSHRS_LEAK 1\n" + GUARD, "non-spec macros: OSHRS_LEAK", ALL_MODES),
    ("helper macro not #undef'd", "shmem.h", "#undef _OSHRS_COMPLEXF\n", "", "non-spec macros: _OSHRS_COMPLEXF",
     ALL_MODES),
    ("<complex.h> included", "shmem.h", "#include <stddef.h>\n",
     "#include <stddef.h>\n#ifndef __cplusplus\n#include <complex.h>\n#endif\n", "complex", C_MODES),
    ("non-spec prototype", "shmem.h", "#ifdef __cplusplus\n} /* extern",
     "int shmem_bogus(void);\n#ifdef __cplusplus\n} /* extern", "non-spec routines: shmem_bogus", ALL_MODES),
    ("non-prototype declaration", "shmem.h", GUARD, "typedef int shmem_bogus_t;\n" + GUARD,
     "unclassified declaration", ALL_MODES),
    ("extra libc header", "shmem.h", "#include <stddef.h>\n", "#include <stddef.h>\n#include <setjmp.h>\n",
     "includes headers beyond", ALL_MODES),
    ("generics outside C11", "shmem.h", C11_GUARD, C11_GUARD.replace(C11_GUARD.split("\n")[0], "#if 1"),
     "C11 generics defined outside C11+", ALL_MODES - C11_MODES),
    ("spec constant dropped", "shmem.h", "#define SHMEM_CMP_GE 5\n", "", "does not define spec names: SHMEM_CMP_GE",
     ALL_MODES),
    ("1.4 constant dropped", "shmem.h", "#define SHMEM_THREAD_FUNNELED 1\n", "",
     "does not define spec names: SHMEM_THREAD_FUNNELED", ALL_MODES),
    ("unprefixed shmemx.h macro", "shmemx.h", "#endif /* OPENSHMEM_RS_SHMEMX_H */",
     "#define SHMEM_EXTRA 1\n#endif /* OPENSHMEM_RS_SHMEMX_H */", "without the shmemx_ prefix: SHMEM_EXTRA",
     ALL_MODES),
    ("surface prototype dropped", "shmem.h", "void shmem_quiet(void);\n", "",
     "does not declare spec routines: shmem_quiet", ALL_MODES),
    ("1.4 prototype dropped", "shmem.h", "void shmem_sync_all(void);\n", "",
     "does not declare spec routines: shmem_sync_all", ALL_MODES),
    ("second C11 helper", "shmem.h", "#define _OSHRS_C11_FIRST(first, ...) first\n",
     "#define _OSHRS_C11_FIRST(first, ...) first\n#define _OSHRS_C11_SECOND(a, b, ...) b\n",
     "non-spec macros: _OSHRS_C11_SECOND", C11_MODES),
    ("implementation-looking macro", "shmem.h", GUARD, "#define SHMEM_DEPRECATED_MSG(m)\n" + GUARD,
     "non-spec macros: SHMEM_DEPRECATED_MSG", ALL_MODES),
    ("ctx typedef changed", "shmem.h", "typedef struct shmem_ctx_opaque *shmem_ctx_t;",
     "typedef void *shmem_ctx_t;", "unclassified declaration", ALL_MODES),
    ("ctx typedef dropped", "shmem.h", "typedef struct shmem_ctx_opaque *shmem_ctx_t;\n", "",
     "does not declare spec types: shmem_ctx_t", ALL_MODES),
    ("handle not const", "shmem.h", "extern const shmem_ctx_t SHMEM_CTX_DEFAULT;",
     "extern shmem_ctx_t SHMEM_CTX_DEFAULT;", "unclassified declaration", ALL_MODES),
    ("handle dropped", "shmem.h", "extern const shmem_ctx_t SHMEM_CTX_DEFAULT;\n", "",
     "does not declare spec handles: SHMEM_CTX_DEFAULT", ALL_MODES),
    ("non-spec handle", "shmem.h", "extern const shmem_ctx_t SHMEM_CTX_DEFAULT;\n",
     "extern const shmem_ctx_t SHMEM_CTX_DEFAULT;\nextern const shmem_ctx_t SHMEM_CTX_BOGUS;\n",
     "non-spec handles: SHMEM_CTX_BOGUS", ALL_MODES),
    ("handle macro dropped", "shmem.h", "#define SHMEM_CTX_DEFAULT ((shmem_ctx_t) (uintptr_t) 1)\n", "",
     "does not define spec names: SHMEM_CTX_DEFAULT", ALL_MODES),
    ("non-spec handle macro", "shmem.h", "#define SHMEM_CTX_DEFAULT ((shmem_ctx_t) (uintptr_t) 1)\n",
     "#define SHMEM_CTX_DEFAULT ((shmem_ctx_t) (uintptr_t) 1)\n#define SHMEM_CTX_BOGUS ((shmem_ctx_t) (uintptr_t) 3)\n",
     "non-spec macros: SHMEM_CTX_BOGUS", ALL_MODES),
    ("deprecation attribute dropped", "shmem.h", "SHMEM_DEPRECATED int shmem_int_fadd(", "int shmem_int_fadd(",
     "without SHMEM_DEPRECATED: shmem_int_fadd", NON_OPTOUT),
    ("1.4 routine marked deprecated", "shmem.h", "\nint shmem_int_atomic_fetch_add(",
     "\nSHMEM_DEPRECATED int shmem_int_atomic_fetch_add(", "does not deprecate: shmem_int_atomic_fetch_add",
     NON_OPTOUT),
    ("opt-out ignored", "shmem.h", "#  if defined(SHMEM_NO_DEPRECATION_WARNINGS)", "#  if 0",
     "although SHMEM_NO_DEPRECATION_WARNINGS is defined", OPTOUT_MODES),
    ("_Noreturn dropped", "shmem.h", "_Noreturn void shmem_global_exit(", "void shmem_global_exit(",
     "not declared _Noreturn under C11: shmem_global_exit", C11_MODES),
    ("mpp wrapper adds a macro", "mpp/shmem.h", "#include <shmem.h>\n", "#include <shmem.h>\n#define MPP_EXTRA 1\n",
     "mpp/shmem.h defines macros", ALL_MODES),
    ("mpp wrapper declares", "mpp/shmemx.h", "#include <shmemx.h>\n",
     "#include <shmemx.h>\nint shmemx_bogus(void);\n", "mpp/shmemx.h has declarations", ALL_MODES),
]

# (description, file, old, new): edits the check must ACCEPT.
ACCEPTED = [
    ("spec routine redeclared", "shmem.h", "#ifdef __cplusplus\n} /* extern",
     "void shmem_sync_all(void);\n#ifdef __cplusplus\n} /* extern"),
    ("spec constant redefined", "shmem.h", GUARD, "#define SHMEM_SYNC_SIZE 16\n" + GUARD),
]


def self_test(cc, cxx):
    failures = []
    tmp = tempfile.mkdtemp(prefix="oshrs-ns-self-")
    try:
        pristine = check(INCLUDE, cc, cxx, quiet=True)
        if pristine:
            failures.append("pristine headers fail: %s" % pristine)
        for desc, fname, old, new, needle, expect in MUTATIONS:
            inc = os.path.join(tmp, re.sub(r"\W+", "_", desc))
            shutil.copytree(INCLUDE, inc)
            path = os.path.join(inc, fname)
            text = open(path).read()
            if text.count(old) != 1:
                failures.append("%s: mutation anchor found %d times in %s" % (desc, text.count(old), fname))
                continue
            open(path, "w").write(text.replace(old, new, 1))
            got = check(inc, cc, cxx, quiet=True)
            modes = {g.split(":", 1)[0] for g in got if needle in g}
            ok = modes == expect
            print("self-test %-30s -> %s (caught in %s)" % (desc, "ok" if ok else "FAIL", ", ".join(sorted(modes)) or "none"))
            if not ok:
                failures.append("%s: expected %r in modes %s, got %s" % (desc, needle, sorted(expect), got))
        for desc, fname, old, new in ACCEPTED:
            inc = os.path.join(tmp, re.sub(r"\W+", "_", desc))
            shutil.copytree(INCLUDE, inc)
            path = os.path.join(inc, fname)
            text = open(path).read()
            if old not in text:
                failures.append("%s: anchor not found in %s" % (desc, fname))
                continue
            open(path, "w").write(text.replace(old, new, 1))
            got = check(inc, cc, cxx, quiet=True)
            print("self-test %-30s -> %s (accepted)" % (desc, "FAIL" if got else "ok"))
            if got:
                failures.append("%s: a spec name was rejected: %s" % (desc, got))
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
    if "--self-test" in args:
        failures = self_test(cc, cxx)
    else:
        failures = check(INCLUDE, cc, cxx)
    for f in failures:
        print("FAIL: " + f)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
