#!/usr/bin/env python3
"""Check that shmem.h / shmemx.h expose only specification names.

Usage:
    tools/header_namespace.py              # check include/ (exit 1 on a leak)
    tools/header_namespace.py --self-test  # prove the check fails on leaks
    tools/header_namespace.py --include DIR --cc CC --cxx CXX

Language Bindings and Conformance: the C header "must contain only the
interfaces and constant names defined in this specification"; extensions
go in shmemx.h with the shmemx_ prefix. Under each language mode (C99,
C11, C17 with $CC, default `cc`; C++11 with $CXX, default `c++`) the
compiler itself lists what a translation unit sees after
`#include <shmem.h>`, and that is diffed against a baseline TU that
includes only the system headers shmem.h is allowed to pull in:

  * macros: `-dM -E` of both TUs. Every macro the header adds must be a
    spec constant, a deprecated `_SHMEM_*` spelling of one (deprecated
    since 1.3, library_constants.tex), a C11 type-generic name (C11 and
    C17 only; absent in C99 and C++), or the include guard. A baseline
    (libc) macro the header undefines or redefines also fails.
  * declarations: the header's own lines of the `-E` output, split into
    top-level declarations. Each must be a plain function prototype whose
    name is a spec routine, and every routine of the header surface must
    be declared.
    Anything else (typedef, struct, enum, object, definition, attribute,
    ...) fails as unclassified, so a new kind of declaration has to be
    reviewed here before it can land.
  * headers: `-M` of both TUs. shmem.h may reach only the baseline's
    system headers, so a new #include of a libc header fails even when
    it would define no new macro.

shmemx.h is held to the same bar relative to shmem.h: everything it adds
starts with shmemx_ / SHMEMX_, apart from its include guard.

Not checked: parameter names in the prototypes. They have prototype
scope and declare nothing a program can refer to, although a program
macro of the same name still expands inside them.

The spec names are the v1.4 inventory, spec/shmem14-api.json (functions,
generics, constants including the deprecated `_SHMEM_*` spellings the v1.4
library_constants.tex lists), extracted from the v1.4 LaTeX by
tools/extract_spec.py: any of them may appear in shmem.h. What shmem.h
MUST define and declare is the header surface (tools/inventory.py), which
is still the frozen v1.3 inventory until the 1.4 header slice (#128).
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
ALLOWLIST = {"OPENSHMEM_RS_SHMEM_H"}
SHMEMX_ALLOWLIST = {"OPENSHMEM_RS_SHMEMX_H"}

# (mode, language, -std, baseline system headers, C11 generics expected)
MODES = [
    ("c99", "c", "c99", ["stddef.h", "stdint.h"], False),
    ("c11", "c", "c11", ["stddef.h", "stdint.h"], True),
    ("c17", "c", "c17", ["stddef.h", "stdint.h"], True),
    ("c++11", "c++", "c++11", ["stddef.h", "stdint.h", "complex"], False),
]

DEFINE_RE = re.compile(r"^#define ([A-Za-z_][A-Za-z0-9_]*)(\(.*?\))?(?: (.*))?$")
LINEMARK_RE = re.compile(r'^# \d+ "(.*)"')
PROTO_RE = re.compile(r"^(?P<ret>[A-Za-z_][A-Za-z0-9_\s\*]*?)\s*\b(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
                      r"\s*\((?P<params>[^()]*)\)$")
NOT_A_PROTO = re.compile(r"\b(typedef|struct|union|enum|static|inline|__attribute__|_Static_assert)\b|[{}=\[]")


def spec_names():
    """(allowed, required): the 1.4 spec names, and the header surface.

    Each is a dict with functions / generics / constants / deprecated
    (the `_SHMEM_*` spellings) sets."""
    api = inventory.inventory()
    deprecated = {c["name"] for c in api["constants"] if c["deprecated"]}
    allowed = {"functions": {f["name"] for f in api["functions"]},
               "generics": {g["name"] for g in api["generics"]},
               "constants": {c["name"] for c in api["constants"]} - deprecated,
               "deprecated": deprecated}
    surface = inventory.header_surface()
    required = {"functions": {f["name"] for f in surface["functions"]},
                "generics": {g["name"] for g in surface["generics"]},
                "constants": {c["name"] for c in surface["constants"]}}
    return allowed, required


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("%s failed (%d):\n%s" % (" ".join(cmd), p.returncode, p.stderr))
    return p.stdout


class TU:
    """One translation unit under one language mode."""

    def __init__(self, compiler, lang, std, inc, tmp, name, includes):
        self.path = os.path.join(tmp, name + (".cpp" if lang == "c++" else ".c"))
        with open(self.path, "w") as f:
            f.write("".join("#include <%s>\n" % h for h in includes))
        self.base = compiler + ["-x", lang, "-std=" + std, "-I", inc]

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


def declarations(text):
    """Split a header's preprocessed text into top-level declarations.

    Returns (prototype names, unclassified declarations)."""
    opened = len(re.findall(r'extern\s+"C"\s*\{', text))
    text = re.sub(r'extern\s+"C"\s*\{', " ", text)
    for _ in range(opened):  # drop the matching closers, last first
        i = text.rfind("}")
        if i >= 0:
            text = text[:i] + " " + text[i + 1:]
    names, odd = [], []
    depth, cur = 0, []
    for ch in text:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        if ch == ";" and depth == 0:
            decl = re.sub(r"\s+", " ", "".join(cur)).strip()
            cur = []
            if not decl:
                continue
            m = PROTO_RE.match(decl)
            if m and not NOT_A_PROTO.search(decl):
                names.append(m.group("name"))
            else:
                odd.append(decl)
            continue
        cur.append(ch)
    tail = re.sub(r"\s+", " ", "".join(cur)).strip()
    if tail:
        odd.append(tail)
    return names, odd


def check(inc, cc, cxx, quiet=False):
    """Return the list of problems found for the headers in `inc`."""
    allowed_names, required = spec_names()
    functions, generics = allowed_names["functions"], allowed_names["generics"]
    constants, deprecated = allowed_names["constants"], allowed_names["deprecated"]
    shmem_h = os.path.join(inc, "shmem.h")
    shmemx_h = os.path.join(inc, "shmemx.h")
    problems = []
    tmp = tempfile.mkdtemp(prefix="oshrs-ns-")
    try:
        for mode, lang, std, baseline, want_generics in MODES:
            compiler = cxx if lang == "c++" else cc

            def tu(name, includes):
                return TU(compiler, lang, std, inc, tmp, "%s_%s" % (name, mode.replace("+", "x")), includes)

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
            allowed = constants | deprecated | ALLOWLIST | (generics if want_generics else set())
            leaked = sorted(added - allowed)
            if leaked:
                p.append("shmem.h defines non-spec macros: %s" % ", ".join(leaked))
            missing = sorted((required["constants"] | (required["generics"] if want_generics else set()))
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
            names, odd = declarations(h_text)
            nonspec = sorted(set(names) - functions)
            if nonspec:
                p.append("shmem.h declares non-spec routines: %s" % ", ".join(nonspec))
            undeclared = sorted(required["functions"] - set(names))
            if undeclared:
                p.append("shmem.h does not declare spec routines: %s" % ", ".join(undeclared))
            for d in odd:
                p.append("shmem.h has an unclassified declaration (not a plain prototype): %s" % d[:160])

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
            x_names, x_odd = declarations(x_text)
            bad = sorted(n for n in x_names if not ext_name(n))
            if bad:
                p.append("shmemx.h declares routines without the shmemx_ prefix: %s" % ", ".join(bad))
            for d in x_odd:
                p.append("shmemx.h has an unclassified declaration: %s" % d[:160])

            if not quiet:
                print("%-6s %s: %d prototypes, %d macros added (%d constants, %d deprecated, "
                      "%d generics, guard) -> %s"
                      % (mode, " ".join(compiler), len(names), len(added), len(added & constants),
                         len(added & deprecated), len(added & generics), "FAIL" if p else "ok"))
            problems += ["%s: %s" % (mode, x) for x in p]
    finally:
        shutil.rmtree(tmp)
    return problems


# (description, file, old, new, substring every resulting problem list must contain)
GUARD = "#endif /* OPENSHMEM_RS_SHMEM_H */"
C11_GUARD = "#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L"
MUTATIONS = [
    ("non-spec macro", "shmem.h", GUARD, "#define OSHRS_LEAK 1\n" + GUARD, "non-spec macros: OSHRS_LEAK"),
    ("helper macro not #undef'd", "shmem.h", "#undef _OSHRS_COMPLEXF\n", "", "non-spec macros: _OSHRS_COMPLEXF"),
    ("<complex.h> included", "shmem.h", "#include <stddef.h>\n",
     "#include <stddef.h>\n#ifndef __cplusplus\n#include <complex.h>\n#endif\n", "complex"),
    ("non-spec prototype", "shmem.h", "#ifdef __cplusplus\n} /* extern",
     "int shmem_bogus(void);\n#ifdef __cplusplus\n} /* extern", "non-spec routines: shmem_bogus"),
    ("non-prototype declaration", "shmem.h", GUARD, "typedef int shmem_bogus_t;\n" + GUARD,
     "unclassified declaration"),
    ("extra libc header", "shmem.h", "#include <stddef.h>\n", "#include <stddef.h>\n#include <setjmp.h>\n",
     "includes headers beyond"),
    ("generics outside C11", "shmem.h", C11_GUARD, "#if 1", "C11 generics defined outside C11+"),
    ("spec constant dropped", "shmem.h", "#define SHMEM_CMP_GE 5\n", "", "does not define spec names: SHMEM_CMP_GE"),
    ("unprefixed shmemx.h macro", "shmemx.h", "#endif /* OPENSHMEM_RS_SHMEMX_H */",
     "#define SHMEM_EXTRA 1\n#endif /* OPENSHMEM_RS_SHMEMX_H */", "without the shmemx_ prefix: SHMEM_EXTRA"),
    ("surface prototype dropped", "shmem.h", "void shmem_quiet(void);\n", "",
     "does not declare spec routines: shmem_quiet"),
]

# (description, file, old, new): edits the check must ACCEPT. A 1.4 name is a
# spec name even before the header surface declares it (#128 adds them).
ACCEPTED = [
    ("1.4 routine declared", "shmem.h", "#ifdef __cplusplus\n} /* extern",
     "void shmem_sync_all(void);\n#ifdef __cplusplus\n} /* extern"),
    ("1.4 constant defined", "shmem.h", GUARD, "#define SHMEM_SYNC_SIZE 16\n" + GUARD),
]


def self_test(cc, cxx):
    failures = []
    tmp = tempfile.mkdtemp(prefix="oshrs-ns-self-")
    try:
        pristine = check(INCLUDE, cc, cxx, quiet=True)
        if pristine:
            failures.append("pristine headers fail: %s" % pristine)
        for desc, fname, old, new, needle in MUTATIONS:
            inc = os.path.join(tmp, re.sub(r"\W+", "_", desc))
            shutil.copytree(INCLUDE, inc)
            path = os.path.join(inc, fname)
            text = open(path).read()
            if old not in text:
                failures.append("%s: mutation anchor not found in %s" % (desc, fname))
                continue
            open(path, "w").write(text.replace(old, new, 1))
            got = check(inc, cc, cxx, quiet=True)
            modes = {g.split(":", 1)[0] for g in got if needle in g}
            # Every mode must catch a mode-independent leak; the generics
            # leak is only observable where generics are not expected.
            expect = {"c99", "c++11"} if desc == "generics outside C11" else {m[0] for m in MODES}
            if desc == "<complex.h> included":
                expect = {"c99", "c11", "c17"}
            ok = modes == expect
            print("self-test %-28s -> %s (caught in %s)" % (desc, "ok" if ok else "FAIL", ", ".join(sorted(modes)) or "none"))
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
            print("self-test %-28s -> %s (accepted)" % (desc, "FAIL" if got else "ok"))
            if got:
                failures.append("%s: a 1.4 spec name was rejected: %s" % (desc, got))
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
