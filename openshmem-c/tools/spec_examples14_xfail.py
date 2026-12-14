#!/usr/bin/env python3
"""Derive the v1.4 spec-example expected-fail list (#129). Do not hand-edit it.

Reads the pinned example sources (``git show v1.4:example_code/<file>`` from
``SPEC_DIR``, or ``--src`` after the harness has sha256-checked them), the
v1.4 inventory (``spec/shmem14-api.json``), ``spec/expected-missing.txt``,
the ``shmem.h`` that ``bin/oshcc`` compiles against, and the exports of the
``libopenshmem`` it links. Each example gets at most one entry, decided in
this order:

* stage ``compile`` when it uses a v1.4 name the header does not declare:
  an inventory function, generic, constant or handle, or a type token of an
  inventory prototype (``shmem_ctx_t``). The names are the identifiers the
  compiler quotes (a missing generic is quoted as written, not as the typed
  routine it would have selected). A function must be in
  ``expected-missing.txt``, a generic must have every typed target there,
  and a constant or type must simply be absent from the header. The example
  is compiled anyway and must FAIL to compile, or the model is wrong.
* otherwise stage ``link``: the example is compiled to an object with
  ``bin/oshcc`` and the harness's own ``cflags`` (read from
  ``spec_examples.sh``; the same compiler, ``-c``, the same ``shmem.h``),
  and its undefined symbols (``nm -u``) that are v1.4 inventory symbols
  (functions and handles, i.e. the names ``symbol_audit.py`` audits) and
  are not exported by the library are the names. Generic selection is the
  compiler's: nothing is inferred from source text. Every such name must be
  in ``expected-missing.txt``. A referenced inventory symbol the library
  exports is never listed, and one that is also in ``expected-missing.txt``
  is reported (that list is stale; ``symbol_audit.py`` agrees).

An example that fails to compile although the header declares every name it
uses, or that references a ``shmem_*``/``SHMEM_*`` symbol outside the
inventory the library does not export, is a problem, not an entry. The
list does not depend on ``THREAD_LEVEL``: ``shmem_ctx`` (thread column
``MULTIPLE``) is derived like every other example, because the harness
compiles every example with the same flags at every level; a FUNNELED run
defers it and a MULTIPLE run judges its entry.

Requirements: a C compiler (``bin/oshcc`` uses ``OSHCC_CC``/``CC``/``cc``),
``nm``, and a built ``libopenshmem.so`` (or ``.a``), found the way
``bin/oshcc`` finds it: ``OSHMEM_LIBDIR``, else ``target/release``, else
``target/debug`` at the workspace root; ``--lib`` overrides. The header is
``OSHMEM_INCDIR`` or ``include/``, as for ``oshcc``. So ``--check`` runs
wherever the harness can build (CI after ``cargo build``), not on a bare
checkout. ``--check`` also fails if ``tools/spec_examples14.tsv``'s thread
column disagrees with ``shmem_init_thread`` in the source. Nothing is
fetched (``GIT_NO_LAZY_FETCH=1``). Exit 0 = agree, 1 = a problem, 2 = a
missing input.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

COMMIT = "bc79f9a13a00452a8d4c87683d59213797722631"
IDENT = re.compile(r"\b((?:shmem|SHMEM)_[A-Za-z0-9_]+)\b")
TYPE_TOKEN = re.compile(r"\b(shmem_[A-Za-z0-9_]*_t)\b")
SPEC_PREFIX = re.compile(r"^_?(?:shmem|SHMEM)_")
CFLAGS_LINE = re.compile(r"^cflags=\((.*)\)\s*$", re.M)
TEXT = ("T", "W")
DATA = ("D", "B", "R", "G", "S", "V")


class InputError(Exception):
    """A missing input (exit 2), as opposed to a disagreement (exit 1)."""


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//.*?$", " ", text, flags=re.M)


def load_missing(path):
    names = set()
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(line)
    return names


def header_names(path):
    return set(IDENT.findall(open(path).read()))


def harness_cflags(root):
    """The compile flags of spec_examples.sh (its `cflags=(...)` array)."""
    script = os.path.join(root, "tools", "spec_examples.sh")
    found = CFLAGS_LINE.findall(open(script).read())
    if len(found) != 1:
        raise InputError("%s: expected exactly one `cflags=(...)` line, found %d"
                         % (script, len(found)))
    return shlex.split(found[0])


def library_path(root, explicit):
    """libopenshmem the way bin/oshcc resolves it (OSHMEM_LIBDIR, release, debug)."""
    if explicit:
        if not os.path.exists(explicit):
            raise InputError("--lib %s does not exist" % explicit)
        return explicit
    libdir = os.environ.get("OSHMEM_LIBDIR")
    dirs = [libdir] if libdir else [os.path.join(root, "..", "target", d)
                                    for d in ("release", "debug")]
    for d in dirs:
        for name in ("libopenshmem.so", "libopenshmem.a"):
            path = os.path.join(d, name)
            if os.path.exists(path):
                return os.path.normpath(path)
    raise InputError("no libopenshmem.so/.a in %s: build openshmem-c first (or set "
                     "OSHMEM_LIBDIR / --lib); the link-stage names are the symbols it "
                     "does not export" % " or ".join(os.path.normpath(d) for d in dirs))


def exported_symbols(lib):
    """Defined global text + data symbols (symbol_audit.py's view of the library)."""
    cmd = ["nm", "-D", "--defined-only", lib] if lib.endswith(".so") \
        else ["nm", "-g", "--defined-only", lib]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    names = set()
    for parts in (line.split() for line in out.splitlines()):
        if len(parts) == 3 and parts[1] in TEXT + DATA:
            names.add(parts[2])
    return names


class Compiler:
    """Compile one example to an object the way spec_examples.sh does."""

    def __init__(self, root, cflags, work):
        self.oshcc = os.path.join(root, "bin", "oshcc")
        self.cflags = cflags
        self.work = work

    def compile(self, stem, text):
        """(ok, first error line, undefined symbols of the object)."""
        src = os.path.join(self.work, stem + ".c")
        obj = os.path.join(self.work, stem + ".o")
        log = os.path.join(self.work, stem + ".compile.log")
        with open(src, "w", encoding="utf-8") as f:
            f.write(text)
        env = dict(os.environ, LC_ALL="C")
        res = subprocess.run([self.oshcc] + self.cflags + ["-c", "-o", obj, src],
                             capture_output=True, text=True, env=env)
        with open(log, "w") as f:
            f.write(res.stdout + res.stderr)
        if res.returncode != 0:
            first = next((l for l in (res.stdout + res.stderr).splitlines() if "error:" in l),
                         "rc=%d" % res.returncode)
            return False, first, set()
        out = subprocess.run(["nm", "-u", obj], capture_output=True, text=True,
                             check=True).stdout
        undefined = {line.split()[-1] for line in out.splitlines() if line.strip()}
        return True, None, undefined


def show_sources(spec_dir):
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    listing = subprocess.check_output(
        ["git", "-C", spec_dir, "ls-tree", "--name-only", COMMIT, "example_code/"],
        env=env, text=True)
    out = {}
    for path in listing.splitlines():
        if not path.endswith(".c"):
            continue
        blob = subprocess.check_output(
            ["git", "-C", spec_dir, "show", "%s:%s" % (COMMIT, path)],
            env=env)
        out[os.path.basename(path)] = blob.decode("utf-8", "replace")
    return out


def load_sources(src_dir):
    out = {}
    for name in sorted(os.listdir(src_dir)):
        if name.endswith(".c"):
            out[name] = open(os.path.join(src_dir, name), encoding="utf-8",
                             errors="replace").read()
    return out


def compile_stage(text, api, missing, declared):
    """(names, reasons) the header cannot declare, as the compiler quotes them."""
    functions = {f["name"] for f in api["functions"]}
    generics = {g["name"]: g for g in api["generics"]}
    constants = {c["name"] for c in api["constants"]}
    handles = {h["name"] for h in api["handles"]}
    type_names = set()
    for item in list(api["functions"]) + list(api["generics"]):
        for key in ("prototype", "ctx_prototype"):
            type_names.update(TYPE_TOKEN.findall(item.get(key) or ""))
    inventory_names = functions | set(generics) | constants | handles | type_names
    found = {}
    for name in sorted(set(IDENT.findall(strip_comments(text)))):
        if name in declared or (name not in inventory_names and name not in missing):
            continue
        if name in missing:
            found[name] = "%s is in expected-missing.txt and not declared" % name
        elif name in generics:
            targets = [t["function"] for t in generics[name].get("types") or []]
            if targets and all(t in missing for t in targets):
                found[name] = ("%s is not declared; every typed target is in "
                               "expected-missing.txt (%s)" % (name, targets[0]))
        elif name in constants or name in handles or name in type_names:
            found[name] = "%s is in the v1.4 inventory and not declared in shmem.h" % name
    return found


def derive(sources, api, missing, declared, exported, compiler):
    """(rows, problems). rows = (stem, stage, names, reason), sorted by stem."""
    symbols = {f["name"] for f in api["functions"]} | {h["name"] for h in api["handles"]}
    rows, problems = [], []
    for filename in sorted(sources):
        stem = filename[:-2]
        text = sources[filename]
        found = compile_stage(text, api, missing, declared)
        ok, error, undefined = compiler.compile(stem, text)
        if found:
            if ok:
                problems.append("%s: the header lacks %s, but the example compiles "
                                "(the compile-stage model is wrong)"
                                % (stem, ",".join(sorted(found))))
            names = sorted(found)  # Python's str order is LC_ALL=C byte order
            rows.append((stem, "compile", ",".join(names),
                         "; ".join(found[n] for n in names)))
            continue
        if not ok:
            problems.append("%s: fails to compile although shmem.h declares every v1.4 "
                            "name it uses: %s" % (stem, error))
            continue
        referenced = undefined & symbols
        unresolved = sorted(referenced - exported)
        for name in sorted(referenced & exported & missing):
            problems.append("%s: references %s, which libopenshmem exports but "
                            "expected-missing.txt lists (stale; see symbol_audit.py)"
                            % (stem, name))
        for name in sorted(undefined - symbols - exported):
            if SPEC_PREFIX.match(name):
                problems.append("%s: references %s, which is not a v1.4 inventory "
                                "symbol and is not exported" % (stem, name))
        outside = [n for n in unresolved if n not in missing]
        for name in outside:
            problems.append("%s: references %s, which libopenshmem does not export and "
                            "expected-missing.txt does not list (a regression; see "
                            "symbol_audit.py)" % (stem, name))
        if not unresolved:
            continue
        rows.append((stem, "link", ",".join(unresolved),
                     "the object references %d v1.4 symbol%s that libopenshmem does not "
                     "export, each listed in expected-missing.txt"
                     % (len(unresolved), "" if len(unresolved) == 1 else "s")))
    return rows, problems


def render(rows):
    lines = [
        "# OpenSHMEM 1.4 spec examples (example_code/ at bc79f9a) that do not",
        "# pass yet. Generated by tools/spec_examples14_xfail.py — do not edit",
        "# by hand. spec_examples.sh (SPEC_VERSION=1.4) fails if this file",
        "# disagrees with a fresh derivation, if a listed example passes, or if",
        "# an unlisted example fails. Later slices delete a line by landing the",
        "# symbol (delete it from expected-missing.txt in the same commit) and",
        "# re-running this script; do not delete a line the derivation still emits.",
        "#",
        "# Format: <example> <stage> <names> <reason>",
        "#   stage = compile | link | run",
        "#   names = the identifiers the compiler or linker reports, comma-joined",
        "#           in LC_ALL=C order, no spaces. compile: a v1.4 name shmem.h",
        "#           does not declare, as written. link: the undefined symbols",
        "#           of the example's object (nm -u, the compiler's own generic",
        "#           selection) that libopenshmem does not export.",
        "# shmem_ctx is listed but not judged by the default FUNNELED run: the",
        "# table tags it MULTIPLE and spec_examples.sh defers it (slice 27, #152).",
        "",
    ]
    for stem, stage, names, reason in rows:
        lines.append("%s %s %s %s" % (stem, stage, names, reason))
    lines.append("")
    return "\n".join(lines)


def thread_mismatches(tsv_path, sources):
    """TSV thread column must match shmem_init_thread in the source."""
    wanted = {}
    for line in open(tsv_path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if not parts[0].endswith(".c"):
            continue
        wanted[parts[0][:-2]] = parts[-1]
    problems = []
    for filename, text in sources.items():
        stem = filename[:-2]
        calls = re.findall(r"shmem_init_thread\s*\(\s*(SHMEM_THREAD_[A-Z]+)", text)
        expect = calls[0].replace("SHMEM_THREAD_", "") if calls else "-"
        got = wanted.get(stem)
        if got != expect:
            problems.append("%s: table thread %s, source requests %s" % (stem, got, expect))
    for stem, level in wanted.items():
        if stem + ".c" not in sources and level != "-":
            problems.append("%s: table tags %s but the source was not read" % (stem, level))
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", help="directory of extracted example .c files")
    p.add_argument("--lib", help="libopenshmem.so/.a whose exports decide the link stage")
    p.add_argument("--work", help="directory for the objects and compile logs "
                                  "(default: a temporary directory)")
    p.add_argument("--check", action="store_true",
                   help="exit 1 if the committed list or thread tags disagree")
    p.add_argument("--write", action="store_true", help="rewrite the committed list")
    args = p.parse_args()
    root = repo_root()
    try:
        if args.src:
            sources = load_sources(args.src)
        else:
            spec_dir = os.environ.get("SPEC_DIR")
            if not spec_dir:
                raise InputError("SPEC_DIR is not set and --src was not given")
            os.environ["GIT_NO_LAZY_FETCH"] = "1"
            sources = show_sources(spec_dir)
        api = json.load(open(os.path.join(root, "spec", "shmem14-api.json")))
        missing = load_missing(os.path.join(root, "spec", "expected-missing.txt"))
        incdir = os.environ.get("OSHMEM_INCDIR") or os.path.join(root, "include")
        declared = header_names(os.path.join(incdir, "shmem.h"))
        cflags = harness_cflags(root)
        lib = library_path(root, args.lib)
        exported = exported_symbols(lib)
    except (InputError, OSError, subprocess.CalledProcessError) as e:
        print("spec_examples14_xfail: %s" % e, file=sys.stderr)
        return 2
    print("spec_examples14_xfail: %s; library %s (%d defined symbols)"
          % (" ".join(cflags), lib, len(exported)), file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="xfail14-") as tmp:
        work = args.work or tmp
        os.makedirs(work, exist_ok=True)
        rows, problems = derive(sources, api, missing, declared, exported,
                                Compiler(root, cflags, work))
    text = render(rows)
    dest = os.path.join(root, "spec", "expected-fail-examples14.txt")
    tsv = os.path.join(root, "tools", "spec_examples14.tsv")
    problems += thread_mismatches(tsv, sources)
    if args.check:
        got = open(dest).read() if os.path.exists(dest) else ""
        if got != text:
            print("expected-fail-examples14.txt does not match the derivation", file=sys.stderr)
            problems.append("list drift")
    if args.write:
        with open(dest, "w") as f:
            f.write(text)
        print("wrote %s (%d entries)" % (dest, len(rows)))
    for problem in problems:
        print("FAIL: " + problem, file=sys.stderr)
    if not args.check and not args.write:
        sys.stdout.write(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
