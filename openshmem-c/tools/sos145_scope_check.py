#!/usr/bin/env python3
"""sos145_scope_check.py — check spec/sos145-scope.txt against the cached
Sandia OpenSHMEM (SOS) v1.4.5 tarball (#130, slice 04 of #126).

spec/sos145-scope.txt classes every file under test/unit/ and
test/spec-example/ of SOS v1.4.5 for the OpenSHMEM 1.4 claim. This script is
its gate. It reads the tarball in memory: nothing is extracted to disk,
compiled or run, and it never downloads anything.

Usage:
  sos145_scope_check.py               full check; needs the cached tarball
  sos145_scope_check.py --no-tarball  only the checks that need no tarball
                                      (CI has no SOS tarball)
  sos145_scope_check.py --self-test   a synthetic tarball plus mutations; each
                                      mutation must make the check fail
Options: --scope FILE (default spec/sos145-scope.txt), --tarball FILE.
Environment: SOS_TARBALL, SOS_CACHE (same meaning as in tools/sos_tests.sh).
The default tarball is $SOS_CACHE/SOS-v1.4.5.tar.gz, and SOS_CACHE defaults
to ${XDG_CACHE_HOME:-~/.cache}/openshmem-rs/sos-v1.4.5.
Exit status: 0 = OK, 1 = a check failed, 2 = setup error (no scope file, no
tarball, or no pin in sos_tests.sh).

Scope file format: `<dir>/<file> <sha256> <class> <reason...>`. Blank lines
and lines that start with `#` are ignored. <dir> is `unit` or
`spec-example`.

Checks that need no tarball:
  * every line is well formed: a known dir, a bare file name, 64-hex sha256,
    a known class and a non-empty reason; no file is listed twice;
  * there are 118 unit lines and 16 spec-example lines;
  * the classes #130 pins: unit/query_thread.c is in-scope; mt_a2a.c,
    mt_contention.c, mt_lock.c, mt_lock_test.c, mt_membar.c, threading.c,
    thread_wait.c and web.c are needs-multiple; unit/asym_alloc.c is
    non-conforming (a judgement the rules cannot re-derive). Also pinned: SOS
    spec-example/shmem_ctx.c is needs-multiple (line 49 requests
    SHMEM_THREAD_MULTIPLE), and spec-example/shmem_ctx_pipelined_reduce.c is
    in-scope (it calls shmem_init);
  * a non-conforming line cites the spec section it violates (a `§`).

Checks that need the tarball:
  * its sha256 and its git-archive commit id equal the v1.4.5 pin in
    tools/sos_tests.sh, which is the only copy of the pin;
  * the scope file lists exactly the files that test/unit/ and
    test/spec-example/ hold. These are the entries sos_tests.sh sees (plain
    files directly in the directory). Each file's sha256 must match its line;
  * each file's class is re-derived from its source and must match the line:
      Makefile.am, *.h                         -> not-a-test
      *.cpp                                    -> cxx
      *.f90                                    -> fortran
      *.c including <shmemx.h> or naming a
        shmemx_* identifier in live code       -> needs-shmemx
      *.c calling shmem_init_thread(SHMEM_THREAD_MULTIPLE, ...) in live code
                                               -> needs-multiple
      *.c without main(), listed in a <prog>_SOURCES of the directory's
        Makefile.am                            -> the class of <prog>'s main
                                                  source
      *.c without main(), in no _SOURCES       -> not-a-test
      any other *.c                            -> in-scope or non-conforming
    "Live code" is the source with comments, string and character literals
    removed, and with the branches of #ifdef/#if defined(...) dropped for the
    macros sos_tests.sh never defines (ENABLE_SHMEMX_TESTS, TEST_PSHMEM,
    ENABLE_DEPRECATED_TESTS). A branch on any other condition is kept;
  * every shmem_*/SHMEM_*/_SHMEM_*/pshmem_* identifier in the live code of an
    in-scope or non-conforming file is a v1.4 name from
    spec/shmem14-api.json (routines, typed variants, generics, constants,
    the handle), or the type shmem_ctx_t. Names built by `##` token pasting
    are not seen, so this check is a lower bound.
non-conforming is a judgement the rules cannot make; it is accepted only for
a file the rules would otherwise class in-scope.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import tarfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # openshmem-c/
TAG = "v1.4.5"
TOP = "SOS-1.4.5/test"
DIRS = ("unit", "spec-example")
CLASSES = (
    "in-scope",
    "needs-multiple",
    "needs-shmemx",
    "cxx",
    "fortran",
    "not-a-test",
    "non-conforming",
)
EXPECTED_COUNTS = {"unit": 118, "spec-example": 16}
REQUIRED = {
    "unit/query_thread.c": "in-scope",
    # Judgement, not re-derived: the rules would class this in-scope.
    "unit/asym_alloc.c": "non-conforming",
    "unit/mt_a2a.c": "needs-multiple",
    "unit/mt_contention.c": "needs-multiple",
    "unit/mt_lock.c": "needs-multiple",
    "unit/mt_lock_test.c": "needs-multiple",
    "unit/mt_membar.c": "needs-multiple",
    "unit/threading.c": "needs-multiple",
    "unit/thread_wait.c": "needs-multiple",
    "unit/web.c": "needs-multiple",
    "spec-example/shmem_ctx.c": "needs-multiple",
    "spec-example/shmem_ctx_pipelined_reduce.c": "in-scope",
}
# Macros whose #if branches the FUNNELED run drops. sos_tests.sh never
# defines these three. unit145 does pass -DSHMEM_NO_DEPRECATION_WARNINGS
# (no source branch on it) and -DENABLE_THREADS for query_thread.c only;
# that branch is kept, so query_thread stays in-scope.
UNDEFINED = ("ENABLE_SHMEMX_TESTS", "TEST_PSHMEM", "ENABLE_DEPRECATED_TESTS")
# v1.4 type names; spec/shmem14-api.json does not list types.
SPEC_TYPES = {"shmem_ctx_t"}


class SetupError(Exception):
    """A missing input: exit 2, not a check failure."""


# ------------------------------------------------------------- the scope file
def parse_scope(text):
    """Return ({path: (sha, cls, reason)}, [errors])."""
    entries, errors = {}, []
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 3)
        if len(parts) < 4:
            errors.append(f"line {n}: want <dir>/<file> <sha256> <class> <reason>, got {s!r}")
            continue
        path, sha, cls, reason = parts
        d, _, name = path.partition("/")
        if d not in DIRS or not name or "/" in name:
            errors.append(f"line {n}: {path!r} is not <unit|spec-example>/<file>")
            continue
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            errors.append(f"line {n}: {path}: {sha!r} is not a sha256")
            continue
        if cls not in CLASSES:
            errors.append(f"line {n}: {path}: unknown class {cls!r} (want one of {', '.join(CLASSES)})")
            continue
        if path in entries:
            errors.append(f"line {n}: {path} is listed twice")
            continue
        entries[path] = (sha, cls, reason.strip())
    return entries, errors


def file_checks(entries, expected_counts, required):
    errors = []
    for d, want in expected_counts.items():
        got = sum(1 for p in entries if p.split("/", 1)[0] == d)
        if got != want:
            errors.append(f"{d}: {got} lines, want {want}")
    for path, want in required.items():
        got = entries.get(path, (None, None, None))[1]
        if got != want:
            errors.append(f"{path}: class {got or '(missing)'}, #130 pins {want}")
    for path, (_, cls, reason) in entries.items():
        if cls == "non-conforming" and "§" not in reason:
            errors.append(f"{path}: a non-conforming line must cite the spec section it violates (§...)")
    return errors


# ---------------------------------------------------------------- the tarball
def read_pin(sos_tests_sh):
    """The (commit, sha256) sos_tests.sh pins for tag v1.4.5."""
    pins = set(
        re.findall(
            r"tag=v1\.4\.5\s*\n\s*commit=([0-9a-f]{40})\s*\n\s*tar_sha256=([0-9a-f]{64})",
            sos_tests_sh,
        )
    )
    if len(pins) != 1:
        raise SetupError(f"tools/sos_tests.sh: want exactly one {TAG} pin, found {len(pins)}")
    return pins.pop()


def load_tarball(data, pin_commit, pin_sha):
    """Return {<dir>/<file>: bytes}; raises ValueError on a pin mismatch."""
    got = hashlib.sha256(data).hexdigest()
    if got != pin_sha:
        raise ValueError(f"tarball sha256 {got} does not match the pinned {pin_sha}")
    tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:gz")
    commit = tf.pax_headers.get("comment", "")
    if commit != pin_commit:
        raise ValueError(f"tarball was archived from commit {commit or '?'!r}, not {pin_commit}")
    files = {}
    for m in tf.getmembers():
        for d in DIRS:
            pre = f"{TOP}/{d}/"
            if m.name.startswith(pre) and "/" not in m.name[len(pre):] and m.name != pre:
                if not m.isfile():
                    raise ValueError(f"{m.name}: not a regular file")
                fh = tf.extractfile(m)
                if fh is None:
                    raise ValueError(f"{m.name}: cannot read")
                files[f"{d}/{m.name[len(pre):]}"] = fh.read()
    return files


# ------------------------------------------------------------ the derivation
def strip_comments_and_literals(text):
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * text.count("\n", i, j) or " ")
            i = j
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + c)
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _cond(kw, rest):
    """True/False when the directive tests one UNDEFINED macro, else None."""
    rest = rest.strip()
    if kw in ("ifdef", "ifndef"):
        mac = rest.split()[0] if rest.split() else ""
        if mac in UNDEFINED:
            return kw == "ifndef"
        return None
    m = re.fullmatch(r"(!?)\s*defined\s*\(?\s*(\w+)\s*\)?", rest)
    if m and m.group(2) in UNDEFINED:
        return m.group(1) == "!"
    return None


def live_code(src):
    """Source minus comments, literals and branches of UNDEFINED macros."""
    text = strip_comments_and_literals(src)
    out, stack, active = [], [], True  # stack: [parent_active, state]
    for line in text.splitlines():
        m = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if not m:
            if active:
                out.append(line)
            continue
        kw, rest = m.groups()
        if kw in ("if", "ifdef", "ifndef"):
            state = _cond(kw, rest)
            stack.append([active, state])
            active = active and state is not False
        elif not stack:
            continue
        elif kw == "elif":
            parent, state = stack[-1]
            if state is True or state == "done":
                stack[-1][1], active = "done", False
            else:
                stack[-1][1], active = None, parent
        elif kw == "else":
            parent, state = stack[-1]
            if state is True or state == "done":
                active = False
            elif state is False:
                active = parent
            else:
                active = parent
        else:  # endif
            active = stack.pop()[0]
    return "\n".join(out)


def makefile_sources(makefile_text):
    """{source file: [program, ...]} from the <prog>_SOURCES lines."""
    joined = re.sub(r"\\\n", " ", makefile_text)
    owners = {}
    for m in re.finditer(r"^(\w+)_SOURCES\s*=\s*(.*)$", joined, re.M):
        for f in m.group(2).split():
            owners.setdefault(f, []).append(m.group(1))
    return owners


SHMEMX_RE = re.compile(r"#\s*include\s*[<\"]shmemx\.h[>\"]|\bshmemx_\w+")
MULTIPLE_RE = re.compile(r"\bshmem_init_thread\s*\(\s*SHMEM_THREAD_MULTIPLE\b")
MAIN_RE = re.compile(r"\bmain\s*\(")
NAME_RE = re.compile(r"\b(?:_?SHMEM_\w+|shmem_\w+|pshmem_\w+)\b")


def spec_names(api):
    names = set(SPEC_TYPES)
    for key in ("functions", "generics", "constants", "handles"):
        for e in api.get(key, []):
            names.add(e["name"])
            for t in (e.get("types") or []) + (e.get("ctx_types") or []):
                names.add(t["function"])
    return names


def derive(files, v14_names):
    """{path: (set of allowed classes, evidence)}, plus [errors]."""
    raw, errors, live = {}, [], {}
    owners = {d: makefile_sources(files.get(f"{d}/Makefile.am", b"").decode("utf-8", "replace")) for d in DIRS}
    for path, data in files.items():
        d, name = path.split("/", 1)
        src = data.decode("utf-8", "replace").replace("\r\n", "\n")
        if name == "Makefile.am" or name.endswith(".h"):
            raw[path] = ({"not-a-test"}, "build script or header")
        elif name.endswith(".cpp"):
            raw[path] = ({"cxx"}, "C++ source")
        elif name.endswith(".f90"):
            raw[path] = ({"fortran"}, "Fortran source")
        elif name.endswith(".c"):
            code = live[path] = live_code(src)
            shmemx = SHMEMX_RE.search(code)
            if shmemx:
                raw[path] = ({"needs-shmemx"}, f"live {shmemx.group(0)!r}")
            elif MULTIPLE_RE.search(code):
                raw[path] = ({"needs-multiple"}, "calls shmem_init_thread(SHMEM_THREAD_MULTIPLE, ...)")
            elif not MAIN_RE.search(code):
                progs = owners[d].get(name, [])
                mains = sorted(
                    {
                        f"{d}/{f}"
                        for p in progs
                        for f, ps in owners[d].items()
                        if p in ps and f != name and f.endswith(".c")
                    }
                )
                raw[path] = (("helper", mains), f"no main(); a source of {', '.join(progs)}") if progs else (
                    {"not-a-test"},
                    "no main() and in no _SOURCES",
                )
            else:
                bad = sorted({t for t in NAME_RE.findall(code) if t not in v14_names})
                if bad:
                    errors.append(f"{path}: live code names non-v1.4 identifier(s) {', '.join(bad)}")
                raw[path] = ({"in-scope", "non-conforming"}, "C test using only v1.4 names")
        else:
            errors.append(f"{path}: unknown file type")
            raw[path] = (set(), "unknown file type")
    out = {}
    for path, (allowed, why) in raw.items():
        if isinstance(allowed, tuple):
            mains = [m for m in allowed[1] if m in raw and not isinstance(raw[m][0], tuple)]
            if len(mains) != 1:
                errors.append(f"{path}: {why}, but its program has {len(mains)} main sources")
                allowed = set()
            else:
                allowed = {c for c in raw[mains[0]][0] if c != "non-conforming"}
                why += f" (class of {mains[0]})"
        out[path] = (allowed, why)
    return out, errors


def tarball_checks(entries, files, v14_names):
    errors = []
    for p in sorted(set(files) - set(entries)):
        errors.append(f"{p}: in the tarball, but the scope file lacks it")
    for p in sorted(set(entries) - set(files)):
        errors.append(f"{p}: in the scope file, but not in the tarball")
    for p in sorted(set(entries) & set(files)):
        got = hashlib.sha256(files[p]).hexdigest()
        if got != entries[p][0]:
            errors.append(f"{p}: sha256 {got} does not match the scope file's {entries[p][0]}")
    derived, derr = derive(files, v14_names)
    errors += derr
    for p in sorted(set(entries) & set(derived)):
        allowed, why = derived[p]
        cls = entries[p][1]
        if cls not in allowed:
            want = " or ".join(sorted(allowed)) or "nothing"
            errors.append(f"{p}: classed {cls}, the source says {want} ({why})")
    return errors


# ------------------------------------------------------------------- driver
def check(scope_text, files, v14_names, expected_counts=EXPECTED_COUNTS, required=REQUIRED):
    """All checks; files=None skips the tarball ones. Returns [errors]."""
    entries, errors = parse_scope(scope_text)
    errors += file_checks(entries, expected_counts, required)
    if files is not None:
        errors += tarball_checks(entries, files, v14_names)
    return errors, entries


def summary(entries):
    lines = []
    for d in DIRS:
        counts = {}
        for p, (_, cls, _) in entries.items():
            if p.split("/", 1)[0] == d:
                counts[cls] = counts.get(cls, 0) + 1
        total = sum(counts.values())
        body = ", ".join(f"{counts[c]} {c}" for c in CLASSES if c in counts)
        lines.append(f"  {d}: {total} files: {body}")
    return "\n".join(lines)


def run(args):
    scope = args.scope or os.path.join(HERE, "spec", "sos145-scope.txt")
    if not os.path.isfile(scope):
        raise SetupError(f"{scope} does not exist")
    with open(scope, encoding="utf-8") as f:
        scope_text = f.read()
    with open(os.path.join(HERE, "spec", "shmem14-api.json"), encoding="utf-8") as f:
        v14 = spec_names(json.load(f))
    files = None
    if not args.no_tarball:
        with open(os.path.join(HERE, "tools", "sos_tests.sh"), encoding="utf-8") as f:
            pin_commit, pin_sha = read_pin(f.read())
        cache = os.environ.get("SOS_CACHE") or os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "openshmem-rs", f"sos-{TAG}"
        )
        tarball = args.tarball or os.environ.get("SOS_TARBALL") or os.path.join(cache, f"SOS-{TAG}.tar.gz")
        if not os.path.isfile(tarball):
            raise SetupError(f"{tarball} does not exist (this check never downloads; see tools/sos_tests.sh)")
        with open(tarball, "rb") as f:
            data = f.read()
        try:
            files = load_tarball(data, pin_commit, pin_sha)
        except ValueError as e:
            raise SetupError(f"{tarball}: {e}") from e
        print(f"sos: {TAG} @ {pin_commit[:7]} ({tarball}, sha256 and commit id verified)")
    errors, entries = check(scope_text, files, v14)
    for e in errors:
        print(f"FAIL: {e}")
    print(f"{os.path.relpath(scope)}:")
    print(summary(entries))
    if files is None:
        print("tarball checks SKIPPED (--no-tarball): coverage, sha256 and class derivation not checked")
    print("sos145_scope_check: " + ("FAIL" if errors else "OK"))
    return 1 if errors else 0


# ---------------------------------------------------------------- self-test
def _tarball(members, commit):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": commit}) as tf:
        for path, data in members.items():
            ti = tarfile.TarInfo(f"{TOP}/{path}")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def self_test():
    commit = "c" * 40
    main = "int main(void) { shmem_init(); %s shmem_finalize(); return 0; }\n"
    members = {
        "unit/Makefile.am": b"helper_test_SOURCES = helper_test.c helper.c \\\n\thelper.h\n",
        "unit/plain.c": (
            "#include <shmem.h>\n/* shmemx_wtime() in a comment */\n" + main % 'puts("shmemx_x");'
        ).encode(),
        "unit/guarded.c": (
            "#include <shmem.h>\n#ifdef ENABLE_SHMEMX_TESTS\n#include <shmemx.h>\n#define X() shmemx_wtime()\n"
            "#else\n#define X()\n#endif\n" + main % "X(); shmem_int_atomic_add(0, 1, 0);"
        ).encode(),
        "unit/ext.c": ("#include <shmem.h>\n#include <shmemx.h>\n" + main % "shmemx_wtime();").encode(),
        "unit/mt.c": (
            "int main(void) { int tl; shmem_init_thread(SHMEM_THREAD_MULTIPLE, &tl); return 0; }\n"
        ).encode(),
        "unit/funneled.c": (
            "int main(void) { int tl; shmem_init_thread(SHMEM_THREAD_FUNNELED, &tl); return 0; }\n"
        ).encode(),
        "unit/helper_test.c": b"int main(void) { int t; shmem_init_thread(SHMEM_THREAD_MULTIPLE, &t); }\n",
        "unit/helper.c": b"#include \"helper.h\"\nvoid h(void) { shmem_quiet(); }\n",
        "unit/helper.h": b"void h(void);\n",
        "unit/x.cpp": b"int main() { return 0; }\n",
        "unit/y.f90": b"program y\nend program y\n",
        "unit/asym.c": (main % "shmem_malloc(shmem_my_pe() + 1);").encode(),
        "spec-example/Makefile.am": b"check_PROGRAMS = ctx\n",
        "spec-example/ctx.c": (main % "shmem_ctx_t c; shmem_ctx_create(0, &c);").encode(),
    }
    sha = {p: hashlib.sha256(d).hexdigest() for p, d in members.items()}
    classes = {
        "unit/Makefile.am": "not-a-test",
        "unit/plain.c": "in-scope",
        "unit/guarded.c": "in-scope",
        "unit/ext.c": "needs-shmemx",
        "unit/mt.c": "needs-multiple",
        "unit/funneled.c": "in-scope",
        "unit/helper_test.c": "needs-multiple",
        "unit/helper.c": "needs-multiple",
        "unit/helper.h": "not-a-test",
        "unit/x.cpp": "cxx",
        "unit/y.f90": "fortran",
        "unit/asym.c": "non-conforming",
        "spec-example/Makefile.am": "not-a-test",
        "spec-example/ctx.c": "in-scope",
    }
    reasons = {"unit/asym.c": "differing sizes (§shmem_malloc)"}

    def scope_of(cls_map, extra=""):
        return (
            "# synthetic\n"
            + "".join(f"{p} {sha[p]} {c} {reasons.get(p, 'r')}\n" for p, c in cls_map.items())
            + extra
        )

    counts = {"unit": 12, "spec-example": 2}
    required = {"unit/funneled.c": "in-scope", "unit/mt.c": "needs-multiple"}
    v14 = {
        "shmem_init",
        "shmem_finalize",
        "shmem_init_thread",
        "SHMEM_THREAD_MULTIPLE",
        "SHMEM_THREAD_FUNNELED",
        "shmem_int_atomic_add",
        "shmem_quiet",
        "shmem_malloc",
        "shmem_my_pe",
        "shmem_ctx_create",
    } | SPEC_TYPES
    data = _tarball(members, commit)
    pin = hashlib.sha256(data).hexdigest()

    def run_case(scope_text, tar_members=None, pin_sha=pin, pin_commit=commit, req=required):
        tar_data = data if tar_members is None else _tarball(tar_members, commit)
        if tar_members is not None and pin_sha == pin:
            pin_sha = hashlib.sha256(tar_data).hexdigest()
        try:
            files = load_tarball(tar_data, pin_commit, pin_sha)
        except ValueError as e:
            return [str(e)]
        return check(scope_text, files, v14, counts, req)[0]

    failures = 0

    def expect(label, errors, needle):
        nonlocal failures
        if needle is None:
            ok = not errors
        else:
            ok = any(needle in e for e in errors)
        print(f"{'ok  ' if ok else 'FAIL'} {label}" + ("" if ok else f": got {errors}"))
        failures += not ok

    def flip(path, cls):
        m = dict(classes)
        m[path] = cls
        return scope_of(m)

    good = scope_of(classes)
    expect("baseline passes", run_case(good), None)
    m = dict(classes)
    del m["unit/plain.c"]
    expect("a missing line fails", run_case(scope_of(m)), "the scope file lacks it")
    expect(
        "an extra line fails",
        run_case(scope_of(classes, f"unit/ghost.c {'0' * 64} in-scope r\n")),
        "not in the tarball",
    )
    expect("a wrong sha256 fails", run_case(good.replace(sha["unit/plain.c"], "0" * 64)), "does not match")
    expect("a duplicate line fails", run_case(good + f"unit/plain.c {sha['unit/plain.c']} in-scope r\n"), "twice")
    expect("an unknown class fails", run_case(flip("unit/plain.c", "maybe")), "unknown class")
    expect("shmemx file as in-scope fails", run_case(flip("unit/ext.c", "in-scope")), "needs-shmemx")
    expect("guarded shmemx is not needs-shmemx", run_case(flip("unit/guarded.c", "needs-shmemx")), "classed")
    expect("shmemx in a comment or string is ignored", run_case(flip("unit/plain.c", "needs-shmemx")), "classed")
    expect("MULTIPLE file as in-scope fails", run_case(flip("unit/helper_test.c", "in-scope")), "needs-multiple")
    expect(
        "FUNNELED is not needs-multiple",
        run_case(flip("unit/funneled.c", "needs-multiple"), req={}),
        "classed needs-multiple, the source says in-scope",
    )
    expect("a pinned class is enforced", run_case(flip("unit/mt.c", "in-scope")), "#130 pins")
    expect("helper takes its program's class", run_case(flip("unit/helper.c", "not-a-test")), "helper_test.c")
    expect("C++ as in-scope fails", run_case(flip("unit/x.cpp", "in-scope")), "cxx")
    expect("Fortran as in-scope fails", run_case(flip("unit/y.f90", "in-scope")), "fortran")
    expect("header as in-scope fails", run_case(flip("unit/helper.h", "in-scope")), "not-a-test")
    reasons["unit/asym.c"] = "no section"
    expect("non-conforming without § fails", run_case(scope_of(classes)), "cite the spec")
    reasons["unit/asym.c"] = "differing sizes (§shmem_malloc)"
    expect("non-conforming on a shmemx file fails", run_case(flip("unit/ext.c", "non-conforming")), "needs-shmemx")
    m15 = dict(members)
    m15["unit/plain.c"] = (main % "shmem_team_split_strided(0);").encode()
    new_sha = hashlib.sha256(m15["unit/plain.c"]).hexdigest()
    expect(
        "a non-v1.4 name in an in-scope file fails",
        run_case(good.replace(sha["unit/plain.c"], new_sha), m15),
        "non-v1.4 identifier(s) shmem_team_split_strided",
    )
    m16 = dict(members)
    m16["unit/new.c"] = (main % "").encode()
    expect("a new tarball file fails", run_case(good, m16), "unit/new.c: in the tarball")
    expect("a tarball pin mismatch fails", run_case(good, pin_sha="0" * 64), "does not match the pinned")
    expect("a commit id mismatch fails", run_case(good, pin_commit="d" * 40), "archived from commit")
    m = dict(classes)
    del m["spec-example/ctx.c"]
    expect("--no-tarball: a wrong count fails", check(scope_of(m), None, v14, counts, required)[0], "1 lines, want 2")
    expect(
        "read_pin finds the v1.4.5 pin",
        [] if read_pin(open(os.path.join(HERE, "tools", "sos_tests.sh"), encoding="utf-8").read()) else ["no pin"],
        None,
    )
    # The real scope file's pinned classes, tarball-free (CI runs this).
    real = os.path.join(HERE, "spec", "sos145-scope.txt")
    if not os.path.isfile(real):
        print(f"FAIL {real} does not exist")
        print("self-test: FAIL")
        return 1
    with open(real, encoding="utf-8") as f:
        real_text = f.read()
    with open(os.path.join(HERE, "spec", "shmem14-api.json"), encoding="utf-8") as f:
        real_v14 = spec_names(json.load(f))
    expect("real scope file: tarball-free checks pass", check(real_text, None, real_v14)[0], None)
    for path, new in (("unit/query_thread.c", "needs-multiple"), ("unit/web.c", "in-scope"),
                      ("spec-example/shmem_ctx.c", "in-scope"),
                      ("unit/asym_alloc.c", "in-scope")):
        mutated = re.sub(rf"^({re.escape(path)}\s+\S+\s+)\S+", rf"\g<1>{new}", real_text, flags=re.M)
        expect(f"real scope file: {path} as {new} fails", check(mutated, None, real_v14)[0], "#130 pins")
    dropped = re.sub(r"^unit/hello\.c\s.*\n", "", real_text, flags=re.M)
    expect("real scope file: a dropped line fails", check(dropped, None, real_v14)[0], "117 lines, want 118")
    print(f"self-test: {'FAIL' if failures else 'OK'}")
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scope")
    ap.add_argument("--tarball")
    ap.add_argument("--no-tarball", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    try:
        return self_test() if args.self_test else run(args)
    except SetupError as e:
        print(f"FAIL: {e}")
        print("sos145_scope_check: FAIL")
        return 2


if __name__ == "__main__":
    sys.exit(main())
