#!/usr/bin/env python3
"""Derive the v1.4 spec-example expected-fail list (#129). Do not hand-edit it.

Reads the pinned example sources (``git show v1.4:example_code/<file>`` from
``SPEC_DIR``, or ``--src`` after the harness has sha256-checked them), the
v1.4 inventory (``spec/shmem14-api.json``), ``spec/expected-missing.txt`` and
the current ``include/shmem.h``. An example is expected-fail when it uses a
1.4 API name the header cannot satisfy and the inventory says is unimplemented.
The name recorded is the identifier the compiler quotes, not a typed expansion
the macro would have selected, because a missing declaration fails at compile
and never reaches the linker.

A name is missing when it is used in the example and either:

* it is an inventory function, generic, constant or handle, or a type token
  that appears in an inventory prototype (``shmem_ctx_t``), and it is not
  declared in ``shmem.h``; or
* it is a generic the header does declare, but a call passes the context
  argument the non-ctx macro does not accept, and every ``shmem_ctx_*``
  target of that generic is in ``expected-missing.txt`` (the compiler then
  quotes the generic name: the macro invocation is rejected and the name is
  undeclared).

Each such name must be justified by ``expected-missing.txt`` (the function
itself, or every typed target of the generic) or, for a constant or the
``shmem_ctx_t`` typedef, by the inventory declaring it and the header not.
``--check`` fails if ``spec/expected-fail-examples14.txt`` disagrees, and if
``tools/spec_examples14.tsv``'s thread column disagrees with
``shmem_init_thread`` in the source. Nothing is fetched
(``GIT_NO_LAZY_FETCH=1``).
"""

import argparse
import json
import os
import re
import subprocess
import sys

COMMIT = "bc79f9a13a00452a8d4c87683d59213797722631"
IDENT = re.compile(r"\b((?:shmem|SHMEM)_[A-Za-z0-9_]+)\b")
TYPE_TOKEN = re.compile(r"\b(shmem_[A-Za-z0-9_]*_t)\b")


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


def param_count(prototype):
    """Parameter count of a C prototype, or 0 for ``(void)``."""
    inner = prototype[prototype.find("(") + 1:prototype.rfind(")")]
    inner = inner.strip()
    if not inner or inner == "void":
        return 0
    depth = 0
    count = 1
    for ch in inner:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            count += 1
    return count


def call_arg_counts(text, name):
    """Argument counts of each call ``name(...)`` (nested parens counted)."""
    counts = []
    i = 0
    key = name + "("
    while True:
        j = text.find(key, i)
        if j < 0:
            break
        # reject a longer identifier that merely ends with this name
        if j > 0 and (text[j - 1].isalnum() or text[j - 1] == "_"):
            i = j + 1
            continue
        k = j + len(key)
        depth = 1
        commas = 0
        while k < len(text) and depth:
            ch = text[k]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            elif ch == "," and depth == 1:
                commas += 1
            k += 1
        # empty argument list is 0; otherwise commas + 1
        body = text[j + len(key):k].strip()
        counts.append(0 if not body else commas + 1)
        i = k + 1
    return counts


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


def derive(sources, api, missing, declared):
    functions = {f["name"] for f in api["functions"]}
    generics = {g["name"]: g for g in api["generics"]}
    constants = {c["name"] for c in api["constants"]}
    handles = {h["name"] for h in api["handles"]}
    type_names = set()
    for item in list(api["functions"]) + list(api["generics"]):
        for key in ("prototype", "ctx_prototype"):
            proto = item.get(key) or ""
            type_names.update(TYPE_TOKEN.findall(proto))
    inventory_names = functions | set(generics) | constants | handles | type_names

    rows = []
    for filename in sorted(sources):
        raw = sources[filename]
        text = strip_comments(raw)
        used = sorted(set(IDENT.findall(text)))
        missing_names = []
        reasons = []
        for name in used:
            if name not in inventory_names and name not in missing:
                continue
            if name in generics and name in declared:
                non_ctx = param_count(generics[name]["prototype"])
                ctx_targets = [t["function"] for t in generics[name].get("ctx_types") or []]
                if any(n != non_ctx for n in call_arg_counts(text, name)) and ctx_targets \
                        and all(t in missing for t in ctx_targets):
                    missing_names.append(name)
                    reasons.append(
                        "%s is the context form (the header macro takes %d arguments); "
                        "every shmem_ctx_* target is in expected-missing.txt (%s)"
                        % (name, non_ctx, ctx_targets[0]))
                continue
            if name in declared:
                continue
            if name in missing:
                missing_names.append(name)
                reasons.append("%s is in expected-missing.txt and not declared" % name)
            elif name in generics:
                targets = [t["function"] for t in generics[name].get("types") or []]
                if targets and all(t in missing for t in targets):
                    missing_names.append(name)
                    reasons.append(
                        "%s is not declared; every typed target is in expected-missing.txt (%s)"
                        % (name, targets[0]))
            elif name in constants or name in handles or name in type_names:
                missing_names.append(name)
                reasons.append(
                    "%s is in the v1.4 inventory and not declared in shmem.h" % name)
        if not missing_names:
            continue
        # sort matches the harness: LC_ALL=C sort -u, comma-joined, no spaces
        names = ",".join(sorted(set(missing_names)))
        stem = filename[:-2]
        # one reason clause per name, in the same order as `names`
        by_name = {}
        for n, r in zip(missing_names, reasons):
            by_name.setdefault(n, r)
        reason = "; ".join(by_name[n] for n in names.split(","))
        rows.append((stem, "compile", names, reason))
    return rows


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
        "#           in LC_ALL=C order, no spaces. A compile failure quotes the",
        "#           name as written (a missing generic is not the typed target).",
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", help="directory of extracted example .c files")
    p.add_argument("--check", action="store_true",
                   help="exit 1 if the committed list or thread tags disagree")
    p.add_argument("--write", action="store_true", help="rewrite the committed list")
    args = p.parse_args()
    root = repo_root()
    if args.src:
        sources = load_sources(args.src)
    else:
        spec_dir = os.environ.get("SPEC_DIR")
        if not spec_dir:
            print("SPEC_DIR is not set and --src was not given", file=sys.stderr)
            return 2
        os.environ["GIT_NO_LAZY_FETCH"] = "1"
        sources = show_sources(spec_dir)
    api = json.load(open(os.path.join(root, "spec", "shmem14-api.json")))
    missing = load_missing(os.path.join(root, "spec", "expected-missing.txt"))
    declared = header_names(os.path.join(root, "include", "shmem.h"))
    rows = derive(sources, api, missing, declared)
    text = render(rows)
    dest = os.path.join(root, "spec", "expected-fail-examples14.txt")
    tsv = os.path.join(root, "tools", "spec_examples14.tsv")
    problems = thread_mismatches(tsv, sources)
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
