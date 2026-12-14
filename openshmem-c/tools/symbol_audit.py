#!/usr/bin/env python3
"""Audit libopenshmem's exported symbols against the OpenSHMEM 1.4 inventory.

Usage:
    tools/symbol_audit.py <path/to/libopenshmem.so> [--verbose]

Reads every function and handle in spec/shmem14-api.json (extracted from the
v1.4 LaTeX by tools/extract_spec.py), lists the library's defined dynamic
symbols (`nm -D --defined-only`: text symbols for functions, data symbols
for handles such as SHMEM_CTX_DEFAULT), and compares:

  * a spec symbol that is missing and NOT in spec/expected-missing.txt
    -> FAIL (a regression: something that was exported no longer is);
  * a symbol in spec/expected-missing.txt that IS exported
    -> FAIL (the list is stale: delete the line in the same change that
       implements the symbol, so the list only ever shrinks);
  * a line of spec/expected-missing.txt that is not a 1.4 symbol, or that
    appears twice -> FAIL;
  * a defined `shmem_*` function or `SHMEM_*` data symbol the 1.4
    inventory does not contain
    -> FAIL (shmem.h/libopenshmem must carry only spec names; extensions
       go in shmemx.h with the shmemx_ prefix);
  * the v1.3 baseline (spec/shmem13-api.json, the frozen 1.3 inventory
    the 1.3 conformance claim was measured against): a 1.3 routine that
    the 1.4 inventory lacks, that is listed in expected-missing.txt, or
    that is not exported -> FAIL. The 1.3 names never go back on the list.

Exit 0 prints `N/901 implemented (v1.4) ...` plus the handle count and the
v1.3 baseline count. An empty spec/expected-missing.txt means every 1.4 C
routine and handle is exported. That is necessary for conformance, not
sufficient: a claim and its conditions (progress configuration, transports
measured) live in docs/CONFORMANCE.md.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # importing inventory must not leave tools/__pycache__
import inventory  # noqa: E402

EXPECTED_MISSING = os.path.join(ROOT, "spec", "expected-missing.txt")

TEXT = ("T", "W")
DATA = ("D", "B", "R", "G", "S", "V")


def read_expected_missing(path):
    names, dups = set(), set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if line in names:
                dups.add(line)
            names.add(line)
    return names, dups


def exports(lib):
    out = subprocess.run(["nm", "-D", "--defined-only", lib],
                         capture_output=True, text=True, check=True).stdout
    text, data = set(), set()
    for parts in (l.split() for l in out.splitlines()):
        if len(parts) != 3:
            continue
        if parts[1] in TEXT:
            text.add(parts[2])
        elif parts[1] in DATA:
            data.add(parts[2])
    return text, data


def audit(api, baseline, expected_missing, dups, text, data):
    """Return (summary line, problems)."""
    functions = {f["name"] for f in api["functions"]}
    handles = {h["name"] for h in api.get("handles", [])}
    spec = functions | handles
    exported = (text & functions) | (data & handles)
    v13 = {f["name"] for f in baseline["functions"]}

    problems = []
    if dups:
        problems.append("expected-missing.txt lists symbols twice: %s" % ", ".join(sorted(dups)))
    unknown_listed = sorted(expected_missing - spec)
    if unknown_listed:
        problems.append("expected-missing.txt names symbols not in the %s inventory: %s"
                        % (api["version"], ", ".join(unknown_listed)))
    regressions = sorted((spec - exported) - expected_missing)
    if regressions:
        problems.append("missing and not expected-missing (%d): %s"
                        % (len(regressions), ", ".join(regressions)))
    stale = sorted(expected_missing & exported)
    if stale:
        problems.append("exported but still listed in expected-missing.txt (%d): %s"
                        % (len(stale), ", ".join(stale)))
    extra = sorted(s for s in (text | data) - spec if s.startswith(("shmem_", "SHMEM_")))
    if extra:
        problems.append("non-spec shmem_*/SHMEM_* exports (use shmemx_ in shmemx.h): %s" % ", ".join(extra))
    # A routine must be a text symbol and a handle a data symbol. Without
    # this, a handle exported as code (or a routine as data) would be
    # neither "exported" for the stale check nor an extra symbol.
    wrong_kind = sorted((handles & text) | (functions & data))
    if wrong_kind:
        problems.append("spec symbols exported with the wrong symbol kind (routines must be text, handles "
                        "data): %s" % ", ".join(wrong_kind))
    dropped = sorted(v13 - functions)
    if dropped:
        problems.append("v1.3 routines missing from the %s inventory: %s" % (api["version"], ", ".join(dropped)))
    v13_listed = sorted(v13 & expected_missing)
    if v13_listed:
        problems.append("v1.3 routines listed in expected-missing.txt (the 1.3 names stay exported): %s"
                        % ", ".join(v13_listed))
    v13_lost = sorted(v13 - text)
    if v13_lost:
        problems.append("v1.3 routines not exported (%d): %s" % (len(v13_lost), ", ".join(v13_lost)))

    summary = "%d/%d implemented (%s), handles %d/%d, %s baseline %d/%d" % (
        len(exported & functions), len(functions), api["version"], len(exported & handles), len(handles),
        baseline["version"], len(v13 & text), len(v13))
    return summary, problems


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    verbose = "--verbose" in sys.argv
    if len(args) != 1:
        sys.exit(__doc__)
    api, baseline = inventory.inventory(), inventory.baseline()
    expected_missing, dups = read_expected_missing(EXPECTED_MISSING)
    text, data = exports(args[0])
    summary, problems = audit(api, baseline, expected_missing, dups, text, data)
    print(summary)
    if verbose:
        spec = {f["name"] for f in api["functions"]} | {h["name"] for h in api.get("handles", [])}
        for name in sorted(spec - text - data):
            print("  missing: %s" % name)
    if problems:
        for p in problems:
            print("FAIL: " + p)
        sys.exit(1)


if __name__ == "__main__":
    main()
