#!/usr/bin/env python3
"""Audit libopenshmem's exported symbols against the OpenSHMEM 1.3 inventory.

Usage:
    tools/symbol_audit.py <path/to/libopenshmem.so> [--verbose]

Reads every function in spec/shmem13-api.json, lists the library's defined
dynamic text symbols (`nm -D --defined-only`), and compares:

  * a spec routine that is missing and NOT in spec/expected-missing.txt
    -> FAIL (a regression: something that was exported no longer is);
  * a routine in spec/expected-missing.txt that IS exported
    -> FAIL (the list is stale: delete the line in the same change that
       implements the routine, so the list only ever shrinks);
  * a defined `shmem_*` symbol the 1.3 inventory does not contain
    -> FAIL (shmem.h/libopenshmem must carry only spec names; extensions
       go in shmemx.h with the shmemx_ prefix).

Exit 0 prints `N/226 implemented`. An empty spec/expected-missing.txt
means every 1.3 C routine is exported. That is necessary for conformance,
not sufficient: the claim and its conditions (progress configuration,
transports measured) are in docs/CONFORMANCE.md (tracking issue #51).
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    verbose = "--verbose" in sys.argv
    if len(args) != 1:
        sys.exit(__doc__)
    lib = args[0]
    api = json.load(open(os.path.join(ROOT, "spec", "shmem13-api.json")))
    spec = {f["name"] for f in api["functions"]}
    expected_missing = set()
    for line in open(os.path.join(ROOT, "spec", "expected-missing.txt")):
        line = line.split("#", 1)[0].strip()
        if line:
            expected_missing.add(line)

    out = subprocess.run(["nm", "-D", "--defined-only", lib],
                         capture_output=True, text=True, check=True).stdout
    exported = {parts[2] for parts in (l.split() for l in out.splitlines())
                if len(parts) == 3 and parts[1] in ("T", "W")}

    problems = []
    unknown_listed = sorted(expected_missing - spec)
    if unknown_listed:
        problems.append("expected-missing.txt names routines not in the 1.3 inventory: %s"
                        % ", ".join(unknown_listed))
    regressions = sorted((spec - exported) - expected_missing)
    if regressions:
        problems.append("missing and not expected-missing (%d): %s"
                        % (len(regressions), ", ".join(regressions)))
    stale = sorted(expected_missing & exported)
    if stale:
        problems.append("exported but still listed in expected-missing.txt (%d): %s"
                        % (len(stale), ", ".join(stale)))
    extra = sorted(s for s in exported - spec if s.startswith("shmem_"))
    if extra:
        problems.append("non-spec shmem_* exports (use shmemx_ in shmemx.h): %s" % ", ".join(extra))

    implemented = len(spec & exported)
    print("%d/%d implemented (%s)" % (implemented, len(spec), api["version"]))
    if verbose:
        for name in sorted(spec - exported):
            print("  missing: %s" % name)
    if problems:
        for p in problems:
            print("FAIL: " + p)
        sys.exit(1)


if __name__ == "__main__":
    main()
