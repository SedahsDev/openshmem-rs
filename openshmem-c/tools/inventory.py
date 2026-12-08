"""The committed OpenSHMEM C API inventories, shared by the C API tools.

  * spec/shmem14-api.json: the v1.4 inventory, generated from the v1.4
    LaTeX by tools/extract_spec.py (tools/test_extract_spec.py re-derives
    it). This is the set of spec names: tools/symbol_audit.py audits the
    library against it, and the header checks accept any name in it.
  * spec/shmem13-api.json: the frozen v1.3 inventory (226 routines, 16
    generics, 18 constants) the 1.3 conformance claim was measured against.
    Its names stay exported and declared.

header_surface() is what include/shmem.h declares. Until the 1.4 header
slice (#128) it is the v1.3 inventory: the header still renders the 1.3
prototypes, so this slice adds no declaration. It must be a subset of the
1.4 inventory, and check_surface() fails if it is not.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
API = os.path.join(ROOT, "spec", "shmem14-api.json")
BASELINE = os.path.join(ROOT, "spec", "shmem13-api.json")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def inventory():
    """The v1.4 inventory (spec names)."""
    return _load(API)


def baseline():
    """The frozen v1.3 inventory."""
    return _load(BASELINE)


def spec_names(api):
    """(functions, generics, constants incl. deprecated _SHMEM_*, handles)."""
    return ({f["name"] for f in api["functions"]},
            {g["name"] for g in api["generics"]},
            {c["name"] for c in api["constants"]},
            {h["name"] for h in api.get("handles", [])})


def check_surface(surface, api):
    """Problems if the header surface names anything the 1.4 inventory lacks."""
    problems = []
    functions, generics, constants, _ = spec_names(api)
    for key, names in (("functions", functions), ("generics", generics), ("constants", constants)):
        extra = sorted({x["name"] for x in surface[key]} - names)
        if extra:
            problems.append("header surface %s not in the %s inventory: %s"
                            % (key, api["version"], ", ".join(extra)))
    pairs = {g["name"]: {(t["type"], t["function"]) for t in g["types"]} for g in api["generics"]}
    for g in surface["generics"]:
        extra = sorted({(t["type"], t["function"]) for t in g["types"]} - pairs.get(g["name"], set()))
        if extra:
            problems.append("header surface generic %s maps types the %s generic does not: %s"
                            % (g["name"], api["version"], extra))
    return problems


def header_surface():
    """What shmem.h declares now; exits if it drifted from the 1.4 inventory."""
    surface = baseline()
    problems = check_surface(surface, inventory())
    if problems:
        raise SystemExit("\n".join("inventory: " + p for p in problems))
    return surface
