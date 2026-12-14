"""The committed OpenSHMEM C API inventories, shared by the C API tools.

  * spec/shmem14-api.json: the v1.4 inventory, generated from the v1.4
    LaTeX by tools/extract_spec.py (tools/test_extract_spec.py re-derives
    it). This is the set of spec names: tools/symbol_audit.py audits the
    library against it, and the header checks accept any name in it.
  * spec/shmem13-api.json: the frozen v1.3 inventory (226 routines, 16
    generics, 18 constants) the 1.3 conformance claim was measured against.
    Its names stay exported and declared.

header_surface() is what include/shmem.h declares: since the 1.4 header
slice (#128) it is the whole v1.4 inventory, rendered with the 1.4
prototypes. check_surface() still compares it with the inventory (names,
generic `types` and `ctx_types`, and every generic target), so a surface
that is ever narrowed or edited by hand cannot drift from the spec.
"""

import copy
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
    """Problems if the header surface names anything the 1.4 inventory lacks.

    Checks the function / generic / constant / handle names, each generic's
    plain selection table (`types`) and its context selection table
    (`ctx_types`, the leading-`shmem_ctx_t` overload), that a generic has a
    context table only if the inventory gives it a context prototype, and
    that every generic target is a declared function of the surface."""
    problems = []
    functions, generics, constants, handles = spec_names(api)
    for key, names in (("functions", functions), ("generics", generics), ("constants", constants),
                       ("handles", handles)):
        extra = sorted({x["name"] for x in surface.get(key, [])} - names)
        if extra:
            problems.append("header surface %s not in the %s inventory: %s"
                            % (key, api["version"], ", ".join(extra)))
    spec_generics = {g["name"]: g for g in api["generics"]}
    declared = {f["name"] for f in surface["functions"]}
    for g in surface["generics"]:
        spec = spec_generics.get(g["name"], {})
        for key in ("types", "ctx_types"):
            have = {(t["type"], t["function"]) for t in g.get(key, [])}
            extra = sorted(have - {(t["type"], t["function"]) for t in spec.get(key, [])})
            if extra:
                problems.append("header surface generic %s maps %s the %s generic does not: %s"
                                % (g["name"], key, api["version"], extra))
            undeclared = sorted({f for _, f in have} - declared)
            if undeclared:
                problems.append("header surface generic %s targets functions the surface does not "
                                "declare (%s): %s" % (g["name"], key, ", ".join(undeclared)))
        if g.get("ctx_types") and not spec.get("ctx_prototype"):
            problems.append("header surface generic %s has a context table but the %s generic has "
                            "no context form" % (g["name"], api["version"]))
    return problems


def header_surface():
    """What shmem.h declares now (the v1.4 inventory); exits if it drifted."""
    surface = copy.deepcopy(inventory())
    problems = check_surface(surface, inventory())
    if problems:
        raise SystemExit("\n".join("inventory: " + p for p in problems))
    return surface
