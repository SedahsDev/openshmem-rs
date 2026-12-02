#!/usr/bin/env python3
"""Extract the OpenSHMEM C API inventory from the specification's LaTeX source.

Usage:
    tools/extract_spec.py <spec-checkout> > spec/shmem13-api.json

<spec-checkout> is a clone of https://github.com/openshmem-org/specification
checked out at the tag the inventory is for (v1.3 for this crate). The output
is committed (spec/shmem13-api.json) so the header generator and the symbol
audit never need the spec checkout; re-run this only to re-derive the
inventory, and record the spec commit it was taken from.

What is extracted:
  * every C prototype in a ``Csynopsis``/``CsynopsisCol`` block, with the
    ``<TYPENAME>`` and ``<SIZE>`` placeholders expanded from the spec's own
    type tables (standard RMA types, standard AMO types, extended AMO types)
    and SIZE lists;
  * every C11 type-generic name in a ``C11synopsis`` block, with the
    TYPE -> concrete-function mapping the ``_Generic`` selection needs;
  * the deprecated C routines from the "Deprecated API" table that have no
    synopsis block of their own (``_my_pe``, ``shmalloc``, ...);
  * the C constant names: every uncommented ``\\const{SHMEM_*}`` row of the
    library_constants.tex table, and the ``SHMEM_CMP_*`` rows of the
    shmem_wait.tex cmp table. Only the names: their values are
    implementation-defined and live in tools/gen_header.py.
"""

import json
import os
import re
import subprocess
import sys

# Type tables, transcribed from the v1.3 spec (rma_intro.tex Table
# "stdrmatypes"; atomics_intro.tex tables "stdamotypes"/"extamotypes").
# Kept explicit (not parsed) so a table-layout change in a future spec
# revision fails loudly in review instead of silently changing the API.
STD_RMA_TYPES = [
    ("float", "float"),
    ("double", "double"),
    ("long double", "longdouble"),
    ("char", "char"),
    ("short", "short"),
    ("int", "int"),
    ("long", "long"),
    ("long long", "longlong"),
]
STD_AMO_TYPES = [("int", "int"), ("long", "long"), ("long long", "longlong")]
EXT_AMO_TYPES = STD_AMO_TYPES + [("float", "float"), ("double", "double")]

STD_AMO_FILES = {"shmem_cswap.tex", "shmem_fadd.tex", "shmem_finc.tex", "shmem_add.tex", "shmem_inc.tex"}
EXT_AMO_FILES = {"shmem_swap.tex", "shmem_fetch.tex", "shmem_set.tex"}

# SIZE lists: every <SIZE> routine in v1.3 states "one of 8, 16, 32, 64, 128".
SIZES = [8, 16, 32, 64, 128]

# backmatter.tex "Deprecated API" rows without their own synopsis block
# (start_pes and the SHMEM_CACHE routines do have one and are extracted
# from their files; SHMEM_PUT is Fortran-only).
DEPRECATED_EXTRA = [
    "int _my_pe(void);",
    "int _num_pes(void);",
    "void *shmalloc(size_t size);",
    "void shfree(void *ptr);",
    "void *shrealloc(void *ptr, size_t size);",
    "void *shmemalign(size_t alignment, size_t size);",
]
DEPRECATED_NAMES = {"start_pes",
                    "_my_pe", "_num_pes", "shmalloc", "shfree", "shrealloc", "shmemalign",
                    "shmem_clear_cache_inv", "shmem_set_cache_inv", "shmem_clear_cache_line_inv",
                    "shmem_set_cache_line_inv", "shmem_udcflush", "shmem_udcflush_line"}

# library_constants.tex: one `\hbox{\hspace*{12mm} \const{SHMEM\_...}}` per
# row (commented-out rows start with `%` and are skipped by the `^`).
CONST_RE = re.compile(r"^\\hbox\{\\hspace\*\{12mm\} \\const\{(SHMEM(?:\\_[A-Z0-9]+)+)\}", re.M)
# shmem_wait.tex: `\apitablerow{SHMEM\_CMP\_EQ }{...}` (C and Fortran tables
# list the same names).
CMP_RE = re.compile(r"\\apitablerow\{(SHMEM\\_CMP\\_[A-Z]+)\s*\}")

ENV_RE = re.compile(r"\\begin\{(Csynopsis|CsynopsisCol|C11synopsis)\}(.*?)\\end\{\1\}", re.S)
NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def clean(line):
    line = re.sub(r"\|\\mbox\{(.*?)\}\|", r"\1", line)  # |\mbox{*pSync);}| -> *pSync);
    line = re.sub(r"\s+", " ", line).strip()
    line = line.replace("( ", "(").replace(" )", ")").replace(" ,", ",")
    line = re.sub(r",(\S)", r", \1", line)
    return line


def type_table(fname):
    if fname in STD_AMO_FILES:
        return STD_AMO_TYPES
    if fname in EXT_AMO_FILES:
        return EXT_AMO_TYPES
    return STD_RMA_TYPES


def expand_typed(proto, ctype, tname):
    out = proto.replace("<TYPENAME>", tname)
    return re.sub(r"\bTYPE\b", ctype, out)


def fn_name(proto):
    return NAME_RE.search(proto).group(1)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    spec = sys.argv[1]
    content = os.path.join(spec, "content")
    commit = subprocess.run(["git", "-C", spec, "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    tag = subprocess.run(["git", "-C", spec, "describe", "--tags", "--exact-match"],
                         capture_output=True, text=True).stdout.strip()

    functions = {}
    generics = {}
    for fname in sorted(os.listdir(content)):
        if not fname.endswith(".tex"):
            continue
        text = open(os.path.join(content, fname), encoding="utf-8").read()
        for env, body in ENV_RE.findall(text):
            for raw in body.strip().splitlines():
                raw = raw.strip()
                if not raw or raw.startswith("%"):
                    continue
                proto = clean(raw)
                if env == "C11synopsis":
                    gname = fn_name(proto.replace("<TYPENAME>", "X"))
                    generics[gname] = {
                        "name": gname,
                        "prototype": proto,
                        "source": fname,
                        "types": [
                            {"type": ct, "function": "shmem_%s_%s" % (tn, gname[len("shmem_"):])}
                            for ct, tn in type_table(fname)
                        ],
                    }
                    continue
                if "<TYPENAME>" in proto:
                    expanded = [expand_typed(proto, ct, tn) for ct, tn in type_table(fname)]
                elif "<SIZE>" in proto:
                    expanded = [proto.replace("<SIZE>", str(s)) for s in SIZES]
                else:
                    expanded = [proto]
                for p in expanded:
                    name = fn_name(p)
                    functions[name] = {"name": name, "prototype": p, "source": fname,
                                       "deprecated": name in DEPRECATED_NAMES}
    for p in DEPRECATED_EXTRA:
        name = fn_name(p)
        functions[name] = {"name": name, "prototype": p, "source": "backmatter.tex",
                           "deprecated": True}

    # Every generic's concrete targets must exist as extracted functions.
    for g in generics.values():
        for t in g["types"]:
            if t["function"] not in functions:
                sys.exit("generic %s maps %s to missing %s" % (g["name"], t["type"], t["function"]))

    constants = {}
    for fname, rx in (("library_constants.tex", CONST_RE), ("shmem_wait.tex", CMP_RE)):
        text = open(os.path.join(content, fname), encoding="utf-8").read()
        for m in rx.findall(text):
            name = m.replace("\\_", "_")
            constants[name] = {"name": name, "source": fname}
    if not constants:
        sys.exit("no constants extracted: the library_constants.tex layout changed")

    out = {
        "spec": "OpenSHMEM",
        "version": tag or "unknown",
        "spec_commit": commit,
        "functions": [functions[k] for k in sorted(functions)],
        "generics": [generics[k] for k in sorted(generics)],
        "constants": [constants[k] for k in sorted(constants)],
    }
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
