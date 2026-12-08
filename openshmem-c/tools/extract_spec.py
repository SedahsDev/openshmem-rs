#!/usr/bin/env python3
"""Extract the OpenSHMEM C API inventory from the specification's LaTeX source.

Usage:
    tools/extract_spec.py <spec-checkout>                 > spec/shmem14-api.json
    tools/extract_spec.py <spec-git-repo> --ref v1.4      > spec/shmem14-api.json

<spec-checkout> is a working tree of
https://github.com/openshmem-org/specification checked out at the tag the
inventory is for. With --ref, <spec-git-repo> is any clone of that
repository (a blobless, no-checkout clone is enough) and every file is
read with `git show <ref>:<path>`, so nothing is checked out. The output
is committed (spec/shmem14-api.json) so the header generator and the symbol
audit never need the spec; re-run this only to re-derive the inventory.
tools/test_extract_spec.py re-runs it against tag v1.4 and compares the
result with the committed file byte for byte.

This reads the v1.4 TeX layout (v1.4 and later tag every declared name
with `@\\FuncDecl{...}@`). The v1.3 inventory, spec/shmem13-api.json, was
produced by the previous, v1.3-only version of this script (git history of
this file, before #127) and is kept frozen as the 1.3 baseline.

Nothing about the API is transcribed here. Everything comes from the TeX:

  * type tables: every `table` environment whose `tabular` has the header
    row `\\TYPE & \\TYPENAME` (rma_intro.tex `stdrmatypes`,
    atomics_intro.tex `stdamotypes` / `extamotypes` / `bitamotypes`,
    p2p_sync_intro.tex `p2psynctypes`), keyed by its `\\label`;
  * functions: every `@\\FuncDecl{}@` line of a `Csynopsis` /
    `CsynopsisCol` block. `<TYPENAME>` is expanded from the sentence that
    follows the block: either `\\TYPE{} is one of \\{\\CTYPE{..}, ...\\}`
    (an explicit list) or `... Table \\ref{<label>}`. `<SIZE>` is expanded
    from `\\SIZE{} is one of \\CONST{8, 16, ...}`;
  * C11 type-generic names: `C11synopsis` lines whose parameters use
    `TYPE`, with their non-ctx and ctx forms and the TYPE -> concrete
    function map. A `C11synopsis` line without `TYPE` is the C11 spelling
    of an ordinary function (`_Noreturn void shmem_global_exit(int)`), kept
    as that function's `c11_prototype`;
  * deprecation: a block inside `\\begin{DeprecateBlock}` is deprecated;
  * the deprecated C routines that have no synopsis of their own
    (`_my_pe`, `shmalloc`, ...): the C rows of backmatter.tex's
    "Deprecated API" table. Their prototype is the prototype of the
    routine the table names under "Replaced By", renamed. Every other C
    row of that table must already be a deprecated function or generic,
    which cross-checks the DeprecateBlock parse;
  * constants: every `\\LibConstDecl` of library_constants.tex (the
    `_SHMEM_*` spellings inside a DeprecateBlock are deprecated). Only the
    names: values are implementation-defined (tools/gen_header.py);
  * handles: every `\\LibHandleDecl` of library_handles.tex.

Anything the parser does not recognise (an unknown synopsis environment, a
`<TYPENAME>` block without a type sentence, a table reference that does not
resolve, a leftover TeX macro in a prototype, a generic whose target
function is missing) is a hard error, so a spec layout change fails loudly
instead of silently changing the inventory.
"""

import json
import os
import re
import subprocess
import sys

C_SYNOPSIS = ("Csynopsis", "CsynopsisCol", "C11synopsis")
KNOWN_SYNOPSIS = set(C_SYNOPSIS) | {"Fsynopsis"}

ENV_RE = re.compile(r"\\begin\{(%s)\}(.*?)\\end\{\1\}" % "|".join(C_SYNOPSIS), re.S)
ANY_SYNOPSIS_RE = re.compile(r"\\begin\{([A-Za-z0-9]*synopsis[A-Za-z0-9]*)\}")
DEPRECATE_RE = re.compile(r"\\begin\{DeprecateBlock\}.*?\\end\{DeprecateBlock\}", re.S)
DECL_RE = re.compile(r"@\\FuncDecl\{((?:[^{}]|\{[^{}]*\})*)\}@")
NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
TABLE_RE = re.compile(r"\\begin\{table\}(.*?)\\end\{table\}", re.S)
TABULAR_RE = re.compile(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", re.S)
LABEL_RE = re.compile(r"\\label\{([^}]*)\}")
TYPE_LIST_RE = re.compile(r"\\TYPE\{\}\s+is\s+one\s+of\s+\\\{(.*?)\\\}", re.S)
CTYPE_RE = re.compile(r"\\CTYPE\{([^}]*)\}")
TABLE_REF_RE = re.compile(r"Table\s*~?\s*\\ref\{([^}]*)\}")
SIZE_RE = re.compile(r"\\SIZE\{\}\s+is\s+one\s+of\s+\\CONST\{([0-9,\s]+)\}")
CONST_RE = re.compile(r"\\LibConstDecl(?:\[([^\]]*)\])?\{([^}]*)\}")
HANDLE_RE = re.compile(r"\\LibHandleDecl(?:\[([^\]]*)\])?\{([^}]*)\}")
FUNCREF_RE = re.compile(r"\\(CorCpp|Cstd\[11\]):\s*(?:\\hyperref\[[^\]]*\]\{)?\\FuncRef\{((?:[^{}]|\{[^{}]*\})*)\}")
FUNC_RE = re.compile(r"\\FUNC\{((?:[^{}]|\{[^{}]*\})*)\}")


class SpecError(Exception):
    pass


class Source:
    """The spec tree: a checkout directory, or a git ref of a clone."""

    def __init__(self, path, ref=None):
        self.path, self.ref = path, ref
        if ref is None:
            self.content = os.path.join(path, "content")
            if not os.path.isdir(self.content):
                raise SpecError("%s has no content/ directory" % path)

    def _git(self, *args):
        # GIT_NO_LAZY_FETCH: a blobless clone must never reach the network
        # from here; a missing blob is an error, not a download.
        env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
        p = subprocess.run(["git", "-C", self.path] + list(args), capture_output=True, text=True, env=env)
        if p.returncode != 0:
            raise SpecError("git %s failed: %s" % (" ".join(args), p.stderr.strip()))
        return p.stdout

    def files(self):
        if self.ref is None:
            names = os.listdir(self.content)
        else:
            names = [os.path.basename(p) for p in
                     self._git("ls-tree", "--name-only", self.ref, "content/").split()]
        return sorted(n for n in names if n.endswith(".tex"))

    def read(self, name):
        if self.ref is None:
            with open(os.path.join(self.content, name), encoding="utf-8") as f:
                return f.read()
        return self._git("show", "%s:content/%s" % (self.ref, name))

    def commit(self):
        return self._git("rev-parse", "%s^{commit}" % (self.ref or "HEAD")).strip()

    def version(self):
        if self.ref is not None:
            return self.ref
        p = subprocess.run(["git", "-C", self.path, "describe", "--tags", "--exact-match"],
                           capture_output=True, text=True)
        return p.stdout.strip() or "unknown"


def unlatex(s):
    return s.replace("\\_", "_")


def clean_proto(line):
    """One synopsis line -> a C prototype with <TYPENAME>/<SIZE> placeholders."""
    m = DECL_RE.search(line)
    if not m or len(DECL_RE.findall(line)) != 1:
        raise SpecError("not a single @\\FuncDecl{}@ declaration: %r" % line)
    name = m.group(1).replace("\\FuncParam{TYPENAME}", "<TYPENAME>").replace("\\FuncParam{SIZE}", "<SIZE>")
    proto = line[:m.start()] + unlatex(name) + line[m.end():]
    proto = re.sub(r"\s+", " ", proto).strip()
    proto = proto.replace("( ", "(").replace(" )", ")").replace(" ,", ",")
    proto = re.sub(r",(\S)", r", \1", proto)
    if "\\" in proto or "@" in proto or not proto.endswith(";"):
        raise SpecError("unparsed TeX left in prototype: %r" % proto)
    return proto


def fn_name(proto):
    return NAME_RE.search(proto).group(1)


def params(proto):
    return proto[proto.index("(") + 1:proto.rindex(")")]


def parse_type_tables(src, files):
    tables = {}
    for fname in files:
        for t in TABLE_RE.findall(src.read(fname)):
            tab = TABULAR_RE.search(t)
            labels = LABEL_RE.findall(t)
            if not tab or len(labels) != 1:
                continue
            rows = [r.replace("\\hline", "").strip() for r in tab.group(1).split("\\\\")]
            rows = [r for r in rows if r]
            if not rows or [c.strip() for c in rows[0].split("&")] != ["\\TYPE", "\\TYPENAME"]:
                continue
            entries = []
            for r in rows[1:]:
                cells = [unlatex(c).strip() for c in r.split("&")]
                if len(cells) != 2 or not all(cells) or "\\" in r.replace("\\_", ""):
                    raise SpecError("%s table %s: bad row %r" % (fname, labels[0], r))
                entries.append((re.sub(r"\s+", " ", cells[0]), cells[1]))
            if labels[0] in tables:
                raise SpecError("type table %s defined twice" % labels[0])
            tables[labels[0]] = {"source": fname, "types": entries}
    typename = {}
    for label, t in tables.items():
        for ctype, tname in t["types"]:
            if typename.setdefault(ctype, tname) != tname:
                raise SpecError("C type %r has TYPENAME %r and %r" % (ctype, typename[ctype], tname))
    return tables, typename


def block_tail(text, end):
    """The prose after a synopsis block, up to the next environment boundary."""
    tail = text[end:]
    m = re.search(r"\\begin\{|\\end\{DeprecateBlock\}", tail)
    return tail[:m.start()] if m else tail


def block_types(tail, tables, typename, where):
    m = TYPE_LIST_RE.search(tail)
    if m:
        ctypes = [re.sub(r"\s+", " ", unlatex(c)).strip() for c in CTYPE_RE.findall(m.group(1))]
        if not ctypes:
            raise SpecError("%s: empty TYPE list" % where)
        for c in ctypes:
            if c not in typename:
                raise SpecError("%s: TYPE %r is in no type table" % (where, c))
        return [(c, typename[c]) for c in ctypes]
    refs = [r for r in TABLE_REF_RE.findall(tail)]
    if not refs:
        return None
    if len(set(refs)) != 1 or refs[0] not in tables:
        raise SpecError("%s: type sentence references %s" % (where, refs))
    return list(tables[refs[0]]["types"])


def block_sizes(tail):
    m = SIZE_RE.search(tail)
    return [int(x) for x in m.group(1).replace(" ", "").split(",")] if m else None


def expand(proto, types, sizes, where):
    if "<TYPENAME>" in proto:
        if not types:
            raise SpecError("%s: %s has <TYPENAME> but no type sentence" % (where, proto))
        return [re.sub(r"\bTYPE\b", c, proto.replace("<TYPENAME>", t)) for c, t in types]
    if "<SIZE>" in proto:
        if not sizes:
            raise SpecError("%s: %s has <SIZE> but no SIZE sentence" % (where, proto))
        return [proto.replace("<SIZE>", str(s)) for s in sizes]
    if re.search(r"\bTYPE\b", proto):
        raise SpecError("%s: %s uses TYPE without <TYPENAME>" % (where, proto))
    return [proto]


def add_function(functions, name, proto, fname, dep):
    old = functions.get(name)
    if old is not None:
        raise SpecError("%s declared twice (%s, %s)" % (name, old["source"], fname))
    functions[name] = {"name": name, "prototype": proto, "source": fname, "deprecated": dep}


def parse_synopses(src, files, tables, typename):
    functions, generics, c11_only = {}, {}, []
    for fname in files:
        text = src.read(fname)
        for env in set(ANY_SYNOPSIS_RE.findall(text)) - KNOWN_SYNOPSIS:
            raise SpecError("%s: unknown synopsis environment %s" % (fname, env))
        dep_spans = [(m.start(), m.end()) for m in DEPRECATE_RE.finditer(text)]
        for m in ENV_RE.finditer(text):
            env, body = m.group(1), m.group(2)
            dep = any(a <= m.start() < b for a, b in dep_spans)
            tail = block_tail(text, m.end())
            where = "%s:%d" % (fname, text.count("\n", 0, m.start()) + 1)
            types = block_types(tail, tables, typename, where)
            sizes = block_sizes(tail)
            for raw in body.strip().splitlines():
                raw = raw.strip()
                if not raw or raw.startswith("%"):
                    continue
                proto = clean_proto(raw)
                if env == "C11synopsis":
                    if not re.search(r"\bTYPE\b", params(proto)):
                        c11_only.append((fn_name(proto), proto, fname))
                        continue
                    if not types:
                        raise SpecError("%s: generic %s has no type sentence" % (where, proto))
                    name = fn_name(proto)
                    ctx = params(proto).startswith("shmem_ctx_t ")
                    g = generics.setdefault(name, {"name": name, "source": fname, "deprecated": dep,
                                                   "prototype": None, "types": [],
                                                   "ctx_prototype": None, "ctx_types": []})
                    if g["source"] != fname or g["deprecated"] != dep:
                        raise SpecError("%s: generic %s split across blocks" % (where, name))
                    key = "ctx_" if ctx else ""
                    if g[key + "prototype"] is not None:
                        raise SpecError("%s: generic %s form declared twice" % (where, name))
                    stem = name[len("shmem_"):]
                    g[key + "prototype"] = proto
                    g[key + "types"] = [{"type": c, "function": "shmem_%s%s_%s" % ("ctx_" if ctx else "", t, stem)}
                                        for c, t in types]
                    continue
                for p in expand(proto, types, sizes, where):
                    add_function(functions, fn_name(p), p, fname, dep)
    for name, proto, fname in c11_only:
        if name not in functions:
            raise SpecError("%s: C11-only declaration of %s has no C synopsis" % (fname, name))
        functions[name]["c11_prototype"] = proto
    for g in generics.values():
        if g["prototype"] is None:
            raise SpecError("generic %s has only a ctx form" % g["name"])
        for t in g["types"] + g["ctx_types"]:
            if t["function"] not in functions:
                raise SpecError("generic %s maps %s to missing %s" % (g["name"], t["type"], t["function"]))
    return functions, generics


def split_top(text, sep):
    """Split on `sep` at brace depth 0."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if depth == 0 and text.startswith(sep, i):
            out.append("".join(cur))
            cur = []
            i += len(sep)
            continue
        cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out


def deprecated_table(src, functions, generics, typename):
    """Cross-check and complete the inventory from backmatter.tex's table."""
    text = src.read("backmatter.tex")
    m = re.search(r"\\label\{sec:dep_api\}.*?\\begin\{longtable\}\{[^}]*\}(.*?)\\end\{longtable\}", text, re.S)
    if not m:
        raise SpecError("backmatter.tex: Deprecated API table not found")
    body = m.group(1).split("\\endhead", 1)[1]
    rows = [r for r in re.split(r"\\\\\s*\\hline", body) if r.strip()]
    added = []
    for row in rows:
        cells = split_top(row, "&")
        if len(cells) != 4:
            raise SpecError("backmatter.tex: deprecated-API row with %d cells: %r" % (len(cells), row))
        for lang, ref in FUNCREF_RE.findall(cells[0]):
            name = unlatex(ref.replace("\\FuncParam{TYPENAME}", "<TYPENAME>"))
            if "<TYPENAME>" in name:
                pat = re.compile("^" + re.escape(name).replace("<TYPENAME>", "(%s)" % "|".join(
                    re.escape(t) for t in set(typename.values()))) + "$")
                hits = [f for f in functions.values() if pat.match(f["name"])]
                if not hits or not all(f["deprecated"] for f in hits):
                    raise SpecError("deprecated %s: %s" % (name, "not all deprecated" if hits else "no match"))
                continue
            if lang == "Cstd[11]":
                g = generics.get(name)
                if g is None or not g["deprecated"]:
                    raise SpecError("deprecated C11 generic %s is not a deprecated generic" % name)
                continue
            f = functions.get(name)
            if f is not None:
                if not f["deprecated"]:
                    raise SpecError("deprecated %s is not in a DeprecateBlock" % name)
                continue
            repl = [unlatex(r) for r in FUNC_RE.findall(cells[3])]
            repl = [r for r in repl if r in functions]
            if not repl:
                raise SpecError("deprecated %s: no synopsis and no replacement routine" % name)
            base = functions[repl[0]]
            proto = re.sub(r"\b%s\b" % re.escape(repl[0]), name, base["prototype"], count=1)
            added.append((name, proto))
    for name, proto in added:
        add_function(functions, name, proto, "backmatter.tex", True)


def parse_constants(src):
    out = {}
    for fname, rx, kind in (("library_constants.tex", CONST_RE, "constant"),
                            ("library_handles.tex", HANDLE_RE, "handle")):
        text = src.read(fname)
        dep_spans = [(m.start(), m.end()) for m in DEPRECATE_RE.finditer(text)]
        found = {}
        for m in rx.finditer(text):
            langs, name = m.group(1), unlatex(m.group(2))
            if langs is not None and "Cor" not in langs:  # Fortran-only
                continue
            dep = any(a <= m.start() < b for a, b in dep_spans)
            if name in found:
                raise SpecError("%s %s declared twice" % (kind, name))
            found[name] = {"name": name, "source": fname, "deprecated": dep}
        if not found:
            raise SpecError("no %ss extracted from %s: the layout changed" % (kind, fname))
        out[kind] = [found[k] for k in sorted(found)]
    return out["constant"], out["handle"]


def extract(src):
    files = src.files()
    tables, typename = parse_type_tables(src, files)
    functions, generics = parse_synopses(src, [f for f in files if f != "backmatter.tex"], tables, typename)
    deprecated_table(src, functions, generics, typename)
    constants, handles = parse_constants(src)
    return {
        "spec": "OpenSHMEM",
        "version": src.version(),
        "spec_commit": src.commit(),
        "type_tables": {k: {"source": v["source"],
                            "types": [{"type": c, "typename": t} for c, t in v["types"]]}
                        for k, v in sorted(tables.items())},
        "functions": [functions[k] for k in sorted(functions)],
        "generics": [generics[k] for k in sorted(generics)],
        "constants": constants,
        "handles": handles,
    }


def render(api):
    return json.dumps(api, indent=1) + "\n"


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    ref = None
    if "--ref" in argv:
        i = argv.index("--ref")
        ref = argv[i + 1]
        args.remove(ref)
    if len(args) != 1:
        sys.exit(__doc__)
    try:
        api = extract(Source(args[0], ref))
    except SpecError as e:
        sys.exit("extract_spec.py: %s" % e)
    sys.stdout.write(render(api))


if __name__ == "__main__":
    main(sys.argv[1:])
