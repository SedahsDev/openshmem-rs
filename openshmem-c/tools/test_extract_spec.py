#!/usr/bin/env python3
"""Tests for tools/extract_spec.py and the committed spec/shmem14-api.json.

Usage:
    OPENSHMEM_SPEC_GIT=<clone of openshmem-org/specification> \\
        python3 openshmem-c/tools/test_extract_spec.py [-v]

Three groups:

  * SpecV14: re-runs the extractor against tag v1.4 of the clone named by
    $OPENSHMEM_SPEC_GIT (a blobless, no-checkout clone is enough; the
    extractor never fetches). It asserts the tag is commit bc79f9a, the
    counts (901 functions, 49 deprecated; 32 C11 generics, 8 deprecated;
    374 shmem_ctx_* functions), and that the output equals the committed
    spec/shmem14-api.json byte for byte. Skipped when the variable is unset
    (CI has no spec clone and does not fetch one); set
    OPENSHMEM_SPEC_REQUIRED=1 to make a missing clone a failure.
  * Committed: the same counts and the 1.3 superset property on the
    committed JSON, without the spec.
  * Parser: synthetic TeX snippets that pin the parser's loud failures
    (unknown synopsis environment, <TYPENAME> without a type sentence, an
    unresolved table reference) and its DeprecateBlock / C11 handling.
"""

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # importing extract_spec must not leave tools/__pycache__
import extract_spec  # noqa: E402

V14_COMMIT = "bc79f9a13a00452a8d4c87683d59213797722631"
API14 = os.path.join(ROOT, "spec", "shmem14-api.json")
API13 = os.path.join(ROOT, "spec", "shmem13-api.json")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def counts(api):
    f, g = api["functions"], api["generics"]
    return {
        "functions": len(f),
        "deprecated functions": sum(x["deprecated"] for x in f),
        "generics": len(g),
        "deprecated generics": sum(x["deprecated"] for x in g),
        "shmem_ctx_ functions": sum(x["name"].startswith("shmem_ctx_") for x in f),
    }


EXPECTED = {
    "functions": 901,
    "deprecated functions": 49,
    "generics": 32,
    "deprecated generics": 8,
    "shmem_ctx_ functions": 374,
}


class SpecV14(unittest.TestCase):
    def setUp(self):
        self.repo = os.environ.get("OPENSHMEM_SPEC_GIT")
        if not self.repo:
            if os.environ.get("OPENSHMEM_SPEC_REQUIRED") == "1":
                self.fail("OPENSHMEM_SPEC_REQUIRED=1 but OPENSHMEM_SPEC_GIT is unset")
            self.skipTest("OPENSHMEM_SPEC_GIT unset: no specification clone to extract from")
        self.src = extract_spec.Source(self.repo, "v1.4")

    def test_tag_is_pinned_commit(self):
        self.assertEqual(self.src.commit(), V14_COMMIT)

    def test_counts(self):
        self.assertEqual(counts(extract_spec.extract(self.src)), EXPECTED)

    def test_committed_json_is_reproducible(self):
        with open(API14, encoding="utf-8") as f:
            committed = f.read()
        self.assertEqual(extract_spec.render(extract_spec.extract(self.src)), committed,
                         "spec/shmem14-api.json differs from `tools/extract_spec.py <spec> --ref v1.4`")


class Committed(unittest.TestCase):
    def setUp(self):
        self.api = load(API14)

    def test_pinned(self):
        self.assertEqual((self.api["version"], self.api["spec_commit"]), ("v1.4", V14_COMMIT))

    def test_counts(self):
        self.assertEqual(counts(self.api), EXPECTED)

    def test_type_tables(self):
        sizes = {k: len(v["types"]) for k, v in self.api["type_tables"].items()}
        self.assertEqual(sizes, {"stdrmatypes": 24, "stdamotypes": 12, "extamotypes": 14,
                                 "bitamotypes": 7, "p2psynctypes": 14})

    def test_v13_names_survive(self):
        """Every v1.3 routine, generic and constant is still a 1.4 name."""
        old = load(API13)
        for key in ("functions", "generics", "constants"):
            new = {x["name"] for x in self.api[key]}
            gone = sorted({x["name"] for x in old[key]} - new)
            self.assertEqual(gone, [], "v1.3 %s missing from the 1.4 inventory" % key)

    def test_generic_targets_exist(self):
        names = {f["name"] for f in self.api["functions"]}
        for g in self.api["generics"]:
            for t in g["types"] + g["ctx_types"]:
                self.assertIn(t["function"], names, g["name"])

    def test_handle_and_c11_prototype(self):
        self.assertEqual([h["name"] for h in self.api["handles"]], ["SHMEM_CTX_DEFAULT"])
        f = {x["name"]: x for x in self.api["functions"]}
        self.assertEqual(f["shmem_global_exit"].get("c11_prototype"),
                         "_Noreturn void shmem_global_exit(int status);")

    def test_backmatter_routines(self):
        f = {x["name"]: x for x in self.api["functions"]}
        self.assertEqual(f["shmalloc"]["prototype"], "void *shmalloc(size_t size);")
        self.assertEqual(f["_my_pe"]["prototype"], "int _my_pe(void);")
        self.assertTrue(all(f[n]["deprecated"] for n in
                            ("_my_pe", "_num_pes", "shmalloc", "shfree", "shrealloc", "shmemalign")))


class FakeSource:
    def __init__(self, files):
        self._files = files

    def files(self):
        return sorted(self._files)

    def read(self, name):
        return self._files[name]

    def commit(self):
        return "0" * 40

    def version(self):
        return "test"


TABLES = r"""
\begin{table}[h]
    \begin{tabular}{|l|l|}
      \hline
      \TYPE              & \TYPENAME  \\ \hline
      int                & int        \\ \hline
      unsigned long long & ulonglong  \\ \hline
      int64\_t           & int64      \\ \hline
    \end{tabular}
    \label{stdamotypes}
\end{table}
"""
BACKMATTER = r"""
\chapter{X}\label{sec:dep_api}
\begin{longtable}{|l|c|c|l|}
    \textbf{Deprecated API} & a & b & c \\
    \hline
    \endhead
    \CorCpp: \FuncRef{\_my\_pe} & 1.2 & Current & \hyperref[x]{\FUNC{shmem\_my\_pe}} \\ \hline
\end{longtable}
"""
LIBCONST = r"\LibConstDecl{SHMEM\_A}" "\n" r"\begin{DeprecateBlock}\LibConstDecl[\CorCpp]{\_SHMEM\_A}\end{DeprecateBlock}"
HANDLES = r"\LibHandleDecl[\CorCpp]{SHMEM\_CTX\_DEFAULT}"


def tree(routine):
    return FakeSource({"t.tex": TABLES, "r.tex": routine, "backmatter.tex": BACKMATTER,
                       "library_constants.tex": LIBCONST, "library_handles.tex": HANDLES,
                       "my_pe.tex": "\\begin{Csynopsis}\nint @\\FuncDecl{shmem\\_my\\_pe}@(void);\n\\end{Csynopsis}\n"})


GOOD = r"""
\begin{C11synopsis}
TYPE @\FuncDecl{shmem\_atomic\_inc}@(TYPE *dest, int pe);
TYPE @\FuncDecl{shmem\_atomic\_inc}@(shmem_ctx_t ctx, TYPE *dest, int pe);
\end{C11synopsis}
where \TYPE{} is one of the standard \ac{AMO} types specified by Table~\ref{stdamotypes}.

\begin{Csynopsis}
TYPE @\FuncDecl{shmem\_\FuncParam{TYPENAME}\_atomic\_inc}@(TYPE *dest, int pe);
TYPE @\FuncDecl{shmem\_ctx\_\FuncParam{TYPENAME}\_atomic\_inc}@(shmem_ctx_t ctx, TYPE *dest, int pe);
\end{Csynopsis}
where \TYPE{} is one of the standard \ac{AMO} types and has a corresponding
\TYPENAME{} specified by Table~\ref{stdamotypes}.

\begin{DeprecateBlock}
\begin{Csynopsis}
TYPE @\FuncDecl{shmem\_\FuncParam{TYPENAME}\_inc}@(TYPE *dest, int pe);
\end{Csynopsis}
where \TYPE{} is one of \{\CTYPE{int}\} and has a corresponding \TYPENAME{}
specified by Table~\ref{stdamotypes}.
\end{DeprecateBlock}
"""


class Parser(unittest.TestCase):
    def test_good_tree(self):
        api = extract_spec.extract(tree(GOOD))
        f = {x["name"]: x for x in api["functions"]}
        self.assertEqual(sorted(f), ["_my_pe", "shmem_ctx_int64_atomic_inc", "shmem_ctx_int_atomic_inc",
                                     "shmem_ctx_ulonglong_atomic_inc", "shmem_int64_atomic_inc",
                                     "shmem_int_atomic_inc", "shmem_int_inc", "shmem_my_pe",
                                     "shmem_ulonglong_atomic_inc"])
        self.assertEqual(f["shmem_ulonglong_atomic_inc"]["prototype"],
                         "unsigned long long shmem_ulonglong_atomic_inc(unsigned long long *dest, int pe);")
        self.assertTrue(f["shmem_int_inc"]["deprecated"])
        self.assertFalse(f["shmem_int_atomic_inc"]["deprecated"])
        self.assertEqual(f["_my_pe"], {"name": "_my_pe", "prototype": "int _my_pe(void);",
                                       "source": "backmatter.tex", "deprecated": True})
        (g,) = api["generics"]
        self.assertEqual(g["name"], "shmem_atomic_inc")
        self.assertEqual([t["function"] for t in g["ctx_types"]],
                         ["shmem_ctx_int_atomic_inc", "shmem_ctx_ulonglong_atomic_inc",
                          "shmem_ctx_int64_atomic_inc"])
        self.assertEqual(api["constants"], [{"name": "SHMEM_A", "source": "library_constants.tex",
                                             "deprecated": False},
                                            {"name": "_SHMEM_A", "source": "library_constants.tex",
                                             "deprecated": True}])

    def assertFails(self, routine, needle):
        with self.assertRaises(extract_spec.SpecError) as cm:
            extract_spec.extract(tree(routine))
        self.assertIn(needle, str(cm.exception))

    def test_unknown_synopsis_environment(self):
        self.assertFails(GOOD + "\\begin{CsynopsisST}\n\\end{CsynopsisST}\n", "unknown synopsis environment")

    def test_typename_without_type_sentence(self):
        self.assertFails("\\begin{Csynopsis}\nTYPE @\\FuncDecl{shmem\\_\\FuncParam{TYPENAME}\\_x}@(TYPE *d);\n"
                         "\\end{Csynopsis}\n", "no type sentence")

    def test_unresolved_table(self):
        self.assertFails(GOOD.replace("Table~\\ref{stdamotypes}.\n\n\\begin{Csynopsis}",
                                      "Table~\\ref{nosuchtable}.\n\n\\begin{Csynopsis}"), "nosuchtable")

    def test_generic_without_target(self):
        broken = GOOD.replace("TYPE @\\FuncDecl{shmem\\_ctx\\_\\FuncParam{TYPENAME}\\_atomic\\_inc}@"
                              "(shmem_ctx_t ctx, TYPE *dest, int pe);\n", "")
        self.assertFails(broken, "maps int to missing shmem_ctx_int_atomic_inc")

    def test_deprecated_row_must_match_a_deprecate_block(self):
        bad = tree(GOOD)
        bad._files["backmatter.tex"] = BACKMATTER.replace(
            "\\endhead", "\\endhead\n    \\CorCpp: \\FuncRef{shmem\\_int\\_atomic\\_inc} & 1.4 & Current & x \\\\ \\hline")
        with self.assertRaises(extract_spec.SpecError) as cm:
            extract_spec.extract(bad)
        self.assertIn("shmem_int_atomic_inc is not in a DeprecateBlock", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
