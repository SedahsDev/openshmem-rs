#!/usr/bin/env python3
"""Unit tests for tools/symbol_audit.py's audit() on the committed files.

Usage:
    python3 openshmem-c/tools/test_symbol_audit.py [-v]

No library is needed: the "exports" are simulated from the committed
inventories, so each case pins one FAIL rule of the audit.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # importing the tools must not leave tools/__pycache__
import inventory  # noqa: E402
import symbol_audit  # noqa: E402


class Audit(unittest.TestCase):
    def setUp(self):
        self.api, self.baseline = inventory.inventory(), inventory.baseline()
        self.missing, self.dups = symbol_audit.read_expected_missing(symbol_audit.EXPECTED_MISSING)
        functions = {f["name"] for f in self.api["functions"]}
        handles = {h["name"] for h in self.api["handles"]}
        # Today's library: every 1.4 symbol that is not expected-missing.
        self.text = functions - self.missing
        self.data = handles - self.missing

    def run_audit(self, missing=None, text=None, data=None, dups=None):
        return symbol_audit.audit(self.api, self.baseline,
                                  self.missing if missing is None else missing,
                                  self.dups if dups is None else dups,
                                  self.text if text is None else text,
                                  self.data if data is None else data)

    def test_committed_list_is_consistent(self):
        summary, problems = self.run_audit()
        self.assertEqual(problems, [])
        self.assertEqual(summary, "901/901 implemented (v1.4), handles 1/1, v1.3 baseline 226/226")

    def test_today_exports_are_v13_plus_rma_thread_and_atomic_ns(self):
        # #132: the 1.3 names stay, plus the 128 non-ctx standard RMA
        # routines (16 types x 8 ops); #140: plus shmem_init_thread and
        # shmem_query_thread; #138: plus shmem_sync and shmem_sync_all; #137: plus
        # shmem_calloc; #136: plus test/wait_until; #133: plus 102 non-ctx
        # shmem_*_atomic_* names (12 standard types x 5 ops, 14 extended types
        # x 3 ops); #134: plus 42 non-ctx bitwise names (7 bitamotypes x
        # and/or/xor and fetch_and/fetch_or/fetch_xor); #145: plus the four
        # context-management routines and the SHMEM_CTX_DEFAULT handle;
        # #146: plus the 226 context RMA routines (the 24 stdrmatypes x put,
        # get, put_nbi, get_nbi, iput, iget, p, g; the five sizes x put, get,
        # put_nbi, get_nbi, iput, iget; the four mem forms). #147: plus the 144
        # context AMOs (the same three tables, shmem_ctx_ prefix). Nothing
        # stays missing.
        v13 = {f["name"] for f in self.baseline["functions"]}
        self.assertTrue(v13 <= self.text)
        typenames = (
            "schar", "uchar", "ushort", "uint", "ulong", "ulonglong",
            "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
            "size", "ptrdiff",
        )
        ops = ("put", "get", "p", "g", "iput", "iget", "put_nbi", "get_nbi")
        extra = {f"shmem_{tn}_{op}" for tn in typenames for op in ops}
        self.assertEqual(len(extra), 128)
        extra |= {"shmem_init_thread", "shmem_query_thread", "shmem_sync", "shmem_sync_all", "shmem_calloc"}
        # #136: 14 shmem_TYPENAME_test plus the 10 wait_until names that are
        # not in the 1.3 baseline. Derived from the inventory's
        # p2psynctypes table (shmem14-api.json). Non-ctx. The 1.5
        # _all/_any/_some forms are not in that table.
        p2p = [row["typename"] for row in self.api["type_tables"]["p2psynctypes"]["types"]]
        self.assertEqual(p2p, [
            "short", "int", "long", "longlong", "ushort", "uint", "ulong",
            "ulonglong", "int32", "int64", "uint32", "uint64", "size", "ptrdiff",
        ])
        tests = {f"shmem_{tn}_test" for tn in p2p}
        self.assertEqual(len(tests), 14)
        wait_new = {f"shmem_{tn}_wait_until" for tn in p2p} - v13
        self.assertEqual(len(wait_new), 10)
        extra |= tests | wait_new
        std = (
            "int", "long", "longlong", "uint", "ulong", "ulonglong",
            "int32", "int64", "uint32", "uint64", "size", "ptrdiff",
        )
        std_ops = ("compare_swap", "fetch_add", "fetch_inc", "add", "inc")
        ext = ("float", "double") + std
        ext_ops = ("fetch", "set", "swap")
        atomic = {f"shmem_{tn}_atomic_{op}" for tn in std for op in std_ops}
        atomic |= {f"shmem_{tn}_atomic_{op}" for tn in ext for op in ext_ops}
        self.assertEqual(len(atomic), 102)
        extra |= atomic
        bit = [row["typename"] for row in self.api["type_tables"]["bitamotypes"]["types"]]
        self.assertEqual(bit, [
            "uint", "ulong", "ulonglong", "int32", "int64", "uint32", "uint64",
        ])
        bit_ops = ("and", "or", "xor", "fetch_and", "fetch_or", "fetch_xor")
        bitwise = {f"shmem_{tn}_atomic_{op}" for tn in bit for op in bit_ops}
        self.assertEqual(len(bitwise), 42)
        extra |= bitwise
        ctx = {"shmem_ctx_create", "shmem_ctx_destroy", "shmem_ctx_quiet", "shmem_ctx_fence"}
        extra |= ctx
        rma = [row["typename"] for row in self.api["type_tables"]["stdrmatypes"]["types"]]
        self.assertEqual(len(rma), 24)
        ctx_rma = {f"shmem_ctx_{tn}_{op}" for tn in rma for op in ops}
        ctx_rma |= {f"shmem_ctx_{op}{bits}" for bits in (8, 16, 32, 64, 128)
                    for op in ("put", "get", "iput", "iget")}
        ctx_rma |= {f"shmem_ctx_{op}{bits}_nbi" for bits in (8, 16, 32, 64, 128) for op in ("put", "get")}
        ctx_rma |= {f"shmem_ctx_{op}mem{nbi}" for op in ("put", "get") for nbi in ("", "_nbi")}
        self.assertEqual(len(ctx_rma), 226)
        extra |= ctx_rma
        ctx_atomic = {n.replace("shmem_", "shmem_ctx_", 1) for n in atomic | bitwise}
        self.assertEqual(len(ctx_atomic), 144)
        extra |= ctx_atomic
        self.assertEqual(self.text - v13, extra)
        self.assertEqual({n for n in self.text if n.startswith("shmem_ctx_")}, ctx | ctx_rma | ctx_atomic)
        self.assertEqual(self.missing, set())
        self.assertEqual(self.data, {"SHMEM_CTX_DEFAULT"})

    def test_new_export_without_deleting_its_line_fails(self):
        # expected-missing.txt is empty since #146 + #147, so the probe lists
        # an exported routine again: exporting a name that is still listed
        # must fail.
        _, problems = self.run_audit(missing=self.missing | {"shmem_ctx_int_atomic_add"})
        self.assertTrue(any("still listed in expected-missing.txt (1): shmem_ctx_int_atomic_add" in p
                            for p in problems), problems)

    def test_new_export_with_its_line_deleted_passes(self):
        # Simulate the pre-export state (X absent and listed), then the
        # export with its line deleted (today's state).
        summary, problems = self.run_audit(missing=self.missing | {"shmem_ctx_int_atomic_add"},
                                           text=self.text - {"shmem_ctx_int_atomic_add"})
        self.assertEqual(problems, [])
        self.assertTrue(summary.startswith("900/901 implemented"), summary)
        summary, problems = self.run_audit()
        self.assertEqual(problems, [])
        self.assertTrue(summary.startswith("901/901 implemented"), summary)

    def test_handle_export(self):
        # #145 exports the handle: listing it again, or losing the export,
        # both fail.
        _, problems = self.run_audit(missing=self.missing | {"SHMEM_CTX_DEFAULT"})
        self.assertTrue(any("still listed" in p and "SHMEM_CTX_DEFAULT" in p for p in problems), problems)
        _, problems = self.run_audit(data=set())
        self.assertTrue(any(p.startswith("missing and not expected-missing (1): SHMEM_CTX_DEFAULT")
                            for p in problems), problems)

    def test_lost_v13_routine_fails_twice(self):
        _, problems = self.run_audit(text=self.text - {"shmem_long_fadd"})
        self.assertTrue(any(p.startswith("missing and not expected-missing (1): shmem_long_fadd") for p in problems))
        self.assertTrue(any(p.startswith("v1.3 routines not exported (1): shmem_long_fadd") for p in problems))

    def test_v13_routine_cannot_be_listed(self):
        _, problems = self.run_audit(missing=self.missing | {"shmem_long_fadd"},
                                     text=self.text - {"shmem_long_fadd"})
        self.assertTrue(any("v1.3 routines listed in expected-missing.txt" in p for p in problems), problems)

    def test_non_spec_exports_fail(self):
        _, problems = self.run_audit(text=self.text | {"shmem_bogus"}, data={"SHMEM_BOGUS"})
        self.assertTrue(any("non-spec" in p and "shmem_bogus" in p and "SHMEM_BOGUS" in p for p in problems),
                        problems)

    def test_non_spec_exports_of_either_kind_fail(self):
        # A SHMEM_* code symbol and a shmem_* data symbol are non-spec too.
        _, problems = self.run_audit(text=self.text | {"SHMEM_BOGUS_FN"}, data={"shmem_bogus_obj"})
        self.assertTrue(any("non-spec" in p and "SHMEM_BOGUS_FN" in p and "shmem_bogus_obj" in p
                            for p in problems), problems)

    def test_handle_exported_as_text_fails(self):
        # #153 gate note 1: a code symbol named like the handle is not the
        # handle; it must fail whether or not the data symbol is exported.
        _, problems = self.run_audit(text=self.text | {"SHMEM_CTX_DEFAULT"})
        self.assertTrue(any("wrong symbol kind" in p and "SHMEM_CTX_DEFAULT" in p for p in problems), problems)
        _, problems = self.run_audit(text=self.text | {"SHMEM_CTX_DEFAULT"}, data=set())
        self.assertTrue(any("wrong symbol kind" in p and "SHMEM_CTX_DEFAULT" in p for p in problems), problems)

    def test_function_exported_as_data_fails(self):
        _, problems = self.run_audit(data={"shmem_sync_all"})
        self.assertTrue(any("wrong symbol kind" in p and "shmem_sync_all" in p for p in problems), problems)
        _, problems = self.run_audit(missing=self.missing - {"shmem_sync_all"}, data={"shmem_sync_all"})
        self.assertTrue(any("wrong symbol kind" in p and "shmem_sync_all" in p for p in problems), problems)

    def test_unknown_or_duplicate_lines_fail(self):
        _, problems = self.run_audit(missing=self.missing | {"shmem_nonesuch"}, dups={"shmem_sync"})
        self.assertTrue(any("not in the v1.4 inventory: shmem_nonesuch" in p for p in problems), problems)
        self.assertTrue(any("lists symbols twice: shmem_sync" in p for p in problems), problems)

    def test_missing_unlisted_1_4_routine_fails(self):
        # A 1.4 routine that is neither exported nor listed fails.
        _, problems = self.run_audit(text=self.text - {"shmem_ctx_int_atomic_add"})
        self.assertTrue(any(p.startswith("missing and not expected-missing (1): shmem_ctx_int_atomic_add")
                            for p in problems))


class Surface(unittest.TestCase):
    def test_v13_baseline_is_a_subset(self):
        self.assertEqual(inventory.check_surface(inventory.baseline(), inventory.inventory()), [])

    def test_header_surface_is_the_v14_inventory(self):
        # #128: shmem.h declares the whole 1.4 inventory.
        surface = inventory.header_surface()
        self.assertEqual(surface, inventory.inventory())
        self.assertEqual(inventory.check_surface(surface, inventory.inventory()), [])

    def test_surface_drift_is_caught(self):
        surface = inventory.baseline()
        surface["functions"].append({"name": "shmem_bogus"})
        surface["generics"][0]["types"].append({"type": "int", "function": "shmem_long_add"})
        problems = inventory.check_surface(surface, inventory.inventory())
        self.assertTrue(any("shmem_bogus" in p for p in problems), problems)
        self.assertTrue(any("shmem_long_add" in p for p in problems), problems)

    def generic(self, surface, name):
        return next(g for g in surface["generics"] if g["name"] == name)

    def test_ctx_table_drift_is_caught(self):
        # #153 gate note 3: the context selection table is compared too.
        surface = inventory.header_surface()
        self.generic(surface, "shmem_put")["ctx_types"].append({"type": "int", "function": "shmem_ctx_long_put"})
        problems = inventory.check_surface(surface, inventory.inventory())
        self.assertTrue(any("shmem_put maps ctx_types" in p and "shmem_ctx_long_put" in p for p in problems),
                        problems)

    def test_ctx_table_on_a_generic_without_a_context_form(self):
        surface = inventory.header_surface()
        self.generic(surface, "shmem_test")["ctx_types"] = [{"type": "int", "function": "shmem_int_test"}]
        problems = inventory.check_surface(surface, inventory.inventory())
        self.assertTrue(any("shmem_test has a context table" in p for p in problems), problems)

    def test_generic_target_must_be_declared(self):
        surface = inventory.header_surface()
        surface["functions"] = [f for f in surface["functions"] if f["name"] != "shmem_ctx_int_put"]
        problems = inventory.check_surface(surface, inventory.inventory())
        self.assertTrue(any("shmem_put targets functions the surface does not declare (ctx_types): "
                            "shmem_ctx_int_put" in p for p in problems), problems)

    def test_non_spec_handle_is_caught(self):
        surface = inventory.header_surface()
        surface["handles"].append({"name": "SHMEM_CTX_BOGUS"})
        problems = inventory.check_surface(surface, inventory.inventory())
        self.assertTrue(any("handles not in the v1.4 inventory: SHMEM_CTX_BOGUS" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
