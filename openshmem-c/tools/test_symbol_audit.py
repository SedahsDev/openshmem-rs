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
        self.assertEqual(summary, "226/901 implemented (v1.4), handles 0/1, v1.3 baseline 226/226")

    def test_today_exports_are_exactly_the_v13_names(self):
        self.assertEqual(self.text, {f["name"] for f in self.baseline["functions"]})

    def test_new_export_without_deleting_its_line_fails(self):
        _, problems = self.run_audit(text=self.text | {"shmem_sync_all"})
        self.assertTrue(any("still listed in expected-missing.txt (1): shmem_sync_all" in p for p in problems),
                        problems)

    def test_new_export_with_its_line_deleted_passes(self):
        summary, problems = self.run_audit(missing=self.missing - {"shmem_sync_all"},
                                           text=self.text | {"shmem_sync_all"})
        self.assertEqual(problems, [])
        self.assertTrue(summary.startswith("227/901 implemented"), summary)

    def test_handle_export(self):
        _, problems = self.run_audit(data={"SHMEM_CTX_DEFAULT"})
        self.assertTrue(any("still listed" in p and "SHMEM_CTX_DEFAULT" in p for p in problems), problems)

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

    def test_unknown_or_duplicate_lines_fail(self):
        _, problems = self.run_audit(missing=self.missing | {"shmem_nonesuch"}, dups={"shmem_sync"})
        self.assertTrue(any("not in the v1.4 inventory: shmem_nonesuch" in p for p in problems), problems)
        self.assertTrue(any("lists symbols twice: shmem_sync" in p for p in problems), problems)

    def test_missing_unlisted_1_4_routine_fails(self):
        _, problems = self.run_audit(missing=self.missing - {"shmem_calloc"})
        self.assertTrue(any(p.startswith("missing and not expected-missing (1): shmem_calloc") for p in problems))


class Surface(unittest.TestCase):
    def test_surface_is_a_subset(self):
        self.assertEqual(inventory.check_surface(inventory.baseline(), inventory.inventory()), [])

    def test_surface_drift_is_caught(self):
        surface = inventory.baseline()
        surface["functions"].append({"name": "shmem_bogus"})
        surface["generics"][0]["types"].append({"type": "int", "function": "shmem_long_add"})
        problems = inventory.check_surface(surface, inventory.inventory())
        self.assertTrue(any("shmem_bogus" in p for p in problems), problems)
        self.assertTrue(any("shmem_long_add" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
