"""Synthetic tests. Set SPARSE_TEST_CUDA=1 to also run the Hopper kernels."""

import os
import unittest
from copy import deepcopy

import numpy as np

from .decision_audit import distinct, fit, menu, redistribute_rows
from .decision_eval import race, replay


def record(tag, native, alternate, *, panel="fit", width=32):
    def rounds(t):
        return [[t, t], [t, t], [t, t]]

    return dict(
        panel=panel,
        graph="cycle",
        tag=tag,
        sha=tag,
        n=8,
        m=8,
        e=24,
        width=width,
        seeds=[1, 2, 3],
        times={"U_6": rounds(native), "U_6_alt": rounds(alternate), "segmented": rounds(4)},
    )


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.train = [record("original", 1, 4), record("rows", 9, 2)]

    def test_redistribution_preserves_column_histogram(self):
        ptr = np.array([0, 2, 3, 3, 5])
        col = np.array([0, 1, 2, 1, 3])
        for m in (4, 8):
            p, c = redistribute_rows(ptr, col, m)
            self.assertEqual(len(p), len(ptr))
            np.testing.assert_array_equal(np.sort(c), np.sort(col))
            for start, end in zip(p, p[1:]):
                self.assertTrue(np.all(np.diff(c[start:end]) > 0))
            if m == 4:
                self.assertEqual(p[1], 4)
            else:
                self.assertLessEqual(np.ptp(np.diff(p)), 1)
        with self.assertRaises(ValueError):
            redistribute_rows([0, 2], [0, 0], 2)

    def test_distinct_entries_and_witnessed_width(self):
        p = fit(self.train, ["U_6"])
        self.assertEqual(p["widths"], [32])
        self.assertEqual(p["witnesses"][0]["alternate"], "rows")
        self.assertEqual(menu(p, 8, 8, 24, 32), ["U_6", "U_6_alt"])
        self.assertEqual(menu(p, 8, 8, 24, 64), ["U_6"])
        self.assertEqual(menu(p, 8, 9, 24, 32), ["U_6"])
        self.assertTrue(distinct("D_1", 8, 64, 24))
        self.assertFalse(distinct("D_1", 8, 65, 24))
        self.assertFalse(distinct("D_1", 8, 64, 225))

    def test_must_have_same_dimensions_and_different_patterns(self):
        for key, value in (
            ("m", 9),
            ("n", 9),
            ("e", 25),
            ("sha", "original"),
            ("width", 64),
            ("graph", "other"),
        ):
            data = deepcopy(self.train)
            data[1][key] = value
            self.assertEqual(fit(data, ["U_6"])["widths"], [])
        self.train[1]["times"]["U_6"][0][1] = 2
        self.assertEqual(fit(self.train, ["U_6"])["widths"], [])

    def test_reject_bad_calibration(self):
        for change in (dict(panel="test"), dict(seeds=[4, 5, 6]), dict(tag="original")):
            with self.assertRaises(ValueError):
                fit([self.train[0], dict(self.train[1], **change)], ["U_6"])
        self.train[0]["times"]["U_6_alt"][0][1] = float("nan")
        with self.assertRaises(ValueError):
            fit(self.train, ["U_6"])

    def test_pair_selection_uses_both_entries(self):
        for x in self.train:
            x["times"]["D_1"] = [[2, 2]] * 3
            x["times"]["D_1_alt"] = [[3, 3]] * 3
        self.assertEqual(fit(self.train, ["D_1", "U_6"])["program"], "U_6")
        self.train[0]["times"].pop("U_6_alt")
        self.assertEqual(fit(self.train, ["D_1", "U_6"])["program"], "D_1")

    def test_selection_is_independent_of_scoring_rounds(self):
        x = record("new", 1, 2, panel="test")
        x["times"]["U_6"] = [[1, 100], [2, 4], [3, 9]]
        self.assertEqual(race(x, ["U_6", "U_6_alt"], 3), ("U_6", 6, 15))
        self.assertEqual(race(x, ["U_6"], 3), ("U_6", 6, 18))
        with self.assertRaises(ValueError):
            race(x, ["U_6", "missing"], 3)

    def test_replay_compares_equal_budgets_and_checks_disjointness(self):
        x = record("new", 9, 1, panel="test")
        result = replay(self.train + [x], ["U_6"], ["segmented"], horizon=3, fallback="segmented")
        ratios = result["panels"]["test"]["speedup_over"]
        self.assertEqual(ratios["greedy2"], 1)
        self.assertEqual(ratios["distinct"], 1)
        self.assertAlmostEqual(ratios["no_bypass2"], (9 + 4 + 2 * 4) / (9 + 1 + 2 * 1))
        paired = result["paired"]["U_6"]
        self.assertEqual(paired["square_reversals"], 1)
        np.testing.assert_allclose(paired["speedup_by_probe_round"]["test"], [21 / 12] * 3)
        x["sha"] = "original"
        with self.assertRaises(ValueError):
            replay(self.train + [x], ["U_6"])


@unittest.skipUnless(os.getenv("SPARSE_TEST_CUDA") == "1", "opt-in Hopper integration test")
class HopperTests(unittest.TestCase):
    def test_native_bypass_and_cached_plan(self):
        import torch
        from .spmm import PROGRAMS, calibrate, prepare

        n = 128
        ptr = np.arange(n + 1) * 4
        col = np.sort((np.arange(n)[:, None] + np.arange(4)) % n, axis=1).ravel()
        records = calibrate("small", ptr, col, n, [32])
        self.assertIn(fit(records, PROGRAMS)["program"], PROGRAMS)
        self.assertNotEqual(records[0]["sha"], records[1]["sha"])
        p = torch.tensor(ptr, device="cuda")
        c = torch.tensor(col, device="cuda")
        val = torch.ones(len(col), device="cuda")
        x = torch.randn(n, 32, device="cuda")
        for k in PROGRAMS:
            policy = dict(program=k, widths=[32])
            run, out, winner, slots = prepare(policy, p, c, val, x)
            self.assertEqual(slots, [k, k + "_alt"])
            self.assertIn(winner, slots)
            torch.testing.assert_close(out, x[c].view(n, 4, 32).sum(1))
            x.mul_(2)
            torch.testing.assert_close(run(), x[c].view(n, 4, 32).sum(1))
