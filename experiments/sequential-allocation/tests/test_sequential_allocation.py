"""Fixture tests on fabricated parameters only. None of these tests evaluates a recorded study cell
(two-decision q=1/2, c=0.6/0.8; six-decision 0.65 / 0.90 / 0.50; fixed-equity u=1/10, k=3/1000).

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gate0_exact as G  # noqa: E402
import two_decision_check as TD  # noqa: E402
import verify_joint_downside_book as J  # noqa: E402
import verify_sequential_allocation_gate0 as V  # noqa: E402


class TwoDecision(unittest.TestCase):
    q, c = F(3, 10), F(1, 2)  # fabricated

    def test_enumerates_27_policies_and_closed_forms(self):
        r = TD.check(self.q, self.c)
        self.assertEqual(r["nonanticipative_policies_enumerated"], 27)
        # Design-note closed forms: adaptive = 1 - 2c + q; precommitted = max(0, 2q - 2c, 1 - 2c).
        self.assertEqual(F(r["_exact"]["best_feedback"]), max(F(0), 1 - 2 * self.c + self.q))
        self.assertAlmostEqual(r["best_precommitted_schedule"],
                               float(max(F(0), 2 * self.q - 2 * self.c, 1 - 2 * self.c)))
        self.assertEqual(F(r["_exact"]["clairvoyant"]),
                         self.q * max(F(0), 2 - 2 * self.c) + (1 - self.q) * max(F(0), 1 - 2 * self.c))

    def test_feedback_never_below_precommitted_and_bound(self):
        for q, c in product((F(1, 10), F(2, 5), F(9, 10)), (F(1, 5), F(7, 10), F(1))):
            r = TD.check(q, c)
            self.assertGreaterEqual(r["best_feedback"], r["best_precommitted_schedule"])
            self.assertLessEqual(r["best_feedback"], r["clairvoyant_regime_at_entry_infeasible"] + 1e-15)
            self.assertGreaterEqual(r["best_feedback"], 0.0)  # cash is always feasible


class SixDecision(unittest.TestCase):
    # Fabricated cell: P(up | sign +) = 3/5 (edge 8 bp), retentions 19/20 and 9/20 (mean 7/10, matching the
    # author's hard-coded pooled planner), cost 10 bp per unit traded.
    P_UP, RP, RF = F(3, 5), F(19, 20), F(9, 20)
    EDGE = G.MOVE * (2 * P_UP - 1)

    @classmethod
    def setUpClass(cls):
        cls.m = G.make(cls.P_UP, cls.RP, cls.RF)
        cls.vals = {k: cls.m["evaluate"](cls.m[k]) for k in "abcd"}
        cls.ind = V.experiment([cls.RP, cls.RF], cls.EDGE)

    def test_dp_root_equals_forward_evaluation(self):
        root = F(1, 2) * self.m["Va"]((1,), F(0))[0] + F(1, 2) * self.m["Va"]((-1,), F(0))[0]
        self.assertEqual(root, self.vals["a"])

    def test_bayes_dominates(self):
        self.assertTrue(all(self.vals["a"] >= self.vals[k] for k in "bcd"))

    def test_independent_solver_agrees_exactly(self):
        got = {k: F(v["net_exact"]) for k, v in self.ind["expected_net_bps_by_policy"].items()}
        self.assertEqual(got["known_law"], self.vals["a"])
        self.assertEqual(got["pooled"], self.vals["b"])
        self.assertEqual(got["sign"], self.vals["c"])
        self.assertEqual(got["cash"], 0)

    def test_controls(self):
        same = G.make(self.P_UP, F(7, 10), F(7, 10))
        self.assertEqual(same["evaluate"](same["a"]), same["evaluate"](same["b"]))
        self.assertEqual(V.experiment([F(7, 10)] * 2, self.EDGE)["sequences_with_difference"], 0)
        flat = G.make(F(1, 2), self.RP, self.RF)
        self.assertEqual(flat["evaluate"](flat["a"]), 0)
        self.assertLess(flat["evaluate"](flat["c"]), 0)  # sign-following pays costs only


class FixedEquityBook(unittest.TestCase):
    def test_trade_identities_on_fabricated_books(self):
        for y, k, d, part in product((F(1, 5), F(3, 5)), (F(1, 200), F(1, 20)), (-1, 1), (F(1, 3), F(1))):
            a, b, size, buy, fees = J.trade(y, k, d, part)  # asserts self-financing internally
            eta = (1 - k) / (1 + k)
            self.assertEqual(buy, size * eta)
            for K, C, A, B in product((F(1), F(2)), (F(9, 10),), (F(4, 5), F(6, 5)), (F(7, 10), F(5, 4))):
                hold = K * C + y * A + (1 - y) * B
                new = K * C + a * A + b * B
                bought, sold = (A, B) if d == 1 else (B, A)
                self.assertEqual(new - hold, size * (eta * bought - sold))

    def test_hedge_factorisation_on_fabricated_shock(self):
        u, k = F(1, 5), F(1, 100)  # fabricated; small tilt helps iff u^2 > 2k
        for part in (F(1, 4), F(1, 2), F(1)):
            a, b, _, _, fee = J.trade(F(1, 2), k, -1, part)
            z = F(1, 2) - a / (a + b)
            hold = [1 + h * u + (1 + h * u) / 2 + (1 - h * u) / 2 for h in (1, -1)]
            new = [(1 + h * u) + a * (1 + h * u) + b * (1 - h * u) for h in (1, -1)]
            diff = new[0] * new[1] - hold[0] * hold[1]
            self.assertEqual(diff, 4 * z * (u * u - 2 * k - z * (3 * k * k + (1 - 2 * k) * u * u)) / (1 + 2 * k * z) ** 2)
            self.assertEqual((sum(new) - sum(hold)) / 2, -fee)  # fees reduce mean wealth
            if part == 1:
                self.assertEqual(diff > 0, u * u * (1 + 2 * k) > k * (4 + 3 * k))


if __name__ == "__main__":
    unittest.main()
