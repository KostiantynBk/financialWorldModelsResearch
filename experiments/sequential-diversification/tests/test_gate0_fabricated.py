"""Exact gate-0 solver checks under a FABRICATED law (never the recorded SDB v0 law).

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from decimal import Decimal
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate0"))
import sdb_v0_gate0 as G  # noqa: E402

FABRICATED = dict(U=Fr(1, 20), EPS=Fr(3, 10), LAM=Fr(1, 5), K=Fr(1, 500), W_UP=2)


class FabricatedLaw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = {k: getattr(G, k) for k in FABRICATED}
        for k, v in FABRICATED.items():
            setattr(G, k, v)
        G._V.clear()
        G._ln.clear()
        cls.pols = {"H": G.pol_H, "F": G.pol_F, "C1": G.pol_C1, "M": G.pol_M, "K": G.pol_K}
        cls.rec = {}
        cls.res = {n: G.evaluate(p, cls.rec if n == "K" else None) for n, p in cls.pols.items()}

    @classmethod
    def tearDownClass(cls):
        for k, v in cls.saved.items():
            setattr(G, k, v)
        G._V.clear()
        G._ln.clear()

    def test_probability_and_fee_identity(self):
        for n, r in self.res.items():
            self.assertEqual(r["p"], 1, n)
            self.assertEqual(r["eW"], 2 - r["efee"], n)  # fair returns: mean wealth falls only by fees

    def test_dp_root_equals_forward_evaluator(self):
        root = sum((Decimal(G.seq_prob(wu).numerator) / Decimal(G.seq_prob(wu).denominator) * G.V(wu, G.START, 0)[0]
                    for wu in product("AB", repeat=G.W_UP)), Decimal(0)) - G.ln(Fr(2))
        self.assertLess(abs(root - self.res["K"]["elog"]), Decimal("1e-40"))

    def test_optimum_dominates_and_is_deterministic(self):
        self.assertTrue(all(self.res["K"]["elog"] >= r["elog"] for r in self.res.values()))
        self.assertTrue(all(len(v) == 1 for v in self.rec.values()))

    def test_label_swap_symmetry(self):
        for n in ("C1", "K"):
            rs = G.evaluate(G.swapped(self.pols[n]))
            self.assertLess(abs(rs["elog"] - self.res[n]["elog"]), Decimal("1e-40"))
            self.assertEqual(rs["efee"], self.res[n]["efee"])

    def test_trade_ledger_and_symmetric_hold(self):
        book = (Fr(1), Fr(2, 5), Fr(3, 5))
        for x in G.TARGETS:
            nb, fee, turnover = G.trade(book, x)  # asserts target-after-fees and self-financing internally
            self.assertEqual(sum(book) - sum(nb), fee)
        for core in (Fr(1), Fr(3)):
            self.assertEqual(G.one_step((core, Fr(1, 2), Fr(1, 2)), Fr(1, 2))[0], G.HOLD)


if __name__ == "__main__":
    unittest.main()
