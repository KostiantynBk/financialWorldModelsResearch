"""Fail-closed validation, look-ahead guards and seeded invariants on invented data."""
import math
import random
import sys
import unittest
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synthledger import (OFFICIAL_PARAMETERS, Assumptions, CashAcquisition, CashDividend, Decision,  # noqa: E402
                         Filing, InputError, Ledger, LedgerError, LookAheadError, MarketData, MembershipEvent, Quote,
                         Split, StockDistribution, annualized_mean_log_diff, make_calendar, max_drawdown,
                         plan_rebalance, shadow_score)
from synthledger.fixtures import A, B, C, D, E, EW50, PRE, at, events, quotes, run, world  # noqa: E402


def market(series, **kw):
    return world(series, **kw)


class InputValidation(unittest.TestCase):
    def test_non_synthetic_id_rejected(self):
        with self.assertRaises(InputError):
            market({"NOTFAKE": [10, 10]})

    def test_real_year_calendar_rejected(self):
        with self.assertRaises(InputError):
            make_calendar(3, start=date(1999, 1, 4))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(InputError):
            market({A: [10, 10]}, events=[MembershipEvent(B, "ADD", datetime(9001, 1, 1, 12), 1)])

    def test_exit_announced_after_effective_close_rejected(self):
        with self.assertRaises(InputError):
            market({A: [10] * 3, B: [10] * 3}, events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 2, 18), 1)])

    def test_membership_must_alternate(self):
        with self.assertRaises(InputError):
            market({A: [10] * 3}, events=[lambda cal: MembershipEvent(A, "ADD", at(cal, 0, 12), 2)])

    def test_member_without_quote_rejected(self):
        with self.assertRaises(InputError):
            market({A: [10, None, 10]})

    def test_bad_prices_rejected(self):
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(InputError):
                cal = make_calendar(2)
                MarketData(cal, [{A: Quote(bad)}, {A: Quote(10.0)}], [MembershipEvent(A, "ADD", PRE, 0)])

    def test_unannounced_split_rejected(self):
        with self.assertRaises(InputError):
            market({A: [10, 10, 5]}, actions=[lambda cal: Split(A, at(cal, 2, 8), 2, 2.0)])

    def test_two_actions_same_session_rejected(self):
        with self.assertRaises(InputError):
            market({A: [10, 10, 5]}, actions=[lambda cal: Split(A, at(cal, 0, 12), 2, 2.0),
                                              lambda cal: CashDividend(A, at(cal, 0, 12), 2, 2, 0.1)])

    def test_acquisition_needs_exit(self):
        with self.assertRaises(InputError):
            market({A: [10] * 3}, actions=[lambda cal: CashAcquisition(A, at(cal, 0, 12), 2, 2, 11.0)])

    def test_distribution_needs_quote(self):
        with self.assertRaises(InputError):
            market({A: [10] * 3}, actions=[lambda cal: StockDistribution(A, at(cal, 0, 12), 2, E, 0.5)])

    def test_unsupported_action_rejected(self):
        with self.assertRaises(InputError):
            market({A: [10] * 3}, actions=[object()])

    def test_dividend_pay_before_ex_rejected(self):
        with self.assertRaises(InputError):
            market({A: [10] * 4}, actions=[lambda cal: CashDividend(A, at(cal, 0, 12), 3, 2, 0.1)])

    def test_filing_rules(self):
        cases = {
            "restatement before original": [
                lambda cal: Filing(A, date(9000, 12, 31), 0, at(cal, 2, 8), ()),
                lambda cal: Filing(A, date(9000, 12, 31), 1, at(cal, 1, 8), ())],
            "no first-published": [lambda cal: Filing(A, date(9000, 12, 31), 1, at(cal, 1, 8), ())],
            "period not ended": [lambda cal: Filing(A, date(9001, 6, 30), 0, at(cal, 1, 8), ())],
            "naive release": [Filing(A, date(9000, 12, 31), 0, datetime(9001, 1, 3, 8), ())],
            "non-finite value": [lambda cal: Filing(A, date(9000, 12, 31), 0, at(cal, 1, 8), (("x", math.nan),))],
        }
        for name, fl in cases.items():
            with self.subTest(name), self.assertRaises(InputError):
                market({A: [10] * 3}, filings=fl)

    def test_assumptions_validated(self):
        for kw in ({"fee_rate": 0.2}, {"half_spread": -0.1}, {"fill_price": "open"}, {"weight_cap": 1.5},
                   {"cash_rate_per_session": -1.0}):
            with self.subTest(kw), self.assertRaises(InputError):
                Assumptions(**kw)

    def test_no_official_parameters(self):
        self.assertEqual(dict(OFFICIAL_PARAMETERS), {})


class DecisionValidation(unittest.TestCase):
    def setUp(self):
        self.m = market({A: [10] * 6, B: [10] * 6, D: [10] * 6}, members=[A, B],
                        events=[lambda cal: MembershipEvent(D, "ADD", at(cal, 1, 12), 4),
                                lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 3)])

    def ledger_at(self, t, **kw):
        L = Ledger(self.m, "P", Assumptions(**kw))
        while L.t < t:
            L.advance()
        return L

    def test_bad_weights(self):
        L = self.ledger_at(0)
        for w in ({A: -0.1}, {A: math.nan}, {A: True}, {A: 0.7, B: 0.4}, {A: math.inf}):
            with self.subTest(w=w), self.assertRaises(InputError):
                L.submit(Decision.weights("P", 0, "X", w))
        with self.assertRaises(InputError):
            L.submit(Decision("P", 0, "X", ((A, 0.2), (A, 0.2))))

    def test_future_addition_and_known_exit_rejected(self):
        L = self.ledger_at(2)
        with self.assertRaises(InputError):
            L.submit(Decision.weights("P", 2, "X", {D: 0.5}))  # D effective s4: not for the s3 fill
        with self.assertRaises(InputError):
            L.submit(Decision.weights("P", 2, "X", {B: 0.5}))  # B exit effective s3 is known at s2
        L.submit(Decision.weights("P", 2, "X", {A: 0.5}))

    def test_unknown_or_unquoted_security_rejected(self):
        L = self.ledger_at(0)
        with self.assertRaises(InputError):
            L.submit(Decision.weights("P", 0, "X", {C: 0.5}))

    def test_wrong_session_arm_and_double_submit(self):
        L = self.ledger_at(1)
        with self.assertRaises(LedgerError):
            L.submit(Decision.weights("P", 0, "X", {A: 0.5}))  # stale (after the fact)
        with self.assertRaises(LedgerError):
            L.submit(Decision.weights("P", 2, "X", {A: 0.5}))  # from the future
        with self.assertRaises(InputError):
            L.submit(Decision.weights("Q", 1, "X", {A: 0.5}))
        L.submit(Decision.hold("P", 1))
        with self.assertRaises(LedgerError):
            L.submit(Decision.hold("P", 1))

    def test_hold_and_target_shape(self):
        L = self.ledger_at(0)
        with self.assertRaises(InputError):
            L.submit(Decision("P", 0, "HOLD", ((A, 0.5),)))
        with self.assertRaises(InputError):
            L.submit(Decision("P", 0, "EW", None))

    def test_cap_enforced(self):
        L = self.ledger_at(0, weight_cap=0.4)
        with self.assertRaises(InputError):
            L.submit(Decision.weights("P", 0, "X", {A: 0.5}))
        L.submit(Decision.weights("P", 0, "X", {A: 0.4, B: 0.4}))

    def test_no_fill_after_last_session_and_pending_at_terminal(self):
        L = self.ledger_at(5)
        with self.assertRaises(LedgerError):
            L.submit(Decision.hold("P", 5))
        L2 = self.ledger_at(4)
        L2.submit(Decision.hold("P", 4))
        with self.assertRaises(LedgerError):
            L2.finish()

    def test_closed_ledger_refuses(self):
        L = self.ledger_at(1)
        L.finish()
        with self.assertRaises(LedgerError):
            L.advance()
        with self.assertRaises(LedgerError):
            L.submit(Decision.hold("P", 1))

    def test_missing_mark_fails_closed(self):
        # B exits at s2 while halted, then has no quote at s3 although still held: cannot mark -> refuse.
        m = market({A: [10] * 4, B: [10, 10, ("H", 10), None]},
                   events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 2)])
        L = run(m, "P", {0: EW50}, 2)
        with self.assertRaises(LedgerError):
            L.advance()
        self.assertTrue(L.closed)
        with self.assertRaises(LedgerError):
            L.advance()


class LookAhead(unittest.TestCase):
    def test_view_refuses_future(self):
        m = market({A: [10, 11, 12]})
        v = m.as_of(1)
        self.assertEqual(v.quote(A).price, 11.0)
        with self.assertRaises(LookAheadError):
            v.quote(A, 2)

    def test_market_is_immutable_and_shared(self):
        m = market({A: [10, 12, 9, 11], B: [10, 8, 9, 12]})
        with self.assertRaises(TypeError):
            m.quotes(1)[A] = Quote(1.0)
        X1 = run(m, "X", {0: EW50, 2: EW50}, 3)
        run(m, "Y", {0: ("A", {A: 1.0}), 1: ("B", {B: 1.0})}, 3)
        X2 = run(m, "X", {0: EW50, 2: EW50}, 3)
        self.assertEqual([d.nav for d in X1.daily], [d.nav for d in X2.daily])

    def test_restatement_never_served(self):
        m = market({A: [10] * 4}, filings=[
            lambda cal: Filing(A, date(9000, 12, 31), 0, at(cal, 0, 18), (("ocf", 1.0),)),
            lambda cal: Filing(A, date(9000, 12, 31), 1, at(cal, 1, 18), (("ocf", -5.0),))])
        for t in range(4):
            self.assertTrue(all(f.revision == 0 for f in m.as_of(t).filings()))
        self.assertEqual(dict(m.as_of(3).filings(A)[0].values)["ocf"], 1.0)

    def test_min_full_sessions_parameter(self):
        cal = make_calendar(4)
        f = Filing(A, date(9000, 12, 31), 0, at(cal, 0, 18), ())
        m2 = MarketData(cal, quotes(4, {A: [10] * 4}), [MembershipEvent(A, "ADD", PRE, 0)], [f],
                        filing_min_full_sessions=2)
        self.assertEqual(len(m2.as_of(1).filings()), 0)
        self.assertEqual(len(m2.as_of(2).filings()), 1)


def random_world(seed, n=40, names=(A, B, C, D), split_at=None):
    rng = random.Random(seed)
    series = {s: [] for s in names}
    for sec in names:
        p = 10.0 + rng.random() * 10
        for t in range(n):
            if t:
                p *= math.exp(rng.gauss(0, 0.02))
            series[sec].append(p)
    actions = []
    if split_at is not None:
        series[A] = [p / 2 if t >= split_at else p for t, p in enumerate(series[A])]
        actions = [lambda cal: Split(A, at(cal, split_at - 1, 12), split_at, 2.0)]
    return market(series, actions=actions)


def random_policy(seed, names):
    rng = random.Random(seed)

    def policy(L):
        if L.t % 5:
            return None
        if rng.random() < 0.3:
            return Decision.hold(L.arm, L.t)
        raw = {s: rng.random() for s in names}
        invested = rng.choice([1.0, 0.75, 0.5])
        tot = sum(raw.values())
        return Decision.weights(L.arm, L.t, f"R{invested}", {s: invested * x / tot for s, x in raw.items()})
    return policy


class Invariants(unittest.TestCase):
    def test_self_financing_and_no_leverage(self):
        for seed in range(20):
            for a in (Assumptions(), Assumptions(half_spread=0.0005)):
                m = random_world(seed)
                L = Ledger(m, "P", a).run(random_policy(seed, (A, B, C, D)), 39)
                for d in L.daily:
                    self.assertGreaterEqual(d.cash, 0.0)
                    self.assertGreater(d.nav, 0.0)
                    self.assertLessEqual(d.equity, d.nav * (1 + 1e-12))
                self.assertTrue(all(q > 0 for q in L.shares.values()))
                for e in events(L, "fill"):
                    self.assertAlmostEqual(e["nav_after"], e["nav_before"] - e["fee"] - e["spread_cost"], delta=1e-12)
                    self.assertAlmostEqual(e["fee"], a.fee_rate * e["traded_value"], delta=1e-15)
                    self.assertLessEqual(sum(e["realized_weights"].values()), 1 + 1e-12)

    def test_no_costs_no_moves_no_money(self):
        m = market({A: [10] * 12, B: [20] * 12})
        L = Ledger(m, "P", Assumptions(fee_rate=0.0)).run(random_policy(3, (A, B)), 11)
        for d in L.daily:
            self.assertAlmostEqual(d.nav, 1.0, delta=1e-14)

    def test_split_is_metamorphic_noop(self):
        for seed in range(5):
            plain, split = random_world(seed), random_world(seed, split_at=17)
            L1 = Ledger(plain, "P").run(random_policy(seed, (A, B, C, D)), 39)
            L2 = Ledger(split, "P").run(random_policy(seed, (A, B, C, D)), 39)
            for d1, d2 in zip(L1.daily, L2.daily):
                self.assertAlmostEqual(d1.nav, d2.nav, delta=1e-12)
                self.assertAlmostEqual(d1.fee, d2.fee, delta=1e-15)

    def test_projection_equals_fill_when_prices_unchanged(self):
        rng = random.Random(7)
        m = market({A: [10, 10, 12, 12], B: [10, 10, 8, 8], C: [5, 5, 6, 6]})
        L = run(m, "P", {0: ("X", {A: 0.3, B: 0.3, C: 0.3})}, 2)
        w = {A: rng.random() * 0.3, B: rng.random() * 0.3, C: rng.random() * 0.3}
        rec = L.submit(Decision.weights("P", 2, "Y", w))
        day = L.advance()
        self.assertAlmostEqual(rec["projected_fee_fraction"], day.fee / L.daily[2].nav, delta=1e-15)

    def test_projection_uses_t_prices_only(self):
        m1 = market({A: [10, 10, 10], B: [10, 10, 10]})
        m2 = market({A: [10, 10, 30], B: [10, 10, 1]})
        f = []
        for m in (m1, m2):
            L = run(m, "P", {0: EW50}, 1)
            f.append(L.submit(Decision.weights("P", 1, "Z", {A: 0.5}))["projected_fee_fraction"])
        self.assertEqual(f[0], f[1])

    def test_hold_drifts(self):
        m = market({A: [10, 10, 20], B: [10, 10, 10]})
        L = run(m, "H", {0: EW50, 1: "HOLD"}, 2)
        self.assertEqual(len(events(L, "fill")), 1)
        self.assertAlmostEqual(L.daily[2].equity / L.daily[2].nav, 0.75 / 1.2495, delta=1e-12)

    def test_plan_rejects_unmarked_holding(self):
        with self.assertRaises(LedgerError):
            plan_rebalance({A: 1.0}, 0.0, 0.0, {}, (), set(), 0.001, 0.0)


class Metrics(unittest.TestCase):
    def test_max_drawdown(self):
        self.assertAlmostEqual(max_drawdown([1, 1.2, 0.9, 1.1]), 0.25, delta=1e-15)

    def test_paired_difference(self):
        self.assertAlmostEqual(annualized_mean_log_diff([1, 1.01], [1, 1]), 252 * math.log(1.01), delta=1e-12)

    def test_constant_return_cash_is_still_zero_denominator(self):
        m = market({A: [10] * 4})
        L = run(m, "cash", {}, 3, Assumptions(cash_rate_per_session=0.001))
        self.assertAlmostEqual(L.daily[3].nav, 1.001 ** 3, delta=1e-15)
        self.assertIsNone(shadow_score([d.nav for d in L.daily]).value)

    def test_shadow_needs_two_returns(self):
        self.assertIsNone(shadow_score([1, 1.1]).value)


class OfflineOnly(unittest.TestCase):
    def test_no_network_or_third_party_imports(self):
        banned = ("socket", "urllib", "http", "requests", "ssl", "ftplib", "smtplib", "subprocess", "numpy",
                  "pandas")
        for path in (ROOT / "synthledger").glob("*.py"):
            for line in path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith(("import ", "from ")):
                    mod = s.split()[1].split(".")[0]
                    self.assertNotIn(mod, banned, f"{path.name}: {s}")


if __name__ == "__main__":
    unittest.main()
