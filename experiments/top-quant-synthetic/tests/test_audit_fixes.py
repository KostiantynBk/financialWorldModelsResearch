"""Regression tests for navigator audit findings (1 Dec 2026): action-order independence, policy boundary,
immutable filing history."""
import itertools
import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synthledger import (AsOfView, Assumptions, CashAcquisition, CashDividend, Decision, Filing,  # noqa: E402
                         InputError, Ledger, LookAheadError, MarketData, MembershipEvent, PolicyContext, Split,
                         StockDistribution)
from synthledger.fixtures import A, B, C, D, E, at, events, world  # noqa: E402

NOFEE = Assumptions(fee_rate=0.0)


def all_in_a(ctx):
    return Decision.weights(ctx.arm, 0, "A-100", {A: 1.0}) if ctx.t == 0 else None


class ActionOrder(unittest.TestCase):
    def navigator_case(self, order):
        """Own 5 A (NAV 100). Ex s2: A distributes 1 B per A and B pays 1/share. Entitlement is the close of s1,
        when B holdings are 0: NAV 5*15 + 5*5 = 100, receivable 0, in either input order."""
        acts = [lambda cal: StockDistribution(A, at(cal, 0, 12), 2, B, 1.0),
                lambda cal: CashDividend(B, at(cal, 0, 12), 2, 3, 1.0)]
        m = world({A: [20, 20, 15, 15], B: [5, 5, 5, 5]}, actions=[acts[i] for i in order])
        return Ledger(m, "P", NOFEE, initial_nav=100.0).run(all_in_a, 3)

    def test_navigator_example_both_orders(self):
        for order in ((0, 1), (1, 0)):
            with self.subTest(order=order):
                L = self.navigator_case(order)
                self.assertAlmostEqual(L.daily[2].nav, 100.0, delta=1e-12)
                self.assertEqual(L.daily[2].receivable, 0.0)
                self.assertAlmostEqual(L.shares[B], 5.0, delta=1e-12)
                self.assertEqual(len(events(L, "dividend_entitlement")), 0)

    def test_mixed_actions_any_permutation(self):
        # One action per security (two on the same security are rejected separately); each distribution lands in
        # a security that also pays a dividend the same ex session, plus an unrelated split.
        acts = [lambda cal: StockDistribution(A, at(cal, 0, 12), 2, C, 0.5),
                lambda cal: CashDividend(C, at(cal, 0, 12), 2, 3, 0.2),
                lambda cal: StockDistribution(B, at(cal, 0, 12), 2, E, 1.0),
                lambda cal: CashDividend(E, at(cal, 0, 12), 2, 2, 0.3),
                lambda cal: Split(D, at(cal, 0, 12), 2, 3.0)]
        series = {A: [10, 10, 9, 9], B: [10, 10, 9.7, 9.7], C: [4, 4, 4, 4], D: [9, 9, 3, 3], E: [1, 1, 1, 1]}
        results = set()
        for perm in itertools.permutations(range(len(acts))):
            m = world(series, members=[A, B, C, D], actions=[acts[i] for i in perm])
            L = Ledger(m, "P").run(lambda ctx: Decision.weights(ctx.arm, 0, "X", {A: .2, B: .2, C: .2, D: .2})
                                   if ctx.t == 0 else None, 3)
            results.add(repr(([(d.nav, d.cash, d.receivable, d.fee) for d in L.daily], sorted(L.shares.items()),
                              L.events)))
        self.assertEqual(len(results), 1)

    def test_ambiguous_combinations_rejected(self):
        for second in (lambda cal: Split(B, at(cal, 0, 12), 2, 2.0),
                       lambda cal: CashAcquisition(B, at(cal, 0, 12), 2, 3, 6.0)):
            with self.subTest(second=second), self.assertRaises(InputError):
                world({A: [20, 20, 15, 15], B: [5, 5, 5, 5]},
                      events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 0, 12), 2)],
                      actions=[lambda cal: StockDistribution(A, at(cal, 0, 12), 2, B, 1.0), second])


def suffix_world(variant):
    """Identical through the close of s2; variant 1 changes everything that is only announced/priced after s2."""
    later_prices = {A: [12, 13], B: [8, 7], D: [11, 12]} if variant else {A: [11, 11], B: [9, 9], D: [10, 10]}
    series = {A: [10, 10, 10] + later_prices[A], B: [10, 10, 10] + later_prices[B], D: [10, 10, 10] + later_prices[D]}
    ev, acts, fl = [], [], [lambda cal: Filing(A, date(9000, 12, 31), 0, at(cal, 0, 18), (("ocf", 1.0),))]
    if variant:
        ev = [lambda cal: MembershipEvent(D, "ADD", at(cal, 3, 12), 4)]
        acts = [lambda cal: CashDividend(A, at(cal, 3, 12), 4, 4, 0.5)]
        fl += [lambda cal: Filing(A, date(9000, 12, 31), 1, at(cal, 3, 8), (("ocf", -9.0),)),
               lambda cal: Filing(B, date(9000, 12, 31), 0, at(cal, 3, 8), (("ocf", 2.0),))]
    return world(series, members=[A, B], events=ev, actions=acts, filings=fl)


class PolicyBoundary(unittest.TestCase):
    def capture(self, market, until=2):
        seen = []

        def policy(ctx):
            seen.append(ctx)
            if ctx.t == 0:
                return Decision.weights(ctx.arm, 0, "EW-50", {A: .25, B: .25})
            if ctx.t == 2:
                return Decision.weights(ctx.arm, 2, "A-60", {A: .6})
            return None
        L = Ledger(market, "P").run(policy, until + 1)
        return L, seen

    def test_future_suffix_mutation_invisible(self):
        L0, c0 = self.capture(suffix_world(0))
        L1, c1 = self.capture(suffix_world(1))
        for a, b in zip(c0, c1):
            self.assertEqual(a.fingerprint(), b.fingerprint(), f"context differs at t={a.t}")
        self.assertEqual([r["sha256"] for r in L0.decisions], [r["sha256"] for r in L1.decisions])
        self.assertNotEqual(L0.daily[3].nav, L1.daily[3].nav)  # the suffix really differs

    def test_policy_gets_context_not_ledger(self):
        _, seen = self.capture(suffix_world(0))
        for ctx in seen:
            self.assertIsInstance(ctx, PolicyContext)
            ctx.fingerprint()  # raises TypeError if any field is not plain data
            for v in vars(ctx).values():
                self.assertNotIsInstance(v, (Ledger, MarketData, AsOfView))
                self.assertFalse(callable(v))
            self.assertEqual(len(ctx.quote_history), ctx.t + 1)

    def test_peeking_raises(self):
        def peek(ctx):
            ctx.quote(A, ctx.t + 1)
        with self.assertRaises(LookAheadError):
            Ledger(suffix_world(0), "P").run(peek, 2)

    def test_context_is_read_only_copy(self):
        L, seen = self.capture(suffix_world(0))
        ctx = seen[-1]
        with self.assertRaises(TypeError):
            ctx.holdings[A] = 99.0
        with self.assertRaises(TypeError):
            ctx.quote_history[0][A] = None
        with self.assertRaises(Exception):
            ctx.cash = 1e9
        self.assertNotEqual(L.shares.get(A), 99.0)

    def test_context_fee_quote_matches_ledger_record(self):
        m = suffix_world(0)
        quotes = []

        def policy(ctx):
            if ctx.t in (0, 2):
                target = ((A, .25), (B, .25)) if ctx.t == 0 else ((A, .6),)
                quotes.append(ctx.projected_fee_fraction(target))
                return Decision(ctx.arm, ctx.t, "X", target)
            return None
        L = Ledger(m, "P").run(policy, 3)
        self.assertEqual(quotes, [r["projected_fee_fraction"] for r in L.decisions])

    def test_lookback_bounds_history(self):
        L = Ledger(suffix_world(0), "P")
        L.advance(), L.advance()
        ctx = L.policy_context(lookback=1)
        self.assertEqual((ctx.first_session, len(ctx.quote_history)), (1, 2))
        with self.assertRaises(InputError):
            ctx.quote(A, 0)
        self.assertEqual(len(ctx.total_returns(A, 5)), 1)


class FilingHistory(unittest.TestCase):
    def test_external_mutation_cannot_rewrite_history(self):
        values = [["ocf", 1.0]]
        m = world({A: [10] * 3}, filings=[lambda cal: Filing(A, date(9000, 12, 31), 0, at(cal, 0, 18), values)])
        values[0][1] = -50.0
        values.append(["new", 3.0])
        f = m.as_of(2).filings(A)[0]
        self.assertEqual(f.values, (("ocf", 1.0),))
        self.assertIsInstance(f.values, tuple)

    def test_bad_filing_values_rejected(self):
        for vals in ((("ocf", 1.0), ("ocf", 2.0)), (("ocf",),), 5, (("", 1.0),)):
            with self.subTest(vals=vals), self.assertRaises(InputError):
                world({A: [10] * 3}, filings=[lambda cal: Filing(A, date(9000, 12, 31), 0, at(cal, 0, 18), vals)])

    def test_period_end_after_release_rejected(self):
        with self.assertRaises(InputError):
            world({A: [10] * 3}, filings=[lambda cal: Filing(A, date(9001, 1, 3), 0, at(cal, 0, 18), ())])


class CostEstimate(unittest.TestCase):
    """Navigator audit 2 (1 Dec 2026): t-known projected costs for unquoted additions and compulsory cash."""

    def test_unquoted_addition_costed_and_cash_limited(self):
        m = world({A: [10] * 4, D: [None, None, 20, 20]}, members=[A],
                  events=[lambda cal: MembershipEvent(D, "ADD", at(cal, 0, 12), 2)])
        L = Ledger(m, "P").run(lambda ctx: Decision.weights(ctx.arm, 1, "D-100", {D: 1.0}) if ctx.t == 1 else None, 2)
        rec, fill = L.decisions[0], events(L, "fill")[0]
        self.assertEqual(rec["projected_unquoted_notional"], [D])
        self.assertAlmostEqual(rec["projected_fee_fraction"], 0.001 / 1.001, delta=1e-15)  # buy scaled to 1/1.001
        self.assertAlmostEqual(rec["projected_fee_fraction"], fill["fee"] / fill["nav_before"], delta=1e-15)

    def test_unquoted_name_never_invents_a_price(self):
        m = world({A: [10] * 4, D: [None, None, 20, 20]}, members=[A],
                  events=[lambda cal: MembershipEvent(D, "ADD", at(cal, 0, 12), 2)])
        L = Ledger(m, "P")
        L.advance()
        ctx = L.policy_context()
        plan = ctx.projection(((D, 0.4), (A, 0.4)))
        self.assertNotIn(D, plan.shares_after)
        self.assertAlmostEqual(plan.notional[D], 0.4, delta=1e-15)
        with self.assertRaises(InputError):
            ctx.quote(D)

    def test_projection_equals_realized_on_flat_prices(self):
        """With t+1 prices equal to t prices and no ex-date at t+1, f-hat must equal the realized fill cost / NAV for
        every combination of known exit, consideration timing and receivable due date (all t-known)."""
        cases = 0
        for exit_kind in (None, "sale", "acq_now", "acq_later"):
            for div_pay in (None, 3, 5):
                for target in ({A: 1.0}, {A: 0.3}, {A: 0.6, C: 0.4}, {}):
                    ev, acts = [], []
                    if exit_kind:
                        ev.append(lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 3))
                    if exit_kind == "acq_now":
                        acts.append(lambda cal: CashAcquisition(B, at(cal, 1, 12), 3, 3, 12.0))
                    if exit_kind == "acq_later":
                        acts.append(lambda cal: CashAcquisition(B, at(cal, 1, 12), 3, 5, 12.0))
                    if div_pay:
                        acts.append(lambda cal, p=div_pay: CashDividend(A, at(cal, 0, 12), 2, p, 0.4))
                    m = world({A: [10] * 6, B: [10] * 6, C: [5] * 6}, events=ev, actions=acts)

                    def policy(ctx, target=target):
                        if ctx.t == 0:
                            return Decision.weights(ctx.arm, 0, "EW", {A: .3, B: .3, C: .3})
                        if ctx.t == 2:
                            return Decision.weights(ctx.arm, 2, "X", target)
                        return None
                    L = Ledger(m, "P", Assumptions(fee_rate=0.002, half_spread=0.0005)).run(policy, 3)
                    fill = events(L, "fill")[1]
                    realized = (fill["fee"] + fill["spread_cost"]) / fill["nav_before"]
                    with self.subTest(exit=exit_kind, div_pay=div_pay, target=target):
                        self.assertAlmostEqual(L.decisions[1]["projected_fee_fraction"], realized, delta=1e-14)
                    cases += 1
        self.assertEqual(cases, 48)

    def test_receivable_not_spendable_in_projection(self):
        m = world({A: [10] * 6, B: [10] * 6}, events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 3)],
                  actions=[lambda cal: CashAcquisition(B, at(cal, 1, 12), 3, 5, 12.0)])
        L = Ledger(m, "P")
        L.run(lambda ctx: Decision.weights(ctx.arm, 0, "EW", {A: .25, B: .25}) if ctx.t == 0 else None, 2)
        shares, cash, later = L.policy_context().prefill()
        self.assertEqual(sorted(shares), [A])
        self.assertAlmostEqual(later, 0.3, delta=1e-15)
        self.assertAlmostEqual(cash, 0.4995, delta=1e-15)
        plan = L.policy_context().projection(((A, 1.0),))
        self.assertAlmostEqual(plan.buys[A], 0.4995 / 1.001, delta=1e-15)
        self.assertEqual(plan.cash_after, 0.0)


class HaltedUntilReadded(unittest.TestCase):
    def test_readd_after_halted_exit_rejected(self):
        with self.assertRaises(InputError):
            world({A: [10] * 5, B: [10, 10, ("H", 10), 10, 10]},
                  events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 2),
                          lambda cal: MembershipEvent(B, "ADD", at(cal, 3, 12), 4)])

    def test_readd_after_tradable_exit_allowed(self):
        m = world({A: [10] * 5, B: [10] * 5},
                  events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 2),
                          lambda cal: MembershipEvent(B, "ADD", at(cal, 3, 12), 4)])
        self.assertTrue(m.is_member(B, 4))

    def test_halted_distribution_later_added_rejected(self):
        with self.assertRaises(InputError):
            world({A: [10] * 5, E: [1, 1, ("H", 1), 1, 1]}, members=[A],
                  events=[lambda cal: MembershipEvent(E, "ADD", at(cal, 2, 12), 4)],
                  actions=[lambda cal: StockDistribution(A, at(cal, 0, 12), 2, E, 1.0)])


if __name__ == "__main__":
    unittest.main()
