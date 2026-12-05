"""Rehearsal interface tests (synthetic only): evaluator, labels, path bank, allocator, schedule, freeze, replay."""
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synthledger import Assumptions, Decision, Ledger, PolicyContext  # noqa: E402
from synthledger.fixtures import A, B, world  # noqa: E402
from rehearsal.features import HOLD, Candidate, build_menu, snapshot_from_ctx  # noqa: E402
from rehearsal.models import DevPanel, DirectConfig, DirectModel, PathConfig, PathModel  # noqa: E402
from rehearsal.numeric import mean, stdev  # noqa: E402
from rehearsal.paths import evaluate, growth_from_returns  # noqa: E402
from rehearsal.policies import Schedule, choose, learned_policy, riskless_cash_targets, run_arm  # noqa: E402
from rehearsal.report import joined_log_diffs, stationary_bootstrap  # noqa: E402
from rehearsal.study import StudyConfig, run_study, supplied_pair_check  # noqa: E402
from rehearsal.synth import TapeSpec, devval_market, full_market  # noqa: E402

SMALL = TapeSpec(regime="informative", n_dev=300, n_val=120, n_eval=170, seed_devval=5, seed_eval=6)
FAST = StudyConfig(p_grid=(PathConfig(0.94, n_paths=20),), d_grid=(DirectConfig(1.0),), bootstrap_resamples=200)


class Evaluator(unittest.TestCase):
    def test_supplied_pair(self):
        r = supplied_pair_check()
        for w, mdd in (("w=1.0", 0.2), ("w=0.5", 0.1)):
            self.assertAlmostEqual(r[w]["label_dip"][0], r[w]["label_flat"][0], delta=1e-12)  # same terminal
            self.assertAlmostEqual(r[w]["label_dip"][1], mdd, delta=1e-12)
            self.assertEqual(r[w]["label_flat"][1], 0.0)
            self.assertEqual(r[w]["bank_dip"], r[w]["label_dip"])  # P's evaluator == D's label function

    def test_buy_and_hold_not_daily_rebalanced(self):
        # 50/50: asset 1 doubles then flat, asset 2 flat -> buy-and-hold ends at 1.5
        g = growth_from_returns([[1.0, 0.0], [0.0, 0.0]])
        self.assertAlmostEqual(math.exp(evaluate([0.5, 0.5], g)[0]), 1.5, delta=1e-12)

    def test_rejects_leverage_and_shorts(self):
        with self.assertRaises(ValueError):
            evaluate([0.8, 0.4], [[1.0, 1.0]])
        with self.assertRaises(ValueError):
            evaluate([-0.1], [[1.0]])


class DevPanelLabels(unittest.TestCase):
    def setUp(self):
        prices = [100] * 5 + [80, 100] + [100] * 23
        self.panel = DevPanel.from_market(world({A: prices, B: [50] * 30}), 29)

    def test_d_label_from_ledger_panel(self):
        y_log, y_mdd = evaluate([1.0, 0.0], self.panel.forward_growth(3, (A, B)))  # fill at 4, dip at 5
        self.assertAlmostEqual(y_log, 0.0, delta=1e-12)
        self.assertAlmostEqual(y_mdd, 0.2, delta=1e-12)
        self.assertAlmostEqual(evaluate([0.5, 0.0], self.panel.forward_growth(3, (A, B)))[1], 0.1, delta=1e-12)

    def test_purge(self):
        with self.assertRaises(ValueError):
            self.panel.forward_growth(29 - 20, (A,))

    def test_panel_bounded_at_dev_end(self):
        other = TapeSpec(**{**SMALL.__dict__, "seed_eval": 999})
        d1 = DevPanel.from_market(full_market(SMALL), SMALL.dev_end).digest()
        d2 = DevPanel.from_market(full_market(other), SMALL.dev_end).digest()
        d3 = DevPanel.from_market(devval_market(SMALL), SMALL.dev_end).digest()
        self.assertEqual(d1, d2)
        self.assertEqual(d1, d3)


class PathBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dv = devval_market(SMALL)
        cls.model = PathModel(PathConfig(0.94, n_paths=40)).fit(DevPanel.from_market(dv, SMALL.dev_end))
        cls.ctx = Ledger(dv, "PROBE", start_session=SMALL.dev_end).policy_context(lookback=253)
        cls.snap = snapshot_from_ctx(cls.ctx)

    def test_joint_shocks_preserved(self):
        bank, _ = self.model.bank(self.snap, self.ctx.t)
        cols = [[p[0][i] - 1 for p in bank] for i in range(len(self.snap.names))]
        cs = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                x, y = cols[i], cols[j]
                cs.append(sum((u - mean(x)) * (v - mean(y)) for u, v in zip(x, y))
                          / ((len(x) - 1) * stdev(x) * stdev(y)))
        self.assertGreater(mean(cs), 0.2)  # independent per-stock shuffles would give ~0

    def test_same_bank_for_every_candidate(self):
        cands = build_menu(self.snap)
        _, i1 = self.model.estimate(self.snap, cands, self.ctx.t)
        _, i2 = self.model.estimate(self.snap, cands[:3], self.ctx.t)
        self.assertEqual(i1["path_bank_digest"], i2["path_bank_digest"])
        self.assertEqual(i1["n_paths"], 120)

    def test_paths_are_relative_to_the_fill(self):
        bank, _ = self.model.bank(self.snap, self.ctx.t)
        self.assertEqual(len(bank[0]), 20)
        self.assertTrue(all(g > 0 for p in bank[:5] for step in p for g in step))


class RisklessCash(unittest.TestCase):
    """Navigator audit of 73e622d: the all-cash candidate must have the same analytical payoff in both arms."""

    @classmethod
    def setUpClass(cls):
        dv = devval_market(SMALL)
        panel = DevPanel.from_market(dv, SMALL.dev_end)
        cls.d = DirectModel(DirectConfig(1.0)).fit(panel)
        cls.p = PathModel(PathConfig(0.94, n_paths=20)).fit(panel)
        cash_led = Ledger(dv, "CASH", start_session=SMALL.dev_end)
        cls.cash_ctx = cash_led.policy_context(lookback=253)
        held = Ledger(dv, "HELD", start_session=SMALL.dev_end - 3)
        held.submit(Decision.weights("HELD", held.t, "EW", {n: 1 / 12 for n in SMALL.names()}))
        while held.t < SMALL.dev_end:
            held.advance()
        cls.held_ctx = held.policy_context(lookback=253)

    def scored(self, model, ctx, bump=0.0):
        snap = snapshot_from_ctx(ctx)
        cands = build_menu(snap)
        if bump:
            model.coef = [([cl[0] + bump] + cl[1:], [cm[0] + bump] + cm[1:]) for cl, cm in model.coef]
        try:
            raw, _ = model.estimate(snap, cands, ctx.t)
        finally:
            if bump:
                model.coef = [([cl[0] - bump] + cl[1:], [cm[0] - bump] + cm[1:]) for cl, cm in model.coef]
        est, flags = riskless_cash_targets(cands, raw, ctx.cash_rate)
        return {c.label: (e, f, r) for c, e, f, r in zip(cands, est, flags, raw)}

    def test_d_intercept_cannot_move_cash_payoff(self):
        base, bumped = self.scored(self.d, self.cash_ctx), self.scored(self.d, self.cash_ctx, bump=0.05)
        self.assertEqual(base["HOLD"][:2], ((0.0, 0.0), True))  # zero-weight book: analytic target
        self.assertEqual(bumped["HOLD"][:2], ((0.0, 0.0), True))
        self.assertNotEqual(base["HOLD"][2], (0.0, 0.0))  # the raw ridge extrapolation was not zero
        self.assertNotEqual(base["EW-100"][0], bumped["EW-100"][0])  # equity candidates do respond

    def test_nonzero_holdings_hold_is_model_scored(self):
        base, bumped = self.scored(self.d, self.held_ctx), self.scored(self.d, self.held_ctx, bump=0.05)
        self.assertFalse(base["HOLD"][1])
        self.assertNotEqual(base["HOLD"][0], bumped["HOLD"][0])

    def test_p_cash_already_analytic(self):
        sc = self.scored(self.p, self.cash_ctx)
        self.assertEqual(sc["HOLD"][2], (0.0, 0.0))  # P's own evaluator gives exactly (0, 0) for cash
        self.assertEqual(sc["HOLD"][0], (0.0, 0.0))

    def test_sale_to_cash_keeps_its_fee(self):
        self.assertGreater(self.held_ctx.projected_fee_fraction(()), 0.0)  # all-zero target from a held book
        self.assertEqual(self.cash_ctx.projected_fee_fraction(None), 0.0)
        c = Candidate("ALL-CASH", 1, {n: 0.0 for n in SMALL.names()})
        est, flags = riskless_cash_targets([c], [(0.3, 0.2)], 0.0)
        self.assertEqual((est, flags), ([(0.0, 0.0)], [True]))

    def test_nonzero_cash_rate_fails_closed(self):
        with self.assertRaises(ValueError):
            riskless_cash_targets([Candidate(HOLD, 0, {})], [(0.0, 0.0)], 0.0001)

    def test_nonzero_cash_rate_rejected_without_pure_cash_candidate(self):
        # navigator's case: mixed menu, no all-cash candidate; residual cash would still be valued at zero
        with self.assertRaises(ValueError):
            riskless_cash_targets([Candidate("mixed", 0, {A: .5}), Candidate("HOLD", 1, {A: 1.})],
                                  [(0.01, 0.)] * 2, 0.001)

    def test_learned_policy_rejects_nonzero_cash_rate(self):
        dv = devval_market(SMALL)
        led = Ledger(dv, "R", Assumptions(cash_rate_per_session=0.0001), start_session=SMALL.dev_end)
        with self.assertRaises(ValueError):
            learned_policy("R", self.p)(led.policy_context(lookback=253))


class Allocator(unittest.TestCase):
    def test_u_and_ties(self):
        cands = [Candidate(HOLD, 0, {}), Candidate("EW-100", 1, {A: 1.0}), Candidate("EW-75", 2, {A: 0.75})]
        _, k, tie = choose(cands, [(0.01, 0.1)] * 3, [0.0, 0.0, 0.0])
        self.assertEqual((k, tie), (0, True))  # all tied, equal f-hat -> menu order
        rows, k, _ = choose(cands, [(0.01, 0.1), (0.02, 0.1), (0.02, 0.1)], [0.0, 0.001, 0.0005])
        self.assertAlmostEqual(rows[1]["U"], 0.02 - 0.1 * 0.1 + math.log(1 - 0.001), delta=1e-15)
        self.assertEqual(k, 2)  # higher U from the lower projected fee; not a tie

    def test_tie_prefers_lower_fhat(self):
        cands = [Candidate("X", 0, {A: 1.0}), Candidate("Y", 1, {A: 1.0})]
        e = [(0.01 - math.log(1 - 0.002), 0.0), (0.01 - math.log(1 - 0.001), 0.0)]
        _, k, tie = choose(cands, e, [0.002, 0.001])
        self.assertEqual((k, tie), (1, True))


class ScheduleAndJoin(unittest.TestCase):
    def test_schedule(self):
        s = Schedule(10, 100).check()
        self.assertEqual(s.decisions, [10, 30, 50, 70])
        self.assertEqual(s.fills, [11, 31, 51, 71])
        self.assertEqual(s.research_end, 91)
        with self.assertRaises(ValueError):
            Schedule(10, 30).decisions

    def test_join_rejects_calendar_mismatch(self):
        a = [("9001-01-02", "T0", 1.0), ("9001-01-03", "T1", 1.1)]
        b = [("9001-01-02", "T0", 1.0), ("9001-01-04", "T1", 1.2)]
        with self.assertRaises(ValueError):
            joined_log_diffs(a, b)
        self.assertAlmostEqual(joined_log_diffs(a, a)[0], 0.0)

    def test_bootstrap_constant(self):
        r = stationary_bootstrap([0.001] * 100, mean_block=10, resamples=50)
        self.assertAlmostEqual(r["lo"], r["hi"], delta=1e-12)
        self.assertAlmostEqual(r["estimate"], 0.252, delta=1e-12)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res, cls.arms = run_study(SMALL, FAST, cost_sensitivity=False)

    def test_evaluated_and_one_clock(self):
        self.assertEqual(self.res["status"], "evaluated")
        sched = self.res["post_freeze"]["eval_schedule"]
        for arm, (_, tr) in self.arms.items():
            self.assertEqual([r["t"] for r in tr], sched["decisions"], arm)

    def test_policies_receive_only_context(self):
        model = PathModel(PathConfig(0.94, n_paths=10)).fit(DevPanel.from_market(devval_market(SMALL), SMALL.dev_end))
        inner, seen = learned_policy("X", model), []

        def decide(ctx):
            seen.append(type(ctx))
            return inner(ctx)
        run_arm(full_market(SMALL), "X", decide, Schedule(SMALL.val_end, SMALL.n_total - 1), Assumptions())
        self.assertTrue(seen and all(t is PolicyContext for t in seen))

    def test_freeze_independent_of_evaluation_seed(self):
        other = TapeSpec(**{**SMALL.__dict__, "seed_eval": 12345})
        r2, a2 = run_study(other, FAST, cost_sensitivity=False)
        self.assertEqual(r2["manifest"]["freeze_digest"], self.res["manifest"]["freeze_digest"])
        self.assertNotEqual(r2["post_freeze"]["eval_tape_digest"], self.res["post_freeze"]["eval_tape_digest"])
        self.assertNotIn("seed_eval", self.res["manifest"]["spec"])
        # the first evaluation decision sees an identical past -> identical snapshot, bank and decision
        for arm in ("P", "D", "B"):
            x, y = self.arms[arm][1][0], a2[arm][1][0]
            self.assertEqual(x["snapshot_digest"], y["snapshot_digest"], arm)
            self.assertEqual(x["decision_sha256"], y["decision_sha256"], arm)
        self.assertEqual(self.arms["P"][1][0]["path_bank_digest"], a2["P"][1][0]["path_bank_digest"])

    def test_same_seed_replay(self):
        r2, _ = run_study(SMALL, FAST, cost_sensitivity=False)
        self.assertEqual(r2["replay_digest"], self.res["replay_digest"])

    def test_controls_follow_p(self):
        p = {r["t"]: r["announced_equity"] for r in self.arms["P"][1]}
        for r in self.arms["C-ATTR"][1]:
            self.assertAlmostEqual(sum(r["target_weights"].values()), p[r["t"]], delta=1e-12)
        fixed = self.res["manifest"]["p_mean_validation_equity"]
        for r in self.arms["C-FIXED"][1]:
            self.assertAlmostEqual(sum(r["target_weights"].values()), fixed, delta=1e-12)

    def test_ledger_records_match_policy_fhat(self):
        for arm, (_, tr) in self.arms.items():
            for r in tr:
                chosen = [c for c in r["candidates"] if c["action"] == r["action"]]
                if chosen:
                    self.assertAlmostEqual(chosen[0]["fhat"], r["ledger_fhat"], delta=1e-15)

    def test_stop_when_no_eligible_configuration(self):
        with mock.patch("rehearsal.study.within_budget", lambda m, ref: m["arm"] == "EW-100"):
            r, arms = run_study(SMALL, FAST, cost_sensitivity=False)
        self.assertTrue(r["status"].startswith("STOPPED"))
        self.assertNotIn("post_freeze", r)
        self.assertEqual(arms, {})


if __name__ == "__main__":
    unittest.main()
