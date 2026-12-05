"""Hand-checked ledger economics on tiny invented panels (exact Fraction oracles)."""

from decimal import Decimal
from fractions import Fraction as F

import pytest

from laeval import (HOLD, CashBook, ConstantTarget, EqualWeightBuyAndHold, SyntheticPanel,
                    invented_panel, run_book)
from laeval import ledger_decimal as LD
from laeval.actions import parse_action
from laeval.numeric import CTX

C = F(1, 1000)
TOL = Decimal("1e-40")


def panel(opens, closes, labels=None):
    n = len(opens[0])
    return SyntheticPanel(scope="synthetic-only", provenance="hand-written test fixture",
                          stocks=[f"SYN{i:02d}" for i in range(n)], opens=opens, closes=closes,
                          labels=labels, events=[])


def D(x) -> Decimal:
    return Decimal(x)


def fd(frac) -> Decimal:
    with CTX:
        return Decimal(frac.numerator) / Decimal(frac.denominator)


def close_to(dec_str, frac, tol=TOL):
    with CTX:
        return abs(Decimal(dec_str) - fd(F(frac))) <= tol


P3 = panel(opens=[[10, 20], [10, 40], [12, 36]], closes=[[10, 20], [11, 38], [13, 35]])


class Script:
    """Open-loop scripted actions by decision index (test helper)."""

    def __init__(self, by_k, default=HOLD):
        self.by_k, self.default = by_k, default

    def __call__(self, ctx):
        return self.by_k.get(ctx.decision_index, self.default)


def test_cash_book_is_exact_and_never_trades():
    r = run_book(invented_panel(1, 4, 15), CashBook(), "CASH")
    s = r["summary"]
    assert s["ending_usd"] == "10000" and s["net_pnl_usd"] == "0"
    assert s["total_fees_usd"] == "0" and s["traded_notional_usd"] == "0"
    assert s["max_decline_from_initial_usd"] == "0"
    assert all(m["usd"] == "10000" for m in r["marks"])
    assert all(not t["orders"] for t in r["trace"])
    assert s["n_hard_hold"] == 15 and s["n_decisions_with_trades"] == 0


def test_equal_weight_buy_and_hold_exact():
    r = run_book(P3, EqualWeightBuyAndHold(), "EW")
    Y = F(10000) / (1 + C)                      # all-buy: Y + cY = 10000
    sh0, sh1 = F(1, 2) * Y / 10, F(1, 2) * Y / 40
    t1 = r["trace"][0]
    assert close_to(t1["fee"], C * Y)
    assert close_to(t1["open_post_fee"], F(10000) - C * Y)
    assert close_to(t1["close"], sh0 * 11 + sh1 * 38)
    assert close_to(r["summary"]["ending_usd"], sh0 * 13 + sh1 * 35)
    assert close_to(r["summary"]["final_shares"]["SYN00"], sh0)
    assert close_to(r["summary"]["final_cash_usd"], F(0))
    # decision 2 is a hard HOLD despite the 12/10 and 36/38 overnight gap
    t2 = r["trace"][1]
    assert t2["hard_hold"] and t2["orders"] == [] and t2["fee"] == "0"
    assert t2["open_pre_fee"] == t2["open_post_fee"]
    assert close_to(t2["open_pre_fee"], sh0 * 12 + sh1 * 36)


def test_fee_charged_on_both_legs_and_no_final_sale():
    flat = panel(opens=[[50]] * 4, closes=[[50]] * 4)
    pol = Script({1: (0, 0, [1]), 2: (0, 1, [0]), 3: (0, 0, [1])})
    r = run_book(flat, pol)
    Y1 = F(10000) / (1 + C)                     # buy leg
    cash2 = Y1 * (1 - C)                        # sell leg: fee on actual notional Y1
    Y3 = cash2 / (1 + C)                        # buy again, then NO terminal sale
    tr = r["trace"]
    assert close_to(tr[0]["fee"], C * Y1) and tr[0]["orders"][0]["side"] == "BUY"
    assert close_to(tr[1]["fee"], C * Y1) and tr[1]["orders"][0]["side"] == "SELL"
    assert close_to(tr[1]["cash_after_fill"], cash2)
    assert close_to(tr[2]["fee"], C * Y3)
    s = r["summary"]
    assert close_to(s["total_fees_usd"], C * (Y1 + Y1 + Y3))
    assert close_to(s["ending_usd"], Y3)        # marked at close, no exit fee
    assert s["terminal_liquidation"] is False
    assert close_to(s["final_shares"]["SYN00"], Y3 / 50)


def test_partial_keep_sleeve_convention():
    pol = Script({1: (0, 0, [F(1, 2), F(1, 2)]), 2: ("0.5", 1, [0, 0])})
    r = run_book(P3, pol)
    Y = F(10000) / (1 + C)
    sh = [F(1, 2) * Y / 10, F(1, 2) * Y / 40]
    H = [sh[0] * 12, sh[1] * 36]
    # keep half in kind; sell the other half to cash; fee only on the sold half
    Y2 = F(1, 2) * sum(H) - C * F(1, 2) * sum(H)
    t2 = r["trace"][1]
    assert close_to(t2["reallocated_pool"], Y2)
    assert close_to(t2["fee"], C * F(1, 2) * sum(H))
    for o, s in zip(t2["orders"], sh):
        assert o["side"] == "SELL"
        assert close_to(o["shares_after"], s / 2)
    assert close_to(t2["cash_after_fill"], Y2)


def test_hard_hold_is_exact_zero_trade_any_weights():
    # keep=1 with an arbitrary (valid) target must not trade at all
    pol = Script({1: (0, 0, [F(1, 3), F(2, 3)]), 2: (1, 0, [1, 0])})
    r = run_book(P3, pol)
    t2 = r["trace"][1]
    assert t2["orders"] == [] and t2["fee"] == "0" and t2["hard_hold"]


def test_zero_turnover_when_already_at_target_after_gap():
    # Decision 2: target = drifted weights AT OPEN 2 (computed here from the fixture,
    # i.e. "already at target") -> zero turnover. Same target from prior-close weights -> trades.
    Y = F(10000) / (1 + C)
    sh = [F(1, 2) * Y / 10, F(1, 2) * Y / 40]
    H = [sh[0] * 12, sh[1] * 36]
    w_open = [h / sum(H) for h in H]
    r = run_book(P3, Script({1: (0, 0, [F(1, 2)] * 2), 2: (0, 0, w_open)}))
    t2 = r["trace"][1]
    assert Decimal(t2["traded_notional"]) <= TOL and Decimal(t2["fee"]) <= TOL
    Hc = [sh[0] * 11, sh[1] * 38]
    w_close = [h / sum(Hc) for h in Hc]
    r2 = run_book(P3, Script({1: (0, 0, [F(1, 2)] * 2), 2: (0, 0, w_close)}))
    assert Decimal(r2["trace"][1]["traded_notional"]) > 1  # the gap moved weights


def test_self_financing_and_long_only_every_step():
    p = invented_panel(11, 5, 30, gap_sd=0.03, body_sd=0.03)
    ws = [[0.2, 0.3, 0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [1, 0, 0, 0, 0, 0]]

    def pol(ctx):
        k = ctx.decision_index
        w = ws[k % 3]
        return ((k % 4) / 4, w[0], w[1:])

    r = run_book(p, pol)
    with CTX:  # 60-digit arithmetic for the checks below
        for t in r["trace"]:
            assert abs(D(t["open_pre_fee"]) - D(t["fee"]) - D(t["open_post_fee"])) <= TOL
            assert D(t["cash_after_fill"]) >= -TOL
            for o in t["orders"]:
                assert D(o["shares_after"]) >= -TOL
                assert abs(D(o["fee"]) - D("0.001") * D(o["notional"])) <= TOL
                assert abs(D(o["notional"]) - abs(D(o["delta_shares"])) * D(o["fill_price"])) <= TOL
        s = r["summary"]
        assert D(s["cash_identity_max_residual_usd"]) <= TOL
        assert s["float64_crosscheck_max_abs_diff_usd"] < 1e-6


@pytest.mark.parametrize("keep", ["0", "0.25", "0.9", "1"])
def test_solver_root_matches_fraction_oracle(keep):
    import random
    rng = random.Random(int(D(keep) * 100))
    for _ in range(25):
        n = rng.randint(1, 6)
        H = [F(rng.randint(0, 5000), rng.randint(1, 7)) for _ in range(n)]
        Cc = F(rng.randint(0, 3000))
        raw = [F(rng.choice([0, 0, rng.randint(1, 9)])) for _ in range(n + 1)]
        if sum(raw) == 0:
            raw[0] = F(1)
        w = [x / sum(raw) for x in raw]
        kap = F(keep)
        Y = LD.solve_pool([fd(h) for h in H], D(Cc.numerator), D(keep),
                          [fd(x) for x in w[1:]], D("0.001"))
        Yf = F(Y)
        lhs = Yf + C * sum(abs(wi * Yf - (1 - kap) * h) for wi, h in zip(w[1:], H))
        # inputs are rounded to 60 digits, so compare at 1e-45 relative to scale
        assert abs(lhs - (1 - kap) * (sum(H) + Cc)) < F(1, 10 ** 45) * (1 + sum(H) + Cc)
        assert Yf >= 0


def test_fill_prices_are_panel_opens_and_panel_unchanged():
    p = invented_panel(5, 3, 8)
    fp = p.fingerprint()
    r = run_book(p, ConstantTarget(0.1, [0.3, 0.3, 0.3]))
    for t in r["trace"]:
        k = t["fill_session"]
        for o in t["orders"]:
            i = p.stocks.index(o["stock"])
            assert D(o["fill_price"]) == p.open_dec(k)[i]
    assert p.fingerprint() == fp


def test_actions_tolerance_and_renormalisation():
    a = parse_action((0, 0, [0.3333333, 0.3333333, 0.3333334]), ["SYN00", "SYN01", "SYN02"])
    assert sum(a.w_stocks) + a.w_cash == 1 or abs(sum(a.w_stocks) + a.w_cash - 1) < TOL


def test_fifty_bp_equal_weight_roundtrip_both_ledgers():
    c = F(5, 1000)
    flat = panel(opens=[[40, 25]] * 4, closes=[[40, 25]] * 4)
    pol = Script({1: (0, 0, [F(1, 2), F(1, 2)]), 2: (0, 1, [0, 0])})
    r = run_book(flat, pol, fee_rate="0.005")
    Y1 = F(10000) / (1 + c)                      # buy leg at 50 bp
    end = Y1 * (1 - c)                           # sell leg at 50 bp on actual notional
    s = r["summary"]
    assert s["fee_rate_each_side"] == "0.005"
    assert close_to(r["trace"][0]["fee"], c * Y1)
    assert close_to(r["trace"][1]["fee"], c * Y1)
    assert close_to(s["ending_usd"], end)
    assert close_to(s["total_fees_usd"], 2 * c * Y1)
    assert s["float64_crosscheck_max_abs_diff_usd"] < 1e-9
    assert s["terminal_liquidation"] is False
