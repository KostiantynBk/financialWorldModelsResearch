from fractions import Fraction as Fr
import itertools

import numpy as np

from tb import config as K
from tb.generate import draw_primitives, build_market
from tb.ledger import (solve_post_fee_value, rotate, run_account, forecast_target_fn,
                       cash_target_fn, equal_buy_hold_target_fn)
from tb.verify import post_fee_value_by_patterns, replay_account

FEE = Fr(1, 1000)


def exact_Y(w, H, V):
    w = [Fr(x) for x in w]; H = [Fr(x) for x in H]; V = Fr(V)
    for s in itertools.product((-1, 1), repeat=len(w)):
        den = 1 + FEE * sum(si * wi for si, wi in zip(s, w))
        Y = (V + FEE * sum(si * hi for si, hi in zip(s, H))) / den
        if all(si * (wi * Y - hi) >= 0 for si, wi, hi in zip(s, w, H)):
            return Y
    raise AssertionError


def test_post_fee_value_exact():
    rng = np.random.Generator(np.random.PCG64(11))
    for _ in range(300):
        H = rng.random(5) * 3000 * (rng.random(5) > 0.3)
        cash = rng.random() * 4000
        V = cash + H.sum()
        w = rng.dirichlet(np.ones(5)) * rng.choice([1.0, rng.random()])
        w[rng.random(5) < 0.2] = 0.0
        Y = solve_post_fee_value(w, H, V)
        Ye = exact_Y(w, H, V)
        assert abs(Y - float(Ye)) <= 1e-11 * V
        assert abs(post_fee_value_by_patterns(w, H, V) - float(Ye)) <= 1e-9 * V
        assert abs(Y + 0.001 * np.sum(np.abs(w * Y - H)) - V) <= 1e-11 * V


def test_initial_equal_buy():
    r = rotate(np.zeros(5), 10_000.0, np.full(5, 100.0), np.full(5, 0.2))
    assert abs(r["Y"] - 10_000 / 1.001) < 1e-9
    assert abs(r["fee"] - (10_000 - 10_000 / 1.001)) < 1e-9
    assert abs(r["new_cash"]) < 1e-9
    assert np.allclose(r["new_shares"], 0.2 * (10_000 / 1.001) / 100.0)


def test_hold_gap_accrues_and_cash_flat():
    prims = draw_primitives(12, 1)
    m = build_market(prims, np.array([True]))
    O, C = m["O"][0], m["C"][0]
    tr = run_account(equal_buy_hold_target_fn(), O, C)
    assert tr["hold"].tolist() == [False] + [True] * 63
    assert np.all(tr["fee"][1:] == 0.0)
    sh = tr["shares_post"][0]
    assert np.allclose(tr["shares_post"], sh, atol=0, rtol=0)
    j = 10; t = 8 + j
    assert tr["nav_open_pre"][j] == tr["cash_post"][j - 1] + float(sh @ O[t])
    trc = run_account(cash_target_fn(), O, C)
    assert np.all(trc["nav_close"] == 10_000.0) and np.all(trc["fee"] == 0.0) and np.all(trc["hold"])


def exact_ledger(targets, hold, O, C):
    shares = [Fr(0)] * 5; cash = Fr(10_000)
    navs = []
    for j, t in enumerate(range(8, 72)):
        if not hold[j]:
            H = [shares[i] * Fr(O[t, i]) for i in range(5)]
            V = cash + sum(H)
            w = [Fr(x) for x in targets[j]]
            Y = exact_Y(w, H, V)
            shares = [w[i] * Y / Fr(O[t, i]) for i in range(5)]
            cash = (1 - sum(w)) * Y
        navs.append(cash + sum(shares[i] * Fr(C[t, i]) for i in range(5)))
    return navs


def test_full_episode_vs_exact_rational():
    prims = draw_primitives(13, 1)
    m = build_market(prims, np.array([False]))
    O, C = m["O"][0], m["C"][0]
    rng = np.random.Generator(np.random.PCG64(14))
    fc = rng.normal(size=(64, 5)) * 0.006
    tr = run_account(forecast_target_fn(fc), O, C)
    navs = exact_ledger(tr["target"], tr["hold"], O, C)
    rel = max(abs(float(n) / x - 1) for n, x in zip(navs, tr["nav_close"]))
    assert rel < 1e-12
    assert np.max(np.abs(tr["conservation_residual"])) < 1e-8
    assert np.all(tr["cash_post"] >= -1e-9)
    # independent replay (pattern solver) reproduces nav and fees
    rp = replay_account(tr["target"], tr["hold"], O[8:72], C[8:72], C[7:71])
    assert np.max(np.abs(rp["nav_close"] / tr["nav_close"] - 1)) < 1e-12
    assert np.max(np.abs(rp["fee"] - tr["fee"])) < 1e-9
    assert np.max(np.abs(rp["w0"] - tr["w0"])) < 1e-14
    # fee booked equals value lost at the open
    assert np.allclose(tr["nav_open_pre"] - tr["nav_open_post"], tr["fee"], atol=1e-8, rtol=0)
    # true hold iff max|w-w0|<=1e-12
    assert np.array_equal(tr["hold"], tr["max_abs_w_minus_w0"] <= 1e-12)
