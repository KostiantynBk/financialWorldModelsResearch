"""Core mechanics on invented arrays only."""
import itertools

import numpy as np
import pytest

import uci_core as core
from conftest import fabricated_market


def test_candidate_class_order_and_size():
    assert len(core.CANDIDATES) == 25 and len(core.RULE_GRID) == 24
    assert core.CANDIDATES[0] == {"kind": "cash"}
    expect = list(itertools.product((1, 4), (1, -1), (3, 10), (0.0, 0.0025, 0.005)))
    got = [(p["L"], p["dir"], p["K"], p["theta"]) for p in core.RULE_GRID]
    assert got == expect
    assert len({core.policy_name(p) for p in core.CANDIDATES}) == 25


def test_features_hand():
    O = np.array([[1.0], [1.0], [1.0], [1.0], [2.0]])
    C = np.array([[1.0], [1.5], [1.2], [1.1], [3.0]])
    F = core.features_at(O, C, 4)
    np.testing.assert_allclose(F[0], [np.log(3 / 1.1), np.log(3.0) / 4, np.log(1.5)])
    with pytest.raises(ValueError):
        core.features_at(O, C, 3)


def test_standardizer_population_sd_and_floor():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    m, s = core.standardizer(X)
    np.testing.assert_allclose(m, [2.0, 5.0])
    np.testing.assert_allclose(s, [1.0, 1.0])          # pop sd of (1,3) is 1; constant -> 1
    X2 = np.array([[0.0], [4.0]])
    assert core.standardizer(X2)[1][0] == 2.0


def _ridge_reference(X, y, lam):
    m = X.mean(0)
    s = X.std(0)
    s[s <= 1e-12] = 1.0
    Z = (X - m) / s
    n, p = Z.shape
    A = np.zeros((p + 1, p + 1))
    D = np.column_stack([np.ones(n), Z])
    A[:, :] = D.T @ D
    A[1:, 1:] += lam * np.eye(p)                      # intercept unpenalized
    sol = np.linalg.solve(A, D.T @ y)
    return sol[0], sol[1:], m, s


def test_ridge_matches_augmented_normal_equations():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((180, 3)) * [0.03, 0.01, 0.02] + [0.001, 0.0, -0.002]
    y = X @ [0.5, -1.0, 0.2] + 0.01 * rng.standard_normal(180) + 0.003
    m = core.ridge_fit(X, y, 30.0)
    a, b, mu, sd = _ridge_reference(X, y, 30.0)
    np.testing.assert_allclose(m["slope"], b, rtol=1e-10, atol=1e-14)
    assert abs(m["intercept"] - a) < 1e-14
    np.testing.assert_allclose(m["mean"], mu)
    np.testing.assert_allclose(m["sd"], sd)
    # loss is minimized: perturbations increase it
    def loss(a_, b_):
        Z = (X - mu) / sd
        return ((y - a_ - Z @ b_) ** 2).sum() + 30 * (b_ ** 2).sum()
    base = loss(m["intercept"], m["slope"])
    for e in np.eye(3) * 1e-4:
        assert loss(m["intercept"], m["slope"] + e) > base
    assert loss(m["intercept"] + 1e-5, m["slope"]) > base


def test_multioutput_equals_separate_fits():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((50, 3))
    Y = rng.standard_normal((50, 2))
    mm = core.ridge_fit(X, Y)
    for j in range(2):
        mj = core.ridge_fit(X, Y[:, j])
        np.testing.assert_allclose(mm["slope"][:, j], mj["slope"], atol=1e-14)
        assert abs(mm["intercept"][j] - mj["intercept"]) < 1e-15
    assert core.ridge_predict(mm, X).shape == (50, 2)


def test_top_slots_strict_threshold_and_alphabetical_ties():
    s = np.array([0.01, 0.03, 0.03, 0.002, 0.5, -1.0])
    w = core.top_slots(s, 0.002, 3)
    np.testing.assert_allclose(w, [0, 1 / 3, 1 / 3, 0, 1 / 3, 0])
    w = core.top_slots(s, 0.002, 2)                   # tie at 0.03: index 1 before 2
    np.testing.assert_allclose(w, [0, 0.5, 0, 0, 0.5, 0])
    w = core.top_slots(s, 0.002, 10)                  # 0.002 not strictly above
    assert w[3] == 0 and abs(w.sum() - 0.4) < 1e-15
    assert core.top_slots(s, 1.0, 5).sum() == 0


def test_policy_weights_hand():
    C = np.ones((5, 4))
    C[4] = [1.1, 0.9, 0.8, 1.0]
    C[3] = [1.0, 1.0, 1.0, 1.0]
    p = {"kind": "rule", "L": 1, "dir": -1, "K": 3, "theta": 0.0}
    np.testing.assert_allclose(core.policy_weights(p, C), [0, 1 / 3, 1 / 3, 0])
    p4 = {"kind": "rule", "L": 4, "dir": 1, "K": 3, "theta": 0.005}
    C[0] = [1.0, 1.0, 1.0, 0.95]
    w = core.policy_weights(p4, C)                    # scores log(1.1)/4=.0238, 0,..., log(1/.95)/4=.0128
    np.testing.assert_allclose(w, [1 / 3, 0, 0, 1 / 3])
    assert core.policy_weights({"kind": "cash"}, C).sum() == 0
    assert core.policy_weights(p, C[:4]).sum() == 0  # t < 4 -> cash


def test_direct_weights_hurdle():
    model = {"mean": np.zeros(3), "sd": np.ones(3), "slope": np.array([1.0, 0, 0]), "intercept": 0.0}
    O = np.ones((5, 7))
    C = np.ones((5, 7))
    C[4] = np.exp([0.001, 0.0021, 0.01, 0.02, 0.03, 0.04, 0.05])
    C[3] = 1.0
    w = core.direct_weights(model, O, C)              # f1 = log(C4/C3) = forecast
    np.testing.assert_allclose(w, [0, 0, 0.2, 0.2, 0.2, 0.2, 0.2])   # top 5 of 6 eligible
    C[4] = np.exp([0.001, 0.0021, 0.01, -0.02, -0.03, 0.0019, -0.05])
    np.testing.assert_allclose(core.direct_weights(model, O, C), [0, 0.2, 0.2, 0, 0, 0, 0])
    C[4, :] = np.exp(0.0015)                          # all below hurdle -> all cash
    assert core.direct_weights(model, O, C).sum() == 0


def _bisect(V, w, old, k):
    lo, hi = 0.0, V
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid + k * np.abs(w * mid - old).sum() - V > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_post_cost_nav_exact_vs_bisection():
    rng = np.random.default_rng(3)
    for _ in range(500):
        n = rng.integers(1, 12)
        old = rng.random(n) * rng.integers(0, 2, n)
        cash = rng.random() * 2
        V = cash + old.sum()
        if V <= 0:
            continue
        w = rng.random(n) * rng.integers(0, 2, n)
        if w.sum() > 0:
            w = w / w.sum() * rng.random()
        if rng.random() < 0.2:                         # sometimes target == current weights
            w = old / V
        for k in (0.001, 0.05):
            v = core.solve_post_cost_nav(V, w, old, k)
            assert abs(v + k * np.abs(w * v - old).sum() - V) < 1e-12
            assert abs(v - _bisect(V, w, old, k)) < 1e-12


def test_rebalance_self_financing():
    shares = np.array([10.0, 0.0, 5.0])
    prices = np.array([2.0, 3.0, 4.0])
    cash = 7.0
    V = cash + shares @ prices
    w = np.array([0.0, 0.5, 0.3])
    ns, nc, cost = core.rebalance(shares, cash, prices, w)
    v = (ns @ prices) / 0.8
    assert abs(nc + ns @ prices + cost - V) < 1e-12
    assert abs(nc - 0.2 * v) < 1e-12 and nc >= 0
    assert abs(cost - 0.001 * np.abs(w * v - shares * prices).sum()) < 1e-15
    # liquidation to cash
    ns, nc, cost = core.rebalance(shares, cash, prices, np.zeros(3))
    assert ns.sum() == 0 and abs(nc - (V - 0.001 * 40.0)) < 1e-12
    with pytest.raises(ValueError):
        core.rebalance(shares, cash, prices, np.array([0.6, 0.6, 0.0]))
    with pytest.raises(ValueError):
        core.rebalance(shares, cash, prices, np.array([-0.1, 0.0, 0.0]))


def test_two_step_reward_hand():
    O = np.ones((7, 1))
    C = np.ones((7, 1))
    O[5], C[5], O[6], C[6] = 2.0, 2.2, 2.4, 3.0
    full = lambda O_h, C_h: np.array([1.0])
    r = core.two_step_reward(full, O, C, 4)
    v1 = 1.0 / 1.001                                    # buy all at O5
    sh = v1 / 2.0
    V2 = sh * 2.4                                       # no trade needed at O6 (target 100%)
    v2 = V2                                             # |1*v - V2| = 0 -> no cost
    assert abs(r - (v2 / 2.4 * 3.0 - 1.0)) < 1e-14
    half = lambda O_h, C_h: np.array([0.5])
    r = core.two_step_reward(half, O, C, 4)
    v1 = 1.0 / 1.0005
    sh = 0.5 * v1 / 2.0
    cash = 0.5 * v1
    V2 = cash + sh * 2.4
    old = sh * 2.4
    v2 = (V2 - 0.001 * old) / (1 - 0.0005)              # selling: cost k*(old - 0.5 v2)
    assert 0.5 * v2 < old
    sh2 = 0.5 * v2 / 2.4
    assert abs(r - (0.5 * v2 + sh2 * 3.0 - 1.0)) < 1e-14
    assert core.two_step_reward(lambda O_h, C_h: np.zeros(1), O, C, 4) == 0.0


def test_two_step_decider_sees_only_past_rows():
    _, _, O, C = fabricated_market(T=12, n=5)
    seen = []

    def spy(O_h, C_h):
        seen.append((O_h.shape[0], C_h.shape[0]))
        return np.zeros(5)

    core.two_step_reward(spy, O, C, 6)
    assert seen == [(7, 7), (8, 8)]


def test_select_policy_tie_order():
    assert core.select_policy([0.0, 0.0, -1.0]) == 0
    assert core.select_policy([0.0, 0.1, 0.1 + 5e-13]) == 1
    assert core.select_policy([0.0, 0.1, 0.1 + 2e-12]) == 2
