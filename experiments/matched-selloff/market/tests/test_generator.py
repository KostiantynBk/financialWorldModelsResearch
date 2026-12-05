"""Generator tests on invented non-official seeds and tiny sizes."""

import numpy as np
import pytest

from adaptmkt import generator as g

FIX = 11  # fixture seed, not an official namespace


def _eval(G=6, seed=FIX):
    return g.generate_eval_panel(seed=seed, G=G)


def test_official_seeds_not_used_in_fixtures():
    assert FIX not in (g.SEED_FIT, g.SEED_ACTOR, g.SEED_EVAL, 49017)


def test_prefix_equivalence_and_shock_identity():
    px, meta = _eval(G=8)
    opn, close = px["open"], px["close"]
    for gi in range(8):
        tau = int(meta["tau"][gi])
        for b in range(1, 5):  # all five identical through close tau-1 (and open tau-1)
            assert opn[gi, b, :tau].tobytes() == opn[gi, 0, :tau].tobytes()
            assert close[gi, b, :tau].tobytes() == close[gi, 0, :tau].tobytes()
        shocked = [0, 1, 3, 4]  # P, O, P0, O0
        for b in shocked:  # identical through close tau => decision tau+1 sees identical input
            assert opn[gi, b, : tau + 1].tobytes() == opn[gi, 0, : tau + 1].tobytes()
            assert close[gi, b, : tau + 1].tobytes() == close[gi, 0, : tau + 1].tobytes()
        # C differs at tau
        assert not np.array_equal(close[gi, 2, tau], close[gi, 0, tau])
        # P vs O diverge at tau+1
        assert not np.array_equal(close[gi, 0, tau + 1], close[gi, 1, tau + 1])


def test_schedule_coefficients():
    tau = np.array([30] * 5)
    br = np.array([g.C, g.O, g.P, g.P0, g.O0])
    mu, f, d, shock = g.coefficients(br, tau, "severe")
    assert shock[:, 30].tolist() == [False, True, True, True, True]
    assert shock.sum() == 4
    # P persistent window 31..45
    assert np.all(f[2, 31:46] == 0.015) and f[2, 46] == g.F and f[2, 30] == g.F
    assert np.all(mu[2, 31:46] == g.MU_P) and np.all(mu[2, 46:51] == g.MU_REC) and mu[2, 51] == g.MU
    # P0 same vol, ordinary mu, no recovery
    assert np.all(f[3, 31:46] == 0.015) and np.all(mu[3] == g.MU)
    # O recovery 31..35, ordinary vol
    assert np.all(mu[1, 31:36] == g.MU_REC) and mu[1, 36] == g.MU and np.all(f[1] == g.F)
    # O0 and C fully ordinary coefficients
    for b in (0, 4):
        assert np.all(mu[b] == g.MU) and np.all(f[b] == g.F) and np.all(d[b] == g.D)
    mu_m, f_m, _, _ = g.coefficients(br, tau, "mild")
    assert np.all(f_m[2, 31:46] == 0.008)


def test_shock_day_return_and_price_relations():
    px, meta = _eval(G=4)
    r = meta["r"]
    zs_rng = np.random.Generator(np.random.PCG64(FIX))
    tau = zs_rng.integers(26, 35, size=4)
    A = zs_rng.uniform(0.065, 0.085, size=4)
    np.testing.assert_array_equal(tau, meta["tau"])
    np.testing.assert_array_equal(A, meta["A"])
    for gi in range(4):
        t = int(tau[gi])
        rr = r[gi, 0, t]
        assert np.all(np.abs(rr + A[gi]) <= 0.001 * np.sqrt(3) + 1e-15)
    close = px["close"]
    opn = px["open"]
    prev = np.concatenate([np.full_like(close[..., :1, :], 100.0), close[..., :-1, :]], axis=-2)
    np.testing.assert_allclose(close / prev - 1.0, r, rtol=0, atol=1e-13)
    gap = opn / prev
    body = close / opn
    np.testing.assert_allclose(gap * body, 1.0 + r, rtol=1e-13)
    # gap exponent 0.25 log1p(r) within 0.001*sqrt3 noise
    assert np.all(np.abs(np.log(gap) - 0.25 * np.log1p(r)) <= 0.001 * np.sqrt(3) + 1e-12)


def test_draw_order_reproduced_independently():
    E = 9
    prices, hidden = g.generate_training_library(FIX, E, "mild")
    rng = np.random.Generator(np.random.PCG64(FIX))
    labels = rng.permutation(np.repeat(np.array([0, 1, 2]), 3))
    tau = rng.integers(26, 35, size=E)
    A = rng.uniform(0.018, 0.030, size=E)
    s3 = np.sqrt(3.0)
    zc = rng.uniform(-s3, s3, size=(E, 72))
    zs = rng.uniform(-s3, s3, size=(E, 72, 5))
    zg = rng.uniform(-s3, s3, size=(E, 72, 5))
    np.testing.assert_array_equal(labels, hidden["labels"])
    np.testing.assert_array_equal(tau, hidden["tau"])
    np.testing.assert_array_equal(A, hidden["A"])
    # rebuild prices with a scalar loop (independent of vectorized code)
    for e in range(E):
        prev = np.full(5, 100.0)
        for t in range(72):
            lab, tt = labels[e], tau[e]
            mu, f = 0.0008, 0.003
            if lab != 0 and t == tt:
                r = -A[e] + 0.001 * zs[e, t]
            else:
                if lab == 2 and tt + 1 <= t <= tt + 15:
                    f, mu = 0.008, -0.002
                if lab == 1 and tt + 1 <= t <= tt + 5:
                    mu = 0.0025
                if lab == 2 and tt + 16 <= t <= tt + 20:
                    mu = 0.0025
                r = mu + f * zc[e, t] + 0.006 * zs[e, t]
            o = prev * np.exp(0.25 * np.log1p(r) + 0.001 * zg[e, t])
            c = prev * (1.0 + r)
            np.testing.assert_allclose(prices["open"][e, t], o, rtol=1e-12)
            np.testing.assert_allclose(prices["close"][e, t], c, rtol=1e-12)
            prev = prices["close"][e, t]


def test_mild_bounds_and_separation():
    lo, hi = g.mild_return_bounds()
    assert g.severe_drop_upper_bound() < lo
    _, hidden = g.generate_training_library(12, 30, "mild")
    assert hidden["r"].min() >= lo and hidden["r"].max() <= hi
    px, meta = _eval(G=10, seed=13)
    for gi in range(10):
        t = int(meta["tau"][gi])
        assert meta["r"][gi, 0, t].max() <= g.severe_drop_upper_bound()


def test_training_regime_guard_and_determinism():
    with pytest.raises(ValueError):
        g.generate_training_library(FIX, 9, "severe")
    a, _ = g.generate_training_library(FIX, 9)
    b, _ = g.generate_training_library(FIX, 9)
    assert a["open"].tobytes() == b["open"].tobytes()
    assert set(a) == {"open", "close"}
