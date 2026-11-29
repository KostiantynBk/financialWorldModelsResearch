"""Stage 5a correctness tests: schedules, impact accounting, planner, fitted recovery rule, liquidity factor."""

import numpy as np

from impact import (BLOCK, BLOCKS, N, TWAP_COST_TARGET, WORLD_C, WORLD_S, Law, LiquidityForecast, Planner,
                    _trailing_mean, calibrate, cost_matrix, fit_recovery_rule, liquidity_factor, minute_fractions,
                    path_cost, run_planner, sequences, simulate)
from volatility import Market

START = 27_875_520  # 2023-01-01 00:00 UTC in minutes since the epoch


def test_every_schedule_completes_the_same_order_without_selling():
    flags = sequences(0)
    f = minute_fractions(flags)
    assert flags.shape == (2048, 12) and flags[:, -1].all() and flags[0].all()
    np.testing.assert_allclose(f.sum(axis=1), 1.0)
    assert (f >= 0).all()
    np.testing.assert_allclose(f[0], 1.0 / N)  # all-now is TWAP
    blocks = f.reshape(len(f), BLOCKS, BLOCK).sum(axis=2)
    assert np.all(blocks[~flags] == 0.0)  # waiting buys nothing
    assert len(sequences(11)) == 1 and len(sequences(5)) == 64


def test_vectorized_cost_matches_minute_by_minute_simulation():
    rng = np.random.default_rng(0)
    law = Law((0.3, 0.7), (1.5, 25.0), 1.0, 7.0)
    v = rng.random((6, N)) / N
    eta = rng.uniform(2.0, 9.0, (6, N))
    cost, path, _ = simulate(v, eta, law)
    np.testing.assert_allclose(path_cost(v, eta, law.kernel(N)), cost, rtol=1e-12)
    assert np.all(path[:, 0] == 0.0)


def test_planner_evaluation_matches_simulation_from_a_mid_hour_state():
    rng = np.random.default_rng(1)
    law = Law((0.5, 0.5), (2.0, 30.0), 1.0, 4.0)
    k, h = 4, 3
    past_v = rng.random((h, k * BLOCK)) / N
    past_eta = rng.uniform(2.0, 6.0, (h, k * BLOCK))
    _, _, comp = simulate(past_v, past_eta, law)
    remaining = 1.0 - past_v.sum(axis=1)
    eta_future = rng.uniform(2.0, 6.0, (h, N - k * BLOCK))
    planner = Planner(law)
    costs = planner.evaluate(k, remaining, comp, eta_future)
    f = planner.fracs[k]
    for s in [0, 7, len(f) - 1]:
        direct, _, _ = simulate(remaining[:, None] * f[s][None], eta_future, law, comp0=comp)
        np.testing.assert_allclose(costs[:, s], direct, rtol=1e-10)


def test_planner_reaches_the_exact_optimum_in_a_deterministic_world():
    law = calibrate(WORLD_C)
    eta = np.full((4, N), law.eta)
    cost, v, _, _ = run_planner(Planner(law), law, eta, lambda k: np.full((4, N - k * BLOCK), law.eta), eta)
    np.testing.assert_allclose(cost, cost_matrix(eta, law).min(axis=1), atol=1e-9)
    np.testing.assert_allclose(v.sum(axis=1), 1.0)


def test_calibration_sets_twap_cost():
    for world in (WORLD_C, WORLD_S):
        law = calibrate(world)
        np.testing.assert_allclose(cost_matrix(np.full((1, N), law.eta), law)[0, 0], TWAP_COST_TARGET)


def test_fitted_recovery_rule_recovers_a_linear_resilience_law():
    rng = np.random.default_rng(2)
    true = Law((1.0,), (5.0,), 0.0, 20.0)
    flags = np.concatenate([rng.random((3000, BLOCKS - 1)) > 0.5, np.ones((3000, 1), dtype=bool)], axis=1)
    v = np.zeros((3000, N + 30))
    v[:, :N] = rng.choice([0.5, 1.0, 2.0], (3000, 1)) * minute_fractions(flags)
    _, path, _ = simulate(v, np.full_like(v, true.eta), true)
    d_price = np.diff(path, axis=1) + rng.normal(0.0, 1.0, v.shape)
    _, info = fit_recovery_rule(v, d_price)
    assert info["half_life"] == 5.0
    assert abs(info["eta"] / true.eta - 1) < 0.05


def test_planner_has_no_look_ahead():
    law = calibrate(WORLD_S)
    rng = np.random.default_rng(3)
    eta_a = law.eta * rng.uniform(0.5, 2.0, (5, N))
    eta_b = eta_a.copy()
    eta_b[:, 31:] = law.eta * rng.uniform(0.5, 2.0, (5, N - 31))

    def known_now(eta):
        return lambda k: np.repeat(eta[:, k * BLOCK:k * BLOCK + 1], N - k * BLOCK, axis=1)

    _, _, _, waits_a = run_planner(Planner(law), law, eta_a, known_now(eta_a), eta_a)
    _, _, _, waits_b = run_planner(Planner(law), law, eta_b, known_now(eta_b), eta_b)
    np.testing.assert_array_equal(waits_a[:, :7], waits_b[:, :7])  # decisions at minutes 0..30


def _market(r, volume):
    n = len(r)
    return Market("TEST", START + np.arange(n), r, np.log1p(volume), np.zeros(n), np.ones(n, dtype=bool))


def test_liquidity_factor_is_one_in_a_steady_market_and_uses_only_the_past():
    n = 3 * 1440
    r = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    market = _market(r, np.full(n, 100.0))
    steady = liquidity_factor(market, ["2023-01"])
    np.testing.assert_allclose(steady[20:], 1.0)
    x = np.random.default_rng(4).normal(size=500)
    y = x.copy()
    y[300:] = 99.0
    np.testing.assert_array_equal(_trailing_mean(x)[:301], _trailing_mean(y)[:301])  # value at t uses t-15..t-1
    fc = LiquidityForecast(steady, market, ["2023-01"])
    np.testing.assert_allclose(fc.path(np.array([1.7]), 3)[0, 0], 1.7)


def test_logs_skip_hours_with_an_undefined_liquidity_factor():
    from impact import make_logs
    n = 3 * 1440
    rng = np.random.default_rng(5)
    r, vol = rng.normal(0, 1, n), rng.uniform(50, 150, n)
    r[2000:2031], vol[2000:2031] = 0.0, 0.0  # an outage: no trades, no price change
    market = _market(r, vol)
    m = liquidity_factor(market, ["2023-01"])
    assert np.isnan(m[2016:2031]).all()
    pool = np.arange(1440, n - 120, 60)
    v, d_price, hours = make_logs(market, pool, calibrate(WORLD_S), m, 40, seed=0)
    assert np.isfinite(m[hours[:, None] + np.arange(v.shape[1])]).all() and np.isfinite(d_price).all()
