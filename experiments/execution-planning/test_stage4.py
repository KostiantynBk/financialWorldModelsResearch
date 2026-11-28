"""Correctness checks for Stage 4 (risk-aware execution with volatility forecasts). Run: python -m pytest -q

All checks use synthetic data; none touches the real validation or test periods.
"""

import numpy as np

from volatility import (EXPOSED, KAPPA, N, ConstantForecaster, Market, OracleForecaster, SeasonalLevelForecaster,
                        ewma_levels, exposed_moves, har_features, hour_starts, mean_interval, plan_first_trade,
                        qlike_per_hour, risk_aversion, run_planner)
from vol_world_model import LearnedVolForecaster, VolWorldModel, fit_scaling, minute_inputs, one_step_variances


def _market(days=4, seed=0, missing=()):
    rng = np.random.default_rng(seed)
    start = int(np.datetime64("2025-07-01T00:00").astype("datetime64[m]").astype(np.int64))
    minute = start + np.arange(days * 1440)
    vol = 3.0 + 2.0 * np.sin(2 * np.pi * (minute % 1440) / 1440) ** 2
    r = vol * rng.standard_normal(len(minute))
    observed = np.ones(len(minute), dtype=bool)
    observed[list(missing)] = False
    return Market("TEST", minute, r, rng.normal(3, 1, len(minute)), rng.uniform(-1, 1, len(minute)), observed)


def test_constant_variance_plan_matches_the_closed_form():
    market = _market()
    p0 = hour_starts(market, ["2025-07"])[:5]
    lam = risk_aversion(15, 9.0)
    q = run_planner(ConstantForecaster(9.0), market, p0, lam)["q"]
    theta = np.arccosh(1 + lam * 9.0 / KAPPA / 2)
    j = np.arange(1, N)
    np.testing.assert_allclose(q[0], np.sinh(theta * (N - j)) / np.sinh(theta * N), atol=1e-10)
    np.testing.assert_allclose(q[0, 14], 0.5, atol=1e-6)  # half the order left after 15 minutes


def test_zero_risk_aversion_is_twap_and_30_minutes_means_zero():
    market = _market()
    p0 = hour_starts(market, ["2025-07"])[:3]
    q = run_planner(ConstantForecaster(9.0), market, p0, 0.0)["q"]
    np.testing.assert_allclose(q[1], 1 - np.arange(1, N) / N, atol=1e-12)
    assert risk_aversion(30, 9.0) == 0.0
    assert risk_aversion(5, 9.0) > risk_aversion(15, 9.0) > 0


def test_tridiagonal_solution_matches_a_dense_solve_and_never_sells():
    rng = np.random.default_rng(1)
    for n in (1, 2, 7, 40):
        var = rng.lognormal(2, 1, size=(3, n))
        remaining = rng.uniform(0.1, 1.0, size=3)
        v = plan_first_trade(remaining, var, 0.01)
        for i in range(3):
            a = np.diag(2 + 0.01 * var[i] / KAPPA) - np.eye(n, k=1) - np.eye(n, k=-1)
            rhs = np.zeros(n)
            rhs[0] = remaining[i]
            q = np.linalg.solve(a, rhs)
            assert np.isclose(v[i], remaining[i] - q[0])
            assert np.all(np.diff(np.concatenate([[remaining[i]], q, [0.0]])) <= 1e-12)  # holdings only fall


def test_cost_accounting_identity():
    market = _market()
    p0 = hour_starts(market, ["2025-07"])[:4]
    result = run_planner(OracleForecaster(), market, p0, risk_aversion(5, 9.0))
    q = np.hstack([np.ones((len(p0), 1)), result["q"], np.zeros((len(p0), 1))])
    v = q[:, :-1] - q[:, 1:]
    prices = np.hstack([np.zeros((len(p0), 1)), np.cumsum(exposed_moves(market, p0), axis=1)])  # S_0..S_59
    shortfall = (v * (prices + KAPPA * v)).sum(axis=1)
    np.testing.assert_allclose(shortfall, result["impact"] + result["move"], atol=1e-9)


def test_hour_starts_require_complete_history_and_respect_months():
    clean = hour_starts(_market(), ["2025-07"])
    assert clean[0] == 1440 and np.all(np.diff(clean) == 60) and len(clean) == 3 * 24
    holed = hour_starts(_market(missing=[2000]), ["2025-07"])
    assert not np.any((holed - 1440 <= 2000) & (holed + N > 2000))
    assert len(holed) < len(clean)
    assert len(hour_starts(_market(), ["2025-08"])) == 0


def test_forecasts_use_no_future_data():
    """Changing every minute from p0 + t on must leave that hour's forecast at decision t unchanged."""
    market = _market()
    p0 = hour_starts(market, ["2025-07"])[:6]
    t = 20
    profile = np.ones(1440)
    model = VolWorldModel()
    scaling = fit_scaling(market, ["2025-07"])
    makers = (lambda m: SeasonalLevelForecaster(profile, ewma_levels(m.r**2, 30.0)),
              lambda m: SeasonalLevelForecaster(profile, np.exp(har_features(m.r**2)[:, 0])),
              lambda m: LearnedVolForecaster(model, minute_inputs(m, scaling)))
    for i, start in enumerate(p0):
        future = market.r.copy()
        future[start + t:] *= 10.0
        shifted = Market(market.symbol, market.minute, future, market.log_volume, market.imbalance, market.observed)
        for make in makers:
            a, b = make(market), make(shifted)
            a.prepare(market, p0)
            b.prepare(shifted, p0)
            np.testing.assert_allclose(a.forecast(t)[i], b.forecast(t)[i], rtol=1e-6)
        before = future.copy()
        before[start:] = market.r[start:] * 7.0  # one-step forecasts before the hour use only earlier minutes
        changed = Market(market.symbol, market.minute, before, market.log_volume, market.imbalance, market.observed)
        np.testing.assert_allclose(one_step_variances(model, minute_inputs(market, scaling), market, p0)[i],
                                   one_step_variances(model, minute_inputs(changed, scaling), changed, p0)[i], rtol=1e-6)


def test_qlike_is_zero_for_a_perfect_total_variance_forecast():
    market = _market()
    p0 = hour_starts(market, ["2025-07"])[:10]

    class Perfect:
        def prepare(self, m, p):
            self.moves2 = exposed_moves(m, p) ** 2

        def forecast(self, t):
            return self.moves2[:, t:]

    np.testing.assert_allclose(qlike_per_hour(Perfect(), market, p0), 0.0, atol=1e-12)
    assert np.all(qlike_per_hour(ConstantForecaster(1e3), market, p0) > 0)


def test_mean_interval_contains_the_mean():
    x = np.random.default_rng(2).standard_normal(1000)
    mean, low, high = mean_interval(x, np.arange(1000) // 24, n_boot=500)
    assert low <= mean <= high
