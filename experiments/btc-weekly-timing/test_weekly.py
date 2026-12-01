"""Synthetic accounting checks for the private weekly BTC-or-cash study (no market data, no network)."""

import itertools

import numpy as np
import pytest

import coinbase_data
from coinbase_data import ForbiddenDates, check_range, clean, fetch, load, ts
from weekly import (COST, DAY, HOUR, PENALTY, Hourly, Ridge, decide, features, forecast_policy, hindsight, ledger,
                    targets, trend_policy, week_marks)

LOG1MC = np.log(1 - COST)


def test_flat_prices_cost_only_the_initial_buy():
    R, D, inc = targets(np.full(8, 100.0))
    assert R == 0 and D == 0 and np.all(inc == 0)
    hold = ledger([1, 1, 1], np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(hold["net"], [LOG1MC, 0, 0])
    cash = ledger([0, 0, 0], np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(cash["score"], 0)


def test_buy_and_hold_and_repeated_holds_charge_once():
    R = np.array([0.05, -0.02, 0.03])
    out = ledger([1, 1, 1], R, np.zeros(3), penalty=0)
    np.testing.assert_allclose(out["net"].sum(), R.sum() + LOG1MC)
    assert out["switches"] == 1 and out["exposure"] == 1.0


def test_round_trip_charges_both_switches():
    out = ledger([1, 0], np.array([0.04, 0.10]), np.zeros(2), penalty=0)
    np.testing.assert_allclose(out["net"], [0.04 + LOG1MC, LOG1MC])
    assert out["switches"] == 2


def test_equal_terminal_return_different_drawdowns_score_differently():
    calm = np.array([100, 101, 102, 103, 104, 103, 102, 101.0])
    rough = np.array([100, 90, 80, 85, 95, 99, 100, 101.0])
    (Rc, Dc, _), (Rr, Dr, _) = targets(calm), targets(rough)
    assert np.isclose(Rc, Rr) and Dr > Dc
    sc = ledger([1], np.array([Rc]), np.array([Dc]), p0=1)["score"][0]
    sr = ledger([1], np.array([Rr]), np.array([Dr]), p0=1)["score"][0]
    np.testing.assert_allclose(sc - sr, PENALTY * (Dr - Dc))


def test_drawdown_includes_the_start_mark_and_increments_sum_to_R():
    marks = np.array([100, 90, 110, 99, 105, 120, 108, 112.0])
    R, D, inc = targets(marks)
    np.testing.assert_allclose(D, 0.10)  # 100 -> 90, 110 -> 99 and 120 -> 108 are all 10%
    np.testing.assert_allclose(inc.sum(), R)
    assert targets(np.array([100, 120, 130, 140, 150, 160, 170, 180.0]))[1] == 0.0


def test_exact_tie_keeps_the_holding():
    assert decide(0.0, 0.0, 0, cost=0.0) == 0 and decide(0.0, 0.0, 1, cost=0.0) == 1
    assert decide(0.001, 0.0, 0) == 0  # a 10 bps expected gain does not pay the 25 bps switch
    assert decide(0.004, 0.0, 0) == 1


def test_hindsight_matches_brute_force():
    rng = np.random.default_rng(0)
    R, D = rng.normal(0, 0.08, 9), rng.uniform(0, 0.2, 9)
    best = max(ledger(a, R, D)["score"].sum() for a in itertools.product([0, 1], repeat=9))
    np.testing.assert_allclose(ledger(hindsight(R, D), R, D)["score"].sum(), best)


def test_allowlist_refuses_before_any_network_or_cache_access(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(coinbase_data, "_get", lambda s, e: calls.append((s, e)) or b"[]")
    monkeypatch.setattr(coinbase_data, "DATA", tmp_path)  # an empty cache: reading it would fail differently
    start, late = ts("2021-06-01T00:00"), ts("2022-01-03T01:00")
    with pytest.raises(ForbiddenDates):
        fetch("development", start, late)
    with pytest.raises(ForbiddenDates):
        load("development", start, late, start, late)
    with pytest.raises(ForbiddenDates):
        fetch("evaluation", start, ts("2022-06-01T00:00"))  # no lock manifest yet
    with pytest.raises(ForbiddenDates):
        check_range("development", ts("2015-12-31T23:00"), start)
    assert calls == []
    check_range("development", ts("2016-01-01T00:00"), ts("2021-12-27T01:00"))


def test_clean_filters_sorts_dedupes_and_rejects_conflicts():
    t0 = ts("2021-03-01T00:00")
    rows = [[t0 + 7200, 1, 2, 1, 2, 5], [t0 - 3600, 9, 9, 9, 9, 9], [t0, 1, 2, 1, 1, 3], [t0, 1, 2, 1, 1, 3],
            [t0 + 1800, 1, 1, 1, 1, 1]]
    out = clean(rows, t0, t0 + 7200)
    assert [t for t, _ in out] == [t0, t0 + 7200]
    with pytest.raises(ValueError):
        clean(rows + [[t0, 1, 2, 1, 1.5, 3]], t0, t0 + 7200)


def _hourly(days=200, seed=0):
    rng = np.random.default_rng(seed)
    n = days * 24
    times = ts("2020-01-06T00:00") + HOUR * np.arange(n)  # a Monday
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return times, {"open": price * (1 + rng.normal(0, 1e-3, n)), "close": price, "volume": np.ones(n),
                   "low": price, "high": price}


def test_features_use_only_bars_closed_by_the_cutoff():
    times, grid = _hourly()
    cutoff = int(times[0]) + 120 * DAY
    base = features(Hourly(times, grid), cutoff)
    later = {k: v.copy() for k, v in grid.items()}
    i = (cutoff - int(times[0])) // HOUR
    later["close"][i:] *= 3.0  # the bar starting at the cutoff has not closed by it
    later["open"][i:] *= 3.0
    np.testing.assert_allclose(features(Hourly(times, later), cutoff), base)
    newest = {k: v.copy() for k, v in grid.items()}
    newest["close"][i - 1] *= 1.05  # the bar that closed at the cutoff must matter
    assert not np.allclose(features(Hourly(times, newest), cutoff), base)


def test_policies_cannot_see_the_week_they_score():
    times, grid = _hourly()
    mondays = int(times[0]) + 91 * DAY + 7 * DAY * np.arange(12)
    h = Hourly(times, grid)
    x = np.array([features(h, int(m)) for m in mondays])
    ridge = Ridge().fit(x, np.linspace(-0.01, 0.01, len(x)))
    k = 6
    later = {key: v.copy() for key, v in grid.items()}
    i = (int(mondays[k]) - int(times[0])) // HOUR
    later["close"][i:] *= np.linspace(0.5, 2.0, len(later["close"]) - i)
    later["open"][i:] = later["close"][i:]
    h2 = Hourly(times, later)
    x2 = np.array([features(h2, int(m)) for m in mondays])
    for policy in (lambda z: trend_policy(z[:, 2]), lambda z: forecast_policy(ridge.predict(z), np.zeros(len(z)))):
        np.testing.assert_array_equal(policy(x)[:k + 1], policy(x2)[:k + 1])
    m = week_marks(h, int(mondays[k]))  # the scored week starts at the 01:00 open, after the signal
    assert m[0] == grid["open"][i + 1]


def test_marks_are_never_filled():
    times, grid = _hourly(days=30)
    grid["open"][25] = np.nan
    h = Hourly(times, grid)
    assert np.isnan(h.mark(int(times[25]))) and np.isfinite(h.mark(int(times[26])))


def test_ridge_leaves_the_intercept_unpenalized():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(200, 6)), rng.normal(0.003, 0.05, 200)
    heavy = Ridge(alpha=1e9).fit(x, y)
    np.testing.assert_allclose(heavy.predict(x), y.mean(), atol=1e-6)
