"""Synthetic checks for step 2 (direct neural forecast and path model); no market data, no network."""

import numpy as np
import torch

from coinbase_data import ts
from neural import (HISTORY_DAYS, Daily, Scaling, build, origin_rows, parameter_count, path_summary, sample_paths,
                    split_origins)
from weekly import DAY, HOUR, Hourly


def _hourly(days=150, seed=0):
    rng = np.random.default_rng(seed)
    n = days * 24
    times = ts("2020-01-06T00:00") + HOUR * np.arange(n)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return times, {"open": price * (1 + rng.normal(0, 1e-3, n)), "close": price, "volume": rng.uniform(1, 2, n),
                   "low": price, "high": price}


def test_labels_never_cross_the_stop_boundary_or_the_cutoff():
    start, cutoff = ts("2016-01-01T00:00"), ts("2020-12-25T00:00")
    fit, stop, stop_start = split_origins(start, cutoff)
    assert (fit + HOUR + 7 * DAY < stop_start).all()
    assert (stop >= stop_start).all() and (stop + HOUR + 7 * DAY < cutoff).all()
    assert stop_start == cutoff - 26 * 7 * DAY and fit[0] >= start + HISTORY_DAYS * DAY


def test_daily_inputs_use_only_completed_days_before_the_cutoff():
    times, grid = _hourly()
    cutoff = int(times[0]) + 120 * DAY
    base = Daily(Hourly(times, grid)).window(cutoff)
    i = (cutoff - int(times[0])) // HOUR
    later = {k: v.copy() for k, v in grid.items()}
    for k in ("open", "close", "volume"):
        later[k][i:] *= 3.0
    np.testing.assert_allclose(Daily(Hourly(times, later)).window(cutoff), base)
    assert np.isfinite(base).all() and base.shape == (HISTORY_DAYS, 3)


def test_increments_sum_to_R_and_the_path_drawdown_equals_the_label():
    times, grid = _hourly()
    rows = origin_rows(Daily(Hourly(times, grid)), [int(times[0]) + 100 * DAY])
    np.testing.assert_allclose(rows["inc"].sum(axis=1), rows["R"])
    s = path_summary(rows["inc"])
    np.testing.assert_allclose([s["ER"], s["ED"]], [rows["R"][0], rows["D"][0]], atol=1e-12)


def test_path_sampling_is_reproducible_and_feeds_back_samples():
    times, grid = _hourly()
    daily = Daily(Hourly(times, grid))
    rows = origin_rows(daily, [int(times[0]) + 100 * DAY, int(times[0]) + 101 * DAY])
    sc = Scaling(rows)
    model = build("path", 11).eval()
    x, twd = sc.inputs(rows), torch.tensor(rows["twd"], dtype=torch.float32)
    a = sample_paths(model, x[0], twd[0], sc, 11, 123, 256)
    b = sample_paths(model, x[0], twd[0], sc, 11, 123, 256)
    c = sample_paths(model, x[0], twd[0], sc, 11, 124, 256)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c) and a.shape == (256, 7)
    rows2 = {k: v.copy() for k, v in rows.items()}
    rows2["inc"] *= -5.0  # the realized future increments are not inputs, so the samples cannot change
    np.testing.assert_array_equal(sample_paths(model, sc.inputs(rows2)[0], twd[0], sc, 11, 123, 256), a)


def test_arms_have_comparable_capacity():
    d, p = parameter_count(build("direct", 11)), parameter_count(build("path", 11))
    assert abs(d / p - 1) < 0.10, (d, p)


def test_student_t_draws_have_the_right_spread():
    from neural import _student_t
    u = _student_t(torch.Generator().manual_seed(0), 200_000)
    assert abs(float(u.var()) - 5 / 3) < 0.05
