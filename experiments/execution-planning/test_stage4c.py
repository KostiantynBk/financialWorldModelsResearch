"""Correctness checks for Stage 4c (order-book inputs). Run: python -m pytest -q. Synthetic data only."""

import numpy as np

from orderbook import CARRY, book_by_minute, book_complete, book_features, parse_depth
from run_stage4c import inputs_for, rolling_mean_valid
from test_stage4 import _market
from vol_world_model import fit_scaling


def _snapshot(time, values, decimals=False):
    fmt = "{:.2f}" if decimals else "{:g}"
    return [f"2026-10-15 {time},{fmt.format(p)},{d},1" for p, d in values]


def test_parse_depth_handles_both_formats_missing_bands_and_duplicates():
    full = [(-5, 50.0), (-1, 10.0), (1, 12.0), (5, 60.0)]
    text = "\n".join(["timestamp,percentage,depth,notional"]
                     + _snapshot("00:00:01", full + [(-0.2, 1.0), (0.2, 1.0)], decimals=True)
                     + _snapshot("00:00:31", [(-1, 11.0), (1, 13.0)])  # missing 5% bands: dropped
                     + _snapshot("00:01:01", full) + _snapshot("00:01:01", [(-1, 99.0)]))  # duplicate: last kept
    rows = parse_depth(text, "2026-10-15")
    midnight = int(np.datetime64("2026-10-15", "s").astype(np.int64))
    np.testing.assert_array_equal(rows[:, 0], [midnight + 1, midnight + 61])
    np.testing.assert_allclose(rows[0, 1:], [10.0, 12.0, 50.0, 60.0])
    assert rows[1, 1] == 99.0


def test_book_by_minute_keeps_the_latest_snapshot_and_carries_forward_briefly():
    start = 1_000
    minutes = np.arange(start, start + 12)
    snaps = np.array([[start * 60 + 5, 1, 1, 1, 1], [start * 60 + 40, 2, 2, 2, 2]], dtype=float)
    raw = book_by_minute(snaps, minutes)
    assert raw[0, 0] == 2.0  # the later snapshot within minute 0
    assert np.all(raw[1:CARRY + 1, 0] == 2.0) and np.all(np.isnan(raw[CARRY + 1:, 0]))


def test_book_features_and_completeness():
    raw = np.array([[1.0, 3.0, 2.0, 2.0]] * 10)
    f = book_features(raw)
    np.testing.assert_allclose(f[0, :4], [np.log(4.0), -0.5, np.log(4.0), 0.0])
    assert np.isnan(f[4, 4]) and f[5, 4] == 0.0
    features = np.ones((420, 5))
    features[100] = np.nan
    p0 = np.array([300, 341])  # 300 needs minutes 60..359 (includes 100); 341 needs 101..400 (array long enough)
    np.testing.assert_array_equal(book_complete(features, p0, before=240), [False, True])


def test_rolling_mean_requires_a_full_valid_window():
    x = np.arange(10.0)
    x[6] = np.nan
    out = rolling_mean_valid(x, 3)
    assert np.isnan(out[1]) and out[2] == 1.0 and out[5] == 4.0 and np.isnan(out[6]) and np.isnan(out[8]) and out[9] == 8.0


def test_book_inputs_are_appended_standardized_with_missing_values_zeroed():
    market = _market()
    book = np.full((len(market.r), 5), 3.0)
    book[3] = np.nan
    scaling = fit_scaling(market, ["2025-07"])
    plain = inputs_for(market, book, "plain", scaling, None)
    with_book = inputs_for(market, book, "book", scaling, ([1.0] * 5, [2.0] * 5))
    assert with_book.shape[1] == plain.shape[1] + 5
    np.testing.assert_allclose(with_book[:, :plain.shape[1]], plain)
    assert np.all(with_book[3, plain.shape[1]:] == 0.0) and np.allclose(with_book[0, plain.shape[1]:], 1.0)


def test_missing_archive_day_is_missing_book_data(monkeypatch):
    import urllib.error
    import orderbook

    def absent(symbol, day):
        raise urllib.error.HTTPError("url", 404, "Not Found", None, None)

    monkeypatch.setattr(orderbook, "depth_path", absent)
    assert orderbook.depth_snapshots("XUSDT", "2024-04-18").shape == (0, 5)

    def broken(symbol, day):
        raise urllib.error.HTTPError("url", 503, "Unavailable", None, None)

    monkeypatch.setattr(orderbook, "depth_path", broken)
    try:
        orderbook.depth_snapshots("XUSDT", "2024-04-18")
    except urllib.error.HTTPError as err:
        assert err.code == 503
    else:
        raise AssertionError("non-404 errors must propagate")
