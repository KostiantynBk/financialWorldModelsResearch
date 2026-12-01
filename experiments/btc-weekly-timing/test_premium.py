"""Synthetic checks for the futures-premium filter (no network, no real prices)."""

import numpy as np
import pytest

import deribit_data
import run_premium2021
from coinbase_data import ForbiddenDates, ts
from premium import annualized, attribute, episodes, filtered, flags, mix_path, select_contract
from run_step2 import mix_ledger
from weekly import ledger

DAY = 86400


def test_trade_request_after_development_refused_before_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network called")
    monkeypatch.setattr(deribit_data, "_get", boom)
    with pytest.raises(ForbiddenDates):
        deribit_data.last_trades("BTC-25MAR22", ts("2022-01-03T00:00"), [])


def test_trades_at_or_after_cutoff_rejected():
    cutoff = ts("2021-01-04T00:00")
    ok = [{"timestamp": (cutoff - 5) * 1000, "trade_seq": 2}, {"timestamp": (cutoff - 9) * 1000, "trade_seq": 1}]
    assert [t["trade_seq"] for t in deribit_data.validate_trades(ok, cutoff - 3600, cutoff)] == [1, 2]
    with pytest.raises(ValueError):
        deribit_data.validate_trades([{"timestamp": cutoff * 1000, "trade_seq": 3}], cutoff - 3600, cutoff)


def test_contract_rolls_at_30_days_and_needs_listing():
    t = ts("2021-03-01T00:00")
    terms = {"A": {"creation_timestamp": (t - 300 * DAY) * 1000, "expiration_timestamp": (t + 29 * DAY) * 1000},
             "B": {"creation_timestamp": (t - 200 * DAY) * 1000, "expiration_timestamp": (t + 120 * DAY) * 1000},
             "C": {"creation_timestamp": (t + 1 * DAY) * 1000, "expiration_timestamp": (t + 60 * DAY) * 1000}}
    assert select_contract(terms, t) == "B"  # A has < 30 days; C is not listed yet
    terms["A"]["expiration_timestamp"] = (t + 30 * DAY) * 1000
    assert select_contract(terms, t) == "A"


def test_annualized_premium():
    expiry = 36.5 * DAY * 1000
    assert annualized(101.0, 100.0, 0, expiry) == pytest.approx(0.10)


def test_flag_strict_previous_52_only_and_no_lookahead():
    base = np.linspace(0.0, 51.0, 52)  # previous year 0..51 -> 80th percentile 40.8
    thr = float(np.quantile(base, 0.8))
    f = flags(np.concatenate([base, [thr]]), 52)
    assert f[0][0] is False and f[0][2] == 52 and f[0][1] == pytest.approx(thr)
    f = flags(np.concatenate([base, [thr + 1e-9]]), 52)
    assert f[0][0] is True
    series = np.concatenate([base, [45.0, 10.0, 50.0]])
    early = flags(series, 52)[:2]
    later = flags(np.concatenate([series, [1e6, -1e6]]), 52)[:2]
    assert early == later  # later readings never change earlier flags


def test_too_little_history_means_no_filter():
    prem = np.concatenate([np.full(13, np.nan), np.arange(39.0), [1e3]])
    flag, thr, n = flags(prem, 52)[0]
    assert flag is False and np.isnan(thr) and n == 39


def test_filter_only_moves_btc_to_cash():
    trend = np.array([1, 1, 0, 0, 1])
    flag = np.array([1, 0, 1, 0, 0])
    assert list(filtered(trend, flag)) == [0, 1, 0, 0, 1]


def test_episodes_and_reentry_cost_attribution():
    rule = np.array([1, 0, 0, 1, 1, 0, 1])
    base = np.array([1, 1, 1, 1, 1, 1, 1])
    runs = episodes(rule, base)
    assert runs == [(1, 2), (5, 5)]
    diff = np.array([0.0, 0.1, 0.2, -0.3, 0.0, 0.4, -0.5])
    per, rest = attribute(diff, runs)
    assert per == pytest.approx([0.0, -0.1]) and rest == pytest.approx(0.0)


def test_passive_mix_matches_ledgers():
    rng = np.random.default_rng(0)
    marks = np.cumprod(np.exp(rng.normal(0, 0.03, size=(6, 8))), axis=1) * 100
    marks[1:, 0] = marks[:-1, -1]
    R = np.log(marks[:, -1] / marks[:, 0])
    D = np.zeros(6)
    net, path = mix_path(0.6, marks, 0.0025)
    assert np.allclose(net, mix_ledger(0.6, R, D, 0.0025, 0.0, 0.1)["net"])
    assert path[-1] == pytest.approx(net.sum())
    net1, _ = mix_path(1.0, marks, 0.0025)
    assert np.allclose(net1, ledger(np.ones(6), R, D, 0.0025)["net"])


def test_rule_terms_cannot_change_after_writing(monkeypatch, tmp_path):
    monkeypatch.setattr(run_premium2021, "CONFIG_PATH", tmp_path / "premium_config.json")
    first = run_premium2021.write_config()
    assert run_premium2021.write_config() == first
    monkeypatch.setitem(run_premium2021.RULE, "top_fifth", "a different threshold")
    with pytest.raises(SystemExit):
        run_premium2021.write_config()
