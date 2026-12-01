"""Synthetic checks for the private rollout-vs-direct pilot (no market data is read)."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch

import pilot_data
from pilot_data import PHASES, ForbiddenDates, check_months, load_phase_market
from vol_transformer import KINDS, CachedForecaster, build, hour_logvar, parameter_count, patch_tokens, states
from vol_world_model import CONTEXT, tod_features
from volatility import EXPOSED, Market, run_planner

START = 27_875_520  # 2023-01-01 00:00 UTC in minutes since the epoch
HERE = Path(__file__).parent


def _inputs(n=2400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 8)).astype(np.float32)
    x[:, 4:] = tod_features((START + np.arange(n)) % 1440)
    return x


# ---------------------------------------------------------------- loader

def test_pilot_phase_reads_only_2023_to_2025():
    months = PHASES["pilot"]
    assert months[0] == "2023-01" and months[-1] == "2025-12" and len(months) == 36
    assert not any(m.startswith(("2026", "2027")) for m in months)


def test_a_request_mixing_allowed_and_forbidden_months_opens_nothing(monkeypatch):
    opened = []
    monkeypatch.setattr(pilot_data, "_month_rows", lambda symbol, month: opened.append(month))
    monkeypatch.setattr(pilot_data, "download", lambda symbol, month: opened.append(("download", month)))
    for months in (["2025-12", "2026-01"], ["2023-01", "2027-02"], ["2026-12"]):
        with pytest.raises(ForbiddenDates):
            load_phase_market("BTCUSDT", "pilot", months)
    with pytest.raises(ForbiddenDates):
        load_phase_market("BTCUSDT", "confirm", ["2027-01"])  # before 1 April 2027
    with pytest.raises(ForbiddenDates):
        load_phase_market("BTCUSDT", "holdout2026", ["2026-01"])
    assert opened == []


def test_confirmation_window_opens_only_after_it_closes():
    with pytest.raises(ForbiddenDates):
        check_months("confirm", ["2027-03"], today=date(2027, 3, 31))
    check_months("confirm", ["2026-12", "2027-01", "2027-03"], today=date(2027, 4, 1))
    with pytest.raises(ForbiddenDates):
        check_months("confirm", ["2026-11"], today=date(2027, 4, 1))


def test_pilot_runner_never_uses_the_unrestricted_stage4_loader():
    source = (HERE / "run_pilot.py").read_text(encoding="utf-8")
    assert "load_market(" not in source and "load_phase_market(" in source


# ---------------------------------------------------------------- encoders and heads

@pytest.mark.parametrize("kind", KINDS)
def test_no_forecast_uses_bars_at_or_after_the_decision(kind):
    model = build(kind, 11).eval()
    x = _inputs()
    tod_all = tod_features((START + np.arange(len(x))) % 1440)
    p0 = np.array([600, 1260])
    for t in (0, 3, 7, 33, 57):
        times = np.array([t, 58])  # the batch also encodes a later decision, so later bars are in the window
        with torch.no_grad():
            base, _, _ = hour_logvar(model, kind, x, tod_all, p0, times)
            y = x.copy()
            y[p0[0] + t:p0[0] + 60, :4] = 50.0  # each hour's own bars at and after the decision changed wildly
            y[p0[1] + t:, :4] = -50.0  # (hour 0's future does not overlap hour 1's history, which starts at 1020)
            moved, _, _ = hour_logvar(model, kind, y, tod_all, p0, times)
            z = x.copy()
            z[p0 + t - 1, :4] += 5.0  # the last completed minute must matter
            newest, _, _ = hour_logvar(model, kind, z, tod_all, p0, times)
        np.testing.assert_allclose(moved[:, 0].numpy(), base[:, 0].numpy(), atol=1e-5)
        assert not np.allclose(newest[:, 0].numpy(), base[:, 0].numpy(), atol=1e-6)


@pytest.mark.parametrize("kind", ["minute_direct", "minute_rollout"])
def test_single_masked_minute_pass_equals_encoding_each_prefix(kind):
    model = build(kind, 22).eval()
    x = _inputs()
    tod_all = tod_features((START + np.arange(len(x))) % 1440)
    p0 = np.array([700])
    times = np.array([0, 1, 5, 13, 40, 58])
    with torch.no_grad():
        single = states(model, kind, x, p0, times)[0]
        lengths = CONTEXT + times
        tokens = torch.zeros(len(times), int(lengths.max()), 8)
        pad = torch.ones(len(times), int(lengths.max()), dtype=torch.bool)
        for i, n in enumerate(lengths):
            tokens[i, :n] = torch.from_numpy(x[p0[0] - CONTEXT:p0[0] - CONTEXT + n])
            pad[i, :n] = False
        out = model.encoder(tokens, torch.arange(tokens.shape[1]), pad=pad, causal=True)
        prefix = out[torch.arange(len(times)), torch.as_tensor(lengths - 1)]
        alone = torch.stack([model.encoder(tokens[i:i + 1, :n], torch.arange(n), causal=True)[0, -1]
                             for i, n in enumerate(lengths)])
        # and the forecasts themselves: one pass with all decisions vs one decision at a time
        together, _, _ = hour_logvar(model, kind, x, tod_all, p0, times)
        each = [hour_logvar(model, kind, x, tod_all, p0, np.array([t]))[0][0, 0] for t in times]
    np.testing.assert_allclose(single.numpy(), prefix.numpy(), atol=1e-5)
    np.testing.assert_allclose(single.numpy(), alone.numpy(), atol=1e-5)
    for i, t in enumerate(times):
        np.testing.assert_allclose(together[0, i, :EXPOSED - t].numpy(), each[i].numpy(), atol=1e-5)


def test_patches_end_at_the_last_completed_minute_and_drop_only_the_oldest_bars():
    x = np.arange(3000, dtype=np.float32)[:, None].repeat(8, axis=1)
    end = np.array([1500, 1507, 1558])  # decisions at t = 0, 7, 58 for an hour starting at minute 1500
    t = np.array([0, 7, 58])
    tokens, pad, counts = patch_tokens(x, end, t)
    assert counts.tolist() == [48, 49, 59]
    for i in range(3):
        valid = tokens[i][~pad[i]].numpy().reshape(counts[i], 5, 8)[..., 0]
        assert valid[-1].tolist() == list(range(end[i] - 5, end[i]))  # newest patch ends at end - 1
        assert valid[0, 0] == 1500 - CONTEXT + t[i] % 5  # only the oldest t % 5 bars of the 240 + t history dropped
        assert np.all(np.diff(valid.ravel()) == 1)


def test_batch_padding_does_not_change_patch_forecasts():
    model = build("patch_rollout", 33).eval()
    x = _inputs()
    tod_all = tod_features((START + np.arange(len(x))) % 1440)
    with torch.no_grad():
        alone, _, _ = hour_logvar(model, "patch_rollout", x, tod_all, np.array([900]), np.array([3]))
        mixed, _, _ = hour_logvar(model, "patch_rollout", x, tod_all, np.array([900, 1500]), np.array([3, 58]))
    np.testing.assert_allclose(alone[0, 0].numpy(), mixed[0, 0, :alone.shape[2]].numpy(), atol=1e-5)


def test_twins_share_initial_encoder_weights_and_match_parameter_counts():
    for mode in ("patch", "minute"):
        direct, rollout = build(f"{mode}_direct", 11), build(f"{mode}_rollout", 11)
        for (name, a), (_, b) in zip(direct.encoder.state_dict().items(), rollout.encoder.state_dict().items()):
            assert torch.equal(a, b), name
        assert abs(parameter_count(direct) / parameter_count(rollout) - 1) < 0.10
        other = build(f"{mode}_direct", 22)
        assert not torch.equal(other.encoder.proj.weight, direct.encoder.proj.weight)


# ---------------------------------------------------------------- planner

class _Fixed:
    def __init__(self, var):
        self.var = var

    def prepare(self, market, p0):
        self.h = len(p0)

    def forecast(self, t):
        return np.broadcast_to(self.var[t:], (self.h, EXPOSED - t)).copy()


def _market(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    return Market("TEST", START + np.arange(n), rng.normal(0, 5, n), np.log1p(rng.uniform(50, 150, n)),
                  rng.uniform(-1, 1, n), np.ones(n, dtype=bool))


def test_planner_identical_curves_zero_risk_and_completion():
    market, p0 = _market(), np.array([1500, 2100])
    var = np.random.default_rng(2).uniform(10, 40, EXPOSED)
    a, b = run_planner(_Fixed(var), market, p0, 0.02), run_planner(_Fixed(var.copy()), market, p0, 0.02)
    np.testing.assert_array_equal(a["q"], b["q"])
    uniform = run_planner(_Fixed(var), market, p0, 0.0)
    expected = np.broadcast_to(1 - np.arange(1, EXPOSED + 1) / 60, (2, EXPOSED))
    np.testing.assert_allclose(uniform["q"], expected, atol=1e-12)
    for result in (a, uniform):  # never sells; the forced last trade buys whatever remains
        q = result["q"]
        assert np.all(q >= -1e-12) and np.all(np.diff(q, axis=1) <= 1e-12) and np.all(q[:, 0] <= 1)


def test_altering_future_bars_cannot_change_an_earlier_action():
    market = _market()
    x = _inputs(len(market.r))
    model = build("patch_rollout", 11).eval()
    p0 = np.array([1500, 2100])
    a = run_planner(CachedForecaster(model, "patch_rollout", x), market, p0, 0.02)
    y = x.copy()
    y[p0 + 30, :4] = 40.0
    y[p0[0] + 31:p0[0] + 60, :4] = -40.0
    b = run_planner(CachedForecaster(model, "patch_rollout", y), market, p0, 0.02)
    np.testing.assert_array_equal(a["q"][:, :31], b["q"][:, :31])  # actions at minutes 0..30 unchanged
    assert not np.array_equal(a["q"], b["q"])


# ---------------------------------------------------------------- seeds

def test_seed_rules_flag_outliers_keep_them_and_fail_on_missing_checkpoints():
    from run_pilot import require_usable, seed_flags
    nll = {"patch_direct": [2.0, 2.1, 9.0], "patch_rollout": [2.0, 2.05, 2.2], "gru": [2.0, 2.0, 3.5]}
    flags = seed_flags(nll, pairs=[("patch_direct", "patch_rollout")])
    assert flags["pair"]["patch_direct"] == [False, False, True]
    assert flags["pair"]["patch_rollout"] == [False, False, False]
    assert flags["arm"]["gru"] == [False, False, True]
    require_usable({"seed": 11, "stop_nll": 9.0, "finite_weights": True})  # a finite outlier stays in
    for bad in ({"seed": 11, "stop_nll": float("inf"), "finite_weights": True},
                {"seed": 11, "stop_nll": 2.0, "finite_weights": False}, None):
        with pytest.raises(RuntimeError):
            require_usable(bad)
