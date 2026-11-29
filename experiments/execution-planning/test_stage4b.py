"""Correctness checks for Stage 4b (reliable learned volatility model on fresh data). Run: python -m pytest -q

All checks use synthetic data and need no network access.
"""

import zipfile

import numpy as np

from calibrate_crypto import to_bars
from run_stage4b import pool
from test_stage4 import _market
from volatility import ConstantForecaster, _file_rows, hour_starts, qlike_per_hour
from vol_world_model import EnsembleVolForecaster, fit_scaling, level_scale, minute_inputs, train_vol_model


def test_ensemble_averages_member_variances_and_applies_the_scale():
    market = _market()
    p0 = hour_starts(market, ["2025-07"])[:4]
    ensemble = EnsembleVolForecaster([ConstantForecaster(2.0), ConstantForecaster(4.0)], scale=0.5)
    ensemble.prepare(market, p0)
    np.testing.assert_allclose(ensemble.forecast(10), 1.5)


def test_level_scale_is_the_qlike_optimal_multiplier():
    market = _market(days=6)
    p0 = hour_starts(market, ["2025-07"])
    scale = level_scale(ConstantForecaster(1.0), market, p0)

    def loss(c):
        return qlike_per_hour(ConstantForecaster(c), market, p0).mean()

    assert loss(scale) < loss(0.9 * scale) and loss(scale) < loss(1.1 * scale)


def test_clipped_training_runs_and_stays_finite():
    market = _market(days=6)
    p0 = hour_starts(market, ["2025-07"])
    inputs = minute_inputs(market, fit_scaling(market, ["2025-07"]))
    model, info = train_vol_model(market, inputs, p0[:60], p0[60:], seed=0, max_steps=6, batch_size=8, eval_every=3,
                                  n_stop=20, clip_norm=1.0)
    assert info["steps"] == 6
    assert all(np.isfinite(v.detach().numpy()).all() for v in model.parameters())


def test_daily_files_merge_with_monthly_rows(tmp_path):
    def write(name, rows):
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as z:
            z.writestr(name.replace(".zip", ".csv"), "\n".join(f"{t},1,1,1,{c},2,0,0,0,1,0,0" for t, c in rows))
        return path

    monthly = write("m.zip", [(1_790_812_800_000_000 + 60_000_000 * i, 100.0 + i) for i in range(3)])
    daily = write("d.zip", [(1_790_812_800_000_000 + 60_000_000 * i, 100.0 + i) for i in range(2, 5)])  # one overlap
    bars = to_bars(np.vstack([_file_rows(monthly), _file_rows(daily)]))
    assert len(bars.minute) == 5 and bars.observed.all()
    np.testing.assert_allclose(bars.close, [100, 101, 102, 103, 104])


def test_pooled_comparison_uses_shared_day_blocks():
    rng = np.random.default_rng(3)

    def result(shift):
        best = rng.normal(1.6, 0.3, 480)
        return {"cost": {"learned_v2": {15: best + shift}, "har": {15: best}, "ablation": {15: best + shift + 0.05}},
                "best": "har", "day": np.repeat(np.arange(20), 24)}

    pooled = pool([result(-0.02), result(-0.02)])
    np.testing.assert_allclose(pooled["r1"][0], -0.02, atol=1e-12)
    assert pooled["equivalent"]  # a constant -0.02 difference is inside +-2% of ~1.6
    np.testing.assert_allclose(pooled["ablation"][0], -0.05, atol=1e-12)
    assert pooled["hours"] == 960
