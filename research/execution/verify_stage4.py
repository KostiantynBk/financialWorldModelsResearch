"""Read-only review of the *completed* Stage 4 primary endpoint. No 4b input or output.
Usage: python -B verify_stage4.py PATH/TO/experiments/execution-planning [--neural]
Uses the repository's own data/planner/forecaster functions; this is an artifact reproduction,
not a second implementation or a retrain. Costs are bps of modeled risk-adjusted cost per hour.
Prints JSON. Requires cached BTC/ETH Stage 4 monthly archives; --neural also requires Stage 4 weights.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

arg = argparse.ArgumentParser(description=__doc__)
arg.add_argument('experiment', type=Path)
arg.add_argument('--neural', action='store_true')
args = arg.parse_args()
exp = args.experiment.resolve()
sys.path.insert(0, str(exp))
import calibrate_crypto as raw
import volatility as v

assert v.TRAIN[0] == '2023-01' and v.TEST[-1] == '2026-10'
months = set(v.TRAIN + v.VALIDATION + v.TEST)
stocks = ('BTCUSDT', 'ETHUSDT')

def existing(symbol, month):
    assert symbol in stocks and month in months
    path = exp / 'data' / 'binance' / f'{symbol}-1m-{month}.zip'
    if not path.is_file():
        raise RuntimeError('Required cached archive missing; no download permitted: ' + str(path))
    return path

def moving_day_ci(x, days, length):
    ix = days - days.min()
    counts, sums = np.bincount(ix), np.bincount(ix, x)
    assert np.all(counts > 0)
    n = len(sums)
    starts = np.random.default_rng(0).integers(0, n, (2000, int(np.ceil(n / length)), 1))
    indices = ((starts + np.arange(length)) % n).reshape(2000, -1)[:, :n]
    return np.percentile(sums[indices].sum(1) / counts[indices].sum(1), [2.5, 97.5]).tolist()

def summaries(x):
    return dict(mean_95=v.mean_interval(x, day), circular_7d=moving_day_ci(x, day, 7),
                circular_14d=moving_day_ci(x, day, 14))

def check_floor(m, setup, train, test, lam, base_har):
    u = setup.u
    mask = np.isin(v.month_of(m.minute), v.TRAIN) & m.observed
    full_eps = float(1e-6 * np.nanmean(u))
    train_eps = float(1e-6 * np.nanmean(u[mask]))
    inputs = np.column_stack([v._rolling_mean(u, w) for w in v.HAR_WINDOWS])
    y = v._rolling_mean(u, v.HAR_TARGET)
    i = np.arange(v.HISTORY, len(u) - v.HAR_TARGET - 1)
    i = i[(m.minute[i] + 1) % v.HAR_STEP == 0]
    miss = np.r_[0, np.cumsum(~m.observed)]
    i = i[np.isin(v.month_of(m.minute[i]), v.TRAIN) & np.isin(v.month_of(m.minute[i + v.HAR_TARGET]), v.TRAIN)
          & (miss[i + v.HAR_TARGET + 1] - miss[i - v.HISTORY + 1] == 0)]
    clipped = np.log(np.maximum(inputs, train_eps))
    har = v.HAR(*v.ols(clipped[i], np.log(np.maximum(y[i + v.HAR_TARGET], train_eps))))
    f = v.SeasonalLevelForecaster(setup.profile, har.levels(clipped))
    changed = v.risk_adjusted_cost(v.run_planner(f, m, test, lam), lam) - base_har
    decisions = (test[:, None] - 1 + np.arange(v.EXPOSED)).ravel()
    larger = max(full_eps, train_eps)
    return dict(full_eps=full_eps, train_eps=train_eps, train_rows=len(i),
                fitting_feature_hits=int((inputs[i] <= larger).any(axis=1).sum()),
                fitting_target_hits=int((y[i + v.HAR_TARGET] <= larger).sum()),
                test_decisions=len(decisions), test_feature_hits=int((inputs[decisions] <= larger).any(axis=1).sum()),
                training_floor_minus_original_mean_har_cost_bps=float(changed.mean()))

original = {(r['market'], r['strategy']): float(r['mean_cost'])
            for r in csv.DictReader((exp / 'results' / 'stage4_summary.csv').read_text().splitlines()) if r['urgency'] == '15'}
results = {}
for symbol in stocks:
    with patch.object(raw, 'download', existing), patch.object(v, 'download', existing, create=True):
        market = v.load_market(symbol)
    setup = v.classical_setup(market)
    train = v.hour_starts(market, v.TRAIN)
    test = v.hour_starts(market, v.TEST)
    day = v.day_of(market, test)
    lam = setup.lams[15]
    mean_var = float((v.exposed_moves(market, train) ** 2).mean())
    forecasters = dict(setup.forecasters(), constant_mean=v.ConstantForecaster(mean_var))
    traces = {k: v.run_planner(f, market, test, lam) for k, f in forecasters.items()}
    costs = {k: v.risk_adjusted_cost(trace, lam) for k, trace in traces.items()}
    mean_is = {k: float((trace['impact'] + trace['move']).mean()) for k, trace in traces.items()}
    result = dict(hours=len(test), days=len(set(day)), lambda15=lam, constant_training_median=setup.reference_variance,
                  constant_training_mean=mean_var, mean_implementation_shortfall=mean_is,
                  floor_check=check_floor(market, setup, train, test, lam, costs['har']))
    if args.neural:
        import torch
        from vol_world_model import VolWorldModel, InputScaling, minute_inputs, LearnedVolForecaster
        torch.set_num_threads(1)
        by_seed = []
        for seed in range(5):
            saved = torch.load(exp / 'results' / 'stage4_work' / f'{symbol}_seed{seed}.pt',
                               weights_only=True, map_location='cpu')
            model = VolWorldModel()
            model.load_state_dict(saved['state'])
            model.eval()
            f = LearnedVolForecaster(model, minute_inputs(market, InputScaling(**saved['scaling'])))
            by_seed.append(v.risk_adjusted_cost(v.run_planner(f, market, test, lam), lam))
        costs['learned'] = np.mean(by_seed, axis=0)  # sequential decisions per seed, not a forecast ensemble
        result['individual_seed_mean_costs'] = [float(x.mean()) for x in by_seed]
        result['learned_minus_har'] = summaries(costs['learned'] - costs['har'])
    result['mean_costs'] = {k: float(x.mean()) for k, x in costs.items()}
    result['absolute_difference_from_published_csv'] = {
        k: float(abs(x.mean() - original[symbol, k])) for k, x in costs.items() if (symbol, k) in original}
    assert max(result['absolute_difference_from_published_csv'].values()) < 2e-6
    result['har_minus_baseline'] = {k: dict(**summaries(costs['har'] - costs[k]),
        percent_reduction=100*(1-costs['har'].mean()/costs[k].mean())) for k in ('constant', 'constant_mean', 'ewma')}
    results[symbol] = result
print(json.dumps(results, indent=2, allow_nan=False))
