"""Private pilot: does a learned volatility rollout improve execution decisions? (not published)

Run from this folder, in order:
    python run_pilot.py bench                   one-batch timings and parameter counts -> results/pilot/bench.json
    python run_pilot.py freeze MAX_MINUTES      freeze the exact config and per-fit compute cap -> results/pilot/config.json
    python run_pilot.py train SYMBOL KIND SEED  one fit (needs the frozen config) -> results/pilot/work/
    python run_pilot.py evaluate                pilot table -> results/pilot/report.md, report.json, hourly.csv

Reads only January 2023 to December 2025 through the phase loader (no 2026 or 2027 data).
"""

import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pilot_data import CALIB, FIT, PILOT, STOP, load_phase_market
from vol_transformer import KINDS, CachedForecaster, build, nll, parameter_count, states, train
from vol_world_model import EnsembleVolForecaster, fit_scaling, minute_inputs, tod_features
from volatility import (EWMA_HALF_LIVES, EXPOSED, HAR, HAR_STEP, HAR_TARGET, HAR_WINDOWS, HISTORY, ConstantForecaster,
                        OracleForecaster, SeasonalLevelForecaster, _log_floor, _rolling_mean, deseasonalized,
                        ewma_levels, exposed_moves, hour_starts, month_of, ols, qlike_per_hour, risk_aversion,
                        run_planner, seasonal_profile)

HERE = Path(__file__).parent
OUT = HERE / "results" / "pilot"
WORK = OUT / "work"
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
SEEDS = [11, 22, 33]
URGENCY = 15
PAIRS = [("patch_direct", "patch_rollout"), ("minute_direct", "minute_rollout")]  # first = primary
MATERIAL = 2.0  # percent of the direct twin's mean risk-adjusted cost
N_BOOT = 5000
BLOCK_DAYS = 7
PROJECT_DAYS = 90
FLAG = 1.5
STOP_PANEL_SEED = 2025
N_STOP = 1500
QTIMES = (0, 15, 30, 45)
NAMES = {"twap": "TWAP", "constant": "Constant variance", "ewma": "Seasonal EWMA", "har": "Seasonal HAR",
         "gru": "GRU rollout (Stage 4b recipe, refit)", "patch_direct": "Transformer, 5-min patches, direct",
         "patch_rollout": "Transformer, 5-min patches, rollout", "minute_direct": "Transformer, minute tokens, direct",
         "minute_rollout": "Transformer, minute tokens, rollout", "oracle": "Hour-volatility oracle (not achievable)"}
DEFAULT_CONFIG = {
    "transformer": {"lr": 1e-3, "batch_hours": 64, "times_per_hour": 8, "clip": 1.0, "max_steps": 3000,
                    "eval_every": 50, "patience": 8, "eval_chunk": 250},
    "gru": {"lr": 3e-3, "batch_hours": 64, "times_per_hour": 8, "clip": 1.0, "max_steps": 3000,
            "eval_every": 50, "patience": 8, "eval_chunk": 250},
    "threads": 2, "seeds": SEEDS, "n_stop": N_STOP, "stop_panel_seed": STOP_PANEL_SEED,
}
CODE_FILES = ["pilot_data.py", "vol_transformer.py", "run_pilot.py", "vol_world_model.py", "volatility.py",
              "calibrate_crypto.py"]


# ---------------------------------------------------------------- data and classical models (fit months only)

def prepare(symbol: str):
    market = load_phase_market(symbol, "pilot")
    inputs = minute_inputs(market, fit_scaling(market, FIT))
    hours = {name: hour_starts(market, months) for name, months in
             [("fit", FIT), ("stop", STOP), ("calib", CALIB), ("pilot", PILOT)]}
    panel = np.sort(np.random.default_rng(STOP_PANEL_SEED).choice(hours["stop"], size=N_STOP, replace=False))
    return market, inputs, hours, panel


def _fit_har(market, u, feats, floor):
    """Stage 4's HAR fit, with the numerical floor computed on the fitting months only."""
    target = np.full(len(u), np.nan)
    target[:-HAR_TARGET] = _rolling_mean(u, HAR_TARGET)[HAR_TARGET:]
    missing = np.concatenate([[0], np.cumsum(~market.observed)])
    i = np.arange(HISTORY, len(u) - HAR_TARGET - 1)
    i = i[(market.minute[i] + 1) % HAR_STEP == 0]
    keep = np.isin(month_of(market.minute[i]), FIT) & np.isin(month_of(market.minute[i + HAR_TARGET]), FIT)
    i = i[keep & (missing[i + HAR_TARGET + 1] - missing[i - HISTORY + 1] == 0)]
    i = i[np.isfinite(feats[i]).all(axis=1) & np.isfinite(target[i])]
    coef, resid_var = ols(feats[i], _log_floor(target[i], floor))
    return HAR(coef, resid_var)


def classical(market, fit_p0):
    reference = float(np.median((exposed_moves(market, fit_p0) ** 2).mean(axis=1)))
    profile = seasonal_profile(market, FIT)
    u = deseasonalized(market, profile)
    in_fit = market.observed & np.isin(month_of(market.minute), FIT)
    floor = 1e-6 * float(np.nanmean(u[in_fit]))
    feats = np.column_stack([_log_floor(_rolling_mean(u, w), floor) for w in HAR_WINDOWS])
    qlike = {hl: float(qlike_per_hour(SeasonalLevelForecaster(profile, ewma_levels(u, hl)), market, fit_p0).mean())
             for hl in EWMA_HALF_LIVES}
    half_life = min(qlike, key=qlike.get)
    har = _fit_har(market, u, feats, floor)
    models = {"constant": ConstantForecaster(reference), "ewma": SeasonalLevelForecaster(profile, ewma_levels(u, half_life)),
              "har": SeasonalLevelForecaster(profile, har.levels(feats))}
    return models, reference, {"reference_variance": reference, "ewma_half_life": half_life, "har_coef": har.coef.tolist()}


# ---------------------------------------------------------------- seeds

def seed_flags(nll_by_kind: dict, pairs=PAIRS) -> dict:
    """Flag stopping losses above 1.5x the median of the pair's six seeds and of the arm's own three."""
    arm = {k: [bool(v > FLAG * np.median(vals)) for v in vals] for k, vals in nll_by_kind.items()}
    pair = {}
    for a, b in pairs:
        if a in nll_by_kind and b in nll_by_kind:
            med = np.median(list(nll_by_kind[a]) + list(nll_by_kind[b]))
            for k in (a, b):
                pair[k] = [bool(v > FLAG * med) for v in nll_by_kind[k]]
    return {"pair": pair, "arm": arm}


def require_usable(info) -> None:
    """A seed without a usable finite checkpoint fails its arm (no silent two-seed ensembles)."""
    if info is None or not np.isfinite(info.get("stop_nll", np.nan)) or not info.get("finite_weights", False):
        raise RuntimeError(f"seed without a usable finite checkpoint: {info and info.get('seed')}")


# ---------------------------------------------------------------- commands

def _git_revision() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()


def cmd_bench():
    torch.set_num_threads(DEFAULT_CONFIG["threads"])
    market, inputs, hours, panel = prepare("BTCUSDT")
    tod_all = tod_features(market.minute_of_day)
    rng = np.random.default_rng(0)
    out = {}
    for kind in KINDS:
        c = DEFAULT_CONFIG["gru" if kind == "gru" else "transformer"]
        model = build(kind, 11)
        opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
        steps = []
        for _ in range(4):
            p0 = rng.choice(hours["fit"], size=c["batch_hours"], replace=False)
            times = np.sort(rng.choice(EXPOSED, size=c["times_per_hour"], replace=False))
            t0 = time.time()
            loss = nll(model, kind, inputs, tod_all, market.r, p0, times)
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps.append(time.time() - t0)
        model.eval()
        t0 = time.time()
        with torch.no_grad():
            for chunk in np.array_split(panel, max(1, len(panel) // c["eval_chunk"])):
                nll(model, kind, inputs, tod_all, market.r, chunk, np.array(QTIMES))
        eval_s = time.time() - t0
        sample = hours["pilot"][:64]
        t0 = time.time()
        with torch.no_grad():
            states(model, kind, inputs, sample, np.arange(EXPOSED))
        encode_s = (time.time() - t0) / len(sample)
        f = CachedForecaster(model, kind, inputs)
        f.prepare(market, sample)
        step_s = float(np.median(steps[1:]))
        out[kind] = {"parameters": parameter_count(model), "step_seconds": step_s, "stop_eval_seconds": eval_s,
                     "encode_seconds_per_hour_all_59_decisions": encode_s,
                     "forecast_seconds_per_hour": f.seconds / len(sample),
                     "projected_minutes_3000_steps": (3000 * step_s + 60 * eval_s) / 60,
                     "projected_minutes_1000_steps": (1000 * step_s + 20 * eval_s) / 60}
        print(kind, json.dumps(out[kind]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bench.json").write_text(json.dumps(out, indent=1))


def cmd_freeze(max_minutes: float):
    path = OUT / "config.json"
    if path.exists():
        raise SystemExit("config.json already frozen; refusing to overwrite")
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    for k in ("transformer", "gru"):
        cfg[k]["max_seconds"] = float(max_minutes) * 60
    cfg["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    cfg["stage4_code_revision"] = _git_revision()
    cfg["code_sha256"] = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in CODE_FILES}
    path.write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg, indent=1))


def cmd_train(symbol: str, kind: str, seed: int):
    cfg = json.loads((OUT / "config.json").read_text())  # must be frozen first
    torch.set_num_threads(cfg["threads"])
    market, inputs, hours, panel = prepare(symbol)
    model, info = train(kind, seed, market, inputs, hours["fit"], panel, cfg)
    info["finite_weights"] = bool(all(torch.isfinite(p).all() for p in model.parameters()))
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "info": info}, WORK / f"{symbol}_{kind}_{seed}.pt")
    (WORK / f"{symbol}_{kind}_{seed}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "curve"}), flush=True)


# ---------------------------------------------------------------- evaluation helpers

class Frozen:
    """Use an already-prepared forecaster without preparing again, times a scale."""

    def __init__(self, f, scale=1.0):
        self.f, self.scale = f, scale

    def prepare(self, market, p0):
        pass

    def forecast(self, t):
        return self.scale * self.f.forecast(t)


def scale_prepared(f, market, p0):
    """The registered calibration rule: mean ratio of observed to forecast remaining variance at decisions 0/15/30/45."""
    moves2 = exposed_moves(market, p0) ** 2
    return float(np.mean([moves2[:, t:].sum(axis=1) / f.forecast(t).sum(axis=1) for t in QTIMES]))


def qlike_prepared(f, market, p0):
    moves2 = exposed_moves(market, p0) ** 2
    losses = []
    for t in QTIMES:
        ratio = np.maximum(moves2[:, t:].sum(axis=1), 1e-12) / f.forecast(t).sum(axis=1)
        losses.append(ratio - np.log(ratio) - 1.0)
    return np.mean(losses, axis=0)


def calibration_prepared(f, market, p0):
    """Observed / forecast variance, pooled: next 15 moves vs the rest, at decisions 0, 15 and 30."""
    moves2 = exposed_moves(market, p0) ** 2
    short_o = short_f = long_o = long_f = 0.0
    for t in (0, 15, 30):
        fc = f.forecast(t)
        short_o += moves2[:, t:t + 15].sum()
        short_f += fc[:, :15].sum()
        long_o += moves2[:, t + 15:].sum()
        long_f += fc[:, 15:].sum()
    return {"next_15_minutes": float(short_o / short_f), "beyond_15_minutes": float(long_o / long_f)}


def monthly_calibration(f, market, p0):
    moves2 = exposed_moves(market, p0) ** 2
    months = month_of(market.minute[p0])
    ratio = moves2.sum(axis=1) / f.forecast(0).sum(axis=1)
    return {m: float(np.mean(ratio[months == m])) for m in sorted(set(months))}


def block_gain(a, b, day, n_boot=N_BOOT, n_blocks=None, seed=0):
    """100 * (1 - mean a / mean b) with a bootstrap over 7-day blocks (all markets and strategies on a date together)."""
    block = (day - day.min()) // BLOCK_DAYS
    _, idx = np.unique(block, return_inverse=True)
    sa, sb, sd, n = np.bincount(idx, a), np.bincount(idx, b), np.bincount(idx, a - b), np.bincount(idx)
    draws = np.random.default_rng(seed).integers(0, len(sa), size=(n_boot, n_blocks or len(sa)))
    gains = 100.0 * (1.0 - sa[draws].sum(axis=1) / sb[draws].sum(axis=1))
    diffs = sd[draws].sum(axis=1) / n[draws].sum(axis=1)
    return {"gain": float(100.0 * (1.0 - a.sum() / b.sum())),
            "ci95": [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))],
            "ci90": [float(np.percentile(gains, 5)), float(np.percentile(gains, 95))],
            "bps": float((a - b).mean()), "bps_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}


def verdict(g: dict) -> str:
    lo, hi = g["ci95"]
    lo90, hi90 = g["ci90"]
    if lo > MATERIAL:
        return "material win"
    if hi < -MATERIAL:
        return "material loss"
    if -MATERIAL < lo90 and hi90 < MATERIAL:
        return "effectively tied"
    if lo > 0:
        return "better in direction, not materially"
    if hi < 0:
        return "worse in direction, not materially"
    return "inconclusive"


def load_arm(symbol, kind, inputs):
    members, infos = [], []
    for seed in SEEDS:
        path = WORK / f"{symbol}_{kind}_{seed}.pt"
        saved = torch.load(path) if path.exists() else None
        require_usable(saved and saved["info"])
        model = build(kind, seed)
        model.load_state_dict(saved["state"])
        model.eval()
        members.append(CachedForecaster(model, kind, inputs))
        infos.append(saved["info"])
    return members, infos


# ---------------------------------------------------------------- evaluate

def cmd_evaluate():
    rows, per_market, hourly = {}, {}, []
    for symbol in SYMBOLS:
        market, inputs, hours, _ = prepare(symbol)
        models, reference, cinfo = classical(market, hours["fit"])
        lam = risk_aversion(URGENCY, reference)
        calib, p0 = hours["calib"], hours["pilot"]
        forecasters, scales, seed_info, runtime = {}, {}, {}, {}
        for name, f in models.items():
            f.prepare(market, calib)
            scales[name] = scale_prepared(f, market, calib)
            forecasters[name] = (f, [])
        for kind in KINDS:
            members, infos = load_arm(symbol, kind, inputs)
            ens = EnsembleVolForecaster(members)
            ens.prepare(market, calib)
            scales[kind] = scale_prepared(ens, market, calib)
            forecasters[kind] = (ens, [scale_prepared(m, market, calib) for m in members])
            seed_info[kind] = infos
        results = {"twap": run_planner(ConstantForecaster(1.0), market, p0, 0.0),
                   "oracle": run_planner(OracleForecaster(), market, p0, lam)}
        qlikes, calib_out, monthly, seed_costs = {}, {}, {}, {}
        for name, (f, member_scales) in forecasters.items():
            start = time.time()
            f.prepare(market, p0)
            runtime[name] = {"forecast_seconds_per_hour": (time.time() - start) / len(p0)}
            frozen = Frozen(f, scales[name])
            results[name] = run_planner(frozen, market, p0, lam)
            qlikes[name] = qlike_prepared(frozen, market, p0)
            calib_out[name] = calibration_prepared(frozen, market, p0)
            monthly[name] = monthly_calibration(frozen, market, p0)
            if member_scales:
                seed_costs[name] = []
                for m, s in zip(f.members, member_scales):
                    res = run_planner(Frozen(m, s), market, p0, lam)
                    seed_costs[name].append(res["impact"] + lam * res["risk"])
                for m in f.members:
                    m.var = None  # free the cached forecasts
        costs = {name: res["impact"] + lam * res["risk"] for name, res in results.items()}
        day = market.minute[p0] // 1440
        nll_by_kind = {k: [i["stop_nll"] for i in seed_info[k]] for k in KINDS}
        months = month_of(market.minute)
        drift = {}
        for m in ["fit"] + sorted(set(month_of(market.minute[p0]))):
            sel = market.observed & (np.isin(months, FIT) if m == "fit" else months == m)
            drift[m] = {"return_sd": float(inputs[sel, 0].std()), "log_r2_mean": float(inputs[sel, 1].mean()),
                        "log_volume_mean": float(inputs[sel, 2].mean()), "imbalance_mean": float(inputs[sel, 3].mean())}
        twap_q = results["twap"]["q"]
        per_market[symbol] = {
            "lambda": lam, "classical": cinfo, "scales": scales, "hours": int(len(p0)),
            "mean_cost": {k: float(v.mean()) for k, v in costs.items()},
            "impact": {k: float(r["impact"].mean()) for k, r in results.items()},
            "risk_component": {k: float((lam * r["risk"]).mean()) for k, r in results.items()},
            "modeled_shortfall": {k: float((r["impact"] + r["move"]).mean()) for k, r in results.items()},
            "schedule_change_vs_twap": {k: float(np.abs(r["q"] - twap_q).mean()) for k, r in results.items()},
            "pair_schedule_change": {f"{b} vs {a}": float(np.abs(results[a]["q"] - results[b]["q"]).mean())
                                     for a, b in PAIRS},
            "qlike": {k: float(v.mean()) for k, v in qlikes.items()}, "calibration": calib_out,
            "monthly_calibration": monthly, "input_drift": drift, "runtime": runtime,
            "flags": seed_flags(nll_by_kind),
            "seeds": {k: [{x: i[x] for x in ("seed", "steps", "stop_nll", "parameters", "seconds", "stopped_by")}
                          for i in seed_info[k]] for k in KINDS}}
        rows[symbol] = {"costs": costs, "seed_costs": seed_costs, "day": day, "qlike": qlikes}
        for i in range(len(p0)):
            hourly.append([symbol, int(market.minute[p0[i]]), int(day[i])] + [float(costs[k][i]) for k in NAMES])
        print(f"{symbol}: " + ", ".join(f"{k} {v.mean():.4f}" for k, v in costs.items()), flush=True)
    write_outputs(rows, per_market, hourly)


def write_outputs(rows, per_market, hourly):
    day = np.concatenate([r["day"] for r in rows.values()])

    def pooled(name, key="costs"):
        return np.concatenate([r[key][name] for r in rows.values()])

    summary = {"pairs": {}, "per_seed": {}, "benchmark": {}}
    for direct, rollout in PAIRS:
        g = block_gain(pooled(rollout), pooled(direct), day)  # positive = rollout cheaper than its direct twin
        g["verdict"] = verdict(g)
        q = block_gain(pooled(rollout, "qlike"), pooled(direct, "qlike"), day)
        g["qlike_gain"], g["qlike_ci95"] = q["gain"], q["ci95"]
        key = f"{rollout} vs {direct}"
        summary["pairs"][key] = g
        summary["per_seed"][key] = [block_gain(np.concatenate([r["seed_costs"][rollout][s] for r in rows.values()]),
                                               np.concatenate([r["seed_costs"][direct][s] for r in rows.values()]),
                                               day)["gain"] for s in range(len(SEEDS))]
    direct, rollout = PAIRS[0]
    proj = block_gain(pooled(rollout), pooled(direct), day, n_blocks=int(np.ceil(PROJECT_DAYS / BLOCK_DAYS)), seed=1)
    summary["projected_90_day_halfwidth"] = float((proj["ci95"][1] - proj["ci95"][0]) / 2)
    best = {s: min(("ewma", "har", "gru"), key=lambda k: per_market[s]["mean_cost"][k]) for s in rows}
    bench = np.concatenate([r["costs"][best[s]] for s, r in rows.items()])
    for arm in (rollout, direct):
        g = block_gain(pooled(arm), bench, day)
        g["verdict"] = verdict(g)
        summary["benchmark"][arm] = g
    summary["benchmark_choice"] = best
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps({"summary": summary, "per_market": per_market}, indent=1))
    with (OUT / "hourly.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["market", "hour_minute_utc", "day"] + list(NAMES))
        w.writerows(hourly)
    write_report(summary, per_market)


def _ci(g, key="ci95", d=2):
    return f"[{g[key][0]:+.{d}f}, {g[key][1]:+.{d}f}]"


def write_report(summary, per_market):
    direct, rollout = PAIRS[0]
    p = summary["pairs"][f"{rollout} vs {direct}"]
    lines = ["# Private pilot: learned volatility rollout vs direct forecast (development evidence)", "",
             "Not published. Historical pilot on July to December 2025 (months used before: development evidence, "
             "not a prospective test). BTCUSDT and ETHUSDT pooled; risk-adjusted cost C (bps per order, urgency 15); "
             "gain = 100 x (1 - mean first / mean second); intervals from 5,000 draws of 7-day blocks.", "",
             f"## Primary pair (5-minute patches): rollout gain over direct = {p['gain']:+.2f}%, "
             f"95% {_ci(p)}, 90% {_ci(p, 'ci90')}; rollout - direct = {p['bps']:+.4f} bps {_ci(p, 'bps_ci95', 4)}", "",
             f"**Pilot verdict for the rollout: {p['verdict']}.** Projected 95% half-width for a 90-day window: "
             f"{summary['projected_90_day_halfwidth']:.2f} percentage points (limit 2).", ""]
    for name, g in summary["pairs"].items():
        lines.append(f"- {name}: gain {g['gain']:+.2f}% {_ci(g)}; {g['verdict']}; QLIKE gain {g['qlike_gain']:+.2f}% "
                     f"{_ci(g, 'qlike_ci95')}; per seed {', '.join(f'{x:+.2f}%' for x in summary['per_seed'][name])}")
    lines += ["", f"External benchmark, selected per market on these same months (in-sample): {summary['benchmark_choice']}"]
    for arm, g in summary["benchmark"].items():
        lines.append(f"- {arm} vs benchmark: gain {g['gain']:+.2f}% {_ci(g)}; {g['verdict']}")
    for symbol, pm in per_market.items():
        lines += ["", f"## {symbol} ({pm['hours']:,} hours)", "",
                  "| Arm | C | QLIKE | Modeled shortfall | Risk component | Schedule change vs TWAP | Scale | "
                  "Obs/fcst next 15 min | Obs/fcst beyond | Forecast s/hour |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k in NAMES:
            cal = pm["calibration"].get(k, {})
            lines.append(f"| {NAMES[k]} | {pm['mean_cost'][k]:.4f} | {pm['qlike'].get(k, float('nan')):.4f} | "
                         f"{pm['modeled_shortfall'][k]:.3f} | {pm['risk_component'][k]:.4f} | "
                         f"{pm['schedule_change_vs_twap'][k]:.4f} | {pm['scales'].get(k, float('nan')):.3f} | "
                         f"{cal.get('next_15_minutes', float('nan')):.3f} | {cal.get('beyond_15_minutes', float('nan')):.3f} | "
                         f"{pm['runtime'].get(k, {}).get('forecast_seconds_per_hour', float('nan')):.4f} |")
        lines += ["", "Seeds (stop NLL; steps; minutes; stopped by; flags):"]
        for k, seeds in pm["seeds"].items():
            fp, fa = pm["flags"]["pair"].get(k, [False] * 3), pm["flags"]["arm"][k]
            lines.append(f"- {k} ({seeds[0]['parameters']:,} parameters): " + "; ".join(
                f"seed {s['seed']}: {s['stop_nll']:.4f}, {s['steps']}, {s['seconds'] / 60:.1f}, {s['stopped_by']}"
                f"{' FLAG-pair' if fp[i] else ''}{' FLAG-arm' if fa[i] else ''}" for i, s in enumerate(seeds)))
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT / 'report.md'}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "bench":
        cmd_bench()
    elif command == "freeze":
        cmd_freeze(float(sys.argv[2]))
    elif command == "train":
        cmd_train(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif command == "evaluate":
        cmd_evaluate()
    else:
        raise SystemExit(__doc__)
