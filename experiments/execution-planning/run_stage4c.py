"""Stage 4c runner: order-book inputs for the learned volatility model (prespecified in PLAN.md).

Run from this folder, in order:
    python run_stage4c.py gate                       Gate V and the best classical model (incl. HAR-X), validation hours
    python run_stage4c.py train SYMBOL VARIANT SEED  VARIANT is plain or book; seeds 0-5 -> results/stage4c_work/
    python run_stage4c.py test                       final run on January-October 2026 -> results/stage4c.md
    python run_stage4c.py posthoc                    post-hoc checks (not prespecified) -> results/stage4c_posthoc.md
"""

import csv
import json
import sys
import time

import numpy as np
import torch

from orderbook import LEARN_FIT_4C, SYMBOLS_4C, TRAIN_4C, book_complete, load_futures_market
from run_stage4 import NAMES, RESULTS, relative_interval
from volatility import (EWMA_HALF_LIVES, LEARN_STOP, TEST, VALIDATION, ConstantForecaster, OracleForecaster,
                        SeasonalLevelForecaster, deseasonalized, ewma_levels, exposed_moves, fit_har, har_features,
                        hour_starts, mean_interval, qlike_per_hour, risk_adjusted_cost, risk_aversion, run_planner,
                        seasonal_profile)
from vol_world_model import (EnsembleVolForecaster, InputScaling, LearnedVolForecaster, VolWorldModel, fit_scaling,
                             level_scale, minute_inputs, train_vol_model)

URGENCIES_4C = [15, 5]
PRIMARY = 15
GATE_MIN = 0.03
SEEDS = range(6)
KEEP = 3
CLIP = 1.0
EQUIVALENCE = 0.02
VARIANTS = ["plain", "book"]
CLASSICAL_4C = ["constant", "ewma", "har", "harx"]
WORK = RESULTS / "stage4c_work"
NAMES_4C = {**NAMES, "harx": "HAR-X model (with book regressors) + planner",
            "plain": "Learned model without book inputs + planner", "book": "Learned model with book inputs + planner"}


def rolling_mean_valid(x: np.ndarray, window: int) -> np.ndarray:
    """Mean over the `window` minutes ending at each position; NaN unless all of them are finite."""
    ok = np.isfinite(x)
    cum = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    cnt = np.concatenate([[0], np.cumsum(ok)])
    out = np.full(len(x), np.nan)
    full = (cnt[window:] - cnt[:-window]) == window
    out[window - 1:] = np.where(full, (cum[window:] - cum[:-window]) / window, np.nan)
    return out


def eligible_hours(market, book, months):
    p0 = hour_starts(market, months)
    return p0[book_complete(book, p0)]


def setup(market, book):
    """Classical models fitted on the Stage 4c training months (April 2023 to June 2025)."""
    train = eligible_hours(market, book, TRAIN_4C)
    reference = float(np.median((exposed_moves(market, train) ** 2).mean(axis=1)))
    profile = seasonal_profile(market, TRAIN_4C)
    u = deseasonalized(market, profile)
    qlike = {hl: float(qlike_per_hour(SeasonalLevelForecaster(profile, ewma_levels(u, hl)), market, train).mean())
             for hl in EWMA_HALF_LIVES}
    half_life = min(qlike, key=qlike.get)
    feats = har_features(u)
    featsx = np.column_stack([feats, rolling_mean_valid(book[:, 0], 60), rolling_mean_valid(book[:, 1], 60)])
    har, harx = fit_har(market, u, feats, TRAIN_4C), fit_har(market, u, featsx, TRAIN_4C)
    forecasters = {"constant": ConstantForecaster(reference),
                   "ewma": SeasonalLevelForecaster(profile, ewma_levels(u, half_life)),
                   "har": SeasonalLevelForecaster(profile, har.levels(feats)),
                   "harx": SeasonalLevelForecaster(profile, harx.levels(featsx))}
    info = {"reference_variance": reference, "ewma_half_life": half_life, "har_coef": har.coef.tolist(),
            "harx_coef": harx.coef.tolist(), "training_hours": int(len(train))}
    return forecasters, {u_: risk_aversion(u_, reference) for u_ in URGENCIES_4C}, info


def book_scaling(market, book):
    """Mean and standard deviation of each book feature over the learned-model fitting months."""
    months = np.datetime_as_string((market.minute.astype(np.int64) * 60).astype("datetime64[s]"), unit="M")
    rows = book[np.isin(months, LEARN_FIT_4C) & np.isfinite(book).all(axis=1)]
    return rows.mean(axis=0).tolist(), rows.std(axis=0).tolist()


def inputs_for(market, book, variant, scaling, bscale):
    base = minute_inputs(market, scaling)
    if variant == "plain":
        return base
    z = (book - np.array(bscale[0])) / np.array(bscale[1])
    return np.column_stack([base, np.where(np.isfinite(z), z, 0.0)]).astype(np.float32)


def gate():
    out = {}
    for symbol in SYMBOLS_4C:
        t0 = time.time()
        market, book = load_futures_market(symbol)
        forecasters, lams, info = setup(market, book)
        val = eligible_hours(market, book, VALIDATION)
        day = market.minute[val] // 1440
        lam = lams[PRIMARY]
        costs = {n: risk_adjusted_cost(run_planner(f, market, val, lam), lam)
                 for n, f in {**forecasters, "oracle": OracleForecaster()}.items()}
        improvement = relative_interval(costs["constant"], costs["oracle"], day)
        passed = bool(improvement[0] >= GATE_MIN and improvement[1] > 0)
        best = min(CLASSICAL_4C, key=lambda n: costs[n].mean())
        out[symbol] = {**info, "validation_hours": int(len(val)), "lams": {str(k): v for k, v in lams.items()},
                       "validation_cost": {n: float(c.mean()) for n, c in costs.items()},
                       "oracle_improvement": improvement, "passed": passed, "best_classical": best}
        print(f"{symbol}: {len(val)} validation hours; oracle improvement {100 * improvement[0]:.1f}% "
              f"[{100 * improvement[1]:.1f}, {100 * improvement[2]:.1f}] -> {'PASS' if passed else 'fail'}; best {best}; "
              + ", ".join(f"{n} {c.mean():.4f}" for n, c in costs.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
    (RESULTS / "stage4c_gate.json").write_text(json.dumps(out, indent=1))
    with (RESULTS / "stage4c_gate.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["market", "validation_hours", "constant", "ewma", "har", "harx", "oracle", "improvement", "low",
                         "high", "passed", "best_classical"])
        for s, g in out.items():
            c = g["validation_cost"]
            writer.writerow([s, g["validation_hours"], c["constant"], c["ewma"], c["har"], c["harx"], c["oracle"],
                             *g["oracle_improvement"], g["passed"], g["best_classical"]])


def train(symbol, variant, seed):
    if not json.loads((RESULTS / "stage4c_gate.json").read_text())[symbol]["passed"]:
        print(f"{symbol} failed Gate V; no learned model trained")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    market, book = load_futures_market(symbol)
    scaling = fit_scaling(market, LEARN_FIT_4C)
    bscale = book_scaling(market, book)
    t0 = time.time()
    model, info = train_vol_model(market, inputs_for(market, book, variant, scaling, bscale),
                                  eligible_hours(market, book, LEARN_FIT_4C), eligible_hours(market, book, LEARN_STOP),
                                  seed, clip_norm=CLIP)
    info["seconds"] = time.time() - t0
    torch.save({"state": model.state_dict(), "scaling": scaling.__dict__, "book_scaling": bscale, "info": info},
               WORK / f"{symbol}_{variant}_seed{seed}.pt")
    print(f"{symbol} {variant} seed {seed}: {info}", flush=True)


def ensemble(symbol, variant, market, book):
    """Stage 4b recipe: the 3 best early-stopping losses of 6 seeds, averaged and level-calibrated."""
    saved = [torch.load(WORK / f"{symbol}_{variant}_seed{s}.pt") for s in SEEDS]
    inputs = inputs_for(market, book, variant, InputScaling(**saved[0]["scaling"]), saved[0]["book_scaling"])
    members = []
    for s in saved:
        model = VolWorldModel(n_inputs=inputs.shape[1])
        model.load_state_dict(s["state"])
        model.eval()
        members.append(LearnedVolForecaster(model, inputs))
    losses = np.array([s["info"]["stop_nll"] for s in saved])
    keep = np.argsort(losses)[:KEEP]
    chosen = [members[k] for k in keep]
    scale = level_scale(EnsembleVolForecaster(chosen), market, eligible_hours(market, book, LEARN_STOP))
    return EnsembleVolForecaster(chosen, scale), {"stop_nll": losses.tolist(), "kept": keep.tolist(), "scale": scale,
                                                  "steps": [s["info"]["steps"] for s in saved]}


def test():
    gate_data = json.loads((RESULTS / "stage4c_gate.json").read_text())
    results = {}
    for symbol in SYMBOLS_4C:
        if not gate_data[symbol]["passed"]:
            continue
        t0 = time.time()
        market, book = load_futures_market(symbol)
        forecasters, lams, _ = setup(market, book)
        p0 = eligible_hours(market, book, TEST)
        learned, infos = {}, {}
        for variant in VARIANTS:
            learned[variant], infos[variant] = ensemble(symbol, variant, market, book)
        all_f = {**forecasters, **learned, "oracle": OracleForecaster()}
        cost = {n: {u: risk_adjusted_cost(run_planner(f, market, p0, lam), lam) for u, lam in lams.items()}
                for n, f in all_f.items()}
        twap = run_planner(ConstantForecaster(1.0), market, p0, 0.0)
        cost["twap"] = {u: risk_adjusted_cost(twap, lam) for u, lam in lams.items()}
        qlike = {n: qlike_per_hour(f, market, p0) for n, f in all_f.items() if n != "oracle"}
        results[symbol] = {"day": market.minute[p0] // 1440, "cost": cost, "qlike": qlike, "infos": infos,
                           "best": gate_data[symbol]["best_classical"], "hours": int(len(p0))}
        print(f"{symbol}: {len(p0)} test hours; book - plain = {(cost['book'][PRIMARY] - cost['plain'][PRIMARY]).mean():+.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    write_report(gate_data, results)


def pooled(results, a, b, comparator=None):
    diff = np.concatenate([r["cost"][a(r)][PRIMARY] - r["cost"][b(r)][PRIMARY] for r in results.values()])
    day = np.concatenate([r["day"] for r in results.values()])
    out = {"ci": mean_interval(diff, day, 0.95), "ci90": mean_interval(diff, day, 0.90)}
    if comparator:
        base = np.concatenate([r["cost"][comparator(r)][PRIMARY] for r in results.values()])
        margin = EQUIVALENCE * float(base.mean())
        out.update(margin=margin, equivalent=bool(-margin < out["ci90"][1] and out["ci90"][2] < margin))
    return out, diff, day


def _ci(x, digits=4):
    return f"{x[0]:+.{digits}f} [{x[1]:+.{digits}f}, {x[2]:+.{digits}f}]"


def write_report(gate_data, results):
    lines = ["# Stage 4c results (generated by run_stage4c.py)", "",
             "Prespecified in [PLAN.md](../PLAN.md#stage-4c-prespecification). Binance USD-M perpetual futures. Risk-adjusted "
             "cost C in bps per hour, lower is better; intervals are block-bootstrap intervals over calendar days.", "",
             "## Gate V and model choice (validation hours, July to December 2025)", "",
             "| Market | Hours | Constant | EWMA | HAR | HAR-X | Oracle | Oracle improvement | Gate V | Best classical |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for s, g in gate_data.items():
        c, imp = g["validation_cost"], g["oracle_improvement"]
        lines.append(f"| {s} | {g['validation_hours']:,} | {c['constant']:.4f} | {c['ewma']:.4f} | {c['har']:.4f} | "
                     f"{c['harx']:.4f} | {c['oracle']:.4f} | {100 * imp[0]:.1f}% [{100 * imp[1]:.1f}, {100 * imp[2]:.1f}] | "
                     f"{'**pass**' if g['passed'] else 'fail'} | {g['best_classical']} |")
    if results:
        b1, d1, day = pooled(results, lambda r: "book", lambda r: "plain", lambda r: "plain")
        b2, _, _ = pooled(results, lambda r: "book", lambda r: r["best"], lambda r: r["best"])
        b3, d3, _ = pooled(results, lambda r: "harx", lambda r: "har")
        b4 = mean_interval(d1 - d3, day, 0.95)
        hours = sum(r["hours"] for r in results.values())
        lines += ["", f"## Hypotheses (pooled over {', '.join(results)}; {hours:,} test hours; urgency 15)", "",
                  f"- **B1 (primary): learned with book − learned without book** = {_ci(b1['ci'])} bps: "
                  f"**{'supported' if b1['ci'][2] < 0 else 'not supported'}**; 90% interval [{b1['ci90'][1]:+.4f}, "
                  f"{b1['ci90'][2]:+.4f}] vs ±{b1['margin']:.4f}: {'equivalent' if b1['equivalent'] else 'not shown equivalent'}.",
                  f"- **B2: learned with book − best classical** = {_ci(b2['ci'])} bps: "
                  f"**{'supported' if b2['ci'][2] < 0 else 'not supported'}**; 90% interval [{b2['ci90'][1]:+.4f}, "
                  f"{b2['ci90'][2]:+.4f}] vs ±{b2['margin']:.4f}: {'equivalent' if b2['equivalent'] else 'not shown equivalent'}.",
                  f"- **B3: HAR-X − HAR** = {_ci(b3['ci'])} bps: **{'supported' if b3['ci'][2] < 0 else 'not supported'}**.",
                  f"- **B4: (book − plain) − (HAR-X − HAR)** = {_ci(b4)} bps: **{'supported' if b4[2] < 0 else 'not supported'}**."]
    for s, r in results.items():
        cost, day, best = r["cost"], r["day"], r["best"]
        lines += ["", f"## {s}: January to October 2026 ({r['hours']:,} hours)", "",
                  f"Best classical: {NAMES_4C[best]}. Learned ensembles: plain kept seeds {r['infos']['plain']['kept']} "
                  f"(scale {r['infos']['plain']['scale']:.3f}); book kept seeds {r['infos']['book']['kept']} "
                  f"(scale {r['infos']['book']['scale']:.3f}).", "",
                  "| Strategy | C, urgency 15 | C, urgency 5 | QLIKE |", "|---|---:|---:|---:|"]
        for n in ["twap", "constant", "ewma", "har", "harx", "plain", "book", "oracle"]:
            q = f"{r['qlike'][n].mean():.4f}" if n in r["qlike"] else "—"
            lines.append(f"| {NAMES_4C[n]} | {cost[n][15].mean():.4f} | {cost[n][5].mean():.4f} | {q} |")
        lines += ["", f"- book − plain: {_ci(mean_interval(cost['book'][15] - cost['plain'][15], day))}",
                  f"- book − {best}: {_ci(mean_interval(cost['book'][15] - cost[best][15], day))}",
                  f"- HAR-X − HAR: {_ci(mean_interval(cost['harx'][15] - cost['har'][15], day))}",
                  f"- QLIKE book − plain: {_ci(mean_interval(r['qlike']['book'] - r['qlike']['plain'], day))}"]
    (RESULTS / "stage4c.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (RESULTS / "stage4c_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["market", "strategy", "urgency", "mean_cost", "qlike"])
        for s, r in results.items():
            for n, by_u in r["cost"].items():
                for u, v in by_u.items():
                    writer.writerow([s, n, u, float(v.mean()), float(r["qlike"][n].mean()) if n in r["qlike"] else ""])
    print(f"Wrote {RESULTS / 'stage4c.md'}")


def posthoc():
    """Post-hoc checks added after the test results were seen (not prespecified).

    1. Learned model without book inputs vs the best classical model (a fresh-data replication of Stage 4b's R1).
    2. Drift of the standardized book inputs: mean z-score by period, using inputs only.
    """
    gate_data = json.loads((RESULTS / "stage4c_gate.json").read_text())
    diffs, days = [], []
    lines = ["# Stage 4c post-hoc checks (generated by run_stage4c.py posthoc)", "",
             "Added after the Stage 4c test results were seen; **not prespecified**. Same models, hours and costs as "
             "[stage4c.md](stage4c.md).", "", "## 1. Learned model without book inputs − best classical (urgency 15)", ""]
    drift = ["", "## 2. Book-input drift: mean standardized value by period (scaled on the fitting months)", "",
             "| Market | Feature | Fitting 2023-04..2024-12 | Early stopping 2025H1 | Validation 2025H2 | Test 2026 |",
             "|---|---|---:|---:|---:|---:|"]
    labels = ["log depth ±1%", "imbalance ±1%", "log depth ±5%", "imbalance ±5%", "5-min change in log depth ±1%"]
    for symbol in SYMBOLS_4C:
        market, book = load_futures_market(symbol)
        forecasters, lams, _ = setup(market, book)
        p0 = eligible_hours(market, book, TEST)
        best = gate_data[symbol]["best_classical"]
        plain, _ = ensemble(symbol, "plain", market, book)
        lam = lams[PRIMARY]
        diff = (risk_adjusted_cost(run_planner(plain, market, p0, lam), lam)
                - risk_adjusted_cost(run_planner(forecasters[best], market, p0, lam), lam))
        day = market.minute[p0] // 1440
        diffs.append(diff)
        days.append(day)
        lines.append(f"- {symbol} (vs {best}): {_ci(mean_interval(diff, day))} bps")
        mean, std = book_scaling(market, book)
        z = (book - np.array(mean)) / np.array(std)
        months = np.datetime_as_string((market.minute.astype(np.int64) * 60).astype("datetime64[s]"), unit="M")
        for k, label in enumerate(labels):
            cells = [f"{np.nanmean(z[np.isin(months, period), k]):+.2f}"
                     for period in (LEARN_FIT_4C, LEARN_STOP, VALIDATION, TEST)]
            drift.append(f"| {symbol} | {label} | " + " | ".join(cells) + " |")
    pooled_ci = mean_interval(np.concatenate(diffs), np.concatenate(days))
    lines.append(f"- **Pooled ({sum(len(d) for d in diffs):,} hours): {_ci(pooled_ci)} bps**")
    (RESULTS / "stage4c_posthoc.md").write_text("\n".join(lines + drift) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS / 'stage4c_posthoc.md'}")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "gate":
        gate()
    elif command == "train":
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif command == "test":
        test()
    elif command == "posthoc":
        posthoc()
    else:
        raise SystemExit(__doc__)
