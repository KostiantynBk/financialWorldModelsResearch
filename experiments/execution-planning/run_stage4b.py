"""Stage 4b runner: a more reliable learned volatility model, re-tested on fresh data.

Prespecified in PLAN.md ("Stage 4b prespecification"). Run from this folder, in order:
    python run_stage4b.py gate               Gate V for the new markets (SOLUSDT, XRPUSDT, BNBUSDT), validation hours
                                             -> results/stage4b_gate.json, results/stage4b_gate.csv
    python run_stage4b.py train SYMBOL SEED  learned model v2, seeds 0-5, for new markets that passed Gate V and for
                                             BTCUSDT and ETHUSDT -> results/stage4b_work/ (git-ignored)
    python run_stage4b.py test               final run: new markets on January-October 2026, BTCUSDT and ETHUSDT on
                                             1-28 November 2026 -> results/stage4b.md, results/stage4b_summary.csv
"""

import csv
import json
import sys
import time

import numpy as np
import torch

from run_stage4 import NAMES, RESULTS, gate_markets, write_gate
from volatility import (LEARN_FIT, LEARN_STOP, TEST, ConstantForecaster, OracleForecaster, classical_setup, day_of,
                        hour_starts, load_market, mean_interval, qlike_per_hour, risk_adjusted_cost, run_planner)
from vol_world_model import (EnsembleVolForecaster, InputScaling, LearnedVolForecaster, VolWorldModel, fit_scaling,
                             level_scale, minute_inputs, train_vol_model)

NEW = ["SOLUSDT", "XRPUSDT", "BNBUSDT"]
OLD = ["BTCUSDT", "ETHUSDT"]
NOVEMBER = ["2026-11"]
NOVEMBER_DAYS = [f"2026-11-{d:02d}" for d in range(1, 29)]
SEEDS = range(6)
KEEP = 3
CLIP = 1.0
DIVERGED = 1.5
URGENCIES_4B = [15, 5]
PRIMARY = 15
EQUIVALENCE = 0.02
WORK = RESULTS / "stage4b_work"
NAMES_4B = {**NAMES, "learned_v2": "Learned model v2 + planner (3-seed ensemble, calibrated)",
            "ablation": "Learned model, all 6 seeds, uncalibrated + planner (ablation)"}


def market_for(symbol):
    return load_market(symbol, NOVEMBER_DAYS if symbol in OLD else ())


def gate():
    write_gate(gate_markets(NEW, market_for), "stage4b_gate")


def eligible(symbol) -> bool:
    if symbol in OLD:
        return True  # passed Gate V in Stage 4
    return json.loads((RESULTS / "stage4b_gate.json").read_text())[symbol]["passed"]


def train(symbol, seed):
    if not eligible(symbol):
        print(f"{symbol} failed Gate V; no learned model trained")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    market = market_for(symbol)
    scaling = fit_scaling(market)
    t0 = time.time()
    model, info = train_vol_model(market, minute_inputs(market, scaling), hour_starts(market, LEARN_FIT),
                                  hour_starts(market, LEARN_STOP), seed, clip_norm=CLIP)
    info["seconds"] = time.time() - t0
    torch.save({"state": model.state_dict(), "scaling": scaling.__dict__, "info": info}, WORK / f"{symbol}_seed{seed}.pt")
    print(f"{symbol} seed {seed}: {info}", flush=True)


def learned_v2(symbol, market):
    """The prespecified ensemble (3 best early-stopping losses, calibrated on the early-stopping period) and the ablation."""
    saved = [torch.load(WORK / f"{symbol}_seed{s}.pt") for s in SEEDS]
    inputs = minute_inputs(market, InputScaling(**saved[0]["scaling"]))
    members = []
    for s in saved:
        model = VolWorldModel()
        model.load_state_dict(s["state"])
        model.eval()
        members.append(LearnedVolForecaster(model, inputs))
    losses = np.array([s["info"]["stop_nll"] for s in saved])
    keep = np.argsort(losses)[:KEEP]
    scale = level_scale(EnsembleVolForecaster([members[k] for k in keep]), market, hour_starts(market, LEARN_STOP))
    info = {"stop_nll": losses.tolist(), "kept": keep.tolist(), "scale": scale,
            "diverged": int((losses > DIVERGED * np.median(losses)).sum()),
            "steps": [s["info"]["steps"] for s in saved], "seconds": [s["info"]["seconds"] for s in saved],
            "parameters": saved[0]["info"]["parameters"]}
    return EnsembleVolForecaster([members[k] for k in keep], scale), EnsembleVolForecaster(members, 1.0), info


def evaluate_market(symbol, months, best):
    t0 = time.time()
    market = market_for(symbol)
    setup = classical_setup(market)
    p0 = hour_starts(market, months)
    v2, ablation, info = learned_v2(symbol, market)
    lams = {u: setup.lams[u] for u in URGENCIES_4B}
    forecasters = {**setup.forecasters(), "oracle": OracleForecaster(), "learned_v2": v2, "ablation": ablation}
    cost = {name: {u: risk_adjusted_cost(run_planner(f, market, p0, lam), lam) for u, lam in lams.items()}
            for name, f in forecasters.items()}
    twap = run_planner(ConstantForecaster(1.0), market, p0, 0.0)
    cost["twap"] = {u: risk_adjusted_cost(twap, lam) for u, lam in lams.items()}
    qlike = {name: qlike_per_hour(f, market, p0) for name, f in forecasters.items() if name != "oracle"}
    print(f"{symbol}: {len(p0)} hours, v2 - {best} = {(cost['learned_v2'][PRIMARY] - cost[best][PRIMARY]).mean():+.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return {"day": day_of(market, p0), "cost": cost, "qlike": qlike, "best": best, "info": info, "hours": int(len(p0)),
            "lams": lams}


def pool(results):
    diff = np.concatenate([r["cost"]["learned_v2"][PRIMARY] - r["cost"][r["best"]][PRIMARY] for r in results])
    best = np.concatenate([r["cost"][r["best"]][PRIMARY] for r in results])
    ablation = np.concatenate([r["cost"]["learned_v2"][PRIMARY] - r["cost"]["ablation"][PRIMARY] for r in results])
    day = np.concatenate([r["day"] for r in results])
    r1 = mean_interval(diff, day, 0.95)
    r2 = mean_interval(diff, day, 0.90)
    margin = EQUIVALENCE * float(best.mean())
    return {"r1": r1, "r2": r2, "margin": margin, "equivalent": bool(-margin < r2[1] and r2[2] < margin),
            "ablation": mean_interval(ablation, day, 0.95), "best_mean": float(best.mean()), "hours": int(len(diff))}


def test():
    gate4b = json.loads((RESULTS / "stage4b_gate.json").read_text())
    gate4 = json.loads((RESULTS / "stage4_gate.json").read_text())
    results = {}
    for symbol in NEW:
        if gate4b[symbol]["passed"]:
            results[symbol] = evaluate_market(symbol, TEST, gate4b[symbol]["best_classical"])
    for symbol in OLD:
        results[symbol] = evaluate_market(symbol, NOVEMBER, gate4[symbol]["best_classical"])
    primary = [results[s] for s in NEW if s in results]
    pooled = {"primary": pool(primary) if primary else None, "november": pool([results[s] for s in OLD])}
    write_report(gate4b, results, pooled)


def _ci(x, digits=4):
    return f"{x[0]:+.{digits}f} [{x[1]:+.{digits}f}, {x[2]:+.{digits}f}]"


def write_report(gate4b, results, pooled):
    lines = ["# Stage 4b results (generated by run_stage4b.py)", "",
             "Prespecified in [PLAN.md](../PLAN.md#stage-4b-prespecification). Risk-adjusted cost C in bps per hour, lower is "
             "better. Intervals are block-bootstrap intervals over calendar days (pooled blocks contain all markets' hours "
             "of that day).", "",
             "## Gate V for the new markets (validation hours, July to December 2025)", "",
             "| Market | Hours | Constant | Seasonal EWMA | Seasonal HAR | Oracle | Oracle improvement over constant | Gate V | "
             "Best classical |", "|---|---:|---:|---:|---:|---:|---|---|---|"]
    for symbol, g in gate4b.items():
        c, imp = g["validation_cost"], g["oracle_improvement"]
        lines.append(f"| {symbol} | {g['validation_hours']:,} | {c['constant']:.4f} | {c['ewma']:.4f} | {c['har']:.4f} | "
                     f"{c['oracle']:.4f} | {100 * imp[0]:.1f}% [{100 * imp[1]:.1f}, {100 * imp[2]:.1f}] | "
                     f"{'**pass**' if g['passed'] else 'fail'} | {g['best_classical']} |")
    p = pooled["primary"]
    lines += ["", "## Hypotheses", ""]
    if p:
        lines += [f"- **R1 (primary): learned v2 − best classical, pooled over {', '.join(s for s in NEW if s in results)}** "
                  f"({p['hours']:,} test hours) = {_ci(p['r1'])} bps: **{'supported' if p['r1'][2] < 0 else 'not supported'}**.",
                  f"- **R2 (equivalence):** 90% interval [{p['r2'][1]:+.4f}, {p['r2'][2]:+.4f}] vs margin ±{p['margin']:.4f} "
                  f"(2% of the best classical model's mean cost {p['best_mean']:.4f}): "
                  f"**{'equivalent' if p['equivalent'] else 'not shown equivalent'}**.",
                  f"- **R4: v2 ensemble − all-seed ablation**, pooled = {_ci(p['ablation'])} bps."]
    n = pooled["november"]
    lines += [f"- **R3: BTCUSDT and ETHUSDT, November 2026** (pooled, {n['hours']:,} hours, underpowered by design): "
              f"learned v2 − HAR = {_ci(n['r1'])} bps; 90% interval [{n['r2'][1]:+.4f}, {n['r2'][2]:+.4f}] vs margin "
              f"±{n['margin']:.4f}; v2 − ablation = {_ci(n['ablation'])}."]
    for symbol, r in results.items():
        day, cost, best = r["day"], r["cost"], r["best"]
        info = r["info"]
        period = "January to October 2026" if symbol in NEW else "1 to 28 November 2026"
        lines += ["", f"## {symbol}: {period} ({r['hours']:,} hours)", "",
                  f"Best classical (chosen on validation): {NAMES[best]}. Learned v2: kept seeds {info['kept']} "
                  f"(early-stopping losses {', '.join(f'{x:.3f}' for x in info['stop_nll'])}); level-calibration scale "
                  f"{info['scale']:.3f}; diverged seeds (loss > 1.5 × median): {info['diverged']} of {len(info['stop_nll'])}.", "",
                  "| Strategy | C, urgency 15 (primary) | C, urgency 5 | QLIKE |", "|---|---:|---:|---:|"]
        for name in ["twap", "constant", "ewma", "har", "learned_v2", "ablation", "oracle"]:
            q = f"{r['qlike'][name].mean():.4f}" if name in r["qlike"] else "—"
            lines.append(f"| {NAMES_4B[name]} | {cost[name][15].mean():.4f} | {cost[name][5].mean():.4f} | {q} |")
        lines += ["", f"- learned v2 − {best}: urgency 15 {_ci(mean_interval(cost['learned_v2'][15] - cost[best][15], day))}; "
                  f"urgency 5 {_ci(mean_interval(cost['learned_v2'][5] - cost[best][5], day))}",
                  f"- learned v2 − ablation (urgency 15): {_ci(mean_interval(cost['learned_v2'][15] - cost['ablation'][15], day))}",
                  f"- QLIKE, learned v2 − {best}: {_ci(mean_interval(r['qlike']['learned_v2'] - r['qlike'][best], day))}"]
    (RESULTS / "stage4b.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (RESULTS / "stage4b_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["market", "strategy", "urgency", "mean_cost", "qlike"])
        for symbol, r in results.items():
            for name, by_u in r["cost"].items():
                for u, v in by_u.items():
                    writer.writerow([symbol, name, u, float(v.mean()),
                                     float(r["qlike"][name].mean()) if name in r["qlike"] else ""])
    print(f"Wrote {RESULTS / 'stage4b.md'}")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "gate":
        gate()
    elif command == "train":
        train(sys.argv[2], int(sys.argv[3]))
    elif command == "test":
        test()
    else:
        raise SystemExit(__doc__)
