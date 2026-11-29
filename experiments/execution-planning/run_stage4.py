"""Stage 4 runner: risk-aware execution with volatility forecasts on real prices.

Prespecified in PLAN.md ("Stage 4 prespecification"). Run from this folder, in order:
    python run_stage4.py gate               Gate V and the best classical model, on validation hours
                                            -> results/stage4_gate.json, results/stage4_gate.csv
    python run_stage4.py train SYMBOL SEED  learned model (seeds 0-4) for markets that passed Gate V
                                            -> results/stage4_work/ (git-ignored)
    python run_stage4.py test               final run on test hours -> results/stage4.md, results/stage4_summary.csv
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from volatility import (EXPOSED, LEARN_FIT, LEARN_STOP, PRIMARY_URGENCY, SYMBOLS, TEST, URGENCIES, VALIDATION,
                        ConstantForecaster, OracleForecaster, _log_floor, classical_setup, day_of, exposed_moves,
                        hour_starts, load_market, mean_interval, ols, ols_predict, qlike_per_hour, risk_adjusted_cost,
                        run_planner)
from vol_world_model import (InputScaling, LearnedVolForecaster, VolWorldModel, fit_scaling, minute_inputs,
                             one_step_variances, train_vol_model)

RESULTS = Path(__file__).parent / "results"
WORK = RESULTS / "stage4_work"
SEEDS = range(5)
GATE_MIN = 0.03
CLASSICAL = ["constant", "ewma", "har"]
NAMES = {"twap": "TWAP", "constant": "Constant-volatility model + planner", "ewma": "Seasonal EWMA model + planner",
         "har": "Seasonal HAR model + planner", "learned": "Learned model + planner",
         "oracle": "Hour-volatility oracle + planner (not achievable)"}


def relative_interval(base, other, day, n_boot=2000, seed=0):
    """1 - mean(other) / mean(base), with a block-bootstrap interval over days."""
    _, idx = np.unique(day, return_inverse=True)
    sb, so = np.bincount(idx, base), np.bincount(idx, other)
    draws = np.random.default_rng(seed).integers(0, len(sb), size=(n_boot, len(sb)))
    boot = 1.0 - so[draws].sum(axis=1) / sb[draws].sum(axis=1)
    return 1.0 - other.mean() / base.mean(), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ---------------------------------------------------------------- Gate V (validation hours)

def gate():
    write_gate(gate_markets(SYMBOLS), "stage4_gate")


def gate_markets(symbols, loader=load_market):
    """Gate V and the best classical model for each market, on validation hours."""
    out = {}
    for symbol in symbols:
        t0 = time.time()
        market = loader(symbol)
        setup = classical_setup(market)
        val = hour_starts(market, VALIDATION)
        day = day_of(market, val)
        lam = setup.lams[PRIMARY_URGENCY]
        forecasters = {**setup.forecasters(), "oracle": OracleForecaster()}
        costs = {name: risk_adjusted_cost(run_planner(f, market, val, lam), lam) for name, f in forecasters.items()}
        costs["twap"] = risk_adjusted_cost(run_planner(ConstantForecaster(1.0), market, val, 0.0), lam)
        improvement = relative_interval(costs["constant"], costs["oracle"], day)
        passed = bool(improvement[0] >= GATE_MIN and improvement[1] > 0)
        best = min(CLASSICAL, key=lambda n: costs[n].mean())
        qlike = {n: float(qlike_per_hour(f, market, val).mean()) for n, f in setup.forecasters().items()}
        out[symbol] = {
            "validation_hours": int(len(val)), "reference_variance": setup.reference_variance,
            "lams": {str(k): v for k, v in setup.lams.items()}, "ewma_half_life": setup.ewma_half_life,
            "ewma_training_qlike": {str(k): v for k, v in setup.ewma_qlike.items()},
            "har_coef": setup.har.coef.tolist(), "har_resid_var": setup.har.resid_var,
            "validation_cost": {n: float(c.mean()) for n, c in costs.items()},
            "oracle_improvement": improvement, "passed": passed, "best_classical": best, "validation_qlike": qlike,
        }
        print(f"{symbol}: oracle improvement {100 * improvement[0]:.1f}% [{100 * improvement[1]:.1f}, "
              f"{100 * improvement[2]:.1f}] -> {'PASS' if passed else 'fail'}; best classical {best}; "
              f"costs " + ", ".join(f"{n} {c.mean():.4f}" for n, c in costs.items()) + f" ({time.time() - t0:.0f}s)",
              flush=True)
    return out


def write_gate(out, stem):
    (RESULTS / f"{stem}.json").write_text(json.dumps(out, indent=1))
    with (RESULTS / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["market", "validation_hours", "lambda_primary", "constant_cost", "oracle_cost", "ewma_cost",
                         "har_cost", "twap_cost", "oracle_improvement", "low", "high", "passed", "best_classical"])
        for symbol, g in out.items():
            c = g["validation_cost"]
            writer.writerow([symbol, g["validation_hours"], g["lams"][str(PRIMARY_URGENCY)], c["constant"], c["oracle"],
                             c["ewma"], c["har"], c["twap"], *g["oracle_improvement"], g["passed"], g["best_classical"]])


# ---------------------------------------------------------------- training

def train(symbol, seed):
    gate_data = json.loads((RESULTS / "stage4_gate.json").read_text())
    if not gate_data[symbol]["passed"]:
        print(f"{symbol} failed Gate V; no learned model trained")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    market = load_market(symbol)
    scaling = fit_scaling(market)
    t0 = time.time()
    model, info = train_vol_model(market, minute_inputs(market, scaling), hour_starts(market, LEARN_FIT),
                                  hour_starts(market, LEARN_STOP), seed)
    info["seconds"] = time.time() - t0
    torch.save({"state": model.state_dict(), "scaling": scaling.__dict__, "info": info}, WORK / f"{symbol}_seed{seed}.pt")
    print(f"{symbol} seed {seed}: {info}", flush=True)


def load_learned(symbol):
    models, infos, scaling = [], [], None
    for seed in SEEDS:
        saved = torch.load(WORK / f"{symbol}_seed{seed}.pt")
        model = VolWorldModel()
        model.load_state_dict(saved["state"])
        model.eval()
        models.append(model)
        infos.append(saved["info"])
        scaling = InputScaling(**saved["scaling"])
    return models, infos, scaling


# ---------------------------------------------------------------- V4 (Lambda-style surprise test)

def v4_design(market, setup, p0, learned_one_step):
    i = p0 - 1
    feats = setup.har_feats[i]
    har_surprise = feats[:, 0] - setup.har.log_forecast(setup.har_feats[i - 60])
    imb15 = np.abs(market.imbalance[p0[:, None] - np.arange(1, 16)]).mean(axis=1)
    recent = market.r[p0[:, None] + np.arange(-15, 0)] ** 2
    learned_surprise = np.log(np.maximum(recent.sum(axis=1), 1e-12) / learned_one_step.sum(axis=1))
    u = setup.u[p0[:, None] + np.arange(EXPOSED)]
    target = _log_floor(u.mean(axis=1), 1e-6 * float(np.nanmean(setup.u)))
    designs = {"a": feats, "b": np.column_stack([feats, har_surprise, imb15]),
               "c": np.column_stack([feats, har_surprise, imb15, learned_surprise])}
    return designs, target


def v4(market, setup, models, inputs, val, test_p0):
    def surprise_inputs(p0):
        return np.mean([one_step_variances(m, inputs, market, p0) for m in models], axis=0)

    val_x, val_y = v4_design(market, setup, val, surprise_inputs(val))
    test_x, _ = v4_design(market, setup, test_p0, surprise_inputs(test_p0))
    shape = setup.profile[market.minute_of_day[test_p0[:, None] + np.arange(EXPOSED)]].sum(axis=1)
    realized = (exposed_moves(market, test_p0) ** 2).sum(axis=1)
    losses = {}
    for key in "abc":
        coef, resid_var = ols(val_x[key], val_y)
        forecast = np.exp(ols_predict(coef, test_x[key]) + 0.5 * resid_var) * shape
        ratio = np.maximum(realized, 1e-12) / forecast
        losses[key] = ratio - np.log(ratio) - 1.0
    return losses


# ---------------------------------------------------------------- final run (test hours)

def test():
    start = time.time()
    gate_data = json.loads((RESULTS / "stage4_gate.json").read_text())
    report = {}
    for symbol in SYMBOLS:
        g = gate_data[symbol]
        if not g["passed"]:
            report[symbol] = {"skipped": True}
            continue
        market = load_market(symbol)
        setup = classical_setup(market)
        test_p0 = hour_starts(market, TEST)
        day = day_of(market, test_p0)
        models, infos, scaling = load_learned(symbol)
        inputs = minute_inputs(market, scaling)
        lams = setup.lams

        runs = {name: {u: run_planner(f, market, test_p0, lam) for u, lam in lams.items()}
                for name, f in {**setup.forecasters(), "oracle": OracleForecaster()}.items()}
        twap = run_planner(ConstantForecaster(1.0), market, test_p0, 0.0)
        runs["twap"] = {u: twap for u in lams}
        per_seed = [{u: run_planner(LearnedVolForecaster(m, inputs), market, test_p0, lam) for u, lam in lams.items()}
                    for m in models]
        runs["learned"] = {u: {k: np.mean([s[u][k] for s in per_seed], axis=0) for k in ("impact", "risk", "move")}
                           for u in lams}
        cost = {name: {u: risk_adjusted_cost(runs[name][u], lams[u]) for u in lams} for name in runs}
        seed_cost = [risk_adjusted_cost(s[PRIMARY_URGENCY], lams[PRIMARY_URGENCY]) for s in per_seed]

        best = g["best_classical"]
        primary = PRIMARY_URGENCY
        diff = cost["learned"][primary] - cost[best][primary]
        v2 = mean_interval(diff, day)
        v2_bonferroni = mean_interval(diff, day, level=0.975)
        v3 = mean_interval(cost[best][primary] - cost["constant"][primary], day)
        qlike = {n: qlike_per_hour(f, market, test_p0) for n, f in setup.forecasters().items()}
        qlike["learned"] = np.mean([qlike_per_hour(LearnedVolForecaster(m, inputs), market, test_p0) for m in models], axis=0)
        v1 = mean_interval(qlike["learned"] - qlike[best], day)
        v4_losses = v4(market, setup, models, inputs, hour_starts(market, VALIDATION), test_p0)

        level = (exposed_moves(market, test_p0) ** 2).mean(axis=1)
        busy = level > np.median(level)
        hour = (market.minute[test_p0] // 60) % 24
        blocks = {f"{h:02d}-{h + 6:02d} UTC": (hour >= h) & (hour < h + 6) for h in (0, 6, 12, 18)}
        groups = {"calm hours": ~busy, "busy hours": busy, **blocks}
        report[symbol] = {
            "skipped": False, "test_hours": int(len(test_p0)), "lams": lams, "best": best,
            "mean_cost": {n: {u: float(cost[n][u].mean()) for u in lams} for n in cost},
            "comparisons": {
                "learned_minus_best": v2, "learned_minus_best_bonferroni": v2_bonferroni,
                "best_minus_constant": v3,
                **{f"learned_minus_{n}": mean_interval(cost["learned"][primary] - cost[n][primary], day)
                   for n in ["constant", "ewma", "har", "twap"]},
                "oracle_minus_constant": mean_interval(cost["oracle"][primary] - cost["constant"][primary], day),
                "learned_minus_best_secondary": {u: mean_interval(cost["learned"][u] - cost[best][u], day)
                                                 for u in lams if u != primary},
            },
            "seed_costs": [float(c.mean()) for c in seed_cost],
            "qlike": {n: float(q.mean()) for n, q in qlike.items()}, "v1": v1,
            "v4": {k: float(v.mean()) for k, v in v4_losses.items()},
            "v4_c_minus_b": mean_interval(v4_losses["c"] - v4_losses["b"], day),
            "v4_b_minus_a": mean_interval(v4_losses["b"] - v4_losses["a"], day),
            "groups": {gname: {"hours": int(mask.sum()),
                               "learned_minus_best": float(diff[mask].mean()),
                               "best_minus_constant": float((cost[best][primary] - cost["constant"][primary])[mask].mean())}
                       for gname, mask in groups.items()},
            "mean_is": {n: float((runs[n][primary]["impact"] + runs[n][primary]["move"]).mean()) for n in runs},
            "mean_variance": {n: float((lambda x: x.mean() + lams[primary] * x.var())(
                runs[n][primary]["impact"] + runs[n][primary]["move"])) for n in runs},
            "training": infos,
        }
        print(f"{symbol}: V2 learned - {best} = {v2[0]:+.4f} [{v2[1]:+.4f}, {v2[2]:+.4f}] ({time.time() - start:.0f}s)",
              flush=True)
    write_report(gate_data, report, time.time() - start)


# ---------------------------------------------------------------- report

def _ci(x, digits=4):
    return f"{x[0]:+.{digits}f} [{x[1]:+.{digits}f}, {x[2]:+.{digits}f}]"


def write_report(gate_data, report, elapsed):
    lines = ["# Stage 4 results (generated by run_stage4.py)", "",
             "Prespecified in [PLAN.md](../PLAN.md#stage-4-prespecification). Risk-adjusted cost C = impact + λ × Σ q²ΔS², "
             "in bps of the order's value, per hour; lower is better. Intervals are 95% block-bootstrap intervals over days. "
             f"Runtime of the test step {elapsed:.0f} s.", "",
             "## Gate V and model choice (validation hours, July to December 2025)", "",
             "| Market | Hours | λ (urgency 15 / 5 / 30 min) | Constant | Seasonal EWMA | Seasonal HAR | Oracle | TWAP | "
             "Oracle improvement over constant | Gate V | Best classical | EWMA half-life |",
             "|---|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|"]
    for symbol, g in gate_data.items():
        c = g["validation_cost"]
        lam = " / ".join(f"{g['lams'][str(u)]:.5f}" for u in URGENCIES)
        imp = g["oracle_improvement"]
        lines.append(f"| {symbol} | {g['validation_hours']:,} | {lam} | {c['constant']:.4f} | {c['ewma']:.4f} | "
                     f"{c['har']:.4f} | {c['oracle']:.4f} | {c['twap']:.4f} | {100 * imp[0]:.1f}% "
                     f"[{100 * imp[1]:.1f}, {100 * imp[2]:.1f}] | {'**pass**' if g['passed'] else 'fail'} | "
                     f"{g['best_classical']} | {g['ewma_half_life']:g} min |")
    for symbol, r in report.items():
        lines += ["", f"## {symbol}: test hours (January to October 2026)", ""]
        if r["skipped"]:
            lines.append("Failed Gate V; no learned models were trained or tested.")
            continue
        lines += [f"{r['test_hours']:,} test hours. Best classical model (chosen on validation): **{NAMES[r['best']]}**.", "",
                  "| Strategy | C, urgency 15 min (primary) | C, 5 min | C, 30 min (λ = 0) | QLIKE |", "|---|---:|---:|---:|---:|"]
        for n in ["twap", "constant", "ewma", "har", "learned", "oracle"]:
            q = f"{r['qlike'][n]:.4f}" if n in r["qlike"] else "—"
            m = r["mean_cost"][n]
            lines.append(f"| {NAMES[n]} | {m[15]:.4f} | {m[5]:.4f} | {m[30]:.4f} | {q} |")
        cmp_ = r["comparisons"]
        verdict = "supported" if cmp_["learned_minus_best"][2] < 0 else "not supported"
        lines += ["", "**Hypotheses** (paired differences in C at the primary urgency, bps; negative = first is cheaper):", "",
                  f"- **V2 (primary): learned − best classical ({r['best']})** = {_ci(cmp_['learned_minus_best'])}; "
                  f"Bonferroni 97.5%: [{cmp_['learned_minus_best_bonferroni'][1]:+.4f}, "
                  f"{cmp_['learned_minus_best_bonferroni'][2]:+.4f}]. **{verdict}**"
                  + (", survives the correction." if cmp_["learned_minus_best_bonferroni"][2] < 0 else "."),
                  f"- **V1: learned − best classical QLIKE** = {_ci(r['v1'])} "
                  f"({'supported' if r['v1'][2] < 0 else 'not supported'}).",
                  f"- **V3: best classical − constant** = {_ci(cmp_['best_minus_constant'])} "
                  f"({'supported' if cmp_['best_minus_constant'][2] < 0 else 'not supported'}).",
                  f"- **V4: QLIKE of HAR + classical extras + learned surprise (c) − HAR + classical extras (b)** = "
                  f"{_ci(r['v4_c_minus_b'])} ({'supported' if r['v4_c_minus_b'][2] < 0 else 'not supported'}). "
                  f"For reference, (b) − HAR alone (a) = {_ci(r['v4_b_minus_a'])}. Mean QLIKE: (a) {r['v4']['a']:.4f}, "
                  f"(b) {r['v4']['b']:.4f}, (c) {r['v4']['c']:.4f}.", "",
                  "**Other comparisons at the primary urgency** (bps):", ""]
        for n in ["constant", "ewma", "har", "twap"]:
            lines.append(f"- learned − {n}: {_ci(cmp_['learned_minus_' + n])}")
        lines.append(f"- oracle − constant: {_ci(cmp_['oracle_minus_constant'])}")
        lines.append(f"- learned − best classical at 5 minutes: {_ci(cmp_['learned_minus_best_secondary'][5])}; at 30 minutes "
                     f"(λ = 0, every planner equals TWAP): {_ci(cmp_['learned_minus_best_secondary'][30])}")
        lines.append(f"- learned model by seed (C at primary urgency): "
                     + ", ".join(f"{c:.4f}" for c in r["seed_costs"]))
        lines += ["", "**Exploratory: by group** (mean difference in C, bps):", "",
                  "| Group | Hours | Learned − best classical | Best classical − constant |", "|---|---:|---:|---:|"]
        for gname, gv in r["groups"].items():
            lines.append(f"| {gname} | {gv['hours']:,} | {gv['learned_minus_best']:+.4f} | {gv['best_minus_constant']:+.4f} |")
        lines += ["", "**Mean implementation shortfall and the across-hour mean-variance objective** (primary urgency, bps):", "",
                  "| Strategy | Mean IS | Mean IS + λ × variance of IS |", "|---|---:|---:|"]
        for n in ["twap", "constant", "ewma", "har", "learned", "oracle"]:
            lines.append(f"| {NAMES[n]} | {r['mean_is'][n]:+.4f} | {r['mean_variance'][n]:.4f} |")
        steps = [i["steps"] for i in r["training"]]
        secs = [i.get("seconds", float("nan")) for i in r["training"]]
        lines += ["", f"Learned model: {r['training'][0]['parameters']:,} parameters; training steps {min(steps)}–{max(steps)}; "
                  f"{min(secs):.0f}–{max(secs):.0f} s per seed."]
    (RESULTS / "stage4.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (RESULTS / "stage4_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["market", "strategy", "urgency", "mean_cost", "qlike"])
        for symbol, r in report.items():
            if r["skipped"]:
                continue
            for n, by_u in r["mean_cost"].items():
                for u, v in by_u.items():
                    writer.writerow([symbol, n, u, v, r["qlike"].get(n, "")])
    print(f"Wrote {RESULTS / 'stage4.md'}")


# ---------------------------------------------------------------- diagnostic (added after the test results)

def diagnose():
    """Exploratory, added after the test results: per-seed decision cost, QLIKE and forecast bias of the learned
    model vs the seasonal HAR, on validation and test hours. Bias = mean log(realized / forecast) of the whole
    hour's variance at decision time 0 (positive = forecasts too low)."""
    lines = ["# Stage 4 diagnostic (generated by run_stage4.py diagnose; added after the test results)", "",
             "Exploratory. C = risk-adjusted cost at the primary urgency (bps). Bias = mean log(realized / forecast) of the "
             "hour's total variance at decision time 0; positive means the forecasts were too low.", ""]
    for symbol in SYMBOLS:
        market = load_market(symbol)
        setup = classical_setup(market)
        models, _, scaling = load_learned(symbol)
        inputs = minute_inputs(market, scaling)
        lam = setup.lams[PRIMARY_URGENCY]
        lines += [f"## {symbol}", "", "| Model | Validation C | Validation QLIKE | Validation bias | Test C | Test QLIKE | Test bias |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        rows = {"Seasonal HAR": setup.forecasters()["har"],
                **{f"Learned, seed {s}": LearnedVolForecaster(m, inputs) for s, m in zip(SEEDS, models)}}
        for name, f in rows.items():
            cells = []
            for months in (VALIDATION, TEST):
                p0 = hour_starts(market, months)
                c = risk_adjusted_cost(run_planner(f, market, p0, lam), lam).mean()
                q = qlike_per_hour(f, market, p0).mean()
                f.prepare(market, p0)
                realized = (exposed_moves(market, p0) ** 2).sum(axis=1)
                bias = np.mean(np.log(np.maximum(realized, 1e-12) / f.forecast(0).sum(axis=1)))
                cells += [f"{c:.4f}", f"{q:.4f}", f"{bias:+.3f}"]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
            print(symbol, name, cells, flush=True)
        lines.append("")
    (RESULTS / "stage4_diagnostic.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS / 'stage4_diagnostic.md'}")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "gate":
        gate()
    elif command == "train":
        train(sys.argv[2], int(sys.argv[3]))
    elif command == "test":
        test()
    elif command == "diagnose":
        diagnose()
    else:
        raise SystemExit(__doc__)
