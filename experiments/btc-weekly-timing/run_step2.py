"""Private study, step 2: fit the direct neural forecast and the path model on pre-2021 data (seeds 11/22/33) and
compare their 2021 development decisions with the frozen 12-week trend comparator.

    python run_step2.py   -> results/step2_config.json (written before fitting), step2.md, step2.json,
                             ledger_2021_step2.csv; checkpoints in data/step2_work/ (git-ignored)

Development phase only (to 2021-12-27 01:00 UTC). Nothing is locked; 2022-24 is not read.
"""

import csv
import json

import numpy as np
import torch

from coinbase_data import iso, load
from neural import (CONFIG, Daily, Scaling, build, direct_forecast, origin_rows, parameter_count, path_forecast,
                    split_origins, train)
from run_dev2021 import END, LABEL_CUTOFF, MONDAYS, OUT, SCENARIOS, START, metrics, utc
from weekly import Hourly, Ridge, cash_log_return, features, forecast_policy, training_origins, trend_policy

WORK = OUT.parent / "data" / "step2_work"
BOOT_SEED = 20261130
N_BOOT = 10000
MATERIAL_BPS = 10.0
ARMS = ["cash", "hold", "trend", "ridge", "direct", "path"]


def block_ci(diff, block=8, n=N_BOOT, seed=BOOT_SEED, weeks=None):
    """Mean, 95% and 90% intervals (bps/week) from circular moving blocks; weeks=156 projects to that size."""
    rng = np.random.default_rng(seed)
    w = weeks or len(diff)
    k = int(np.ceil(w / block))
    starts = rng.integers(0, len(diff), size=(n, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % len(diff)
    means = 1e4 * diff[idx].reshape(n, -1)[:, :w].mean(axis=1)
    return [float(1e4 * diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)),
            float(np.percentile(means, 5)), float(np.percentile(means, 95))]


def mix_ledger(w, R, D, cost, r_cash, penalty):
    """Passive BTC/cash mix at weight w, rebalanced weekly; costs on the actual trade from the drifted weight."""
    held, net = 0.0, []
    for r in R:
        trade_cost = np.log(1.0 - cost * abs(w - held))
        gross = np.log(w * np.exp(r) + (1 - w) * np.exp(r_cash))
        net.append(gross + trade_cost)
        held = w * np.exp(r) / (w * np.exp(r) + (1 - w) * np.exp(r_cash)) if w > 0 else 0.0
    net = np.array(net)
    return {"net": net, "score": net - penalty * w * D}


def vol_matched_weight(target_sd, R, D, cost, r_cash, penalty):
    grid = np.round(np.arange(0, 101) / 100.0, 2)
    sds = np.array([mix_ledger(g, R, D, cost, r_cash, penalty)["net"].std(ddof=1) for g in grid])
    return float(grid[int(np.argmin(np.abs(sds - target_sd)))])  # argmin keeps the lower weight on ties


def main():
    times, grid, _ = load("development", START, END, START, END)
    h = Hourly(times, grid)
    daily = Daily(h)
    fit_o, stop_o, stop_start = split_origins(START, LABEL_CUTOFF)
    fit_rows, stop_rows = origin_rows(daily, fit_o), origin_rows(daily, stop_o)
    sc = Scaling(fit_rows)
    mondays = origin_rows(daily, MONDAYS)
    assert len(mondays["R"]) == 51, "a 2021 Monday lacks inputs or marks"

    OUT.mkdir(parents=True, exist_ok=True)
    config = {"recipe": CONFIG, "label_cutoff": iso(LABEL_CUTOFF), "stop_span_start": iso(stop_start),
              "fit_origins": int(len(fit_rows["R"])), "fit_candidates": int(len(fit_o)),
              "stop_origins": int(len(stop_rows["R"])), "stop_candidates": int(len(stop_o)),
              "parameters": {a: parameter_count(build(a, 11)) for a in ("direct", "path")}, "scaling": sc.as_dict(),
              "student_t_df": 5, "history_days": 84, "hidden": 16}
    (OUT / "step2_config.json").write_text(json.dumps(config, indent=1))

    WORK.mkdir(parents=True, exist_ok=True)
    models, infos = {"direct": [], "path": []}, []
    for arm in ("direct", "path"):
        for seed in CONFIG["seeds"]:
            model, info = train(arm, seed, fit_rows, stop_rows, sc)
            torch.save({"state": model.state_dict(), "info": info}, WORK / f"{arm}_{seed}.pt")
            infos.append({k: v for k, v in info.items() if k != "curve"})
            print(json.dumps(infos[-1]), flush=True)
            if not info["finite"]:
                raise SystemExit(f"STOP: {arm} seed {seed} has no finite checkpoint; the arm fails (no replacement)")
            models[arm].append(model)

    fc = {"direct": direct_forecast(models["direct"], mondays, sc), "path": path_forecast(models["path"], mondays, sc)}
    R, D = mondays["R"], mondays["D"]
    marks = np.array([np.exp(np.concatenate([[0.0], np.cumsum(i)])) for i in mondays["inc"]])
    x = np.array([features(h, m) for m in MONDAYS])
    xt, rt, dt, _, _ = training_origins(h, START, LABEL_CUTOFF)
    ridge_er = Ridge().fit(xt, rt).predict(x)
    ridge_ed = np.clip(Ridge().fit(xt, dt).predict(x), 0, 1)

    results = {}
    for name, (cost, rate, penalty) in SCENARIOS.items():
        r_cash = cash_log_return(rate)
        acts = {"cash": np.zeros(51, dtype=int), "hold": np.ones(51, dtype=int), "trend": trend_policy(x[:, 2]),
                "ridge": forecast_policy(ridge_er, ridge_ed, cost, r_cash, penalty),
                "direct": forecast_policy(fc["direct"]["ER"], fc["direct"]["ED"], cost, r_cash, penalty),
                "path": forecast_policy(fc["path"]["ER"], fc["path"]["ED"], cost, r_cash, penalty)}
        results[name] = {"actions": acts, "metrics": {k: metrics(a, R, D, marks, cost, r_cash, penalty) for k, a in acts.items()}}
    primary_name = list(SCENARIOS)[0]
    cost, rate, penalty = SCENARIOS[primary_name]
    r_cash = cash_log_return(rate)
    acts, pm = results[primary_name]["actions"], results[primary_name]["metrics"]

    compare = {}
    for a, b in [("path", "trend"), ("path", "direct"), ("direct", "trend")]:
        diff = pm[a]["_score"] - pm[b]["_score"]
        disagree = np.nonzero(acts[a] != acts[b])[0]
        compare[f"{a} - {b}"] = {
            "disagreements": int(len(disagree)), "dates": [utc(MONDAYS[i]) for i in disagree],
            "score_diff_2021": block_ci(diff), "score_diff_2021_blocks_4_13": [block_ci(diff, 4), block_ci(diff, 13)],
            "net_diff_bps": float(1e4 * (pm[a]["_net"] - pm[b]["_net"]).mean()),
            "projected_156w": {blk: block_ci(diff, blk, weeks=156) for blk in (4, 8, 13)},
            "disagreement_weeks": [{"monday": utc(MONDAYS[i]), "R_pct": 100 * float(R[i]), "D_pct": 100 * float(D[i]),
                                    a: int(acts[a][i]), b: int(acts[b][i]), "score_diff_bps": 1e4 * float(diff[i])}
                                   for i in disagree]}
    exposure = {}
    for arm in ("trend", "direct", "path"):
        a = acts[arm]
        w_exp = float(a.mean())
        w_vol = vol_matched_weight(pm[arm]["_net"].std(ddof=1), R, D, cost, r_cash, penalty)
        mixes = {}
        for label, w in (("exposure-matched", w_exp), ("volatility-matched", w_vol)):
            mx = mix_ledger(w, R, D, cost, r_cash, penalty)
            mixes[label] = {"weight": w, "mix_score_bps": float(1e4 * mx["score"].mean()),
                            "mix_net_bps": float(1e4 * mx["net"].mean()),
                            "policy_minus_mix_net": block_ci(pm[arm]["_net"] - mx["net"]),
                            "policy_minus_mix_score": block_ci(pm[arm]["_score"] - mx["score"]),
                            "mix_annual_vol_pct": float(100 * mx["net"].std(ddof=1) * np.sqrt(52))}
        exposure[arm] = {"long_share": w_exp, "switches": pm[arm]["switches"], "mixes": mixes,
                         "timing_contribution_bps": float(1e4 * np.mean((a - a.mean()) * (R - r_cash)))}

    fit_up, fit_dd = float((fit_rows["R"] > 0).mean()), float((fit_rows["D"] > CONFIG["drawdown_event"]).mean())
    up, dd = (R > 0).astype(float), (D > CONFIG["drawdown_event"]).astype(float)
    diag = {"climatology": {"P_up": fit_up, "P_dd": fit_dd,
                            "rmse_R_bps": float(1e4 * np.sqrt(np.mean((fit_rows["R"].mean() - R) ** 2))),
                            "rmse_D_bps": float(1e4 * np.sqrt(np.mean((fit_rows["D"].mean() - D) ** 2))),
                            "brier_up": float(np.mean((fit_up - up) ** 2)), "brier_dd": float(np.mean((fit_dd - dd) ** 2)),
                            "mean_P_up": fit_up, "mean_P_dd": fit_dd}}
    for arm in ("direct", "path"):
        f = fc[arm]
        diag[arm] = {"rmse_R_bps": float(1e4 * np.sqrt(np.mean((f["ER"] - R) ** 2))),
                     "rmse_D_bps": float(1e4 * np.sqrt(np.mean((f["ED"] - D) ** 2))),
                     "brier_up": float(np.mean((f["P_up"] - up) ** 2)), "brier_dd": float(np.mean((f["P_dd"] - dd) ** 2)),
                     "mean_P_up": float(f["P_up"].mean()), "mean_P_dd": float(f["P_dd"].mean()),
                     "mean_ER_bps": float(1e4 * f["ER"].mean()), "mean_ED_pct": float(100 * f["ED"].mean())}
    rq, dq = fc["path"]["R_q"], fc["path"]["D_q"]
    diag["path"]["coverage"] = {"R_50": float(np.mean((R >= rq[:, 1]) & (R <= rq[:, 2]))),
                                "R_90": float(np.mean((R >= rq[:, 0]) & (R <= rq[:, 3]))),
                                "D_50": float(np.mean((D >= dq[:, 1]) & (D <= dq[:, 2]))),
                                "D_90": float(np.mean((D >= dq[:, 0]) & (D <= dq[:, 3])))}
    observed = {"realized_up_share": float(up.mean()), "realized_dd_share": float(dd.mean())}

    clean = {n: {k: {m: v for m, v in d.items() if not m.startswith("_")} for k, d in r["metrics"].items()}
             for n, r in results.items()}
    summary = {"fits": infos, "config": config, "metrics": clean, "compare": compare, "exposure": exposure,
               "forecast": diag, "observed": observed}
    (OUT / "step2.json").write_text(json.dumps(summary, indent=1))
    with (OUT / "ledger_2021_step2.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["monday_utc", "R", "D"] + [f"{a}_{s}" for a in ARMS for s in ("action", "net", "score")]
                   + ["direct_ER", "direct_ED", "path_ER", "path_ED", "path_P_up", "path_P_dd"])
        for i in range(51):
            row = [utc(MONDAYS[i]), R[i], D[i]]
            for a in ARMS:
                row += [int(acts[a][i]), pm[a]["_net"][i], pm[a]["_score"][i]]
            row += [fc["direct"]["ER"][i], fc["direct"]["ED"][i], fc["path"]["ER"][i], fc["path"]["ED"][i],
                    fc["path"]["P_up"][i], fc["path"]["P_dd"][i]]
            w.writerow(row)
    write_report(summary)


def _ci(c, d=1):
    return f"{c[0]:+.{d}f} [{c[1]:+.{d}f}, {c[2]:+.{d}f}]"


def write_report(s):
    pm = s["metrics"][list(SCENARIOS)[0]]
    lines = ["# Private weekly BTC-or-cash study: step 2 (2021 development decisions)", "",
             "Direct GRU forecast and Student-t path model fitted on pre-2021 data (labels matured before "
             f"{s['config']['label_cutoff']}; early stopping on the last 26 weeks), seeds 11/22/33, three-seed "
             "ensembles. Trend rule frozen as the comparator. 51 development Mondays of 2021; development evidence only. "
             "Nothing locked; 2022-24 not read.", "", "## Fits", ""]
    for f in s["fits"]:
        lines.append(f"- {f['arm']} seed {f['seed']}: {f['parameters']:,} parameters, {f['updates']} updates, "
                     f"stopping loss {f['stop_loss']:.4f}, {f['seconds']:.0f} s, finite {f['finite']}")
    lines += ["", "## 2021 results (25 bps, no interest, penalty 0.10)", "",
              "| Arm | Score (bps/week) | Net return (bps/week) | 2021 return | BTC exposure | Switches | Max drawdown |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        m = pm[a]
        lines.append(f"| {a} | {m['mean_score_bps']:+.1f} | {m['mean_net_bps']:+.1f} | {m['compounded_return_pct']:+.1f}% | "
                     f"{100 * m['exposure']:.0f}% | {m['switches']} | {m['max_drawdown_pct']:.1f}% |")
    lines += ["", "## When the choices differed, and did it help after costs?", ""]
    for key, c in s["compare"].items():
        lines.append(f"- **{key}:** {c['disagreements']} of 51 weeks differ; score difference {_ci(c['score_diff_2021'])} "
                     f"bps/week (8-week blocks; 4-week {_ci(c['score_diff_2021_blocks_4_13'][0])}, 13-week "
                     f"{_ci(c['score_diff_2021_blocks_4_13'][1])}); net-return difference {c['net_diff_bps']:+.1f} bps/week.")
    lines += ["", "Disagreement weeks, path model vs trend (R and D in %, score difference in bps):", "",
              "| Monday | R | D | Path | Trend | Score diff |", "|---|---:|---:|---:|---:|---:|"]
    for wk in s["compare"]["path - trend"]["disagreement_weeks"]:
        lines.append(f"| {wk['monday']} | {wk['R_pct']:+.1f} | {wk['D_pct']:.1f} | {wk['path']} | {wk['trend']} | "
                     f"{wk['score_diff_bps']:+.0f} |")
    lines += ["", "## Timing, or just less Bitcoin?", "",
              "| Policy | Long share | Switches | Timing contribution (bps/week) | Exposure-matched mix: weight, policy - mix net (bps/week) | "
              "Volatility-matched mix: weight, policy - mix net (bps/week) |", "|---|---:|---:|---:|---|---|"]
    for arm, e in s["exposure"].items():
        em, vm = e["mixes"]["exposure-matched"], e["mixes"]["volatility-matched"]
        lines.append(f"| {arm} | {100 * e['long_share']:.0f}% | {e['switches']} | {e['timing_contribution_bps']:+.1f} | "
                     f"{em['weight']:.2f}: {_ci(em['policy_minus_mix_net'])} | {vm['weight']:.2f}: {_ci(vm['policy_minus_mix_net'])} |")
    lines += ["", "## How large an advantage could 156 weeks detect?", "",
              "Projected from the 2021 weekly differences (circular blocks resampled to 156 weeks). The success rule needs the "
              "lower 95% bound above +10 bps/week, so the smallest true advantage it could confirm is about 10 + half-width.", "",
              "| Comparison | Block | 95% half-width (bps/week) | Smallest confirmable advantage (bps/week) | 90% half-width (equivalence needs < 10) |",
              "|---|---:|---:|---:|---:|"]
    for key, c in s["compare"].items():
        for blk, p in c["projected_156w"].items():
            hw, hw90 = (p[2] - p[1]) / 2, (p[4] - p[3]) / 2
            lines.append(f"| {key} | {blk} | {hw:.0f} | {MATERIAL_BPS + hw:.0f} | {hw90:.0f} |")
    d = s["forecast"]
    lines += ["", "## Forecast diagnostics (51 weeks; small sample)", "",
              "| Forecaster | RMSE of E[R] (bps) | RMSE of E[D] (bps) | Brier P(R>0) | Brier P(D>10%) | Mean P(R>0) | Mean P(D>10%) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for k in ("climatology", "direct", "path"):
        f = d[k]
        lines.append(f"| {k} | {f['rmse_R_bps']:.0f} | {f['rmse_D_bps']:.0f} | {f['brier_up']:.3f} | {f['brier_dd']:.3f} | "
                     f"{f['mean_P_up']:.2f} | {f['mean_P_dd']:.2f} |")
    cov = d["path"]["coverage"]
    lines += ["", f"Observed in 2021: R > 0 in {100 * s['observed']['realized_up_share']:.0f}% of weeks; D > 10% in "
              f"{100 * s['observed']['realized_dd_share']:.0f}%. Path-model interval coverage: R 50% {100 * cov['R_50']:.0f}%, "
              f"R 90% {100 * cov['R_90']:.0f}%, D 50% {100 * cov['D_50']:.0f}%, D 90% {100 * cov['D_90']:.0f}%.", "",
              "## Sensitivities (mean score, bps/week; decisions re-run, models not retrained)", "",
              "| Scenario | " + " | ".join(ARMS) + " |", "|---|" + "---:|" * len(ARMS)]
    for n in SCENARIOS:
        lines.append(f"| {n} | " + " | ".join(f"{s['metrics'][n][a]['mean_score_bps']:+.1f}" for a in ARMS) + " |")
    (OUT / "step2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT / 'step2.md'}")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
