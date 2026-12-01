"""Private study, first deliverable: replay the simple rules on the 51 development weeks of 2021.

    python run_dev2021.py      -> results/dev2021.md, dev2021.json, ledger_2021.csv

Development phase only (bucket starts 2016-01-01 00:00 to 2021-12-27 01:00 UTC). No 2022-24 data is read.
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from coinbase_data import PHASES, clean, _get, iso, load, ts
from weekly import (DAY, FEATURES, HOUR, Hourly, Ridge, cash_log_return, features, forecast_policy, hindsight, ledger,
                    targets, training_origins, trend_policy, week_marks)

HERE = Path(__file__).parent
OUT = HERE / "results"
START, END = PHASES["development"]
MONDAYS = [ts("2021-01-04T00:00") + 7 * DAY * k for k in range(51)]
LABEL_CUTOFF = ts("2020-12-25T00:00")  # labels must mature before this for the 2021 vintage
ARMS = ["cash", "hold", "trend", "ridge"]  # listed order breaks exact ties (cash first)
GATE_BPS = 10.0
SCENARIOS = {"primary (25 bps, no interest, penalty 0.10)": (0.0025, 0.0, 0.10),
             "cost 10 bps": (0.0010, 0.0, 0.10), "cost 50 bps": (0.0050, 0.0, 0.10), "cost 100 bps": (0.0100, 0.0, 0.10),
             "cash at 4% a year": (0.0025, 0.04, 0.10), "penalty 0": (0.0025, 0.0, 0.0), "penalty 0.25": (0.0025, 0.0, 0.25)}


def utc(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d")


def audit(times, grid, manifest):
    missing = ~np.isfinite(grid["open"])
    years = np.array([datetime.fromtimestamp(int(t), tz=timezone.utc).year for t in times])
    ok = ~missing
    bad_range = ok & ((grid["open"] < grid["low"]) | (grid["open"] > grid["high"]) |
                      (grid["close"] < grid["low"]) | (grid["close"] > grid["high"]) | (grid["low"] <= 0))
    big = np.nanmax(np.abs(np.diff(np.log(grid["close"]))))
    run, longest = 0, 0
    for m in missing:
        run = run + 1 if m else 0
        longest = max(longest, run)
    return {"buckets": manifest["buckets"], "expected": manifest["expected_buckets"], "missing": int(missing.sum()),
            "missing_by_year": {int(y): int(missing[years == y].sum()) for y in range(2016, 2022)},
            "longest_gap_hours": int(longest), "ohlc_violations": int(bad_range.sum()),
            "zero_volume_buckets": int((ok & (grid["volume"] <= 0)).sum()),
            "largest_hourly_move_pct": float(100 * (np.exp(big) - 1)), "csv_sha256": manifest["csv_sha256"],
            "requests": len(manifest["requests"]),
            "retrieved": [manifest["requests"][0]["retrieved_utc"], manifest["requests"][-1]["retrieved_utc"]]}


def recheck(t):
    """Re-request one missing mark bucket from the same source (development range only)."""
    if not (START <= t <= END):
        return False
    return bool(clean(json.loads(_get(t, t)), t, t))


def wealth_path(actions, net, cost_terms, marks, r_cash):
    """Daily-marked log wealth (start of each week plus its seven daily marks)."""
    path, w = [0.0], 0.0
    for a, n, c, m in zip(actions, net, cost_terms, marks):
        daily = np.log(m / m[0]) if a else np.arange(8) / 7.0 * r_cash
        path += list(w + c + daily[1:])
        w += n
    return np.array(path)


def metrics(actions, R, D, marks, cost, r_cash, penalty):
    out = ledger(actions, R, D, cost, r_cash, penalty)
    path = wealth_path(actions, out["net"], out["cost"], marks, r_cash)
    final = out["net"].sum()
    return {"mean_score_bps": 1e4 * out["score"].mean(), "mean_net_bps": 1e4 * out["net"].mean(),
            "compounded_return_pct": 100 * (np.exp(final) - 1),
            "compounded_after_liquidation_pct": 100 * (np.exp(final + (np.log(1 - cost) if actions[-1] else 0)) - 1),
            "exposure": out["exposure"], "switches": out["switches"], "cost_drag_bps": 1e4 * out["cost"].mean(),
            "annual_vol_pct": 100 * out["net"].std(ddof=1) * np.sqrt(52),
            "max_drawdown_pct": 100 * float(np.max(1 - np.exp(path - np.maximum.accumulate(path)))),
            "worst_week_pct": 100 * (np.exp(out["net"].min()) - 1), "_score": out["score"], "_net": out["net"]}


def block_halfwidth(diff, weeks=156, block=8, n=10000, seed=20261130):
    """Rough 95% half-width of a 156-week mean, from 8-week circular blocks of a 51-week difference series."""
    rng = np.random.default_rng(seed)
    k = int(np.ceil(weeks / block))
    starts = rng.integers(0, len(diff), size=(n, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % len(diff)
    means = diff[idx].reshape(n, -1)[:, :weeks].mean(axis=1)
    return float(1e4 * 1.96 * means.std())


def main():
    times, grid, manifest = load("development", START, END, START, END)
    h = Hourly(times, grid)
    data = audit(times, grid, manifest)
    marks = np.array([week_marks(h, m) for m in MONDAYS])
    missing_marks = [iso(m + HOUR + k * DAY) for i, m in enumerate(MONDAYS) for k in range(8) if not np.isfinite(marks[i, k])]
    rechecked = {t: recheck(ts(t[:16])) for t in missing_marks}
    x = np.array([features(h, m) for m in MONDAYS])
    missing_features = [utc(m) for m, row in zip(MONDAYS, x) if not np.isfinite(row).all()]
    if missing_marks:
        raise SystemExit(f"STOP: missing 2021 marks {missing_marks}; recheck {rechecked}")
    R, D = np.array([targets(m)[0] for m in marks]), np.array([targets(m)[1] for m in marks])

    xt, rt, dt, n_origins, dropped = training_origins(h, START, LABEL_CUTOFF)
    ridge_r, ridge_d = Ridge(1.0).fit(xt, rt), Ridge(1.0).fit(xt, dt)
    er, ed = ridge_r.predict(x), np.clip(ridge_d.predict(x), 0.0, 1.0)

    results = {}
    for name, (cost, rate, penalty) in SCENARIOS.items():
        r_cash = cash_log_return(rate)
        actions = {"cash": np.zeros(51, dtype=int), "hold": np.ones(51, dtype=int), "trend": trend_policy(x[:, 2]),
                   "ridge": forecast_policy(er, ed, cost, r_cash, penalty)}
        actions["hindsight"] = hindsight(R, D, cost, r_cash, penalty)
        results[name] = {"actions": actions,
                         "metrics": {k: metrics(a, R, D, marks, cost, r_cash, penalty) for k, a in actions.items()}}
    primary = results[list(SCENARIOS)[0]]
    scores = {k: primary["metrics"][k]["mean_score_bps"] for k in ARMS}
    bar = max(ARMS, key=lambda k: (scores[k], -ARMS.index(k)))
    gap = {name: r["metrics"]["hindsight"]["mean_score_bps"] - r["metrics"][bar]["mean_score_bps"]
           for name, r in results.items()}
    gate = bool(gap[list(SCENARIOS)[0]] >= GATE_BPS)
    pm = primary["metrics"]
    precision = {k: block_halfwidth(pm[k]["_score"] - pm[bar]["_score"]) for k in ARMS if k != bar}
    weekly_sd = float(1e4 * R.std(ddof=1))
    precision_generic = {f"{int(100 * s)}% of weeks differ": float(1.96 * weekly_sd * np.sqrt(s) / np.sqrt(156))
                         for s in (0.2, 0.4)}

    OUT.mkdir(parents=True, exist_ok=True)
    clean_metrics = {n: {k: {m: v for m, v in d.items() if not m.startswith("_")} for k, d in r["metrics"].items()}
                     for n, r in results.items()}
    summary = {"data": data, "missing_2021_marks": missing_marks, "missing_2021_features": missing_features,
               "ridge": {"origins": n_origins, "dropped": dropped, "used": int(len(xt)), "label_cutoff": iso(LABEL_CUTOFF),
                         "features": FEATURES, "coef_R": ridge_r.coef.tolist(), "intercept_R": ridge_r.intercept,
                         "coef_D": ridge_d.coef.tolist(), "intercept_D": ridge_d.intercept},
               "comparator": bar, "hindsight_gap_bps": gap, "gate_passed": gate, "metrics": clean_metrics,
               "precision_halfwidth_bps_156w": precision, "precision_generic_bps_156w": precision_generic,
               "weekly_R_sd_bps": weekly_sd, "R_2021_sum": float(R.sum()), "mean_D": float(D.mean())}
    (OUT / "dev2021.json").write_text(json.dumps(summary, indent=1))
    with (OUT / "ledger_2021.csv").open("w", newline="") as f:
        w = csv.writer(f)
        cols = ["cash", "hold", "trend", "ridge", "hindsight"]
        w.writerow(["monday_utc", "entry_mark", "exit_mark", "R", "D", "ret_84d", "ridge_ER", "ridge_ED"]
                   + [f"{c}_{s}" for c in cols for s in ("action", "net", "score")])
        for i, m in enumerate(MONDAYS):
            row = [utc(m), marks[i, 0], marks[i, 7], R[i], D[i], x[i, 2], er[i], ed[i]]
            for c in cols:
                row += [int(primary["actions"][c][i]), pm[c]["_net"][i], pm[c]["_score"][i]]
            w.writerow(row)
    write_report(summary)


def write_report(s):
    d, names = s["data"], list(SCENARIOS)
    pm = s["metrics"][names[0]]
    lines = ["# Private weekly BTC-or-cash study: 2021 development replay (first deliverable)", "",
             "Development weeks only: 51 Monday decisions, 4 January to 20 December 2021 (final mark 27 December 01:00 "
             "UTC). Coinbase Exchange BTC-USD hourly candles. Nothing from 2022 onward was read. Historical "
             "development evidence, not an evaluation.", "",
             "## 1. Were the prices and costs usable?", "",
             f"- Hourly buckets 2016-01-01 to 2021-12-27: {d['buckets']:,} of {d['expected']:,} "
             f"({d['missing']} missing; by year {d['missing_by_year']}; longest gap {d['longest_gap_hours']} hours).",
             f"- 2021 marks (51 weeks x 8): {'all present' if not s['missing_2021_marks'] else s['missing_2021_marks']}; "
             f"decision features: {'all present' if not s['missing_2021_features'] else s['missing_2021_features']}.",
             f"- OHLC consistency violations: {d['ohlc_violations']}; zero-volume buckets: {d['zero_volume_buckets']}; "
             f"largest hourly close-to-close move {d['largest_hourly_move_pct']:.1f}%.",
             f"- Cache: {d['requests']} requests retrieved {d['retrieved'][0]} to {d['retrieved'][1]}; CSV sha256 "
             f"{d['csv_sha256'][:16]}...",
             f"- Ridge (2021 vintage): {s['ridge']['used']:,} daily origins with labels matured before "
             f"{s['ridge']['label_cutoff']} ({s['ridge']['dropped']} dropped for a missing mark or feature).", ""]
    lines += ["## 2. Which rule set the bar? (primary: 25 bps one way, no interest, penalty 0.10)", "",
              "| Arm | Mean score (bps/week) | Mean net return (bps/week) | 2021 return | After final liquidation | "
              "BTC exposure | Switches | Cost drag (bps/week) | Annual vol | Max drawdown (daily marks) | Worst week |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ARMS + ["hindsight"]:
        m = pm[k]
        label = "Hindsight best sequence (not attainable)" if k == "hindsight" else k
        lines.append(f"| {label} | {m['mean_score_bps']:+.1f} | {m['mean_net_bps']:+.1f} | {m['compounded_return_pct']:+.1f}% | "
                     f"{m['compounded_after_liquidation_pct']:+.1f}% | {100 * m['exposure']:.0f}% | {m['switches']} | "
                     f"{m['cost_drag_bps']:.1f} | {m['annual_vol_pct']:.0f}% | {m['max_drawdown_pct']:.1f}% | "
                     f"{m['worst_week_pct']:+.1f}% |")
    lines += ["", f"**Comparator (frozen): {s['comparator']}.**", "",
              "## 3. Enough opportunity, even in hindsight?", "",
              f"Hindsight best sequence minus the comparator: **{s['hindsight_gap_bps'][names[0]]:+.1f} score-bps/week** "
              f"(gate: at least +{GATE_BPS:.0f}) -> **{'gate passed' if s['gate_passed'] else 'gate NOT passed: stop before neural fits'}**. "
              "This shows opportunity in principle, not predictability.", "",
              "| Scenario | Cash | Hold | Trend | Ridge | Hindsight | Hindsight - comparator |", "|---|---:|---:|---:|---:|---:|---:|"]
    for n in names:
        m = s["metrics"][n]
        lines.append(f"| {n} | " + " | ".join(f"{m[k]['mean_score_bps']:+.1f}" for k in ARMS + ["hindsight"])
                     + f" | {s['hindsight_gap_bps'][n]:+.1f} |")
    lines += ["", "## Early precision warning (rough, development data)", "",
              f"- BTC weekly log return SD in 2021: {s['weekly_R_sd_bps']:.0f} bps.",
              "- Projected 95% half-width of a 156-week mean score difference vs the comparator (8-week circular blocks "
              "resampled from 2021): " + "; ".join(f"{k} {v:.0f} bps/week" for k, v in s["precision_halfwidth_bps_156w"].items()) + ".",
              "- Generic: a policy that differs from the comparator in a share of weeks has a half-width of about "
              + "; ".join(f"{k}: {v:.0f} bps/week" for k, v in s["precision_generic_bps_156w"].items())
              + " (weekly SD x sqrt(share) / sqrt(156)). Compare with the +10 bps/week lower-bound rule."]
    (OUT / "dev2021.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT / 'dev2021.md'}")


if __name__ == "__main__":
    main()
