"""Stage 5a runner: is there a "buy now or wait 5 minutes" choice worth modeling? (prespecified in PLAN.md)

Run from this folder:
    python run_stage5a.py gate   worlds C and S on validation hours -> results/stage5a.md, stage5a_gate.json,
                                 stage5a_decisions.csv
    python run_stage5a.py map    exploratory map of nine worlds (not part of the gate) -> results/stage5a_map.md/.csv
"""

import csv
import json
import sys
import time

import numpy as np

from impact import (BLOCK, BLOCKS, N, WORLD_C, WORLD_S, Law, LiquidityForecast, Planner, calibrate, cost_matrix,
                    fit_recovery_rule, liquidity_factor, make_logs, minute_fractions, run_planner, sequences)
from run_stage4 import RESULTS
from volatility import TRAIN, VALIDATION, hour_starts, load_market, mean_interval

SYMBOLS_5 = ["BTCUSDT", "ETHUSDT"]
LOG_HOURS = 3000
LOG_SEEDS = {"BTCUSDT": 5001, "ETHUSDT": 5002}
GATE_VS_TWAP = 0.05
GATE_VS_RULE = 0.03
FLOOR = 0.10  # bps
CHECK_TOL = 0.02  # bps
STRATEGIES = ["twap", "best_fixed", "true", "rule", "hindsight"]
NAMES_5 = {"twap": "TWAP (always now)", "best_fixed": "Best fixed schedule", "true": "True-law planner",
           "rule": "Fitted liquidity-recovery rule + planner", "hindsight": "Hindsight optimum (not achievable)"}
MAP_ALPHAS = (0.0, 0.5, 1.0)
MAP_RECOVERY = {"single 5 min": ((1.0,), (5.0,)), "two-timescale 2/30 min": ((0.5, 0.5), (2.0, 30.0)),
                "single 30 min": ((1.0,), (30.0,))}
ALL_FRACTIONS = minute_fractions(sequences(0))


def prepare(symbol):
    market = load_market(symbol)
    m = liquidity_factor(market, TRAIN)
    return {"market": market, "m": m, "forecast": LiquidityForecast(m, market, TRAIN),
            "val": hour_starts(market, VALIDATION), "pool": hour_starts(market, TRAIN), "seed": LOG_SEEDS[symbol]}


def run_world(world: Law, d: dict) -> dict:
    """All strategies in one world and one market, on validation hours."""
    market, m, fc, val = d["market"], d["m"], d["forecast"], d["val"]
    law = calibrate(world)
    window = val[:, None] + np.arange(N)
    m_val = m[window]
    eta_true = law.eta * m_val ** law.alpha
    v_log, dp_log, _ = make_logs(market, d["pool"], law, m, LOG_HOURS, d["seed"])
    rule, rule_info = fit_recovery_rule(v_log, dp_log)
    cm = cost_matrix(eta_true, law)
    fixed = int(np.argmin(cm.mean(axis=0)))

    def true_eta(k):
        t0 = k * BLOCK
        return law.eta * fc.path(m_val[:, t0], N - t0) ** law.alpha

    def rule_eta(k):
        return np.full((len(val), N - k * BLOCK), rule.eta)

    true_cost, v_true, delta, waits = run_planner(Planner(law), law, eta_true, true_eta, eta_true)
    rule_cost, v_rule, _, rule_waits = run_planner(Planner(rule), law, eta_true, rule_eta,
                                                   np.full_like(eta_true, rule.eta))
    cum = np.concatenate([np.zeros((len(val), 1)), np.cumsum(market.r[window][:, :-1], axis=1)], axis=1)
    hind = cm.argmin(axis=1)
    moves = {"twap": (ALL_FRACTIONS[0] * cum).sum(1), "best_fixed": (ALL_FRACTIONS[fixed] * cum).sum(1),
             "true": (v_true * cum).sum(1), "rule": (v_rule * cum).sum(1), "hindsight": (ALL_FRACTIONS[hind] * cum).sum(1)}
    cost = {"twap": cm[:, 0], "best_fixed": cm[:, fixed], "true": true_cost, "rule": rule_cost,
            "hindsight": cm.min(axis=1)}
    return {"cost": cost, "shortfall": {k: cost[k] + moves[k] for k in STRATEGIES}, "delta": delta, "waits": waits,
            "rule_waits": rule_waits, "m_dec": m_val[:, ::BLOCK][:, :BLOCKS - 1], "day": market.minute[val] // 1440,
            "eta": law.eta, "rule": rule_info, "fixed": sequences(0)[fixed].astype(int).tolist(),
            "check_gap": float(np.abs(true_cost - cm.min(axis=1)).max())}


def cvar95(x):
    return float(np.sort(x)[-max(1, int(round(0.05 * len(x)))):].mean())


def summarize(results: list) -> dict:
    day = np.concatenate([r["day"] for r in results])
    cost = {k: np.concatenate([r["cost"][k] for r in results]) for k in STRATEGIES}
    short = {k: np.concatenate([r["shortfall"][k] for r in results]) for k in STRATEGIES}
    out = {"hours": int(len(day)), "mean_cost": {k: float(v.mean()) for k, v in cost.items()},
           "shortfall": {k: float(v.mean()) for k, v in short.items()},
           "shortfall_cvar95": {k: cvar95(v) for k, v in short.items()},
           "wait_share_true": float(np.concatenate([r["waits"] for r in results]).mean()),
           "wait_share_rule": float(np.concatenate([r["rule_waits"] for r in results]).mean()),
           "mean_abs_delta": float(np.nanmean(np.abs(np.concatenate([r["delta"] for r in results]))))}
    for a, b in [("true", "twap"), ("true", "rule"), ("true", "best_fixed"), ("hindsight", "twap"),
                 ("hindsight", "best_fixed"), ("rule", "twap")]:
        out[f"{a}-{b}"] = [float(x) for x in mean_interval(cost[a] - cost[b], day)]
    return out


def gate_verdict(s: dict) -> dict:
    d1, d2 = s["true-twap"], s["true-rule"]
    c_twap, c_rule = s["mean_cost"]["twap"], s["mean_cost"]["rule"]
    vs_twap = bool(d1[0] <= -GATE_VS_TWAP * c_twap and d1[2] < 0 and d1[0] <= -FLOOR)
    vs_rule = bool(d2[0] <= -GATE_VS_RULE * c_rule and d2[2] < 0 and d2[0] <= -FLOOR)
    return {"vs_twap": vs_twap, "vs_rule": vs_rule, "passed": vs_twap and vs_rule,
            "gain_vs_twap_pct": float(-100 * d1[0] / c_twap), "gain_vs_rule_pct": float(-100 * d2[0] / c_rule)}


def decision_table(results: list) -> list:
    delta = np.concatenate([r["delta"] for r in results])
    waits = np.concatenate([r["waits"] for r in results])
    mdec = np.concatenate([r["m_dec"] for r in results])
    block = np.broadcast_to(np.arange(BLOCKS - 1), delta.shape)
    q = np.searchsorted(np.quantile(mdec, [0.2, 0.4, 0.6, 0.8]), mdec, side="right")
    group = np.where(block <= 3, 0, np.where(block <= 7, 1, 2))
    rows = []
    for qi in range(5):
        for gi, gname in enumerate(["early (blocks 1-4)", "middle (5-8)", "late (9-11)"]):
            sel = (q == qi) & (group == gi)
            rows.append({"liquidity_quintile": qi + 1,
                         "m_range": f"{mdec[q == qi].min():.2f}-{mdec[q == qi].max():.2f}", "blocks": gname,
                         "decisions": int(sel.sum()), "wait_share": float(waits[sel].mean()),
                         "mean_now_minus_wait": float(delta[sel].mean()),
                         "mean_abs_now_minus_wait": float(np.abs(delta[sel]).mean())})
    return rows


def _ci(x, d=3):
    return f"{x[0]:+.{d}f} [{x[1]:+.{d}f}, {x[2]:+.{d}f}]"


def gate():
    data = {s: prepare(s) for s in SYMBOLS_5}
    out, results = {}, {}
    for wname, world in [("C", WORLD_C), ("S", WORLD_S)]:
        t0 = time.time()
        results[wname] = [run_world(world, data[s]) for s in SYMBOLS_5]
        summ = summarize(results[wname])
        summ["per_market"] = {s: {"eta": r["eta"], "rule": r["rule"], "fixed": r["fixed"], "check_gap": r["check_gap"],
                                  "mean_cost": {k: float(r["cost"][k].mean()) for k in STRATEGIES}}
                              for s, r in zip(SYMBOLS_5, results[wname])}
        out[wname] = summ
        print(f"world {wname}: {summ['mean_cost']} ({time.time() - t0:.0f}s)", flush=True)
    check_gap = max(v["check_gap"] for v in out["C"]["per_market"].values())
    out["planner_check"] = {"max_gap_bps": check_gap, "passed": bool(check_gap <= CHECK_TOL)}
    out["gate_S"] = gate_verdict(out["S"])
    table = decision_table(results["S"])
    (RESULTS / "stage5a_gate.json").write_text(json.dumps(out, indent=1))
    with (RESULTS / "stage5a_decisions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    write_report(out, table)


def write_report(out: dict, table: list):
    g, s, c = out["gate_S"], out["S"], out["C"]
    lines = ["# Stage 5a results (generated by run_stage5a.py)", "",
             "Prespecified in [PLAN.md](../PLAN.md#stage-5-prespecification). Validation hours July to December 2025, "
             f"BTCUSDT and ETHUSDT pooled ({s['hours']:,} hours). Impact cost attributable to our trading, bps per "
             "one-unit order; lower is better. Intervals: 95% day-block bootstrap.", "",
             f"## Gate S: **{'PASSED' if g['passed'] else 'NOT PASSED'}**", "",
             f"- True-law planner vs TWAP: {_ci(s['true-twap'])} bps, a gain of {g['gain_vs_twap_pct']:.1f}% "
             f"(needs at least 5%, interval below zero, at least 0.10 bps): **{'pass' if g['vs_twap'] else 'fail'}**",
             f"- True-law planner vs fitted liquidity-recovery rule: {_ci(s['true-rule'])} bps, a gain of "
             f"{g['gain_vs_rule_pct']:.1f}% (needs at least 3%, interval below zero, at least 0.10 bps): "
             f"**{'pass' if g['vs_rule'] else 'fail'}**",
             f"- Planner check (world C): largest gap to the exact optimum {out['planner_check']['max_gap_bps']:.2e} bps "
             f"(tolerance 0.02): **{'pass' if out['planner_check']['passed'] else 'fail'}**", ""]
    for wname, w in [("S (main: liquidity-dependent impact, recovery half-lives 2 and 30 minutes)", s),
                     ("C (control: linear impact, 5-minute recovery, constant liquidity)", c)]:
        lines += [f"## World {wname}", "", "| Strategy | Impact cost | Full shortfall | Shortfall CVaR 95% |",
                  "|---|---:|---:|---:|"]
        for k in STRATEGIES:
            lines.append(f"| {NAMES_5[k]} | {w['mean_cost'][k]:.3f} | {w['shortfall'][k]:.2f} | "
                         f"{w['shortfall_cvar95'][k]:.1f} |")
        lines += ["", f"- True-law planner − TWAP: {_ci(w['true-twap'])}; − best fixed schedule: "
                      f"{_ci(w['true-best_fixed'])}; − fitted rule: {_ci(w['true-rule'])}",
                  f"- Hindsight optimum − TWAP: {_ci(w['hindsight-twap'])}; − best fixed: {_ci(w['hindsight-best_fixed'])}",
                  f"- Fitted rule − TWAP: {_ci(w['rule-twap'])}",
                  f"- Share of decisions that wait: true-law planner {100 * w['wait_share_true']:.1f}%, fitted rule "
                  f"{100 * w['wait_share_rule']:.1f}%; mean |now − wait| per decision {w['mean_abs_delta']:.3f} bps",
                  "- Per market: " + "; ".join(
                      f"{sym}: eta {pm['eta']:.1f}, fitted rule half-life {pm['rule']['half_life']:g} min and strength "
                      f"{pm['rule']['eta']:.1f}, best fixed schedule {''.join('N' if x else 'W' for x in pm['fixed'])}"
                      for sym, pm in w["per_market"].items()), ""]
    lines += ["## When the cheaper choice flips (world S, true-law planner, expected costs at each decision)", "",
              "Decisions by the liquidity-cost factor m at the decision (quintiles; higher m = costlier trading) and "
              "block. Positive now − wait means waiting looked cheaper.", "",
              "| m quintile | m range | Blocks | Decisions | Share waiting | Mean now − wait (bps) | Mean abs (bps) |",
              "|---:|---|---|---:|---:|---:|---:|"]
    for row in table:
        lines.append(f"| {row['liquidity_quintile']} | {row['m_range']} | {row['blocks']} | {row['decisions']:,} | "
                     f"{100 * row['wait_share']:.1f}% | {row['mean_now_minus_wait']:+.3f} | "
                     f"{row['mean_abs_now_minus_wait']:.3f} |")
    (RESULTS / "stage5a.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS / 'stage5a.md'}")


def world_map():
    data = {s: prepare(s) for s in SYMBOLS_5}
    rows = []
    for rname, (weights, half_lives) in MAP_RECOVERY.items():
        for alpha in MAP_ALPHAS:
            t0 = time.time()
            sm = summarize([run_world(Law(weights, half_lives, alpha), data[s]) for s in SYMBOLS_5])
            rows.append({"recovery": rname, "alpha": alpha, "twap": sm["mean_cost"]["twap"],
                         "best_fixed": sm["mean_cost"]["best_fixed"], "true": sm["mean_cost"]["true"],
                         "rule": sm["mean_cost"]["rule"], "hindsight": sm["mean_cost"]["hindsight"],
                         "true_vs_twap_pct": -100 * sm["true-twap"][0] / sm["mean_cost"]["twap"],
                         "true_vs_twap_ci": sm["true-twap"],
                         "true_vs_rule_pct": -100 * sm["true-rule"][0] / sm["mean_cost"]["rule"],
                         "true_vs_rule_ci": sm["true-rule"], "wait_share": sm["wait_share_true"],
                         "mean_abs_delta": sm["mean_abs_delta"]})
            print(f"{rname}, alpha {alpha}: {rows[-1]['true_vs_twap_pct']:.1f}% vs TWAP, "
                  f"{rows[-1]['true_vs_rule_pct']:.1f}% vs rule ({time.time() - t0:.0f}s)", flush=True)
    with (RESULTS / "stage5a_map.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Stage 5a exploratory map (generated by run_stage5a.py map; not part of the gate)", "",
             "Validation hours, BTCUSDT and ETHUSDT pooled. Impact cost in bps; gains of the true-law planner.", "",
             "| Recovery | Liquidity exponent α | TWAP | True-law planner | Fitted rule | Hindsight | Gain vs TWAP | "
             "Gain vs fitted rule | Share waiting | Mean abs now − wait |",
             "|---|---:|---:|---:|---:|---:|---|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['recovery']} | {r['alpha']:g} | {r['twap']:.3f} | {r['true']:.3f} | {r['rule']:.3f} | "
                     f"{r['hindsight']:.3f} | {r['true_vs_twap_pct']:.1f}% {_ci(r['true_vs_twap_ci'])} | "
                     f"{r['true_vs_rule_pct']:.1f}% {_ci(r['true_vs_rule_ci'])} | {100 * r['wait_share']:.1f}% | "
                     f"{r['mean_abs_delta']:.3f} |")
    (RESULTS / "stage5a_map.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS / 'stage5a_map.md'}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "gate":
        gate()
    elif command == "map":
        world_map()
    else:
        raise SystemExit(__doc__)
