"""Private study: dated-futures premium filter on the frozen 12-week trend, 2021 development weeks only.

    python run_premium2021.py readings  -> results/premium_config.json (rule terms, written first and never
                                           overwritten with different terms), premium_readings.csv,
                                           premium_observability.json  [no 2021 forward return is computed]
    python run_premium2021.py compare   -> results/premium2021.md, premium2021.json, ledger_2021_premium.csv

Development data only: Coinbase BTC-USD hourly to 2021-12-27 01:00 UTC; Deribit trades in the hour before each
Monday 00:00 from 2020-01-06 (start of the first 52-reading history) to 2021-12-20.
"""

import csv
import json
import sys
import time

import numpy as np

from coinbase_data import iso, load, ts
from deribit_data import QUARTERLIES, SOURCE, instrument, last_trades
from premium import (DAY, LOOKBACK, MAX_STALENESS, MIN_DAYS_TO_EXPIRY, MIN_HISTORY, QUANTILE, annualized, attribute,
                     episodes, filtered, flags, mix_path, select_contract)
from run_dev2021 import END, MONDAYS, OUT, START, utc, wealth_path
from run_step2 import block_ci, mix_ledger
from weekly import HOUR, Hourly, features, ledger, targets, trend_policy, week_marks

COST = 0.0025
PENALTY = 0.10  # only for the continuity line (the study's original score); the comparison uses net return
READ_MONDAYS = [ts("2020-01-06T00:00") + 7 * DAY * k for k in range(LOOKBACK + len(MONDAYS))]
assert READ_MONDAYS[LOOKBACK:] == MONDAYS
CONFIG_PATH, READINGS_PATH = OUT / "premium_config.json", OUT / "premium_readings.csv"
RULE = {
    "rule": "hold BTC when the frozen 12-week trend holds BTC, except hold cash when the futures premium is in the "
            "top fifth of its previous year of Monday readings; no threshold, window or contract search",
    "trend": "weekly.trend_policy: BTC if the 84-day trailing Coinbase BTC-USD log return at Monday 00:00 is "
             "positive (frozen comparator; start in cash)",
    "premium": "annualized (F / S - 1) * 365 / days to expiry; F = last Deribit trade of the selected contract "
               "before Monday 00:00 UTC; S = Deribit btc_usd index price stamped on that same trade (the "
               "contract's settlement index); days measured from that trade to the contract's expiry",
    "contract": f"earliest-expiring Deribit BTC quarterly future listed before the decision with at least "
                f"{MIN_DAYS_TO_EXPIRY} days to expiry; list {QUARTERLIES}",
    "valid_reading": f"a trade of the selected contract within {MAX_STALENESS // 60} minutes before Monday 00:00",
    "top_fifth": f"strictly above the {int(100 * QUANTILE)}th percentile (numpy linear) of the valid readings on "
                 f"the previous {LOOKBACK} Mondays, the current reading excluded",
    "missing": f"no valid reading, or fewer than {MIN_HISTORY} valid previous readings: no filter (follow the trend)",
    "accounting": "entry/exit at the Monday 01:00 Coinbase open; 0.25% of traded value per switch, "
                  "log(1 - 0.0025 |a - p|); start in cash; no interest on cash; no liquidation at the end",
    "passive": "constant BTC weight equal to the filtered rule's mean 2021 exposure, rebalanced every Monday, "
               "0.25% on the actual trade from the drifted weight (run_step2.mix_ledger)",
    "reported_separately": "net return after costs; downside (daily-marked max drawdown, worst week, downside "
                           "deviation, intra-week drawdown borne); score with penalty 0.10 only for continuity",
    "cross_check_only": "Coinbase close of the hour ending Monday 00:00 as the spot leg (data check, not a variant)",
    "intervals": "8-week circular block bootstrap of weekly net differences, 10,000 draws, seed 20261130",
    "data": "development only: Coinbase to 2021-12-27 01:00 UTC; Deribit trade windows 2020-01-05 23:00 .. "
            "2021-12-20 00:00 UTC",
}


def write_config():
    if CONFIG_PATH.exists():
        old = json.loads(CONFIG_PATH.read_text())
        if old["terms"] != RULE:
            raise SystemExit("STOP: premium_config.json already holds different terms; not overwriting")
        return old
    cfg = {"written_utc": iso(int(time.time())), "terms": RULE}
    CONFIG_PATH.write_text(json.dumps(cfg, indent=1))
    return cfg


def build_readings():
    """All Monday readings 2020-01-06 .. 2021-12-20 plus the trend and filtered decisions (no forward returns)."""
    log = []
    terms = {n: instrument(n, log) for n in QUARTERLIES}
    times, grid, _ = load("development", START, END, START, END)
    h = Hourly(times, grid)
    rows = []
    for t in READ_MONDAYS:
        name = select_contract(terms, t)
        cb_i = h.index(t - HOUR)  # the Coinbase hour 23:00-00:00, closing at the decision time
        cb = float(grid["close"][cb_i]) if 0 <= cb_i < h.n else np.nan
        row = {"monday": utc(t), "contract": name, "coinbase_close": cb, "valid": False}
        if name is None:
            rows.append(row)
            continue
        k = terms[name]
        trades, more = last_trades(name, t, log, window=MAX_STALENESS)
        row.update({"listed_utc": iso(k["creation_timestamp"] // 1000), "expiry_utc": iso(k["expiration_timestamp"] // 1000),
                    "listing_lead_days": (t * 1000 - k["creation_timestamp"]) / 1000 / DAY,
                    "days_to_expiry": (k["expiration_timestamp"] - t * 1000) / 1000 / DAY,
                    "trades_last_hour": len(trades), "more_than_1000": more,
                    "usd_last_hour": float(sum(x["amount"] for x in trades))})
        if trades:
            last = trades[-1]
            f, s, ms = float(last["price"]), float(last["index_price"]), int(last["timestamp"])
            row.update({"valid": True, "last_trade_utc": iso(ms // 1000), "staleness_s": t - ms / 1000,
                        "futures": f, "index": s, "raw_premium_pct": 100 * (f / s - 1),
                        "premium_ann_pct": 100 * annualized(f, s, ms, k["expiration_timestamp"]),
                        "premium_ann_coinbase_pct": 100 * annualized(f, cb, ms, k["expiration_timestamp"]),
                        "index_minus_coinbase_bps": 1e4 * (s / cb - 1)})
        rows.append(row)
    prem = np.array([r["premium_ann_pct"] if r["valid"] else np.nan for r in rows])
    prem_cb = np.array([r["premium_ann_coinbase_pct"] if r["valid"] else np.nan for r in rows])
    fl, fl_cb = flags(prem, LOOKBACK), flags(prem_cb, LOOKBACK)
    trend = trend_policy(np.array([features(h, m)[2] for m in MONDAYS]))
    filt = filtered(trend, [f[0] for f in fl])
    for i, r in enumerate(rows[LOOKBACK:]):
        r.update({"history_n": fl[i][2], "threshold_pct": fl[i][1], "flag": int(fl[i][0]),
                  "threshold_coinbase_pct": fl_cb[i][1], "flag_coinbase": int(fl_cb[i][0]),
                  "trend": int(trend[i]), "filtered": int(filt[i])})
    return rows, log, h, trend, filt


def observability(rows, log):
    valid = [r for r in rows if r["valid"]]
    dec = rows[LOOKBACK:]
    stale = np.array([r["staleness_s"] for r in valid])
    gap = np.array([r["index_minus_coinbase_bps"] for r in valid])
    used = sorted({r["contract"] for r in rows if r["contract"]})
    return {
        "mondays": len(rows), "first": rows[0]["monday"], "last": rows[-1]["monday"],
        "valid_readings": len(valid), "invalid": [r["monday"] for r in rows if not r["valid"]],
        "contracts_used": {c: sum(r["contract"] == c for r in rows) for c in used},
        "min_listing_lead_days": float(min(r["listing_lead_days"] for r in valid)),
        "min_days_to_expiry": float(min(r["days_to_expiry"] for r in valid)),
        "staleness_s": {"median": float(np.median(stale)), "p95": float(np.percentile(stale, 95)),
                        "max": float(stale.max()), "worst_monday": valid[int(stale.argmax())]["monday"]},
        "all_trades_before_cutoff": True,  # deribit_data.validate_trades raises otherwise
        "min_trades_last_hour": int(min(r["trades_last_hour"] for r in valid)),
        "readings_with_1000_plus_trades": int(sum(r["more_than_1000"] for r in valid)),
        "min_usd_last_hour": float(min(r["usd_last_hour"] for r in valid)),
        "coinbase_close_present": int(sum(np.isfinite(r["coinbase_close"]) for r in rows)),
        "index_minus_coinbase_bps": {"median": float(np.median(gap)), "median_abs": float(np.median(np.abs(gap))),
                                     "max_abs": float(np.abs(gap).max()),
                                     "worst_monday": valid[int(np.abs(gap).argmax())]["monday"]},
        "decisions_with_full_history": int(sum(r["history_n"] == LOOKBACK for r in dec)),
        "min_history": int(min(r["history_n"] for r in dec)),
        "flags": int(sum(r["flag"] for r in dec)), "flags_while_trend_btc": int(sum(r["flag"] * r["trend"] for r in dec)),
        "flags_coinbase_cross_check": int(sum(r["flag_coinbase"] for r in dec)),
        "flag_disagreements_with_cross_check": [r["monday"] for r in dec if r["flag"] != r["flag_coinbase"]],
        "requests": len(log), "network_requests": sum(x["retrieved_utc"] != "cache" for x in log),
        "source": SOURCE, "request_log": log,
    }


COLUMNS = ["monday", "contract", "listed_utc", "expiry_utc", "listing_lead_days", "days_to_expiry", "valid",
           "last_trade_utc", "staleness_s", "trades_last_hour", "more_than_1000", "usd_last_hour", "futures", "index",
           "coinbase_close", "index_minus_coinbase_bps", "raw_premium_pct", "premium_ann_pct",
           "premium_ann_coinbase_pct", "history_n", "threshold_pct", "flag", "threshold_coinbase_pct",
           "flag_coinbase", "trend", "filtered"]


def stage_readings():
    cfg = write_config()
    rows, log, _, _, _ = build_readings()
    with READINGS_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    obs = observability(rows, log)
    obs["config_written_utc"] = cfg["written_utc"]
    (OUT / "premium_observability.json").write_text(json.dumps(obs, indent=1))
    print(json.dumps({k: v for k, v in obs.items() if k != "request_log"}, indent=1))


# ------------------------------------------------------------------ compare (forward returns used from here on)

def downside(net, path, exposure, D):
    neg = np.minimum(net, 0.0)
    return {"max_drawdown_pct": 100 * float(np.max(1 - np.exp(path - np.maximum.accumulate(path)))),
            "worst_week_pct": 100 * (np.exp(net.min()) - 1),
            "downside_dev_annual_pct": 100 * float(np.sqrt(np.mean(neg ** 2)) * np.sqrt(52)),
            "weeks_losing_over_10pct": int((net < np.log(0.9)).sum()),
            "drawdown_borne_bps": 1e4 * float(np.mean(exposure * D))}


def passive_costs(w, R):
    held, out = 0.0, []
    for r in R:
        out.append(np.log(1 - COST * abs(w - held)))
        held = w * np.exp(r) / (w * np.exp(r) + 1 - w) if w > 0 else 0.0
    return np.array(out)


def stage_compare():
    if not CONFIG_PATH.exists() or not READINGS_PATH.exists():
        raise SystemExit("STOP: run the readings stage first (rule terms must be fixed before returns)")
    write_config()  # refuses if the terms differ from the fixed ones
    rows, _, h, trend, filt = build_readings()  # from the cache; must reproduce the saved decisions
    with READINGS_PATH.open() as f:
        saved = list(csv.DictReader(f))[LOOKBACK:]
    if [int(r["filtered"]) for r in saved] != list(filt):
        raise SystemExit("STOP: decisions differ from the saved readings")
    dec = rows[LOOKBACK:]

    marks = np.array([week_marks(h, m) for m in MONDAYS])
    if not np.isfinite(marks).all():
        raise SystemExit("STOP: a 2021 mark is missing")
    R = np.array([targets(m)[0] for m in marks])
    D = np.array([targets(m)[1] for m in marks])
    w = float(filt.mean())
    acts = {"cash": np.zeros(51, dtype=int), "hold": np.ones(51, dtype=int), "trend": trend, "filtered": filt}
    led = {k: ledger(a, R, D, COST, 0.0, PENALTY) for k, a in acts.items()}
    nets = {k: led[k]["net"] for k in acts}
    paths = {k: wealth_path(a, led[k]["net"], led[k]["cost"], marks, 0.0) for k, a in acts.items()}
    nets["passive"], paths["passive"] = mix_path(w, marks, COST)
    if not np.allclose(nets["passive"], mix_ledger(w, R, D, COST, 0.0, PENALTY)["net"]):
        raise SystemExit("STOP: passive ledger mismatch")
    exposure = {k: np.asarray(a, dtype=float) for k, a in acts.items()}
    exposure["passive"] = np.full(51, w)
    costs = {k: led[k]["cost"] for k in acts}
    costs["passive"] = passive_costs(w, R)
    arms = ["cash", "hold", "trend", "filtered", "passive"]
    net_tab = {k: {"compounded_return_pct": 100 * (np.exp(nets[k].sum()) - 1), "mean_net_bps": 1e4 * nets[k].mean(),
                   "exposure": float(exposure[k].mean()), "switches": led[k]["switches"] if k in led else None,
                   "cost_drag_bps": 1e4 * float(costs[k].mean())} for k in arms}
    down = {k: downside(nets[k], paths[k], exposure[k], D) for k in arms}
    score = {k: 1e4 * float((nets[k] - PENALTY * exposure[k] * D).mean()) for k in arms}

    diff_trend, diff_passive = nets["filtered"] - nets["trend"], nets["filtered"] - nets["passive"]
    runs = episodes(filt, trend)
    per, rest = attribute(diff_trend, runs)
    eps = []
    for k, (a, b) in enumerate(runs):
        seg = marks[a:b + 1]
        lvl = np.concatenate([[1.0]] + [s[1:] / seg[0][0] for s in seg])
        btc_r = float(R[a:b + 1].sum())
        eps.append({"episode": k + 1, "first": dec[a]["monday"], "last": dec[b]["monday"], "weeks": b - a + 1,
                    "btc_return_pct": 100 * (np.exp(btc_r) - 1),
                    "btc_max_decline_pct": 100 * float(np.max(1 - lvl / np.maximum.accumulate(lvl))),
                    "kind": "loss avoided" if btc_r < 0 else "rally missed",
                    "net_effect_vs_trend_pct": 100 * (np.exp(per[k]) - 1),
                    "extra_switch_cost_bps": 1e4 * float(sum(costs["filtered"][i] - costs["trend"][i]
                                                             for i in range(a, min(b + 2, 51)))),
                    "weeks_detail": [{"monday": dec[i]["monday"], "premium_ann_pct": dec[i]["premium_ann_pct"],
                                      "threshold_pct": dec[i]["threshold_pct"],
                                      "btc_week_pct": 100 * (np.exp(R[i]) - 1),
                                      "btc_intraweek_drawdown_pct": 100 * D[i]} for i in range(a, b + 1)]})
    days = [MONDAYS[0] + HOUR] + [m + HOUR + k * DAY for m in MONDAYS for k in range(1, 8)]
    for k in arms:
        p = paths[k]
        j = int(np.argmax(1 - np.exp(p - np.maximum.accumulate(p))))
        down[k]["max_drawdown_peak"], down[k]["max_drawdown_trough"] = utc(days[int(np.argmax(p[:j + 1]))]), utc(days[j])
    top = sorted(range(51), key=lambda i: -abs(diff_trend[i]))[:3]
    changed = [i for i in range(51) if filt[i] != trend[i]]
    down_weeks = [i for i in changed if R[i] < 0]
    up_weeks = [i for i in changed if R[i] >= 0]

    summary = {
        "config": json.loads(CONFIG_PATH.read_text()),
        "passive_weight": w, "net": net_tab, "downside": down, "score_penalty_0.10_bps": score,
        "filtered_minus_trend_net_bps": block_ci(diff_trend), "filtered_minus_passive_net_bps": block_ci(diff_passive),
        "trend_minus_passive_net_bps": block_ci(nets["trend"] - nets["passive"]),
        "episodes": eps, "unattributed_bps": 1e4 * rest, "changed_weeks": len(changed),
        "avoided": {"weeks": len(down_weeks), "btc_pct": 100 * (np.exp(R[down_weeks].sum()) - 1) if down_weeks else 0.0},
        "missed": {"weeks": len(up_weeks), "btc_pct": 100 * (np.exp(R[up_weeks].sum()) - 1) if up_weeks else 0.0},
        "flagged_while_trend_cash": [dec[i]["monday"] for i in range(51) if dec[i]["flag"] and not trend[i]],
        "total_filtered_minus_trend_log": float(diff_trend.sum()),
        "largest_weeks_filtered_minus_trend_log": [[dec[i]["monday"], float(diff_trend[i])] for i in top],
    }
    (OUT / "premium2021.json").write_text(json.dumps(summary, indent=1, default=float))
    with (OUT / "ledger_2021_premium.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["monday", "btc_R_log", "btc_D", "premium_ann_pct", "threshold_pct", "flag", "trend", "filtered",
                     "net_trend", "net_filtered", "net_passive"])
        for i in range(51):
            wr.writerow([dec[i]["monday"], R[i], D[i], dec[i]["premium_ann_pct"], dec[i]["threshold_pct"],
                         dec[i]["flag"], trend[i], filt[i], nets["trend"][i], nets["filtered"][i], nets["passive"][i]])
    write_report(summary, json.loads((OUT / "premium_observability.json").read_text()))
    print(f"Wrote {OUT / 'premium2021.md'}")


def _ci(c):
    return f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"


def write_report(s, obs):
    names = {"cash": "Cash", "hold": "Buy-and-hold", "trend": "12-week trend (frozen)",
             "filtered": "**Trend + premium filter**", "passive": f"Passive mix ({100 * s['passive_weight']:.0f}% BTC)"}
    st, gap = obs["staleness_s"], obs["index_minus_coinbase_bps"]
    L = ["# Private weekly BTC-or-cash study: futures-premium filter (2021 development weeks)", "",
         "Rule fixed before any 2021 return was computed (results/premium_config.json, written "
         f"{s['config']['written_utc']}): follow the frozen 12-week trend, except hold cash when the annualized "
         "Deribit quarterly premium at Monday 00:00 UTC is strictly above the 80th percentile of its previous 52 "
         "Monday readings. 0.25% per switch; no interest on cash; development data only. Not evidence of live "
         "performance; 51 weeks of one year.", "",
         "## 1. Were the futures and spot prices observable before each decision?", "",
         f"- Readings: {obs['valid_readings']}/{obs['mondays']} Mondays ({obs['first']} .. {obs['last']}) have a "
         f"trade of the selected quarterly in the hour before 00:00 UTC; invalid: {obs['invalid'] or 'none'}.",
         f"- Contracts: {', '.join(f'{k} ({v})' for k, v in obs['contracts_used'].items())}. Each was listed at least "
         f"{obs['min_listing_lead_days']:.0f} days before any decision that used it and had at least "
         f"{obs['min_days_to_expiry']:.0f} days left.",
         f"- Last futures trade before the decision: median {st['median']:.1f} s, 95th percentile {st['p95']:.1f} s, "
         f"worst {st['max']:.0f} s ({st['worst_monday']}). Every returned trade lies strictly before its cutoff "
         f"(checked in code). At least {obs['min_trades_last_hour']} trades and ${obs['min_usd_last_hour']:,.0f} "
         f"traded in the final hour; {obs['readings_with_1000_plus_trades']} readings had 1,000+ trades.",
         f"- Spot: the Deribit index printed on that trade (same instant). Coinbase's close of the hour ending at "
         f"00:00 is present for {obs['coinbase_close_present']}/{obs['mondays']}; index minus Coinbase median "
         f"{gap['median']:+.1f} bps, largest |gap| {gap['max_abs']:.1f} bps ({gap['worst_monday']}).",
         f"- History: {obs['decisions_with_full_history']}/51 decisions had all 52 previous readings. Flags: "
         f"{obs['flags']} ({obs['flags_while_trend_btc']} while the trend held BTC). Coinbase-spot cross-check flags "
         f"{obs['flags_coinbase_cross_check']}; disagreements: {obs['flag_disagreements_with_cross_check'] or 'none'}.",
         "", "## 2. Episodes that changed the decision", "",
         f"{len(s['episodes'])} separate episodes, {s['changed_weeks']} weeks in total. The filter only moves BTC to "
         f"cash; flags while the trend was already in cash (no effect): {s['flagged_while_trend_cash'] or 'none'}.", "",
         "| # | Weeks (Mondays) | n | BTC over those weeks | BTC worst decline inside | Type | Effect vs trend after costs |",
         "|---|---|---:|---:|---:|---|---:|"]
    for e in s["episodes"]:
        L.append(f"| {e['episode']} | {e['first']} .. {e['last']} | {e['weeks']} | {e['btc_return_pct']:+.1f}% | "
                 f"{e['btc_max_decline_pct']:.1f}% | {e['kind']} | {e['net_effect_vs_trend_pct']:+.2f}% |")
    L += ["", f"Weeks moved to cash while BTC fell: {s['avoided']['weeks']} (BTC over those weeks "
          f"{s['avoided']['btc_pct']:+.1f}%). Weeks moved to cash while BTC rose: {s['missed']['weeks']} (BTC "
          f"{s['missed']['btc_pct']:+.1f}%). Effects include the extra 0.25% switches; unattributed "
          f"{s['unattributed_bps']:.2f} bps.", "",
          f"Concentration: total filter − trend = {100 * s['total_filtered_minus_trend_log']:+.1f} log points; largest "
          "single weeks: " + ", ".join(f"{m} {100 * v:+.1f}" for m, v in s["largest_weeks_filtered_minus_trend_log"])
          + " log points.", "",
          "## 3. Net return after 0.25% per switch", "",
          "| 2021, 51 weeks | Net return | Mean net (bps/week) | BTC exposure | Switches | Cost drag (bps/week) |",
          "|---|---:|---:|---:|---:|---:|"]
    for k, n in s["net"].items():
        sw = "weekly rebalance" if n["switches"] is None else n["switches"]
        L.append(f"| {names[k]} | {n['compounded_return_pct']:+.1f}% | {n['mean_net_bps']:+.1f} | "
                 f"{100 * n['exposure']:.0f}% | {sw} | {n['cost_drag_bps']:.1f} |")
    L += ["", f"- Filter − trend (net, bps/week, 95% block interval): {_ci(s['filtered_minus_trend_net_bps'])}",
          f"- Filter − passive mix at the same exposure: {_ci(s['filtered_minus_passive_net_bps'])}",
          f"- Context: trend − that passive mix: {_ci(s['trend_minus_passive_net_bps'])}", "",
          "## 4. Downside, shown separately", "",
          "| 2021 | Max drawdown (daily marks) | Peak → trough | Worst week | Downside deviation (annual) | "
          "Weeks losing >10% | Intra-week drawdown borne (bps/week) |", "|---|---:|---|---:|---:|---:|---:|"]
    for k, d in s["downside"].items():
        span = f"{d['max_drawdown_peak']} → {d['max_drawdown_trough']}" if d["max_drawdown_pct"] > 0 else "–"
        L.append(f"| {names[k]} | {d['max_drawdown_pct']:.1f}% | {span} | {d['worst_week_pct']:+.1f}% | "
                 f"{d['downside_dev_annual_pct']:.1f}% | {d['weeks_losing_over_10pct']} | {d['drawdown_borne_bps']:.0f} |")
    sc = s["score_penalty_0.10_bps"]
    L += ["", "Continuity only (the study's original score, penalty 0.10): " +
          ", ".join(f"{k} {v:+.1f}" for k, v in sc.items()) + " bps/week.", ""]
    (OUT / "premium2021.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "readings":
        stage_readings()
    elif stage == "compare":
        stage_compare()
    else:
        raise SystemExit("usage: python run_premium2021.py readings|compare")
