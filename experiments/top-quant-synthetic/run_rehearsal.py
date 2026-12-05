"""Synthetic end-to-end rehearsal (private). Invented data only; mechanics checks, not evidence.

    python run_rehearsal.py                       # informative rehearsal + 8-tape no-signal cohort -> results/
    python run_rehearsal.py --seeds 3 --replay    # smaller cohort; re-run the rehearsal and compare digests
    python run_rehearsal.py --skip-cohort

Writes results/report.md (side by side), results/informative/{manifest,result}.json, trace.jsonl and
results/nosignal/summary.json. Keep outputs private.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rehearsal.features import snapshot_from_ctx  # noqa: E402
from rehearsal.models import DevPanel, PathConfig, PathModel  # noqa: E402
from rehearsal.numeric import mean, stdev  # noqa: E402
from rehearsal.study import (StudyConfig, hold_vs_resubmit, joint_shock_check, run_study,  # noqa: E402
                             supplied_pair_check)
from rehearsal.synth import TapeSpec, devval_market, full_market  # noqa: E402
from synthledger import Ledger  # noqa: E402

PAIRS = ("P-D", "P-B", "D-B", "P-C-ATTR", "C-ATTR-C-FIXED", "C-ATTR-EW-100", "P-C-FIXED", "C-FIXED-EW-100")
ZERO = 1e-12
ARMS = ("B", "D", "P", "EW-100", "C-ATTR", "C-FIXED")
INFORMATIVE = TapeSpec(regime="informative", seed_devval=101, seed_eval=909)


def selected_path_model(spec, result):
    """Refit the frozen P configuration on the same development panel (deterministic) for the plumbing probe."""
    man = result["manifest"]
    cfg = man["grids"]["P"][int(man["selected"]["P"].split(":")[1])]
    return PathModel(PathConfig(**cfg)).fit(DevPanel.from_market(devval_market(spec), spec.dev_end))


def informative(cfg):
    spec = INFORMATIVE
    t0 = time.time()
    result, arms = run_study(spec, cfg, cost_sensitivity=True)
    result["runtime_seconds"] = round(time.time() - t0, 1)
    # joint shocks in P's bank at the first evaluation decision, from a ledger's own as-of context
    ctx = Ledger(full_market(spec), "PROBE", start_session=spec.val_end).policy_context(lookback=253)
    result["plumbing"] = {
        "supplied_pair": supplied_pair_check(),
        "joint_shocks": joint_shock_check(selected_path_model(spec, result), snapshot_from_ctx(ctx), ctx.t),
        "common_bank_per_decision": [(r["t"], r["path_bank_digest"]) for r in arms["P"][1]]}
    result["traced_hold_vs_resubmit"] = {a: hold_vs_resubmit(arms[a][1]) for a in ("P", "D", "B")}
    return spec, result, arms


def cohort(cfg, n):
    rows = []
    for i in range(1, n + 1):
        spec = TapeSpec(regime="nosignal", seed_devval=7000 + i, seed_eval=17000 + i)
        r, arms = run_study(spec, cfg, cost_sensitivity=False)
        row = {"tape": i, "seed_devval": spec.seed_devval, "seed_eval": spec.seed_eval, "status": r["status"],
               "selected": r["manifest"]["selected"],
               "p_mean_validation_equity": r["manifest"]["p_mean_validation_equity"],
               "freeze_digest": r["manifest"]["freeze_digest"]}
        if r["status"] == "evaluated":
            row["paired"] = {k: r["paired"][k]["estimate"] for k in PAIRS}
            row["paired_exposure_diff"] = {k: r["paired"][k]["exposure_diff"] for k in PAIRS}
            row["paired_fee_diff"] = {k: r["paired"][k]["fee_diff"] for k in PAIRS}
            row["arms"] = {a: {k: r["metrics"][a][k] for k in ("net_log_return", "ann_vol", "max_drawdown",
                                                               "avg_exposure", "exposure_by_period", "turnover",
                                                               "fees", "hold_share")}
                           for a in ARMS}
            row["decisions"] = {a: [{"t": x["t"], "action": x["action"], "announced_equity": x["announced_equity"]}
                                    for x in arms[a][1]] for a in ("P", "D")}
            row["p_vs_d"] = r["differences"]["P vs D"]
        rows.append(row)
        print(f"  no-signal tape {i}/{n}: {r['status']}", flush=True)
    ok = [r for r in rows if r["status"] == "evaluated"]
    agg = {}
    for k in PAIRS:
        xs = [r["paired"][k] for r in ok]
        agg[k] = {"n": len(xs), "mean": mean(xs) if xs else None, "sd": stdev(xs) if len(xs) > 1 else None,
                  "se": stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None,
                  "n_positive": sum(x > 0 for x in xs), "values": xs}
        agg[k]["exposure_diff_mean"] = mean(r["paired_exposure_diff"][k] for r in ok) if ok else None
        agg[k]["fee_diff_mean"] = mean(r["paired_fee_diff"][k] for r in ok) if ok else None
    arms = {a: {k: mean(r["arms"][a][k] for r in ok) for k in ("avg_exposure", "fees", "turnover", "ann_vol",
                                                                  "max_drawdown", "net_log_return", "hold_share")}
            for a in ARMS} if ok else {}
    counts = {}
    for a in ("P", "D"):
        periods = [x for r in ok for x in r["arms"][a]["exposure_by_period"]]
        counts[a] = {
            "tapes_zero_mean_research_exposure": [r["tape"] for r in ok if abs(r["arms"][a]["avg_exposure"]) < ZERO],
            "periods_zero_exposure": sum(abs(x) < ZERO for x in periods), "periods_total": len(periods),
            "zero_periods_by_tape": {r["tape"]: sum(abs(x) < ZERO for x in r["arms"][a]["exposure_by_period"])
                                     for r in ok}}
    counts["P"]["tapes_zero_mean_validation_equity"] = [r["tape"] for r in ok
                                                        if abs(r["p_mean_validation_equity"]) < ZERO]
    return {"label": "NO-SIGNAL CONTROL - invented i.i.d. tapes; every tape reported; nothing selected",
            "n_tapes": n, "n_evaluated": len(ok), "tapes": rows, "paired_across_tapes": agg, "arm_means": arms,
            "zero_exposure_counts": counts,
            "zero_definition": f"|exposure| < {ZERO}; research window = complete 20-session holding periods"}


def f(x, nd=4):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def render(spec, res, coh):
    m, man = res["metrics"], res["manifest"]
    out = ["# Synthetic rehearsal report (PRIVATE)", "",
           "**Invented companies, prices and calendar. Mechanics check only: no result here is evidence about any "
           "strategy, and no shadow proxy is an official Arena score or rank.**", "",
           "## Protocol and freeze", "",
           f"- Tape: regime `{spec.regime}`, dev {spec.n_dev} / val {spec.n_val} / eval {spec.n_eval} sessions; "
           f"{len(spec.names())} initial invented names in {spec.n_sectors} sectors (toy sizes, not the contract's "
           "60/24/60 months).",
           f"- Code digest `{man['code_digest'][:16]}`; freeze digest `{man['freeze_digest'][:16]}` recorded before "
           f"the evaluation continuation was generated; dev+val tape `{man['devval_tape_digest'][:16]}`; "
           f"eval tape (after freeze) `{res['post_freeze']['eval_tape_digest'][:16]}`; "
           f"replay digest `{res['replay_digest'][:16]}`.",
           f"- Selected on validation (one criterion for all arms: highest net log return within the risk budget vs "
           f"EW-100): B = `{man['selected']['B']}`, D = `{man['selected']['D']}`, P = `{man['selected']['P']}`. "
           f"sigma* = {f(man['sigma_star'], 5)}; P mean validation equity = {f(man['p_mean_validation_equity'])}. "
           f"Tuning budget used: P {man['tuning_budget_used']['P']}, D {man['tuning_budget_used']['D']} (limit 12).",
           f"- Evaluation decisions at sessions {res['post_freeze']['eval_schedule']['decisions']}; fills exactly 20 "
           f"apart; research window ends at {res['post_freeze']['eval_schedule']['research_end']} (last complete "
           "period); later sessions are carried without a sale and enter only the full-window proxy.", "",
           "### Validation (selection inputs)", "",
           "| Arm config | net log return | ann. vol | max DD | exposure | within budget |", "|---|---|---|---|---|---|"]
    for k in ("B", "D", "P"):
        for r in res["validation"][k]:
            out.append(f"| {k}: {r['name']} | {f(r['net_log_return'])} | {f(r['ann_vol'])} | "
                       f"{f(r['max_drawdown'])} | {f(r['avg_exposure'])} | {r['within_budget']} |")
    out += ["", "## Evaluation side by side (research window: complete horizons)", "",
            "| Arm | net log return | ann. vol | max DD | avg exposure | turnover | fees | HOLD share | "
            "full-window shadow proxy (unofficial) |", "|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        x = m[a]
        sp = (f(x["full_window_shadow_proxy"], 3) if x["full_window_shadow_proxy"] is not None
              else x["full_window_shadow_status"])
        out.append(f"| {a} | {f(x['net_log_return'])} | {f(x['ann_vol'])} | {f(x['max_drawdown'])} | "
                   f"{f(x['avg_exposure'])} | {f(x['turnover'])} | {f(x['fees'], 5)} | {f(x['hold_share'], 2)} "
                   f"| {sp} |")
    out += ["", "Controls: **C-ATTR** = EW at P's announced equity at each decision; **C-FIXED** = EW at P's mean "
            "*validation* equity. P - C-ATTR isolates relative stock/sector positioning at matched announced equity. "
            "C-ATTR - EW-100 mixes cash timing with the average equity share. C-ATTR - C-FIXED compares time-varying "
            "with constant equity, net of each ledger's own fees, and reflects timing only to the extent the actual "
            "average exposures match (see the exposure-difference column). No timing skill is credited automatically. "
            "When P stays fully invested both controls collapse to EW-100.", "",
            "## Paired net log-return differences (annualized; timestamp-joined)", "",
            "Stationary bootstrap over calendar sessions (mean block 63, 2,000 resamples, seed 20261201). With "
            f"{res['paired']['P-D']['sessions']} sessions (about four blocks) these intervals are a plumbing check, "
            "not inference.", "", "| Pair | estimate | 90% interval | exposure difference | fee difference |",
            "|---|---|---|---|---|"]
    for k, v in res["paired"].items():
        out.append(f"| {k} | {f(v['estimate'])} | [{f(v['lo'])}, {f(v['hi'])}] | {f(v['exposure_diff'])} | "
                   f"{f(v['fee_diff'], 5)} |")
    out += ["", "## Decisions: same label is not the same trade", "",
            "| Pair | label differs | mean L1 target distance | max L1 |", "|---|---|---|---|"]
    for k, v in res["differences"].items():
        out.append(f"| {k} | {f(v['label_differs_share'], 2)} | {f(v['mean_l1_target_distance'])} | "
                   f"{f(v['max_l1_target_distance'])} |")
    out += ["", "### Traced choice: HOLD versus resubmitting after drift", ""]
    for a, tr in res["traced_hold_vs_resubmit"].items():
        if tr is None:
            out.append(f"- {a}: no decision re-offered a previous non-HOLD label.")
            continue
        u = (f"; U(HOLD) {f(tr['U_hold'], 6)} vs U(resubmit) {f(tr['U_resubmit'], 6)}"
             if tr["U_hold"] is not None else "")
        out.append(f"- {a} at {tr['label']} (t={tr['t']}): previous `{tr['previous_action']}`, chose "
                   f"`{tr['chosen']}`. f-hat HOLD {f(tr['fhat_hold'], 6)} vs resubmit {f(tr['fhat_resubmit'], 6)}; "
                   f"L1 between drifted book and resubmitted weights {f(tr['l1_hold_vs_resubmit_weights'])}{u}; "
                   f"fill {tr['fill']['kind']}, fee {f(tr['fill']['fee'], 6)}.")
    out += ["", "## Cost sensitivity (correlated, never primary)", "",
            "| k | " + " | ".join(ARMS) + " | P-D | P-B | D-B |", "|---|" + "---|" * (len(ARMS) + 3)]
    base = {"net_log_return": {a: m[a]["net_log_return"] for a in ARMS},
            "paired_estimate": {k: res["paired"][k]["estimate"] for k in ("P-D", "P-B", "D-B")}}
    for lab, cs in [("k x1 (10 bps placeholder)", base)] + list(res["cost_sensitivity"].items()):
        out.append(f"| {lab} | " + " | ".join(f(cs["net_log_return"][a]) for a in ARMS) + " | "
                   + " | ".join(f(cs["paired_estimate"][k]) for k in ("P-D", "P-B", "D-B")) + " |")
    pl = res["plumbing"]
    out += ["", "## Plumbing checks", ""]
    for w, v in pl["supplied_pair"].items():
        out.append(f"- Supplied pair, {w}: dip path log(1+R20) {f(v['label_dip'][0])}, MDD {f(v['label_dip'][1])}; "
                   f"flat path {f(v['label_flat'][0])}, MDD {f(v['label_flat'][1])}; P's bank evaluator gives "
                   f"MDD {f(v['bank_dip'][1])} / {f(v['bank_flat'][1])}.")
    js = pl["joint_shocks"]
    out.append(f"- Joint shocks: mean pairwise correlation of P's first simulated step "
               f"{f(js['mean_pairwise_corr_step1'], 3)} across {js['paths']} paths (as-of 60-session average "
               f"correlation {f(js['snapshot_avgcorr60'], 3)}).")
    out.append(f"- One path bank per P decision, shared by every candidate (digest recorded in the trace): "
               f"{len(pl['common_bank_per_decision'])} decisions.")
    out.append("- All-cash candidates (e.g. HOLD from the all-cash start) get the common analytical target "
               "(log return 0, MDD 0) in BOTH learned arms at zero cash remuneration; the model's own extrapolation "
               "is kept in the trace (`model_elog`, `model_emdd`). f-hat is untouched.")
    rm = res["diagnostics"]["p_implicit_residual_means"]
    out.append(f"- P has no fitted intercept, but its resampled residuals are uncentred: implicit stock-specific drift "
               f"from development, mean |.| {f(rm['mean_abs_per_20_sessions'], 5)} and max |.| "
               f"{f(rm['max_abs_per_20_sessions'], 5)} per 20 sessions (market mu "
               f"{f(rm['market_mu_per_20_sessions'], 5)} per 20 sessions). Not removed (no retuning).")
    out += ["", "## No-signal control across independent invented tapes", "",
            f"{coh['n_evaluated']} of {coh['n_tapes']} tapes evaluated; every tape is reported, none selected; "
            "settings were frozen before the cohort ran. Correlated stocks are not independent observations; tapes "
            "are the unit.", "",
            "| Pair | mean (annualized) | SD across tapes | SE | tapes > 0 | mean exposure diff | mean fee diff |",
            "|---|---|---|---|---|---|---|"]
    for k, v in coh["paired_across_tapes"].items():
        out.append(f"| {k} | {f(v['mean'])} | {f(v['sd'])} | {f(v['se'])} | {v['n_positive']}/{v['n']} | "
                   f"{f(v.get('exposure_diff_mean'))} | {f(v.get('fee_diff_mean'), 5)} |")
    zc = coh.get("zero_exposure_counts", {})
    out.append("")
    for a, c in zc.items():
        line = (f"- {a}: zero mean research-window exposure on tapes {c['tapes_zero_mean_research_exposure']}; "
                f"{c['periods_zero_exposure']} of {c['periods_total']} holding periods at zero exposure "
                f"(by tape {c['zero_periods_by_tape']})")
        if "tapes_zero_mean_validation_equity" in c:
            line += f"; zero mean *validation* equity on tapes {c['tapes_zero_mean_validation_equity']}"
        out.append(line + ".")
    if zc:
        out.append(f"- Definition: {coh['zero_definition']}.")
    out += ["", "| Arm (mean over tapes) | exposure | fees | turnover | ann. vol | max DD | net log return | "
            "HOLD share |", "|---|---|---|---|---|---|---|---|"]
    for a, v in coh["arm_means"].items():
        out.append(f"| {a} | {f(v['avg_exposure'])} | {f(v['fees'], 5)} | {f(v['turnover'])} | {f(v['ann_vol'])} | "
                   f"{f(v['max_drawdown'])} | {f(v['net_log_return'])} | {f(v['hold_share'], 2)} |")
    out += ["", "Per-tape values are in `nosignal/summary.json`. No winner is declared on toy data.", "",
            "## Flagged limitations", "",
            "- D never sees a non-cash drifted HOLD book in training (development has no holdings); its HOLD "
            "estimates from a drifted book are extrapolations, as are its estimates outside the 50-100% training "
            "equity levels.",
            "- Fill-day HOLD drift: both arms score HOLD at the weights of the close of t; the drift t -> t+1 before "
            "the fill is ignored (P's first simulated step only advances its state).",
            "- Tiny models by design (ridge on 8 features; factor model with i.i.d. date resampling); toy sizes; M "
            "variant only; no power check. See PROTOCOL.md.", "",
            "See PROTOCOL.md for limitations and placeholders, and REVEAL_CHECKLIST.md for 15 December."]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--skip-cohort", action="store_true")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args(argv)
    cfg = StudyConfig()
    print("informative rehearsal ...", flush=True)
    spec, res, arms = informative(cfg)
    if args.replay:
        print("replaying with the same seeds ...", flush=True)
        res2, _ = run_study(spec, cfg, cost_sensitivity=False)
        same = (res2["replay_digest"] == res["replay_digest"]
                and res2["manifest"]["freeze_digest"] == res["manifest"]["freeze_digest"])
        res["replay_check"] = {"identical": same, "replay_digest": res2["replay_digest"]}
        print(f"replay identical: {same}")
        if not same:
            return 1
    coh = (cohort(cfg, args.seeds) if not args.skip_cohort else
           {"n_tapes": 0, "n_evaluated": 0, "paired_across_tapes": {}, "arm_means": {}})
    (args.out / "informative").mkdir(parents=True, exist_ok=True)
    (args.out / "nosignal").mkdir(parents=True, exist_ok=True)
    manifest = {**res["manifest"], "post_freeze": res["post_freeze"], "replay_digest": res["replay_digest"],
                "status": res["status"], "replay_check": res.get("replay_check")}
    (args.out / "informative" / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    keep = {k: v for k, v in res.items() if k != "manifest"}
    (args.out / "informative" / "result.json").write_text(json.dumps(keep, indent=1, sort_keys=True, default=str))
    with open(args.out / "informative" / "trace.jsonl", "w") as fh:
        for a in ARMS:
            for rec in arms[a][1]:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
    (args.out / "nosignal" / "summary.json").write_text(json.dumps(coh, indent=1, sort_keys=True))
    (args.out / "report.md").write_text(render(spec, res, coh), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
