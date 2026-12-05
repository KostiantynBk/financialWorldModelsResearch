"""End-to-end synthetic rehearsal: develop -> validate/select -> FREEZE -> generate evaluation -> run -> report.

Sequence (mirrors the real protocol on invented data):
 1. Build the dev+val tape only. Fit D and P configurations on the development panel; sigma* from development.
 2. Run every configuration and both B rules on the validation span; select by ONE criterion for all arms:
    highest validation net log return within the common risk budget (vs EW-100); ties -> grid order / EW.
    If no learned configuration is eligible the study STOPS (no tuning on evaluation).
 3. Freeze: manifest of code digest, spec (without the evaluation seed), schedules, assumptions, grids, selections,
    model-parameter digests and the dev+val tape digest. Its digest is recorded before step 4.
 4. Only now generate the evaluation continuation (separate seed); verify the dev+val prefix is unchanged.
 5. Run B, D, P and controls (EW-100; EW at P's announced equity; EW at P's mean validation equity) on one clock.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from synthledger import Assumptions

from .models import SEEDS, DevPanel, DirectConfig, DirectModel, PathConfig, PathModel
from .numeric import digest, mean, median, stdev
from .paths import bank_estimates, evaluate, growth_from_returns
from .policies import KAPPA, Schedule, ew_level_policy, learned_policy, require_zero_cash_rate, run_arm, vt_level
from .report import (arm_metrics, decision_differences, joined_log_diffs, l1, nav_series, stationary_bootstrap,
                     within_budget)
from .synth import TapeSpec, devval_market, full_market, tape_digest

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class StudyConfig:
    p_grid: tuple = (PathConfig(0.94), PathConfig(0.97))
    d_grid: tuple = (DirectConfig(1.0), DirectConfig(30.0))
    fee_rate: float = 0.0010  # placeholder k (contract App. D)
    cost_multipliers: tuple = (0.0, 2.0)  # sensitivities, never primary
    bootstrap_resamples: int = 2000  # reduced from the contract's 10,000 for a toy (labeled)
    bootstrap_block: int = 63
    paired: tuple = (("P", "D"), ("P", "B"), ("D", "B"), ("P", "C-ATTR"), ("C-ATTR", "C-FIXED"),
                     ("C-ATTR", "EW-100"), ("P", "C-FIXED"), ("C-FIXED", "EW-100"))


class StudyStopped(Exception):
    pass


def code_digest():
    h = hashlib.sha256()
    for pkg in ("synthledger", "rehearsal"):
        for p in sorted((ROOT / pkg).glob("*.py")):
            h.update(p.name.encode())
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def sigma_star(panel: DevPanel):
    """Median trailing 60-session EW volatility over development (contract v2 clarification 5)."""
    m = [mean(panel.r(n, s) for n in panel.names) for s in range(1, panel.end + 1)]
    return median(stdev(m[i - 60:i]) for i in range(60, len(m) + 1))


def _select(rows, ref):
    """rows: [(name, metrics)] in grid order. Highest net log return within budget; ties -> first."""
    ok = [(n, m) for n, m in rows if within_budget(m, ref)]
    if not ok:
        return None
    best = max(m["net_log_return"] for _, m in ok)
    return next(n for n, m in ok if m["net_log_return"] >= best - 1e-15)


def run_arms(market, schedule, a, models, b_rule, sigma, p_val_equity):
    """All evaluation arms on one clock. Returns {arm: (ledger, trace)}."""
    out = {"EW-100": run_arm(market, "EW-100", ew_level_policy("EW-100", lambda c, s: 1.0), schedule, a)}
    b_level = (lambda c, s: 1.0) if b_rule == "EW-100" else vt_level(sigma)
    out["B"] = run_arm(market, "B", ew_level_policy("B", b_level, "EW" if b_rule == "EW-100" else "VT"), schedule, a)
    out["D"] = run_arm(market, "D", learned_policy("D", models["D"]), schedule, a)
    out["P"] = run_arm(market, "P", learned_policy("P", models["P"]), schedule, a)
    announced = {r["t"]: r["announced_equity"] for r in out["P"][1]}
    out["C-ATTR"] = run_arm(market, "C-ATTR", ew_level_policy("C-ATTR", lambda c, s: announced[c.t]), schedule, a)
    out["C-FIXED"] = run_arm(market, "C-FIXED", ew_level_policy("C-FIXED", lambda c, s: p_val_equity), schedule, a)
    return out


def run_study(spec: TapeSpec, cfg: StudyConfig = StudyConfig(), cost_sensitivity=True):
    a = Assumptions(fee_rate=cfg.fee_rate)
    require_zero_cash_rate(a.cash_rate_per_session)  # whole rehearsal: residual cash is valued at zero
    # 1. development + validation only
    dv = devval_market(spec)
    devval_digest = tape_digest(dv, spec.val_end)
    panel = DevPanel.from_market(dv, spec.dev_end)
    sig = sigma_star(panel)
    val = Schedule(spec.dev_end, spec.val_end).check()
    # 2. validation: identical criterion for B, D and P
    ew_led, ew_tr = run_arm(dv, "EW-100", ew_level_policy("EW-100", lambda c, s: 1.0), val, a)
    ref = arm_metrics(ew_led, val, ew_tr)
    vt_led, vt_tr = run_arm(dv, "VT", ew_level_policy("VT", vt_level(sig), "VT"), val, a)
    val_rows = {"B": [("EW-100", ref), ("VT", arm_metrics(vt_led, val, vt_tr))]}
    fitted, val_traces = {"P": [], "D": []}, {}
    for kind, grid, cls in (("D", cfg.d_grid, DirectModel), ("P", cfg.p_grid, PathModel)):
        val_rows[kind] = []
        for i, c in enumerate(grid):
            model = cls(c).fit(panel)
            led, tr = run_arm(dv, f"{kind}:{i}", learned_policy(f"{kind}:{i}", model), val, a)
            fitted[kind].append(model)
            val_traces[f"{kind}:{i}"] = tr
            val_rows[kind].append((f"{kind}:{i}", arm_metrics(led, val, tr)))
    selected = {k: _select(rows, ref) for k, rows in val_rows.items()}
    validation = {k: [{"name": n, "within_budget": within_budget(m, ref), **m} for n, m in rows]
                  for k, rows in val_rows.items()}
    stop = [k for k in ("D", "P") if selected[k] is None]
    if selected["B"] is None:
        selected["B"] = "EW-100"  # contract: if neither rule is eligible, EW
    models = {k: fitted[k][int(selected[k].split(":")[1])] for k in ("D", "P") if selected[k]}
    p_val_equity = mean(r["announced_equity"] for r in val_traces[selected["P"]]) if selected["P"] else None
    # 3. freeze
    manifest = {
        "label": "SYNTHETIC REHEARSAL - invented data; not evidence; no official score",
        "code_digest": code_digest(),
        "spec": {k: v for k, v in asdict(spec).items() if k != "seed_eval"},
        "assumptions": asdict(a), "kappa": KAPPA, "model_seeds": SEEDS,
        "grids": {"P": [asdict(c) for c in cfg.p_grid], "D": [asdict(c) for c in cfg.d_grid],
                  "B": ["EW-100", "VT"]},
        "tuning_budget_used": {"P": len(cfg.p_grid), "D": len(cfg.d_grid), "limit": 12},
        "validation_schedule": {"start": val.start, "last": val.last, "decisions": val.decisions,
                                "research_end": val.research_end},
        "sigma_star": sig, "selected": selected, "p_mean_validation_equity": p_val_equity,
        "model_param_digests": {k: digest(m.params()) for k, m in models.items()},
        "dev_panel_digest": panel.digest(), "devval_tape_digest": devval_digest,
        "bootstrap": {"type": "stationary (Politis-Romano)", "mean_block": cfg.bootstrap_block,
                      "resamples": cfg.bootstrap_resamples, "seed": 20261201, "unit": "calendar sessions"},
    }
    manifest["freeze_digest"] = digest(manifest)
    result = {"manifest": manifest, "validation": validation, "models": {k: m.params() for k, m in models.items()}}
    if stop:
        result["status"] = f"STOPPED before evaluation: no eligible configuration for {stop}"
        return result, {}
    # 4. evaluation continuation, generated only after the freeze
    full = full_market(spec)
    if tape_digest(full, spec.val_end) != devval_digest:
        raise StudyStopped("dev+val prefix changed after the freeze")
    ev = Schedule(spec.val_end, spec.n_total - 1).check()
    result["post_freeze"] = {"eval_tape_digest": tape_digest(full, spec.n_total - 1),
                             "eval_schedule": {"start": ev.start, "last": ev.last, "decisions": ev.decisions,
                                               "fills": ev.fills, "research_end": ev.research_end}}
    # 5. evaluation arms
    arms = run_arms(full, ev, a, models, selected["B"], sig, p_val_equity)
    result["status"] = "evaluated"
    result["metrics"] = {k: arm_metrics(led, ev, tr) for k, (led, tr) in arms.items()}
    series = {k: nav_series(led, ev.start, ev.research_end) for k, (led, _) in arms.items()}
    result["paired"] = {}
    for x, y in cfg.paired:
        b = stationary_bootstrap(joined_log_diffs(series[x], series[y]), cfg.bootstrap_block, cfg.bootstrap_resamples)
        b["exposure_diff"] = result["metrics"][x]["avg_exposure"] - result["metrics"][y]["avg_exposure"]
        b["fee_diff"] = result["metrics"][x]["fees"] - result["metrics"][y]["fees"]
        result["paired"][f"{x}-{y}"] = b
    result["diagnostics"] = {"p_implicit_residual_means": implicit_residual_means(models["P"])}
    result["differences"] = {f"{x} vs {y}": decision_differences(arms[x][1], arms[y][1])
                             for x, y in (("P", "D"), ("P", "B"), ("D", "B"))}
    if cost_sensitivity:
        result["cost_sensitivity"] = {}
        for mult in cfg.cost_multipliers:
            a2 = replace(a, fee_rate=cfg.fee_rate * mult)
            arms2 = run_arms(full, ev, a2, models, selected["B"], sig, p_val_equity)
            m2 = {k: arm_metrics(led, ev, tr) for k, (led, tr) in arms2.items()}
            s2 = {k: nav_series(led, ev.start, ev.research_end) for k, (led, _) in arms2.items()}
            result["cost_sensitivity"][f"k x{mult:g}"] = {
                "net_log_return": {k: v["net_log_return"] for k, v in m2.items()},
                "fees": {k: v["fees"] for k, v in m2.items()},
                "paired_estimate": {f"{x}-{y}": 252 * mean(joined_log_diffs(s2[x], s2[y]))
                                    for x, y in (("P", "D"), ("P", "B"), ("D", "B"))}}
    result["replay_digest"] = digest({k: {"navs": [d.nav for d in led.daily],
                                          "decisions": [r["decision_sha256"] for r in tr],
                                          "snapshots": [r["snapshot_digest"] for r in tr],
                                          "paths": [r.get("path_bank_digest") for r in tr]}
                                      for k, (led, tr) in arms.items()})
    return result, arms


# ----------------------------------------------------------------------------------- plumbing checks
def implicit_residual_means(model: PathModel):
    """P has no fitted intercept, but it resamples UNCENTRED standardized residuals e/s (e = r - beta*m). Their mean
    over the shock dates is an implicit, unshrunk stock-specific drift carried into every path. Diagnostic only."""
    out = {}
    for n in model.beta:
        per_session = model.s[n] * mean(u[n] for _, u in model.shocks)
        out[n] = {"per_session": per_session, "per_20_sessions": 20 * per_session, "annualized": 252 * per_session}
    vals = [v["per_20_sessions"] for v in out.values()]
    return {"by_stock": out, "max_abs_per_20_sessions": max(abs(v) for v in vals),
            "mean_abs_per_20_sessions": mean(abs(v) for v in vals),
            "market_mu_per_20_sessions": 20 * model.mu}


def supplied_pair_check():
    """100->80->100 vs 100->100->100, flat to 20 sessions: same terminal return, MDD 20% vs 0 (w=1) and
    10% vs 0 (w=0.5). Checks P's evaluator (path bank) and D's label construction (returns -> growth)."""
    up_down = growth_from_returns([[-0.2], [0.25]] + [[0.0]] * 18)
    flat = growth_from_returns([[0.0]] * 20)
    out = {}
    for w in (1.0, 0.5):
        out[f"w={w}"] = {"label_dip": evaluate([w], up_down), "label_flat": evaluate([w], flat),
                         "bank_dip": bank_estimates([w], [up_down]), "bank_flat": bank_estimates([w], [flat])}
    return out


def joint_shock_check(model: PathModel, snap, t):
    """Mean pairwise correlation of first-step simulated returns across assets in P's bank (co-movement kept)."""
    bank, dig = model.bank(snap, t)
    n = len(snap.names)
    cols = [[p[0][i] - 1 for p in bank] for i in range(n)]
    cs = []
    for i in range(n):
        for j in range(i + 1, n):
            x, y = cols[i], cols[j]
            mx, my, sx, sy = mean(x), mean(y), stdev(x), stdev(y)
            cs.append(sum((u - mx) * (v - my) for u, v in zip(x, y)) / ((len(x) - 1) * sx * sy))
    return {"mean_pairwise_corr_step1": mean(cs), "bank_digest": dig, "paths": len(bank),
            "snapshot_avgcorr60": snap.avgcorr60}


def hold_vs_resubmit(trace):
    """First traced decision where the previous action label is re-offered after drift: f-hat, U and weights of
    HOLD (own drifted book) versus resubmitting the same label."""
    for prev, rec in zip(trace, trace[1:]):
        if prev["action"] == "HOLD":
            continue
        rows = {r["action"]: r for r in rec["candidates"]}
        weights = rec.get("candidate_weights", {})
        if prev["action"] in rows and "HOLD" in rows and prev["action"] in weights:
            return {"arm": rec["arm"], "t": rec["t"], "label": rec["label"], "previous_action": prev["action"],
                    "chosen": rec["action"], "fhat_hold": rows["HOLD"]["fhat"],
                    "fhat_resubmit": rows[prev["action"]]["fhat"],
                    "U_hold": rows["HOLD"].get("U"), "U_resubmit": rows[prev["action"]].get("U"),
                    "l1_hold_vs_resubmit_weights": l1(rec["hold_weights"], weights[prev["action"]]),
                    "fill": {k: rec["fill"][k] for k in ("kind", "fee", "turnover", "nav_after")}}
    return None
