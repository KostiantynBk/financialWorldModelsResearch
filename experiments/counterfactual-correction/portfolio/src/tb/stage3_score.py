"""Stage 3: score saved eval traces (no new market RNG), verify traces with an
independent replay, bootstrap groups (official run: 256 groups, seed 47204, 5000 draws), apply gates.

Usage (from src/): python -m tb.stage3_score --run-dir DIR [...]; fixture mode by default.
"""
import datetime
import json
import os

import numpy as np

from . import config as K
from .allocate import solve_target
from .features import observed_returns
from .receipts import verify_protocol, verify_source_against_receipt, environment
from .runmode import RunConfig, parse_args
from .score import account_metrics, changed_targets, forecast_mse, bootstrap_index, summarize, METRICS
from .serde import load_array, sha256_file, write_json, canonical_json, array_digest
from .stage2_eval import TRACE_KEYS
from .verify import replay_account

def load_branch(eval_dir, br):
    d = {k: load_array(eval_dir, f"{br}_{k}") for k in ("O", "C", "mu_base", "e_base")}
    d["fc"] = {a: load_array(eval_dir, f"{br}_forecast_{a}") for a in K.ARMS}
    d["tr"] = {a: {k: load_array(eval_dir, f"{br}_{a}_{k}") for k in TRACE_KEYS} for a in K.ALL_ACCOUNTS}
    return d


def verify_branch(d) -> dict:
    """Independent checks; raises on failure."""
    T0, T1 = K.FIRST_DECISION_T, K.LAST_DECISION_T
    O, C = d["O"], d["C"]
    G = O.shape[0]
    worst = {"nav_rel": 0.0, "w0": 0.0, "fee": 0.0, "target_recompute": 0.0, "identity": 0.0}
    for a in K.ALL_ACCOUNTS:
        tr = d["tr"][a]
        for g in range(G):
            rp = replay_account(tr["target"][g], tr["hold"][g], O[g, T0:T1 + 1], C[g, T0:T1 + 1],
                                C[g, T0 - 1:T1])
            worst["nav_rel"] = max(worst["nav_rel"], float(np.max(np.abs(rp["nav_close"] / tr["nav_close"][g] - 1))))
            worst["w0"] = max(worst["w0"], float(np.max(np.abs(rp["w0"] - tr["w0"][g]))))
            worst["fee"] = max(worst["fee"], float(np.max(np.abs(rp["fee"] - tr["fee"][g]))))
            hold_ok = np.array_equal(tr["hold"][g], np.max(np.abs(tr["target"][g] - tr["w0"][g]), axis=1) <= K.HOLD_TOL)
            if not hold_ok:
                raise SystemExit(f"hold flag inconsistency {a} group {g}")
            ident = tr["cash_post"][g] + np.sum(tr["shares_post"][g] * C[g, T0:T1 + 1], axis=1) - tr["nav_close"][g]
            worst["identity"] = max(worst["identity"], float(np.max(np.abs(ident))))
            if a in K.ARMS:
                for j in range(T1 - T0 + 1):
                    w = solve_target(d["fc"][a][g, T0 + j], tr["w0"][g, j])
                    worst["target_recompute"] = max(worst["target_recompute"],
                                                    float(np.max(np.abs(w - tr["target"][g, j]))))
    ok = (worst["nav_rel"] < 1e-10 and worst["w0"] < 1e-12 and worst["fee"] < 1e-8
          and worst["target_recompute"] == 0.0 and worst["identity"] < 1e-8)
    if not ok:
        raise SystemExit(f"VERIFICATION FAILURE {worst}")
    return worst


def run(cfg: RunConfig):
    verify_protocol(cfg)
    for p in (cfg.source_receipt, cfg.fit_freeze, cfg.eval_receipt):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    if os.path.exists(cfg.score_receipt):
        raise SystemExit("score receipt exists")
    with open(cfg.source_receipt) as fh:
        verify_source_against_receipt(json.load(fh), cfg)
    with open(cfg.eval_receipt) as fh:
        ev = json.load(fh)
    for name, m in ev["arrays"].items():
        if sha256_file(os.path.join(cfg.eval_dir, m["file"])) != m["file_sha256"]:
            raise SystemExit(f"eval array hash mismatch {name}")
    if ev["fit_freeze_sha256"] != sha256_file(cfg.fit_freeze):
        raise SystemExit("eval receipt does not match fit freeze")

    T0, T1 = K.FIRST_DECISION_T, K.LAST_DECISION_T
    rows, checks, flat = {}, {}, {}
    for br in K.BRANCHES:
        d = load_branch(cfg.eval_dir, br)
        checks[br] = verify_branch(d)
        _, b = observed_returns(d["O"], d["C"])
        G = d["O"].shape[0]
        R = {a: {m: np.zeros(G) for m in METRICS} for a in K.ALL_ACCOUNTS}
        R["mse"] = {a: np.zeros(G) for a in K.ARMS}
        R["changed"] = {"ON_vs_OFF": np.zeros(G, dtype=np.int64), "CAL_vs_OFF": np.zeros(G, dtype=np.int64),
                        "ON_vs_CAL": np.zeros(G, dtype=np.int64)}
        extra = {"max_abs_conservation_residual": 0.0, "min_cash": np.inf}
        for g in range(G):
            trg = {a: {k: v[g] for k, v in d["tr"][a].items()} for a in K.ALL_ACCOUNTS}
            for a in K.ALL_ACCOUNTS:
                m = account_metrics(trg[a], d["C"][g, T0:T1 + 1])
                for k in METRICS:
                    R[a][k][g] = m[k]
                extra["max_abs_conservation_residual"] = max(extra["max_abs_conservation_residual"],
                                                             m["max_abs_conservation_residual"])
                extra["min_cash"] = min(extra["min_cash"], m["min_cash"])
            for a in K.ARMS:
                R["mse"][a][g] = forecast_mse(d["fc"][a][g, T0:T1 + 1], b[g, T0:T1 + 1])
            R["changed"]["ON_vs_OFF"][g] = changed_targets(trg["ON"], trg["OFF"])
            R["changed"]["CAL_vs_OFF"][g] = changed_targets(trg["CAL"], trg["OFF"])
            R["changed"]["ON_vs_CAL"][g] = changed_targets(trg["ON"], trg["CAL"])
        checks[br]["ledger"] = extra
        rows[br] = R
        for a in K.ALL_ACCOUNTS:
            for k in METRICS:
                flat[f"{br}.{a}.{k}"] = R[a][k]
        for a in K.ARMS:
            flat[f"{br}.{a}.forecast_mse"] = R["mse"][a]
        for k, v in R["changed"].items():
            flat[f"{br}.changed.{k}"] = v

    # per-group paired differences (terminal dollars)
    for br in K.BRANCHES:
        for a, b in (("ON", "OFF"), ("CAL", "OFF"), ("ON", "CAL"), ("OFF", "EW"), ("ON", "EW")):
            flat[f"{br}.diff.{a}-{b}.terminal"] = rows[br][a]["terminal"] - rows[br][b]["terminal"]
    for a, b in (("ON", "OFF"), ("CAL", "OFF"), ("ON", "CAL"), ("OFF", "EW"), ("ON", "EW")):
        flat[f"MIX.diff.{a}-{b}.terminal"] = 0.5 * (flat[f"P.diff.{a}-{b}.terminal"] + flat[f"F.diff.{a}-{b}.terminal"])
    flat["DiD.P-F.ON-OFF.terminal"] = flat["P.diff.ON-OFF.terminal"] - flat["F.diff.ON-OFF.terminal"]
    G = rows["P"]["ON"]["terminal"].shape[0]
    if G != cfg.eval_groups:
        raise SystemExit("group count mismatch")
    idx = bootstrap_index(cfg.eval_groups, cfg.boot_draws, cfg.boot_seed)
    summary = summarize(rows, idx)
    summary["verification"] = checks
    summary["run_config"] = cfg.describe()
    summary["definitions"] = {
        "maxdd": "per-account max peak-to-trough fraction over chronological marks: $10,000 at close 7, then open pre-trade, open post-trade, close for t=8..71",
        "maxdd_close": "same over close marks only (incl. initial $10,000)",
        "turnover": "sum |traded notional| / $10,000",
        "exposure_close_mean": "mean over t=8..71 of stock value / NAV at close t",
        "MIX": "equal 50/50 mixture of the P and F forks within each group",
        "lower90/upper90": f"5th/95th percentiles of {cfg.boot_draws:,} group-bootstrap means (PCG64 {cfg.boot_seed})",
        "changed_targets": "decisions with max|target_a - target_b| > 1e-8 (out of 64 per account)",
        "forecast_rmse": "pooled over groups, t=8..71, 5 stocks; observed open-to-close b"}

    os.makedirs(cfg.results, exist_ok=False)
    h_sum = write_json(os.path.join(cfg.results, "summary.json"), summary, exclusive=True)
    cols = sorted(flat)
    lines = ["group," + ",".join(cols)]
    for g in range(cfg.eval_groups):
        lines.append(str(g) + "," + ",".join(repr(float(flat[c][g])) if flat[c].dtype.kind == "f"
                                             else str(int(flat[c][g])) for c in cols))
    with open(os.path.join(cfg.results, "group_rows.csv"), "x", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    rec = {"stage": "score_receipt", "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "eval_receipt_sha256": sha256_file(cfg.eval_receipt), "fit_freeze_sha256": sha256_file(cfg.fit_freeze),
           "source_receipt_sha256": sha256_file(cfg.source_receipt), "summary_sha256": h_sum,
           "group_rows_sha256": sha256_file(os.path.join(cfg.results, "group_rows.csv")),
           "run_config": cfg.describe(),
           "bootstrap_index_sha256": array_digest(idx),
           "environment": environment()}
    write_json(cfg.score_receipt, rec, exclusive=True)
    print(canonical_json({"gates": summary["gates"], "verification": checks}))


def main(argv=None):
    run(parse_args(argv, prog="tb.stage3_score"))


if __name__ == "__main__":
    main()
