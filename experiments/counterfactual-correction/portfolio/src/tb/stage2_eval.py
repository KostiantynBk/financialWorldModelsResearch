"""Stage 2: sealed evaluation, run ONCE (official run: 256 groups, seed 47203); both P/F forks share
primitives; OFF/ON/CAL use frozen ridge + beta and the same allocator; CASH and EW external.

Usage (from src/): python -m tb.stage2_eval --run-dir DIR [...]; fixture mode by default.
"""
import datetime
import json
import os

import numpy as np

from . import config as K
from .generate import eval_markets
from .ledger import run_account, forecast_target_fn, cash_target_fn, equal_buy_hold_target_fn
from .model import base_forecasts, base_errors, arm_forecasts
from .receipts import verify_protocol, verify_source_against_receipt, environment
from .runmode import RunConfig, parse_args
from .serde import save_arrays, sha256_file, write_json

TRACE_KEYS = ("w0", "target", "hold", "max_abs_w_minus_w0", "shares_pre", "cash_pre",
              "nav_close_prev", "nav_open_pre", "Y", "order_shares", "traded_notional", "fee",
              "shares_post", "cash_post", "nav_open_post", "nav_close", "conservation_residual")


def params_from_freeze(fz: dict) -> tuple:
    r = fz["ridge"]
    params = {"feature_mean": np.array(r["feature_mean"]), "feature_sd": np.array(r["feature_sd"]),
              "beta_std": np.array(r["beta_std"]), "intercept": float(r["intercept"])}
    return params, float(fz["cal_beta"]["beta"])


def simulate_branch(O, C, params, beta):
    """Pure: forecasts and all five accounts for every group of one branch."""
    G = O.shape[0]
    T0, T1 = K.FIRST_DECISION_T, K.LAST_DECISION_T
    mu = base_forecasts(params, O, C)
    e = base_errors(mu, O, C)
    fc = arm_forecasts(mu, e, beta)
    traces = {a: {k: [] for k in TRACE_KEYS} for a in K.ALL_ACCOUNTS}
    for g in range(G):
        fns = {a: forecast_target_fn(fc[a][g, T0:T1 + 1]) for a in K.ARMS}
        fns["CASH"] = cash_target_fn()
        fns["EW"] = equal_buy_hold_target_fn()
        for a in K.ALL_ACCOUNTS:
            tr = run_account(fns[a], O[g], C[g])
            for k in TRACE_KEYS:
                traces[a][k].append(tr[k])
    traces = {a: {k: np.stack(v) for k, v in d.items()} for a, d in traces.items()}
    return mu, e, fc, traces


def run(cfg: RunConfig):
    verify_protocol(cfg)
    for p in (cfg.source_receipt, cfg.fit_freeze):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    for p in (cfg.eval_started, cfg.eval_receipt, cfg.eval_dir):
        if os.path.exists(p):
            raise SystemExit(f"refusing: {p} exists (sealed eval runs once)")
    with open(cfg.source_receipt) as fh:
        src = json.load(fh)
    verify_source_against_receipt(src, cfg)
    with open(cfg.fit_freeze) as fh:
        fz = json.load(fh)
    if fz["source_receipt_sha256"] != sha256_file(cfg.source_receipt):
        raise SystemExit("fit freeze does not reference current source receipt")
    fz_hash = sha256_file(cfg.fit_freeze)
    params, beta = params_from_freeze(fz)
    write_json(cfg.eval_started, {"stage": "eval_started",
                              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                              "fit_freeze_sha256": fz_hash,
                              "source_receipt_sha256": sha256_file(cfg.source_receipt),
                              "eval_seed": cfg.eval_seed, "groups": cfg.eval_groups}, exclusive=True)

    prims, markets = eval_markets(cfg.eval_seed, cfg.eval_groups)
    arrays = {f"prim_{k}": v for k, v in prims.items()}
    for br in K.BRANCHES:
        m = markets[br]
        mu, e, fc, traces = simulate_branch(m["O"], m["C"], params, beta)
        arrays.update({f"{br}_O": m["O"], f"{br}_C": m["C"], f"{br}_h_hidden": m["h"],
                       f"{br}_b_true_hidden": m["b_true"], f"{br}_mu_base": mu, f"{br}_e_base": e,
                       f"{br}_e_prev": fc["e_prev"]})
        for a in K.ARMS:
            arrays[f"{br}_forecast_{a}"] = fc[a]
        for a in K.ALL_ACCOUNTS:
            for k, v in traces[a].items():
                arrays[f"{br}_{a}_{k}"] = v
    man = save_arrays(cfg.eval_dir, arrays)
    rec = {"stage": "eval_receipt",
           "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "fit_freeze_sha256": fz_hash, "eval_started_sha256": sha256_file(cfg.eval_started),
           "source_receipt_sha256": sha256_file(cfg.source_receipt), "run_config": cfg.describe(), "cal_beta_used": beta,
           "arrays": man, "environment": environment()}
    h = write_json(cfg.eval_receipt, rec, exclusive=True)
    print("eval receipt", cfg.eval_receipt, h, len(man), "arrays")


def main(argv=None):
    run(parse_args(argv, prog="tb.stage2_eval"))


if __name__ == "__main__":
    main()
