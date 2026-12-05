"""Stage 1: fit BASE ridge (official run: seed 47201, 192 episodes) and calibrate CAL beta
(official run: seed 47202, 128 episodes) ONCE; write freeze with estimates + hashes before eval.

Usage (from src/): python -m tb.stage1_fit --run-dir DIR [...]; fixture mode by default.
"""
import datetime
import json
import os

import numpy as np

from . import config as K
from .features import observed_returns
from .generate import fit_or_cal_market
from .model import fit_ridge, fit_rows, base_forecasts, base_errors, fit_beta, predict_ridge
from .receipts import verify_protocol, verify_source_against_receipt, environment
from .runmode import RunConfig, parse_args
from .serde import save_arrays, sha256_file, write_json


def _lag_corr(h, persistent):
    out = {}
    for name, mask in (("P", persistent), ("F", ~persistent)):
        x = h[mask][:, :-1, :].reshape(-1).astype(float)
        y = h[mask][:, 1:, :].reshape(-1).astype(float)
        out[name] = float(np.corrcoef(x, y)[0, 1])
    return out


def run(cfg: RunConfig):
    verify_protocol(cfg)
    if not os.path.exists(cfg.source_receipt):
        raise SystemExit("no source receipt")
    for p in (cfg.fit_freeze, cfg.eval_started, os.path.join(cfg.outputs, "fit"), os.path.join(cfg.outputs, "cal")):
        if os.path.exists(p):
            raise SystemExit(f"refusing: {p} exists (one-shot)")
    with open(cfg.source_receipt) as fh:
        receipt = json.load(fh)
    verify_source_against_receipt(receipt, cfg)

    # --- fit (official run: 47201/192/96) ---
    pf, persf, mf = fit_or_cal_market(cfg.fit_seed, cfg.fit_e, cfg.fit_e_persistent)
    Xr, yr = fit_rows(mf["O"], mf["C"], K.FIT_T_FIRST)
    params = fit_ridge(Xr, yr, K.RIDGE_PENALTY)
    fit_pred = predict_ridge(params, Xr)
    gf, bf = observed_returns(mf["O"], mf["C"])

    # --- calibration (official run: 47202/128/64) ---
    pc, persc, mc = fit_or_cal_market(cfg.cal_seed, cfg.cal_e, cfg.cal_e_persistent)
    mu_c = base_forecasts(params, mc["O"], mc["C"])
    e_c = base_errors(mu_c, mc["O"], mc["C"])
    beta = fit_beta(mu_c, mc["O"], mc["C"], K.CAL_T_FIRST)
    gc, bc = observed_returns(mc["O"], mc["C"])

    fit_man = save_arrays(os.path.join(cfg.outputs, "fit"), {
        "O": mf["O"], "C": mf["C"], "h_hidden": mf["h"], "b_true_hidden": mf["b_true"],
        "persistent": persf, **{f"prim_{k}": v for k, v in pf.items()},
        "X_rows": Xr, "y_rows": yr})
    cal_man = save_arrays(os.path.join(cfg.outputs, "cal"), {
        "O": mc["O"], "C": mc["C"], "h_hidden": mc["h"], "b_true_hidden": mc["b_true"],
        "persistent": persc, **{f"prim_{k}": v for k, v in pc.items()},
        "mu_base": mu_c, "e_base": e_c})

    resid_c = e_c[:, K.CAL_T_FIRST:, :]
    freeze = {
        "stage": "fit_calibration_freeze",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "eval_rng_drawn_before_freeze": False,
        "source_receipt_sha256": sha256_file(cfg.source_receipt),
        "run_config": cfg.describe(),
        "ridge": {"feature_names": list(K.FEATURE_NAMES),
                  "feature_mean": [float(v) for v in params["feature_mean"]],
                  "feature_sd": [float(v) for v in params["feature_sd"]],
                  "beta_std": [float(v) for v in params["beta_std"]],
                  "intercept": params["intercept"], "penalty": params["penalty"],
                  "n_rows": params["n_rows"],
                  "raw_coef": [float(v) for v in params["beta_std"] / params["feature_sd"]],
                  "raw_intercept": float(params["intercept"]
                                         - np.sum(params["beta_std"] * params["feature_mean"] / params["feature_sd"]))},
        "cal_beta": beta,
        "diagnostics": {
            "fit_in_sample_rmse": float(np.sqrt(np.mean((yr - fit_pred) ** 2))),
            "fit_target_sd": float(yr.std()),
            "cal_base_rmse_t4_71": float(np.sqrt(np.mean(resid_c ** 2))),
            "cal_beta_rows": beta["n_rows"],
            "fit_max_abs_obs_minus_true_b": float(np.max(np.abs(bf - mf["b_true"]))),
            "cal_max_abs_obs_minus_true_b": float(np.max(np.abs(bc - mc["b_true"]))),
            "fit_obs_gap_sign_mismatches": int(np.sum(np.sign(gf) != np.sign(pf["gap"]))),
            "cal_obs_gap_sign_mismatches": int(np.sum(np.sign(gc) != np.sign(pc["gap"]))),
            "fit_hidden_lag1_corr": _lag_corr(mf["h"], persf),
            "cal_hidden_lag1_corr": _lag_corr(mc["h"], persc),
        },
        "fit_arrays": fit_man, "cal_arrays": cal_man, "environment": environment(),
    }
    h = write_json(cfg.fit_freeze, freeze, exclusive=True)
    print("fit freeze", cfg.fit_freeze, h)
    print(json.dumps({"ridge_beta_std": freeze["ridge"]["beta_std"], "intercept": params["intercept"],
                      "cal_beta": beta["beta"], "diag": freeze["diagnostics"]}, indent=1))


def main(argv=None):
    run(parse_args(argv, prog="tb.stage1_fit"))


if __name__ == "__main__":
    main()
