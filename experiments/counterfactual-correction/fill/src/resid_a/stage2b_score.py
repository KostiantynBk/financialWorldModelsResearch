"""Stage 2b: score sealed predictions against replayed high-bid truth; paired group bootstrap.

Usage (from src/): python -m resid_a.stage2b_score --run-dir <dir> [...]
"""
import hashlib
import json

import numpy as np

from .config import ARM_KEYS, LAW_KEYS, TARGET_KEYS
from .guards import (env_info, now_utc, save_npz_exclusive, verify_fit, verify_prefit,
                     verify_protocol, verify_sealed)
from .market import check_design_invariants, depths, fill
from .matcher import two_level_fill
from .receipts import sha256_file, write_exclusive_json
from .runtime import RunConfig, parse_args
from .scoring import (PAIRS, bootstrap_all, bootstrap_indices, descriptive_shared_split, errors,
                      feasibility, gate, point_metrics)


def run(cfg: RunConfig):
    proto = verify_protocol(cfg)
    _, prefit_sha = verify_prefit(cfg)
    _, fit_sha = verify_fit(cfg)
    _, sealed_sha = verify_sealed(cfg)
    EVAL_DIR = cfg.eval_dir
    write_exclusive_json(cfg.marker_dir / "scoring_started.json",
                         {"created_utc": now_utc(), "sealed_receipt_sha256": sealed_sha, "boot_seed": cfg.seed_boot})
    with np.load(EVAL_DIR / "eval_public_inputs.npz", allow_pickle=False) as z:
        x, low_qty, low_paid = z["x"].copy(), z["low_qty"].copy(), z["low_paid"].copy()
    with np.load(EVAL_DIR / "eval_predictions_sealed.npz", allow_pickle=False) as z:
        pred = z["pred"].copy()
    with np.load(EVAL_DIR / "eval_scorer_reserved_primitives.npz", allow_pickle=False) as z:
        U, V, H = z["U"].copy(), z["V"].copy(), z["H"].copy()
    n = cfg.n_eval
    # ---- truth: replay the higher bid on the same untouched event, in each law ----
    Ls, Ts = depths(x, U, V, H, shared=True)
    Li, Ti = depths(x, U, V, H, shared=False)
    if not (np.array_equal(Ls, Li) and np.array_equal(Ls.astype(float), low_qty)):
        raise SystemExit("factual low depth inconsistent across laws / with public input")
    check_design_invariants(Ls, Ts)
    check_design_invariants(Li, Ti)
    ql, pl = fill(np.zeros(n, bool), Ls, Ts)
    if not (np.array_equal(ql, low_qty) and np.array_equal(pl, low_paid)):
        raise SystemExit("low outcome replay mismatch")
    truth = np.empty((2, n, 2))
    for li, (L_, T_) in enumerate(((Ls, Ts), (Li, Ti))):
        q, p = fill(np.ones(n, bool), L_, T_)
        truth[li, :, 0], truth[li, :, 1] = q, p
    # independent price-priority matching validation (both laws, both bids)
    max_cash_diff = 0.0
    for li, (L_, T_) in enumerate(((Ls, Ts), (Li, Ti))):
        for i in range(n):
            hq, hc = two_level_fill(int(L_[i]), int(T_[i]), True)
            lq, lc = two_level_fill(int(L_[i]), int(T_[i]), False)
            if hq != truth[li, i, 0] or lq != low_qty[i]:
                raise SystemExit(f"matcher qty mismatch law={li} i={i}")
            max_cash_diff = max(max_cash_diff, abs(hc / 100 - truth[li, i, 1]), abs(lc / 100 - low_paid[i]))
    if max_cash_diff > 1e-9:
        raise SystemExit(f"matcher cash mismatch {max_cash_diff}")
    # ---- metrics ----
    err = errors(pred, truth)  # [law, arm, event, target]
    pm = point_metrics(err)
    idx = bootstrap_indices(cfg.seed_boot, cfg.n_boot, n)
    idx_sha = hashlib.sha256(np.ascontiguousarray(idx, dtype="<i8").tobytes()).hexdigest()
    stats, boots = bootstrap_all(err, idx)
    g = gate(stats)
    feas = {arm: feasibility(pred[ai, :, 0], pred[ai, :, 1], x, Ls) for ai, arm in enumerate(ARM_KEYS)}
    feas_truth = {law: feasibility(truth[li, :, 0], truth[li, :, 1], x, Ls) for li, law in enumerate(LAW_KEYS)}
    a = {k: i for i, k in enumerate(ARM_KEYS)}
    d_mae = np.stack([np.abs(err[:, a[A_]]) - np.abs(err[:, a[B_]]) for A_, B_ in PAIRS], axis=1)
    # d_mae: [law, pair, event, target]; matched per-group contrast shared - independent: [pair, event, target]
    contrast_group = d_mae[0] - d_mae[1]
    coh = np.stack([pred[ai, :, 1] - (50.0 * Ls + 50.01 * (pred[ai, :, 0] - Ls)) for ai in range(3)])
    ident = np.abs(err[:, :, :, 1] - (50.01 * err[:, :, :, 0] + coh[None])).max()
    # ---- save arrays ----
    save_npz_exclusive(EVAL_DIR / "eval_truth.npz", truth=truth, L=Ls, T_shared=Ts, T_independent=Ti,
                       W_shared=Ts - 65 - 5 * x, W_independent=Ti - 65 - 5 * x,
                       axis_law=np.array(list(LAW_KEYS)), axis_target=np.array(list(TARGET_KEYS)))
    save_npz_exclusive(EVAL_DIR / "eval_per_group.npz", err=err, abs_err=np.abs(err), sq_err=err ** 2,
                       mae_diff=d_mae, mae_diff_contrast_shared_minus_independent=contrast_group,
                       coherence_residual=coh,
                       axis_law=np.array(list(LAW_KEYS)), axis_arm=np.array(list(ARM_KEYS)),
                       axis_target=np.array(list(TARGET_KEYS)),
                       axis_pair=np.array([f"{A_}-{B_}" for A_, B_ in PAIRS]))
    names = sorted(boots)
    save_npz_exclusive(EVAL_DIR / "bootstrap_distributions.npz", names=np.array(names),
                       draws=np.stack([boots[k] for k in names]), first_index_row=idx[0])
    pm_json = {f"{m}/{law}/{tgt}/{arm}": float(pm[m][li, ai, ti])
               for m in pm for li, law in enumerate(LAW_KEYS) for ai, arm in enumerate(ARM_KEYS)
               for ti, tgt in enumerate(TARGET_KEYS)}
    results = {
        **proto, "prefit_receipt_sha256": prefit_sha, "fit_receipt_sha256": fit_sha,
        "sealed_receipt_sha256": sealed_sha, "run_config": cfg.describe(),
        "n_eval_groups": n, "boot": {"seed": cfg.seed_boot, "draws": cfg.n_boot,
                                     "call": f"rng.integers(0,{n},({cfg.n_boot},{n}))",
                                     "index_matrix_sha256_le_int64": idx_sha, "interval": "percentile [5,95], numpy linear"},
        "primary": stats["MAE_reduction/shared/qty/BASE-FULL"],
        "corroborating_cash": stats["MAE_reduction/shared/paid/BASE-FULL"],
        "gate": g, "point_metrics": pm_json, "bootstrap_stats": stats,
        "feasibility_predictions": feas, "feasibility_truth": feas_truth,
        "cash_error_identity_max_abs": float(ident),
        "cash_error_identity": "cash_err = 50.01*qty_err + coherence_residual (residual independent of truth/law)",
        "descriptive_shared_split_point_only": descriptive_shared_split(err, H),
        "matcher_validation": {"n_events": n, "laws": 2, "bids": 2, "qty_exact": True, "max_abs_cash_diff": max_cash_diff},
        "shared_law_W_equals_U_count": int((H < 0.75).sum()),
        "caveat": "Prediction of an alternative fill only; cash error is forecast spend dominated by quantity, not execution savings. Synthetic invented book; no trading claim.",
    }
    with open(EVAL_DIR / "results.json", "x", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    arts = ["eval/eval_truth.npz", "eval/eval_per_group.npz", "eval/bootstrap_distributions.npz", "eval/results.json"]
    rec = {"stage": "run", "created_utc": now_utc(), **proto, "prefit_receipt_sha256": prefit_sha,
           "fit_receipt_sha256": fit_sha, "sealed_receipt_sha256": sealed_sha, "run_config": cfg.describe(),
           "artifact_hashes": {a_: sha256_file(cfg.run_dir / a_) for a_ in arts}, "env": env_info()}
    h = write_exclusive_json(cfg.receipt_dir / "run_receipt.json", rec)
    print("run_receipt sha256", h)
    print(json.dumps({"primary": results["primary"], "cash": results["corroborating_cash"], "gate": g}, indent=2))


def main(argv=None):
    run(parse_args(argv, prog="resid_a.stage2b_score"))


if __name__ == "__main__":
    main()
