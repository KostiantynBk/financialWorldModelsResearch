"""Stage 2a: one evaluation draw (official run: PCG64(47102), 2,048 events); predictions sealed before any truth is scored.

Usage (from src/): python -m resid_a.stage2a_predict --run-dir <dir> [...]
"""
import numpy as np

from .config import ARM_KEYS, TARGET_KEYS
from .guards import (env_info, now_utc, save_npz_exclusive, verify_fit, verify_prefit,
                     verify_protocol)
from .market import draw_eval, fill
from .model import predict
from .receipts import sha256_file, write_exclusive_json
from .runtime import RunConfig, parse_args


def run(cfg: RunConfig):
    proto = verify_protocol(cfg)
    _, prefit_sha = verify_prefit(cfg)
    fit_rec, fit_sha = verify_fit(cfg)
    with np.load(cfg.fit_dir / "cell_means.npz", allow_pickle=False) as z:
        means = z["means"].copy()
    write_exclusive_json(cfg.marker_dir / "eval_started.json",
                         {"created_utc": now_utc(), "fit_receipt_sha256": fit_sha, "seed": cfg.seed_eval})
    rng = np.random.Generator(np.random.PCG64(cfg.seed_eval))
    d = draw_eval(rng, cfg.n_eval)
    L = 35 + 5 * d["x"] + d["U"]  # factual low depth (identical in both laws)
    low_qty, low_paid = fill(np.zeros(cfg.n_eval, dtype=bool), L, L)  # low bid: T irrelevant
    # ---- predictor inputs: x, observed factual low qty/paid, frozen means ONLY ----
    pred = predict(d["x"].copy(), low_qty.copy(), low_paid.copy(), means)
    cfg.eval_dir.mkdir(parents=True, exist_ok=True)
    save_npz_exclusive(cfg.eval_dir / "eval_public_inputs.npz", x=d["x"], low_qty=low_qty, low_paid=low_paid)
    save_npz_exclusive(cfg.eval_dir / "eval_predictions_sealed.npz", pred=pred,
                       axis_arm=np.array(list(ARM_KEYS)), axis_target=np.array(list(TARGET_KEYS)))
    save_npz_exclusive(cfg.eval_dir / "eval_scorer_reserved_primitives.npz", U=d["U"], V=d["V"], H=d["H"])
    arts = ["eval/eval_public_inputs.npz", "eval/eval_predictions_sealed.npz",
            "eval/eval_scorer_reserved_primitives.npz"]
    rec = {
        "stage": "sealed_estimates", "created_utc": now_utc(), **proto,
        "prefit_receipt_sha256": prefit_sha, "fit_receipt_sha256": fit_sha,
        "run_config": cfg.describe(), "seed": cfg.seed_eval, "n_eval": cfg.n_eval,
        "artifact_hashes": {a: sha256_file(cfg.run_dir / a) for a in arts},
        "pred_axes": ["arm(BASE,HALF,FULL)", "event", "target(qty,paid)"],
        "predictor_inputs": "x, observed factual low qty, observed factual low cash paid, frozen cell means",
        "truth_scored": False, "env": env_info(),
    }
    h = write_exclusive_json(cfg.eval_dir / "sealed_estimates_receipt.json", rec)
    print("sealed_estimates_receipt sha256", h)


def main(argv=None):
    run(parse_args(argv, prog="resid_a.stage2a_predict"))


if __name__ == "__main__":
    main()
