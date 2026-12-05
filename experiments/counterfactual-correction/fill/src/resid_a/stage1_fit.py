"""Stage 1: one fit (official run: PCG64(47101), 9,000 events). Writes fit receipt before any eval RNG exists.

Usage (from src/): python -m resid_a.stage1_fit --run-dir <dir from stage0> [...]
Fixture mode by default; official seeds only with --archival-official-rerun.
"""
import numpy as np

from .config import ARM_KEYS, TARGET_KEYS
from .guards import env_info, now_utc, save_npz_exclusive, verify_prefit, verify_protocol
from .market import check_design_invariants, depths, draw_train, fill
from .matcher import two_level_fill
from .model import fit_cell_means
from .receipts import sha256_file, write_exclusive_json
from .runtime import RunConfig, parse_args


def run(cfg: RunConfig):
    proto = verify_protocol(cfg)
    _, prefit_sha = verify_prefit(cfg)
    if (cfg.marker_dir / "eval_started.json").exists() or cfg.eval_dir.exists():
        raise SystemExit("eval already started; refusing to fit")
    # exclusive marker BEFORE the training RNG is created: guarantees a single fit attempt
    write_exclusive_json(cfg.marker_dir / "fit_started.json",
                         {"created_utc": now_utc(), "prefit_receipt_sha256": prefit_sha, "seed": cfg.seed_train})
    rng = np.random.Generator(np.random.PCG64(cfg.seed_train))
    d = draw_train(rng, cfg.n_train)
    L, T = depths(d["x"], d["U"], d["V"], d["H"], shared=(d["regime"] == 1))
    check_design_invariants(L, T)
    qty, paid = fill(d["bid"] == 1, L, T)
    # independent price-priority validation of each factual fill
    max_cash_diff = 0.0
    for i in range(cfg.n_train):
        fq, fc = two_level_fill(int(L[i]), int(T[i]), bool(d["bid"][i] == 1))
        if fq != qty[i]:
            raise SystemExit(f"matcher qty mismatch at {i}")
        max_cash_diff = max(max_cash_diff, abs(fc / 100.0 - paid[i]))
    if max_cash_diff > 1e-9:
        raise SystemExit(f"matcher cash mismatch {max_cash_diff}")
    # ---- the model sees only the factual tuple ----
    x_f, bid_f, qty_f, paid_f = d["x"].copy(), d["bid"].copy(), qty.copy(), paid.copy()
    means, counts = fit_cell_means(x_f, bid_f, qty_f, paid_f)
    cfg.fit_dir.mkdir(parents=True, exist_ok=True)
    save_npz_exclusive(cfg.fit_dir / "training_factual.npz", x=x_f, bid=bid_f, qty=qty_f, paid=paid_f)
    save_npz_exclusive(cfg.fit_dir / "training_scorer_audit_only.npz",
                       U=d["U"], V=d["V"], H=d["H"], regime=d["regime"], L=L, T=T)
    save_npz_exclusive(cfg.fit_dir / "cell_means.npz", means=means, counts=counts,
                       axis_x=np.array([-1, 0, 1]), axis_bid=np.array(["low", "high"]),
                       axis_target=np.array(list(TARGET_KEYS)))
    means_json = {f"x={xv}/{b}/{t}": float(means[xi, bi, ti])
                  for xi, xv in enumerate((-1, 0, 1)) for bi, b in enumerate(("low", "high"))
                  for ti, t in enumerate(TARGET_KEYS)}
    counts_json = {f"x={xv}/{b}": int(counts[xi, bi])
                   for xi, xv in enumerate((-1, 0, 1)) for bi, b in enumerate(("low", "high"))}
    arts = ["fit/training_factual.npz", "fit/training_scorer_audit_only.npz", "fit/cell_means.npz"]
    rec = {
        "stage": "fit", "created_utc": now_utc(), **proto, "prefit_receipt_sha256": prefit_sha,
        "run_config": cfg.describe(), "seed": cfg.seed_train, "n_train": cfg.n_train,
        "artifact_hashes": {a: sha256_file(cfg.run_dir / a) for a in arts},
        "cell_means": means_json, "cell_counts": counts_json,
        "means_array_axes": ["x(-1,0,1)", "bid(low,high)", "target(qty,paid)"],
        "regime_counts": {"shared": int((d["regime"] == 1).sum()), "independent": int((d["regime"] == 0).sum())},
        "matcher_validation": {"n": cfg.n_train, "qty_exact": True, "max_abs_cash_diff": max_cash_diff},
        "model_inputs": "factual (x, bid, qty, paid) only",
        "eval_seed_initialized": False, "eval_seed": cfg.seed_eval, "arms": list(ARM_KEYS),
        "env": env_info(),
    }
    h = write_exclusive_json(cfg.fit_dir / "fit_receipt.json", rec)
    print("fit_receipt sha256", h)
    print(means_json)


def main(argv=None):
    run(parse_args(argv, prog="resid_a.stage1_fit"))


if __name__ == "__main__":
    main()
