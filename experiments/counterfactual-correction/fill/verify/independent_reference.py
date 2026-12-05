"""Independent reference for Test A (same order, alternative bid). Does not import `resid_a`.

Adapted for this release from the navigator's audit script. It re-derives the liquidity law with
integer-cent price-level matching, refits the six cell means, rebuilds BASE/FULL/HALF predictions,
replays both potential fills and recomputes MAE/RMSE and paired percentile intervals. It then
compares those numbers with the arrays and `results.json` written by the `resid_a` stages in a run
directory.

Portable default: the invented fixture seeds/sizes used by the tests (901/902/903; 600/64/300).
The completed study's seeds/sizes are refused here unless `--archival-official-rerun` is given;
that flag re-draws the official synthetic market and is NOT authorized by this release.

    python verify/independent_reference.py --population          # analytic check only, no RNG
    python verify/independent_reference.py --run-dir <fixture run directory>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

OFFICIAL = dict(seed_train=47101, seed_eval=47102, seed_boot=47103, n_train=9000, n_eval=2048, n_boot=5000)
FIXTURE = dict(seed_train=901, seed_eval=902, seed_boot=903, n_train=600, n_eval=64, n_boot=300)
ARMS = ("BASE", "FULL", "HALF")
LAWS = ("shared", "independent")
TARGETS = ("shares", "cash_paid_USD")


def population() -> dict:
    """Exact share MAE under known conditional means (no sampling)."""
    u = np.arange(-12, 13)
    e_abs = float(np.mean(np.abs(u)))
    e_diff = float(np.mean(np.abs(u[:, None] - u)))
    return {"base_mae_shares": e_abs, "full_mae_shares_shared_law": 0.25 * e_diff,
            "full_mae_shares_independent_law": e_diff, "analytical_only": True}


def primitives(seed, n, train=False):
    r = np.random.Generator(np.random.PCG64(seed))
    x = r.integers(-1, 2, n)
    u, v = (r.integers(-12, 13, n) for _ in range(2))
    h = r.random(n)
    reg = r.integers(0, 2, n) if train else None
    bid = r.integers(0, 2, n) if train else None
    return x, u, v, h, reg, bid


def replay(x, u, v, h, shared, high):
    """Price-level matching in integer cents; the 100-share budget is in shares, not cash."""
    base = 35 + 5 * x + u
    upper = 65 + 5 * x + np.where(shared & (h < 0.75), u, v)
    a, b = base, upper - base
    assert b.min() >= 6 and (a + b).max() <= 100
    take1 = np.minimum(a, 100)
    take2 = np.where(high, np.minimum(b, 100 - take1), 0)
    return np.stack([take1 + take2, (5000 * take1 + 5001 * take2) / 100], axis=-1)


def interval(d, idx):
    m = d[idx].mean(axis=-1)
    return {"mean": float(d.mean()), "lo90": float(np.percentile(m, 5)), "hi90": float(np.percentile(m, 95))}


def reference(p) -> tuple:
    x, u, v, h, r, q = primitives(p["seed_train"], p["n_train"], True)
    obs = replay(x, u, v, h, r == 1, q == 1)
    means = np.array([[obs[(x == xx) & (q == yy)].mean(axis=0) for yy in (0, 1)] for xx in (-1, 0, 1)])
    xc, uc, vc, hc, _, _ = primitives(p["seed_eval"], p["n_eval"])
    fact = replay(xc, uc, vc, hc, False, False)
    truth = np.stack([replay(xc, uc, vc, hc, True, True), replay(xc, uc, vc, hc, False, True)], axis=1)
    base = means[xc + 1, 1]
    resid = fact - means[xc + 1, 0]
    pred = np.stack([base, base + resid, base + 0.5 * resid], axis=1)  # [event, arm, target]
    err = pred[:, None, :, :] - truth[:, :, None, :]                   # [event, law, arm, target]
    ab = np.abs(err)
    idx = np.random.Generator(np.random.PCG64(p["seed_boot"])).integers(0, p["n_eval"], (p["n_boot"], p["n_eval"]))
    metrics, contrasts = {}, {}
    for b, law in enumerate(LAWS):
        metrics[law] = {a: {t: {"mae": float(ab[:, b, j, i].mean()), "rmse": float(np.sqrt(np.mean(err[:, b, j, i] ** 2)))}
                            for i, t in enumerate(TARGETS)} for j, a in enumerate(ARMS)}
        contrasts[law] = {f"BASE_minus_{ARMS[j]}_{t}": interval(ab[:, b, 0, k] - ab[:, b, j, k], idx)
                          for j in (1, 2) for k, t in enumerate(TARGETS)}
    c = contrasts["shared"]
    gate = bool(c["BASE_minus_FULL_shares"]["lo90"] > 1 and c["BASE_minus_FULL_cash_paid_USD"]["lo90"] > 50)
    rep = {"metrics": metrics, "contrasts": contrasts, "material_prediction_gate": gate, "cell_means": means.tolist()}
    arrays = {"fit_x": x, "fit_bid": q, "fit_factual": obs, "fit_cell": means, "x": xc, "U": uc, "V": vc, "H": hc,
              "factual": fact, "truth": truth, "pred": pred, "error": err}
    return rep, arrays


def compare_run(run_dir: Path, p: dict, tol=1e-8) -> dict:
    """Compare a resid_a run directory with this reference; raises AssertionError on mismatch."""
    ref, arr = reference(p)
    worst = {}

    def chk(k, a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        assert a.shape == b.shape, (k, a.shape, b.shape)
        worst[k] = float(np.abs(a - b).max()) if a.size else 0.0
        assert worst[k] < tol, (k, worst[k])

    def data(rel):
        with np.load(run_dir / rel, allow_pickle=False) as z:
            return dict(z)

    tr = data("fit/training_factual.npz")
    chk("train_x", tr["x"], arr["fit_x"])
    chk("train_bid", tr["bid"], arr["fit_bid"])
    chk("train_outcome", np.stack([tr["qty"], tr["paid"]], axis=-1), arr["fit_factual"])
    chk("cell_means", data("fit/cell_means.npz")["means"], arr["fit_cell"])
    ev = data("eval/eval_public_inputs.npz")
    chk("eval_x", ev["x"], arr["x"])
    chk("factual_low", np.stack([ev["low_qty"], ev["low_paid"]], axis=-1), arr["factual"])
    sealed = data("eval/eval_predictions_sealed.npz")
    order = [list(sealed["axis_arm"]).index(a) for a in ARMS]
    chk("predictions", sealed["pred"][order].transpose(1, 0, 2), arr["pred"])
    chk("truth", data("eval/eval_truth.npz")["truth"].transpose(1, 0, 2), arr["truth"])
    chk("per_group_errors", data("eval/eval_per_group.npz")["err"][:, order].transpose(2, 0, 1, 3), arr["error"])
    off = json.loads((run_dir / "eval/results.json").read_text(encoding="utf-8"))
    assert off["gate"]["material_prediction_gain_shared"] == ref["material_prediction_gate"]
    for law in LAWS:
        for arm in ARMS:
            for mine, theirs in (("shares", "qty"), ("cash_paid_USD", "paid")):
                for key in ("mae", "rmse"):
                    chk(f"{law}/{arm}/{mine}/{key}", ref["metrics"][law][arm][mine][key],
                        off["point_metrics"][f"{key.upper()}/{law}/{theirs}/{arm}"])
                if arm != "BASE":
                    x = off["bootstrap_stats"][f"MAE_reduction/{law}/{theirs}/BASE-{arm}"]
                    y = ref["contrasts"][law][f"BASE_minus_{arm}_{mine}"]
                    chk(f"CI/{law}/{arm}/{mine}", [y["mean"], y["lo90"], y["hi90"]],
                        [x["point"], x["lower90"], x["upper90"]])
    return {"checks": len(worst), "largest_discrepancy": max(worst.values()), "gate": ref["material_prediction_gate"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--population", action="store_true", help="print the analytic population check and exit")
    ap.add_argument("--run-dir", type=Path, help="resid_a run directory to compare (fixture mode by default)")
    ap.add_argument("--archival-official-rerun", action="store_true",
                    help="use the completed study's seeds/sizes (re-draws the official synthetic market; not authorized by default)")
    a = ap.parse_args(argv)
    if a.population or a.run_dir is None:
        print(json.dumps(population(), indent=2))
        return
    p = OFFICIAL if a.archival_official_rerun else FIXTURE
    print(json.dumps(compare_run(a.run_dir, p), indent=2))


if __name__ == "__main__":
    sys.exit(main())
