"""Scorer for Test A. Truth arrays are used only here, never by the predictor.

Array conventions
  pred  [arm(BASE,HALF,FULL), event, target(qty,paid)]
  truth [law(shared,independent), event, target(qty,paid)]  (alternative high-bid outcome)
  err   [law, arm, event, target] = pred - truth (signed)
Uncertainty unit: the individual evaluation event (market group); both laws are evaluated on the
same group, so all contrasts are paired. Percentile bootstrap, 90% interval = [5th, 95th].
"""
import numpy as np

from .config import (ARM_KEYS, CI_HIGH_PCT, CI_LOW_PCT, GATE_CASH, GATE_SHARES, LAW_KEYS,
                     PRICE_HIGH, PRICE_LOW, TARGET_KEYS)

PAIRS = (("BASE", "FULL"), ("BASE", "HALF"), ("HALF", "FULL"))


def errors(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    return pred[None, :, :, :] - truth[:, None, :, :]


def point_metrics(err):
    return {
        "MAE": np.abs(err).mean(axis=2),
        "RMSE": np.sqrt((err ** 2).mean(axis=2)),
        "bias": err.mean(axis=2),
    }


def bootstrap_indices(seed: int, n_boot: int, n: int):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, n, (n_boot, n))


def ci90(b):
    lo, hi = np.percentile(np.asarray(b, dtype=np.float64), [CI_LOW_PCT, CI_HIGH_PCT])
    return float(lo), float(hi)


def _stat(point, boot):
    lo, hi = ci90(boot)
    return {"point": float(point), "lower90": lo, "upper90": hi}


def bootstrap_all(err, idx):
    """Return (stats dict, boot dict of named 1-D bootstrap distributions)."""
    a = {k: i for i, k in enumerate(ARM_KEYS)}
    stats, boots = {}, {}
    absb, sqb = np.abs(err), err ** 2
    for li, law in enumerate(LAW_KEYS):
        for ti, tgt in enumerate(TARGET_KEYS):
            for arm in ARM_KEYS:
                ae = absb[li, a[arm], :, ti]
                se = sqb[li, a[arm], :, ti]
                for name, pt, bt in (
                    (f"MAE/{law}/{tgt}/{arm}", ae.mean(), ae[idx].mean(axis=1)),
                    (f"RMSE/{law}/{tgt}/{arm}", np.sqrt(se.mean()), np.sqrt(se[idx].mean(axis=1))),
                ):
                    stats[name] = _stat(pt, bt)
                    boots[name] = bt
            for A_, B_ in PAIRS:
                d = absb[li, a[A_], :, ti] - absb[li, a[B_], :, ti]
                name = f"MAE_reduction/{law}/{tgt}/{A_}-{B_}"
                bt = d[idx].mean(axis=1)
                stats[name] = _stat(d.mean(), bt)
                boots[name] = bt
                sA, sB = sqb[li, a[A_], :, ti], sqb[li, a[B_], :, ti]
                name = f"RMSE_reduction/{law}/{tgt}/{A_}-{B_}"
                bt = np.sqrt(sA[idx].mean(axis=1)) - np.sqrt(sB[idx].mean(axis=1))
                stats[name] = _stat(np.sqrt(sA.mean()) - np.sqrt(sB.mean()), bt)
                boots[name] = bt
    # matched shared-vs-independent contrasts of the reductions (same groups, same predictions)
    for tgt in TARGET_KEYS:
        for A_, B_ in PAIRS:
            for kind in ("MAE_reduction", "RMSE_reduction"):
                s, i = f"{kind}/shared/{tgt}/{A_}-{B_}", f"{kind}/independent/{tgt}/{A_}-{B_}"
                name = f"{kind}_contrast_shared_minus_independent/{tgt}/{A_}-{B_}"
                bt = boots[s] - boots[i]
                stats[name] = _stat(stats[s]["point"] - stats[i]["point"], bt)
                boots[name] = bt
    return stats, boots


def gate(stats):
    q = stats["MAE_reduction/shared/qty/BASE-FULL"]
    p = stats["MAE_reduction/shared/paid/BASE-FULL"]
    q_ok = q["lower90"] > GATE_SHARES
    p_ok = p["lower90"] > GATE_CASH
    ind = stats["MAE_reduction/independent/qty/BASE-FULL"]
    indp = stats["MAE_reduction/independent/paid/BASE-FULL"]
    return {
        "rule": "economically material prediction gain in shared law iff lower90(MAE_BASE-MAE_FULL, shares) > 1 AND lower90(same, cash $) > 50",
        "shares_lower90": q["lower90"], "shares_pass": bool(q_ok),
        "cash_lower90": p["lower90"], "cash_pass": bool(p_ok),
        "material_prediction_gain_shared": bool(q_ok and p_ok),
        "independent_law_FULL_deteriorates_vs_BASE_point_qty": bool(ind["point"] < 0),
        "independent_law_FULL_deteriorates_vs_BASE_point_paid": bool(indp["point"] < 0),
        "independent_law_FULL_worse_upper90_below_zero_qty": bool(ind["upper90"] < 0),
        "independent_law_FULL_worse_upper90_below_zero_paid": bool(indp["upper90"] < 0),
    }


def coherent_cash(L, q):
    """High-bid cash implied by quantity q given factual low depth L: 50L + 50.01(q-L)."""
    L = np.asarray(L, dtype=np.float64)
    return PRICE_LOW * L + PRICE_HIGH * (np.asarray(q, dtype=np.float64) - L)


def feasibility(q, p, x, L):
    """Feasibility / physical-consistency diagnostics for one set of high-bid (q, p) values.

    Uses design knowledge (scorer side only); never fed back into predictions.
    Identity: cash_err = 50.01*qty_err + coherence_residual, where the residual does not depend on truth.
    """
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    x = np.asarray(x, dtype=np.int64)
    Lf = np.asarray(L, dtype=np.float64)
    r = p - coherent_cash(Lf, q)
    n = int(q.size)
    return {
        "n": n,
        "n_nonfinite": int((~np.isfinite(q) | ~np.isfinite(p)).sum()),
        "n_qty_noninteger": int((q != np.round(q)).sum()),
        "n_qty_below_factual_low_L": int((q < Lf).sum()),
        "n_qty_below_L_plus_6": int((q < Lf + 6).sum()),
        "n_qty_above_100": int((q > 100).sum()),
        "n_qty_outside_T_support_given_x": int(((q < 53 + 5 * x) | (q > 77 + 5 * x)).sum()),
        "n_cash_below_50L_plus_6x50.01": int((p < PRICE_LOW * Lf + PRICE_HIGH * 6).sum()),
        "n_cash_outside_50q_to_50.01q": int(((p < PRICE_LOW * q) | (p > PRICE_HIGH * q)).sum()),
        "coherence_residual_mean": float(r.mean()),
        "coherence_residual_mean_abs": float(np.abs(r).mean()),
        "coherence_residual_max_abs": float(np.abs(r).max()),
        "coherence_residual_mean_abs_share_equiv": float(np.abs(r).mean() / PRICE_HIGH),
        "qty_min": float(q.min()), "qty_max": float(q.max()),
        "cash_min": float(p.min()), "cash_max": float(p.max()),
    }


def descriptive_shared_split(err, H):
    """Point-only descriptive MAE in the shared law split by W=U (H<.75) vs W=V. No inference."""
    from .config import SHARED_PROB
    H = np.asarray(H)
    out = {}
    for name, m in (("W_equals_U_H_lt_0.75", H < SHARED_PROB), ("W_equals_V_H_ge_0.75", H >= SHARED_PROB)):
        out[name] = {"n": int(m.sum())}
        for ai, arm in enumerate(ARM_KEYS):
            for ti, tgt in enumerate(TARGET_KEYS):
                out[name][f"MAE/{tgt}/{arm}"] = float(np.abs(err[0, ai, m, ti]).mean())
    return out
