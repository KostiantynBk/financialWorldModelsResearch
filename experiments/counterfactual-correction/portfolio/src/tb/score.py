"""Scoring: per-account metrics, per-group rows, paired group bootstrap, gates.

The episode/market group is the uncertainty unit. Dollars are arithmetic USD."""
import numpy as np

from . import config as K


def max_drawdown(series) -> float:
    s = np.asarray(series, dtype=np.float64)
    peak = np.maximum.accumulate(s)
    return float(np.max((peak - s) / peak))


def mark_series(tr: dict, initial: float = K.INITIAL_CASH) -> np.ndarray:
    """Chronological marks: initial (close 7), then per day open-pre, open-post, close."""
    m = np.stack([tr["nav_open_pre"], tr["nav_open_post"], tr["nav_close"]], axis=1).reshape(-1)
    return np.concatenate([[initial], m])


def account_metrics(tr: dict, C_dec: np.ndarray, initial: float = K.INITIAL_CASH) -> dict:
    """C_dec: closes for t=8..71, shape [64,5]."""
    stock_close = np.sum(tr["shares_post"] * C_dec, axis=1)
    traded = float(np.sum(np.abs(tr["traded_notional"])))
    return {
        "terminal": float(tr["nav_close"][-1]),
        "pnl": float(tr["nav_close"][-1] - initial),
        "fees": float(np.sum(tr["fee"])),
        "maxdd": max_drawdown(mark_series(tr, initial)),
        "maxdd_close": max_drawdown(np.concatenate([[initial], tr["nav_close"]])),
        "traded_dollars": traded,
        "turnover": traded / initial,
        "exposure_close_mean": float(np.mean(stock_close / tr["nav_close"])),
        "exposure_target_mean": float(np.mean(np.sum(tr["target"], axis=1))),
        "n_rotations": int(np.sum(~tr["hold"])),
        "max_abs_conservation_residual": float(np.max(np.abs(tr["conservation_residual"]))),
        "min_cash": float(np.min(tr["cash_post"])),
    }


def changed_targets(tr_a: dict, tr_b: dict, tol: float = K.CHANGED_TARGET_TOL) -> int:
    d = np.max(np.abs(tr_a["target"] - tr_b["target"]), axis=1)
    return int(np.sum(d > tol))


def forecast_mse(forecast_dec: np.ndarray, b_dec: np.ndarray) -> float:
    return float(np.mean((forecast_dec - b_dec) ** 2))


METRICS = ("terminal", "pnl", "fees", "maxdd", "maxdd_close", "traded_dollars", "turnover",
           "exposure_close_mean", "exposure_target_mean", "n_rotations")

# (name, metric, arm_a, arm_b): per group, value = metric[a] - metric[b]
PAIRWISE = [("ON-OFF", "ON", "OFF"), ("CAL-OFF", "CAL", "OFF"), ("ON-CAL", "ON", "CAL"),
            ("OFF-EW", "OFF", "EW"), ("ON-EW", "ON", "EW"), ("CAL-EW", "CAL", "EW"),
            ("OFF-CASH", "OFF", "CASH"), ("ON-CASH", "ON", "CASH"), ("EW-CASH", "EW", "CASH")]


def bootstrap_index(n_groups: int, draws: int = K.BOOT_DRAWS, seed: int = K.BOOT_SEED) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, n_groups, (draws, n_groups))


def ci(x: np.ndarray, idx: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    boot = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "lower90": float(np.percentile(boot, 5)),
            "upper90": float(np.percentile(boot, 95))}


def rmse_ci(mse_a: np.ndarray, mse_b, idx: np.ndarray) -> dict:
    """RMSE pooled over equal-size groups; optional difference a-b."""
    ra = np.sqrt(mse_a.mean())
    ba = np.sqrt(mse_a[idx].mean(axis=1))
    if mse_b is None:
        return {"rmse": float(ra), "lower90": float(np.percentile(ba, 5)),
                "upper90": float(np.percentile(ba, 95))}
    rb = np.sqrt(mse_b.mean())
    bb = np.sqrt(mse_b[idx].mean(axis=1))
    d = ba - bb
    return {"diff": float(ra - rb), "lower90": float(np.percentile(d, 5)),
            "upper90": float(np.percentile(d, 95))}


def summarize(rows: dict, idx: np.ndarray) -> dict:
    """rows[branch][account][metric] -> array[G]; rows[branch]['mse'][arm]; rows[branch]['changed'][..]."""
    out = {"per_branch": {}, "mixture": {}, "contrasts": {}, "forecast_rmse": {}, "changed_targets": {}}
    views = {"P": lambda m, a: rows["P"][a][m], "F": lambda m, a: rows["F"][a][m],
             "MIX": lambda m, a: 0.5 * (rows["P"][a][m] + rows["F"][a][m])}
    for vname, get in views.items():
        block = {}
        for a in K.ALL_ACCOUNTS:
            block[a] = {}
            for m in METRICS:
                x = get(m, a)
                block[a][m] = ci(x, idx)
                if m in ("maxdd", "maxdd_close"):
                    block[a][m]["worst"] = float(np.max(x)) if vname != "MIX" else float(
                        max(np.max(rows["P"][a][m]), np.max(rows["F"][a][m])))
        (out["per_branch"].__setitem__(vname, block) if vname != "MIX"
         else out.__setitem__("mixture", block))
        cblock = {}
        for name, a, b in PAIRWISE:
            cblock[name] = {m: ci(get(m, a) - get(m, b), idx)
                            for m in ("terminal", "fees", "maxdd", "traded_dollars",
                                      "exposure_close_mean", "n_rotations")}
        out["contrasts"][vname] = cblock
    did = ((rows["P"]["ON"]["terminal"] - rows["P"]["OFF"]["terminal"])
           - (rows["F"]["ON"]["terminal"] - rows["F"]["OFF"]["terminal"]))
    out["contrasts"]["DiD_P_minus_F_ON-OFF"] = {"terminal": ci(did, idx)}
    for br in K.BRANCHES:
        mse = rows[br]["mse"]
        out["forecast_rmse"][br] = {a: rmse_ci(mse[a], None, idx) for a in K.ARMS}
        out["forecast_rmse"][br]["ON-OFF"] = rmse_ci(mse["ON"], mse["OFF"], idx)
        out["forecast_rmse"][br]["CAL-OFF"] = rmse_ci(mse["CAL"], mse["OFF"], idx)
        out["forecast_rmse"][br]["ON-CAL"] = rmse_ci(mse["ON"], mse["CAL"], idx)
        out["changed_targets"][br] = {k: {"total": int(np.sum(v)), "mean_per_account": float(np.mean(v)),
                                          "accounts_with_any": int(np.sum(v > 0))}
                                      for k, v in rows[br]["changed"].items()}
    out["gates"] = gates(out)
    return out


def gates(s: dict) -> dict:
    p = s["contrasts"]["P"]["ON-OFF"]["terminal"]["lower90"]
    did = s["contrasts"]["DiD_P_minus_F_ON-OFF"]["terminal"]["lower90"]
    mix_off = s["contrasts"]["MIX"]["ON-OFF"]["terminal"]["lower90"]
    mix_cal = s["contrasts"]["MIX"]["ON-CAL"]["terminal"]["lower90"]
    dd_on = s["mixture"]["ON"]["maxdd"]["mean"]
    dd_off = s["mixture"]["OFF"]["maxdd"]["mean"]
    persistent = bool(p > K.GATE_DOLLARS and did > 0.0)
    general = bool(mix_off > K.GATE_DOLLARS and mix_cal > K.GATE_DOLLARS
                   and 100.0 * dd_on <= 100.0 * dd_off + K.GATE_DD_PP)
    return {"persistent_only": {"passed": persistent, "lower90_P_ON-OFF": p, "lower90_DiD": did,
                                "rule": "lower90(P ON-OFF) > +25 AND lower90(DiD) > 0"},
            "general_pilot": {"passed": general, "lower90_MIX_ON-OFF": mix_off,
                              "lower90_MIX_ON-CAL": mix_cal, "mean_maxdd_pp_MIX_ON": 100.0 * dd_on,
                              "mean_maxdd_pp_MIX_OFF": 100.0 * dd_off,
                              "rule": "lower90(MIX ON-OFF) > +25 AND lower90(MIX ON-CAL) > +25 AND mean MIX maxdd(ON) <= OFF + 1pp"}}
