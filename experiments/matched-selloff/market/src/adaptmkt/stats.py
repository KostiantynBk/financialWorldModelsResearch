"""Episode summaries, prefix-equivalence checks, paired group bootstrap and predeclared screen.

Accounts are laid out group-major: account b = g*5 + branch, branches (P,O,C,P0,O0).
Hidden labels (branch, tau) are used ONLY here, after all actions were produced.
Primary mixture per group = 0.5*P + 0.5*O. Seeds averaged (paired by seed) before bootstrap.
Bootstrap: 5,000 resamples of the 96 whole groups, Generator(PCG64(49017)), 90% percentile.
"""

from __future__ import annotations

import numpy as np

BR = ("P", "O", "C", "P0", "O0")
SHOCKED = (0, 1, 3, 4)
K0, NDEC = 12, 60
CASH0 = 10000.0
BOOT_SEED, BOOT_N = 49017, 5000
ACTION_KEYS = ("keep", "w_cash", "w", "announced_equity", "raw")
OPEN_KEYS = ("nav_open_pre", "nav_open_post")


def episode_summary(tr, tau_acc):
    """Per-account summary arrays [B]. tau_acc: onset per account [B]."""
    B = tr["nav_close"].shape[0]
    rows = np.arange(B)
    seq = np.stack([tr["nav_open_pre"], tr["nav_open_post"], tr["nav_close"]], axis=2).reshape(B, -1)
    seq = np.concatenate([np.full((B, 1), CASH0), seq], axis=1)
    peak = np.maximum.accumulate(seq, axis=1)
    dd_frac = (1.0 - seq / peak).max(axis=1)
    dd_dollar = (peak - seq).max(axis=1)
    jt = np.asarray(tau_acc, dtype=np.int64) - K0          # decision ordinal of k = tau
    idx = np.arange(NDEC)[None, :]

    def win_mean(a, lo, hi):                               # inclusive ordinals relative to tau
        m = (idx >= (jt + lo)[:, None]) & (idx <= (jt + hi)[:, None])
        return (a * m).sum(axis=1) / m.sum(axis=1)

    ae = tr["announced_equity"]
    traded = tr["buy_notional"] + tr["sell_notional"]
    final = tr["nav_close"][:, -1]
    sleeve = tr["stock_close"].sum(axis=2)
    pos = sleeve > 0
    shw = tr["stock_close"] / np.where(pos, sleeve, 1.0)[:, :, None]
    hhi_s = np.where(pos, (shw ** 2).sum(axis=2), 0.0)
    cnt = pos.sum(axis=1)
    return {
        "final_nav": final, "net_pnl": final - CASH0,
        "nav_close_tau": tr["nav_close"][rows, jt],
        "postshock_pnl": final - tr["nav_close"][rows, jt],
        "preshock_pnl": tr["nav_close"][rows, jt - 1] - CASH0,      # through close tau-1
        "mdd_frac": dd_frac, "mdd_dollar": dd_dollar,
        "fees": tr["fee"].sum(axis=1), "traded_notional": traded.sum(axis=1),
        "turnover_sum": tr["turnover"].sum(axis=1),
        "mean_exposure_close": tr["exposure_close"].mean(axis=1),
        "mean_announced_equity": ae.mean(axis=1),
        "mean_hhi_nav_close": tr["hhi_nav_close"].mean(axis=1),
        "mean_maxw_nav_close": tr["maxw_nav_close"].mean(axis=1),
        "mean_hhi_sleeve_when_invested": np.where(cnt > 0, hhi_s.sum(axis=1) / np.maximum(cnt, 1), np.nan),
        "ae_pre": win_mean(ae, -4, 0), "ae_tau1": ae[rows, jt + 1], "ae_post2_6": win_mean(ae, 2, 6),
        "ae_change_tau1": ae[rows, jt + 1] - win_mean(ae, -4, 0),
        "ae_change_post2_6": win_mean(ae, 2, 6) - win_mean(ae, -4, 0),
        "fees_postshock": (tr["fee"] * (idx > jt[:, None])).sum(axis=1),
    }


def prefix_checks(tr, tau_group):
    """Byte-identity across branches of each group.
    All 5 branches: actions through decision tau, open marks through decision tau-1.
    4 shocked branches: actions through decision tau+1, open marks through decision tau.
    Returns violation counts (expected 0)."""
    v5 = vs = 0
    for g, tau in enumerate(np.asarray(tau_group, dtype=np.int64)):
        jt, base = int(tau) - K0, g * 5
        for key in ACTION_KEYS + OPEN_KEYS:
            if key not in tr:
                continue
            a = tr[key]
            act = key in ACTION_KEYS
            s5 = slice(0, jt + 1) if act else slice(0, jt)
            ss = slice(0, jt + 2) if act else slice(0, jt + 1)
            for b in range(1, 5):
                v5 += a[base + b, s5].tobytes() != a[base, s5].tobytes()
            for b in SHOCKED[1:]:
                vs += a[base + b, ss].tobytes() != a[base, ss].tobytes()
    return {"violations_all5_through_tau": int(v5), "violations_shocked_through_tau_plus_1": int(vs)}


def by_branch(summ, G):
    return {k: np.asarray(v).reshape(G, 5) for k, v in summ.items()}


def boot_indices(G):
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    return rng.integers(0, G, size=(BOOT_N, G))


def boot_ci(x, rng_idx):
    """x [G] group values; 90% percentile interval of the mean over resampled whole groups."""
    means = x[rng_idx].mean(axis=1)
    return [float(np.percentile(means, 5)), float(np.percentile(means, 95))]


def primary(x_g5):
    return 0.5 * x_g5[:, 0] + 0.5 * x_g5[:, 1]


def contrast(A_list, B_list, metric, idx):
    """A_list/B_list: by_branch summaries paired by seed (same length) or B_list of length 1."""
    if len(B_list) == 1 and len(A_list) > 1:
        B_list = B_list * len(A_list)
    if len(A_list) != len(B_list):
        raise ValueError("unpaired seed lists")
    diffs = [a[metric] - b[metric] for a, b in zip(A_list, B_list)]       # each [G,5]
    d = np.mean(diffs, axis=0)                                            # seeds averaged first
    prim = primary(d)
    return {
        "primary_mean": float(prim.mean()), "primary_ci90": boot_ci(prim, idx),
        "branch_means": {BR[b]: float(d[:, b].mean()) for b in range(5)},
        "branch_ci90": {BR[b]: boot_ci(d[:, b], idx) for b in range(5)},
        "per_seed_primary_mean": [float(primary(x).mean()) for x in diffs],
        "per_seed_branch_means": [{BR[b]: float(x[:, b].mean()) for b in range(5)} for x in diffs],
    }


def describe(bb_list):
    """Mean over seeds, then groups, per branch and primary mixture; worst account drawdown."""
    def nm(x):  # mean over finite values; None if undefined (e.g. sleeve HHI of a never-invested book)
        x = x[np.isfinite(x)]
        return float(x.mean()) if x.size else None

    out = {}
    for m in bb_list[0]:
        v = np.mean([bb[m] for bb in bb_list], axis=0)
        out[m] = {BR[b]: nm(v[:, b]) for b in range(5)}
        out[m]["primary"] = nm(primary(v))
    worst = np.max([bb["mdd_frac"] for bb in bb_list], axis=0)
    out["worst_mdd_frac"] = {BR[b]: float(worst[:, b].max()) for b in range(5)}
    return out


def screen(I, R, U, idx):
    ir = contrast(I, R, "final_nav", idx)
    iu = contrast(I, U, "final_nav", idx)
    mdd_I = float(np.mean([primary(x["mdd_frac"]) for x in I], axis=0).mean())
    mdd_R = float(np.mean([primary(x["mdd_frac"]) for x in R], axis=0).mean())
    gates = {
        "I_minus_R_primary_lower90_gt_25": ir["primary_ci90"][0] > 25.0,
        "I_minus_U_primary_lower90_gt_25": iu["primary_ci90"][0] > 25.0,
        "mean_mdd_primary_I_minus_R_le_1pp": (mdd_I - mdd_R) * 100.0 <= 1.0,
        "oneoff_mean_I_minus_R_ge_minus50": ir["branch_means"]["O"] >= -50.0,
    }
    return {"I_minus_R": ir, "I_minus_U": iu, "mean_mdd_primary_I": mdd_I,
            "mean_mdd_primary_R": mdd_R, "gates": gates,
            "demonstrated_added_benefit": bool(all(gates.values()))}
