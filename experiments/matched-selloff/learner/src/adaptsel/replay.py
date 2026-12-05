"""Training-library replay of frozen NumPy policies (in-sample behaviour diagnostics; NOT evaluation)."""

from __future__ import annotations

import numpy as np

import adapt_policy_np as dep

from . import ledger_np


def replay(policy, X, S, cfg) -> dict:
    P, N = X.shape[0], X.shape[2]
    L = dep.LOOKBACK
    cash = np.full(P, cfg.initial_cash)
    values = np.zeros((P, N))
    eq, hold, cashx, fees, turn, nnz = [], [], [], np.zeros(P), np.zeros(P), []
    peak = np.full(P, cfg.initial_cash)
    mdd = np.zeros(P)
    for d in range(cfg.first_decision, cfg.last_decision + 1):
        out = policy.act_from_inputs(X[:, d - L:d], S[:, d], cash, values)
        a = out["action"]
        if not np.all(np.isfinite(a)):
            raise FloatingPointError(f"nonfinite action at decision {d}")
        eq.append(out["announced_equity"])
        hold.append(a[:, 0] == 1.0)
        cashx.append(a[:, 1] == 1.0)
        nnz.append((a[:, 2:] > 0).sum(-1))
        v_open = values * np.exp(X[:, d, :, 0])
        c2, D, fee = ledger_np.fill_at_open(cash, v_open, a, cfg.fee_rate)
        Vo = cash + v_open.sum(-1)
        turn += np.abs(D - v_open).sum(-1) / Vo
        fees += fee
        for V in (Vo, c2 + D.sum(-1)):
            peak = np.maximum(peak, V)
            mdd = np.maximum(mdd, 1 - V / peak)
        cash, values = c2, D * np.exp(X[:, d, :, 1])
        Vc = cash + values.sum(-1)
        peak = np.maximum(peak, Vc)
        mdd = np.maximum(mdd, 1 - Vc / peak)
    eq = np.stack(eq, 1)
    return {"episodes": P, "decisions": eq.shape[1],
            "mean_announced_equity": float(eq.mean()),
            "mean_announced_equity_by_decision": eq.mean(0).round(6).tolist(),
            "hold_exact_frac": float(np.mean(hold)), "cash_exact_frac": float(np.mean(cashx)),
            "mean_nonzero_stocks": float(np.mean(nnz)), "mean_fees": float(fees.mean()),
            "mean_turnover_sum": float(turn.mean()), "mean_max_drawdown": float(mdd.mean()),
            "in_sample_mean_final_value": float((cash + values.sum(-1)).mean())}
