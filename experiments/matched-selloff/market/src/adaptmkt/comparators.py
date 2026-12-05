"""Frozen external comparators (scorer-owned). Each exposes act(obs, j) on the SAME observation
contract as capsules, except comparators receive the full causal prefix (sessions 0..k-1);
they never receive branch, group, onset or future data. j = decision ordinal 0..59 (only
bh_ew uses it to know its first decision; matched_ew uses it to index the paired record).

cash        : keep=1 every decision (stays $10k cash).
bh_ew       : first decision keep=0, w_i=0.2, w_cash=0; afterwards keep=1 (HOLD).
volew       : every decision keep=0, w_i=e/5, w_cash=1-e, e=min(1, target_vol/sig),
              sig = sqrt(EWMA var) of the equal-stock close-to-close simple return
              r_EW[t] = mean_i(close[t]/close[t-1]-1)  (prev close 100 before session 0);
              var init = mean(r_EW[0..11]^2), then var_t = lam*var_{t-1} + (1-lam)*r_EW[t]^2
              for t >= 12, lam = 0.94; decision k uses sig through close k-1.
              target_vol = median of that sig over all fit-library decisions k=12..71.
              If sig <= target_vol (incl. sig == 0): e = 1 (no division).
matched_ew  : every decision keep=0, w_i=e_k/5, w_cash=1-e_k, e_k = recorded announced equity
              of the paired learned policy (I seed) at the same account/decision.
fixed_ew    : every decision keep=0, w_i=m/5, w_cash=1-m, m = I seed's training-only mean
              announced equity from its manifest, else the predeclared 0.5.
"""

from __future__ import annotations

import numpy as np

LAM = 0.94
WARM = 12
N = 5


def ewma_sigma(close_prefix):
    """close_prefix [B,k,N] with k >= 12 -> sig at close k-1, shape [B]."""
    c = np.asarray(close_prefix, dtype=np.float64)
    B, k, _ = c.shape
    if k < WARM:
        raise ValueError("need at least the 12 warm-up sessions")
    prev = np.concatenate([np.full((B, 1, N), 100.0), c[:, :-1, :]], axis=1)
    rew = (c / prev - 1.0).mean(axis=2)                     # [B,k]
    var = (rew[:, :WARM] ** 2).mean(axis=1)
    for t in range(WARM, k):
        var = LAM * var + (1.0 - LAM) * rew[:, t] ** 2
    return np.sqrt(var)


def ew_action(e):
    e = np.clip(np.asarray(e, dtype=np.float64), 0.0, 1.0)
    B = e.shape[0]
    return {"keep": np.zeros(B), "w_cash": 1.0 - e, "w": np.repeat((e / N)[:, None], N, axis=1)}


class Cash:
    name = "cash"

    def act(self, obs, j):
        B = obs["cash"].shape[0]
        return {"keep": np.ones(B), "w_cash": np.ones(B), "w": np.zeros((B, N))}


class BuyHoldEW:
    name = "bh_ew"

    def act(self, obs, j):
        B = obs["cash"].shape[0]
        if j == 0:
            return {"keep": np.zeros(B), "w_cash": np.zeros(B), "w": np.full((B, N), 1.0 / N)}
        return {"keep": np.ones(B), "w_cash": np.zeros(B), "w": np.full((B, N), 1.0 / N)}


class VolManagedEW:
    name = "volew"

    def __init__(self, target_vol):
        if not (np.isfinite(target_vol) and target_vol > 0):
            raise ValueError("bad target_vol")
        self.target = float(target_vol)

    def equity(self, close_prefix):
        sig = ewma_sigma(close_prefix)
        big = sig > self.target
        return np.where(big, self.target / np.where(big, sig, 1.0), 1.0)

    def act(self, obs, j):
        return ew_action(self.equity(obs["close_win"]))


class MatchedEW:
    def __init__(self, name, equity_path):
        self.name = name
        self.e = np.asarray(equity_path, dtype=np.float64)     # [B,60]

    def act(self, obs, j):
        return ew_action(self.e[:, j])


class FixedEW:
    def __init__(self, name, m):
        self.name, self.m = name, float(m)

    def act(self, obs, j):
        return ew_action(np.full(obs["cash"].shape[0], self.m))


def fit_target_vol(fit_close):
    """Median sig over all fit-library episodes and decisions k=12..71 (fit library only)."""
    fit_close = np.asarray(fit_close, dtype=np.float64)
    vals = [ewma_sigma(fit_close[:, :k, :]) for k in range(WARM, fit_close.shape[1])]
    return float(np.median(np.concatenate(vals)))
