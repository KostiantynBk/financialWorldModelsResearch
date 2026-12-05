"""Vectorized float64 ledger: exact fee + kept-in-kind ('sleeve') fill at the open.

For each account b (all arrays batched over B):
    H_i = shares_i * open_i,  C = cash,  V = sum(H) + C              (pre-fill NAV at open)
    keep kappa of every share and of cash in kind: no trade, no fee
    D_i = kappa*H_i + w_i*Y    (final stock dollars), cash_target = kappa*C + w_cash*Y
    Y >= 0 solves  Y + c*sum_i |w_i*Y - (1-kappa)*H_i| = (1-kappa)*V   (exact self-financing)
f(Y) is piecewise linear, slope >= 1 - c > 0; root located on sorted breakpoints
(1-kappa)H_i/w_i and interpolated linearly (exact up to float rounding).
Booked cash = C - sum(dshares*open) - fee  (actual cash flow); identity residual vs target reported.
Long-only, no leverage, no shorting, no spread/impact/interest. Price-taker: prices are inputs.
"""

from __future__ import annotations

import numpy as np

FEE = 0.001
NEG_CASH_TOL = 1e-7     # dollars; below this -> error (never silently repaired)


def solve_pool(H, C, keep, w, c=FEE):
    """Vectorized exact root Y [B]."""
    H = np.asarray(H, dtype=np.float64)
    rest = 1.0 - keep
    V = H.sum(axis=1) + C
    Pp = rest * V
    R = rest[:, None] * H
    pos = w > 0.0
    safe_w = np.where(pos, w, 1.0)
    bp = np.where(pos, R / safe_w, np.inf)
    B = H.shape[0]
    # candidates: 0, breakpoints, and a +inf sentinel so a root beyond every breakpoint is found
    cand = np.sort(np.concatenate([np.zeros((B, 1)), bp, np.full((B, 1), np.inf)], axis=1), axis=1)
    finite = np.isfinite(cand)
    cz = np.where(finite, cand, 0.0)
    fvals = cz + c * np.abs(w[:, None, :] * cz[:, :, None] - R[:, None, :]).sum(axis=2) - Pp[:, None]
    fvals = np.where(finite, fvals, np.inf)
    idx = np.argmax(fvals >= 0.0, axis=1)               # first candidate with f >= 0 (always exists)
    rows = np.arange(H.shape[0])
    Y = np.zeros(H.shape[0])
    lo_idx = np.maximum(idx - 1, 0)
    lo, flo = cz[rows, lo_idx], fvals[rows, lo_idx]
    hi, fhi = cz[rows, idx], fvals[rows, idx]
    beyond = ~finite[rows, idx]                          # root beyond the last finite breakpoint
    slope_last = 1.0 + c * np.where(pos, w, 0.0).sum(axis=1)
    interior = (idx > 0) & ~beyond
    denom = np.where(interior, fhi - flo, 1.0)
    Y = np.where(interior, lo - flo * (hi - lo) / denom, Y)
    Y = np.where(beyond, lo - flo / slope_last, Y)
    Y = np.where(idx == 0, cz[:, 0], Y)                  # f(0) >= 0 only when rest*V == 0
    return np.maximum(Y, 0.0)


def fill(shares, cash, opens, keep, w_cash, w, c=FEE):
    """Batched fill. Returns dict of arrays."""
    shares = np.asarray(shares, dtype=np.float64)
    opens = np.asarray(opens, dtype=np.float64)
    if not np.all(opens > 0.0):
        raise ValueError("non-positive open price")
    H = shares * opens
    V = H.sum(axis=1) + cash
    Y = solve_pool(H, cash, keep, w, c)
    new_shares = keep[:, None] * shares + w * Y[:, None] / opens
    hold = keep == 1.0
    new_shares = np.where(hold[:, None], shares, new_shares)   # exact HOLD: zero trades
    dsh = new_shares - shares
    traded = np.abs(dsh) * opens
    fee = c * traded.sum(axis=1)
    cash_new = cash - (dsh * opens).sum(axis=1) - fee
    target_cash = np.where(hold, cash, keep * cash + w_cash * Y)
    if np.any(cash_new < -NEG_CASH_TOL):
        raise ValueError(f"negative cash {cash_new.min()}")
    stock_after = new_shares * opens
    V_post = stock_after.sum(axis=1) + cash_new
    return {
        "Y": Y, "shares_after": new_shares, "cash_after": cash_new, "dshares": dsh,
        "stock_before": H, "stock_after": stock_after, "fee": fee,
        "buy_notional": np.where(dsh > 0, traded, 0.0).sum(axis=1),
        "sell_notional": np.where(dsh < 0, traded, 0.0).sum(axis=1),
        "nav_open_pre": V, "nav_open_post": V_post,
        "identity_residual": cash_new - target_cash,
        "selffinance_residual": V_post + fee - V,
    }


def announced_equity(shares, cash, close_prev, keep, w_cash):
    """1 - kappa*cashweight_prevclose - (1-kappa)*w_cash, from last-close book and the action."""
    nav = (shares * close_prev).sum(axis=1) + cash
    if not np.all(nav > 0.0):
        raise ValueError("non-positive NAV at previous close")
    cw = cash / nav
    return 1.0 - keep * cw - (1.0 - keep) * w_cash, cw, nav
