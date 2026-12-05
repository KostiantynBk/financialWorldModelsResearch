"""NumPy mirror of the kept-in-kind sleeve ledger (used for training-library replay diagnostics).

Same equations as ledger_torch (sign pattern by contraction fixed point, then the
closed form on the active linear piece). keep == 1 -> no trade, no fee.
"""

from __future__ import annotations

import numpy as np

FEE_RATE = 0.001


def fill_at_open(cash, values_open, action, fee_rate=FEE_RATE, max_iter=200):
    keep, a_cash, a_s = action[:, 0], action[:, 1], action[:, 2:]
    V = cash + values_open.sum(-1)
    one_m = np.clip(1.0 - keep, 0.0, None)
    active = one_m > 0
    safe = np.where(active, one_m, 1.0)
    H_r = one_m[:, None] * values_open
    y = V.copy()
    scale = np.maximum(np.abs(V), 1.0)
    for _ in range(max_iter):
        y_new = V - fee_rate / safe * np.abs(a_s * y[:, None] - H_r).sum(-1)
        done = bool(np.all(np.abs(y_new - y) <= 1e-15 * scale))
        y = y_new
        if done:
            break
    s = np.sign(a_s * y[:, None] - H_r)
    num = one_m * (V + fee_rate * (s * values_open).sum(-1))
    den = one_m + fee_rate * (s * a_s).sum(-1)
    y = np.where(active, num / np.where(active, den, 1.0), V)
    D = keep[:, None] * values_open + a_s * y[:, None]
    cash_post = keep * cash + a_cash * y
    fee = fee_rate * np.abs(D - values_open).sum(-1)
    return cash_post, D, fee


def step(cash, values_prev_close, action, gap, body, fee_rate=FEE_RATE):
    """gap/body [P, N] log returns of session k. Returns (cash, values at close, fee, values at open pre-fill)."""
    v_open = values_prev_close * np.exp(gap)
    c, D, fee = fill_at_open(cash, v_open, action, fee_rate)
    return c, D * np.exp(body), fee, v_open
