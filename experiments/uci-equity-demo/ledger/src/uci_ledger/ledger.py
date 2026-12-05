"""Self-financing long-only cash/stock ledger with proportional per-side fees.

Fill rule for a target-weight decision executed at weekly open prices ``O``:

    V   = cash + sum_i shares_i * O_i                       (pre-fee value)
    old_i = shares_i * O_i
    v   = V - k * sum_i | w_i * v - old_i |                 (post-cost value)
    new_i = w_i * v,  shares_i' = new_i / O_i,  cash' = v * (1 - sum_i w_i)
    fee = k * sum_i | new_i - old_i |  = V - v

Buys and sales both pay ``k`` times the traded notional; fractional shares; no
borrowing (w_i >= 0, sum w <= 1); no other cash flows (no dividends, no interest).
``g(v) = v + k*sum|w_i v - old_i| - V`` is continuous, piecewise linear with
slope >= 1 - k*sum(w) > 0, so the root is unique.  It is solved exactly segment
by segment and cross-checked by bisection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WEIGHT_SUM_TOL = 1e-12
CROSSCHECK_REL_TOL = 1e-10


class LedgerError(ValueError):
    pass


def validate_weights(w, n: int) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    if w.shape != (n,):
        raise LedgerError(f"weights shape {w.shape} != ({n},)")
    if not np.all(np.isfinite(w)):
        raise LedgerError("weights must be finite")
    if np.any(w < 0.0):
        raise LedgerError("negative weight (short) not allowed")
    s = float(w.sum())
    if s > 1.0 + WEIGHT_SUM_TOL:
        raise LedgerError(f"weights sum {s!r} > 1 (borrowing not allowed)")
    if s > 1.0:  # float-rounding repair only, within 1e-12
        w = w / s
    return w


def _g(v: float, V: float, w: np.ndarray, old: np.ndarray, k: float) -> float:
    return v + k * float(np.abs(w * v - old).sum()) - V


def solve_post_cost_value(V: float, w: np.ndarray, old: np.ndarray, k: float) -> float:
    """Exact piecewise-linear solve of v = V - k*sum|w_i v - old_i|."""
    V = float(V)
    if not (math.isfinite(V) and V > 0.0):
        raise LedgerError(f"pre-fee value must be > 0, got {V!r}")
    if not (0.0 <= k < 1.0):
        raise LedgerError(f"fee rate k={k!r} outside [0, 1)")
    if np.any(old < 0.0):
        raise LedgerError("negative holdings")
    if k == 0.0:
        return V
    pos = w > 0.0
    knots = {0.0, V}
    for b in (old[pos] / w[pos]).tolist():
        if 0.0 < b < V:
            knots.add(b)
    pts = sorted(knots)
    gv = [_g(x, V, w, old, k) for x in pts]
    if gv[0] > 0.0 or gv[-1] < 0.0:  # impossible when cash >= 0 and holdings >= 0
        raise LedgerError("post-cost value not bracketed in [0, V]")
    zero_term = float(old[~pos].sum())
    for a, b, ga, gb in zip(pts, pts[1:], gv, gv[1:]):
        if ga <= 0.0 <= gb:
            if ga == 0.0:
                return a
            if gb == 0.0:
                return b
            mid = 0.5 * (a + b)
            sigma = np.sign(w[pos] * mid - old[pos])
            num = V + k * float((sigma * old[pos]).sum()) - k * zero_term
            den = 1.0 + k * float((sigma * w[pos]).sum())
            return min(max(num / den, a), b)
    raise LedgerError("no root segment found")  # pragma: no cover


def solve_post_cost_value_bisect(V: float, w, old, k: float, iters: int = 200) -> float:
    lo, hi = 0.0, float(V)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _g(mid, V, w, old, k) > 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-15 * max(1.0, V):
            break
    return 0.5 * (lo + hi)


@dataclass
class FillResult:
    pre_value: float
    post_value: float
    fee: float
    old_notional: np.ndarray
    new_notional: np.ndarray
    traded_notional: np.ndarray  # signed: + buy, - sell
    shares_before: np.ndarray
    shares_after: np.ndarray
    cash_before: float
    cash_after: float


class Account:
    def __init__(self, n: int, initial_cash: float):
        if not (math.isfinite(initial_cash) and initial_cash > 0):
            raise LedgerError("initial cash must be > 0")
        self.cash = float(initial_cash)
        self.shares = np.zeros(n, dtype=float)

    def value(self, prices: np.ndarray) -> float:
        return self.cash + float((self.shares * prices).sum())

    def equity_notional(self, prices: np.ndarray) -> np.ndarray:
        return self.shares * prices

    def fill_target(self, w: np.ndarray, prices: np.ndarray, k: float) -> FillResult:
        n = self.shares.shape[0]
        w = validate_weights(w, n)
        prices = np.asarray(prices, dtype=float)
        if prices.shape != (n,) or not np.all(np.isfinite(prices)) or np.any(prices <= 0):
            raise LedgerError("fill prices must be finite, positive, shape (n,)")
        shares_before = self.shares.copy()
        cash_before = self.cash
        old = shares_before * prices
        V = cash_before + float(old.sum())
        v = solve_post_cost_value(V, w, old, k)
        v_b = solve_post_cost_value_bisect(V, w, old, k)
        if abs(v - v_b) > CROSSCHECK_REL_TOL * V:
            raise LedgerError(f"solver disagreement exact={v!r} bisect={v_b!r}")
        new = w * v
        traded = new - old
        fee = k * float(np.abs(traded).sum())
        shares_after = new / prices
        cash_after = v * (1.0 - float(w.sum()))
        if cash_after < 0.0:
            if cash_after < -1e-9 * V:
                raise LedgerError("negative cash after fill")
            cash_after = 0.0
        # Self-financing identity: V = v + fee, cash' = cash + sells - buys - fee.
        if abs((V - fee) - v) > 1e-9 * V:
            raise LedgerError("self-financing identity violated")
        if abs(cash_before - float(traded.sum()) - fee - cash_after) > 1e-9 * V:
            raise LedgerError("cash bookkeeping identity violated")
        self.shares = shares_after
        self.cash = cash_after
        return FillResult(V, v, fee, old, new, traded, shares_before, shares_after.copy(),
                          cash_before, cash_after)


def max_drawdown(marks) -> float:
    """Largest fractional decline from a running peak over the ordered marks."""
    peak = -math.inf
    worst = 0.0
    for m in marks:
        m = float(m)
        if m > peak:
            peak = m
        if peak > 0:
            worst = max(worst, 1.0 - m / peak)
    return worst
