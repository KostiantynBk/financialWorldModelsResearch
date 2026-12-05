"""Independent float64 cross-check ledger (different root finder: bisection).

Same economics as ``ledger_decimal`` but written separately on plain floats so a
coding slip in one is unlikely to be mirrored in the other. The runner compares
every mark of the two ledgers and reports the maximum absolute difference.
"""

from __future__ import annotations

from typing import Sequence


def _pool(H: Sequence[float], C: float, keep: float, w: Sequence[float], c: float) -> float:
    rest = 1.0 - keep
    P = rest * (sum(H) + C)
    if P <= 0.0:
        return 0.0
    R = [rest * h for h in H]

    def g(y: float) -> float:
        return y + c * sum(abs(wi * y - ri) for wi, ri in zip(w, R)) - P

    lo, hi = 0.0, P  # g(0) <= 0 <= g(P)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if g(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fill(shares: Sequence[float], cash: float, opens: Sequence[float], keep: float,
         w_cash: float, w: Sequence[float], c: float):
    """Return (shares_after, cash_after, value_pre, value_post, fee)."""
    H = [s * o for s, o in zip(shares, opens)]
    value_pre = sum(H) + cash
    if keep == 1.0:
        return list(shares), cash, value_pre, value_pre, 0.0
    Y = _pool(H, cash, keep, w, c)
    new_shares = [keep * s + wi * Y / o for s, wi, o in zip(shares, w, opens)]
    fee = c * sum(abs(n - s) * o for n, s, o in zip(new_shares, shares, opens))
    cash_after = keep * cash + w_cash * Y
    value_post = sum(n * o for n, o in zip(new_shares, opens)) + cash_after
    return new_shares, cash_after, value_pre, value_post, fee


def mark(shares: Sequence[float], cash: float, prices: Sequence[float]) -> float:
    return sum(s * p for s, p in zip(shares, prices)) + cash
