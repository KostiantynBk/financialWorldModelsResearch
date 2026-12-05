"""Independent exact-rational reference for one fill (no torch, no floats).

Used only by tests/audits to check ``ledger.execute_at_open``. Solves the
sleeve fee equation by enumerating linear pieces between breakpoints.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Sequence


def _h(y, keep, a, H, V, c):
    one_m = 1 - keep
    return one_m * y + c * sum(abs(ai * y - one_m * Hi) for ai, Hi in zip(a, H)) - one_m * V


def exact_fill(
    cash: Fraction,
    H: Sequence[Fraction],
    keep: Fraction,
    a_cash: Fraction,
    a: Sequence[Fraction],
    c: Fraction,
):
    """Return dict(cash, values, fee, traded, y) as Fractions."""
    if keep + a_cash + sum(a) != 1 or keep < 0 or a_cash < 0 or any(x < 0 for x in a):
        raise ValueError("action must lie on the simplex")
    V = cash + sum(H)
    one_m = 1 - keep
    if one_m == 0:
        y = V
    else:
        pts = sorted({one_m * Hi / ai for ai, Hi in zip(a, H) if ai > 0})
        # h is continuous, strictly increasing, piecewise linear; locate the root.
        edges = [Fraction(0)] + [p for p in pts if p > 0]
        y = None
        for lo, hi in zip(edges, edges[1:] + [None]):
            probe = (lo + hi) / 2 if hi is not None else lo + 1
            s = [(1 if ai * probe - one_m * Hi > 0 else -1 if ai * probe - one_m * Hi < 0 else 0) for ai, Hi in zip(a, H)]
            num = one_m * V + c * sum(si * one_m * Hi for si, Hi in zip(s, H))
            den = one_m + c * sum(si * ai for si, ai in zip(s, a))
            cand = num / den
            if cand >= lo and (hi is None or cand <= hi):
                y = cand
                break
        if y is None:
            raise RuntimeError("no root found")
        if _h(y, keep, a, H, V, c) != 0:
            raise RuntimeError("root check failed")
    D = [keep * Hi + ai * y for ai, Hi in zip(a, H)]
    traded = [Di - Hi for Di, Hi in zip(D, H)]
    fee = c * sum(abs(t) for t in traded)
    cash_post = keep * cash + a_cash * y
    return {"cash": cash_post, "values": D, "fee": fee, "traded": traded, "y": y}
