"""One evaluator for both arms: candidate weights on 20-session growth paths -> (log(1+R20), MDD20).

P applies it to sampled joint paths; D's training labels apply it to realized development paths. Weights are set at
the fill and then held (buy-and-hold drift within the horizon; no daily rebalancing). V_0 = 1 at the fill is the
initial peak and every intermediate mark counts. Labels are GROSS: fees enter only through log(1 - f-hat) in U.
"""
from __future__ import annotations

import math

HORIZON = 20


def evaluate(weights, growth_path):
    """weights: list aligned with assets; growth_path: list over steps 1..H of per-asset cumulative growth
    (price relative to the fill, total return). Cash = 1 - sum(weights) earns 0 (placeholder)."""
    cash = 1.0 - sum(weights)
    if cash < -1e-9 or any(w < 0 for w in weights):
        raise ValueError("long-only weights summing to <= 1 required")
    peak, mdd, v = 1.0, 0.0, 1.0
    for g in growth_path:
        v = cash + sum(w * x for w, x in zip(weights, g))
        if v <= 0:
            raise ValueError("non-positive portfolio value on a path")
        if v > peak:
            peak = v
        else:
            mdd = max(mdd, 1.0 - v / peak)
    return math.log(v), mdd


def growth_from_returns(returns_by_step):
    """returns_by_step: list over steps of per-asset simple returns -> cumulative growth per step."""
    out, g = [], None
    for r in returns_by_step:
        g = [1.0 + x for x in r] if g is None else [a * (1.0 + x) for a, x in zip(g, r)]
        out.append(g)
    return out


def bank_estimates(weights, bank):
    """Mean (log(1+R20), MDD20) of one candidate over a path bank."""
    n, s1, s2 = 0, 0.0, 0.0
    for path in bank:
        a, b = evaluate(weights, path)
        s1 += a
        s2 += b
        n += 1
    return s1 / n, s2 / n
