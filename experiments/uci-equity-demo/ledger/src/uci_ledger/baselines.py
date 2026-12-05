"""Non-learned reference policies. All are pure functions of the PolicyContext.

CASH : always HOLD from the all-cash start (value stays at initial cash).
EWH  : first decision targets 1/N in every symbol; every later decision is HOLD.
MOM  : each decision ranks symbols by trailing log(C_{t} / C_{t-L}) at the decision
       close (default L = 4 weekly returns, i.e. 5 closes), keeps those with a
       STRICTLY positive score, orders by score descending then ticker ascending,
       takes up to ``top`` and assigns equal weights (``weight_mode``):
         "equal_selected" -> 1/k each for the k selected (fully invested if k > 0)
         "fixed_slot"     -> 1/top each, unused slots left in cash
       No qualifying symbol -> all-cash target. Targets are re-issued every week
       (weekly rebalance, so drift is traded back at a fee). With fewer than L+1
       closes available MOM returns HOLD (it stays in its starting cash).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .engine import HOLD, PolicyContext

MOM_WEIGHT_MODES = ("equal_selected", "fixed_slot")


def cash_policy(ctx: PolicyContext) -> Any:
    return HOLD


def ewh_policy(ctx: PolicyContext) -> Any:
    if ctx.decision_number == 0:
        n = len(ctx.symbols)
        return np.full(n, 1.0 / n)
    return HOLD


def momentum_scores(closes: np.ndarray, lookback: int) -> np.ndarray:
    return np.log(closes[-1] / closes[-1 - lookback])


def momentum_selection(symbols, scores: np.ndarray, top: int) -> list[int]:
    cand = [i for i in range(len(symbols)) if math.isfinite(scores[i]) and scores[i] > 0.0]
    cand.sort(key=lambda i: (-float(scores[i]), symbols[i]))
    return cand[:top]


def make_momentum_policy(lookback: int = 4, top: int = 5, weight_mode: str = "equal_selected"):
    if lookback < 1 or top < 1:
        raise ValueError("lookback and top must be >= 1")
    if weight_mode not in MOM_WEIGHT_MODES:
        raise ValueError(f"weight_mode must be one of {MOM_WEIGHT_MODES}")

    def mom_policy(ctx: PolicyContext) -> Any:
        if ctx.closes.shape[0] < lookback + 1:
            return HOLD
        scores = momentum_scores(ctx.closes, lookback)
        chosen = momentum_selection(ctx.symbols, scores, top)
        w = np.zeros(len(ctx.symbols))
        if chosen:
            w[chosen] = 1.0 / (len(chosen) if weight_mode == "equal_selected" else top)
        return w

    mom_policy.__name__ = f"mom_L{lookback}_top{top}_{weight_mode}"
    return mom_policy
