"""Fixed comparison books (no parameters chosen from outcomes)."""

from __future__ import annotations

from decimal import Decimal

from .actions import HOLD
from .numeric import CTX, ONE, ZERO


class CashBook:
    """Never trades: hard HOLD every decision, so $10,000 cash stays $10,000."""

    def __call__(self, ctx):
        return HOLD


class EqualWeightBuyAndHold:
    """At the first decision of the window put the whole book in equal weights across all panel stocks
    (fees solved exactly, zero cash target); hard HOLD (no rebalancing) afterwards."""

    def __call__(self, ctx):
        if ctx.decision_index == ctx.first_decision:
            with CTX:
                w = ONE / Decimal(ctx.n_stocks)
            return (ZERO, ZERO, [w] * ctx.n_stocks)
        return HOLD


class ConstantTarget:
    """Test/demo helper: every decision, move fully (keep=0) to fixed weights."""

    def __init__(self, w_cash, w_stocks, keep=0):
        self.w_cash, self.w_stocks, self.keep = w_cash, list(w_stocks), keep

    def __call__(self, ctx):
        return (self.keep, self.w_cash, self.w_stocks)
