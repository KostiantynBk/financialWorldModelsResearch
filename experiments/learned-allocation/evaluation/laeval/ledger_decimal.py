"""Primary realized ledger in 60-digit Decimal.

Fill convention ("sleeve"), applied at the open of the decision's fill session:

    H_i = shares_i * open_i,  C = cash,  V = sum(H) + C
    keep κ of every position and of cash in kind (no trade, no fee)
    reallocate the rest: final stock $ D_i = κ H_i + w_i Y,  final cash = κ C + w_cash Y
    Y >= 0 solves   Y + c * sum_i |D_i - H_i| = (1 - κ) V      (self-financing, exact)

``c`` is the one-way fee rate on actual traded stock notional
``|Δshares_i| * open_i`` (cash is never charged). ``f(Y) = Y + c Σ|w_i Y - (1-κ)H_i|
- (1-κ)V`` is piecewise linear with slope >= 1 - c > 0, so the root is unique; it
is found exactly by scanning the sorted breakpoints ``(1-κ)H_i / w_i``.

Booked cash is the actual cash flow ``C - Σ Δshares_i·open_i - fee``; its
difference from the target formula is reported as ``identity_residual``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

from .actions import Action
from .numeric import CTX, ONE, ZERO

NEG_CASH_TOL = Decimal("1e-30")


class LedgerError(RuntimeError):
    pass


@dataclass(frozen=True)
class Order:
    index: int
    shares_before: Decimal
    shares_after: Decimal
    delta_shares: Decimal
    fill_price: Decimal
    notional: Decimal
    fee: Decimal


@dataclass(frozen=True)
class Fill:
    shares_after: tuple[Decimal, ...]
    cash_after: Decimal
    value_pre: Decimal           # pre-trade mark at the open
    value_post: Decimal          # post-trade, post-fee mark at the open
    pool_y: Decimal              # reallocated sleeve value after fees
    fee: Decimal
    traded_notional: Decimal
    buy_notional: Decimal
    sell_notional: Decimal
    orders: tuple[Order, ...]    # only nonzero trades
    identity_residual: Decimal


def solve_pool(H: Sequence[Decimal], C: Decimal, keep: Decimal, w: Sequence[Decimal],
               c: Decimal) -> Decimal:
    """Exact root Y of ``Y + c Σ|w_i Y - (1-κ)H_i| = (1-κ)(ΣH + C)``."""
    with CTX:
        rest = ONE - keep
        P = rest * (sum(H, ZERO) + C)
        if P == 0:
            return ZERO
        R = [rest * h for h in H]

        def f(y: Decimal) -> Decimal:
            return y + c * sum((abs(wi * y - ri) for wi, ri in zip(w, R)), ZERO) - P

        pts = sorted({ZERO} | {ri / wi for wi, ri in zip(w, R) if wi > 0})
        lo, flo = pts[0], f(pts[0])
        if flo >= 0:
            return lo
        for hi in pts[1:]:
            fhi = f(hi)
            if fhi >= 0:
                return lo - flo * (hi - lo) / (fhi - flo)
            lo, flo = hi, fhi
        slope = ONE + c * sum(w, ZERO)
        return lo - flo / slope


def fill(shares: Sequence[Decimal], cash: Decimal, opens: Sequence[Decimal],
         action: Action, fee_rate: Decimal) -> Fill:
    with CTX:
        n = len(shares)
        H = [s * o for s, o in zip(shares, opens)]
        value_pre = sum(H, ZERO) + cash
        Y = solve_pool(H, cash, action.keep, action.w_stocks, fee_rate)
        rest = ONE - action.keep
        new_shares, orders = [], []
        flow = ZERO
        fee = buy = sell = ZERO
        for i in range(n):
            # Δshares = w_i Y / open_i - (1-κ) shares_i ; exactly 0 when κ == 1
            delta = action.w_stocks[i] * Y / opens[i] - rest * shares[i]
            after = shares[i] + delta if delta != 0 else shares[i]
            new_shares.append(after)
            if delta != 0:
                notional = abs(delta) * opens[i]
                f_i = fee_rate * notional
                fee += f_i
                if delta > 0:
                    buy += notional
                else:
                    sell += notional
                flow += delta * opens[i]
                orders.append(Order(i, shares[i], after, delta, opens[i], notional, f_i))
        cash_after = cash - flow - fee
        target_cash = action.keep * cash + action.w_cash * Y
        if cash_after < -NEG_CASH_TOL or any(s < -NEG_CASH_TOL for s in new_shares):
            raise LedgerError(f"negative cash/shares after fill: cash={cash_after}")
        value_post = sum((s * o for s, o in zip(new_shares, opens)), ZERO) + cash_after
        return Fill(tuple(new_shares), cash_after, value_pre, value_post, Y, fee, buy + sell,
                    buy, sell, tuple(orders), cash_after - target_cash)


def mark(shares: Sequence[Decimal], cash: Decimal, prices: Sequence[Decimal]) -> tuple[Decimal, Decimal]:
    """Return (total value, stock value) at ``prices``; no liquidation fee."""
    with CTX:
        stock = sum((s * p for s, p in zip(shares, prices)), ZERO)
        return stock + cash, stock
