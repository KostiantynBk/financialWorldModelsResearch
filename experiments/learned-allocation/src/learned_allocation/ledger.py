"""Exact, differentiable self-financing ledger (dollar values, price-taking).

Timeline of one step ``k`` (indices are session numbers):

1. The policy has seen completed sessions through ``close[k-1]`` and its own
   book marked at ``close[k-1]`` (``cash``, per-stock dollar ``values``).
2. Pre-fill gap: every stock value is multiplied by ``exp(gap[k])`` where
   ``gap[k] = log(open[k] / close[k-1])``. Cash earns zero interest.
3. Fill at ``open[k]`` with the "sleeve" convention (agreed with the
   independent evaluator):

   * ``H_i`` = drifted stock dollars at the open, ``C`` = cash,
     ``V = C + sum(H)``.
   * Action ``a = [a_keep, a_cash, a_1..a_N]`` on the closed simplex.
     ``kappa = a_keep`` of every position *and* of cash is retained in kind.
   * Reallocated sleeve: ``D_i = kappa*H_i + a_i * y``,
     ``cash' = kappa*C + a_cash * y``, where ``y`` (= Y / (1-kappa)) solves
     ``(1-kappa)*y + c * sum_i |D_i - H_i| = (1-kappa)*V``.
   * Fee = ``c * sum_i |D_i - H_i|`` -- c (default 0.001) per side on the
     actual net dollar notional traded in each stock. No impact, no spread.

   The fee equation is piecewise linear and strictly increasing in ``y``. We
   find the sign pattern with a contraction fixed-point iteration (factor
   <= c) without gradient, then evaluate the closed form

       y = (1-kappa) * (V + c * sum_i s_i H_i) / ((1-kappa) + c * sum_i s_i a_i)

   with autograd. This is exact (not a pre-fee approximation) and its
   gradient is the implicit-function gradient on the active linear piece.
   ``kappa == 1`` gives ``D == H`` and ``cash' == C`` bitwise and zero fee.
4. Post-fill body: stock dollars multiplied by ``exp(body[k])`` where
   ``body[k] = log(close[k] / open[k])``. Mark at ``close[k]``.

There is no terminal liquidation; the final value is the close mark. Prices
are exogenous inputs and are never modified by any action.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

DEFAULT_FEE_RATE = 0.001
DEFAULT_INITIAL_CASH = 10_000.0


@dataclass
class Fill:
    cash: torch.Tensor  # [B] post-fill cash
    values: torch.Tensor  # [B, N] post-fill stock dollars at the open
    fee: torch.Tensor  # [B]
    traded: torch.Tensor  # [B, N] signed net dollars traded (D - H)
    value_at_open: torch.Tensor  # [B] V before the fill
    sleeve_scale: torch.Tensor  # [B] y


def solve_sleeve_scale(
    value_at_open: torch.Tensor,
    values_open: torch.Tensor,
    keep: torch.Tensor,
    a_stocks: torch.Tensor,
    fee_rate: float,
    max_iter: int = 200,
) -> torch.Tensor:
    """Return ``y`` solving the self-financing fee equation (differentiable)."""
    V = value_at_open
    one_m = torch.clamp(1.0 - keep, min=0.0)
    active = one_m > 0
    safe = torch.where(active, one_m, torch.ones_like(one_m))
    H_r = one_m.unsqueeze(-1) * values_open
    with torch.no_grad():
        y = V.detach().clone()
        a_d, H_d, safe_d = a_stocks.detach(), H_r.detach(), safe.detach()
        scale = torch.clamp(V.detach().abs(), min=1.0)
        for _ in range(max_iter):
            y_new = V.detach() - fee_rate / safe_d * (a_d * y.unsqueeze(-1) - H_d).abs().sum(-1)
            done = bool(((y_new - y).abs() <= 1e-15 * scale).all())
            y = y_new
            if done:
                break
        s = torch.sign(a_d * y.unsqueeze(-1) - H_d)
    num = one_m * (V + fee_rate * (s * values_open).sum(-1))
    den = one_m + fee_rate * (s * a_stocks).sum(-1)
    den_safe = torch.where(active, den, torch.ones_like(den))
    return torch.where(active, num / den_safe, V)


def execute_at_open(
    cash: torch.Tensor,
    values_open: torch.Tensor,
    action: torch.Tensor,
    fee_rate: float = DEFAULT_FEE_RATE,
) -> Fill:
    """Fill the action at the open (sleeve convention, exact fees)."""
    if action.shape[-1] != values_open.shape[-1] + 2:
        raise ValueError("action must be [keep, cash, stock_1..stock_N]")
    keep = action[..., 0]
    a_cash = action[..., 1]
    a_stocks = action[..., 2:]
    V = cash + values_open.sum(-1)
    y = solve_sleeve_scale(V, values_open, keep, a_stocks, fee_rate)
    D = keep.unsqueeze(-1) * values_open + a_stocks * y.unsqueeze(-1)
    cash_post = keep * cash + a_cash * y
    traded = D - values_open
    fee = fee_rate * traded.abs().sum(-1)
    return Fill(cash=cash_post, values=D, fee=fee, traded=traded, value_at_open=V, sleeve_scale=y)


@dataclass
class StepResult:
    fill: Fill
    cash: torch.Tensor  # [B] at close (zero interest)
    values: torch.Tensor  # [B, N] marked at close
    value: torch.Tensor  # [B] total mark at close


def ledger_step(
    cash: torch.Tensor,
    values_prev_close: torch.Tensor,
    action: torch.Tensor,
    gap: torch.Tensor,
    body: torch.Tensor,
    fee_rate: float = DEFAULT_FEE_RATE,
) -> StepResult:
    """Gap drift -> fill at open -> body drift -> mark at close."""
    values_open = values_prev_close * torch.exp(gap)
    fill = execute_at_open(cash, values_open, action, fee_rate)
    values_close = fill.values * torch.exp(body)
    return StepResult(fill=fill, cash=fill.cash, values=values_close, value=fill.cash + values_close.sum(-1))


def book_value(cash: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return cash + values.sum(-1)
