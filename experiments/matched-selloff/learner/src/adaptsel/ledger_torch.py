"""VERBATIM copy of the audited kept-in-kind ledger and sparsemax from
experiments/learned-allocation/src/learned_allocation/{simplex.py, ledger.py}
(sha256 simplex e82fcb8c...07da6, ledger 01f5fb48...07b8). Only the module docstrings and
import lines were merged; function bodies are unchanged."""

from __future__ import annotations

from dataclasses import dataclass

import torch

def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Project ``z`` onto the closed simplex along ``dim``.

    Gradients flow through ``sort``/``cumsum``/``gather``; the resulting
    Jacobian is the standard sparsemax Jacobian (identity minus 1/|S| on the
    support S, zero off-support). A final renormalisation makes the output sum
    to 1 to machine precision and makes a single-coordinate support exactly
    1.0; its analytic Jacobian contribution is zero because sparsemax Jacobian
    rows sum to zero.
    """
    z = z.movedim(dim, -1)
    zs, _ = torch.sort(z, dim=-1, descending=True)
    n = z.shape[-1]
    k = torch.arange(1, n + 1, dtype=z.dtype, device=z.device)
    cs = zs.cumsum(-1)
    support = (1.0 + k * zs) > cs
    k_star = support.sum(-1, keepdim=True)  # >= 1 always
    tau = (cs.gather(-1, k_star - 1) - 1.0) / k_star.to(z.dtype)
    p = torch.clamp(z - tau, min=0.0)
    p = p / p.sum(-1, keepdim=True)
    return p.movedim(-1, dim)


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
