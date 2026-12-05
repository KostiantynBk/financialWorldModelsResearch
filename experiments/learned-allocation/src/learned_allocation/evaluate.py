"""Frozen sequential evaluation on a held-out tape (no learning, no branches).

This module deliberately does not import the world model or the trainer.
Each decision k sees only ``X[k-L:k]`` and its own book at ``close[k-1]``;
it fills at ``open[k]`` with exact fees and is marked at ``close[k]``.
Start: ``initial_cash`` in cash at ``close[start-1]``. No terminal liquidation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable

import torch

from .actor import Actor, param_hash
from .ledger import ledger_step

Policy = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class EvalResult:
    name: str
    start_step: int
    end_step: int
    initial_cash: float
    ending_value: float
    net_pnl: float
    total_fees: float
    turnover: float  # sum over steps of traded notional / value at open
    max_drawdown: float  # on close marks incl. the starting cash
    mean_exposure: float  # stock share of the close mark
    frac_steps_zero_stock: float  # post-fill stock exactly 0
    frac_steps_all_stock: float  # post-fill cash exactly 0
    frac_steps_keep_only: float  # action keep == 1 (true HOLD)
    mean_names_held: float
    mean_daily_log_return: float
    std_daily_log_return: float
    marks: list = field(default_factory=list)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("marks")
        return d


def frozen_actor_policy(actor: Actor) -> Policy:
    actor.eval()

    def policy(window, cash, values):
        with torch.no_grad():
            return actor(window, cash, values)

    return policy


def cash_policy(window, cash, values):
    N = values.shape[-1]
    a = torch.zeros((values.shape[0], N + 2), dtype=torch.float64)
    a[:, 1] = 1.0
    return a


def ew_rebalanced_policy(window, cash, values):
    N = values.shape[-1]
    a = torch.zeros((values.shape[0], N + 2), dtype=torch.float64)
    a[:, 2:] = 1.0 / N
    return a


def ew_buy_and_hold_policy(window, cash, values):
    """Buy equal weights once from all-cash, then keep (true HOLD)."""
    a = ew_rebalanced_policy(window, cash, values)
    invested = values.sum(-1) > 0
    a[invested] = 0.0
    a[invested, 0] = 1.0
    return a


def evaluate(policy: Policy, X: torch.Tensor, start_step: int, end_step: int, lookback: int, name: str = "policy",
             fee_rate: float = 0.001, initial_cash: float = 10_000.0, actor: Actor | None = None) -> EvalResult:
    if start_step - lookback < 1:
        raise ValueError("first decision needs `lookback` completed sessions after session 0")
    if end_step > X.shape[0]:
        raise ValueError("end_step beyond tape")
    h0 = param_hash(actor) if actor is not None else None
    N = X.shape[1]
    cash = torch.tensor([initial_cash], dtype=torch.float64)
    values = torch.zeros((1, N), dtype=torch.float64)
    marks = [initial_cash]
    fees = turnover = exposure = 0.0
    zero = full = keep_only = names = 0
    logs = []
    for k in range(start_step, end_step):
        window = X[k - lookback:k].unsqueeze(0).clone()  # completed sessions only
        a = policy(window, cash.clone(), values.clone()).detach()
        if a.shape != (1, N + 2) or not torch.isfinite(a).all() or (a < 0).any() or abs(float(a.sum()) - 1.0) > 1e-9:
            raise ValueError(f"invalid action at step {k}: {a}")
        res = ledger_step(cash, values, a, X[k, :, 0].unsqueeze(0), X[k, :, 1].unsqueeze(0), fee_rate)
        v_open = float(res.fill.value_at_open)
        fees += float(res.fill.fee)
        turnover += float(res.fill.traded.abs().sum()) / v_open
        post_stock = res.fill.values
        zero += int(bool((post_stock == 0).all()))
        full += int(bool(res.fill.cash == 0))
        keep_only += int(bool(a[0, 0] == 1.0))
        names += int((post_stock > 0).sum())
        cash, values = res.cash, res.values
        V = float(res.value)
        exposure += float(values.sum()) / V
        logs.append(math.log(V / marks[-1]))
        marks.append(V)
    n = end_step - start_step
    peak, mdd = marks[0], 0.0
    for m in marks:
        peak = max(peak, m)
        mdd = max(mdd, 1.0 - m / peak)
    mean_lr = sum(logs) / n
    std_lr = math.sqrt(sum((x - mean_lr) ** 2 for x in logs) / max(n - 1, 1))
    if actor is not None and param_hash(actor) != h0:
        raise RuntimeError("actor parameters changed during evaluation")
    return EvalResult(name=name, start_step=start_step, end_step=end_step, initial_cash=initial_cash,
                      ending_value=marks[-1], net_pnl=marks[-1] - initial_cash, total_fees=fees, turnover=turnover,
                      max_drawdown=mdd, mean_exposure=exposure / n, frac_steps_zero_stock=zero / n,
                      frac_steps_all_stock=full / n, frac_steps_keep_only=keep_only / n, mean_names_held=names / n,
                      mean_daily_log_return=mean_lr, std_daily_log_return=std_lr, marks=marks)
