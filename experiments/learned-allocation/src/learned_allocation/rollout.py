"""Policy rollouts through the exact ledger over given (exogenous) shocks."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .ledger import ledger_step


@dataclass
class RolloutTrace:
    cash: torch.Tensor
    values: torch.Tensor
    start_value: torch.Tensor
    end_value: torch.Tensor
    fees: torch.Tensor  # [B] total fees
    actions: list = field(default_factory=list)


def rollout(actor, windows: torch.Tensor, shocks: torch.Tensor, cash: torch.Tensor, values: torch.Tensor,
            fee_rate: float, keep_actions: bool = False) -> RolloutTrace:
    """Roll the actor for H steps. windows [B,L,N,2] = completed history before
    step 0; shocks [B,H,N,2] = (gap, body) for steps 0..H-1. At step k the actor
    sees only ``hist[k:k+L]`` (sessions strictly before step k) and its own book
    marked at the previous close. Shocks are fixed inputs: actions cannot alter
    them. Gradients flow through marks, fees and the book state fed back into
    later actions."""
    L = windows.shape[1]
    H = shocks.shape[1]
    hist = torch.cat([windows, shocks], dim=1)
    start = cash + values.sum(-1)
    fees = torch.zeros_like(start)
    acts = []
    for k in range(H):
        a = actor(hist[:, k:k + L], cash, values)
        res = ledger_step(cash, values, a, shocks[:, k, :, 0], shocks[:, k, :, 1], fee_rate)
        cash, values = res.cash, res.values
        fees = fees + res.fill.fee
        if keep_actions:
            acts.append(a)
    return RolloutTrace(cash=cash, values=values, start_value=start, end_value=cash + values.sum(-1), fees=fees, actions=acts)
