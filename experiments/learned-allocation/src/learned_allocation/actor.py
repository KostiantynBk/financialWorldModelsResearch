"""Shared per-stock neural actor over the closed stock/cash simplex.

Output ``a = sparsemax([z_keep, z_cash, z_1..z_N])`` with
``a = [a_keep, a_cash, a_1..a_N]``. ``a_keep`` is the learnable fraction of the
current (gap-drifted) book retained in kind -- ``a_keep == 1`` is a true HOLD
that never trades. Exact 0% / 100% cash and single-stock vertices are
reachable because sparsemax is a Euclidean projection onto the closed simplex.

Architecture (permutation-equivariant in stocks, no identity embedding):
* per-stock encoder phi(raw lags_i, own weight_i, market context) -> h_i
* stock logit z_i = head(h_i)
* pooled = mean_i h_i ++ market context ++ cash weight -> (z_keep, z_cash)
The number of parameters does not depend on N.
"""

from __future__ import annotations

import hashlib

import torch
from torch import nn

from .features import cross_section_context, per_stock_lags
from .simplex import sparsemax


class Actor(nn.Module):
    def __init__(self, lookback: int = 5, hidden: int = 32, feature_scale: float = 50.0, head_init_std: float = 1e-3):
        super().__init__()
        self.lookback = lookback
        self.hidden = hidden
        self.feature_scale = feature_scale
        f = 2 * lookback
        ctx = 2 * f + 1  # mean/std of lags + cash weight
        self.phi = nn.Sequential(nn.Linear(f + 1 + ctx, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.stock_head = nn.Linear(hidden, 1)
        self.book_head = nn.Sequential(nn.Linear(hidden + ctx, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        for head in (self.stock_head, self.book_head[-1]):
            nn.init.normal_(head.weight, std=head_init_std)
            nn.init.zeros_(head.bias)
        self.double()

    def logits(self, window: torch.Tensor, cash: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        B, L, N, _ = window.shape
        if L != self.lookback:
            raise ValueError(f"expected lookback {self.lookback}, got {L}")
        V = cash + values.sum(-1)
        w = values / V.unsqueeze(-1)
        w_cash = cash / V
        lags = per_stock_lags(window, self.feature_scale)
        ctx = torch.cat([cross_section_context(lags), w_cash.unsqueeze(-1)], dim=-1)
        x = torch.cat([lags, w.unsqueeze(-1), ctx.unsqueeze(1).expand(B, N, ctx.shape[-1])], dim=-1)
        h = self.phi(x)
        z_stock = self.stock_head(h).squeeze(-1)
        z_book = self.book_head(torch.cat([h.mean(1), ctx], dim=-1))
        return torch.cat([z_book, z_stock], dim=-1)

    def forward(self, window: torch.Tensor, cash: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Return allocation [B, N+2] on the closed simplex: [keep, cash, stocks]."""
        return sparsemax(self.logits(window, cash, values), dim=-1)


def param_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build_actor(seed: int, lookback: int = 5, hidden: int = 32, feature_scale: float = 50.0) -> Actor:
    """Deterministic initialisation that does not disturb the global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Actor(lookback=lookback, hidden=hidden, feature_scale=feature_scale)
