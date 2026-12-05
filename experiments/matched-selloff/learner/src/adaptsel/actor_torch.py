"""Torch twin of the NumPy deployment actor (identical parameter layout: y = x @ W + b).

Shared per-stock MLP (38 -> H -> H, tanh) -> stock logit; pooled mean of the
per-stock embedding ++ market context (27) -> H (tanh) -> (keep, cash) logits;
sparsemax over [keep, cash, s_1..s_N]. Permutation-equivariant in stocks, no
identity embedding, parameter count independent of N. Heads start near zero so
the initial allocation is near-uniform over the N+2 coordinates.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from .ledger_torch import sparsemax

N_STOCK_IN = 38
N_CTX = 27
PARAM_ORDER = ("W1", "b1", "W2", "b2", "Ws", "bs", "Wb1", "bb1", "Wb2", "bb2")


class TorchActor(torch.nn.Module):
    def __init__(self, seed: int, hidden: int, head_init_std: float, feature_scale: float):
        super().__init__()
        self.feature_scale = feature_scale
        g = torch.Generator().manual_seed(seed)

        def lin(fan_in, fan_out, head=False):
            if head:
                W = torch.randn(fan_in, fan_out, generator=g, dtype=torch.float64) * head_init_std
                b = torch.zeros(fan_out, dtype=torch.float64)
            else:
                bound = 1.0 / math.sqrt(fan_in)
                W = (torch.rand(fan_in, fan_out, generator=g, dtype=torch.float64) * 2 - 1) * bound
                b = (torch.rand(fan_out, generator=g, dtype=torch.float64) * 2 - 1) * bound
            return torch.nn.Parameter(W), torch.nn.Parameter(b)

        self.W1, self.b1 = lin(N_STOCK_IN, hidden)
        self.W2, self.b2 = lin(hidden, hidden)
        self.Ws, self.bs = lin(hidden, 1, head=True)
        self.Wb1, self.bb1 = lin(hidden + N_CTX, hidden)
        self.Wb2, self.bb2 = lin(hidden, 2, head=True)

    def inputs(self, lagwin, common, cash, values):
        B, L, N, _ = lagwin.shape
        lags = lagwin.permute(0, 2, 1, 3).reshape(B, N, 2 * L) * self.feature_scale
        V = cash + values.sum(-1)
        w = values / V.unsqueeze(-1)
        wc = cash / V
        ctx = torch.cat([lags.mean(1), lags.std(1, unbiased=False), common, wc.unsqueeze(-1)], dim=-1)
        x = torch.cat([lags, w.unsqueeze(-1), ctx.unsqueeze(1).expand(B, N, ctx.shape[-1])], dim=-1)
        return x, ctx

    def logits(self, lagwin, common, cash, values, diag=None):
        x, ctx = self.inputs(lagwin, common, cash, values)
        h1 = torch.tanh(x @ self.W1 + self.b1)
        h2 = torch.tanh(h1 @ self.W2 + self.b2)
        z_s = (h2 @ self.Ws + self.bs).squeeze(-1)
        g = torch.tanh(torch.cat([h2.mean(1), ctx], dim=-1) @ self.Wb1 + self.bb1)
        z_b = g @ self.Wb2 + self.bb2
        if diag is not None:
            with torch.no_grad():
                for name, h in (("h1", h1), ("h2", h2), ("g", g)):
                    diag.setdefault(name + "_sat", []).append(float((h.abs() > 0.99).double().mean()))
        return torch.cat([z_b, z_s], dim=-1)

    def forward(self, lagwin, common, cash, values, diag=None):
        return sparsemax(self.logits(lagwin, common, cash, values, diag), dim=-1)

    def numpy_params(self) -> dict:
        return {k: getattr(self, k).detach().cpu().numpy().copy() for k in PARAM_ORDER}


def params_hash(params: dict) -> str:
    h = hashlib.sha256()
    for k in PARAM_ORDER:
        a = np.ascontiguousarray(np.asarray(params[k], dtype=np.float64))
        h.update(k.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
