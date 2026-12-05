"""Frozen-policy checkpoint and adapter for the independent evaluator.

``save_checkpoint`` writes the trained actor's state dict plus its config.
``FrozenPolicy.from_checkpoint(path)`` returns a deterministic callable

    policy(context) -> (keep: float, w_cash: float, w_stocks: np.ndarray[N])

matching the agreed "sleeve" convention: keep fraction ``kappa`` of every
position and of cash retained in kind; target ``w`` over [cash, stocks] for
the reallocated sleeve. ``context`` keys (read-only numpy, float64):

* ``opens``  [k, N]  opens of sessions 0..k-1 (opens[0] unused)
* ``closes`` [k, N]  closes of sessions 0..k-1
* ``cash``   float   own cash at close k-1
* ``shares`` [N]     own shares at close k-1 (or ``stock_values`` [N] dollars)

Needs k >= lookback + 1. No learning, no world model, no branch generation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .actor import Actor, param_hash


def save_checkpoint(actor: Actor, path: str | Path, meta: dict | None = None) -> str:
    payload = {
        "state_dict": {k: v.clone() for k, v in actor.state_dict().items()},
        "lookback": actor.lookback,
        "hidden": actor.hidden,
        "feature_scale": actor.feature_scale,
        "meta": meta or {},
    }
    torch.save(payload, Path(path))
    return param_hash(actor)


class FrozenPolicy:
    def __init__(self, actor: Actor):
        actor.eval()
        for p in actor.parameters():
            p.requires_grad_(False)
        self.actor = actor
        self.lookback = actor.lookback
        self.param_sha256 = param_hash(actor)

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "FrozenPolicy":
        payload = torch.load(Path(path), weights_only=True)
        actor = Actor(lookback=payload["lookback"], hidden=payload["hidden"], feature_scale=payload["feature_scale"])
        actor.load_state_dict(payload["state_dict"])
        return cls(actor)

    def allocation(self, context: dict) -> np.ndarray:
        opens = np.asarray(context["opens"], dtype=np.float64)
        closes = np.asarray(context["closes"], dtype=np.float64)
        k, N = closes.shape
        L = self.lookback
        if opens.shape != closes.shape or k < L + 1:
            raise ValueError("need opens/closes [k, N] with k >= lookback + 1")
        o = opens[k - L:k]
        c = closes[k - L:k]
        c_prev = closes[k - L - 1:k - 1]
        window = np.stack([np.log(o / c_prev), np.log(c / o)], axis=-1)  # [L, N, 2]
        if "stock_values" in context:
            values = np.asarray(context["stock_values"], dtype=np.float64)
        else:
            values = np.asarray(context["shares"], dtype=np.float64) * closes[-1]
        with torch.no_grad():
            a = self.actor(torch.from_numpy(window).unsqueeze(0), torch.tensor([float(context["cash"])], dtype=torch.float64),
                           torch.from_numpy(values.copy()).unsqueeze(0))
        if param_hash(self.actor) != self.param_sha256:
            raise RuntimeError("frozen parameters changed")
        return a[0].numpy()

    def __call__(self, context: dict):
        a = self.allocation(context)
        keep = float(a[0])
        rest = a[1:]
        if keep >= 1.0 or rest.sum() <= 0:
            w = np.zeros_like(rest)
            w[0] = 1.0
            return 1.0, float(w[0]), w[1:]
        w = rest / rest.sum()
        return keep, float(w[0]), w[1:].copy()
