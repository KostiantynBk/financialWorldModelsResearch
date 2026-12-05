"""Closed-simplex projection used by the actor.

``sparsemax`` (Martins & Astudillo, 2016) is the Euclidean projection of a
logit vector onto the probability simplex. Unlike softmax it reaches exact
zeros and exact one-hot vertices, so 0% / 100% allocations are attainable.
"""

from __future__ import annotations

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
