"""Separate learned world model for joint (gap, post-fill body) shocks.

Model: a shared per-stock network maps the same causal inputs the actor sees
(raw lagged gap/body log returns + symmetric cross-sectional context; no book,
no identity) to a conditional mean and log-scale for next session's gap and
body. It is fitted by Gaussian negative log-likelihood ONLY on outcomes whose
session index is strictly below the snapshot ``cutoff``; the shock array is
sliced to ``X[:cutoff]`` before any computation, so later sessions are never
read.

Innovations: standardized residuals ``z = (x - mu) / sigma`` on the fit
sessions, then centered per name and per component (each stock's mean gap
innovation and mean body innovation over the bank is exactly removed), so no
stock-specific drift is carried by resampling.

Sampling preserves joint shocks: one bank *session* is drawn per branch step
and its whole cross-section of (gap, body) innovations is used together.
Simulated shock = mean_shrink * mu + sigma * z_bank[d].

Branch use: an anchor at decision step ``k`` may only use a snapshot with
``cutoff <= k`` (no fitting on or after the anchor's outcomes). Simulated
shocks never depend on any portfolio action.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch
from torch import nn

from .features import cross_section_context, per_stock_lags


@dataclass(frozen=True)
class WorldModelConfig:
    lookback: int = 5
    hidden: int = 32
    feature_scale: float = 50.0
    epochs: int = 300
    lr: float = 1e-2
    weight_decay: float = 1e-4
    min_fit_sessions: int = 60
    mean_shrink: float = 1.0
    seed: int = 0


class ShockNet(nn.Module):
    def __init__(self, lookback: int, hidden: int, feature_scale: float):
        super().__init__()
        f = 2 * lookback
        self.lookback = lookback
        self.feature_scale = feature_scale
        self.net = nn.Sequential(nn.Linear(f + 2 * f, hidden), nn.Tanh(), nn.Linear(hidden, 4))
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)
        self.double()

    def forward(self, window: torch.Tensor):
        B, L, N, _ = window.shape
        lags = per_stock_lags(window, self.feature_scale)
        ctx = cross_section_context(lags)
        out = self.net(torch.cat([lags, ctx.unsqueeze(1).expand(B, N, ctx.shape[-1])], dim=-1))
        mu = out[..., 0:2]
        log_sigma = out[..., 2:4]
        return mu, log_sigma


@dataclass
class Snapshot:
    cutoff: int  # fitted on outcome sessions t < cutoff only
    net: ShockNet
    bank: torch.Tensor  # [D, N, 2] per-name-centered standardized innovations
    bank_sessions: torch.Tensor  # [D] session indices the bank came from (all < cutoff)
    final_nll: float
    sha256: str = field(default="")

    @torch.no_grad()
    def predict(self, window: torch.Tensor):
        mu, log_sigma = self.net(window)
        return mu, torch.exp(log_sigma)

    @torch.no_grad()
    def sample(self, window: torch.Tensor, generator: torch.Generator, mean_shrink: float = 1.0) -> torch.Tensor:
        """One joint step of shocks [B, N, 2] for each window in the batch."""
        mu, sigma = self.predict(window)
        d = torch.randint(0, self.bank.shape[0], (window.shape[0],), generator=generator)
        return mean_shrink * mu + sigma * self.bank[d]


def _hash_snapshot(net: nn.Module, bank: torch.Tensor, cutoff: int) -> str:
    h = hashlib.sha256(str(cutoff).encode())
    for name, p in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().contiguous().numpy().tobytes())
    h.update(bank.contiguous().numpy().tobytes())
    return h.hexdigest()


def fit_snapshot(X_full: torch.Tensor, cutoff: int, cfg: WorldModelConfig) -> Snapshot:
    """Fit on outcome sessions ``lookback+1 <= t < cutoff`` using ``X[:cutoff]`` only."""
    X = X_full[:cutoff].clone()  # hard causal slice: nothing at or after cutoff is visible
    L = cfg.lookback
    sessions = torch.arange(L + 1, cutoff)
    if sessions.numel() < cfg.min_fit_sessions:
        raise ValueError(f"cutoff {cutoff} leaves {sessions.numel()} fit sessions < {cfg.min_fit_sessions}")
    idx = sessions.unsqueeze(-1) + torch.arange(-L, 0)
    windows = X[idx]
    target = X[sessions]
    if not torch.isfinite(windows).all() or not torch.isfinite(target).all():
        raise ValueError("non-finite shocks inside the fit window")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        net = ShockNet(L, cfg.hidden, cfg.feature_scale)
    with torch.no_grad():
        scale0 = target.reshape(-1, 2).std(0, unbiased=False).clamp_min(1e-8)
        net.net[-1].bias[2:4] = torch.log(scale0)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    nll = torch.tensor(float("nan"))
    for _ in range(cfg.epochs):
        mu, log_sigma = net(windows)
        nll = (log_sigma + 0.5 * ((target - mu) * torch.exp(-log_sigma)) ** 2).mean()
        opt.zero_grad()
        nll.backward()
        opt.step()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        mu, log_sigma = net(windows)
        z = (target - mu) * torch.exp(-log_sigma)
        bank = z - z.mean(0, keepdim=True)  # per-name, per-component centering
    snap = Snapshot(cutoff=cutoff, net=net, bank=bank, bank_sessions=sessions, final_nll=float(nll.detach()))
    snap.sha256 = _hash_snapshot(net, bank, cutoff)
    return snap


class WorldModel:
    """Expanding-window schedule of snapshots; anchor k uses latest cutoff <= k."""

    def __init__(self, snapshots: list[Snapshot], mean_shrink: float = 1.0):
        self.snapshots = sorted(snapshots, key=lambda s: s.cutoff)
        self.mean_shrink = mean_shrink

    @classmethod
    def fit_schedule(cls, X: torch.Tensor, cutoffs: list[int], cfg: WorldModelConfig) -> "WorldModel":
        return cls([fit_snapshot(X, c, cfg) for c in cutoffs], mean_shrink=cfg.mean_shrink)

    def snapshot_index_for(self, anchor_step: int) -> int:
        """Index of latest snapshot with cutoff <= anchor_step, or -1 if none."""
        best = -1
        for i, s in enumerate(self.snapshots):
            if s.cutoff <= anchor_step:
                best = i
        return best

    @torch.no_grad()
    def imagine(
        self,
        anchors: torch.Tensor,
        windows: torch.Tensor,
        real_shocks: torch.Tensor,
        rows: torch.Tensor,
        from_step: int,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace steps ``>= from_step`` of selected rows with simulated shocks.

        anchors [B] decision steps; windows [B, L, N, 2] = X[k-L:k];
        real_shocks [B, H, N, 2] = X[k:k+H]; rows [B] bool mask of rows to
        imagine. Steps before ``from_step`` stay recorded and are used as
        (completed) history for the simulated continuation. Rows whose anchor
        has no admissible snapshot stay recorded. Returns (shocks, imagined_mask).
        Draw order is deterministic: snapshots ascending, rows ascending,
        steps ascending.
        """
        shocks = real_shocks.clone()
        B, H = real_shocks.shape[:2]
        imagined = torch.zeros(B, dtype=torch.bool)
        if from_step >= H:
            return shocks, imagined
        snap_idx = torch.tensor([self.snapshot_index_for(int(k)) for k in anchors])
        L = windows.shape[1]
        for si in sorted(set(snap_idx.tolist())):
            if si < 0:
                continue
            sel = (rows & (snap_idx == si)).nonzero().flatten()
            if sel.numel() == 0:
                continue
            snap = self.snapshots[si]
            assert all(snap.cutoff <= int(anchors[j]) for j in sel)
            hist = torch.cat([windows[sel], real_shocks[sel, :from_step]], dim=1)
            for k in range(from_step, H):
                x = snap.sample(hist[:, -L:], generator, self.mean_shrink)
                shocks[sel, k] = x
                hist = torch.cat([hist, x.unsqueeze(1)], dim=1)
            imagined[sel] = True
        return shocks, imagined
