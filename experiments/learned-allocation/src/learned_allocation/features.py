"""Causal feature construction shared by the actor and the world model.

Shock array convention: ``X[t, i, 0] = gap[t] = log(open[t] / close[t-1])``
and ``X[t, i, 1] = body[t] = log(close[t] / open[t])``. ``X[0, :, 0]`` is NaN
(no prior close). A decision at step ``k`` may use only ``X[k-L : k]`` (the L
most recent *completed* sessions) and its own book at ``close[k-1]``.

No hand-made signals: features are the raw lagged log returns of each stock
(scaled by a fixed constant), plus symmetric cross-sectional summaries
(mean and population std across stocks) of the same lags. There is no stock
identity, ticker, ranking or label.
"""

from __future__ import annotations

import numpy as np
import torch


def shocks_from_prices(open_: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Return X[T, N, 2] (gap, body) log returns from a complete price panel."""
    open_ = np.asarray(open_, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    if open_.shape != close.shape or open_.ndim != 2:
        raise ValueError("open/close must be [T, N] arrays of equal shape")
    T, N = open_.shape
    X = np.full((T, N, 2), np.nan, dtype=np.float64)
    X[1:, :, 0] = np.log(open_[1:] / close[:-1])
    X[:, :, 1] = np.log(close / open_)
    return X


def windows_at(X: torch.Tensor, steps: torch.Tensor, lookback: int) -> torch.Tensor:
    """Gather causal windows ``X[k-L:k]`` for each decision step k -> [B, L, N, 2]."""
    if int(steps.min()) - lookback < 1:
        raise ValueError("decision step needs lookback completed sessions after session 0")
    idx = steps.unsqueeze(-1) + torch.arange(-lookback, 0, device=steps.device)
    return X[idx]


def per_stock_lags(window: torch.Tensor, scale: float) -> torch.Tensor:
    """[B, L, N, 2] -> [B, N, 2L] raw lagged log returns, times a fixed scale."""
    B, L, N, _ = window.shape
    return window.permute(0, 2, 1, 3).reshape(B, N, 2 * L) * scale


def cross_section_context(lags: torch.Tensor) -> torch.Tensor:
    """Symmetric market context: mean and population std across stocks. [B, 4L]."""
    return torch.cat([lags.mean(1), lags.std(1, unbiased=False)], dim=-1)
