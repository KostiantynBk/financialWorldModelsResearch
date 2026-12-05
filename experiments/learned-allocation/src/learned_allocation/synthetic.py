"""Invented synthetic markets (generated arrays only; no real data of any kind).

Each session t has a pre-fill gap log return and a post-fill body log return
per stock. Shocks mix a common factor and idiosyncratic noise, with optional
gap/body correlation, a persistent common log-volatility state, a common
drift, and an optional *planted* cross-sectional dependence of today's body
on yesterday's demeaned body (``lag_body_beta``) used only as a positive
control. The learner is never told about any of these parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class MarketSpec:
    n_sessions: int = 800
    n_stocks: int = 5
    seed: int = 0
    gap_drift: float = 0.0
    body_drift: float = 0.0
    gap_vol: float = 0.005
    body_vol: float = 0.01
    common_share: float = 0.4  # fraction of shock variance from the common factor
    gap_body_corr: float = 0.0
    lag_body_beta: float = 0.0
    vol_persistence: float = 0.0
    vol_of_vol: float = 0.0
    start_price: float = 100.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SyntheticMarket:
    spec: MarketSpec
    open: np.ndarray  # [T, N]
    close: np.ndarray  # [T, N]
    X: np.ndarray  # [T, N, 2] gap/body log returns; X[0, :, 0] = NaN
    vol_scale: np.ndarray  # [T] true common volatility multiplier


def _factor_shock(rng, T, N, common_share):
    m = rng.standard_normal((T, 1))
    e = rng.standard_normal((T, N))
    return np.sqrt(common_share) * m + np.sqrt(1.0 - common_share) * e


def generate_market(spec: MarketSpec) -> SyntheticMarket:
    rng = np.random.default_rng(spec.seed)
    T, N = spec.n_sessions, spec.n_stocks
    h = np.zeros(T)
    for t in range(1, T):
        h[t] = spec.vol_persistence * h[t - 1] + spec.vol_of_vol * rng.standard_normal()
    scale = np.exp(h)
    g_shock = _factor_shock(rng, T, N, spec.common_share)
    b_indep = _factor_shock(rng, T, N, spec.common_share)
    rho = spec.gap_body_corr
    b_shock = rho * g_shock + np.sqrt(1.0 - rho**2) * b_indep
    gap = spec.gap_drift + spec.gap_vol * scale[:, None] * g_shock
    body = np.empty((T, N))
    body[0] = spec.body_drift + spec.body_vol * scale[0] * b_shock[0]
    for t in range(1, T):
        prev = body[t - 1] - body[t - 1].mean()
        body[t] = spec.body_drift + spec.body_vol * scale[t] * b_shock[t] + spec.lag_body_beta * prev
    open_ = np.empty((T, N))
    close = np.empty((T, N))
    open_[0] = spec.start_price
    close[0] = open_[0] * np.exp(body[0])
    for t in range(1, T):
        open_[t] = close[t - 1] * np.exp(gap[t])
        close[t] = open_[t] * np.exp(body[t])
    X = np.empty((T, N, 2))
    X[:, :, 0] = gap
    X[0, :, 0] = np.nan
    X[:, :, 1] = body
    return SyntheticMarket(spec=spec, open=open_, close=close, X=X, vol_scale=scale)
