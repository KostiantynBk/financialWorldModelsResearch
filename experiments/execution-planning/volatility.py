"""Stage 4: risk-aware execution with volatility forecasts on real prices (prespecified in PLAN.md).

This module holds the data handling, the risk-aware planner, the classical volatility forecasters and the
evaluation metrics. The learned forecaster is in vol_world_model.py and the runner in run_stage4.py.

Conventions (one UTC clock hour = one episode):
- p0 is the array position of the hour's first minute. Decision t = 0..59 happens after the close of minute
  p0 + t - 1, at price S_t (log close in bps relative to S_0, the last close before the hour).
- The price move Delta S_j = S_j - S_{j-1} is the return of minute p0 + j - 1, for j = 1..59 ("exposed moves").
- q_j is the quantity still to buy after the trades at t = 0..j-1; it is exposed to Delta S_j. q_60 = 0.
- A forecaster's forecast(t) returns the forecast variance of Delta S_j for j = t+1..59 (minutes p0+t..p0+58),
  using only data up to minute p0 + t - 1.
"""

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from calibrate_crypto import CACHE, download, imbalance, last_return, log_price_bps, parse_klines, to_bars

KAPPA = 30.0  # temporary impact, bps, as in Stages 1-3
N = 60  # decision times per hour
EXPOSED = N - 1  # exposed price moves per hour
HISTORY = 1440  # minutes of complete data required before each hour
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
URGENCIES = [15, 5, 30]  # minutes until half the order is bought at median volatility; 15 is primary
PRIMARY_URGENCY = 15
EWMA_HALF_LIVES = [15, 30, 60, 120, 240]
PROFILE_SMOOTHING = 31
HAR_WINDOWS = (60, 360, 1440)
HAR_TARGET = 60
HAR_STEP = 15
QLIKE_TIMES = (0, 15, 30, 45)
N_BOOT = 2000


def month_range(first: str, last: str) -> list:
    y, m = map(int, first.split("-"))
    last_y, last_m = map(int, last.split("-"))
    out = []
    while (y, m) <= (last_y, last_m):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


TRAIN = month_range("2023-01", "2025-06")
VALIDATION = month_range("2025-07", "2025-12")
TEST = month_range("2026-01", "2026-10")
LEARN_FIT = month_range("2023-01", "2024-12")
LEARN_STOP = month_range("2025-01", "2025-06")


# ---------------------------------------------------------------- data

@dataclass(frozen=True)
class Market:
    symbol: str
    minute: np.ndarray  # minutes since the epoch (UTC), consecutive
    r: np.ndarray  # one-minute log return in bps: r[i] = log close[i] - log close[i - 1]
    log_volume: np.ndarray
    imbalance: np.ndarray
    observed: np.ndarray

    @property
    def minute_of_day(self) -> np.ndarray:
        return self.minute % 1440


DAILY_URL = "https://data.binance.vision/data/spot/daily/klines"


def download_daily(symbol: str, day: str):
    """Fetch one daily file (once) and verify its published SHA-256 checksum (Stage 4b, November 2026)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    name = f"{symbol}-1m-{day}.zip"
    path = CACHE / name
    if not path.exists():
        url = f"{DAILY_URL}/{symbol}/1m/{name}"
        data = urllib.request.urlopen(url, timeout=120).read()
        expected = urllib.request.urlopen(url + ".CHECKSUM", timeout=60).read().decode().split()[0]
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"checksum mismatch for {name}")
        path.write_bytes(data)
    return path


def _file_rows(path) -> np.ndarray:
    with zipfile.ZipFile(path) as z:
        return parse_klines(z.read(z.namelist()[0]).decode())


def load_market(symbol: str, days=()) -> Market:
    """All Stage 4 months, plus optional daily files (`days`, 'YYYY-MM-DD'). Without days this equals Stage 4's data."""
    rows = [_file_rows(download(symbol, m)) for m in TRAIN + VALIDATION + TEST]
    rows += [_file_rows(download_daily(symbol, d)) for d in days]
    bars = to_bars(np.vstack(rows))
    return Market(symbol, bars.minute, last_return(log_price_bps(bars.close)), np.log1p(bars.volume),
                  imbalance(bars.volume, bars.taker_buy), bars.observed)


def month_of(minutes: np.ndarray) -> np.ndarray:
    return np.datetime_as_string((np.asarray(minutes, dtype="int64") * 60).astype("datetime64[s]"), unit="M")


def hour_starts(market: Market, months: list) -> np.ndarray:
    """Positions of hour starts in `months` with complete data from 1,440 minutes before the hour to its end."""
    pos = np.nonzero(market.minute % 60 == 0)[0]
    pos = pos[(pos >= HISTORY) & (pos + N <= len(market.minute))]
    pos = pos[np.isin(month_of(market.minute[pos]), months)]
    missing = np.concatenate([[0], np.cumsum(~market.observed)])
    return pos[missing[pos + N] - missing[pos - HISTORY] == 0]


def exposed_moves(market: Market, p0: np.ndarray) -> np.ndarray:
    """Delta S_1..Delta S_59 for each hour, shape (H, 59)."""
    return market.r[p0[:, None] + np.arange(EXPOSED)]


def day_of(market: Market, p0: np.ndarray) -> np.ndarray:
    return market.minute[p0] // 1440


# ---------------------------------------------------------------- planner

def risk_aversion(urgency: float, variance: float) -> float:
    """lambda for which the constant-variance planner has half the order left after `urgency` minutes.

    With constant a = lambda * variance / kappa the optimal remaining quantities are
    q_j = sinh(theta (60 - j)) / sinh(60 theta) with cosh(theta) = 1 + a / 2. TWAP (lambda = 0) reaches
    half after 30 minutes, so urgencies of 30 minutes or more give lambda = 0.
    """
    if urgency >= N / 2:
        return 0.0
    lo, hi = 1e-9, 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        left = np.sinh(mid * (N - urgency)) / np.sinh(mid * N)
        lo, hi = (mid, hi) if left > 0.5 else (lo, mid)
    theta = 0.5 * (lo + hi)
    return 2.0 * (np.cosh(theta) - 1.0) * KAPPA / variance


def plan_first_trade(remaining: np.ndarray, variances: np.ndarray, lam: float) -> np.ndarray:
    """First trade of the plan minimizing kappa * sum v^2 + lam * sum var_j q_j^2 over the remaining moves.

    variances has shape (H, n) for the next n exposed moves. The minimizer solves the tridiagonal system
    -q_{k-1} + (2 + lam var_k / kappa) q_k - q_{k+1} = 0 with q_{-1} = remaining and q_n = 0 (Thomas algorithm).
    """
    h, n = variances.shape
    if n == 0:
        return remaining.copy()
    diag = 2.0 + lam * variances / KAPPA
    c = np.empty((h, n))
    d = np.empty((h, n))
    c[:, 0] = -1.0 / diag[:, 0]
    d[:, 0] = remaining / diag[:, 0]
    for k in range(1, n):
        denom = diag[:, k] + c[:, k - 1]
        c[:, k] = -1.0 / denom
        d[:, k] = d[:, k - 1] / denom
    q = d[:, n - 1]
    for k in range(n - 2, -1, -1):
        q = d[:, k] - c[:, k] * q
    return remaining - q


def run_planner(forecaster, market: Market, p0: np.ndarray, lam: float) -> dict:
    """Execute one unit per hour, re-planning every minute. Returns per-hour impact, realized risk and move terms."""
    h = len(p0)
    forecaster.prepare(market, p0)
    remaining = np.ones(h)
    q = np.zeros((h, EXPOSED))  # q[:, t] = q_{t+1}
    impact = np.zeros(h)
    for t in range(N):
        if t == N - 1:
            v = remaining.copy()
        else:
            v = np.clip(plan_first_trade(remaining, forecaster.forecast(t), lam), 0.0, remaining)
        impact += KAPPA * v**2
        remaining = remaining - v
        if t < N - 1:
            q[:, t] = remaining
    moves = exposed_moves(market, p0)
    return {"impact": impact, "risk": (q**2 * moves**2).sum(axis=1), "move": (q * moves).sum(axis=1), "q": q}


def risk_adjusted_cost(result: dict, lam: float) -> np.ndarray:
    """The primary metric C = impact + lam * sum q_j^2 Delta S_j^2, per hour (bps)."""
    return result["impact"] + lam * result["risk"]


# ---------------------------------------------------------------- classical forecasters

def seasonal_profile(market: Market, months: list) -> np.ndarray:
    """Mean squared return per minute of the day over `months`, smoothed by a centered circular moving average."""
    mask = market.observed & np.isin(month_of(market.minute), months)
    mod = market.minute_of_day[mask]
    raw = np.bincount(mod, market.r[mask] ** 2, minlength=1440) / np.bincount(mod, minlength=1440)
    half = PROFILE_SMOOTHING // 2
    padded = np.concatenate([raw[-half:], raw, raw[:half]])
    return np.convolve(padded, np.ones(PROFILE_SMOOTHING) / PROFILE_SMOOTHING, mode="valid")


def deseasonalized(market: Market, profile: np.ndarray) -> np.ndarray:
    return market.r**2 / profile[market.minute_of_day]


def ewma_levels(u: np.ndarray, half_life: float) -> np.ndarray:
    """Exponentially weighted mean of u, level known after each minute."""
    a = 1.0 - 0.5 ** (1.0 / half_life)
    start = float(u[:1440].mean())
    return lfilter([a], [1.0, a - 1.0], u, zi=[(1.0 - a) * start])[0]


def _rolling_mean(u: np.ndarray, window: int) -> np.ndarray:
    """Mean of u over the `window` minutes ending at each position (NaN before enough history)."""
    cum = np.concatenate([[0.0], np.cumsum(u)])
    out = np.full(len(u), np.nan)
    out[window - 1:] = (cum[window:] - cum[:-window]) / window
    return out


def _log_floor(x: np.ndarray, floor: float) -> np.ndarray:
    return np.log(np.maximum(x, floor))


def har_features(u: np.ndarray) -> np.ndarray:
    floor = 1e-6 * float(np.nanmean(u))
    return np.column_stack([_log_floor(_rolling_mean(u, w), floor) for w in HAR_WINDOWS])


def ols(x: np.ndarray, y: np.ndarray):
    design = np.column_stack([x, np.ones(len(x))])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    return coef, float(resid.var())


def ols_predict(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ coef[:-1] + coef[-1]


@dataclass
class HAR:
    coef: np.ndarray
    resid_var: float

    def log_forecast(self, features: np.ndarray) -> np.ndarray:
        """Log of the forecast mean deseasonalized squared return over the next hour, without bias correction."""
        return ols_predict(self.coef, features)

    def levels(self, features: np.ndarray) -> np.ndarray:
        return np.exp(self.log_forecast(features) + 0.5 * self.resid_var)


def fit_har(market: Market, u: np.ndarray, features: np.ndarray, months: list) -> HAR:
    """Fit on decision times every 15 minutes whose features and next-hour target lie in `months` with complete data."""
    target = np.full(len(u), np.nan)
    future = _rolling_mean(u, HAR_TARGET)
    target[:-HAR_TARGET] = future[HAR_TARGET:]  # mean of u[i+1..i+60]
    floor = 1e-6 * float(np.nanmean(u))
    missing = np.concatenate([[0], np.cumsum(~market.observed)])
    i = np.arange(HISTORY, len(u) - HAR_TARGET - 1)
    i = i[(market.minute[i] + 1) % HAR_STEP == 0]
    in_months = np.isin(month_of(market.minute[i]), months) & np.isin(month_of(market.minute[i + HAR_TARGET]), months)
    complete = missing[i + HAR_TARGET + 1] - missing[i - HISTORY + 1] == 0
    i = i[in_months & complete]
    i = i[np.isfinite(features[i]).all(axis=1) & np.isfinite(target[i])]  # Stage 4c: book regressors may be missing
    coef, resid_var = ols(features[i], _log_floor(target[i], floor))
    return HAR(coef, resid_var)


class ConstantForecaster:
    def __init__(self, variance: float):
        self.variance = variance

    def prepare(self, market, p0):
        self.h = len(p0)

    def forecast(self, t):
        return np.full((self.h, EXPOSED - t), self.variance)


class OracleForecaster:
    """Not achievable: the hour's own realized variance per minute, constant within the hour."""

    def prepare(self, market, p0):
        self.level = (exposed_moves(market, p0) ** 2).mean(axis=1)

    def forecast(self, t):
        return np.repeat(self.level[:, None], EXPOSED - t, axis=1)


class SeasonalLevelForecaster:
    """Time-of-day profile x a level known after each minute, flat over the horizon (EWMA and HAR)."""

    def __init__(self, profile: np.ndarray, levels: np.ndarray):
        self.profile, self.levels = profile, levels

    def prepare(self, market, p0):
        self.p0 = p0
        self.shape = self.profile[market.minute_of_day[p0[:, None] + np.arange(EXPOSED)]]

    def forecast(self, t):
        level = self.levels[self.p0 + t - 1]  # known after minute p0 + t - 1
        return self.shape[:, t:] * level[:, None]


# ---------------------------------------------------------------- metrics

def qlike_per_hour(forecaster, market: Market, p0: np.ndarray, times=QLIKE_TIMES) -> np.ndarray:
    """QLIKE of the forecast total variance of the remaining exposed moves, averaged over decision times."""
    forecaster.prepare(market, p0)
    moves2 = exposed_moves(market, p0) ** 2
    losses = []
    for t in times:
        ratio = np.maximum(moves2[:, t:].sum(axis=1), 1e-12) / forecaster.forecast(t).sum(axis=1)
        losses.append(ratio - np.log(ratio) - 1.0)
    return np.mean(losses, axis=0)


def mean_interval(x: np.ndarray, day: np.ndarray, level: float = 0.95, n_boot: int = N_BOOT, seed: int = 0):
    """Mean and a block-bootstrap interval over days."""
    _, idx = np.unique(day, return_inverse=True)
    sums = np.bincount(idx, x)
    counts = np.bincount(idx)
    draws = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = 100.0 * (1.0 - level) / 2.0
    return float(x.mean()), float(np.percentile(boot, tail)), float(np.percentile(boot, 100.0 - tail))


# ---------------------------------------------------------------- classical setup (training data only)

@dataclass
class ClassicalSetup:
    profile: np.ndarray
    reference_variance: float
    lams: dict
    ewma_half_life: float
    ewma_qlike: dict
    har: HAR
    u: np.ndarray
    har_feats: np.ndarray

    def forecasters(self) -> dict:
        return {
            "constant": ConstantForecaster(self.reference_variance),
            "ewma": SeasonalLevelForecaster(self.profile, ewma_levels(self.u, self.ewma_half_life)),
            "har": SeasonalLevelForecaster(self.profile, self.har.levels(self.har_feats)),
        }


def classical_setup(market: Market) -> ClassicalSetup:
    train_p0 = hour_starts(market, TRAIN)
    reference = float(np.median((exposed_moves(market, train_p0) ** 2).mean(axis=1)))
    profile = seasonal_profile(market, TRAIN)
    u = deseasonalized(market, profile)
    ewma_qlike = {hl: float(qlike_per_hour(SeasonalLevelForecaster(profile, ewma_levels(u, hl)), market, train_p0).mean())
                  for hl in EWMA_HALF_LIVES}
    feats = har_features(u)
    return ClassicalSetup(profile, reference, {k: risk_aversion(k, reference) for k in URGENCIES},
                          min(ewma_qlike, key=ewma_qlike.get), ewma_qlike, fit_har(market, u, feats, TRAIN), u, feats)
