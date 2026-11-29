"""Stage 5a: a known impact-and-recovery process on replayed prices, and now-or-wait planning (see PLAN.md).

Our purchases leave a price disturbance D that recovers over time. Buying v units in minute t costs
v * D_t + eta_t * v^2 / 2. Each purchase adds w_i * eta_t * v to recovery component i, which then decays with
half-life h_i minutes. The impact strength is eta_t = eta * m_t^alpha, where m_t is a square-root-law
liquidity-cost factor built from the market's trailing 15-minute volatility and volume.

The order (one unit, 60 minutes) is split into twelve 5-minute blocks. At the start of each block a policy buys
an equal share of what remains ("now") or nothing ("wait"); the last block buys whatever remains.
"""

import itertools
from dataclasses import dataclass

import numpy as np

from volatility import month_of

N = 60
BLOCK = 5
BLOCKS = N // BLOCK
WINDOW = 15  # minutes in the trailing liquidity window
M_CLIP = (0.25, 4.0)
TWAP_COST_TARGET = 5.0  # bps: TWAP's impact cost at m = 1 sets each world's eta
POST = 30  # minutes of prices logged after each logged order completes
HALF_LIFE_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0)
SIZES = (0.5, 1.0, 2.0)
MAX_WAIT_PROB = 0.9
BATCH = 64


@dataclass(frozen=True)
class Law:
    """Impact-and-recovery law: component weights, half-lives (minutes), liquidity exponent alpha, strength eta."""
    weights: tuple
    half_lives: tuple
    alpha: float
    eta: float = 1.0

    @property
    def rho(self) -> np.ndarray:
        return 2.0 ** (-1.0 / np.asarray(self.half_lives, dtype=float))

    def kernel(self, n: int) -> np.ndarray:
        """K[u, t] = sum_i w_i rho_i^(t - u) for t > u, else 0: the disturbance at t per unit of eta * v at u."""
        lag = np.arange(n)[None, :] - np.arange(n)[:, None]
        k = np.zeros((n, n))
        for w, r in zip(self.weights, self.rho):
            k += np.where(lag > 0, w * r ** np.clip(lag, 0, None), 0.0)
        return k

    def with_eta(self, eta: float) -> "Law":
        return Law(self.weights, self.half_lives, self.alpha, float(eta))


WORLD_C = Law((1.0,), (5.0,), 0.0)  # control: Obizhaeva-Wang type, constant liquidity
WORLD_S = Law((0.5, 0.5), (2.0, 30.0), 1.0)  # main: liquidity-dependent impact, two-timescale recovery


# ---------------------------------------------------------------- schedules

def sequences(first_block: int = 0) -> np.ndarray:
    """All now (True) / wait (False) sequences for blocks first_block..11, shape (S, 12 - first_block).

    The last block is always now. Row 0 is all-now (TWAP from here on).
    """
    free = BLOCKS - 1 - first_block
    combos = list(itertools.product([True, False], repeat=free))
    flags = np.array(combos, dtype=bool).reshape(len(combos), free)
    return np.concatenate([flags, np.ones((len(flags), 1), dtype=bool)], axis=1)


def minute_fractions(flags: np.ndarray) -> np.ndarray:
    """Per-minute purchases, as fractions of the quantity remaining at the first block, for flags (S, b)."""
    s, b = flags.shape
    left = np.ones(s)
    out = np.zeros((s, b * BLOCK))
    for k in range(b):
        piece = np.where(flags[:, k], left / (b - k), 0.0)
        out[:, k * BLOCK:(k + 1) * BLOCK] = (piece / BLOCK)[:, None]
        left = left - piece
    return out


# ---------------------------------------------------------------- costs

def path_cost(v: np.ndarray, eta: np.ndarray, kmat: np.ndarray, d0_path=0.0) -> np.ndarray:
    """Impact cost of purchases v (..., M) with strengths eta (..., M); d0_path is the earlier disturbance per minute."""
    d = d0_path + (eta * v) @ kmat
    return (v * d).sum(-1) + 0.5 * (eta * v * v).sum(-1)


def simulate(v: np.ndarray, eta: np.ndarray, law: Law, comp0=None):
    """Exact minute-by-minute simulation. Returns impact cost (H,), disturbance at each minute start (H, M + 1)
    and the final component states (H, n_components)."""
    h, m = v.shape
    comp = np.zeros((h, len(law.weights))) if comp0 is None else comp0.copy()
    w, rho = np.asarray(law.weights), law.rho
    cost = np.zeros(h)
    path = np.zeros((h, m + 1))
    for t in range(m):
        path[:, t] = comp.sum(axis=1)
        cost += v[:, t] * path[:, t] + 0.5 * eta[:, t] * v[:, t] ** 2
        comp = (comp + w * (eta[:, t] * v[:, t])[:, None]) * rho
    path[:, m] = comp.sum(axis=1)
    return cost, path, comp


def calibrate(law: Law) -> Law:
    """Set eta so TWAP's impact cost at m = 1 equals TWAP_COST_TARGET bps."""
    twap = minute_fractions(sequences(0)[:1])
    unit = float(path_cost(twap, np.ones_like(twap), law.kernel(N))[0])
    return law.with_eta(TWAP_COST_TARGET / unit)


def cost_matrix(eta: np.ndarray, law: Law) -> np.ndarray:
    """Impact cost of all 2,048 full-hour sequences in each hour, from a clean start: shape (H, 2048)."""
    f = minute_fractions(sequences(0))
    k = law.kernel(N)
    out = np.empty((len(eta), len(f)))
    for i in range(0, len(eta), BATCH):
        e = eta[i:i + BATCH, None, :]
        out[i:i + BATCH] = path_cost(f[None], e, k)
    return out


# ---------------------------------------------------------------- liquidity

def _trailing_mean(x: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Mean over the `window` minutes before each position (not including it); NaN if any is missing."""
    ok = np.isfinite(x)
    c = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    n = np.concatenate([[0], np.cumsum(ok)])
    out = np.full(len(x), np.nan)
    i = np.arange(window, len(x))
    full = n[i] - n[i - window] == window
    out[i] = np.where(full, (c[i] - c[i - window]) / window, np.nan)
    return out


def liquidity_factor(market, months: list) -> np.ndarray:
    """m_t = (sigma_t / sigma_bar) / sqrt(V_t / V_bar), from the 15 minutes before t, clipped to [0.25, 4].

    sigma_bar and V_bar are minute-of-day averages over `months`. Uses only data before minute t.
    """
    r2 = np.where(market.observed, market.r ** 2, np.nan)
    vol = np.where(market.observed, np.expm1(market.log_volume), np.nan)
    sig, v = np.sqrt(_trailing_mean(r2)), _trailing_mean(vol)
    mod = market.minute_of_day
    use = np.isin(month_of(market.minute), months) & np.isfinite(sig) & np.isfinite(v)
    sbar = np.bincount(mod[use], sig[use], minlength=1440) / np.bincount(mod[use], minlength=1440)
    vbar = np.bincount(mod[use], v[use], minlength=1440) / np.bincount(mod[use], minlength=1440)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (sig / sbar[mod]) / np.sqrt(v / vbar[mod])
    return np.clip(m, *M_CLIP)


class LiquidityForecast:
    """For each horizon j = 1..N, log m_{t+j} regressed on log m_t over the fitting months."""

    def __init__(self, m: np.ndarray, market, months: list, step: int = 7):
        idx = np.nonzero(np.isin(month_of(market.minute), months))[0][::step]
        idx = idx[idx + N < len(m)]
        logm = np.log(m)
        self.a, self.b = np.zeros(N), np.ones(N)
        for j in range(1, N):
            x, y = logm[idx], logm[idx + j]
            ok = np.isfinite(x) & np.isfinite(y)
            self.b[j], self.a[j] = np.polyfit(x[ok], y[ok], 1)

    def path(self, m_now: np.ndarray, n: int) -> np.ndarray:
        """Forecast m for the next n minutes, starting with the current (known) value: shape (H, n)."""
        j = np.arange(n)
        return np.exp(self.a[j][None, :] + self.b[j][None, :] * np.log(m_now)[:, None])


# ---------------------------------------------------------------- planner

class Planner:
    """At each block, evaluate every remaining now/wait sequence under a model law and take the cheapest's first step."""

    def __init__(self, law: Law):
        self.law = law
        self.seqs = [sequences(k) for k in range(BLOCKS)]
        self.fracs = [minute_fractions(s) for s in self.seqs]
        self.kfull = law.kernel(N)

    def evaluate(self, k: int, remaining: np.ndarray, comp: np.ndarray, eta_path: np.ndarray):
        """Expected cost of each sequence from block k: (H, S). eta_path (H, M) is the model's strength forecast."""
        f = self.fracs[k]
        m = f.shape[1]
        kmat = self.kfull[:m, :m]
        decay = self.law.rho[None, :] ** np.arange(m)[:, None]  # (M, n_components)
        d0 = comp @ decay.T  # (H, M)
        out = np.empty((len(remaining), len(f)))
        for i in range(0, len(remaining), BATCH):
            e = eta_path[i:i + BATCH, None, :]
            quad = path_cost(f[None], e, kmat)  # (b, S): cost of the fractions from a clean start
            lin = f[None] @ d0[i:i + BATCH, :, None]  # (b, S, 1): earlier disturbance paid on the fractions
            rem = remaining[i:i + BATCH, None]
            out[i:i + BATCH] = rem ** 2 * quad + rem * lin[..., 0]
        return out


def run_planner(planner: Planner, true_law: Law, eta_true: np.ndarray, model_eta_fn, model_eta_executed: np.ndarray):
    """Execute the order in every hour with a planner.

    eta_true (H, N): the true strengths. model_eta_fn(k) -> (H, N - 5k): the model's forecast strengths from block k.
    model_eta_executed (H, N): the strengths the model attributes to executed minutes (for its disturbance state).
    Returns true impact cost (H,), purchases (H, N), expected cost now - wait per decision (H, 11) and waits (H, 11).
    """
    h = len(eta_true)
    remaining = np.ones(h)
    comp = np.zeros((h, len(planner.law.weights)))
    v = np.zeros((h, N))
    delta = np.full((h, BLOCKS - 1), np.nan)
    waits = np.zeros((h, BLOCKS - 1), dtype=bool)
    w, rho = np.asarray(planner.law.weights), planner.law.rho
    for k in range(BLOCKS):
        if k < BLOCKS - 1:
            costs = planner.evaluate(k, remaining, comp, model_eta_fn(k))
            now = planner.seqs[k][:, 0]
            best_now, best_wait = costs[:, now].min(axis=1), costs[:, ~now].min(axis=1)
            delta[:, k] = best_now - best_wait
            go = best_now <= best_wait
            waits[:, k] = ~go
        else:
            go = np.ones(h, dtype=bool)
        piece = np.where(go, remaining / (BLOCKS - k), 0.0)
        for t in range(k * BLOCK, (k + 1) * BLOCK):
            v[:, t] = piece / BLOCK
            comp = (comp + w * (model_eta_executed[:, t] * v[:, t])[:, None]) * rho
        remaining = remaining - piece
    cost, _, _ = simulate(v, eta_true, true_law)
    return cost, v, delta, waits


# ---------------------------------------------------------------- randomized logs and the fitted recovery rule

def observed_after(market, p0: np.ndarray, n: int) -> np.ndarray:
    """Hours whose minutes p0 .. p0 + n - 1 are all observed."""
    p0 = p0[p0 + n <= len(market.minute)]
    missing = np.concatenate([[0], np.cumsum(~market.observed)])
    return p0[missing[p0 + n] - missing[p0] == 0]


def make_logs(market, pool: np.ndarray, law: Law, m: np.ndarray, n_hours: int, seed: int):
    """Randomized executions: size 0.5/1/2, wait probability U(0, 0.9), independent now/wait per block.

    Returns logged purchases (n, N + POST), observed price changes per minute (n, N + POST) and the hours used.
    """
    rng = np.random.default_rng(seed)
    pool = observed_after(market, pool, N + POST)
    pool = pool[np.isfinite(m[pool[:, None] + np.arange(N + POST)]).all(axis=1)]  # 0/0 liquidity factor: no trading
    hours = np.sort(rng.choice(pool, size=n_hours, replace=False))
    size = rng.choice(SIZES, size=n_hours)
    wait_prob = rng.uniform(0.0, MAX_WAIT_PROB, size=n_hours)
    flags = np.concatenate([rng.random((n_hours, BLOCKS - 1)) >= wait_prob[:, None],
                            np.ones((n_hours, 1), dtype=bool)], axis=1)
    v = np.zeros((n_hours, N + POST))
    v[:, :N] = size[:, None] * minute_fractions(flags)
    window = hours[:, None] + np.arange(N + POST)
    eta = law.eta * m[window] ** law.alpha
    _, path, _ = simulate(v, eta, law)
    d_price = market.r[window] + np.diff(path, axis=1)
    return v, d_price, hours


def fit_recovery_rule(v: np.ndarray, d_price: np.ndarray):
    """Obizhaeva-Wang fit: linear impact, one exponential recovery, constant liquidity.

    For each half-life on the grid the strength is the least-squares slope of the observed price changes on the
    model's unit-strength disturbance changes; the half-life with the smallest squared error is kept.
    """
    best = None
    for h in HALF_LIFE_GRID:
        _, x, _ = simulate(v, np.ones_like(v), Law((1.0,), (h,), 0.0, 1.0))
        dx = np.diff(x, axis=1)
        eta = float((dx * d_price).sum() / (dx * dx).sum())
        sse = float(((d_price - eta * dx) ** 2).sum())
        if best is None or sse < best[2]:
            best = (h, eta, sse)
    return Law((1.0,), (best[0],), 0.0, best[1]), {"half_life": best[0], "eta": best[1]}
