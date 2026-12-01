"""Weekly BTC-or-cash study: marks, targets, features, ledger, decision rule, simple rules and hindsight.

Clock (UTC): the signal uses only bars closed by Monday 00:00; entry/exit is the first trade (open) of the 01:00
hourly bar; the week ends at the next Monday's 01:00 mark. Marks: entry plus the next seven daily 01:00 opens.
R = log(mark_7 / mark_0); D = largest fractional peak-to-trough decline among the eight marks (daily-marked
drawdown, not intraday worst loss). Score of a week for holding a (1 = BTC, 0 = cash) after holding p:
    a R + (1 - a) r_cash + log(1 - c |a - p|) - penalty a D.
"""

import numpy as np

HOUR, DAY = 3600, 86400
COST = 0.0025
PENALTY = 0.10
WINDOWS = (7, 28, 84)
FEATURES = [f"ret_{w}d" for w in WINDOWS] + [f"rv_{w}d" for w in WINDOWS]
LOOKBACK_HOURS = 24  # how far back a feature may look for the last traded close before a cutoff


def cash_log_return(annual_rate: float) -> float:
    return 7.0 / 365.0 * np.log1p(annual_rate)


class Hourly:
    """Contiguous hourly grid starting at t0 (bucket starts); NaN where Coinbase returned no bucket."""

    def __init__(self, times, grid):
        self.t0 = int(times[0])
        self.n = len(times)
        self.open, self.close, self.volume = grid["open"], grid["close"], grid["volume"]
        ok = np.isfinite(self.close[1:]) & np.isfinite(self.close[:-1])
        lr = np.zeros(self.n)
        lr[1:][ok] = np.log(self.close[1:][ok] / self.close[:-1][ok])
        self.cum_sq = np.concatenate([[0.0], np.cumsum(lr ** 2)])

    def index(self, t: int) -> int:
        return (int(t) - self.t0) // HOUR

    def mark(self, t: int) -> float:
        """Open (first trade) of the bucket starting at t; NaN if missing. Never filled."""
        i = self.index(t)
        return float(self.open[i]) if 0 <= i < self.n else np.nan

    def last_close(self, cutoff: int) -> float:
        """Close of the latest bucket that closed by the cutoff (looks back at most 24 buckets)."""
        i = self.index(cutoff - HOUR)
        for j in range(i, max(i - LOOKBACK_HOURS, -1), -1):
            if 0 <= j < self.n and np.isfinite(self.close[j]):
                return float(self.close[j])
        return np.nan

    def realized_vol(self, cutoff: int, days: int) -> float:
        """sqrt of the sum of squared hourly close-to-close log returns of buckets closing in (cutoff - days, cutoff]."""
        hi = self.index(cutoff - HOUR) + 1
        lo = self.index(cutoff - days * DAY)
        if lo < 1 or hi > self.n:
            return np.nan
        return float(np.sqrt(self.cum_sq[hi] - self.cum_sq[lo]))


def week_marks(h: Hourly, monday: int) -> np.ndarray:
    entry = monday + HOUR
    return np.array([h.mark(entry + k * DAY) for k in range(8)])


def targets(marks: np.ndarray):
    """R, D and the seven daily increments (which sum to R)."""
    logm = np.log(marks)
    drawdown = 1.0 - marks / np.maximum.accumulate(marks)
    return float(logm[-1] - logm[0]), float(drawdown.max()), np.diff(logm)


def features(h: Hourly, cutoff: int) -> np.ndarray:
    """Trailing 7/28/84-day log returns and realized volatilities, from bars closed by the cutoff."""
    p = h.last_close(cutoff)
    rets = [np.log(p / h.last_close(cutoff - w * DAY)) for w in WINDOWS]
    vols = [h.realized_vol(cutoff, w) for w in WINDOWS]
    return np.array(rets + vols)


# ---------------------------------------------------------------- ledger and decisions

def ledger(actions, R, D, cost=COST, r_cash=0.0, penalty=PENALTY, p0=0):
    a = np.asarray(actions, dtype=float)
    prev = np.concatenate([[p0], a[:-1]])
    cost_term = np.log(1.0 - cost * np.abs(a - prev))
    net = a * R + (1.0 - a) * r_cash + cost_term
    return {"net": net, "score": net - penalty * a * D, "cost": cost_term, "switches": int(np.abs(a - prev).sum()),
            "exposure": float(a.mean())}


def decide(er: float, ed: float, prev: int, cost=COST, r_cash=0.0, penalty=PENALTY) -> int:
    """The common one-week rule: the action with the higher predicted score; an exact tie keeps the holding."""
    s_btc = er + np.log(1.0 - cost * (1 - prev)) - penalty * ed
    s_cash = r_cash + np.log(1.0 - cost * prev)
    return 1 if s_btc > s_cash else 0 if s_cash > s_btc else prev


def forecast_policy(er, ed, cost=COST, r_cash=0.0, penalty=PENALTY, p0=0):
    """Sequential decisions from predicted E[R], E[D]; a missing forecast keeps the prior position."""
    out, prev = [], p0
    for r, d in zip(er, ed):
        prev = prev if not (np.isfinite(r) and np.isfinite(d)) else decide(r, d, prev, cost, r_cash, penalty)
        out.append(prev)
    return np.array(out)


def trend_policy(ret84, p0=0):
    """BTC if the 84-day trailing return at the cutoff is positive; a missing input keeps the prior position."""
    out, prev = [], p0
    for x in ret84:
        prev = prev if not np.isfinite(x) else int(x > 0)
        out.append(prev)
    return np.array(out)


def hindsight(R, D, cost=COST, r_cash=0.0, penalty=PENALTY, p0=0):
    """Unattainable best sequence of holdings with the same switching costs (dynamic programming)."""
    n = len(R)
    value = np.array([0.0 if p0 == 0 else -np.inf, 0.0 if p0 == 1 else -np.inf])
    back = np.zeros((n, 2), dtype=int)
    for w in range(n):
        new = np.empty(2)
        for s in (0, 1):
            gain = s * R[w] + (1 - s) * r_cash - penalty * s * D[w]
            options = [value[q] + np.log(1.0 - cost * abs(s - q)) + gain for q in (0, 1)]
            back[w, s] = int(np.argmax(options))
            new[s] = max(options)
        value = new
    actions = np.zeros(n, dtype=int)
    actions[-1] = int(np.argmax(value))
    for w in range(n - 1, 0, -1):
        actions[w - 1] = back[w, actions[w]]
    return actions


# ---------------------------------------------------------------- ridge (simple direct predictor)

class Ridge:
    """Sum-of-squares ridge on fit-standardized features; alpha on the slopes only (intercept unpenalized)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, x, y):
        self.mu, self.sd = x.mean(axis=0), x.std(axis=0)
        z = (x - self.mu) / self.sd
        self.intercept = float(y.mean())
        self.coef = np.linalg.solve(z.T @ z + self.alpha * np.eye(z.shape[1]), z.T @ (y - self.intercept))
        return self

    def predict(self, x):
        return self.intercept + ((x - self.mu) / self.sd) @ self.coef


def training_origins(h: Hourly, data_start: int, label_cutoff: int):
    """Daily 00:00 origins after the 84-day warm-up whose seven-day label (to the 01:00 mark) ends before the
    cutoff; rows with any missing feature or mark are dropped (and counted)."""
    first = data_start + (max(WINDOWS) + 1) * DAY
    origins = np.arange(first, label_cutoff, DAY)
    origins = origins[origins + HOUR + 7 * DAY < label_cutoff]
    x, r, d, dropped = [], [], [], 0
    for o in origins:
        f = features(h, int(o))
        m = week_marks(h, int(o))
        if not (np.isfinite(f).all() and np.isfinite(m).all()):
            dropped += 1
            continue
        R, D, _ = targets(m)
        x.append(f)
        r.append(R)
        d.append(D)
    return np.array(x), np.array(r), np.array(d), int(len(origins)), dropped
