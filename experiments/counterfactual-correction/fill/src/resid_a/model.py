"""Six frozen cell means and the three observation-anchored predictors.

Fit inputs: only factual (x, bid, qty, paid). Predictor inputs: only x, observed factual
low quantity, observed factual low cash paid, and the frozen means.
means array axes: [x in (-1,0,1)] x [bid in (low, high)] x [target in (qty, paid)].
"""
import numpy as np

from .config import ARM_KEYS


def fit_cell_means(x, bid, qty, paid):
    x = np.asarray(x, dtype=np.int64)
    bid = np.asarray(bid, dtype=np.int64)
    qty = np.asarray(qty, dtype=np.float64)
    paid = np.asarray(paid, dtype=np.float64)
    means = np.full((3, 2, 2), np.nan, dtype=np.float64)
    counts = np.zeros((3, 2), dtype=np.int64)
    for xi, xv in enumerate((-1, 0, 1)):
        for b in (0, 1):
            m = (x == xv) & (bid == b)
            n = int(m.sum())
            if n == 0:
                raise ValueError(f"empty cell x={xv} bid={b}")
            counts[xi, b] = n
            means[xi, b, 0] = qty[m].mean()
            means[xi, b, 1] = paid[m].mean()
    return means, counts


def predict(x, low_qty, low_paid, means):
    """Predict the alternative high-bid (qty, paid) from the factual low outcome.

    Returns array [arm in (BASE, HALF, FULL)] x [event] x [target in (qty, paid)].
    BASE = mean(high|x); FULL = BASE + (obs_low - mean(low|x)); HALF = BASE + 0.5*residual.
    Raw continuous values: no clipping or rounding.
    """
    xi = np.asarray(x, dtype=np.int64) + 1
    obs = np.stack([np.asarray(low_qty, dtype=np.float64), np.asarray(low_paid, dtype=np.float64)], axis=-1)
    base = means[xi, 1, :]
    resid = obs - means[xi, 0, :]
    out = np.empty((len(ARM_KEYS),) + base.shape, dtype=np.float64)
    out[0] = base
    out[1] = base + 0.5 * resid
    out[2] = base + resid
    return out
