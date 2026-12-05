import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def fabricated_market(T=12, n=30, seed=0, drift=0.0, mom=0.0):
    """Invented weekly opens/closes (week, ticker); not market data."""
    rng = np.random.default_rng(seed)
    O = np.empty((T, n))
    C = np.empty((T, n))
    c_prev = 20.0 + 80.0 * rng.random(n)
    r_prev = np.zeros(n)
    for t in range(T):
        gap = 0.004 * rng.standard_normal(n)
        body = drift + mom * r_prev + 0.03 * rng.standard_normal(n) + 0.01 * rng.standard_normal()
        O[t] = c_prev * np.exp(gap)
        C[t] = O[t] * np.exp(body)
        r_prev = np.log(C[t] / c_prev)
        c_prev = C[t]
    tickers = [f"T{j:02d}" for j in range(n)]
    dates = [f"2011-01-{d:02d}" if d <= 31 else None for d in range(1, T + 1)]
    return dates, tickers, O, C


@pytest.fixture
def market():
    return fabricated_market()
