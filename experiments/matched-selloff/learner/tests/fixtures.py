"""Tiny independently fabricated price arrays (NOT the study law): Gaussian log random walk
with arbitrary per-stock scales, seed 4242. Used only for unit tests."""

import numpy as np


def fabricated_prices(E=6, T=72, N=5, seed=4242):
    rng = np.random.default_rng(seed)
    gap = rng.normal(0.0, 0.004, (E, T, N)) + rng.normal(0, 0.002, (E, T, 1))
    body = rng.normal(0.0003, 0.009, (E, T, N)) + rng.normal(0, 0.004, (E, T, 1))
    close = np.empty((E, T, N))
    open_ = np.empty((E, T, N))
    prev = np.full((E, N), 100.0)
    for t in range(T):
        open_[:, t] = prev * np.exp(gap[:, t])
        close[:, t] = open_[:, t] * np.exp(body[:, t])
        prev = close[:, t]
    return open_, close


def fake_aux():
    return {"mu0": 0.0002, "var0": 0.004 ** 2, "mm0": 0.004 ** 2 + 0.0002 ** 2, "s20": 0.008 ** 2}
