"""Invented two-level sell book and IOC 100-share buy fills (truth side).

L = 35 + 5x + U shares at $50.00; T = 65 + 5x + W total shares up to $50.01.
shared law: W = U if H < 0.75 else V; independent law: W = V.
Low limit (50.00) fills L for 50*L. High limit (50.01) consumes the cheaper level first:
fills T for 50*L + 50.01*(T-L). Fees are zero.
"""
import numpy as np

from .config import PRICE_HIGH, PRICE_LOW, SHARED_PROB


def draw_train(rng: np.random.Generator, n: int) -> dict:
    """Training draws in the exact protocol order: x, U, V, H, regime, bid."""
    x = rng.integers(-1, 2, n)
    U = rng.integers(-12, 13, n)
    V = rng.integers(-12, 13, n)
    H = rng.random(n)
    regime = rng.integers(0, 2, n)  # 1 = shared
    bid = rng.integers(0, 2, n)  # 1 = high
    return {"x": x, "U": U, "V": V, "H": H, "regime": regime, "bid": bid}


def draw_eval(rng: np.random.Generator, n: int) -> dict:
    """Evaluation draws in the exact protocol order: x, U, V, H (no bid/label RNG)."""
    x = rng.integers(-1, 2, n)
    U = rng.integers(-12, 13, n)
    V = rng.integers(-12, 13, n)
    H = rng.random(n)
    return {"x": x, "U": U, "V": V, "H": H}


def depths(x, U, V, H, shared):
    """Return (L, T) integer share depths. `shared` is bool (scalar or array)."""
    x = np.asarray(x, dtype=np.int64)
    U = np.asarray(U, dtype=np.int64)
    V = np.asarray(V, dtype=np.int64)
    H = np.asarray(H, dtype=np.float64)
    L = 35 + 5 * x + U
    W_shared = np.where(H < SHARED_PROB, U, V)
    W = np.where(np.asarray(shared, dtype=bool), W_shared, V)
    T = 65 + 5 * x + W
    return L, T


def fill(bid_high, L, T):
    """Fill of the IOC 100-share buy. Returns (qty float64, paid float64 USD)."""
    bid_high = np.asarray(bid_high, dtype=bool)
    L = np.asarray(L, dtype=np.int64)
    T = np.asarray(T, dtype=np.int64)
    low_paid = PRICE_LOW * L.astype(np.float64)
    high_paid = PRICE_LOW * L.astype(np.float64) + PRICE_HIGH * (T - L).astype(np.float64)
    qty = np.where(bid_high, T, L).astype(np.float64)
    paid = np.where(bid_high, high_paid, low_paid)
    return qty, paid


def check_design_invariants(L, T) -> None:
    L = np.asarray(L)
    T = np.asarray(T)
    if not (np.all(T - L >= 6) and np.all(T <= 100) and np.all(L >= 0)):
        raise AssertionError("design invariant violated: need T-L>=6, T<=100, L>=0")
