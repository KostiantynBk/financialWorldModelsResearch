"""Deterministic long-only allocator shared by OFF/ON/CAL.

maximize  f.w - (k/2) sum w^2 - c sum|w - w0|   s.t. w >= 0, sum w <= 1,
k = 0.012, c = 0.001. Strictly concave -> unique w. Exact piecewise-linear KKT
solution in the budget multiplier lambda (no iteration, no grid)."""
import numpy as np

from . import config as K


def _w_of_lambda(lam: float, f: np.ndarray, w0: np.ndarray, k: float, c: float) -> np.ndarray:
    a = f - lam
    up = (a - c) / k
    dn = (a + c) / k
    return np.where(up > w0, up, np.where(dn < w0, np.maximum(dn, 0.0), w0))


def solve_target(f, w0, k: float = K.QUAD_PENALTY, c: float = K.ALLOC_FEE_PENALTY) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    w0 = np.asarray(w0, dtype=np.float64)
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(w0))):
        raise ValueError("non-finite forecast or prior weights")
    if np.any(w0 < 0):
        raise ValueError("negative prior weight")
    w = _w_of_lambda(0.0, f, w0, k, c)
    if w.sum() <= 1.0:
        return w
    # S(lambda) = sum w(lambda) is continuous, nonincreasing, piecewise linear.
    bps = np.concatenate([f - c - k * w0, f + c - k * w0, f + c])
    bps = np.unique(bps[bps > 0.0])
    lo, s_lo = 0.0, float(w.sum())
    lam = None
    for hi in bps:
        s_hi = float(_w_of_lambda(hi, f, w0, k, c).sum())
        if s_hi <= 1.0:
            if s_hi == 1.0 or s_lo == s_hi:
                lam = hi
            else:
                lam = lo + (s_lo - 1.0) * (hi - lo) / (s_lo - s_hi)
            break
        lo, s_lo = hi, s_hi
    if lam is None:   # unreachable: S(max(f)+c)=0
        raise RuntimeError("budget multiplier not bracketed")
    w = _w_of_lambda(lam, f, w0, k, c)
    s = w.sum()
    if s > 1.0:
        if s - 1.0 > 1e-12:
            raise RuntimeError(f"budget violated by {s - 1.0}")
        w = w / s
    return w


def objective(w, f, w0, k: float = K.QUAD_PENALTY, c: float = K.ALLOC_FEE_PENALTY) -> float:
    w = np.asarray(w, dtype=np.float64)
    return float(f @ w - 0.5 * k * np.sum(w * w) - c * np.sum(np.abs(w - w0)))


def is_hold(w, w0, tol: float = K.HOLD_TOL) -> bool:
    return bool(np.max(np.abs(np.asarray(w) - np.asarray(w0))) <= tol)
