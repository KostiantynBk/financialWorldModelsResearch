"""Shared, deterministic core for the UCI 2011 demonstration models.

Arrays are always (week, ticker) with tickers in alphabetical order. Row t of
``opens``/``closes`` is week t; only rows 0..t may be passed for a decision at
the close of week t. Nothing in this module reads files or the network.

Protocol: ../PROTOCOL.md (frozen before any price row was read)
"""
from __future__ import annotations

import itertools

import numpy as np

FEE = 0.001                 # 10 bp per dollar on each equity purchase and sale
RIDGE_LAMBDA = 30.0         # penalty on slopes of standardized features
MIN_WEEKS = 5               # features need weeks t-4..t, i.e. t >= 4
DIRECT_HURDLE = 0.002
DIRECT_SLOTS = 5
STD_FLOOR = 1e-12
TIE_TOL = 1e-12

# Candidate policy class shared by REPLAY and IMAGINE, in the frozen tie order.
CASH_POLICY = {"kind": "cash"}
RULE_GRID = [
    {"kind": "rule", "L": L, "dir": d, "K": K, "theta": th}
    for L, d, K, th in itertools.product((1, 4), (1, -1), (3, 10), (0.0, 0.0025, 0.005))
]
CANDIDATES = [CASH_POLICY] + RULE_GRID          # 25 = always-cash + 24 rules


def policy_name(p: dict) -> str:
    if p["kind"] == "cash":
        return "CASH"
    return f"L{p['L']}_dir{'+' if p['dir'] > 0 else '-'}_K{p['K']}_theta{p['theta']:g}"


# ---------------------------------------------------------------- features
def features_at(opens: np.ndarray, closes: np.ndarray, t: int) -> np.ndarray:
    """Per-stock features at completed week t (needs t >= 4). Shape (n, 3)."""
    if t < 4:
        raise ValueError("features need t >= 4")
    c, o = closes, opens
    f1 = np.log(c[t] / c[t - 1])
    f2 = np.log(c[t] / c[t - 4]) / 4.0
    f3 = np.log(c[t] / o[t])
    return np.column_stack([f1, f2, f3])


def standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd <= STD_FLOOR, 1.0, sd)
    return mean, sd


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = RIDGE_LAMBDA) -> dict:
    """Standardize X on these rows, then closed-form ridge with unpenalized intercept.

    Loss = sum of squared errors + lam * ||slope||^2 (per output). Y may be 1D or 2D.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    one_d = Y.ndim == 1
    Y2 = Y[:, None] if one_d else Y
    mean, sd = standardizer(X)
    Z = (X - mean) / sd
    zbar = Z.mean(axis=0)            # zero up to rounding; kept so the solution is exact
    Zc = Z - zbar
    ybar = Y2.mean(axis=0)
    A = Zc.T @ Zc + lam * np.eye(Z.shape[1])
    B = np.linalg.solve(A, Zc.T @ (Y2 - ybar))
    intercept = ybar - zbar @ B
    return {
        "mean": mean, "sd": sd,
        "slope": B[:, 0] if one_d else B,
        "intercept": float(intercept[0]) if one_d else intercept,
    }


def ridge_predict(model: dict, X: np.ndarray) -> np.ndarray:
    Z = (np.asarray(X, dtype=np.float64) - np.asarray(model["mean"])) / np.asarray(model["sd"])
    return Z @ np.asarray(model["slope"]) + np.asarray(model["intercept"])


# ------------------------------------------------------------- selection
def rank_desc(scores: np.ndarray) -> np.ndarray:
    """Indices by descending score; exact ties broken by alphabetical ticker index."""
    idx = np.arange(scores.size)
    return np.lexsort((idx, -scores))


def top_slots(scores: np.ndarray, threshold: float, slots: int) -> np.ndarray:
    """Equal 1/slots weight on up to `slots` names with score strictly > threshold."""
    w = np.zeros(scores.size)
    chosen = [i for i in rank_desc(scores) if scores[i] > threshold][:slots]
    w[chosen] = 1.0 / slots
    return w


def policy_weights(policy: dict, closes: np.ndarray) -> np.ndarray:
    """Target weights at the close of the last row of `closes` (week t)."""
    n = closes.shape[1]
    t = closes.shape[0] - 1
    if policy["kind"] == "cash" or t < 4:
        return np.zeros(n)
    L = policy["L"]
    score = policy["dir"] * np.log(closes[t] / closes[t - L]) / L
    return top_slots(score, policy["theta"], policy["K"])


def direct_weights(model: dict, opens: np.ndarray, closes: np.ndarray) -> np.ndarray:
    t = closes.shape[0] - 1
    if t < 4:
        return np.zeros(closes.shape[1])
    pred = ridge_predict(model, features_at(opens, closes, t))
    return top_slots(pred, DIRECT_HURDLE, DIRECT_SLOTS)


# ------------------------------------------------------------- ledger
def solve_post_cost_nav(V: float, w: np.ndarray, old: np.ndarray, k: float = FEE) -> float:
    """Exact root of v = V - k * sum|w_i v - old_i| (piecewise linear, increasing)."""
    w = np.asarray(w, dtype=np.float64)
    old = np.asarray(old, dtype=np.float64)
    if V <= 0:
        raise ValueError("non-positive NAV")

    def f(v: float) -> float:
        return v + k * float(np.abs(w * v - old).sum()) - V

    pos = w > 0
    bps = np.sort(old[pos] / w[pos])
    knots = [0.0] + [float(b) for b in bps if 0.0 < b < V] + [V]
    lo, hi = 0.0, V
    for b in knots[1:]:
        if f(b) >= 0.0:
            hi = b
            break
        lo = b
    mid = 0.5 * (lo + hi)
    slope = 1.0 + k * float((w * np.sign(w * mid - old)).sum())
    v = lo - f(lo) / slope
    return float(min(max(v, lo), hi))


def rebalance(shares: np.ndarray, cash: float, prices: np.ndarray, w: np.ndarray,
              k: float = FEE) -> tuple[np.ndarray, float, float]:
    """Self-financing move to target weights w of post-cost NAV at `prices`.

    Returns (new_shares, new_cash, dollar_cost).
    """
    w = np.asarray(w, dtype=np.float64)
    if np.any(w < 0) or w.sum() > 1.0 + 1e-12:
        raise ValueError("weights must be nonnegative with sum <= 1")
    old = shares * prices
    V = cash + float(old.sum())
    v = solve_post_cost_nav(V, w, old, k)
    new_val = w * v
    cost = k * float(np.abs(new_val - old).sum())
    new_cash = V - cost - float(new_val.sum())
    return new_val / prices, float(new_cash), float(cost)


def two_step_reward(decide, opens: np.ndarray, closes: np.ndarray, t: int,
                    k: float = FEE) -> float:
    """Arithmetic final dollars minus 1 for one two-decision episode from 1.0 cash.

    `opens`/`closes` must contain weeks 0..t+2 (recorded or imagined).
    `decide(opens_hist, closes_hist)` sees only rows 0..t, then rows 0..t+1.
    Ends marked at close t+2 (no terminal sale).
    """
    n = closes.shape[1]
    shares, cash = np.zeros(n), 1.0
    for s in (t, t + 1):
        w = decide(opens[: s + 1], closes[: s + 1])
        shares, cash, _ = rebalance(shares, cash, opens[s + 1], w, k)
    return float(cash + shares @ closes[t + 2] - 1.0)


def select_policy(scores) -> int:
    """Highest score; ties within TIE_TOL go to the earliest candidate in CANDIDATES order."""
    best = max(scores)
    for i, s in enumerate(scores):
        if s >= best - TIE_TOL:
            return i
    raise AssertionError("unreachable")
