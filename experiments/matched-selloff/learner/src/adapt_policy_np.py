"""Deployment policy (NumPy only) for the matched-selloff adaptation pilot. Private, synthetic-only.

Evaluator API (agreed with the market/evaluator implementer):
    obj = load(capsule_dir)            # entry "policy.py:load"
    out = obj.act(obs)
obs: open_win, close_win [B, 12, N] = sessions k-12..k-1 (fixed trailing window; nothing from k),
     cash [B], stock_value_prevclose [B, N] (own book at close k-1); shares, nav_prevclose optional.
out: keep [B], w_cash [B], w [B, N] (w_cash + sum w = 1), raw [B, N+2] = [keep, a_cash, a_1..a_N]
     on the closed simplex, announced_equity [B], common_features [B, 6].

Sleeve semantics: keep of every position and of cash retained in kind; the rest (1-keep)V_open is
reallocated: D_i = keep*H_i + w_i*Y, cash = keep*C + w_cash*Y, Y + 0.001*sum|D_i-H_i| = (1-keep)V.
(raw a = [keep, (1-keep) w_cash, (1-keep) w]; Y = (1-keep) y in the training ledger.)

All features are a time-invariant function of the 12-session window and the own book: per-stock raw
gap/body lags (last 5 sessions), and a common surprise/volatility/breadth/comovement state obtained by
running EWMAs over the window's 11 close-to-close equal-stock returns from frozen fit-library constants.
No ticker, time, horizon, branch or label input. Deterministic, stateless, vectorised.
"""

from __future__ import annotations

import json
import os

import numpy as np

LOOKBACK = 5
FEATURE_SCALE = 50.0
HL_FAST = 5.0
HL_SLOW = 20.0
PREV_CLOSE0 = 100.0  # stated price before session 0 (training-side full-episode arrays only)
WINDOW = 12          # fixed trailing observation window (sessions)
N_COMMON = 6
COMMON_NAMES = ("asinh_surprise_last", "ewma_asinh_surprise_fast", "log_vol_fast_ratio",
                "log_vol_slow_ratio", "breadth_last", "comovement_fast")
# state columns
MU, VS, VF, EE, MM, S2, EL, BL = range(8)
N_STATE = 8


def alpha(h: float) -> float:
    return 1.0 - 0.5 ** (1.0 / h)


# ----------------------------------------------------------------------------------------------
# causal common state: surprise / volatility / breadth / comovement of the equal-stock log return
# ----------------------------------------------------------------------------------------------

def init_state(P: int, aux: dict) -> np.ndarray:
    S = np.zeros((P, N_STATE), dtype=np.float64)
    S[:, MU] = aux["mu0"]
    S[:, VS] = aux["var0"]
    S[:, VF] = aux["var0"]
    S[:, MM] = aux["mm0"]
    S[:, S2] = aux["s20"]
    return S


def update_state(S: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Advance the state by one completed session. r [P, N] = log(close_t / close_{t-1}).

    The surprise of session t is measured against the predictor (MU, VS) held BEFORE t.
    """
    a_f, a_s = alpha(HL_FAST), alpha(HL_SLOW)
    m = r.mean(axis=1)
    s2 = (r * r).mean(axis=1)
    b = np.sign(r).mean(axis=1)
    dev = m - S[:, MU]
    e = dev / np.sqrt(S[:, VS])
    out = S.copy()
    out[:, MU] = S[:, MU] + a_s * dev
    out[:, VS] = (1 - a_s) * S[:, VS] + a_s * dev * dev
    out[:, VF] = (1 - a_f) * S[:, VF] + a_f * dev * dev
    out[:, EE] = (1 - a_f) * S[:, EE] + a_f * np.arcsinh(e)
    out[:, MM] = (1 - a_f) * S[:, MM] + a_f * m * m
    out[:, S2] = (1 - a_f) * S[:, S2] + a_f * s2
    out[:, EL] = e
    out[:, BL] = b
    return out


def state_features(S: np.ndarray, aux: dict) -> np.ndarray:
    F = np.empty((S.shape[0], N_COMMON), dtype=np.float64)
    F[:, 0] = np.arcsinh(S[:, EL])
    F[:, 1] = S[:, EE]
    F[:, 2] = 0.5 * np.log(S[:, VF] / aux["var0"])
    F[:, 3] = 0.5 * np.log(S[:, VS] / aux["var0"])
    F[:, 4] = S[:, BL]
    F[:, 5] = S[:, MM] / S[:, S2]
    return F


def price_shocks(open_: np.ndarray, close: np.ndarray) -> np.ndarray:
    """X [P, T, N, 2]: (gap, body) log returns; gap_0 uses the stated previous price 100."""
    open_ = np.asarray(open_, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    if open_.shape != close.shape or open_.ndim != 3:
        raise ValueError("open/close must be [P, T, N] of equal shape")
    if not (np.all(np.isfinite(open_)) and np.all(np.isfinite(close)) and np.all(open_ > 0) and np.all(close > 0)):
        raise ValueError("prices must be finite and positive")
    X = np.empty(open_.shape + (2,), dtype=np.float64)
    X[:, 0, :, 0] = np.log(open_[:, 0] / PREV_CLOSE0)
    X[:, 1:, :, 0] = np.log(open_[:, 1:] / close[:, :-1])
    X[:, :, :, 1] = np.log(close / open_)
    return X


def decision_states(X: np.ndarray, aux: dict) -> np.ndarray:
    """Training-side: SD [P, T, 8], SD[:, d] = window state for decision d (returns of sessions d-W+1..d-1);
    NaN for d < WINDOW. Bitwise identical to window_inputs on the trailing WINDOW sessions."""
    P, T = X.shape[:2]
    r = X[:, :, :, 0] + X[:, :, :, 1]
    out = np.full((P, T, N_STATE), np.nan)
    for d in range(WINDOW, T):
        out[:, d] = window_state(r[:, d - WINDOW + 1:d], aux)
    return out


def window_state(r_win: np.ndarray, aux: dict) -> np.ndarray:
    """Common state for a decision from its window's close-to-close log returns r_win [P, W-1, N]."""
    S = init_state(r_win.shape[0], aux)
    for j in range(r_win.shape[1]):
        S = update_state(S, r_win[:, j])
    return S


def window_inputs(open_win: np.ndarray, close_win: np.ndarray, aux: dict):
    """open/close [P, W, N] for sessions k-W..k-1 -> (lag window [P, L, N, 2], state [P, 8])."""
    o = np.asarray(open_win, dtype=np.float64)
    c = np.asarray(close_win, dtype=np.float64)
    if o.ndim != 3 or o.shape != c.shape or o.shape[1] != WINDOW:
        raise ValueError(f"open_win/close_win must be [B, {WINDOW}, N]")
    if not (np.all(np.isfinite(o)) and np.all(np.isfinite(c)) and np.all(o > 0) and np.all(c > 0)):
        raise ValueError("prices must be finite and positive")
    gap = np.log(o[:, 1:] / c[:, :-1])                 # sessions k-W+1..k-1
    body = np.log(c / o)
    lagwin = np.stack([gap[:, -LOOKBACK:], body[:, -LOOKBACK:]], axis=-1)
    r = gap + body[:, 1:]                                 # close-to-close log returns (same arithmetic as training)
    return lagwin, window_state(r, aux)


# ----------------------------------------------------------------------------------------------
# actor (shared per-stock MLP, pooled book head, sparsemax)
# ----------------------------------------------------------------------------------------------

def sparsemax_np(z: np.ndarray) -> np.ndarray:
    zs = -np.sort(-z, axis=-1)
    n = z.shape[-1]
    k = np.arange(1, n + 1, dtype=np.float64)
    cs = np.cumsum(zs, axis=-1)
    support = (1.0 + k * zs) > cs
    k_star = support.sum(-1, keepdims=True)
    tau = (np.take_along_axis(cs, k_star - 1, axis=-1) - 1.0) / k_star
    p = np.maximum(z - tau, 0.0)
    return p / p.sum(-1, keepdims=True)


def actor_inputs(lagwin: np.ndarray, common: np.ndarray, cash: np.ndarray, values: np.ndarray):
    """-> x [P, N, 38], ctx [P, 27]."""
    P, L, N, _ = lagwin.shape
    lags = np.transpose(lagwin, (0, 2, 1, 3)).reshape(P, N, 2 * L) * FEATURE_SCALE
    V = cash + values.sum(-1)
    w = values / V[:, None]
    wc = cash / V
    ctx = np.concatenate([lags.mean(1), lags.std(1), common, wc[:, None]], axis=-1)
    x = np.concatenate([lags, w[..., None], np.broadcast_to(ctx[:, None, :], (P, N, ctx.shape[-1]))], axis=-1)
    return x, ctx


def actor_logits(params: dict, x: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    h1 = np.tanh(x @ params["W1"] + params["b1"])
    h2 = np.tanh(h1 @ params["W2"] + params["b2"])
    z_s = (h2 @ params["Ws"] + params["bs"])[..., 0]
    g = np.tanh(np.concatenate([h2.mean(1), ctx], axis=-1) @ params["Wb1"] + params["bb1"])
    z_b = g @ params["Wb2"] + params["bb2"]
    return np.concatenate([z_b, z_s], axis=-1)


def announced_equity(action: np.ndarray, cash: np.ndarray, values: np.ndarray) -> np.ndarray:
    V = cash + values.sum(-1)
    return action[:, 0] * (values.sum(-1) / V) + action[:, 2:].sum(-1)


def _check_book(cash, values, P, N, nav=None):
    cash = np.asarray(cash, dtype=np.float64).reshape(P)
    values = np.asarray(values, dtype=np.float64).reshape(P, N)
    if not (np.all(np.isfinite(cash)) and np.all(np.isfinite(values))):
        raise ValueError("book must be finite")
    V = cash + values.sum(-1)
    tol = 1e-9 * np.maximum(np.abs(V), 1.0)
    if np.any(V <= 0) or np.any(cash < -tol) or np.any(values < -tol[:, None]):
        raise ValueError("book must be long-only with positive value")
    cash, values = np.maximum(cash, 0.0), np.maximum(values, 0.0)     # clip float rounding (|x| <= 1e-9 V) only
    if nav is not None:
        nav = np.asarray(nav, dtype=np.float64).reshape(P)
        if np.any(np.abs(nav - cash - values.sum(-1)) > 1e-6 * np.maximum(nav, 1.0)):
            raise ValueError("nav_prevclose inconsistent with cash + stock values")
    return cash, values


def to_sleeve(out: dict) -> dict:
    """raw simplex a = [keep, a_cash, a_stocks] -> evaluator sleeve {keep, w_cash, w}."""
    a = out["action"]
    keep = a[:, 0].copy()
    rest = a[:, 1:]
    tot = rest.sum(-1, keepdims=True)
    hold = tot[:, 0] <= 0.0
    w_all = np.where(hold[:, None], 0.0, rest / np.where(hold[:, None], 1.0, tot))
    w_all[hold, 0] = 1.0
    w_all = w_all / w_all.sum(-1, keepdims=True)
    res = dict(out)
    res.update({"keep": keep, "w_cash": w_all[:, 0].copy(), "w": w_all[:, 1:].copy(), "raw": a})
    return res


class ActorPolicy:
    kind = "actor"

    def __init__(self, params: dict, aux: dict, name: str = ""):
        self.params = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
        self.aux = aux
        self.name = name

    def act_from_inputs(self, lagwin, S, cash, values):
        common = state_features(S, self.aux)
        x, ctx = actor_inputs(lagwin, common, cash, values)
        a = sparsemax_np(actor_logits(self.params, x, ctx))
        return {"action": a, "announced_equity": announced_equity(a, cash, values), "common_features": common}

    def act(self, obs: dict) -> dict:
        lagwin, S = window_inputs(obs["open_win"], obs["close_win"], self.aux)
        P, _, N, _ = lagwin.shape
        cash, values = _check_book(obs["cash"], obs["stock_value_prevclose"], P, N, obs.get("nav_prevclose"))
        return to_sleeve(self.act_from_inputs(lagwin, S, cash, values))

    def act_prefix(self, open_hist, close_hist, cash, values) -> dict:
        """Convenience: full prefix sessions 0..k-1 -> uses only its last WINDOW sessions."""
        return self.act({"open_win": open_hist[:, -WINDOW:], "close_win": close_hist[:, -WINDOW:], "cash": cash,
                         "stock_value_prevclose": values})


# ----------------------------------------------------------------------------------------------
# direct after-cost forecast comparator (no simulator): ridge forecast of each stock's
# H-session log return from the fill open, risk from the same common state, cost-aware choice
# ----------------------------------------------------------------------------------------------

def direct_design(lagwin: np.ndarray, common: np.ndarray) -> np.ndarray:
    """Per-stock design [P, N, 36] = own lags, cross-section mean/std of lags, common features."""
    P, L, N, _ = lagwin.shape
    lags = np.transpose(lagwin, (0, 2, 1, 3)).reshape(P, N, 2 * L) * FEATURE_SCALE
    ctx = np.concatenate([lags.mean(1), lags.std(1), common], axis=-1)
    return np.concatenate([lags, np.broadcast_to(ctx[:, None, :], (P, N, ctx.shape[-1]))], axis=-1)


def project_capped_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of rows of v onto {w >= 0, sum(w) <= 1}."""
    w = np.maximum(v, 0.0)
    over = w.sum(-1) > 1.0
    if np.any(over):
        w[over] = sparsemax_np(v[over])
    return w


def direct_objective(w, mu, f2, d2, H):
    s = w.sum(-1)
    quad = H * (f2 * s * s + d2 * (w * w).sum(-1))
    return (mu * w).sum(-1) - 0.5 * quad


class DirectPolicy:
    kind = "direct"

    def __init__(self, dp: dict, aux: dict, name: str = "DIRECT"):
        self.dp = {k: np.asarray(v, dtype=np.float64) for k, v in dp.items()}
        self.aux = aux
        self.name = name
        self.H = float(self.dp["horizon"])
        self.fee = float(self.dp["fee_rate"])
        self.iters = int(self.dp["solver_iters"])

    def forecast(self, lagwin, S):
        common = state_features(S, self.aux)
        Z = direct_design(lagwin, common)
        Zs = (Z - self.dp["feat_mean"]) / self.dp["feat_std"]
        mu = self.dp["intercept"] + Zs @ self.dp["beta"]
        N = lagwin.shape[2]
        d2 = np.maximum((S[:, S2] - S[:, MM]) * N / (N - 1), 1e-12)
        f2 = np.maximum(S[:, MM] - d2 / N, 0.0)
        return mu, f2, d2, common

    def solve(self, mu, f2, d2):
        H = self.H
        N = mu.shape[1]
        Lc = H * (N * f2 + d2)
        step = (1.0 / Lc)[:, None]
        w = np.zeros_like(mu)
        for _ in range(self.iters):
            grad = mu - H * (f2[:, None] * w.sum(-1, keepdims=True) + d2[:, None] * w)
            w = project_capped_simplex(w + step * grad)
        return w

    def act_from_inputs(self, lagwin, S, cash, values):
        mu, f2, d2, common = self.forecast(lagwin, S)
        V = cash + values.sum(-1)
        w0 = values / V[:, None]
        w_star = self.solve(mu, f2, d2)
        gain = (direct_objective(w_star, mu, f2, d2, self.H) - direct_objective(w0, mu, f2, d2, self.H)
                - self.fee * np.abs(w_star - w0).sum(-1))
        trade = gain > 0.0
        P, N = mu.shape
        a = np.zeros((P, N + 2), dtype=np.float64)
        a[~trade, 0] = 1.0
        a[trade, 1] = np.maximum(1.0 - w_star[trade].sum(-1), 0.0)
        a[trade, 2:] = w_star[trade]
        a[trade] = a[trade] / a[trade].sum(-1, keepdims=True)
        return {"action": a, "announced_equity": announced_equity(a, cash, values), "common_features": common,
                "forecast": mu, "trade": trade}

    def act(self, obs: dict) -> dict:
        lagwin, S = window_inputs(obs["open_win"], obs["close_win"], self.aux)
        P, _, N, _ = lagwin.shape
        cash, values = _check_book(obs["cash"], obs["stock_value_prevclose"], P, N, obs.get("nav_prevclose"))
        return to_sleeve(self.act_from_inputs(lagwin, S, cash, values))

    def act_prefix(self, open_hist, close_hist, cash, values) -> dict:
        """Convenience: full prefix sessions 0..k-1 -> uses only its last WINDOW sessions."""
        return self.act({"open_win": open_hist[:, -WINDOW:], "close_win": close_hist[:, -WINDOW:], "cash": cash,
                         "stock_value_prevclose": values})


# ----------------------------------------------------------------------------------------------
# capsule loading
# ----------------------------------------------------------------------------------------------

def load(capsule_dir: str):
    """Evaluator entry point "policy.py:load"."""
    with open(os.path.join(capsule_dir, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    if int(man["window"]) != WINDOW:
        raise ValueError("window mismatch")
    with np.load(os.path.join(capsule_dir, "aux.npz")) as z:
        aux = {k: float(z[k]) for k in ("mu0", "var0", "mm0", "s20")}
    with np.load(os.path.join(capsule_dir, "weights.npz")) as z:
        params = {k: z[k] for k in z.files}
    if man["treatment"] == "D":
        return DirectPolicy(params, aux, man["policy_id"])
    return ActorPolicy(params, aux, man["policy_id"])
