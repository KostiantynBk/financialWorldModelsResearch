"""Everything fitted on the separate price-only FIT library (once, then frozen):
aux normalisation constants, the empirical kNN joint world, the direct ridge forecaster
and the comparator auxiliaries. Nothing here sees the actor library or evaluation data."""

from __future__ import annotations

import numpy as np

import adapt_policy_np as dep


def fit_aux(X_fit: np.ndarray) -> dict:
    r = X_fit[:, 1:, :, 0] + X_fit[:, 1:, :, 1]      # close-to-close log returns, sessions 1..T-1
    m = r.mean(-1)
    return {"mu0": float(m.mean()), "var0": float(m.var()), "mm0": float((m * m).mean()),
            "s20": float((r * r).mean(-1).mean())}


class KnnWorld:
    """Fixed-neighbour empirical joint transition model over whole fit-library dates.

    key(date t)    = the 6 causal common features after session t-1 (standardised on the keys)
    outcome(date t) = the whole cross-section of (gap, body) log returns of session t
    conditional draw (I): the floor(u*K)-th nearest key (stable: distance, then index)
    unconditional draw (U): date floor(u*M) of the same library (history-blind)
    The same uniform u is used by I and U. Stock j of the sampled date maps to stock j
    (stocks are anonymous; cross-stock shocks of a date stay together)."""

    def __init__(self, keys: np.ndarray, outcomes: np.ndarray, K: int, aux: dict):
        self.key_mean = keys.mean(0)
        self.key_std = keys.std(0)
        if np.any(self.key_std <= 0):
            raise ValueError("degenerate world key")
        self.keys = (keys - self.key_mean) / self.key_std
        self.outcomes = outcomes
        self.K = int(K)
        self.M = keys.shape[0]
        self.aux = aux

    def neighbours(self, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = (F - self.key_mean) / self.key_std
        d2 = ((q[:, None, :] - self.keys[None, :, :]) ** 2).sum(-1)
        order = np.argsort(d2, axis=1, kind="stable")[:, :self.K]
        return order, np.take_along_axis(d2, order, axis=1)

    def draw_index(self, S_prev: np.ndarray, u: np.ndarray, conditional: bool):
        u = np.asarray(u, dtype=np.float64)
        if np.any(u < 0) or np.any(u >= 1):
            raise ValueError("uniforms must be in [0, 1)")
        if conditional:
            nb, d2 = self.neighbours(dep.state_features(S_prev, self.aux))
            j = np.floor(u * self.K).astype(np.int64)
            return nb[np.arange(len(u)), j], np.sqrt(d2[np.arange(len(u)), j])
        return np.floor(u * self.M).astype(np.int64), None

    def sample(self, S_dec: np.ndarray, u: np.ndarray, conditional: bool):
        """S_dec = window state of the decision whose next session is drawn."""
        idx, dist = self.draw_index(S_dec, u, conditional)
        return self.outcomes[idx], idx, dist                     # [B, N, 2] whole cross-section


def build_world(X_fit: np.ndarray, SD_fit: np.ndarray, aux: dict, K: int, outcome_sessions=(12, 71)) -> KnnWorld:
    """SD_fit = decision-indexed window states; key of outcome session t = features of decision t's window."""
    lo, hi = outcome_sessions
    keys, outs = [], []
    for t in range(lo, hi + 1):
        keys.append(dep.state_features(SD_fit[:, t], aux))
        outs.append(X_fit[:, t])
    # date order: episode-major, then session
    keys = np.stack(keys, axis=1).reshape(-1, dep.N_COMMON)
    outs = np.stack(outs, axis=1).reshape(-1, X_fit.shape[2], 2)
    return KnnWorld(keys, outs, K, aux)


def direct_target(X: np.ndarray, k: int, H: int) -> np.ndarray:
    """log(close_{k+H-1} / open_k) per stock = body_k + sum_{t=k+1}^{k+H-1} (gap_t + body_t)."""
    y = X[:, k, :, 1].copy()
    for t in range(k + 1, k + H):
        y += X[:, t, :, 0] + X[:, t, :, 1]
    return y


def fit_direct(X_fit: np.ndarray, SD_fit: np.ndarray, aux: dict, H: int, lam: float, decisions=(12, 67),
               fee_rate: float = 0.001, solver_iters: int = 1000) -> dict:
    lo, hi = decisions
    if hi + H - 1 > X_fit.shape[1] - 1:
        raise ValueError("direct target beyond the episode")
    Z, Y = [], []
    L = dep.LOOKBACK
    for k in range(lo, hi + 1):
        common = dep.state_features(SD_fit[:, k], aux)
        Z.append(dep.direct_design(X_fit[:, k - L:k], common).reshape(-1, 36))
        Y.append(direct_target(X_fit, k, H).reshape(-1))
    Z = np.concatenate(Z)
    Y = np.concatenate(Y)
    mean, std = Z.mean(0), Z.std(0)
    std = np.where(std > 0, std, 1.0)
    Zs = (Z - mean) / std
    ybar = Y.mean()
    beta = np.linalg.solve(Zs.T @ Zs + lam * np.eye(Zs.shape[1]), Zs.T @ (Y - ybar))
    resid = Y - ybar - Zs @ beta
    return {"feat_mean": mean, "feat_std": std, "beta": beta, "intercept": np.float64(ybar),
            "horizon": np.float64(H), "fee_rate": np.float64(fee_rate), "solver_iters": np.float64(solver_iters),
            "_n_obs": int(len(Y)), "_r2_in_sample": float(1 - resid.var() / Y.var())}


def comparator_aux(SD_fit: np.ndarray, decisions=(12, 71)) -> dict:
    lo, hi = decisions
    vs = np.sqrt(SD_fit[:, lo:hi + 1, dep.VS]).ravel()
    vf = np.sqrt(SD_fit[:, lo:hi + 1, dep.VF]).ravel()
    return {"median_sqrt_VS_hl20_fit": float(np.median(vs)), "median_sqrt_VF_hl5_fit": float(np.median(vf)),
            "definition": "sqrt of the causal EWMA (halflife 20 / 5) of the squared deviation of the equal-stock "
                          "mean close-to-close log return from its EWMA(20) predictor, run over the 12-session window "
                          "fit-library decisions 12..71 (only offered; evaluator may define its own comparator)."}
