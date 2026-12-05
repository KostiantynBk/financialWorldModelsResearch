"""Fitting and forecasts: frozen pooled ridge BASE, honest errors, OFF/ON/CAL."""
import numpy as np

from . import config as K
from .features import feature_tensor, observed_returns


def fit_ridge(X: np.ndarray, y: np.ndarray, penalty: float = K.RIDGE_PENALTY) -> dict:
    """min SSE + penalty*||beta||^2 on population-SD standardized features,
    unpenalized intercept (centering is exactly equivalent)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean = X.mean(axis=0)
    sd = X.std(axis=0)          # population SD (ddof=0)
    if np.any(sd <= 0):
        raise ValueError("zero-variance feature in fit")
    Z = (X - mean) / sd
    ybar = y.mean()
    A = Z.T @ Z + penalty * np.eye(Z.shape[1])
    beta = np.linalg.solve(A, Z.T @ (y - ybar))
    return {"feature_mean": mean, "feature_sd": sd, "beta_std": beta, "intercept": float(ybar),
            "penalty": float(penalty), "n_rows": int(X.shape[0])}


def predict_ridge(params: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - params["feature_mean"]) / params["feature_sd"]
    return params["intercept"] + Z @ params["beta_std"]


def fit_rows(O: np.ndarray, C: np.ndarray, t_first: int = K.FIT_T_FIRST) -> tuple:
    """Pooled rows for all episodes, decisions t=t_first..71, all stocks."""
    X = feature_tensor(O, C)
    _, b = observed_returns(O, C)
    Xr = X[:, t_first:, :, :].reshape(-1, K.N_FEATURES)
    yr = b[:, t_first:, :].reshape(-1)
    return Xr, yr


def base_forecasts(params: dict, O: np.ndarray, C: np.ndarray) -> np.ndarray:
    """mu[e,t,i] forecast of b[t,i] issued at close t-1; NaN for t<3."""
    X = feature_tensor(O, C)
    mu = np.full(X.shape[:3], np.nan)
    mu[:, K.FIT_T_FIRST:, :] = predict_ridge(params, X[:, K.FIT_T_FIRST:, :, :])
    return mu


def base_errors(mu: np.ndarray, O: np.ndarray, C: np.ndarray) -> np.ndarray:
    """e[t]=b[t]-mu[t] (observed b, the base prediction fixed before day t)."""
    _, b = observed_returns(O, C)
    return b - mu


def fit_beta(mu: np.ndarray, O: np.ndarray, C: np.ndarray, t_first: int = K.CAL_T_FIRST) -> dict:
    """beta = sum(e_prev*(b-mu)) / sum(e_prev^2), calibration t=4..71, no intercept/clip."""
    e = base_errors(mu, O, C)
    e_prev = e[:, t_first - 1:-1, :]
    resid = e[:, t_first:, :]
    num = float(np.sum(e_prev * resid))
    den = float(np.sum(e_prev * e_prev))
    return {"beta": num / den, "num": num, "den": den, "n_rows": int(e_prev.size)}


def arm_forecasts(mu: np.ndarray, e: np.ndarray, beta: float) -> dict:
    """Forecast of b[t] for t>=4 (NaN earlier): OFF mu, ON mu+e[t-1], CAL mu+beta*e[t-1]."""
    e_prev = np.full_like(e, np.nan)
    e_prev[:, 1:, :] = e[:, :-1, :]
    return {"OFF": mu.copy(), "ON": mu + e_prev, "CAL": mu + beta * e_prev, "e_prev": e_prev}
