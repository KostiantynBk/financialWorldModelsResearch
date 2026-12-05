"""Observed-price features only. Inputs are prices O, C [E,72,5]; nothing hidden."""
import numpy as np

from . import config as K


def observed_returns(O: np.ndarray, C: np.ndarray) -> tuple:
    """Observed gap g[t]=O[t]/C[t-1]-1 (C[-1]=100) and body b[t]=C[t]/O[t]-1."""
    c_prev = np.concatenate([np.full_like(C[:, :1, :], K.PREV_CLOSE), C[:, :-1, :]], axis=1)
    return O / c_prev - 1.0, C / O - 1.0


def feature_tensor(O: np.ndarray, C: np.ndarray) -> np.ndarray:
    """X[e,t,i,:] for forecast of b[t,i] issued at close t-1 (NaN for t<3).

    Uses only observations through close t-1:
      sign(g[t-1,i]), b[t-1,i], mean(b[t-3..t-1,i]), mean_j b[t-1,j]."""
    g, b = observed_returns(O, C)
    E, T, N = b.shape
    X = np.full((E, T, N, K.N_FEATURES), np.nan)
    for t in range(K.FIT_T_FIRST, T):
        X[:, t, :, 0] = np.sign(g[:, t - 1, :])
        X[:, t, :, 1] = b[:, t - 1, :]
        X[:, t, :, 2] = (b[:, t - 3, :] + b[:, t - 2, :] + b[:, t - 1, :]) / 3.0
        X[:, t, :, 3] = b[:, t - 1, :].mean(axis=1)[:, None]
    return X
