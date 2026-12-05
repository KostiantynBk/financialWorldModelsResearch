"""Pure synthetic market generation (hidden arrays never reach predictors)."""
import numpy as np

from . import config as K


def draw_primitives(seed: int, n_episodes: int) -> dict:
    """Draw all primitives in the protocol order, episode-major [E,72,5] / [E,72]."""
    rng = np.random.Generator(np.random.PCG64(seed))
    shape = (n_episodes, K.N_SESSIONS, K.N_STOCKS)
    gap = rng.uniform(-K.GAP_HALF_WIDTH, K.GAP_HALF_WIDTH, shape)
    hdraw = 2 * rng.integers(0, 2, shape) - 1
    keep = rng.random(shape)
    zc = rng.uniform(-K.Z_HALF_WIDTH, K.Z_HALF_WIDTH, (n_episodes, K.N_SESSIONS))
    zi = rng.uniform(-K.Z_HALF_WIDTH, K.Z_HALF_WIDTH, shape)
    return {"gap": gap, "hdraw": hdraw.astype(np.int64), "keep": keep, "zc": zc, "zi": zi}


def hidden_state(hdraw: np.ndarray, keep: np.ndarray, persistent: np.ndarray) -> np.ndarray:
    """h[0]=hdraw[0]; F: h[t]=hdraw[t]; P: h[t]=h[t-1] if keep[t]<.80 else hdraw[t].

    persistent: bool [E] (True=P law)."""
    h = hdraw.copy()
    E, T, _ = hdraw.shape
    for e in range(E):
        if not persistent[e]:
            continue
        for t in range(1, T):
            stay = keep[e, t] < K.KEEP_PROB
            h[e, t] = np.where(stay, h[e, t - 1], hdraw[e, t])
    return h


def body_returns(gap: np.ndarray, h: np.ndarray, zc: np.ndarray, zi: np.ndarray) -> np.ndarray:
    sgn_prev = np.zeros_like(gap)
    sgn_prev[:, 1:, :] = np.sign(gap[:, :-1, :])   # sign before t=0 defined as 0
    return (K.B_CONST + K.B_GAP_SIGN * sgn_prev + K.B_HIDDEN * h
            + K.B_COMMON * zc[:, :, None] + K.B_IDIO * zi)


def prices(gap: np.ndarray, b: np.ndarray) -> tuple:
    """O[t]=C[t-1](1+g[t]); C[t]=O[t](1+b[t]); C[-1]=100."""
    E, T, N = gap.shape
    O = np.empty_like(gap)
    C = np.empty_like(gap)
    c_prev = np.full((E, N), K.PREV_CLOSE)
    for t in range(T):
        O[:, t] = c_prev * (1.0 + gap[:, t])
        C[:, t] = O[:, t] * (1.0 + b[:, t])
        c_prev = C[:, t]
    return O, C


def build_market(prims: dict, persistent: np.ndarray) -> dict:
    h = hidden_state(prims["hdraw"], prims["keep"], persistent)
    b = body_returns(prims["gap"], h, prims["zc"], prims["zi"])
    O, C = prices(prims["gap"], b)
    return {"O": O, "C": C, "h": h, "b_true": b}


def fit_or_cal_market(seed: int, n_episodes: int, n_persistent: int) -> tuple:
    prims = draw_primitives(seed, n_episodes)
    persistent = np.zeros(n_episodes, dtype=bool)
    persistent[:n_persistent] = True
    return prims, persistent, build_market(prims, persistent)


def eval_markets(seed: int, n_groups: int) -> tuple:
    """Two forks per group sharing ALL primitives and starting states."""
    prims = draw_primitives(seed, n_groups)
    mP = build_market(prims, np.ones(n_groups, dtype=bool))
    mF = build_market(prims, np.zeros(n_groups, dtype=bool))
    return prims, {"P": mP, "F": mF}
