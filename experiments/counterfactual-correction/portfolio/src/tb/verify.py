"""Independent replay used only for verification of saved traces.

Y is solved by enumerating trade-direction patterns (different algorithm from the
breakpoint scan in ledger.py)."""
import itertools

import numpy as np

from . import config as K


def post_fee_value_by_patterns(w, H, V, fee: float = K.FEE_RATE) -> float:
    w = np.asarray(w, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    sols = []
    for s in itertools.product((-1.0, 1.0), repeat=len(w)):
        s = np.array(s)
        den = 1.0 + fee * float(np.sum(s * w))
        Y = (V + fee * float(np.sum(s * H))) / den
        d = w * Y - H
        tol = 1e-9 * max(1.0, abs(V))
        if np.all(s * d >= -tol):
            sols.append(Y)
    if not sols:
        raise RuntimeError("no consistent trade-direction pattern")
    sols = np.array(sols)
    if np.max(sols) - np.min(sols) > 1e-7 * max(1.0, abs(V)):
        raise RuntimeError("inconsistent pattern solutions")
    return float(np.median(sols))


def replay_account(targets, hold, O_dec, C_dec, C_prev_dec, initial: float = K.INITIAL_CASH) -> dict:
    """Replay holdings from saved targets/hold flags; returns w0, nav_close, fees."""
    n, N = targets.shape
    shares = np.zeros(N)
    cash = float(initial)
    w0s = np.zeros((n, N))
    navc = np.zeros(n)
    fees = np.zeros(n)
    for j in range(n):
        nav_prev = cash + float(shares @ C_prev_dec[j])
        w0s[j] = shares * C_prev_dec[j] / nav_prev
        if not hold[j]:
            H = shares * O_dec[j]
            V = cash + float(H.sum())
            Y = post_fee_value_by_patterns(targets[j], H, V)
            fees[j] = K.FEE_RATE * float(np.sum(np.abs(targets[j] * Y - H)))
            shares = targets[j] * Y / O_dec[j]
            cash = (1.0 - float(np.sum(targets[j]))) * Y
        navc[j] = cash + float(shares @ C_dec[j])
    return {"w0": w0s, "nav_close": navc, "fee": fees}
