"""Self-financing float64 ledger. Decide at close t-1, fill at open t, mark at close t.

Weights are post-fee fractions at the open: with pre-open notionals H=shares*O and
V=cash+sum H, solve Y + fee*sum|w_i Y - H_i| = V; stock notionals w_i Y, cash (1-sum w) Y.
Exact HOLD (max|w-w0|<=1e-12) retains shares and cash; the opening gap accrues to shares."""
import numpy as np

from . import config as K
from .allocate import solve_target, is_hold


def solve_post_fee_value(w, H, V, fee: float = K.FEE_RATE) -> float:
    """Unique Y with Y + fee*sum|w_i Y - H_i| = V (phi strictly increasing, piecewise linear)."""
    w = np.asarray(w, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)

    def phi(Y):
        return Y + fee * np.sum(np.abs(w * Y - H))

    pos = w > 0
    bps = np.unique(H[pos] / w[pos])
    bps = bps[bps > 0.0]
    lo, p_lo = 0.0, phi(0.0)
    if p_lo > V:
        raise RuntimeError("fee on liquidation exceeds value")
    for hi in bps:
        p_hi = phi(hi)
        if p_hi >= V:
            if p_hi == p_lo:
                return float(hi)
            return float(lo + (V - p_lo) * (hi - lo) / (p_hi - p_lo))
        lo, p_lo = hi, p_hi
    slope = 1.0 + fee * float(np.sum(w))   # beyond all breakpoints every w_i>0 is a buy
    return float(lo + (V - p_lo) / slope)


def rotate(shares, cash: float, O_t, w, fee: float = K.FEE_RATE) -> dict:
    H = shares * O_t
    V = cash + float(H.sum())
    Y = solve_post_fee_value(w, H, V, fee)
    notional = w * Y
    traded = notional - H
    fees = fee * float(np.sum(np.abs(traded)))
    new_cash = (1.0 - float(np.sum(w))) * Y
    return {"H": H, "V": V, "Y": Y, "new_shares": notional / O_t, "new_cash": new_cash,
            "traded_notional": traded, "fee": fees, "conservation_residual": V - Y - fees}


def run_account(target_fn, O, C, initial_cash: float = K.INITIAL_CASH) -> dict:
    """Simulate one account over decisions t=8..71.

    target_fn(j, t, w0) -> target weights, called at close t-1 with prior-close weights
    w0 only (no opened price, time-of-day data or hidden state)."""
    T0, T1, N = K.FIRST_DECISION_T, K.LAST_DECISION_T, K.N_STOCKS
    n = T1 - T0 + 1
    tr = {k: np.zeros((n, N)) for k in ("w0", "target", "shares_pre", "shares_post",
                                        "order_shares", "traded_notional")}
    for k in ("cash_pre", "cash_post", "nav_close_prev", "nav_open_pre", "Y", "fee",
              "nav_open_post", "nav_close", "conservation_residual", "max_abs_w_minus_w0"):
        tr[k] = np.zeros(n)
    tr["hold"] = np.zeros(n, dtype=bool)
    shares = np.zeros(N)
    cash = float(initial_cash)
    for j, t in enumerate(range(T0, T1 + 1)):
        nav_prev = cash + float(shares @ C[t - 1])
        w0 = shares * C[t - 1] / nav_prev
        w = np.asarray(target_fn(j, t, w0), dtype=np.float64)
        hold = is_hold(w, w0)
        tr["w0"][j], tr["target"][j], tr["hold"][j] = w0, w, hold
        tr["max_abs_w_minus_w0"][j] = float(np.max(np.abs(w - w0)))
        tr["shares_pre"][j], tr["cash_pre"][j], tr["nav_close_prev"][j] = shares, cash, nav_prev
        H = shares * O[t]
        V = cash + float(H.sum())
        tr["nav_open_pre"][j] = V
        if hold:
            tr["Y"][j], tr["fee"][j] = V, 0.0
        else:
            r = rotate(shares, cash, O[t], w)
            tr["Y"][j], tr["fee"][j] = r["Y"], r["fee"]
            tr["traded_notional"][j] = r["traded_notional"]
            tr["conservation_residual"][j] = r["conservation_residual"]
            tr["order_shares"][j] = r["new_shares"] - shares
            shares, cash = r["new_shares"], r["new_cash"]
            if cash < 0.0:
                if cash < -1e-9:
                    raise RuntimeError(f"negative cash {cash}")
        tr["shares_post"][j], tr["cash_post"][j] = shares, cash
        tr["nav_open_post"][j] = cash + float(shares @ O[t])
        tr["nav_close"][j] = cash + float(shares @ C[t])
    return tr


def forecast_target_fn(forecast_rows):
    """forecast_rows[j] = forecast of b[t=8+j] issued at close t-1."""
    return lambda j, t, w0: solve_target(forecast_rows[j], w0)


def cash_target_fn():
    return lambda j, t, w0: np.zeros_like(w0)


def equal_buy_hold_target_fn():
    """Buy equal 1/5 post-fee targets once at open t=8, then exact HOLD."""
    return lambda j, t, w0: (np.full_like(w0, 1.0 / K.N_STOCKS) if j == 0 else w0.copy())
