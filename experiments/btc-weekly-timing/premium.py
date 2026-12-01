"""Futures-premium filter on the frozen trend rule: contract choice, premium, flag, filtered actions, episodes.

The rule (fixed before any 2021 return was computed; see results/premium_config.json):
  hold BTC when the frozen 12-week trend says BTC, EXCEPT hold cash when the annualized premium of the dated
  future at Monday 00:00 is strictly above the 80th percentile of the valid readings on the previous 52 Mondays.
No threshold, window or contract rule is searched; everything below is a fixed constant.
"""

import numpy as np

DAY = 86400
MIN_DAYS_TO_EXPIRY = 30  # roll to the next quarterly when the front one has under 30 days left
MAX_STALENESS = 3600  # a reading needs a futures trade in the hour before the decision
LOOKBACK = 52  # previous Monday readings that define "its previous year"
QUANTILE = 0.80  # "top fifth": strictly above the 80th percentile (numpy linear interpolation)
MIN_HISTORY = 40  # fewer valid previous readings -> no filter that week (follow the trend)


def select_contract(terms: dict, t: int):
    """Earliest-expiring quarterly listed before t with at least 30 days to expiry; None if there is none."""
    ok = [(v["expiration_timestamp"], k) for k, v in terms.items()
          if v["creation_timestamp"] < t * 1000 and v["expiration_timestamp"] >= (t + MIN_DAYS_TO_EXPIRY * DAY) * 1000]
    return min(ok)[1] if ok else None


def annualized(futures: float, spot: float, trade_ms: int, expiry_ms: int) -> float:
    """Simple annualized premium (F / S - 1) * 365 / days to expiry, days measured from the trade."""
    days = (expiry_ms - trade_ms) / 1000.0 / DAY
    return (futures / spot - 1.0) * 365.0 / days


def flags(premia, start: int):
    """For readings i >= start: (flag, threshold, n_history). Uses only readings i-52..i-1 (the current excluded)."""
    premia = np.asarray(premia, dtype=float)
    out = []
    for i in range(start, len(premia)):
        prev = premia[max(0, i - LOOKBACK):i]
        prev = prev[np.isfinite(prev)]
        if len(prev) < MIN_HISTORY or not np.isfinite(premia[i]):
            out.append((False, np.nan, len(prev)))
            continue
        thr = float(np.quantile(prev, QUANTILE))
        out.append((bool(premia[i] > thr), thr, len(prev)))
    return out


def filtered(trend_actions, flag_list):
    """The trend, switched to cash in flagged weeks; a flag never turns cash into BTC."""
    trend_actions = np.asarray(trend_actions, dtype=int)
    return trend_actions * (1 - np.asarray(flag_list, dtype=int))


def episodes(rule, base):
    """Maximal runs of consecutive weeks in which the two action sequences differ: [(first, last), ...]."""
    diff = np.asarray(rule) != np.asarray(base)
    runs, i = [], 0
    while i < len(diff):
        if diff[i]:
            j = i
            while j + 1 < len(diff) and diff[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def attribute(diff, runs):
    """Assign each week's net difference to the episode covering it or ending the week before (re-entry costs)."""
    per = [0.0] * len(runs)
    rest = 0.0
    for w, d in enumerate(diff):
        owner = [k for k, (a, b) in enumerate(runs) if a <= w <= b + 1]
        if owner:
            per[owner[-1]] += float(d)
        else:
            rest += float(d)
    return per, rest


def mix_path(w: float, marks, cost: float):
    """Constant BTC weight w rebalanced each Monday (cost on the trade from the drifted weight), zero cash interest.
    Returns weekly net log returns and the daily-marked log-wealth path (start plus seven marks per week)."""
    held, total, net, path = 0.0, 0.0, [], [0.0]
    for m in marks:
        c = np.log(1.0 - cost * abs(w - held))
        rel = m / m[0]
        value = np.log(w * rel + (1.0 - w))
        path += list(total + c + value[1:])
        net.append(c + value[-1])
        total += net[-1]
        held = w * rel[-1] / (w * rel[-1] + (1.0 - w)) if w > 0 else 0.0
    return np.array(net), np.array(path)
