"""Metrics for the side-by-side report. Research (complete-horizon) window and full-window shadow proxy are kept
separate; paired statistics join realized NAVs on actual session timestamps and reject mismatched calendars.
Nothing here is an official score, rank or evidence about a real strategy."""
from __future__ import annotations

import math
import random

from synthledger.metrics import max_drawdown, shadow_score

from .numeric import mean, quantile, stdev

PERIODS = 252


def nav_series(ledger, lo, hi):
    """[(session label, close timestamp, NAV)] for sessions lo..hi of one ledger."""
    cal = ledger.market.calendar
    out = [(d.label, cal[d.session].close_ts.isoformat(), d.nav) for d in ledger.daily if lo <= d.session <= hi]
    if not out or out[0][0] != cal[lo].label or out[-1][0] != cal[hi].label:
        raise ValueError(f"{ledger.arm}: NAV rows do not cover sessions {lo}..{hi}")
    return out


def joined_log_diffs(series_a, series_b):
    """Paired daily net log-return differences, joined on (label, close timestamp). Any mismatch raises."""
    ka = [(x[0], x[1]) for x in series_a]
    kb = [(x[0], x[1]) for x in series_b]
    if ka != kb:
        raise ValueError("paired series have different session timestamps (calendar mismatch)")
    ra = [math.log(b[2] / a[2]) for a, b in zip(series_a, series_a[1:])]
    rb = [math.log(b[2] / a[2]) for a, b in zip(series_b, series_b[1:])]
    return [x - y for x, y in zip(ra, rb)]


def stationary_bootstrap(diffs, mean_block=63, resamples=2000, seed=20261201, level=0.90):
    """Politis-Romano stationary bootstrap of the annualized mean over CALENDAR SESSIONS (not stocks)."""
    n = len(diffs)
    rng = random.Random(seed)
    p = 1.0 / mean_block
    stats = []
    for _ in range(resamples):
        i, tot = rng.randrange(n), 0.0
        for _ in range(n):
            tot += diffs[i]
            i = rng.randrange(n) if rng.random() < p else (i + 1) % n
        stats.append(PERIODS * tot / n)
    a = (1 - level) / 2
    return {"estimate": PERIODS * mean(diffs), "lo": quantile(stats, a), "hi": quantile(stats, 1 - a),
            "mean_block": mean_block, "resamples": resamples, "seed": seed, "sessions": n}


def arm_metrics(ledger, schedule, trace):
    res = nav_series(ledger, schedule.start, schedule.research_end)
    navs = [x[2] for x in res]
    lr = [math.log(b / a) for a, b in zip(navs, navs[1:])]
    days = [d for d in ledger.daily if schedule.start < d.session <= schedule.research_end]
    prev = {d.session: d.nav for d in ledger.daily}
    sh = shadow_score([d.nav for d in ledger.daily])
    expo = {d.session: d.exposure for d in ledger.daily}
    by_period = [mean(expo[s] for s in range(f, f + schedule.horizon)) for f in schedule.fills]
    return {
        "arm": ledger.arm,
        "net_log_return": math.log(navs[-1] / navs[0]),
        "ann_vol": stdev(lr) * math.sqrt(PERIODS),
        "max_drawdown": max_drawdown(navs),
        "avg_exposure": mean(d.exposure for d in days),
        "exposure_by_period": by_period,  # mean exposure over sessions fill..fill+19 of each holding period
        "turnover": sum(d.traded_value / prev[d.session - 1] for d in days),
        "fees": sum(d.fee for d in days),
        "compulsory_fees": sum(d.compulsory_fee for d in days),
        "decisions": len(trace),
        "hold_share": mean(1.0 if r["action"] == "HOLD" else 0.0 for r in trace),
        "full_window_shadow_proxy": sh.value,
        "full_window_shadow_status": sh.status,
        "full_window_sessions": f"{ledger.daily[0].session}..{ledger.daily[-1].session}",
        "research_window_sessions": f"{schedule.start}..{schedule.research_end}",
    }


def within_budget(m, ref, vol_mult=1.10, mdd_add=0.05):
    """Contract v2 common risk budget relative to EW-100 on the same span."""
    return (m["ann_vol"] <= vol_mult * ref["ann_vol"] + 1e-12
            and m["max_drawdown"] <= ref["max_drawdown"] + mdd_add + 1e-12)


def l1(a, b):
    keys = set(a) | set(b)
    return sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def decision_differences(trace_a, trace_b):
    """Share of decisions whose action labels differ, and the mean L1 distance of the post-decision target weights
    (HOLD = own drifted weights), so the same label from different books is not treated as the same trade."""
    if [r["t"] for r in trace_a] != [r["t"] for r in trace_b]:
        raise ValueError("decision sessions differ")
    lab = mean(1.0 if a["action"] != b["action"] else 0.0 for a, b in zip(trace_a, trace_b))
    dist = [l1(a["target_weights"], b["target_weights"]) for a, b in zip(trace_a, trace_b)]
    return {"label_differs_share": lab, "mean_l1_target_distance": mean(dist), "max_l1_target_distance": max(dist)}
