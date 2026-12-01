"""Research metrics from ledger NAV rows, and an UNOFFICIAL shadow score.

The shadow score mimics the shape 'period return / period volatility, zero risk-free rate'. Its observation
frequency and volatility convention are PLACEHOLDERS (official details unknown pre-reveal); it is never ranked.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from .errors import InputError


def _navs(navs):
    navs = [float(v) for v in navs]
    if len(navs) < 2 or any(not (math.isfinite(v) and v > 0) for v in navs):
        raise InputError("need >= 2 positive finite NAVs")
    return navs


def log_returns(navs):
    navs = _navs(navs)
    return [math.log(b / a) for a, b in zip(navs, navs[1:])]


def max_drawdown(navs) -> float:
    """max over s <= u of 1 - V_u / V_s (contract v2, App. C)."""
    peak, mdd = -math.inf, 0.0
    for v in _navs(navs):
        peak = max(peak, v)
        mdd = max(mdd, 1.0 - v / peak)
    return mdd


@dataclass(frozen=True)
class ShadowScore:
    value: float | None
    status: str  # "defined" or the reason it is undefined
    label: str = "UNOFFICIAL shadow score (placeholder convention); not an Arena score"


def shadow_score(navs, ddof: int = 1, zero_tol: float = 1e-12) -> ShadowScore:
    """(V_end / V_start - 1) / stdev(per-session simple returns). Undefined when the denominator is zero
    (|stdev| <= zero_tol): this applies to any flat NAV path, not to the word 'cash'."""
    navs = _navs(navs)
    rets = [b / a - 1.0 for a, b in zip(navs, navs[1:])]
    if len(rets) < 2:
        return ShadowScore(None, "undefined: fewer than two returns")
    vol = statistics.stdev(rets) if ddof == 1 else statistics.pstdev(rets)
    if vol <= zero_tol:
        return ShadowScore(None, "undefined: zero volatility (zero denominator)")
    return ShadowScore((navs[-1] / navs[0] - 1.0) / vol, "defined")


def annualized_mean_log_diff(navs_a, navs_b, periods: int = 252) -> float:
    """Annualized mean of paired daily net log-NAV return differences (contract v2 primary statistic)."""
    ra, rb = log_returns(navs_a), log_returns(navs_b)
    if len(ra) != len(rb):
        raise InputError("paired series must cover the same sessions")
    return periods * sum(a - b for a, b in zip(ra, rb)) / len(ra)


def summarize(ledger) -> dict:
    days = ledger.daily
    navs = [d.nav for d in days]
    after = days[1:] or days
    return {
        "arm": ledger.arm,
        "sessions": f"{days[0].session}..{days[-1].session}",
        "nav_start": navs[0],
        "nav_end": navs[-1],
        "net_log_return": math.log(navs[-1] / navs[0]),
        "total_fees": sum(d.fee for d in days),
        "compulsory_fees": sum(d.compulsory_fee for d in days),
        "spread_cost": sum(d.spread_cost for d in days),
        "traded_value": sum(d.traded_value for d in days),
        "turnover_sum": sum(d.traded_value / n for d, n in zip(days[1:], navs)) if len(days) > 1 else 0.0,
        "avg_equity_exposure": sum(d.exposure for d in after) / len(after),
        "max_drawdown": max_drawdown(navs) if len(navs) > 1 else 0.0,
        "shadow_score": shadow_score(navs) if len(navs) > 1 else ShadowScore(None, "undefined: one NAV"),
        "decisions": len(ledger.decisions),
    }
