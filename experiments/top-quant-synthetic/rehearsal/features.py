"""Shared point-in-time snapshot, the contract v2 menu, and candidate inputs common to P and D.

Everything here is computed from a PolicyContext (decisions) or from the development panel (training) through the
SAME function, `Snapshot.from_returns`, so P and D see identical inputs. Conventions (synthetic placeholders):
- total returns (raw prices plus split/dividend/distribution) from the context; lookback 252 sessions;
- "as-of EW portfolio" = equal-weighted mean of the available returns of the names eligible for the next fill;
- missing returns are imputed with that EW return for pseudo-histories; volatility needs >= 40 of the last 60
  observations and beta >= 120 of the last 252, otherwise the cross-sectional median is used (contract App. A).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .numeric import mean, median, stdev

LOOKBACK = 252
VOL_WIN, MIN_VOL_OBS, MIN_BETA_OBS = 60, 40, 120
LEVELS = (1.0, 0.75, 0.5)
HOLD = "HOLD"


@dataclass(frozen=True)
class Candidate:
    label: str
    order: int  # menu order, the final tie-breaker
    weights: dict  # sec -> weight; cash = 1 - sum


@dataclass
class Snapshot:
    t: int
    names: tuple
    sectors: dict
    rets: dict  # sec -> imputed returns, length LOOKBACK
    market: list
    vol60: dict
    beta: dict
    ew_vol20: float
    ew_vol60: float
    avgcorr60: float
    hold_weights: dict
    equity_now: float

    @classmethod
    def from_returns(cls, t, names, sectors, raw, hold_weights):
        names = tuple(sorted(names))
        L = LOOKBACK
        market = []
        for s in range(L):
            xs = [raw[n][s] for n in names if raw[n][s] is not None]
            market.append(sum(xs) / len(xs) if xs else 0.0)
        rets = {n: [market[s] if raw[n][s] is None else raw[n][s] for s in range(L)] for n in names}
        vol, beta = {}, {}
        for n in names:
            obs = [x for x in raw[n][-VOL_WIN:] if x is not None]
            vol[n] = stdev(obs) if len(obs) >= MIN_VOL_OBS else None
            pairs = [(raw[n][s], market[s]) for s in range(L) if raw[n][s] is not None]
            if len(pairs) >= MIN_BETA_OBS:
                mx, mm = mean(p[0] for p in pairs), mean(p[1] for p in pairs)
                var = sum((p[1] - mm) ** 2 for p in pairs)
                beta[n] = sum((p[0] - mx) * (p[1] - mm) for p in pairs) / var if var > 0 else None
            else:
                beta[n] = None
        vmed, bmed = median(vol.values(), 0.01), median(beta.values(), 1.0)
        vol = {n: (vmed if v is None else v) for n, v in vol.items()}
        beta = {n: (bmed if b is None else b) for n, b in beta.items()}
        return cls(t, names, {n: sectors.get(n, "SECTOR-UNKNOWN") for n in names}, rets, market, vol, beta,
                   stdev(market[-20:]), stdev(market[-VOL_WIN:]), _avg_corr([rets[n][-VOL_WIN:] for n in names]),
                   dict(hold_weights), sum(hold_weights.values()))


def _avg_corr(series):
    zs = []
    for x in series:
        m, s = mean(x), stdev(x)
        zs.append([(v - m) / s for v in x] if s > 0 else None)
    zs = [z for z in zs if z is not None]
    cs = [sum(a * b for a, b in zip(zs[i], zs[j])) / (len(zs[i]) - 1)
          for i in range(len(zs)) for j in range(i + 1, len(zs))]
    return mean(cs) if cs else 0.0


def snapshot_from_ctx(ctx) -> Snapshot:
    """Build the snapshot from the materialized PolicyContext only (no market or ledger access)."""
    names = sorted(ctx.eligible_next)
    raw = {}
    for n in names:
        r = ctx.total_returns(n, LOOKBACK)
        raw[n] = [None] * (LOOKBACK - len(r)) + list(r)
    hold = {}
    for sec, q in ctx.holdings.items():
        if sec in ctx.known_out:
            continue  # sold compulsorily for every arm before the fill: common, treated as cash here
        hold[sec] = q * ctx.quote(sec).price / ctx.nav
    return Snapshot.from_returns(ctx.t, names, dict(ctx.sectors), raw, hold)


def build_menu(snap: Snapshot):
    """HOLD; {EW, IV, LB} x {100, 75, 50}; sector trims of EW-100 (contract v2 menu M; no caps: placeholder)."""
    names, n = snap.names, len(snap.names)
    out = [Candidate(HOLD, 0, dict(snap.hold_weights))]
    inv = {s: 1.0 / snap.vol60[s] for s in names}
    k = max(1, math.floor(0.2 * n))
    high = set(sorted(names, key=lambda s: (-snap.beta[s], s))[:k])
    keep = [s for s in names if s not in high]
    for fam in ("EW", "IV", "LB"):
        for lev in LEVELS:
            if fam == "EW":
                w = {s: lev / n for s in names}
            elif fam == "IV":
                tot = sum(inv.values())
                w = {s: lev * inv[s] / tot for s in names}
            else:
                w = {s: (lev / len(keep) if s in keep else 0.0) for s in names}
            out.append(Candidate(f"{fam}-{round(lev * 100)}", len(out), w))
    sectors = sorted(set(snap.sectors[s] for s in names))
    if len(sectors) > 1:
        for sec in sectors:
            base = {s: 1.0 / n for s in names}
            removed = sum(base[s] / 2 for s in names if snap.sectors[s] == sec)
            others = sum(base[s] for s in names if snap.sectors[s] != sec)
            w = {s: (base[s] / 2 if snap.sectors[s] == sec else base[s] * (1 + removed / others)) for s in names}
            out.append(Candidate(f"TRIM-{sec}", len(out), w))
    return out


def weight_vector(snap: Snapshot, cand: Candidate):
    return [cand.weights.get(s, 0.0) for s in snap.names]


def candidate_features(snap: Snapshot, cand: Candidate):
    """Shared candidate inputs: equity fraction, pseudo-history at the candidate's weights (last 60 sessions,
    constant weights: a descriptive feature, not a backtest), and shared dependence summaries."""
    w = weight_vector(snap, cand)
    e = sum(w)
    p = [sum(wi * snap.rets[s][i] for wi, s in zip(w, snap.names)) for i in range(LOOKBACK - VOL_WIN, LOOKBACK)]
    v, peak, mdd = 1.0, 1.0, 0.0
    for x in p:
        v *= 1 + x
        peak = max(peak, v)
        mdd = max(mdd, 1 - v / peak)
    r20 = math.sqrt(20)
    ratio = snap.ew_vol20 / snap.ew_vol60 if snap.ew_vol60 > 0 else 1.0
    return [e, mean(p) * 20, stdev(p[-20:]) * r20, stdev(p) * r20, mdd, snap.avgcorr60 * e,
            snap.ew_vol20 * r20 * e, ratio * e]


FEATURE_NAMES = ("equity", "pseudo_mean20", "pseudo_vol20", "pseudo_vol60", "pseudo_mdd60", "avgcorr_x_eq",
                 "ewvol20_x_eq", "volratio_x_eq")
