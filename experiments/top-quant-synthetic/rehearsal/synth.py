"""Invented market tapes. Every id is ZZQ-*, every date is in the fictitious year 9001+, every price is simulated.

The tape has development | validation | evaluation segments. Development and validation come from `seed_devval`;
the evaluation continuation is generated from a SEPARATE `seed_eval` only after the protocol freeze (the runner
records the dev+val digest first). Policies never receive either seed.

Regimes (both are toys, not calibrated to any market):
- "informative": a hidden two-state market regime (low vol / positive drift, high vol / negative drift) with
  persistence, so volatility and drawdown are partly predictable. Used ONLY for the plumbing rehearsal.
- "nosignal": constant-volatility i.i.d. factor returns; nothing about the future is predictable from the past.
Cross-section: market factor x beta + sector factor + idiosyncratic noise (joint shocks are real co-movement).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import timedelta

from synthledger import (CashDividend, MarketData, MembershipEvent, Quote, Split, make_calendar)

from .numeric import digest

REGIMES = {
    "informative": {"sigma": (0.007, 0.022), "mu": (0.0005, -0.0012), "stay": (0.985, 0.95)},
    "nosignal": {"sigma": (0.011, 0.011), "mu": (0.0003, 0.0003), "stay": (1.0, 1.0)},
}
SECTOR_SIGMA, IDIO_SIGMA = 0.006, 0.012
NEW_NAME = "ZZQ-NEW1"


@dataclass(frozen=True)
class TapeSpec:
    regime: str = "informative"
    n_dev: int = 504
    n_val: int = 252
    n_eval: int = 252
    n_sectors: int = 3
    per_sector: int = 4
    seed_devval: int = 101
    seed_eval: int = 909
    eval_events: bool = True

    def __post_init__(self):
        if self.regime not in REGIMES:
            raise ValueError(f"unknown regime {self.regime!r}")
        if min(self.n_dev, self.n_val, self.n_eval) < 60:
            raise ValueError("segments must have at least 60 sessions")

    @property
    def dev_end(self):  # last development session (validation start close)
        return self.n_dev - 1

    @property
    def val_end(self):  # last validation session (evaluation start close)
        return self.n_dev + self.n_val - 1

    @property
    def n_devval(self):
        return self.n_dev + self.n_val

    @property
    def n_total(self):
        return self.n_dev + self.n_val + self.n_eval

    def names(self):
        return tuple(f"ZZQ-S{k + 1}{chr(65 + j)}" for k in range(self.n_sectors) for j in range(self.per_sector))

    def sectors(self):
        out = {n: f"SECTOR-{n[5]}" for n in self.names()}
        out[NEW_NAME] = "SECTOR-1"
        return out


class _Gen:
    def __init__(self, spec: TapeSpec):
        self.spec, self.p = spec, REGIMES[spec.regime]
        rng = random.Random(spec.seed_devval)
        self.names = spec.names()
        self.beta = {n: rng.uniform(0.6, 1.4) for n in self.names}
        self.price = {n: rng.uniform(20.0, 200.0) for n in self.names}
        self.state = 0
        self.rng = rng

    def step(self, names):
        rng, p = self.rng, self.p
        if rng.random() > p["stay"][self.state]:
            self.state = 1 - self.state
        m = p["mu"][self.state] + p["sigma"][self.state] * rng.gauss(0, 1)
        sect = {f"SECTOR-{k + 1}": SECTOR_SIGMA * rng.gauss(0, 1) for k in range(self.spec.n_sectors)}
        sectors = self.spec.sectors()
        return {n: max(-0.5, self.beta[n] * m + sect[sectors[n]] + IDIO_SIGMA * rng.gauss(0, 1)) for n in names}


def _devval_rows(spec):
    g = _Gen(spec)
    rows = [{n: Quote(g.price[n]) for n in g.names}]
    for _ in range(1, spec.n_devval):
        r = g.step(g.names)
        for n in g.names:
            g.price[n] *= 1.0 + r[n]
        rows.append({n: Quote(g.price[n]) for n in g.names})
    return rows, g


def _initial_membership(cal, names):
    ts = cal[0].open_ts
    return [MembershipEvent(n, "ADD", ts, 0) for n in names]


def devval_market(spec: TapeSpec) -> MarketData:
    """Development + validation only. Safe to build before the freeze."""
    rows, g = _devval_rows(spec)
    cal = make_calendar(spec.n_devval)
    return MarketData(cal, rows, _initial_membership(cal, g.names), sectors=spec.sectors())


def full_market(spec: TapeSpec) -> MarketData:
    """Development + validation + evaluation. The evaluation continuation uses seed_eval and, if enabled, invented
    corporate events (preannounced addition with no prior quote, index exit, halt across a fill, split, dividend)."""
    rows, g = _devval_rows(spec)
    g.rng = random.Random(spec.seed_eval)
    t0 = spec.val_end
    cal = make_calendar(spec.n_total)
    events, actions = _initial_membership(cal, g.names), []
    universe = list(g.names)
    ev = {}
    if spec.eval_events and spec.n_eval >= 160:
        s1a, s1b, s1c, s2b, s3a = "ZZQ-S1A", "ZZQ-S1B", "ZZQ-S1C", "ZZQ-S2B", "ZZQ-S3A"
        ev = {"add": t0 + 40, "exit": t0 + 100, "halt": (t0 + 61, t0 + 62), "split": t0 + 120,
              "div": (t0 + 140, t0 + 150, t0 + 155)}
        noon = timedelta(hours=3)
        events += [MembershipEvent(NEW_NAME, "ADD", cal[t0 + 30].open_ts + noon, ev["add"]),
                   MembershipEvent(s2b, "EXIT", cal[t0 + 90].open_ts + noon, ev["exit"])]
        actions.append(Split(s1c, cal[t0 + 110].open_ts + noon, ev["split"], 2.0))
        g.beta[NEW_NAME] = g.rng.uniform(0.6, 1.4)
    true_price = dict(g.price)
    if ev:
        # Dividend: 1% of the S3A close before the announcement (known when announced), ex 10 sessions later.
        div_amount = None
    for s in range(spec.n_devval, spec.n_total):
        names = universe + ([NEW_NAME] if ev and s >= ev["add"] else [])
        if ev and s == ev["div"][0]:
            div_amount = round(0.01 * true_price["ZZQ-S3A"], 6)
            actions.append(CashDividend("ZZQ-S3A", cal[s].open_ts + timedelta(hours=3), ev["div"][1], ev["div"][2],
                                        div_amount))
        r = g.step(names)
        row = {}
        for n in names:
            if n == NEW_NAME and s == ev.get("add"):
                true_price[n] = 40.0  # first quote at the effective session
            else:
                true_price[n] *= 1.0 + r[n]
            if ev and n == "ZZQ-S1C" and s == ev["split"]:
                true_price[n] /= 2.0  # raw price after a 2-for-1 split; total return unaffected
            if ev and n == "ZZQ-S3A" and s == ev["div"][1]:
                true_price[n] -= div_amount  # ex-date drop by the dividend: total return = r
            halted = ev and n == "ZZQ-S1B" and s in ev["halt"]
            row[n] = Quote(rows[-1][n].price, False) if halted else Quote(true_price[n])
        rows.append(row)
    return MarketData(cal, rows, events, actions=actions, sectors=spec.sectors())


def tape_digest(market: MarketData, upto: int) -> str:
    """Digest of quotes for sessions 0..upto (used to prove the dev+val prefix did not change after the freeze)."""
    return digest([[sorted((k, q.price, q.tradable) for k, q in market.quotes(s).items())] for s in range(upto + 1)])
