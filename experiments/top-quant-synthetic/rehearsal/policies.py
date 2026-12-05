"""Schedule, allocator U, the arms (B rule, learned D/P, controls) and the runner.

Every policy is a function of the materialized PolicyContext only. The runner records the context fingerprint
(snapshot digest) and the full candidate table at the close of t, BEFORE the ledger advances to the fill.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from synthledger import Decision, Ledger

from .features import HOLD, LEVELS, LOOKBACK, Candidate, build_menu, snapshot_from_ctx
from .paths import HORIZON

KAPPA = 0.10  # contract v2: fixed positive drawdown penalty in U (chooses actions; never evaluates them)
TIE_TOL = 1e-12


@dataclass(frozen=True)
class Schedule:
    """Decision at the start close, fills exactly HORIZON sessions apart, last decision only if its holding
    period completes inside the tape. Sessions after the last complete period are carried (no sale) and enter
    only the full-window shadow proxy."""
    start: int
    last: int
    horizon: int = HORIZON

    @property
    def decisions(self):
        out, d = [], self.start
        while d + 1 + self.horizon <= self.last:
            out.append(d)
            d += self.horizon
        if not out:
            raise ValueError("no complete holding period in the window")
        return out

    @property
    def fills(self):
        return [d + 1 for d in self.decisions]

    @property
    def research_end(self):
        return self.fills[-1] + self.horizon

    def check(self):
        f = self.fills
        if any(b - a != self.horizon for a, b in zip(f, f[1:])):
            raise ValueError("fills must be exactly `horizon` sessions apart")
        return self


def target_of(c: Candidate):
    return None if c.label == HOLD else tuple(sorted((s, w) for s, w in c.weights.items() if w > 0))


def is_all_cash(c: Candidate) -> bool:
    """True when the candidate holds no equity at all (every weight exactly zero, or no weights)."""
    return all(w == 0 for w in c.weights.values())


def require_zero_cash_rate(cash_rate):
    """The learned rehearsal values ALL residual cash at zero (paths.evaluate, labels, this target), for any mix of
    cash and equity. A nonzero cash return needs a reviewed evaluator change, not just an Assumptions field."""
    if cash_rate != 0:
        raise ValueError(f"nonzero cash remuneration {cash_rate!r} is unsupported by the learned rehearsal "
                         "(evaluator values residual cash at zero); fail closed")


def riskless_cash_targets(cands, estimates, cash_rate):
    """Common analytical target for BOTH learned arms: an all-cash candidate earns gross log return 0 with MDD 0 when
    cash remuneration is zero, whatever a model would extrapolate. Its projected fee f-hat is untouched (a sale to
    cash keeps its genuine cost). Any nonzero cash rate is rejected for the whole menu, all-cash candidate or not."""
    require_zero_cash_rate(cash_rate)
    out, flags = [], []
    for c, e in zip(cands, estimates):
        if is_all_cash(c):
            out.append((0.0, 0.0))
            flags.append(True)
        else:
            out.append(e)
            flags.append(False)
    return out, flags


def choose(cands, estimates, fhats, kappa=KAPPA):
    """U(a) = E[log(1+R20)] - kappa E[MDD20] + log(1 - f-hat). Ties: lower f-hat, then menu order."""
    rows = []
    for c, (el, em), f in zip(cands, estimates, fhats):
        rows.append({"action": c.label, "order": c.order, "equity": sum(c.weights.values()), "fhat": f,
                     "elog": el, "emdd": em, "U": el - kappa * em + math.log(1.0 - f)})
    best = max(r["U"] for r in rows)
    tied = [r for r in rows if r["U"] >= best - TIE_TOL]
    pick = min(tied, key=lambda r: (r["fhat"], r["order"]))
    return rows, pick["order"], len(tied) > 1


def _decision(arm, t, c):
    if c.label == HOLD:
        return Decision.hold(arm, t)
    return Decision.weights(arm, t, c.label, {s: w for s, w in c.weights.items() if w > 0})


def learned_policy(arm, model):
    """D or P: same snapshot, menu, projected costs, kappa and tie rule; only the estimator differs."""
    def decide(ctx):
        require_zero_cash_rate(ctx.cash_rate)
        snap = snapshot_from_ctx(ctx)
        cands = build_menu(snap)
        fh = [ctx.projected_fee_fraction(target_of(c)) for c in cands]
        raw, info = model.estimate(snap, cands, ctx.t)
        est, analytic = riskless_cash_targets(cands, raw, ctx.cash_rate)
        rows, k, tie = choose(cands, est, fh)
        for r, (el, em), a in zip(rows, raw, analytic):
            if a:
                r.update({"analytic_cash_target": True, "model_elog": el, "model_emdd": em})
        c = cands[k]
        return _decision(arm, ctx.t, c), {"candidates": rows, "tie": tie, "announced_equity": sum(c.weights.values()),
                                          "hold_weights": snap.hold_weights, "target_weights": c.weights,
                                          "candidate_weights": {x.label: x.weights for x in cands}, **info}
    return decide


def _rule_info(ctx, snap, c):
    """Rules do not score candidates; record the chosen f-hat and what HOLD would have cost (zero)."""
    return {"candidates": [{"action": c.label, "fhat": ctx.projected_fee_fraction(target_of(c)),
                            "equity": sum(c.weights.values())},
                           {"action": HOLD, "fhat": ctx.projected_fee_fraction(None), "equity": snap.equity_now}],
            "announced_equity": sum(c.weights.values()), "hold_weights": snap.hold_weights,
            "target_weights": c.weights, "candidate_weights": {c.label: c.weights, HOLD: snap.hold_weights}}


def ew_level_policy(arm, level_of_t, label="EW"):
    """EW over names eligible for the next fill at an equity level given by level_of_t(ctx, snap)."""
    def decide(ctx):
        snap = snapshot_from_ctx(ctx)
        lev = level_of_t(ctx, snap)
        n = len(snap.names)
        c = Candidate(f"{label}-{round(lev * 100, 2):g}", 1, {s: lev / n for s in snap.names})
        return _decision(arm, ctx.t, c), _rule_info(ctx, snap, c)
    return decide


def vt_level(sigma_star):
    """VT: equal weight at the menu equity level nearest min(1, sigma*/sigma_hat_60); ties -> higher level."""
    def level(ctx, snap):
        x = min(1.0, sigma_star / snap.ew_vol60) if snap.ew_vol60 > 0 else 1.0
        return min(LEVELS, key=lambda lev: (abs(lev - x), -lev))
    return level


def run_arm(market, arm, decide, schedule: Schedule, assumptions, lookback=LOOKBACK + 1):
    """One ledger per arm; the policy sees only PolicyContext. Returns (ledger, trace)."""
    schedule.check()
    led = Ledger(market, arm, assumptions, start_session=schedule.start)
    when, trace = set(schedule.decisions), []

    def policy(ctx):
        if ctx.t not in when:
            return None
        snapshot = ctx.fingerprint()  # digest of everything the policy can see, before the fill is revealed
        d, info = decide(ctx)
        trace.append({"arm": arm, "t": ctx.t, "label": ctx.label, "decision_ts": ctx.decision_ts.isoformat(),
                      "snapshot_digest": snapshot, "action": d.action, **info})
        return d

    led.run(policy, schedule.last, lookback)
    fills = {e["decision_session"]: e for e in led.events if e["kind"] in ("fill", "hold")}
    if len(led.decisions) != len(trace):
        raise RuntimeError("trace and ledger decisions disagree")
    for rec, drec in zip(trace, led.decisions):
        rec["decision_sha256"] = drec["sha256"]
        rec["ledger_fhat"] = drec["projected_fee_fraction"]
        chosen = [r for r in rec["candidates"] if r["action"] == rec["action"]]
        if chosen and abs(chosen[0]["fhat"] - drec["projected_fee_fraction"]) > 1e-15:
            raise RuntimeError("policy f-hat differs from the ledger's record")
        e = fills[rec["t"]]
        day = led.daily[rec["t"] + 1 - schedule.start]
        rec["fill"] = {"session": rec["t"] + 1, "kind": e["kind"], "fee": e.get("fee", 0.0),
                       "turnover": e.get("turnover", 0.0), "traded_value": e.get("traded_value", 0.0),
                       "realized_weights": e.get("realized_weights"), "nav_after": day.nav,
                       "exposure_after": day.exposure}
    led.finish()
    return led, trace
