"""PolicyContext: the only thing a policy sees. A materialized, read-only copy of what is known at the close of t.

It holds no reference to MarketData, the Ledger, or any execution method, and no data after t. This is a
discipline boundary for honest code, not a Python security sandbox.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime
from types import MappingProxyType

from .data import CashAcquisition, CashDividend, Split, StockDistribution, action_session
from .errors import InputError, LookAheadError
from .trade import prefill_state, project_plan


@dataclass(frozen=True, eq=False)
class PolicyContext:
    arm: str
    t: int
    label: str
    decision_ts: datetime
    first_session: int
    quote_history: tuple  # MappingProxy rows {sec: Quote} for sessions first_session..t
    holdings: MappingProxyType  # own shares at the close of t (copy)
    cash: float
    receivable: float
    receivable_schedule: tuple  # ((pay_session, amount), ...) of own receivables at the close of t
    nav: float
    members_now: frozenset
    eligible_next: frozenset  # names a target may hold at the next fill, from announcements by close t
    known_out: frozenset  # held names whose compulsory sale before the next fill is already known
    announced_membership: tuple
    announced_actions: tuple
    filings: tuple  # first-published filings usable at the close of t
    sectors: MappingProxyType  # static synthetic sector labels (no point-in-time sector history)
    fee_rate: float
    half_spread: float
    cash_rate: float
    dust: float

    def quote(self, sec: str, s: int | None = None):
        s = self.t if s is None else s
        if s > self.t:
            raise LookAheadError(f"session {s} is after the decision close t={self.t}")
        if s < self.first_session:
            raise InputError(f"session {s} is before the materialized history (from {self.first_session})")
        q = self.quote_history[s - self.first_session].get(sec)
        if q is None:
            raise InputError(f"no quote for {sec} at session {s}")
        return q

    def total_returns(self, sec: str, lookback: int):
        """Per-session total returns ending at t (raw prices plus split ratio, dividend, distributed shares)."""
        acts = {}
        for a in self.announced_actions:
            if action_session(a) <= self.t and a.security == sec:
                acts[action_session(a)] = a
        out = []
        for s in range(max(self.first_session + 1, self.t - lookback + 1), self.t + 1):
            q0 = self.quote_history[s - 1 - self.first_session].get(sec)
            q1 = self.quote_history[s - self.first_session].get(sec)
            if q0 is None or q1 is None:
                out.append(None)
                continue
            a, value = acts.get(s), q1.price
            if isinstance(a, Split):
                value = q1.price * a.ratio
            elif isinstance(a, CashDividend):
                value = q1.price + a.amount
            elif isinstance(a, StockDistribution):
                value = q1.price + a.ratio * self.quote_history[s - self.first_session][a.new_security].price
            elif isinstance(a, CashAcquisition):
                value = None
            out.append(None if value is None else value / q0.price - 1.0)
        return out

    def prefill(self):
        """t-known (shares, spendable cash, later receivable) just before the next fill, at t marks."""
        acquisitions = tuple((a.security, a.amount, a.pay_session) for a in self.announced_actions
                             if isinstance(a, CashAcquisition) and action_session(a) == self.t + 1)
        return prefill_state(self.holdings, self.cash, self.receivable_schedule, self.t + 1, self.quote_history[-1],
                             self.known_out, acquisitions, self.fee_rate, self.half_spread, self.cash_rate)

    def projection(self, target):
        """Projected fill (a Plan, or None for HOLD) from t-only inputs. The ledger records exactly this."""
        return project_plan(self.prefill(), self.quote_history[-1], self.eligible_next, target, self.fee_rate,
                            self.half_spread, self.dust)

    def projected_fee_fraction(self, target) -> float:
        """f-hat: projected fee + spread of the policy's own trade / projected NAV (0 for HOLD)."""
        plan = self.projection(target)
        return 0.0 if plan is None else plan.cost / plan.nav

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(_canon(self), sort_keys=True).encode()).hexdigest()


def _canon(x):
    if is_dataclass(x) and not isinstance(x, type):
        return {"_type": type(x).__name__, **{f.name: _canon(getattr(x, f.name)) for f in fields(x)}}
    if isinstance(x, (dict, MappingProxyType)):
        return {str(k): _canon(v) for k, v in sorted(x.items())}
    if isinstance(x, (set, frozenset)):
        return sorted(_canon(v) for v in x)
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    raise TypeError(f"unexpected object in policy context: {type(x).__name__}")
