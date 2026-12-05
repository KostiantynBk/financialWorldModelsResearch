"""One self-financing policy book per arm, driven by common exogenous market data.

Session order (session s):
  1. start of s: cash remuneration (placeholder 0); corporate actions with ex/effective s applied to the holdings at
     the close of s-1 (split -> share count, dividend -> receivable, distribution -> new shares); receivables due paid.
  2. close of s: marks = Quote.price at s. Compulsory events for EVERY arm, including HOLD, each charged once:
     cash acquisitions -> receivable (no fee); index exits and distributed non-members -> sold at this close if
     tradable (fee k on traded value), else kept as a pending compulsory sale until the first tradable close.
  3. close of s: the decision announced at the close of s-1 is filled from the arm's OWN drifted holdings.
  4. NAV(s) = positions at marks + cash + receivables, net of every fee.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from types import MappingProxyType

from .assumptions import Assumptions
from .context import PolicyContext
from .data import (CashAcquisition, CashDividend, MarketData, Split, StockDistribution)
from .errors import InputError, LedgerError
from .trade import Plan, plan_rebalance  # noqa: F401

HOLD = "HOLD"


@dataclass(frozen=True)
class Decision:
    arm: str
    session: int  # announced at the close of this session; filled at the close of session + 1
    action: str  # menu label, e.g. "HOLD", "EW-100"
    target: tuple | None = None  # ((security, weight), ...); cash = 1 - sum(weights); None only for HOLD

    @classmethod
    def hold(cls, arm: str, session: int) -> "Decision":
        return cls(arm, session, HOLD, None)

    @classmethod
    def weights(cls, arm: str, session: int, action: str, weights: dict) -> "Decision":
        return cls(arm, session, action, tuple(sorted(weights.items())))


def apply_caps(weights: dict, cap: float, dust: float = 1e-12) -> dict:
    """Allocator helper: clip weights at `cap`, redistribute the excess pro rata over uncapped names; when no
    uncapped room remains the excess is held as cash. Never increases total invested weight."""
    if not 0 < cap <= 1:
        raise InputError("cap must be in (0, 1]")
    w = {}
    for sec, x in weights.items():
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
            raise InputError(f"bad weight {sec}={x!r}")
        w[sec] = float(x)
    if sum(w.values()) > 1 + 1e-9:
        raise InputError("weights sum above 1")
    capped = set()
    while True:
        over = [s for s, x in w.items() if x > cap + dust]
        if not over:
            return w
        excess = sum(w[s] - cap for s in over)
        for s in over:
            w[s] = cap
            capped.add(s)
        free = {s: x for s, x in w.items() if s not in capped and x > 0}
        room = sum(free.values())
        if room <= dust:
            return w  # cash fallback
        for s, x in free.items():
            w[s] = x + excess * x / room


@dataclass(frozen=True)
class Day:
    session: int
    label: str
    nav: float
    equity: float
    cash: float
    receivable: float
    fee: float  # all fees charged this session (policy + compulsory)
    compulsory_fee: float
    spread_cost: float
    traded_value: float  # equity traded at execution prices this session (policy + compulsory)

    @property
    def exposure(self) -> float:
        return self.equity / self.nav


class Ledger:
    def __init__(self, market: MarketData, arm: str, assumptions: Assumptions | None = None,
                 start_session: int = 0, initial_nav: float = 1.0):
        if not isinstance(market, MarketData):
            raise InputError("market must be MarketData")
        if not isinstance(arm, str) or not arm:
            raise InputError("arm must be a non-empty string")
        market._check_session(start_session, "start session")
        if start_session >= len(market.calendar) - 1:
            raise InputError("start session must leave at least one fill session")
        if isinstance(initial_nav, bool) or not isinstance(initial_nav, (int, float)) or not (
                math.isfinite(initial_nav) and initial_nav > 0):
            raise InputError("initial_nav must be finite and > 0")
        self.market, self.arm = market, arm
        self.a = assumptions or Assumptions()
        self.t = start_session  # last processed close
        self.cash = float(initial_nav)  # starts 100% cash: entry fees are inside the ledger
        self.shares: dict = {}
        self.receivables: list = []  # [pay_session, amount, source]
        self.pending_sales: dict = {}  # security -> reason (compulsory sale awaiting a tradable close)
        self.decisions: list = []
        self.events: list = []
        self.daily: list = []
        self.closed = False
        self._pending = None
        self._reset_today()
        self._record(start_session, market.quotes(start_session))

    # ----- state ------------------------------------------------------------------------------------
    @property
    def receivable(self) -> float:
        return sum(r[1] for r in self.receivables)

    @property
    def total_fees(self) -> float:
        return sum(d.fee for d in self.daily)

    def view(self):
        return self.market.as_of(self.t)

    def _event(self, s, kind, **fields):
        self.events.append({"session": s, "kind": kind, **fields})

    def _reset_today(self):
        self._fee = self._cfee = self._spread = self._traded = 0.0

    def _record(self, s, quotes):
        equity = sum(q * quotes[sec].price for sec, q in self.shares.items())
        day = Day(s, self.market.calendar[s].label, equity + self.cash + self.receivable, equity, self.cash,
                  self.receivable, self._fee, self._cfee, self._spread, self._traded)
        self.daily.append(day)
        return day

    # ----- decisions --------------------------------------------------------------------------------
    def projected_fee_fraction(self, target) -> float:
        """f-hat via the policy's own PolicyContext (t-only inputs, same arithmetic as the fill)."""
        return self.policy_context(lookback=0).projected_fee_fraction(target)

    def _known_out(self, view) -> frozenset:
        """Held names whose compulsory sale before the next fill is already known at t."""
        return frozenset(set(self.pending_sales) | {
            sec for sec in self.shares if not self.market.is_member(sec, self.t + 1, known_by=view.decision_ts)})

    def policy_context(self, lookback: int | None = None) -> PolicyContext:
        """The only object a policy receives: a materialized, read-only copy of what is known at the close of t."""
        view, t = self.view(), self.t
        first = 0 if lookback is None else max(0, t - lookback)
        history = tuple(MappingProxyType(dict(self.market.quotes(s))) for s in range(first, t + 1))
        return PolicyContext(
            arm=self.arm, t=t, label=self.market.calendar[t].label, decision_ts=view.decision_ts,
            first_session=first, quote_history=history,
            holdings=MappingProxyType(dict(self.shares)), cash=self.cash, receivable=self.receivable,
            receivable_schedule=tuple((pay, amount) for pay, amount, _ in self.receivables), nav=self.daily[-1].nav, members_now=view.members_now(), eligible_next=view.eligible_for_next_fill(),
            known_out=self._known_out(view), announced_membership=tuple(view.announced_membership()),
            announced_actions=tuple(view.announced_actions()), filings=tuple(view.filings()),
            sectors=self.market.sectors,
            fee_rate=self.a.fee_rate, half_spread=self.a.half_spread,
            cash_rate=self.a.cash_rate_per_session or 0.0, dust=self.a.dust)

    def _validate(self, d: Decision, view):
        if d.action == HOLD:
            if d.target is not None:
                raise InputError("HOLD sends no order and must not carry a target")
            return
        if not isinstance(d.action, str) or not d.action:
            raise InputError("action label must be a non-empty string")
        if not isinstance(d.target, tuple):
            raise InputError("a non-HOLD decision needs a target tuple ((security, weight), ...)")
        eligible, seen, total = view.eligible_for_next_fill(), set(), 0.0
        for item in d.target:
            if not (isinstance(item, tuple) and len(item) == 2):
                raise InputError(f"target entries must be (security, weight), got {item!r}")
            sec, w = item
            if sec in seen:
                raise InputError(f"duplicate target security {sec}")
            seen.add(sec)
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
                raise InputError(f"{sec}: weight must be finite and >= 0 (long-only), got {w!r}")
            if w > 0 and sec not in eligible:
                raise InputError(f"{sec} is not eligible for the fill at session {view.t + 1} "
                                 f"given announcements by close {view.t}")
            if self.a.weight_cap is not None and w > self.a.weight_cap + 1e-12:
                raise InputError(f"{sec}: weight {w} exceeds cap {self.a.weight_cap}")
            total += w
        if total > 1 + 1e-9:
            raise InputError(f"weights sum to {total} > 1 (no leverage)")

    def submit(self, d: Decision) -> dict:
        if self.closed:
            raise LedgerError("ledger is closed")
        if not isinstance(d, Decision):
            raise InputError("submit a Decision")
        if d.arm != self.arm:
            raise InputError(f"decision for arm {d.arm!r} submitted to ledger {self.arm!r}")
        if d.session != self.t:
            raise LedgerError(f"decisions are announced at the ledger's current close t={self.t}; got {d.session}")
        if self._pending is not None:
            raise LedgerError("a decision is already pending for the next fill")
        if self.t + 1 >= len(self.market.calendar):
            raise LedgerError("no fill session after t")
        view = self.view()
        self._validate(d, view)
        plan = self.policy_context(lookback=0).projection(d.target)
        record = {
            "arm": d.arm, "session": d.session, "label": self.market.calendar[d.session].label,
            "decision_ts": view.decision_ts.isoformat(), "fill_session": d.session + 1, "action": d.action,
            "target": None if d.target is None else [[s, w] for s, w in d.target],
            "projected_fee_fraction": 0.0 if plan is None else plan.cost / plan.nav,
            "projected_unquoted_notional": [] if plan is None else sorted(plan.notional),
        }
        record["sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        self.decisions.append(record)
        self._pending = d
        return record

    # ----- the session ------------------------------------------------------------------------------
    def advance(self) -> Day:
        if self.closed:
            raise LedgerError("ledger is closed")
        s = self.t + 1
        if s >= len(self.market.calendar):
            raise LedgerError("calendar exhausted")
        try:
            self._reset_today()
            self._start_of_session(s)
            quotes = self.market.quotes(s)
            missing = sorted(sec for sec in self.shares if sec not in quotes)
            if missing:
                raise LedgerError(f"session {s}: no mark for held {missing}")
            self._close_compulsory(s, quotes)
            if self._pending is not None:
                d, self._pending = self._pending, None
                self._fill(s, quotes, d)
            day = self._record(s, quotes)
            self.t = s
            return day
        except Exception:
            self.closed = True  # fail closed: a partially processed session cannot be continued
            raise

    def run(self, policy, until: int, lookback: int | None = None):
        """At each close t < until call policy(PolicyContext) -> Decision | None, submit it, advance to t+1.
        The policy never receives the ledger or the market (no future data, no execution methods)."""
        while self.t < until:
            d = policy(self.policy_context(lookback))
            if d is not None:
                self.submit(d)
            self.advance()
        return self

    def _receive(self, now, pay, amount, source):
        self.receivables.append([pay, amount, source])
        self._settle(now)

    def _settle(self, s):
        keep = []
        for r in self.receivables:
            if r[0] <= s:
                self.cash += r[1]
                self._event(s, "receivable_paid", source=r[2], amount=r[1])
            else:
                keep.append(r)
        self.receivables = keep

    def _start_of_session(self, s):
        if self.a.cash_rate_per_session:
            self.cash *= 1 + self.a.cash_rate_per_session
        # Every entitlement comes from one snapshot of the holdings at the close of s-1, and changes are applied
        # afterwards, so the result does not depend on the order of the actions. (Ambiguous combinations, such as a
        # distribution into a security split the same session, are rejected by MarketData.)
        pre = dict(self.shares)
        split_to, received = {}, {}
        for a in self.market.actions_at(s):
            q = pre.get(a.security, 0.0)
            if isinstance(a, CashAcquisition) or q == 0:
                continue
            if isinstance(a, Split):
                split_to[a.security] = q * a.ratio
                self._event(s, "split", security=a.security, ratio=a.ratio, shares_before=q, fee=0.0)
            elif isinstance(a, CashDividend):
                self._event(s, "dividend_entitlement", security=a.security, shares=q, amount=q * a.amount,
                            pay_session=a.pay_session, fee=0.0)
                self.receivables.append([a.pay_session, q * a.amount, f"dividend {a.security} ex {s}"])
            elif isinstance(a, StockDistribution):
                received[a.new_security] = received.get(a.new_security, 0.0) + q * a.ratio
                self._event(s, "distribution", security=a.security, new_security=a.new_security, shares=q * a.ratio)
        self.shares.update(split_to)
        for new, x in sorted(received.items()):
            self.shares[new] = self.shares.get(new, 0.0) + x
            if not self.market.is_member(new, s):
                self.pending_sales[new] = "distributed non-member"
        self._settle(s)

    def _sell_all(self, s, sec, quotes, reason):
        q = self.shares.pop(sec)
        p = quotes[sec].price
        x = q * p
        proceeds = x * (1 - self.a.half_spread)
        fee = self.a.fee_rate * proceeds
        self.cash += proceeds - fee
        self._fee += fee
        self._cfee += fee
        self._spread += x * self.a.half_spread
        self._traded += proceeds
        self.pending_sales.pop(sec, None)
        self._event(s, "compulsory_sale", security=sec, shares=q, price=p, value=x, fee=fee, reason=reason)

    def _close_compulsory(self, s, quotes):
        for a in self.market.actions_at(s):
            if isinstance(a, CashAcquisition) and self.shares.get(a.security, 0.0):
                q = self.shares.pop(a.security)
                self.pending_sales.pop(a.security, None)
                self._event(s, "cash_consideration", security=a.security, shares=q, amount=q * a.amount,
                            pay_session=a.pay_session, fee=0.0)
                self._receive(s, a.pay_session, q * a.amount, f"consideration {a.security}")
        for e in self.market.exits_at(s):
            if e.security in self.shares:
                self.pending_sales[e.security] = "index exit"
        for sec in sorted(self.pending_sales):
            if sec not in self.shares:
                del self.pending_sales[sec]
            elif self.market.is_member(sec, s):  # MarketData rejects this; defensive
                raise LedgerError(f"{sec}: compulsory sale still pending when it is a member again (unsupported)")
            elif quotes[sec].tradable:
                self._sell_all(s, sec, quotes, self.pending_sales[sec])
            else:
                self._event(s, "compulsory_sale_deferred", security=sec, reason="halted")

    def _fill(self, s, quotes, d: Decision):
        if d.target is None:
            self._event(s, "hold", action=d.action, decision_session=d.session, fee=0.0)
            return
        eligible = self.market.members(s) - set(self.pending_sales)
        plan = plan_rebalance(self.shares, self.cash, self.receivable, quotes, d.target, eligible,
                              self.a.fee_rate, self.a.half_spread, self.a.dust)
        self.shares, self.cash = plan.shares_after, plan.cash_after
        self._fee += plan.fee
        self._spread += plan.spread_cost
        self._traded += plan.traded_value
        nav_after = plan.nav - plan.cost
        self._event(s, "fill", action=d.action, decision_session=d.session, target=dict(d.target),
                    realized_weights={sec: q * quotes[sec].price / nav_after for sec, q in self.shares.items()},
                    sells=plan.sells, buys=plan.buys, buy_scale=plan.buy_scale, halt_scale=plan.halt_scale,
                    frozen=list(plan.frozen), dropped=plan.dropped, fee=plan.fee, spread_cost=plan.spread_cost,
                    traded_value=plan.traded_value, turnover=plan.turnover, nav_before=plan.nav, nav_after=nav_after)

    def finish(self) -> dict:
        """Terminal mark-to-market. No liquidation, so no terminal fee for any arm."""
        if self._pending is not None:
            raise LedgerError("a decision is pending at the terminal close: its fill would fall outside the window")
        self.closed = True
        last = self.daily[-1]
        return {"arm": self.arm, "terminal_session": last.session, "terminal_nav": last.nav, "liquidated": False,
                "total_fees": self.total_fees, "open_receivable": self.receivable,
                "unsold_compulsory": dict(self.pending_sales)}
