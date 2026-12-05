"""Common exogenous market data (shared, immutable) and the decision-time view.

Semantics (study conventions, see README):
- Quote.price is the RAW (unadjusted) close; it is both the mark and the default fill price. A halted security
  carries a stale mark with tradable=False.
- Membership: ADD effective at session e -> member for sessions >= e (a fill at e may buy it).
  EXIT effective at e -> not a member from e; holdings are sold compulsorily at the close of e (the effective price).
- Corporate actions take effect at the START of their ex/effective session, applied to holdings at the previous
  close; except CashAcquisition, which converts holdings at the CLOSE of its effective session.
- Filings: only first-published values (revision 0) are ever visible. A filing may be used for a decision at the
  close of session s only if at least `filing_min_full_sessions` complete sessions opened at/after its release.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType

from .calendar import Calendar, require_aware, require_fictitious_year, FICTITIOUS_MIN_YEAR
from .errors import InputError, LookAheadError

SYNTHETIC_ID = re.compile(r"^ZZQ-[A-Z0-9]{2,12}$")


@dataclass(frozen=True)
class Quote:
    price: float
    tradable: bool = True


@dataclass(frozen=True)
class MembershipEvent:
    security: str
    kind: str  # "ADD" | "EXIT"
    announced_ts: datetime
    effective_session: int


@dataclass(frozen=True)
class Filing:
    company: str
    period_end: date
    revision: int  # 0 = first published; >0 = restatement (stored for audit, never served)
    release_ts: datetime  # timezone-aware, any zone
    values: tuple  # ((field, float), ...)


@dataclass(frozen=True)
class Split:
    security: str
    announced_ts: datetime
    ex_session: int
    ratio: float  # new shares per old share (2.0 = 2-for-1; 0.5 = 1-for-2 reverse split)


@dataclass(frozen=True)
class CashDividend:
    security: str
    announced_ts: datetime
    ex_session: int
    pay_session: int  # >= ex_session; may lie beyond the calendar (then it stays a receivable)
    amount: float  # cash per share held at the close before ex_session


@dataclass(frozen=True)
class StockDistribution:
    security: str
    announced_ts: datetime
    ex_session: int
    new_security: str
    ratio: float  # new_security shares per share held at the close before ex_session


@dataclass(frozen=True)
class CashAcquisition:
    security: str
    announced_ts: datetime
    effective_session: int  # holdings converted at this close; requires an EXIT effective the same session
    pay_session: int
    amount: float  # cash consideration per share


ACTION_TYPES = (Split, CashDividend, StockDistribution, CashAcquisition)


def action_session(a) -> int:
    return a.effective_session if isinstance(a, CashAcquisition) else a.ex_session


def _finite(x, what, lo=None, strict=False):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise InputError(f"{what} must be a finite number, got {x!r}")
    if lo is not None and (x <= lo if strict else x < lo):
        raise InputError(f"{what} must be {'>' if strict else '>='} {lo}, got {x!r}")
    return float(x)


class MarketData:
    """Immutable exogenous snapshots shared by every arm. Our holdings never change these prices."""

    def __init__(self, calendar: Calendar, quotes, membership=(), filings=(), actions=(),
                 synthetic_only: bool = True, filing_min_full_sessions: int = 1, sectors=None):
        if not isinstance(calendar, Calendar):
            raise InputError("calendar must be a Calendar")
        if synthetic_only and not calendar.synthetic_only:
            raise InputError("synthetic mode requires a synthetic-only calendar")
        if not isinstance(filing_min_full_sessions, int) or filing_min_full_sessions < 1:
            raise InputError("filing_min_full_sessions must be an int >= 1")
        self.calendar = calendar
        self.synthetic_only = synthetic_only
        self.filing_min_full_sessions = filing_min_full_sessions
        n = len(calendar)

        quotes = list(quotes)
        if len(quotes) != n:
            raise InputError(f"need one quote row per session ({n}), got {len(quotes)}")
        rows = []
        for s, row in enumerate(quotes):
            clean = {}
            for sec, q in dict(row).items():
                self._check_id(sec)
                if not isinstance(q, Quote) or not isinstance(q.tradable, bool):
                    raise InputError(f"session {s} {sec}: quote must be Quote(price, tradable: bool)")
                _finite(q.price, f"session {s} {sec} price", lo=0, strict=True)
                clean[sec] = q
            rows.append(MappingProxyType(clean))
        self._quotes = tuple(rows)

        self.membership = tuple(self._validate_membership(membership))
        self._events_by_sec = defaultdict(list)
        for ev in self.membership:
            self._events_by_sec[ev.security].append(ev)
        for s in range(n):
            for sec in self._events_by_sec:
                if self.is_member(sec, s) and sec not in self._quotes[s]:
                    raise InputError(f"session {s}: member {sec} has no quote (cannot mark or fill)")
        # "Halted until re-added" is not modeled: a compulsory sale deferred by a halt must never straddle a
        # re-addition. Reject (for every arm alike) a re-ADD unless the name is quoted and tradable at the session
        # its previous EXIT takes effect, so any holder's compulsory sale completes there.
        for sec, evs in self._events_by_sec.items():
            for prev, e in zip(evs, evs[1:]):
                if e.kind == "ADD":
                    q = self._quotes[prev.effective_session].get(sec)
                    if q is None or not q.tradable:
                        raise InputError(f"{sec}: re-added after an exit at session {prev.effective_session} where it "
                                         f"is not tradable (halted until re-added: unsupported)")

        self.filings = tuple(self._validate_filings(filings))
        # Static sector labels (synthetic convention): known from listing, never changing. Point-in-time sector
        # HISTORY is unsupported; a real study must verify sector availability per date (contract v2 open item).
        sec_map = {}
        for sec, label in dict(sectors or {}).items():
            self._check_id(sec)
            if not isinstance(label, str) or not label:
                raise InputError(f"{sec}: sector label must be a non-empty string")
            sec_map[sec] = label
        self.sectors = MappingProxyType(sec_map)
        self.actions = tuple(self._validate_actions(actions))
        self._actions_at = defaultdict(list)
        for a in self.actions:
            self._actions_at[action_session(a)].append(a)

    # ----- validation -------------------------------------------------------------------------------
    def _check_id(self, sec):
        if not isinstance(sec, str) or not sec:
            raise InputError(f"security id must be a non-empty string, got {sec!r}")
        if self.synthetic_only and not SYNTHETIC_ID.match(sec):
            raise InputError(f"synthetic mode: {sec!r} is not an unambiguously fictitious id (ZZQ-...)")

    def _check_ts(self, ts, what):
        require_aware(ts, what)
        if self.synthetic_only:
            require_fictitious_year(ts, what)

    def _check_session(self, s, what, lo=0):
        if isinstance(s, bool) or not isinstance(s, int) or not lo <= s < len(self.calendar):
            raise InputError(f"{what} must be a session index in {lo}..{len(self.calendar) - 1}, got {s!r}")

    def _validate_membership(self, events):
        out, by_sec = [], defaultdict(list)
        for ev in events:
            if not isinstance(ev, MembershipEvent) or ev.kind not in ("ADD", "EXIT"):
                raise InputError(f"bad membership event {ev!r}")
            self._check_id(ev.security)
            self._check_ts(ev.announced_ts, f"{ev.security} {ev.kind} announcement")
            self._check_session(ev.effective_session, f"{ev.security} {ev.kind} effective session")
            if ev.announced_ts > self.calendar[ev.effective_session].close_ts:
                raise InputError(f"{ev.security} {ev.kind}: announced after its effective close (unknowable)")
            by_sec[ev.security].append(ev)
            out.append(ev)
        for sec, evs in by_sec.items():
            evs.sort(key=lambda e: e.effective_session)
            expected, prev = "ADD", None
            for e in evs:
                if e.kind != expected:
                    raise InputError(f"{sec}: membership events must alternate ADD/EXIT starting with ADD")
                if prev is not None and e.effective_session <= prev:
                    raise InputError(f"{sec}: two membership changes in one session")
                expected, prev = ("EXIT" if expected == "ADD" else "ADD"), e.effective_session
        return sorted(out, key=lambda e: (e.effective_session, e.security, e.kind))

    def _validate_filings(self, filings):
        out, by_key = [], defaultdict(list)
        for f in filings:
            if not isinstance(f, Filing):
                raise InputError(f"bad filing {f!r}")
            self._check_id(f.company)
            self._check_ts(f.release_ts, f"{f.company} filing release")
            if type(f.period_end) is not date or (self.synthetic_only and f.period_end.year < FICTITIOUS_MIN_YEAR):
                raise InputError(f"{f.company}: period_end must be a (fictitious) date")
            if f.period_end > f.release_ts.date():
                raise InputError(f"{f.company}: period ending {f.period_end} cannot be released before it ends")
            if isinstance(f.revision, bool) or not isinstance(f.revision, int) or f.revision < 0:
                raise InputError(f"{f.company}: revision must be an int >= 0")
            # Copy nested values into an immutable tuple so external mutation cannot rewrite history later.
            try:
                pairs = [tuple(p) for p in f.values]
            except TypeError:
                raise InputError(f"{f.company}: values must be (field, number) pairs") from None
            clean = []
            for p in pairs:
                if len(p) != 2 or not isinstance(p[0], str) or not p[0]:
                    raise InputError(f"{f.company}: values must be (field, number) pairs")
                clean.append((p[0], _finite(p[1], f"{f.company} {p[0]}")))
            if len({k for k, _ in clean}) != len(clean):
                raise InputError(f"{f.company}: duplicate field names")
            f = Filing(f.company, f.period_end, f.revision, f.release_ts, tuple(clean))
            by_key[(f.company, f.period_end)].append(f)
            out.append(f)
        for key, fs in by_key.items():
            revs = sorted(fs, key=lambda f: f.revision)
            if [f.revision for f in revs] != sorted(set(f.revision for f in revs)):
                raise InputError(f"{key}: duplicate revision numbers")
            if revs[0].revision != 0:
                raise InputError(f"{key}: no first-published (revision 0) filing")
            for a, b in zip(revs, revs[1:]):
                if not b.release_ts > a.release_ts:
                    raise InputError(f"{key}: revision {b.revision} must be released after revision {a.revision}")
        return out

    def _validate_actions(self, actions):
        out, seen = [], set()
        for a in actions:
            if not isinstance(a, ACTION_TYPES):
                raise InputError(f"unsupported corporate action {a!r} (fail closed)")
            self._check_id(a.security)
            s = action_session(a)
            self._check_session(s, f"{a.security} {type(a).__name__} session", lo=1)
            self._check_ts(a.announced_ts, f"{a.security} {type(a).__name__} announcement")
            if a.announced_ts > self.calendar[s - 1].close_ts:
                raise InputError(f"{a.security} {type(a).__name__}: not announced by the close before it takes effect")
            if (a.security, s) in seen:
                raise InputError(f"{a.security}: two corporate actions in session {s} (ordering ambiguous; fail closed)")
            seen.add((a.security, s))
            if isinstance(a, Split):
                _finite(a.ratio, "split ratio", lo=0, strict=True)
            elif isinstance(a, CashDividend):
                _finite(a.amount, "dividend amount", lo=0)
                if isinstance(a.pay_session, bool) or not isinstance(a.pay_session, int) or a.pay_session < a.ex_session:
                    raise InputError(f"{a.security}: dividend pay session must be an int >= ex session")
            elif isinstance(a, StockDistribution):
                self._check_id(a.new_security)
                _finite(a.ratio, "distribution ratio", lo=0, strict=True)
                if a.new_security == a.security:
                    raise InputError("a distribution of the same security is a split; use Split")
                if a.new_security not in self._quotes[s]:
                    raise InputError(f"{a.new_security}: needs a quote at the distribution session {s}")
                if (not self.is_member(a.new_security, s) and not self._quotes[s][a.new_security].tradable
                        and any(e.kind == "ADD" and e.effective_session > s
                                for e in self._events_by_sec.get(a.new_security, ()))):
                    raise InputError(f"{a.new_security}: distributed while halted and later added (deferred sale "
                                     f"would straddle the addition; unsupported)")
            else:  # CashAcquisition
                _finite(a.amount, "consideration", lo=0)
                if isinstance(a.pay_session, bool) or not isinstance(a.pay_session, int) or a.pay_session < s:
                    raise InputError(f"{a.security}: consideration pay session must be an int >= effective session")
                if not any(e.kind == "EXIT" and e.effective_session == s for e in self._events_by_sec[a.security]):
                    raise InputError(f"{a.security}: cash acquisition needs an index EXIT effective at session {s}")
            out.append(a)
        # Entitlements are computed from the pre-session holdings snapshot, so most same-session combinations are
        # order-independent. Reject the ones whose meaning is ambiguous: shares distributed INTO a security that is
        # split or cash-acquired in the same session (is the ratio pre- or post-split? are new shares converted?).
        by_session = defaultdict(dict)
        for a in out:
            by_session[action_session(a)][a.security] = a
        for s, acts in by_session.items():
            for a in acts.values():
                if isinstance(a, StockDistribution) and isinstance(acts.get(a.new_security), (Split, CashAcquisition)):
                    raise InputError(f"session {s}: distribution into {a.new_security} while it is "
                                     f"{type(acts[a.new_security]).__name__} (ambiguous; unsupported)")
        return sorted(out, key=lambda a: (action_session(a), type(a).__name__, a.security))

    # ----- truth (used by the ledger as the environment) ---------------------------------------------
    def quotes(self, s: int):
        self._check_session(s, "session")
        return self._quotes[s]

    def is_member(self, sec: str, s: int, known_by: datetime | None = None) -> bool:
        """Membership at session s; if known_by is given, using only events announced by then."""
        last = None
        for e in self._events_by_sec.get(sec, ()):
            if e.effective_session <= s and (known_by is None or e.announced_ts <= known_by):
                last = e
        return last is not None and last.kind == "ADD"

    def members(self, s: int, known_by: datetime | None = None) -> frozenset:
        return frozenset(sec for sec in self._events_by_sec if self.is_member(sec, s, known_by))

    def exits_at(self, s: int):
        return [e for e in self.membership if e.kind == "EXIT" and e.effective_session == s]

    def actions_at(self, s: int):
        return list(self._actions_at.get(s, ()))

    def filing_eligible_session(self, f: Filing):
        first = self.calendar.first_full_session_at_or_after(f.release_ts)
        if first is None:
            return None
        e = first + self.filing_min_full_sessions - 1
        return e if e < len(self.calendar) else None

    def as_of(self, t: int) -> "AsOfView":
        return AsOfView(self, t)


class AsOfView:
    """What a policy may know at the close of session t. Any request for later information raises LookAheadError."""

    def __init__(self, market: MarketData, t: int):
        market._check_session(t, "view session")
        self._m = market
        self.t = t
        self.decision_ts = market.calendar[t].close_ts

    def _past(self, s):
        if s > self.t:
            raise LookAheadError(f"session {s} is after the decision close t={self.t}")

    def quote(self, sec: str, s: int | None = None):
        s = self.t if s is None else s
        self._past(s)
        q = self._m.quotes(s).get(sec)
        if q is None:
            raise InputError(f"no quote for {sec} at session {s}")
        return q

    def members_now(self) -> frozenset:
        return self._m.members(self.t, known_by=self.decision_ts)

    def eligible_for_next_fill(self) -> frozenset:
        """Securities a target may hold at the fill (t+1), using only announcements made by close t."""
        if self.t + 1 >= len(self._m.calendar):
            return frozenset()
        return self._m.members(self.t + 1, known_by=self.decision_ts)

    def announced_actions(self):
        return [a for a in self._m.actions if a.announced_ts <= self.decision_ts]

    def announced_membership(self):
        return [e for e in self._m.membership if e.announced_ts <= self.decision_ts]

    def filings(self, company: str | None = None):
        """First-published filings usable at this close. Restatements are never served."""
        out = []
        for f in self._m.filings:
            if f.revision != 0 or (company is not None and f.company != company):
                continue
            e = self._m.filing_eligible_session(f)
            if e is not None and e <= self.t:
                out.append(f)
        return sorted(out, key=lambda f: (f.company, f.period_end))

    def total_returns(self, sec: str, lookback: int):
        """Per-session total returns for the last `lookback` sessions ending at t, from raw prices plus
        corporate actions (split ratio, dividend cash, distributed shares at their price). None where unavailable."""
        out = []
        for s in range(max(1, self.t - lookback + 1), self.t + 1):
            q0, q1 = self._m.quotes(s - 1).get(sec), self._m.quotes(s).get(sec)
            if q0 is None or q1 is None:
                out.append(None)
                continue
            value = q1.price
            for a in self._m.actions_at(s):
                if a.security != sec:
                    continue
                if isinstance(a, Split):
                    value = q1.price * a.ratio
                elif isinstance(a, CashDividend):
                    value = q1.price + a.amount
                elif isinstance(a, StockDistribution):
                    value = q1.price + a.ratio * self._m.quotes(s)[a.new_security].price
                else:  # acquisition: the series ends at this close
                    value = None
            out.append(None if value is None else value / q0.price - 1.0)
        return out
