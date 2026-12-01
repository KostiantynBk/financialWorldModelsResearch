"""Invented trading calendar.

Synthetic mode requires a fictitious year (>= 9000) so that no session can be mistaken for a real market date.
All timestamps are timezone-aware; the exchange zone is a fixed, invented offset (DST is unsupported).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from .errors import InputError

FICTITIOUS_MIN_YEAR = 9000
FICT_EXCHANGE_TZ = timezone(timedelta(hours=1), "FICT+01")


def require_aware(ts, what: str) -> None:
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise InputError(f"{what} must be a timezone-aware datetime, got {ts!r}")


def require_fictitious_year(ts, what: str) -> None:
    if ts.year < FICTITIOUS_MIN_YEAR:
        raise InputError(f"synthetic mode: {what} uses year {ts.year}; only fictitious years >= {FICTITIOUS_MIN_YEAR}")


@dataclass(frozen=True)
class Session:
    index: int
    label: str
    open_ts: datetime
    close_ts: datetime


class Calendar:
    """Ordered, non-overlapping sessions indexed 0..n-1."""

    def __init__(self, sessions, synthetic_only: bool = True):
        sessions = tuple(sessions)
        if len(sessions) < 2:
            raise InputError("calendar needs at least two sessions (a decision and its fill)")
        for i, s in enumerate(sessions):
            if not isinstance(s, Session) or s.index != i:
                raise InputError(f"session {i}: must be Session with index {i}")
            require_aware(s.open_ts, f"session {i} open")
            require_aware(s.close_ts, f"session {i} close")
            if not s.open_ts < s.close_ts:
                raise InputError(f"session {i}: open must precede close")
            if i and not sessions[i - 1].close_ts < s.open_ts:
                raise InputError(f"session {i}: overlaps the previous session")
            if synthetic_only:
                require_fictitious_year(s.open_ts, f"session {i}")
        self.sessions = sessions
        self.synthetic_only = synthetic_only

    def __len__(self) -> int:
        return len(self.sessions)

    def __getitem__(self, i: int) -> Session:
        if not 0 <= i < len(self.sessions):
            raise InputError(f"session {i} is outside the calendar (0..{len(self.sessions) - 1})")
        return self.sessions[i]

    def first_full_session_at_or_after(self, ts: datetime):
        """Index of the first session whose open is at or after ts (i.e. fully after ts); None if none."""
        require_aware(ts, "timestamp")
        for s in self.sessions:
            if s.open_ts >= ts:
                return s.index
        return None


def make_calendar(n: int, start: date = date(9001, 1, 2), holidays=(), tz=FICT_EXCHANGE_TZ,
                  open_time: time = time(9, 0), close_time: time = time(17, 30)) -> Calendar:
    """Weekday sessions from `start`, skipping invented holidays."""
    sessions, d, skip = [], start, set(holidays)
    while len(sessions) < n:
        if d.weekday() < 5 and d not in skip:
            sessions.append(Session(len(sessions), d.isoformat(),
                                    datetime.combine(d, open_time, tz), datetime.combine(d, close_time, tz)))
        d += timedelta(days=1)
    return Calendar(sessions)
