"""Synthetic-only price panel with strict validation.

The evaluator never imputes. A panel is rejected (``PanelError``) if it is not
explicitly scoped ``synthetic-only``, if any quote is missing, non-finite or
non-positive, if a stock name is not an invented ``SYN*`` identifier, or if any
corporate event (dividend, delisting, split, merger, ...) is declared. The
evaluator does not support those events and will not pretend to.

Timeline
--------
Sessions are numbered ``0..T``. Session 0 is fully observed before the first
decision. Decision ``k`` (``1 <= k <= T``) is made after close ``k-1``, fills at
open ``k`` and is marked at close ``k``. Optional labels are ISO dates
(``YYYY-MM-DD``) that must strictly increase; they are labels only, the
evaluator never infers a calendar from them.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
from decimal import Decimal
from typing import Any, Iterable, Mapping, Sequence

from .numeric import CTX, to_decimal

SCOPE = "synthetic-only"
_NAME_RE = re.compile(r"^SYN[A-Z0-9_]{0,31}$")
_PANEL_KEYS = {"scope", "provenance", "stocks", "opens", "closes", "labels", "events"}


class PanelError(ValueError):
    """Raised for any panel that the evaluator refuses to evaluate."""


RAW_FILE_IMPORT_DISABLED = (
    "raw price-file import is disabled in this release (no non-synthetic price path access); "
    "use invented_panel(), in-memory fixtures, or a frozen synthetic run directory")


def _parse_price(value: Any, where: str) -> Decimal:
    try:
        d = to_decimal(value)
    except (TypeError, ValueError) as exc:
        raise PanelError(f"missing/invalid quote at {where}: {value!r}") from exc
    if d <= 0:
        raise PanelError(f"quote must be > 0 at {where}: {value!r}")
    return d


class SyntheticPanel:
    """Immutable, validated (T+1) x N panel of invented open/close prices."""

    __slots__ = ("scope", "provenance", "stocks", "labels", "_opens", "_closes",
                 "_fopens", "_fcloses")

    def __init__(self, *, scope: str, provenance: str, stocks: Sequence[str],
                 opens: Sequence[Sequence[Any]], closes: Sequence[Sequence[Any]],
                 labels: Sequence[str] | None = None,
                 events: Iterable[Mapping[str, Any]] = ()) -> None:
        if scope != SCOPE:
            raise PanelError(f"panel scope must be {SCOPE!r}; got {scope!r}. "
                             "This evaluator is not authorized or validated for market data.")
        if not isinstance(provenance, str) or not provenance.strip():
            raise PanelError("provenance (how the invented data were generated) is required")
        stocks = tuple(stocks)
        if not stocks:
            raise PanelError("panel needs at least one stock")
        for s in stocks:
            if not isinstance(s, str) or not _NAME_RE.match(s):
                raise PanelError(f"stock name {s!r} is not an invented SYN* identifier")
        if len(set(stocks)) != len(stocks):
            raise PanelError("duplicate stock names")
        if events is None:
            raise PanelError("events must be stated explicitly (use [] when none)")
        events = list(events)
        if events:
            raise PanelError(
                f"{len(events)} corporate event(s) declared (e.g. {events[0]!r}); dividends, "
                "delistings, splits and mergers are unsupported and are never imputed")
        n = len(stocks)
        if opens is None or closes is None or len(opens) != len(closes):
            raise PanelError("opens and closes must have the same number of sessions")
        if len(opens) < 2:
            raise PanelError("need session 0 plus at least one decision session")
        o_rows, c_rows = [], []
        for t, (orow, crow) in enumerate(zip(opens, closes)):
            if orow is None or crow is None or len(orow) != n or len(crow) != n:
                raise PanelError(f"session {t}: expected {n} opens and {n} closes")
            o_rows.append(tuple(_parse_price(v, f"open[{t}][{stocks[i]}]") for i, v in enumerate(orow)))
            c_rows.append(tuple(_parse_price(v, f"close[{t}][{stocks[i]}]") for i, v in enumerate(crow)))
        if labels is not None:
            labels = tuple(labels)
            if len(labels) != len(o_rows):
                raise PanelError("labels must have one entry per session")
            dates = []
            for lab in labels:
                try:
                    dates.append(_dt.date.fromisoformat(lab))
                except (TypeError, ValueError) as exc:
                    raise PanelError(f"label {lab!r} is not an ISO date YYYY-MM-DD") from exc
            if any(b <= a for a, b in zip(dates, dates[1:])):
                raise PanelError("labels must be strictly increasing dates")
        _set = object.__setattr__
        _set(self, "scope", scope)
        _set(self, "provenance", provenance)
        _set(self, "stocks", stocks)
        _set(self, "labels", labels)
        _set(self, "_opens", tuple(o_rows))
        _set(self, "_closes", tuple(c_rows))
        _set(self, "_fopens", tuple(tuple(float(x) for x in r) for r in o_rows))
        _set(self, "_fcloses", tuple(tuple(float(x) for x in r) for r in c_rows))

    def __setattr__(self, key, value):
        raise AttributeError("SyntheticPanel is immutable")

    # ----- read access (evaluator-internal; policies only get DecisionContext) -----
    @property
    def n_stocks(self) -> int:
        return len(self.stocks)

    @property
    def n_decisions(self) -> int:
        return len(self._opens) - 1

    def open_dec(self, t: int) -> tuple[Decimal, ...]:
        return self._opens[t]

    def close_dec(self, t: int) -> tuple[Decimal, ...]:
        return self._closes[t]

    def open_f(self, t: int) -> tuple[float, ...]:
        return self._fopens[t]

    def close_f(self, t: int) -> tuple[float, ...]:
        return self._fcloses[t]

    def label(self, t: int) -> str | None:
        return None if self.labels is None else self.labels[t]

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()

    def permuted(self, order: Sequence[int]) -> "SyntheticPanel":
        order = list(order)
        if sorted(order) != list(range(self.n_stocks)):
            raise PanelError("order must be a permutation of stock indices")
        return SyntheticPanel(
            scope=self.scope, provenance=self.provenance + f" [permuted {order}]",
            stocks=[self.stocks[i] for i in order],
            opens=[[r[i] for i in order] for r in self._opens],
            closes=[[r[i] for i in order] for r in self._closes],
            labels=self.labels)

    def to_json(self) -> dict:
        return {"scope": self.scope, "provenance": self.provenance, "stocks": list(self.stocks),
                "opens": [[str(x) for x in r] for r in self._opens],
                "closes": [[str(x) for x in r] for r in self._closes],
                "labels": None if self.labels is None else list(self.labels), "events": []}

    # ----- constructors -----
    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "SyntheticPanel":
        if not isinstance(data, Mapping):
            raise PanelError("panel JSON must be an object")
        unknown = set(data) - _PANEL_KEYS
        if unknown:
            raise PanelError(f"unknown panel keys {sorted(unknown)}")
        for key in ("scope", "provenance", "stocks", "opens", "closes", "events"):
            if key not in data:
                raise PanelError(f"panel JSON must state {key!r} explicitly (use [] for no events)")
        return cls(scope=data["scope"], provenance=data["provenance"], stocks=data["stocks"],
                   opens=data["opens"], closes=data["closes"], labels=data.get("labels"),
                   events=data["events"])

    @classmethod
    def load(cls, path: Any = None) -> "SyntheticPanel":
        """Disabled in this release: raw price-file import is not permitted.

        Raises before touching ``path`` in any way (no open/stat/str/fspath), whatever
        its name, contents, provenance text or flags. Use ``invented_panel``, in-memory
        ``from_json``/constructor fixtures, or a frozen synthetic run directory via
        ``adapter_learned_allocation.evaluate_run_dir`` (which regenerates prices from a
        recorded synthetic specification and never reads a price file).
        """
        raise PanelError(RAW_FILE_IMPORT_DISABLED)

    @classmethod
    def from_factors(cls, *, scope: str, provenance: str, stocks: Sequence[str],
                     base_open: Sequence[Any], base_close: Sequence[Any],
                     gap: Sequence[Sequence[Any]], body: Sequence[Sequence[Any]],
                     labels: Sequence[str] | None = None,
                     events: Iterable[Mapping[str, Any]] = ()) -> "SyntheticPanel":
        """Build prices from session-0 quotes and relative factors.

        ``gap[k-1][i] = open_k / close_{k-1}`` and ``body[k-1][i] = close_k / open_k``
        for ``k = 1..T``; every factor must be finite and > 0.
        """
        if len(gap) != len(body):
            raise PanelError("gap and body need the same length")
        n = len(base_close)
        opens: list = [list(base_open)]
        closes: list = [list(base_close)]
        with CTX:
            prev = [_parse_price(v, f"base_close[{i}]") for i, v in enumerate(base_close)]
            for k, (grow, brow) in enumerate(zip(gap, body), start=1):
                if len(grow) != n or len(brow) != n:
                    raise PanelError(f"factor row {k}: expected {n} values")
                o = [prev[i] * _parse_price(grow[i], f"gap[{k}][{i}]") for i in range(n)]
                c = [o[i] * _parse_price(brow[i], f"body[{k}][{i}]") for i in range(n)]
                opens.append(o)
                closes.append(c)
                prev = c
        return cls(scope=scope, provenance=provenance, stocks=stocks, opens=opens,
                   closes=closes, labels=labels, events=events)


def invented_panel(seed: int, n_stocks: int, n_decisions: int, *,
                   gap_sd: float = 0.01, body_sd: float = 0.015,
                   with_labels: bool = False) -> SyntheticPanel:
    """Deterministic invented panel from Python's ``random.Random(seed)``.

    Prices are generated, not sampled from any market; names are SYN00, SYN01, ...
    """
    import random
    rng = random.Random(seed)
    stocks = [f"SYN{i:02d}" for i in range(n_stocks)]

    def fac(sd: float) -> str:
        return repr(round(math.exp(rng.gauss(0.0, sd)), 12))

    base_close = [repr(round(20 + 80 * rng.random(), 4)) for _ in stocks]
    base_open = [repr(round(float(c) * math.exp(rng.gauss(0.0, body_sd)), 4)) for c in base_close]
    gap = [[fac(gap_sd) for _ in stocks] for _ in range(n_decisions)]
    body = [[fac(body_sd) for _ in stocks] for _ in range(n_decisions)]
    labels = None
    if with_labels:
        d0 = _dt.date(2001, 1, 1)  # arbitrary invented label origin, not a market calendar
        labels = [(d0 + _dt.timedelta(days=t)).isoformat() for t in range(n_decisions + 1)]
    return SyntheticPanel.from_factors(
        scope=SCOPE, provenance=f"invented_panel(seed={seed}, gap_sd={gap_sd}, body_sd={body_sd})",
        stocks=stocks, base_open=base_open, base_close=base_close, gap=gap, body=body,
        labels=labels)
