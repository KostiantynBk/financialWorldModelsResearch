"""Strict parser for cleaned weekly stock panels: ``date,stock,open,close[,quarter]``.

Design rules (fail loudly, never repair):
* Only the four required columns plus an optional ``quarter`` column are allowed.
  Any other column (e.g. UCI's ``next_weeks_open``) is rejected so that future
  fields can never leak into the ledger or into a policy.
* Prices must be plain positive decimals (no ``$``, signs or exponents).
* Every week (distinct date) must contain exactly the same symbol set; a missing,
  extra or renamed symbol fails.  This fixes the opportunity set.
* Quarter is derived from the calendar date (Jan-Mar = Q1, Apr-Jun = Q2, ...).
  If a ``quarter`` column is present it must agree with the derived value.
* Weeks are sorted chronologically and symbols alphabetically (byte order).
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REQUIRED_COLUMNS = ("date", "stock", "open", "close")
OPTIONAL_COLUMNS = ("quarter",)

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_US_DATE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_PRICE = re.compile(r"^\d+(\.\d+)?$")
_SYMBOL = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
_QUARTER = re.compile(r"^(?:\d{4})?Q?([1-4])$")


class DataError(ValueError):
    """Raised for any malformed, ambiguous or unbalanced input."""


def parse_date(text: str) -> dt.date:
    s = text.strip()
    if _ISO_DATE.match(s):
        return dt.date.fromisoformat(s)
    m = _US_DATE.match(s)
    if m:
        month, day, year = (int(g) for g in m.groups())
        return dt.date(year, month, day)
    raise DataError(f"unrecognised date {text!r}; use YYYY-MM-DD or M/D/YYYY")


def parse_price(text: str, where: str) -> float:
    s = text.strip()
    if not _PRICE.match(s):
        raise DataError(f"{where}: price {text!r} is not a plain positive decimal")
    value = float(s)
    if not (math.isfinite(value) and value > 0.0):
        raise DataError(f"{where}: price {text!r} must be finite and > 0")
    return value


def quarter_label(d: dt.date) -> str:
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


@dataclass(frozen=True)
class Panel:
    """Balanced weekly panel. Row t = week t (chronological), column i = symbols[i]."""

    symbols: tuple[str, ...]
    dates: tuple[dt.date, ...]
    quarters: tuple[str, ...]
    opens: np.ndarray = field(repr=False)
    closes: np.ndarray = field(repr=False)
    source: str = ""
    source_sha256: str = ""

    def __post_init__(self) -> None:
        t, n = len(self.dates), len(self.symbols)
        for name in ("opens", "closes"):
            arr = getattr(self, name)
            if arr.shape != (t, n):
                raise DataError(f"{name} shape {arr.shape} != {(t, n)}")
            arr.setflags(write=False)
        if list(self.symbols) != sorted(self.symbols) or len(set(self.symbols)) != n:
            raise DataError("symbols must be unique and sorted")
        if any(b <= a for a, b in zip(self.dates, self.dates[1:])):
            raise DataError("dates must be strictly increasing")

    @property
    def n_weeks(self) -> int:
        return len(self.dates)

    def week_indices(self, quarter: str) -> list[int]:
        return [i for i, q in enumerate(self.quarters) if q == quarter]

    def slice_weeks(self, start: int, stop: int) -> "Panel":
        return Panel(
            symbols=self.symbols,
            dates=self.dates[start:stop],
            quarters=self.quarters[start:stop],
            opens=np.array(self.opens[start:stop], copy=True),
            closes=np.array(self.closes[start:stop], copy=True),
            source=f"{self.source}[{start}:{stop}]",
            source_sha256=self.source_sha256,
        )


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_panel(path: str | Path) -> Panel:
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        try:
            header = [h.strip().lower() for h in next(reader)]
        except StopIteration:
            raise DataError(f"{path}: empty file") from None
        rows = [r for r in reader if any(c.strip() for c in r)]
    return panel_from_rows(header, rows, source=str(path), source_sha256=sha256_file(path))


def panel_from_rows(header, rows, source: str = "<memory>", source_sha256: str = "") -> Panel:
    header = [h.strip().lower() for h in header]
    if len(set(header)) != len(header):
        raise DataError(f"duplicate header columns: {header}")
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise DataError(f"missing required columns {missing}")
    extra = [c for c in header if c not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS]
    if extra:
        raise DataError(f"forbidden extra columns {extra}; only {REQUIRED_COLUMNS + OPTIONAL_COLUMNS} allowed")
    col = {c: header.index(c) for c in header}

    cells: dict[tuple[dt.date, str], tuple[float, float]] = {}
    for line_no, row in enumerate(rows, start=2):
        if len(row) != len(header):
            raise DataError(f"line {line_no}: {len(row)} fields, expected {len(header)}")
        where = f"line {line_no}"
        d = parse_date(row[col["date"]])
        sym = row[col["stock"]].strip()
        if not _SYMBOL.match(sym):
            raise DataError(f"{where}: invalid symbol {sym!r}")
        o = parse_price(row[col["open"]], where)
        c = parse_price(row[col["close"]], where)
        if "quarter" in col:
            m = _QUARTER.match(row[col["quarter"]].strip().upper())
            if not m or int(m.group(1)) != (d.month - 1) // 3 + 1:
                raise DataError(f"{where}: quarter {row[col['quarter']]!r} disagrees with date {d}")
        key = (d, sym)
        if key in cells:
            raise DataError(f"{where}: duplicate row for {sym} on {d}")
        cells[key] = (o, c)
    if not cells:
        raise DataError("no data rows")

    dates = sorted({d for d, _ in cells})
    symbols = sorted({s for _, s in cells})
    for d in dates:
        have = {s for dd, s in cells if dd == d}
        if have != set(symbols):
            raise DataError(
                f"unbalanced panel on {d}: missing {sorted(set(symbols) - have)}"
            )
    opens = np.array([[cells[(d, s)][0] for s in symbols] for d in dates], dtype=float)
    closes = np.array([[cells[(d, s)][1] for s in symbols] for d in dates], dtype=float)
    return Panel(
        symbols=tuple(symbols),
        dates=tuple(dates),
        quarters=tuple(quarter_label(d) for d in dates),
        opens=opens,
        closes=closes,
        source=source,
        source_sha256=source_sha256,
    )


def combine_train_eval(train: Panel, evaluation: Panel) -> tuple[Panel, int]:
    """Concatenate a training (history) panel and a later evaluation panel.

    Returns the combined panel and the index of the first evaluation week.
    Fails if symbol sets differ or if the evaluation dates do not strictly follow
    the training dates.
    """
    if train.symbols != evaluation.symbols:
        a, b = set(train.symbols), set(evaluation.symbols)
        raise DataError(
            f"opportunity set changed: only-train {sorted(a - b)}, only-eval {sorted(b - a)}"
        )
    if evaluation.dates[0] <= train.dates[-1]:
        raise DataError("evaluation weeks must start strictly after the last training week")
    combined = Panel(
        symbols=train.symbols,
        dates=train.dates + evaluation.dates,
        quarters=train.quarters + evaluation.quarters,
        opens=np.vstack([train.opens, evaluation.opens]),
        closes=np.vstack([train.closes, evaluation.closes]),
        source=f"{train.source}+{evaluation.source}",
        source_sha256=f"{train.source_sha256}+{evaluation.source_sha256}",
    )
    return combined, train.n_weeks


def large_move_flags(panel: Panel, threshold: float = 0.35) -> list[dict]:
    """Flag |simple move| > threshold for possible splits; NEVER corrects data.

    Checked per symbol between consecutive weeks: close->close, open->open and
    prior close->next open (gap). Flags are for human review before reporting.
    """
    flags = []
    pairs = (("close_to_close", panel.closes, panel.closes),
             ("open_to_open", panel.opens, panel.opens),
             ("close_to_next_open", panel.closes, panel.opens))
    for kind, a, b in pairs:
        ratio = b[1:] / a[:-1]
        for t, i in zip(*np.nonzero(np.abs(ratio - 1.0) > threshold)):
            flags.append(dict(kind=kind, symbol=panel.symbols[i],
                              from_week=panel.dates[t].isoformat(),
                              to_week=panel.dates[t + 1].isoformat(),
                              from_price=float(a[t, i]), to_price=float(b[t + 1, i]),
                              simple_move=float(ratio[t, i] - 1.0)))
    flags.sort(key=lambda f: (f["from_week"], f["symbol"], f["kind"]))
    return flags


def check_eval_start(train: Panel, evaluation: Panel, label: str) -> None:
    """All training week labels < label <= all evaluation week labels (ISO date)."""
    cut = dt.date.fromisoformat(label)
    if not (train.dates[-1] < cut <= evaluation.dates[0]):
        raise DataError(f"train must end before {label} and eval start on/after it: "
                        f"train last {train.dates[-1]}, eval first {evaluation.dates[0]}")


def split_quarters(panel: Panel, train_quarter: str, eval_quarter: str) -> tuple[Panel, Panel]:
    """Split a single full-file panel into contiguous training and evaluation quarters.

    Every week must belong to exactly one of the two quarters, train before eval.
    """
    labels = set(panel.quarters)
    if labels != {train_quarter, eval_quarter}:
        raise DataError(f"file quarters {sorted(labels)} != {{{train_quarter}, {eval_quarter}}}")
    tr = panel.week_indices(train_quarter)
    ev = panel.week_indices(eval_quarter)
    if tr != list(range(len(tr))) or ev != list(range(len(tr), panel.n_weeks)):
        raise DataError("training quarter must entirely precede evaluation quarter")
    return panel.slice_weeks(0, len(tr)), panel.slice_weeks(len(tr), panel.n_weeks)
