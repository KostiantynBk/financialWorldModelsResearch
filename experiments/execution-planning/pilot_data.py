"""Phase-restricted data access for the private rollout-vs-direct pilot.

Every request is checked against the phase's approved months BEFORE any cached file is opened or any download is
attempted. The pilot phase may read January 2023 to December 2025 only; no 2026 or 2027 data. The confirmation phase
(warm-up December 2026 plus January to March 2027) is refused before 1 April 2027.
"""

import zipfile
from datetime import date

import numpy as np

from calibrate_crypto import CACHE, download, imbalance, last_return, log_price_bps, parse_klines, to_bars
from volatility import Market, month_range

FIT = month_range("2023-01", "2024-12")  # weights, coefficients, seasonality, scaling, floors, risk preference
STOP = month_range("2025-01", "2025-03")  # early stopping (one fixed panel)
CALIB = month_range("2025-04", "2025-06")  # one positive scale per model and market
PILOT = month_range("2025-07", "2025-12")  # historical pilot (development evidence)
CONFIRM = month_range("2027-01", "2027-03")  # fresh, single-use confirmation
PHASES = {"pilot": FIT + STOP + CALIB + PILOT, "confirm": ["2026-12"] + CONFIRM}
CONFIRM_OPENS = date(2027, 4, 1)


class ForbiddenDates(ValueError):
    """A request for months the phase may not read."""


def check_months(phase: str, months: list, today: date | None = None) -> None:
    if phase not in PHASES:
        raise ForbiddenDates(f"unknown phase {phase!r}")
    if phase == "confirm" and (today or date.today()) < CONFIRM_OPENS:
        raise ForbiddenDates("the confirmation window may not be read before 1 April 2027")
    bad = sorted(set(months) - set(PHASES[phase]))
    if bad:
        raise ForbiddenDates(f"phase {phase!r} may not read {bad}")


def _month_rows(symbol: str, month: str) -> np.ndarray:
    """The only function that touches files: the cached monthly archive, downloaded (with checksum) if missing."""
    path = CACHE / f"{symbol}-1m-{month}.zip"
    if not path.exists():
        path = download(symbol, month)
    with zipfile.ZipFile(path) as z:
        return parse_klines(z.read(z.namelist()[0]).decode())


def load_phase_market(symbol: str, phase: str, months: list | None = None, today: date | None = None) -> Market:
    """One-minute market for approved months only; the check runs before any file access."""
    months = list(PHASES[phase] if months is None else months)
    check_months(phase, months, today)
    bars = to_bars(np.vstack([_month_rows(symbol, m) for m in months]))
    return Market(symbol, bars.minute, last_return(log_price_bps(bars.close)), np.log1p(bars.volume),
                  imbalance(bars.volume, bars.taker_buy), bars.observed)
