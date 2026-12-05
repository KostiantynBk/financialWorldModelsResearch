"""Gated panel input -- file input is DISABLED in this release.

``read_panel`` refuses unconditionally, as its first statement, before it
touches the path: no stat, no open, no ``np.load``. Nothing can unlock it:
there is no hash, key, flag, environment variable or provenance label.
A provenance string written inside a file is user-supplied and does not
prove anything, so it is not trusted. Training and evaluation in this
package generate their synthetic markets in-process from a ``MarketSpec``
and never read price files.

``validate_panel`` performs only *structural* checks on in-memory arrays
(complete, rectangular, finite, strictly positive float64). It is not a
provenance check and does not establish that data are synthetic. It refuses
rather than repairs: no forward-fill, no missing-quote liquidation, no
dropping of names (= no survivorship filter).

This implementation cannot account for dividends, splits, corporate actions,
delistings, universe changes or a trading calendar. Real data therefore stay
unsupported until a schema/data protocol is co-frozen with the project owner
AND this module is replaced by reviewed code. Do not make that change here.
There is no ticker list, dataset picker, provider default or fill calendar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILE_INPUT_ENABLED = False  # informational only; read_panel does not consult it


class UnsupportedDataError(ValueError):
    pass


@dataclass(frozen=True)
class Panel:
    open: np.ndarray
    close: np.ndarray


def read_panel(path: str | Path) -> Panel:
    raise UnsupportedDataError(
        "file input is disabled in this release: no price file is opened, whatever its label, "
        "hash or provenance; schema/data protocol not co-frozen"
    )


def validate_panel(open_: np.ndarray, close: np.ndarray) -> Panel:
    for name, arr in (("open", open_), ("close", close)):
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.dtype != np.float64:
            raise UnsupportedDataError(f"{name} must be a 2-D float64 array")
        if not np.isfinite(arr).all():
            raise UnsupportedDataError(f"{name} has missing/non-finite quotes; refusing (no fill, no liquidation)")
        if (arr <= 0).any():
            raise UnsupportedDataError(f"{name} has non-positive prices")
    if open_.shape != close.shape:
        raise UnsupportedDataError("open/close shapes differ")
    if open_.shape[0] < 2 or open_.shape[1] < 1:
        raise UnsupportedDataError("panel too small")
    return Panel(open=open_.copy(), close=close.copy())
