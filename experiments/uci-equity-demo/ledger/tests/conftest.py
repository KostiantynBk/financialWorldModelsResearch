"""Fabricated fixtures only (fictional year 2099, invented tickers). No real price rows."""
import datetime as dt
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uci_ledger.data import panel_from_rows  # noqa: E402

SYMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
HEADER = ["date", "stock", "open", "close"]


def weekly_dates(start: dt.date, n: int):
    return [start + dt.timedelta(days=7 * i) for i in range(n)]


def synth_rows(symbols, dates, seed=0, drift=0.0, vol=0.04):
    rng = np.random.default_rng(seed)
    price = 20.0 + rng.uniform(0.0, 40.0, len(symbols))
    rows = []
    for d in dates:
        o = price * np.exp(rng.normal(0.0, 0.01, len(symbols)))
        c = o * np.exp(rng.normal(drift, vol, len(symbols)))
        price = c
        for s, oo, cc in zip(symbols, o, c):
            rows.append([d.isoformat(), s, f"{oo:.2f}", f"{cc:.2f}"])
    return rows


# 2099-01-09 + 11 weeks = 2099-03-27 (Q1, 12 weeks); then 13 Q2 weeks to 2099-06-26.
Q1_START = dt.date(2099, 1, 9)
FULL_DATES = weekly_dates(Q1_START, 25)


@pytest.fixture
def full_rows():
    return synth_rows(SYMS, FULL_DATES, seed=7)


@pytest.fixture
def full_panel(full_rows):
    return panel_from_rows(HEADER, full_rows, source="fabricated")


def write_csv(path, header, rows):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    return path
