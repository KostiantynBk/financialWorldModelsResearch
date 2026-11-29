"""Stage 4c: Binance USD-M futures one-minute bars and order-book depth features (prespecified in PLAN.md).

Order-book depth files hold snapshots about every 30 seconds: cumulative bid (negative percentage) and ask
(positive percentage) quantity within each band around the mid-price. Only the 1% and 5% bands are used,
because they are present throughout. Per minute we keep the latest snapshot at or before the minute's close
and carry it forward for at most 5 minutes.
"""

import calendar
import hashlib
import io
import re
import urllib.error
import urllib.request
import zipfile

import numpy as np

from calibrate_crypto import HERE, imbalance, last_return, log_price_bps, parse_klines, to_bars
from volatility import Market, month_range

FUTURES_URL = "https://data.binance.vision/data/futures/um"
CACHE_F = HERE / "data" / "binance_futures"
SYMBOLS_4C = ["DOGEUSDT", "ADAUSDT", "LINKUSDT"]
MONTHS_4C = month_range("2023-03", "2026-10")
TRAIN_4C = month_range("2023-04", "2025-06")
LEARN_FIT_4C = month_range("2023-04", "2024-12")
CARRY = 5  # minutes a snapshot may be carried forward
BOOK_CONTEXT = 240  # minutes before the hour that must have book data
BANDS = (-1.0, 1.0, -5.0, 5.0)
TIME_RE = re.compile(r"^\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d),", re.M)


def fetch(url: str, path):
    """Download once and verify the published SHA-256 checksum."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(url, timeout=120).read()
        expected = urllib.request.urlopen(url + ".CHECKSUM", timeout=60).read().decode().split()[0]
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"checksum mismatch for {url}")
        path.write_bytes(data)
    return path


def kline_path(symbol: str, month: str):
    name = f"{symbol}-1m-{month}.zip"
    return fetch(f"{FUTURES_URL}/monthly/klines/{symbol}/1m/{name}", CACHE_F / "klines" / name)


def depth_path(symbol: str, day: str):
    name = f"{symbol}-bookDepth-{day}.zip"
    return fetch(f"{FUTURES_URL}/daily/bookDepth/{symbol}/{name}", CACHE_F / "bookDepth" / name)


def depth_snapshots(symbol: str, day: str) -> np.ndarray:
    """Parsed snapshots for one day; empty if the archive has no file for that day (HTTP 404 = no book data)."""
    try:
        path = depth_path(symbol, day)
    except urllib.error.HTTPError as err:
        if err.code != 404:
            raise
        print(f"{symbol} {day}: no order-book file in the archive; treated as missing book data")
        return np.zeros((0, 5))
    with zipfile.ZipFile(path) as z:
        return parse_depth(z.read(z.namelist()[0]).decode(), day)


def days_in(months: list) -> list:
    out = []
    for month in months:
        y, m = map(int, month.split("-"))
        out += [f"{month}-{d:02d}" for d in range(1, calendar.monthrange(y, m)[1] + 1)]
    return out


def parse_depth(text: str, day: str) -> np.ndarray:
    """Rows of (unix second, bid 1%, ask 1%, bid 5%, ask 5%), one per snapshot that has all four bands."""
    body = text.split("\n", 1)[1] if text and not text[0].isdigit() else text
    if not body.strip():
        return np.zeros((0, 5))
    hms = np.array(TIME_RE.findall(body), dtype=np.int64).reshape(-1, 3)
    values = np.loadtxt(io.StringIO(body), delimiter=",", usecols=(1, 2), ndmin=2)
    seconds = int(np.datetime64(day, "s").astype(np.int64)) + hms[:, 0] * 3600 + hms[:, 1] * 60 + hms[:, 2]
    pct = np.round(values[:, 0], 2)
    series, common = {}, None
    for band in BANDS:
        mask = pct == band
        t_rev, d_rev = seconds[mask][::-1], values[mask, 1][::-1]
        times, first = np.unique(t_rev, return_index=True)  # first in reversed order = last occurrence
        series[band] = (times, d_rev[first])
        common = times if common is None else np.intersect1d(common, times)
    if common is None or len(common) == 0:
        return np.zeros((0, 5))
    return np.column_stack([common] + [series[b][1][np.searchsorted(series[b][0], common)] for b in BANDS]).astype(float)


def book_by_minute(snapshots: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    """Latest snapshot at or before each minute's close, carried forward up to CARRY minutes; NaN otherwise.

    Returns (T, 4): bid 1%, ask 1%, bid 5%, ask 5% for the consecutive minute index `minutes`.
    """
    out = np.full((len(minutes), 4), np.nan)
    if len(snapshots) == 0:
        return out
    order = np.argsort(snapshots[:, 0], kind="stable")
    snap_minute = (snapshots[order, 0] // 60).astype(np.int64)
    pos = snap_minute - minutes[0]
    keep = (pos >= 0) & (pos < len(minutes))
    out[pos[keep]] = snapshots[order][keep, 1:]  # later snapshots in the same minute overwrite earlier ones
    last = np.where(~np.isnan(out[:, 0]), np.arange(len(minutes)), -10**9)
    np.maximum.accumulate(last, out=last)
    filled = out[np.clip(last, 0, None)]
    filled[np.arange(len(minutes)) - last > CARRY] = np.nan
    return filled


def book_features(raw: np.ndarray) -> np.ndarray:
    """The five prespecified features per minute (NaN where no book data)."""
    bid1, ask1, bid5, ask5 = raw.T
    depth1 = np.log(bid1 + ask1)
    change = np.full_like(depth1, np.nan)
    change[5:] = depth1[5:] - depth1[:-5]
    return np.column_stack([depth1, (bid1 - ask1) / (bid1 + ask1), np.log(bid5 + ask5), (bid5 - ask5) / (bid5 + ask5), change])


def load_futures_market(symbol: str):
    """Futures one-minute market (as volatility.Market) and the aligned five book features; parsed book cached."""
    rows = []
    for month in MONTHS_4C:
        with zipfile.ZipFile(kline_path(symbol, month)) as z:
            rows.append(parse_klines(z.read(z.namelist()[0]).decode()))
    bars = to_bars(np.vstack(rows))
    cache = CACHE_F / f"book_{symbol}.npz"
    raw = None
    if cache.exists():
        saved = np.load(cache)
        if int(saved["first"]) == int(bars.minute[0]) and int(saved["n"]) == len(bars.minute):
            raw = saved["raw"]
    if raw is None:
        snaps = [depth_snapshots(symbol, day) for day in days_in(MONTHS_4C)]
        raw = book_by_minute(np.vstack(snaps), bars.minute)
        np.savez(cache, raw=raw, first=bars.minute[0], n=len(bars.minute))
    market = Market(symbol, bars.minute, last_return(log_price_bps(bars.close)), np.log1p(bars.volume),
                    imbalance(bars.volume, bars.taker_buy), bars.observed)
    return market, book_features(raw)


def book_complete(features: np.ndarray, p0: np.ndarray, before: int = BOOK_CONTEXT) -> np.ndarray:
    """Hours whose book features are available from `before` minutes before the hour to the hour's end."""
    valid = np.isfinite(features).all(axis=1)
    missing = np.concatenate([[0], np.cumsum(~valid)])
    return missing[p0 + 60] - missing[p0 - before] == 0
