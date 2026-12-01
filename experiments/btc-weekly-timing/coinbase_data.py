"""Coinbase Exchange BTC-USD one-hour candles for the private weekly-timing study, behind a phase/date allowlist.

Every request is checked against its phase's UTC range BEFORE any network call or cache read. The development
phase may read bucket starts from 2016-01-01 00:00 to 2021-12-27 01:00 UTC; the evaluation phase (to 2024-12-30
01:00) is refused until a frozen lock manifest exists. Responses (at most 300 candles each; buckets with no trades
are omitted; earlier buckets may be returned) are filtered to the requested timestamps, sorted and deduplicated;
conflicting duplicates are rejected. Missing buckets are never filled.
"""

import csv
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"
SOURCE = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
HOUR = 3600
MAX_CANDLES = 300
LOCK_MANIFEST = HERE / "results" / "lock_manifest.json"


def ts(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())


def iso(t: int) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


PHASES = {"development": (ts("2016-01-01T00:00"), ts("2021-12-27T01:00")),
          "evaluation": (ts("2016-01-01T00:00"), ts("2024-12-30T01:00"))}


class ForbiddenDates(ValueError):
    """A request outside the phase's allowed UTC range."""


def check_range(phase: str, start: int, end: int) -> None:
    if phase not in PHASES:
        raise ForbiddenDates(f"unknown phase {phase!r}")
    if phase == "evaluation" and not LOCK_MANIFEST.exists():
        raise ForbiddenDates("the evaluation years need the frozen lock manifest first")
    lo, hi = PHASES[phase]
    if start > end or start < lo or end > hi:
        raise ForbiddenDates(f"{phase} may read bucket starts {iso(lo)}..{iso(hi)}, not {iso(start)}..{iso(end)}")


def _get(start: int, end: int) -> bytes:
    """The only network call: one public candles request (no credentials)."""
    url = f"{SOURCE}?granularity={HOUR}&start={iso(start)}&end={iso(end)}"
    request = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    return urllib.request.urlopen(request, timeout=60).read()


def clean(rows, start: int, end: int) -> list:
    """Keep buckets in [start, end] on the hour; sort; drop identical duplicates; reject conflicting ones."""
    out = {}
    for row in rows:
        t = int(row[0])
        if t % HOUR or t < start or t > end:
            continue
        values = tuple(float(x) for x in row[1:6])  # low, high, open, close, volume
        if t in out and out[t] != values:
            raise ValueError(f"conflicting duplicate bucket {iso(t)}")
        out[t] = values
    return sorted(out.items())


def fetch(phase: str, start: int, end: int, pause: float = 0.35):
    check_range(phase, start, end)
    rows, log = {}, []
    t = start
    while t <= end:
        stop = min(end, t + (MAX_CANDLES - 1) * HOUR)
        for attempt in range(5):
            try:
                body = _get(t, stop)
                break
            except Exception:  # transient network error: retry the same request
                if attempt == 4:
                    raise
                time.sleep(2.0 * (attempt + 1))
        got = clean(json.loads(body), t, stop)
        for k, v in got:
            if k in rows and rows[k] != v:
                raise ValueError(f"conflicting duplicate bucket {iso(k)} across requests")
            rows[k] = v
        log.append({"start": iso(t), "end": iso(stop), "retrieved_utc": iso(int(time.time())),
                    "response_sha256": hashlib.sha256(body).hexdigest(), "buckets": len(got)})
        t = stop + HOUR
        time.sleep(pause)
    return sorted(rows.items()), log


def cache_paths(start: int, end: int):
    stem = f"btcusd_1h_{iso(start)[:10]}_{iso(end)[:10]}"
    return DATA / f"{stem}.csv", DATA / f"{stem}.manifest.json"


def build_cache(phase: str, start: int, end: int) -> dict:
    """Download once and write the CSV plus a manifest (source, UTC range, request log, hashes, missing buckets)."""
    rows, log = fetch(phase, start, end)
    csv_path, man_path = cache_paths(start, end)
    DATA.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "low", "high", "open", "close", "volume"])
        for t, (lo, hi, op, cl, vol) in rows:
            w.writerow([t, repr(lo), repr(hi), repr(op), repr(cl), repr(vol)])
    present = {t for t, _ in rows}
    missing = [iso(t) for t in range(start, end + HOUR, HOUR) if t not in present]
    manifest = {"source": SOURCE, "product": "BTC-USD", "venue": "Coinbase Exchange", "granularity_seconds": HOUR,
                "phase": phase, "start_utc": iso(start), "end_utc": iso(end), "buckets": len(rows),
                "expected_buckets": (end - start) // HOUR + 1, "missing_buckets": len(missing),
                "missing_first": missing[:50], "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                "requests": log}
    man_path.write_text(json.dumps(manifest, indent=1))
    return manifest


def load(phase: str, start: int, end: int, cache_start: int, cache_end: int):
    """Hourly grid [start, end] (NaN where a bucket is missing) from a verified cache; the range is checked first."""
    check_range(phase, start, end)
    check_range(phase, cache_start, cache_end)
    csv_path, man_path = cache_paths(cache_start, cache_end)
    manifest = json.loads(man_path.read_text())
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("cache hash does not match its manifest")
    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)
    raw = raw[(raw[:, 0] >= start) & (raw[:, 0] <= end)]
    times = np.arange(start, end + HOUR, HOUR)
    grid = {k: np.full(len(times), np.nan) for k in ("low", "high", "open", "close", "volume")}
    pos = ((raw[:, 0] - start) // HOUR).astype(int)
    for j, k in enumerate(("low", "high", "open", "close", "volume"), start=1):
        grid[k][pos] = raw[:, j]
    return times, grid, manifest
