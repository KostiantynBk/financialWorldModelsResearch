"""Deribit BTC dated (quarterly) futures for the private weekly study, behind the development-date allowlist.

Source: https://history.deribit.com/api/v2/public (public, no credentials). Two calls are used:
  get_instrument                          listing (creation) and expiry times of a named contract;
  get_last_trades_by_instrument_and_time  trades in [cutoff - window, cutoff), newest first.
Each trade carries the exchange timestamp (ms, UTC), the traded price (USD per BTC) and index_price, Deribit's
btc_usd spot index at that moment (the index the contract settles against).

Every trade request is range-checked against the development phase (to 2021-12-27 01:00 UTC) BEFORE any network
call or cache read, and every returned trade must lie strictly before its cutoff. Instrument metadata is reduced to
fixed contract terms (listing, expiry, type); raw responses are cached with SHA-256 hashes.
"""

import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from coinbase_data import check_range, iso

HERE = Path(__file__).parent
CACHE = HERE / "data" / "deribit"
SOURCE = "https://history.deribit.com/api/v2/public"
PHASE = "development"
# Deribit's BTC quarterly cycle (last Friday of Mar/Jun/Sep/Dec, 08:00 UTC) covering 2020-01-06 .. 2021-12-20 decisions.
QUARTERLIES = ["BTC-27MAR20", "BTC-26JUN20", "BTC-25SEP20", "BTC-25DEC20", "BTC-26MAR21", "BTC-25JUN21",
               "BTC-24SEP21", "BTC-31DEC21", "BTC-25MAR22"]
TERMS = ("instrument_name", "kind", "future_type", "price_index", "base_currency", "quote_currency",
         "contract_size", "creation_timestamp", "expiration_timestamp")
MAX_TRADES = 1000


def _get(method: str, params: dict) -> bytes:
    """The only network call: one public GET (no credentials)."""
    url = f"{SOURCE}/{method}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    return urllib.request.urlopen(request, timeout=60).read()


def _fetch(name: str, method: str, params: dict, log: list, pause: float = 0.25):
    path = CACHE / f"{name}.json"
    if path.exists():
        body, retrieved = path.read_bytes(), "cache"
    else:
        for attempt in range(5):
            try:
                body = _get(method, params)
                break
            except Exception:  # transient network error: retry the same request
                if attempt == 4:
                    raise
                time.sleep(2.0 * (attempt + 1))
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        retrieved = iso(int(time.time()))
        time.sleep(pause)
    log.append({"file": path.name, "method": method, "params": params, "retrieved_utc": retrieved,
                "sha256": hashlib.sha256(body).hexdigest()})
    payload = json.loads(body)
    if "result" not in payload:
        raise ValueError(f"{method} {params}: no result ({payload.get('error')})")
    return payload["result"]


def instrument(name: str, log: list) -> dict:
    """Fixed contract terms only (listing and expiry in ms UTC); other live fields are dropped."""
    if name not in QUARTERLIES:
        raise ValueError(f"{name} is not in the declared quarterly list")
    result = _fetch(f"instrument_{name}", "get_instrument", {"instrument_name": name}, log)
    return {k: result[k] for k in TERMS}


def validate_trades(trades: list, start: int, cutoff: int) -> list:
    """Every trade must lie in [start, cutoff) seconds; anything at or after the cutoff is rejected outright."""
    for t in trades:
        ms = int(t["timestamp"])
        if not (start * 1000 <= ms < cutoff * 1000):
            raise ValueError(f"trade at {ms} ms outside [{iso(start)}, {iso(cutoff)})")
    return sorted(trades, key=lambda t: (int(t["timestamp"]), int(t["trade_seq"])))


def last_trades(name: str, cutoff: int, log: list, window: int = 3600):
    """Trades of `name` in [cutoff - window, cutoff) (at most 1,000, newest kept); returns (oldest-first, more)."""
    start = cutoff - window
    check_range(PHASE, start, cutoff)  # refuses before any network call or cache read
    params = {"instrument_name": name, "start_timestamp": start * 1000, "end_timestamp": cutoff * 1000 - 1,
              "count": MAX_TRADES, "sorting": "desc"}
    result = _fetch(f"trades_{name}_{cutoff}", "get_last_trades_by_instrument_and_time", params, log)
    return validate_trades(result["trades"], start, cutoff), bool(result.get("has_more"))
