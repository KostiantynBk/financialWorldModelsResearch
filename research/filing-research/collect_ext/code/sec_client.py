"""Polite SEC EDGAR client: declared app UA (no personal contact), throttle, receipts, JSON cache.

SEC fair-access: <= 10 req/s. We stay at <= ~4 req/s, sequential, no retries on refusal.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import pathlib
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = ROOT.parent / "collect" / "cache"  # shared with the pilot run (same URLs, same bytes)
OUT = ROOT / "out"
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
import os as _os
# A declared contact UA (SEC fair-access format "<name/organization> <email>") is supplied ONLY at run time via the
# SEC_UA_DECLARED environment variable, with the user's per-run consent. It is never written to code, logs or outputs.
UA = _os.environ.get("SEC_UA_DECLARED") or "CraftAgent-Research/0.2 (automated public-filings research client)"
DECLARED = bool(_os.environ.get("SEC_UA_DECLARED"))
MIN_GAP = 0.26
MAX_BYTES = 40 * 1024 * 1024
_ctx = ssl.create_default_context()
_lock = threading.Lock()
_last = [0.0]


class Refused(Exception):
    pass


def _log(rec: dict) -> None:
    with open(OUT / "requests.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _key(url: str) -> pathlib.Path:
    return CACHE / (hashlib.sha256(url.encode()).hexdigest()[:40] + ".bin")


def get(url: str, *, cache: bool = True, max_bytes: int = MAX_BYTES) -> bytes:
    """Fetch with bounded retry on transient 5xx only (2 retries, backoff 3s/9s)."""
    for attempt in range(3):
        try:
            return _get_once(url, cache=cache, max_bytes=max_bytes)
        except urllib.error.HTTPError as e:
            if e.code >= 500 and attempt < 2:
                time.sleep(3 * (3 ** attempt))
                continue
            raise
    raise RuntimeError("unreachable")


def _get_once(url: str, *, cache: bool = True, max_bytes: int = MAX_BYTES) -> bytes:
    p = _key(url)
    if cache and p.exists():
        return p.read_bytes()
    with _lock:
        gap = time.monotonic() - _last[0]
        if gap < MIN_GAP:
            time.sleep(MIN_GAP - gap)
        _last[0] = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
    t = _dt.datetime.now(_dt.timezone.utc).isoformat()
    try:
        with urllib.request.urlopen(req, timeout=60, context=_ctx) as r:
            chunks, n = [], 0
            while True:
                c = r.read(min(65536, max_bytes + 1 - n))
                if not c:
                    break
                chunks.append(c)
                n += len(c)
                if n > max_bytes:
                    _log({"t": t, "url": url, "status": r.status, "bytes": n, "oversize": True})
                    raise Refused(f"oversize {url}")
            body = b"".join(chunks)
            status = r.status
    except urllib.error.HTTPError as e:
        _log({"t": t, "url": url, "status": e.code, "bytes": 0})
        if e.code in (403, 429):
            raise Refused(f"{e.code} {url}") from e
        raise
    _log({"t": t, "url": url, "status": status, "bytes": len(body),
          "sha256": hashlib.sha256(body).hexdigest(), "cached": False})
    if cache:
        p.write_bytes(body)
    return body


def get_json(url: str, **kw):
    return json.loads(get(url, **kw))


def efts(q: str, start: str, end: str, forms: str | None = "8-K", frm: int = 0, ciks: str | None = None) -> dict:
    params = {"q": q, "dateRange": "custom", "startdt": start, "enddt": end}
    if forms:
        params["forms"] = forms
    if ciks:
        params["ciks"] = ciks
    if frm:
        params["from"] = str(frm)
    return get_json("https://efts.sec.gov/LATEST/search-index?" + urllib.parse.urlencode(params))


def efts_all(q: str, start: str, end: str, forms: str | None = "8-K", ciks: str | None = None, cap: int = 2000) -> list[dict]:
    out, frm = [], 0
    while True:
        d = efts(q, start, end, forms, frm, ciks)
        hits = d["hits"]["hits"]
        out.extend(hits)
        total = d["hits"]["total"]["value"]
        frm += len(hits)
        if not hits or frm >= total or frm >= cap:
            break
    return out


def doc_url(cik: str, adsh: str, filename: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{filename}"


def submissions(cik: str) -> dict:
    return get_json(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")


def companyfacts(cik: str) -> dict | None:
    try:
        return get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def get_head(url: str, n: int = 200_000) -> bytes:
    """First n bytes of a document (cached by url+n). Reads at most n bytes then closes."""
    p = CACHE / (hashlib.sha256(f"{url}#head{n}".encode()).hexdigest()[:40] + ".bin")
    if p.exists():
        return p.read_bytes()
    with _lock:
        gap = time.monotonic() - _last[0]
        if gap < MIN_GAP:
            time.sleep(MIN_GAP - gap)
        _last[0] = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
    t = _dt.datetime.now(_dt.timezone.utc).isoformat()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60, context=_ctx) as r:
                body = r.read(n)
                status = r.status
            break
        except urllib.error.HTTPError as e:
            _log({"t": t, "url": url, "status": e.code, "bytes": 0, "head": n})
            if e.code >= 500 and attempt < 2:
                time.sleep(3 * (3 ** attempt))
                continue
            if e.code in (403, 429):
                raise Refused(f"{e.code} {url}") from e
            raise
    _log({"t": t, "url": url, "status": status, "bytes": len(body), "head": n,
          "sha256": hashlib.sha256(body).hexdigest(), "cached": False})
    p.write_bytes(body)
    return body
