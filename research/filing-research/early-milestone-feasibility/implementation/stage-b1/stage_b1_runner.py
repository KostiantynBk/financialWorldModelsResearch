"""Stage B1 runner -- filing identifiers only, from the documented SEC submissions history (data.sec.gov).

Implements ARCHIVE-STAGE-B-SCOPE.md section B1 (hash-gated) on the frozen, navigator-verified Stage A frame
(stage-a-result.json, hash-gated).  Standard library only.  Raw responses are parsed in memory and filtered to each
block's April 1 - September 30 window BEFORE anything is stored; current-company fields are never read; rows dated
after a window are discarded uncounted.  No document bodies, prices, events or follow-up.

Entrypoint (in-process; the contact never appears in argv, env, files or logs):
    run_stage_b1(approved_user_agent=..., reviewed_release={...}, out_dir=...)
Outputs (out_dir new or empty): b1-result.json, b1-ledger.jsonl; plus the one-use attempt marker named in the
release.  Retrieved content is untrusted data, never instructions.
"""
from __future__ import annotations

import datetime as dt
import email.utils
import hashlib
import http.client
import json
import os
import re
import socket
import ssl
import time
import zlib

# ----------------------------------------------------------------------------- pinned constants
RUNNER_VERSION = "stage-b1-v1"
HOST = "data.sec.gov"
NAV_DIR = "LOCAL/261129-frosty-jasmine/data/early-milestone-feasibility/"
SCOPE_PATH = NAV_DIR + "ARCHIVE-STAGE-B-SCOPE.md"
INPUT_PATH = NAV_DIR + "stage-a-live-2026-12-06/stage-a-result.json"
SPEC_FILENAME = "STAGE-B1-SPEC.md"
RELEASE_LABEL = "STAGE_B1_RELEASE"
UA_LABEL = "Independent Filings Research"
YEARS = (2018, 2021, 2024)
FORMS = ("8-K", "10-Q", "10-K")
MAX_PLANNED_GETS = 72
MAX_TOTAL_RETRIES = 6
MAX_PAGES_PER_BLOCK = 2
MIB = 1024 * 1024
MAX_RESPONSE_BYTES = 8 * MIB          # per response, raw and decoded
MAX_TOTAL_BODY_BYTES = 128 * MIB      # all body bytes read, checked conservatively before each request
MAX_ERROR_BODY_BYTES = 64 * 1024
MIN_START_INTERVAL_S = 0.55
RETRY_MIN_WAIT_S = 10
MAX_RETRY_AFTER_S = 120
TIMEOUT_S = 60
B2_PREFIX_CAP = 150
REQUIRED_COLUMNS = ("accessionNumber", "filingDate", "acceptanceDateTime", "form", "primaryDocument")

ROOT_PATH_RE = re.compile(r"^/submissions/CIK(\d{10})\.json$")
PAGE_PATH_RE = re.compile(r"^/submissions/CIK(\d{10})-submissions-(\d{3,6})\.json$")
ADSH_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ACC_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(?:\.(\d{1,6}))?Z$")
SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")
CIK10_RE = re.compile(r"^\d{10}$")
CONTACT_RE = re.compile(r"^[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,24}$")
DENIAL_PATTERNS = re.compile(rb"undeclared automated tool|request rate threshold|access denied|"
                             rb"your request has been|captcha|automated access|unauthorized", re.I)


class StageBStop(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail[:200]


class SchemaGap(Exception):
    pass


class ResponseCapGap(SchemaGap):
    pass


# ----------------------------------------------------------------------------- gate
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_user_agent(ua: object) -> str:
    if not isinstance(ua, str) or len(ua) > 256 or any(ord(c) < 32 or ord(c) > 126 for c in ua):
        raise StageBStop("RELEASE_INVALID", "user agent must be printable ASCII")
    prefix = UA_LABEL + " "
    if not ua.startswith(prefix) or not CONTACT_RE.match(ua[len(prefix):]):
        raise StageBStop("RELEASE_INVALID", "user agent must be the fixed label followed by one contact address")
    return ua


def check_release(rel: object, paths: dict) -> dict:
    if not isinstance(rel, dict) or rel.get("label") != RELEASE_LABEL:
        raise StageBStop("RELEASE_MISSING", "reviewed_release must be a dict with label STAGE_B1_RELEASE")
    actual = {}
    for key, path in paths.items():
        try:
            actual[key] = sha256_file(path)
        except OSError as e:
            raise StageBStop("RELEASE_INVALID", f"cannot hash {key}: {type(e).__name__}") from e
        if rel.get(key) != actual[key]:
            raise StageBStop("RELEASE_HASH_MISMATCH", key)
    marker = rel.get("attempt_marker_path")
    if not isinstance(marker, str) or not os.path.isabs(marker):
        raise StageBStop("RELEASE_INVALID", "attempt_marker_path must be an absolute path")
    return actual


def load_frame(path: str) -> list:
    """Frozen Stage A frame -> sorted unique (year, cik10) blocks.  Any inconsistency stops before network."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        raise StageBStop("INPUT_INVALID", type(e).__name__) from e
    if d.get("run_status") != "COMPLETE" or d.get("completed_years") != list(YEARS):
        raise StageBStop("INPUT_INVALID", "Stage A frame not COMPLETE for 2018/2021/2024")
    blocks = []
    for p in d.get("packages", []):
        y = p.get("year")
        if y not in YEARS:
            raise StageBStop("INPUT_INVALID", "unexpected year")
        for b in p.get("bands", []):
            for m in b.get("selected", []):
                c = m.get("cik")
                if not isinstance(c, str) or not CIK10_RE.match(c):
                    raise StageBStop("INPUT_INVALID", "bad cik")
                blocks.append((y, c))
    if not blocks or len(blocks) != d.get("blocks_selected") or len(set(blocks)) != len(blocks):
        raise StageBStop("INPUT_INVALID", "block count/uniqueness mismatch")
    return sorted(blocks, key=lambda t: (t[0], int(t[1])))


def root_order(blocks: list) -> list:
    first = {}
    for y, c in blocks:
        first[c] = min(first.get(c, 9999), y)
    return sorted(first, key=lambda c: (first[c], int(c)))


def window(year: int) -> tuple:
    return dt.date(year, 4, 1), dt.date(year, 9, 30)


# ----------------------------------------------------------------------------- transport
class Response:
    def __init__(self, status, headers, body, truncated=False, body_started=False, body_error=None):
        self.status, self.headers, self.body, self.truncated = status, headers, body, truncated
        self.body_started, self.body_error = body_started, body_error


def https_get(path: str, user_agent: str) -> Response:
    """One GET on data.sec.gov: verified TLS >= 1.2, no proxy (env not consulted), no cookies, no redirects,
    identity encoding requested.  Raises only before a body is read; mid-body failures are returned in
    body_error and are never retried.  An over-cap Content-Length is not read."""
    ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    conn = http.client.HTTPSConnection(HOST, 443, timeout=TIMEOUT_S, context=ctx)
    try:
        conn.request("GET", path, headers={"User-Agent": user_agent, "Accept-Encoding": "identity",
                                           "Connection": "close"})
        r = conn.getresponse()
        hdr = {k.lower(): v for k, v in r.getheaders()
               if k.lower() in ("content-type", "content-length", "content-encoding", "retry-after")}
        ok = r.status == 200
        limit = MAX_RESPONSE_BYTES if ok else MAX_ERROR_BODY_BYTES
        cl = hdr.get("content-length")
        declared = int(cl) if cl and cl.isdigit() else None
        if ok and declared is not None and declared > MAX_RESPONSE_BYTES:
            return Response(r.status, hdr, b"", truncated=True)
        chunks, total = [], 0
        try:
            while True:
                chunk = r.read(min(1 << 16, limit + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > limit:
                    return Response(r.status, hdr, b"".join(chunks)[:limit], truncated=True, body_started=ok)
        except (socket.timeout, TimeoutError, ConnectionError, ssl.SSLError, http.client.HTTPException, OSError) as e:
            return Response(r.status, hdr, b"".join(chunks), body_started=ok, body_error=type(e).__name__)
        body = b"".join(chunks)
        if ok and declared is not None and len(body) != declared:
            return Response(r.status, hdr, body, body_started=True, body_error="ShortBody")
        return Response(r.status, hdr, body, body_started=ok)
    finally:
        conn.close()


def retry_after_seconds(value, now=None):
    if not value:
        return None
    v = str(value).strip()
    if v.isdigit():
        return float(v)
    try:
        when = email.utils.parsedate_to_datetime(v)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    return max(0.0, (when - (now or dt.datetime.now(dt.timezone.utc))).total_seconds())


def classify(resp: Response) -> str:
    """OK | TEMPORARY | GAP_NOT_FOUND | GAP_RESPONSE_CAP | terminal stop codes (denial incl. soft blocks)."""
    s, h, b = resp.status, resp.headers, resp.body
    ctype = (h.get("content-type") or "").split(";")[0].strip().lower()
    looks_json = b[:1] in (b"{", b"[")
    if not looks_json and DENIAL_PATTERNS.search(b[:MAX_ERROR_BODY_BYTES]):
        return "DENIED"
    if s in (401, 403):
        return "DENIED"
    if 300 <= s < 400:
        return "REDIRECT_REFUSED"
    if s in (429, 500, 502, 503, 504):
        return "TEMPORARY"
    if s in (404, 410):
        return "GAP_NOT_FOUND"
    if s != 200:
        return "HTTP_UNEXPECTED"
    if resp.body_error:
        return "BODY_INCOMPLETE"
    if resp.truncated:
        return "GAP_RESPONSE_CAP"
    enc = (h.get("content-encoding") or "identity").strip().lower()
    if enc not in ("identity", "gzip", "deflate"):
        return "ENCODING_UNSUPPORTED"
    if ctype.startswith("text/html") or (enc == "identity" and ctype and "json" not in ctype and not looks_json):
        return "DENIED"
    return "OK"


# ----------------------------------------------------------------------------- in-memory parsing and filtering
def decode_body(raw: bytes, encoding) -> bytes:
    enc = (encoding or "identity").strip().lower()
    if enc == "identity":
        return raw
    wbits = 16 + zlib.MAX_WBITS if enc == "gzip" else zlib.MAX_WBITS
    try:
        d = zlib.decompressobj(wbits)
        out = d.decompress(raw, MAX_RESPONSE_BYTES + 1)
        if len(out) > MAX_RESPONSE_BYTES or d.unconsumed_tail:
            raise ResponseCapGap("decoded body over cap")
        out += d.flush()
    except zlib.error as e:
        raise SchemaGap("undecodable body") from e
    if len(out) > MAX_RESPONSE_BYTES:
        raise ResponseCapGap("decoded body over cap")
    return out


def parse_json_body(body: bytes, encoding):
    raw = decode_body(body, encoding)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise SchemaGap("invalid JSON") from e


def columnar(obj) -> dict:
    """Return only the five required columns; every other key in the object is ignored and never stored."""
    if not isinstance(obj, dict):
        raise SchemaGap("columns not an object")
    cols = {}
    for c in REQUIRED_COLUMNS:
        v = obj.get(c)
        if not isinstance(v, list):
            raise SchemaGap(f"missing column {c}")
        cols[c] = v
    n = len(cols["accessionNumber"])
    if any(len(v) != n for v in cols.values()):
        raise SchemaGap("ragged columns")
    return cols


def parse_root(obj, cik10: str):
    """Reads only obj['cik'] (identity check), obj['filings']['recent'] and obj['filings']['files'].
    Name, tickers, exchanges, SIC, addresses and all other current-company fields are never accessed."""
    if not isinstance(obj, dict):
        raise SchemaGap("root not an object")
    try:
        if int(str(obj.get("cik"))) != int(cik10):
            raise SchemaGap("cik mismatch")
    except ValueError as e:
        raise SchemaGap("cik unparseable") from e
    filings = obj.get("filings")
    if not isinstance(filings, dict):
        raise SchemaGap("no filings")
    recent = columnar(filings.get("recent"))
    files = filings.get("files", [])
    if not isinstance(files, list):
        raise SchemaGap("files not a list")
    return recent, files


def _date(s):
    if not isinstance(s, str) or not DATE_RE.match(s):
        return None
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        return None


def _nth_sunday(year, month, n):
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(6 - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def utc_to_et_date(utc: dt.datetime) -> dt.date:
    """US Eastern date of a naive-UTC instant (rules since 2007: DST from 07:00 UTC 2nd Sun Mar to 06:00 UTC 1st Sun Nov)."""
    start = dt.datetime.combine(_nth_sunday(utc.year, 3, 2), dt.time(7))
    end = dt.datetime.combine(_nth_sunday(utc.year, 11, 1), dt.time(6))
    return (utc + dt.timedelta(hours=-4 if start <= utc < end else -5)).date()


def acceptance_window_status(raw, start: dt.date, end: dt.date) -> str:
    """'in' | 'out' | 'ambiguous' | 'missing' | 'malformed'.  The stamp's timezone is not verified, so both readings
    are tested: the literal clock date and the ET date of the stamp read as true UTC.  Fractions are kept."""
    if raw is None or raw == "":
        return "missing"
    m = ACC_RE.match(raw) if isinstance(raw, str) else None
    if not m:
        return "malformed"
    try:
        literal = dt.datetime.strptime(m.group(1) + " " + m.group(2), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return "malformed"
    if m.group(3):
        literal = literal.replace(microsecond=int(m.group(3).ljust(6, "0")))
    a = start <= literal.date() <= end
    b = start <= utc_to_et_date(literal) <= end
    return "in" if (a and b) else ("out" if not (a or b) else "ambiguous")


def filter_rows(cols: dict, year: int, cik10: str, source: str, counts: dict, receipts: list) -> list:
    """Keep only original 8-K/10-Q/10-K with filing date AND acceptance date in the block window.  Rows with a
    filing date outside the window are discarded without being counted or stored (no later-filing trace)."""
    start, end = window(year)
    kept = []
    for i in range(len(cols["accessionNumber"])):
        fd = _date(cols["filingDate"][i])
        if fd is None:
            counts["unparseable_filing_date_rows"] += 1
            continue
        if not (start <= fd <= end):
            continue
        counts["in_window_rows_seen"] += 1
        form = cols["form"][i]
        if form not in FORMS:
            counts["in_window_other_or_amended_form"] += 1
            continue
        adsh = cols["accessionNumber"][i]
        if not isinstance(adsh, str) or not ADSH_RE.match(adsh):
            counts["in_window_bad_accession"] += 1
            continue
        acc = cols["acceptanceDateTime"][i]
        st = acceptance_window_status(acc, start, end)
        if st != "in":
            counts[f"excluded_acceptance_{st}"] += 1
            receipts.append({"year": year, "cik": cik10, "accession": adsh, "form": form,
                             "filing_date": fd.isoformat(), "reason": f"acceptance_{st}", "source": source})
            continue
        pdoc = cols["primaryDocument"][i]
        flags = []
        if not (isinstance(pdoc, str) and SAFE_FILE_RE.match(pdoc)):
            pdoc = None
            flags.append("unsafe_or_missing_primary_document")
            counts["unsafe_or_missing_primary_document"] += 1
        kept.append({"year": year, "cik": cik10, "accession": adsh, "form": form, "filing_date": fd.isoformat(),
                     "acceptance_raw": acc,
                     "acceptance_basis": "timezone_unverified; literal and UTC-as-ET dates both in window",
                     "as_of": "day-level proxy; first-public time not claimed", "primary_document": pdoc,
                     "flags": flags, "sources": [source]})
    return kept


def select_pages(files: list, cik10: str, year: int) -> tuple:
    """Valid exact-name history pages whose declared range overlaps the window; oldest range-start then filename."""
    start, end = window(year)
    want = re.compile(rf"^CIK{cik10}-submissions-\d{{3,6}}\.json$")
    valid, invalid = [], 0
    for f in files:
        if not isinstance(f, dict):
            invalid += 1
            continue
        name, a, b = f.get("name"), _date(f.get("filingFrom")), _date(f.get("filingTo"))
        if not (isinstance(name, str) and want.match(name)) or a is None or b is None or a > b:
            invalid += 1
            continue
        if a <= end and b >= start:
            valid.append((a, name, b))
    valid.sort(key=lambda t: (t[0], t[1]))
    return valid[:MAX_PAGES_PER_BLOCK], max(0, len(valid) - MAX_PAGES_PER_BLOCK), invalid


def covered(intervals: list, start: dt.date, end: dt.date) -> bool:
    cur = start
    for a, b in sorted(intervals):
        if a > cur:
            return False
        if b >= cur:
            cur = b + dt.timedelta(days=1)
        if cur > end:
            return True
    return cur > end


RECENT_OPEN_END = dt.date(9999, 12, 30)  # internal only; never output


def recent_interval(cols: dict):
    """The root 'recent' block is documented as the most recent filings (>= 1 year or 1,000 filings) up to the time
    of retrieval, so its declared coverage runs from its earliest parseable filing date to the present."""
    ds = [d for d in (_date(x) for x in cols["filingDate"]) if d is not None]
    return (min(ds), RECENT_OPEN_END) if ds else None


def build_queue(rows: dict) -> list:
    by_year = {y: sorted([r for r in rows.values() if r["year"] == y],
                         key=lambda r: (r["filing_date"], int(r["cik"]), r["accession"])) for y in YEARS}
    out, seen = [], set()
    while any(by_year.values()):
        for y in YEARS:
            if by_year[y]:
                out.append(by_year[y].pop(0))
    for i, r in enumerate(out, 1):
        r["seq"] = i
        r["in_b2_prefix"] = len(seen) < B2_PREFIX_CAP and r["accession"] not in seen
        if r["in_b2_prefix"]:
            seen.add(r["accession"])
    return out


# ----------------------------------------------------------------------------- orchestration
def _utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


COUNT_KEYS = ("in_window_rows_seen", "in_window_other_or_amended_form", "in_window_bad_accession",
              "excluded_acceptance_missing", "excluded_acceptance_malformed", "excluded_acceptance_out",
              "excluded_acceptance_ambiguous", "unsafe_or_missing_primary_document", "unparseable_filing_date_rows",
              "merged_duplicate_rows", "contradictory_rows_excluded")


def run_stage_b1(*, approved_user_agent: str, reviewed_release: dict, out_dir: str,
                 _transport=None, _sleep=time.sleep, _monotonic=time.monotonic,
                 _runner_path=None, _spec_path=None, _scope_path=None, _input_path=None) -> dict:
    """Underscore parameters exist only for offline fixture tests; production callers omit them.  Gate failures
    raise StageBStop before any network access; later stops are written to b1-result.json as STOPPED."""
    here = os.path.dirname(os.path.abspath(__file__))
    paths = {"runner_sha256": _runner_path or os.path.abspath(__file__),
             "spec_sha256": _spec_path or os.path.join(here, SPEC_FILENAME),
             "scope_sha256": _scope_path or SCOPE_PATH,
             "input_sha256": _input_path or INPUT_PATH}
    transport = _transport or https_get

    ua = validate_user_agent(approved_user_agent)
    gate = check_release(reviewed_release, paths)
    blocks = load_frame(paths["input_sha256"])
    if os.path.exists(out_dir) and (not os.path.isdir(out_dir) or os.listdir(out_dir)):
        raise StageBStop("OUT_DIR_NOT_EMPTY", "out_dir must be new or empty")
    marker = reviewed_release["attempt_marker_path"]
    try:
        mfd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as e:
        raise StageBStop("ATTEMPT_MARKER_EXISTS", "one-use attempt marker already present") from e
    except OSError as e:
        raise StageBStop("RELEASE_INVALID", f"cannot create attempt marker: {type(e).__name__}") from e
    with os.fdopen(mfd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"runner_version": RUNNER_VERSION, "utc": _utc()}))
    os.makedirs(out_dir, exist_ok=True)

    ledger_path = os.path.join(out_dir, "b1-ledger.jsonl")
    req = {"planned_gets": 0, "retries": 0, "body_bytes_read": 0}
    counts = {k: 0 for k in COUNT_KEYS}
    receipts, rows, contradicted, block_out, cik_out = [], {}, set(), [], []
    last = [None]

    def ledger(e):
        with open(ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(e, sort_keys=True) + "\n")

    def fetch(path: str, kind: str):
        """(parsed_json or None, status).  GAP_* statuses are recorded gaps; terminal problems raise StageBStop."""
        if not (ROOT_PATH_RE if kind == "root" else PAGE_PATH_RE).match(path):
            raise StageBStop("ROUTE_INVALID", "path outside permitted submissions routes")
        if req["planned_gets"] >= MAX_PLANNED_GETS:
            return None, "GAP_PLANNED_CAP"
        if req["body_bytes_read"] + MAX_RESPONSE_BYTES > MAX_TOTAL_BODY_BYTES:
            return None, "GAP_BYTE_BUDGET"
        req["planned_gets"] += 1
        attempt = 0
        while True:
            if last[0] is not None:
                w = MIN_START_INTERVAL_S - (_monotonic() - last[0])
                if w > 0:
                    _sleep(w)
            last[0] = _monotonic()
            resp, outcome, err = None, None, None
            try:
                resp = transport(path, ua)
            except ssl.SSLError as e:
                ledger({"utc": _utc(), "route": path, "kind": kind, "attempt": attempt, "outcome": "TLS_ERROR",
                        "reason": type(e).__name__})
                raise StageBStop("TLS_ERROR", type(e).__name__) from e
            except (socket.timeout, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
                outcome, err = "TEMPORARY", type(e).__name__
            if resp is not None:
                req["body_bytes_read"] += len(resp.body)
                outcome = classify(resp)
                if resp.body_started and outcome == "TEMPORARY":
                    outcome = "BODY_INCOMPLETE"
            entry = {"utc": _utc(), "route": path, "kind": kind, "attempt": attempt, "outcome": outcome,
                     "status": resp.status if resp is not None else None,
                     "bytes": len(resp.body) if resp is not None else 0,
                     "sha256": hashlib.sha256(resp.body).hexdigest() if (resp is not None and outcome == "OK") else None}
            if err or (resp is not None and resp.body_error):
                entry["reason"] = err or resp.body_error
            ledger(entry)
            if outcome == "OK":
                try:
                    return parse_json_body(resp.body, resp.headers.get("content-encoding")), "OK"
                except ResponseCapGap:
                    return None, "GAP_RESPONSE_CAP"
                except SchemaGap:
                    return None, "GAP_SCHEMA"
            if outcome in ("GAP_NOT_FOUND", "GAP_RESPONSE_CAP"):
                return None, outcome
            if outcome != "TEMPORARY":
                raise StageBStop(outcome, path)
            if attempt >= 1:
                raise StageBStop("TEMPORARY_PERSISTENT", path)
            if req["retries"] >= MAX_TOTAL_RETRIES:
                raise StageBStop("RETRY_CAP", path)
            ra = retry_after_seconds(resp.headers.get("retry-after")) if resp is not None else None
            if ra is not None and ra > MAX_RETRY_AFTER_S:
                raise StageBStop("TEMPORARY_UNAVAILABLE", f"Retry-After {int(ra)}s over bound")
            _sleep(max(RETRY_MIN_WAIT_S, ra or 0))
            req["retries"] += 1
            attempt = 1

    def add_rows(new_rows):
        for r in new_rows:
            key = (r["year"], r["cik"], r["accession"])
            if key in contradicted:
                continue
            old = rows.get(key)
            if old is None:
                rows[key] = r
                continue
            if all(old[f] == r[f] for f in ("form", "filing_date", "acceptance_raw", "primary_document")):
                counts["merged_duplicate_rows"] += 1
                for s_ in r["sources"]:
                    if s_ not in old["sources"]:
                        old["sources"].append(s_)
            else:
                counts["contradictory_rows_excluded"] += 1
                contradicted.add(key)
                del rows[key]
                receipts.append({"year": r["year"], "cik": r["cik"], "accession": r["accession"], "form": r["form"],
                                 "filing_date": r["filing_date"], "reason": "contradictory_metadata",
                                 "source": ",".join(old["sources"] + r["sources"])})

    result = {"runner_version": RUNNER_VERSION, "run_status": None, "stop_code": None, "stop_detail": "",
              "gate": gate, "requests": req, "windows": {str(y): [d.isoformat() for d in window(y)] for y in YEARS},
              "ciks": cik_out, "blocks": block_out}
    order = root_order(blocks)
    try:
        for cik in order:
            root_obj, st = fetch(f"/submissions/CIK{cik}.json", "root")
            entry = {"cik": cik, "root": st}
            recent = files = None
            if st == "OK":
                try:
                    recent, files = parse_root(root_obj, cik)
                except SchemaGap as e:
                    entry["root"] = "GAP_SCHEMA"
                    entry["root_detail"] = str(e)[:60]
            del root_obj
            cik_out.append(entry)
            page_cache = {}
            for y in sorted(y for y, c in blocks if c == cik):
                start, end = window(y)
                b = {"year": y, "cik": cik, "window": [start.isoformat(), end.isoformat()], "root": entry["root"],
                     "pages": [], "flags": []}
                block_out.append(b)
                if recent is None:
                    b["coverage"] = "ROOT_UNAVAILABLE"
                    b["flags"].append("no_metadata_route_for_block")
                    continue
                add_rows(filter_rows(recent, y, cik, "root_recent", counts, receipts))
                intervals = [ri] if (ri := recent_interval(recent)) else []
                selected, over_cap, invalid = select_pages(files, cik, y)
                if invalid:
                    b["flags"].append("history_listing_has_invalid_entries")
                    b["history_invalid_entries"] = invalid
                if over_cap:
                    b["flags"].append("overlap_pages_exceed_cap")
                    b["overlap_pages_not_fetched"] = over_cap
                for a, name, z in selected:
                    if name not in page_cache:
                        obj, pst = fetch(f"/submissions/{name}", "page")
                        cols = None
                        if pst == "OK":
                            try:
                                cols = columnar(obj)
                            except SchemaGap:
                                pst = "GAP_SCHEMA"
                        page_cache[name] = (pst, cols)
                        del obj
                    pst, cols = page_cache[name]
                    b["pages"].append({"name": name, "status": pst, "declared_from_clipped": max(a, start).isoformat(),
                                       "declared_to_clipped": min(z, end).isoformat()})
                    if cols is not None:
                        add_rows(filter_rows(cols, y, cik, name, counts, receipts))
                        intervals.append((a, z))
                    else:
                        b["flags"].append("history_page_unusable")
                b["coverage"] = "COVERED_BY_DECLARED_RANGES" if (covered(intervals, start, end) and not over_cap) else "GAP"
            del recent, files, page_cache
        result["run_status"] = "COMPLETE"
    except StageBStop as e:
        result["run_status"] = "STOPPED"
        result["stop_code"], result["stop_detail"] = e.code, e.detail
        done = {c["cik"] for c in cik_out}
        result["ciks_not_attempted"] = [c for c in order if c not in done]
    queue = build_queue(rows)
    result["counts"] = counts
    result["excluded_receipts"] = sorted(receipts, key=lambda r: (r["year"], r["filing_date"], int(r["cik"]), r["accession"]))
    result["queue"] = queue
    result["queue_status"] = "COMPLETE_RUN" if result["run_status"] == "COMPLETE" else "PARTIAL_RUN_STOPPED"
    canon = json.dumps([[r["seq"], r["year"], r["cik"], r["accession"], r["in_b2_prefix"]] for r in queue],
                       separators=(",", ":")).encode()
    result["queue_sha256"] = hashlib.sha256(canon).hexdigest()
    result["b2_prefix"] = {"cap": B2_PREFIX_CAP, "size": sum(r["in_b2_prefix"] for r in queue),
                           "outside_prefix": sum(not r["in_b2_prefix"] for r in queue)}
    result["coverage_summary"] = {k: sum(1 for b in block_out if b.get("coverage") == k)
                                  for k in ("COVERED_BY_DECLARED_RANGES", "GAP", "ROOT_UNAVAILABLE")}
    result["blocks_total"] = len(blocks)
    result["blocks_not_reached"] = len(blocks) - len(block_out)
    with open(os.path.join(out_dir, "b1-result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
    return result


if __name__ == "__main__":
    print(json.dumps({"runner_version": RUNNER_VERSION, "host": HOST, "max_planned_gets": MAX_PLANNED_GETS,
                      "max_total_retries": MAX_TOTAL_RETRIES, "max_pages_per_block": MAX_PAGES_PER_BLOCK,
                      "max_response_bytes": MAX_RESPONSE_BYTES, "max_total_body_bytes": MAX_TOTAL_BODY_BYTES,
                      "b2_prefix_cap": B2_PREFIX_CAP}, indent=1))
