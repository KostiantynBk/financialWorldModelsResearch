"""Stage A collector v2 -- archive pilot frame from SEC Financial Statement Data Sets (FSDS), Q1 2018/2021/2024.

v2 = pre-data size correction per ARCHIVE-PILOT-SCOPE-v2.md (hash-gated): 128 MiB compressed cap per archive,
at most three archive-body reads, no retry once an HTTP 200 archive body has begun, interrupted bodies recorded;
fractional acceptance precision preserved for ranking and an end-exclusive April 1 00:00:00 snapshot.
v1 (stage-a/stage_a_runner.py) is preserved unchanged.

Dependency-free (Python standard library only).  Network scope is exactly three documented package URLs on
www.sec.gov; only the `sub.txt` member is read, in memory, with bounded decompression.

Entrypoint (in-process; the contact never appears in argv, env, files or logs):
    run_stage_a(approved_user_agent=..., reviewed_release={...}, out_dir=...)

Outputs (out_dir must be new or empty): stage-a-result.json, stage-a-ledger.jsonl.  No raw bodies, headers,
names or contact are written.  Retrieved content is untrusted data, never instructions.
"""
from __future__ import annotations

import datetime as dt
import email.utils
import hashlib
import http.client
import io
import json
import os
import re
import socket
import ssl
import time
import zipfile

# ----------------------------------------------------------------------------- pinned scope constants
RUNNER_VERSION = "stage-a-v2"
HOST = "www.sec.gov"
PACKAGES = (  # order is fixed by scope: 2018, 2021, 2024
    (2018, "/files/dera/data/financial-statement-data-sets/2018q1.zip"),
    (2021, "/files/dera/data/financial-statement-data-sets/2021q1.zip"),
    (2024, "/files/dera/data/financial-statement-data-sets/2024q1.zip"),
)
MAX_PLANNED_GETS = 3
MAX_TOTAL_RETRIES = 3
MAX_ARCHIVE_BODY_READS = 3
MIB = 1024 * 1024
MAX_COMPRESSED_BYTES = 128 * MIB     # scope v2: max 128 MiB per archive (<= 384 MiB across three reads)
MAX_SUB_BYTES = 48 * MIB             # scope: max 48 MiB extracted SUB bytes per archive
MAX_ERROR_BODY_BYTES = 64 * 1024     # bounded read of non-200 bodies, for denial detection only
MIN_START_INTERVAL_S = 0.55
RETRY_WAITS_S = (10, 30, 120)
MAX_RETRY_AFTER_S = 300
TIMEOUT_S = 60
MEMBER = "sub.txt"
UA_LABEL = "Independent Filings Research"
RELEASE_LABEL = "STAGE_A_RELEASE"
SCOPE_PATH = ("LOCAL/261129-frosty-jasmine/"
              "data/early-milestone-feasibility/ARCHIVE-PILOT-SCOPE-v2.md")
SPEC_FILENAME = "STAGE-A-SPEC-v2.md"
BANDS = ((2800, 2829), (2840, 2899), (3330, 3399), (3670, 3679))
PER_BAND = 2
SALT = "archive-milestone-v1"   # fixed by scope (unchanged in scope v2)
# Documented SUB layout (FSDS technical documentation, section 5.1 / Figure 2); header row is lowercase.
SUB_COLUMNS = ("adsh", "cik", "name", "sic", "countryba", "stprba", "cityba", "zipba", "bas1", "bas2", "baph",
               "countryma", "stprma", "cityma", "zipma", "mas1", "mas2", "countryinc", "stprinc", "ein", "former",
               "changed", "afs", "wksi", "fye", "form", "period", "fy", "fp", "filed", "accepted", "prevrpt",
               "detail", "instance", "nciks", "aciks")
DENIAL_PATTERNS = re.compile(rb"undeclared automated tool|request rate threshold|access denied|"
                             rb"your request has been|captcha|automated access|unauthorized", re.I)
ZIP_CONTENT_TYPES = ("application/zip", "application/x-zip-compressed", "application/octet-stream")
ADSH_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
CIK_RE = re.compile(r"^\d{1,10}$")
SIC_RE = re.compile(r"^\d{4}$")
FILED_RE = re.compile(r"^\d{8}$")
ACCEPTED_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.(\d{1,6}))?$")
CONTACT_RE = re.compile(r"^[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,24}$")


class StageAStop(Exception):
    """Terminal stop.  `code` is a fixed classification written to the result."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail[:200]


# ----------------------------------------------------------------------------- gate checks (no network)
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_user_agent(ua: object) -> str:
    if not isinstance(ua, str) or len(ua) > 256 or any(ord(c) < 32 or ord(c) > 126 for c in ua):
        raise StageAStop("RELEASE_INVALID", "user agent must be printable ASCII")
    prefix = UA_LABEL + " "
    if not ua.startswith(prefix) or not CONTACT_RE.match(ua[len(prefix):]):
        raise StageAStop("RELEASE_INVALID", "user agent must be the fixed label followed by one contact address")
    return ua


def check_release(reviewed_release: object, runner_path: str, spec_path: str, scope_path: str) -> dict:
    if not isinstance(reviewed_release, dict) or reviewed_release.get("label") != RELEASE_LABEL:
        raise StageAStop("RELEASE_MISSING", "reviewed_release must be a dict with label STAGE_A_RELEASE")
    actual = {}
    for key, path in (("runner_sha256", runner_path), ("spec_sha256", spec_path), ("scope_sha256", scope_path)):
        try:
            actual[key] = sha256_file(path)
        except OSError as e:
            raise StageAStop("RELEASE_INVALID", f"cannot hash {key}: {type(e).__name__}") from e
        if reviewed_release.get(key) != actual[key]:
            raise StageAStop("RELEASE_HASH_MISMATCH", key)
    return actual


def prepare_out_dir(out_dir: str) -> None:
    if os.path.exists(out_dir):
        if not os.path.isdir(out_dir) or os.listdir(out_dir):
            raise StageAStop("OUT_DIR_NOT_EMPTY", "out_dir must be new or empty; nothing is overwritten")
    else:
        os.makedirs(out_dir)


# ----------------------------------------------------------------------------- transport
class Response:
    """Transport result.  body_started: a 200 archive body read began.  body_error: exception class name if the
    body read failed part-way (timeout, reset, short read).  truncated: the cap was reached or declared over."""

    def __init__(self, status: int, headers: dict, body: bytes, truncated: bool = False,
                 body_started: bool = False, body_error: str | None = None):
        self.status, self.headers, self.body, self.truncated = status, headers, body, truncated
        self.body_started, self.body_error = body_started, body_error


def https_get(path: str, user_agent: str) -> Response:
    """One GET on www.sec.gov via http.client: certificate + hostname verification, TLS >= 1.2, no proxy (the
    environment is not consulted), no cookie jar, redirects never followed, no credentials, identity encoding.

    Exceptions raised here happen BEFORE any body is read (connect, TLS handshake, request, status line) and may be
    retried by the caller.  Failures while reading a body are returned in Response.body_error, never raised, so an
    interrupted 200 archive body is recorded and never retried.  An over-cap Content-Length is not read at all."""
    ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    conn = http.client.HTTPSConnection(HOST, 443, timeout=TIMEOUT_S, context=ctx)
    try:
        conn.request("GET", path, headers={"User-Agent": user_agent, "Accept-Encoding": "identity",
                                           "Connection": "close"})
        r = conn.getresponse()
        hdr = {k.lower(): v for k, v in r.getheaders()
               if k.lower() in ("content-type", "content-length", "content-encoding", "retry-after")}
        is_archive = r.status == 200
        limit = MAX_COMPRESSED_BYTES if is_archive else MAX_ERROR_BODY_BYTES
        cl = hdr.get("content-length")
        declared = int(cl) if cl and cl.isdigit() else None
        if is_archive and declared is not None and declared > MAX_COMPRESSED_BYTES:
            return Response(r.status, hdr, b"", truncated=True)  # body deliberately not read
        chunks, total = [], 0
        try:
            while True:
                chunk = r.read(min(1 << 16, limit + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > limit:
                    return Response(r.status, hdr, b"".join(chunks)[:limit], truncated=True, body_started=is_archive)
        except (socket.timeout, TimeoutError, ConnectionError, ssl.SSLError, http.client.HTTPException, OSError) as e:
            return Response(r.status, hdr, b"".join(chunks), body_started=is_archive, body_error=type(e).__name__)
        body = b"".join(chunks)
        if is_archive and declared is not None and len(body) != declared:
            return Response(r.status, hdr, body, body_started=True, body_error="ShortBody")
        return Response(r.status, hdr, body, body_started=is_archive)
    finally:
        conn.close()


# ----------------------------------------------------------------------------- response classification
def retry_after_seconds(value, now: dt.datetime | None = None):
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
    now = now or dt.datetime.now(dt.timezone.utc)
    return max(0.0, (when - now).total_seconds())


def classify(resp: Response) -> str:
    """OK | TEMPORARY | a stop code.  Denial (including soft blocks served with 200) always stops.  A 200 whose
    body read began is never TEMPORARY: an interrupted or short body is BODY_INCOMPLETE (terminal)."""
    s, h, b = resp.status, resp.headers, resp.body
    is_zip = b.startswith(b"PK\x03\x04")
    if not is_zip and DENIAL_PATTERNS.search(b[:MAX_ERROR_BODY_BYTES]):
        return "DENIED"
    if s in (401, 403):
        return "DENIED"
    if 300 <= s < 400:
        return "REDIRECT_REFUSED"
    if s in (429, 500, 502, 503, 504):
        return "TEMPORARY"
    if s in (404, 410):
        return "ROUTE_UNAVAILABLE"
    if s != 200:
        return "HTTP_UNEXPECTED"
    if resp.body_error:
        return "BODY_INCOMPLETE"
    if (h.get("content-encoding") or "identity").strip().lower() != "identity":
        return "ENCODING_UNSUPPORTED"
    if resp.truncated:
        return "SCOPE_CAP_EXCEEDED"
    ctype = (h.get("content-type") or "").split(";")[0].strip().lower()
    if not is_zip:
        return "DENIED" if ctype.startswith("text/") else "PACKAGE_MALFORMED"
    if ctype and ctype not in ZIP_CONTENT_TYPES:
        return "PACKAGE_MALFORMED"
    return "OK"


# ----------------------------------------------------------------------------- package and SUB parsing
def read_sub_member(package: bytes) -> bytes:
    """Bounded in-memory read of exactly one root member named sub.txt; nothing is extracted to disk."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(package))
        infos = zf.infolist()
        exact = [i for i in infos if i.filename == MEMBER]
        lookalike = [i for i in infos if i.filename != MEMBER
                     and i.filename.replace("\\", "/").split("/")[-1].lower() == MEMBER]
        if len(exact) != 1 or lookalike:
            raise StageAStop("PACKAGE_MALFORMED", f"member count exact={len(exact)} lookalike={len(lookalike)}")
        info = exact[0]
        if info.flag_bits & 0x1:
            raise StageAStop("PACKAGE_MALFORMED", "encrypted member")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise StageAStop("PACKAGE_MALFORMED", "unsupported compression")
        if info.file_size > MAX_SUB_BYTES:
            raise StageAStop("SCOPE_CAP_EXCEEDED", "declared SUB size over cap")
        out, total = [], 0
        with zf.open(info) as f:  # zipfile verifies CRC when the member is read to its end
            while True:
                chunk = f.read(1 << 16)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_SUB_BYTES:
                    raise StageAStop("SCOPE_CAP_EXCEEDED", "SUB bytes over cap")
                out.append(chunk)
        return b"".join(out)
    except StageAStop:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, OSError, RuntimeError, NotImplementedError,
            ValueError) as e:
        raise StageAStop("PACKAGE_MALFORMED", type(e).__name__) from e


def _valid_date(s: str):
    try:
        return dt.datetime.strptime(s, "%Y%m%d").date()
    except ValueError:
        return None


def parse_accepted(s: str):
    """Return (datetime with full fractional precision, had_fraction) or (None, None).  The fraction is kept
    (right-padded to microseconds), never truncated, so ranking and the snapshot comparison use it."""
    m = ACCEPTED_RE.match(s)
    if not m:
        return None, None
    try:
        base = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None, None
    frac = m.group(2)
    if frac:
        base = base.replace(microsecond=int(frac.ljust(6, "0")))
    return base, frac is not None


def band_of(sic: int):
    for lo, hi in BANDS:
        if lo <= sic <= hi:
            return (lo, hi)
    return None


def rank_key(year: int, band: tuple, cik10: str) -> str:
    return hashlib.sha256(f"{SALT}|{year:04d}|{band[0]}-{band[1]}|{cik10}".encode("utf-8")).hexdigest()


COVERAGE_KEYS = ("data_rows", "crlf_lines", "rows_wrong_field_count", "rows_bad_adsh", "rows_bad_cik",
                 "duplicate_adsh_rows", "rows_form_10k", "rows_form_10q", "rows_other_form",
                 "original_rows_bad_filed", "original_rows_filed_outside_q1", "original_rows_bad_accepted",
                 "original_rows_accepted_fractional_suffix", "original_rows_accepted_at_or_after_snapshot",
                 "eligible_original_rows", "distinct_ciks", "ciks_latest_sic_missing_or_malformed",
                 "ciks_outside_bands")


def select_frame(sub_bytes: bytes, year: int) -> dict:
    """Parse SUB in memory and draw up to two CIKs per SIC band.  Returns identifiers and coverage counts only;
    names, addresses and all other SUB fields are never output.  `prevrpt` (a later-amendment flag) is unused.
    Snapshot is end-exclusive: accepted < YYYY-04-01 00:00:00 (ET as recorded by EDGAR)."""
    try:
        text = sub_bytes.decode("utf-8")
    except UnicodeDecodeError as e:
        raise StageAStop("SCHEMA_MISMATCH", "SUB is not valid UTF-8") from e
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise StageAStop("SCHEMA_MISMATCH", "empty SUB")
    cov = {k: 0 for k in COVERAGE_KEYS}
    header = lines[0].rstrip("\r").split("\t")
    if tuple(header) != SUB_COLUMNS:
        raise StageAStop("SCHEMA_MISMATCH", f"header has {len(header)} fields; documented layout not matched")
    idx = {c: i for i, c in enumerate(SUB_COLUMNS)}
    q_start, q_end = dt.date(year, 1, 1), dt.date(year, 3, 31)
    snapshot_exclusive = dt.datetime(year, 4, 1, 0, 0, 0)
    rows, adsh_count = [], {}
    for raw in lines[1:]:
        cov["data_rows"] += 1
        if raw.endswith("\r"):
            cov["crlf_lines"] += 1
            raw = raw[:-1]
        f = raw.split("\t")
        if len(f) != len(SUB_COLUMNS):
            cov["rows_wrong_field_count"] += 1
            continue
        adsh, cik = f[idx["adsh"]], f[idx["cik"]]
        if not ADSH_RE.match(adsh):
            cov["rows_bad_adsh"] += 1
            continue
        if not CIK_RE.match(cik):
            cov["rows_bad_cik"] += 1
            continue
        adsh_count[adsh] = adsh_count.get(adsh, 0) + 1
        rows.append((adsh, cik.zfill(10), f[idx["form"]], f[idx["filed"]], f[idx["accepted"]], f[idx["sic"]]))
    dup = {a for a, n in adsh_count.items() if n > 1}
    latest = {}
    for adsh, cik10, form, filed, accepted, sic in rows:
        if adsh in dup:
            cov["duplicate_adsh_rows"] += 1
            continue
        if form == "10-K":
            cov["rows_form_10k"] += 1
        elif form == "10-Q":
            cov["rows_form_10q"] += 1
        else:
            cov["rows_other_form"] += 1
            continue
        fd = _valid_date(filed) if FILED_RE.match(filed) else None
        if fd is None:
            cov["original_rows_bad_filed"] += 1
            continue
        if not (q_start <= fd <= q_end):
            cov["original_rows_filed_outside_q1"] += 1
            continue
        acc, frac = parse_accepted(accepted)
        if acc is None:
            cov["original_rows_bad_accepted"] += 1
            continue
        if frac:
            cov["original_rows_accepted_fractional_suffix"] += 1
        if acc >= snapshot_exclusive:
            cov["original_rows_accepted_at_or_after_snapshot"] += 1
            continue
        cov["eligible_original_rows"] += 1
        key = (fd, acc, adsh)  # full-precision acceptance; accession breaks exact ties
        cur = latest.get(cik10)
        if cur is None or key > cur[0]:
            latest[cik10] = (key, form, filed, accepted, sic)
    cov["distinct_ciks"] = len(latest)
    members_by_band = {b: [] for b in BANDS}
    for cik10, (key, form, filed, accepted_raw, sic) in latest.items():
        if not SIC_RE.match(sic or ""):
            cov["ciks_latest_sic_missing_or_malformed"] += 1
            continue
        b = band_of(int(sic))
        if b is None:
            cov["ciks_outside_bands"] += 1
            continue
        members_by_band[b].append({"cik": cik10, "accession": key[2], "form": form, "filed": filed,
                                   "accepted_et": accepted_raw, "sic": sic, "rank_sha256": rank_key(year, b, cik10)})
    bands_out = []
    for b in BANDS:
        members = sorted(members_by_band[b], key=lambda m: (m["rank_sha256"], m["cik"]))
        bands_out.append({"band": f"{b[0]}-{b[1]}", "denominator_ciks": len(members),
                          "selected": members[:PER_BAND], "unfilled_slots": max(0, PER_BAND - len(members))})
    return {"year": year, "coverage": cov, "bands": bands_out}


# ----------------------------------------------------------------------------- orchestration
def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def run_stage_a(*, approved_user_agent: str, reviewed_release: dict, out_dir: str,
                _transport=None, _sleep=time.sleep, _monotonic=time.monotonic,
                _runner_path=None, _spec_path=None, _scope_path=None) -> dict:
    """Run Stage A v2.  Underscore parameters exist only for offline fixture tests; production callers omit them.
    Gate failures (user agent, release hashes, out_dir) raise StageAStop before any network or file output.
    Every later stop is recorded in stage-a-result.json with run_status STOPPED and a fixed stop_code."""
    runner_path = _runner_path or os.path.abspath(__file__)
    spec_path = _spec_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), SPEC_FILENAME)
    scope_path = _scope_path or SCOPE_PATH
    transport = _transport or https_get

    ua = validate_user_agent(approved_user_agent)
    gate = check_release(reviewed_release, runner_path, spec_path, scope_path)
    prepare_out_dir(out_dir)

    counts = {"planned_gets": 0, "retries": 0, "archive_body_reads": 0}
    result = {"runner_version": RUNNER_VERSION, "run_status": None, "stop_code": None, "stop_detail": "",
              "gate": gate, "requests": counts, "packages": []}
    ledger_path = os.path.join(out_dir, "stage-a-ledger.jsonl")
    last_start = [None]

    def ledger(entry: dict):
        with open(ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def attempt(year: int, path: str, kind: str):
        if last_start[0] is not None:
            wait = MIN_START_INTERVAL_S - (_monotonic() - last_start[0])
            if wait > 0:
                _sleep(wait)
        last_start[0] = _monotonic()
        try:
            return transport(path, ua)
        except ssl.SSLError as e:  # includes certificate verification failure: never retried
            ledger({"utc": _utc(), "year": year, "route": path, "kind": kind, "outcome": "TLS_ERROR",
                    "error": type(e).__name__})
            raise StageAStop("TLS_ERROR", type(e).__name__) from e
        except (socket.timeout, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
            # raised only before any body was read (see https_get) -> eligible for a capped retry
            ledger({"utc": _utc(), "year": year, "route": path, "kind": kind, "outcome": "TEMPORARY",
                    "error": type(e).__name__})
            return None

    try:
        for year, path in PACKAGES:
            if counts["planned_gets"] >= MAX_PLANNED_GETS:
                raise StageAStop("REQUEST_CAP", "planned GET cap reached")
            counts["planned_gets"] += 1
            kind = "planned"
            while True:
                resp = attempt(year, path, kind)
                if resp is not None and resp.body_started:
                    counts["archive_body_reads"] += 1
                outcome = "TEMPORARY" if resp is None else classify(resp)
                if resp is not None and resp.body_started and outcome == "TEMPORARY":
                    outcome = "BODY_INCOMPLETE"  # defensive: a begun 200 archive body is never retried
                if resp is not None:
                    entry = {"utc": _utc(), "year": year, "route": path, "kind": kind, "status": resp.status,
                             "outcome": outcome, "bytes": len(resp.body), "body_started": resp.body_started,
                             "sha256": hashlib.sha256(resp.body).hexdigest() if outcome == "OK" else None}
                    if resp.body_error:
                        entry["body_error"] = resp.body_error
                    ledger(entry)
                if counts["archive_body_reads"] > MAX_ARCHIVE_BODY_READS:
                    raise StageAStop("BODY_READ_CAP", "archive body read cap exceeded")
                if outcome != "TEMPORARY":
                    break
                if counts["retries"] >= MAX_TOTAL_RETRIES:
                    raise StageAStop("RETRY_CAP", f"temporary failure on {year} after retry cap")
                ra = retry_after_seconds(resp.headers.get("retry-after")) if resp is not None else None
                if ra is not None and ra > MAX_RETRY_AFTER_S:
                    raise StageAStop("TEMPORARY_UNAVAILABLE", f"Retry-After {int(ra)}s exceeds bound")
                _sleep(max(RETRY_WAITS_S[counts["retries"]], ra or 0))
                counts["retries"] += 1
                kind = "retry"
            if outcome != "OK":
                raise StageAStop(outcome, f"package {year}")
            sub = read_sub_member(resp.body)
            frame = select_frame(sub, year)
            frame["package"] = {"url": f"https://{HOST}{path}", "zip_bytes": len(resp.body),
                                "zip_sha256": hashlib.sha256(resp.body).hexdigest(), "member": MEMBER,
                                "member_bytes": len(sub), "member_sha256": hashlib.sha256(sub).hexdigest()}
            result["packages"].append(frame)
            del sub, resp
        result["run_status"] = "COMPLETE"
    except StageAStop as e:
        result["run_status"] = "STOPPED"
        result["stop_code"], result["stop_detail"] = e.code, e.detail
    result["completed_years"] = [p["year"] for p in result["packages"]]
    result["blocks_selected"] = sum(len(b["selected"]) for p in result["packages"] for b in p["bands"])
    with open(os.path.join(out_dir, "stage-a-result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
    return result


if __name__ == "__main__":
    # Offline description only.  Live use is in-process via run_stage_a(); there is no CLI contact input.
    print(json.dumps({"runner_version": RUNNER_VERSION, "host": HOST, "packages": [p for _, p in PACKAGES],
                      "max_compressed_bytes": MAX_COMPRESSED_BYTES, "max_sub_bytes": MAX_SUB_BYTES,
                      "max_planned_gets": MAX_PLANNED_GETS, "max_total_retries": MAX_TOTAL_RETRIES,
                      "max_archive_body_reads": MAX_ARCHIVE_BODY_READS}, indent=1))
