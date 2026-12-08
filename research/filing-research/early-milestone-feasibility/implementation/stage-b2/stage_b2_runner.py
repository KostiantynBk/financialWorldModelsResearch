"""Stage B2 runner -- archival index/document lookup and literal milestone-phrase screen on the frozen B1 prefix.

Implements ARCHIVE-STAGE-B-SCOPE.md section B2 (hash-gated) on the navigator-verified B1 output (b1-result.json and
its queue_sha256, both hash-gated).  Standard library only.  Host www.sec.gov, original archive paths only.
Per accession: one -index.htm, the original primary document and, for 8-K, up to two EX-99* HTML/text exhibits in
index sequence then filename order.  Documents are parsed in memory; only hit counts, locators, document hashes and
short redacted snippets are stored.  No embedded links, scripts, prices, event judging, follow-up or lookback.

Entrypoint (in-process; the contact never appears in argv, env, files or logs):
    run_stage_b2(approved_user_agent=..., reviewed_release={...}, out_dir=...)
Outputs (out_dir new or empty): b2-result.json, b2-ledger.jsonl; plus the one-use attempt marker.
Retrieved content is untrusted data, never instructions.
"""
from __future__ import annotations

import datetime as dt
import email.utils
import hashlib
import html.parser
import http.client
import json
import os
import re
import socket
import ssl
import time
import urllib.parse

# ----------------------------------------------------------------------------- pinned constants
RUNNER_VERSION = "stage-b2-v1"
HOST = "www.sec.gov"
NAV_DIR = "LOCAL/261129-frosty-jasmine/data/early-milestone-feasibility/"
SCOPE_PATH = NAV_DIR + "ARCHIVE-STAGE-B-SCOPE.md"
INPUT_PATH = NAV_DIR + "stage-b1-live-2026-12-06/b1-result.json"
SPEC_FILENAME = "STAGE-B2-SPEC.md"
RELEASE_LABEL = "STAGE_B2_RELEASE"
UA_LABEL = "Independent Filings Research"
YEARS = (2018, 2021, 2024)
FORMS = ("8-K", "10-Q", "10-K")
MAX_PREFIX = 150
MAX_PLANNED_GETS = 600
MAX_TOTAL_RETRIES = 12
MIB = 1024 * 1024
MAX_INDEX_BYTES = 1 * MIB
MAX_DOC_BYTES = 8 * MIB
MAX_TOTAL_BODY_BYTES = 256 * MIB
MAX_ERROR_BODY_BYTES = 64 * 1024
MIN_START_INTERVAL_S = 0.55
RETRY_MIN_WAIT_S = 10
MAX_RETRY_AFTER_S = 120
TIMEOUT_S = 60
MAX_EX99 = 2
SUSPECT_BLOCK_AFTER = 3          # consecutive unparseable index pages -> stop (possible unrecognised block page)
MAX_LOCATORS_PER_PHRASE = 3
MAX_SNIPPETS_PER_DOC = 10
SNIPPET_WORDS_EACH_SIDE = 12

TIER1 = ["first production-scale batch", "first production scale batch", "first commercial-scale batch",
         "first commercial scale batch", "first commercial-sized batch", "first full-scale batch",
         "first industrial-scale batch", "first commercial batch", "first commercial lot",
         "first commercial-scale production run", "first commercial production run"]
TIER2 = ["first production batch", "first commercial-scale production", "first commercial production",
         "first production run", "first batch", "first commercial quantities"]
PHRASES = [(1, p) for p in TIER1] + [(2, p) for p in TIER2]

ARCHIVE_PATH_RE = re.compile(r"^/Archives/edgar/data/(\d{1,10})/(\d{18})/([A-Za-z0-9][A-Za-z0-9._-]{0,119})$")
ADSH_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
CIK10_RE = re.compile(r"^\d{10}$")
SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")
TEXT_EXT_RE = re.compile(r"\.(htm|html|txt)$", re.I)
EX99_RE = re.compile(r"^EX-99(\.[0-9A-Z]+)*$", re.I)
INDEX_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
INDEX_ACC_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
B1_ACC_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(?:\.\d{1,6})?Z$")
CONTACT_RE = re.compile(r"^[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,24}$")
# Only SEC's specific block-page phrases: generic words such as "unauthorized" occur in ordinary filings.
SOFT_BLOCK_RE = re.compile(rb"undeclared automated tool|request rate threshold exceeded", re.I)
DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
NORM_RE = re.compile("[" + re.escape(DASHES) + r"\s]+")


class StageBStop(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail[:200]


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
        raise StageBStop("RELEASE_MISSING", "reviewed_release must be a dict with label STAGE_B2_RELEASE")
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
    q = rel.get("queue_sha256")
    if not isinstance(q, str) or not re.fullmatch(r"[0-9a-f]{64}", q):
        raise StageBStop("RELEASE_INVALID", "queue_sha256 required")
    return actual


def queue_hash(queue: list) -> str:
    canon = json.dumps([[r["seq"], r["year"], r["cik"], r["accession"], r["in_b2_prefix"]] for r in queue],
                       separators=(",", ":")).encode()
    return hashlib.sha256(canon).hexdigest()


def load_prefix(path: str, expected_queue_sha: str) -> list:
    """Frozen B1 output -> validated prefix rows in seq order.  Any inconsistency stops before network."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        raise StageBStop("INPUT_INVALID", type(e).__name__) from e
    if d.get("run_status") != "COMPLETE" or d.get("queue_status") != "COMPLETE_RUN":
        raise StageBStop("INPUT_INVALID", "B1 output is not a complete run")
    queue = d.get("queue")
    if not isinstance(queue, list):
        raise StageBStop("INPUT_INVALID", "no queue")
    try:
        qh = queue_hash(queue)
        seqs = [r["seq"] for r in queue]
    except (KeyError, TypeError) as e:
        raise StageBStop("INPUT_INVALID", "queue rows malformed") from e
    if qh != d.get("queue_sha256") or qh != expected_queue_sha:
        raise StageBStop("INPUT_QUEUE_HASH_MISMATCH", "queue hash does not match B1 output and release")
    if seqs != list(range(1, len(queue) + 1)):
        raise StageBStop("INPUT_INVALID", "queue seq not 1..n")
    prefix = [r for r in queue if r["in_b2_prefix"] is True]
    if not prefix or len(prefix) > MAX_PREFIX or len({r["accession"] for r in prefix}) != len(prefix):
        raise StageBStop("INPUT_INVALID", "prefix empty, over cap or not distinct")
    for r in prefix:
        y = r.get("year")
        ok = (y in YEARS and isinstance(r.get("cik"), str) and CIK10_RE.match(r["cik"])
              and isinstance(r.get("accession"), str) and ADSH_RE.match(r["accession"]) and r.get("form") in FORMS
              and isinstance(r.get("filing_date"), str) and f"{y}-04-01" <= r["filing_date"] <= f"{y}-09-30"
              and (r.get("primary_document") is None or SAFE_FILE_RE.match(str(r["primary_document"]))))
        if not ok:
            raise StageBStop("INPUT_INVALID", f"prefix row {r.get('seq')} invalid")
    return prefix


# ----------------------------------------------------------------------------- transport
class Response:
    def __init__(self, status, headers, body, truncated=False, body_started=False, body_error=None):
        self.status, self.headers, self.body, self.truncated = status, headers, body, truncated
        self.body_started, self.body_error = body_started, body_error


def https_get(path: str, user_agent: str, limit: int) -> Response:
    """One GET on www.sec.gov: verified TLS >= 1.2, no proxy (env not consulted), no cookies, no redirects,
    identity encoding.  Raises only before a body is read; mid-body failures are returned in body_error and never
    retried.  An over-cap Content-Length is not read."""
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
        cap = limit if ok else MAX_ERROR_BODY_BYTES
        cl = hdr.get("content-length")
        declared = int(cl) if cl and cl.isdigit() else None
        if ok and declared is not None and declared > limit:
            return Response(r.status, hdr, b"", truncated=True)
        chunks, total = [], 0
        try:
            while True:
                chunk = r.read(min(1 << 16, cap + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > cap:
                    return Response(r.status, hdr, b"".join(chunks)[:cap], truncated=True, body_started=ok)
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
    s, h, b = resp.status, resp.headers, resp.body
    if SOFT_BLOCK_RE.search(b[:MAX_ERROR_BODY_BYTES]):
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
    if (h.get("content-encoding") or "identity").strip().lower() != "identity":
        return "ENCODING_UNSUPPORTED"
    return "OK"


# ----------------------------------------------------------------------------- index parsing
class _IndexParser(html.parser.HTMLParser):
    """Collects infoHead/info pairs, the form name and the 'Document Format Files' table (Seq, Description,
    Document link, Type, Size).  Nothing is executed or followed."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.info, self._head, self._cls, self._buf = {}, None, None, []
        self.form_name, self._in_form, self._form_buf = None, False, []
        self.rows, self._in_table, self._row, self._cell, self._href = [], False, None, None, None
        self._table_depth = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "div":
            cls = a.get("class")
            if cls in ("infoHead", "info"):
                self._cls, self._buf = cls, []
            if a.get("id") == "formName":
                self._in_form, self._form_buf = True, []
        elif tag == "table":
            if self._in_table:
                self._table_depth += 1
            elif (a.get("summary") or "").strip().lower() == "document format files":
                self._in_table, self._table_depth = True, 0
        elif self._in_table and tag == "tr":
            self._row = []
        elif self._in_table and tag in ("td", "th") and self._row is not None:
            self._cell, self._href = [], None
        elif self._in_table and tag == "a" and self._cell is not None and self._href is None:
            self._href = a.get("href")

    def handle_endtag(self, tag):
        if tag == "div":
            if self._cls:
                text = " ".join("".join(self._buf).split())
                if self._cls == "infoHead":
                    self._head = text
                elif self._head is not None:
                    self.info.setdefault(self._head, text)
                    self._head = None
                self._cls = None
            if self._in_form:
                self._in_form = False
                self.form_name = " ".join("".join(self._form_buf).split())
        elif self._in_table and tag in ("td", "th") and self._cell is not None:
            self._row.append((" ".join("".join(self._cell).split()), self._href))
            self._cell = None
        elif self._in_table and tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None
        elif tag == "table" and self._in_table:
            if self._table_depth:
                self._table_depth -= 1
            else:
                self._in_table = False

    def handle_data(self, data):
        if self._cls:
            self._buf.append(data)
        if self._in_form:
            self._form_buf.append(data)
        if self._cell is not None:
            self._cell.append(data)


def href_to_archive(href, nodash: str):
    """Normalise a document link (plain archive path or the '/ix?doc=' inline viewer) to (cik_in_link, filename)
    if it points into the SAME accession folder; else None."""
    if not href:
        return None
    u = urllib.parse.urlsplit(href)
    if (u.scheme or u.netloc) and not (u.scheme == "https" and u.netloc == HOST):
        return None
    path = u.path
    if path == "/ix":
        docs = urllib.parse.parse_qs(u.query).get("doc", [])
        if len(docs) != 1:
            return None
        path = docs[0]
    m = ARCHIVE_PATH_RE.match(path)
    if not m or m.group(2) != nodash:
        return None
    return m.group(1), m.group(3)


def parse_index(body: bytes, adsh: str) -> dict:
    """Returns {'form','filing_date','accepted_et','docs':[{seq,type,filename,link_cik}],'link_issues'}; raises
    ValueError if the expected index structure is absent."""
    p = _IndexParser()
    p.feed(body.decode("utf-8", errors="replace"))
    p.close()
    fd = p.info.get("Filing Date")
    if not fd or not INDEX_DATE_RE.match(fd):
        raise ValueError("no Filing Date")
    acc = p.info.get("Accepted")
    acc = acc if acc and INDEX_ACC_RE.match(acc) else None
    m = re.match(r"^Form\s+(\S+)", p.form_name or "")
    if not m:
        raise ValueError("no form name")
    if not p.rows:
        raise ValueError("no document table")
    nodash = adsh.replace("-", "")
    docs, link_issues = [], 0
    for row in p.rows:
        if len(row) < 4 or row[0][0].lower() == "seq":
            continue
        seq_txt, href, typ = row[0][0], row[2][1], row[3][0]
        target = href_to_archive(href, nodash)
        if target is None:
            if href:
                link_issues += 1
            continue
        try:
            seq = int(seq_txt)
        except ValueError:
            seq = 10 ** 6
        docs.append({"seq": seq, "type": typ.strip(), "filename": target[1], "link_cik": target[0]})
    return {"form": m.group(1), "filing_date": fd, "accepted_et": acc, "docs": docs, "link_issues": link_issues}


# ----------------------------------------------------------------------------- text and phrase screen
class _TextParser(html.parser.HTMLParser):
    SKIP = {"script", "style", "ix:header", "head"}
    BLOCK = {"p", "div", "br", "tr", "td", "th", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def document_text(body: bytes, filename: str) -> tuple:
    try:
        raw, enc = body.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        raw, enc = body.decode("latin-1"), "latin-1"
    if filename.lower().endswith(".txt") and "<html" not in raw[:2000].lower():
        return raw, enc
    p = _TextParser()
    p.feed(raw)
    p.close()
    return "".join(p.parts), enc


def normalize(text: str) -> str:
    """Lowercase; every run of hyphens/dashes/whitespace becomes one space (protocol rule)."""
    return NORM_RE.sub(" ", text.lower()).strip()


NORMALIZED_PHRASES = [(t, p, normalize(p)) for t, p in PHRASES]
_PRICE_CTX = {"share", "shares", "stock", "price", "prices", "priced", "trading", "traded", "closed", "closing",
              "market", "bid", "ask"}
_NUM_RE = re.compile(r"^\$?\d[\d,]*(\.\d+)?[.,;:)]*$")
_EMAIL_RE = re.compile(r"\S+@\S+")
_URL_RE = re.compile(r"(https?://|www\.)\S+")
_PHONE_RE = re.compile(r"\(?\b\d{3}\)? ?\d{3} \d{4}\b")


def redact_words(words: list) -> list:
    """Contact details always; dollar amounts or numbers following '$' when within six words of share/price/market
    context.  Technical process detail cannot be detected automatically -- snippets are kept short for review."""
    out = list(words)
    for i, w in enumerate(words):
        if _EMAIL_RE.search(w) or _URL_RE.search(w):
            out[i] = "[redacted-contact]"
            continue
        dollar = w.startswith("$") or (i > 0 and words[i - 1] == "$" and _NUM_RE.match(w))
        if dollar:
            ctx = {x.strip(".,;:()") for x in words[max(0, i - 6): i + 7]}
            if ctx & _PRICE_CTX:
                out[i] = "[redacted-price]"
    return _PHONE_RE.sub("[redacted-contact]", " ".join(out)).split(" ")


def screen(norm: str) -> list:
    """Literal, boundary-aware matches of the 17 normalised phrases (the hyphen and space variants of a phrase
    normalise identically).  Per phrase: count and up to three locators (offset in the normalised text), with at
    most ten short redacted snippets per document."""
    hits, snippets = [], 0
    for tier, phrase, nphrase in NORMALIZED_PHRASES:
        rx = re.compile(r"(?<![a-z0-9])" + re.escape(nphrase) + r"(?![a-z0-9])")
        offs = [m.start() for m in rx.finditer(norm)]
        if not offs:
            continue
        locs = []
        for o in offs[:MAX_LOCATORS_PER_PHRASE]:
            entry = {"offset": o}
            if snippets < MAX_SNIPPETS_PER_DOC:
                before = [w for w in norm[:o].split(" ") if w][-SNIPPET_WORDS_EACH_SIDE:]
                after = [w for w in norm[o + len(nphrase):].split(" ") if w][:SNIPPET_WORDS_EACH_SIDE]
                entry["snippet"] = " ".join(redact_words(before + nphrase.split(" ") + after))
                snippets += 1
            locs.append(entry)
        hits.append({"tier": tier, "phrase": phrase, "normalized": nphrase, "count": len(offs), "locators": locs})
    return hits


# ----------------------------------------------------------------------------- time checks
def _nth_sunday(year, month, n):
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(6 - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def utc_to_et(utc: dt.datetime) -> dt.datetime:
    start = dt.datetime.combine(_nth_sunday(utc.year, 3, 2), dt.time(7))
    end = dt.datetime.combine(_nth_sunday(utc.year, 11, 1), dt.time(6))
    return utc + dt.timedelta(hours=-4 if start <= utc < end else -5)


def acceptance_resolution(index_acc_et, b1_raw) -> str:
    """Compare the index 'Accepted' (ET, seconds) with B1's stamp read literally and as UTC->ET."""
    if not index_acc_et:
        return "index_acceptance_missing"
    m = B1_ACC_RE.match(b1_raw or "")
    if not m:
        return "b1_acceptance_unparseable"
    lit = dt.datetime.strptime(m.group(1) + " " + m.group(2), "%Y-%m-%d %H:%M:%S")
    idx = dt.datetime.strptime(index_acc_et, "%Y-%m-%d %H:%M:%S")
    if idx == lit:
        return "b1_literal_equals_index_et"
    if idx == utc_to_et(lit):
        return "b1_utc_converted_equals_index_et"
    return "mismatch"


# ----------------------------------------------------------------------------- orchestration
def _utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def run_stage_b2(*, approved_user_agent: str, reviewed_release: dict, out_dir: str,
                 _transport=None, _sleep=time.sleep, _monotonic=time.monotonic,
                 _runner_path=None, _spec_path=None, _scope_path=None, _input_path=None) -> dict:
    """Underscore parameters exist only for offline fixture tests; production callers omit them.  Gate failures
    raise StageBStop before any network access; later stops are written to b2-result.json as STOPPED."""
    here = os.path.dirname(os.path.abspath(__file__))
    paths = {"runner_sha256": _runner_path or os.path.abspath(__file__),
             "spec_sha256": _spec_path or os.path.join(here, SPEC_FILENAME),
             "scope_sha256": _scope_path or SCOPE_PATH,
             "input_sha256": _input_path or INPUT_PATH}
    transport = _transport or https_get

    ua = validate_user_agent(approved_user_agent)
    gate = check_release(reviewed_release, paths)
    prefix = load_prefix(paths["input_sha256"], reviewed_release["queue_sha256"])
    gate["queue_sha256"] = reviewed_release["queue_sha256"]
    if os.path.exists(out_dir) and (not os.path.isdir(out_dir) or os.listdir(out_dir)):
        raise StageBStop("OUT_DIR_NOT_EMPTY", "out_dir must be new or empty")
    try:
        mfd = os.open(reviewed_release["attempt_marker_path"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as e:
        raise StageBStop("ATTEMPT_MARKER_EXISTS", "one-use attempt marker already present") from e
    except OSError as e:
        raise StageBStop("RELEASE_INVALID", f"cannot create attempt marker: {type(e).__name__}") from e
    with os.fdopen(mfd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"runner_version": RUNNER_VERSION, "utc": _utc()}))
    os.makedirs(out_dir, exist_ok=True)

    ledger_path = os.path.join(out_dir, "b2-ledger.jsonl")
    req = {"planned_gets": 0, "retries": 0, "body_bytes_read": 0}
    last = [None]
    unparseable_run = [0]

    def ledger(e):
        with open(ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(e, sort_keys=True) + "\n")

    def fetch(path: str, kind: str, limit: int):
        """(body or None, status).  GAP_* statuses are recorded gaps; terminal problems raise StageBStop."""
        if not ARCHIVE_PATH_RE.match(path):
            raise StageBStop("ROUTE_INVALID", "path outside archive route")
        if req["planned_gets"] >= MAX_PLANNED_GETS:
            return None, "GAP_PLANNED_CAP"
        if req["body_bytes_read"] + limit > MAX_TOTAL_BODY_BYTES:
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
                resp = transport(path, ua, limit)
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
                return resp.body, "OK"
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

    def screen_doc(base: str, filename: str, role: str, rec: dict):
        d = {"role": role, "filename": filename}
        if not TEXT_EXT_RE.search(filename):
            d["status"], d["screened"] = "SKIPPED_NON_TEXT_FORMAT", False
            rec["documents"].append(d)
            return
        body, st = fetch(base + filename, role, MAX_DOC_BYTES)
        d["status"] = st
        if body is not None:
            d["bytes"], d["sha256"] = len(body), hashlib.sha256(body).hexdigest()
            text, enc = document_text(body, filename)
            norm = normalize(text)
            d["encoding"], d["normalized_chars"] = enc, len(norm)
            d["hits"] = screen(norm)
            d["screened"] = True
        else:
            d["screened"] = False
        rec["documents"].append(d)

    records = []
    result = {"runner_version": RUNNER_VERSION, "run_status": None, "stop_code": None, "stop_detail": "",
              "gate": gate, "requests": req, "accessions": records}
    try:
        for row in prefix:
            y, cik, adsh, form = row["year"], row["cik"], row["accession"], row["form"]
            base = f"/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/"
            rec = {"seq": row["seq"], "year": y, "cik": cik, "accession": adsh, "form": form,
                   "filing_date": row["filing_date"], "documents": [], "omissions": {}, "flags": []}
            records.append(rec)
            body, st = fetch(base + f"{adsh}-index.htm", "index", MAX_INDEX_BYTES)
            rec["index_status"] = st
            if body is None:
                rec["screenable"], rec["unscreenable_reason"] = False, f"index_{st.lower()}"
                continue
            try:
                idx = parse_index(body, adsh)
                unparseable_run[0] = 0
            except ValueError as e:
                unparseable_run[0] += 1
                rec["screenable"], rec["unscreenable_reason"] = False, "index_unparseable"
                rec["index_detail"] = str(e)[:40]
                if unparseable_run[0] >= SUSPECT_BLOCK_AFTER:
                    raise StageBStop("SUSPECTED_SOFT_BLOCK", "consecutive unparseable index pages")
                continue
            rec["index_filing_date"], rec["index_accepted_et"], rec["index_form"] = (
                idx["filing_date"], idx["accepted_et"], idx["form"])
            rec["acceptance_resolution"] = acceptance_resolution(idx["accepted_et"], row.get("acceptance_raw"))
            if idx["link_issues"]:
                rec["omissions"]["links_outside_accession_folder"] = idx["link_issues"]
            if idx["form"] != form:
                rec["screenable"], rec["unscreenable_reason"] = False, "parent_form_mismatch"
                continue
            if idx["filing_date"] != row["filing_date"]:
                rec["screenable"], rec["unscreenable_reason"] = False, "index_filing_date_mismatch"
                continue
            if idx["accepted_et"] is None:
                rec["flags"].append("acceptance_uncertain_index_has_no_accepted_time")
            elif not (f"{y}-04-01" <= idx["accepted_et"][:10] <= f"{y}-09-30"):
                rec["screenable"], rec["unscreenable_reason"] = False, "index_acceptance_outside_window"
                continue
            docs = idx["docs"]
            if any(dd["link_cik"].lstrip("0") != cik.lstrip("0") for dd in docs):
                rec["flags"].append("index_links_use_other_filer_cik")
            pdoc = row.get("primary_document")
            primary = [dd for dd in docs if pdoc and dd["filename"] == pdoc and dd["type"] == form]
            if not primary:
                primary = sorted([dd for dd in docs if dd["type"] == form], key=lambda dd: (dd["seq"], dd["filename"]))[:1]
                rec["flags"].append("primary_resolved_from_index_type" if primary else "primary_not_in_index")
            if not primary:
                rec["screenable"], rec["unscreenable_reason"] = False, "primary_not_in_index"
                continue
            screen_doc(base, primary[0]["filename"], "primary", rec)
            if form == "8-K":
                ex = sorted([dd for dd in docs if EX99_RE.match(dd["type"])], key=lambda dd: (dd["seq"], dd["filename"]))
                text_ex = [dd for dd in ex if TEXT_EXT_RE.search(dd["filename"])]
                if len(ex) != len(text_ex):
                    rec["omissions"]["ex99_non_text_format"] = len(ex) - len(text_ex)
                if len(text_ex) > MAX_EX99:
                    rec["omissions"]["ex99_over_cap"] = len(text_ex) - MAX_EX99
                rec["ex99_listed"] = len(ex)
                for dd in text_ex[:MAX_EX99]:
                    screen_doc(base, dd["filename"], "ex99", rec)
            rec["screenable"] = any(d.get("screened") for d in rec["documents"])
            if not rec["screenable"]:
                rec["unscreenable_reason"] = "no_document_screened"
            rec["documents_with_hits"] = sum(1 for d in rec["documents"] if d.get("hits"))
        result["run_status"] = "COMPLETE"
    except StageBStop as e:
        result["run_status"] = "STOPPED"
        result["stop_code"], result["stop_detail"] = e.code, e.detail
    done = {r["accession"] for r in records}
    result["accessions_not_attempted"] = [r["accession"] for r in prefix if r["accession"] not in done]

    phrase_totals = {p: {"tier": t, "documents": 0, "occurrences": 0} for t, p in PHRASES}
    by_cik, reasons = {}, {}
    for r in records:
        for d in r["documents"]:
            for h in d.get("hits", []):
                phrase_totals[h["phrase"]]["documents"] += 1
                phrase_totals[h["phrase"]]["occurrences"] += h["count"]
        if any(d.get("hits") for d in r["documents"]):
            by_cik.setdefault(r["cik"], []).append(r["accession"])
        if not r.get("screenable"):
            k = r.get("unscreenable_reason", "unknown")
            reasons[k] = reasons.get(k, 0) + 1
    result["summary"] = {
        "prefix_size": len(prefix), "accessions_attempted": len(records),
        "accessions_screenable": sum(1 for r in records if r.get("screenable")),
        "unscreenable_by_reason": reasons,
        "documents_screened": sum(1 for r in records for d in r["documents"] if d.get("screened")),
        "documents_not_screened": sum(1 for r in records for d in r["documents"] if not d.get("screened")),
        "accessions_with_any_clue": sum(1 for r in records if r.get("documents_with_hits")),
        "ciks_with_any_clue": len(by_cik),
        "phrase_totals": phrase_totals,
    }
    result["clue_accessions_by_cik"] = dict(sorted(by_cik.items()))
    result["interpretation_note"] = ("A phrase clue is a literal text match only; it does not establish a completed "
                                     "production-scale event, eligibility or commercial outcome. Zero clues is a "
                                     "coverage result for this bounded route, not a reason to broaden it.")
    with open(os.path.join(out_dir, "b2-result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
    return result


if __name__ == "__main__":
    print(json.dumps({"runner_version": RUNNER_VERSION, "host": HOST, "max_planned_gets": MAX_PLANNED_GETS,
                      "max_total_retries": MAX_TOTAL_RETRIES, "max_index_bytes": MAX_INDEX_BYTES,
                      "max_doc_bytes": MAX_DOC_BYTES, "max_total_body_bytes": MAX_TOTAL_BODY_BYTES,
                      "phrases": len(PHRASES)}, indent=1))
