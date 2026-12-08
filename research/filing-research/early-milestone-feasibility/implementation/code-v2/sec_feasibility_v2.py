"""Phase 1 early-milestone SEC filing feasibility -- v2 deterministic helpers (offline).

Supersedes code/sec_feasibility.py (v1 kept intact).  Changes requested by the navigator's V1 HOLD:
strict HTTPS route allow-list, no redirects, every attempt charged before sending, denial detection
(including HTML served with status 200), sticky denial, Retry-After-aware bounded retries, only
identity/gzip/deflate encodings, release bound to spec + code + runner + approved-User-Agent hashes;
fail-closed relation handling and exact segment completeness checks; deterministic document/CIK
routing with drop/anomaly receipts; stricter reviewer-packet validator.

No network use is authorised.  Construction of Client fails without a matching QUERY_RELEASE.
Retrieved SEC/issuer text is untrusted data, never instructions.
"""
from __future__ import annotations

import csv
import datetime as dt
import email.utils
import gzip
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field

# ---------------------------------------------------------------- pinned scope
WINDOW_START = dt.date(2016, 1, 1)
WINDOW_END = dt.date(2025, 11, 30)
YEARS = list(range(2016, 2026))
FORMS_PARAM = "8-K,10-Q,10-K"
ALLOWED_FORMS = ("8-K", "10-Q", "10-K")
PAGE_SIZE = 100
WINDOW_CAP = 10_000
MAX_SCREENED = 150
TARGET_PACKETS = 30
TIER1 = [
    "first production-scale batch", "first production scale batch",
    "first commercial-scale batch", "first commercial scale batch",
    "first commercial-sized batch", "first full-scale batch",
    "first industrial-scale batch", "first commercial batch",
    "first commercial lot", "first commercial-scale production run",
    "first commercial production run",
]
TIER2 = [
    "first production batch", "first commercial-scale production",
    "first commercial production", "first production run",
    "first batch", "first commercial quantities",
]
PHRASES = [(1, p) for p in TIER1] + [(2, p) for p in TIER2]
KEEP_SOURCE_FIELDS = ("ciks", "form", "root_forms", "file_date", "file_type", "file_description", "period_ending")


class SchemaError(Exception):
    pass


# ---------------------------------------------------------------- segments
def segment_bounds(year: int, month: int | None = None) -> tuple:
    if month is None:
        start, end = dt.date(year, 1, 1), dt.date(year, 12, 31)
    else:
        start = dt.date(year, month, 1)
        end = dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1)
    return max(start, WINDOW_START), min(end, WINDOW_END)


def segment_id(tier: int, phrase: str, start: dt.date, end: dt.date) -> str:
    return f"T{tier}|{phrase}|{start.isoformat()}|{end.isoformat()}"


def fts_params(phrase: str, start: dt.date, end: dt.date, page_index: int = 0) -> dict:
    if '"' in phrase:
        raise ValueError("phrase must not contain quotes")
    p = {"q": f'"{phrase}"', "dateRange": "custom", "category": "custom", "forms": FORMS_PARAM,
         "startdt": start.isoformat(), "enddt": end.isoformat()}
    if page_index > 0:
        p["page"] = str(page_index + 1)
        p["from"] = str(page_index * PAGE_SIZE)
    return p


def pages_needed(total: int) -> int:
    return max(1, math.ceil(total / PAGE_SIZE))


def needs_split(total: int, relation: str) -> bool:
    """Only an explicit 'eq' below the window cap counts as an exact total.  Missing/invalid -> split."""
    return relation != "eq" or total >= WINDOW_CAP


# ---------------------------------------------------------------- normalised rows
def parse_fts(resp: dict) -> tuple:
    """Backend JSON (route R1, NOT released) -> (total, relation, rows).  relation is 'eq', 'gte',
    'missing' or 'invalid'; only 'eq' is ever treated as exact."""
    if not isinstance(resp, dict):
        raise SchemaError("response not an object")
    for k in ("error", "errorType", "errorMessage"):
        if resp.get(k):
            raise SchemaError(f"backend error {k}")
    try:
        tot = resp["hits"]["total"]
        total = int(tot["value"])
        raw = resp["hits"]["hits"]
    except (KeyError, TypeError, ValueError) as e:
        raise SchemaError(f"missing hits fields: {e}") from e
    rel = tot.get("relation") if isinstance(tot, dict) else None
    relation = "missing" if rel is None else (rel if rel in ("eq", "gte") else "invalid")
    rows = []
    for i, h in enumerate(raw):
        _id = h.get("_id", "") if isinstance(h, dict) else ""
        if ":" not in _id:
            raise SchemaError("bad _id")
        adsh, fname = _id.split(":", 1)
        src = h.get("_source") or {}
        row = {k: src.get(k) for k in KEEP_SOURCE_FIELDS}
        row.update(adsh=adsh, file_name=fname, row_index=i, source_route="fts_json")
        rows.append(normalise_row(row))
    return total, relation, rows


ADSH_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")


def normalise_row(row: dict) -> dict:
    """Validate one result row from either route.  UI-table rows must already carry adsh/file_name
    taken from the row's archive link; rows without them are rejected (identity unverifiable)."""
    adsh, fname = row.get("adsh"), row.get("file_name")
    if not adsh or not ADSH_RE.match(adsh):
        raise SchemaError("row lacks verifiable accession")
    if not fname or not FILE_RE.match(fname):
        raise SchemaError("row lacks verifiable file name")
    try:
        ciks = [str(int(c)).zfill(10) for c in (row.get("ciks") or [])]
    except (TypeError, ValueError) as e:
        raise SchemaError("row has non-numeric CIK") from e
    if not ciks:
        raise SchemaError("row lacks CIK")
    fd = str(row.get("file_date") or "")[:10]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", fd):
        raise SchemaError("row lacks file date")
    if not row.get("form"):
        raise SchemaError("row lacks form")
    out = dict(row)
    out.update(adsh=adsh, file_name=fname, ciks=ciks, file_date=fd, form=str(row["form"]).strip(),
               file_type=(row.get("file_type") or "").strip())
    return out


# ---------------------------------------------------------------- segment completeness
def verify_segment(seg: dict, pages: list) -> dict:
    """seg = {tier, phrase, start, end}; pages = [{page_index, request:{q,forms,startdt,enddt},
    total, relation, rows}].  COMPLETE only if every check passes; duplicates are never silently merged."""
    reasons = []
    if not pages:
        return {"status": "INCOMPLETE", "reasons": ["no pages"]}
    want = {"q": f'"{seg["phrase"]}"', "forms": FORMS_PARAM, "startdt": seg["start"], "enddt": seg["end"]}
    for p in pages:
        req = p.get("request") or {}
        for k, v in want.items():
            if req.get(k) != v:
                reasons.append(f"page {p.get('page_index')}: {k} mismatch")
    totals = {p.get("total") for p in pages}
    rels = {p.get("relation") for p in pages}
    if len(totals) != 1:
        reasons.append("totals differ across pages")
    total = pages[0].get("total")
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        return {"status": "INCOMPLETE", "reasons": reasons + ["invalid total"]}
    if rels != {"eq"}:
        reasons.append(f"relation not exact: {sorted(map(str, rels))}")
    if total >= WINDOW_CAP:
        reasons.append("total at window cap")
    n = pages_needed(total)
    idx = sorted(p.get("page_index") for p in pages if isinstance(p.get("page_index"), int))
    if idx != list(range(n)) or len(idx) != len(pages):
        reasons.append(f"page indices {idx} != 0..{n - 1}")
    seen = set()
    for p in sorted(pages, key=lambda x: x.get("page_index") if isinstance(x.get("page_index"), int) else -1):
        rows = p.get("rows") or []
        k = p.get("page_index")
        expected = 0 if total == 0 else (PAGE_SIZE if (isinstance(k, int) and k < n - 1) else total - PAGE_SIZE * (n - 1))
        if len(rows) != expected:
            reasons.append(f"page {k}: {len(rows)} rows, expected {expected}")
        for r in rows:
            rid = f"{r['adsh']}:{r['file_name']}"
            if rid in seen:
                reasons.append(f"duplicate row identity {rid}")
            seen.add(rid)
            if not (seg["start"] <= r["file_date"] <= seg["end"]):
                reasons.append(f"row {rid} file_date {r['file_date']} outside segment")
    if len(seen) != total:
        reasons.append(f"distinct rows {len(seen)} != total {total}")
    return {"status": "COMPLETE" if not reasons else "INCOMPLETE", "reasons": reasons,
            "distinct_rows": len(seen), "total": total, "pages": len(pages)}


# ---------------------------------------------------------------- dedup, routing, receipts
@dataclass
class Accession:
    adsh: str
    form: str
    file_date: str
    tier: int
    routing_cik: str
    all_ciks: list
    phrases: set = field(default_factory=set)
    docs: set = field(default_factory=set)
    anomalies: list = field(default_factory=list)

    @property
    def year(self) -> int:
        return int(self.file_date[:4])


def build_accessions(tagged_rows: list) -> tuple:
    """tagged_rows: (tier, phrase, segment_id, row).  Returns (accessions, drop_receipts, anomaly_receipts).
    Routing CIK = ciks[0] of the accession's row with the smallest file_name (the UI links via ciks[0]);
    differing ciks[0]/form/date across rows yields an anomaly receipt, never a silent change."""
    groups: dict = {}
    drops, anomalies = [], []
    for tier, phrase, seg, r in tagged_rows:
        base = {"adsh": r["adsh"], "file_name": r["file_name"], "form": r["form"], "file_date": r["file_date"],
                "tier": tier, "phrase": phrase, "segment": seg}
        if not (WINDOW_START.isoformat() <= r["file_date"] <= WINDOW_END.isoformat()):
            drops.append({**base, "reason": "HIT_OUT_OF_WINDOW"})
            continue
        if r["form"] not in ALLOWED_FORMS:
            drops.append({**base, "reason": "FORM_OUT_OF_SCOPE"})
            continue
        groups.setdefault(r["adsh"], []).append((tier, phrase, seg, r))
    acc = {}
    for adsh, items in groups.items():
        items.sort(key=lambda t: (t[3]["file_name"], t[0], t[1]))
        first = items[0][3]
        a = Accession(adsh, first["form"], first["file_date"], min(t[0] for t in items), first["ciks"][0], [])
        for tier, phrase, seg, r in items:
            a.phrases.add((tier, phrase))
            a.docs.add((r["file_name"], r["file_type"]))
            for c in r["ciks"]:
                if c not in a.all_ciks:
                    a.all_ciks.append(c)
            ref = {"form": a.form, "file_date": a.file_date, "ciks[0]": a.routing_cik}
            for fld, val in (("form", r["form"]), ("file_date", r["file_date"]), ("ciks[0]", r["ciks"][0])):
                if val != ref[fld]:
                    note = {"adsh": adsh, "field": fld, "kept": ref[fld], "seen": val, "file_name": r["file_name"], "segment": seg}
                    a.anomalies.append(note)
                    anomalies.append(note)
        acc[adsh] = a
    return acc, drops, anomalies


def sort_key(a: Accession):
    return (a.file_date, int(a.routing_cik), a.adsh)


def round_robin_queue(acc: dict, complete_years: dict) -> list:
    out = []
    for tier in (1, 2):
        queues = {y: sorted([a for a in acc.values() if a.tier == tier and a.year == y], key=sort_key)
                  for y in YEARS if y in complete_years.get(tier, set())}
        while any(queues.values()):
            for y in YEARS:
                q = queues.get(y)
                if q:
                    out.append(q.pop(0))
    return out


def archive_url(cik: str, adsh: str, file_name: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{file_name}"


# ---------------------------------------------------------------- Eastern clock
def _nth_sunday(year: int, month: int, n: int) -> dt.date:
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(6 - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def et_offset_hours(local: dt.datetime) -> int:
    start = dt.datetime.combine(_nth_sunday(local.year, 3, 2), dt.time(2))
    end = dt.datetime.combine(_nth_sunday(local.year, 11, 1), dt.time(2))
    return -4 if start <= local < end else -5


def decision_cutoff(filing_date: str, acceptance_et: str | None) -> dict:
    """Day-level conservative proxy: 23:59:59 ET on D = max(filing date, acceptance date ET).
    Not proof of the dissemination instant."""
    fd = dt.date.fromisoformat(filing_date[:10])
    if acceptance_et is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", acceptance_et):
        raise SchemaError("acceptance_et must be 'YYYY-MM-DD HH:MM:SS' or None")
    ad = dt.date.fromisoformat(acceptance_et[:10]) if acceptance_et else None
    d = max(fd, ad) if ad else fd
    local = dt.datetime.combine(d, dt.time(23, 59, 59))
    aware = local.replace(tzinfo=dt.timezone(dt.timedelta(hours=et_offset_hours(local))))
    return {"cutoff_date_et": d.isoformat(), "cutoff_et": aware.isoformat(),
            "cutoff_utc": aware.astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            "basis": "end_of_ET_day(max(filing_date, acceptance_date_ET))" if ad else "end_of_ET_day(filing_date); acceptance unknown",
            "precision": "day", "acceptance_et": acceptance_et}


def then_known(filing_date: str, acceptance: str | None, cutoff_date_et: str) -> bool:
    if filing_date[:10] > cutoff_date_et:
        return False
    if acceptance:
        return acceptance[:10] <= cutoff_date_et
    return filing_date[:10] < cutoff_date_et


def parse_index_page(html: str) -> dict:
    def grab(label):
        m = re.search(r'<div class="infoHead">\s*' + label + r'\s*</div>\s*<div class="info">\s*([^<]+?)\s*</div>', html, re.I)
        return m.group(1).strip() if m else None
    out = {"filing_date": grab("Filing Date"), "accepted_et": grab("Accepted")}
    if not out["filing_date"] or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", out["filing_date"]):
        raise SchemaError("index page lacks Filing Date")
    if out["accepted_et"] and not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", out["accepted_et"]):
        out["accepted_et"] = None
    return out


# ---------------------------------------------------------------- submissions as-of filter
SUBMISSION_COLS = ("accessionNumber", "filingDate", "acceptanceDateTime", "form", "primaryDocument")


def filter_submissions_block(block: dict, cutoff_date_et: str) -> list:
    missing = [c for c in SUBMISSION_COLS if c not in block]
    if missing:
        raise SchemaError(f"submissions block missing {missing}")
    n = len(block["accessionNumber"])
    if any(len(block[c]) != n for c in SUBMISSION_COLS):
        raise SchemaError("ragged submissions arrays")
    rows = [{c: block[c][i] for c in SUBMISSION_COLS} for i in range(n)]
    return [r for r in rows if then_known(r["filingDate"], r["acceptanceDateTime"] or None, cutoff_date_et)]


# ---------------------------------------------------------------- reviewer packets
FORBIDDEN_PACKET_KEYS = {"eligibility", "eligible", "collector_opinion", "screen_status", "reason_code", "outcome",
                         "follow_up", "price", "return", "control_group", "case_id", "tier", "query", "queries",
                         "phrase", "search_terms", "queue", "screening", "notes"}
CLOCK_STATUSES = {"filing_and_acceptance", "filing_date_only"}
UNRESOLVED_VOCAB = {"acceptance_time_unknown", "earliest_release_unproven", "claimed_release_differs_from_filing",
                    "listing_evidence_not_located", "listing_evidence_prior_10k_only", "lookback_budget_shortfall",
                    "filer_redacted_material", "financial_statements_not_located"}
# Re-anchoring to an earlier disclosure is recorded ONLY in the collector's contamination log: telling
# reviewers would reveal that a later disclosure exists (hindsight).
EVIDENCE_CATEGORIES = {"event_claim", "scale_and_completion", "product_stage_prior_commercial", "customer_commitment_payment",
                       "prior_schedule_delay", "listing_share_class", "cash", "debt", "funding_use_of_cash", "shares_issuance"}
MAX_STATEMENT_WORDS = 120
MAX_QUOTE_WORDS = 40
MAX_EVIDENCE = 24
PRICE_RE = re.compile(r"(\$\s?\d[\d,]*(\.\d+)?\s*(per|a)\s+share|\b(closing|trading|market|stock|share|offering|bid|ask)\s+price"
                      r"|\b52-week\b|\bper[- ]share\s+price)", re.I)
PROCESS_RE = re.compile(r"\b(tier\s?[12]|round-robin|screen(ed|ing)|collector|search phrase|query|full-text search|efts)\b", re.I)
ARCHIVE_URL_RE = re.compile(r"^https://www\.sec\.gov/Archives/edgar/data/(\d{1,10})/(\d{18})/([A-Za-z0-9][A-Za-z0-9._-]{0,119})$")


def _walk(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v, path
            yield from _walk(v, path + "/" + k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")


def _url_matches(url: str, cik, adsh: str, doc: str | None = None) -> bool:
    m = ARCHIVE_URL_RE.match(url or "")
    try:
        c = str(int(cik))
    except (TypeError, ValueError):
        return False
    return bool(m) and m.group(1) == c and m.group(2) == (adsh or "").replace("-", "") and (doc is None or m.group(3) == doc)


def validate_packet(p: dict, redact_tokens: list) -> list:
    """Violations list (empty == valid).  Any violation aborts the packet-set release."""
    errs = []
    for k, _v, path in _walk(p):
        if str(k).lower() in FORBIDDEN_PACKET_KEYS:
            errs.append(f"forbidden key {path}/{k}")
    a = p.get("anchor") or {}
    try:
        fd = dt.date.fromisoformat(str(a.get("filing_date", "")))
    except ValueError:
        return errs + ["anchor filing_date invalid"]
    if not (WINDOW_START <= fd <= WINDOW_END):
        errs.append("anchor outside discovery window")
    if a.get("form") not in ALLOWED_FORMS:
        errs.append("anchor form not 8-K/10-Q/10-K")
    if not _url_matches(a.get("url", ""), a.get("cik"), a.get("accession", ""), a.get("document")):
        errs.append("anchor url/cik/accession/document mismatch")
    try:
        expect = decision_cutoff(a["filing_date"], a.get("acceptance_et"))
    except (KeyError, SchemaError, ValueError) as e:
        return errs + [f"anchor clock invalid: {e}"]
    c = p.get("cutoff") or {}
    for k in ("cutoff_date_et", "cutoff_et", "cutoff_utc", "basis", "precision", "acceptance_et"):
        if c.get(k) != expect[k]:
            errs.append(f"cutoff {k} does not recompute")
    want_clock = "filing_and_acceptance" if a.get("acceptance_et") else "filing_date_only"
    if p.get("clock_status") != want_clock:
        errs.append("clock_status inconsistent")
    unresolved = p.get("unresolved") or []
    if want_clock == "filing_date_only" and "acceptance_time_unknown" not in unresolved:
        errs.append("filing_date_only clock must list acceptance_time_unknown")
    for u in unresolved:
        if u not in UNRESOLVED_VOCAB:
            errs.append(f"unresolved term not in vocabulary: {u}")
    cd = expect["cutoff_date_et"]
    ev = p.get("evidence") or []
    if not ev or len(ev) > MAX_EVIDENCE:
        errs.append(f"evidence count {len(ev)}")
    ids = {}
    for e in ev:
        eid = e.get("evidence_id")
        if not eid or eid in ids:
            errs.append(f"bad/duplicate evidence id {eid}")
        ids[eid] = e
        if e.get("category") not in EVIDENCE_CATEGORIES:
            errs.append(f"{eid}: bad category")
        if not _url_matches(e.get("url", ""), e.get("cik"), e.get("accession", ""), e.get("document")):
            errs.append(f"{eid}: url/cik/accession/document mismatch")
        if not then_known(str(e.get("filing_date", "9999-12-31")), e.get("acceptance_et"), cd):
            errs.append(f"{eid}: source not public by cutoff")
        if not re.fullmatch(r"[0-9a-f]{64}", str(e.get("doc_sha256", ""))):
            errs.append(f"{eid}: missing doc_sha256")
        if not e.get("locator"):
            errs.append(f"{eid}: missing locator")
        st, qt = str(e.get("statement", "")), str(e.get("quote", "") or "")
        if not st.strip():
            errs.append(f"{eid}: empty statement")
        if len(st.split()) > MAX_STATEMENT_WORDS:
            errs.append(f"{eid}: statement too long")
        if len(qt.split()) > MAX_QUOTE_WORDS:
            errs.append(f"{eid}: quote too long")
        for txt in (st, qt):
            if PRICE_RE.search(txt):
                errs.append(f"{eid}: share-price text present")
            if PROCESS_RE.search(txt):
                errs.append(f"{eid}: process detail present")
    if not any(e.get("accession") == a.get("accession") and e.get("category") == "event_claim" for e in ev):
        errs.append("anchor accession not cited as event_claim evidence")
    cr = a.get("claimed_release") or {}
    if cr.get("date") != "unknown":
        try:
            if dt.date.fromisoformat(str(cr.get("date"))) > dt.date.fromisoformat(cd):
                errs.append("claimed release after cutoff")
        except ValueError:
            errs.append("claimed_release.date must be ISO date or 'unknown'")
        if cr.get("evidence_id") not in ids:
            errs.append("claimed_release lacks evidence_id")
    for d in p.get("documents_examined") or []:
        if not then_known(str(d.get("filing_date", "9999-12-31")), d.get("acceptance_et"), cd):
            errs.append(f"examined document {d.get('accession')} not then-known")
    blob = json.dumps(p, ensure_ascii=False).lower()
    for t in redact_tokens:
        t = t.strip().lower()
        if len(t) >= 2 and re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", blob):
            errs.append(f"unredacted cue token ({len(t)} chars)")
    return errs


def packet_order(ids: list, spec_sha256: str) -> list:
    return sorted(ids, key=lambda c: hashlib.sha256((spec_sha256 + "|" + c).encode()).hexdigest())


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- scripted client (offline; release-bound)
ROUTE_PATTERNS = {
    "fts_backend": ("efts.sec.gov", re.compile(r"^/LATEST/search-index$"), True),
    "archive_doc": ("www.sec.gov", re.compile(r"^/Archives/edgar/data/\d{1,10}/\d{18}/[A-Za-z0-9][A-Za-z0-9._-]{0,119}$"), False),
    "submissions": ("data.sec.gov", re.compile(r"^/submissions/CIK\d{10}(-submissions-\d{3})?\.json$"), False),
}
DENIAL_PATTERNS = re.compile(rb"undeclared automated tool|request rate threshold exceeded|access denied|"
                             rb"your request has been (blocked|denied)|automated (tool|access)", re.I)
RETRY_STATUSES = {429, 500, 502, 503, 504}
RETRY_WAITS = (10, 30, 120)
MAX_RETRY_AFTER_S = 600
MAX_BODY_BYTES = 30 * 1024 * 1024
MIN_INTERVAL_S = 0.55
BUDGET = {"fts_discovery": 2600, "archive_screen": 700, "case_lookback": 1100, "control_lookback": 150, "retry_reserve": 250}
HARD_TOTAL = 4800
UA_RE = re.compile(r"^\S.*\s\S+@\S+\.\S+$")


class ReleaseError(Exception):
    pass


class BudgetExhausted(Exception):
    pass


class AccessBlocked(Exception):
    pass


def classify_url(url: str, released_routes: set) -> str:
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.username or u.password or u.port or u.fragment:
        raise AccessBlocked("only plain https URLs allowed")
    for name, (host, path_re, query_ok) in ROUTE_PATTERNS.items():
        if u.hostname == host and path_re.match(u.path):
            if u.query and not query_ok:
                raise AccessBlocked(f"query string not allowed on {name}")
            if name not in released_routes:
                raise AccessBlocked(f"route {name} not released")
            return name
    raise AccessBlocked("URL matches no allowed route")


def retry_after_seconds(value, now: dt.datetime | None = None):
    if not value:
        return None
    value = str(value).strip()
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    now = now or dt.datetime.now(dt.timezone.utc)
    return max(0.0, (when - now).total_seconds())


def decode_body(raw: bytes, encoding) -> bytes:
    enc = (encoding or "identity").strip().lower()
    if enc == "identity":
        return raw
    if enc == "gzip":
        return gzip.decompress(raw)
    if enc == "deflate":
        try:
            return zlib.decompress(raw)
        except zlib.error:
            return zlib.decompress(raw, -zlib.MAX_WBITS)
    raise AccessBlocked(f"unsupported content encoding {enc}")


def looks_denied(status: int, content_type: str, body: bytes, route: str) -> bool:
    if status == 403:
        return True
    if DENIAL_PATTERNS.search(body[:20000]):
        return True
    if status == 200 and route in ("fts_backend", "submissions") and "json" not in (content_type or "").lower():
        return True  # an HTML page where JSON is expected is treated as a denial/unexpected page
    return False


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused to {newurl[:80]}", headers, fp)


class Client:
    """Every attempt is charged before it is sent; redirects are refused; a denial is sticky (marker file)."""

    def __init__(self, spec_path: str, runner_path: str, release_path: str, workdir: str):
        try:
            with open(release_path, encoding="utf-8") as f:
                rel = json.load(f)
        except (OSError, ValueError) as e:
            raise ReleaseError("no QUERY_RELEASE file") from e
        if rel.get("release") != "QUERY_RELEASE":
            raise ReleaseError("not a QUERY_RELEASE")
        checks = {"spec_sha256": sha256_file(spec_path), "code_sha256": sha256_file(os.path.abspath(__file__)),
                  "runner_sha256": sha256_file(runner_path)}
        for k, v in checks.items():
            if rel.get(k) != v:
                raise ReleaseError(f"release {k} does not match")
        ua = os.environ.get("SEC_USER_AGENT", "")
        if not UA_RE.match(ua) or rel.get("user_agent_sha256") != hashlib.sha256(ua.encode()).hexdigest():
            raise ReleaseError("SEC_USER_AGENT missing or not the approved value")
        self.routes = set(rel.get("routes") or [])
        if not self.routes or not self.routes <= set(ROUTE_PATTERNS):
            raise ReleaseError("release must list known routes")
        self.ua = ua
        self.ledger = os.path.join(workdir, "request-ledger.csv")
        self.denial_marker = os.path.join(workdir, "DENIAL.json")
        if os.path.exists(self.denial_marker):
            raise AccessBlocked("sticky denial marker present; navigator must review")
        self.used = {k: 0 for k in BUDGET}
        self.total = 0
        self._last = 0.0
        if os.path.exists(self.ledger):
            with open(self.ledger, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    cat = row["category"] if row["attempt"] == "0" else "retry_reserve"
                    self.used[cat] = self.used.get(cat, 0) + 1
                    self.total += 1
        self._opener = urllib.request.build_opener(_NoRedirect())

    def _charge(self, category: str):
        if category not in BUDGET:
            raise BudgetExhausted(f"unknown bucket {category}")
        if self.total >= HARD_TOTAL or self.used[category] >= BUDGET[category]:
            raise BudgetExhausted(category)
        self.used[category] += 1
        self.total += 1

    def _deny(self, url: str, status, note: str):
        with open(self.denial_marker, "w", encoding="utf-8") as f:
            json.dump({"utc": dt.datetime.now(dt.timezone.utc).isoformat(), "url": url, "status": status, "note": note[:200]}, f)
        raise AccessBlocked(f"denied ({status}); sticky marker written")

    def get(self, url: str, category: str, sleep=time.sleep, opener=None) -> bytes:
        if os.path.exists(self.denial_marker):
            raise AccessBlocked("sticky denial marker present")
        route = classify_url(url, self.routes)
        host = urllib.parse.urlsplit(url).hostname
        opener = opener or self._opener
        for attempt in range(len(RETRY_WAITS) + 1):
            self._charge(category if attempt == 0 else "retry_reserve")  # charged BEFORE sending
            wait = MIN_INTERVAL_S - (time.monotonic() - self._last)
            if wait > 0:
                sleep(wait)
            self._last = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept-Encoding": "gzip, deflate", "Host": host})
            status, body, ctype, note, retry_after = -1, b"", "", "", None
            try:
                with opener.open(req, timeout=60) as r:
                    status, ctype = r.status, r.headers.get("Content-Type", "")
                    raw = r.read(MAX_BODY_BYTES + 1)
                    if len(raw) > MAX_BODY_BYTES:
                        raise AccessBlocked("response exceeds size bound")
                    body = decode_body(raw, r.headers.get("Content-Encoding"))
            except urllib.error.HTTPError as e:
                status, ctype = e.code, (e.headers.get("Content-Type", "") if e.headers else "")
                retry_after = retry_after_seconds(e.headers.get("Retry-After") if e.headers else None)
                body = e.read(20000) if e.fp else b""
                note = str(e.msg)[:120]
                e.close()
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                note = type(e).__name__
            self._log(url, category, attempt, status, body, note)
            if 300 <= status < 400:
                self._deny(url, status, "redirect refused: " + note)
            if looks_denied(status, ctype, body, route):
                self._deny(url, status, note or "denial page")
            if status == 200:
                return body
            if (status in RETRY_STATUSES or status == -1) and attempt < len(RETRY_WAITS):
                w = max(RETRY_WAITS[attempt], retry_after or 0)
                if w > MAX_RETRY_AFTER_S:
                    raise AccessBlocked(f"Retry-After {w}s exceeds bound; pause")
                sleep(w)
                continue
            raise AccessBlocked(f"status {status} after {attempt} retries; pause")
        raise AccessBlocked("retries exhausted; pause")

    def _log(self, url, category, attempt, status, body, note):
        new = not os.path.exists(self.ledger)
        with open(self.ledger, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["utc", "category", "attempt", "status", "bytes", "sha256", "url", "note"])
            w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(), category, attempt, status, len(body),
                        hashlib.sha256(body).hexdigest() if body else "", url, note.replace("\n", " ")[:120]])


if __name__ == "__main__":
    print(json.dumps({"phrases": len(PHRASES), "routes": sorted(ROUTE_PATTERNS), "budget": BUDGET, "hard_total": HARD_TOTAL}))
