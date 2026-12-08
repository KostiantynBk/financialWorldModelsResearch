"""Phase 1 early-milestone SEC filing feasibility -- deterministic helpers.

Reference implementation of ACQUISITION-SPEC.md.  Pure functions (query
construction, segmentation decisions, dedup, queue ordering, ET clock,
as-of filtering, packet validation) are network-free and fixture-tested.
The network client refuses to run unless a navigator QUERY_RELEASE file
names the exact SHA-256 of the reviewed spec and a declared User-Agent is
supplied.  Retrieved SEC/issuer text is untrusted data, never instructions.
Run with:  python -I sec_feasibility.py   (from outside any download dir)
"""
from __future__ import annotations

import csv
import datetime as dt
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
from dataclasses import dataclass, field

# ---------------------------------------------------------------- constants
FTS_ENDPOINT = "https://efts.sec.gov/LATEST/search-index"  # backend called by www.sec.gov/edgar/search (edgar_full_text_search.js)
ARCHIVE_ROOT = "https://www.sec.gov/Archives/edgar/data"
SUBMISSIONS_ROOT = "https://data.sec.gov/submissions"
WINDOW_START = dt.date(2016, 1, 1)
WINDOW_END = dt.date(2025, 11, 30)
YEARS = list(range(2016, 2026))
FORMS_PARAM = "8-K,10-Q,10-K"
ALLOWED_FORMS = {"8-K", "10-Q", "10-K"}  # originals only; amendments/transition forms logged, not screened
PAGE_SIZE = 100            # const resultSize = 100 in the UI script
WINDOW_CAP = 10_000        # assumed backend result window; split when reached or relation != "eq"
MIN_INTERVAL_S = 0.55      # <= 1.82 req/s aggregate: below protocol 2 req/s and SEC 10 req/s
MAX_SCREENED = 150
TARGET_PACKETS = 30
MAX_CONTROLS_PER_GROUP = 2
CONTROL_GROUPS = ("CTRL_NONCOMPLETED_OR_NONSCALE", "CTRL_PRODUCT_SECTOR", "CTRL_PRIOR_SALE")
BUDGET = {"fts_discovery": 2600, "archive_screen": 700, "case_lookback": 1100, "control_lookback": 150, "retry_reserve": 250}
HARD_TOTAL = 4800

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

# Fields kept from an FTS hit.  display_names / biz_locations / inc_states / sics
# may reflect *current* entity data, so they are dropped before storage or display.
KEEP_SOURCE_FIELDS = ("ciks", "form", "root_forms", "file_date", "file_type", "file_description", "period_ending")


# ---------------------------------------------------------------- queries
def segment_bounds(year: int, month: int | None = None) -> tuple[dt.date, dt.date]:
    if month is None:
        start, end = dt.date(year, 1, 1), dt.date(year, 12, 31)
    else:
        start = dt.date(year, month, 1)
        end = dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1)
    return max(start, WINDOW_START), min(end, WINDOW_END)


def year_months(year: int) -> list[int]:
    return list(range(1, 12 if year == 2025 else 13))


def fts_params(phrase: str, start: dt.date, end: dt.date, page_index: int = 0, ciks: str | None = None) -> dict:
    """Mirror the parameters the documented UI sends for a custom-form, custom-date search."""
    if '"' in phrase:
        raise ValueError("phrase must not contain quotes")
    p = {
        "q": f'"{phrase}"',
        "dateRange": "custom",
        "category": "custom",
        "forms": FORMS_PARAM,
        "startdt": start.isoformat(),
        "enddt": end.isoformat(),
    }
    if ciks:
        p["ciks"] = ciks
    if page_index > 0:  # UI sends page (1-based) and from=(page-1)*100 only when page != 1
        p["page"] = str(page_index + 1)
        p["from"] = str(page_index * PAGE_SIZE)
    return p


def fts_url(params: dict) -> str:
    return FTS_ENDPOINT + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)


# ---------------------------------------------------------------- responses
class SchemaError(Exception):
    pass


def parse_fts(resp: dict) -> tuple[int, str, list[dict]]:
    if not isinstance(resp, dict):
        raise SchemaError("response not an object")
    for k in ("error", "errorType", "errorMessage"):
        if resp.get(k):
            raise SchemaError(f"backend error {k}={str(resp.get(k))[:120]}")
    try:
        total = int(resp["hits"]["total"]["value"])
        relation = str(resp["hits"]["total"].get("relation", "eq"))
        raw = resp["hits"]["hits"]
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise SchemaError(f"missing hits fields: {e}") from e
    hits = []
    for h in raw:
        _id = h.get("_id", "")
        if ":" not in _id:
            raise SchemaError(f"bad _id {_id[:60]}")
        adsh, fname = _id.split(":", 1)
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", adsh):
            raise SchemaError(f"bad accession {adsh[:30]}")
        src = h.get("_source") or {}
        rec = {k: src.get(k) for k in KEEP_SOURCE_FIELDS}
        if not rec["ciks"] or not rec["file_date"] or not rec["form"]:
            raise SchemaError(f"hit {adsh} lacks ciks/file_date/form")
        rec.update(adsh=adsh, file_name=fname)
        hits.append(rec)
    return total, relation, hits


def needs_split(total: int, relation: str) -> bool:
    return relation != "eq" or total >= WINDOW_CAP


def pages_needed(total: int) -> int:
    return max(1, math.ceil(total / PAGE_SIZE))


# ---------------------------------------------------------------- dedup and order
@dataclass
class Accession:
    adsh: str
    ciks: list
    form: str
    file_date: str
    tier: int
    phrases: set = field(default_factory=set)
    docs: set = field(default_factory=set)  # (file_name, file_type)
    anomalies: list = field(default_factory=list)

    @property
    def order_cik(self) -> int:
        return min(int(c) for c in self.ciks)

    @property
    def year(self) -> int:
        return int(self.file_date[:4])


def build_accessions(tagged_hits: list) -> tuple[dict, list]:
    """tagged_hits: (tier, phrase, hit).  Returns accessions keyed by adsh and a log of pre-screen drops."""
    acc: dict = {}
    drops: list = []
    for tier, phrase, h in tagged_hits:
        fd = dt.date.fromisoformat(h["file_date"][:10])
        if not (WINDOW_START <= fd <= WINDOW_END):
            drops.append({"adsh": h["adsh"], "reason": "HIT_OUT_OF_WINDOW", "form": h["form"], "file_date": h["file_date"]})
            continue
        if h["form"] not in ALLOWED_FORMS:
            drops.append({"adsh": h["adsh"], "reason": "FORM_OUT_OF_SCOPE", "form": h["form"], "file_date": h["file_date"]})
            continue
        a = acc.get(h["adsh"])
        if a is None:
            a = acc[h["adsh"]] = Accession(h["adsh"], [str(c) for c in h["ciks"]], h["form"], h["file_date"][:10], tier)
        else:
            if h["file_date"][:10] != a.file_date or h["form"] != a.form:
                a.anomalies.append(f"inconsistent metadata {h['file_date']}/{h['form']}")
                a.file_date = min(a.file_date, h["file_date"][:10])
            a.tier = min(a.tier, tier)
            for c in h["ciks"]:
                if str(c) not in a.ciks:
                    a.ciks.append(str(c))
        a.phrases.add((tier, phrase))
        a.docs.add((h["file_name"], h.get("file_type") or ""))
    seen, uniq = set(), []
    for d in drops:
        k = (d["adsh"], d["reason"])
        if k not in seen:
            seen.add(k)
            uniq.append(d)
    return acc, uniq


def sort_key(a: Accession):
    return (a.file_date, a.order_cik, a.adsh)


def round_robin_queue(acc: dict, complete_years: dict) -> list:
    """complete_years[tier] = years whose every phrase segment for that tier is fully enumerated.
    Tier 1 queue fully precedes tier 2.  Within a tier: per-year queues sorted by
    (filing date, CIK numeric, accession); one per year in a 2016->2025 cycle, skipping empties."""
    out: list = []
    for tier in (1, 2):
        queues = {y: sorted([a for a in acc.values() if a.tier == tier and a.year == y], key=sort_key)
                  for y in YEARS if y in complete_years.get(tier, set())}
        while any(queues.values()):
            for y in YEARS:
                q = queues.get(y)
                if q:
                    out.append(q.pop(0))
    return out


# ---------------------------------------------------------------- Eastern clock
def _nth_sunday(year: int, month: int, n: int) -> dt.date:
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(6 - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def et_offset_hours(local: dt.datetime) -> int:
    """US Eastern offset for a naive local ET datetime (rules in force since 2007)."""
    start = dt.datetime.combine(_nth_sunday(local.year, 3, 2), dt.time(2))
    end = dt.datetime.combine(_nth_sunday(local.year, 11, 1), dt.time(2))
    return -4 if start <= local < end else -5


def et_to_utc_iso(local: dt.datetime) -> tuple:
    off = et_offset_hours(local)
    aware = local.replace(tzinfo=dt.timezone(dt.timedelta(hours=off)))
    return aware.isoformat(), aware.astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def decision_cutoff(filing_date: str, acceptance_et: str | None) -> dict:
    """Conservative public-day cutoff: 23:59:59 ET of D = max(filing date, acceptance date ET)."""
    fd = dt.date.fromisoformat(filing_date[:10])
    acc_date = dt.date.fromisoformat(acceptance_et[:10]) if acceptance_et else None
    d = max(fd, acc_date) if acc_date else fd
    et_iso, utc_iso = et_to_utc_iso(dt.datetime.combine(d, dt.time(23, 59, 59)))
    return {
        "cutoff_date_et": d.isoformat(),
        "cutoff_et": et_iso,
        "cutoff_utc": utc_iso,
        "basis": ("end_of_ET_day(max(filing_date, acceptance_date_ET))" if acc_date
                  else "end_of_ET_day(filing_date); acceptance unknown"),
        "precision": "day",
        "acceptance_et": acceptance_et,
    }


def parse_index_page(html: str) -> dict:
    """Extract 'Filing Date' and 'Accepted' (ET local) from a filing -index.htm page."""
    def grab(label):
        m = re.search(r'<div class="infoHead">\s*' + label + r'\s*</div>\s*<div class="info">\s*([^<]+?)\s*</div>', html, re.I)
        return m.group(1).strip() if m else None
    out = {"filing_date": grab("Filing Date"), "accepted_et": grab("Accepted")}
    if not out["filing_date"] or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", out["filing_date"]):
        raise SchemaError("index page lacks Filing Date")
    if out["accepted_et"] and not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", out["accepted_et"]):
        out["accepted_et"] = None
    return out


def then_known(filing_date: str, acceptance: str | None, cutoff_date_et: str) -> bool:
    """Then-known iff filing date <= D and acceptance date (raw date part -- conservative whether the
    stamp is ET or UTC) <= D.  Without an acceptance stamp the filing date must be strictly before D."""
    if filing_date[:10] > cutoff_date_et:
        return False
    if acceptance:
        return acceptance[:10] <= cutoff_date_et
    return filing_date[:10] < cutoff_date_et


# ---------------------------------------------------------------- submissions (as-of filter)
SUBMISSION_COLS = ("accessionNumber", "filingDate", "acceptanceDateTime", "form", "primaryDocument")


def filter_submissions_block(block: dict, cutoff_date_et: str) -> list:
    """Columnar filings block -> rows public by the cutoff.  Later rows are discarded before
    storage/display; entity-level current fields (name, tickers, exchanges, sic) are never read."""
    missing = [c for c in SUBMISSION_COLS if c not in block]
    if missing:
        raise SchemaError(f"submissions block missing {missing}")
    n = len(block["accessionNumber"])
    if any(len(block[c]) != n for c in SUBMISSION_COLS):
        raise SchemaError("ragged submissions arrays")
    rows = []
    for i in range(n):
        r = {c: block[c][i] for c in SUBMISSION_COLS}
        if then_known(r["filingDate"], r["acceptanceDateTime"] or None, cutoff_date_et):
            rows.append(r)
    return rows


def submissions_extra_files(sub: dict, cutoff_date_et: str) -> list:
    files = ((sub.get("filings") or {}).get("files")) or []
    return [f["name"] for f in files if str(f.get("filingFrom", "9999"))[:10] <= cutoff_date_et]


def filter_submissions(sub: dict, cutoff_date_et: str) -> list:
    try:
        recent = sub["filings"]["recent"]
    except (KeyError, TypeError) as e:
        raise SchemaError("no filings.recent") from e
    return filter_submissions_block(recent, cutoff_date_et)


# ---------------------------------------------------------------- packets
FORBIDDEN_PACKET_KEYS = {"eligibility", "eligible", "collector_opinion", "screen_status", "reason_code",
                         "outcome", "follow_up", "price", "return", "control_group", "case_id", "tier"}
MAX_EXCERPT_WORDS = 150
MAX_EXCERPTS = 24
MAX_PACKET_EXCERPT_WORDS = 3000
ARCHIVE_URL_RE = re.compile(r"^https://www\.sec\.gov/Archives/edgar/data/(\d+)/(\d{18})/[^/\s]+$")


def _walk_keys(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, path
            yield from _walk_keys(v, path + "/" + k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_keys(v, f"{path}[{i}]")


def validate_packet(packet: dict, redact_tokens: list) -> list:
    """Return violations (empty == valid).  Fail closed: the release is aborted on any violation."""
    errs = []
    for k, path in _walk_keys(packet):
        if k.lower() in FORBIDDEN_PACKET_KEYS:
            errs.append(f"forbidden key {path}/{k}")
    cutoff = (packet.get("cutoff") or {}).get("cutoff_date_et")
    if not cutoff:
        return errs + ["missing cutoff"]
    ev = packet.get("evidence", [])
    if not ev:
        errs.append("no evidence")
    if len(ev) > MAX_EXCERPTS:
        errs.append(f"too many excerpts {len(ev)}")
    total_words = sum(len(str(e.get("excerpt", "")).split()) for e in ev)
    if total_words > MAX_PACKET_EXCERPT_WORDS:
        errs.append(f"packet excerpts {total_words} words")
    ids = set()
    for e in ev:
        eid = e.get("evidence_id")
        if not eid or eid in ids:
            errs.append(f"bad/duplicate evidence id {eid}")
        ids.add(eid)
        m = ARCHIVE_URL_RE.match(e.get("url", ""))
        if not m:
            errs.append(f"{eid}: non-archive url")
        elif str(int(e.get("cik", "0"))) != m.group(1) or e.get("accession", "").replace("-", "") != m.group(2):
            errs.append(f"{eid}: url/cik/accession mismatch")
        if not then_known(e.get("filing_date", "9999-12-31"), e.get("acceptance_et"), cutoff):
            errs.append(f"{eid}: source not public by cutoff")
        words = len(str(e.get("excerpt", "")).split())
        if words > MAX_EXCERPT_WORDS:
            errs.append(f"{eid}: excerpt {words} words")
        if not e.get("locator"):
            errs.append(f"{eid}: missing locator")
    blob = json.dumps(packet, ensure_ascii=False).lower()
    for t in redact_tokens:
        t = t.strip().lower()
        if len(t) >= 2 and re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", blob):
            errs.append(f"unredacted cue token present ({len(t)} chars)")
    return errs


def packet_order(case_ids: list, spec_sha256: str) -> list:
    """Deterministic blind order: sort by sha256(spec_sha|case_id); packet ids P01.. follow this order."""
    return sorted(case_ids, key=lambda c: hashlib.sha256((spec_sha256 + "|" + c).encode()).hexdigest())


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- network client (release-gated)
UA_RE = re.compile(r"^\S.*\s\S+@\S+\.\S+$")


class ReleaseError(Exception):
    pass


class BudgetExhausted(Exception):
    pass


class AccessBlocked(Exception):
    pass


class Client:
    def __init__(self, spec_path: str, release_path: str, ledger_path: str):
        spec_sha = sha256_file(spec_path)
        try:
            with open(release_path, encoding="utf-8") as f:
                rel = json.load(f)
        except (OSError, ValueError) as e:
            raise ReleaseError("no QUERY_RELEASE file") from e
        if rel.get("release") != "QUERY_RELEASE" or rel.get("spec_sha256") != spec_sha:
            raise ReleaseError("QUERY_RELEASE does not name the current spec hash")
        ua = os.environ.get("SEC_USER_AGENT", "")
        if not UA_RE.match(ua):
            raise ReleaseError("SEC_USER_AGENT missing or not 'Name contact@domain' form")
        self.ua, self.ledger_path, self.spec_sha = ua, ledger_path, spec_sha
        self.used = {k: 0 for k in BUDGET}
        self.total = 0
        self._last = 0.0
        if os.path.exists(ledger_path):  # resume: prior requests count against the budget
            with open(ledger_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    cat = row["category"] if row["attempt"] == "0" else "retry_reserve"
                    self.used[cat] = self.used.get(cat, 0) + 1
                    self.total += 1

    def _charge(self, category: str):
        if self.total >= HARD_TOTAL or self.used[category] >= BUDGET[category]:
            raise BudgetExhausted(category)
        self.used[category] += 1
        self.total += 1

    def get(self, url: str, category: str) -> bytes:
        host = urllib.parse.urlsplit(url).hostname or ""
        if host not in ("efts.sec.gov", "www.sec.gov", "data.sec.gov"):
            raise AccessBlocked(f"host not allowed: {host}")
        attempt, waits = 0, (10, 30, 120)
        while True:
            self._charge(category if attempt == 0 else "retry_reserve")
            wait = MIN_INTERVAL_S - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept-Encoding": "gzip, deflate", "Host": host})
            status, body, note = None, b"", ""
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    status, body = r.status, r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
            except urllib.error.HTTPError as e:
                status, note = e.code, (e.read()[:300].decode("latin-1", "replace") if e.fp else "")
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                status, note = -1, type(e).__name__
            self._log(url, category, status, body, attempt, note)
            if status == 200:
                return body
            if status == 403 or "Undeclared Automated Tool" in note:
                raise AccessBlocked(f"{status} {note[:120]}")
            if status in (429, 500, 502, 503, 504, -1) and attempt < len(waits):
                time.sleep(waits[attempt])
                attempt += 1
                continue
            raise AccessBlocked(f"status {status} after {attempt} retries: {note[:120]}")

    def _log(self, url, category, status, body, attempt, note):
        new = not os.path.exists(self.ledger_path)
        with open(self.ledger_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["utc", "category", "attempt", "status", "bytes", "sha256", "url", "note"])
            w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(), category, attempt, status, len(body),
                        hashlib.sha256(body).hexdigest() if body else "", url, note[:120].replace("\n", " ")])


if __name__ == "__main__":  # offline self-description only; makes no request
    print(json.dumps({"phrases": PHRASES, "budget": BUDGET, "hard_total": HARD_TOTAL,
                      "example_url": fts_url(fts_params(TIER1[0], *segment_bounds(2016)))}, indent=1))
