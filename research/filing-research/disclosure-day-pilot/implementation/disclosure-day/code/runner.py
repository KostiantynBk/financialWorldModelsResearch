"""One-day SEC 8-K disclosure retrieval runner (sealed v1).

Phase A (`index`): one GET of the exact daily master index, strict validation, frozen queue.
Phase B (`fetch`): <=320 sequential complete-submission GETs from the frozen queue, in-memory parsing,
identity checks and detector scan. Raw bytes are never written to disk.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import http.client
import json
import os
import re
import socket
import ssl
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detector  # noqa: E402

HOST = "www.sec.gov"
INDEX_PATH = "/Archives/edgar/daily-index/2026/QTR4/master.20261204.idx"
ARCHIVE_PREFIX = "/Archives/"
TARGET_DATE = "20261204"
BLEED_LIMIT_DATE = "20261205"
USER_AGENT = ("CraftAgent-DisclosureDayPilot/1.0 "
              "(Craft Agent desktop app; automated read-only research retrieval test)")
MIB = 1024 * 1024
INDEX_CAP = 8 * MIB
DOC_CAP = 8 * MIB
TOTAL_CAP = 512 * MIB
MAX_GETS = 320
MIN_START_GAP_S = 0.55
SOCKET_TIMEOUT_S = 60
REQUEST_DEADLINE_S = 120
PHASE_WALL_S = 60 * 60
AUDIT_N = 15

INDEX_HEADER = "CIK|Company Name|Form Type|Date Filed|File Name"
PATH_RE = re.compile(r"edgar/data/(\d+)/(\d{10}-\d{2}-\d{6})\.txt")
EX99_RE = re.compile(r"^EX-99(?:\.[0-9A-Z]+)*$")
STOP_STATUSES = {401: "access_refused", 403: "access_refused", 429: "rate_limited"}

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)


# ------------------------------------------------------------------ utilities
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: str) -> str:
    with open(p, "rb") as f:
        return sha256_bytes(f.read())


def dump_json(path: str, obj) -> str:
    data = json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return sha256_bytes(data)


class JsonlWriter:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8", newline="\n")

    def write(self, obj):
        self.f.write(json.dumps(obj, sort_keys=True, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


class RealClock:
    def monotonic(self):
        return time.monotonic()

    def sleep(self, s):
        time.sleep(s)

    def utcnow(self):
        return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


def take_lock(out_dir: str, name: str):
    p = os.path.join(out_dir, f".{name}.lock")
    with open(p, "x", encoding="utf-8") as f:   # raises FileExistsError on a second attempt
        f.write("locked\n")


def verify_seal(root: str = ROOT_DIR) -> dict:
    seal_path = os.path.join(root, "seal", "SEAL.json")
    with open(seal_path, "r", encoding="utf-8") as f:
        seal = json.load(f)
    bad = []
    for rel, h in seal["files"].items():
        if sha256_file(os.path.join(root, rel)) != h:
            bad.append(rel)
    if detector.rule_digest() != seal["rule_digest"]:
        bad.append("rule_digest")
    if bad:
        raise SystemExit(f"SEAL MISMATCH: {bad}")
    return {"seal_sha256": sha256_file(seal_path), "rule_digest": seal["rule_digest"]}


# ------------------------------------------------------------------ transport
class LiveTransport:
    """Verified-TLS, no-proxy, no-cookie, no-redirect single GET with byte caps."""

    def __init__(self, clock=None):
        self.ctx = ssl.create_default_context()
        assert self.ctx.verify_mode == ssl.CERT_REQUIRED and self.ctx.check_hostname
        self.clock = clock or RealClock()

    def get(self, path: str, cap: int) -> dict:
        r = {"status": None, "wire_bytes": 0, "body": None, "error": None, "detail": None,
             "content_encoding": None, "content_type": None, "tls": None}
        t0 = self.clock.monotonic()
        conn = http.client.HTTPSConnection(HOST, 443, timeout=SOCKET_TIMEOUT_S, context=self.ctx)
        try:
            conn.request("GET", path, headers={
                "User-Agent": USER_AGENT, "Accept-Encoding": "gzip", "Accept": "*/*", "Connection": "close"})
            resp = conn.getresponse()
            try:
                r["tls"] = conn.sock.version() if conn.sock else None
            except Exception:  # noqa: BLE001
                r["tls"] = None
            r["status"] = resp.status
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            r["content_encoding"] = hdrs.get("content-encoding", "identity").lower()
            r["content_type"] = hdrs.get("content-type")
            if 300 <= resp.status < 400:
                loc = hdrs.get("location", "")
                r["detail"] = "location_host=" + (re.sub(r"^https?://([^/]+).*$", r"\1", loc) if loc else "")
                return r
            if resp.status != 200:
                return r
            chunks = []
            while True:
                if self.clock.monotonic() - t0 > REQUEST_DEADLINE_S:
                    r["error"] = "deadline"
                    return r
                b = resp.read(65536)
                if not b:
                    break
                r["wire_bytes"] += len(b)
                if r["wire_bytes"] > cap:
                    r["error"] = "oversized"
                    return r
                chunks.append(b)
            data = b"".join(chunks)
            enc = r["content_encoding"]
            if enc == "gzip":
                d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                body = d.decompress(data, cap + 1)
                if len(body) > cap or d.unconsumed_tail:
                    r["error"] = "oversized"
                    return r
                r["body"] = body
            elif enc in ("identity", ""):
                r["body"] = data
            else:
                r["error"] = "unsupported_encoding"
            return r
        except ssl.SSLError as e:
            r["error"], r["detail"] = "tls_error", type(e).__name__
            return r
        except (socket.timeout, TimeoutError) as e:
            r["error"], r["detail"] = "timeout", type(e).__name__
            return r
        except (http.client.HTTPException, OSError) as e:
            r["error"], r["detail"] = "connection_error", type(e).__name__
            return r
        finally:
            conn.close()


# ------------------------------------------------------------------ index
def _valid_date(s: str) -> bool:
    try:
        _dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        return True
    except ValueError:
        return False


def parse_index(raw: bytes) -> dict:
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    hdr_idx = [i for i, ln in enumerate(lines) if ln.strip() == INDEX_HEADER]
    res = {"schema_ok": False, "schema_error": None, "replacement_chars": text.count("�"),
           "last_data_received": None, "rows_total": 0, "blank_lines": 0, "malformed": [],
           "malformed_by_reason": {}, "forms": {}, "excluded_by_reason": {}, "eligible_rows": 0,
           "duplicate_rows_same_accession": 0, "exact_duplicate_rows": 0, "accession_form_conflicts": [],
           "queue": []}
    for ln in lines[:20]:
        m = re.match(r"^\s*Last Data Received:\s*(.+?)\s*$", ln)
        if m:
            res["last_data_received"] = m.group(1)
    if len(hdr_idx) != 1:
        res["schema_error"] = f"header_line_count={len(hdr_idx)}"
        return res
    h = hdr_idx[0]
    if h + 1 >= len(lines) or not re.fullmatch(r"-{10,}", lines[h + 1].strip()):
        res["schema_error"] = "missing_dash_rule"
        return res
    res["schema_ok"] = True
    by_acc: dict[str, list] = {}
    seen_pairs = set()
    acc_forms: dict[str, set] = {}
    for ln_no in range(h + 2, len(lines)):
        line = lines[ln_no]
        if not line.strip():
            res["blank_lines"] += 1
            continue
        res["rows_total"] += 1
        parts = line.split("|")
        reason = None
        m = None
        if len(parts) != 5:
            reason = "field_count"
        else:
            cik, name, form, date, path = (p.strip() for p in parts)
            m = PATH_RE.fullmatch(path)
            if not cik.isdigit():
                reason = "cik_not_numeric"
            elif not (re.fullmatch(r"\d{8}", date) and _valid_date(date)):
                reason = "bad_date"
            elif not m:
                reason = "bad_path"
            elif int(m.group(1)) != int(cik):
                reason = "path_cik_mismatch"
            elif not form:
                reason = "empty_form"
        if reason:
            res["malformed"].append({"line": ln_no + 1, "reason": reason})
            res["malformed_by_reason"][reason] = res["malformed_by_reason"].get(reason, 0) + 1
            continue
        acc = m.group(2)
        res["forms"][form] = res["forms"].get(form, 0) + 1
        acc_forms.setdefault(acc, set()).add(form)
        if form != "8-K":
            k = "form_not_exact_8-K"
            res["excluded_by_reason"][k] = res["excluded_by_reason"].get(k, 0) + 1
            continue
        if date != TARGET_DATE:
            k = "8-K_date_not_target"
            res["excluded_by_reason"][k] = res["excluded_by_reason"].get(k, 0) + 1
            continue
        res["eligible_rows"] += 1
        key = (int(cik), acc)
        if key in seen_pairs:
            res["exact_duplicate_rows"] += 1
            continue
        seen_pairs.add(key)
        if acc in by_acc:
            res["duplicate_rows_same_accession"] += 1
        by_acc.setdefault(acc, []).append({"cik": int(cik), "name": name, "path": path, "date": date,
                                           "line": ln_no + 1})
    for acc, fs in sorted(acc_forms.items()):
        if len(fs) > 1 and "8-K" in fs:
            res["accession_form_conflicts"].append({"accession": acc, "forms": sorted(fs)})
    for acc in sorted(by_acc):
        rows = sorted(by_acc[acc], key=lambda r: r["cik"])
        rep = rows[0]
        res["queue"].append({
            "accession": acc, "ciks": [r["cik"] for r in rows], "rep_cik": rep["cik"],
            "index_name": rep["name"], "index_names": [r["name"] for r in rows], "form": "8-K",
            "date_filed": rep["date"], "path": rep["path"], "index_lines": [r["line"] for r in rows],
        })
    for i, q in enumerate(res["queue"], start=1):
        q["n"] = i
    return res


def _stop_reason(r: dict) -> str:
    if r["error"]:
        return r["error"]
    st = r["status"]
    if st in STOP_STATUSES:
        return STOP_STATUSES[st]
    if st is not None and 300 <= st < 400:
        return "redirect_refused"
    return f"http_{st}"


def run_index(out_dir: str, transport, clock, seal_info: dict | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    take_lock(out_dir, "index")
    t_start = clock.utcnow()
    r = transport.get(INDEX_PATH, INDEX_CAP)
    t_end = clock.utcnow()
    body = r.get("body")
    receipt = {
        "phase": "A_index", "url": f"https://{HOST}{INDEX_PATH}", "user_agent": USER_AGENT,
        "t_start_utc": t_start, "t_end_utc": t_end, "status": r["status"], "error": r["error"],
        "detail": r["detail"], "wire_bytes": r["wire_bytes"], "content_encoding": r["content_encoding"],
        "content_type": r["content_type"], "tls": r["tls"], "seal": seal_info,
        "decoded_bytes": len(body) if body is not None else None,
        "index_sha256": sha256_bytes(body) if body is not None else None,
    }
    if r["status"] != 200 or r["error"] or body is None:
        receipt["outcome"] = "STOPPED_INDEX_UNAVAILABLE"
        receipt["stop_reason"] = _stop_reason(r)
        dump_json(os.path.join(out_dir, "index-receipt.json"), receipt)
        return receipt
    p = parse_index(body)
    del body
    receipt.update({k: v for k, v in p.items() if k not in ("queue", "malformed")})
    receipt["malformed_rows"] = p["malformed"][:500]
    receipt["malformed_rows_truncated"] = len(p["malformed"]) > 500
    receipt["unique_eligible_accessions"] = len(p["queue"])
    if not p["schema_ok"]:
        receipt["outcome"] = "STOPPED_SCHEMA_ERROR"
        dump_json(os.path.join(out_dir, "index-receipt.json"), receipt)
        return receipt
    queue_obj = {"index_url": receipt["url"], "index_sha256": receipt["index_sha256"], "date": TARGET_DATE,
                 "order": "accession_ascending", "rep_row": "lowest_numeric_cik", "rows": p["queue"]}
    receipt["queue_sha256"] = dump_json(os.path.join(out_dir, "queue.json"), queue_obj)
    receipt["queue_frozen_utc"] = clock.utcnow()
    receipt["outcome"] = "UNSUPPORTED_SIZE" if len(p["queue"]) > MAX_GETS else "QUEUE_FROZEN"
    dump_json(os.path.join(out_dir, "index-receipt.json"), receipt)
    return receipt


# ------------------------------------------------------------------ submission parsing
def _tag(block: str, tag: str):
    m = re.search(r"^\s*<" + tag + r">([^\r\n<]*)", block, re.M)
    return m.group(1).strip() if m else None


def parse_submission(text: str) -> dict:
    out = {"header_found": False, "acceptance": None, "header": {}, "documents": [], "unclosed_documents": 0}
    am = re.search(r"<ACCEPTANCE-DATETIME>\s*(\d{14})", text[:20000])
    out["acceptance"] = am.group(1) if am else None
    hm = re.search(r"<SEC-HEADER>(.*?)</SEC-HEADER>", text, re.S)
    if hm:
        out["header_found"] = True
        for line in hm.group(1).splitlines():
            m = re.match(r"^\s*([A-Z][A-Z0-9 \-/&]*?):\s*(.*?)\s*$", line)
            if m and m.group(2):
                out["header"].setdefault(m.group(1).strip(), []).append(m.group(2))
    n_open = len(re.findall(r"<DOCUMENT>", text))
    for dm in re.finditer(r"<DOCUMENT>(.*?)</DOCUMENT>", text, re.S):
        block = dm.group(1)
        tm = re.search(r"<TEXT>(.*?)</TEXT>", block, re.S)
        out["documents"].append({
            "type": (_tag(block, "TYPE") or "").upper(), "sequence": _tag(block, "SEQUENCE"),
            "filename": _tag(block, "FILENAME") or "", "description": _tag(block, "DESCRIPTION"),
            "content": tm.group(1) if tm else None,
        })
    out["unclosed_documents"] = n_open - len(out["documents"])
    return out


def _norm_name(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def identity_checks(row: dict, sub: dict) -> dict:
    h = sub["header"]

    def first(k):
        return (h.get(k) or [None])[0]

    acc = first("ACCESSION NUMBER")
    typ = first("CONFORMED SUBMISSION TYPE")
    filed = first("FILED AS OF DATE")
    change = first("DATE AS OF CHANGE")
    period = first("CONFORMED PERIOD OF REPORT")
    ciks = sorted({int(x) for x in h.get("CENTRAL INDEX KEY", []) if x.strip().isdigit()})
    names = h.get("COMPANY CONFORMED NAME", [])
    acc_dt = sub["acceptance"]

    def tri(cond, val):
        return "unknown" if val is None else ("ok" if cond else "mismatch")

    chk = {
        "header_found": "ok" if sub["header_found"] else "unknown",
        "accession": tri(acc == row["accession"], acc),
        "submission_type": tri(typ == "8-K", typ),
        "filed_date": tri(filed == TARGET_DATE, filed),
        "cik_subset": tri(set(row["ciks"]) <= set(ciks), ciks or None),
        "index_name_vs_header": tri(_norm_name(row["index_name"]) in {_norm_name(n) for n in names}, names or None),
        "acceptance_vs_filed": "unknown",
        "header_changed_after_filing": "unknown" if change is None or filed is None else
            ("warning_later_change" if change > filed else "ok"),
        "acceptance_bleed": "unknown" if acc_dt is None else
            ("error_after_window" if acc_dt[:8] > BLEED_LIMIT_DATE else "ok"),
        "public_availability": "unknown_not_in_source",
    }
    if acc_dt and filed:
        if acc_dt[:8] == filed:
            chk["acceptance_vs_filed"] = "same_day"
        elif acc_dt[:8] < filed and acc_dt[8:12] >= "1730":
            chk["acceptance_vs_filed"] = "prior_day_after_hours_carryover"
        else:
            chk["acceptance_vs_filed"] = "mismatch"
    facts = {"header_accession": acc, "submission_type": typ, "filed_as_of": filed, "date_as_of_change": change,
             "period_of_report": period, "acceptance_datetime_et": acc_dt, "header_ciks": ciks,
             "header_names": names, "items": h.get("ITEM INFORMATION", [])}
    mismatches = sorted(k for k, v in chk.items() if v in ("mismatch", "error_after_window", "warning_later_change"))
    unknowns = sorted(k for k, v in chk.items() if v == "unknown")
    return {"checks": chk, "facts": facts, "mismatches": mismatches, "unknowns": unknowns}


def screen_documents(sub: dict):
    """Return list of (doc_meta, normalized_text or None, disposition)."""
    res = []
    for d in sub["documents"]:
        t = d["type"]
        meta = {"type": t, "sequence": d["sequence"], "filename": d["filename"], "role": None}
        if t == "8-K":
            meta["role"] = "primary_8k"
        elif EX99_RE.match(t):
            meta["role"] = "ex99"
        else:
            res.append((meta, None, "not_in_scope_type"))
            continue
        fn = d["filename"].lower()
        content = d["content"]
        if fn.endswith(".pdf"):
            res.append((meta, None, "pdf_not_decoded"))
            continue
        if not fn.endswith((".htm", ".html", ".txt")):
            res.append((meta, None, "non_text_extension"))
            continue
        if content is None:
            res.append((meta, None, "missing_text_block"))
            continue
        content = re.sub(r"</?(?:XBRL|XML)>", "", content)
        if re.match(r"\s*begin\s+[0-7]{3}\s", content[:400]):
            res.append((meta, None, "binary_or_uuencoded"))
            continue
        meta["raw_chars"] = len(content)
        txt = detector.html_to_text(content) if detector.looks_html(content, d["filename"]) \
            else detector.plain_to_text(content)
        res.append((meta, txt, "screened"))
    return res


def process_submission(row: dict, body: bytes) -> dict:
    text = body.decode("utf-8", errors="replace")
    sub = parse_submission(text)
    ident = identity_checks(row, sub)
    docs_out, flags_out, supp_out, audit_out = [], [], [], []
    primary_screened = 0
    for meta, txt, disp in screen_documents(sub):
        rec = dict(meta)
        rec.update({"accession": row["accession"], "disposition": disp})
        if txt is not None:
            if meta["role"] == "primary_8k":
                primary_screened += 1
            flags, supp, stats = detector.scan_text(txt)
            dl = detector.find_dateline(txt) if meta["role"] == "ex99" else None
            if dl:
                dl["vs_filed"] = ("same_as_filed" if dl["date"] == TARGET_DATE else
                                  "dateline_precedes_filing" if dl["date"] < TARGET_DATE else "dateline_after_filing")
            rec.update({"norm_chars": len(txt), "norm_sha256": sha256_bytes(txt.encode("utf-8")),
                        "dateline": dl, "flags": len(flags), **stats})
            loc_base = f"{row['accession']}#seq={meta['sequence']};type={meta['type']};file={meta['filename']}"
            for f in flags:
                ctx = f.pop("_context")
                f.update({"accession": row["accession"], "doc_type": meta["type"], "doc_sequence": meta["sequence"],
                          "doc_filename": meta["filename"], "doc_role": meta["role"],
                          "locator": f"{loc_base};chars={f['sentence_start']}-{f['sentence_end']}",
                          "dateline": dl["date"] if dl else None})
                flags_out.append(f)
                audit_out.append({"accession": row["accession"], "locator": f["locator"], "family": f["family"],
                                  "stage": f["stage"], "context": ctx[:900]})
            for s in supp:
                s.update({"accession": row["accession"], "doc_type": meta["type"], "doc_sequence": meta["sequence"],
                          "locator": f"{loc_base};chars={s['sentence_start']}-{s['sentence_end']}"})
                supp_out.append(s)
        docs_out.append(rec)
    return {"sub_summary": {"header_found": sub["header_found"], "documents_total": len(sub["documents"]),
                            "unclosed_documents": sub["unclosed_documents"], "primary_screened": primary_screened,
                            "replacement_chars": text.count("�")},
            "identity": ident, "documents": docs_out, "flags": flags_out, "suppressed": supp_out,
            "audit": audit_out}


# ------------------------------------------------------------------ fetch phase
def _inc(d: dict, k, n=1):
    d[k] = d.get(k, 0) + n


def run_fetch(out_dir: str, transport, clock, seal_info: dict | None = None) -> dict:
    with open(os.path.join(out_dir, "index-receipt.json"), "r", encoding="utf-8") as f:
        idx = json.load(f)
    qpath = os.path.join(out_dir, "queue.json")
    if idx.get("outcome") != "QUEUE_FROZEN":
        raise SystemExit(f"index outcome {idx.get('outcome')}: fetch not permitted")
    if sha256_file(qpath) != idx["queue_sha256"]:
        raise SystemExit("queue hash mismatch")
    with open(qpath, "r", encoding="utf-8") as f:
        queue = json.load(f)["rows"]
    if len(queue) > MAX_GETS:
        raise SystemExit("queue exceeds GET cap")
    take_lock(out_dir, "fetch")
    writers = {k: JsonlWriter(os.path.join(out_dir, f"{k}.jsonl"))
               for k in ("requests", "documents", "identity", "flags", "suppressed", "audit-context")}
    t_phase = clock.monotonic()
    started_utc = clock.utcnow()
    stop = None            # (kind, reason, at_n)
    last_start = None
    total_wire = gets = fetched_ok = decoded_total = 0
    screened_primary = screened_ex99 = 0
    unscanned, parser_errors = [], []
    statuses, doc_disp, ident_mismatch, ident_unknown = {}, {}, {}, {}
    acceptance_rel, dateline_rel, flag_index = {}, {}, {}
    for row in queue:
        acc = row["accession"]
        if stop:
            unscanned.append({"accession": acc, "reason": "run_stopped" if stop[0] == "stop" else "budget_stop"})
            continue
        if clock.monotonic() - t_phase > PHASE_WALL_S:
            stop = ("budget", "wall_limit", row["n"])
        elif total_wire + DOC_CAP > TOTAL_CAP:
            stop = ("budget", "total_byte_cap", row["n"])
        elif gets >= MAX_GETS:
            stop = ("budget", "get_cap", row["n"])
        if stop:
            unscanned.append({"accession": acc, "reason": "budget_stop"})
            continue
        if last_start is not None:
            wait = last_start + MIN_START_GAP_S - clock.monotonic()
            if wait > 0:
                clock.sleep(wait)
        last_start = clock.monotonic()
        ts = clock.utcnow()
        path = ARCHIVE_PREFIX + row["path"]
        r = transport.get(path, DOC_CAP)
        gets += 1
        total_wire += r["wire_bytes"]
        body = r.get("body")
        rec = {"n": row["n"], "accession": acc, "path": path, "t_start_utc": ts, "t_end_utc": clock.utcnow(),
               "elapsed_s": round(clock.monotonic() - last_start, 3), "status": r["status"], "error": r["error"],
               "detail": r["detail"], "wire_bytes": r["wire_bytes"], "content_encoding": r["content_encoding"],
               "content_type": r["content_type"], "tls": r["tls"],
               "decoded_bytes": len(body) if body is not None else None,
               "body_sha256": sha256_bytes(body) if body is not None else None}
        st = r["status"]
        if r["error"] in ("tls_error", "timeout", "connection_error", "deadline") or \
                (st is not None and 300 <= st < 400) or st in STOP_STATUSES or \
                (st not in (200, 404, 410)):
            stop = ("stop", _stop_reason(r), row["n"])
            disp = "run_stopped_here"
        elif st in (404, 410):
            disp = "not_found"
        elif r["error"] == "oversized":
            disp = "oversized"
        elif r["error"] == "unsupported_encoding":
            disp = "unsupported_encoding"
        elif body is None:
            disp = "empty_body"
        else:
            disp = "fetched"
        rec["disposition"] = disp
        _inc(statuses, str(st))
        writers["requests"].write(rec)
        if disp != "fetched":
            unscanned.append({"accession": acc, "reason": disp})
            continue
        fetched_ok += 1
        decoded_total += len(body)
        try:
            res = process_submission(row, body)
        except Exception as e:  # noqa: BLE001  parser bug: record, continue
            parser_errors.append({"accession": acc, "error": type(e).__name__, "msg": str(e)[:200]})
            unscanned.append({"accession": acc, "reason": "parser_error"})
            continue
        finally:
            body = None
        ident = res["identity"]
        writers["identity"].write({"accession": acc, "n": row["n"], "ciks": row["ciks"],
                                   "index_name": row["index_name"], "sub_summary": res["sub_summary"], **ident})
        for k in ident["mismatches"]:
            _inc(ident_mismatch, k)
        for k in ident["unknowns"]:
            _inc(ident_unknown, k)
        _inc(acceptance_rel, ident["checks"]["acceptance_vs_filed"])
        for d in res["documents"]:
            _inc(doc_disp, d["disposition"])
            if d["disposition"] == "screened":
                if d["role"] == "primary_8k":
                    screened_primary += 1
                else:
                    screened_ex99 += 1
                    _inc(dateline_rel, d["dateline"]["vs_filed"] if d.get("dateline") else "no_dateline_found")
            writers["documents"].write(d)
        if res["sub_summary"]["primary_screened"] == 0:
            unscanned.append({"accession": acc, "reason": "fetched_but_no_primary_8k_screened"})
        facts = ident["facts"]
        for f in res["flags"]:
            f.update({"ciks": row["ciks"], "index_name": row["index_name"], "header_names": facts["header_names"],
                      "filed_as_of": facts["filed_as_of"], "acceptance_datetime_et": facts["acceptance_datetime_et"],
                      "identity_mismatches": ident["mismatches"]})
            writers["flags"].write(f)
            e = flag_index.setdefault(acc, {
                "accession": acc, "n": row["n"], "ciks": row["ciks"], "index_name": row["index_name"],
                "header_names": facts["header_names"], "acceptance_datetime_et": facts["acceptance_datetime_et"],
                "items": facts["items"], "identity_mismatches": ident["mismatches"], "families": {}, "hits": 0})
            fam = e["families"].setdefault(f["family"], {"count": 0, "stages": {}, "rule_ids": set(),
                                                         "doc_roles": set(), "first_locator": f["locator"]})
            fam["count"] += 1
            _inc(fam["stages"], f["stage"])
            fam["rule_ids"].update(f["rule_ids"])
            fam["doc_roles"].add(f["doc_role"])
            e["hits"] += 1
        for s in res["suppressed"]:
            writers["suppressed"].write(s)
        for a in res["audit"]:
            writers["audit-context"].write(a)
    for w in writers.values():
        w.close()

    summary_rows = []
    for acc in sorted(flag_index):
        e = flag_index[acc]
        for fam in e["families"].values():
            fam["rule_ids"] = sorted(fam["rule_ids"])
            fam["doc_roles"] = sorted(fam["doc_roles"])
            fam["best_stage"] = detector.best_stage(fam["stages"])
        summary_rows.append(e)
    flag_summary = {"flagged_accessions": len(summary_rows), "rows": summary_rows,
                    "by_family": {fam: sum(1 for e in summary_rows if fam in e["families"])
                                  for fam in ("PROD", "QUAL")},
                    "best_stage_counts": {}}
    for e in summary_rows:
        for fam, v in e["families"].items():
            _inc(flag_summary["best_stage_counts"], f"{fam}:{v['best_stage']}")
    h_summary = dump_json(os.path.join(out_dir, "flag-summary.json"), flag_summary)

    unscanned_by = {}
    for u in unscanned:
        _inc(unscanned_by, u["reason"])
    outcome = "COMPLETED" if not stop else ("STOPPED" if stop[0] == "stop" else "BUDGET_STOP")
    coverage = {
        "index_eligible_rows": idx.get("eligible_rows"), "unique_eligible_accessions": len(queue),
        "gets_attempted": gets, "http_status_counts": statuses, "fetched_ok": fetched_ok,
        "wire_bytes_total": total_wire, "decoded_bytes_total": decoded_total,
        "documents_by_disposition": doc_disp, "screened_primary_8k": screened_primary,
        "screened_ex99": screened_ex99, "unscanned_rows": unscanned, "unscanned_by_reason": unscanned_by,
        "parser_errors": parser_errors, "identity_mismatch_counts": ident_mismatch,
        "identity_unknown_counts": ident_unknown, "acceptance_vs_filed": acceptance_rel,
        "ex99_dateline_vs_filed": dateline_rel, "flagged_accessions": len(summary_rows),
        "flag_summary_sha256": h_summary,
    }
    h_cov = dump_json(os.path.join(out_dir, "coverage.json"), coverage)
    stop_log = {"outcome": outcome, "stop": {"kind": stop[0], "reason": stop[1], "at_n": stop[2]} if stop else None,
                "started_utc": started_utc, "ended_utc": clock.utcnow(),
                "elapsed_s": round(clock.monotonic() - t_phase, 1), "seal": seal_info,
                "coverage_sha256": h_cov, "queue_sha256": idx["queue_sha256"]}
    dump_json(os.path.join(out_dir, "stop-log.json"), stop_log)
    write_audit_set(out_dir)
    return stop_log


def write_audit_set(out_dir: str) -> str:
    """Fixed audit rule: first AUDIT_N flagged accessions by accession, top hit each."""
    flags, ctx = [], {}
    p = os.path.join(out_dir, "flags.jsonl")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            flags = [json.loads(ln) for ln in f if ln.strip()]
    pa = os.path.join(out_dir, "audit-context.jsonl")
    if os.path.exists(pa):
        with open(pa, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    a = json.loads(ln)
                    ctx[(a["locator"], a["family"])] = a["context"]
    pri = {s: i for i, s in enumerate(detector.STAGE_PRIORITY)}

    def seqnum(x):
        s = str(x.get("doc_sequence") or "")
        return int(s) if s.isdigit() else 10 ** 6

    by_acc: dict[str, list] = {}
    for fl in flags:
        by_acc.setdefault(fl["accession"], []).append(fl)
    sel = []
    for acc in sorted(by_acc)[:AUDIT_N]:
        top = sorted(by_acc[acc], key=lambda x: (pri[x["stage"]], seqnum(x), x["trigger_offset"]))[0]
        sel.append({"accession": acc, "index_name": top["index_name"], "family": top["family"],
                    "stage": top["stage"], "stage_cue": top["stage_cue"], "terms": top["terms"],
                    "locator": top["locator"], "excerpt": top["excerpt"],
                    "context": ctx.get((top["locator"], top["family"])), "audit_label": None})
    return dump_json(os.path.join(out_dir, "audit-set.json"), {
        "rule": f"first {AUDIT_N} flagged accessions (accession order), top hit each by stage priority, "
                "then document sequence, then offset", "rows": sel})


def main(argv):
    if len(argv) != 3 or argv[1] not in ("index", "fetch"):
        print("usage: runner.py index|fetch OUT_DIR")
        return 2
    seal_info = verify_seal()
    out = os.path.abspath(argv[2])
    clock = RealClock()
    tr = LiveTransport(clock)
    if argv[1] == "index":
        rec = run_index(out, tr, clock, seal_info)
        print(json.dumps({k: rec.get(k) for k in (
            "outcome", "status", "error", "stop_reason", "wire_bytes", "eligible_rows", "unique_eligible_accessions",
            "queue_sha256", "index_sha256", "schema_error", "malformed_by_reason", "excluded_by_reason",
            "last_data_received", "duplicate_rows_same_accession", "exact_duplicate_rows")}, indent=1))
    else:
        rec = run_fetch(out, tr, clock, seal_info)
        print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
