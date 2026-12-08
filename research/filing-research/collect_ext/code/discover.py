"""Stage 1: fetch each EFTS-hit document once, keep only phrase-context windows + hashes.

Input : out/efts_hits_raw.json
Output: out/snippets.jsonl  (one record per document)
        {"id": "<adsh>:<file>", "cik": "0001234567", "name": "...", "adsh": "...", "file": "ex99-1.htm",
         "file_type": "EX-99.1", "file_date": "2020-05-01", "form": "8-K", "sic": "3674", "items": [...],
         "doc_sha256": "...", "doc_chars": 12345, "windows": [{"start": 100, "end": 1600, "text": "..."}],
         "status": "ok" | "skipped:<reason>" | "error:<msg>"}
No full documents are persisted (doc text is normalized in memory only).
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import sec_client as sc  # noqa: E402

WIN = 1500
EXCLUDE_SIC = {"6770"}  # blank checks
EXCLUDE_FT = re.compile(r"^EX-(3|4|5|8|23|24|31|32|101|104)", re.I)

_tag = re.compile(r"<[^>]+>")
_style = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.S | re.I)


def normalize(raw: bytes) -> str:
    t = raw.decode("utf-8", "replace")
    t = _style.sub(" ", t)
    t = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</li>|</h\d>", "\n", t)
    t = _tag.sub(" ", t)
    t = html.unescape(t).replace("\xa0", " ")
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\n\s*", "\n", t)
    return t.strip()


def phrase_regex(phrases: list[str]) -> re.Pattern:
    alts = []
    for p in phrases:
        words = re.split(r"[\s\-]+", p.strip('"'))
        alts.append(r"\b" + r"[\s\-]+".join(re.escape(w) for w in words) + r"\b")
    return re.compile("|".join(alts), re.I)


def windows(text: str, rx: re.Pattern) -> list[dict]:
    spans = []
    for m in rx.finditer(text):
        s, e = max(0, m.start() - WIN), min(len(text), m.end() + WIN)
        if spans and s <= spans[-1][1]:
            spans[-1][1] = e
        else:
            spans.append([s, e])
    return [{"start": s, "end": e, "text": text[s:e]} for s, e in spans[:6]]


def main() -> None:
    raw = json.load(open(sc.OUT / "efts_hits_raw.json", encoding="utf-8"))
    allp = [p for ps in raw["phrases"].values() for p in ps]
    rx = phrase_regex(allp)
    done = set()
    outp = sc.OUT / "snippets.jsonl"
    if outp.exists():
        done = {json.loads(l)["id"] for l in open(outp, encoding="utf-8")}
    hits = sorted(raw["hits"], key=lambda r: r["id"])
    consecutive_refusals = 0
    # drop prior refusal rows so they are retried once
    if outp.exists():
        retry = ("refused", "deferred") if sc.DECLARED else ("refused",)  # declared UA approved -> fetch deferred .txt
        keep = [l for l in open(outp, encoding="utf-8") if not json.loads(l)["status"].startswith(retry)]
        open(outp, "w", encoding="utf-8").writelines(keep)
        done = {json.loads(l)["id"] for l in keep}
    with open(outp, "a", encoding="utf-8") as f:
        for i, r in enumerate(hits):
            if r["id"] in done:
                continue
            s = r["src"]
            adsh, fn = r["id"].split(":", 1)
            cik = (s.get("ciks") or [""])[0]
            rec = {"id": r["id"], "cik": cik, "name": (s.get("display_names") or [""])[0], "adsh": adsh, "file": fn,
                   "file_type": s.get("file_type"), "file_date": s.get("file_date"), "form": s.get("form"),
                   "sic": (s.get("sics") or [""])[0], "items": s.get("items") or [], "phrases": r["phrases"],
                   "lanes": r["lanes"], "n_ciks": len(s.get("ciks") or [])}
            if (s.get("sics") or [""])[0] in EXCLUDE_SIC:
                rec["status"] = "skipped:sic6770"
            elif EXCLUDE_FT.match(s.get("file_type") or ""):
                rec["status"] = "skipped:filetype"
            elif fn.lower().endswith(".txt") and not sc.DECLARED:
                # SEC refuses legacy .txt paths to an undeclared automated User-Agent; deferred until a declared
                # contact UA is approved by the user (no request is sent now, to avoid repeated refusals)
                rec["status"] = "deferred:legacy_txt_requires_declared_ua"
            elif not fn.lower().endswith((".htm", ".html", ".txt")):
                rec["status"] = "skipped:nontext"
            else:
                try:
                    b = sc.get(sc.doc_url(cik, adsh, fn), cache=False, max_bytes=12 * 1024 * 1024)
                    t = normalize(b)
                    rec.update(doc_sha256=hashlib.sha256(b).hexdigest(), doc_chars=len(t), windows=windows(t, rx),
                               status="ok")
                    if not rec["windows"]:
                        rec["status"] = "ok:nomatch"
                    consecutive_refusals = 0
                except sc.Refused as e:
                    consecutive_refusals += 1
                    rec["status"] = f"unavailable:{e}"[:300]
                    if consecutive_refusals >= 3:
                        f.write(json.dumps(rec) + "\n")
                        print("STOP: 3 consecutive refusals", e)
                        return
                except Exception as e:  # noqa: BLE001
                    rec["status"] = f"error:{type(e).__name__}:{e}"[:300]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0:
                print(i, rec["status"], rec["name"][:50], flush=True)


if __name__ == "__main__":
    main()
