"""Fetch pilot documents (PROTOCOL-TRAJ.md, Documents). Idempotent: responses are cached by URL.

  python -X utf8 fetch_docs.py            # all sample cases
Writes out/docs_index.jsonl (one row per document or skipped filing), out/form4_index.jsonl, out/holders13.jsonl.
"""
import json, re, sys
from common import sc, fl, OUT, days, add

KEY_ITEMS = {"1.01", "1.02", "1.03", "2.01", "2.02", "2.03", "2.04", "2.05", "2.06", "3.01", "3.02", "3.03",
             "4.01", "4.02", "5.01", "5.02", "7.01", "8.01"}
ITEMS_FROM = "2004-08-23"
ANNUAL = {"10-K", "10-K405", "10-KSB", "10-KSB40", "20-F", "10-KT", "10KSB", "10KSB40"}
QUARTERLY = {"10-Q", "10-QSB", "10QSB", "10-QT"}

def index_docs(cik, adsh):
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{adsh}-index.htm"
    b = sc.get(url).decode("utf-8", "replace")
    out = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", b, flags=re.S | re.I):
        cells = [re.sub(r"<[^>]+>", "", y).replace("&nbsp;", " ").strip() for y in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S | re.I)]
        href = re.findall(r'href="(/Archives/[^"]+)"', tr)
        if len(cells) >= 4 and href and cells[0].strip().isdigit():
            out.append({"seq": int(cells[0]), "desc": cells[1], "file": href[0].rsplit("/", 1)[1], "type": cells[3].upper(),
                        "url": "https://www.sec.gov" + href[0]})
    return out

def fetch(url):
    # SEC refuses legacy plain-text documents to an undeclared agent (403 "Undeclared Automated Tool"). Without a
    # declared User-Agent (per-run approval) such URLs are not requested at all, only recorded as deferred.
    if url.lower().endswith(".txt") and not sc.DECLARED:
        return None, "deferred:legacy_txt_requires_declared_ua"
    try:
        b = sc.get(url)
        return b, "ok"
    except sc.Refused as e:
        return None, "deferred:legacy_txt_requires_declared_ua" if url.endswith(".txt") else f"refused:{str(e)[:3]}"
    except Exception as e:  # logged per document; never fatal
        return None, f"error:{type(e).__name__}:{getattr(e, 'code', '')}"

def want_8k(r):
    if r["form"] != "8-K":
        return False
    if (r["filingDate"] or "") < ITEMS_FROM:
        return True
    return bool(set((r["items"] or "").split(",")) & KEY_ITEMS)

def main():
    sample = json.load(open(OUT / "pilot_sample.json"))["cases"]
    only = set(sys.argv[1:])
    di = open(OUT / "docs_index.jsonl", "w", encoding="utf-8")
    f4 = open(OUT / "form4_index.jsonl", "w", encoding="utf-8")
    h13 = open(OUT / "holders13.jsonl", "w", encoding="utf-8")
    for n, c in enumerate(sample):
        if only and c["case_id"] not in only:
            continue
        meta, rows = fl.load(c["cik"])
        win = [r for r in rows if c["window_start"] <= (r["filingDate"] or "") <= c["window_end"]]
        before = [r for r in rows if (r["filingDate"] or "") < c["trigger_date"]]
        jobs = [("8k", r) for r in win if want_8k(r)]
        ann = [r for r in before if (r["form"] or "") in ANNUAL]
        if ann:
            jobs.append(("annual", ann[-1]))
            q = [r for r in before if (r["form"] or "") in QUARTERLY and r["filingDate"] > ann[-1]["filingDate"]]
            if q:
                jobs.append(("quarterly", q[-1]))
        for kind, r in jobs:
            adsh = r["accessionNumber"]
            base = {"case_id": c["case_id"], "cik": c["cik"], "kind": kind, "form": r["form"], "items": r["items"],
                    "filing_date": r["filingDate"], "rel_trigger_days": days(c["trigger_date"], r["filingDate"]), "adsh": adsh}
            try:
                docs = index_docs(c["cik"], adsh)
            except Exception as e:
                di.write(json.dumps({**base, "doc_id": adsh, "status": f"error:index:{type(e).__name__}:{getattr(e, 'code', '')}"}) + "\n")
                continue
            sel = [d for d in docs if d["seq"] == 1 or (kind == "8k" and d["type"].startswith("EX-99"))]
            for d in sel:
                b, st = fetch(d["url"])
                di.write(json.dumps({**base, "doc_id": f"{adsh}:{d['file']}", "file_type": d["type"], "url": d["url"], "status": st,
                                     "bytes": len(b) if b else 0,
                                     "sha256": sc.hashlib.sha256(b).hexdigest() if b else None}) + "\n")
        for r in win:
            fm = r["form"] or ""
            if fm in ("4", "4/A"):
                pd = r["primaryDocument"] or ""
                raw = pd.split("/", 1)[1] if pd.startswith("xsl") and "/" in pd else pd
                row = {"case_id": c["case_id"], "cik": c["cik"], "adsh": r["accessionNumber"], "form": fm, "filing_date": r["filingDate"],
                       "rel_trigger_days": days(c["trigger_date"], r["filingDate"])}
                if raw.endswith(".xml"):
                    url = sc.doc_url(c["cik"], r["accessionNumber"], raw)
                    b, st = fetch(url)
                    row.update({"url": url, "status": st})
                else:
                    row.update({"url": None, "status": "pre_xml_not_read"})
                f4.write(json.dumps(row) + "\n")
            elif fm.startswith("SC 13D") or fm.startswith("SC 13G"):
                h13.write(json.dumps({"case_id": c["case_id"], "cik": c["cik"], "adsh": r["accessionNumber"], "form": fm,
                                      "filing_date": r["filingDate"], "rel_trigger_days": days(c["trigger_date"], r["filingDate"])}) + "\n")
        for f in (di, f4, h13):
            f.flush()
        print(n, c["case_id"], meta["name"][:30], "jobs", len(jobs), flush=True)
    print("fetch exit ok")

if __name__ == "__main__":
    main()
