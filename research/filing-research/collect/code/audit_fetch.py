"""Auditor helper: fetch an SEC URL through the polite client (cache + receipts) and print readable text.
Usage:
  python -I code/audit_fetch.py text URL [START] [LEN]      -> tag-stripped text slice (default 0, 6000 chars)
  python -I code/audit_fetch.py find URL REGEX [WIDTH]      -> each regex hit with +/-WIDTH chars (default 600)
  python -I code/audit_fetch.py filings CIK [FROM] [TO]     -> list filings (date form accession primaryDoc) in date range
Only sec.gov / data.sec.gov URLs are allowed.
"""
import sys, re, html, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc
import filings as fl

def text(url):
    assert re.match(r"https://(www\.)?(sec\.gov|data\.sec\.gov)/", url), "sec.gov only"
    b = sc.get(url)
    t = b.decode("utf-8", "replace")
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", html.unescape(t).replace("\xa0", " "))

cmd = sys.argv[1]
if cmd == "text":
    t = text(sys.argv[2]); a = int(sys.argv[3]) if len(sys.argv) > 3 else 0; n = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
    print(f"[{len(t)} chars total]"); print(t[a:a + n])
elif cmd == "find":
    t = text(sys.argv[2]); w = int(sys.argv[4]) if len(sys.argv) > 4 else 600
    hits = list(re.finditer(sys.argv[3], t, re.I))
    print(f"[{len(hits)} hits]")
    for m in hits[:8]:
        print("---", m.start()); print(t[max(0, m.start() - w): m.end() + w])
elif cmd == "filings":
    meta, rows = fl.load(sys.argv[2])
    lo = sys.argv[3] if len(sys.argv) > 3 else "0"; hi = sys.argv[4] if len(sys.argv) > 4 else "9"
    print(json.dumps({k: meta.get(k) for k in ("name", "sic", "sicDescription")}))
    for r in rows:
        if lo <= (r["filingDate"] or "") <= hi:
            print(r["filingDate"], r["form"], r["accessionNumber"], r.get("primaryDocument"), r.get("items") or "")
