"""Cache-warm submissions (all pages) + companyfacts for CIKs that have qualifying records (out/qualifying.jsonl).
Point-in-time selection happens later in enrich.py; this only fills the shared cache. No prices/outcomes.
  python -X utf8 code/prefetch_meta.py   (prints progress; 'prefetch exit' at end)"""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc, filings
ciks = sorted({json.loads(l)["cik"] for l in open(sc.OUT / "qualifying.jsonl", encoding="utf-8")})
bad = []
for i, c in enumerate(ciks):
    try:
        filings.load(c); sc.companyfacts(c)
    except Exception as e:
        bad.append((c, repr(e)[:120]))
    if i % 50 == 0:
        print(i, len(ciks), c, flush=True)
print("errors", len(bad), bad[:10])
print("prefetch exit", len(ciks))
