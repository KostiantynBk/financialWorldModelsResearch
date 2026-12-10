"""Cache-warm point-in-time enrichment for every qualifying record in out/qualifying.jsonl (superset of final triggers).
Calls the same enrich.enrich / enrich.financials used by build_combined.py; results are discarded, only the shared cache
fills. Reads only filings dated on/before each event (as-of gates); no prices or outcomes.
  SEC_UA_DECLARED=... python -X utf8 code/prewarm_enrich.py   (prints progress; 'prewarm exit' at end)"""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc, enrich as en
recs = [json.loads(l) for l in open(sc.OUT / "qualifying.jsonl", encoding="utf-8")]
seen, bad = set(), []
todo = []
for r in sorted(recs, key=lambda r: (r["cik"], r["file_date"])):
    key = (r["cik"], r["adsh"], r["file_date"])
    if key not in seen:
        seen.add(key); todo.append(key)
print("declared UA:", sc.DECLARED, "| events:", len(todo), flush=True)
for i, (cik, adsh, fd) in enumerate(todo):
    try:
        en.enrich(cik, adsh, fd); en.financials(cik, fd)
    except Exception as e:
        bad.append((cik, adsh, repr(e)[:120]))
    if i % 50 == 0:
        print(i, len(todo), cik, fd, flush=True)
print("errors", len(bad), bad[:10])
print("prewarm exit", len(todo))
