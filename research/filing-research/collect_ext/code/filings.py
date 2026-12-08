"""Per-issuer EDGAR filing history (all pages of the submissions API), as a flat list.

load_filings(cik) -> list of dicts {accessionNumber, filingDate, acceptanceDateTime, form, items, primaryDocument, size}
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc

FIELDS = ["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items", "primaryDocument", "size", "reportDate"]

def _flatten(block):
    n = len(block.get("accessionNumber", []))
    return [{k: (block.get(k) or [None] * n)[i] for k in FIELDS} for i in range(n)]

def load(cik):
    sub = sc.submissions(cik)
    rows = _flatten(sub["filings"]["recent"])
    for f in sub["filings"].get("files", []):
        rows += _flatten(sc.get_json("https://data.sec.gov/submissions/" + f["name"]))
    rows.sort(key=lambda r: (r["filingDate"] or "", r["accessionNumber"]))
    meta = {k: sub.get(k) for k in ["cik", "name", "sic", "sicDescription", "tickers", "exchanges", "formerNames",
                                    "stateOfIncorporation", "category", "entityType"]}
    return meta, rows

if __name__ == "__main__":
    import json
    ciks = sorted({json.loads(l)["cik"] for l in open(sc.OUT / "candidates.jsonl", encoding="utf-8")})
    for i, c in enumerate(ciks):
        m, rows = load(c)
        if i % 40 == 0:
            print(i, c, m["name"], len(rows), flush=True)
    print("done", len(ciks))
