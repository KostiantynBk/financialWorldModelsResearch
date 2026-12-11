"""As-filed XBRL facts per pilot case, from the CACHED company facts only (no network).

Protocol: quarterly XBRL facts with `filed` <= the step date, 2009 onward. We keep every as-filed fact whose
`filed` date lies inside the case window (evaluation cases: pre-trigger window only, window_end = trigger - 1 day),
so a downstream step at date d filters `filed <= d`. Restatements stay as separate rows (different accn/filed).

  python -I code/xbrl_q.py          -> out/xbrl_quarterly.jsonl + out/xbrl_coverage.json
"""
import hashlib, json, pathlib

BASE = pathlib.Path(__file__).resolve().parents[1]
CACHE = BASE.parent / "collect" / "cache"
OUT = BASE / "out"
MIN_FILED = "2009-01-01"
CONCEPTS = {
    "us-gaap": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet",
                "SalesRevenueServicesNet", "GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss",
                "CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
                "NetCashProvidedByUsedInOperatingActivities", "StockholdersEquity", "Liabilities",
                "WeightedAverageNumberOfSharesOutstandingBasic", "ProceedsFromIssuanceOfCommonStock"],
    "dei": ["EntityCommonStockSharesOutstanding"],
}


def cached_facts(cik):
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
    p = CACHE / (hashlib.sha256(url.encode()).hexdigest()[:40] + ".bin")
    return json.loads(p.read_bytes()) if p.exists() else None


def main():
    cases = json.load(open(BASE / "out" / "pilot_sample.json", encoding="utf-8"))["cases"]
    rows, cov = [], {}
    for c in cases:
        f = cached_facts(c["cik"])
        lo, hi = max(c["window_start"], MIN_FILED), c["window_end"]
        n = 0
        if f is not None:
            for tax, names in CONCEPTS.items():
                for name in names:
                    for unit, facts in f.get("facts", {}).get(tax, {}).get(name, {}).get("units", {}).items():
                        for x in facts:
                            if lo <= x.get("filed", "") <= hi:
                                rows.append({"case_id": c["case_id"], "split": c["split"], "concept": f"{tax}:{name}", "unit": unit,
                                             "start": x.get("start"), "end": x.get("end"), "val": x.get("val"), "fy": x.get("fy"),
                                             "fp": x.get("fp"), "form": x.get("form"), "filed": x["filed"], "accn": x.get("accn")})
                                n += 1
        cov[c["case_id"]] = {"cached": f is not None, "window": [c["window_start"], hi], "xbrl_eligible_from": lo if lo <= hi else None,
                             "facts": n, "filings": len({r["accn"] for r in rows if r["case_id"] == c["case_id"]})}
    rows.sort(key=lambda r: (r["case_id"], r["filed"], r["concept"], r["end"] or ""))
    # leakage guard: evaluation rows must be strictly before trigger
    trig = {c["case_id"]: c["trigger_date"] for c in cases if c["split"] == "evaluation"}
    bad = [r for r in rows if r["case_id"] in trig and r["filed"] >= trig[r["case_id"]]]
    assert not bad, f"{len(bad)} evaluation rows on/after trigger"
    with open(OUT / "xbrl_quarterly.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary = {"cases": len(cases), "facts_cache_present": sum(v["cached"] for v in cov.values()),
               "window_after_2009": sum(v["xbrl_eligible_from"] is not None for v in cov.values()),
               "cases_with_facts": sum(v["facts"] > 0 for v in cov.values()), "rows": len(rows), "per_case": cov,
               "note": "cache only, no requests; missing cache = never fetched or no XBRL filer (404 not cached)"}
    json.dump(summary, open(OUT / "xbrl_coverage.json", "w", encoding="utf-8"), indent=1)
    print({k: v for k, v in summary.items() if k != "per_case"})


if __name__ == "__main__":
    main()
