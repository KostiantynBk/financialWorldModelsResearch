"""Descriptive statistics for REPORT-TRAJ.md (run from traj base dir after merge.py events sonnet). Local files only.

  python -X utf8 -I code/report_stats.py   -> out/report_stats.json (+ printed summary)
No prices or outcomes are read; counts describe what the readers extracted and what was collected.
"""
import collections as C, json, pathlib, statistics as st

BASE = pathlib.Path(__file__).resolve().parents[1]
OUT = BASE / "out"


def jl(name):
    p = OUT / name
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def era(d):
    return "pre-2004-08-23" if d < "2004-08-23" else ("2004-09" if d < "2010-01-01" else "2010+")


def main():
    sample = json.load(open(OUT / "pilot_sample.json", encoding="utf-8"))["cases"]
    split = {c["case_id"]: c["split"] for c in sample}
    ev = jl("events.jsonl")
    docs = jl("docs_index.jsonl")
    req = jl("requests.jsonl")
    f4 = jl("form4.jsonl")
    f4i = jl("form4_index.jsonl")
    h13 = jl("holders13.jsonl")
    prof = jl("profiles.jsonl")
    allev = [(r, e) for r in ev for e in r["events"]]
    s = {}
    s["collection"] = {
        "cases": len(sample), "by_split": dict(C.Counter(split.values())),
        "documents_indexed": len(docs), "documents_by_kind": dict(C.Counter(d["kind"] for d in docs)),
        "documents_by_status": dict(C.Counter(d["status"] for d in docs)),
        "eightk_filings_ok": len({d["adsh"] for d in docs if d["kind"] == "8k" and d["status"] == "ok"}),
        "eightk_filings_any_deferred": len({d["adsh"] for d in docs if d["kind"] == "8k" and d["status"] != "ok"}),
        "requests": len(req), "requests_by_status": dict(C.Counter(str(r["status"]) for r in req)),
        "requests_cached": sum(1 for r in req if r.get("cached")),
        "form4_filings_indexed": len(f4i), "form4_index_status": dict(C.Counter(r.get("status") for r in f4i)),
        "form4_transactions": len(f4), "form4_tx_by_code": dict(C.Counter(r["code"] for r in f4).most_common(8)),
        "form4_cases": len({r["case_id"] for r in f4}),
        "holders13_filings": len(h13), "holders13_by_form": dict(C.Counter(r["form"] for r in h13)),
        "holders13_cases": len({r["case_id"] for r in h13}),
        "profiles": len(prof), "profile_stages": dict(C.Counter(p["stage"] for p in prof)),
    }
    if ev:
        per_f = [len(r["events"]) for r in ev]
        per_case = C.Counter(r["case_id"] for r in ev)
        ev_case = C.Counter(r["case_id"] for r, _ in allev)
        s["events"] = {
            "filings": len(ev), "events": len(allev), "filings_with_no_event": sum(1 for n in per_f if n == 0),
            "events_per_filing_mean": round(st.mean(per_f), 2), "events_per_filing_median": st.median(per_f), "events_per_filing_max": max(per_f),
            "filings_by_source": dict(C.Counter(r["source"] for r in ev)),
            "filings_by_era": dict(C.Counter(era(r["filing_date"]) for r in ev)),
            "events_by_era": dict(C.Counter(era(r["filing_date"]) for r, _ in allev)),
            "filings_by_split": dict(C.Counter(r["split"] for r in ev)),
            "pre_trigger_filings": sum(1 for r in ev if r["rel_trigger_days"] < 0),
            "cases_with_filings": len(per_case), "filings_per_case_median": st.median(per_case.values()),
            "filings_per_case_range": [min(per_case.values()), max(per_case.values())],
            "events_per_case_range": [min(ev_case.values()), max(ev_case.values())] if ev_case else None,
            "by_type": dict(C.Counter(e["type"] for _, e in allev).most_common()),
            "by_status": dict(C.Counter(e["status"] for _, e in allev).most_common()),
            "by_counterparty": dict(C.Counter(e["counterparty"] for _, e in allev).most_common()),
            "by_confidence": dict(C.Counter(e["confidence"] for _, e in allev).most_common()),
            "with_amount": sum(1 for _, e in allev if e["amount_usd"] is not None),
            "first_of_kind_true": sum(1 for _, e in allev if e["first_of_kind"] is True),
            "first_of_kind_false": sum(1 for _, e in allev if e["first_of_kind"] is False),
            "planned_with_timing": sum(1 for _, e in allev if e["status"] == "planned" and e["target_timing"]),
            "planned": sum(1 for _, e in allev if e["status"] == "planned"),
            "type_by_status": {t: dict(C.Counter(e["status"] for _, e in allev if e["type"] == t)) for t in
                               ("order_or_contract", "delivery_or_shipment", "production_or_capacity", "product_launch_or_availability",
                                "regulatory_or_certification", "delay_setback_or_loss", "financing_equity", "financing_debt")},
        }
    json.dump(s, open(OUT / "report_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
