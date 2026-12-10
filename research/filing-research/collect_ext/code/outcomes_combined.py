"""Combined register outcomes (run only after SEAL-combined.json exists; PROTOCOL-EXT.md "Outcomes"): same logic as the
pilot's code/outcomes.py — business/corporate follow-up from later SEC filings of the same CIK.
8-K item codes (1.03, 3.01, 3.02, 5.01) exist only for 8-Ks filed from 2004-08-23; "items_regime" marks windows that start
earlier, where those item-based signals are structurally missing (None), not zero.
Run with SEC_UA_DECLARED set (amendment 1A).

No prices or shareholder returns. Signals, not final labels. Horizon = 24 months after event filing date.
Output: out/outcomes_combined.json  {case_id: {...}}
"""
import json, re, sys, pathlib, datetime as dt, hashlib, urllib.error
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc
import enrich as en
import filings as fl

H = 730
ITEMS_FROM = "2004-08-23"
FIN = en.FIN_FORMS
FOLLOW = ['"follow-on order"', '"repeat order"', '"second order"', '"additional order"', '"reorder"', '"follow-on orders"', '"repeat orders"']

def add(d, days):
    return (dt.date.fromisoformat(d) + dt.timedelta(days=days)).isoformat()

def fact_window(facts, tags, lo_end, hi_filed, unit="USD", duration="FY"):
    best = None
    for tag in tags:
        for ns in ("us-gaap", "dei"):
            node = facts.get("facts", {}).get(ns, {}).get(tag)
            if not node:
                continue
            for v in node.get("units", {}).get(unit, []):
                if v.get("filed", "9") > hi_filed or v["end"] < lo_end:
                    continue
                if duration:
                    if "start" not in v:
                        continue
                    d = (dt.date.fromisoformat(v["end"]) - dt.date.fromisoformat(v["start"])).days
                    if not 330 <= d <= 400:
                        continue
                elif "start" in v:
                    continue
                key = (v["end"], v["filed"])
                if best is None or key > best[0]:
                    best = (key, {"val": v["val"], "end": v["end"], "filed": v["filed"], "tag": tag})
    return best[1] if best else None

def main():
    seal = json.load(open(sc.OUT / "SEAL-combined.json"))
    body = (sc.OUT / "register_combined.json").read_text(encoding="utf-8")
    assert hashlib.sha256(body.encode()).hexdigest() == seal["register_sha256"], "register changed after seal"
    reg = json.loads(body)["cases"]
    out = {}
    n_err = [0]
    for i, c in enumerate(reg):
        ev, end = c["event_date"], add(c["event_date"], H)
        meta, rows = fl.load(c["cik"])
        after = [r for r in rows if ev < (r["filingDate"] or "") <= end]
        later = [r for r in rows if (r["filingDate"] or "") > end]
        first = lambda pred: next((r["filingDate"] for r in after if pred(r)), None)
        items_ok = ev >= ITEMS_FROM
        o = {
            "horizon_end": end,
            "form25_delisting": first(lambda r: (r["form"] or "").startswith("25")),
            "form15_deregistration": first(lambda r: (r["form"] or "").startswith("15")),
            "items_regime": "8k_items_full" if items_ok else ("8k_items_partial" if end >= ITEMS_FROM else "8k_items_none"),
            "bankruptcy_8k_1_03": first(lambda r: r["form"] == "8-K" and "1.03" in (r["items"] or "")),
            "listing_deficiency_8k_3_01": sum(1 for r in after if r["form"] == "8-K" and "3.01" in (r["items"] or "")) if items_ok else None,
            "deal_target_signal": first(lambda r: (r["form"] or "") in ("DEFM14A", "PREM14A", "SC 14D9", "DEFM14C")),
            "change_of_control_8k_5_01": first(lambda r: r["form"] == "8-K" and "5.01" in (r["items"] or "")),
            "financing_filings_24m": sum(1 for r in after if FIN.match(r["form"] or "")),
            "unreg_equity_8k_24m": sum(1 for r in after if r["form"] == "8-K" and "3.02" in (r["items"] or "")) if items_ok else None,
            "still_filing_after_horizon": bool(later),
            "last_filing_date": rows[-1]["filingDate"] if rows else None,
        }
        f = sc.companyfacts(c["cik"])
        if f:
            r1 = fact_window(f, en.REV, add(ev, 365), add(ev, 900))
            s1 = fact_window(f, ["EntityCommonStockSharesOutstanding"], add(ev, 640), add(ev, 820), unit="shares", duration=None)
            o["rev_fy_after"] = r1
            o["rev_growth_x"] = round(r1["val"] / c["rev_fy_asof"], 2) if r1 and c["rev_fy_asof"] else None
            o["shares_after"] = s1
            o["share_count_x"] = round(s1["val"] / c["shares_out_asof"], 2) if s1 and c["shares_out_asof"] else None
        fol, ferr = [], []
        for p in FOLLOW:
            try:
                hits = sc.efts_all(p, add(ev, 1), end, forms=None, ciks=c["cik"].zfill(10), cap=200)
            except urllib.error.HTTPError as e:  # amendment 4: persistent EFTS 5xx after bounded retries -> unknown, not zero
                if e.code < 500:
                    raise
                ferr.append(p); n_err[0] += 1
                continue
            for h in hits:
                s = h["_source"]
                fol.append({"date": s["file_date"], "form": s["form"], "file_type": s["file_type"], "phrase": p,
                            "url": sc.doc_url(c["cik"], h["_id"].split(":")[0], h["_id"].split(":")[1])})
        fol.sort(key=lambda x: x["date"])
        n_fol = len({x["url"] for x in fol})
        # a failed phrase leaves a zero count unknown (None); a positive count stays a valid lower bound
        o["followon_phrase_docs"] = None if (ferr and n_fol == 0) else n_fol
        o["followon_query_errors"] = ferr
        o["followon_first"] = fol[0] if fol else None
        prod = c.get("product") or ""
        if prod and re.search(r"[A-Z][A-Za-z0-9]*[A-Z0-9]|[A-Z][a-z]+\d|®|™", prod) and len(prod.split()) <= 5:
            name = re.sub(r"[®™\"]", "", prod).strip()
            try:
                hits = sc.efts_all(f'"{name}"', add(ev, 1), end, forms=None, ciks=c["cik"].zfill(10), cap=300)
                o["product_mentions_24m"] = {"query": name, "docs": len(hits),
                                             "forms": sorted({h["_source"]["form"] for h in hits})}
            except urllib.error.HTTPError as e:  # amendment 4
                if e.code < 500:
                    raise
                n_err[0] += 1
                o["product_mentions_24m"] = {"query": name, "docs": None, "forms": None, "error": f"HTTP {e.code}"}
        out[c["case_id"]] = o
        if i % 15 == 0:
            print(i, c["case_id"], c["name_asof"][:35], o["followon_phrase_docs"], o.get("rev_growth_x"), flush=True)
    json.dump({"computed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "register_sha256": seal["register_sha256"],
               "efts_query_errors": n_err[0], "outcomes": out}, open(sc.OUT / "outcomes_combined.json", "w"), indent=1)
    print("done", len(out), "efts_query_errors", n_err[0])

if __name__ == "__main__":
    main()
