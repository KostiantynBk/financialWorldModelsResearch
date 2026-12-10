"""Offline red-flag scan of the sealed combined register (cache only; any cache miss raises, so no SEC request is made).

Per case: integrity-related filing events from the company's own EDGAR history, split into
  BEFORE = 24 months up to the day before the event filing (as-of, usable at decision time)
  AFTER  = event filing + 1 day .. +24 months (outcome only; not usable at decision time)
Flags: 8-K item 4.02 (non-reliance on prior financials = restatement), 8-K 4.01 (auditor change), NT 10-K/NT 10-Q
(late periodic report), 8-K 5.06 (change in shell status = reverse-merger completion, any time before the event),
REVOKED (Exchange Act 12(j) registration revocation), name changes in the 5 years before the event, business address
country. Output: legit/redflags.json and a printed summary. Reads no prices.
"""
import json, sys, pathlib, datetime as dt, collections as C
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc

def cache_only(url, **kw):
    p = sc._key(url)
    if not p.exists():
        raise RuntimeError("cache miss (offline scan): " + url)
    return p.read_bytes()
sc.get = cache_only
import filings as fl

US = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR".split())
def add(d, n): return (dt.date.fromisoformat(d) + dt.timedelta(days=n)).isoformat()

reg = json.load(open(sc.OUT / "register_combined.json", encoding="utf-8"))["cases"]
out = {}
for c in reg:
    ev = c["event_date"]; lo, hi = add(ev, -730), add(ev, 730)
    sub = sc.get_json(f"https://data.sec.gov/submissions/CIK{int(c['cik']):010d}.json")
    meta, rows = fl.load(c["cik"])
    bef = [r for r in rows if lo <= (r["filingDate"] or "") < ev]
    aft = [r for r in rows if ev < (r["filingDate"] or "") <= hi]
    allbef = [r for r in rows if (r["filingDate"] or "") < ev]
    it = lambda rs, code: sum(1 for r in rs if (r["form"] or "").startswith("8-K") and code in (r["items"] or "").split(","))
    nt = lambda rs: sum(1 for r in rs if (r["form"] or "").startswith("NT 10"))
    addr = ((sub.get("addresses") or {}).get("business") or {})
    country = addr.get("stateOrCountry")
    names = [n for n in (sub.get("formerNames") or []) if (n.get("to") or "")[:10] and add(ev, -1826) <= n["to"][:10] < ev]
    out[c["case_id"]] = {
        "restatement_4_02_before": it(bef, "4.02"), "restatement_4_02_after": it(aft, "4.02"),
        "auditor_change_4_01_before": it(bef, "4.01"), "auditor_change_4_01_after": it(aft, "4.01"),
        "late_filing_nt_before": nt(bef), "late_filing_nt_after": nt(aft),
        "reverse_merger_5_06_ever_before": it(allbef, "5.06"),
        "revoked_ever": any((r["form"] or "") == "REVOKED" for r in rows),
        "revoked_date": next((r["filingDate"] for r in rows if (r["form"] or "") == "REVOKED"), None),
        "name_changes_5y_before": len(names),
        "business_country": country, "non_us_address": bool(country) and country not in US,
        "china_hk_address": country in ("F4", "K3"),
    }
json.dump(out, open(sc.ROOT / "legit" / "redflags.json", "w"), indent=1)

def summ(label, cases):
    O = [out[c["case_id"]] for c in cases]; n = len(O)
    cnt = lambda f: sum(1 for x in O if f(x))
    print(f"{label} n={n}")
    print("  AS-OF (24m before): restatement 4.02", cnt(lambda x: x["restatement_4_02_before"]), "| auditor change 4.01", cnt(lambda x: x["auditor_change_4_01_before"]),
          "| late filing NT", cnt(lambda x: x["late_filing_nt_before"]), "| reverse-merger 5.06 ever", cnt(lambda x: x["reverse_merger_5_06_ever_before"]),
          "| name change 5y", cnt(lambda x: x["name_changes_5y_before"]), "| non-US address", cnt(lambda x: x["non_us_address"]), "| China/HK", cnt(lambda x: x["china_hk_address"]))
    print("  AFTER (24m): restatement 4.02", cnt(lambda x: x["restatement_4_02_after"]), "| auditor change 4.01", cnt(lambda x: x["auditor_change_4_01_after"]),
          "| late filing NT", cnt(lambda x: x["late_filing_nt_after"]), "| registration REVOKED (any time)", cnt(lambda x: x["revoked_ever"]))
    print("  any as-of flag (4.02/NT/5.06/China-HK)", cnt(lambda x: x["restatement_4_02_before"] or x["late_filing_nt_before"] or x["reverse_merger_5_06_ever_before"] or x["china_hk_address"]))

adm = [c for c in reg if c["admitted_investable"]]; core = [c for c in reg if c["core"]]
for s in ("development", "evaluation"):
    summ(f"ADMITTED {s}", [c for c in adm if c["split"] == s])
    summ(f"CORE {s}", [c for c in core if c["split"] == s])
summ("NOT ADMITTED (all)", [c for c in reg if not c["admitted_investable"]])
