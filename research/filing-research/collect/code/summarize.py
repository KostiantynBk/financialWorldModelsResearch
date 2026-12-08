"""Summaries for the report: register composition, gates, and (if present) outcome signals. No prices/returns."""
import json, collections, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
reg = json.load(open(OUT / "register.json", encoding="utf-8"))["cases"]
C = collections.Counter
adm = [c for c in reg if c["admitted_investable"]]
print("cases", len(reg), "admitted", len(adm))
print("strata all", C(c["stratum"] for c in reg))
print("strata admitted", C(c["stratum"] for c in adm))
print("exchange_asof", C(c["exchange_asof"] for c in reg), "src", C(c["exchange_src"] for c in reg))
print("shell_asof", C(str(c["shell_asof"]) for c in reg), "src", C(c["shell_src"] for c in reg))
print("gates fail", C(k for c in reg for k, v in c["gates"].items() if v is False), "unknown", C(k for c in reg for k, v in c["gates"].items() if v is None))
print("timing", C(c["timing_flag"] for c in reg), "admitted", C(c["timing_flag"] for c in adm))
print("year admitted", sorted(C(c["event_date"][:4] for c in adm).items()))
print("early_stage admitted", C(c["early_stage_flag"] for c in adm), "rev missing", sum(c["rev_fy_asof"] is None for c in adm))
print("C1 early admitted", sum(1 for c in adm if c["stratum"].startswith("C1") and c["early_stage_flag"]))
print("order value stated (admitted)", sum(c["order_value_usd"] is not None for c in adm))
print("runway<12m admitted", sum(1 for c in adm if c["runway_months_est"] is not None and c["runway_months_est"] < 12))
print("prior24m financing>0 admitted", sum(1 for c in adm if c["prior24m_financing_filings"]))
p = OUT / "outcomes.json"
if p.exists():
    o = json.load(open(p))["outcomes"]
    A = [o[c["case_id"]] for c in adm]
    n = len(A)
    def cnt(f): return sum(1 for x in A if f(x))
    print(f"OUTCOME SIGNALS (admitted n={n}, 24m, later filings of same CIK)")
    print(" follow-on phrase doc", cnt(lambda x: x["followon_phrase_docs"] > 0))
    print(" product named again", cnt(lambda x: (x.get("product_mentions_24m") or {}).get("docs", 0) > 0), "of", cnt(lambda x: "product_mentions_24m" in x), "with a searchable product name")
    print(" Form 25 delisting", cnt(lambda x: x["form25_delisting"]), " Form 15", cnt(lambda x: x["form15_deregistration"]),
          " bankruptcy 1.03", cnt(lambda x: x["bankruptcy_8k_1_03"]), " deal target", cnt(lambda x: x["deal_target_signal"]),
          " listing deficiency 3.01", cnt(lambda x: x["listing_deficiency_8k_3_01"] > 0))
    print(" financing filings >0", cnt(lambda x: x["financing_filings_24m"] > 0), " unregistered equity 3.02 >0", cnt(lambda x: x["unreg_equity_8k_24m"] > 0))
    g = [x["rev_growth_x"] for x in A if x.get("rev_growth_x") is not None]
    print(" revenue ratio available", len(g), " >=1.5x", sum(v >= 1.5 for v in g), " <1x", sum(v < 1 for v in g))
    s = [x["share_count_x"] for x in A if x.get("share_count_x") is not None]
    print(" share-count ratio available", len(s), " >=1.5x", sum(v >= 1.5 for v in s))
    print(" still filing after horizon", cnt(lambda x: x["still_filing_after_horizon"]))
