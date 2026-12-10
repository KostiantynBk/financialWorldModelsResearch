"""Summaries for REPORT-EXT.md: combined register composition by split/period, gates, timing, early-stage/core, and
(if out/outcomes_combined.json exists) outcome signals for admitted and core cases by split. No prices/returns.

  python -I code/summarize_combined.py [--draft]     (--draft reads out/combined_draft.json instead of the sealed register)
"""
import json, collections, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
C = collections.Counter
SPLITS = ("development", "evaluation")


def period(d):
    y = int(d[:4])
    return "2001-09" if y <= 2009 else "2010-17" if y <= 2017 else "2018-22" if y <= 2022 else "2023-24"


def main():
    src = OUT / ("combined_draft.json" if "--draft" in sys.argv else "register_combined.json")
    reg = json.load(open(src, encoding="utf-8"))["cases"]
    adm = [c for c in reg if c["admitted_investable"]]
    core = [c for c in reg if c["core"]]
    print("source", src.name, "| cases", len(reg), "admitted", len(adm), "core", len(core))
    for s in SPLITS:
        rs = [c for c in reg if c["split"] == s]
        print(f" {s}: cases {len(rs)} admitted {sum(c['admitted_investable'] for c in rs)} core {sum(c['core'] for c in rs)}")
    for p in ("2001-09", "2010-17", "2018-22", "2023-24"):
        rs = [c for c in reg if period(c["event_date"]) == p]
        print(f" period {p}: cases {len(rs)} admitted {sum(c['admitted_investable'] for c in rs)} core {sum(c['core'] for c in rs)}")
    print("source (pilot/ext)", C(c["source"] for c in reg), "admitted", C(c["source"] for c in adm))
    print("strata all", dict(C(c["stratum"] for c in reg)))
    print("strata admitted", dict(C(c["stratum"] for c in adm)))
    print("exchange_asof", dict(C(str(c["exchange_asof"]) for c in reg)))
    print("exchange_src", dict(C(str(c["exchange_src"]).split("_")[0] for c in reg)))
    print("shell_asof", dict(C(str(c["shell_asof"]) for c in reg)), "src", dict(C(str(c["shell_src"]) for c in reg)))
    print("gates fail", dict(C(k for c in reg for k, v in c["gates"].items() if v is False)),
          "unknown", dict(C(k for c in reg for k, v in c["gates"].items() if v is None)))
    print("timing all", dict(C(c["timing_flag"] for c in reg)), "admitted", dict(C(c["timing_flag"] for c in adm)),
          "core", dict(C(c["timing_flag"] for c in core)))
    print("year admitted", sorted(C(c["event_date"][:4] for c in adm).items()))
    print("year core", sorted(C(c["event_date"][:4] for c in core).items()))
    print("early_stage admitted", dict(C(str(c["early_stage_flag"]) for c in adm)),
          "rev source admitted", dict(C(str(c["rev_src"]).split("_")[0] for c in adm)),
          "text_fin_status admitted", dict(C(str(c["text_fin_status"]) for c in adm)))
    print("pilot issuers moved to development", sum(1 for c in reg if c["pilot_case_id"] and c["split"] == "development"),
          "pilot triggers changed", sum(1 for c in reg if c["pilot_trigger_changed"]))
    print("order value stated (core)", sum(c["order_value_usd"] is not None for c in core),
          "runway<12m (core)", sum(1 for c in core if c["runway_months_est"] is not None and c["runway_months_est"] < 12),
          "prior24m financing>0 (core)", sum(1 for c in core if c["prior24m_financing_filings"]))
    p = OUT / "outcomes_combined.json"
    if "--draft" in sys.argv or not p.exists():
        return
    o = json.load(open(p))["outcomes"]
    for label, group in (("admitted", adm), ("core", core)):
        for s in SPLITS:
            A = [o[c["case_id"]] for c in group if c["split"] == s]
            n = len(A)
            cnt = lambda f: sum(1 for x in A if f(x))
            full = [x for x in A if x["items_regime"] == "8k_items_full"]
            print(f"OUTCOME SIGNALS {label} {s} n={n} (24m, later filings of same CIK; item-code signals only where 8-K items exist: {len(full)})")
            print("  follow-on phrase doc", cnt(lambda x: (x["followon_phrase_docs"] or 0) > 0),
                  "unknown(search error)", cnt(lambda x: x["followon_phrase_docs"] is None),
                  "| product named again", cnt(lambda x: ((x.get("product_mentions_24m") or {}).get("docs") or 0) > 0), "of",
                  cnt(lambda x: "product_mentions_24m" in x),
                  "unknown", cnt(lambda x: "product_mentions_24m" in x and x["product_mentions_24m"]["docs"] is None))
            print("  Form 25", cnt(lambda x: x["form25_delisting"]), "| Form 15", cnt(lambda x: x["form15_deregistration"]),
                  "| deal target", cnt(lambda x: x["deal_target_signal"]),
                  "| bankruptcy 1.03", sum(1 for x in full if x["bankruptcy_8k_1_03"]),
                  "| deficiency 3.01", sum(1 for x in full if (x["listing_deficiency_8k_3_01"] or 0) > 0), f"(of {len(full)})")
            print("  financing filings >0", cnt(lambda x: x["financing_filings_24m"] > 0),
                  "| unreg equity 3.02 >0", sum(1 for x in full if (x["unreg_equity_8k_24m"] or 0) > 0), f"(of {len(full)})")
            g = [x["rev_growth_x"] for x in A if x.get("rev_growth_x") is not None]
            print("  revenue ratio available", len(g), ">=2x", sum(v >= 2 for v in g), ">=1.5x", sum(v >= 1.5 for v in g), "<1x", sum(v < 1 for v in g))
            sh = [x["share_count_x"] for x in A if x.get("share_count_x") is not None]
            print("  share-count ratio available", len(sh), ">=1.5x", sum(v >= 1.5 for v in sh),
                  "| still filing after horizon", cnt(lambda x: x["still_filing_after_horizon"]))


if __name__ == "__main__":
    main()
