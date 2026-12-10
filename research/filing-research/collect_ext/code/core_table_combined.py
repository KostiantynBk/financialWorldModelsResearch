"""Core reference class table for REPORT-EXT.md (sealed combined register only).

  python -I code/core_table_combined.py   -> out/core_cases_combined.md

Table A: decision-time fields only (as filed on or before the event filing date).
Table B: post-seal 24-month signals from out/outcomes_combined.json (only if it exists) - signals, not labels; no prices.
"""
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"


def m(v):
    return "—" if v is None else f"{v / 1e6:,.1f}"


def cell(s, n=90):
    s = (s or "").replace("|", "/").replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def main():
    R = json.load(open(OUT / "register_combined.json", encoding="utf-8"))
    core = sorted((c for c in R["cases"] if c["core"]), key=lambda c: (c["split"] != "development", c["event_date"]))
    L = [f"# Core reference class — combined register (sealed {R['sealed_at_utc'][:19]}Z)", "",
         f"{len(core)} cases: admitted (major US exchange as filed, not an as-filed shell, operating SIC) × C1 first commercial "
         "commitment (first order for a new product, first commercial delivery, design win) × early stage (as-filed annual "
         "revenue < $50M or none). Split by event filing date: development ≤ 2017, evaluation ≥ 2018. Revenue source: "
         "`xbrl` = company facts filed on or before the event; `text` = validated text read of the latest annual/periodic "
         "report filed on or before the event (amendments 2–3).", "",
         "## A. Decision-time fields", "",
         "| Case | Split | Event filed | Company (as filed) | Exch. | Stratum | Timing | Rev. FY $M (src) | Cash $M | Product / customer |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in core:
        pc = (c.get("product") or "") + (" / " + c["customer"] if c.get("customer") else "")
        L.append(f"| {c['case_id']} | {c['split'][:3]} | {c['event_date']} | {cell(c['name_asof'], 40)} | {c['exchange_asof']} | "
                 f"{c['stratum'].replace('C1_', '')} | {c['timing_flag']} | {m(c['rev_fy_asof'])} ({str(c['rev_src']).split('_')[0]}) | "
                 f"{m(c['cash_asof'])} | {cell(pc, 70)} |")
    p = OUT / "outcomes_combined.json"
    if p.exists():
        O = json.load(open(p, encoding="utf-8"))["outcomes"]
        L += ["", "## B. Post-seal signals (24 months after the event filing; later SEC filings of the same CIK; not labels, no prices)", "",
              "| Case | Follow-on docs | Rev. × next FY | Shares × | Financing filings | Deficiency 8-K 3.01 | Form 25 | Form 15 | Bankr. 8-K 1.03 | Still filing | 8-K items |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in core:
            o = O.get(c["case_id"], {})
            f = lambda k: "—" if o.get(k) is None else str(o[k])
            L.append(f"| {c['case_id']} | {f('followon_phrase_docs')} | {f('rev_growth_x')} | {f('share_count_x')} | "
                     f"{f('financing_filings_24m')} | {f('listing_deficiency_8k_3_01')} | {f('form25_delisting')} | "
                     f"{f('form15_deregistration')} | {f('bankruptcy_8k_1_03')} | {f('still_filing_after_horizon')} | "
                     f"{f('items_regime').replace('8k_items_', '')} |")
    (OUT / "core_cases_combined.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("core rows", len(core), "outcomes table", p.exists())


if __name__ == "__main__":
    main()
