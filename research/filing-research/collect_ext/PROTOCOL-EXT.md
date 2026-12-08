# Extension protocol — early-commercialization cases 2001–2024 (frozen 8 Dec 2026 ~12:20 GMT+1, before any new search result)

**Authorised by Constantin, 8 Dec 2026 12:10 ("Start it")**, after the pilot report (`../collect/REPORT.md`) and a count-only probe (`../collect/out/scale_probe_counts.json`). Only hit counts per phrase and period have been seen for the new periods. Collection only: no prices, returns, models, trades, Arena, Git or publication.

## Purpose
Grow the comparable reference class (early external commercial validation of a product, as dated in a company's own 8-K) from the pilot's 158 cases / 123 admitted / 35 core to a size that supports separate development and evaluation sets, with an issuer-level time split decided now.

## Unchanged from the pilot (PROTOCOL.md + amendments 1, 2, 3, 3b)
- Source: SEC EDGAR full-text search, form 8-K (incl. exhibits). The same 28 phrases (lanes C/P) are taken verbatim from `../collect/out/efts_hits_raw.json`. Generic research User-Agent, no personal contact, ≤ ~4 req/s, no names, tickers, product terms or outcomes as inputs.
- Deterministic fetch and prefilter (`code/discover.py`, `code/prefilter.py`), unchanged.
- LLM reader extraction. The schema, nine event types and verbatim-quote rule are unchanged. **The reader prompt is saved verbatim in `EXTRACT_PROMPT.md`**; it is the pilot's relaunch prompt.
- Admission rule 1, freshness gate (**prompt saved in `TIMING_PROMPT.md`**), one trigger per issuer (earliest announced_now, C1 preferred, else earliest unclear flagged), point-in-time gates with the corrected parsers (exchange normalisation, periodic-body fallback, iXBRL shell format attribute, both checkbox layouts, revenue tie-break), strata, early-stage flag (< $50M as-filed annual revenue or none).

## New periods
8-K filed **2001-01-01 → 2017-12-31** and **2023-01-01 → 2024-12-31**. The pilot already covers 2018–2022, and its verified records and timing labels are reused unchanged. 2024 events still have 24 months of follow-up by Dec 2026.

## Combined register and time split (decided now)
- All qualifying records 2001–2024 (pilot + extension) are pooled before trigger selection, so each issuer appears **once**, at its earliest fresh qualifying event.
- **Development set:** trigger date ≤ 2017-12-31. **Evaluation set:** trigger date ≥ 2018-01-01. Issuers are therefore disjoint across sets.
- A pilot issuer whose earliest trigger turns out to be pre-2018 moves to development; this is reported.
- The pilot's 2018–2022 business-signal aggregates have been viewed, so evaluation-set **business** signals are not blind. No price or return outcome has been viewed for any set.

## Pre-XBRL financial context (new)
XBRL company facts rarely exist before ~2009–2011. For admitted cases without an as-filed XBRL revenue, the latest 10-K (else 10-KSB/20-F/10-Q) filed **on/before** the event is fetched. Windows around income-statement and balance-sheet captions go to an LLM reader that records annual revenue, period end, cash, and the verbatim line quoted. Values are accepted only when the quote contains the number. This feeds only the early-stage flag and context, not the gates. Missing stays missing.

## Outcomes (after the combined seal)
Same as the pilot (`code/outcomes.py`): later filings of the same CIK within 24 months. Revenue ratios use XBRL where available, otherwise they are left missing.

## Audits
- Blind event-reading audit on a random sample of admitted and rejected extension records, stratified by period (2001–09, 2010–17, 2023–24).
- Blind gate audit on a random sample of extension cases.
- Blind check of a sample of text-read pre-XBRL financials.

## Known extra limitations of older periods
- Pre-2005 covers have no shell checkbox, so the shell status stays unknown (not a failure).
- Older 8-Ks and 10-Ks may be plain text.
- Exchange names changed over time (AMEX → NYSE MKT/NYSE American, Nasdaq SmallCap → Capital Market). These are normalised to Nasdaq / NYSE / NYSE American.
- Survivorship: EDGAR keeps filings of dead companies, so failures stay in the frame.
