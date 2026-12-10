# Early-commercialization case collection, 2001–2024: extension report

**Session** `261207-fresh-dune` (Claude Max / Opus 5.5 orchestration; Sonnet readers; Opus auditors) · **8–10 Dec 2026** · extends the 2018–22 pilot ([`../collect/REPORT.md`](../collect/REPORT.md)). Authorised by Constantin on 8 Dec 2026 at 12:10 GMT+1.
**Scope:** collection only. No prices, returns, models, fits, trades, Arena entries, Git or publication. Only public SEC EDGAR was used. Constantin approved a declared SEC User-Agent with his contact address for this run only (amendment 1A). It was passed at run time through an environment variable and isn't in any file, log or output.

## Result in one paragraph
The pilot used the same name-free, event-first SEC pipeline on 2018–22. Running it on 8-Ks filed 2001–17 and 2023–24 grew the sealed register from 158 to **709 issuer cases**: **467** pass point-in-time investability gates and **112** form the early-stage core (a first commercial order, delivery or design win for a product, announced by a company with as-filed annual revenue under $50M). Each issuer appears once, at its earliest fresh trigger, which gives an issuer-disjoint time split fixed before collection:
- **Development** (≤ 2017): 505 cases, 303 admitted, **70 core**.
- **Evaluation** (≥ 2018): 204 cases, 164 admitted, **42 core**.

Each case carries a dated, verbatim-checked quote, the source URL, the EDGAR acceptance time and as-filed financial context. Before XBRL, that context comes from quote-checked figures read from the latest 10-K. Blind Opus audits of the extension sample confirmed **25/30** admitted triggers and **0/15** false rejections in event reading, **20/21** gate decisions, and **12/12** text-read revenues and early-stage flags. Business and financing follow-up signals for 24 months were computed after the seal, with zero unresolved search errors. No prices or returns were used.

Two weaknesses remain. The evaluation core contains one audited non-commercial case (Perspective Therapeutics). In the development set, next-year revenue can be compared for only 20 of the 70 core cases, because XBRL revenue is missing before about 2009.

## Pipeline and funnel (extension periods: 8-K filed 2001–2017 and 2023–2024)
| Stage | Output |
|---|---|
| Discovery: EDGAR full-text search with the pilot's 28 phrases unchanged, 8-K and exhibits | **2,775 documents** |
| Fetch windows (±800 characters around each phrase) | 2,614 read; 153 skipped (non-text or file type), 6 errors, 2 oversize |
| Deterministic prefilter (unchanged): drop SIC 6770 blank checks, contract/charter/underwriting exhibits, boilerplate neighbourhoods | 2,025 documents / **2,365 matches** / 1,006 filers |
| LLM reader extraction (prompt saved verbatim in `EXTRACT_PROMPT.md`; verbatim quote must be in the source window) | 2,365/2,365 records; quotes 2,361 exact + 4 punctuation-normalised |
| Admission rule 1 (completed milestone, filer is the supplier) | **1,272 qualifying records / 624 issuers** |
| Freshness gate (prompt saved verbatim in `TIMING_PROMPT.md`) | 1,094 announced_now · 92 historical · 86 unclear |
| Pool with the pilot's 352 qualifying records; one earliest fresh trigger per issuer | **709 issuer cases** (36 issuers dropped because they had only recaps) |
| Point-in-time gates (major US exchange as filed, not an as-filed shell, operating SIC) | **467 admitted** (Nasdaq 315, NYSE 108, NYSE American 44). Not admitted: 129 OTC, 43 no 12(b) listing, 66 listing unresolved, 4 as-filed shells with a major listing |
| Text-read financials for admitted cases with no as-filed XBRL revenue (prompt `FIN_PROMPT.md`) | 248 needed: 230 read (217 revenue reported, 7 zero, 6 not found), 18 had no usable report |
| Core: C1 first commercial commitment × early stage (as-filed annual revenue < $50M or none) | **112** |

SEC traffic across the extension run: 12,624 logged requests from 8 to 10 Dec (www 6,084; full-text search 4,271; data API 2,269). 11,401 returned HTTP 200. Of the 1,125 404s, 1,076 were company-facts probes for filers that have no XBRL, an expected result for pre-XBRL companies, and 49 were missing legacy .txt files. The 10 403s were the 9 undeclared-agent refusals before amendment 1A plus 1 document. All 88 5xx responses were transient: retries recovered every one in the final outcome run. No block or rate-limit response was received. The log contains no User-Agent value.

## Register and time split (sealed)
Seal: `out/SEAL-combined.json`, register sha256 `27d178d510e7f20ac75a464ebab1d8cf9cf4fdeeb89864f161d541daf403925a` (2026-12-09 19:12:13 UTC). Earlier drafts v1–v3 are kept beside it.

| | Cases | Admitted | Core |
|---|---|---|---|
| **Development** (trigger ≤ 2017) | 505 | 303 | **70** |
| **Evaluation** (trigger ≥ 2018) | 204 | 164 | **42** |
| 2001–09 | 293 | 177 | 44 |
| 2010–17 | 212 | 126 | 26 |
| 2018–22 (pilot period) | 137 | 105 | 29 |
| 2023–24 | 67 | 59 | 13 |

- **Issuers are disjoint across the sets.** Each issuer appears once, at its earliest fresh qualifying event. Twenty pilot issuers had an earlier qualifying event before 2018, so they moved to development; 21 pilot triggers changed in total.
- **Core composition.**
  - Development: 48 first orders for a new product, 19 first commercial deliveries, 3 design wins. Nasdaq 59, NYSE American 10, NYSE 1. 66 announced_now and 4 unclear.
  - Evaluation: 29, 12 and 1 respectively. Nasdaq 33, NYSE 5, NYSE American 4. All 42 announced_now.
  - Evaluation core is 29 pilot cases plus 13 cases from 2023–24.
- **Where the as-filed revenue comes from.** Development core: 58 text-read, 11 XBRL, 1 missing. Evaluation core: 39 XBRL, 3 text-read. Development early-stage flags therefore rest mainly on LLM-read, quote-checked figures (audited below).
- **Admitted early-stage flag:** development 121 yes / 173 no / 9 unknown; evaluation 74 / 73 / 17.
- **Order value stated:** 13 of 112 core cases.
- **Events per year:** core spans 2002–2024. The thinnest years are 2015–17 (1 each) and 2019 (1).

The core list with decision-time fields is in [`out/core_cases_combined.md`](out/core_cases_combined.md).

## Independent audits (after the seal, blind to the register)
The audits cover extension cases only (the 2018–22 pilot was audited earlier). The design and seeds were fixed before the seal (amendment 2, D). The auditors are Opus, run from verbatim prompt files, and never saw the register. Results are in `out/audit_comparison_combined.json`.

**Event reading** (45 excerpts: 10 random admitted triggers and 5 random non-qualifying records per period, shuffled):

| | All | 2001–09 | 2010–17 | 2023–24 |
|---|---|---|---|---|
| Admitted triggers confirmed | **25/30** | 10/10 | 8/10 | 7/10 |
| Rejected records the auditor would admit | **0/15** | 0/5 | 0/5 | 0/5 |
| Milestone vs. not | 41/45 | 15/15 | 14/15 | 12/15 |
| Exact event type | 39/45 | 14/15 | 14/15 | 11/15 |

The five disagreements are about whether the event qualifies, not its timing. Only one is a core case.
- **Perspective Therapeutics** (2024, evaluation core): the first shipment from a new facility supplied investigational product for the company's own trials. It was not a commercial delivery, so this case should be removed or flagged in the core.
- **Ur-Energy** (2024): a "first" shipment since a restart, which the text calls the 75th.
- **Avadel** (2023): "first shipment" to individual patients during an ongoing launch.
- **IBM** (2017): an investor-deck client case study where the first is the client's.
- **Unifi** (2015): an undated deck bullet, and it is unclear whether the filer or an affiliate made it.

As in the pilot, the phrase "first shipment" is the noisiest. Precision is lower for 2023–24 (7/10) than for 2001–09 (10/10).

**Gates** (21 cases: 5 admitted and 2 non-admitted per period). The auditor re-read original filings dated on or before each event through the logged SEC helper:
- Admission **20/21**, major-exchange listing 20/21, exact exchange 18/21. Shell agreed 13/13 where both sides had a value, and the auditor resolved 5 of our unknowns, all non-shell.
- **One false rejection: Orsus Xelent** (event Aug 2007). Our value was OTC, from the market statement in its 10-K of 2 Apr 2007. It moved to AMEX on 10 May 2007. A periodic-body market statement can be 8–12 months old at the event, which is a known staleness risk (5 more sampled cases had such stale sources, without an admission effect).
- **Exchange differences that don't change admission:** two 2024 cases (SS Innovations, Artificial Intelligence Technology) were "no 12(b) listing" for us and OTC for the auditor. Neither is admitted either way.
- **Listing at risk:** PC Group was still listed on the event date, but its delisting was stayed pending appeal. Two other cases had Item 3.01 notices before the event.
- **Operating:** all 21 sampled companies have real businesses; none is a blank check or SPAC.

**Text-read financials** (12 random admitted cases from the 230 read): status 12/12, revenue within 1% for the same period **12/12**, early-stage flag 12/12. Cash agreed in only 7/12. In the other 5 our value was blank where the auditor found a cash line (the readers left combined or ambiguous lines empty), and no recorded cash value was wrong. Cash and runway context is therefore incomplete for text-read cases.

## Outcome signals (24 months; later SEC filings of the same company; signals, not labels)
Computed by `code/outcomes_combined.py` on the sealed register (`out/outcomes_combined.json` carries the register hash; computed 2026-12-10 00:28 UTC; 0 unresolved search errors). The window is the 24 months after the event filing, using later filings of the same company.

| Signal | Admitted dev (303) | Admitted eval (164) | **Core dev (70)** | **Core eval (42)** |
|---|---|---|---|---|
| Later filing with follow-on/repeat-order language | 63 | 29 | 11 | 12 |
| Product named again (cases with a distinctive product name) | 29 / 73 | 15 / 36 | 14 / 26 | 5 / 8 |
| Next-FY revenue ≥ 2× as-of FY (where computable) | 19 / 115 | 33 / 123 | 4 / 20 | 15 / 33 |
| Next-FY revenue ≥ 1.5× | 31 / 115 | 49 / 123 | 6 / 20 | 15 / 33 |
| Revenue fell (< 1×) | 47 / 115 | 32 / 123 | 10 / 20 | 9 / 33 |
| Share count ≥ 1.5× (dilution) | 13 / 79 | 29 / 129 | 5 / 15 | 14 / 38 |
| Any registered financing filing (S-1/S-3/SB-2/424B…) | 172 | 117 | 45 | 39 |
| Unregistered equity sale (8-K 3.02)* | 93 / 251 | 81 / 164 | 25 / 57 | 30 / 42 |
| Exchange deficiency notice (8-K 3.01)* | 91 / 251 | 77 / 164 | 26 / 57 | 25 / 42 |
| Bankruptcy (8-K 1.03)* | 8 / 251 | 5 / 164 | 2 / 57 | 1 / 42 |
| Form 25 delisting · Form 15 deregistration · deal-target proxy | 45 · 34 · 27 | 33 · 11 · 11 | 10 · 7 · 4 | 5 · 3 · 2 |
| Still filing after the horizon | 280 | 149 | 63 | 39 |

\* Only where 8-K item codes exist over the whole window (filed from 2004-08-23). The other cases are unknown, not zero: development core 13 of 70, development admitted 52 of 303.

How to read this table:
- **These are business and financing paths, not shareholder outcomes.** Early announcements are mostly followed by financing (45/70 development core and 39/42 evaluation core) and often by deficiency notices (26/57 and 25/42).
- **Revenue at least doubled in 15 of 33 computable evaluation core cases, but only in 4 of 20 development ones.** The development comparison is thin and XBRL-era only. Older revenue follow-up would need text-read post-event reports, which were not collected.
- **Silence is not failure,** and the follow-on phrase proxy is not product-specific.
- **Perspective Therapeutics** (audited as non-commercial) is still in the evaluation core counts above.
- **No winner label, price or return was computed, and none should be inferred.**

## Protocol changes
Amendments 1–3 were written before the seal and are hashed into it. Amendment 4 was written after the seal and changes no register value.
1. **Amendment 1** (8 Dec, before any extension record was pooled):
   - **(A) Declared User-Agent.** SEC refused legacy plain-text paths to the generic agent ("Undeclared Automated Tool", nine 403s). Those paths are 95% of 2001 hits and 23–55% of 2002–06 hits. With Constantin's approval for this run only, a declared agent fetched 338 of 344 deferred documents; 4 returned 404.
   - **(B) Reader relaunch** after a usage pause, for missing records only, with the verbatim prompt.
   - **(C) Older listings.** Pre-1 Aug 2006 covers reading "12(b): None" don't mean unlisted, because Nasdaq wasn't yet an exchange. In those cases the as-filed market statement in the periodic report body decides.
2. **Amendment 2** (9 Dec, before pooling): further reader relaunches under the same rule, cp1252 decoding for the text-read financials, and a cache warm-up with no logic change. **D** fixed the audit design and seeds before the seal.
3. **Amendment 3** (9 Dec, before any financial read, seal, outcome or audit). The first combined draft exposed listing-parser defects, which were fixed:
   - hyphenless 10KSB/10QSB form names;
   - missing primary documents;
   - periodic-cover "12(b): None" treated as final;
   - body-regex gaps;
   - "Nasdaq OTC Bulletin Board" read as Nasdaq.
   Draft v1 → v3: 152 exchange values and 42 admissions changed (41 newly admitted), all in extension cases, and no pilot admission changed. Small-business financing forms (SB-2, S-2, SB-1) were added. The text-financial readers were relaunched after a pause, and two units rules were added: "(add 000)" means thousands, and an unlabelled ×1 low-confidence revenue is not used as a number.
4. **Amendment 4** (10 Dec, after the seal):
   - The first outcome run crashed at about case 250 on a search query that returned HTTP 500 three times. It had written no output. Persistent search errors are now recorded as unknown rather than zero, and the run was repeated from the start.
   - The three auditors stopped at a usage pause and were relaunched for their missing items only. The classify and fin samples were therefore each judged by two auditor instances.

## Limitations
- **8-K only, 28 phrases.** Companies that announced only by newswire are missed, and there is no recall estimate. The audits measure the precision of what was found, not what was missed.
- **Older periods are noisier.** Before 2004-08-23, 8-K item codes don't exist, so bankruptcy, deficiency and unregistered-equity signals are missing (not zero) for early windows. Pre-2005 covers have no shell checkbox, so shell status is often unknown (204 cases; unknown is not a failure). Listing is unresolved for 66 cases, which are not admitted.
- **Development early-stage flags rest on text-read financials** (58 of 70 development core cases). The audit found revenue right in 12/12, but the sample is small.
- **One trigger per issuer, earliest fresh event.** The trigger is the earliest qualifying fresh 8-K, not necessarily the most important milestone. Pilot issuers with a pre-2018 event moved to development.
- **Evaluation business signals are not blind.** The pilot's 2018–22 business aggregates had been viewed before the split was fixed. No price or return has been viewed for any set.
- **Large incumbents remain in the admitted set.** The early-stage core excludes them, but the "first" language of big companies inflates the admitted count.
- **No prices and no returns.** These need a licensed or permitted price history with delisting handling (CRSP if licensed), and separate authorization.

## Files
- [`PROTOCOL-EXT.md`](PROTOCOL-EXT.md) and amendments [`-1`](PROTOCOL-EXT-AMENDMENT-1.md), [`-2`](PROTOCOL-EXT-AMENDMENT-2.md), [`-3`](PROTOCOL-EXT-AMENDMENT-3.md) (all hashed into the seal), and [`-4`](PROTOCOL-EXT-AMENDMENT-4.md) (post-seal)
- Prompts saved verbatim: `EXTRACT_PROMPT.md`, `TIMING_PROMPT.md`, `FIN_PROMPT.md`, `AUDIT_CLASSIFY_PROMPT.md`, `AUDIT_GATES_PROMPT.md`, `AUDIT_FIN_PROMPT.md`
- `out/register_combined.json` / `.csv` (709 cases, all fields) · `out/SEAL-combined.json` · `out/core_cases_combined.md`
- `out/outcomes_combined.json` (post-seal signals) · `out/audit_comparison_combined.json` · `audit/aud_*_part*.jsonl`
- `out/extraction_verified.jsonl` · `out/qualifying.jsonl` · `fresh/*.jsonl` (timing labels) · `fin/*.jsonl` and `out/prexbrl_accepted.json` (text-read financials)
- `out/requests.jsonl` (every SEC request: time, URL, status, bytes, sha256; no User-Agent value) · `code/` (pipeline, validators, audit helpers)
