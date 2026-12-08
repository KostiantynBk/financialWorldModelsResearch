# Automated early-commercialization case collection — report

**Session** `261207-fresh-dune` (Claude Max / Opus 5.5 orchestration; Sonnet readers; Opus auditors) · **7–8 Dec 2026** · taking over from navigator `261129-frosty-jasmine`, whose buyer-first, announcement-search and issuer-first routes produced zero usable histories.
**Scope:** collection only. No prices, returns, models, fits, trades, Arena entries, Git or publication. Public SEC EDGAR only, with a generic research User-Agent and no personal contact.

## Result in one paragraph
A name-free, event-first pipeline turned SEC EDGAR full-text search into a **sealed register of 158 issuer cases** (one earliest fresh trigger per issuer, 2018–2022). **123 cases pass point-in-time investability gates**: major US exchange per the as-filed cover or periodic report, not an as-filed shell, operating SIC. Within those, the **core reference class has 35 cases**: early-stage companies (as-filed annual revenue < $50M or none) announcing a first commercial order, delivery or design win for a product. Each case carries a dated, verbatim-checked quote, the source URL, the EDGAR acceptance time and as-filed financial context (revenue, cash, operating cash flow, runway, shares, float). Business follow-up signals over 24 months were computed **after** the seal from later filings of the same company. Independent blind audits agreed with **27/30 admitted triggers and 0/15 false rejections** (event reading), and with **20/20 listing, shell and admission decisions** (gates).

## Pipeline and funnel
| Stage | Output |
|---|---|
| Discovery: EFTS full-text search, 28 fixed phrases (customer-commitment lane C, production/deployment lane P), 8-K + exhibits, filed 2018-01-01…2022-12-31 | 665 documents / 385 filers |
| Fetch windows (±800 chars around each phrase) | 613 documents read |
| Deterministic prefilter (drop SIC 6770 blank checks, contract/charter/underwriting exhibits, boilerplate neighbourhoods) | 470 documents / **566 matches** / 260 filers |
| LLM reader extraction (text-only, schema-checked, verbatim quote must be in the source window) | 566/566 records; quotes 549 exact + 17 punctuation-normalised; 0 rejected |
| Admission rule 1 (milestone type, completed, filer is supplier) | **352 qualifying records / 171 issuers** |
| Freshness gate (amendment 1): announced now vs. historical recap | 297 announced_now · 30 historical · 25 unclear; 13 issuers had only recaps and were dropped |
| One earliest fresh trigger per issuer | **158 cases** (register v4) |
| Point-in-time gates | **123 admitted** (Nasdaq 86, NYSE 30, NYSE American 7). Not admitted: 27 no 12(b) listing, 3 listing unresolved, 2 OTC, 3 as-filed shells (de-SPACs) |
| Core: C1 first commercial commitment × early-stage | **35** (Nasdaq 29, NYSE 3, NYSE American 3; 34 announced_now, 1 unclear) |

SEC traffic: 2,848 logged requests (efts 1,176; www 1,044; data 628), 2,822 HTTP 200, no blocks. The non-200s were per-document 404/5xx/403 and are logged.

## Register composition (admitted 123)
- Strata, reported separately and never pooled silently:
  - C1 first order for a new product: 50
  - C1 first commercial delivery: 17
  - C1 design win: 4
  - C2 first order from a new customer: 20
  - C2 new market: 19
  - C2 delivery of an existing/unclear product: 10
  - P production-scale run: 3
- Years: 2018–2022 all represented. The core class is 2018-heavy and 2021–22-heavy (10 / 1 / 2 / 9 / 13).
- Early-stage flag: 60 of 123 admitted. Order value stated: only 2 of 35 core cases. Most early announcements give no dollar size.
- Timing: 115 announced_now, 8 unclear (fallback only, flagged).

The core list with all decision-time fields is in [`out/core_cases.md`](out/core_cases.md) (table A), with follow-up signals separately (table B).

## Independent audits (after seal, blind to labels)
**Event reading** (Opus, 45 excerpts = 30 random admitted + 15 random non-qualifying, drawn from both reader prompts):
- Admitted triggers confirmed: **27/30**. Rejected records the auditor would admit: **0/15**. Milestone vs. not: 45/45. Exact event type: 40/45.
- All three disagreements are **timing**: the auditor reads a recap of an older event (EC-042, EC-031, EC-113). Two of the three had our "unclear" label, so **unclear-timing triggers are a weak, lower-confidence group.** Use announced_now cases as the primary set.
- Auditor caveats:
  - About a quarter of qualifying events are routine "firsts" at large incumbents (GE, Qorvo, KBR, Synaptics…). That's why the early-stage C1 core is reported separately.
  - Many announcements name no customer or size.
  - "First order" keyword noise (pharmacokinetics, marketing jargon, contract clauses) was correctly rejected by the readers.
- The audit pack was drawn from register v2. The 9 issuers newly admitted by amendment 3b weren't in the event-reading sample.

**Gates** (Opus, 20 random register cases, re-reading original filings dated on or before the event through a logged SEC helper):
- Major-exchange listing **20/20**, shell flag **20/20**, admission **20/20** against register v4. Exact exchange 18/20; both differences (unknown/none vs. OTC) don't affect admission.
- The pre-fix v2 values would have agreed on shell status in only 12/15 cases, which independently confirms amendment 3b.

## Outcome signals (24 months; later SEC filings of the same CIK; signals, not labels)
| Signal | Admitted (n=123) | Core (n=35) |
|---|---|---|
| Later filing with follow-on/repeat-order language | 26 | 9 |
| Next-FY revenue ≥1.5× the as-of FY (where computable) | 38 / 101 | 11 / 23 (all 11 ≥2×) |
| Revenue fell (<1×) | 31 / 101 | 5 / 23 |
| Share count ≥1.5× (dilution) | 21 / 103 | 9 / 31 |
| Any registered financing filing (S-1/S-3/424B…) | 82 | 33 |
| Nasdaq/NYSE deficiency notice (8-K 3.01) | 50 | 18 |
| Form 25 delisting · Form 15 · bankruptcy 8-K 1.03 · deal-target proxy | 20 · 9 · 3 · 9 | 3 · 1 · 2 · 1 |
| Still filing after the horizon | 115 | 33 |

Read these as the **business and financing path, not shareholder outcomes**. Early announcements are mostly followed by financing (33 of 35 core cases) and often by listing-deficiency notices (18 of 35), alongside revenue doubling in about half of computable core cases. No price, return or "winner" label was computed, and none should be inferred. Silence ≠ failure. The follow-on phrase proxy is noisy because it isn't product-specific. Revenue ratios are missing when the as-of revenue was about zero.

## Protocol changes (all written and hashed before the final seal; earlier registers kept)
1. **Amendment 1** (before seal): (A) the extraction readers stopped at a usage pause after 268/566 records. The original prompt wasn't saved, so the 298 missing pairs went to readers with a prompt rebuilt from the protocol and record schema. (B) Freshness gate added.
2. **Amendment 2** (v1 → v2, before any outcome): inline-XBRL exchange display text ("The Nasdaq Stock Market LLC") wasn't normalised (35 cases), and pre-2019 covers often omit the exchange, so a fallback reads the as-filed market statement in the latest 10-K/10-Q body (5 cases, evidence sentence stored). Admitted 79 → 115.
3. **Amendment 3** (v2 → v3): the shell flag was carried in the iXBRL format attribute (51 unknowns resolved), and the revenue tag tie-break preferred a zero fact (Cooper-Standard, Advent). **3b** (v3 → v4): cover-text checkbox layout "☐ Yes ☒ No" was misread as "shell = Yes" (15 cases corrected; admitted 114 → 123). **Disclosure:** the outcome run on v2 had started; its progress log showed two numbers for EC-001 and EC-016. The fixes are mechanical parser corrections, and outcomes were recomputed on v4 (`out/outcomes.json` carries the v4 register hash).

Final seal: `out/SEAL-cohort.json`, register sha256 `5bfca5612b943650db8a83166570ac76a061b4485ffe76ab4064eb1a0243fb7b` (2026-12-08 07:21:18 UTC). v1–v3 registers and seals are kept beside it.

## Limitations
- **8-K only.** Companies announcing only by newswire are missed, and the EDGAR date can be later than the first public release (a conservative clock). The acceptance timestamp is recorded.
- **Recall is bounded by 28 phrases and 2018–2022.** No recall estimate exists. The audit measures precision of what was found, not what was missed.
- **Two reader prompts** produced the records. Both are in the audit sample (19/26), with no visible quality gap in this sample.
- **De-SPAC rule:** an issuer whose latest periodic report before the event is the blank-check 10-Q is excluded as an as-filed shell (Eos, Astra, Airspan), even when the merger had closed days before. This is conservative and could be refined by reading the post-closing 8-K (items 2.01/5.06).
- Shell flag still unresolved for 10 cases (unknown is not a failure). Listing unresolved for 3 (not admitted).
- **As-filed financials** come from XBRL company facts filtered by filed date ≤ event. Small filers without XBRL have gaps (core revenue missing for 7 of 35).
- **No prices and no returns.** These need a licensed or permitted price history with delisting handling, and separate authorization.

## Files
- [`PROTOCOL.md`](PROTOCOL.md), [`PROTOCOL-AMENDMENT-1.md`](PROTOCOL-AMENDMENT-1.md), [`-2`](PROTOCOL-AMENDMENT-2.md), [`-3`](PROTOCOL-AMENDMENT-3.md)
- `out/register.json` / `out/register.csv` (158 cases, all fields) · `out/SEAL-cohort.json` · `out/core_cases.md`
- `out/outcomes.json` (post-seal signals) · `out/audit_comparison.json`, `audit/aud_classify.jsonl`, `audit/aud_gates.jsonl`
- `out/extraction_verified.jsonl` (566 records + quote checks) · `out/qualifying.jsonl` · `fresh/*.jsonl` (timing labels) · `out/freshness_dropped.json`
- `out/requests.jsonl` (every SEC request: time, URL, status, bytes, sha256) · `code/` (pipeline, validators, audit helpers)
