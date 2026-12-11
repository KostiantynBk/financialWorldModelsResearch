# Company-trajectory pilot: protocol (frozen 10 Dec 2026, before any trajectory document is fetched)

**Authorised by Constantin, 10 Dec 2026 09:54–09:55 GMT+1** ("Good plan" / "Proceed with that distribution of work then"). Collection and data-quality pilot only. No prices, returns, models, fits, trades, Arena, Git or publication.

## Purpose
Turn the sealed combined register (`../collect_ext/out/register_combined.json`, sha256 `27d178d5…`) into **per-company trajectories** that a world model could later learn from:
1. an as-of profile (what had been achieved, what was planned and when, guidance, cash needs);
2. a masked 8-K event stream;
3. insider trades and 5%+ holder filings.

The pilot measures cost, coverage, masking leakage and reader quality before any scale-up to 112 core or 467 admitted cases. The scale-up is a separate decision.

## Sample (seeded, fixed now)
- **Trajectory sample:** 30 development core cases (trigger ≤ 2017). 15 are drawn from 2001–09 (frame 44) and 15 from 2010–17 (frame 26), using `random.Random(20261210).sample` over the case IDs sorted within each frame. The window is the trigger filing date ±730 days.
- **Format check:** 6 evaluation core cases (`random.Random(202612101)`), **pre-trigger window only** (−730 days to −1 day) plus the as-of profile. No evaluation filing dated after its trigger is fetched or read, so the 2018–24 outcomes stay unread.
- Perspective Therapeutics (audited non-commercial) and other flags are recorded, not excluded.

## Documents
- **8-K:**
  - From 2004-08-23, include filings with any item in {1.01, 1.02, 1.03, 2.01–2.06, 3.01–3.03, 4.01, 4.02, 5.01, 5.02, 7.01, 8.01}. Earlier 8-Ks carry no item codes in the index, so all are included.
  - Text per filing: the primary document plus EX-99* exhibits. Contracts (EX-10), charters and other exhibits are skipped.
  - Each document's text is capped at 30,000 characters, and truncation is recorded.
- **As-of profile:** the latest annual report (10-K, 10-K405, 10-KSB, 20-F) filed before the trigger, plus the latest quarterly report filed after that annual report and before the trigger, if any. No amendments.
- **Insider trades:** Form 4 and 4/A in the window, raw XML only (EDGAR XML starts mid-2003). Parsed by code into owner, relationship, transaction date, code, shares, price, acquired/disposed and holdings after. Pre-XML Form 4s are counted, not read.
- **5%+ holders:** SC 13D/13G (and amendments) in the window, from the filing index only (date, form, accession).
- **Financials:** quarterly XBRL facts from the cached company facts with `filed` ≤ the step date, 2009 onward. Pre-2009 quarterly text-reading is out of scope for the pilot.

## SEC access
Public EDGAR only. Logged requests (`out/requests.jsonl`), cached responses, ≤ ~4 req/s, bounded 5xx retries. The research User-Agent carries **no personal contact unless Constantin re-approves it for this run**. Without that, legacy plain-text documents that SEC refuses are recorded as `deferred:legacy_txt_requires_declared_ua` and reported as a coverage gap.

## Masking (deterministic code, before any LLM reads anything)
Replace:
- company names, former names, the ticker and name stems → `[COMPANY]` / `[TICKER]`;
- the register's product and named customer → `[PRODUCT]` / `[CUSTOMER]`;
- words marked ™/®/(TM)/(R) → `[PRODUCT]`;
- person names from Form 4 owner records and `/s/` signature lines → `[PERSON]`;
- URLs, e-mail addresses, phone numbers and street addresses → removed.

Dates become offsets from the document's own filing date:
- full dates → `[D±n]` (days);
- month-year → `[M±n]`;
- quarter-year → `[Qk Y±n]`;
- fiscal or calendar years → `[Y±n]`.

Numbers, units and amounts stay. Each document keeps metadata: its filing offset from the trigger (days), form and items. The raw text stays local.

## Leakage test (before bulk reading; Opus, prompt `LEAK_PROMPT.md`)
- 40 masked documents (`random.Random(202612102)`), mixing 8-Ks and profile documents across both periods.
- Opus guesses the company (name or ticker) and the calendar year.
- **Gate:** company identified (exact or obvious name match) in ≤ 4/40.
- Above the gate, masking is strengthened and re-tested on a fresh sample (seed + 1) before any reading. That change is disclosed as an amendment.
- Year accuracy (±1) is reported as residual era leakage. It is not a gate, because content reveals era, and modelling will not use raw dates or years.

## Reader assignment (agreed 10 Dec)

| Task | Model / effort |
|---|---|
| 8-K event extraction (`EVENTS_PROMPT.md`) | Haiku 5.5 low **if** it passes the bake-off; otherwise Sonnet 5.5 medium |
| Escalation (Haiku `confidence: low` events, or documents failing validation twice) | Sonnet 5.5 medium |
| As-of profiles (`PROFILE_PROMPT.md`) | Sonnet 5.5 medium |
| Leakage test, bake-off adjudication, audit | Opus |

**Bake-off:**
- 60 pilot 8-Ks (`random.Random(202612103)`, stratified 20/20/20 across filings before 2004-08-23, 2004–09 and 2010–19).
- Same prompt for Haiku 5.5 low and Sonnet 5.5 medium.
- An Opus adjudicator (`ADJUDICATE_PROMPT.md`), blind to which model wrote which output (labels shuffled), builds the reference event list per document.
- Metrics:
  - recall of reference events;
  - event type and status (achieved/planned/…) agreement on matched events;
  - quote validity (validator).
- **Rule:** Haiku is used for bulk reading if, relative to Sonnet:
  - recall is at most 3 percentage points lower;
  - type agreement and status agreement are each at most 3 points lower;
  - its quote validity is ≥ 98%.

  Otherwise Sonnet does the bulk. Bake-off outputs from the chosen model are reused, not re-read.

## Validators (code)
- Every record is schema-checked.
- Every quote must appear verbatim in the masked document (whitespace-normalised).
- Enumerations are fixed.
- Records failing validation are re-read once by the same model, then escalated.

## Audit (after bulk reading; Opus)
- 40 random final events: correct type, status and quote support.
- 15 random documents: missed material events.
- Reported with the pilot.

## Outputs (`out/`)
- `pilot_sample.json`
- `docs_index.jsonl` (IDs, URLs, digests, truncation, status)
- `masked/` (local only)
- `events.jsonl`, `profiles.jsonl`, `form4.jsonl`, `holders13.jsonl`, `xbrl_quarterly.jsonl`
- `leak_test.json`, `bakeoff.json`, `audit.json`
- `REPORT-TRAJ.md`: coverage, request counts, deferred documents, agent runs and wall time, leak and bake-off results, audit, examples, limits and a scale-up estimate

## Not in scope
Prices, returns, labels for selection, model training, the price-data purchase, scale-up beyond the pilot, Git.
