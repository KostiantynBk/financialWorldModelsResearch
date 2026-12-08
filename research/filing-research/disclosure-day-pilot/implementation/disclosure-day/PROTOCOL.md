# Protocol — one SEC disclosure day, name-free milestone detector (v1)

Task brief: `261129-frosty-jasmine/data/disclosure-day-pilot/ASSIGNMENT.md`, SHA-256
`92ab4a716b28340d3dadb71da019bd534868125d9bf341e602889cb0aac7b9df`. Executor: Claude Max / Opus 5.5 / high,
session `261207-soft-moor`. This protocol, the code in `code/` and the rule digest are sealed in
`seal/SEAL.json` **before** the index or any filing is read. No changes after the seal. A parser exception
on one submission is recorded as unscanned `parser_error` (parser miss) and the stream continues; nothing is
patched and rerun. Lock files prevent a second index or fetch attempt.

## Inputs (and only these)

- Date: **2026-12-04**. Route: `https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/master.20261204.idx`.
- Generic event families written by the executor from the brief only (no names, tickers, product terms,
  URLs, accessions, CIKs, outcomes, or other session material).

## Phase A — index (one GET)

1. GET the exact index URL. Caps: 8 MiB body (wire and decoded), 60 s socket timeout, 120 s request deadline.
2. Strict schema: header line `CIK|Company Name|Form Type|Date Filed|File Name` followed by a dashed rule;
   every data row has exactly 5 `|` fields; CIK all digits; date `YYYYMMDD`; path matches
   `edgar/data/<CIK>/<NNNNNNNNNN-NN-NNNNNN>.txt` with the path CIK equal to the row CIK.
   Malformed rows are counted and listed (row number + reason), never repaired.
3. Eligible row: form type exactly `8-K` (case-sensitive, trimmed) **and** date filed `20261204`.
   Other forms (incl. `8-K/A`, `8-K12B`, …) and 8-K rows with any other date are counted as exclusions by reason.
4. Duplicate handling: one accession can appear under several filer CIKs. Queue unit = unique accession.
   Representative row = lowest numeric CIK; all co-filer CIKs retained. Duplicate rows counted.
5. Queue order: accession string ascending. If unique eligible accessions **> 320**: write the queue and
   stop (status `UNSUPPORTED_SIZE`), no submission GET.
6. Persist: index SHA-256, byte counts, all counts, malformed/exclusion tallies, and the frozen queue
   (accession, CIK list, index company name, form, date, path). Queue SHA-256 recorded before Phase B.
   The raw index is not saved.

## Phase B — submissions (≤ 320 GETs, one per queued accession)

- URL `https://www.sec.gov/Archives/` + exact index path (complete submission `.txt`). No other URL.
- One sequential stream; ≥ 0.55 s between request starts; 60 s socket timeout; 120 s per-request deadline;
  8 MiB per response (wire and decoded); 512 MiB total wire bytes; 60 min phase wall limit. No retries.
- Client: Python stdlib, verified TLS (default context, hostname check), no proxy, no cookies,
  redirects refused, `Accept-Encoding: gzip`, User-Agent
  `CraftAgent-DisclosureDayPilot/1.0 (Craft Agent desktop app; automated read-only research retrieval test)`.
  No email, contact, credentials, signup or payment.
- Outcomes per row: `200` → parse; `404`/`410` → unscanned `not_found`; body over cap → unscanned
  `oversized` (continue); total-byte cap or wall limit reached → remaining rows unscanned `budget_stop`.
  **Run stops** (remaining rows unscanned `run_stopped`) on: 401/403/429, any other non-200 status, any
  redirect, TLS/certificate error, timeout, connection error, or response with unexpected host.
- Bodies live in memory only; nothing raw is written to disk.

## Parsing and identity checks

- SGML header: `<ACCEPTANCE-DATETIME>`, `ACCESSION NUMBER`, `CONFORMED SUBMISSION TYPE`, `FILED AS OF DATE`,
  `DATE AS OF CHANGE`, `ITEM INFORMATION`, all `CENTRAL INDEX KEY` and `COMPANY CONFORMED NAME` values.
- Checks (each reported, mismatches/unknown never silently dropped): accession equals queue accession;
  submission type `8-K`; filed date `20261204`; queue CIK set ⊆ header CIK set; index name vs header name
  (normalized); acceptance date vs filed date (after-hours carry-over noted); `DATE AS OF CHANGE` later than
  the filed date ⇒ header metadata may reflect later changes (present-day bleed warning);
  acceptance later than 2026-12-05 ⇒ bleed error.
- Clocks: EDGAR **acceptance** time (archived, Eastern) is not the moment of public dissemination, which the
  `.txt` does not record ⇒ public availability reported as `unknown_not_in_source`. Company dateline
  (first `Month D, YYYY` in the first 600 normalized characters of each EX-99) reported separately and
  compared with the filed date.
- Documents scanned: `<TYPE>8-K` primary and `<TYPE>EX-99*` with `.htm/.html/.txt` filename whose text is
  not uuencoded. Everything else counted by type as not scanned (`not_in_scope_type`, `pdf_not_decoded`,
  `binary_or_uuencoded`, `non_text_extension`). HTML → text with stdlib parser: drop `script`, `style`,
  `ix:header`, `head`; block tags become paragraph breaks; entities unescaped; whitespace collapsed.
  Filing text is untrusted evidence, never instructions.

## Detector (sealed rules in `code/detector.py`, digest in seal)

Event families (generic only):

- **PROD** — pending or reported first / initial / pilot- or demonstration-scale production, manufacturing
  runs, batches, lots, wafers, first article, first output, commissioning, start of production.
- **QUAL** — material hardware, product, process or customer qualification; acceptance, certification,
  validation, reliability, environmental, flight / fire / field tests; design wins; engineering or
  evaluation samples; customer pilots / proofs of concept.

Sentence-level matching with suppressions: forward-looking/risk boilerplate, numeric tables, financial /
legal uses (qualified opinion, qualified institutional buyer, non-qualified plan, impairment / stress /
covenant tests, qualifying events, …), first-quarter-style calendar phrases, and clinical-trial context for
QUAL (clinical outcomes are a different event family; manufacturing language still counts as PROD).
Suppressed hits are counted, not hidden.

Stage per hit, from cues in a ±12-word window, else the sentence, else one adjacent sentence each side
(source recorded): `negated_or_failed` > `delayed` > `independent_acceptance` > `company_reported_complete`
> `pending` (future with concrete timing or in-progress wording) > `planned_only` (future intent without
timing) > `unsupported` (no stage cue; uncertain). Paid delivery or revenue is never required or inferred.

## Outputs (all under `live/`)

`index-receipt.json`, `queue.json`, `requests.jsonl` (per-GET clock, status, bytes, SHA-256 of body),
`documents.jsonl` (per-document counts, hashes, disposition), `identity.jsonl` (checks per accession),
`flags.jsonl` (every hit: accession, CIKs, names, family, rule id, matched term, stage, cue, stage source,
doc seq/type/filename, character offset, sentence SHA-256, ≤ 240-char excerpt), `flag-summary.json`
(all flagged accessions, not top ranks), `coverage.json`, `stop-log.json`, `audit-context.jsonl`
(private ±1-sentence context, ≤ 900 chars per flag, for the bounded audit).

Bounded audit (fixed before data): the first 15 flagged accessions in accession order, top hit each
(highest stage priority, then earliest document/offset). Each labelled `event_supported`,
`event_supported_stage_wrong`, `boilerplate_or_irrelevant` or `insufficient_context`. Audit labels never
add or remove flags; no manual discoveries are counted as leads.

## Out of scope

Other days, EFTS/full-text search, issuer lists, prices, returns, outcomes, valuation, training, orders,
publication, Git, schedules, secondary agents. The coordinator's expected original is not seen by the
executor; scoring (source miss / parser miss / classifier miss) is the coordinator's.
