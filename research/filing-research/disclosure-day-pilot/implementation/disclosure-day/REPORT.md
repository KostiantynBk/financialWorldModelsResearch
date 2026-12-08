# Disclosure-day retrieval test: SEC 8-K filings for 4 Dec 2026 — run report

Executor: Claude Max / Opus 5.5 / high, session `261207-soft-moor`. Brief `ASSIGNMENT.md`, SHA-256 `92ab4a71…b9df`
(verified). Scope: one date, one exact route, generic rules. No other day, search, list, price, outcome, model,
Git, publication or agent.

## Timeline (UTC, 7 Dec 2026)

| Step | Time | Receipt |
|---|---|---|
| Sealed: protocol, code, invented tests (42/42 OK), rule digest | 10:23:54 | `seal/SEAL.json` |
| Phase A: one index GET → queue frozen | 10:24:05–10:24:06 | `live/index-receipt.json`, `live/queue.json` |
| Phase B: 195 submission GETs, one paced stream | 10:24:13–10:26:03 | `live/requests.jsonl`, `live/stop-log.json` |
| Fixed audit labels (5 rows) | ~10:35 | `live/audit-labels.json` |

## Intake coverage

- Index `master.20261204.idx`: HTTP 200, 66,679 wire bytes (gzip), SHA-256 `ce2da66b…aff8`; header "Last Data
  Received: Dec 4, 2026". **3,637 rows, 0 malformed**, 3,440 excluded as not exactly `8-K` (incl. 8-K/A etc.), 0
  8-K rows with another date. **197 eligible rows → 195 unique accessions** (2 co-filer duplicate rows), ≤ 320.
- Submissions: **195 GETs, all HTTP 200**, no redirect, refusal, rate limit, TLS error, timeout or retry. 60,985,487
  wire bytes (≈ 58 MiB of 512 MiB); 91,241,934 decoded bytes held in memory only.
- **191 parsed; 4 unscanned `oversized`** (> 8 MiB per-response cap, not substituted): `0000216228-26-000085`,
  `0001193125-26-487364`, `0001477932-26-007410`, `0001997859-26-000106`. Parser errors: 0.
- Documents screened: **191 primary 8-K + 64 EX-99 text exhibits = 255**; 2,161 documents not in scope by type
  (graphics, XBRL, other exhibits). No EX-99 PDF encountered.
- Identity: 191/191 matched accession, `8-K` type, filed `20261204`, CIK set and index name; 0 later header changes;
  0 acceptance after the window. Acceptance vs filed date: 182 same day, **9 prior-day after-hours carry-overs**
  (accepted 3 Dec after 17:30 ET). Public dissemination time: `unknown_not_in_source` for all.
- EX-99 first-date heuristic: 32 same as filed date, 14 earlier, 16 none found, 2 "later" — the 2 later dates are
  effective dates in the text, not datelines (heuristic limit, not leakage).

## Flags (all retained; `live/flags.jsonl`, `live/flag-summary.json`)

8 hits in **5 accessions**: PROD 1, QUAL 4. 219 hits suppressed and kept in `live/suppressed.jsonl` (217 Q01 without
hardware/customer context, 2 forward-looking boilerplate).

| Accession | Company (index) | Family · stage (rule) | Locator | Audit label |
|---|---|---|---|---|
| 0000783325-26-000117 | WEC ENERGY GROUP, INC. | QUAL · independent_acceptance (Q01); also QUAL · planned_only (Q09 pilot project) | EX-99.1 seq 2, chars 30875–31774; 20864–21604 | boilerplate_or_irrelevant |
| 0001048695-26-000080 | F5, INC. | QUAL · company_reported_complete / planned_only (Q01+Q02) | 8-K seq 1, 9917–12172; EX-99.1 seq 3, 12297–14517 | boilerplate_or_irrelevant |
| **0001193125-26-487749** | **ASP Isotopes Inc.** | **PROD · company_reported_complete (P02 commercial scale; P10 commissioning)** | **EX-99.1 seq 2 (`aspi-ex99_1.htm`), chars 3720–3963 and 3965–4210; dateline 4 Dec 2026; accepted 08:07:56 ET 4 Dec** | **event_supported** |
| 0001493152-26-055344 | Peace Acquisition Corp. | QUAL · unsupported (Q01) | EX-99.1 seq 6, 2593–2776 | event_supported_stage_wrong |
| 0001868878-26-000043 | GOLUB CAPITAL DIRECT LENDING CORP | QUAL · unsupported (Q01) | EX-99.1 seq 2, 21952–22190 | boilerplate_or_irrelevant |

The as-published stage for the supported row is a **company report** of completed construction and commissioning of a
production facility, described by the company as a milestone. No independent acceptance, customer qualification or
paid delivery is stated in the cited sentences, and none is inferred.

Audit (fixed rule; all 5 flagged accessions fall inside the first 15): 1 event_supported, 1 stage wrong, 3
boilerplate/irrelevant. Precision on this day is low (1–2 of 5); recall is unmeasured here and is for the coordinator
to score.

## Limits and disclosures

- **Rule gaps seen after the seal, not patched:** the stoplists missed "Qualifying Infrastructure Plant", "qualify for
  reinvestment" and "Such factors include, but are not limited to"; in-progress "pursuing" is not a stage cue. Fixing
  them would be a new sealed version tested on a separate day; this run stays as sealed.
- **TLS version not recorded:** `tls` is null in all receipts because the client closes the socket before it reads the
  version. Certificate and hostname verification was enforced (`CERT_REQUIRED`, `check_hostname`, asserted in code);
  any verification failure would have stopped the run. No proxy, cookies, redirects or contact data were used. User-Agent
  `CraftAgent-DisclosureDayPilot/1.0 (Craft Agent desktop app; automated read-only research retrieval test)`.
- **Context exposure:** I did not open other sessions, notes or examples. The session's system context, however,
  automatically included this project's memory file, which names prior worked-example issuers, including ASP Isotopes.
  The rules contain no names, tickers or product terms; they were sealed before the index was read and can be checked
  against the rule digest. I cannot claim that I never saw that context. P02 (`commercial scale`) and P10
  (`commissioning`) are generic production terms taken from the brief's own wording ("production/pilot-scale runs").
- Retrospective single day: a hit tests retrieval on this date only. It is not prospective, market-wide or tradable
  discovery, and says nothing about price or outcome.
