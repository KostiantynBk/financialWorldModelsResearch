# Company-trajectory pilot: report

**Session** `261207-fresh-dune` (Claude Max; Opus 5.5 orchestration; Sonnet 5.5 medium readers; Opus auditors) · **10–11 Dec 2026** · protocol [`PROTOCOL-TRAJ.md`](PROTOCOL-TRAJ.md) with amendments [1](PROTOCOL-TRAJ-AMENDMENT-1.md), [2](PROTOCOL-TRAJ-AMENDMENT-2.md) and [3](PROTOCOL-TRAJ-AMENDMENT-3.md).
**Scope:** collection and data-quality pilot only. No prices, returns, models, fits, trades, Arena entries, Git or publication. Public SEC EDGAR only, with an anonymous research User-Agent (no personal contact).

## Result in one paragraph
For 36 sampled cases from the sealed register (`27d178d5…`), we built per-company trajectories:
- **30 development cases:** the full ±730-day window around the trigger.
- **6 evaluation cases:** the pre-trigger window only, so no post-2018 outcome was read.

Each trajectory has three parts:
- **Masked 8-K event stream:** 1,430 filings and **2,712 dated events**, each with type, status, amount, counterparty type and a verbatim quote that the validator checks against the filing.
- **As-of profiles:** 33 cases, built from the last annual and quarterly reports before the trigger.
- **Ownership records:** 6,326 parsed Form 4 insider transactions and 560 index rows of 5%+ holder filings (13D/13G).

The masking leakage gate failed twice: Opus named the company in 28 of 40 masked excerpts, then 37 of 40 after stronger masking. Constantin then limited LLM use to **extraction only**, with no LLM-agent arm and no comparison between an LLM and the world model (amendment 3).

A blind Opus audit of 40 random events found:
- **material:** 87.5%;
- **correct type:** 87.5%;
- **correct status:** 95%;
- **quote supports the event by itself:** 82.5%;
- **accurate summary:** 97.5%;
- **all five checks right:** 26/40 (65%).

In 15 random filings, the readers found 21 of the 24 events the auditor considered material (**87.5%**). Two of the three misses had already been recorded from the company's earlier filings.

The main data-quality gaps are:
- duplicate and status-chain events across filings: one deal appears several times as planned → signed → closed;
- quotes cut off mid-phrase;
- minor items recorded as events.

## Sample and collection
| | Count |
|---|---|
| Cases | 36 (30 development: 15 from 2001–09, 15 from 2010–17; 6 evaluation, pre-trigger only) |
| 8-K filings in window | 1,518, of which **1,430 had at least one readable document**. The other 88 had only legacy `.txt` documents, deferred because they need a declared User-Agent |
| Documents indexed | 2,846 (8-K 2,793, annual 33, quarterly 20). 2,663 fetched; 183 deferred (legacy `.txt`) |
| Documents capped at 30,000 characters | 107 of 2,611 masked 8-K documents. Also 30 of 32 annual reports and 11 of 20 quarterly reports, so profiles mostly see the business section, not the full MD&A |
| Filings capped at 40,000 characters in reading packs (amendment 1B) | 43 of 1,430 |
| SEC requests (logged) | 6,877: 6,794 HTTP 200, 52 × 504, 20 × 502 (transient; retries recovered every document error), 11 × 403. The 403s came from the first run's legacy `.txt` requests, before those were deferred without being requested |
| Form 4 | 2,581 indexed, 2,555 XML parsed, 25 pre-XML counted but not read, 1 error (502). 6,326 transactions: S 2,061, A 1,583, M 1,127, P 721, J 268, D 252, F 123, G 111 |
| 13D/13G | 560 index rows in 34 cases (13G 136, 13G/A 263, 13D 29, 13D/A 132). Index only, not read |
| Quarterly XBRL | 4,917 fact rows in 21 cases. 25 cases have window years after 2009; 28 have cached company facts |

Per case: median 31.5 filings (range 5–168) and 10–192 events. 611 filings predate their trigger.

## Masking and leakage (amendments 2–3)
| Test (Opus, 40 masked excerpts) | Company identified | Year ±1 | Gate (≤ 4) |
|---|---|---|---|
| Round 1 (seed 202612102) | 28/40 | 28/40 | failed |
| Round 2, stronger masking (seed 202612103) | 37/40 | 36/40 | failed |

The leaks mostly come from the content itself: distinctive products, named partners and subsidiaries, people, and event anchors that reveal the year. Code-based masking cannot remove these without destroying the information. Readers in the bulk run also sometimes saw names directly, for example a company name inside a slide deck.

**Decision (Constantin, 10 Dec 14:57):** "Lets just not compare world model performace with an LLM. Just use LLM to see how articles reflect company's performance." LLMs are used only for verbatim extraction under the frozen `EVENTS_PROMPT.md` and `PROFILE_PROMPT.md`. They produce no quality, sentiment or "how promising" scores. Masking is kept for hygiene only and does not guarantee blindness.

## Reader bake-off (60 filings, Opus adjudicator blind to which model wrote what)
| | Haiku 5.5 low | Sonnet 5.5 medium |
|---|---|---|
| Recall of the 183 reference events | 80.3% | 76.0% |
| Type agreement (matched events) | 97.3% | 98.6% |
| Status agreement (matched events) | 90.5% | 98.6% |
| Precision | 96.7% | 97.9% |

Haiku failed the pre-registered rule on status agreement, which was 8.1 points below Sonnet (the limit was 3), so **Sonnet did the bulk reading**. Its 60 bake-off outputs were reused. Both models missed about 20–24% of reference events, mostly items in highlight lists, footnotes and secondary dated plans. This bake-off reference is the union of both models' events, adjudicated by Opus. It is stricter than the audit reference below.

## Extracted events (`out/events.jsonl`)
- **Volume:** 1,430 filings (1,370 bulk + 60 bake-off), 2,712 events. 134 filings have no event; the median is 1 event per filing, the maximum 11.
- **By era:** before 23 Aug 2004 (no 8-K item codes), 85 filings and 194 events; 2004–09, 472 and 938; 2010 onward, 873 and 1,580. By split: development 1,323 filings, evaluation 107.
- **Type:**
  - results_or_guidance 580;
  - management_or_board_change 304;
  - regulatory_or_certification 255;
  - order_or_contract 241;
  - financing_equity 230;
  - delivery_or_shipment 147;
  - partnership_or_licensing 144;
  - product_launch_or_availability 134;
  - m_and_a_or_asset_sale 108;
  - financing_debt 105;
  - other_material 104;
  - delay_setback_or_loss 91;
  - production_or_capacity 88;
  - listing_or_compliance 75;
  - restructuring_or_cost_cut 43;
  - legal_or_investigation 30;
  - accounting_or_auditor 25;
  - bankruptcy_or_going_concern 8.
- **Status:** achieved 1,550, planned 514 (352 with a target date), reported_result 474, updated 128, cancelled_or_delayed 46.
- **Other fields:** 1,057 events state an amount and 172 are flagged first-of-kind. Reader confidence is high for 1,897 events, medium for 749 and low for 66.
- **Validation:** every record passed the schema and verbatim-quote validator, with whitespace and quotation marks normalised.

**Example trajectory** (XC-0335, development; days relative to the trigger; results and board changes omitted):
`−148` all 11 beta systems shipped, commercial launch planned → `−71` commercial production began → `0` first commercial shipments (trigger) → `+99` 16 instruments delivered → `+146` 28% workforce cut, $5.2M charge → `+286` 48 instruments delivered in the year → `+527` $30M at-the-market equity program → `+597` CEO and CFO take $1 salaries → `+650` $20.5M secured notes plus warrants → `+727` backlog of six instruments, $28.5M quarterly financing.
The example shows the intended shape of a trajectory: progress, problems and financing as dated, typed facts. It makes no claim about what any of them predicted.

## Possible duplicates (`out/event_flags.json`, flags only; nothing was deleted)
132 events were flagged (`code/dupflags.py`). Same type and amount within 120 days: 121. Same quote: 13. Identical event list to an earlier filing: 6. Same type and amount twice in one filing: 2.

A spot-check of 20 random amount flags (`out/dupflags_spotcheck.md`) found:
- 6 pure repeats (for example a preliminary and a final quarter, or a re-announcement);
- 6 status chains, where the same transaction moves from planned or LOI to signed and then closed;
- 7 distinct events that happened to share an amount (for example different quarters with equal revenue, or a facility and its later amendment);
- 1 unclear.

**Implication:** a world model needs a transaction link across filings, so that planned → achieved counts as one evolving fact rather than two independent shocks.

## Blind audit (Opus; seed 202612111 fixed before bulk reading finished; `out/audit.json`)
**40 random events** (Wilson 95% intervals):

| Check | Result | Among the 35 material events |
|---|---|---|
| Material event | 35/40 (87.5%; 74–95) | |
| Best type | 35/40 (87.5%; 74–95) | 91.4% |
| Best status | 38/40 (95%; 84–99) | 97.1% |
| Quote supports the event by itself | 33/40 (82.5%; 68–91) | 85.7% |
| Summary, amount and counterparty accurate | 39/40 (97.5%; 87–100) | 97.1% |
| All five correct | 26/40 (65%; 50–78) | |

Type corrections were:
- three events moved to other_material: an advisory panel, a third-party reliability test and a materials-testing lab;
- one approval-and-launch target moved to regulatory;
- one set of routine shipment counts moved to results.

Status corrections went both ways between achieved and reported_result: two in total.

**15 random filings:** 24 events extracted, 3 invalid (two routine pay changes and one procedural rights-plan amendment) and 3 missed (2 filings had any miss). Recall against the audited reference is **21/24 = 87.5% (69–96)**.
- One miss was a ~$6M order book mentioned in a shareholder-meeting press release.
- The other two were a $111.8M offering and a $70.8M acquisition listed in a quarterly accomplishments list. The coordinator, not blind, found both already recorded from their own earlier filings in the same company's stream. They are period recaps there.
- Counting only new information, 1 miss remains in 15 filings.

The 15 filings are clustered by company. This recall is not comparable with the bake-off recall of about 76%, which used a two-model union reference on a different sample.

**Systematic reader errors** (`out/audit_observations.md`):
1. Quotes cut at line wraps or mid-phrase. They are verbatim but drop the words that carry the event, for example "received marketing" without "approval in Japan". This is the main cause of the 82.5% quote-support rate. Amounts, share counts and timing tokens in summaries matched the filings.
2. Minor items recorded as events: vague plans ("looks to ramp up capacity"), routine pay, option exchanges and procedural amendments. Readers prefer recording to judging materiality.
3. Specific types forced where other_material fits, and clinical milestones typed as regulatory (there is no clinical type).
4. Two items merged into one event while the quote covers only one, and once masked parties linked by guesswork ("Tier-1 partner").
5. The material news of a filing was nearly always recorded. When auditors suspected a miss from a single event item, the coordinator checked the filing's other events and found the main news recorded (4 filings checked).

## Process record and deviations (all disclosed)
- **Usage pauses:** 7 subscription usage pauses killed running readers. Each resume relaunched only missing filings into new part files and never rewrote valid parts. Bulk reading took 112 Sonnet launches for 73 packs. Other runs: 15 profile, 7 bake-off reader, 5 adjudicator, 2 leakage and 5 audit runs.
- **Prompts:** after the first pause the reader launch prompt was recovered from the transcript. Readers then took one pack each instead of two. `EVENTS_PROMPT.md` was unchanged.
- **Over-long summaries (two filings):**
  - Pack 15: the coordinator cut one summary from 27 to 23 words (Medicine Bow CTL license); the content is unchanged and the backup is `out/sonnet_15_part2.jsonl.bak`.
  - Pack 69: the reader shortened one summary with a one-line Python edit to its own part file, although the prompt allowed only the Write tool. The validator passes.
- **Pack 70:** the reader says it stopped at each filing's press-release text and skipped the long financial tables and disclaimers after it. Events in notes after the tables in those 11 filings may be missed.
- **Profiles:** one profile reader accidentally re-ran another reader's shared `/tmp` script. It rewrote one profile (XC-0318) with identical content, which was verified; later prompts forbid shared helper scripts. Three evaluation cases have no profile, because no annual report was indexed in their pre-trigger window.
- **Reader notes:** per-pack judgement calls (recaps skipped, amounts gross vs net or "up to", inconsistent delay statuses for moved launch dates) are in `out/bulk_reader_notes.md`.

## What this does and does not show
- **Shows:** these small-company 8-K histories can be turned automatically into dated, typed, quote-backed event streams. Per-event accuracy is about 85–97% on the individual checks and filing-level recall about 88% against an Opus reference. Insider and holder records are attached.
- **Does not show:**
  - that any event or event pattern predicts business success or shareholder returns;
  - that the announcements were true (only that the filings say so);
  - that LLM-read text is free of hindsight. Readers can recognise companies and eras, so downstream models must use only the extracted facts and their filing dates, never free-text LLM judgements.
- **No prices were read.** Prices remain the binding constraint for any returns study.

## Limits
- Small, clustered samples: 40 events and 15 filings, judged by one Opus auditor with no second rater. Several calls are borderline by the auditors' own account.
- About 6% of in-window 8-K filings (88 of 1,518) are unread legacy `.txt` documents, a gap that is larger before 2004.
- Document and filing caps cut a few long filings. Profiles read mostly the business section of annual reports.
- Duplicates and status chains are flagged, not resolved. Type and status conventions for moved dates and clinical milestones vary between readers.
- The 13D/13G filings are index rows only. Pre-2009 cases have no quarterly XBRL.

## Scale-up estimate (separate decision; nothing launched)
The pilot averaged about 44 in-window 8-Ks per development case (full window), about 18 per evaluation case (pre-trigger only) and about 190 SEC requests per case.
- **112 core cases, full windows:** about 4,900 8-Ks, about 250 reading packs and about 21k SEC requests (about 1.5 h at ≤ 4 req/s).
- **467 admitted cases:** about 20k 8-Ks, about 1,000 packs and about 90k requests.

Reading speed is not the binding constraint: in the final wave a pack of 6–21 filings took about 2 minutes per reader, with up to 12 readers in parallel. Subscription usage is, since this pilot stopped 7 times. Evaluation post-trigger windows (2018–24) would be read only after any development-side design is frozen.

Before scaling, fix in the prompt and code:
1. Quote rules: full sentence, no mid-phrase cuts.
2. An explicit "skip routine pay, procedural amendments and vague intentions" list.
3. A clinical-milestone type.
4. A deterministic transaction-linking pass over the flags.

## Files (`data/traj/`)
`out/pilot_sample.json` · `out/docs_index.jsonl` · `out/requests.jsonl` · `out/masked/` (local only) · `out/events.jsonl` · `out/profiles.jsonl` · `out/form4.jsonl` · `out/holders13.jsonl` · `out/xbrl_quarterly.jsonl` · `out/leak_test_r1.json`, `out/leak_test_r2.json` · `out/bakeoff.json` · `out/audit.json`, `out/audit_key.json`, `out/audit/` · `out/audit_observations.md` · `out/event_flags.json`, `out/dupflags_spotcheck.md` · `out/bulk_reader_notes.md` · `out/report_stats.json` · code in `code/`.
