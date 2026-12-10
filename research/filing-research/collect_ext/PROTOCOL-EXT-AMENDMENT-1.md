# Extension amendment 1 — written 8 Dec 2026 ~13:30 GMT+1, before any extension record was pooled, gated or sealed

No register, gate result, outcome or price has been computed for the extension. Reader extraction is in progress.

## A. Declared SEC User-Agent for legacy `.txt` documents (deviation from "no personal contact")
SEC refused legacy plain-text paths to the generic research agent: HTTP 403, "Undeclared Automated Tool". Nine such requests were sent before the fetcher deferred `.txt` paths. These are 95% of 2001 hits and 23–55% of 2002–2006 hits. Constantin approved a declared agent in SEC's "organisation + email" format for **this extension run only** (8 Dec ~12:17), using the label "Independent research" and his own address, without a name. The value is supplied only through the run-time environment variable `SEC_UA_DECLARED` and is not written to code, logs, outputs or Git. A scan of `out/`, `code/`, `batches/` and `extract/` after the `.txt` pass found no occurrence. All later extension stages that touch SEC run with the same variable: enrichment and gates (older covers are `.txt`), the pre-XBRL financials fetch, outcomes and audit reads.
Result of the `.txt` pass: 338 of 344 deferred documents fetched and 4 returned 404, logged per document. Final prefilter: 2,025 documents, 2,365 matches, 1,006 CIKs.

## B. Reader relaunch after the usage pause
The five first readers stopped at the 12:23 pause with 79 of 325 records written. Each was relaunched on the same batch with `EXTRACT_PROMPT.md` verbatim plus a resume note: keep the existing part files, process only the keys the validator lists as missing, and write new parts from `part2`. Existing records were not re-read or changed. Later batches use the verbatim prompt.

## C. Exchange parsing for older filings (gate parser, decided before any extension gate ran)
1. Nasdaq became a registered national securities exchange on 1 Aug 2006. Before that, Nasdaq-quoted stock was registered under Section 12(g), so a cover reading "Section 12(b): None" filed before 2006-08-01 does **not** mean unlisted. The parser now leaves such covers unresolved (`cover_text_12b_none_pre_nasdaq_exchange`). The as-filed market statement in the latest periodic report body then decides (Nasdaq / NYSE / NYSE American / OTC / missing). Missing stays unknown, and unknown is not admitted.
2. The periodic-body market statement also accepts "<common stock> trades on …". "American Stock Exchange" and "AMEX" are mapped to NYSE American, as the protocol already states. Past-tense statements ("was traded on") are still not accepted, because they often describe a former listing.
3. These changes cannot affect documents filed on or after 2006-08-01 except through rule C2. The combined register re-enriches the pilot triggers with the amended code. Any pilot case whose gate result changes will be listed in the report.

## D. Mechanics, no logic change
`prefilter.py` now writes `candidates.jsonl` through a temporary file and an atomic replace, because validators read it concurrently. Its selection logic is unchanged.
