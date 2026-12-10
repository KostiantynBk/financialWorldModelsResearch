# Extension amendment 2 — written 9 Dec 2026 ~10:15 GMT+1, before any extension record was pooled into the combined register, gated, financially read or sealed

No combined register, gate result, pre-XBRL financial value, outcome or price has been computed for the extension.

## A. Repeated reader relaunches after usage pauses (same rule as amendment 1B)
Readers stopped at four more usage pauses: 8 Dec ~13:22 and ~20:07, and 9 Dec ~00:09 and ~05:07. After each pause, unfinished extraction batches and timing packs were relaunched with the same verbatim prompt (`EXTRACT_PROMPT.md` / `TIMING_PROMPT.md`) and a resume note. The note says: keep the existing part files, process only the keys the validator lists as missing, and write new part files after the existing ones. Existing records were never re-read or changed. To make this cheaper, `validate_fix.py` and later `validate_fresh.py` gained a `--missing` option that lists every missing key with its line in the input file. The pass/fail logic and the report line did not change (backups: `code/validate_fix.v2.py.bak`, `code/validate_fresh.v1.py.bak`). Batch `fix30` has a single record. Craft Agent (Opus) wrote it in the foreground, and the record's note discloses this.

## B. Pre-XBRL financials fetch: text decoding (before any real pack was built)
A 5-case dry run showed that `code/fin_pack.py` turned the Windows-1252 dash of pre-2010 filings into U+FFFD. The run used a throwaway folder that has since been deleted, and no reader saw it. The dash signals "no amount", which is the evidence for zero revenue. The pack now decodes UTF-8 and falls back to cp1252 (backup `code/fin_pack.v1.py.bak`). Report selection, window cutting and `FIN_PROMPT.md` are unchanged.

## C. Cache warm-up for point-in-time gates (no logic change)
`code/prewarm_enrich.py` calls the same `enrich.enrich` and `enrich.financials` for every qualifying record before the register is built and discards the results. Only the shared SEC cache is filled, using as-of requests for filings dated on or before each event, under the declared agent of amendment 1A. The run started with the 958 qualifying records known at 05:12 (789 distinct events) and is repeated for later records. It adds no outcome, price or post-event filing.

## Addendum — 9 Dec 2026 ~15:15 GMT+1, still before the combined draft (nothing pooled, gated, financially read or sealed)

**A (continued).** The three timing readers for the last packs (`v1`–`v3`, 314 records) stopped at a further usage pause around 10:20 with 60, 60 and 60 records written. At 15:03 they were relaunched under the same rule: verbatim `TIMING_PROMPT.md` plus the resume note, only the missing keys, and new parts from `part4`. All 1,272 qualifying extension records now carry a valid timing label (0 errors). The cache warm-up (C) was repeated for all 1,272 records (1,051 distinct events).

**D. Audit design fixed before the seal.** The design is implemented in `code/audit_pack_combined.py`, which runs only after `SEAL-combined.json` exists. It covers extension cases only (the 2018–22 pilot was audited separately). Periods are P1 2001–09, P2 2010–17 and P3 2023–24, and the seeds are fixed.
- **Event reading** (seed 20261209). Per period: 10 random admitted cases, using their trigger window, plus 5 random non-qualifying records. The 45 items are shuffled.
- **Gates** (seed 202612091). Per period: 5 admitted and 2 non-admitted cases, 21 in total.
- **Text-read financials** (seed 202612092). 12 random admitted cases whose financials were text-read.

If a stratum is short, all its items are taken and the shortfall is reported. The auditors are blind Opus readers working from `AUDIT_CLASSIFY_PROMPT.md`, `AUDIT_GATES_PROMPT.md` and `AUDIT_FIN_PROMPT.md`. The gate and financials auditors read SEC only through `code/audit_fetch.py`, with the declared agent of amendment 1A supplied only in the launch message. Output is checked by `code/validate_audit.py` and compared by `code/compare_combined.py`.
