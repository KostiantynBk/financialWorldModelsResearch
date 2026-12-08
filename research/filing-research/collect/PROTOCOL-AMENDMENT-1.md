# Protocol amendment 1 — written 7 Dec 2026 ~20:45 GMT+1, before cohort seal and before any outcome lookup

Base protocol: `PROTOCOL.md` (sha256 16e943e7…, sealed in `out/SEAL-pre-extraction.json`). No outcome, price or later-filing information has been read for any candidate. This amendment changes extraction logistics and admission only.

## A. Reader relaunch (logistics, disclosed deviation)
The four original reader agents stopped at a usage pause after writing 268 of 566 records. The original reader prompt was not saved to disk. The 298 missing (doc_id, k) pairs were re-dispatched (`batches/fix1-4.txt`, `out/missing_pairs.json`) to four new readers whose prompt was rebuilt from PROTOCOL.md and the existing record schema (same keys, same nine event types, same status/confidence vocabularies). Records from the first readers were kept unchanged; no pair was read twice. `code/validate_fix.py` enforces the schema and the verbatim-quote rule for the new records. Consequence: two reader prompts produced the records; the independent audit samples from both.

## B. Freshness gate (admission)
Problem seen while waiting for extraction: an 8-K can **recap** an older first order/shipment (e.g., an annual release recalling a first shipment two years earlier). Using the filing date as the event date would then date the case wrongly and make it look earlier than the public record.

Rule: every record that already passes admission rule 1 (qualifying type, completed, filer is supplier, quote verified) gets a text-only timing label:
- `announced_now` — the filing presents the event as new or as occurring in the reported period/recent quarter (or within ~120 days before filing), or gives no date and presents it as news;
- `historical` — the text dates the event more than ~120 days before the filing date, or presents it as background/company history;
- `unclear`.

Trigger per issuer = earliest `announced_now` qualifying record (primary C1 strata preferred, as before); if none, the earliest `unclear` record with `timing_flag = unclear`; issuers with only `historical` records are not admitted (logged in `out/freshness_dropped.json`). The label comes from the same source window only, without outside knowledge, decided before the register seal.

## C. Unchanged
Point-in-time eligibility gates, early-stage flag, strata, one-trigger-per-issuer, outcome pass after seal, no prices/returns.
