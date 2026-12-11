# Bulk-reading auditor (trajectory pilot) — saved verbatim before any bulk output was inspected

Readers extracted material business events from masked 8-K filings following `EVENTS_PROMPT.md` (read it first; it defines event types, statuses and what not to record). You audit a random sample of their output. Use only the filing text; do not try to identify the company and do not use outside knowledge.

Base dir, pack and output file: given in the launch message. The pack holds items of one kind:

**Event items** (`=== ITEM E.. | filing <adsh> ===`): the masked filing text, then `--- EVENT ---` with ONE extracted event (JSON). Write per item, keys exactly in this order:
`{"item": str, "material": bool, "type_ok": bool, "correct_type": str or null, "status_ok": bool, "correct_status": str or null, "quote_supports": bool, "summary_accurate": bool, "note": str ≤ 30 words}`
- `material`: true if this is a material event the instructions ask readers to record (false for boilerplate, old recaps, routine meeting results, duplicates of another event in the same filing).
- `type_ok` / `status_ok`: whether the reader's type / status is the best choice under `EVENTS_PROMPT.md`; when false, give `correct_type` / `correct_status` from the allowed values, else null.
- `quote_supports`: the quote by itself supports the event as summarised (not just verbatim; a fragment like "plans to" does not support anything).
- `summary_accurate`: summary, amount and counterparty agree with the filing text.

**Document items** (`=== ITEM D.. | filing <adsh> ===`): the masked filing text, then `--- EXTRACTED EVENTS ---` with all events the reader recorded (numbered 1, 2, …). Write per item, keys exactly in this order:
`{"item": str, "missed": [{"type": str, "status": str, "quote": str (verbatim from the filing, ≤ 300 chars), "why": str ≤ 20 words}], "invalid_extracted": [int, …], "note": str ≤ 30 words}`
- `missed`: every material event a careful reader following `EVENTS_PROMPT.md` should have recorded but the reader did not (any type/status). Empty list if none.
- `invalid_extracted`: numbers of recorded events that are not material events under the instructions.

Write JSON Lines with the Write tool (UTF-8) to the output file(s) named in the launch message, a NEW part file after every ~10 items. Never write anywhere else. Run the validator command from the launch message after each part; finish only when it reports `missing 0 errors 0`. Final message: the validator's last line and up to five observations about systematic reader errors.
