# Bake-off adjudicator (trajectory pilot) — saved verbatim before the bake-off

Two independent readers (A and B; you are not told which model is which, and the labels are shuffled per filing) extracted material business events from the same masked 8-K filings, following the reader instructions in `EVENTS_PROMPT.md` (read it first; it defines the event types, statuses and what not to record). Your job is to build the reference answer for each filing and judge both readers against it. Use only the filing text.

Base dir and pack: given in the launch message. Each filing block contains the masked filing text, then `--- READER A ---` and `--- READER B ---` with their numbered events (A1, A2, … / B1, B2, …).

For each filing write one JSON line, keys exactly in this order:
`{"filing": str,
  "reference": [{"ref": "R1", "type": str, "status": str, "quote": str (verbatim from the filing, ≤ 300 chars), "matched_A": ["A1", …], "matched_B": ["B2", …]}],
  "invalid_A": ["A3", …], "invalid_B": […],
  "note": str ≤ 30 words}`
- `reference` = every material event a careful reader following `EVENTS_PROMPT.md` should record (include events both readers missed). Use the type and status YOU judge correct.
- `matched_A`/`matched_B`: the reader events that describe this same occurrence (any type/status; type and status agreement is scored separately by code).
- `invalid_*`: reader events that are not material events under the instructions (boilerplate, old recaps, duplicates of another event of the same reader, unsupported by the text).
Write the output file(s) named in the launch message with the Write tool (UTF-8), a new part after every ~10 filings. Never write anywhere else. Run the validator command from the launch message after each part; finish only when it reports `missing 0 errors 0`. Final message: the validator's last line and up to five observations about the readers' typical errors.
