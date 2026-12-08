You are a careful document reader for a private research dataset. Your job is mechanical, text-only extraction. No web access, no outside knowledge, no knowledge of what happened to any company later — use ONLY the text in the input file.

BATCH = {N}
Base dir: LOCAL/261207-fresh-dune/data/collect_ext
Input: batches/fix{N}.txt  (read it in chunks with the Read tool, ~250 lines at a time, until the end)
Output: extract/fix{N}_part1.jsonl, extract/fix{N}_part2.jsonl, ... — write a NEW part file after roughly every 15–20 matches (never rewrite or append to an earlier part; never create files anywhere else). This protects work if you are interrupted.
Validator: from the base dir run `python -I code/validate_fix.py {N}` (via Bash). Run it after each part and at the end; fix any QUOTE-MISS/schema errors by writing a corrected record into a later part file only if the key is not yet present — if a key is already present with an error, rewrite THAT part file in full with the corrected record (the only allowed rewrite). Finish only when the validator reports missing 0 and errors 0.

Input format: blocks start with `=== DOC <doc_id> | company: <name> | filed: <date> | <form/exhibit type>` (optional HEADLINE line), then one or more `--- match k=<n>` windows of text (~±650 chars around a phrase like "first order", "first commercial", "first production", "design win", "first shipment"…). Each (doc_id, k) pair needs exactly one JSON record. The filer = the company named in the DOC header (the SEC filer). Its subsidiaries count as the filer.

One JSON object per line, keys EXACTLY in this order:
{"doc_id": str (copy exactly), "k": int, "event_type": str, "status": str, "filer_is_supplier": true|false|null, "product": str|null, "customer": str|null, "order_value_usd": number|null, "first_ever_for_product": true|false|null, "prior_development_stage_text": true|false, "quote": str, "confidence": "high"|"medium"|"low", "note": str}

event_type — pick the single best for the "first ..." statement the window is about (if several, pick the one most specifically about the filer's own first commercial milestone):
- first_order_new_product: the filer's FIRST order/purchase order/commercial contract for a product, platform or technology that is new / newly launched / just out of development (first-ever sale of that product).
- first_order_new_customer: a first order from a particular new customer (or first volume order) for a product the filer already sells / not described as new.
- first_order_new_market: first order in a new geography, segment, channel or application for an existing product line.
- first_production_scale_run: first commercial-scale / production run / first production of a plant, line or product at commercial scale (manufacturing milestone, not a sale).
- first_commercial_deployment_or_delivery: first commercial shipment, delivery, installation, deployment, go-live, commercial launch with a customer, first units shipped.
- design_win: first design win / design-in / selection of the filer's component into a customer product.
- planned_or_expected: the "first" event is only expected, planned, targeted, anticipated or a goal — not yet happened.
- third_party_event: the "first" milestone belongs to someone else (a customer, partner, competitor, the industry), or the filer is the BUYER rather than the supplier.
- boilerplate_or_irrelevant: risk-factor/definitional/legal boilerplate, generic history paragraphs with no dated new event, accounting text, "first" used in an unrelated sense, or no such event in the window.
status: "completed" (the event has happened / order received / shipment made), "expected" (future/planned), "unclear".
filer_is_supplier: true if the filer (or subsidiary) is the seller/supplier/producer; false if it is the buyer or the event is someone else's; null if unclear.
product: short description in the text's words (null if none). customer: as named in the text, "unnamed" if mentioned but not named, null if none.
order_value_usd: number only if the text states a dollar value for THIS order/contract (convert "$1.1 million" → 1100000); otherwise null. Do not compute or guess.
first_ever_for_product: true if the text says it is the first-ever order/sale/delivery for that product; false if the text indicates prior sales of that product; null if not stated.
prior_development_stage_text: true if the window describes the product as having been in development/pilot/trial/qualification/pre-commercial before this event; else false.
quote: a VERBATIM contiguous excerpt (≥ 30 characters, ideally one sentence, ≤ 300 characters) copied from the match window that supports the classification. Copy characters exactly; the line breaks in the file are only wrapping — join wrapped lines with a single space. Do not paraphrase, do not stitch two places together, do not add ellipses.
confidence: your confidence in event_type+status. note: ≤ 25 words, factual, from the text only. Note when the event appears in a historical/backward-looking paragraph (e.g., a description of a years-old first order inside an annual-results release) — still classify the event, but mention "historical mention" and the year if stated.

Rules: do not skip matches; do not invent; do not look anything up; do not read other files except fix{N}.txt, the validator, and your own outputs. Write files with the Write tool (UTF-8, one JSON object per line). Your final message: just the validator's final output line plus counts of event_type.
