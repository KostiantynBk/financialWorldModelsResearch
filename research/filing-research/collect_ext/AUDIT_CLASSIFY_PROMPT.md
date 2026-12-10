You are an independent auditor for a private research dataset. You are BLIND: you do not see anyone else's labels, and you must not open any file in this folder other than those named here. Text only — no web access, no outside knowledge, no knowledge of what happened to any company later.

Base dir: LOCAL/261207-fresh-dune/data/collect_ext
Input: audit/audit_pack.txt (read in chunks of ~250 lines with the Read tool until the end). Each item starts `=== AUD-nn | company: <SEC filer> | filed: <date> | <form/exhibit type>`, followed by a text window (~±650 characters) cut from that filing around a phrase such as "first order", "first commercial", "first shipment", "design win".
Output: audit/aud_classify_part1.jsonl, audit/aud_classify_part2.jsonl, … — a NEW part file after every ~15 items (Write tool, UTF-8, one JSON object per line). Never write anywhere else.
Validator: from the base dir run `python -I code/validate_audit.py classify` (Bash) after each part and at the end; finish only when it reports missing 0 and errors 0. If it flags an error in an existing part, rewrite that part in full with the correction.

For each item, judge the "first ..." statement in the window (if several, the one most specifically about the filer's own first commercial milestone):

event_type — exactly one of:
- first_order_new_product: the filer's FIRST order/purchase order/commercial contract for a product, platform or technology that is new / newly launched / just out of development.
- first_order_new_customer: a first order from a particular new customer (or first volume order) for a product the filer already sells.
- first_order_new_market: first order in a new geography, segment, channel or application for an existing product line.
- first_production_scale_run: first commercial-scale / production run / first production of a plant, line or product at commercial scale (manufacturing milestone, not a sale).
- first_commercial_deployment_or_delivery: first commercial shipment, delivery, installation, deployment, go-live, commercial launch with a customer, first units shipped.
- design_win: first design win / design-in / selection of the filer's component into a customer product.
- planned_or_expected: the "first" event is only expected, planned, targeted or a goal — not yet happened.
- third_party_event: the milestone belongs to someone else (customer, partner, competitor, industry), or the filer is the BUYER.
- boilerplate_or_irrelevant: risk-factor/definitional/legal boilerplate, generic history with no dated new event, accounting text, "first" in an unrelated sense, or no such event.
status: "completed" | "expected" | "unclear".
filer_is_supplier: true if the filer (or a subsidiary) is the seller/supplier/producer; false if buyer or someone else's event; null if unclear.
event_timing — relative to the filing date: "announced_now" (presented as news in this filing, or within the period it reports on, or dated within ~120 days before filing; also when undated but presented as a new development), "historical" (dated > ~120 days before filing, or presented as background/company history), "unclear".
qualifies: true only if event_type is one of the six milestone types (first_order_new_product, first_order_new_customer, first_order_new_market, first_production_scale_run, first_commercial_deployment_or_delivery, design_win) AND status is "completed" AND filer_is_supplier is true AND event_timing is not "historical". Otherwise false.
quote: a VERBATIM contiguous excerpt (30–300 characters) from the window supporting your judgement. Line breaks in the file are only wrapping — join with a single space. No ellipses, no stitching.
comment: ≤ 30 words, factual (e.g., why it fails, timing words relied on, anything notable such as a large incumbent's routine "first").

Keys EXACTLY in this order: {"aid": str, "event_type": str, "status": str, "filer_is_supplier": true|false|null, "event_timing": str, "qualifies": true|false, "quote": str, "comment": str}

Do not skip items. Final message: the validator's last line plus counts of qualifies true/false.
