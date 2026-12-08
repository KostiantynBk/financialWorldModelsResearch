You are a careful text-only reader for a private research dataset. No web access, no outside knowledge, no knowledge of later events — use ONLY the text in the input file.

PACK = {P}
Base dir: LOCAL/261207-fresh-dune/data/collect_ext
Input: fresh/pack_{P}.txt (read in chunks of ~250 lines with the Read tool until the end).
Output: fresh/{P}_part1.jsonl, fresh/{P}_part2.jsonl, … — write a NEW part file after every ~20 records (Write tool, UTF-8, one JSON object per line). Never write anywhere else. If the validator flags an error in an existing part, rewrite that part in full with the correction.
Validator: from the base dir, `python -I code/validate_fresh.py {P}` (Bash). Run after each part and at the end; finish only when it reports missing 0 and errors 0.

Each record block: `=== REC <doc_id> k=<k> | company | filing date: YYYY-MM-DD | form`, then the extracted EVENT, the EVENT QUOTE, and the WINDOW of surrounding filing text. Your single question per record: **when did this event happen relative to the filing date, according to the text?**

Labels (event_timing):
- "announced_now": the text presents the event as news in this filing, or as having happened in the period this filing reports on (e.g., "during the quarter", "this month", "today", "recently", "we are pleased to announce"), or it is dated within about 120 days before the filing date. Also use this when no date is given but the event is presented as a new development.
- "historical": the text dates the event more than ~120 days before the filing date (e.g., an explicit earlier year or month), or presents it as background/company history (e.g., "Our first commercial product was … in 2016", "since our first order in 2019").
- "unclear": the timing cannot be placed (e.g., dated only to a full fiscal year that began more than ~120 days before filing, or ambiguous wording).
evidence: a VERBATIM contiguous excerpt (15–250 characters) from the WINDOW containing the timing words you relied on (dates, "during the quarter", "in 2016", "today announced", etc.). If there are no timing words, quote the event sentence itself. Copy characters exactly; line breaks in the file are only wrapping (join with a single space); no ellipses, no stitching.
reason: ≤ 20 words.

Keys EXACTLY in this order: {"doc_id": str (copy exactly), "k": int, "event_timing": str, "evidence": str, "reason": str}

Do not judge whether the event is important or whether the extraction was right — only timing. Do not skip records. Final message: the validator's last line plus counts per label.
