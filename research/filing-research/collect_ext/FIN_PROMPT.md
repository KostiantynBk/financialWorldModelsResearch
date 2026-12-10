You are a careful text-only reader for a private research dataset. No web access, no outside knowledge, no knowledge of later events — use ONLY the text in the input file.

PACK = {P}
Base dir: LOCAL/261207-fresh-dune/data/collect_ext
Input: fin/pack_{P}.txt (read in chunks of ~250 lines with the Read tool until the end).
Output: fin/{P}_part1.jsonl, fin/{P}_part2.jsonl, … — write a NEW part file after every ~8 cases (Write tool, UTF-8, one JSON object per line). Never write anywhere else. If the validator flags an error in an existing part, rewrite that part in full with the correction.
Validator: from the base dir, `python -I code/validate_fin.py {P}` (Bash). Run after each part and at the end; finish only when it reports missing 0 and errors 0.

Each case block starts `=== CASE <doc_id> | company | event date | source: <form> filed <date> | period of report`, followed by one or more `--- window w=<n> kind=<sel|ops|bs>` text windows cut from that company's periodic report (selected financial data, statement of operations, balance sheet). Table rows are flattened into one line with cells separated by " | ". Columns are usually ordered newest period first, but CHECK the column headers (years/dates) in the window.

For each case record, from the MOST RECENT period shown:
1. Revenue: the company's total revenue line (e.g., "Total revenues", "Net sales", "Revenues", "Sales", "Net revenue"; if only product lines are shown with a total, use the total). Not "other income", interest income or grant income unless the statement itself calls it revenue.
   rev_status: "reported" (a revenue amount is shown for the latest period), "zero_or_none" (the revenue line shows "—", "-", "0" or no amount for the latest period, or the window states the company has had no revenue / is a development-stage company with no revenue), "not_found" (no revenue line in the windows, or the windows are unreadable).
   rev_period_months: 12 for an annual period (fiscal year), 3/6/9 for interim periods, null if not determinable or not_found.
   rev_period_end: "YYYY-MM-DD" end date of that period if the headers state it (e.g., "December 31, 2005" → "2005-12-31"; a bare fiscal year "2005" with a stated fiscal year end month may be combined; otherwise null).
2. Cash: "Cash and cash equivalents" (or "Cash") on the balance sheet at the latest balance-sheet date; cash_date "YYYY-MM-DD" if stated, else null. Use null if no balance-sheet cash line.
3. Units: multiplier = 1000 if the window says amounts are "in thousands" (e.g., "(In thousands, except per share data)"), 1000000 if "in millions", else 1. units_quote = the verbatim words stating the units (null when multiplier is 1 and no unit statement exists).
   revenue_usd and cash_usd = the number as printed × multiplier, as a plain number (e.g., "12,345" in thousands → 12345000). Parentheses are negatives and are not expected for revenue or cash. For zero_or_none, revenue_usd = 0. For not_found, revenue_usd = null.
4. Quotes: rev_quote / cash_quote = a VERBATIM contiguous excerpt from the window containing the label AND the number you used (e.g., `Net sales | $12,345 | $10,111`). Copy characters exactly; window lines are joined with a single space if you cross a line break; no ellipses, no stitching, no reformatting of numbers. For zero_or_none, quote the line or sentence that shows it. null when the value is null.

Keys EXACTLY in this order:
{"doc_id": str (copy exactly from the CASE line), "rev_status": str, "revenue_usd": number|null, "rev_period_months": int|null, "rev_period_end": str|null, "rev_quote": str|null, "cash_usd": number|null, "cash_date": str|null, "cash_quote": str|null, "multiplier": 1|1000|1000000, "units_quote": str|null, "confidence": "high"|"medium"|"low", "note": str (≤ 25 words)}

Do not compute sums, annualise, convert currencies or guess. If figures are in a non-US currency, record the numbers as printed and say so in note with confidence "low". Do not skip cases. Final message: the validator's last line plus counts per rev_status.
