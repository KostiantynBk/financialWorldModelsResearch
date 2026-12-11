# As-of company profile reader (trajectory pilot) — saved verbatim before any reading

You read masked excerpts of one company's latest annual report (and, if present, a later quarterly report), all filed BEFORE a decision date, and record what the company had achieved, what it planned and when, and its financial position, as stated at that time. The text is masked (`[COMPANY]`, `[PRODUCT]`, `[PERSON]`, `[CUSTOMER]`; dates become offsets from each report's filing date such as `[D-30]`, `[M+6]`, `[Q2 Y+1]`, `[Y-1]`, `[FY+1]`). Do not try to identify the company and do not use outside knowledge. Judge only from the text.

Base dir and input pack: given in the launch message. Each company block starts with `=== CASE <case_id> ===` and contains `--- DOC <id> | kind=annual|quarterly | filed=T-n days ---` sections (business description and MD&A excerpts; they may be truncated).

## Record per case (keys exactly in this order)
`{"case_id": str,
  "business": str (≤ 60 words: what it sells or develops, to whom),
  "stage": "pre_revenue" | "early_revenue" | "scaling" | "mature",
  "achieved": [{"what": str ≤ 20 words, "when": masked token or null, "quote": str}] (≤ 8, most important first),
  "planned": [{"what": str ≤ 20 words, "target": masked token or null, "quote": str}] (≤ 8; stated plans, targets, expected milestones),
  "guidance": [{"metric": str, "value": str, "period": masked token or null, "quote": str}] (≤ 5; numeric outlook only, else []),
  "cash": {"statement": verbatim quote about liquidity/funding needs or null, "runway_months_stated": number or null},
  "customers": {"concentration_quote": verbatim quote or null, "top_customer_share_pct": number or null},
  "risks": [str ≤ 12 words] (≤ 5, company-specific, not generic),
  "confidence": "high" | "medium" | "low"}`
Every `quote` (≤ 300 characters) must be copied **exactly** from the case's text, masked tokens included.

Write JSON Lines (one object per case, in pack order) to the output file(s) named in the launch message with the Write tool (UTF-8), a NEW part file after every ~5 cases. Never write anywhere else. Run the validator command from the launch message after each part and at the end; fix every error; finish only when it reports `missing 0 errors 0`. Final message: the validator's last line, stage counts, and up to five judgement calls.
