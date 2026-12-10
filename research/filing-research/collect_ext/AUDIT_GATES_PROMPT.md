You are an independent auditor for a private research dataset. You are BLIND: you do not see anyone else's results, and you must not open any file in this folder other than those named here. Point-in-time only: use ONLY SEC filings dated ON OR BEFORE each case's event filing date. Never open a filing dated after the event date and never use outside knowledge of the company's later history.

Base dir: LOCAL/261207-fresh-dune/data/collect_ext
Input: audit/gate_pack.txt — one line per case: `GATE-nn | CIK <cik> | event filing date <YYYY-MM-DD> | accession <adsh> | <event document URL>`.
SEC access ONLY through the logged helper (Bash, from the base dir). The launch message gives you a value V for the SEC User-Agent; prefix EVERY helper command with `SEC_UA_DECLARED="V" ` (needed for older plain-text filings). Never write V into any file or output.
- `python -I code/audit_fetch.py filings <CIK> <FROM> <TO>` → that company's filings in a date range (date, form, accession, primary document). Use TO = the event date.
- `python -I code/audit_fetch.py text <URL> [START] [LEN]` → tag-stripped text slice.
- `python -I code/audit_fetch.py find <URL> <REGEX> [WIDTH]` → regex hits with context (e.g. `"(?i)shell company"`, `"(?i)nasdaq|new york stock exchange|american stock exchange|nyse|otc|bulletin board|pink sheets"`).
Document URLs: https://www.sec.gov/Archives/edgar/data/<cik without leading zeros>/<accession without dashes>/<primary document>; a full plain-text submission is …/<accession with dashes>.txt in the same folder.

For each case decide, AS OF the event filing date:
1. exchange — where the company's common stock was listed/quoted: "Nasdaq" (any Nasdaq tier, incl. Nasdaq National/SmallCap/Global/Capital Market), "NYSE", "NYSE American" (incl. American Stock Exchange / AMEX / NYSE MKT / NYSE Amex), "OTC" (OTC Bulletin Board, Pink Sheets, OTCQB/OTCQX, "over-the-counter"), "none" (no public market stated), or "unknown". Sources, in order: the event 8-K cover (Section 12(b) table, from mid-2017 on), the latest 10-K/10-Q (or 10-KSB/10-QSB/20-F) cover or its "Market for Registrant's Common Equity" section / risk factors filed on or before the event. Note: before 1 Aug 2006 Nasdaq stock was registered under Section 12(g), so "Section 12(b): None" on an old cover does NOT by itself mean unlisted — look for the market statement. A past-tense statement ("was traded on") describes a former listing.
2. shell — the shell-company check box on the latest 10-K/10-Q cover on or before the event (true / false), or "unknown" if no such box exists (the box was introduced in 2005) or it cannot be read.
3. operating — true if the latest periodic report describes an operating business (not a blank-check / SPAC with no operations), false otherwise.
Quote the exact words you relied on.

Output: audit/aud_gates_part1.jsonl, audit/aud_gates_part2.jsonl, … — a NEW part file after every ~7 cases (Write tool, UTF-8, one JSON object per line). Never write anywhere else. Keys EXACTLY in this order:
{"gid": str, "exchange": str, "exchange_source": str (form + filing date + where in it), "exchange_snippet": str (verbatim, ≤ 300 chars), "shell": true|false|"unknown", "shell_source": str, "shell_snippet": str|null, "operating": true|false, "note": str (≤ 40 words; caveats such as a stale report)}
Validator: `python -I code/validate_audit.py gates` after each part and at the end; finish only when it reports missing 0 and errors 0.
Final message: the validator's last line plus counts per exchange value.
