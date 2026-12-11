# Trajectory pilot, amendment 1 (10 Dec 2026 ~11:20 GMT+1, after fetch and masking, before any LLM reading)

## A. SEC access
- **First fetch run.** The first run (09:00 UTC) requested legacy plain-text documents with the anonymous agent and got 11 HTTP 403 refusals before it was stopped. `fetch_docs.py` now records such URLs as `deferred:legacy_txt_requires_declared_ua` **without requesting them**.
- **Constantin's reply.** On 10 Dec at 10:28 he answered the coverage-gap note with "I am OK with that". This is read as acceptance of the gap, **not** as approval of a declared contact User-Agent. No personal contact was used.
- **Final fetch.**
  - 36 cases; 1,518 8-K filings in window, 1,429 with at least one readable document.
  - Documents: 2,663 fetched and 183 deferred (legacy .txt).
  - One retry pass recovered all 9 transient 5xx document errors.
  - Form 4: 2,555 XML read, 25 pre-XML not read, 1 error. 13D/13G index rows: 560.
  - 6,857 logged requests in the main runs.

## B. Reading-pack size (token budget)
The masked 8-K text totals 15.96M characters; median filing 7.5k, p90 21k, max 336k characters. When reading packs are built (`packs.py filing_block`):
1. Lines that contain only numbers, currency signs, parentheses or punctuation (fragments of financial tables) are dropped.
2. Each filing is capped at 40,000 characters after step 1; the truncation is recorded in the pack header.

Together these cut the reading volume to about 87% and bound the worst case. Masked files on disk are unchanged. Quotes are validated against the pack text the reader saw.
