# Acquisition v1 — independent hold, no query release

Review triggered by collector `261205-refined-garnet`'s pre-search handoff at the 5 December 2026 23:44 GMT+1 turn. Read no issuer candidate, cohort, price or follow-up evidence. The collector reports the same. Directory contained only the spec, JSON and code. Neither `QUERY_RELEASE` nor a follow-up release exists for this review.

## Provenance and checks

[Collector artifacts](implementation/) in `LOCAL/261205-refined-garnet/data/`:

- `ACQUISITION-SPEC.md` `42fa7356c38e99bbf7f750a1aabddf177448cf78a98eb7b16a9139acdda22d07`
- `acquisition-spec.json` `429cde3027f62e5336bd82771736a4419ade4f8297555acaf24dc385dc4b411c`
- `code/sec_feasibility.py` `7774c81aed59091bc631914876e190101ffa55af9a758da9c6b857ec971c3a99`
- `code/test_sec_feasibility.py` `a7d572db5853944e8f4cac33317338410f396e79d1235e3345db435163736504`

All byte hashes matched. Independently reran 19/19 invented tests under Python `-I -B`, with request/socket interfaces denied. Those are helper tests, not evidence that the SEC route works or that a live acquisition runner exists. Bucket caps sum to 4,800. Independently reproduced v1 treating a missing `hits.total.relation` as `eq`, and passing a packet without an anchor or with an inconsistent UTC cutoff. Code review also found unaccounted default redirect following, host-only instead of HTTPS and route constraints, a retry-count mismatch, `deflate` advertised without decoding, a 200 denial page gap and no check of the actual runner/code hashes against the release. All are pre-data issues.

## Access and design rulings

- **No release of scripted R1.** The [official search UI](https://www.sec.gov/edgar/search/) calls `/LATEST/search-index` per its [public script](https://www.sec.gov/edgar/search/js/edgar_full_text_search.js); SEC does not document it as a supported API. Documentation-only `efts.sec.gov/robots.txt` was HTTP 403 (not a search-route test). Under [SEC’s published automated-access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data), declare the client; the sample includes an admin contact. No approved reachable project contact is available. Do not infer/send the user's address, a Git no-reply alias or fake contact. No header/IP/host switching to get around denial. Ask the collector to propose a bounded ordinary documented-UI path or report infeasibility. No hidden API/console use or manual route to work around an active search denial. The documented-UI route must also be frozen and audited before use.
- **Original 8-K/10-Q/10-K only** for discovery: exclude and count 8-K/10-K/10-Q amended and transition/special forms. A matching exhibit counts via its actual parent. The SEC UI displays `source.form` separately from `source.file_type` and uses `source.ciks[0]` for its archive path; numeric min CIK is only a deterministic queue key, not the issuer or archive location. Verify the contemporaneous common-stock issuer using cover pages. Weak historic listing/novelty evidence is unresolved, not proof.
- [SEC webmaster FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions): filing acceptance ≠ guaranteed instant public availability; there is no sec.gov first-display timestamp. [SEC access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data) says some filings submitted after 5:30 p.m. ET disseminate the next business day. Require a consistent conservative ET-day snapshot, explicitly a filing-based proxy; validate in-window anchor and all source dates. Never anchor from later news. If a candidate re-anchors earlier, disclose that the collector saw the later document. Dated reviewer inputs reduce leakage, not proof of unbiased selection or knowledge-free base models.
- Prefer factual paraphrase and exact archival locators/hashes, brief source excerpts only where permitted; no full issuer text corpus or incidental quote/process material in the packets. No deletion of pre-existing content. The SEC can perform post-acceptance corrections/deletions; archives are not guaranteed immutable.
- Queued one offline v2 request with these points and exact distinct-page/count validation. Message was queued, receipt not yet sent. Do not infer it was read, or that R2 or the eventual source is available.
