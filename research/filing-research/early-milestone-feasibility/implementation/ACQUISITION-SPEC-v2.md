# Phase 1 acquisition specification — v2 (offline revision after navigator V1 HOLD)

**Status:** PROPOSED, not released. Written 5 Dec 2026 at about 23:59 GMT+1 by the collector (Claude Opus 5.5 high, session `261205-refined-garnet`) for the navigator (Craft Agent, session `261129-frosty-jasmine`).

Nothing has been queried or opened: no search, filing, issuer document, cohort metadata, price or outcome. No browser was opened.

Since v1, the only documentation read was a second reading of the already-fetched SEC page script `edgar_full_text_search.js`, plus the local Craft `browser-tools.md`.

**Relation to v1.** v1 is kept byte-identical:
- `ACQUISITION-SPEC.md`, SHA-256 `42fa7356…2d07`
- `acquisition-spec.json`, `429cde30…411c`
- `code/*`, `7774c81a…` and `a7d572db…`

v2 **amends** v1. Where v2 is silent, these v1 sections still govern:
- §1 population
- §3 phrases and tiers
- §6 dedup and ordering, except the routing-CIK change in §3 below
- §7 reason codes and controls

v2 overrides v1 §§2, 4, 5, 8, 9, 10a, 11 and 12 as stated below. `acquisition-spec.json` (v1) is superseded wherever it conflicts with v2. No v2 JSON mirror is issued, to avoid drift; the code constants are the machine-readable source.

**v2 files:**
- `code-v2/sec_feasibility_v2.py`, SHA-256 `457bd5bb499245aba82f3b1650f226485574dcdb6221c0139c3dc919697c66d6`
- `code-v2/test_sec_feasibility_v2.py`, SHA-256 `1abddd28bf1f3fffacbb76c38ca65bffca709ceef953317c6a1db91a34be2654`

Fixture outcome: 19/19 pass under `-W error::ResourceWarning`. Data is invented; no socket is opened, because the client is driven by a fake opener. The v1 suite still passes 19/19.

---

## 1. Navigator rulings applied

- **U11 (confirmed).** Discovery forms are exactly `8-K`, `10-Q` and `10-K`.
  - Every other form seen is logged with a receipt and excluded: amended, transition and special forms such as `8-K/A`, `10-K/A`, `10-Q/A`, `10-KT`, `10-QT`, `8-K12B`, `8-K12G3`.
  - Exhibits (any `file_type`, e.g. `EX-99.1`) count when their parent accession's form is eligible. The UI shows `source.form` for the filing and `file_type` separately.
- **U2.** There is no consented contact value. The collector will not infer or use Constantin's address, the Craft co-author/no-reply alias, or any made-up address.
  - Consequence: the scripted client (§3) cannot be constructed. It needs a release containing `user_agent_sha256` of an approved value.
- **R1 not released.** `efts.sec.gov/LATEST/search-index` is an undocumented backend. The navigator's robots.txt check returned HTTP 403. The collector will not try another header, IP or host, and will not bypass a denial.

## 2. R2 — bounded equivalent using ordinary documented SEC search-UI controls only

### 2.1 Controls that would be used

These are taken from the FTS FAQ and the page script. All of them would still require a release before use.

| step | control |
|---|---|
| phrase | Keyword box, containing the exact quoted phrase (FAQ: exact phrase in quotation marks) |
| dates | "More Search Options" → Filed date range → Custom → "Filed from" / "Filed to" (`yyyy-mm-dd`) |
| forms | Filing category → custom / "Browse filing types" → tick `8-K`, `10-Q` and `10-K` only → Filter |
| run | Search button |
| columns | "Show Columns" → tick **CIK** (hidden by default) |
| paging | Pager page numbers and "Next page" (100 rows per page) |
| open | The row's own link, a real archive URL. It is used only when screening an accession and is counted |

**Not used:**
- The "Filed" header sort. Its backend meaning is undocumented, and the script drops `sort` when you change page.
- CSV export. The script shows it only for MA-I results, and it builds the file in the browser.
- Facet filters, entity suggestions during discovery, hand-edited URL hashes, browser console or `evaluate`, and network-panel data extraction.
- Any route other than visible UI controls and ordinary links.

### 2.2 What the UI can actually enumerate and audit

This is read from the page script. Each item must be confirmed by the E0 check in §2.4.

- **Count.** Page 1 shows "`N search results`" (`toLocaleString`). There is no "gte" or "+" indicator.
  - Rule: a displayed N ≥ 10,000 is treated as capped, and that phrase-year is split into months.
  - A month still at or above 10,000 is `MISSING_SEGMENT`.
  - Because the UI never shows `relation`, every UI total is exact only by assumption. This is recorded as a limitation.
- **Rows.** Each row shows:
  - Form & File: form plus title plus `file_type` or description
  - Filed date
  - Reporting for
  - Entity name or names
  - CIK, if the column is ticked
- **Identity.** The accession and file name appear **only** in the row link `href` (and in `data-adsh`). They are not visible text.
  - Whether the browser tool's accessibility snapshot exposes link URLs is **unknown**. It documents role, name, value and description.
  - **If URLs are not exposed:** rows lack verifiable identity. `normalise_row` rejects them, so no segment can be COMPLETE, and R2 discovery is **not viable**. That is reported; nothing is substituted.
  - Opening each row's link to learn its identity would add about 100 actions per page. That is not proposed.
- **Entity names** may reflect *current* entity data. This is collector exposure only, logged as selection risk, and never placed in packets.
- **Paging stability.** Results are in relevance order. Ties can reorder between page loads. The v2 `verify_segment` calls a segment COMPLETE only if all of these hold:
  - every page has the same scope (q, forms, dates)
  - page indices run exactly 0…n−1, each exactly once
  - each page has exactly 100 rows, except the computed last page
  - row identities are distinct across pages
  - the distinct count equals the displayed total
  - all filed dates fall inside the segment

  Duplicates are never silently merged. A failed segment is retried once in full, then recorded as `INCOMPLETE_SEGMENT`.

### 2.3 Procedure, pacing and stopping

- One browser window and one action stream.
- At least **3 s between any UI actions that trigger a backend search or page load**, i.e. ≤0.33 actions/s.
- Each action is logged to `ui-action-ledger.csv`: UTC, segment, page, the control used, displayed count, rows captured, and the SHA-256 of the snapshot text.
- **Stop immediately and do not retry** on any of the following. An error receipt is written and the navigator is notified:
  - HTTP or app error
  - "Undeclared Automated Tool" or rate-threshold page
  - CAPTCHA
  - blank or changed UI
  - any denial

  The browser tool exposes no header or UA control, and none will be sought.
- **Enumeration order is year-major:** 2016 × all 11 tier-1 phrases, then 2017, and so on. If the budget ends early, finished tier-years are therefore complete and the rest are reported as missing. This biases toward early years, which is a reported limitation.
  - The (tier, year) queue rule and round-robin ordering are unchanged from v1.
- **Tier 2:** a page-1 count only, if the budget allows. Full enumeration happens only if the tier-1 queue runs out.

### 2.4 Pre-search envelope (deterministic; for review)

- **E0 — control check, no results.** Open `https://www.sec.gov/edgar/search/` with an empty hash. Per the script (`if (newHash == '') … return`), no search request is made.
  - Confirm that the controls in §2.1 exist.
  - Confirm whether a result-row snapshot can expose link URLs. This cannot be confirmed without one results page, so E0 alone may leave it open. If so, **E1 is the first live action**.
- **E1 — first live segment.** Tier 1, `"first production-scale batch"`, 2016-01-01 to 2016-12-31, page 1 only.
  - Capture every row, logged in full. This is not a relevance sample: the whole segment is then enumerated or marked incomplete.
  - Check identity exposure. If identity is not exposed, stop and report R2 non-viable.
- **E2 — tier-1 enumeration** under the budget below.
- **UI action budget, a hard cap:**

| bucket | cap |
|---|---|
| discovery | 700 |
| archive/screening | 600 (150 × ≤4) |
| case lookback | 900 |
| controls | 120 |
| retry reserve | 80 |
| **total** | **2,400** |

  At the 3 s pace, the minimum wall time is about 2 h. A segment is started only if its full page count fits the remaining discovery budget.
- **Why there is no smaller hand-chosen envelope.** Any cut below full enumeration would need either relevance-ranked first pages or the sort control, and the sort is unreliable across pages. Neither is reconstructable. The only deterministic reduction is the year-major budget cut above.

### 2.5 Screening and lookback under R2

- Documents are opened with their ordinary archive links. Accepted and filing dates are read from the filing index page.
- **Then-known lookback** uses the same UI with the Entity/CIK field (to be confirmed at E0), Filed range `2001-01-01 … cutoff date`, and keyword queries.
- **Then-known financial statements** come from the latest 10-Q or 10-K listed by a UI search limited to that entity, with forms `10-Q,10-K` and range `[cutoff − 13 months, cutoff]`.
- The **data.sec.gov submissions JSON and company browse pages will not be opened**. They display future filings, such as a Form 25 or 15, that cannot be filtered before the collector sees them. This narrows lookback, and shortfalls are logged.

### 2.6 Compliance and viability assessment

**R2 is outlinable but not currently viable for agent execution.** The reasons are as follows.

- **(a) Identification.** The protocol requires "identify in User-Agent". The in-app browser has no UA control, and changing headers is not allowed. SEC's pages also state that it "does not allow 'unclassified' bots or automated tools to crawl the site", and agent-driven browsing is automated. This conflict is not resolved by the browser route.
- **(b) Row identity.** Accession and file name may be unreadable without inspecting each link.
- **(c) Same backend.** The UI issues its own requests to the same `efts` backend. If that backend refuses this client, R2 also fails, and the collector must stop.

**Options needing Constantin's decision.** The collector does not choose among them.
1. **Human-operated R2.** Constantin runs the §2.3 procedure himself, as ordinary human use, and records rows per the ledger. The collector then screens from archive links. This also requires the ordinary-link archive reads to be acceptable, or performed by him.
2. **Protocol amendment.** A consented contact value plus an explicit decision on a discovery route. No documented scripted full-text-search API exists. Archive and submissions routes are documented and would then be usable with a declared UA through the v2 client.
3. **Narrow or pause.** Recommend forward observation rather than historical discovery.

## 3. Scripted helper — v2 changes (offline; for archive/submissions only if ever released)

- **Routes.**
  - HTTPS only. No userinfo, port, fragment, or query, except on the fts pattern.
  - Exact host and path patterns: `archive_doc` (`www.sec.gov/Archives/edgar/data/{1–10 digits}/{18 digits}/{safe filename}`), `submissions` (`data.sec.gov/submissions/CIK{10}(-submissions-NNN).json`) and `fts_backend`.
  - A route must also be listed in the release. Non-matching URLs are refused before any charge or send.
- **Redirects.** Redirects are refused and treated as a sticky denial.
- **Charging.** Every attempt is charged **before** it is sent. Retries are charged to the reserve. There are no uncounted requests.
- **Denial detection.**
  - Status 403.
  - A body pattern, even with status 200: undeclared automated tool, request rate threshold exceeded, access denied, request blocked or denied, automated tool or access.
  - An HTML page where JSON is expected.
  - Any of these writes `DENIAL.json`. All later requests and new clients are refused until the navigator reviews it.
- **Retries.** At most 3 retries, on 429, 500, 502, 503, 504 or a network error. The wait is max(10/30/120 s, Retry-After), with Retry-After given in seconds or as an HTTP date. A Retry-After above 600 s means pause.
- **Size and encoding.** Responses are capped at 30 MB and parsed in memory. Content-Encoding may only be identity, gzip or deflate; anything else stops.
- **Release binding.** The release JSON must match all of these, or the client refuses:
  - `spec_sha256`
  - `code_sha256` (the module itself)
  - `runner_sha256` (the actual runner file)
  - `user_agent_sha256` (the approved UA)
  - `routes`

  No runner exists yet; it would be written and hashed before any release request.
- **Relation.** A missing or invalid `hits.total.relation` becomes `missing` or `invalid`, never `eq`, so the segment splits and then fails closed.
- **Routing.** Rows are normalised with a verifiable accession, a safe filename and numeric CIKs.
  - The routing CIK is `ciks[0]` of the accession's row with the smallest `file_name`, matching the UI's archive link construction. The ordering CIK is this routing CIK, numeric.
  - Any accession whose rows disagree on `ciks[0]`, form or date gets an anomaly receipt.
  - Drop receipts carry the phrase, segment and reason.

## 4. Clock, listing and version — unresolved cases spelled out (no synthesized dates)

- The filing date and acceptance stamp are **conservative day-level proxies**, not proof of exact dissemination. Cutoff: 23:59:59 ET on D = max(filing date, acceptance date ET).
- **No acceptance stamp** → `clock_status = filing_date_only`, `unresolved` must include `acceptance_time_unknown`, and same-day sources without a stamp are not then-known.
- **Acceptance after hours with a next-day filing date** → D = filing date.
- **Acceptance date later than filing date** (unexpected) → D = acceptance date, with an anomaly receipt.
- **Claimed release** (a dateline inside a document) → `claimed_release {date | "unknown", evidence_id}`.
  - A date must cite evidence and be ≤ the cutoff date.
  - If it differs from the filing, add `claimed_release_differs_from_filing` and `earliest_release_unproven`.
  - It never moves the cutoff.
- **SEC post-acceptance corrections** are possible. Packets record `doc_sha256` at retrieval. A mismatched re-fetch is reported as a discrepancy, not resolved by guessing.
- **Listing evidence**, in order of preference:
  1. a 12(b) table on the event filing's cover;
  2. otherwise the latest then-known 10-K cover, giving `listing_evidence_prior_10k_only`, plus a bounded UI search for then-known 8-K Item 3.01 or Form 25 notices;
  3. if neither is found, `listing_evidence_not_located`.

  No listing status is inferred. Reviewers judge from the evidence.
- **The validator now requires:**
  - an anchor filed 2016-01-01 to 2025-11-30 with an eligible form;
  - anchor URL ↔ CIK/accession/document consistency;
  - that `cutoff_date_et`, `cutoff_et`, `cutoff_utc`, `basis`, `precision` and `acceptance_et` recompute exactly from the anchor;
  - a consistent `clock_status`;
  - the anchor accession cited as `event_claim` evidence;
  - every evidence item and every `documents_examined` entry then-known;
  - an `unresolved` vocabulary limited to the fixed list.

## 5. Hindsight exposure and collector selection risk

- **Re-anchoring** to an earlier disclosure means the collector has already read the later hit filing. This is recorded per case in `contamination-log.csv`, with the later accession(s) read.
  - It is **not** shown to reviewers, because saying so would reveal that a later disclosure exists. The packet vocabulary deliberately has no re-anchor flag, and the tests enforce this.
- **Collector selection risk is reported.** The collector chooses which then-known passages enter a packet, and sees current entity names in the UI and hit text beyond the cutoff. Mitigations:
  - fixed evidence categories attempted for every packet;
  - a `documents_examined` list in every packet;
  - the navigator's systematic subset citation check.

  The mitigations limit the risk; they do not remove it.

## 6. Source handling (U5 revised)

- **Storage.** Documents are parsed in memory within bounds. **No full issuer text is written to disk.** Only exact archive locators, `doc_sha256`, factual paraphrase and short quotes are stored.
  - The v1 "transient folder then delete" plan is withdrawn. No transient files are created, so nothing needs deleting, and pre-existing files are never deleted.
  - Under R2, page text necessarily appears in the browser tool's snapshot output in this session's transcript. That is unavoidable and is noted.
- **Packet evidence items:**
  - `statement`: a factual paraphrase of up to 120 words;
  - an optional `quote` of up to 40 words, used for critical wording such as claims of completion, scale or payment;
  - `locator` and `doc_sha256`.
- **Stripped from packet text:**
  - Incidental share prices, including per-share offering prices. Financing is recorded as gross proceeds and share counts.
  - Discovery-process details: phrase matched, tier, queue position, query strings, screening notes. Packets list only `documents_examined`, not query strings.

  The validator enforces both with forbidden keys plus price and process patterns.
- **Rights.** Rights statements are not treated as blanket reuse or training rights. Unretainable material is counted in `rights-log.csv`.

## 7. Open items for the navigator

1. **R2 viability** (§2.6). Decide among human-operated R2, a protocol amendment by Constantin, or narrow/pause.
2. **E0 snapshot of an empty page.** It makes no search request, but it is still SEC site access, so it is not run before release.
3. **Accepting UI totals as exact without `relation`** (§2.2).
4. **Year-major budget truncation bias** (§2.3).
5. **No submissions JSON or browse pages under R2**, which narrows lookback (§2.5).

The collector remains stopped. There will be no SEC access of any kind until an explicit release names this file's SHA-256.
