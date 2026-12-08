# Stage B2 spec — frozen archival document lookup and literal phrase screen (offline-built; navigator runs once)

**Author and date:** the collector (Claude Opus 5.5 high, session `261205-refined-garnet`), 6 Dec 2026.
**Implements:** `ARCHIVE-STAGE-B-SCOPE.md`, SHA-256 `23ec50ed053293f7a2a2493da477bd00c8a1a4215825d328cda9b306520b3a0f`, section **B2** only.
**Input:** the navigator-verified `stage-b1-live-2026-12-06/b1-result.json`, SHA-256 `3f112ae049d1fd99b1c37e8295a1d5bd46b1860278e625dc423cb5462928a2db`, queue SHA-256 `45caef5e30f67f8317920815132710a42c1d68a97e1a37b2e136ab1e53aae79e`. The queue has 170 rows and the prefix 150: 109 8-K, 37 10-Q and 4 10-K.
**Status:** the collector made no SEC request and has no access to the contact. Earlier artifacts are unchanged.

| file (this folder) | SHA-256 |
|---|---|
| `stage_b2_runner.py` | `192b5af23276a32eed6934b92fe14d207fbf52bc0cffd88e46733baf2814bf34` |
| `test_stage_b2.py` (invented fixtures) | `8835f4ae7ded2b4b21ec84c0f21e4b8305a587c44ab91bf739961cbe4eb2ec6e` |

**Offline checks:**
- `python -W error::ResourceWarning -m unittest test_stage_b2` → **36/36 OK**. The fixtures use invented CIKs 201–206, with a socket guard plus a fake transport and connection.
- **Dry run on the real frozen B1 input, with a fake 404 transport and no socket:** the hashes and queue hash verify, the prefix has 150 rows, there are 150 index calls, and all 150 come back `index_gap_not_found`, as expected for the fake 404s.
- **Worst case on the real prefix:** 150 index pages + 150 primary documents + 109 × 2 EX-99 exhibits = **518 ≤ 600** planned GETs.

## 1. Interface (in-process; the contact never goes into argv, environment or files)

```python
r.run_stage_b2(approved_user_agent="Independent Filings Research " + contact,
    reviewed_release={"label": "STAGE_B2_RELEASE", "runner_sha256": …, "spec_sha256": …,
                      "scope_sha256": "23ec50ed…", "input_sha256": "3f112ae0…",
                      "queue_sha256": "45caef5e…", "attempt_marker_path": r"<absolute, must not exist>"},
    out_dir=r"<new or empty>")
```

Load the runner via `importlib` under `python -I`, as for Stage A and B1.

**Gate** (failures raise `StageBStop` before any network access):
- the user agent (fixed label plus one address);
- the four file hashes;
- `queue_sha256` must equal both the recomputed canonical queue hash and the stored value;
- the B1 output must be COMPLETE, with `seq` running 1..n and at most 150 distinct prefix accessions;
- each prefix row must have a valid CIK, accession and form, a filing date inside its year's window, and a safe primary filename;
- `out_dir` must be new or empty;
- the one-use marker is created with `O_EXCL`.

**Outputs:** `b2-result.json` and `b2-ledger.jsonl`.

## 2. Network behaviour

- **Host and routes:** host `www.sec.gov`. Every request path must match `/Archives/edgar/data/{cik}/{18-digit folder}/{safe filename}`. Requests are built only from the queue CIK and accession and from filenames found in that accession's own index.
- **Connection:** verified TLS ≥ 1.2. No proxy, cookies, redirects or credentials. Headers are only `User-Agent`, `Accept-Encoding: identity` and `Connection: close`.
- **Per accession, in prefix `seq` order:**
  1. one `{accession}-index.htm` (≤ 1 MiB);
  2. the original primary document (≤ 8 MiB);
  3. for 8-K only, up to **2** `EX-99*` documents of type HTML or text, in index-sequence-then-filename order.

  No other links, data files, scripts or viewers are followed.
- **Caps:**
  - ≤ **600 planned GETs**;
  - ≤ **12 retries** in total, at most 1 per request, and only before any body is read. The wait is ≥ 10 s, or Retry-After if longer; Retry-After over 120 s stops the run;
  - ≤ **256 MiB** total body bytes. A request is made only if bytes read so far plus that request's cap stays within the limit, otherwise a gap is recorded;
  - at least 0.55 s between request starts.
- **Terminal stops:**
  - `DENIED`: 401/403, or SEC's block-page phrases ("undeclared automated tool", "request rate threshold exceeded"). Generic words such as "unauthorized" or "access denied" are deliberately **not** treated as denial, because ordinary filings contain them;
  - `REDIRECT_REFUSED`, `TLS_ERROR`, `BODY_INCOMPLETE` (never fetched a second time), `ENCODING_UNSUPPORTED`, `HTTP_UNEXPECTED`;
  - `TEMPORARY_PERSISTENT`, `RETRY_CAP`, `TEMPORARY_UNAVAILABLE`;
  - `SUSPECTED_SOFT_BLOCK`: 3 index pages in a row that cannot be parsed.
- **Recorded as gaps:** 404/410, over-cap bodies, and caps reached.
- **Ledger:** route, kind, attempt, outcome, status, bytes, and sha256 (OK responses only). It never contains headers, bodies or the contact.

## 3. Index verification ("original exact parent", then-known time)

- **What is parsed** (HTMLParser, nothing executed): `Filing Date`, `Accepted` (ET, `YYYY-MM-DD HH:MM:SS`), the `Form X` heading and the "Document Format Files" table (Seq, Description, Document link, Type, Size). The "Data Files" table is ignored.
- **Links:** normalised from either a plain archive path or `/ix?doc=`. A link must point into the **same accession folder**; any other link is counted as `links_outside_accession_folder`. Links that use another filer's CIK are flagged.
- **Fails closed, with no documents fetched:**
  - index form ≠ queue form (e.g. `8-K/A` against `8-K`) → `parent_form_mismatch`;
  - index filing date ≠ queue filing date → `index_filing_date_mismatch`;
  - Accepted date outside Apr 1–Sep 30 → `index_acceptance_outside_window`.
- **Missing Accepted:** the accession is kept, but flagged `acceptance_uncertain…`.
- **`acceptance_resolution`:** compares the index ET time with B1's stamp, giving `b1_literal_equals_index_et`, `b1_utc_converted_equals_index_et` or `mismatch`. This resolves B1's unverified timezone accession by accession.
- **Primary document:**
  - the index row whose filename equals B1's `primaryDocument` and whose type equals the form;
  - otherwise the lowest-sequence row of that form type, flagged `primary_resolved_from_index_type`;
  - otherwise `primary_not_in_index`.
  - A primary that is not HTML or text is skipped as `SKIPPED_NON_TEXT_FORMAT`.
- **Exhibit omissions** are recorded as `ex99_non_text_format` and `ex99_over_cap`.
- **Timing caveat:** documents are as-filed at the accession's acceptance. SEC can still make later corrections, which would show as a hash mismatch on re-fetch.

## 4. Text screen and stored evidence

- **Text extraction:** HTML is converted to text, skipping `script`, `style`, `head` and `ix:header`. Bytes are decoded as UTF-8, falling back to latin-1.
- **Normalisation:** lowercase, and **every run of hyphens, dashes or whitespace becomes one space**. As a result, the hyphen and space variants of a phrase normalise to the same string and both count.
- **Matching:** all **17** fixed phrases are matched literally and boundary-aware, so `first batch` does not match `first batches`. Provenance is kept: phrase, tier and normalised form.
- **Stored per document:** role, filename, status, bytes, sha256, encoding, normalised length and, for each matched phrase, its count plus up to 3 locators (character offset in the normalised text).
- **Snippets:** at most 10 per document, each 12 words either side of the hit. Email addresses, URLs and phone numbers are always redacted. Dollar amounts within six words of share, price or market wording are redacted.
- **Not stored:** full text or raw bodies.
- **Technical process detail** cannot be detected automatically. Snippets are kept short so the reviewers can screen them.
- **Summary:**
  - prefix size, accessions attempted and screenable;
  - unscreenable accessions by reason;
  - documents screened and not screened;
  - accessions and CIKs with any clue;
  - per-phrase document and occurrence totals;
  - `clue_accessions_by_cik`, so the same issuer can be deduplicated at review;
  - `accessions_not_attempted` if the run stops.
- **Interpretation note:** a clue is a literal match only. It does not establish a completed scale event, eligibility or an outcome. Zero clues is a coverage result for this route, not a reason to broaden it.

## 5. Limitations

- **Index layout:** the EDGAR index HTML layout is not formally documented. The parser fails closed (`index_unparseable`) and stops after 3 in a row.
- **Snippets** are drawn from the lowercased, normalised text.
- **Later context:** a 10-K or 10-Q filed in the window can describe events from before its date. Hits may also be cross-case context. Neither is placed into older packets.
- **Next step:** B3 and lookback stay withheld until the navigator audits the actual B2 output.
