# Stage B1 spec — filing identifiers only (offline-built; navigator audits and runs once locally)

**Author and date:** the collector (Claude Opus 5.5 high, session `261205-refined-garnet`), 6 Dec 2026.
**Implements:** `ARCHIVE-STAGE-B-SCOPE.md`, SHA-256 `23ec50ed053293f7a2a2493da477bd00c8a1a4215825d328cda9b306520b3a0f`, section **B1** only.
**Input:** the frozen, navigator-verified `stage-a-live-2026-12-06/stage-a-result.json`, SHA-256 `9d1e6fa8fbc614d0d13c85108d765103cc99924541f98cf885f7b5b4b6cae5ac` (24 blocks, 23 CIKs). The collector made no SEC request and has no access to the contact. Earlier artifacts (v1/v2 specs, Stage A v1/v2) are unchanged.

| file (this folder) | SHA-256 |
|---|---|
| `stage_b1_runner.py` | `00e4c5732827d9c2b86ad1261ed00b593e1b0b3915f02dc4ac8816d1f1cd9624` |
| `test_stage_b1.py` (invented fixtures) | `14c924ce5f44755d5c32d9e9f26fda79a1d3715e8ff843b2e7ac0e67a1835237` |

**Offline checks:**
- `python -W error::ResourceWarning -m unittest test_stage_b1` → **40/40 OK**. The fixtures use invented CIKs 101–106, and a socket guard plus a fake transport and connection keep everything offline.
- **Dry run against the real frozen input, with a fake transport that answers 404 and no socket:** `load_frame` returns 24 blocks and 23 roots, in year-then-CIK order (8 roots for 2018, then 7 for 2021, then 8 for 2024). That makes 23 root calls, and all 24 blocks are reported `ROOT_UNAVAILABLE`, as expected for the fake 404s.
- **Worst-case request count:** 23 roots + 24 × 2 pages = **71 ≤ 72**.

## 1. Interface (in-process; the contact never goes into argv, environment or files)

```python
import importlib.util
sp = importlib.util.spec_from_file_location("stage_b1_runner", r"<...>\data\stage-b1\stage_b1_runner.py")
r = importlib.util.module_from_spec(sp); sp.loader.exec_module(r)
result = r.run_stage_b1(
    approved_user_agent="Independent Filings Research " + contact,
    reviewed_release={"label": "STAGE_B1_RELEASE",
                      "runner_sha256": "<stage_b1_runner.py>", "spec_sha256": "<this file>",
                      "scope_sha256": "23ec50ed…a0f", "input_sha256": "9d1e6fa8…ae5ac",
                      "attempt_marker_path": r"<absolute path that must not exist>"},
    out_dir=r"<new or empty directory>")
```

Run under `python -I`. The runner pins the scope path and the input path to the navigator's folder; the spec must sit next to the runner.

**Gate** (each failure raises `StageBStop` before any network access):
- the user agent must be the fixed label plus exactly one address, with no CR/LF;
- the release label and all **four** hashes must match;
- the frozen frame must be COMPLETE for exactly 2018/2021/2024, with unique blocks, 10-digit CIKs and a block count equal to `blocks_selected`;
- `out_dir` must be new or empty;
- the **one-use marker** is then created with `O_CREAT|O_EXCL`. If it already exists → `ATTEMPT_MARKER_EXISTS`.

## 2. Network behaviour (pinned)

- **Host and routes:** host `data.sec.gov` only. Routes are exactly `/submissions/CIK{10 digits}.json` and `/submissions/CIK{same CIK}-submissions-{3–6 digits}.json`, regex-checked before each request.
- **Connection:** `http.client` with a verified TLS ≥ 1.2 context. No proxy (the environment is not consulted), no cookies, no redirects, no credentials. Request headers are only `User-Agent`, `Accept-Encoding: identity` and `Connection: close`.
- **Order:** one root per unique CIK, ordered by that CIK's first block year (2018, 2021, 2024), then numeric CIK. Each root is held in memory and reused for that CIK's later block. Its selected history pages are fetched right after it, and a page shared by two of that CIK's blocks is downloaded once.
- **Caps** (checked before every request; hitting one is recorded as a gap, never as zero rows):
  - ≤ **72 planned GETs**;
  - ≤ **6 retries** in total, and at most **1 retry per request**;
  - ≤ **2 history pages per block**;
  - ≤ **8 MiB per response**, raw and decoded. A Content-Length over the cap is never read. A gzip or deflate body that decodes past the cap becomes `GAP_RESPONSE_CAP`;
  - ≤ **128 MiB of total body bytes**. A request is made only if bytes read so far plus 8 MiB stays within 128 MiB, otherwise `GAP_BYTE_BUDGET`;
  - at least 0.55 s between request starts.
- **Retries:** only failures **before any body is read** are retried: 429/500/502/503/504, or a connection/timeout error. The wait is ≥ 10 s, or Retry-After if longer. Retry-After over 120 s → stop with `TEMPORARY_UNAVAILABLE`. A second failure of the same request → stop with `TEMPORARY_PERSISTENT`. Global retry cap exhausted → stop with `RETRY_CAP`.
- **Terminal stops** (no workaround):
  - denial: 401/403, a denial phrase in any non-JSON body, or HTML served with status 200;
  - `REDIRECT_REFUSED`;
  - `TLS_ERROR`;
  - `BODY_INCOMPLETE`: a 200 body that is interrupted or short. It is recorded and never fetched a second time;
  - `ENCODING_UNSUPPORTED`;
  - `HTTP_UNEXPECTED`.

  On a stop, `ciks_not_attempted` and `queue_status: PARTIAL_RUN_STOPPED` are written.
- **Recorded as gaps:** 404/410 (`GAP_NOT_FOUND`), over-cap responses, invalid JSON, and schema problems (`GAP_SCHEMA`: missing or ragged required columns, CIK mismatch).
- **Ledger (`b1-ledger.jsonl`):** one line per attempt, with utc, route, kind, attempt, outcome, status, bytes, sha256 (for OK responses only) and a reason (an error class name). Headers, bodies, response strings and the contact are never written.

## 3. In-memory filtering — only these fields are ever read

- **Root:** only `cik`, read for an identity check, plus `filings.recent` and `filings.files`. Name, tickers, exchanges, SIC, former names, addresses and every other current-company field are **never accessed**.
- **Columns:** only `accessionNumber`, `filingDate`, `acceptanceDateTime`, `form` and `primaryDocument` (SEC's API page does not enumerate these; the runner checks they are present and fails closed to `GAP_SCHEMA`). Other columns (size, reportDate, items and so on) are ignored.
- **Window per block:** **Y-04-01 to Y-09-30** inclusive, by `filingDate` (strict `YYYY-MM-DD`).
  - Rows filed after a window are **discarded without being counted or stored**, so nothing about later filing activity survives.
  - Unparseable filing dates are counted.
- **Eligible rows:** form exactly `8-K`, `10-Q` or `10-K`. Amended and other in-window forms are counted only. The accession must be strictly `nnnnnnnnnn-nn-nnnnnn`.
- **Acceptance** (strict `YYYY-MM-DDTHH:MM:SS[.1–6 digits]Z`, fraction kept). Its timezone is **unverified**, so the date is tested two ways: the literal clock date, and the Eastern date of the stamp read as true UTC (with DST).
  - both readings in the window → kept, labelled `acceptance_basis: timezone_unverified…` and `as_of: day-level proxy; first-public time not claimed`;
  - neither reading in the window → receipt `acceptance_out`;
  - the two readings disagree → receipt `acceptance_ambiguous`. In practice that happens only right at the window edges;
  - missing or malformed → receipt `acceptance_missing` or `acceptance_malformed`. These are the rows with no defensible as-of time.
- **Primary document:** kept only if it matches a safe filename pattern; otherwise set to null and flagged.
- **History pages:**
  - Only `files` entries with the exact name pattern for **this** CIK and valid `filingFrom ≤ filingTo` are used. Anything else is counted as an invalid entry and flags the block.
  - A page is selected if its declared range overlaps the window, ordered by range start then filename. At most 2 are fetched. More overlaps → `overlap_pages_exceed_cap` and coverage `GAP`.
  - Page ranges are written only **clipped to the window**.
- **Coverage per block:**
  - `COVERED_BY_DECLARED_RANGES` means the union of the declared ranges covers the whole window with no gap. The `recent` block counts from its earliest filing date up to retrieval time, because SEC documents it as the most recent ≥ 1 year / 1,000 filings. History pages count over their declared ranges.
  - Otherwise `GAP`, or `ROOT_UNAVAILABLE`.
  - This shows coverage of returned metadata only, not completeness of EDGAR.
- **Merge** on `(year, CIK, accession)`. Identical repeats are merged, with their sources listed. Rows that disagree on form, filing date, acceptance or primary document are **excluded**, with a `contradictory_metadata` receipt.

## 4. Frozen queue and B2 prefix

- **Order:** within each year, sort by (filing date, numeric CIK, accession), then round-robin one per year: 2018, 2021, 2024.
- **Each queue row:** `seq, year, cik, accession, form, filing_date, acceptance_raw, acceptance_basis, as_of, primary_document, flags, sources, in_b2_prefix`.
- **Prefix:** the first ≤ **150** distinct accessions get `in_b2_prefix: true`. The full filtered queue is kept, along with `outside_prefix`.
- **Hash:** `queue_sha256` is the SHA-256 of the canonical `[seq, year, cik, accession, in_b2_prefix]` list. A B2 runner must bind it, together with the b1-result.json bytes.
- **Not done:** no re-scouring, reordering by candidate, or replacement of exhausted blocks.
- **Also written:** `counts`, `excluded_receipts` (in-window identifiers only), per-block `pages/flags/coverage`, `coverage_summary`, `blocks_not_reached` and `requests`.

## 5. Limitations

- **Timezone:** the timezone of `acceptanceDateTime` in the submissions JSON is unverified. Edge-of-window rows are therefore excluded as ambiguous rather than guessed.
- **Snapshot age:** submissions history is a current snapshot of historical metadata and may be reprocessed or incomplete. Coverage is judged from the provider's declared ranges.
- **Frame:** the 24 blocks are a small SIC-banded frame, not a census. A low row count is a coverage result for this route.
- **Next step:** B2 (document lookup) stays withheld until the navigator independently verifies the B1 output.
