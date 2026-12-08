# Stage A spec — archive pilot frame from SEC Financial Statement Data Sets (offline-built, not released)

**Author and date:** the collector (Claude Opus 5.5 high, session `261205-refined-garnet`), 6 Dec 2026.
**Implements:** `ARCHIVE-PILOT-SCOPE.md`, SHA-256 `3f44037674aee81ba1189f03f69bfd57bc5ac07d75cd616a6b1fe64a0bd8ba14`, "First release" items 1–3.
**What was read:** official SEC documentation only — no ZIP, issuer record or event document — and no request was made by this runner. The v1 and v2 files are unchanged.

| file | SHA-256 |
|---|---|
| `stage_a_runner.py` | `267ebf20cbd216f12dc87986cfb569a238bd9ced7d827e0663b2660924723685` |
| `test_stage_a.py` (invented fixtures) | `b5d1ad2ffb63beec7f971c43a73594aa786605e8f030c52b54ca58ee5a3f1490` |

**Offline checks:** `python -W error::ResourceWarning -m unittest test_stage_a` → **23/23 OK**.
- The suite replaces `socket.socket.connect` and `socket.create_connection`, so any real connection attempt fails the tests. One test confirms `https_get` hits that guard.
- All fixtures (CIKs, accessions, names) are invented and built in memory.

## 1. Sources verified from official documentation

**Landing page:** `https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets` (HTTP 200, no redirect, "Last Reviewed or Updated: Sept. 30, 2026").

Package links, relative hrefs on `www.sec.gov`:

| package | path | listed size |
|---|---|---|
| 2018 Q1 | `/files/dera/data/financial-statement-data-sets/2018q1.zip` | 88.86 MB |
| 2021 Q1 | `/files/dera/data/financial-statement-data-sets/2021q1.zip` | 93.37 MB |
| 2024 Q1 | `/files/dera/data/financial-statement-data-sets/2024q1.zip` | 118.58 MB |

The page notes: *"In December 2024, reprocessed Financial Statement Data Sets were posted … refreshed to only include the submissions and the numeric data from the primary financial statements as rendered by the Commission … The layout and fields remain the same apart from the NUM file."* The 2018 and 2021 packages are therefore probably reprocessed versions. That is recorded as a limitation.

**Technical documentation:** `https://www.sec.gov/files/financial-statement-data-sets.pdf`. Text was extracted locally with `pdftotext`; the text copy is kept in `../docs-untrusted/`, SHA-256 `c3289de3…`. The documentation states:
- **§4 File formats:** *"utf-8, tab-delimited, \n- terminated lines, with the first line containing the column names in lowercase."*
- **§5.1 SUB:** 36 fields, in this order: `adsh cik name sic countryba stprba cityba zipba bas1 bas2 baph countryma stprma cityma zipma mas1 mas2 countryinc stprinc ein former changed afs wksi fye form period fy fp filed accepted prevrpt detail instance nciks aciks`.
  - `adsh` is formatted `nnnnnnnnnn-nn-nnnnnn`.
  - `sic` is *"Four digit code assigned by the SEC as of the filing date"*.
  - `filed` is `DATE (yyyymmdd)`.
  - `accepted` is `DATETIME (yyyy-mm-dd hh:mm:ss)`.
  - `prevrpt` means *"TRUE indicates that the submission information was subsequently amended"*. It is later-derived, so **it is not used**.
  - *"EDGAR derived fields represent the most recent EDGAR assignment as of a given filing's submission date."*
- **Scope:** XBRL submissions with primary statements only (*"e.g., 10-K, 10-Q, 20-F, 40-F"*), *"including amendments of prior submissions"*. *"Data contained in documents filed after the last business day of the quarter will be included in the next quarterly posting."*

## 2. ⚠ Blocker: the scope's compressed cap is smaller than every documented package

- The scope sets **max 30 MiB compressed per package** (31.46 MB). All three listed sizes are larger: 88.86, 93.37 and 118.58 MB, which is about 84.7, 89.0 and 113.1 MiB.
- The runner pins the scope value exactly. As written, a run will therefore make **one GET**, read only the response headers, and stop with `SCOPE_CAP_EXCEEDED` at 2018 without reading the body.
- **Options (navigator or Constantin decides):**
  - **(a)** Amend the scope cap, for example to 128 MiB. The 48 MiB SUB cap and everything else stay as they are, and the ZIP is still held only in memory. One constant changes, which gives a new runner hash and requires a re-audit.
  - **(b)** Leave it as is, and expect a fail-closed stop.
- I made no other substitution, such as range requests or another dataset. Those would change the request count and route.

## 3. Runnable interface (in-process; the contact never goes into argv, environment or files)

```python
import importlib.util
spec = importlib.util.spec_from_file_location(
    "stage_a_runner", r"LOCAL/261205-refined-garnet\data\stage-a\stage_a_runner.py")
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
result = r.run_stage_a(
    approved_user_agent="Independent Filings Research " + contact,   # contact held in memory only
    reviewed_release={"label": "STAGE_A_RELEASE",
                      "runner_sha256": "<sha of stage_a_runner.py>",
                      "spec_sha256": "<sha of STAGE-A-SPEC.md>",
                      "scope_sha256": "3f44037674aee81ba1189f03f69bfd57bc5ac07d75cd616a6b1fe64a0bd8ba14"},
    out_dir=r"<new or empty directory>")
```

Run the interpreter with `-I`, from a working directory with no downloaded content. `python -I stage_a_runner.py` only prints the pinned constants; there is no CLI path for contact input.

### Gate (all checks run before any network access or file output)

- **User agent:** printable ASCII, at most 256 characters, exactly `Independent Filings Research ` followed by one address that matches a conservative email pattern. Anything else stops with `RELEASE_INVALID`; that covers CR/LF, a second address, and a missing or different label.
- **Release dict:** the label must be `STAGE_A_RELEASE`, otherwise `RELEASE_MISSING`. The runner, spec and scope SHA-256 values must match the actual files, otherwise `RELEASE_HASH_MISMATCH`. The scope path is pinned to the navigator's file, and the spec must sit next to the runner.
- **`out_dir`:** must be new or empty, otherwise `OUT_DIR_NOT_EMPTY`. Nothing is ever overwritten or deleted.

Gate failures raise `StageAStop`. Every later stop is written to `stage-a-result.json` with `run_status: STOPPED` and a fixed `stop_code`.

## 4. Network behaviour (pinned)

- **Requests:**
  - Host `www.sec.gov` only.
  - Three fixed paths, requested in the order 2018, 2021, 2024.
  - At most **3 planned GETs + 3 retries in total**.
  - One stream, at least 0.55 s between request starts.
- **Connection (`http.client`):**
  - `ssl.create_default_context()`, which checks the certificate and hostname, with TLS 1.2 as the minimum.
  - No proxy, because http.client does not read proxy environment variables.
  - No cookie jar, no credentials or netrc, no redirect following.
  - Request headers are only `User-Agent`, `Accept-Encoding: identity` and `Connection: close`.
- **Body limits:** bodies are read only up to the cap. A 200 response whose Content-Length exceeds the cap is not read at all. Non-200 bodies are read up to 64 KiB, and only to look for a denial.
- **Response classification:**
  - 401 or 403, a denial phrase in any non-ZIP body, or a `text/*` 200 body that is not a ZIP → `DENIED`. This covers soft blocks.
  - 3xx → `REDIRECT_REFUSED`.
  - 404 or 410 → `ROUTE_UNAVAILABLE`.
  - Any other unexpected status → `HTTP_UNEXPECTED`.
  - Content encoding other than identity → `ENCODING_UNSUPPORTED`.
  - Over the cap → `SCOPE_CAP_EXCEEDED`.
  - Not a ZIP, or a ZIP with an unexpected content type → `PACKAGE_MALFORMED`.
  - TLS error, including certificate failure → `TLS_ERROR`, never retried.
- **Temporary failures** (429, 500, 502, 503, 504, timeout, reset): wait max(10 s, then 30 s, then 120 s; or Retry-After), counted against the global retry cap.
  - Retry-After over 300 s → `TEMPORARY_UNAVAILABLE`.
  - Cap exhausted → `RETRY_CAP`.
- Any stop ends the whole run; there is no alternative access. Years already completed stay in the result, and `completed_years` lists them.
- **Ledger (`stage-a-ledger.jsonl`):** one line per attempt, with UTC time, year, route, kind, status, outcome, bytes and, for OK responses only, sha256. Headers, bodies and the user agent are never logged.

## 5. Package and SUB handling

- **ZIP checks** (the whole ZIP is held in memory only):
  - There must be exactly one root entry named `sub.txt`. A second entry with that name, or any entry whose basename is `sub.txt` in any letter case, is rejected.
  - The entry must not be encrypted, and must use stored or deflate compression.
  - The declared size must be within 48 MiB, and decompression is streamed with a hard 48 MiB limit. zipfile checks the CRC.
  - Nothing is written to disk. Other entries (`num/tag/pre/readme`) are never read.
- **SUB format:** strict UTF-8. The header must equal the documented 36 lowercase columns in order, otherwise `SCHEMA_MISMATCH`.
- **Row-level gaps** are counted, not repaired: wrong field count, bad adsh or CIK, duplicate adsh (every copy excluded), CRLF lines.
- **Frame rule, per year Y:**
  - Rows must have form exactly `10-K` or `10-Q`. 10-K/A, 10-KT, 20-F and other forms are counted as other.
  - `filed` must be a valid date from Y-01-01 to Y-03-31.
  - `accepted` must be valid and no later than Y-03-31 23:59:59. That is treated as ET, since EDGAR acceptance times are Eastern.
  - An optional fractional-seconds suffix on `accepted` is tolerated and counted, not assumed absent.
  - For each CIK, the latest record by (filed, accepted, adsh) is taken first; **its** SIC is then used. A missing or malformed SIC is counted and never replaced with a current value.
- **SIC bands:** `2800–2829`, `2840–2899`, `3330–3399`, `3670–3679`.
  - Within a band, rank by the hex SHA-256 of `archive-milestone-v1|YYYY|LO-HI|CCCCCCCCCC`, then by CIK. Take up to 2.
  - Unfilled slots are reported, never topped up. There are at most 24 blocks in total.
- **Output (`stage-a-result.json`):**
  - **Gate:** the gate hashes, request counts, `run_status`/`stop_code`, `completed_years` and `blocks_selected`.
  - **Per package:** URL, ZIP bytes and sha256, member name, member bytes and sha256, and coverage counters.
  - **Per band:** denominator, unfilled slots and the selected entries. Each entry carries `cik, accession, form, filed, accepted_et, sic, rank_sha256`.
  - Names, addresses, instance file names and every other SUB field are never written.
  - No whole-universe export.
  - "Zero eligible rows" appears as COMPLETE with zero denominators, which is distinct from STOPPED.

## 6. Limitations

- The FSDS frame covers only XBRL filers whose primary statements SEC renders. A CIK is a filer, not a listed security.
- SIC is a screening proxy.
- The packages may have been reprocessed in December 2024.
- `accepted` is assumed to be ET.
- A Q1 package may omit late-processed filings.
- This frame is not a census, and low yield later is a coverage result for this route.

## 7. Next gate (outline only — no event documents fetched; separate spec, runner and release)

- **Input:** the frozen `stage-a-result.json`, with at most 24 (CIK, year) blocks.
- **B1 — submissions history** (`data.sec.gov/submissions/CIK##########.json`, plus `files` pages that overlap ≤ Y-09-30): at most 3 requests per block, **≤72** in total.
  - Rows are filtered in code before storage or display. Keep only rows with filingDate ≤ Y-09-30 and an acceptance date ≤ Y-09-30.
  - The discovery set is form exactly `8-K`, `10-Q` or `10-K`, filed Y-04-01 to Y-09-30. Earlier rows are kept only for then-known lookback.
  - Entity-level current fields (name, tickers, exchanges) are never read. Later rows are discarded unseen.
- **B2 — screening:**
  - **Index pages:** per discovery accession, one `-index.htm`, **≤150**.
  - **Documents:** 8-K primary plus up to 3 `EX-99*`; 10-Q/10-K primary only. At most 15 MiB each, **≤450** in total.
  - **Phrase screen:** in memory, using the 17 core phrases with fixed normalization (lowercase; hyphens, en/em dashes and runs of whitespace become one space). Embedded links are not followed.
  - **Order:** accessions sorted by (file_date, CIK, accession) within each year, then round-robin across 2018, 2021 and 2024.
  - **Stop:** at 150 screened accessions or 30 provisional cases.
  - Omissions are recorded explicitly, with no inference from documents not seen.
- **B3 — then-known lookback:** at most 12 documents per provisional case (**≤360**), and at most 8 per control (≤48). Rows come from the already-filtered B1 history up to each case's cutoff.
- **Overall caps:**
  - Retry reserve ≤30. **Hard total ≤1,110 requests and ≤1.5 GiB.**
  - Same client rules as Stage A: no redirects, sticky denial, no raw-body retention.
  - Packets follow the v2 validator: then-known only, paraphrase of ≤120 words, quotes of ≤40 words, no prices or process detail.
- **Separation:** Stage B gets its own runner hash and release. Its collector-only log is kept apart from the frozen reviewer packets. Follow-up comes only after both reviews are sealed.
