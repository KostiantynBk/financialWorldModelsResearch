# Stage A spec v2 — pre-data size correction (offline-built; navigator runs once locally)

**Author and date:** the collector (Claude Opus 5.5 high, session `261205-refined-garnet`), 6 Dec 2026.
**Implements:** `ARCHIVE-PILOT-SCOPE-v2.md`, SHA-256 `cfe28621c4f7ee919223c13303b1ba35314b70a4bbfec1c1fb89c9a6957892bf`.
**Status:** no request has been made, and the collector has no access to the contact. **v1 is preserved unchanged:** `stage-a/STAGE-A-SPEC.md` `3f6dadcf…`, `stage_a_runner.py` `267ebf20…`, `test_stage_a.py` `b5d1ad2f…`; its 23 tests still pass.

| file (this folder) | SHA-256 |
|---|---|
| `stage_a_runner_v2.py` | `a1fe7daaadd6b2baa076b0d43f9c19893b83027f5038a59759bb2d1d2515363f` |
| `test_stage_a_v2.py` (invented fixtures) | `82602f680a024e8bc3e21b9e60ab798d206cc38df24ea3b9495605af196d357e` |

**Offline checks:** `python -W error::ResourceWarning -m unittest test_stage_a_v2` → **33/33 OK**.
- A socket guard makes any real connection attempt fail the suite.
- The transport is tested against a fake `HTTPSConnection`.

Everything in v1 `STAGE-A-SPEC.md` §§1, 3–7 applies unchanged except for the deltas below. That covers documentation sources, gate, network rules, SUB parsing, bands and hash ranking, outputs, limitations and the next-gate outline. In the runnable interface, use `stage_a_runner_v2.py` and the hash of **this** spec.

## Deltas from v1

1. **Scope pin and caps.**
   - `SCOPE_PATH` is now `…/ARCHIVE-PILOT-SCOPE-v2.md`, and `SPEC_FILENAME` is `STAGE-A-SPEC-v2.md`.
   - `MAX_COMPRESSED_BYTES` is **128 MiB per archive**. That covers the documented 88.86, 93.37 and 118.58 MB packages, at most 384 MiB in total.
   - Unchanged: same three URLs and order, 48 MiB SUB per archive, **3 planned GETs + 3 total retries**, at least 0.55 s between starts.
2. **At most three archive-body reads.** `archive_body_reads` counts each HTTP 200 response whose body read began. Going over 3 stops the run with `BODY_READ_CAP`. A Content-Length over the cap is still not read and does not count.
3. **No retry once a 200 archive body has begun.**
   - The transport raises exceptions only **before** any body is read: connect, TLS handshake, request, status line. Only those, and the transient statuses 429/500/502/503/504, are retried under the global cap.
   - Errors **during** a 200 body read (timeout, reset, TLS read error, `HTTPException`) are returned as `body_error`, not raised. A short body (fewer bytes than Content-Length) is recorded as `ShortBody`. Either case gives the terminal stop **`BODY_INCOMPLETE`**, with no retry.
   - A defensive guard also converts any begun-body result that classifies as temporary into `BODY_INCOMPLETE`.
   - Denial still takes precedence, including a partial HTML block page.
   - The ledger records failed or incomplete 200s with status, outcome, bytes read, `body_started` and the `body_error` class name. It never records body bytes, headers or a partial digest.
   - **Interpretation flagged for the auditor:** scope v2 says *"connection failures before any archive body has been read"*. I implement this **per request**: a request is retryable only if its own body has not begun. Under the stricter whole-run reading, any connection failure after the 2018 body would be fatal. Please confirm the per-request reading or ask for the stricter one.
4. **Fractional acceptance precision is preserved.**
   - `accepted` is parsed as `yyyy-mm-dd hh:mm:ss` plus an optional fraction of 1–6 digits. The fraction is right-padded to microseconds and **not truncated**.
   - The latest record per CIK is chosen by (filed, full-precision accepted, accession). Accession breaks only exact equal timestamps.
   - The snapshot is **end-exclusive**: `accepted < YYYY-04-01 00:00:00`. So `23:59:59.999999` on 31 March is kept, and `00:00:00` or `00:00:00.0` on 1 April is excluded.
   - The coverage counter is renamed `original_rows_accepted_at_or_after_snapshot`.
   - `accepted_et` in the output is the **original string**, fraction included.
   - Fractions with more than 6 digits are counted as bad timestamps, not rounded.

## Added invented checks (beyond the v1 set)

| area | check |
|---|---|
| Pinned constants | 128 MiB / 48 MiB / 3 / 3 / 3, scope v2 path, spec v2 filename, package order |
| Fraction ties | `.5` beats `.25` in the same second (truncation would have picked the other accession); fully equal times fall back to accession |
| End-exclusive snapshot | `23:59:59.999999` and `23:59:59.5` are kept; `04-01 00:00:00` and `00:00:00.0` are excluded |
| `parse_accepted` | 7-digit fraction and an invalid date are rejected |
| Interrupted 200 | `BODY_INCOMPLETE` after 1 call: no retry, `archive_body_reads` = 1, ledger shows bytes, error class and no digest or body bytes |
| Short body | `BODY_INCOMPLETE` |
| Pre-body failures | connection reset, 503 and 429 are each retried; a full run completes with 3 retries and 3 body reads |
| Declared over-cap | not read, 0 body reads |
| Partial HTML block | `DENIED` |
| Transport (fake connection) | mid-body timeout is returned, not raised; short body detected; complete body OK; over-cap body untouched; pre-body reset raised; non-200 body is not an archive read; certificate verification required; only three request headers |
