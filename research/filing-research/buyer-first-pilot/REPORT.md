# Buyer-first pilot — closed 7 December 2026

**Result: zero candidate award notices extracted, zero supplier/issuer mappings, zero usable histories.** The June 2024 test used the original dated NYC City Record editions for one civilian buyer: the Office of Technology and Innovation (OTI), including its historical heading aliases. No stock names, prices, or outcomes were used. This is a result for the frozen intake, not proof that the buyer had no awards.

## What the public sources supported

- **SAM.gov:** [public annual archive](https://sam.gov/data-services/Contract%20Opportunities/Archived%20Data?privacy=Public) lists a FY2024 CSV; the entry did not document file size or enough version history to identify original postings. The [public historical daily folder](https://sam.gov/data-services/Contract%20Opportunities/daily/historical?privacy=Public) exposed 6,532 unique dated legacy FBO entries through **7 November 2019**; none covered the planned modern window. The [live Opportunities API](https://open.gsa.gov/api/get-opportunities-public-api/) needs a key and returns latest active versions. No account, archive file, candidate notice, or federal award acquired.
- **NYC's structured feed:** [DCAS](https://www.nyc.gov/site/dcas/reports/city-record-data-sets.page) identifies [City Record Online](https://data.cityofnewyork.us/d/dg92-zbpx) as notices published in the city newspaper; its public schema defines `start_date` as the first date in the printed edition. The one grouped, no-vendor June 2024/OTI count request to dataset `dg92-zbpx` returned **503**. That is an unavailable request, not a zero count, permission denial, or evidence that the site as a whole was down. No retry or alternate API access.
- **Official printed editions:** one GET for each of the 19 fixed editions linked from [DCAS's 2024 edition index](https://www.nyc.gov/site/dcas/about/cityrecord-editions-2024.page), all 19 HTTP 200, **492 pages and 103,156,676 bytes** parsed in memory. All issue dates/page counts matched between PyMuPDF and pypdf. Print establishes an issue date for text visibly in it, not intraday dissemination, first online announcement or the legal award date. No full issue, raw notice body, or contact retained in local output.

## Scan results

Both decoders found the same exact OTI heading/alias on these three pages of the frozen set (PDF page numbers), with no recognized standalone award marker in the reader's heading blocks:

| Edition | PDF page | Automated award candidates |
|---|---:|---:|
| [13 June](https://www.nyc.gov/assets/dcas/downloads/pdf/cityrecord/2024/cityrecord-06-13-24.pdf#page=18) | 18 | 0 |
| [26 June](https://www.nyc.gov/assets/dcas/downloads/pdf/cityrecord/2024/cityrecord-06-26-24.pdf#page=21) | 21 | 0 |
| [28 June](https://www.nyc.gov/assets/dcas/downloads/pdf/cityrecord/2024/cityrecord-06-28-24.pdf#page=24) | 24 | 0 |

An exact heading hit can occur outside an award section. Decoder agreement is an identity/page check, not an independent full-text award census. The detector depends on exact headings, a nearby award marker, and publication layout. Continuation/transposed lines or differently structured notices could be missed; the 503 means no structured count corroborates zero. Nothing establishes eligible publicly traded exposure, commercial materiality, longstanding vs new product, underestimation, early vs wait, or profit. No new month/buyer, second issue retrieval, study/fit, decisions/trades, Arena action, or Git work.

## Reproduction receipts

[Scope](SCOPE.md) · [Print scope](PRINT-SCOPE.md) · [HEAD length and corrected size guard](PRINT-SCOPE-v2.md) · [Independent decoder note](PRINT-DECODER-NOTE.md) · [Runner](scan_print_issues_v3.py) · Claim (local-only evidence) · [19 issue receipts](print-run-v3/summary.json). The first print GET stopped on its old declared-length guard with **0 body bytes**; the exact public HEAD lengths justified the size correction before any issue content. The Poppler stdin and regex-escape failures were offline, neither accessed the source. Four final invented controls passed (including wrong-day rejection). The final run ended **2026-12-07T13:30:18.588931Z**. Independent receipt check matched every per-issue result, all 19 declared lengths and both decoder page-locator lists; summary SHA-256 `ffb0701f095e6066e70c0e97e62e93633f4a7ede42bf6e63889f3ce6d3b61620`.

**Decision:** do not scale this city-PDF scan as the historical collection route. Prefer an index of as-published decisions with volume and original-version coverage, before spending effort on names' market histories. Keep the 0/approximately 20 usable histories shortfall visible and no source, pricing or follow-up authorization open.
