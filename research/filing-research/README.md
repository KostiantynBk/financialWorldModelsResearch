# Filing research checkpoint — 10 December 2026

Private research archive. These studies test **whether a reproducible historical case set can be collected**, not whether a stock was underpriced. They do not measure shareholder returns, trading performance, or investment edge. Worked examples are not training labels.

| Work | What is archived |
|---|---|
| [Selector design](early-milestone-selector-design.md) and [case acceptance](early-selector-case-acceptance-2026-12-07.md) | Decision-time inputs, comparable historical cases, and [why the price and expectation baseline still matter](underestimation-data-target-2026-12-07.md). |
| [Issuer-first SEC feasibility](early-milestone-feasibility/ARCHIVE-PILOT-REPORT.md) | Fixed 150-accession prefix, 221 screened documents, zero literal matches. Scope, runner/test sources and structured results. |
| [Dated announcement search](announcement-first-pilot/REPORT.md) | No usable original announcements from the frozen search ranks. Protocol and source-access findings. |
| [Automated fundamentals](automated-fundamentals-pilot/NUMERIC-REPORT-v3.md) | After the parser fix, 17 complete numeric cards out of 30 frozen filers. The separate [filing-date eligibility review](automated-fundamentals-pilot/ELIGIBILITY-AND-SEARCH.md) found 25 listed non-shells; liquidity was not tested. |
| [One-day disclosure retrieval](disclosure-day-pilot/VERIFIED-REPORT.md) | The named control filing was retrieved but its exact milestone was missed. Not a fully blinded or historical cohort test. |
| [Buyer-first procurement](buyer-first-pilot/REPORT.md) | 19 City Record issues, 492 pages, zero extracted awards; not proof there were zero awards. |
| [Completed event-first SEC pilot](collect/REPORT.md) | 2018–2022, name-free discovery, **158** issuer cases, **123** admitted, **35** core. Final decision-time [register](collect/out/register.json), [company list](collect/collected_companies.json), amendments, audits, code and separately identified [filing-only follow-ups](collect/out/outcomes.json). |
| [Completed historical extension](collect_ext/REPORT-EXT.md) | 2001–2024, **709** issuer cases, **467** admitted, **112** core, issuer-disjoint development ≤2017 (505/303/70) and evaluation ≥2018 (204/164/42). Blind audits: events 25/30, false rejections 0/15, gates 20/21, text revenue 12/12. Filing-only follow-ups after the seal and an offline red-flag scan. [CHECKPOINT.md](collect_ext/CHECKPOINT.md) is the superseded 8 December incomplete state; REPORT-EXT.md is authoritative. |

## Provenance and limits

The archive covers the two sessions titled **World Models for Optimal Execution** and the implementation handoffs their reports cite. The [5 December checkpoint](../experiment-register.md) already contains the earlier execution, BTC, Top Quant and allocation studies. Older local branch tips were compared by path, not merged: their reviewed source and findings were already archived, and the remaining unexported files are local traces, market-data-derived rows or superseded drafts. Repository licensing is unchanged.

Structured filing evidence (including short source quotations and locators) is included where it supports a claim or preserves a seal. Full filings, search result captures with source text, news/vendor material, downloaded archives, raw market series, fitted weights, runtime contacts, transport journals and transcripts are not included. Text-read financial windows, audit/timing/FIN packs and superseded code backups also stay local. Candidate and fetch indexes retain IDs, dispositions, digests and offsets where available, not scraped windows. Historical release records are **not** authorization to rerun anything; some preserved historical launchers expect local inputs not present here. The private answer key for the disclosure-day control remains local; the post-run verification documents the comparison.

The pilot's unnumbered `register.json` and `SEAL-cohort.json` are the authoritative **v4** pair. `register-v1` through `register-v3`, the matching seals, and `outcomes-v2.json` are superseded audit history. Pre-stage seals are retained as originally recorded; the adjacent `prestage-archive-check.json` files identify inputs omitted as raw text and code revisions changed after sealing. [Archive transformations](archive-transformations.json) records the digests of adapted paths and source-window indexes. Nothing in this archive grants redistribution rights or approval for public release.

## Offline verification

From this directory, `python -B verify_archive.py` checks the pilot cohort and outcome digests and counts, the sealed 709-case extension register, its audits, timing labels, follow-ups and export digests without reading the session directories or accessing the network. The original invented-data suites are in each pilot's `implementation/` folder. For the fundamentals parser suites, generate the invented ZIPs locally with `python -B test_offline.py --build-fixtures` and then run `python -B test_offline.py`. No study runner should be used as a test.
