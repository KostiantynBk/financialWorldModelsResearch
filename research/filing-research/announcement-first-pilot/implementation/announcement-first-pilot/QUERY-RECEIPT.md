# Fixed-query receipt — 6 December 2026 UTC

Execution route: native `web_search` only. Each of the 14 calls made one attempt through the native primary (ChatGPT, error names `gpt-6.2-sol`) and returned ranks via its built-in DuckDuckGo fallback. All 14 primary attempts reported `web_search parse failed`; the trailing provider diagnostic was truncated by the tool. There was no reported DuckDuckGo hard error. Feedback links are counted as returned ranks but are service chrome, not document hits. No manual retries, substitutions, direct-URL discovery, or unexecuted fixed queries. Per-query timestamps were not exposed in the search responses; the receipt records the UTC run date only.

## Lane H — historical (execution order)

| ID | Requested cap | Actual returned ranks | Primary / returned-rank provider |
|---|---:|---:|---|
| H01 | 8 | 1 | parser failure / DuckDuckGo |
| H02 | 8 | 1 | parser failure / DuckDuckGo |
| H03 | 8 | 8 | parser failure / DuckDuckGo |
| H04 | 8 | 1 | parser failure / DuckDuckGo |
| H05 | 8 | 1 | parser failure / DuckDuckGo |
| H06 | 8 | 1 | parser failure / DuckDuckGo |
| H07 | 8 | 1 | parser failure / DuckDuckGo |
| H08 | 8 | 1 | parser failure / DuckDuckGo |
| H09 | 8 | 8 | parser failure / DuckDuckGo |
| H10 | 8 | 1 | parser failure / DuckDuckGo |
| H11 | 8 | 1 | parser failure / DuckDuckGo |
| H12 | 8 | 1 | parser failure / DuckDuckGo |

Exact submitted strings (one line per call, H01–H12):

```text
("first commercial batch" OR "first production-scale batch" OR "first commercial-scale batch" OR "first commercial-sized batch") materials press release after:2017-12-31 before:2022-01-01
("first production run" OR "first production lot" OR "initial lots") ("commercial scale" OR "commercial line") (resin OR material OR powder OR coating) announcement after:2017-12-31 before:2022-01-01
("initial production" OR "first output") "commercial-scale" (cathode OR anode OR graphite OR electrolyte OR "rare earth") press release after:2017-12-31 before:2022-01-01
("produced its first batch" OR "produced the first batch" OR "produced the first lot") (chemical OR "recycled resin" OR "engineered material" OR semiconductor) announcement after:2017-12-31 before:2022-01-01
("first commercial production" OR "first commercial output") ("specialty materials" OR "refined material" OR "recycled material") announcement after:2017-12-31 before:2022-01-01
("first tonne" OR "first ton" OR "first lots") ("production facility" OR "commercial line") (feedstock OR powder OR metal OR material) announcement after:2017-12-31 before:2022-01-01
("first commercial batch" OR "first production-scale batch" OR "first commercial-scale batch" OR "first commercial-sized batch") materials press release after:2021-12-31 before:2025-12-01
("first production run" OR "first production lot" OR "initial lots") ("commercial scale" OR "commercial line") (resin OR material OR powder OR coating) announcement after:2021-12-31 before:2025-12-01
("initial production" OR "first output") "commercial-scale" (cathode OR anode OR graphite OR electrolyte OR "rare earth") press release after:2021-12-31 before:2025-12-01
("produced its first batch" OR "produced the first batch" OR "produced the first lot") (chemical OR "recycled resin" OR "engineered material" OR semiconductor) announcement after:2021-12-31 before:2025-12-01
("first commercial production" OR "first commercial output") ("specialty materials" OR "refined material" OR "recycled material") announcement after:2021-12-31 before:2025-12-01
("first tonne" OR "first ton" OR "first lots") ("production facility" OR "commercial line") (feedstock OR powder OR metal OR material) announcement after:2021-12-31 before:2025-12-01
```

Total H: **12/12 calls, 26 ranks** (10 feedback, 16 non-feedback; 10 unique URLs including feedback; 9 unique non-feedback URLs). Complete rank titles, URLs and dispositions are in `RANK-SCREEN.tsv`.

## Lane C — separate date-known, ticker-free control

| ID | Requested cap | Actual returned ranks | Primary / returned-rank provider |
|---|---:|---:|---|
| C01 | 10 | 1 | parser failure / DuckDuckGo |
| C02 | 10 | 2 | parser failure / DuckDuckGo |

Exact submitted strings (C01–C02):

```text
("commercial sized batch" OR "commercial-sized batch" OR "commercial scale batch") ("first batch" OR "first commercial" OR "first production") material announcement after:2026-11-30 before:2026-12-06
("first commercial-sized batch" OR "completed its first production run") (material OR manufacturer) after:2026-11-30 before:2026-12-06
```

Total C: **2/2 calls, 3 ranks** (2 feedback, 1 unrelated help page; 2 unique URLs). **No ranked control hit**; verification of the known original, if allowed independently, is not discovery. The returned date syntax help page does not establish that the engine honored the date modifiers. No ranked source was opened in either lane before logging.
