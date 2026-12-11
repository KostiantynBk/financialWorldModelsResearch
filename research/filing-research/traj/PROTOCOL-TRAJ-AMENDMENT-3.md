# Trajectory pilot, amendment 3 (10 Dec 2026 ~15:00 GMT+1): extraction-only reading after the failed leakage gate

## Re-test result (seed 202612103)
Opus identified the company in **37/40** masked excerpts and the year within ±1 in 36/40 (`out/leak_test_r2.json`).
- The sample was clustered: 21 distinct cases, 7 items from one company.
- Remaining mechanical leaks: lowercase-start names, a 3-letter name stem, street addresses and a social handle.
- Content leaks dominate: partners, products, people, and event anchors that recover the year.

**Conclusion:** deterministic masking cannot anonymise these small-company filings to a strong LLM. Any LLM-agent backtest on these histories would be contaminated by hindsight.

## Decision (Constantin, 10 Dec 2026 14:57 GMT+1)
"Lets just not compare world model performace with an LLM. Just use LLM to see how articles reflect company's performance."
- No LLM-agent arm and no LLM-vs-world-model comparison on these histories.
- LLM readers are used for **extraction only**, under the frozen `EVENTS_PROMPT.md` and `PROFILE_PROMPT.md`: dated events with status, amounts, counterparty type and verbatim quotes; no quality, sentiment or "how promising" scores.
- Masking stays as a hygiene layer, not a blindness guarantee, so readers may recognise companies.
- The leakage results are reported as a finding. Year leakage means downstream models must not use LLM-derived text features that could encode calendar time or hindsight beyond the extracted facts.

## Hygiene fixes before any reading (`code/mask.py`)
- Company-name stems of ≥ 5 letters are masked in any letter case; a 3-letter first token of a multi-word name is masked when capitalised.
- Street addresses become `[ADDRESS]`; social-media handles are removed.

Masked texts and packs are regenerated from cache: same documents and same bake-off sample. No further leakage test (amendment 2). The rest of the protocol is unchanged: bake-off rule, escalation, profiles, audit.
