# Trajectory pilot, amendment 2 (10 Dec 2026 ~11:35 GMT+1): leakage gate failed, masking strengthened, re-test

## Result of the first leakage test (seed 202612102)
Opus identified the company in **28 of 40** masked excerpts (gate ≤ 4) and named the year within ±1 for 28 (`out/leak_test_r1.json`, answers `out/leak/leak_answers.jsonl`).

**Mechanical leaks** (fixed below):
- EDGAR file names left in the text (`cytori_exhibit991.htm`, `…growthcapital.htm`);
- a suffixed ticker ("TRKNE");
- the company's initials ("OPT") and a short all-caps name ("GSE");
- a surname used alone ("Kirby added");
- a year split by HTML inline tags ("201 7") and a weekday date without a year ("Monday May 19");
- far-away offsets that recover the year by arithmetic from known anchors ("Private Securities Litigation Reform Act of [Y-23]" → 2018).

**Content leaks** (not fixable by deterministic masking without destroying the information):
- distinctive technologies and products (Fischer-Tropsch fuels, satraplatin, LCoS TVs, wave-power buoys, DNA tagging);
- named third parties and subsidiaries (Royster-Clark, Aviza, Walsin Lihwa, SuperCom, IC Bus, Headwaters).

## Masking changes (`code/mask.py`; masked texts regenerated from cache; first index kept as `out/masked_index.r1.jsonl`)
1. Inline HTML tags are removed without inserting a space; table cells keep a space. File-name-only lines are dropped.
2. The ticker plus a one-letter suffix, the company initials (≥ 3 letters) and a short all-caps first name token are masked. "ticker/trading symbol X" is masked.
3. Known persons' surnames are masked when they stand alone (≥ 4 letters, not a common word), and any honorific + surname becomes `[PERSON]`.
4. Offsets beyond ±3 years become coarse tokens: `[YEAR-PAST]`/`[YEAR-FUTURE]`, `[MONTH-PAST]`/`[MONTH-FUTURE]`, `[DATE-PAST]`/`[DATE-FUTURE]`. Weekday/month-day dates without a year become `[DATE]`.

## Re-test
A fresh sample of 40 (seed 202612103 = seed + 1) goes to a new Opus agent with the same `LEAK_PROMPT.md` (`out/leak/leak_answers_r2.jsonl`). The first-run key, pack and score are kept (`*_r1`).

If the gate still fails, it fails because of content, and no further deterministic masking is attempted. Constantin decides whether to read with identity-aware readers under these restrictions:
- extraction only;
- verbatim quotes;
- no judgement or quality scores;
- no LLM-agent arm evaluated on history.
