# The agent learns its holdings: synthetic results and audit

**Audited 4 December 2026. Invented markets only.** The investing rule is *learned*, not
selected from a list of human-written formulas. Both learners detected a deliberately planted
opportunity and changed their allocations. Adding a learned market simulator sometimes helped
and sometimes hurt. **No real-stock performance was measured.** The UCI quarter in
`../../uci-equity-demo/` is a separate historical rule-selection demonstration.

The per-account file is [`whole_account_summary.csv`](whole_account_summary.csv): 44 accounts
(11 settings × 4 strategies), byte-identical to the audited version. Its columns are ending
dollars, net P&L, worst decline, fees, average equity, average largest-stock weight, traded
notional and fee rate. It contains no holdings, price rows or fitted weights.

## What the agent controls

- **Starting point:** one account starts with **$10,000** in cash.
- **Each decision:** the agent can hold any fraction in the five simulated stocks, keep any cash balance, or leave any fraction of the existing book untouched. All cash, or everything in a single stock, are both possible.
- **No built-in structure:** there is no permanent holding, prescribed hedge, momentum label, list of rules or penalty for abstaining. Cash and equal-weight buy-and-hold are *separate accounts*, not actions given to the learner.
- **Inputs:** a small neural policy reads five completed sessions of opening-gap and open-to-close returns, their cross-sectional summaries, and its own cash and holdings.
- **Training signal:** it learns by differentiating the **after-fee change in account dollars** through two decision steps. No critic is used.
- **Execution timing:** the policy commits before the next open. Old holdings take the move up to the open; the account then trades, paying 0.1% of the actual stock dollars bought or sold, and is marked at the close.
- **Not modeled:** interest, spread, price impact, shorting, borrowing and a terminal sale. Filling a value-weight order at one opening price is a paper convention.

**The two arms:**
- **Recorded-only (R)** trains on the observed portion of each invented history.
- **Model-assisted (I)** starts from identical network parameters and training dates. On some examples it replaces the second price move with a draw from a separate learned model.
  - That model is fitted only on dates before each training decision. It centers past forecast errors within each stock and draws a whole date of errors jointly across stocks. This avoids the per-stock error carry-over identified in the UCI forensic audit. It does not guarantee useful forecasts.

At evaluation, both agents act only from the past and their own holdings. Neither sees a
generated path or updates its parameters.

**Budget per setting:**
- 700 invented training sessions, then 300 later investing decisions, with every account reset to $10,000.
- Each actor gets 400 updates × 64 sampled starts = 25,600 two-decision training starts, i.e. 25,600 × 2 = 51,200 decision transitions. These are repeated examples, not distinct market days.
- I replaced 9,307 of its 25,600 second steps (12,760 scheduled; early starts without an admissible fitted model stayed recorded).
- The simulator cost an extra 1,800 optimizer steps (six 300-step fits).
- Policy budgets are equal; total compute is not.

## Ending balances, after fees

- Each scenario has two market seeds and **one shared actor initialization**.
- The 0.5% fee case reuses the first rising tape, so the 11 settings cover 10 distinct panels.
- There is no confidence or significance claim.
- Cash ended at $10,000, with no decline, in every case.
- Worst decline is measured peak to trough across the initial, opening pre-fee, opening after-fee and closing marks.

| Invented condition | Recorded-only (R) | Model-assisted (I) | Buy all five once |
|---|---:|---:|---:|
| Persistent relative winners, draw 1 | $22,266.25 | $21,758.00 | $10,652.00 |
| Persistent relative winners, draw 2 | $21,393.26 | $23,382.58 | $11,694.64 |
| Rising market, draw 1 | $15,489.65 | $17,880.09 | $19,330.87 |
| Rising market, draw 2 | $16,076.39 | $17,648.98 | $20,479.98 |
| Falling market, draw 1 | $10,000.00 | $10,000.00 | $5,822.35 |
| Falling market, draw 2 | $10,000.00 | $10,000.00 | $6,168.45 |
| Noise, draw 1 | $9,626.43 | $10,000.00 | $10,609.01 |
| Noise, draw 2 | $10,000.00 | $10,000.00 | $11,239.65 |
| Changing volatility + weaker relative persistence, draw 1 | $11,084.15 | $10,000.00 | $11,109.69 |
| Changing volatility + weaker relative persistence, draw 2 | $13,049.47 | $12,028.60 | $11,598.06 |
| Same rising draw 1, 0.5% instead of 0.1% per side | $10,000.00 | $10,000.00 | $19,253.93 |

**Evidence that the policy learned.** The planted rule lived in the *data generator*, not in
the actor: a stock that beat the average in one session had better expected performance in the
next.
- In a separate controlled check, moving only the recent positive input from one stock to another made the trained policy move its largest allocation to that stock, whichever slot it occupied. The untrained policy, otherwise identical, barely changed its allocation.
- On the first planted draw, R gained $12,266.25 (7.46% worst decline) and I gained $11,758.00 (7.49%).
- On the second draw the order reversed: R gained $11,393.26 (7.01%) and I gained $13,382.58 (5.93%).
- These figures are after substantial fees ($3,563–$4,950 across the four learned books). These contrived returns are not forecasts.

**A useful failure.** In both rising-market draws at 0.1%, passive buy-and-hold beat both
learners. At 0.5%, **neither learner bought at all** on the first rising tape, while
buy-and-hold reached $19,253.93.
- The training objective credits only the next two decisions, so it can miss the benefit of a long holding period. In this invented law, buying the equal-weight basket with $10,000 and holding to the second close has an *expected* P&L of **−$8.75** at that fee.
- That follows analytically: the expected wealth multiple is `exp(.004 + (2·.01² + .005²)/2)/1.005`. It is not a new run and does not prove why the optimizer stayed in cash.
- The policy's simplex projection also has a zero local gradient at a single fully occupied action, so an all-cash allocation need not reflect a confident market forecast.

## Audit and fixes

- **Independent replay.** The navigator regenerated the fabricated arrays from the frozen specifications and checked their hashes.
  - It recovered every trained policy choice with NumPy and an independently solved projection.
  - It rebuilt each account's cash and shares from the actual orders, and checked costs and marks.
  - Coverage: **22 frozen actors, 6,600 learned allocations, 7,827 stock orders, 39,644 account marks and 44 ending balances**.
  - The largest neural-coefficient difference was < 1e−14; the largest ending-dollar difference was < 4e−10.
- **Exact fee and partial-hold check.** An exact-rational reference covered **522 invented books at two fee rates**, including 358 partial-keep cases. The maximum error against either ledger was < 4e−12 dollars.
- **Fee lock (correction).** The independent scorer originally substituted the default 0.1% for the 0.5% case, overstating passive ending wealth by $76.94.
  - It now verifies the fee in both frozen policies and applies that single rate to every account (`resolve_fee_rate`, see `../evaluation/USAGE.md`). The two higher-fee learned accounts were all cash and unaffected.
  - The balances above use the corrected scorer. This was an accounting fix, not a refit.
- **External-reader safeguard.** The original file importers checked a provenance label *after* opening a file. Both the learner (`read_panel`) and the independent scorer (`SyntheticPanel.load`, `cli --panel`) now reject external price files **before inspecting or opening the path**.
  - All 13 targeted regression tests passed in an independent check.
  - Five extra probes recorded zero attempted price-file reads, including with a fake protocol hash or a misleading filename.
  - The in-memory validator checks structure, not provenance. It is not a sandbox for arbitrary Python plugins.
- **Which results count.** The original 22 policy checkpoints, 11 run reports, 11 scorer traces and the 44-account file are byte-identical to their audited versions.
  - A separate attempt to repeat the run had started before a stop instruction arrived. It stopped after three synthetic settings (`noise_m1`, `noise_m2`, `drift_up_m1`) and was quarantined as an excluded partial rerun.
  - **None of it replaced an original or contributed to these results.** Its outcomes were not opened for this report and are not shipped.

## Why there is no real-stock number

A primary-source review found no licensed, point-in-time stock panel with executable fill
proxies, dividends, splits, exits and currency treatment resolved well enough to state what
$10,000 could have bought and earned. No raw stock-price file was acquired for this study.

**Before any stock-market study** (not run; would need separate authorization):
- Settle a longer investor reward horizon, separately from the simulator's short horizon.
- Verify a suitably licensed point-in-time panel.
- Freeze eligibility, dates, validation choices and both agents before opening any evaluation period.
- Include a same-information direct forecast and buy-and-hold.
