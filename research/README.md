# Private research checkpoint — 5 December 2026

**8 December update:** [Filing research checkpoint](filing-research/README.md) (discovery pilots, sealed 2018–2022 register, and the unfinished extension; no investment-performance test).

The research question is whether a learned model improves an investment **decision** after costs, compared with a credible simple portfolio and an equally informed direct forecast. This snapshot separates historical development, simulation and planned prospective work. None of it is live performance.

**[Experiment register](experiment-register.md)** lists every completed study, older and new, with its scope, measured effect and comparator in one table.

## Equity allocation in dollars (added 5 December)

Each account starts with $10,000 cash and is compared with cash, buy-and-hold and, where defined, a direct forecast using the same information, actions and costs. Ending balances are after fees.

| Work | What we learned |
|---|---|
| [UCI 30-stock historical demonstration](../experiments/uci-equity-demo/README.md) | 13 weeks of 2011 prices, price-only, simulated fills. Adding learned price paths switched the selected rule from cash to three-stock momentum and ended at $8,797.23; cash, direct forecast and the recorded-only search stayed at $10,000. A follow-up audit of the frozen fit found reused per-stock forecast errors made recent winners look better in training. One short period; a demonstration, not proof of harm. |
| [Learned portfolio weights](../experiments/learned-allocation/README.md) | Synthetic. The agent outputs its own stock/cash allocation, with no prescribed rule list. In both planted-signal draws it found the pattern; the learned simulator helped in some draws and hurt in others. Passive buy-and-hold beat both learners in rising markets, and at a 50 bp fee both stayed in cash. |
| [Matched synthetic selloff](../experiments/matched-selloff/README.md) | Practice conditioned on recent history ended at $9,551.65 vs $9,554.71 recorded-only and $9,580.95 history-blind. The predeclared +$25 requirement was not met; configuration stopped. |
| [Counterfactual correction: fills](../experiments/counterfactual-correction/fill/) and [portfolio](../experiments/counterfactual-correction/portfolio/) | Synthetic. Correcting an alternative bid with the observed bid's error helped when both bids shared hidden liquidity and hurt when they did not. Carrying the previous day's stock error into a fixed allocator gained in persistent markets, lost more in fresh ones, and failed the general gate. |

## Capability tests on invented laws (added 5 December)

| Work | What we learned |
|---|---|
| [Sequential allocation](../experiments/sequential-allocation/README.md) | Two-decision toy (27 policies): feedback trading beat the best precommitted schedule by 0.30 pp at fee 0.60 and had no advantage at 0.80. Exact six-decision example: the known-law optimum beat a cost-aware planner by only 0.2 net bp, below the 1 bp gate; closed without training. The fixed-core hedge diagnostic (a known-law, one-period choice) is in the same README. |
| [Sequential diversification](../experiments/sequential-diversification/README.md) | Exact gate: under 0.4 bp of investment value beyond a simple count rule. A 256-history RL pilot with learned-model branches showed no consistent benefit over recorded replay and trailed history-blind branches; stopped. |
| [Top Quant synthetic rehearsal results](../experiments/top-quant-synthetic/RESULTS.md) | Three arms on invented companies: a zero-rate cash defect in the direct arm was fixed and the full rehearsal independently regenerated. It verifies plumbing, not an investment edge. |

## Earlier work (1 December checkpoint, retained)

| Work | What we learned / what is ready |
|---|---|
| [Top Quant equity design](top-quant/top-quant-study-contract-v2.md) and [binding review](top-quant/top-quant-phase1-design-review.md) | Compare joint 20-session paths with direct forecasts of the same return and drawdown. A material win must clear one percentage point per year net of costs against **both** comparators at comparable risk. The tournament score is distinct. |
| [Invented-company ledger](../experiments/top-quant-synthetic/README.md) and [independent audit](top-quant/top-quant-ledger-review.md) | The four reproduced defects are fixed at source revision `12e3246`. 61 synthetic unit tests, 133 hand checks and an independent 257-case arithmetic oracle. Synthetic results test the accounting, not an investment edge. |
| [Pre-reveal plan](top-quant/top-quant-before-market-reveal.md), [rights inventory](top-quant/top-quant-possible-sources-reviewed.md), [rules brief](top-quant/top-quant-arena-research-brief.md) | The synthetic rehearsal is now complete (see above). On 15 December, read the published phase documents before outcomes. No guessed universe, registration, data purchase or submission. |
| [Weekly BTC/cash](weekly-btc/weekly-btc-step2-review.md), [Step 1 baselines](../experiments/btc-weekly-timing/results/dev2021.md) (cash / hold / trend / ridge 0 / +4.4 / +17.7 / −4.8 score bp per week), [premium-rule check](../experiments/btc-weekly-timing/results/premium2021.md), [precedents](weekly-btc/weekly-btc-research-precedents.md) | Development in 2021: the path policy held BTC all 51 weeks; it did not demonstrate timing. The premium rule reduced both return and drawdown versus trend. The 2022–24 evaluation remains closed. |
| [Execution planning, Stages 1–3 and calibration](../experiments/execution-planning/README.md) | Synthetic deadline execution: a small learned model plus planner captured 80–98% of the available gain; a classical model with the right structure stayed slightly better. Public one-minute crypto signals had essentially no predictive power. |
| [Execution audit](execution/execution-research-review.md), [book-input follow-up](execution/stage4c-review-and-continuation.md), [impact gate](execution/stage5a-audit.md), [Transformer pilot](execution/volatility-transformer-pilot-review.md) | Forecasting volatility improved the risk component; the tested multistep Transformer did not beat a competent direct forecast economically. Stage 5a used simulated impact, and Stage 5b was not trained. Q1 2027 was not locked or evaluated. Historical reports describe their dates, not the current research agenda. |
| [Execution reading guide](readings/execution-papers-reading-guide.md) and [edition fingerprints](readings/editions.json) | Nine primary papers / 215 pages read; original notes and source links are included, third-party full texts are not. |

## What was deliberately not exported

Source snapshots for the historical BTC pilot (`42390ab`), volatility pilot (`59f9b4a`) and ledger (`12e3246`) were selected by path, not merged from their local branches. The 5 December additions follow the same rule: only our code, reviewed notes, bibliographic metadata, selected aggregate research results and invented fixtures are included. Full precision local ledgers, dated model holdings/forecasts, market series (including the third-party 2011 stock file), weights, fitted scalers, traces, audit logs, provider material, session transcripts, draft licenses, credentials, protected evaluation windows and in-progress output are not part of this update. Nothing in this archive grants market-data or redistribution rights. A future release needs a separate rights, secrets and full-history review; no automatic publication after the competition. A hypothetical later evaluation described in historical code is not authorization to run it. Do not run any training, historical or evaluation drivers as a test.

## Offline checks (no downloads or market replay)

From the repository root, run `python -B research/top-quant/verify_topquant_synth.py --require-fixes`. In `experiments/top-quant-synthetic`, run `python -B run_fixtures.py` and `python -B -m unittest discover -s tests`. For the two older pilots, the synthetic checks are `test_weekly.py`, `test_step2.py`, `test_premium.py` and `test_pilot.py` in their respective experiment directories. Their model dependencies must already be installed. The historical reproduction scripts need separately entitled local data; they are not part of these offline checks. For the experiments added on 5 December, see each folder's README for any offline check it provides.
