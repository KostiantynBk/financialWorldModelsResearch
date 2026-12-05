# What happened to $10,000? Six strategies, the same 30 real stocks (UCI, 2011)

This is a private historical demonstration that was audited on 3 December 2026. Each strategy
started independently with **$10,000 in cash**. Every strategy could buy the same 30 stocks,
sell them, or stay in cash. No holding was mandatory. The study cost $0 in data, used no
broker and placed no real trades. All figures below come from the single frozen official run,
which a separate implementation verified independently. **Nothing in this package re-runs or
re-scores that evaluation.**

The aggregate per-strategy file is [`official_aggregate_summary.csv`](official_aggregate_summary.csv),
byte-identical to the official run's summary. It contains only totals per strategy: no
holdings, orders or price rows.

How to read two of its fields:
- **`first_fill_date` and `last_mark_date`** hold UCI **week labels** (week-ending dates), not
  literal trading dates. The first fill happened at the opening of the week carrying that
  label, which is not necessarily on the labeled day.
- **`FULL_CASH` and `FULL_EWH`** (label `secondary_fullfile_nonlearned`) are separate,
  non-learning comparators over the longer 25-week file. Do not compare them with the six
  13-week primary-window accounts as though they covered the same dates.

This CSV is the package's only UCI data-derived export. No other CSV, JSON or raw price
export exists or is implied.

## Common 13-week test: labels 1 April – 24 June 2011

The file contains 25 weekly observations for each of 30 companies. The first 12 weeks (labels
7 January – 25 March 2011) were used for fitting and warm-up. All six accounts started from
cash at the opening of the **week labeled 1 April** and finished at the **24 June close**.
That first opening was at the start of the labeled week, not necessarily on 1 April itself.

| Strategy | Final value | Profit / loss | Return | Costs paid | Worst observed decline | Average invested after fills |
|---|---:|---:|---:|---:|---:|---:|
| Hold cash (CASH) | $10,000.00 | $0.00 | 0.00% | $0.00 | 0.00% | 0.0% |
| Direct stock-return forecast (DIRECT) | $10,000.00 | $0.00 | 0.00% | $0.00 | 0.00% | 0.0% |
| Rule selected from recorded prices only (REPLAY) | $10,000.00 | $0.00 | 0.00% | $0.00 | 0.00% | 0.0% |
| Up to five recent winners at 20% each (MOM) | $9,767.51 | −$232.49 | −2.32% | $84.49 | 5.46% | 87.7% |
| Buy all 30 equally and hold (EWH) | $9,653.59 | −$346.41 | −3.46% | $9.99 | 7.59% | 100.0% |
| Same rule search plus a learned market model (IMAGINE) | **$8,797.23** | **−$1,202.77** | **−12.03%** | **$144.87** | **13.28%** | 89.7% |

- **Fees:** fees are already deducted. The rate is 0.10% of every actual stock purchase or sale.
- **Worst observed decline:** the peak-to-trough drop across the starting cash and every weekly open (before and after fees) and close. Daily portfolio lows cannot be reconstructed from these data.
- **Full-file reference** (separate, non-learning, all 25 weeks): buy-and-hold ended at **$9,958.93** (−$41.07, worst decline 7.71%) and cash at $10,000. Do not compare these figures with the 13-week accounts, which ran over different dates.

## What the strategies did

- **DIRECT:** a small ridge regression fitted on Q1 forecast each stock's next holding-period return. None of its later forecasts exceeded the preset 0.20% hurdle, so it never bought anything. It did not earn a profit by predicting the downturn.
- **MOM:** it beat equal-weight buy-and-hold by $113.92 on this price-only window, with lower average stock exposure. This alone does not establish stock-picking skill.
- **Matched world-model test.** REPLAY and IMAGINE searched the same 24 momentum/reversal allocation rules plus cash, with the same two-step, after-cost reward.
  - Recorded Q1 prices alone selected **cash**: all 24 active rules had negative mean rewards in those training episodes.
  - Giving 50% weight to joint price paths from a small fitted transition model changed the selection to the **three stocks with the strongest positive four-week momentum**, one third of the book per qualifying name.
  - The model chose the rule before the test. It did not pick trades with knowledge of later outcomes. No deep RL actor-critic was trained.
- **Why the choice changed.** For the three-stock rule, the mean two-step training reward was −0.3105% on recorded episodes and +0.8985% on generated episodes. The blend, +0.2940%, beat cash's zero.
  - Only **six overlapping starts** and **seven** observed joint residual dates were available.
  - The 294 generated continuations came from the same few weeks. They are not independent historical evidence.
  - The 7,350 policy/path scores are 25 rules evaluated on those same 294 continuations.
- **Where IMAGINE's loss came from.** In the test window it lost **$1,057.90 on the shares it held, plus $144.87 in costs**. This is a cash-flow breakdown, not a counterfactual claim about trading for free.
  - It finished **$970.28 behind** MOM, even though their average invested shares were similar (89.7% vs 87.7%).
  - Similar average exposure is not a full risk match: three names give less diversification than five.

This is one short historical period, not proof for or against learned world models in general.
The [frozen-Q1 forensic audit](Q1-SIMULATOR-AUDIT.md) explains one concrete source of the
simulator's optimism.

## Execution, data and verification

- **Prices and execution.** Prices are real historical prices; orders, friction and fills are simulated.
  - Decisions use only data through a completed week. Fills apply target weights at the next recorded weekly open, used as a proxy.
  - Fees are 0.10% per side. Shares are fractional, with no leverage or shorts, and cash earns 0%. The final value is marked, not liquidated.
  - Returns are price-only: no dividends and no tax. Historical adjustment conventions were not independently certified. These are not official Dow total returns or live execution prices.
- **Data checks.** One source supplied 750 unique stock-week pairs, with no gaps within a listed stock's week and no missing names across the chronological split.
  - Only date, ticker, open and close reached the strategy code. The next-week price and dividend columns were excluded.
  - No price changes exceeded the predeclared 35% review threshold. Absence of a flag is not a corporate-action audit.
  - This is the UCI basket, not a survivor-free US market. The dataset's documentation describes a feature of the test period, so this is historical development, not a pristine prospective test.
- **Independent fit check.** The protocol was fixed before any price row was consulted. The model author received only Q1 data, passed 27 tests on fabricated data and froze the source before the single fit. Fitted capsule SHA-256: `59eaf5cdf40339749ec10ce9ae060ddc68bfb540120ebc61f2763d38656d4a55`. The fitted capsule and arrays are not shipped.
- **Independent ledger check.** Ledger tests first numbered 81. Version 2 added an input-snapshot guard, and all **83** passed before the single official evaluation.
  - A separate implementation reproduced both regressions and **all 75 policy training scores** to within 2.5e−16.
  - Two independent self-financing solvers agreed on every ending balance to within **$0.000000000008** across all eight books, 3,840 stock-share positions and 384 open/close marks.
  - No future-data sensitivity or flagged jumps were found. No settings were changed to improve the result.

## Attribution

Michael Brown (2013), *Dow Jones Index*, UCI Machine Learning Repository,
[DOI 10.24432/C5788V](https://doi.org/10.24432/C5788V),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors also request
citation of: Brown, M. S., Pelosi, M. & Dirska, H. (2013), *Dynamic-Radius
Species-Conserving Genetic Algorithm for the Financial Forecasting of Dow Jones Index
Stocks*, [doi:10.1007/978-3-642-39712-7_3](https://doi.org/10.1007/978-3-642-39712-7_3).
We normalized price and date formatting, selected four columns and split the weeks
chronologically. The portfolio results and assumptions are our own. No endorsement is
implied. **The data file is not redistributed here.**
