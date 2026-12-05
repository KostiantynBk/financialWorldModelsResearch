# Why the simulated prices favored recent winners: forensic audit of the frozen Q1 fit

**3 December 2026, follow-up to [RESULTS.md](RESULTS.md).** This audits the market model that
had already been fitted and the rule it had already selected. No parameter changed, no new
price paths were generated, and no April–June prices were read for this check. Only aggregate
figures are reproduced here. The audit script needs the fitted residual arrays and the
original Q1 file, neither of which is shipped, so the script is not included (see
[../README.md](../README.md#export-deltas)).

**Finding.** The joint simulator did more than add random market movements to a forecast.
When it had underestimated a particular stock during training, it carried that stock's average
underprediction forward into every simulated step *in expectation*. At five of the six training
starts, this changed the selected stocks' mean predicted move **after the proposed purchase**
from negative to positive. That is a concrete source of optimism about the three-stock momentum
rule. It does not establish that the same stocks would keep outperforming, or that this
mechanism alone caused the later $1,202.77 loss.

## What the simulator reused

For each of seven observed training weeks, the model saved how far its predictions missed each
of the 30 stocks' opening price and subsequent closing price (in log-return units). To simulate
a week, it added one *whole date* of these past errors to new forecasts, which preserved
co-movement across companies.

The pooled errors averaged to zero across all stocks, but the code did not subtract the
seven-week mean **for each individual stock**. Stocks the model had repeatedly underestimated
therefore got a positive average adjustment, and repeatedly overestimated stocks got a negative
one. A positive adjustment reflects a past *surprise relative to the forecast*, not necessarily
a positive return on every date.

- Across the 30 names, the company-specific mean close-to-close errors had a standard deviation of **1.04 percentage points of weekly log return** (range −3.77 to +1.61 points).
- At the six starts, the cross-sectional correlation between four-week momentum and this full-training-period average error was 0.07, 0.59, 0.62, 0.82, 0.92 and 0.54. These are descriptive, overlapping training comparisons, not independent forecasts.

## The part the investor could actually earn

The investor buys at the *next open*, so the overnight move before purchase is separated from
the open-to-close move after it. For the three stocks actually chosen at each training start,
the average first-week predicted **open-to-close log move** was:

- **−0.135%** from the regression alone;
- **+0.591 percentage points** added by carrying forward the per-stock average errors;
- **+0.456%** combined, flipping the sign at five of six starts.

These are expected stock log moves, **not** portfolio profits.

For a dollar view, the original first-week mean simulated portfolio result is broken down
algebraically below: regression center first, then stock mean error, then the remaining
fluctuations. All six starts had three qualifying names, so the hypothetical $10,000 was split
equally after paying the entry cost. No strategy was altered or re-scored.

| First simulated holding week, averaged over the six training starts | Contribution per $10,000 |
|---|---:|
| Fitted price forecasts before adding past errors | −$13.47 |
| Stock-specific mean error carried forward | **+$59.37** |
| Remaining spread of possible prices around that mean | +$2.76 |
| Entry cost | −$9.99 |
| **Expected first-week change, within the simulator** | **+$38.67** |

Over the full **two-decision** training episodes, which include a second allocation, the same
rule lost **$31.05** per $10,000 on recorded prices and gained **$89.85** on model-generated
prices, on average. Blending the two equally gave **+$29.40**, which beat cash's zero and changed
the rule selection. The $59.37 first-week component estimates neither the full two-decision
effect nor the later test loss.

## What was and was not look-ahead

The single model was fitted with data through the week labeled **25 March**, before the
portfolio test began. However, each training start used the *entire* seven-week error bank,
including weeks after that start: 7, 6, 5, 4, 3 and 2 later weeks, respectively. For example,
the training decision labeled 4 February was evaluated with errors not yet observable on that
date. The training scores therefore should not be read as investments that could actually have
been made on those dates with this fitted simulator.

**No April–June test price was used to fit or select the policy.** The independently verified
test balances stand: $8,797.23 model-assisted versus $10,000 when the policy was selected from
recorded prices only.

## Next experiment (not run; would need separate authorization)

- Use a longer price history that research terms permit.
- At each historical training decision, fit the model and its error distribution only on earlier data. Judge it on a later period before a final untouched test.
- Prespecify whether to subtract or shrink each stock's mean past error, while keeping whole-market co-movements.
- Give every strategy the same starting dollars, stock universe, fees and cash choices.
- Do not select a correction by re-running April–June 2011.

**Verification.** The audit checked the hashes of the sealed Q1 file, the model capsule, the
original fit arrays and the fit summary. It independently reconstructed both price-change
targets and every saved residual; the maximum residual discrepancy was zero on that runtime.

Source: Michael Brown (2013), *Dow Jones Index*, UCI,
[DOI 10.24432/C5788V](https://doi.org/10.24432/C5788V), CC BY 4.0. See [RESULTS.md](RESULTS.md)
for the full attribution and the price and fee assumptions.
