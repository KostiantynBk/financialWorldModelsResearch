# UCI 2011 equal-cash historical demonstration: frozen protocol

**Export note.** This is a lightly edited transcription of the protocol that was fixed on
3 December 2026, before any price rows were consulted. The original private text has
SHA-256 `a924e947dc0e008cddd42b1234c7f90771304b5ffc7fcf21e1b4d018db788bfd`. Because of the
edits, this file does **not** match that hash. The edits removed the name of the person who
authorized the run and internal storage references, and rewrapped some lines. No rule,
parameter, window, fee or tie-break was changed. The fitted models and official run used
the original text.

The study is **one independent historical demonstration**. It uses Michael Brown,
*Dow Jones Index*, UCI Machine Learning Repository (2013), DOI
[10.24432/C5788V](https://doi.org/10.24432/C5788V), designated CC BY 4.0. No other market
or competition was involved, and there was no account, purchase or live trading. The UCI
description already mentions an illustrative test-week outcome, so this is historical
development, not a pristine blind trial. No rule was selected from April–June performance.
`$` means USD, including each strategy's $10,000 of virtual starting capital.

## Shared test

- **Inputs.** Training, signals and scoring use only the allowlisted columns `date, stock, open, close`. High/low consistency may be checked separately, and the original file may be archived and hashed.
  - Learners never receive the next-week or dividend columns.
  - Validate finite positive prices, unique (period, ticker) pairs, common weekly coverage and an identical Q1 universe in Q2. Do not drop poorly performing names.
  - Prices are used as published. They are not verified total returns: no invented dividends, no interest or tax, no inferred future corporate actions.
  - Flag any absolute weekly open-to-open or close-to-close move above 35%, or any prior-close-to-next-open gap above 35%, as a possible split for review before reporting. Never correct data based on returns.
  - Week labels are UCI's week-ending dates, not fill dates. Access to the data is not a guarantee of an executable price.
- **Common primary window.** Every strategy starts independently with **$10,000 cash**, before the first week labeled 2011-04-01 or later. All earlier weeks (through 2011-03-31) are used for training or warm-up. Publish the exact period labels available; do not extrapolate to calendar 30 June.
  - At the preceding reported close, decide a nonnegative weight vector `w` with `sum(w) <= 1`. Fill at the *following* week's opening, used as a price proxy.
  - There is no forced holding and no equity budget. Shares may be fractional.
  - Trading friction is a fixed 10 bp (0.10%) all-in per dollar **on each equity purchase and sale**. There are no real fees.
  - **Rebalancing:** at the fill, mark existing stock holdings at the open and solve for the post-cost NAV `v = V − k·Σ|w_i·v − old_i|`. Target stock notionals are `w_i·v`; the residual is cash. This avoids phantom full-investment leverage.
  - HOLD sends no order and lets shares drift. A cash target liquidates if needed.
  - There is no terminal sale: the final value is marked at the last available close.
- **Reporting.** Report the net ending balance, profit, return and total dollar costs. Also report turnover, mean post-fill equity, and the holdings and marks ledger.
  - Maximum drawdown is measured from the running peak. It includes the initial mark and every open-before-fee, open-after-fee and close mark. It is not a daily or intraweek drawdown.
  - Dates, windows and fees are identical across arms.
  - A clearly separate supplement shows cash and equal-weight buy-and-hold from the first available open to the last close over the **full** file.
  - No in-sample learned results are counted.
- **Baselines.**
  - **CASH:** never invests.
  - **EWH:** equal-weights all eligible tickers in the file on the first fill, then holds.
  - **MOM:** at each signal, ranks stocks by four-week log close-to-close return and buys positive names only. It holds up to five at **20% per slot**; unused slots remain cash. Ties go alphabetically by ticker. With insufficient history, MOM stays in cash.

  Market inputs are only published past weekly opens and closes; no constituent list is rebuilt from today's survivors. This is the UCI basket, not the complete US market or the actual DJIA benchmark return.

## Three small learned strategies (exploratory; no deep network or seed hunting)

**Shared fitting rules:**
- Index the sorted Q1 weeks from t = 0.
- At each completed t ≥ 4, form per-stock features `F = (log(C_t/C_{t−1}), log(C_t/C_{t−4})/4, log(C_t/O_t))` (natural logs).
- There is no ticker-specific coefficient. Names tie alphabetically.
- Standardize each column **only on that fit's Q1 rows**, using the population standard deviation (any value ≤ 1e−12 is replaced by 1).
- The ticker universe is alphabetical from Q1. No Q2 prices are used during learning.
- Closed-form ridge: loss = sum of squared errors + **30‖slope‖²**, with the intercept fitted unpenalized (center y). Float64 throughout; no validation grid.
- Fit parameters only once and freeze them before evaluating Q2.
- The same week clock applies in training, in the simulated market and in portfolio evaluation.

1. **DIRECT.** Pool the Q1 (signal date, stock) rows with t ≥ 4 and both future opens t+1 and t+2 within Q1; the target is `log(O_{t+2}/O_{t+1})`. At each live historical signal, forecast returns and take the top five forecasts strictly above `0.002` (a simple round-trip hurdle) at 20% each; unused slots stay cash. This is direct estimation of the next holding period, not a world model.
2. **REPLAY and IMAGINE share exactly the same small policy class.**
   - Each policy ranks names by `dir·log(C_t/C_{t−L})/L`, with L ∈ {1, 4}, dir ∈ {+1, −1}, K ∈ {3, 10} and threshold θ ∈ {0, 0.0025, 0.005}.
   - It puts 1/K of NAV in each of up to K stocks whose score strictly exceeds θ and leaves empty slots in cash (ties broken by ticker).
   - Always-cash is also a candidate, for **25 candidates** in total.
   - **Training episodes:** every overlapping two-step Q1 episode starting at an observed t ≥ 4 with t+2 within Q1, each starting in 1.0 cash.
     - Choose at C_t and fill at O_{t+1}.
     - Observe C_{t+1}, then choose again using only the history present at that point, and fill at O_{t+2}.
     - End at C_{t+2}, with shares, drift and real trading costs (same equation as above).
   - Reward = final dollars minus 1 (arithmetic), averaged equally across starting weeks. Market observations on a date are not independent replications.
   - **REPLAY** picks the rule with the highest mean recorded reward.
   - Ties within 1e−12 in reward: cash first, then the fixed product order L [1, 4], direction [+1, −1], K [3, 10], θ [0, .0025, .005].
   - This is finite-horizon, reward-based *policy search*, not a deep actor-critic.
   - The chosen policy is deployed for **all** Q2 weeks with its own continuous book (not reset every two weeks).
3. **IMAGINE** uses the same candidate rules, reward and Q1 starts.
   - **Transition model:** a multi-output pooled ridge on F, fitted to Q1 rows with t ≥ 4 and t+1 within Q1. Its targets are the gap `log(O_{t+1}/C_t)` and the within-week move `log(C_{t+1}/O_{t+1})`.
   - Save the residual matrix for each training date (all stocks × both outputs, uncentered by name), which keeps cross-stock dependence.
   - **Simulated week:** the fitted conditional centers plus one whole residual date. Apply these to the current close to get the next open and close, update all features, and recompute the next action from this history. At the second step, draw another whole residual date independently.
   - Enumerate *all ordered pairs* of residual dates equally for each starting t, using common market paths for every candidate. No hidden real Q2 values are used.
   - **Score:** 50% recorded mean reward + 50% conditional-model mean reward, picked with the same tie rule.
   - Count distinct real training weeks, start episodes and generated branches separately.
   - Make no claim of genuine sample efficiency or edge. If both model heads select the identical action, report a tie.
   - Optionally publish Q1 score vectors, winners and Q2 weight disagreements.
   - No extra strategies or calibration runs based on Q2, and no higher-capacity RL on this sample.

## Execution order and audit

1. **Data preparation (navigator):** fingerprint and attribute the source, download the single official archive into private storage, and produce the whitelisted training and evaluation artifacts separately. Record SHA-256 hashes, structural and date checks, and the holdings universe.
2. **Implementation and fit:** the ledger and model authors first implement and test on fabricated data, then hash their code. The model author receives only Q1, fits once, hashes the models and reports the winning configurations. The evaluation partition is never given to the model author.
3. **Evaluation (ledger author):** receives the immutable models and past history after the fit. Only materialized history through the decision close is passed to the policy; fills happen separately. Orders, shares, cash and marks are saved with a clear metrics file.
4. **Independent check (navigator):** separately replays the actual fee and notional trades, compares the passive end value with its closed form, and checks chronology, targets, drawdowns and the frozen policy selection.

Report all strategies, even if they lose to cash or are identical. The data are historical, so make no confidence or durable-superiority claims. Stop after this demonstration.
