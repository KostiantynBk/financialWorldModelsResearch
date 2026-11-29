# Research plan: execution planning with a market model

**Last updated:** 29 November 2026. **Status:** Stages 1, 2 and 3 and the real-data calibration complete. Stage 4 (volatility forecasts on real data) complete. Stage 4b (a more reliable learned model, re-tested on fresh data) complete. Stage 4c (order-book inputs) complete: a negative result. Stage 5a (the go/no-go test for Stage 5, in which our trades move the price) complete: the gate was not passed, so Stage 5 stopped before any learning, and Stage 5b was not run. This plan is updated as results arrive. Results are in the [experiment README](README.md) and [results/](results/).

## Question

The repository asks when a world model improves a financial decision compared with a simpler baseline. This experiment applies that question to one well-defined decision: **buying a fixed quantity before a deadline at the lowest cost.**

Hudson River Trading's write-up on [signal-driven optimal execution](https://www.hudsonrivertrading.com/hrtbeat/intern-spotlight-hrt-ai-labs-project-2026/) (Erginbas, 2026) supplies the test problem and one baseline, its hand-crafted urgency rule. This is not a replication of HRT's study, which compared model-free reinforcement-learning policies.

## Terminology

- **World model:** in this repository, a predictive model *learned from data*. It builds its own internal state from observations and forecasts how the environment evolves (in the sense of [Ha & Schmidhuber, 2018](https://arxiv.org/abs/1803.10122) and [Hafner et al., 2023](https://arxiv.org/abs/2301.04104)).
- **Hand-specified model:** equations we write ourselves, with known or fitted parameters. Stage 1 uses one as a reference ceiling, and later stages use one as a classical baseline. It is not a world model in the sense above.
- **Simulator:** the rules that generate synthetic market data and charge costs. It is separate from any model the agent uses, even when, as in Stage 1, the two coincide.

## Setup

| | In this experiment |
|---|---|
| **Observed** at each step | Mid-price and a noisy short-term signal (for example, order-flow imbalance), up to the current step |
| **Predicted** | The expected price path from now to the deadline |
| **Action** | How much to buy this step: between zero and the remaining quantity. The last step completes the order. |
| **Decision improved** | The execution schedule. Cost is implementation shortfall against the arrival mid-price. |
| **Agent state vs market state** | Remaining quantity and time are known exactly through bookkeeping. The market state must be estimated. |
| **Market impact** | Not modeled in Stages 1–4. Our trades pay the spread and a temporary impact cost but do not move future prices. |

Because the market is exogenous in Stages 1–4, the only part that can be learned is the **market forecast**. Our actions affect only our own bookkeeping and costs. Learning how actions change the market requires modeled impact (Stage 5).

**Planning loop:** build the state → the Predictor forecasts the price path → the Planner computes the cheapest schedule that completes the order without selling → execute the first step → repeat. With risk-neutral costs and linear impact, the cheapest schedule is a closed-form projection, so no search is needed. Risk limits, nonlinear costs, or impact remove that structure; the Planner then searches over candidate plans, for example with the cross-entropy method.

## Stages

| Stage | Agent's model | Market | Question | Status |
|---|---|---|---|---|
| **1** | Hand-specified, with the simulator's true parameters (ceiling) | Linear-Gaussian simulator | Are the simulator and planner correct? Is there headroom over simple rules? | **Done** (25 Nov 2026) |
| **2** | **Learned world model:** a small recurrent neural predictor; plus a fitted hand-specified model as the classical baseline | Same simulator | Can a learned model match the classical model when the classical assumptions hold? How much data does it need? | **Done** (27 Nov 2026) |
| **3** | Same models, plus a fitted regime-aware classical model and a larger learned variant | Misspecified simulator: regime switches, fat-tailed shocks, drifting signal strength | Does learning beat hand-specification when its assumptions are wrong? | **Done** (28 Nov 2026) |
| **4** | Learned volatility model vs classical volatility models, with a risk-aware planner | Real crypto market data (Binance BTCUSDT, ETHUSDT), with chronological splits | Do volatility forecasts, and learned ones in particular, make risk-aware execution cheaper on real prices? | **Done** (28 Nov 2026) |
| **4b** | Stage 4's learned model with a more reliable training recipe | Fresh real data: three new markets in 2026, and BTCUSDT/ETHUSDT in November 2026 | With reliable training, does the learned model beat or match the best classical model? | **Done** (29 Nov 2026) |
| **4c** | Stage 4b's learned model with and without order-book inputs; a classical model given the same book data | Fresh real data: three futures markets not used before, 2026 | Do order-book inputs improve the learned world model, and does it use them better than a classical model? | **Done** (29 Nov 2026) |
| **5a** | No learning: a planner given the true impact law, a fitted liquidity-recovery rule, fixed schedules | Real prices replayed, plus a known simulated impact-and-recovery process | Is there a "buy now or wait 5 minutes" choice worth modeling? Go/no-go for 5b | **Done** (29 Nov 2026): gate not passed |
| **5b** | Action-conditioned learned model vs fitted classical models, including one with the correct structure; the planner searches candidate plans | Same, on held-out paths | Does a learned model of our own impact earn its complexity? | Not run (Gate S not passed) |
| **5c** | Take now or wait, against a spread-and-depth rule | Real executable quotes and trades, fresh dates | Does the choice hold up on real order-book data? | Planned |
| Secondary | Model-free PPO (HRT-style) | As in Stages 2–3 | Is it better to plan with a model or to learn a policy directly? | Planned |

**Calibration with real data** (done, 28 November 2026; see the [experiment README](README.md#calibration-on-real-data-how-predictive-are-public-signals)). On public crypto data, measure the volatility and spread, and how strongly and for how long candidate signals predict the next minutes' price moves. Candidates include order-flow imbalance and recent returns. These numbers place reality within the Stage 1 headroom table. Order-flow imbalance is known to track same-interval price changes ([Cont, Kukanov & Stoikov, 2014](https://arxiv.org/abs/1011.6402)); its forward-looking power must be measured.

## Hypotheses

- **H1 (primary):** A planner using a learned world model beats the best simple rule on mean paired implementation shortfall on held-out test episodes. The best simple rule is TWAP or the tuned urgency rule, selected on training data. Prespecified: base-case parameters, training sets of 50, 200 and 1,000 episodes, test seed 303. *Falsified if* the 95% interval includes zero or favors the rule. *Supported in Stage 2 at all three training sizes (synthetic base case).*
- **H2 (headroom):** The gain grows with signal strength and persistence, and is zero without a signal. *Supported in Stage 1 with the true model.*
- **H3 (model error → decision loss):** The gap between true-model and learned-model planning shrinks as forecast error falls. *Supported in Stage 2, with a plateau from 200 training episodes.*
- **H4 (learning vs hand-specification):** The learned model matches the fitted hand-specified model when the simulator matches that model's assumptions (Stage 2), and beats it when it does not (Stage 3). *Stage 2 half not supported in the strict sense: the fitted model was cheaper at every training size, by 0.06 bps from 200 episodes. Stage 3 half supported in two of three scenarios (H4b below), by small margins.*
- **H5 (memory):** Using the signal's history beats using only the latest reading. *Supported in Stage 1 with the true model.*
- **H6 (secondary):** Planning with a learned model matches or beats model-free PPO with memory, at equal training data and completion.
- **Planned ablation:** the planner versus the same forecast fed to a tuned simple rule. This separates the value of planning from the value of forecasting.

## Protocol

- **Splits:** training seed 101 (Stage 2 uses seeds 101–105, one per run), validation seed 202, test seed 303. The test seed was first used for H1 in Stage 2.
- **Comparability:** every policy runs on the same paths, with the same completion rule and the same cost model.
- **Metrics, reported separately:**
  - forecast quality: negative log-likelihood or CRPS at several horizons, plus calibration of predictive intervals
  - decision quality: mean implementation shortfall in bps of arrival notional, CVaR95, completion diagnostics
  - Stage 2 deviation: the learned model gives point forecasts, so forecast quality is reported as R² at 1, 5 and 15 minutes and to the deadline instead of likelihood scores. Every policy completes the order by construction.
- **Statistics:** paired 95% intervals. They use a normal approximation for independent simulated episodes and a block bootstrap by day for real data. Each learned model is trained with at least five seeds.
- **Probing learned models:** any readout from a learned model's internal state is compared with the same readout from untrained networks of the same architecture. Decision value is judged by the forecasts the planner uses, not by what the internal state contains. See the [Stage 2 supplement](results/stage2_probe.md).
- **Reporting:** training budgets (data size, steps, wall-clock time, parameter count) are reported. Negative results are reported.

## Stage 3 prespecification

Registered on 28 November 2026, before any Stage 3 code was run. Changes after this point will be listed as deviations.

**Question (H4, second half):** when the simulated market breaks the classical model's assumptions, does the learned model + planner beat the fitted classical model + planner?

**Design principle.** A violated assumption matters only if it changes the forecast the planner uses. So each scenario must first show misspecification headroom (Gate C1) before any learned model is trained. Every scenario keeps the average signal strength of the base case (the trend explains about 1% of one-minute price variance) and its cost model. Regimes are drawn once per hour and stay fixed within it, so the best possible forecaster can be computed. The base case's price noise is σ = 5 bps per minute; *a* denotes the base trend's standard deviation, which gives 1%.

| | Scenario | Specification | Severe setting (used only if Gate C1 fails) |
|---|---|---|---|
| **A** | Signal on/off | Each hour is active with probability ½. Active: trend explaining 2%, half-life 10 minutes, signal noise equal to the active trend's standard deviation. Quiet: no trend, and the signal is pure noise with the same total variance as an active signal. | Active with probability 0.3, trend explaining 3.3% |
| **B** | Fast or slow trends | Each hour has a half-life of 3 or 30 minutes, with probability ½ each. Trend size *a* and signal noise *a* in both. | Half-lives of 2 and 60 minutes |
| **C** | Signal outliers | Base trend. Each signal reading's noise is normal with standard deviation *s* with probability 0.9, or 3*s* with probability 0.1, where *s* = *a*/√1.8, so the noise variance is unchanged. | 5% of readings at 5*s*, with *s* = *a*/√2.2 |
| D | Price outliers (negative control) | Base trend and signal. Price noise as in C, scaled to σ. Expected to fail Gate C1. | None |

**Strategies** (same planner and cost model as Stages 1–2):
- TWAP, and the urgency rule with β tuned on training hours; the best simple rule is selected on training hours.
- **True model + planner** (ceiling): the posterior-mean forecast under the scenario's true structure and parameters. In A and B it is exact: two Kalman filters weighted by the posterior regime probability. In C and D it is a Gaussian-sum filter with moment matching, checked against a particle filter on validation hours.
- **Fitted classical model + planner:** Stage 2's linear-Gaussian model fitted by maximum likelihood. It is misspecified here.
- **Fitted regime-aware model + planner** (secondary; A and B only): the correct two-regime structure with all parameters fitted by maximum likelihood.
- **Learned model + planner** (primary): Stage 2's architecture and training recipe, unchanged (1,666 parameters).
- **Larger learned model + planner** (secondary), selected on validation hours before the test run.
  - Candidates: GRU with 32 units, latent 16, width 64 (6,146 parameters); or GRU with 64 units, latent 16, width 64 (16,258 parameters). Training recipe unchanged.
  - Selection rule: train each candidate on run 0's 1,000 training hours in every main scenario that passes Gate C1. Choose the lower mean validation cost averaged over those scenarios; on a tie, the smaller candidate.

**Hypotheses:**
- **H4b (primary).** In each main scenario (A, B, C) that passes Gate C1, the learned model + planner has a lower mean test cost than the fitted classical model + planner, at 1,000 training hours.
  - *Supported* if the paired 95% interval of (learned − fitted) lies entirely below zero.
  - We also report whether it survives a Bonferroni correction over the three scenarios (98.3% intervals).
  - *Result: supported in A (−0.07 bps [−0.10, −0.05]) and C (−0.04 [−0.07, −0.02]), both surviving the correction; not supported in B (+0.02 [−0.01, +0.05]).*
- **Secondary:**
  - the learned model + planner beats the best simple rule at 1,000 hours;
  - its cost above the ceiling shrinks with training data and as its forecast approaches the ceiling's forecast;
  - comparisons with the fitted regime-aware model (A and B) and with the larger learned variant.
- **Negative control:** in D, we expect Gate C1 to fail and no learned advantage.

**Gate C1 (misspecification headroom).** Run on validation seed 212 before any learned model is trained:
1. Fit the classical model on run 0's 1,000 training hours.
2. Measure gap = fitted classical + planner cost − true model + planner cost, on 20,000 validation hours.
3. **Pass** if the gap is at least 0.15 bps and its 95% interval excludes zero. (Even in Stage 2's ideal setting, the learned model stayed 0.06 bps above the ceiling.)
4. If a main scenario fails, it is rerun once at its severe setting. If it still fails, it is reported as a case where the violation does not matter for decisions, and no learned models are trained for it.
5. D is reported regardless, and the primary learned model is trained for it at 1,000 hours only, to check for spurious wins.

**Data and seeds:**
- Training sets of 200, 1,000 and 5,000 hours, nested within a 5,000-hour pool per run; 5 runs.
- Run *r* uses training seed 111 + *r*, and *r* also seeds the network.
- Validation seed 212 is used for Gate C1, model selection and all code checks. Test seed 313 (20,000 hours) is used only by the final run.
- Base shocks are shared across scenarios (common random numbers); regime and outlier draws use a separate random stream.

**Deviations and implementation notes (added after the run):** B and C ran at their severe settings, as the Gate C1 rule required. Forecast metrics use the first 5,000 of the 20,000 test hours. The particle-filter check used 1,000 validation hours and 2,000 particles. An aborted launch ran for a few seconds before the reported run and produced no results. No hypothesis, threshold, seed or model setting was changed.

**Metrics:**
- mean implementation shortfall with paired 95% intervals, and run-to-run ranges;
- CVaR95;
- forecast R² at 1, 5 and 15 minutes ahead and to the deadline;
- the 30-minute forecast's correlation, size and relative error against the true model's forecast;
- costs by regime (A: active vs quiet hours; B: fast vs slow hours);
- training budgets.

## Stage 4 prespecification

Registered on 28 November 2026, before any Stage 4 code was run. Changes after this point will be listed as deviations.

**Why this stage.** The calibration found no out-of-sample predictability of price direction in the public one-minute signals tested, so a planner has no drift to exploit. Volatility is different. In an exploratory check on November–December 2025, inside the validation window below, the past predicted next-hour realized variance with in-sample R² of 0.61–0.70, and per-minute volatility differed about 4× between calm and busy hours. A risk-averse execution schedule depends on volatility forecasts rather than drift forecasts ([Almgren & Chriss, 2001](https://doi.org/10.21314/JOR.2001.041)).

**Question:** on real prices, does a planner that uses a learned volatility model achieve a lower risk-adjusted execution cost than one that uses the best classical volatility model, or no volatility forecast?

| | In Stage 4 |
|---|---|
| **Observed** at each minute | Past one-minute returns, volume, trade imbalance and time of day |
| **Predicted** | The variance of each remaining minute's price change until the deadline |
| **Action** | How much to buy this minute: between zero and the remaining quantity |
| **Decision improved** | The schedule of a one-hour buy order, judged by expected cost plus a risk penalty |
| **Market impact** | Not modeled in the price path: real prices are replayed unchanged, and our trades pay an assumed temporary impact κv², with κ = 30 bps |

**Decision problem:**
- *Episodes:* every UTC clock hour with complete data in the hour and the 24 hours before it.
- *Prices and trades:* decision times are t = 0, …, 59. Sₜ is the log close of the minute before decision t, in bps relative to S₀ (the last close before the hour). One unit must be bought by t = 59; buying vₜ costs vₜ(Sₜ + κvₜ).
- *Exposure:* let qⱼ be the quantity still to buy after the trades at times 0, …, j−1. Implementation shortfall is IS = Σₜ κvₜ² + Σⱼ qⱼΔSⱼ for j = 1, …, 59, where ΔSⱼ = Sⱼ − Sⱼ₋₁.
- *Primary metric:* the hour's risk-adjusted cost C = Σₜ κvₜ² + λ Σⱼ qⱼ²ΔSⱼ². With no predictable drift, its expectation is the mean-variance objective. Using realized squared moves avoids the large noise of the unpredictable price-move term. Mean IS, and mean IS + λ × variance of IS across hours, are also reported.
- *Planner:* at each decision time, with R still to buy and forecast variances σ̂ⱼ² for the remaining minutes, choose the remaining quantities to minimize κΣv² + λΣσ̂ⱼ²qⱼ², with qₜ = R and q₆₀ = 0. The minimizer solves a tridiagonal linear system and never sells. The first trade is executed and the plan is recomputed the next minute.
- *Risk aversion:* λ is set per market from the training period. At the training median of hourly per-minute volatility, the constant-volatility planner completes half the order in 15 minutes (primary), or in 5 or 30 minutes (secondary).

**Strategies** (same planner and cost model):
- TWAP.
- **Constant-volatility model + planner:** the training median volatility, as in classic Almgren–Chriss.
- **Seasonal EWMA model + planner (classical):**
  - a time-of-day variance profile: the training mean of squared returns per minute of the day, smoothed by a centered 31-minute circular moving average;
  - multiplied by an exponentially weighted average of deseasonalized squared returns, with its half-life chosen on training data from {15, 30, 60, 120, 240} minutes by QLIKE;
  - the forecast level is flat over the horizon.
- **Seasonal HAR model + planner (classical**, [Corsi, 2009](https://doi.org/10.1093/jjfinec/nbp001)**):**
  - a least-squares regression of the log of the next 60 minutes' mean deseasonalized squared return on the logs of its means over the last 60, 360 and 1,440 minutes;
  - fitted on training decision times every 15 minutes, with a log-normal bias correction;
  - forecast = profile × level, flat over the horizon.
- **Learned model + planner (primary learned model):**
  - a GRU encoder (32 units) reads the last 240 minutes and the current hour so far;
  - inputs: scaled return and log squared return, standardized log volume, trade imbalance, and time of day (sine and cosine at one and two cycles per day);
  - a 16-dimensional latent state is rolled forward by a learned residual transition that also receives each future minute's time of day, and decoded into the log variance of each future minute;
  - trained by the Gaussian negative log-likelihood of the returns, a proper score for variance forecasts, with Adam, on January 2023 to December 2024, with early stopping on January to June 2025;
  - 5 seeds per market; no hyperparameter search.
- **Hour-volatility oracle + planner (not achievable):** the hour's own realized variance per minute, constant within the hour. A reference for perfect hour-level volatility knowledge.
- **Best classical model:** whichever of the constant, EWMA and HAR models has the lowest validation risk-adjusted cost at the primary urgency, chosen per market.

**Hypotheses:**
- **V2 (primary):** the learned model + planner has a lower mean risk-adjusted cost than the best classical model + planner on test hours, at the primary urgency. Each market is tested separately. *Supported* if the 95% interval of the paired difference lies below zero; whether it survives a Bonferroni correction over the two markets (97.5% intervals) is also reported. *Result: not supported. Learned − HAR = +0.12 bps in both markets (BTC [+0.11, +0.14], ETH [+0.10, +0.14]).*
- **V1 (forecast quality):** the learned model's test QLIKE is lower than the best classical model's. QLIKE ([Patton, 2011](https://doi.org/10.1016/j.jeconom.2010.03.034)) is computed for the forecast total variance of the remaining exposure minutes, at decision times 0, 15, 30 and 45, and averaged. *Result: not supported (learned − HAR: BTC +0.77, ETH +0.37).*
- **V3:** the best classical model + planner has a lower mean risk-adjusted cost than the constant-volatility model + planner, i.e. volatility forecasts have decision value at all. *Result: supported (HAR − constant: BTC −0.27, ETH −0.32 bps).*
- **V4 (secondary; follows the candidate test in our Lambda research note):** does the learned model's *surprise* add information beyond classical features? Three variants of the seasonal HAR are compared by test QLIKE for the next hour's variance at decision time 0:
  - (a) the seasonal HAR alone;
  - (b) (a) plus classical extras: the HAR's own last-hour surprise (log of realized over forecast deseasonalized variance) and the mean absolute trade imbalance over the last 15 minutes;
  - (c) (b) plus the learned surprise: the log of the last 15 minutes' squared returns over the seed-averaged learned model's one-step forecasts.

  *Supported* if (c) has lower QLIKE than (b), with the 95% interval below zero. *Result: supported in both markets, but tiny (−0.002 in QLIKE, about 0.7%).*
- **Exploratory:** secondary urgencies; costs by time of day and in calm vs busy hours; mean IS and the across-hour mean-variance objective.

**Gate V (decision headroom).** Run on validation hours before any learned model is trained. For each market, the hour-volatility oracle + planner must have a mean risk-adjusted cost at least 3% below the constant-volatility planner's, with the 95% interval excluding zero. Markets that fail are reported as such. If neither passes, no learned models are trained.

**Data and protocol:**
- Binance spot BTCUSDT and ETHUSDT one-minute bars from the public archive, with checksums verified. The raw data is git-ignored.
- Training January 2023 to June 2025; validation July to December 2025 (Gate V, model choice, code checks); test January to October 2026, used once by the final run.
- Statistics: paired comparisons on the same hours; 95% intervals from a block bootstrap over days (2,000 resamples).
- *Disclosure:* the calibration used November 2025 to October 2026 for price-direction tests and reported volatility for those periods. The feasibility check used November–December 2025. The test period has not been used for any volatility forecast or schedule comparison.

**Deviations and implementation notes (added after the run):**
- The secondary 30-minute urgency is uninformative: TWAP itself buys half the order in 30 minutes, so it implies λ = 0, and every planner equals TWAP.
- V4's three regressions were fitted on validation hours, because the learned surprise is in-sample on the learned model's training years.
- Learned-model training details not stated above: at most 3,000 steps, batches of 64 hours × 8 decision times, learning rate 0.003, early-stopping checks every 50 steps on 1,500 holdout hours, patience 8. Several seeds reached the step limit.
- A per-seed diagnostic was added after the test results (`run_stage4.py diagnose`).
- No hypothesis, threshold, split or model setting was changed.

## Stage 4b prespecification

Registered on 29 November 2026, before any Stage 4b code was run. Changes after this point will be listed as deviations.

**Why this stage.** In Stage 4 the learned volatility model + planner was 0.12 bps costlier than the seasonal HAR + planner. A post-hoc diagnostic traced this to unreliable training. One seed diverged in each market and most others over-forecast volatility, while the two seeds with the best training-period holdout score roughly tied HAR. Those observations came from Stage 4's test period, so the improved recipe must be tested on **fresh data**.

**Question:** with a training recipe that guards against divergence and selects and calibrates the learned model using training-period data only, does the learned model + planner beat, or at least match, the best classical model + planner on data not used before?

**Fresh data (Binance spot, one-minute bars, public archive, checksums verified):**
- **Primary:** three markets not used before: **SOLUSDT, XRPUSDT, BNBUSDT**.
  - Splits as in Stage 4: classical training January 2023 to June 2025; learned-model fitting January 2023 to December 2024, with early stopping on January to June 2025; validation July to December 2025; **test January to October 2026**, used once.
- **Secondary:** **BTCUSDT and ETHUSDT, 1 to 28 November 2026** (daily files), a period after Stage 4's test period. Classical models are fitted as in Stage 4; learned models are retrained with the new recipe on the same training years.

**Unchanged from Stage 4:**
- the decision problem, cost model (κ = 30 bps), planner and risk-adjusted cost C;
- the rule setting λ from the training median volatility;
- the classical forecasters (constant, seasonal EWMA, seasonal HAR), with the best chosen on validation per market;
- the hour-volatility oracle;
- the urgencies: 15 minutes (primary) and 5 minutes (secondary). The 30-minute setting is dropped because it reduces every planner to TWAP.

**Learned model, version 2 (primary):**
- Stage 4's architecture, inputs and training settings, with three changes fixed now:
  1. gradient-norm clipping at 1.0;
  2. 6 seeds (0–5) per market, keeping the **3 with the lowest early-stopping (January–June 2025) likelihood loss** and averaging their variance forecasts;
  3. one multiplicative **level calibration** per market, fitted on the early-stopping period: the mean, over its hours and decision times 0, 15, 30 and 45, of realized over forecast total variance of the remaining exposed moves (the QLIKE-optimal scale).
- No validation or test data is used to fit, select or calibrate the learned model.
- **Ablation:** the average of all 6 seeds, without selection or calibration, from the same trained models.

**Gate V:** as in Stage 4, per new market on validation hours: the oracle must be at least 3% cheaper than constant volatility, with the 95% interval excluding zero. Markets that fail are dropped from the primary pool. BTCUSDT and ETHUSDT passed in Stage 4.

**Hypotheses:**
- **R1 (primary):** pooled over the new markets that pass Gate V, the learned model v2 + planner has a lower mean risk-adjusted cost than the best classical model + planner on test hours, at urgency 15.
  - Paired per-hour differences are pooled across markets. The 95% interval comes from a block bootstrap over calendar days, where each block holds that day's hours in all pooled markets.
  - *Supported* if the interval lies below zero. *Result: supported, −0.0115 bps [−0.0161, −0.0077].*
- **R2 (secondary, equivalence):** the pooled 90% interval of the same difference lies within ±2% of the best classical model's pooled mean cost. That would make the two practically equivalent. *Result: equivalent (90% interval [−0.0151, −0.0082] within ±0.029).*
- **R3 (secondary):** the same comparison for each new market separately, and pooled over BTCUSDT and ETHUSDT in November 2026. November has only about 670 hours per market, so it is underpowered by design. *Result: better in every new market; November −0.035 bps [−0.051, −0.022].*
- **R4 (reliability):**
  - the number of diverged seeds, defined as an early-stopping loss more than 1.5 times the median of that market's seeds, compared with Stage 4 (2 of 10);
  - the pooled cost difference between the v2 ensemble and the all-seed ablation.
  - *Result: 0 of 30 seeds diverged; ensemble − ablation +0.0009 bps [+0.0002, +0.0019], so selection and calibration did not help.*
- **Reported:** QLIKE for every forecaster; urgency 5; costs by market.

**Protocol:** test periods are used once, by the final run. Validation hours are used for Gate V, the classical model choice and code checks. Intervals come from 2,000 day-block bootstrap resamples. Raw data and model weights are git-ignored.

## Stage 4c prespecification

Registered on 29 November 2026, before any Stage 4c code was run. Changes after this point will be listed as deviations.

**Why this stage.** In Stages 4 and 4b the learned model saw the same kind of information as the classical models (prices, volume, trade imbalance), and won narrowly at best. A learned model should have more of an edge when it can use richer inputs that are awkward to put into a hand-specified model. Binance's spot archive has no order-book data, but its futures archive has order-book depth snapshots about every 30 seconds.

**Question:** do order-book inputs improve the learned volatility model + planner, and does the learned model extract more from them than a classical model given the same information?

**Fresh data (Binance USD-M perpetual futures, public archive, checksums verified):**
- **Markets:** **DOGEUSDT, ADAUSDT, LINKUSDT**, none used before in this project. Data: one-minute bars and daily order-book depth files.
- **Splits:**
  - classical training April 2023 to June 2025;
  - learned-model fitting April 2023 to December 2024, with early stopping on January to June 2025;
  - validation July to December 2025;
  - **test January to October 2026**, used once.

  The order-book archive is complete from about March 2023.
- **Order-book features per minute,** from the latest depth snapshot at or before the minute's close, carried forward for at most 5 minutes:
  1. log of total depth (bid plus ask quantity) within ±1% of the mid-price;
  2. depth imbalance within ±1%: (bid − ask) / (bid + ask);
  3. log of total depth within ±5%;
  4. depth imbalance within ±5%;
  5. the change in feature 1 over the last 5 minutes.

  Only the ±1% and ±5% bands are used, because they are present throughout. Hours whose 240-minute context or own minutes lack book data for more than 5 minutes are excluded.

**Unchanged from Stages 4 and 4b:** the decision problem, cost model, planner, risk-adjusted cost C, the rule setting λ, urgencies 15 (primary) and 5 minutes, the classical forecasters, the oracle, and Gate V.

**Strategies:**
- TWAP; constant volatility; seasonal EWMA; seasonal HAR.
- **HAR-X (classical, with book data):** the seasonal HAR plus two regressors, the 60-minute means of features 1 and 2, fitted the same way as the HAR.
- **Learned model without book inputs:** Stage 4b's recipe exactly (6 seeds; 3 best early-stopping losses averaged; level calibration on the early-stopping period; gradient clipping).
- **Learned model with book inputs:** the same recipe and architecture, with the five book features added to its inputs.
- **Best classical model:** whichever of constant, EWMA, HAR and HAR-X has the lowest validation cost, per market.
- Hour-volatility oracle (not achievable).

**Hypotheses** (pooled over the markets that pass Gate V; paired per-hour differences in C at urgency 15; 95% intervals from a block bootstrap over calendar days):
- **B1 (primary):** learned with book − learned without book < 0. Order-book inputs improve the learned world model. *Result: not supported. +0.0115 bps [+0.0093, +0.0138]: the book inputs made the learned model slightly worse (equivalent within ±2%).*
- **B2:** learned with book − best classical < 0. *Result: not supported. +0.0019 bps [−0.0040, +0.0095] against the seasonal EWMA, the best classical model in all three markets (equivalent within ±2%).*
- **B3:** HAR-X − HAR < 0. Order-book data helps a classical model. *Result: not supported. +0.0014 bps [+0.0007, +0.0021].*
- **B4:** (learned with book − learned without book) − (HAR-X − HAR) < 0. The learned model extracts more from the book data than the classical model does. *Result: not supported. +0.0102 bps [+0.0083, +0.0121].*
- **Reported:** per market, urgency 5, QLIKE, and the equivalence check of Stage 4b (90% interval within ±2% of the comparator's cost) for B1 and B2.

**Protocol:** test hours are used once. Validation hours are used for Gate V, the classical model choice and code checks. 2,000 day-block bootstrap resamples. Raw data and model weights are git-ignored.

**Deviation (implementation detail):** six daily depth files are missing from the public archive (DOGEUSDT and ADAUSDT on 18 April 2024, LINKUSDT on 13 July 2023, and all three markets on 8 October 2026). These days count as missing book data, so the affected hours are excluded for every strategy, as the hour-exclusion rule above prescribes.

## Stage 5 prespecification

Registered on 29 November 2026, before any Stage 5 code was written. Changes after this point will be listed as deviations.

**Why this stage.** In Stages 1–4c our trades never moved the price, so the only thing a model could learn was the market forecast. In Stage 5 our purchases push the price up, and the push fades over time. Scheduling well then needs a model of how the market responds to our own actions: an action-conditioned world model. Our own impact cannot be measured from public data, so it is simulated by a known process on top of replayed real prices. The stage runs in steps, and each step runs only if the previous one passes.

### Stage 5a: is there a scheduling choice worth modeling? (no neural training)

**Market history:** real Binance BTCUSDT and ETHUSDT one-minute prices and volumes (the Stage 4 data), replayed unchanged:
- execution logs for fitting: January 2023 to June 2025;
- validation, used for the gate: July to December 2025;
- test (Stage 5b only): January to October 2026.

These markets and months were used in Stage 4 for a different question (volatility forecasts). The impact process, actions and hypotheses here are new.

**The order and the choice:** buy one unit within 60 minutes, in twelve 5-minute blocks. At the start of each block the policy chooses:
- **now:** buy an equal share of what remains (remaining ÷ blocks left), spread evenly over the block's five minutes;
- **wait:** buy nothing in this block.

The last block buys whatever remains, so every policy completes the same order by the same deadline. TWAP is "always now".

**Simulated impact-and-recovery** (known to the evaluator; the true-law planner is also given it):
- Buying v units in minute t costs v·D<sub>t</sub> + ½·η<sub>t</sub>·v², where D<sub>t</sub> is the price disturbance our earlier purchases left behind.
- Each purchase adds w<sub>i</sub>·η<sub>t</sub>·v to each recovery component i, which then decays with half-life h<sub>i</sub> minutes: D<sup>i</sup><sub>t+1</sub> = (D<sup>i</sup><sub>t</sub> + w<sub>i</sub>η<sub>t</sub>v<sub>t</sub>)·2<sup>−1/h<sub>i</sub></sup>, and D<sub>t</sub> = Σ<sub>i</sub> D<sup>i</sup><sub>t</sub>. The observed price is the replayed price plus D.
- Impact strength: η<sub>t</sub> = η·m<sub>t</sub><sup>α</sup>. Here m<sub>t</sub> = (σ<sub>t</sub>/σ̄)/√(V<sub>t</sub>/V̄) is a liquidity-cost factor in the form of the square-root impact law ([Tóth et al., 2011](https://arxiv.org/abs/1105.1694)). σ<sub>t</sub> and V<sub>t</sub> are the trailing 15 minutes' realized volatility and volume. σ̄ and V̄ are their minute-of-day averages over the log months, and m is clipped to [0.25, 4].
- **Control world C:** linear impact, one exponential recovery with a 5-minute half-life, and constant liquidity (α = 0). This is an [Obizhaeva–Wang](https://doi.org/10.1016/j.finmar.2012.09.001)-type market.
- **Main world S:** state-dependent impact (α = 1) and slower recovery: two components of equal weight, with half-lives of 2 and 30 minutes.
- **Scale:** η is set so that TWAP's impact cost at m = 1 is 5 bps in each world. Under the true law, choices do not depend on η, because every cost scales with it. η only sets the bps scale and the noise level for fitting.

**Information:** policies see past observed prices (the replayed price plus the disturbance), market volumes and their own trades. The undisturbed price and the impact law are available only to the evaluator; the exception is the true-law planner, which is given the law. No policy may look up the historical price by timestamp.

**Randomized execution logs** (for fitting): 3,000 hours per market, sampled from the log months with a fixed seed.
- Per hour: an order size of 0.5, 1 or 2 units, and a wait probability drawn uniformly from 0 to 0.9.
- Each block's now-or-wait is drawn independently, and the last block completes the order.
- This covers the sizes, pauses and participation rates the planners can choose. Actions are independent of the market, so impact estimates are not confounded by market moves.

**Strategies** (all except TWAP and the fixed schedule use the same planner):
1. **TWAP.**
2. **Best fixed schedule:** the single sequence of now/wait choices (one of 2,048) with the lowest validation cost under the true law, used in every hour.
3. **True-law planner** (reference, not a proven optimum): at each block it evaluates every remaining now/wait sequence under the true law and takes the first step of the cheapest. It re-plans at the next block. Future liquidity is forecast, not known.
4. **Fitted liquidity-recovery rule:** the same planner with an Obizhaeva–Wang model (linear impact, one exponential recovery, constant liquidity). Its strength is fitted to the logs by least squares and its half-life by grid search. It tracks its own disturbance estimate from its own trades.
5. **Hindsight optimum** (not achievable): the cheapest of all 2,048 sequences in each hour, knowing future liquidity.

All planners share one liquidity forecast: for each horizon h, log m<sub>t+h</sub> is regressed on log m<sub>t</sub> over the log months.

**Measurements** (validation hours, both markets pooled; 95% intervals from a day-block bootstrap with 2,000 resamples):
- **Primary endpoint:** the impact cost attributable to our trading, in bps per order. Also reported: the full implementation shortfall including the replayed price moves, and its 95% CVaR. Completion is 100% by construction.
- **When the cheaper choice flips:** the share of decisions where the true-law planner waits, and its expected cost difference between now and wait. Both are shown by liquidity-factor quintile and by block (early, middle, late).
- **What choosing correctly is worth:** the mean absolute cost difference between now and wait per decision, in bps. Also the per-order savings of the true-law planner and of the hindsight optimum relative to TWAP and to the best fixed schedule.
- **Exploratory map** (not part of the gate): the same measurements for α ∈ {0, 0.5, 1}, crossed with recovery that is single 5-minute, two-timescale 2/30-minute, or single 30-minute.

**Planner check (world C):** world C is deterministic and identical in every hour, so the exact best sequence can be found by enumeration. The true-law planner must come within 0.02 bps of it. In C the fitted rule has the correct form, so it should also nearly match the true-law planner.

**Gate S (go/no-go for Stage 5b), in world S on validation hours.** The true-law planner must beat:
- TWAP by at least 5% of TWAP's impact cost, and
- the fitted liquidity-recovery rule by at least 3% of that rule's impact cost.

Each difference must have a paired 95% interval excluding zero and be at least 0.10 bps. That absolute floor is frozen in advance at five times the planner-check tolerance. If either condition fails, Stage 5 stops after 5a: even a known impact law would not leave enough of a scheduling choice to justify learning it.

*Result: not passed on both criteria.* True-law planner − TWAP = −0.129 bps [−0.137, −0.121], a gain of 1.9%; true-law planner − fitted rule = −0.019 bps [−0.024, −0.014], a gain of 0.3%. The planner check passed (gap to the exact optimum below 10⁻¹⁴ bps).

**Deviation (bug fix):** in the first gate run, one log hour per market had an undefined liquidity factor (15 minutes of zero volume and zero price change: 0 divided by 0). In BTCUSDT that hour was sampled into the logs, so the fitted rule's strength was undefined. Such hours are now excluded from the logs. The rerun on the same validation hours reproduced the TWAP comparison exactly; both runs fail the gate.

### Stage 5b: does learning earn its complexity? (only if Gate S passes)

The criteria below are fixed now. Architecture and training details will be added before any Stage 5b model is trained and before test hours are used.
- **Equal footing:** every model gets the same randomized logs (D ∈ {300, 1,000, 3,000} hours), observations, liquidity forecast, planner, search budget and completion constraint.
- **Models:**
  - the fitted liquidity-recovery rule (Obizhaeva–Wang);
  - a deployable flexible classical model: a propagator whose impact kernel is estimated by least squares over 30 one-minute lags ([Bouchaud et al., 2004](https://arxiv.org/abs/cond-mat/0307332)), with square-root-law liquidity scaling;
  - a correct-form classical model: the generating two-timescale law with its parameters fitted. This is privileged, so it is reported separately;
  - a learned action-conditioned model that predicts the observed price path from past observations and planned own trades;
  - TWAP and the true-law planner as references;
  - optional low-cost challenger: a direct classifier of whether now or wait is cheaper. If it suffices, long model rollouts have not earned their cost.
- **Comparator:** the strongest deployable classical model (the Obizhaeva–Wang rule or the propagator), chosen on validation hours.
- **Scoring:** every policy is scored in the same hidden simulator, never one it fitted itself, on the same test paths (January to October 2026).
- **Success requires both:**
  1. **Decision value:** at D = 3,000, learned − strongest deployable classical ≤ −2% of that comparator's impact cost, with the 95% interval below zero.
  2. **Response accuracy:** after trading stops, the model's predicted decay of the price disturbance matches the true law. The relative root-mean-square error must be at most 20% at 1, 5, 15 and 30 minutes after the last purchase. This is measured on probe purchases in test hours against matched no-order paths, which the simulator gives exactly.
- A win only against the fitted Obizhaeva–Wang rule is reported as a narrower finding: evidence about that misspecification, not a general advantage of learning [Nigmatulin et al. (2026)](https://arxiv.org/abs/2610.27100) motivate testing a neural market model's relaxation after an order separately from its other predictions.
- **Also reported:**
  - the correct-form comparison;
  - every model's decay accuracy;
  - an ablation that keeps immediate fill costs but removes propagation;
  - full shortfall and tail cost;
  - larger, withheld probe sizes (3 units) as an extrapolation test.

### Stage 5c (planned): back to real observations

The ±1% and ±5% depth bands used in Stage 4c cannot tell us the fill price or how the market would respond to our order. A real-market follow-up would collect timestamped executable quotes, near-touch depth and trades on fresh dates (public market data only, no trading). It would then compare "take now or wait" for small aggressive orders against a simple spread-and-depth rule at matched completion. A successful simulator result would justify this validation; it would not support a live-trading claim.

## Decision gates

- **Gate A — simulator sanity:** passed (Stage 1).
- **Gate B — headroom:** passed in all 21 settings tested (Stage 1).
- **Gate C1 — misspecification headroom:** prespecified for Stage 3 (above).
- **Gate C — learned vs classical vs simple rules:** after Stages 2–3, decide whether real data and the PPO comparison are justified. Stages 2, 3 and 4 and the calibration are done. **Decision (28 November 2026):** switch the real-data stage from price-direction forecasts, which the calibration found unpredictable, to volatility forecasts (Stage 4). The PPO comparison is deferred. Evidence: learning beats a misspecified model by small margins (Stage 3), and the public one-minute signals tested show essentially no out-of-sample predictability (next-minute R² at most about 0.01%, against 0.11% in the weakest Stage 1 setting).

## Stage 1 summary

With the simulator's true rules, the planner cost −1.41 bps in the base case, against +1.46 bps for TWAP, the best simple rule. That is a headroom of +2.87 bps, 95% CI [+2.69, +3.05]. Headroom ranged from +0.28 to +10.2 bps depending on signal strength and persistence. Using signal history added +0.62 bps. A planner that could see the true trend would gain a further 0.64 bps.

The no-sell constraint binds often, so the closed-form optimum does not apply directly; the true-model planner is the reference, not a proven optimum. Full details are in the [experiment README](README.md).

## Stage 2 summary

On 20,000 test hours, a learned model with 1,666 parameters plus the planner beat TWAP, the best simple rule, at all three training sizes. It captured 80% of the true model's 2.91 bps headroom with 50 training episodes, and 98% with 200 or 1,000. The fitted classical model, which has exactly the simulator's form, reached the ceiling from 50 episodes. It was cheaper than the learned model at every size, by 0.06 bps from 200 episodes. Decision loss fell as the learned forecast improved, but stayed flat between 200 and 1,000 episodes. Full details are in the [experiment README](README.md).

## Stage 3 summary

Gate C1 on validation hours:
- A passed at its prespecified setting (gap +0.24 bps).
- B and C passed only at their severe settings (+0.15 and +0.16).
- The negative control D failed (+0.02), as predicted.

On 20,000 test hours with 1,000 training hours, the learned model + planner beat the misspecified fitted classical model in A (−0.07 bps [−0.10, −0.05]) and C (−0.04 [−0.07, −0.02]), both surviving a Bonferroni correction. In B it did not (+0.02 [−0.01, +0.05]). That recovers 27% and 38% of the classical model's shortfall from the ceiling in A and C. With 5,000 hours the learned model was ahead in all three scenarios; with 200 hours it was behind in all three.

A fitted classical model with the correct regime structure beat the learned model in A and B at every training size. The larger learned variant did not improve on the primary one. In D the learned model did not beat the classical model (+0.05 [+0.04, +0.06]).

Conclusion: learning can beat a hand-specified model that is wrong in decision-relevant ways, but by small margins (about 0.04–0.07 bps here, against 2–3 bps of planning value over simple rules), and less than a correctly specified model would. Full details are in the [experiment README](README.md).

## Stage 4 summary

Gate V passed on validation hours: perfect hourly volatility knowledge would cut the risk-adjusted cost by 14.9% (BTC) and 20.3% (ETH) relative to constant volatility. On 7,296 test hours per market in 2026, the seasonal HAR + planner cut the risk-adjusted cost by 0.27 (BTC) and 0.32 (ETH) bps against constant volatility, about three quarters of the oracle's gain (V3 supported).

The learned volatility model + planner was 0.12 bps costlier than HAR in both markets (V2 not supported). Its forecasts were also worse (V1 not supported). Its surprise added a statistically detectable but tiny improvement to HAR's forecasts (V4).

A post-hoc diagnostic traced the learned model's shortfall to unstable training: one seed diverged in both markets, and most of the others over-forecast volatility. The two seeds with the best training-period holdout score roughly tied HAR. Full details are in the [experiment README](README.md).

## Stage 4b summary

With gradient clipping, no learned seed diverged (0 of 30). On three markets not used before (SOLUSDT, XRPUSDT, BNBUSDT; 21,888 test hours in 2026), the learned volatility model + planner was cheaper than the seasonal HAR + planner by 0.0115 bps [0.0077, 0.0161]. That is reliably better (R1) but practically equivalent (R2): about 0.8% of the cost. It was better in each market and in BTCUSDT/ETHUSDT in November 2026. A plain average of all seeds did as well as the selected, calibrated ensemble (R4). The earlier shortfall therefore came from unstable training, not from a weaker model class. Full details are in the [experiment README](README.md).

## Stage 4c summary

Gate V passed in three futures markets not used before (DOGEUSDT, ADAUSDT, LINKUSDT), and the seasonal EWMA was the best classical model in each. On 21,708 test hours in 2026, adding order-book depth inputs made the learned volatility model + planner slightly *costlier*, by 0.0115 bps [0.0093, 0.0138] (B1 not supported); its forecasts were also worse in every market. The same book data did not help the classical HAR either (B3 not supported). A post-hoc check (not prespecified) found that by 2026 the mean depth levels in two markets were 2–4 fitting-period standard deviations above their fitting-period means. That is a shift in the mean, not evidence that inputs left the training range, and whether it caused the loss is untested. Another post-hoc check found the learned model *without* book inputs cheaper than the seasonal EWMA by 0.0096 bps [0.0013, 0.0162], consistent with Stage 4b. Full details are in the [experiment README](README.md).

## Stage 5a summary

With a known simulated impact-and-recovery process on replayed BTCUSDT and ETHUSDT prices, the "buy now or wait 5 minutes" choice was worth little. Even a planner given the true impact law cut the impact cost by only 1.9% against TWAP (0.13 bps), and a fitted two-parameter liquidity-recovery rule got within 0.3% of it. Most of the gain came from a fixed schedule shape; reacting to current liquidity added 0.017 bps. Knowing future liquidity in hindsight would be worth about four times as much, so the remaining value lies in forecasting liquidity, not in modeling our own impact. Gate S was not passed, and Stage 5 stopped before any learned model was trained. In the exploratory map of nine impact worlds, both gate thresholds were met together in 0 of 9. Full details are in the [experiment README](README.md).

## Scope and assumptions

- **Data and execution:** offline simulation and historical data only; no broker connection or live trading.
- **Problem:** single asset, buying only, fixed target and deadline.
- **Costs:** stylized. Impact parameters are assumed and varied, because public data cannot reveal the impact of our own trades.
- **Interpretation:** results are not evidence of live trading performance.

## References

- Almgren, R., & Chriss, N. (2001). Optimal execution of portfolio transactions. *Journal of Risk*, 3(2), 5–39. [doi:10.21314/JOR.2001.041](https://doi.org/10.21314/JOR.2001.041)
- Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47–88. [arXiv:1011.6402](https://arxiv.org/abs/1011.6402)
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196. [doi:10.1093/jjfinec/nbp001](https://doi.org/10.1093/jjfinec/nbp001)
- Duchi, J., Shalev-Shwartz, S., Singer, Y., & Chandra, T. (2008). Efficient projections onto the ℓ1-ball for learning in high dimensions. *ICML*. [PDF](https://icml.cc/imls/conferences/2008/papers/361.pdf)
- Erginbas, Y. E. (2026). [Intern Spotlight: HRT AI Labs Project](https://www.hudsonrivertrading.com/hrtbeat/intern-spotlight-hrt-ai-labs-project-2026/). Hudson River Trading.
- Ha, D., & Schmidhuber, J. (2018). World models. [arXiv:1803.10122](https://arxiv.org/abs/1803.10122)
- Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2023). Mastering diverse domains through world models (DreamerV3). [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)
- Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 82(1), 35–45. [doi:10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
- Lehalle, C.-A., & Neuman, E. (2019). Incorporating signals into optimal trading. *Finance and Stochastics*, 23, 275–311. [doi:10.1007/s00780-019-00382-7](https://doi.org/10.1007/s00780-019-00382-7)
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256. [doi:10.1016/j.jeconom.2010.03.034](https://doi.org/10.1016/j.jeconom.2010.03.034)
