# Execution planning with a market model

**Status:** Stage 1 (simulator checks and planning headroom) completed on 25 November 2026. Stage 2 (a learned world model and a fitted classical model) completed on 27 November 2026. Stage 3 (markets that break the classical model's assumptions) completed on 28 November 2026. A calibration on real crypto data (28 November 2026) found no measurable predictability in the public signals tested. Stage 4 (28 November 2026) tested learned and classical volatility forecasts for risk-aware execution on real prices, Stage 4b (29 November 2026) re-tested a more reliable learned model on fresh data, Stage 4c (29 November 2026) tested order-book inputs. Stage 5a (29 November 2026) asked whether, when our own trades move the price, a "buy now or wait" choice is worth modeling; it was not, so Stage 5 stopped before any learning. All simulation results come from a synthetic market with illustrative parameters. They say nothing about real markets or live trading. The staged [research plan](PLAN.md) is updated as results arrive.

**Terminology:** Stage 1's planner uses a *hand-specified model*: our own equations with the simulator's true parameters. In this repository, *world model* means a model learned from data; the first learned model is tested in Stage 2.

## Question

This experiment applies the repository's central question to one decision: **buying a fixed quantity before a deadline.** Does a planner that uses a market model execute the order more cheaply than the best simple rule? Under which conditions?

The test problem is adapted from Hudson River Trading's write-up on [signal-driven optimal execution](https://www.hudsonrivertrading.com/hrtbeat/intern-spotlight-hrt-ai-labs-project-2026/) (Erginbas, 2026). That write-up compares model-free reinforcement-learning policies with a hand-crafted rule. Here, HRT's rule is one of the baselines; the research question is not a replication of HRT's study.

Stage 1 gives the planner the **true** market model. This establishes a reference before any model is learned. Stage 2 gives the same planner a model learned from data and a classical model fitted to the same data, and compares both against this reference, which separates model error from planner error.

## What is observed, predicted, and decided

| | In this experiment |
|---|---|
| **Observed** at each step | The mid-price and a noisy short-term signal, up to the current step |
| **Predicted** | The hidden drift (expected price change) over the remaining steps |
| **Action** | How much to buy this step: between zero and the quantity still to buy. The last step buys whatever remains. |
| **Decision improved** | The execution schedule. Cost is implementation shortfall against the arrival mid-price. |
| **Market impact** | Not modeled. The price path is exogenous; our trades pay the spread and a temporary impact cost but never move future prices. |

## Simulator

Prices are in basis points (bps) of the arrival mid-price, so the starting price is 0. Quantities are fractions of the order. For steps $$t = 0, \dots, N-1$$:

$$
S_{t+1} = S_t + \alpha_t + \sigma \varepsilon_{t+1}, \qquad
\alpha_{t+1} = \phi\, \alpha_t + \sigma_\alpha \eta_{t+1}, \qquad
z_t = \alpha_t + \sigma_z \xi_t
$$

Buying $$v_t$$ at step $$t$$ costs $$v_t (S_t + c + \kappa v_t)$$. The policy sees $$S_t$$ and $$z_t$$, never $$\alpha_t$$. Every policy runs on the same simulated paths.

| Parameter | Base value | Meaning |
|---|---|---|
| `n_steps` (N) | 60 | Decision steps, for example one hour in one-minute steps |
| `sigma` (σ) | 5 bps | Mid-price noise per step |
| `half_spread` (c) | 1 bp | Paid on every unit bought |
| `impact` (κ) | 30 bps | Buying the whole order in one step would cost an extra 30 bps |
| `r2` | 1% | Share of one-step return variance explained by the drift |
| `half_life` | 10 steps | How quickly the drift decays; this sets φ |
| `obs_noise` | 1 | Signal noise relative to the drift's typical size |

These values are **illustrative, not calibrated.** Calibrating them to real data, for example public crypto order-flow data, is a planned next step.

## Policies

Model-based strategies are named *predictor + planner*. Every one uses the same planner and the same assumed cost model (spread and impact); only the market forecast differs.

| Strategy | What it does | Trained? |
|---|---|---|
| TWAP | Buys the remaining quantity evenly over the remaining steps | No |
| Urgency rule | HRT's hand-crafted rule: buy everything left if the required pace exceeds β·σ; otherwise buy at the even pace when the signal is positive, and wait when it isn't | β is tuned on training episodes |
| LQG reference | Closed-form optimum (Kalman filter plus Riccati recursion) if trades could be negative. Its actions are clipped to the allowed range. | No |
| **True model + planner** | At each step, forecasts the drift with the simulator's true equations and parameters, finds the cheapest remaining schedule with no selling, then executes the first trade | No |
| True model, latest signal only + planner | Same, but estimates the drift from the current signal alone, without history | No |
| True trend (not achievable) + planner | Sees the true drift, which no real policy can. It shows how much better drift estimates could help. | No |
| **Fitted classical model + planner** (Stage 2) | The true model's equations, with the fade rate, trend size and noise levels estimated from training episodes by maximum likelihood | Four parameters fitted |
| **Learned model + planner** (Stage 2) | A small neural network that reads price changes and signals minute by minute, builds its own state, and forecasts future price changes. It is given none of the simulator's equations. | Trained on training episodes |
| Fitted regime-aware model + planner (Stage 3, scenarios A and B) | The correct two-regime structure of the scenario, with all parameters estimated by maximum likelihood | Six parameters fitted |
| Larger learned model + planner (Stage 3) | The learned model with a 32-unit memory and a 16-dimensional latent state (6,146 parameters), chosen on validation hours | Trained on training episodes |

For risk-neutral costs with linear impact, the planner's schedule is the Euclidean projection of the forecast drift to the deadline, scaled by 1/(2κ), onto the set of non-negative schedules that complete the order. It therefore needs no iterative optimization.

**The learned model** ([world_model.py](world_model.py), 1,666 parameters) has three parts:
- a recurrent encoder (GRU, 16 units) that builds a state from all observations so far;
- a learned latent transition (a residual two-layer network on an 8-dimensional latent state) that is rolled forward to the deadline;
- a linear decoder that turns each latent state into a predicted price change and signal.

It is trained self-supervised to predict future observations at all horizons by mean squared error, using Adam, with early stopping on 20% of the training episodes held out. One structural assumption is imposed, which the classical model shares: mirroring every price change and signal mirrors the forecast. The classical model is fitted with the Kalman filter's exact likelihood ([fit_classical.py](fit_classical.py)).

## How to run

```bash
cd experiments/execution-planning
pip install -r requirements.txt
python -m pytest -q        # 60 correctness tests
python run_stage1.py       # about 3 minutes on a laptop CPU; writes results/
python run_stage2.py       # about 23 minutes on a laptop CPU; writes results/stage2*
python probe_stage2.py     # about 30 minutes; Stage 2 supplement, writes results/stage2_probe*
python run_stage3.py gate      # Stage 3 Gate C1 on validation hours, about 3 minutes
python run_stage3.py select    # choose the larger learned model on validation hours, about 15 minutes
python run_stage3.py main A    # test run for one scenario (A, B, C or D), 1-2.5 hours each; run them in parallel
python run_stage3.py report    # writes results/stage3*
python calibrate_crypto.py     # real-data calibration: downloads public Binance data (about 50 MB), about 5 minutes
python run_stage4.py gate      # Stage 4 on real data (downloads about 180 MB more): Gate V on validation hours
python run_stage4.py train BTCUSDT 0   # learned volatility model; seeds 0-4 for each market, 6-21 minutes each
python run_stage4.py test      # one-time test on 2026 hours; writes results/stage4*
python run_stage4.py diagnose  # post-hoc per-seed diagnostic
python run_stage4b.py gate     # Stage 4b: new markets (downloads about 300 MB more); then train SYMBOL SEED (seeds 0-5), then test
python run_stage4c.py gate     # Stage 4c: futures bars + order-book depth (downloads about 2 GB more, ~4,000 files); then
                               # train SYMBOL plain|book SEED (seeds 0-5, about 5 minutes each), then test
python run_stage5a.py gate     # Stage 5a: now-or-wait go/no-go on validation hours, about 12 minutes
python run_stage5a.py map      # exploratory map of nine simulated impact worlds, about 50 minutes
```

Tested with Python 3.14, NumPy 2.4, SciPy 1.17, PyTorch 2.12 (CPU) and pytest 9.1. Seeds: Stage 1 training 101 (10,000 episodes) and validation 202 (20,000 episodes). Stage 2 training seeds 101–105 (one per run) and test seed 303 (20,000 episodes), first used in Stage 2.

**Tests:**
- The cost formula matches a summation-by-parts identity.
- The planner equals the closed-form optimum exactly when the constraint does not bind.
- Without a signal, the planner and the closed-form optimum both reduce to TWAP.
- Changing future prices or signals never changes earlier actions (no look-ahead). This also holds for the learned model + planner.
- The Kalman filter estimates the drift more accurately than the latest signal alone.
- Stage 2's planner reproduces Stage 1's planner exactly when given the true model.
- The fitted model's likelihood matches a direct multivariate-normal calculation, and maximum likelihood recovers the true parameters from 1,000 episodes.
- The learned model's forecast is sign-symmetric, and multi-horizon forecasts are consistent.
- The supplement's forecast comparison is exact for the true model and scales correctly.
- Stage 3: the scenario simulator reproduces Stage 1's simulator in the base case, and each scenario matches its design (average trend strength, equal signal variance across A's regimes, B's persistence, C's outlier variance and kurtosis).
- Stage 3: the best-possible forecaster equals the Kalman filter on the base market, ignores duplicated regimes, has no look-ahead, beats the misspecified Kalman filter in A, B and C, and agrees with a particle filter in C. The regime-aware fit recovers scenario A's parameters.
- Calibration: data parsing handles both timestamp units, gaps are filled, features use only the past, and on simulated data the pipeline recovers the theoretical next-minute R² (0.5%) and the trend's half-life.
- Stage 4: the planner matches the closed-form constant-volatility schedule, solves its linear system exactly and never sells; zero risk aversion gives TWAP; the cost accounting identity holds; hours with missing data are excluded; no forecaster (EWMA, HAR, learned, learned one-step) uses future data; QLIKE is zero for a perfect forecast.
- Stage 4b: the ensemble averages and scales member forecasts; the level calibration is the QLIKE-optimal scale; clipped training stays finite; daily files merge with monthly ones; pooled intervals use shared day blocks.
- Stage 4c: the depth parser handles both archive formats, missing bands and duplicate snapshots; each minute keeps the latest snapshot and carries it forward at most 5 minutes; book features and the completeness filter are correct; HAR-X's rolling means require a full window; book inputs are standardized with missing values set to zero; a day missing from the archive counts as missing book data, while other download errors still stop the run.
- Stage 5a: every schedule completes the order without selling, and always-now is TWAP; the vectorized impact cost matches a minute-by-minute simulation; the planner's cost estimates match direct simulation from a mid-hour state; the planner finds the exact optimum in a deterministic world and does not look ahead; calibration sets TWAP's cost; the fitted recovery rule recovers a known law; the liquidity factor is 1 in a steady market and uses only the past; the logs skip hours with an undefined liquidity factor.

## Stage 1 results

Full tables are in [results/stage1.md](results/stage1.md), [results/gate_a.csv](results/gate_a.csv) and [results/gate_b.csv](results/gate_b.csv). The urgency rule's β and the best simple rule were selected on training episodes. Costs below are measured on validation episodes, with paired 95% intervals.

**Gate A (simulator checks): passed.**
- **No signal:** every model-based policy reduces exactly to TWAP. The tuned urgency rule costs 1.29 bps more [1.18, 1.39], because it waits on noise and then has to catch up.
- **Base case:** no achievable policy beats the true-model planner.

| Base case | Mean cost (bps) | vs True model + planner (bps) [95% CI] |
|---|---:|---|
| TWAP (best simple rule on training) | 1.46 | +2.87 [+2.69, +3.05] |
| Urgency rule (β = 0.1) | 1.96 | +3.37 [+3.16, +3.58] |
| LQG reference, clipped | −1.16 | +0.25 [+0.23, +0.27] |
| **True model + planner** | **−1.41** | — |
| True model, latest signal only + planner | −0.79 | +0.62 [+0.56, +0.68] |
| True trend (not achievable) + planner | −2.05 | −0.64 [−0.71, −0.58] |

**Gate B (headroom): passed in all 21 settings tested.** The true-model planner beats the best simple rule by more than twice the standard error in every setting.
- **Signal strength and persistence:** headroom grows from +0.28 bps (R² 0.25%, half-life 3 steps) to +10.2 bps (R² 5%, half-life 30 steps).
- **Best simple rule:** TWAP in 10 of the 15 grid settings. The tuned urgency rule won only with stronger signals, and in the low-impact sweep.
- **Memory:** using the signal's history beats using only the latest signal by +0.62 bps in the base case. The gain is zero when the signal is observed without noise, and largest for strong, persistent signals (+4.2 bps at R² 5%, half-life 30).

**What to take from this:**
1. Planning can only help if the signal is informative. Here, the gain over TWAP depends mainly on how predictive the signal is and how long it lasts. Real values for both are unknown until we measure them.
2. The no-sell constraint matters: the closed-form action had to be clipped in 44% of base-case decisions. The constrained planner is therefore the best reference available, **not a proven optimum**. A scenario-based planner could do better.
3. Stage 1 says nothing about learned models. Stage 2 asks how much of this headroom survives when the planner uses a model fitted to limited data.

## Stage 2 results

Full tables are in [results/stage2.md](results/stage2.md), with per-run values in [results/stage2_runs.csv](results/stage2_runs.csv). Five runs per training size; each run draws its own training hours (seeds 101–105) and initializes the network differently. Everything that learns or tunes sees only the training hours. Costs are measured on 20,000 test hours from the reserved seed 303. The best simple rule, selected on training hours, was TWAP in all 15 runs.

| Training hours | Best simple rule (TWAP) | Fitted classical model + planner | Learned model + planner | True model + planner (ceiling) |
|---:|---:|---:|---:|---:|
| 50 | +1.38 | −1.56 | −0.96 | −1.53 |
| 200 | +1.38 | −1.54 | −1.47 | −1.53 |
| 1,000 | +1.38 | −1.53 | −1.47 | −1.53 |

*Mean cost in bps, lower is better, averaged over runs.* The true model's headroom over TWAP on the test hours is 2.91 bps.

| Training hours | Learned saving vs best rule [95% CI] | Share of headroom | Range over runs | Learned − fitted [95% CI] |
|---:|---|---:|---|---|
| 50 | +2.34 [+2.21, +2.47] | 80% | +1.44 to +2.80 | +0.60 [+0.54, +0.66] |
| 200 | +2.86 [+2.68, +3.03] | 98% | +2.76 to +2.97 | +0.06 [+0.05, +0.07] |
| 1,000 | +2.85 [+2.67, +3.04] | 98% | +2.82 to +2.90 | +0.06 [+0.05, +0.07] |

*Intervals are paired over test hours for the run-averaged costs; run-to-run variation is shown separately.*

**Hypotheses (prespecified in the [plan](PLAN.md)):**
- **H1, learned model + planner beats the best simple rule: supported** at all three training sizes. Every one of the 15 trained models beat TWAP.
- **H3, smaller forecast error means smaller decision loss: supported, with a plateau.** The learned model's cost above the ceiling fell from 0.57 to 0.06 bps as its forecast moved closer to the true model's (RMSE to the true forecast 5.0 → 1.8 bps). From 200 to 1,000 hours the forecast still improved (RMSE 1.8 → 1.2), but the cost gap stayed at 0.06 bps. Across the 15 trained models, forecast error and decision loss were rank-correlated (Spearman 0.66).
- **H4, the learned model matches the fitted classical model when the classical assumptions hold: not supported in the strict sense.** The fitted model was cheaper at every training size. From 200 hours the gap is small (0.06 bps, about 2% of the headroom) but clearly nonzero. No equivalence margin was prespecified. The second half of H4, whether learning wins when the assumptions are wrong, is Stage 3's question.

**Forecast quality (R² on test hours, relative to forecasting no change):**

| Forecast | 1 min | 5 min | 15 min | To deadline |
|---|---:|---:|---:|---:|
| True model (best achievable) | 0.0074 | 0.0273 | 0.0426 | 0.0306 |
| Fitted classical model, 50 hours | 0.0074 | 0.0272 | 0.0423 | 0.0300 |
| Learned model, 50 hours | 0.0037 | 0.0210 | 0.0307 | 0.0000 |
| Learned model, 1,000 hours | 0.0070 | 0.0266 | 0.0418 | 0.0289 |

**Tail cost (CVaR95, the mean cost of the worst 5% of test hours):** TWAP 51.6 bps, true model + planner 41.2, fitted classical model + planner 41.3–41.4. The learned model + planner averaged 42.9, 42.2 and 41.7 bps at 50, 200 and 1,000 hours. Its 50-hour runs ranged from 38.7 to 50.9 bps.

**Training budget:** 1,666 parameters; 375–1,775 gradient steps and 22–144 seconds per model on a laptop CPU, with early stopping.

**What to take from this:**
1. **A small learned model recovers most of the planning value without being told the market's equations:** 80% of the headroom from 50 simulated hours and 98% from 200.
2. **When the classical model's assumptions are exactly right, it is the better choice.** With four parameters to fit, it reaches the ceiling from 50 hours and is cheaper than the learned model at every size. Any case for learning has to come from markets where those assumptions fail, which Stage 3 tests.
3. **Forecast scores and decision value can disagree.** At 50 hours, the learned model's R² to the deadline averaged zero, yet its planner captured 80% of the headroom. Across the 15 models, the 5-minute R² tracked cost most closely (Spearman −0.83, against −0.66 for R² to the deadline). This is exploratory: the training sets are nested and the sample is small.
4. **Small data is fragile.** One of the five 50-hour models captured only 49% of the headroom, and its tail cost was close to TWAP's.
5. **The true-model planner is not exactly optimal.** At 50 hours, the fitted classical model + planner was 0.02 bps cheaper than the true model + planner [0.02, 0.03]. The fitted models' half-lives were slightly too short on average (9.2 steps against 10). This is consistent with Stage 1's caveat that the certainty-equivalent planner is not proven optimal under the no-sell constraint. The cause is untested.

### Stage 2 supplement: what did the learned model learn?

Exploratory. Full tables are in [results/stage2_probe.md](results/stage2_probe.md), from [probe_stage2.py](probe_stage2.py). The 15 learned models were retrained with the same data and seeds, and each reproduces its published test cost exactly. In simulation the hidden trend is known, so each model can be checked on 2,000 fresh hours.

**Storing the trend is easy: an untrained network does it too.** R² of a linear readout of the true trend:

| Source | Trend R² |
|---|---:|
| True model (best achievable) | 0.729 |
| Learned model's memory, any training size | 0.726–0.728 |
| **Untrained network's memory** (same architecture) | **0.727–0.728** |
| Latest 10 signals | 0.724 |
| Latest signal only | 0.504 |

The trend is close to a weighted average of recent signals, and any recurrent memory keeps those. A memory readout therefore cannot show what training added here.

**What training must get right is the forecast.** The learned model's 30-minute price forecast against the true model's (mean [min, max] over runs):

| Training hours | Correlation | Size (1 = right) | Relative error (0 = identical) |
|---:|---|---|---|
| 50 | 0.836 [0.730, 0.910] | 0.83 [0.23, 1.60] | 0.52 [0.21, 0.89] |
| 200 | 0.962 [0.937, 0.997] | 0.95 [0.62, 1.27] | 0.13 [0.01, 0.19] |
| 1,000 | 0.985 [0.951, 0.998] | 1.06 [0.99, 1.16] | 0.04 [0.01, 0.10] |

Across the 15 models, the forecast's relative error tracks the cost above the true model (Spearman +0.73, p = 0.002); the memory readout does not (−0.10, p = 0.71). The weakest 50-hour model forecast at a quarter of the right size, so its planner behaved almost like TWAP and captured 49% of the headroom. The best 50-hour model forecast at the right size and captured 96%.

**Lessons:**
1. Compare any readout of a learned model's internal state with an untrained network of the same architecture. A related caution appears in [Merchant et al. (2026)](https://arxiv.org/abs/2610.09048): no tested self-supervised encoder beat a frozen, randomly initialized one on their spread-change probe.
2. Judge a world model by the forecasts its planner uses, not by what its internal state contains.
3. With little data, the learned model's main failure was getting the size of its forecasts wrong, not missing the trend.

## Stage 3 results: when the classical model's assumptions are wrong

Prespecified in the [plan](PLAN.md#stage-3-prespecification) before any Stage 3 code was run. Full tables are in [results/stage3.md](results/stage3.md), with per-run values in [results/stage3_runs.csv](results/stage3_runs.csv).

**Scenarios.** Each keeps the base case's average signal strength and cost model, but breaks one assumption of the fitted classical model. Regimes are drawn once per hour.

| | Scenario | What breaks |
|---|---|---|
| A | Signal on/off | In half the hours the signal is pure noise; in the others it is twice as informative |
| B | Fast or slow trends | Trends fade with a half-life of 2 minutes in some hours and 60 in others (the severe setting; see Gate C1) |
| C | Signal outliers | 5% of signal readings carry 5 times larger noise (the severe setting) |
| D | Price outliers (negative control) | Outliers in prices instead; expected not to matter for decisions |

For each scenario, the *true model* is the best possible forecaster given the scenario's structure: posterior-weighted Kalman filters for A and B, and a Gaussian-sum filter for C and D that matched a particle filter's trend estimates (R² 0.797 against 0.797 in C).

**Gate C1 (misspecification headroom), on validation hours.** Learned models were trained only where the misspecified classical model fell at least 0.15 bps short of the best possible forecaster:
- A passed at its prespecified setting, with a gap of +0.24 bps [+0.18, +0.30].
- B and C fell short at their prespecified settings (+0.09 each) and passed at their prespecified severe settings (+0.15 and +0.16).
- D failed (+0.02), as predicted.

The violations that hurt the classical model most still cost it only 0.1–0.3 bps.

**Test results** (20,000 test hours, 5 runs; mean cost in bps, lower is better):

| Scenario | Training hours | Best simple rule | Fitted classical model + planner | Fitted regime-aware model + planner | Learned model + planner | Larger learned model + planner | True model + planner |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 200 | +1.56 | −0.37 | −0.65 | −0.22 | −0.11 | −0.67 |
| A | **1,000** | +1.37 | −0.40 | −0.67 | **−0.47** | −0.46 | −0.67 |
| A | 5,000 | +1.37 | −0.41 | −0.67 | −0.57 | −0.52 | −0.67 |
| B | 200 | +1.42 | −1.67 | −1.78 | −1.58 | −1.42 | −1.78 |
| B | **1,000** | +1.42 | −1.66 | −1.77 | **−1.64** | −1.66 | −1.78 |
| B | 5,000 | +1.42 | −1.67 | −1.78 | −1.71 | −1.69 | −1.78 |
| C | 200 | +1.40 | −1.42 | — | −1.15 | −0.97 | −1.54 |
| C | **1,000** | +1.40 | −1.43 | — | **−1.47** | −1.44 | −1.54 |
| C | 5,000 | +1.40 | −1.43 | — | −1.47 | −1.46 | −1.54 |
| D | 1,000 | +1.37 | −1.41 | — | −1.36 | — | −1.42 |

**Primary hypothesis H4b: the learned model + planner costs less than the fitted classical model + planner at 1,000 training hours.**

| Scenario | Learned − fitted classical (bps) [95% CI] | Bonferroni-corrected [98.3%] | Share of the classical model's shortfall recovered | Verdict |
|---|---|---|---:|---|
| A Signal on/off | −0.07 [−0.10, −0.05] | [−0.11, −0.04] | 27% | **Supported** |
| B Fast or slow trends | +0.02 [−0.01, +0.05] | [−0.02, +0.06] | none | **Not supported** |
| C Signal outliers | −0.04 [−0.07, −0.02] | [−0.07, −0.02] | 38% | **Supported** |

**Secondary results:**
- **More data helps the learned model; the misspecified classical model stays put.** With 5,000 hours, the learned model beats the fitted classical model in all three scenarios: A −0.17 [−0.20, −0.13], B −0.04 [−0.08, −0.00], C −0.03 [−0.06, −0.00]. With 200 hours it loses in all three (+0.09 to +0.27).
- **A correctly structured classical model beats learning.** Where it was tested (A and B), the fitted regime-aware model was cheaper than the learned model at every size: by 0.20 and 0.13 bps at 1,000 hours, and 0.10 and 0.06 at 5,000. It stays within about 0.01 bps of the true model.
- **The larger learned model did not help.** At 1,000 hours it was within 0.03 bps of the primary model, it was slightly worse at 5,000 hours, and it failed badly in two 200-hour runs.
- **Against the best simple rule,** every model-based strategy is cheaper, by 1.7–3.2 bps on average.
- **Negative control:** in D the learned model was slightly costlier than the classical model (+0.05 [+0.04, +0.06]), so there is no sign of spurious wins from planner artifacts.
- **Where the gain comes from in A:** the learned model gains mainly in quiet hours, where it trades less on a noise-only signal (+1.90 bps against the fitted classical model's +2.07; the true model gets +1.55). In active hours, the two are nearly level.
- **Tail cost:** the learned model's CVaR95 was similar to or below the true model's (for example 41.2 against 43.3 bps in A at 1,000 hours), because the true-model planner trades more aggressively on its forecasts. The objective is mean cost, so this is reported, not optimized.

**What to take from this:**
1. **Learning beats a hand-specified model that is wrong in ways that matter, but the margin is small.** With 1,000 training hours it recovers 27% (A) and 38% (C) of the classical model's shortfall, worth 0.04–0.07 bps, about $4–7 per $1M order. In B, 1,000 hours were not enough.
2. **Knowing the right structure beats learning it.** A classical model with the correct regime structure was better still. The learned model's value is that it does not need the structure to be known in advance; it still pays for that in data.
3. **Learning gains grow with data.** From 1,000 to 5,000 hours the learned model moved closer to the ceiling in A and B (in C it stayed about 0.08 bps short), while the misspecified classical model could not improve.
4. **These gaps are small relative to the gain from planning itself** (about 2–3 bps over the best simple rule). The bigger question for real markets remains whether real signals are predictive enough, which the planned calibration on real data measures.

## Calibration on real data: how predictive are public signals?

Stages 1–3 used an invented signal. The planner can only gain if real signals predict the next minutes' price moves. This calibration measures that on real data, with the same statistics computed on the simulator so that real markets can be placed in the Stage 1 headroom table. The analysis choices were fixed in [calibrate_crypto.py](calibrate_crypto.py) before any result was seen; one diagnostic, marked as such, was added afterwards. Full tables are in [results/calibration.md](results/calibration.md).

**Data:**
- Binance spot BTCUSDT and ETHUSDT one-minute bars from the public archive ([data.binance.vision](https://data.binance.vision)), November 2025 to October 2026: 525,600 minutes per market, with no gaps. Every file's checksum was verified.
- The raw data is downloaded by the script and not redistributed here.
- Fit period: November 2025 to June 2026. Evaluation period: July to October 2026.

**Signals known at the close of each minute:**
- *trade imbalance*: aggressive buy volume minus aggressive sell volume, over total volume;
- the last one-minute return;
- the last 30 minutes of both ("history").

Each is fitted by least squares on the fit period and scored out of sample. Intervals are 95% block-bootstrap intervals over days.

| | BTCUSDT | ETHUSDT | Simulator, base case | Simulator, weakest grid cell (R² 0.25%, half-life 3) |
|---|---|---|---|---|
| One-minute volatility (bps), fit / evaluation | 6.7 / 4.8 | 9.2 / 6.6 | 5.0 | 5.0 |
| Same-minute R²: the imbalance explaining its own minute's return | 16.9% [13.7, 19.6] | 10.3% [8.0, 12.6] | — | — |
| **Next-minute R² from the imbalance** | **+0.005%** [+0.001, +0.010] | **−0.004%** [−0.007, +0.000] | +0.49% | +0.11% |
| History R², 5 / 30 minutes ahead | −0.03% / −0.20% | −0.01% / −0.17% | +2.8% / +4.1% | +0.23% / +0.07% |
| Stage 1 planning headroom over the best simple rule | not estimable | not estimable | +2.87 bps | +0.28 bps |

**Diagnostic (added after the first results):** the negative values grow with the horizon because each fitted intercept carried the fit period's average drift (falling prices) into a rising evaluation period. Refitted without an intercept, every predictor scores about zero. The largest value is BTC's next-minute imbalance at +0.009% [+0.007, +0.013]; all other intervals lie within about ±0.26% and mostly cover zero.

**What to take from this:**
1. **The imbalance describes the present, not the future.** It explains 10–17% of the price move in its own minute, consistent with [Cont, Kukanov & Stoikov (2014)](https://arxiv.org/abs/1011.6402), but essentially nothing about the following minutes.
2. **Measured predictability is at least ten times weaker than the weakest Stage 1 setting** and about fifty times weaker than the base case. In the Stage 1 table, even the weakest setting left only +0.28 bps of planning headroom. With these signals, a planner has no measurable drift to exploit over a one-hour order, so Stages 1–3's gains would not appear.
3. **Volatility is in line with the simulator** (4.8–9.2 bps per minute against 5).
4. **This is a statement about these signals, not about markets in general.** It does not rule out predictability:
   - at higher frequency (seconds), where order-flow effects are known to decay fast; the predictive slope here halves within about one minute and then changes sign;
   - in full order-book data or other signals;
   - in the proprietary signals that firms such as HRT use.

## Stage 4 results: volatility forecasts for risk-aware execution on real prices

Prespecified in the [plan](PLAN.md#stage-4-prespecification) before any Stage 4 code was run. Full tables are in [results/stage4.md](results/stage4.md), with a post-hoc diagnostic in [results/stage4_diagnostic.md](results/stage4_diagnostic.md).

**Why volatility.** The calibration found no predictable price direction, but volatility is predictable. A risk-averse trader buys faster when the market is turbulent and more slowly when it is calm, so the schedule depends on volatility forecasts.

**Setup:**
- *Orders:* one-hour buy orders on real Binance BTCUSDT and ETHUSDT prices, January to October 2026 (7,296 test hours per market). Prices are replayed unchanged, with the assumed impact cost of Stages 1–3.
- *Objective:* expected cost plus a risk penalty. The risk-adjusted cost C counts the impact cost plus λ × the price risk actually carried.
- *Planner:* re-plans every minute from forecasts of each remaining minute's volatility.
- *Risk appetite (primary):* half the order is bought in 15 minutes at typical volatility.
- *Forecasters:*
  - classical models fitted on January 2023 to June 2025;
  - a learned model (5,781 parameters, 5 seeds) trained on 2023–2024, with early stopping on the first half of 2025;
  - the best classical model chosen on July–December 2025.

**Gate V (validation hours): passed.** Perfect knowledge of each hour's volatility would cut the risk-adjusted cost by 14.9% (BTC) and 20.3% (ETH) relative to assuming constant volatility. The seasonal HAR was the best classical model in both markets.

**Test results** (risk-adjusted cost C in bps, lower is better):

| Strategy | BTCUSDT | ETHUSDT |
|---|---:|---:|
| TWAP (ignores risk) | 2.78 | 3.06 |
| Constant-volatility model + planner | 1.93 | 2.08 |
| Seasonal EWMA model + planner | 1.67 | 1.77 |
| **Seasonal HAR model + planner** (best classical) | **1.67** | **1.76** |
| Learned model + planner (average of 5 seeds) | 1.79 | 1.88 |
| Hour-volatility oracle + planner (not achievable) | 1.59 | 1.65 |

**Hypotheses:**

| | BTCUSDT [95% CI] | ETHUSDT [95% CI] | Verdict |
|---|---|---|---|
| **V2 (primary): learned − HAR, cost** | +0.12 [+0.11, +0.14] | +0.12 [+0.10, +0.14] | **Not supported**: the learned model is costlier |
| V1: learned − HAR, forecast loss (QLIKE) | +0.77 [+0.73, +0.80] | +0.37 [+0.33, +0.40] | Not supported |
| V3: HAR − constant volatility, cost | −0.27 [−0.34, −0.20] | −0.32 [−0.40, −0.23] | **Supported**: volatility forecasts have decision value |
| V4: HAR + classical extras + learned surprise, vs without the surprise (QLIKE) | −0.0019 [−0.0037, −0.0002] | −0.0024 [−0.0038, −0.0011] | Supported, but tiny (about 0.7% of the loss) |

The learned model still beats constant volatility (−0.14 and −0.20 bps) and TWAP. At the faster secondary urgency (5 minutes) it loses to HAR by 0.40–0.43 bps. The 30-minute urgency turned out to be uninformative: TWAP already buys half the order in 30 minutes, so that setting means no risk aversion and every strategy equals TWAP.

**Diagnostic (added after the test results).** The five learned seeds differ a lot:
- Two seeds roughly **tie HAR**, on validation and test, in both markets (for example BTC test C 1.666 and 1.670 against HAR's 1.668).
- One seed's training **diverged** in both markets: its variance forecasts were far too high, about 250 times for BTC.
- The other two seeds in each market were worse than HAR. Three of those four forecast volatility too high, by about 1.6–3.5 times, which makes the planner rush and pay extra impact.

The training-period early-stopping score had already ranked the two good seeds best and flagged the diverged one (holdout loss 13.0 and 90.6, against 2.2–2.3 for BTC and 2.7–2.9 for ETH). Choosing seeds by that score would have roughly *tied* HAR, not beaten it. This was not prespecified, so it is a lesson rather than a result.

**What to take from this:**
1. **On real prices, volatility forecasting pays.** The seasonal HAR cut the risk-adjusted cost by 14–15% against constant volatility, about three quarters of what perfect hourly knowledge would give. This is the first real-data result in this experiment where a forecast clearly improves a decision.
2. **The learned world model did not beat the classical benchmark.** Averaged over seeds it was 0.12 bps (about 7%) costlier than HAR in both markets. At its best it matched HAR. Training it reliably was the main obstacle.
3. **Its surprise carries a sliver of extra information.** Adding the learned model's surprise to HAR improved the forecast slightly in both markets. This is consistent in direction with Lambda's report, but far too small to change decisions.
4. **The pattern matches Stage 3.** A simple classical model with the right structure (here: long memory plus a time-of-day profile) is hard to beat. A learned model's flexibility has to pay for its data and training costs.

## Stage 4b results: a more reliable learned model, re-tested on fresh data

Prespecified in the [plan](PLAN.md#stage-4b-prespecification) before any Stage 4b code was run. Full tables are in [results/stage4b.md](results/stage4b.md).

**Why.** Stage 4's diagnostic pointed to unreliable training. Because that diagnostic used Stage 4's test period, the fixes are tested on **fresh data**:
- *Primary:* three markets not used before (SOLUSDT, XRPUSDT, BNBUSDT), January to October 2026.
- *Secondary:* BTCUSDT and ETHUSDT, 1–28 November 2026.

**Recipe changes** (fixed in advance; training-period data only):
1. gradient clipping;
2. 6 seeds per market, averaging the 3 with the best early-stopping loss;
3. one multiplicative level calibration fitted on the early-stopping period.

Everything else (planner, costs, classical models, urgency) is unchanged from Stage 4. Gate V passed in all three new markets (oracle 9.5–35.9% better than constant volatility on validation), and the seasonal HAR was again the best classical model.

**Test results** (risk-adjusted cost C in bps, urgency 15 minutes, lower is better):

| Market | Constant volatility | Seasonal HAR | **Learned v2** | All-seed ablation | Oracle | Learned v2 − HAR [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| SOLUSDT | 1.351 | 1.237 | **1.224** | 1.225 | 1.183 | −0.013 [−0.019, −0.009] |
| XRPUSDT | 1.928 | 1.615 | **1.603** | 1.602 | 1.537 | −0.012 [−0.016, −0.008] |
| BNBUSDT | 1.602 | 1.434 | **1.425** | 1.422 | 1.370 | −0.009 [−0.014, −0.005] |
| BTCUSDT, November | 2.716 | 2.164 | **2.135** | 2.138 | 2.064 | −0.029 [−0.042, −0.017] |
| ETHUSDT, November | 2.649 | 2.166 | **2.124** | 2.127 | 2.040 | −0.042 [−0.063, −0.024] |

**Hypotheses:**
- **R1 (primary): learned v2 − HAR, pooled over the three new markets (21,888 test hours): −0.0115 bps [−0.0161, −0.0077]. Supported**: the learned model is cheaper.
- **R2 (equivalence):** the 90% interval [−0.0151, −0.0082] lies within ±2% of HAR's cost (±0.029 bps). So the learned model is *both* reliably better *and* practically equivalent: the gain is about 0.8% of the cost, roughly $1 per $1M order.
- **R3:** better in every new market separately. In BTCUSDT and ETHUSDT in November 2026 it was better by −0.035 bps [−0.051, −0.022]; that test is underpowered by design but points the same way.
- **R4 (reliability):**
  - **no seed diverged** (0 of 30, against 2 of 10 in Stage 4);
  - selecting the best 3 seeds and calibrating the level did **not** help over a plain average of all 6: +0.0009 bps [+0.0002, +0.0019] on the new markets, −0.003 in November;
  - the level calibration factors were close to 1 (0.97–1.03).

The learned model was also cheaper than HAR at the faster 5-minute urgency in all three new markets, and its forecast loss (QLIKE) was lower in XRP and BNB.

**What to take from this:**
1. **With stable training, the learned world model beats HAR consistently, but by very little.** The win holds in all five market tests; its size is under 1% of the cost on the new markets (about 1.6% in November).
2. **The fix that mattered was stability, not seed picking.** With clipping, no seed diverged, and a plain average of all seeds did as well as the selected, calibrated ensemble. That supports Stage 4's diagnosis: the earlier shortfall came from training failures, not from a weaker model class.
3. **Caveats:**
   - This is one pre-registered retry after one failure, on a recipe shaped by that failure.
   - The primary test avoids the markets that motivated the recipe, but the gain is small relative to how much the result can vary with design choices.
   - Real impact is still assumed rather than measured.

## Stage 4c results: do order-book inputs help?

Prespecified in the [plan](PLAN.md#stage-4c-prespecification) before any Stage 4c code was run. Full tables are in [results/stage4c.md](results/stage4c.md); post-hoc checks are in [results/stage4c_posthoc.md](results/stage4c_posthoc.md).

**Why.** In Stages 4 and 4b the learned model saw the same information as the classical models (prices, volume, trade imbalance). A learned model should have more of an edge with richer inputs that are awkward to put into a hand-specified model. Binance's spot archive has no order-book data, but its futures archive has order-book depth snapshots about every 30 seconds.

**Setup:**
- **Fresh markets:** DOGEUSDT, ADAUSDT and LINKUSDT perpetual futures, none used before; test January to October 2026.
- **Book features per minute:** log depth and depth imbalance within ±1% and ±5% of the mid-price, and the 5-minute change in ±1% depth.
- **Models:** the learned model with and without book inputs, both trained with Stage 4b's recipe. HAR-X is the seasonal HAR plus the 60-minute means of ±1% depth and imbalance.
- **Unchanged:** the planner, costs, urgency and everything else from Stage 4b.
- **Archive gaps:** six days are missing from the public archive. They count as missing book data, so their hours are excluded for every strategy.

Gate V passed in all three markets (oracle 30.7–38.9% better than constant volatility on validation). The seasonal EWMA was the best classical model in each.

**Test results** (risk-adjusted cost C in bps, urgency 15 minutes, lower is better):

| Market | Seasonal EWMA (best classical) | Seasonal HAR | HAR-X (with book) | Learned without book | Learned with book | Oracle | With − without book [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---|
| DOGEUSDT | 1.4345 | 1.4422 | 1.4437 | **1.4233** | 1.4259 | 1.3621 | +0.0026 [−0.0005, +0.0051] |
| ADAUSDT | 1.7401 | 1.7510 | 1.7533 | **1.7346** | 1.7601 | 1.6681 | +0.0255 [+0.0206, +0.0314] |
| LINKUSDT | 1.3759 | 1.3842 | 1.3845 | **1.3637** | 1.3703 | 1.3131 | +0.0065 [+0.0042, +0.0088] |

**Hypotheses** (pooled over the three markets, 21,708 test hours):
- **B1 (primary): learned with book − learned without book = +0.0115 bps [+0.0093, +0.0138]. Not supported:** the book inputs made the learned model slightly *worse*. The difference is within ±2% of the cost, so the two are practically equivalent.
- **B2:** learned with book − seasonal EWMA = +0.0019 bps [−0.0040, +0.0095]. Not supported; practically equivalent.
- **B3:** HAR-X − HAR = +0.0014 bps [+0.0007, +0.0021]. Not supported: book data did not help the classical model either.
- **B4:** (with book − without book) − (HAR-X − HAR) = +0.0102 bps [+0.0083, +0.0121]. Not supported.

The book inputs also made the learned model's forecasts worse (higher QLIKE) and its costs higher at the 5-minute urgency, in every market.

**Post-hoc checks** (added after seeing the results; not prespecified):
1. **Without book inputs, the learned model beat the seasonal EWMA**: −0.0096 bps [−0.0162, −0.0013] pooled. Per market: DOGE −0.011, ADA −0.006, LINK −0.012; only LINK's interval excludes zero on its own. This repeats Stage 4b's narrow win on fresh markets.
2. **The depth inputs drifted.** These markets' order books deepened over time. By 2026, standardized log depth was 2.2–3.9 standard deviations above its fitting-period mean in DOGE and ADA, and about 0.5 in LINK. These are shifts in the mean, not evidence that the inputs left the training range. ADA drifted most and was hurt most, but DOGE also drifted strongly and was hurt little, so whether drift caused the loss is untested.

**What to take from this:**
1. **Order-book depth, as specified here, did not help either kind of model.** This is a negative result for the idea that richer inputs give the learned model an edge on this task.
2. **Not tested:** depth features made stationary (for example, depth relative to its trailing average) or finer time scales. Any retry must use fresh data, because this result now motivates it.
3. **The stable learned model again edged the best classical model** when given the standard inputs (post hoc, about 0.7% of the cost).

## Stage 5a results: is a "buy now or wait" choice worth modeling?

Prespecified in the [plan](PLAN.md#stage-5-prespecification) before any Stage 5 code was written. Full tables are in [results/stage5a.md](results/stage5a.md); the exploratory map is in [results/stage5a_map.md](results/stage5a_map.md).

**Why.** In Stages 1–4c our trades never moved the price, so only the market forecast could be learned. Stage 5 asks whether a model of how our own trades move the price (an action-conditioned world model) is worth having. Before training anything, Stage 5a checks whether there is a decision worth modeling: even a planner given the true impact law must beat simple execution by a material margin.

**Setup:**
- **Market:** real BTCUSDT and ETHUSDT one-minute prices and volumes, replayed; 8,832 validation hours (July to December 2025).
- **Our impact (simulated, known):** our purchases push the price up, and the push decays. In the main world S, impact is larger when liquidity is poor (a square-root-law factor from the last 15 minutes' volatility and volume). Half of each push recovers with a 2-minute half-life, half with a 30-minute half-life. The control world C has linear impact, one 5-minute recovery and constant liquidity.
- **The choice:** buy one unit within an hour in twelve 5-minute blocks. At each block, buy an equal share of what remains *now*, or *wait* 5 minutes. The last block completes the order, so every strategy finishes the same order by the same deadline.
- **Strategies:**
  - TWAP;
  - the best fixed now/wait schedule;
  - a planner given the true law, which forecasts future liquidity;
  - the same planner with a fitted liquidity-recovery rule (Obizhaeva–Wang: linear impact, one exponential recovery, constant liquidity), fitted to 3,000 randomized execution hours per market;
  - the hindsight optimum, which knows future liquidity (not achievable).

**Results in world S** (impact cost attributable to our trading, bps per order, lower is better; 95% intervals):

| Strategy | Impact cost | Difference vs TWAP |
|---|---:|---|
| TWAP (always now) | 6.940 | — |
| Best fixed schedule | 6.827 | −0.113 |
| Fitted liquidity-recovery rule + planner | 6.830 | −0.110 [−0.116, −0.104] |
| **True-law planner** | **6.811** | −0.129 [−0.137, −0.121] |
| Hindsight optimum (not achievable) | 6.436 | −0.504 [−0.520, −0.489] |

**Gate S: not passed, on both criteria.**
- vs TWAP, the true-law planner was 1.9% cheaper; the prespecified minimum was 5%.
- vs the fitted rule, it was 0.3% cheaper (−0.019 bps [−0.024, −0.014]); the minimum was 3%.

As prespecified, Stage 5 stops here. No learned impact model was trained (Stage 5b not run).

**When the cheaper choice flips:**
- **Early in the hour** (blocks 1–4), the true-law planner almost never waits: waiting forces expensive catch-up later, by about 0.1 bps in expectation.
- **In the middle and late blocks**, it waits 19–49% of the time, more often when trading is currently costly. In the middle blocks, it waited in 19% of the most liquid fifth of decisions and 49% of the least liquid fifth.
- **Each choice is worth little:** the expected cost difference between now and wait averaged 0.058 bps per decision.

**What choosing correctly is worth:**
- **Most of the gain is the schedule's shape, not reacting to the market.** A fixed schedule that pauses in three late blocks gets 0.113 of the 0.129 bps. Reacting to current liquidity adds 0.017 bps [0.011, 0.022].
- **A simple fitted rule gets nearly all of it.** The Obizhaeva–Wang rule ignores liquidity and has the wrong recovery shape, yet it comes within 0.019 bps of the true-law planner.
- **The larger value is in forecasting liquidity.** Knowing future liquidity in hindsight would be worth 0.504 bps (7.3%), about four times what the true-law planner achieves.

**Control world C:** the planner matched the exact optimum, found by enumerating all 2,048 schedules (gap below 10⁻¹⁴ bps). The fitted rule, which has the correct form there, matched it too. All gained 1.6% over TWAP from the schedule's shape alone.

**Exploratory map** (not part of the gate): the true-law planner's gains across nine worlds, varying how strongly impact depends on liquidity (α) and how fast it recovers. The gate's two thresholds were met together in 0 of the 9 worlds. Slower recovery made the schedule matter more against TWAP: with a single 30-minute recovery the true-law planner was 5.0–5.9% cheaper. But the fitted rule stayed within 0.5% of the true-law planner in every world. Stronger dependence on liquidity added 0.5–0.9 percentage points to the true-law planner's gain but widened the hindsight gap far more (to 13% with a single 30-minute recovery and α = 1), value that no forecast-based strategy captured.

| Recovery | Liquidity exponent α | TWAP cost | Gain vs TWAP | Gain vs fitted rule | Share waiting |
|---|---:|---:|---:|---:|---:|
| single 5 min | 0 | 5.00 | 1.6% | 0.0% | 18% |
| single 5 min | 0.5 | 5.79 | 1.8% | 0.1% | 17% |
| single 5 min | 1 | 6.94 | 2.1% | 0.2% | 19% |
| two-timescale 2/30 min | 0 | 5.00 | 1.4% | 0.2% | 18% |
| two-timescale 2/30 min | 0.5 | 5.79 | 1.6% | 0.2% | 24% |
| two-timescale 2/30 min | 1 | 6.94 | 1.9% | 0.3% | 26% |
| single 30 min | 0 | 5.00 | 5.0% | 0.2% | 36% |
| single 30 min | 0.5 | 5.79 | 5.3% | 0.1% | 40% |
| single 30 min | 1 | 6.94 | 5.9% | 0.5% | 44% |

**Deviation (bug fix):** in the first gate run, one log hour per market had an undefined liquidity factor: 15 minutes of zero volume and zero price change gave 0 divided by 0. In BTCUSDT that hour was among the sampled logs, so the fitted rule's strength was undefined. The fix excludes such hours from the logs, and a test was added. The rerun used the same validation hours and reproduced the TWAP comparison exactly; the fitted-rule comparison went from a meaningless 39% to 0.3%. Both runs fail the gate.

**What to take from this:**
1. **Under this impact model, the "now or wait" choice is not worth a learned model.** Even perfect knowledge of the impact law beats TWAP by under 2%, and a two-parameter fitted rule gets nearly all of that.
2. **The value that exists is in predicting liquidity.** That is a market forecast, the kind of problem where Stages 4–4c found well-built classical models hard to beat, rather than a model of our own impact.
3. **Caveats:**
   - Impact is simulated, from one family of laws with parameters we chose; the map varies them.
   - The planner is risk-neutral. Waiting raised the tail of the full shortfall (95% CVaR 90.4 bps against 85.6 for TWAP).
   - Decisions are 5-minute blocks with equal shares, in two markets.

## Limitations

- **Parameters:** illustrative and uncalibrated. Headroom depends strongly on signal strength and persistence.
- **Costs:** stylized. Constant half-spread, linear temporary impact, no permanent impact, order book, fees or latency; single asset, buying only.
- **Objective:** risk-neutral (mean cost only, no risk aversion).
- **Planner:** plans on the expected drift path (certainty equivalence). Under a binding constraint this is not proven optimal.
- **Statistics:** confidence intervals use a normal approximation over independent episodes. Stage 1 uses one validation seed. In Stage 2, intervals for run-averaged costs exclude run-to-run variation, which is shown separately over only five runs.
- **Learned model:** one small architecture with no hyperparameter search. Its settings were chosen in development runs on separate seeds (training 1000, evaluation 304). It gives point forecasts only, so the plan's likelihood-based forecast scores and interval calibration are not reported.
- **Comparison design:** in Stage 2 the classical model has exactly the simulator's form, which favors it by construction. In Stage 3 the scenarios are our own choice of violations; other violations could favor learning more or less.
- **Stage 3 scenarios:** regimes reset every hour, and strategies get no data from earlier hours, which makes regime detection harder than with persistent regimes. B and C ran at their prespecified severe settings because the prespecified settings did not leave enough headroom (Gate C1). Forecast metrics use the first 5,000 of the 20,000 test hours.
- **Stage 3 test-seed use:** an aborted launch ran for a few seconds before the reported run and produced no results.
- **Test seed use:** before the reported run, a code check ran on 500 test hours with deliberately undertrained models, and an aborted first launch computed only the TWAP and true-model test costs. No setting was changed afterwards.
- **Calibration:** two markets on one venue, one year, one-minute bars, two public signals and linear predictors. The spread is not measured: in this cost model every strategy buys the same total quantity, so the spread is the same for all and does not affect headroom. Market impact cannot be measured from public data.
- **Stage 4:** real prices are replayed as if our trades did not move them, and impact is assumed. The test covers two markets on one venue over ten months. There is one learned architecture with no tuning, and its training was unstable across seeds. The hour-volatility oracle is a reference, not a strict ceiling for minute-level forecasts. The cost uses realized squared moves as the risk measure.
- **Stage 4c:** one venue and three markets. Depth snapshots arrive about every 30 seconds and are used at one-minute resolution. The prespecified depth-level features are non-stationary. Six days missing from the archive are excluded.
- **Stage 5a:** our impact is simulated by one family of laws with parameters we chose (the exploratory map varies them). Decisions are 5-minute blocks with equal shares; the planner is risk-neutral; two markets.
- **Scope:** Stages 1–3 are synthetic, the calibration is descriptive, Stages 4–4c are offline replays, and Stage 5a adds simulated impact to a replay. None of them is evidence about live trading.

## Next step

The execution testbed now gives a consistent answer across simulation and real data:
- planning on forecasts pays when the target is predictable: drift in simulation, volatility on real prices;
- the free price signals tested do not predict direction;
- a well-structured classical model is hard to beat. The learned world model lost when its training was unstable (Stage 4), and won only narrowly once training was stable (Stages 4b and 4c);
- richer inputs did not change that: order-book depth helped neither the learned nor the classical model (Stage 4c);
- when our own trades move the price (simulated, Stage 5a), choosing when to trade was worth little even with the true impact law, and a simple fitted rule got most of it. The larger value would come from forecasting liquidity.

Stage 5 stopped at its go/no-go test, as prespecified, so no learned impact model was trained. A real-market check remains possible (Stage 5c in the [research plan](PLAN.md)): collect executable quotes and trades on fresh dates and test "take now or wait" for small aggressive orders against a simple spread-and-depth rule. That would cover spread and queue effects this simulator does not contain.
