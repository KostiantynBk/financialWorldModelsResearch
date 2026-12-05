# Learned allocation — private, synthetic-only implementation

A small neural actor learns **how to allocate** a $10,000 cash budget across a
long-only stock/cash book directly (no menu of formulas, no prescribed
holdings, no momentum/winner labels, no asset identity). A separate learned
**world model** of joint (pre-fill gap, post-fill body) shocks supplies short
simulated continuations. Two arms are trained with identical budgets:

* **R** — recorded continuations only;
* **I** — the same, except a fraction of rows has its continuation replaced by
  world-model simulations anchored at the real training state.

> **Status: synthetic only.** Inputs are generated arrays and accounting
> fixtures. The code does **not** support missing quotes, dividends, splits,
> mergers, delistings, index-membership changes or a fill calendar. It is
> **not** capable of a real-data pilot. Any real use needs a co-frozen
> schema/data protocol first (file input is disabled: `read_panel` refuses before opening any path; no label, hash or flag unlocks it).
> Private: do not publish, push or share outputs.

## Layout

```
src/learned_allocation/
  simplex.py           sparsemax: closed-simplex projection (exact 0 / 1 reachable)
  ledger.py            exact differentiable self-financing ledger (sleeve convention)
  ledger_reference.py  independent exact-rational (Fraction) fill solver for tests
  features.py          causal windows + raw lag features + symmetric cross-section context
  actor.py             shared per-stock actor -> [keep, cash, stock_1..N] on the simplex
  world_model.py       causal shock model, per-name-centered joint innovation bank, branches
  synthetic.py         invented markets (drift / planted signal / vol regimes)
  rollout.py           policy rollout through the ledger over exogenous shocks
  train.py             matched R / I trainer (pathwise dollar-P&L gradient, no critic)
  evaluate.py          frozen sequential evaluator + cash / EW buy-hold / EW rebalanced
  adapter.py           checkpoint save/load + FrozenPolicy(context) for the external evaluator
  reader.py            file input disabled (refuses before touching the path); in-memory structural checks
  run_synthetic.py     CLI smoke: world-model schedule, R and I training, evaluation, report.json
tests/                 unit + synthetic verification (pytest)
```

`evaluation/` (if present) belongs to the independent evaluator session and is
not part of this package.

## Timeline and accounting (one step k)

1. **Observe**: completed sessions through `close[k-1]` only — window
   `X[k-L:k]` of log `gap = log(open/close_prev)` and `body = log(close/open)`
   — plus the policy's own book (cash, stock dollars) marked at `close[k-1]`.
2. **Gap**: stock dollars × `exp(gap[k])`; cash earns zero interest.
3. **Fill at `open[k]`** (sleeve convention, agreed with the independent
   evaluator): action `a = [κ, a_cash, a_1..a_N]` on the closed simplex.
   κ of every position and of cash is kept in kind. The rest is reallocated:
   `D_i = κ·H_i + a_i·y`, `cash' = κ·C + a_cash·y`, where `y` solves
   `(1-κ)·y + c·Σ|D_i − H_i| = (1-κ)·V`, `c = 0.001` per side on the actual
   net dollars traded. The sign pattern comes from a no-grad contraction
   fixed-point iteration. The closed form
   `y = (1-κ)(V + cΣ s_i H_i) / ((1-κ) + cΣ s_i a_i)` then carries autograd.
   This is exact, with no pre-fee approximation. **κ = 1 is a true HOLD: no
   trade and no fee after any gap (bitwise).**
   In the evaluator's notation, `w = (a_cash, a_1..a_N)/(1-κ)` and `Y = (1-κ)·y`.
4. **Body**: stock dollars × `exp(body[k])`; mark at `close[k]`.

There is no impact, spread, borrowing, shorting, interest or terminal
liquidation (the final value is the close mark). Prices are exogenous arrays,
and no action changes them.

## Actor

* Per-stock input: raw lagged gap/body log returns (L=5 sessions, fixed scale
  50), own weight at the last close, and the market context. The context is the
  cross-sectional mean and population std of the same lags, plus the cash
  weight.
* Shared per-stock MLP → stock logit. Pooled mean embedding + context →
  (keep, cash) logits. Sparsemax over the N+2 logits.
* The actor is permutation-equivariant, its parameter count does not depend on
  N, and it has no identity embedding. Heads start near zero, so the initial
  allocation is near-uniform over [keep, cash, stocks] (nothing prescribed).
* Gradients reach later actions through the book state (the policy's own
  holdings are fed back as inputs).

## World model

* A shared per-stock net (same causal inputs, no book) predicts the mean and
  log-scale of the next gap and body. It is fitted by Gaussian NLL **only on
  outcome sessions `< cutoff`**; the array is sliced to `X[:cutoff]` before
  use.
* Innovation bank: standardized residuals on the fit sessions, **centered per
  name and per component**.
* Sampling draws one bank session per step and uses its **entire
  cross-section of (gap, body) jointly**. Simulated shock =
  `mean_shrink·μ + σ·z`.
* Expanding schedule of snapshots (`cutoffs`). An anchor at decision step k
  uses the latest snapshot with `cutoff ≤ k`, so nothing is fitted on or after
  the anchor's outcomes. Anchors before the first cutoff stay recorded.

## Matched training (R vs I)

* Same seed, so the same initial parameters (hash-checked); same Adam and
  hyper-parameters. The anchor sequence comes from a generator used for
  nothing else (hash-checked equal). Batch, updates, horizon H=2, warm-up W=5
  and actor calls are all equal.
* Each row starts at a real training anchor k. The book comes from a no-grad
  W-step warm-up of the current policy from $10k cash. A differentiable
  H-step rollout follows, and the loss is −mean dollar P&L / 10,000.
* Arm I: a separate generator picks rows with probability
  `imagined_fraction` and draws bank sessions. Steps `≥ imagine_from_step`
  (default 1) are simulated, so the first step is recorded and shared.
  `imagined_fraction = 0` reproduces R bitwise.
* Training slices `X[:train_end]`. World-model snapshots with
  `cutoff > train_end` are rejected.
* Budgets are matched in updates, rows, rollout steps and actor calls, **not
  in wall-clock**: arm I also pays for fitting the world model.
* Accounting in `report.json`: `arms.*.budget.scheduled_imagined_rows` (rows
  the mask selected) vs `imagined_rows` (rows actually replaced). Anchors
  earlier than the first snapshot cutoff stay recorded, so actual < scheduled.
  Matching `*_imagined_steps` fields are included. Timing is recorded separately:
  `world_model.fit_optimizer_steps` / `fit_seconds`, and
  `arms.*.actor_optimizer_steps` / `optimizer_seconds` /
  `imagination_seconds`. The final logged training P&L is the short
  H=2 training-window objective, **not** the held-out evaluation result.

## Evaluation

`evaluate.py` runs a frozen policy (no grad, parameter hash checked before and
after) sequentially on a held-out synthetic tape from $10k cash. It generates
no branches and does no learning; it does not import the world model or the
trainer (tested in a subprocess). It reports ending dollars, net P&L, fees,
turnover, max drawdown, mean exposure, fractions of steps at exactly 0% or
100% stock and of KEEP-only steps, and mean names held. Benchmarks (cash, EW
buy-and-hold, EW daily rebalanced) go through the same ledger.

## Commands

From `experiments/learned-allocation/` (Git Bash):

```bash
# tests (no cache / bytecode written into the repo)
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider -q tests

# synthetic smoke; write outputs OUTSIDE the repo
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m learned_allocation.run_synthetic \
    --scenario planted_signal --market-seed 1 --out <dir outside repo>
```

Scenarios: `noise`, `drift_up`, `drift_down`, `planted_signal`, and
`volatility_regimes`. Outputs are `report.json` (configs, budgets, hashes of
the synthetic data, snapshots, parameters and sources, plus metrics) and the
checkpoints `actor_R.pt` / `actor_I.pt`.

## Limitations (read before interpreting anything)

* **Synthetic only.** Results on invented markets say nothing about real
  stocks or about the value of world models in general. Planted signals are
  deliberately easy positive controls.
* Not real-data capable: complete rectangular panels only, with no corporate
  actions, dividends, missing quotes, delistings, universe changes or
  calendar. File input is disabled outright in this release; `validate_panel` checks structure only and is not a provenance check.
* Warm-up books are only W=5 steps old, so long-held, drifted books are
  under-represented in training states.
* Sparsemax gradients are zero for rows sitting at a single-coordinate vertex
  (for example exactly 100% cash). Such rows stop contributing until other
  rows move the shared parameters.
* The H=2 pathwise objective is myopic. Mean dollar P&L has no risk penalty,
  so the learner may concentrate (no cap is imposed, by design).
* The world model's innovation bank uses in-sample residuals of each snapshot.
  It assumes a fixed universe of N names, and its μ head may fit noise
  (`--mean-shrink` is available but not tuned).
* Budgets are matched in operations, not wall-clock. Seeds, markets and
  horizons are small. Single-seed differences between R and I are not
  evidence.
