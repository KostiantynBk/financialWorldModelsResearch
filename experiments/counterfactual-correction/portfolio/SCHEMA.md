# Test B — implementation, output and scoring schema (frozen before official RNG)

Protocol: [`../PROTOCOL.md`](../PROTOCOL.md), section B only (sanitized release copy; the completed run checked the
frozen original, SHA256 `6423e48c7d53a6dad62071a712f85457564f841cbc560a87bcbcbf10b555112c`).
Synthetic, CPU-only, float64, arithmetic USD. No real prices, no prior artifacts, no grid search.

## Stages (separate processes; each refuses to run twice)
Release change: every stage takes an explicit `--run-dir DIR`; all paths below are relative to it. Default is
portable fixture mode (invented seeds 101/102/103/104; 6 fit and 4 calibration episodes, 3 evaluation groups, 50
bootstrap draws). The seeds/sizes in the table are those of the completed run; stages refuse them unless
`--archival-official-rerun` and `--protocol FILE` matching the frozen digest are supplied.

| Stage | Command (cwd `portfolio/`) | Writes |
|---|---|---|
| 0 | `PYTHONPATH=src python -m tb.stage0_receipt --run-dir DIR` | runs pytest; `receipts/source_receipt.json` (source/test/schema hashes, config, env) |
| 1 | `PYTHONPATH=src python -m tb.stage1_fit --run-dir DIR` | fit seed 47201 (192 ep: 96 P, 96 F), calibration seed 47202 (128 ep: 64 P, 64 F); `outputs/fit/*.npy`, `outputs/cal/*.npy`, `receipts/fit_freeze.json` (ridge + beta + hashes) |
| 2 | `PYTHONPATH=src python -m tb.stage2_eval --run-dir DIR` | writes `receipts/eval_started.json` BEFORE eval RNG; 256 groups seed 47203, both forks; `outputs/eval/*.npy`, `receipts/eval_receipt.json` |
| 3 | `PYTHONPATH=src python -m tb.stage3_score --run-dir DIR` | independent replay checks, bootstrap 47204 (5000×256); `results/summary.json`, `results/group_rows.csv`, `receipts/score_receipt.json` |

Every stage verifies the protocol hash (when supplied; mandatory in archival-official mode), the run mode/seeds/sizes
recorded in the stage-0 receipt, and that all source files match the stage-0 receipt;
stage 2 requires the fit freeze to reference the source receipt; stage 3 re-hashes every eval array.

## Implementation choices fixed here (not outcome-dependent)
- Uniform draws use `Generator.uniform(low, high, size)`; draw order gap, hdraw, keep, zc, zi exactly as protocol.
- Calibration: first 64 episodes P law, last 64 F law (same layout as fit).
- Ridge: features centered by fit mean and scaled by fit population SD (ddof 0); intercept = mean target,
  unpenalized (exactly equivalent to an unpenalized intercept); minimize SSE + 20·||beta_std||².
- All features, targets, errors and RMSE use returns recovered from prices: g[t]=O[t]/C[t−1]−1 (C[−1]=100),
  b[t]=C[t]/O[t]−1. Hidden arrays are saved for audit only.
- e[t−1]=b[t−1]−mu[t−1] with mu the frozen base forecast; ON=mu+e_prev, CAL=mu+beta·e_prev.
- Allocator: exact KKT/budget-multiplier solution (piecewise-linear, no iteration). Feasibility enforced
  (if float sum exceeds 1 by ≤1e−12 the vector is rescaled). HOLD iff max|w−w0| ≤ 1e−12.
- Ledger: exact breakpoint solution of Y + 0.001·Σ|w_iY−H_i| = V; tiny float cash ≥ −1e−9 tolerated and reported.
- CASH: never trades. EW: post-fee target 1/5 each at open t=8, exact HOLD thereafter; pays its own fee.

## Saved arrays (`outputs/eval/`, one `.npy` each; `G=256`, `D=64` decisions t=8..71)
`prim_{gap,hdraw,keep,zc,zi}` [G,72,5]/[G,72]; per branch `X∈{P,F}`: `X_O`, `X_C`, `X_h_hidden`,
`X_b_true_hidden`, `X_mu_base`, `X_e_base`, `X_e_prev`, `X_forecast_{OFF,ON,CAL}` (all [G,72,5], NaN where undefined);
per branch and account `A∈{OFF,ON,CAL,CASH,EW}`: `X_A_{w0,target,shares_pre,shares_post,order_shares,traded_notional}` [G,D,5],
`X_A_{hold,max_abs_w_minus_w0,cash_pre,cash_post,nav_close_prev,nav_open_pre,Y,fee,nav_open_post,nav_close,conservation_residual}` [G,D].
Initial NAV is $10,000 (= `nav_close_prev[:,0]`). Terminal = `nav_close[:,-1]`. No final sale.
Fit/cal: `O`, `C`, hidden arrays, primitives, `persistent`, fit rows `X_rows`,`y_rows`; cal `mu_base`,`e_base`.
Every array has file and content SHA256 in its receipt.

## Metrics (per account; group is the uncertainty unit)
- terminal $, pnl $, fees $, traded_dollars, turnover = traded/$10,000, n_rotations (non-HOLD decisions).
- maxdd: max peak-to-trough fraction over marks [$10,000 at close 7, then open-pre, open-post, close for t=8..71]
  (primary, used in the gate); maxdd_close: close marks only. Mean and worst reported.
- exposure_close_mean: mean of stock value/NAV at close; exposure_target_mean: mean Σ target.
- forecast MSE per group over t=8..71 × 5 stocks vs observed b; RMSE pooled.
- changed targets: decisions with max|target_a−target_b| > 1e−8 (ON vs OFF, CAL vs OFF, ON vs CAL).

## Contrasts, bootstrap and gates
MIX = equal 50/50 mixture of P and F forks within each group. Bootstrap: one index matrix
`Generator(PCG64(47204)).integers(0,256,(5000,256))` for all statistics; lower90/upper90 = 5th/95th
percentile (numpy linear) of resampled group means. Primary: ON−OFF terminal $ in P and in F;
DiD = (ON−OFF)_P − (ON−OFF)_F; MIX ON−OFF and MIX ON−CAL.
- Persistent-only gate: lower90(P ON−OFF) > +$25 AND lower90(DiD) > 0.
- General pilot gate: lower90(MIX ON−OFF) > +$25 AND lower90(MIX ON−CAL) > +$25 AND
  mean MIX maxdd(ON) ≤ mean MIX maxdd(OFF) + 1 pp.
Both gates reported regardless of outcome; no real-stock inference.

## `results/summary.json` keys
`per_branch.{P,F}.{account}.{metric}.{mean,lower90,upper90[,worst]}`, `mixture.{account}.{metric}...`,
`contrasts.{P,F,MIX}.{ON-OFF,CAL-OFF,ON-CAL,OFF-EW,ON-EW,CAL-EW,OFF-CASH,ON-CASH,EW-CASH}.{metric}`,
`contrasts.DiD_P_minus_F_ON-OFF.terminal`, `forecast_rmse.{P,F}.{OFF,ON,CAL,ON-OFF,CAL-OFF,ON-CAL}`,
`changed_targets.{P,F}`, `gates`, `verification`, `definitions`.
`results/group_rows.csv`: one row per group; columns `{branch}.{account}.{metric}`, `{branch}.{arm}.forecast_mse`,
`{branch}.changed.*`, `{P,F,MIX}.diff.{a}-{b}.terminal`, `DiD.P-F.ON-OFF.terminal`; floats as Python repr.
