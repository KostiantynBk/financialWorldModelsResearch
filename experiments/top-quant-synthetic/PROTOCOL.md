# Synthetic rehearsal protocol (invented data only)

This rehearses the mechanics of study contract v2 and the navigator's binding clarifications on **invented data only**:
`ZZQ-*` companies, a fictitious calendar (year 9001+), simulated prices and events. It is not the frozen full
study, not a historical experiment and not evidence about any strategy. No market data, network, official
parameter, official score, account or entry was used.

*Release port.* This file is adapted from `experiments/top-quant-synthetic/PROTOCOL.md` at private source commit
`928cd049b67f2e830be00f97872aa78f55598e9a` (git blob `08a0bb481aa6b88a7e15f83f6988b34829979418`). The procedure, arms, conventions,
reductions, limitations and fail-closed rules are unchanged. Two things differ. References to the emitted
`results/` files are dropped, because those files are not released. The run observations have moved to
[RESULTS.md](RESULTS.md) in aggregate form, without per-decision examples, candidate tables or per-tape identities.

## 1. Study sequence (run by `rehearsal/study.py`)

1. **Development + validation tape only** (`seed_devval`). The development panel is materialized from a
   `PolicyContext` at the last development close, so training cannot see later sessions. Labels are purged: every
   20-session label window ends by the last development session. Feature scalers are fitted on development rows.
2. **Validation.** Each D and P configuration, plus the two B rules (EW-100, VT), runs through its own ledger on
   the validation span. **One criterion for all arms:** highest validation net log return within the common risk
   budget (annualized volatility ≤ 1.10× EW-100's, max drawdown ≤ EW-100's + 5 pp). Ties go to grid order (B: EW).
   If no D or P configuration is eligible, the study **stops before evaluation** (no tuning on evaluation).
3. **Freeze.** The manifest holds the code digest, the spec without the evaluation seed, assumptions, κ, grids,
   tuning budget used, the validation schedule, σ*, selections, P's mean validation equity, model-parameter
   digests, the development panel digest and the dev+val tape digest. `freeze_digest` is computed now.
4. **Reveal.** Only then is the evaluation continuation generated (separate `seed_eval`). The runner verifies that
   the dev+val prefix is byte-identical and records the evaluation tape digest *after* the freeze. A test shows
   the freeze digest and the first evaluation decision of every arm are identical across different evaluation seeds.
5. **Evaluation.** B, D, P and the controls run on one clock: a decision at the start close, fills exactly 20
   sessions apart, the last decision only if its holding period completes. Later sessions are carried without a
   sale. They enter only the full-window shadow proxy, never the research return.

A digest makes **local** replay verifiable (`--replay` and the same-seed test). It is not an independent timestamp.

## 2. Arms (identical inputs, menu, f̂, κ, tie rule and tuning budget)

| Arm | What it is |
|---|---|
| **B** | Frozen rule. EW-100, or VT: EW at the menu equity level (100/75/50) nearest min(1, σ*/σ̂₆₀), ties to the higher level. σ* = median trailing 60-session EW volatility over development. Selected on validation by the common criterion. Trades from its own drift. |
| **D** | Direct forecaster: ridge regressions of E[log(1+R₂₀)] and E[MDD₂₀] on shared candidate inputs. Three seeded 80% subsamples (11/22/33), averaged. |
| **P** | Path model: AR(1) market factor with EWMA variance, stock = β·market + scaled residual. Each simulated day draws a whole development date of standardized shocks (market + every stock), so co-movement is preserved. 3 seeds × 200 joint 21-step paths per decision, pooled. One bank per decision is shared by every candidate (digest in the trace). Cash, holdings and costs change with the action; the sampled market does not. |
| EW-100 | Reference for the risk budget. |
| C-ATTR | EW at P's announced equity fraction at each decision. P − C-ATTR measures relative positioning at matched announced equity. C-ATTR − EW-100 **mixes** cash timing with the average equity share. C-ATTR − C-FIXED (each net of its own ledger's fees) compares time-varying with constant equity and reflects timing only to the extent the actual average exposures match. The report shows the realized exposure and fee differences beside every pair. Timing skill is never credited automatically. |
| C-FIXED | EW at P's mean **validation** equity fraction (passive-exposure control, no evaluation hindsight). |

**Shared inputs (both learned arms):** the as-of snapshot (total returns over 252 sessions; 60-session volatility;
beta over up to 252 sessions to the as-of EW portfolio, with cross-sectional medians when fewer than 40/120
observations exist); per candidate, its weights, its 60-session pseudo-history at those weights, its equity
fraction and f̂; and shared dependence summaries (average correlation, EW volatility level and ratio). Each arm
observes its **own** holdings, so HOLD means different books in different arms.

**Menu M:** HOLD; {EW, IV, LB} × {100, 75, 50}% (LB drops the highest-beta quintile, at least one name); sector
trims of EW-100 (one sector at half weight, redistributed pro rata). No caps (placeholder). **U(a) = Ê[log(1+R₂₀)] −
0.10·Ê[MDD₂₀] + log(1 − f̂(a))**, where f̂ comes from the ledger's t-only projection. Ties: lower f̂, then menu
order. Labels and path evaluations are **gross**; fees enter only through log(1 − f̂) and the ledger.

**Menu and waiting.** From the all-cash start, HOLD keeps the book in cash, so a learned arm may wait. Once
invested, the menu offers HOLD and 50/75/100% equity but **no voluntary sell-all action**. A symmetric, costed
sell-to-cash action would have to be specified and versioned separately, before any real outcomes.

## 3. Common riskless-cash target and the cash guard

A candidate with every weight exactly zero, such as HOLD from the all-cash start, gets the analytical target
Ê[log(1+R₂₀)] = 0 and Ê[MDD₂₀] = 0 in **both** learned arms. This target is valid only at zero cash remuneration.
It was added after the navigator's audit of the first rehearsal revision (`73e622d`). There, D's unconstrained ridge
extrapolated outside its 50–100% equity training levels and gave staying in cash a small negative score, while P
scored it at exactly zero. The trace keeps each model's raw extrapolation (`model_elog`, `model_emdd`). f̂ is not
touched, so a sale to cash from a held book keeps its real projected fee. A regression test shows that changing D's
intercept moves equity candidates and a nonzero-holdings HOLD, but not the all-cash payoff.

**Guard (`935bf9f`).** Residual cash is valued at zero for every candidate, not only all-cash ones (path evaluator,
D's labels, all-cash target). Any nonzero cash remuneration is therefore rejected for the whole learned rehearsal:
by both learned decision interfaces before forecasting, including menus without a pure-cash candidate, and by the
study before a tape is built. A nonzero official cash return requires a reviewed evaluator change, not a parameter
edit (see REVEAL_CHECKLIST.md).

**Evaluator (`rehearsal/paths.py`)** is shared by P's targets and D's labels. Weights are set at the fill and then
held (buy-and-hold drift, no daily rebalancing). V₀ = 1 is the initial peak and every intermediate mark counts.
The supplied pair 100→80→100 vs flat gives the same terminal return with MDD 20% vs 0 at full weight and 10% vs 0
at 50%.

## 4. Reporting

Per arm: net log return, annualized volatility, max drawdown, average exposure, turnover, fees, HOLD share. The
**research window** covers complete horizons only. The **full-window shadow proxy** is a separate, unofficial,
placeholder-convention score; it is undefined at zero denominator. Paired statistics are annualized mean daily net
log-NAV differences **joined on session label + close timestamp** (any mismatch raises). Uncertainty uses a
stationary bootstrap over **calendar sessions** (Politis–Romano), mean block 63 and seed 20261201. The study uses
10,000 resamples; the rehearsal uses 2,000, labeled. Decision differences report label disagreement **and** the L1
distance of target weights. Cost sensitivity reruns every arm at k × 0 and × 2 (correlated, never primary).

## 5. Tapes and seeds (fixed before running)

- **Informative tape** (regime-switching volatility and drift): `seed_devval` 101, `seed_eval` 909. It serves only
  to exercise the plumbing and is reported separately.
- **No-signal control:** 8 independent i.i.d. invented tapes (`seed_devval` 7001–7008, `seed_eval` 17001–17008).
  Every tape is reported and none is selected. The unit is the tape, not the stock count.
- **Unit tests** use separate small tapes (`seed_devval` 5, `seed_eval` 6, plus 999 / 12345 for seed-independence
  checks) and never the rehearsal seeds above.
- Model seeds: `SEEDS` = 11/22/33 for D's three subsamples and for P's three pooled path banks (per decision,
  `seed_for("P-paths", seed, t)`); seeds are averaged or pooled, never picked.

## 6. How this differs from the frozen full study (labeled reductions)

| Item | Contract v2 | Rehearsal |
|---|---|---|
| Data | lawful point-in-time history (after the reveal) | invented tapes |
| Splits | ≥ 60 / 24 / 60 months | 504 / 252 / 252 sessions (tests: 300 / 120 / 170) |
| Universe | revealed index, point-in-time | 12 invented names + 1 preannounced addition |
| Models | eligible configurations within ≤ 12 per arm | 2 per arm, tiny ridge / factor model |
| Information variant | MF if permitted, else M | M only (synthetic filings exist in the ledger but are not model inputs) |
| Sectors | point-in-time, if available | static invented labels |
| Bootstrap | 10,000 resamples | 2,000 (tests 200) |
| Power check before evaluation | required | not run (toy) |

## 7. Model limitations (plumbing models, by design)

- **P**: no fitted intercept, but **not alpha-free**. It resamples uncentred standardized residuals e/s, where
  e = r − β·m. Their mean over the resampled development dates is an implicit, unshrunk stock-specific drift
  carried into every path. Its size is reported by the runner (`diagnostics`); it was not removed (no retuning).
  The market drift is a constant AR(1) mean fitted on development, so P cannot learn the informative tape's
  regime-dependent drift. Residual scale is constant (volatility clustering only in the market factor).
  Development dates are drawn i.i.d., so only fitted dynamics carry persistence. Names absent from development get
  the median beta and residual scale with independent normal residuals. The first simulated step (t → t+1) only
  advances the state, which ignores HOLD's drift over that day.
- **D**: linear in 8 features; about 850 training rows from about 60 overlapping anchors (overlapping labels are
  not independent); MDD predictions are clipped to [0, 0.999].
- **D lacks support for non-cash drifted HOLD books.** Development has no holdings, so D's training rows contain
  only menu targets at 50–100% equity. Its scores for a drifted HOLD book, and for anything outside those levels,
  are extrapolations. The all-cash case is handled analytically, as above.
- **Fill-day HOLD drift.** Both arms score HOLD at the weights of the close of t and ignore the drift from t to
  t+1 before the fill. P's first simulated step only advances its state; D's features use the weights at t.
- Both are tiny by design, and models are identical across evaluation seeds by construction.
- Projected costs (f̂) inherit the ledger's documented approximation for fill-day ex-entitlements.

## 8. Placeholders (never official)

Fee k = 10 bps of equity traded value; half-spread 0; fill at the close of t+1; cash return 0 (guarded); no weight
cap; static sectors; shadow proxy convention (period return / stdev of session simple returns); κ = 0.10 and the
risk budget are research conventions. Official facts are recorded only from published documents
(REVEAL_CHECKLIST.md).

## 9. Fail-closed behavior

Ledger rejections are listed in README.md. The rehearsal also stops or raises when: no learned configuration is
eligible on validation; the dev+val prefix changes after the freeze; a label window crosses the end of
development; the development panel is incomplete; fills are not exactly 20 sessions apart or no complete period
exists; paired series have different timestamps; the ledger's f̂ record differs from the policy's; trace and
ledger decisions disagree; or a nonzero cash rate reaches a learned arm.
