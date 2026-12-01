# Top Quant equity allocation — study contract v2

**Private · 1 Dec 2026 · clean copy-edit of v1 after navigator review · design only.** Every choice below is a study convention unless it is marked *official*. The historical evaluation runs **once**, using a recipe frozen before any evaluation data are opened.

## 1. Claim
The path arm **P** must earn **higher realized net return within the same risk budget** than two comparators:
- **D**, an equally informed direct forecaster that uses the same allocator;
- **B**, a frozen simple rule.

P samples joint 20-session return paths for all constituents, conditioned on market history and, where permitted, on as-published fundamentals. Fundamentals are model *inputs only*.

## 2. Decision (P and D)
- **Portfolio:** long-only stocks plus cash (*official*). Each arm keeps one self-financing ledger, starting 100% in cash on a common fixed date.
- **Timing:** fills are exactly **20 eligible sessions apart**. A decision is made at the close of *t* and filled at *t*+1.
- **Shared menu M:**
  - **HOLD:** the arm's *own* drifted portfolio; no order is sent.
  - **{EW, IV, LB} × {100, 75, 50}% invested:** equal weight; inverse 60-session volatility; equal weight without the highest-beta quintile.
  - **Sector trims:** EW-100 with one point-in-time sector at half weight. The removed weight is spread pro rata across other sectors within caps, so equity exposure is preserved where feasible.
  - The trims let inputs change *relative* positions. If point-in-time sectors are unavailable, the claim narrows to equity/style exposure.
- **Score at t:** **U(a) = Ê[log(1+R₂₀(a))] − κ·Ê[MDD₂₀(a)] + log(1 − f̂(a))**, with κ = 0.10 fixed.
  - f̂ is the fee fraction projected from the arm's drift at *t*, never a realized fill cost.
  - Only information available at *t* is used.
  - U chooses actions; it never evaluates them.

## 3. Arms
- **P** scores every action on the same sampled paths.
- **D** predicts the **same targets**, E[log(1+R₂₀)] and E[MDD₂₀], for any candidate.
- **P and D receive identical inputs:**
  - the snapshot at *t*;
  - for each candidate: its weights, its pseudo-history (lookback returns at those weights), its cash fraction and f̂;
  - shared dependence summaries.
- **P and D share:** the tuning budget (≤12 configurations), validation selection within the risk budget, and seeds {11, 22, 33}, which are averaged, never picked.
- **B is a rule, not the allocator.** It is frozen on the common validation span. B is whichever of EW-100 and **VT** earns the higher validation net return within the risk budget.
  - VT: equal weight at the menu equity level nearest min(1, σ*/σ̂₆₀).
  - Ties go to EW; if neither is eligible, EW.
  - B trades from its own drift.
  - IV-100 and an MF fundamentals rule are secondary.
- **Risk budget (common):** for any policy on a given span, annualized volatility ≤ 1.10× EW-100's on that span, and maximum drawdown ≤ EW-100's + 5 pp.
- **Information variants:** **MF** (market data plus as-published leverage and change in operating cash flow) is primary if it is permitted and reconstructable point in time. Otherwise **M** (market data only) is primary and labeled narrower.

## 4. Primary test (fixed now)
- **Statistic:** annualized (×252) mean of **paired daily net log NAV return differences** for P−D, P−B and D−B.
- **Intervals:** two-sided 90%, from a block bootstrap over **calendar sessions**.
- **Materiality threshold:** 100 bps/yr.

| Label | Rule |
|---|---|
| **Material gain** | Lower bound ≥ +100 against **both** D and B. |
| **Positive, materiality unproven** | Point estimate ≥ 100 and lower bound > 0 against both. |
| **Required for either gain** | P is within 1.10× volatility and +5 pp drawdown of **each** comparator. Neither comparator is near-cash (mean invested < 50% or volatility < 0.5× EW-100's). No more than 50% of the gain comes from 3 or fewer holding periods; otherwise the result is labeled *concentrated*. |
| **D beats B; no evidence P improves on D** | D−B passes the gain rules and P−D does not. This is not evidence that simulation fails to help. |
| **Practical equivalence (P, D)** | The interval is within ±50, and actions differ on at least 20% of decisions. |
| **Harm** | Upper bound < 0 against D or B. |
| **Inconclusive** | Anything else, including low power. On dates where actions are identical, P and D are reported as economically identical. |

## 5. Official vs ours; what 2027 can show
- ***Official* facts:**
  - The Phase 1 score is a zero-rate Sharpe (period return ÷ period volatility).
  - Portfolios are long-only plus cash.
  - The index is revealed 15 Dec 2026.
  - Positions are theoretical.
- **Shadow score:** we compute an unranked shadow score per ledger only if it can be reproduced. A ledger that is entirely cash has an **undefined** score.
- **Phase 1:** Phase 1 can rank policies. About three holding periods generally cannot establish durable superiority.
- **Arena-replication no-go** if any of these cannot be reproduced lawfully:
  - the official rules (including exact 20-session fills);
  - the constituent population;
  - costs;
  - data access.

  A no-go cannot be rescued by changes after the reveal. Continuing would need a newly approved pre-outcome protocol.

## 6. Closest precedent
Gao, He, He & Zha (arXiv:2509.22088 v3) drew joint next-day returns for CSI 300 stocks with a conditional diffusion model and fed them into long-only optimizers.
- **Reported advantage:** the authors report beating 1/N, sample, shrinkage and DCC-GARCH portfolios. The advantage depends on how fees enter the optimization; when fees were only deducted afterwards, it trailed the sample/shrinkage benchmarks.
- **Universe:** a complete training-history screen, with no documented membership or delisting design equivalent to ours.
- **Not tested:** a same-input direct forecaster, multi-step path risk, cash, or fundamentals.
- **Status:** we have not reproduced the paper's result.

---

## Appendix A — Ledger
- **Known at t (close):**
  - prices and volumes;
  - point-in-time constituents and announced changes;
  - fundamentals released at least one full session earlier (first-published values);
  - announced corporate actions;
  - the arm's own holdings.
- **Fill (default: close of t+1; replaced by the official price):** shares are computed from **actual drifted holdings and fill prices**.
- **Fee:** k·(equity traded notional). There is no fee on cash. Buys are scaled so that cash covers both purchases and fees.
- **Compulsory events (all arms, including HOLD, charged once):**
  - index exits are sold at the effective price;
  - splits adjust share counts;
  - cash dividends and cash consideration are credited to cash;
  - stock received from outside the universe is sold at the next close;
  - halted names keep their shares, and the remaining target is scaled.
- **Caps:** the excess is redistributed pro rata, or held as cash if that is infeasible.
- **Ties:** lower f̂ first, then menu order.
- **Missing volatility or beta:** cross-sectional median.
- **Start and terminal value:** NAV is 1 at the start close, so entry fees are included. Scoring ends at the last complete 20-session holding period. Terminal value is marked to market with no liquidation for any arm, and sessions after that point are not scored.
- **Sensitivities (correlated, never primary):** other start offsets, k ×0 and ×2, κ ∈ {0.05, 0.20}, and bootstrap blocks of 21 and 126 sessions.

## Appendix B — Mandatory reporting and controls
- **Reported for every arm:** average equity exposure, turnover, fees, volatility, maximum drawdown, net return, the share of decisions on which arms differ, and forecast calibration.
- **Passive control (exposure):** EW at a **fixed equity share equal to P's mean validation equity fraction**, rebalanced on the same schedule. This tests for a passive-exposure advantage without using evaluation hindsight.
- **Attribution diagnostic:** EW at **P's announced equity fraction at each decision**, net of its own fees. P minus this control measures relative positioning; the control minus EW-100 measures cash timing.
- These controls are diagnostics. They never waive the risk guards against D or B.

## Appendix C — Data and inference
- **Splits:** evaluation is the last 60 months ending Nov 2026, validation is the 24 months before that, and development uses at least 60 earlier months.
- **Purging:** training and validation targets are purged by the closing timestamp of their target windows. Scalers are fitted on development data only.
- **Bootstrap:** stationary (Politis & Romano 1994), mean block 63 sessions, 10,000 resamples, seed 20261201.
- **Power check before evaluation:** if the validation-based projection cannot resolve 100 bps/yr (projected 90% half-width > 100), the study is labeled **pilot only** before evaluation data are opened.
- **Definitions:**
  - MDD = max over s ≤ u of (1 − V_u/V_s).
  - R₂₀ runs from fill to fill + 20 sessions.
  - The daily return is log(NAV_d/NAV_{d−1}), with NAV net of fees.
  - κ = 0.10 is a convention that keeps full investment preferred unless the forecast deteriorates.

## Appendix D — Filled after the reveal, from documents only, without outcomes
- Index and point-in-time constituent source, plus caps.
- Execution window and valuation price.
- k (placeholder: 10 bps).
- Cash return (default: 0).
- Treatment of dividends and corporate actions.
- Observation frequency of the official volatility.
- Permission and point-in-time availability for fundamentals and sectors.
- Concrete split dates.

## Appendix E — References
- Gao, X., He, M., He, X. & Zha, J. (2026), arXiv:2509.22088 v3.
- DeMiguel, Garlappi & Uppal (2009), *RFS* 22(5).
- Gu, Kelly & Xiu (2020), *RFS* 33(5).
- Moreira & Muir (2017), *JF* 72(4).
- Politis & Romano (1994), *JASA* 89.
- Official Rules, version 15 Sep 2026 (§§8.2, 12, 16–19, 41): https://topquant.athenai.institute/documentos/bases-legales-reglas-oficiales.pdf

**Open items:**
- whether point-in-time sector data are available;
- k matched to the official cost model;
- single-stock trims are not in the menu.
