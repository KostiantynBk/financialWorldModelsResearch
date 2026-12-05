# Evaluation output schema (for the navigator's independent auditor) — no outcomes inside

Produced only by `src/adaptmkt/run_eval.py` after the hashed release, into a NEW `results/` dir.

## Generator (frozen sha 9f6172c96ac457865a1f7385da0c3f3272f601d4aa4df8adb324861dcf593d47)
Eval draw order, one `np.random.Generator(np.random.PCG64(39017))`, nothing else drawn:
1. `tau = rng.integers(26, 35, size=96)` (26..34 inclusive)
2. `A = rng.uniform(.065, .085, size=96)`
3. `zc = rng.uniform(-sqrt3, sqrt3, size=(96,72))`
4. `zs = rng.uniform(-sqrt3, sqrt3, size=(96,72,5))`
5. `zg = rng.uniform(-sqrt3, sqrt3, size=(96,72,5))`
All 5 branches of group g reuse zc[g], zs[g], zg[g], tau[g], A[g]. Returns r per generator.py docstring
(severe: P/P0 f=.015 for tau+1..tau+15; shock day r=-A+.001*zs[tau]; open=prev_close*exp(.25*log1p(r)+.001*zg);
close=prev_close*(1+r); prev close 100 before session 0; close via cumprod along sessions).
Training libraries: labels=rng.permutation(repeat([C,O,P],E/3)) first, then tau, A, zc, zs, zg (same shapes with E).

## results/eval_panel.npz
- `open`, `close`: float64 `[96, 5, 72, 5]` = [group, branch, session 0..71, stock]
- branch axis order: `P, O, C, P0, O0` (index 0..4); `branch_names` [5] str
- `tau` int64 [96], `A` float64 [96]

## results/traces_<policy_id>.npz  (one per policy)
Account axis B=480, **group-major**: `b = g*5 + branch_index`. Decision axis j=0..59 <-> k = 12 + j
(decision k sees sessions <= k-1, fills at open k, marked at close k). Start: $10,000 cash after close 11, zero shares.

| key | shape | meaning |
|---|---|---|
| keep, w_cash | [B,60] | validated sleeve action (w_cash+Σw normalised only within 1e-9) |
| w | [B,60,5] | sleeve stock weights |
| raw | [B,60,m] | capsule's optional raw output (learner: 7-simplex [keep, cash, s1..s5]); absent for comparators |
| announced_equity | [B,60] | 1 - keep*cashweight_prevclose - (1-keep)*w_cash |
| cashweight_prevclose, nav_prevclose | [B,60] | book entering decision k valued at close k-1 |
| shares_before | [B,60,5] | shares entering open k (= shares_after of j-1) |
| shares_after | [B,60,5] | shares after the fill at open k |
| orders_shares | [B,60,5] | shares_after - shares_before |
| stock_before_open, stock_after_open | [B,60,5] | shares_before*open_k, shares_after*open_k |
| stock_close | [B,60,5] | shares_after*close_k |
| fee | [B,60] | 0.001 * Σ abs(orders_shares)*open_k |
| buy_notional, sell_notional | [B,60] | traded stock dollars bought / sold at open_k |
| turnover | [B,60] | (buy+sell)/nav_open_pre |
| nav_open_pre | [B,60] | shares_before·open_k + cash before fill |
| nav_open_post | [B,60] | shares_after·open_k + cash_after (= pre - fee) |
| nav_close | [B,60] | shares_after·close_k + cash_after |
| cash_after | [B,60] | booked cash flow: cash - Σorders*open - fee |
| exposure_open_post, exposure_close | [B,60] | stock $ / NAV |
| hhi_nav_close, maxw_nav_close | [B,60] | Σ(stock_i/NAV)², max_i stock_i/NAV at close |
| identity_residual, selffinance_residual | [B,60] | cash vs κC+w_cash·Y; nav_open_post+fee-nav_open_pre |
| unique_obs_per_decision | [60] | # unique observations sent (capsules); -1 for comparators |
| max_sleeve_sum_residual | scalar | max abs(w_cash+Σw-1) before normalisation |

Policy ids: `cash`, `bh_ew`, `volew`, each capsule `policy_id` from the release, `matched_ew_<I id>`, `fixed_ew_<I id>`.
Capsules see obs windows of their manifest `window` (12) sessions; comparators see the full prefix 0..k-1.

## Mark sequence for drawdown
`[10000, (nav_open_pre_j, nav_open_post_j, nav_close_j) for j=0..59]`; mdd_frac = max(1 - x/running_peak).

## results/summary.json
`policies{id: {kind, treatment, seed, window, manifest_sha256, traces_sha256, decimal_crosscheck_max_abs,
max_abs_identity_residual, max_abs_selffinance_residual, prefix_checks{violations_all5_through_tau,
violations_shocked_through_tau_plus_1}, ...}}`, `describe{id: {metric: {P,O,C,P0,O0,primary}}}`,
`treatment_describe`, `screen{I_minus_R, I_minus_U (primary_mean, primary_ci90, branch_means, branch_ci90,
per_seed_*), mean_mdd_primary_I/R, gates, demonstrated_added_benefit}`, `I_vs_comparators_final_nav{cash,bh_ew,
volew,matched_ew,fixed_ew,D}`, `I_minus_R_postshock_pnl`, `I_minus_U_postshock_pnl`, `provenance`.
Onset windows: ae_pre = mean decisions k=tau-4..tau; ae_tau1 at k=tau+1; ae_post2_6 = mean k=tau+2..tau+6;
postshock_pnl = final - nav_close at k=tau; preshock_pnl = nav_close at k=tau-1 minus 10000.
Primary = 0.5P+0.5O per group; seeds averaged (paired by seed) first; bootstrap idx =
`Generator(PCG64(49017)).integers(0, 96, size=(5000, 96))`, percentiles 5/95 of resampled means.
