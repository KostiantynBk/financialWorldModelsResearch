# Learner prefit addendum — matched selloff adaptation pilot (v1)

Plan: frozen private plan (sanitized release copy: [`../PROTOCOL.md`](../PROTOCOL.md), whose hash differs), sha256 `c187009e5b88c77d3b8011c6841da08546d99a2b26b8fea978e3cb7a78c50be6`.
Written before any study fit was run (training-library bytes were only hashed and key/shape-checked). **v2 (14:0x):** adopts the evaluator's agreed API — fixed trailing 12-session observation window and sleeve action `{keep, w_cash, w}` with one capsule per policy; supersedes the unused lock v1 `9f517fad…` (whose features ran EWMAs over the full history from session 1, implicitly depending on elapsed time). Private, synthetic-only. All values are fixed in `src/adaptsel/config.py`; no validation, no sweeps, no reruns.

**v3 (14:05):** model code identical to v2; adds `tests/test_parity_shock_tape.py` and the clarifications below. Locks v1 `9f517fad…` and v2 `d629c779…` were never used for any fit.

## Inference/training parity and no time signal (clarification requested by the navigator)
* Every policy input is computed from exactly the trailing 12 completed sessions k−12..k−1 (12 closes → 11 close-to-close returns; 5 gap/body lags whose previous close lies inside the window) plus the own book at close k−1. No decision index, session index, episode length, prefix length, horizon, branch, run or label enters any computation; the window length is fixed, so its size reveals nothing. Common EWMAs restart from the frozen fit-library constants at every decision.
* The training side (`decision_states`, `recorded_step_inputs`, synthetic branch windows) uses the same function on the same 12 sessions. Tests: bitwise equality of window states with training states at k=12/30/71; time invariance (identical window at different absolute positions → identical action); a separate fabricated tape with a planted −6% common selloff at τ=30: full-episode rollout k=12..71 (incl. τ+1, τ+2, …) deployed numpy obs path vs torch training path, actions ≤1e−12 and books ≤1e−11 rel; direct comparator bitwise; synthetic I/U branch steps at τ+1/τ+2 rebuilt as price windows equal the training inputs.
* Book input: cash and stock values must be finite and ≥ −1e−9·V (V = cash + Σ values > 0); entries in [−1e−9·V, 0) — e.g. a scorer ledger's −1e−12 cash — are clipped to 0 before features; anything more negative or nonfinite raises ValueError (the evaluator rejects, never repairs). If `nav_prevclose` is passed it must equal cash + Σ values within 1e−6 relative. `shares` is accepted and ignored.

## Inputs
* Training libraries only: fit (192 episodes, PCG64 19017) and actor (240 episodes, 29017), each `.npz` with exactly `open`, `close` float64 `[E,72,5]`. No labels, branch, τ, A, seed or episode metadata is read. Previous price before session 0 = 100 (stated by the plan).
* Never read: evaluation generator/panel (39017), other studies, real prices, old fits/reports.

## Causal observation (identical for R, I, U, DIRECT and the kNN world)
Decision k (12..71, before open k) sees ONLY the trailing window of sessions k−12..k−1 (open, close) and its own book at close k−1. Every feature is a time-invariant function of that window.
* Per stock: raw `gap=log(O_t/C_{t-1})`, `body=log(C_t/O_t)` for t=k-5..k-1, ×50; own weight.
* Common (causal EWMA state run over the window's 11 close-to-close returns, sessions k−11..k−1, starting each decision from the frozen fit-library constants): equal-stock mean close-to-close log return `m_t`.
  Predictor held before day t: EWMA mean (half-life 20) and EWMA variance of deviations (hl 20), initialised at fit-library pooled constants (mu0, var0, mm0, s20). Surprise `e_t=(m_t−μ̂_{t−1})/σ̂_{t−1}` (no self-normalisation from future data). Features:
  `asinh(e_last)`, EWMA(hl 5) of `asinh(e)`, `½log(VF/var0)` (hl 5 deviation variance), `½log(VS/var0)` (hl 20), breadth `mean sign(r_i)` last session, comovement `EWMA5(m²)/EWMA5(mean r_i²)`.
* Cross-section mean/std of the lag block; cash weight. No ticker, absolute time, horizon, labels or seeds.

## Actor (R, I, U identical)
Shared per-stock MLP 38→32→32 (tanh) → stock logit; mean-pooled embedding ++ context(27) → 32 (tanh) → (keep, cash) logits; sparsemax over `[keep, cash, s1..s5]`. Exact HOLD (keep=1), exact all-cash, exact fully invested / single stock reachable. Init: torch Generator(seed), hidden U(±1/√fan_in), heads N(0, 1e−3²), zero head bias (near-uniform start: 1/7 each). Parameter count independent of N.

## Training (one pass, per seed 17, 29, 53; arms R, I, U in that order)
* Draws: `PCG64(SeedSequence([seed, 61017]))` in order: episode `[192,48]` ∈ 0..239; start k0 `[192,48]` ∈ 12..52; per update an exact half mask (permutation < 24); uniforms `[192,48,2]`. Identical for R, I, U (R ignores mask/uniforms). Hash recorded per seed in the lock.
* **Warm-up convention:** each example starts with $10,000 cash at decision 12 and the *current* policy (no gradient) acts on the recorded sessions 12..k0−1 with the same ledger; the graded window then starts from that book. Coverage limitation: decisions near 12 and 71 appear in fewer graded windows (k0 uniform 12..52); synthetic transitions only occur at decisions 30..71; warm-up books follow the evolving policy, not the final one.
* Graded: 20 decision transitions; loss = −mean(net whole-account dollar change)/10,000; undiscounted, no intermediate penalty, no terminal sale. Ledger = verbatim audited kept-in-kind sleeve (`experiments/learned-allocation` ledger.py sha 01f5fb48…, simplex.py sha e82fcb8c…); 10 bp per side on actual net stock dollars; gap accrues to old holdings, body to new; no leverage/short/impact/spread/interest. Pathwise gradient through ledger and book feedback; no critic.
* Adam lr 3e−3, betas (0.9, 0.999), eps 1e−8, global grad-norm clip 1.0, 192 updates × 48 examples, float64, one CPU thread.
* I/U: for mask rows only the **last two** transitions (k0+18, k0+19) use model sessions; first 18 recorded; nothing recorded follows a synthetic step. I: conditional kNN; second draw conditioned on the window state recomputed over the trailing 11 returns that include its own first synthetic session. U: unconditional whole-date draw from the same library. The same uniform drives draw j in I and U. R: all 20 recorded.
* Non-finite loss/gradient/parameter → stop (no retry, no rescale).

## Empirical world (fit library only, frozen)
Dates t=12..71 of the 192 fit episodes (M=11,520). Key = 6 common features of decision t's own 12-session window, standardised by key mean/std; outcome = the whole 5-stock (gap, body) cross-section of session t. Conditional draw = the ⌊u·32⌋-th nearest key (Euclidean, stable ties by date order). Unconditional = date ⌊u·M⌋. Stock j → stock j (anonymous). Outcomes are fitted-library realisations, never the test generator, labels or branches.

## Direct after-cost forecast comparator (fit library only, frozen, no simulator)
Ridge (λ=1000 on standardised design, unpenalised intercept) of each stock's `log(C_{k+4}/O_k)` (5-session horizon from the fill) on own lags, cross-section lag mean/std and the 6 common features; pooled over stocks and fit decisions 12..67. Risk from the same common state: Σ = 5·(f²11ᵀ + d²I) with d² = (EWMA5 mean r_i² − EWMA5 m²)·N/(N−1), f² = EWMA5 m² − d²/N. Choice: w* = argmax μ̂ᵀw − ½wᵀΣw over long-only w with Σw ≤ 1 (1000 projected-gradient steps); trade to `[0, 1−Σw*, w*]` iff the objective gain over the current last-close weights exceeds 0.001·Σ|w*−w0|, else exact HOLD. No tuning.

## Exports (after the single run)
`capsules/` (one atomic rename, refuse overwrite, files read-only): `capsules/<id>/` for R17 R29 R53 I17 I29 I53 U17 U29 U53 D, each `policy.py` (= `src/adapt_policy_np.py`, numpy/json/os only), `aux.npz`, `weights.npz`, `manifest.json` {policy_id, treatment, seed, entry "policy.py:load", window 12, files sha256, training_mean_announced_equity (I only: frozen I replayed on all 240 actor-library episodes, decisions 12..71 from $10k cash; others null → evaluator's predeclared 50% fallback)}. Top level: `RUN_MANIFEST.json`, `training_report.json`, `auxiliary_estimates.json`, `replay_examples.npz` (actor-library windows, fabricated books, expected keep/w_cash/w/raw via the entry point), `world_knn_audit.npz`.
Obs: `open_win, close_win [B,12,5]`, `cash [B]`, `stock_value_prevclose [B,5]` (shares unused; nav checked against cash+values). Raw simplex `a` → `w_cash, w = (a_cash, a_s)/Σ`; exact HOLD → `w_cash = 1`. Float book rounding ≤1e−9·V clipped to 0; larger negatives rejected.
