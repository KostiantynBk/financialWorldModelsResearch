# Two outcome-anchored correction tests — protocol (frozen before study draws, fits or outcomes)

> **Release export note.** This is a sanitized copy of the protocol that was frozen on 4 December 2026 before either
> study generated any official random draw. Only the header was changed: the authorization line, people's names and
> internal session/workspace references were removed or replaced by roles. Every technical specification below
> (laws, seeds, sizes, estimators, allocation rule, scoring and gates) is unchanged. Because of the header edit, the
> SHA-256 of this file **differs** from the frozen digest the original runs checked
> (`6423e48c7d53a6dad62071a712f85457564f841cbc560a87bcbcbf10b555112c`). The released code therefore takes the
> protocol file as an explicit argument and never treats this file's hash as an authorization.

Private synthetic capability tests only. Source: Balestriero, LeCun & Varaku, *Counterfactual World Models*,
arXiv:2611.24778v1 (https://arxiv.org/html/2611.24778v1), §3.1 eq. 1 (same event) and §4.4 (subsequent transitions).
Test 1 is a direct output-space application of eq. 1 to order fills, not their vision encoder. Test 2 is a temporal
extension, not an individual counterfactual or JEPA replication. No historical prices, previous fitted artifacts,
broker, purchases, publication or third prospective execution experiment. Each test was implemented separately by
its own implementer; a navigator designed the tests and independently audited them. One fixed design, no tuning,
repeats or outcome-driven changes. Freeze all implementation and inference/score specification after tiny unrelated
fixtures, before any study RNG. Fit official train/calibration once, freeze hashes before eval generator first runs.
Staged one-shot command acceptable with separate frozen-fit receipt written before eval; separate-process stages
preferred. Save source/config/fit/run receipts, group-level rows, inputs or reproducible arrays, outputs,
forecasts/targets/traces adequate for independent replay. On a correctness failure disclose; stop, don't sample
again. Individual episode/market group, never stock/date/seed, is the uncertainty unit. Float64; arithmetic USD, not
log wealth.

## A. Same order, alternative bid, same realized sellers. Does observed-outcome anchoring improve estimation?

IOC 100-share buy; two hidden depths on an invented sell book at $50.00 and $50.01, two feasible limit bids at those
prices. Rest cancels, no other levels, fees zero in the *cash paid* prediction target. The higher limit first consumes
the cheaper supply. Not actual live orders, no trade recommendation, no finish requirement or future execution-value
test. Observable before order: x ∈ {−1,0,1} equiprobable coarse public liquidity signal, size and quotes; exact supply
unavailable. Independent primitives U,V uniform integers −12..12 inclusive, H uniform [0,1). L=35+5x+U shares
available at $50.00; total available up to $50.01 is T=65+5x+W; at $50.01 available T−L ≥6 and all ≤100. With shared
liquidity regime W=U if H<.75, else V; with independent level totals W=V. L,T each have identical conditional marginal
**share** distributions across regimes; the tiny price-priority contribution to total paid need not have identical
joint factual distributions. The same event's supply is never redrawn or consumed before counterfactual replay. Low
truth (L,50 L); high truth (T,50 L+50.01(T−L)).

- Training: 9,000 independent events, PCG64(47101); x=integers(-1,2,N), U,V=integers(-12,13,N) in that order,
  H=random(N), regime=integers(0,2,N) (1=shared), bid=integers(0,2,N) (1=high). One randomized factual
  (x,bid,qty,paid) only per event reaches model. No opposite outcomes, primitive or label supplied. One fitted
  arithmetic mean (qty, total dollars paid) per each x × bid cell (6, no tuning). Freeze these six means. No learning
  from eval.
- Evaluation: 2,048 independent matched events PCG64(47102), draw x,U,V,H in above order, no bid/label RNG. In each
  evaluate both regimes with identical primitives. Always factual low → alternative high, since high factual price
  breakdown can reveal low supply exactly. Predict only from x, observed low outcome and frozen means:
  BASE=mean(high|x); FULL=BASE + observed_low − mean(low|x), separately in quantity and paid; HALF=BASE + .5 times
  same residual, an inexpensive observation-aware benchmark (not fitted to paired eval truth). Report raw continuous
  expectations, no clipping/rounding; check feasibility/range separately, disclose e.g. quantity/cash coherence when
  predicted separately. Cash errors measure forecasting spend dominated by quantity; **not execution savings**.
  Test-only truth uses replay of higher bid from same untouched event; optional validate via independent
  price-priority matching. Full-share common noise fixture and known extreme depths as mechanical unit tests (not
  extra arms).
- Primary: paired reduction in mean absolute share error BASE minus FULL in the .75 shared law, with corroborating
  reduction in absolute cash-paid error. Call economically material *prediction* gain in shared law only if 90% lower
  bounds exceed 1 share AND $50 MAE. Report MAE & RMSE for shares/cash on both laws, HALF; matched shared-vs-independent
  contrast, and lack of uniformity if independent deteriorates. 5,000 percentile paired group bootstrap draws
  PCG64(47103), rng.integers(0,2048,(5000,2048)); seed fixed regardless of sign. No prospective execution or trading
  claim.

## B. $10,000 portfolio. Does carrying the last forecast error forward improve the next investable decision?

Five anonymous stocks, 72 sessions t=0..71; previous close 100, zero-rate cash. At close t−1 decide weights, unknown
next open t fills, close t marks. First paid decision t=8 after observing t=0..7, last t=71: 64 decisions, start
$10,000 cash, no final sale. No leverage/short/spread/impact. Fee .001 of actual stock notional bought or sold; gap
accrues to existing shares. No surprise labels, hidden state, time, future data, regime identity or seed in any
predictor. All policies see identical price history and their own prior-close book. This is a fixed decision rule
optimized over continuous stock/cash weights, *not* an RL or simulated-practice comparison.

- Disturbance laws: gap g[t,i] iid Uniform[−.0015,.0015], hdraw[t,i] independent fair ±1; keep[t,i] uniform [0,1).
  Hidden h[0]=hdraw[0] in both cases; F (fresh) h[t]=hdraw[t]; P (persistent) h[t]=h[t−1] if keep[t]<.80, else
  hdraw[t]. Additional zc[t],zi[t,i] independent Uniform[−√3,√3]. Each stock body return
  b[t,i]=.0004+.0012*sign(g[t−1,i])+.0035*h[t,i]+.002*zc[t]+.004*zi[t,i]; missing sign before t=0 defined as 0.
  O[t]=C[t−1]*(1+g[t]); C[t]=O[t]*(1+b[t]). Same unconditional one-day body law, population hidden lag correlation .8
  vs 0; the two branches share all innovations and starting states. No crisis/event selection. All algorithms consume
  observed prices, not hidden arrays.
- Per seed: generate arrays in episode-major shape [E,72,5] for gap, then hdraw via 2*rng.integers(0,2,(E,72,5))−1,
  then keep=rng.random(...), zc [E,72], zi [E,72,5], using PCG64. Fit 192 independent invented episodes (first 96 P,
  remaining F, disjoint noise across episodes), seed 47201; distinct 128 calibration episodes (64/64) seed 47202.
  Hidden labels never reach model. Eval 256 independent groups (two forks per group sharing the same primitives), seed
  47203. No direct or indirect refit on eval.
- Frozen BASE forecast μ[t,i] of **simple open-to-close b[t,i]**, issued after close t−1, eligible to fill at open t.
  Pooled one-step ridge on four public features: sign(g[t−1,i]), b[t−1,i], mean b[t−3:t,i] (3 days excluding t),
  cross-stock mean b[t−1]. All decisions t=3..71 in fit, all stocks; standardize using fit population SD, unpenalized
  intercept, penalty 20 on standardized coefficients (sum-squared-error scale). Both arms therefore have recent
  returns and the base can already learn persistence; full reuse might double-count predictable information. Error
  e[t−1,i]=b[t−1,i]−μ[t−1,i], always the previous **base** prediction fixed before that day. SIGNED errors in
  stock-return space, not in dollar P&L, and never an unseen opening gap or overnight return. OFF forecasts μ; ON
  forecasts μ+e, exactly unit strength with no smoothing; CAL forecasts μ+βe where one global scalar
  β=sum(e_prev*(b−μ))/sum(e_prev²) from separate calibration t=4..71 and no intercept or clipping, explicitly the
  simple same-information error-based forecast. Apply all frozen models once to each held-out date; never use test
  errors to change β or fit. Include cash & equal-five buy once/hold. No extra learned model or winning-seed
  selection.
- Identical deterministic long-only allocation rule for OFF/ON/CAL. Prior-close stock weights w0. Maximize
  forecast·w − (.012/2)∑w² − .001∑|w−w0| over nonnegative stocks with ∑w ≤1, remainder cash. Unique; objective is a
  fixed diversification/fee-aware *decision* device, not the primary measure. If max|w−w0| ≤1e−12, exact HOLD.
  Otherwise use weights as post-fee fractions at next open; pre-open notionals H=shares*O, V=cash+∑H. Solve
  Y+.001∑|w_iY−H_i|=V, then stock notionals=w_iY and cash=(1−∑w)Y. True HOLD retains shares/cash. Cash/equal-buy-hold
  pay own fees. No time, regime or opened price in choosing. Save forecasts, honest preceding errors, w0/targets or
  reconstructible quantities, all holdings/orders/NAV (initial/open pre/open post/close), fees. Report per branch and
  equal 50/50 mixture: ending arithmetic dollars/P&L, fees, mean and worst per-account drawdown, turnover/exposure,
  changed target decisions, stock-return forecast error (RMSE). Same uses of 256 paired group bootstrap (5,000 draws
  PCG64 47204). Primary contrasts ON−OFF dollars in P and F, within-group difference-in-differences, 50/50 vs OFF and
  CAL. A useful *persistent-only* effect requires lower90(P)>+$25/account AND lower90(P−F contrast)>0; general limited
  pilot benefit needs lower90(50/50 vs OFF) AND lower90(50/50 vs CAL)>+$25 and mean mixture drawdown ≤OFF+1 pp.
  Report both gates/no real stock inference, even if accuracy and dollars disagree; separate risk, fees, exposure and
  frequency from signal. Stop after these two tests.
