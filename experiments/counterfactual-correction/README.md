# What does yesterday's surprise tell us? Two synthetic correction tests

**Synthetic only. Completed once each on 4 December 2026; forecasts, fills, portfolio trades and conclusions were
independently replayed by a separate auditor.** No real prices, real orders, broker, purchases or trading
recommendation. Private research repository.

Both tests apply one idea from Balestriero, LeCun & Varaku (2026), *Counterfactual World Models: JEPAs That Reason
About "What If"* ([arXiv:2611.24778v1](https://arxiv.org/html/2611.24778v1)): **anchor a model's prediction on the
error it made on an outcome that was actually observed.** In their correction (§3.1, eq. 1) the prediction for an
alternative action starts from the observed outcome and adds the difference between the model's predictions for the
alternative and for the action actually taken; equivalently, the model's prediction for the alternative plus the
observed factual residual. §4.4 also tests subsequent decisions, where a past outcome helped when the same fault
persisted and helped little when disturbances were redrawn.

| Test | Folder | Question | Relation to the paper | Gate result |
|---|---|---|---|---|
| A. Same order, alternative bid | [`fill/`](fill/README.md) | Given the shares actually filled at a $50.00 bid, how many would have filled, and for how much cash, at $50.01 on the *same untouched* sell book? | Direct output-space application of eq. 1 (no JEPA encoder) | Prediction gate **passed** under shared liquidity; correction **hurt** under independent liquidity |
| B. Next-day error carry for a $10,000 account | [`portfolio/`](portfolio/README.md) | Does adding yesterday's stock-return forecast error to today's forecast improve an investable stock/cash decision after fees? | Temporal extension inspired by §4.4 — not a same-event counterfactual or a JEPA replication | Persistent-condition gate **passed**; general portfolio-benefit gate **failed** |

The frozen design for both is in [PROTOCOL.md](PROTOCOL.md). It is separate from the
[matched selloff pilot](../matched-selloff/README.md), which changed the *training examples* of a learned investor
rather than the forecast at decision time.

## Three different things — do not conflate them

1. **Prediction error (Test A, and the RMSE column of Test B).** How far a forecast was from a synthetic truth.
   Test A's cash numbers are errors in *forecasting the bill* for a hypothetical alternative order; at about $50 a
   share they mostly restate the share-count error.
2. **Execution savings (not tested).** Whether future orders actually fill more cheaply. That would need a separate
   prospective test on new orders with the same completion quantity, deadline, all costs and a comparator that also
   sees partial fills. It was not run, and Test A is not evidence of it.
3. **Realized hypothetical dollars (Test B only).** Ending balances of separately financed synthetic $10,000 accounts
   that traded on simulated prices with fees deducted. They are not real trades, and the 50/50 mixture is an average
   over two designed worlds, not one account that knew which world it was in.

## Results at a glance

**Test A (2,048 held-out events; paired 90% percentile bootstrap intervals over events).**

| Liquidity at the two limits | Mean absolute share error: no correction → half → full | Reduction, no correction minus full | Cash-paid MAE: no correction → full |
|---|---|---:|---|
| Shared shock 75% of the time (by design) | 6.21 → 3.99 → **2.19** | **+4.03 shares [+3.82, +4.22]** | $310.66 → $109.35 (reduction $201.31 [$191.12, $211.10]) |
| Independent shocks | **6.31** → 6.70 → 8.13 | **−1.82 shares [−2.04, −1.61]** | $315.40 → $406.67 ($91.27 worse) |

The shared structure was planted, so this verifies the mechanism rather than discovering a market property.

**Test B (256 matched groups × persistent/fresh worlds; $10,000 start, 64 decisions, 0.10% fee per side).**

| Strategy | 50/50 mean ending | Mean fees | Mean max decline | Mean stock exposure |
|---|---:|---:|---:|---:|
| Full error carry (ON) | $10,244.30 | **$576.15** | 3.48% | 73.48% |
| No correction (OFF) | **$10,282.01** | $90.12 | 0.59% | 29.76% |
| Calibrated carry (CAL, β = −0.00661) | $10,277.78 | $87.98 | 0.58% | 29.40% |
| Buy five equally once, hold | $10,267.03 | $9.99 | 2.44% | 100.00% |
| Cash | $10,000.00 | $0.00 | 0.00% | 0.00% |

ON − OFF: **+$355.51** [+$328.76, +$381.75] with a persistent hidden signal, **−$430.92** [−$456.09, −$406.64] when it
was redrawn independently, **−$37.71** [−$60.42, −$15.54] on the equal mixture.

**Why ON paid $576.15 in fees.** Adding the full previous error makes each day's forecast jump with yesterday's
noise, so the fixed fee-aware allocation rule submitted stock targets that differed from OFF's on 99.81% of matched
decisions (same group, world and day; not a statement about ON versus its own previous-day target), held 73.48% rather than
29.76% in stocks and traded 57.62× rather than 9.01× starting capital (cumulative two-sided stock notional) at 0.10%
per side. Price moves on the positions it actually held contributed $448.32 more than OFF before fees, but it paid
$486.03 more in fees, leaving $37.71 less. That is a cash-flow identity on the realized accounts, not a zero-fee
rerun. Its forecast RMSE also *worsened* in both worlds (mixture 0.559% → 0.793%). See
[portfolio/README.md](portfolio/README.md) for full branch tables and limitations.

## Decision recorded at completion

Use same-event residuals as an order-estimation research diagnostic only when there is a reason for the disturbance
to be shared. Do not treat Test A as evidence of future execution savings, and do not enable full daily equity error
carry by default. Both tests stopped after one run; no follow-up execution trial or real-data test was run.

## Reproducing the mechanics offline

Each subfolder has its own README with portable, offline fixture tests that use invented seeds and tiny sizes. The
official seeds and sizes are documented in the protocol and code, but the stage entry points refuse to draw them
unless explicitly asked for an archival rerun. No study arrays, fitted parameters, traces, receipts or per-account
rows are included in this repository.

## Citation

Balestriero, R., LeCun, Y., & Varaku, K. (2026). *Counterfactual World Models: JEPAs That Reason About "What If".*
arXiv:2611.24778v1. https://arxiv.org/abs/2611.24778v1
