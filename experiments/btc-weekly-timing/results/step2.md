# Private weekly BTC-or-cash study: step 2 (2021 development decisions)

Direct GRU forecast and Student-t path model fitted on pre-2021 data (labels matured before 2020-12-25T00:00:00Z; early stopping on the last 26 weeks), seeds 11/22/33, three-seed ensembles. Trend rule frozen as the comparator. 51 development Mondays of 2021; development evidence only. Nothing locked; 2022-24 not read.

## Fits

- direct seed 11: 2,116 parameters, 2000 updates, stopping loss 1.4853, 62 s, finite True
- direct seed 22: 2,116 parameters, 1800 updates, stopping loss 1.5448, 59 s, finite True
- direct seed 33: 2,116 parameters, 1300 updates, stopping loss 1.6102, 41 s, finite True
- path seed 11: 2,146 parameters, 1850 updates, stopping loss 0.8583, 80 s, finite True
- path seed 22: 2,146 parameters, 1150 updates, stopping loss 0.8796, 49 s, finite True
- path seed 33: 2,146 parameters, 1050 updates, stopping loss 0.8858, 45 s, finite True

## 2021 results (25 bps, no interest, penalty 0.10)

| Arm | Score (bps/week) | Net return (bps/week) | 2021 return | BTC exposure | Switches | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| cash | +0.0 | +0.0 | +0.0% | 0% | 0 | 0.0% |
| hold | +4.4 | +84.1 | +53.6% | 100% | 1 | 53.3% |
| trend | +17.7 | +74.6 | +46.3% | 75% | 3 | 38.4% |
| ridge | -4.8 | +61.9 | +37.1% | 84% | 5 | 46.6% |
| direct | -118.5 | -66.7 | -28.8% | 65% | 7 | 52.6% |
| path | +4.4 | +84.1 | +53.6% | 100% | 1 | 53.3% |

## When the choices differed, and did it help after costs?

- **path - trend:** 13 of 51 weeks differ; score difference -13.3 [-176.9, +141.7] bps/week (8-week blocks; 4-week -13.3 [-169.3, +150.2], 13-week -13.3 [-164.0, +125.7]); net-return difference +9.5 bps/week.
- **path - direct:** 18 of 51 weeks differ; score difference +122.9 [+9.3, +281.0] bps/week (8-week blocks; 4-week +122.9 [+1.7, +291.2], 13-week +122.9 [+11.2, +264.2]); net-return difference +150.8 bps/week.
- **direct - trend:** 25 of 51 weeks differ; score difference -136.2 [-328.4, +45.6] bps/week (8-week blocks; 4-week -136.2 [-343.2, +46.9], 13-week -136.2 [-307.1, +36.4]); net-return difference -141.3 bps/week.

All 13 path-versus-trend disagreements fell in one continuous episode, not 13 independent timing opportunities. The date-by-date returns, drawdowns and allocations remain local. The table below reports only aggregate comparisons.

## Timing, or just less Bitcoin?

| Policy | Long share | Switches | Timing contribution (bps/week) | Exposure-matched mix: weight, policy - mix net (bps/week) | Volatility-matched mix: weight, policy - mix net (bps/week) |
|---|---:|---:|---:|---|---|
| trend | 75% | 3 | +13.0 | 0.75: +1.8 [-118.7, +104.4] | 0.87: -4.6 [-139.6, +110.3] |
| direct | 65% | 7 | -118.0 | 0.65: -133.2 [-255.6, -26.9] | 0.76: -140.3 [-271.6, -40.3] |
| path | 100% | 1 | +0.0 | 1.00: -0.0 [-0.0, +0.0] | 1.00: -0.0 [-0.0, +0.0] |

## How large an advantage could 156 weeks detect?

Projected from the 2021 weekly differences (circular blocks resampled to 156 weeks). The success rule needs the lower 95% bound above +10 bps/week, so 10 + the projected half-width is an illustrative clearance level under similar conditions, not a hard detectable effect or a power guarantee.

| Comparison | Block | 95% half-width (bps/week) | Smallest confirmable advantage (bps/week) | 90% half-width (equivalence needs < 10) |
|---|---:|---:|---:|---:|
| path - trend | 4 | 90 | 100 | 75 |
| path - trend | 8 | 91 | 101 | 76 |
| path - trend | 13 | 83 | 93 | 70 |
| path - direct | 4 | 83 | 93 | 70 |
| path - direct | 8 | 78 | 88 | 66 |
| path - direct | 13 | 74 | 84 | 63 |
| direct - trend | 4 | 110 | 120 | 92 |
| direct - trend | 8 | 107 | 117 | 90 |
| direct - trend | 13 | 97 | 107 | 82 |

## Forecast diagnostics (51 weeks; small sample)

| Forecaster | RMSE of E[R] (bps) | RMSE of E[D] (bps) | Brier P(R>0) | Brier P(D>10%) | Mean P(R>0) | Mean P(D>10%) |
|---|---:|---:|---:|---:|---:|---:|
| climatology | 1046 | 531 | 0.248 | 0.201 | 0.56 | 0.24 |
| direct | 1409 | 686 | 0.292 | 0.274 | 0.53 | 0.36 |
| path | 1051 | 506 | 0.251 | 0.200 | 0.59 | 0.29 |

Observed in 2021: R > 0 in 55% of weeks; D > 10% in 27%. Path-model interval coverage: R 50% 57%, R 90% 90%, D 50% 59%, D 90% 98%.

## Sensitivities (mean score, bps/week; decisions re-run, models not retrained)

| Scenario | cash | hold | trend | ridge | direct | path |
|---|---:|---:|---:|---:|---:|---:|
| primary (25 bps, no interest, penalty 0.10) | +0.0 | +4.4 | +17.7 | -4.8 | -118.5 | +4.4 |
| cost 10 bps | +0.0 | +4.7 | +18.5 | +9.6 | -116.4 | +4.7 |
| cost 50 bps | +0.0 | +3.9 | +16.2 | -1.9 | -121.9 | +3.9 |
| cost 100 bps | +0.0 | +2.9 | +13.2 | -4.9 | -128.9 | +2.9 |
| cash at 4% a year | +7.5 | +4.4 | +19.6 | -3.6 | -115.8 | +4.4 |
| penalty 0 | +0.0 | +84.1 | +74.6 | +81.2 | -66.7 | +84.1 |
| penalty 0.25 | +0.0 | -115.3 | -67.8 | -112.6 | -176.6 | -34.7 |
