# Private weekly BTC-or-cash study: futures-premium filter (2021 development weeks)

Rule fixed before any 2021 return was computed (results/premium_config.json, written 2026-11-30T20:20:15Z): follow the frozen 12-week trend, except hold cash when the annualized Deribit quarterly premium at Monday 00:00 UTC is strictly above the 80th percentile of its previous 52 Monday readings. 0.25% per switch; no interest on cash; development data only. Not evidence of live performance; 51 weeks of one year.

## Observability and disagreements

All 103 readings were available before their Monday cutoff; all 51 development decisions had the prior 52 readings. The signal was a **quarterly proxy**, not the price of an exactly three-month future. The filter changed 17 weeks in three episodes. This rule was set before its incremental replay, but after this development year had already been used for the other timing comparisons. Raw trades, index prints, dated weights and per-episode return series are not included.

## 3. Net return after 0.25% per switch

| 2021, 51 weeks | Net return | Mean net (bps/week) | BTC exposure | Switches | Cost drag (bps/week) |
|---|---:|---:|---:|---:|---:|
| Cash | +0.0% | +0.0 | 0% | 0 | 0.0 |
| Buy-and-hold | +53.6% | +84.1 | 100% | 1 | -0.5 |
| 12-week trend (frozen) | +46.3% | +74.6 | 75% | 3 | -1.5 |
| **Trend + premium filter** | +41.0% | +67.4 | 41% | 5 | -2.5 |
| Passive mix (41% BTC) | +27.4% | +47.4 | 41% | weekly rebalance | -0.7 |

- Filter − trend (net, bps/week, 95% block interval): -7.2 [-186.5, +165.5]
- Filter − passive mix at the same exposure: +20.0 [-114.3, +164.0]
- Context: trend − that passive mix: +27.2 [-101.9, +171.8]

## 4. Downside, shown separately

| 2021 | Max drawdown (daily marks) | Peak → trough | Worst week | Downside deviation (annual) | Weeks losing >10% | Intra-week drawdown borne (bps/week) |
|---|---:|---|---:|---:|---:|---:|
| Cash | 0.0% | – | +0.0% | 0.0% | 0 | 0 |
| Buy-and-hold | 53.3% | 2021-04-16 → 2021-07-21 | -22.7% | 53.5% | 7 | 798 |
| 12-week trend (frozen) | 38.4% | 2021-04-16 → 2021-09-22 | -22.7% | 45.0% | 6 | 570 |
| **Trend + premium filter** | 31.5% | 2021-11-09 → 2021-12-18 | -15.5% | 26.0% | 3 | 256 |
| Passive mix (41% BTC) | 25.4% | 2021-04-16 → 2021-07-21 | -9.3% | 20.8% | 0 | 328 |

Continuity only (the study's original score, penalty 0.10): cash +0.0, hold +4.4, trend +17.7, filtered +41.8, passive +14.6 bps/week.
