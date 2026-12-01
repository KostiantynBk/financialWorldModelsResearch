# Private pilot: learned volatility rollout vs direct forecast (development evidence)

Not published. Historical pilot on July to December 2025 (months used before: development evidence, not a prospective test). BTCUSDT and ETHUSDT pooled; risk-adjusted cost C (bps per order, urgency 15); gain = 100 x (1 - mean first / mean second); intervals from 5,000 draws of 7-day blocks.

## Primary pair (5-minute patches): rollout gain over direct = -0.15%, 95% [-0.27, -0.03], 90% [-0.25, -0.05]; rollout - direct = +0.0028 bps [+0.0005, +0.0051]

**Pilot verdict for the rollout: effectively tied.** Projected 95% half-width for a 90-day window: 0.17 percentage points (limit 2).

- patch_rollout vs patch_direct: gain -0.15% [-0.27, -0.03]; effectively tied; QLIKE gain -1.62% [-2.61, -0.60]; per seed -0.28%, -0.24%, -0.02%
- minute_rollout vs minute_direct: gain -0.29% [-0.47, -0.15]; effectively tied; QLIKE gain -2.11% [-3.11, -0.93]; per seed -0.74%, -0.31%, -0.10%

External benchmark, selected per market on these same months (in-sample): {'BTCUSDT': 'gru', 'ETHUSDT': 'gru'}
- patch_rollout vs benchmark: gain -0.49% [-0.67, -0.34]; effectively tied
- patch_direct vs benchmark: gain -0.34% [-0.49, -0.19]; effectively tied

## BTCUSDT (4,416 hours)

| Arm | C | QLIKE | Modeled shortfall | Risk component | Schedule change vs TWAP | Scale | Obs/fcst next 15 min | Obs/fcst beyond | Forecast s/hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TWAP | 2.4123 | nan | -0.001 | 1.9123 | 0.0000 | nan | nan | nan | nan |
| Constant variance | 1.6787 | 0.7724 | 0.484 | 0.8174 | 0.2277 | 1.547 | 1.018 | 0.952 | 0.0000 |
| Seasonal EWMA | 1.5139 | 0.3223 | 0.503 | 0.6918 | 0.1819 | 1.096 | 0.970 | 0.923 | 0.0000 |
| Seasonal HAR | 1.5116 | 0.3157 | 0.485 | 0.7158 | 0.1802 | 0.939 | 1.103 | 1.045 | 0.0000 |
| GRU rollout (Stage 4b recipe, refit) | 1.4975 | 0.2944 | 0.533 | 0.6899 | 0.1798 | 1.025 | 1.111 | 1.003 | 0.0038 |
| Transformer, 5-min patches, direct | 1.5014 | 0.2982 | 0.557 | 0.6693 | 0.1869 | 0.922 | 1.079 | 1.006 | 0.0284 |
| Transformer, 5-min patches, rollout | 1.5045 | 0.3078 | 0.521 | 0.6973 | 0.1845 | 0.870 | 1.147 | 0.987 | 0.0286 |
| Transformer, minute tokens, direct | 1.5023 | 0.2945 | 0.561 | 0.6691 | 0.1882 | 0.942 | 1.065 | 1.012 | 0.0083 |
| Transformer, minute tokens, rollout | 1.5005 | 0.2965 | 0.562 | 0.6638 | 0.1863 | 0.990 | 1.052 | 0.964 | 0.0083 |
| Hour-volatility oracle (not achievable) | 1.4586 | nan | 0.666 | 0.6727 | 0.1656 | nan | nan | nan | nan |

Seeds (stop NLL; steps; minutes; stopped by; flags):
- gru (5,781 parameters): seed 11: 2.3193, 1400, 10.0, patience; seed 22: 2.3219, 1550, 10.0, patience; seed 33: 2.3171, 1400, 6.2, patience
- patch_direct (20,257 parameters): seed 11: 2.3128, 1150, 12.1, patience; seed 22: 2.3181, 1100, 9.9, patience; seed 33: 2.3136, 950, 7.0, patience
- patch_rollout (20,213 parameters): seed 11: 2.3328, 650, 8.6, patience; seed 22: 2.3330, 700, 7.7, patience; seed 33: 2.3235, 1250, 12.5, patience
- minute_direct (19,233 parameters): seed 11: 2.3141, 800, 7.2, patience; seed 22: 2.3129, 1100, 9.6, patience; seed 33: 2.3099, 1550, 12.8, patience
- minute_rollout (19,189 parameters): seed 11: 2.3111, 1250, 11.3, patience; seed 22: 2.3186, 1500, 12.5, patience; seed 33: 2.3281, 1000, 8.8, patience

## ETHUSDT (4,416 hours)

| Arm | C | QLIKE | Modeled shortfall | Risk component | Schedule change vs TWAP | Scale | Obs/fcst next 15 min | Obs/fcst beyond | Forecast s/hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TWAP | 4.2983 | nan | 0.179 | 3.7983 | 0.0000 | nan | nan | nan | nan |
| Constant variance | 2.3785 | 0.6810 | 0.726 | 1.0622 | 0.3172 | 3.744 | 0.830 | 0.799 | 0.0000 |
| Seasonal EWMA | 2.1872 | 0.3098 | 0.600 | 1.0315 | 0.2613 | 1.144 | 0.893 | 0.888 | 0.0000 |
| Seasonal HAR | 2.1867 | 0.2991 | 0.585 | 1.0606 | 0.2632 | 1.062 | 1.003 | 0.996 | 0.0000 |
| GRU rollout (Stage 4b recipe, refit) | 2.1607 | 0.2864 | 0.621 | 1.0301 | 0.2579 | 1.066 | 1.022 | 0.952 | 0.0039 |
| Transformer, 5-min patches, direct | 2.1693 | 0.2899 | 0.673 | 0.9926 | 0.2689 | 1.019 | 0.992 | 0.987 | 0.0283 |
| Transformer, 5-min patches, rollout | 2.1717 | 0.2898 | 0.674 | 1.0064 | 0.2634 | 1.066 | 0.974 | 0.940 | 0.0274 |
| Transformer, minute tokens, direct | 2.1663 | 0.2860 | 0.682 | 0.9651 | 0.2706 | 1.014 | 0.959 | 0.951 | 0.0079 |
| Transformer, minute tokens, rollout | 2.1787 | 0.2963 | 0.707 | 0.9723 | 0.2711 | 1.006 | 0.912 | 0.947 | 0.0085 |
| Hour-volatility oracle (not achievable) | 2.0868 | nan | 0.795 | 1.0353 | 0.2368 | nan | nan | nan | nan |

Seeds (stop NLL; steps; minutes; stopped by; flags):
- gru (5,781 parameters): seed 11: 2.7262, 1700, 15.3, patience; seed 22: 2.7283, 1800, 11.9, patience; seed 33: 2.7399, 900, 4.8, patience
- patch_direct (20,257 parameters): seed 11: 2.7301, 1300, 13.5, patience; seed 22: 2.7204, 2100, 19.5, patience; seed 33: 2.7333, 1050, 8.8, patience
- patch_rollout (20,213 parameters): seed 11: 2.7331, 1250, 15.4, patience; seed 22: 2.7299, 1500, 16.2, patience; seed 33: 2.7346, 1150, 11.6, patience
- minute_direct (19,233 parameters): seed 11: 2.7218, 1900, 14.4, patience; seed 22: 2.7263, 1100, 9.2, patience; seed 33: 2.7296, 1050, 8.7, patience
- minute_rollout (19,189 parameters): seed 11: 2.7393, 800, 7.4, patience; seed 22: 2.7328, 800, 7.0, patience; seed 33: 2.7306, 1100, 8.9, patience
