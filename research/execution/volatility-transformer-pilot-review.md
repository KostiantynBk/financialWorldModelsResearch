# Volatility Transformer pilot: what the tie means

**30 November 2026 · private historical development result, not a prospective confirmation.** Sources: Claude’s [local report](../../experiments/execution-planning/results/pilot/report.md), [machine-readable diagnostics](../../experiments/execution-planning/results/pilot/report.json), paired hourly scores (retained locally; not distributed) and the [handoff](volatility-transformers-direct-vs-rollout.md). Result commit `59f9b4a` is local to `private/vol-rollout-pilot`, not included as a branch in this snapshot.

## Decision

Prefer the direct head if using a Transformer here. Keep the refitted small GRU as the reference rather than replacing it. The planner was helped by time-varying volatility; it was **not** helped by the particular Transformer head that advanced its latent state one minute at a time. The GRU also rolls out a latent state, so this comparison does not establish that recurrence or world models in general are ineffective. Neither head simulates the consequences of placing an order.

## Where the numbers come from

I independently re-aggregated the saved scores and reproduced the reported 5,000 paired seven-day-block bootstrap intervals for the primary and secondary cost comparisons. There are 4,416 matched one-hour orders per market, BTC and ETH, 184 shared UTC dates (1 July–31 December 2025). No models, tests, or prospective evaluator were run for this review. QLIKE, inventories, risk components and timings below are taken from the saved per-market diagnostics; the saved hourly CSV contains costs, not a full forecast tensor.

| Comparison | Rollout excess cost, bps per order | Rollout excess cost as % of direct [95% interval] | Pooled forecast loss (QLIKE) |
|---|---:|---|---|
| Five-minute patches (primary) | +0.00276 | +0.151% [+0.027%, +0.274%] | +1.62% worse; mostly BTC, nearly unchanged on ETH |
| Individual minutes (secondary) | +0.00526 | +0.287% [+0.152%, +0.475%] | +2.11% worse |

The 90% patch interval for excess cost is [+0.049%, +0.254%], wholly within the agreed ±2% practical-equivalence range. The sample supports a small directional difference **and** practical equivalence, not an underpowered failure to find a difference. Patch direct was slightly cheaper in both markets; the minute-token result was mixed by market (rollout a little cheaper in BTC, more costly in ETH). All 30 fits completed, three seeds per arm/market; none hit the relative stopping-loss flags. All three same-seed comparisons favored the direct head when pooled across markets, in each tokenization.

**What changed for the order?** With patches, average absolute difference in inventory remaining at a decision was 0.87% of the parent order in BTC and 1.11% in ETH. The rollout saved about 0.0182 bps of assumed temporary trading cost but incurred about 0.0209 bps more inventory-risk penalty, leaving the +0.0028-bp net difference. Mean modeled shortfall actually dipped from 0.6151 bps (direct) to 0.5973 (rollout); the primary advantage for direct is **risk-adjusted**, not a claim of lower cash prices or live fills.

**Size of opportunity:** the pooled cost was 2.0286 bps for calibrated constant variance, 1.8492 for seasonal HAR, 1.8291 for the refit GRU, 1.8353 for patch direct and 1.8381 for patch rollout. Thus HAR reduced the modeled score by 8.85% and the GRU by 9.84% relative to constant, much larger than switching Transformer heads. The GRU was the lowest-cost feasible arm in each market, but these same pilot months selected it as the comparator; do not describe that selection as an independent test. Reported offline time to prepare forecasts per market-hour was about 4 ms (GRU), 8 ms (minute tokens) and 28 ms (five-minute patches), not end-to-end live order latency. The patch direct and rollout forecasts took nearly the same time.

## Before any Q1 2027 lock

The projected 90-day 95% half-width is **0.175 percentage points**, inside the two-point precision limit *if pilot variability is representative*. That says something about precision, not future performance under drift. No Q1 2027 result or final lock is reported. If confirmation is worthwhile, freeze the actual weights, inputs, calibration and selected benchmarks without retuning against this pilot; release the evaluator only after 31 March 2027 UTC and at the user's direction.

Against the written handoff, [the frozen pilot config](../../experiments/execution-planning/results/pilot/config.json) uses **2025**, not **20261130**, for the common early-stopping panel. The within-market arms still share the same panel; record the deviation rather than pretending the alternative panel was run. The [loader](../../experiments/execution-planning/pilot_data.py) excludes 2026/27 in pilot mode, but its future allowlist permits the **whole of December 2026** and a date condition alone does not enforce the required user release. Narrow warm-up to the seven named daily files (25–31 December UTC), enforce the lock/release manifest, and close the specified reporting gaps: full split-level input-drift diagnostics, per-seed dominance and reproducible forecast artifacts. These are confirmation-readiness issues, not evidence that 2027 data were used or that the historical ranking reverses.
