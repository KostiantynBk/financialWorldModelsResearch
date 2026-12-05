# 15 December reveal checklist (one page, private)

**Read documents, not outcomes.** On reveal day, record official facts from the published rules and phase
documentation only. Do not look at the leaderboard, index returns or any performance figure before the protocol
fields below are filled and frozen. No registration, account, contact, data purchase, submission, broker, trade,
push or publication without separate explicit approval.

## 1. Record from official documents (fill contract v2 Appendix D; cite section and version)

- [ ] Index name and point-in-time constituent source; how additions and exits are announced and when they take effect.
- [ ] Concentration or weight caps; cash rules (long-only plus cash is official, so confirm wording).
- [ ] Decision and execution windows; valuation/fill price; whether 20-session fill-to-fill is supportable.
- [ ] Cost model: fee k, spread or impact, minimums. If absent, keep the placeholder **labeled**.
- [ ] Cash remuneration; dividend and corporate-action treatment in the official ledger.
- [ ] Phase 1 score: exact formula, observation frequency, volatility convention, treatment of partial periods and zero volatility.
- [ ] Phase dates, full official window (start, end) and backtesting access terms.
- [ ] Data permissions: retention, training, derived weights, private reports and redistribution, per source (see
      the rights inventory). Point-in-time availability of fundamentals and sectors with **documented** release timestamps.

## 2. Map each fact onto the code (no other changes)

| Official fact | Where it goes | Rehearsal placeholder |
|---|---|---|
| fee / spread | `Assumptions.fee_rate`, `half_spread` | 10 bps / 0 |
| fill price | `Assumptions.fill_price` (only "close" supported; anything else is a code change and a new review) | close of t+1 |
| cash return | **not** just `Assumptions.cash_rate_per_session`: the learned rehearsal values residual cash at zero (evaluator, labels, all-cash target) and fails closed on any nonzero rate. A nonzero official cash return needs a reviewed evaluator change first | 0 |
| caps | `Assumptions.weight_cap` plus `apply_caps` in the menu | none |
| score convention | `metrics.shadow_score` (stays **unofficial** until reproduced) | stdev of session simple returns |
| constituents and events | `MembershipEvent`, actions; unsupported action types fail closed | invented |
| sectors / fundamentals | `MarketData(sectors=...)`, `Filing` (first-published, release time) | static / unused |

## 3. Go / no-go as an Arena replication (contract v2 section 5)

- **Go** only if the rules (including exact 20-session fills), constituent population, costs and data access can
  all be reproduced lawfully and point in time. Then propose **one** private historical pilot plus a separately
  frozen forward paper test for approval.
- **No-go** if any of these fails. Report the gap. A no-go cannot be rescued by changes after the reveal; any
  independent approximation needs a newly approved pre-outcome protocol, clearly labeled.
- Never substitute present-day constituents, backdated accounts, guessed release times or imaginary fills.

## 4. Before any scored data is opened

- [ ] Freeze the protocol (code digest, splits, grids ≤ 12 per arm, seeds 11/22/33, κ, budget, bootstrap 10,000 /
      block 63 / seed 20261201, controls) and record its digest **before** evaluation data are read.
- [ ] Power check on validation: if the projected 90% half-width exceeds 100 bps/yr, label the study **pilot only**.
- [ ] MF vs M: use MF only if fundamentals are permitted and reconstructable with verified timestamps; otherwise M,
      labeled narrower. Compare information variants within both learned arms.
- [ ] If no eligible configuration exists on validation: **stop**, do not tune on evaluation.
- [ ] Keep weights, results, traces and strategy details private; separate the Phase 1 score from the research return table.
