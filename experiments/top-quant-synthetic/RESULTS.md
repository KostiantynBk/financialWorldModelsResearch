# Top Quant synthetic rehearsal — results and conclusions

**Scope.** Invented companies, prices, events and calendar only. This is a mechanics rehearsal of the B / D / P
study design ([PROTOCOL.md](PROTOCOL.md)). Nothing here is a market result, an Arena score, an official entry or
evidence that any strategy outperforms. No market data, network, account or submission was used. The per-decision
traces, candidate tables, holdings, fitted-model digests and per-tape result files stay local and are **not**
released. This page reports only aggregate, date-independent conclusions.

## 1. Code provenance

| Revision (private source branch) | What changed | Verification |
|---|---|---|
| `12e3246` | Synthetic ledger (previously released in this folder). | 61 unit tests, 133 hand checks. |
| `73e622d` | First rehearsal: B / D / P interfaces on invented data. | 82 unit tests. The navigator independently checked 72 saved decisions; largest utility discrepancy 5.6e−17. |
| `85bf66c` | Common riskless-cash target for both learned arms; attribution fixes. | 87 unit tests, 133 checks. The navigator ran a complete fresh replay of the informative tape and all eight no-signal tapes: every decision, metric, cohort summary and report matched (wall time excluded). |
| `935bf9f` | Rejects nonzero cash remuneration for every learned menu before forecasting. | 89 unit tests, 133 checks. A targeted zero-rate replay matched the saved informative decisions and the sensitive no-signal tape exactly. **No fresh eight-tape run** at this revision. |
| `928cd04` | Documentation only (digest label in the protocol). | Released here. |

Recorded rehearsal outputs were generated at `85bf66c` (stored code digest prefix `c22a7b32`, freeze digest prefix
`dde03f37`). The cash guard changes the code digest (prefix `e2101482`), not the zero-rate decisions. Digests prove
local replay, not an independent timestamp.

**Tests run for this release** (fabricated / invented fixtures only, in this folder): `python run_fixtures.py`
gave 133 checks with 0 mismatches, and `python -m unittest discover -s tests` passed 89 tests. The full rehearsal
(`run_rehearsal.py`) was **not** rerun for the release.

## 2. What the riskless-cash correction changed

- **Bug.** In `73e622d` the direct forecaster D extrapolated its linear model outside the 50–100% equity levels it
  was trained on and gave "stay in cash" a small negative expected return and a positive drawdown. The path model P
  correctly gave it zero. That treated the arms unequally.
- **Fix.** Both learned arms now give an all-zero-weight candidate the exact target (zero gross log return, zero
  drawdown), valid at zero cash remuneration. Selling stock to reach cash still pays its projected fee, and an
  invested HOLD is still scored by the model.
- **Effect.** Outcomes changed on **one of the eight** no-signal tapes. There D's validation scores moved, so the
  *unchanged* selection rule picked D's other configuration, and D's mean evaluation exposure on that tape fell from
  about 57% to about 9%. An independent reconstruction found 11 of 96 resulting D allocations different, all on that
  tape. Every informative-tape decision and metric was unchanged, as were P's outcomes on every tape.

## 3. Cash guard and its limits

- The learned rehearsal values residual cash at zero (path evaluator, D's labels, all-cash target). Rates of
  +0.001, 0 and −0.001 per session were probed in a pure-cash menu and in a mixed menu without a pure-cash option:
  only zero was accepted. The learned interfaces reject other rates before forecasting, and the study rejects them
  before building a tape.
- **Limit.** Supporting a nonzero official cash return needs a reviewed change to the evaluator, labels and cash
  target; changing the ledger parameter alone would be invalid. The guard never affected a recorded run.

## 4. Aggregate observations (invented data)

- **Informative tape.** On this tape P's two configurations produced identical validation allocations; P stayed
  fully invested, so both controls collapsed to EW-100. This tape exercises plumbing only.
- **Cash anchoring.** Every ledger starts in cash, and HOLD from cash scores exactly zero. On no-signal tapes the
  development drift is noisy and often near zero or negative. The 0.10 drawdown penalty plus the entry fee can then
  make every equity candidate score below zero, so a learned arm waits. The contract's expectation that κ = 0.10
  "keeps full investment preferred unless the forecast deteriorates" does not hold at these toy drift and volatility
  levels. Whether to change HOLD-as-cash at entry, drift shrinkage or κ is a **design question**. Nothing was tuned.
- **Time in cash.** P had zero equity in 65 of 96 no-signal holding periods and never invested on 4 of 8
  evaluation tapes (5 of 8 by the separate validation definition). D had zero equity in 30 of 96 periods and was
  never out for a whole tape. **Every zero-equity period of either arm preceded its first purchase.** These are
  initial waits, not exits: after buying, the menu has no voluntary sell-all. This is not evidence of exit timing.
- **Exposure.** Mean evaluation equity exposure was about 29% (P), 55% (D) and 99% (B). Differences between arms on
  no-signal tapes are mostly explained by exposure. EW at P's announced equity minus EW at P's validation-fixed
  equity averaged −0.38 percentage points/year, with different average exposures; **no timing skill is indicated**.
  P − D on the no-signal cohort averaged −0.046/year after the fix (−0.036 before). On tapes built to contain no
  signal, this is not a ranking of the arms.
- **P's implicit drift.** P's uncentred residuals carry a stock-specific drift (on the informative tape, mean
  absolute value about 1.5% per 20 sessions against a fitted market drift of about 0.8%). It was not removed.

## 5. Conclusions

1. The ledger and rehearsal mechanics behave as specified on invented data: the freeze happens before evaluation
   data exist, the clocks are aligned, fees are recorded consistently, the run replays deterministically, and
   unsupported cash conventions fail closed.
2. The cash correction removed an unequal treatment of "stay in cash" between D and P without waiving fees.
3. **This adds no evidence of market outperformance** for B, D or P, and no evidence that the path model helps.
   The tapes are invented, the models are deliberately tiny, the no-signal cohort contains no signal by
   construction, and no power check was run.
4. Open limitations before any real comparison: D has little training support for drifted HOLD books; both arms
   ignore fill-day HOLD drift; P carries unshrunk residual drift; the menu has no symmetric sell-to-cash action;
   nonzero cash rates are unsupported. Any real study needs lawful point-in-time data, verified official rules and a
   separately frozen protocol.
