# Test B — next-day error carry for a $10,000 account (synthetic)

**Synthetic only; completed once on 4 December 2026 and independently replayed by a separate auditor.** No real
prices, broker, purchases or trading recommendation. This folder holds the complete invented market generator,
price-based features, ridge forecast and calibration, fee-aware allocator, self-financing dollar ledger, metrics,
bootstrap and gates. It also includes an independent reference checker and portable fixture tests. The frozen design
is section B of [../PROTOCOL.md](../PROTOCOL.md); the umbrella summary is in [../README.md](../README.md).

## Question

Does adding yesterday's stock-return forecast error to today's forecast improve an investable stock/cash decision
**after fees**? This is a temporal extension inspired by §4.4 of the cited paper. It is not a same-event
counterfactual, a JEPA replication, a learned trading policy or a simulated-practice comparison.

## Design in brief

- Five invented stocks, 72 sessions, previous close $100, zero-rate cash. Decide at close t−1, fill at the unknown
  open t, mark at close t. Sixty-four decisions (t = 8..71) from $10,000 cash; no final sale, leverage, shorting,
  spread or impact. Fee: 0.10% of actual stock notional bought or sold.
- Open-to-close body return:
  `b = .0004 + .0012·sign(previous gap) + .0035·h + .002·zc + .004·zi`. In the **persistent (P)** world the hidden
  stock sign `h` copies its previous sign with probability 0.8 and otherwise redraws a fair ±1 sign (so the sign is
  unchanged with probability 0.9 and the lag correlation is 0.8); in the **fresh (F)** world it is redrawn fair every day. Each of 256
  test groups runs both worlds on identical innovations.
- **OFF**: a pooled ridge forecast μ on four public price features (penalty 20, standardized, unpenalized
  intercept). **ON**: μ + e, where e is yesterday's observed return minus the base forecast made before that day.
  **CAL**: μ + β·e, with one β fitted on separate calibration episodes (β = −0.00661).
- **The decision rule is identical for all three arms.** It maximizes
  `forecast·w − 0.006·Σw² − 0.001·Σ|w − w0|` over long-only weights with Σw ≤ 1, with exact HOLD if nothing changes
  by more than 1e−12. External comparators: **CASH** and **EW** (buy all five equally once, then hold).

## Method (all in `src/tb/`)

| File | Role |
|---|---|
| `generate.py` | PCG64 primitives in the frozen draw order; hidden state; body returns; open/close prices; fit/calibration/eval markets |
| `features.py` | Returns recovered from prices only; the four causal features |
| `model.py` | Ridge fit (closed form), base forecasts, honest preceding errors, CAL β, arm forecasts |
| `allocate.py` | Exact KKT/budget-multiplier solution of the allocator (piecewise-linear, no iteration) |
| `ledger.py` | Exact breakpoint solution of `Y + 0.001·Σ|w_i·Y − H_i| = V`; HOLD in kind; CASH/EW target functions; full traces |
| `score.py` | Account metrics (terminal $, P&L, fees, turnover, drawdown, exposure), changed targets, forecast MSE, group bootstrap, contrasts, gates |
| `verify.py` | Independent per-account replay used inside stage 3 |
| `serde.py` | Pickle-free `.npy`, canonical JSON, file/content hashes |
| `stage0_receipt.py` → `stage1_fit.py` → `stage2_eval.py` → `stage3_score.py` | One-shot stages: source receipt → fit/calibration freeze → sealed evaluation → scoring |
| `receipts.py`, `runmode.py` | Hash guards; **new:** explicit `--run-dir`, fixture vs archival-official mode |

## Results of the completed run (256 matched groups × P/F; paired 90% percentile intervals, 5,000 draws)

All figures are **realized hypothetical dollars**: ending balances of separately financed synthetic accounts, with
fees already deducted. "Max decline" is the peak-to-trough drop over the initial, open-before-trade,
open-after-fee and close marks.

| World | Strategy | Mean ending | Net P&L | Mean fees | Mean max decline | Worst account decline | Mean stock exposure | Turnover (× $10k) | Forecast RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistent | ON | $10,834.53 | +$834.53 | $533.89 | 1.68% | 4.63% | 73.76% | 53.39 | 0.717% |
| | OFF | $10,479.02 | +$479.02 | $85.75 | 0.42% | 0.99% | 31.75% | 8.57 | 0.540% |
| | CAL | $10,471.44 | +$471.44 | $83.75 | 0.42% | 0.99% | 31.37% | 8.37 | 0.540% |
| | EW | $10,311.09 | +$311.09 | $9.99 | 2.81% | 9.66% | 100% | 1.00 | — |
| | CASH | $10,000.00 | $0.00 | $0.00 | 0.00% | 0.00% | 0% | 0 | — |
| Fresh | ON | $9,654.08 | −$345.92 | $618.41 | 5.29% | 12.91% | 73.21% | 61.84 | 0.862% |
| | OFF | $10,085.00 | +$85.00 | $94.50 | 0.75% | 1.79% | 27.76% | 9.45 | 0.578% |
| | CAL | $10,084.12 | +$84.12 | $92.21 | 0.74% | 1.75% | 27.42% | 9.22 | 0.577% |
| | EW | $10,222.97 | +$222.97 | $9.99 | 2.07% | 6.04% | 100% | 1.00 | — |
| | CASH | $10,000.00 | $0.00 | $0.00 | 0.00% | 0.00% | 0% | 0 | — |
| 50/50 mixture | ON | $10,244.30 | +$244.30 | **$576.15** | 3.48% | 12.91% | 73.48% | 57.62 | 0.793% |
| | OFF | **$10,282.01** | +$282.01 | $90.12 | 0.59% | 1.79% | 29.76% | 9.01 | 0.559% |
| | CAL | $10,277.78 | +$277.78 | $87.98 | 0.58% | 1.75% | 29.40% | 8.80 | 0.559% |
| | EW | $10,267.03 | +$267.03 | $9.99 | 2.44% | 9.66% | 100% | 1.00 | — |
| | CASH | $10,000.00 | $0.00 | $0.00 | 0.00% | 0.00% | 0% | 0 | — |

| Predeclared dollar contrast | Paired mean | Paired 90% interval |
|---|---:|---:|
| ON − OFF, persistent | **+$355.51** | +$328.76 to +$381.75 |
| ON − OFF, fresh | **−$430.92** | −$456.09 to −$406.64 |
| Within-group difference of those two effects | +$786.43 | +$762.02 to +$810.62 |
| ON − OFF, 50/50 mixture | **−$37.71** | −$60.42 to −$15.54 |
| ON − CAL, 50/50 mixture | −$33.48 | −$56.30 to −$11.19 |
| ON − EW, 50/50 mixture | −$22.73 | −$47.49 to +$1.84 |

- **Persistent-condition gate: passed** (lower bound +$328.76 > +$25 and within-group contrast lower bound > 0).
- **General portfolio-benefit gate: failed.** Both mixture lower bounds were negative, and ON raised mean maximum
  decline by 2.90 percentage points (limit: 1).
- ON's submitted stock targets differed from OFF's on 99.81% of matched decisions (same group, world and day); this
  is *not* a statement about ON changing relative to its own previous-day target. CAL also differed from OFF on 99.36%
  of decisions under the strict 1e−8 test, but only by tiny amounts (β ≈ 0); its dollars, fees and risk are almost
  identical to OFF.

### Why ON paid $576.15 in fees

Adding the **full** previous error makes each day's forecast jump with yesterday's noise. The unchanged fee-aware
rule therefore re-targeted on almost every decision. On the mixture it held 73.48% rather than 29.76% in stocks and
traded 57.62× rather than 9.01× starting capital (cumulative two-sided stock notional) at 0.10% per side. That
explains about $576 versus $90 in fees.

On the positions it actually held, price moves contributed **$448.32 more** than OFF before fees. It paid
**$486.03 more** in fees, leaving **$37.71 less** at the end. This is a cash-flow identity on the realized accounts,
not a zero-fee rerun; no matched-exposure timing test was registered.

Its forecast RMSE also **worsened in both worlds**. A forecast can overstate tomorrow's move yet induce profitable
exposure when a persistent directional signal has been planted. Post-test descriptive correlations of consecutive
base errors were +0.119 (P) and −0.113 (F); they are not an available regime classifier.

### Prediction vs saving vs realized dollars

- The **RMSE** column measures prediction error for stock returns.
- **Fees** are part of realized hypothetical dollars, not a separate "saving". No execution-cost claim is made;
  [Test A](../fill/README.md) concerns prediction of an order fill, not savings.
- **Ending balances and contrasts** are realized hypothetical dollars of synthetic accounts. The 50/50 mixture
  averages two designed worlds; it is not one account that knew which world it was in.

## Portable offline tests (invented fixtures only)

Requires Python ≥ 3.10, NumPy and pytest. No network, files or study data are needed.

```bash
cd experiments/counterfactual-correction/portfolio
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

The 32 tests are the study's 25 prefit tests (the stage dry run rewritten for the run-directory configuration),
plus 5 guard tests and 2 independent-reference tests. The guard tests check that official seeds or the official
group count are refused in fixture mode, that archival mode requires the frozen protocol, that the released
protocol's hash is refused, and that a source receipt written in another mode is refused. pytest uses its own
temporary directory; the original pinned `--basetemp` inside the package was removed.

Fixture pipeline from the command line (any new directory):

```bash
PYTHONPATH=src python -m tb.stage0_receipt --run-dir /tmp/tb_fixture   # runs the test suite, writes source receipt
PYTHONPATH=src python -m tb.stage1_fit     --run-dir /tmp/tb_fixture
PYTHONPATH=src python -m tb.stage2_eval    --run-dir /tmp/tb_fixture
PYTHONPATH=src python -m tb.stage3_score   --run-dir /tmp/tb_fixture
python verify/independent_reference.py --run-dir /tmp/tb_fixture
python verify/independent_reference.py --selftest
```

Fixture mode uses seeds 101–104, 6 fit and 4 calibration episodes, 3 evaluation groups and 50 bootstrap draws. Its
numbers are **not** the study's results.

## Archival-official mode (not authorized by this release)

The completed run used PCG64 seeds 47201 (fit, 192 episodes), 47202 (calibration, 128), 47203 (evaluation, 256
groups) and 47204 (5,000 bootstrap draws). The stages refuse those values unless **every** invocation passes
`--archival-official-rerun` and `--protocol FILE` whose SHA-256 equals the frozen run digest. The sanitized
[../PROTOCOL.md](../PROTOCOL.md) does not match that digest. Existing receipts or directories never switch on
official mode, and a source receipt written in another mode is rejected. All refusals happen before any random
generator is created. A rerun would re-draw the same synthetic market; it is a reproduction, not new evidence, and
needs separate approval.

## Release changes and provenance

- Unchanged from the code that produced the run (byte-identical): `allocate.py`, `config.py`, `features.py`,
  `generate.py`, `ledger.py`, `model.py`, `score.py`, `serde.py`, `verify.py`, and all retained tests except
  `test_stages_dryrun.py`.
- Changed: `__init__.py` (docstring); `receipts.py` (hard-coded protocol path and study directories removed);
  the four stage scripts, which take a `RunConfig` from `--run-dir` and record the run mode in every receipt.
  `stage0_receipt.py` also had a local variable renamed so it no longer overwrites the run config, and it runs
  pytest without writing bytecode. Also changed: `pytest.ini` (no in-package `--basetemp`), `SCHEMA.md`
  (relative protocol link, modes) and `tests/test_stages_dryrun.py`. New: `runmode.py`, `verify/` and two new
  test files.
- The release tree's source hashes therefore **differ from those recorded in the run's source receipt**.
  Generator draw order, estimators, allocator, ledger, metrics, bootstrap and gates are unchanged.
- Retained run digests (SHA-256 of private files, not included): frozen protocol
  `6423e48c7d53a6dad62071a712f85457564f841cbc560a87bcbcbf10b555112c`; official score receipt
  `110eea2b2562c293774311537ceb1656d357e30f3fbefd01b469581b205c6a84`. Saved arrays, fitted coefficients, traces,
  per-group rows, holdings, orders, receipts and logs are **not** included.

## Limitations

Invented price law; the hidden sign was made persistent in exactly half the design; a fixed decision rule rather
than a learned policy; one run. The test does not show how to tell in advance which world applies, that a 50/50
frequency holds anywhere, that the price model resembles equities, or that residual carry belongs in a real
strategy. No neural JEPA, policy learning, real data or trading claim.

## Citation

Balestriero, R., LeCun, Y., & Varaku, K. (2026). *Counterfactual World Models: JEPAs That Reason About "What If".*
arXiv:2611.24778v1. https://arxiv.org/abs/2611.24778v1
