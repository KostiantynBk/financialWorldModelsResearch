# Test A — same order, alternative bid (synthetic)

**Synthetic only; completed once on 4 December 2026 and independently replayed by a separate auditor.** No real
orders, quotes or broker. This folder holds the complete fill model, the invented order book and matcher, the
predictor, the scorer and the bootstrap. It also includes an independent reference checker and portable fixture
tests. The frozen design is section A of [../PROTOCOL.md](../PROTOCOL.md); the umbrella summary is in
[../README.md](../README.md).

## Question

An immediate-or-cancel order to buy 100 shares was placed at a $50.00 limit and filled a known number of shares. How
many shares would have filled, and for how much cash, at **$50.01 on the same untouched sell book**? The higher limit
first takes the cheaper shares at $50.00, then pays one cent more for extra shares at $50.01. An unfilled remainder
cancels.

The model sees only a coarse public liquidity signal `x ∈ {−1, 0, 1}` and the *actual* lower-bid outcome. Hidden
depths: `L = 35 + 5x + U` shares at $50.00; total `T = 65 + 5x + W` shares up to $50.01. Under the **shared** law
`W = U` with probability 0.75 (else an independent `V`); under the **independent** law `W = V` always.

## Method (all in `src/resid_a/`)

| File | Role |
|---|---|
| `market.py` | Draws the invented primitives (PCG64, fixed call order), depths for each law, vectorized fills and design invariants |
| `matcher.py` | Independent two-level price-priority matcher in integer cents, used to validate every factual fill |
| `model.py` | Fits six cell means (qty, cash paid) for each `x × bid` cell from **one randomized factual outcome per event**; `predict` builds the three arms |
| `scoring.py` | Errors, MAE/RMSE/bias, feasibility/coherence checks, paired percentile group bootstrap, gate |
| `stage0_prefit.py` → `stage1_fit.py` → `stage2a_predict.py` → `stage2b_score.py` | Separate-process stages with write-exclusive markers and receipts. Predictions are sealed and hashed before any alternative outcome is scored |
| `guards.py`, `receipts.py` | Protocol/source/artifact hash checks and write-exclusive JSON |
| `runtime.py` | **New in the release:** explicit `--run-dir`, portable fixture mode vs archival-official mode |

Predictions for the alternative high bid:

- **BASE** = mean(high | x), with no correction;
- **FULL** = BASE + (observed low outcome − mean(low | x)). This is the paper's eq. 1 applied in observable
  units, without a JEPA encoder;
- **HALF** = BASE + 0.5 × the same residual. This is a cheap control, not fitted to evaluation truth.

## Results of the completed run (2,048 held-out matched events; paired 90% percentile intervals, 5,000 draws)

| Law | Arm | Share MAE | Share RMSE | Cash-paid MAE | Cash-paid RMSE |
|---|---|---:|---:|---:|---:|
| Shared (W = U 75% of the time) | BASE | 6.213 | 7.142 | $310.66 | $357.11 |
| | HALF | 3.988 | 5.029 | $199.42 | $251.50 |
| | FULL | **2.187** | 5.021 | **$109.35** | $251.09 |
| Independent | BASE | **6.307** | 7.229 | **$315.40** | $361.52 |
| | HALF | 6.696 | 7.964 | $334.85 | $398.30 |
| | FULL | 8.132 | 10.011 | $406.67 | $500.66 |

| Paired reduction in absolute error (positive = second arm better) | Shares | Cash paid |
|---|---|---|
| Shared, BASE − FULL (**primary**) | **+4.03 [+3.82, +4.22]** | **+$201.31 [+$191.12, +$211.10]** |
| Shared, BASE − HALF | +2.23 [+2.12, +2.32] | +$111.24 [+$106.11, +$116.07] |
| Shared, HALF − FULL | +1.80 [+1.70, +1.90] | +$90.07 [+$84.81, +$95.19] |
| Independent, BASE − FULL | −1.82 [−2.04, −1.61] | −$91.27 [−$101.79, −$80.76] |
| Independent, BASE − HALF | −0.39 [−0.51, −0.27] | −$19.45 [−$25.38, −$13.49] |
| Shared minus independent (BASE − FULL) | +5.85 [+5.58, +6.12] | +$292.58 [+$279.17, +$306.06] |

- **Gate (shared law only): passed.** The lower 90% bounds of 3.82 shares and $191.12 exceeded the pre-set
  1 share and $50.
- **Under independent liquidity the correction hurt**, as the analytic population values predict. With exact
  conditional means the share MAE is 6.24 → 2.08 under the shared law and 6.24 → 8.32 under the independent law.
  `verify/independent_reference.py --population` prints these numbers without sampling.
- 1,547 of 2,048 shared-law events drew the shared branch (H < .75), where the two liquidity states coincide by
  construction; U and V can also equal each other by chance in the remaining events. Training cell counts ranged from 1,466 to 1,519.
- Feasibility: no raw prediction exceeded 100 shares or fell below the observed lower fill. In 87 of 2,048 cases a
  FULL prediction fell slightly outside the artificial range for its signal. The largest gap between predicted cash
  and the cash implied by the predicted quantity under price priority was $0.00091 (FULL) and $0.12 (BASE).
- **Fees and drawdowns do not apply.** The cash-paid target excludes fees by design, and there is no account,
  holding period or drawdown. Test A is a pure prediction exercise.

### What these numbers are, and are not

- They measure **prediction error** for a hypothetical alternative order. At about $50 a share, the cash-paid error
  is the share error restated: `cash_err = 50.01 · qty_err + coherence_residual`.
- They are **not execution savings.** No order was sent, nothing was bought, and the test says nothing about whether
  future orders would fill more cheaply.
- **No realized dollars.** Test A has no account balance; only [Test B](../portfolio/README.md) reports realized
  hypothetical dollars.
- The shared structure was **planted**. The result verifies that the correction works when the disturbance is shared
  and hurts when it is not; it does not discover a market property.

## Portable offline tests (invented fixtures only)

Requires Python ≥ 3.10, NumPy and pytest. No network, files or study data are needed.

```bash
cd experiments/counterfactual-correction/fill
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

The 31 tests include 24 retained from the study's prefit suite, with the end-to-end test rewritten for the new
run-directory configuration. They add 5 guard tests (official seeds/sizes refused in fixture mode, archival mode
requires the frozen protocol, the released protocol's hash is refused, a mismatched prefit receipt is refused) and 2
independent-reference agreement tests. Temporary files go to pytest's own temporary directory.

Fixture pipeline from the command line (any new, empty directory):

```bash
cd src
python -m resid_a.stage0_prefit  --run-dir /tmp/resid_a_fixture   # runs the test suite, writes prefit receipt
python -m resid_a.stage1_fit     --run-dir /tmp/resid_a_fixture
python -m resid_a.stage2a_predict --run-dir /tmp/resid_a_fixture
python -m resid_a.stage2b_score  --run-dir /tmp/resid_a_fixture
cd .. && python verify/independent_reference.py --run-dir /tmp/resid_a_fixture
```

Fixture mode uses seeds 901/902/903 with 600 training events, 64 evaluation groups and 300 bootstrap draws. Its
numbers are **not** the study's results.

## Archival-official mode (not authorized by this release)

The completed run used PCG64 seeds 47101/47102/47103 with 9,000/2,048/5,000 draws. The stages refuse those values
unless **every** invocation passes `--archival-official-rerun` and `--protocol FILE` whose SHA-256 equals the frozen
run digest. The sanitized [../PROTOCOL.md](../PROTOCOL.md) has a different hash and is therefore refused. An existing
directory, lock file or receipt never switches a stage into official mode, and a prefit receipt written in another
mode is rejected. All refusals happen before any random generator is created. A rerun would re-draw the same
synthetic market; it is a reproduction, not new evidence, and needs separate approval.

## Release changes and provenance

- Unchanged from the code that produced the run: `market.py`, `matcher.py`, `model.py`, `scoring.py`,
  `receipts.py`, `__init__.py`, `tests/test_market_matcher.py`, `tests/test_model_scoring.py` and
  `tests/conftest.py`. These are byte-identical to the source files; the per-file source/release SHA-256 comparison is recorded in a locally retained packaging manifest, which is not a file in this repository.
- Changed: `config.py`, `guards.py` and the four stage scripts. Hard-coded directories were removed, and run,
  receipt, fit and evaluation locations now come from `--run-dir`. Fixture/official mode was added, and the
  protocol check now takes an explicit file. `runtime.py`, `pytest.ini`, `verify/` and the new tests are new.
  `SCHEMA.md` now uses a relative protocol link and documents the modes.
- Because sources changed, **the release tree's source hashes differ from those recorded in the run's prefit
  receipt**. The algorithms, seeds, call order, estimators and scoring are unchanged; the retained tests and the
  independent reference confirm the mechanics on fixtures.
- Retained run digests (SHA-256 of private files, not included): frozen protocol
  `6423e48c7d53a6dad62071a712f85457564f841cbc560a87bcbcbf10b555112c`; official score receipt
  `7952492c475eb67c1a2d12f32a35e2a708c043af7bf55d057db0d7b39ade53ae`. Study arrays, fitted means, receipts, the
  per-event error table and logs are **not** included.

## Limitations

Invented two-level book; zero fees; one coarse signal; six cell means rather than a learned encoder. The shared-shock
probability is fixed at 0.75 by design, and nothing here tells you in advance which law applies. One run; no
prospective execution test, no real data and no trading claim.

## Citation

Balestriero, R., LeCun, Y., & Varaku, K. (2026). *Counterfactual World Models: JEPAs That Reason About "What If".*
arXiv:2611.24778v1. https://arxiv.org/abs/2611.24778v1
