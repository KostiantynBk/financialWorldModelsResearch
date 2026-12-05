# Matched selloff pilot — did practice in a learned market help a $10,000 investor adapt? (synthetic)

**Synthetic only; completed once on 4 December 2026 and independently replayed by a separate auditor.** No real
stocks, prices, broker or trades. **Answer: no demonstrated benefit.** This folder holds the complete learner
(features, kNN joint world model, actor, training, kept-in-kind ledger, direct forecaster), the external invented
market, comparators, evaluator, Decimal reference ledger and bootstrap. It also includes independent verifiers and
portable fixture tests. The frozen design is [PROTOCOL.md](PROTOCOL.md); the learner's locked choices are in
[learner/PREFIT_ADDENDUM.md](learner/PREFIT_ADDENDUM.md).

This is an investing analogue inspired by §4.4 of Balestriero, LeCun & Varaku (2026). It changes the *training
examples* of a learned investor; the separate [counterfactual-correction tests](../counterfactual-correction/README.md)
change a forecast at decision time. It neither reproduces the paper's physical JEPA method nor refutes its results.

## Question and design

Three otherwise identical small actors choose a **kept fraction** of the current book plus new stock/cash weights
for five anonymous stocks. They have 60 decisions from $10,000 cash, pay 0.10% of actual stock notional traded, and
use no leverage, shorting, interest or final sale. They differ only in their training examples:

- **R**: recorded synthetic histories only;
- **I**: in half the examples, the last two of 20 transitions are replaced by joint moves from a 32-nearest-history
  model conditioned on recent surprise, volatility, breadth and co-movement (learned only from a separate fit
  library);
- **U**: the same replacement, but with whole dates drawn without regard to recent history (attribution control).

Same parameterization, initial weights (seeds 17/29/53), optimizer, anchors and 192 updates × 48 examples × 20
decisions. The actors maximize undiscounted net whole-account dollars. Comparators: cash, buy-and-hold, a
volatility-scaled equal-weight book, a separate direct five-session return forecaster (**D**), and two equal-stock
books matched to I's announced or fixed training exposure.

The external test market had 96 independent matched groups × 5 paths: **P** (selloff then 15 sessions of stress
and negative drift, then recovery), **O** (selloff then quick recovery), **C** (calm), and **P0/O0** (risk-only
controls). All shocked paths are identical through the selloff close. Initial stock losses of 6.35%–8.60% lay
beyond anything in training.

## Code

| Folder / file | Role |
|---|---|
| `learner/src/adapt_policy_np.py` | Deployment policy (NumPy): 12-session window features, actor and direct-forecast inference |
| `learner/src/adaptsel/fitlib.py` | Fit-library estimates: auxiliary constants, kNN world (keys/outcomes), direct ridge forecaster, comparator constants |
| `learner/src/adaptsel/branches.py`, `train.py`, `actor_torch.py` | Per-seed draws, I/U synthetic branch construction, training loop, small Torch actor (sparsemax simplex output) |
| `learner/src/adaptsel/ledger_torch.py`, `ledger_np.py` | Kept-in-kind self-financing ledger (Torch: a verbatim copy of `experiments/learned-allocation` audited ledger; NumPy mirror) |
| `learner/src/adaptsel/replay.py`, `config.py`, `hashing.py` | Training-library replay diagnostics; the complete locked configuration; source hashing |
| `learner/src/run_once.py`, `make_lock.py`, `check_capsules.py` | Official one-shot training, prefit lock, capsule self-check (**archival only**) |
| `market/src/adaptmkt/generator.py` | Invented market law; training libraries and severe matched evaluation panel (PCG64, frozen draw order) |
| `market/src/adaptmkt/ledger.py`, `ledger_ref.py` | Vectorized kept-in-kind ledger; 50-digit Decimal reference replay |
| `market/src/adaptmkt/comparators.py`, `host.py`, `scorer.py`, `stats.py` | Comparators, isolated policy host, evaluation loop and metrics, paired group bootstrap and screen |
| `market/src/adaptmkt/make_libraries.py`, `freeze_scorer.py`, `run_eval.py` | Official library generation, scorer prefreeze, one-shot evaluation (**archival only**); `run_eval.evaluate()` is portable |
| `market/EVAL_OUTPUT_SCHEMA.md` | Layout of the evaluator's outputs (no outcomes inside) |
| `verify/independent_core.py` | Independent dollar ledger, summaries, grouped bootstrap and gate (shares no code with either implementer) |
| `verify/verify_law.py` | Independent check of the severe-panel law and of identical pre-fork decisions |
| `verify/feature_equivalence.py` | Train/deploy feature equivalence on any price tape |

## Results of the completed run (primary = ½ P + ½ O within each of 96 groups; three seeds weighted equally)

All dollars are **realized hypothetical dollars** of separately financed synthetic accounts, with fees already
deducted. "Max decline" is the peak-to-trough drop over the initial cash and each session's pre-fill open,
post-fill open and close.

| Strategy | Mean ending | Net P&L | Fees | Mean max decline | Worst max decline | Mean stock exposure at close |
|---|---:|---:|---:|---:|---:|---:|
| I: practice conditioned on recent history | $9,551.65 | −$448.35 | $23.19 | 9.36% | 22.74% | 80.66% |
| R: recorded training only | $9,554.71 | −$445.29 | $23.43 | 9.38% | 22.73% | 81.32% |
| U: practice independent of recent history | $9,580.95 | −$419.05 | $21.24 | 9.63% | 22.76% | 86.38% |
| Buy all five equally once, then hold | **$9,608.31** | −$391.69 | $9.99 | 10.59% | 22.74% | 100.00% |
| Equal stocks, volatility-scaled exposure | $9,459.82 | −$540.18 | $21.71 | 8.79% | 12.83% | 58.67% |
| D: separate direct five-session forecast | $9,498.69 | −$501.31 | $28.70 | 9.87% | 15.02% | 69.70% |
| Cash | $10,000.00 | $0.00 | $0.00 | 0.00% | 0.00% | 0.00% |
| Equal stocks at I's announced exposure each day | $9,549.80 | −$450.20 | $24.15 | 9.37% | 22.73% | 80.66% |
| Equal stocks at I's fixed training-only exposure | $9,634.86 | −$365.14 | $11.15 | 9.80% | 22.73% | 92.21% |

| Path after the common history | I | R | U | Buy and hold |
|---|---:|---:|---:|---:|
| P: prolonged stress | $9,458.31 | $9,463.06 | $9,461.01 | $9,430.38 |
| O: one-off selloff, quick recovery | $9,644.98 | $9,646.37 | $9,700.88 | $9,786.24 |
| C: calm, no selloff | $10,482.34 | $10,482.90 | $10,475.15 | $10,486.20 |
| P0: selloff then higher risk, ordinary expected return | $9,570.24 | $9,575.09 | $9,648.24 | $9,751.82 |
| O0: selloff then ordinary risk and return | $9,614.77 | $9,616.03 | $9,653.42 | $9,703.57 |

**Predeclared screen (90% paired percentile intervals, 5,000 resamples of the 96 whole groups): failed.**

| Required condition | Observed | Passed? |
|---|---:|:---:|
| Lower 90% bound of I − R > +$25 | −$3.07 [−$4.41, −$1.75] | No |
| Lower 90% bound of I − U > +$25 | −$29.30 [−$43.68, −$14.88] | No |
| I's mean max decline no worse than R's by more than 1 pp | I 0.012 pp lower | Yes |
| One-off mean I − R ≥ −$50 | −$1.39 | Yes |

- **Selloff reaction.** Two of the three I investors (seeds 17 and 53) went to 0% stocks on the first decision
  after the selloff and stayed there for six decisions in every shocked branch, including quick recoveries. The
  third (29) stayed fully invested. The 33.33% average is not a hedge any investor chose. R behaved almost
  identically.
- **The initial loss was not avoidable.** At the selloff close, before any responsive trade could fill, mean
  wealth was $9,364.48 (I) vs $9,365.29 (R). From there to the end, I − R was −$2.25 [−$3.55, −$1.02].
- **Per-seed contrasts.** I − R: −$7.03, +$0.95, −$3.12. I − U: −$2.30, −$1.11, −$84.50; most of that gap comes
  from one initialization. This is not evidence that blind simulation is generally better.
- **Separate comparisons.** I beat D by $52.96 [+$10.06, +$97.10] and the volatility-scaled book by $91.82
  [+$74.66, +$109.37], but trailed buy-and-hold by $56.66 [−$94.09, −$18.30]. These wins cannot be credited to
  simulated practice, because R did slightly better than I.
- **Exposure decomposition.** An equal-stock book at I's daily announced exposure ended $1.85 below I. Using I's
  changing rather than fixed training exposure cost $85.06 [−$117.68, −$51.14]. Both mix exposure, timing and fees;
  neither is a pure selection or timing estimate.
- **Prediction vs realized dollars.** D forecasts returns, R learns actions from realized examples, and I uses a
  model during training only. Only realized hypothetical dollars are compared. There is no execution-savings claim,
  and no held-out likelihood leaderboard.

Each policy/benchmark had its own cash and shares: 19 variants × 480 paths = 9,120 whole accounts. An auditor
independently reconstructed 259,200 neural actions, every account's stock/cash/fees and all 1,650,720 marked values.
The scorer's Decimal reference agreed to under 10⁻¹¹ dollars. Before evaluation, learner drafts v1/v2 were
superseded (a window-alignment fix plus parity tests), and an evaluator grouping bug for the seedless D comparator
was fixed on fabricated policies. There were no outcome-driven repairs, selection or reruns.

## Portable offline tests (fabricated fixtures only)

Requires Python ≥ 3.10, NumPy, pytest, and a CPU build of PyTorch for the learner. No network or study data.

```bash
cd experiments/matched-selloff
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider                      # 11 release tests (verifiers + guards)
(cd market  && PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests)  # 24 market/evaluator tests
(cd learner && PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests)  # 26 learner tests
python verify/independent_core.py                                                        # independent ledger self-test
```

The market tests use invented seeds 11–13 and fabricated policy capsules, including sandbox-escape attempts. The
learner tests use fabricated Gaussian tapes (seeds 4242, 777, 515, 31, 32) and a planted −6% shock tape. The release
tests check the independent ledger against the Decimal reference, the severe-panel law on a seed-13 panel, and
train/deploy feature equivalence on a fabricated tape. They also check that every official entry point refuses to
run without an archival opt-in.

## Archival-official mode (not authorized by this release)

The completed run used market seeds 19017 (fit library, 192 episodes), 29017 (actor library, 240) and 39017
(evaluation, 96 groups), plus bootstrap seed 49017.

- `generator.generate_training_library` and `generate_eval_panel` refuse those seeds unless called with
  `allow_official=True`; the default `generate_eval_panel()` call is refused.
- `make_libraries.py`, `run_eval.py`, `make_lock.py` and `run_once.py` refuse to start without
  `--archival-official-rerun`. They also still demand their original chain: the frozen plan hash, prefit
  lock/receipt hashes, a separately hashed evaluation release and unchanged source hashes.
- The sanitized [PROTOCOL.md](PROTOCOL.md) hashes to `75874aba…0093`, not the frozen
  `c187009e…0be6`, so it is refused as the plan.
- All outputs go to explicit directories.

A rerun would reproduce the same synthetic study; it is not new evidence and needs separate approval.

## Release changes and provenance

- **Unchanged** algorithm files (byte-identical to the code that ran): every file under
  `learner/src/adaptsel/`, `learner/src/check_capsules.py`, all learner tests,
  `market/src/adaptmkt/{__init__,comparators,host,ledger,ledger_ref,scorer,stats,freeze_scorer}.py`, all market
  tests and `market/EVAL_OUTPUT_SCHEMA.md`.
- **Changed**:
  - `generator.py`: official-seed guard and `allow_official` keyword; draw order and law unchanged.
  - `make_libraries.py` and `run_eval.py`: archival flag; `allow_official=True` passed through.
  - `make_lock.py`: hard-coded repository and plan paths replaced by `--plan`, `--repo` and `--out-dir`;
    archival flag; the lock records the plan's file name only.
  - `run_once.py`: `--out-dir` instead of writing into the package; archival flag.
  - `adapt_policy_np.py`: one docstring line. Because capsules embed this file as `policy.py`, its hash
    differs from the deployed capsules'.
  - `PREFIT_ADDENDUM.md` and `PROTOCOL.md`: references sanitized.
  - `verify/*`: docstrings; `feature_equivalence.py` turned into an importable function that takes any tape.
  - New: `tests/`, `pytest.ini`, this README.
- `verify/independent_core.py` and `verify/verify_law.py` come from the navigator's independent audit;
  `feature_equivalence.py` comes from the evaluator's own audit folder. The navigator's other verifiers read
  private study arrays and are not included.
- Retained run digests (SHA-256 of private files, not included): frozen plan
  `c187009e5b88c77d3b8011c6841da08546d99a2b26b8fea978e3cb7a78c50be6`; learner prefit lock v3
  `486630a129880e8d607dd6bb3cb306121063c9a585d38426ea5b14118ba8f636`; learner run receipt
  `65efb5c7e49230052203253a503ea316de733e179972618bb310740766067ed9`; scorer prefreeze
  `242b2f5f5959643a8f144618decef9e652ac1c63e7e7df3c95d27c70864aaff4`; official evaluation run receipt
  `24ebb17942013f11eae8cf835269dd5456faa90dd3636428e17e7e18f4dd5abd`. Training libraries, the evaluation panel,
  capsules/weights, traces, per-account rows, receipts and logs are **not** included.

## Limitations

Invented price law with designed branch frequencies and a deliberately severe test. Small CPU actors trained on
one pair of libraries with three initializations; intervals are conditional on these draws, not real-market
uncertainty. The training reward was undiscounted dollars, not drawdown or log wealth. Matched update counts did
not mean equal compute: about 51–53 CPU seconds per R actor vs 75–77 per I actor. Cash winning in a selloff-heavy
test says nothing about normal markets. One run, then stop.

## Citation

Balestriero, R., LeCun, Y., & Varaku, K. (2026). *Counterfactual World Models: JEPAs That Reason About "What If".*
arXiv:2611.24778v1. https://arxiv.org/abs/2611.24778v1
