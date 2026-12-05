# Learned allocation: an agent that learns its own stock/cash weights (synthetic only)

This is the first continuous-weights study. A small neural actor receives a **$10,000** cash
budget and chooses its own long-only stock and cash weights directly: no menu of written
formulas, no prescribed holdings and no stock labels. Two arms receive identical policy
budgets:

- **R** trains on recorded price continuations only.
- **I** is identical, except that some continuations come from a learned world model of
  joint opening-gap and open-to-close shocks.

An independent Decimal ledger (`evaluation/`) scores each frozen policy against cash and
equal-weight buy-and-hold, on the same invented panel and with the same fee.

**Status.** Every price in this study is invented. The code refuses external price files and
does not handle real-market features such as dividends, splits, delistings, missing quotes or
calendars. It is **not** a real-data or trading tool and makes no market claim.

## Results (44 synthetic accounts, after fees)

See [results/RESULTS.md](results/RESULTS.md) for the full table, audit figures and caveats.
The per-account file is [results/whole_account_summary.csv](results/whole_account_summary.csv).

- **Planted opportunity:** both learners found the planted opportunity, ending at $21.4k–$23.4k from $10k vs $10.7k–$11.7k for buy-and-hold. Model assistance helped on one draw and hurt on the other.
- **Rising markets:** passive buy-and-hold beat both learners on both draws.
- **Higher fee:** at a 0.5% fee, neither learner bought, while buy-and-hold reached $19,253.93. The two-decision training reward can miss the benefit of long holding; this is not established as the cause of the all-cash outcome.
- **Falling markets:** both learners stayed in cash ($10,000 vs $5.8k–$6.2k passive).
- **Noise and changing volatility:** mixed outcomes.
- **Evidence:** two market seeds per setting and one shared initialization. This gives no significance claim.

## Layout

| Path | Contents |
|---|---|
| `src/learned_allocation/` | Sparsemax simplex, exact differentiable self-financing ledger, causal features, permutation-equivariant actor, causal world model with a per-name-centered joint innovation bank, synthetic markets, matched R/I trainer, frozen evaluator, checkpoint adapter, and the disabled file reader |
| `tests/` | 46 tests: ledger vs an exact-rational reference, simplex, actor, world-model causality, matched training, positive controls, adapter and reader guards |
| `evaluation/laeval/` | Independent evaluator: 60-digit Decimal primary ledger, float64 cross-check, panel validation, baselines, fee lock, frozen-run adapter, CLI |
| `evaluation/tests/` | 94 tests, including the external-reader release guard, fee lock and adapter |
| [IMPLEMENTATION.md](IMPLEMENTATION.md) | The implementer's original technical README (timeline, accounting, world model, matched budgets, limitations) |
| [evaluation/USAGE.md](evaluation/USAGE.md) | Evaluator contract: action convention, report fields, fee lock, release guard |
| `results/` | Aggregate dollars only |

## Run the tests (offline, invented data only)

The tests need Python ≥ 3.10, NumPy, PyTorch (CPU is enough) and pytest. They were verified
with Python 3.14.3, NumPy 2.4.2, torch 2.12.0+cpu and pytest 9.1.0. No network access is
required and no data file is read. Settings `PYTHONDONTWRITEBYTECODE=1` and
`-p no:cacheprovider` keep the tree clean.

```bash
cd experiments/learned-allocation
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests -q -p no:cacheprovider              # 46 passed (~1 min)
cd evaluation
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests -q -p no:cacheprovider              # 94 passed
```

Only these fixture tests are offered. The test suites train tiny actors on small invented
arrays, which is what checks the code. **This README gives no study-run command.** With CLI
defaults, `learned_allocation.run_synthetic` performs a full study-sized training run, not a
smoke test.

The 11 audited settings were the five scenarios × two market draws (`_m1`, `_m2`), plus
the first rising draw repeated at a 0.5% fee (`drift_up_fee50bp`). Their budget was 1,000
sessions, 700 for training, 400 updates × 64 and horizon 2. The exact per-run configurations
were recorded in each run's `report.json`, which is not shipped. The audited checkpoints and
results are not replaced by any new run.

## Safeguards built into the code

- **External-reader guard:** `learned_allocation.reader.read_panel`, `laeval.panel.SyntheticPanel.load` and `laeval.cli --panel` refuse **before touching the path** (no open or stat), whatever the file name, provenance text or flags. In-memory validators check structure only, not provenance.
- **Fee lock:** the evaluator requires the fee rate recorded in both arm configs and both checkpoints to be present, finite and identical. Otherwise it raises `FeeConfigError` before scoring, and the single rate is applied to every account. Nothing is defaulted.
- **Frozen evaluation:** parameters are hash-checked before and after evaluation, and evaluation imports neither the world model nor the trainer.
- **Clock checks:** decision k sees only sessions before k. Actions never move prices.
- **Not a sandbox:** `--policy module:factory` plugins run arbitrary local code.

## Export deltas

- **All `.py` files** under `src/`, `tests/`, `evaluation/laeval/` and `evaluation/tests/` are byte-identical to the reviewed originals.
- **`IMPLEMENTATION.md`** is the implementer's original `README.md`, renamed and otherwise unchanged. Its "synthetic smoke" command runs `run_synthetic` with CLI defaults, which is the full study-sized budget, not a quick smoke test. That command is not part of this release's instructions. Its note that "`evaluation/` … is not part of this package" refers to authorship; the independent evaluator is included here deliberately.
- **`evaluation/USAGE.md`** had one internal session identifier removed, and its line endings were normalized to LF.
- **`README.md`** (this file) and **`results/RESULTS.md`** are new summaries written for this export.
- **Not exported:** checkpoints (`actor_*.pt`), run reports, freeze and guard receipts, scorer traces, the navigator's independent verification scripts (they read the frozen checkpoints), and the three excluded partial reruns.

No research figure was changed.
