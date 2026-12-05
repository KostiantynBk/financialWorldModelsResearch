# UCI 2011 equal-cash stock demonstration (historical, frozen)

This study asks a single question. Give several strategies the same **$10,000**, the same 30
real stocks, the same weekly dates and the same 0.10% trading cost. Does adding a small learned
**market model** (simulated price paths) to a policy search change the investment decision,
and what happens to the money?

- **Data:** Michael Brown, *Dow Jones Index*, UCI Machine Learning Repository (2013),
  [DOI 10.24432/C5788V](https://doi.org/10.24432/C5788V), CC BY 4.0. It contains 30 stocks over
  25 weekly observations. The 12 Q1 weeks were used for fitting and warm-up, and 13 common weeks
  (labels 1 April – 24 June 2011) for the test. The data are **not redistributed** here; see
  [results/RESULTS.md](results/RESULTS.md#attribution) for the full attribution and the changes
  we made. The package contains no instructions for obtaining or running on real data.
- **Status:** one historical demonstration, run once on 3 December 2026 and independently
  verified. It is not a blind prospective trial (the dataset's own documentation describes the
  test period), not live trading, and makes no claim of durable superiority. This package does
  **not** re-run the evaluation.

## Result in one table (13-week test, after fees)

| Strategy | Ending balance |
|---|---:|
| Cash / direct forecast / rule chosen from recorded prices only | $10,000.00 each (never bought) |
| Up to five recent winners at 20% each | $9,767.51 |
| Equal-weight buy-and-hold | $9,653.59 |
| **Same rule search plus learned price paths** | **$8,797.23** (−$1,202.77; $144.87 fees; 13.28% worst decline) |

The simulated paths changed the selected policy from cash to "three strongest four-week
momentum stocks". This was a decision change that lost money on this short window.
- [Full aggregate results and caveats](results/RESULTS.md).
- [Per-strategy aggregate CSV](results/official_aggregate_summary.csv).
- [Forensic audit of the frozen Q1 simulator](results/Q1-SIMULATOR-AUDIT.md): uncentered per-stock forecast errors made recent winners look better in training.

## Layout

| Path | Contents |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | Decision and scoring protocol, frozen before any price row was read (edited transcription; see note inside) |
| [models/](models/README.md) | DIRECT ridge forecast, the 25-rule policy class, REPLAY and IMAGINE fitting (`uci_core.py`, `fit_q1.py`; the command line is disabled), the inference API (`active_models.py`), the archival pre-fit lock (`lock.py`), 27 original tests on invented data and 6 blocked-CLI tests |
| [ledger/](ledger/README.md) | Self-financing weekly ledger, CASH/EWH/MOM baselines, the clock-correct engine, order-file and perturbation audits, the runner and freeze script, and 83 tests on fabricated 2099-dated panels |
| [results/](results/) | Aggregate dollar results and the forensic report only: no holdings, orders, price rows or fitted artifacts |

## Run the tests (offline, fabricated data only)

The tests need Python ≥ 3.10, NumPy and pytest (verified with Python 3.14.3, NumPy 2.4.2 and
pytest 9.1.0). No network access is required, and no data file is read.

```bash
cd experiments/uci-equity-demo/models && python -m pytest tests -q -p no:cacheprovider   # 33 passed (27 original + 6 blocked-CLI)
cd experiments/uci-equity-demo/ledger && python -m pytest tests -q -p no:cacheprovider   # 83 passed
python -I scripts/smoke_model_api.py --models-dir ../models   # optional: real model code on invented data
```

## Archival methods only: no real-data workflow

This package is a read-only record of methods and results. It ships no price data, fitted
model or receipts, and **it does not support or describe re-running the historical study**.

**Original study vs this export:**
- The original fit command accepted only the one sealed Q1 file and ran once after a pre-fit hash lock.
- In this export, the `models/fit_q1.py` command line is **disabled** and fails closed before parsing arguments or touching any path (tested in `models/tests/test_fit_cli_blocked.py`).
- The pure fitting functions are unchanged and run only on invented fixtures in the tests.
- `models/lock.py` and the ledger's `scripts/freeze.py` / `scripts/run_demo.py` are kept (behavior unchanged; docstring-only edits listed below) as archival records of how the single official evaluation was gated (freeze receipt required; fabricated-test mode refuses pre-2090 data). They are not offered as a rerun path.
- Any new real-data fit or evaluation would need separate approval, entitled data and a newly frozen protocol. The April–June 2011 outcome is already known and must not be used to tune or select rules.

## Export deltas

The code and tests are the reviewed versions that produced the frozen results. The changes
made for portability and privacy are:

| File | Change | Effect |
|---|---|---|
| `models/fit_q1.py` | Removed a hard-coded private path to the sealed training CSV (`ALLOWED_TRAIN_CSV`). The command-line `main()` now fails closed: it raises `SystemExit` before parsing arguments, checking or opening any path, verifying the lock or writing output. The docstring now describes archival methods. | The pure fit, validation and capsule functions are unchanged. The historical one-file fit cannot be invoked from this export (6 new tests in `models/tests/test_fit_cli_blocked.py`). |
| `models/fit_q1.py` | Changed the capsule's `"protocol"` field (written by `fit_all`) from a private path to `experiments/uci-equity-demo/PROTOCOL.md`. | Affects only capsules built from fixtures in tests and the smoke run. Fitted logic is unchanged. |
| `models/uci_core.py`, `ledger/scripts/run_demo.py`, `ledger/src/uci_ledger/model_adapter.py` | Docstrings only: replaced internal session references with relative paths. | None on behavior. File hashes differ from the historical lock and freeze receipts. |
| `models/README.md`, `ledger/README.md` | Replaced internal protocol and session references with `../PROTOCOL.md`. Replaced the run instructions with an archival description. | Documentation only. |
| `models/tests/test_fit_cli_blocked.py` | New export test: the fit command line refuses before any filesystem access and creates no output. | +6 tests |

Not exported:
- The fitted capsule and arrays, the fit receipt, `PREFIT_LOCK.json` and the freeze receipts.
- Per-week balances, decisions, fills, holdings and marks.
- The raw and split data files, the navigator's independent replay and Q1 forensic scripts (they read the raw file and fitted arrays), and data-acquisition code.

No research figure was changed.

## Limitations

- **Sample:** a single 13-week window with only six overlapping training starts. Not a power study.
- **Data:** price-only returns (no dividends, no tax), a weekly-open fill proxy and simulated friction. It is a 30-stock UCI basket, not a survivor-free market.
- **Policy class:** the learned "policy" is a choice among 25 written rules, not a learned allocation. See `../learned-allocation/` for the continuous-weights study, which used synthetic data only.
- **Python sandbox:** the perturbation audit cannot catch a policy that reads prices out of band. Python is not a sandbox.
