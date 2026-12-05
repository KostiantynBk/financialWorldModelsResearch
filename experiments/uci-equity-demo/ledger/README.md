# UCI weekly demo — ledger and rules

Stdlib + NumPy only. No network, no price rows touched; all tests use fabricated
2099-dated panels with invented tickers. Governing protocol:
`../PROTOCOL.md`; official parameters in
`params_uci2011.json` (MOM 20% fixed slots, eval start label 2011-04-01, full-file
CASH/EWH supplement from the first available open, 35% large-move flags, arms
DIRECT/REPLAY/IMAGINE). Where the text below says *default*, the params file governs.

**Protocol additions:** `large_move_flags` (|move| > 35% close→close, open→open, or
prior close→next open; flag only, never correct) → `review_flags.json` and
`review_required` in the manifest; per-strategy perturbation clock audit in the same
file; `mean_postfill_equity_exposure/dollars`; `--models-dir/--capsule/--capsule-sha256`
calls `active_models.weights(capsule, arm, opens_so_far, closes_so_far, tickers)` with
rows from the first training week through the decision close (target fractions only);
`scripts/smoke_model_api.py` exercises the model author's real code on fabricated data.

## Layout
| Path | Purpose |
|---|---|
| `src/uci_ledger/data.py` | Strict CSV parser `date,stock,open,close[,quarter]`; balanced panel; Q1/Q2 split/combine |
| `src/uci_ledger/ledger.py` | Self-financing fill solver `v = V − k·Σ|w_i v − old_i|`, account, drawdown |
| `src/uci_ledger/engine.py` | Clock-correct rollout, `PolicyContext`, marks, logs, summary |
| `src/uci_ledger/baselines.py` | CASH, EWH, MOM |
| `src/uci_ledger/orders.py` | Order-file schema `uci-demo-orders/v1`, replay audit, perturbation audit |
| `src/uci_ledger/report.py` | Per-strategy CSV/JSON logs |
| `scripts/run_demo.py` | Runner; official runs require `--freeze RECEIPT` |
| `scripts/freeze.py` | Runs tests, hashes `src/ scripts/ tests/` → receipt |
| `tests/` | 81 fabricated tests incl. independent Fraction-exact ledger and rational fill solver |

## Rules as implemented
- **Input**: only `date,stock,open,close` (+ optional `quarter`, must match date). Any other column (e.g. `next_weeks_open`) → error. Plain positive decimals only (`$` rejected). Dates `YYYY-MM-DD` or `M/D/YYYY`. Duplicates, missing or new symbols in any week → error. Weeks sorted by date, symbols sorted. Quarter = calendar quarter of the date.
- **Opportunity set**: symbols of the training file; evaluation file must have the identical set and start strictly after training.
- **Clock**: decision for fill week *t* is made at the close of week *t−1*; the policy sees read-only copies of opens/closes for weeks 0..*t−1*, its own cash/shares, `last_close_value`, `decision_number`. It never sees week *t* open or later.
- **Decision**: `"HOLD"` or target weights (mapping symbol→w, missing = 0, or length-N vector); w ≥ 0, Σw ≤ 1 (cash residual). Σw in (1, 1+1e-12] is rescaled (float repair); otherwise rejected. `None`/other strings rejected.
- **Fill**: at week *t* open; fee *k* per side on actual traded notional (default k = 10 bp); fractional shares; no borrowing, dividends, interest or other flows. Exact piecewise-linear root, bisection cross-check (1e-10 rel), self-financing and cash identities asserted on every fill. HOLD never trades.
- **Marks**: `initial` (cash at decision time) then per week `open_pre`, `open_post`, `close`. Final value = last close (no terminal sale). Max drawdown over all those marks; no intraweek lows.
- **Primary window**: every strategy starts with initial cash at the last training close; fills over all evaluation weeks.
- **Secondary** (`--secondary-full`): labelled `secondary_fullfile_nonlearned`; *default* first fill at week index 1 (decision at week-0 close).

## Baselines
- **CASH**: always HOLD.
- **EWH**: first decision 1/N in every symbol, then HOLD.
- **MOM**: score log(C_t / C_{t−4}) at the decision close; keep strictly positive; sort score desc, ticker asc; up to 5; *default* `equal_selected` = 1/k for k chosen (alternative `fixed_slot` = 1/5 each, rest cash); none positive → all-cash target; TARGET re-issued weekly (drift traded back at a fee). With < 5 closes available → HOLD (only matters for the full-file reference).

## Model interface
`--model NAME=path/model.py:factory` — `factory(train_panel)` gets ONLY training weeks (a `Panel`: `symbols, dates, quarters, opens, closes`), returns `policy(ctx)`. Or a precommitted order file `--orders NAME=path.json`:

```json
{"schema": "uci-demo-orders/v1", "strategy": "NAME", "symbols": ["AAA", "..."],
 "decisions": [{"decision_date": "YYYY-MM-DD", "fill_date": "YYYY-MM-DD",
                "action": "TARGET", "weights": {"AAA": 0.25}},
               {"decision_date": "...", "fill_date": "...", "action": "HOLD"}]}
```
Exactly one decision per evaluation week, dates must equal (previous week, fill week). No other keys.

## Audits and their limits
- `replay_audit`: re-runs a frozen callable clock-correctly and requires identical decisions to the order file.
- `perturbation_audit`: replaces rows ≥ *t* and requires unchanged decisions for fill weeks ≤ *t*. Catches engine/context leaks (tested with a simulated off-by-one) and non-determinism. **It does not catch a policy that reads prices out of band** (file, global, captured object) — tested and documented. Python is not a sandbox; that gap needs input separation, code review or precommitted orders.

## Outputs per strategy
`decisions.csv`, `fills.csv` (per stock: target weight, shares/notional before & after, traded notional, fee, filled weight of post- and pre-fee value), `marks.csv`, `holdings.csv` (cash, shares and weights at each close), `summary.json`; plus `results_summary.csv` and `run_manifest.json` (input/param/source/receipt hashes, versions, times).

## Archival runner (not a rerun workflow)

`scripts/run_demo.py` and `scripts/freeze.py` are kept with unchanged behavior as the record of how the
single official evaluation was gated: an official run refuses to start without a matching
freeze receipt, and `--unfrozen-fabricated-test` refuses any data dated before 2090. This
release does not ship the data, receipts or fitted model and gives no instructions for a
real-data run. Repeating or extending the historical evaluation would need separate approval,
entitled data and a newly frozen protocol. Offline checks for this export:

```
python -m pytest tests -q -p no:cacheprovider          # fabricated 2099-dated panels
python -I scripts/smoke_model_api.py --models-dir ../models   # invented data only
```
