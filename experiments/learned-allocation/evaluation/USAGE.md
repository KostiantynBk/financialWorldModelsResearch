# laeval — independent evaluator (private, synthetic only)

Deterministic dollar ledger that compares frozen learned books (R, I) with **CASH** and a
one-time **equal-weight buy-all-and-HOLD** on the *same* invented panel. It is independent
of the implementer's differentiable ledger in `../src/` (different code, Decimal arithmetic,
different root finder, plus a separate float64 cross-check ledger).

**Scope.** Accepts only panels with `scope == "synthetic-only"`, invented `SYN*` names and an
empty `events` list. It rejects (never imputes) missing/NaN/inf/non-positive quotes,
dividends, delistings, splits or any other corporate event, unknown stocks and malformed
or short/levered actions. It is **not** a market-ready tool and grants no authorization
to run any market experiment. Outputs are labelled synthetic; no real metrics.

## Commands

```bash
# from the repo root: all evaluator tests (adapter tests auto-skip without torch)
python -m pytest experiments/learned-allocation/evaluation/tests -q -p no:cacheprovider

# from experiments/learned-allocation/evaluation/
python -m laeval.cli --seed 7 --stocks 5 --decisions 20 --out <outside-repo>/report.json
python -m laeval.cli --seed 7 --policy X=my_mod:make_policy   # plugin code is NOT sandboxed
python -m laeval.cli --learned-run <dir with report.json, actor_R.pt, actor_I.pt> --out <...>
```

**Release guard (4 Dec 2026).** Raw price-file import is disabled: `SyntheticPanel.load(...)`
and `cli --panel ...` raise `PanelError` before touching the path (no open/stat/str), regardless
of file name, provenance text or flags. Allowed panel sources: `invented_panel`, in-memory
constructor/`from_json` fixtures, and frozen synthetic run directories (`--learned-run`),
whose prices are regenerated from the recorded synthetic `market_spec`. This guard does not
sandbox user plugins (`--policy module:factory` imports and runs arbitrary local code).

Write reports outside the repository (or to a git-ignored folder); they are private.

## Contract

| Item | Rule |
|---|---|
| Start | $10,000 cash at close `first_decision-1`; earlier sessions are visible history only |
| Decision k | sees opens/closes of sessions `0..k-1` (fresh read-only float64 copies) + its **own** book at close `k-1` |
| Fill | open `k`; mark close `k`; prices only from the panel — actions never move them |
| Costs | 0.1% (10 bp) of actual stock notional `|Δshares|·open`, each side; cash rate 0 |
| Shares | fractional, long-only; negative cash/shares is an error |
| End | marked at the last close; **no terminal liquidation** |
| Books | run sequentially on independent ledgers; reported in input order; no ranking or tie-break |

### Action ("sleeve-v1", agreed with the implementer)

`(keep κ ∈ [0,1], w_cash, w_stocks[N])`, `w ≥ 0`, `Σw = 1` (tolerance 1e-6, then exact
renormalisation; the residual is recorded). At open `k`: `H_i = shares_i·open_i`, `C = cash`,
`V = ΣH + C`. κ of every position and of cash is retained in kind (no trade, no fee). The rest
is reallocated: final stock $ `D_i = κH_i + w_i·Y`, cash `κC + w_cash·Y`, where `Y ≥ 0` solves
`Y + 0.001·Σ|D_i − H_i| = (1−κ)V` exactly (piecewise-linear root; not a pre-fee approximation).

* `κ = 1` (or `"HOLD"`) is a hard HOLD: zero orders after any gap.
* `κ = 0` with `w` equal to the drifted weights at the open gives zero turnover.
* The implementer's action `[a_keep, a_cash, a_1..a_N]` maps to `κ = a_keep`, `w = a[1:]/(1−κ)`.

## Report (per book)

`ending_usd`, `net_pnl_usd`, `total_fees_usd`, buy/sell/traded notional,
`turnover_sum_one_way` (Σ traded/pre-trade value), `max_decline_from_initial_usd/pct`
(over every open-pre-fee, open-post-fee and close mark), peak-to-trough drawdown,
exposure (mean/min/max at close, mean post-fill), hard-HOLD and trading counts, final shares
and cash, `float64_crosscheck_max_abs_diff_usd`, cash-identity residual. The trace has one
record per decision (prior-close value, open before/after fees, fee, close, cash, exposure,
validated action) with per-order lines (side, shares before/after, Δ, fill price, notional, fee).

## Frozen adapter

`laeval/adapter_learned_allocation.py` wraps `learned_allocation.adapter.FrozenPolicy`
(torch imported lazily). `evaluate_run_dir` regenerates the invented market from the run's
`market_spec`, checks `synthetic_X_sha256` and the checkpoint parameter hashes, evaluates
CASH / EW_BUY_HOLD / R / I over `split.eval_decisions = [start, end)` and reports the
difference from the implementer's own reported ending values.

**Fee lock.** `resolve_fee_rate` reads `arms.R.config.fee_rate`, `arms.I.config.fee_rate`, any
top-level `fee_rate` and each checkpoint's `meta.config.fee_rate`. All must be present (arm
configs), finite, in `[0, 1)` and identical, else `FeeConfigError` is raised before any
market regeneration or scoring (report conflicts are found before any file is opened). The
single rate is applied to all four books and both ledgers and recorded as
`fee_rate_each_side` in the config and in every book summary. Nothing is defaulted.

## Files

`laeval/numeric.py` (60-digit Decimal), `panel.py` (validation, factor form, invented generator),
`actions.py`, `ledger_decimal.py` (primary), `ledger_float.py` (cross-check), `runner.py`,
`baselines.py`, `cli.py`, `adapter_learned_allocation.py`; tests in `tests/`.
