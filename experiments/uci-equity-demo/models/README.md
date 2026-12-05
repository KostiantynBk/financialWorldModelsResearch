# UCI 2011 demonstration — three small learned stock-selection arms

Protocol (authority): `../PROTOCOL.md`.
Historical development demonstration only; no live trading, no confidence or superiority claims.
Built and tested on invented arrays only, then source/tests hash-locked (`PREFIT_LOCK.json`)
before any observed price was read. The original `fit_q1.py` entry point accepted only the
single sealed Q1 file (`date, stock, open, close`, all dates < 2011-04-01), refused to run
unless the lock verified, and wrote its output exactly once. **In this release export the
`fit_q1.py` command line is disabled and fails closed** before parsing arguments or touching
any path (`tests/test_fit_cli_blocked.py`); the pure fitting functions are unchanged and are
exercised only on invented fixtures. `lock.py` is retained as an archival record of the lock
procedure. A new real-data fit needs separate approval, entitled data and a new protocol.

## Files
| File | Role |
|---|---|
| `uci_core.py` | features, standardize, closed-form ridge, 25-candidate policy class, exact post-cost rebalance, two-step reward, tie rule |
| `active_models.py` | inference API `weights(capsule, arm, opens_so_far, closes_so_far, tickers)`; `load_capsule(path, expected_sha256)` |
| `fit_q1.py` | CSV validation, split flags (report only), fit functions, capsule/receipt writer; CLI disabled in this export |
| `lock.py` | runs tests, writes `PREFIT_LOCK.json` (SHA-256 of every source/test file) |
| `tests/` | 27 original tests on invented data + 6 export tests for the blocked CLI |

## Inference schema (for the ledger author)
```
from active_models import load_capsule, weights
cap = load_capsule("fit_q1/capsule.json", expected_sha256=<capsule_sha256 from FIT_RECEIPT.json>)
w = weights(cap, arm, opens_so_far, closes_so_far, tickers)
```
- `arm` in `{"DIRECT", "REPLAY", "IMAGINE"}`.
- `opens_so_far`, `closes_so_far`: float arrays shape `(weeks, n)`, rows = UCI week labels in date
  order from the first Q1 week through the decision week t inclusive; columns = `cap["tickers"]`
  (alphabetical). Same row count; decision at `closes_so_far[-1]`. Never pass later rows.
- `tickers`: must equal `cap["tickers"]` exactly.
- Returns 1D float64 length n, each ≥ 0, sum ≤ 1: target fraction of post-cost NAV `v` for each
  stock at the next week's open; cash residual. Every call returns an explicit target (no HOLD):
  the ledger rebalances to it with `v = V − 0.001·Σ|w_i v − old_i|`. All-zero = liquidate to cash.
- Fewer than 5 weeks of history → all cash (never occurs with the 12-week Q1 warm-up).

## Method (as fitted, once, on Q1 only; float64; no seeds, no randomness)
Weeks indexed t = 0.. in Q1. Per-stock features at completed t ≥ 4:
`F = (log(C_t/C_{t−1}), log(C_t/C_{t−4})/4, log(C_t/O_t))`. Each fit standardizes on its own Q1
rows (population SD, SD ≤ 1e−12 → 1). Ridge: SSE + 30‖slope‖², unpenalized intercept, closed form.
No ticker-specific terms; ties go alphabetically.

- **DIRECT** — pooled rows t ≥ 4 with t+2 in Q1; target `log(O_{t+2}/O_{t+1})`. Live: top five
  forecasts strictly > 0.002 at 20% each; empty slots cash. Direct forecast, not a world model.
- **Policy class shared by REPLAY and IMAGINE** — always-cash plus 24 rules
  `score = dir·log(C_t/C_{t−L})/L`, L∈{1,4}, dir∈{+1,−1}, K∈{3,10}, θ∈{0, .0025, .005};
  1/K NAV in each of up to K names with score > θ. Episodes: every Q1 start t ≥ 4 with t+2 in Q1;
  1.0 cash; decide at C_t → fill O_{t+1}; decide at C_{t+1} from then-present history → fill O_{t+2};
  mark at C_{t+2}; 10 bp per dollar traded; reward = final dollars − 1; starts weighted equally.
  Tie (≤1e−12): cash, then product order L, dir, K, θ as listed.
- **REPLAY** — picks the candidate with the highest mean recorded reward.
- **IMAGINE** — joint transition model: multioutput pooled ridge of `(log(O_{t+1}/C_t), log(C_{t+1}/O_{t+1}))`
  on F, rows t ≥ 4 with t+1 in Q1. Residual matrix saved per training date (all stocks × 2 outputs,
  uncentered by name). Imagined week = conditional centres at the current (possibly imagined)
  history + one whole residual date; two steps; all ordered residual-date pairs enumerated, common
  paths for every candidate; real history only through t. Score = 0.5·recorded mean + 0.5·model
  mean; same tie rule. If REPLAY and IMAGINE pick the same rule, that is reported as a tie.
- The chosen rule is deployed for all evaluation weeks with its own continuous book.

Expected counts for 12 Q1 weeks × 30 stocks: DIRECT 180 rows (6 signal weeks), transition 210 rows
(7 residual dates), 6 episode starts, 49 branches per start, 294 per candidate, 7,350 total.
In-sample Q1 scores are audit material, never results.
