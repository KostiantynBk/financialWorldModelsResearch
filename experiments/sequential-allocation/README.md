# Sequential allocation: exact headroom checks before any learning

**Status: closed, no-go.** These are invented, exact calculations. No market data, fitted model, RL agent,
sampling or Arena change is involved. They answer one question: is there enough room for a learned market model to
beat simple, equally informed rules when entering a position is worth more if you can exit cheaply later? On the
fixed fixture, **no**: the known-law optimum beats the simple pooled planner by **0.19978 bp per episode**, below
the predeclared 1 bp gate. Procedure: [PROTOCOL.md](PROTOCOL.md).

Python 3.10+, standard library only; runs offline.

```bash
cd experiments/sequential-allocation
python -m unittest discover -s tests -v              # 8 tests on fabricated parameters (< 1 s)
python -I two_decision_check.py                      # Step A: 27 non-anticipative policies (recorded cells)
python -I gate0_exact.py                             # Step B: six-decision exact gate, author solver
python -I verify_sequential_allocation_gate0.py      # Step B: independent exact solver (JSON)
python -I -B verify_joint_downside_book.py           # Step C: fixed-equity bookkeeping audit (JSON)
```

The last four commands reproduce the recorded study cells. They were **not** rerun for this release; the values
below are the historical, independently audited outputs. The unit tests check the same code on fabricated
parameters only.

## Results (date-independent, exact)

**Step A — two-decision illustration** (q = ½; percentage points of fixed notional; 27 policies enumerated)

| Cost per unit per side | Best precommitted | Best feedback | Enter, exit if fading | Clairvoyant bound (infeasible) | Best feasible policy (w₀, w₁ᴾ, w₁ᶠ) |
|---|---:|---:|---:|---:|---|
| 0.6 | 0.0 | **+0.3** | +0.3 | +0.4 | (1, 1, 0) |
| 0.8 | 0.0 | **0.0** | −0.1 | +0.2 | (0, 0, 0) |

Contingent trading beats a fixed schedule at the lower cost, but a simple threshold rule already attains the
optimum. Hindsight path-by-path selection overstates the value, and at c = 0.8 it flips the entry decision.

**Step B — six-decision fixed-notional gate** (expected net bp per six-interval episode)

| Arm | Exact | Net | Gross | Fees |
|---|---|---:|---:|---:|
| (a) Bayes belief-state DP | 619989/50000 | **12.39978** | 32.07678 | 19.677 |
| (b) Pooled-law planner | 61/5 | 12.20000 | 34.2 | 22.0 |
| (c) Sign-following | 11 | 11.00000 | 36.0 | 25.0 |
| (d) Cash | 0 | 0 | 0 | 0 |

- (a) − (b) = **9989/50000 = 0.19978 bp** ⇒ **gate (> 1 bp) fails; stop.** Bayes and pooled differ on 14 of 64
  sign paths (true probability 0.11615), always first at decision t = 4 after a sign change history.
- Controls pass: indistinguishable types give (a) = (b) = 61/5 with no policy difference; no directional signal
  gives (a) = cash = 0 while sign-following loses 25 bp to costs.
- The author's rational DP and a separately written solver agree exactly (DP root = forward evaluation).

**Step C — fixed-equity structural check** (one period; fee 0.30% per leg; ±10% fair shock; satellite starts 50/50)

| Share of satellite in B | Δ mean net simple return vs HOLD | Δ expected net log growth vs HOLD | One-period return SD |
|---|---:|---:|---:|
| 50% (HOLD) | 0 | 0 | 5.00% |
| 75% (partial hedge) | −7.49 bp | **+1.88 bp** | 2.50% |
| 100% (full switch) | −14.96 bp | **−2.45 bp** | 0.015% |

Both trades reduce mean dollars after fees. Only the partial hedge improves expected log growth. A classical planner
given this known two-outcome law makes the same choice, so **no learned dynamics are needed**. This is a
one-step portfolio choice, not sequential RL.

## Conclusions and scope

1. On this fixture, inferring the hidden persistence is worth about 0.2 bp per episode (about 1.6% of the Bayes
   value). A type-blind planner, or even plain sign-following, captures almost all of the value. **No world-model or
   RL headroom exists by the predeclared criterion.** No model was trained, and the world was not modified to pass.
2. The ability to adapt must not be reserved for the world model: simple feedback rules are legitimate comparators.
3. Results concern exact expectations under invented laws. They are not market evidence, an Arena score or a claim
   that world models cannot help elsewhere.

## Provenance and release differences

| File | Source | Difference from source |
|---|---|---|
| `gate0_exact.py` | author's six-decision solver | One docstring line: the reviewer's private session name is replaced by "the independent reviewer". Code unchanged. |
| `verify_sequential_allocation_gate0.py` | reviewer's independent solver | None. |
| `verify_joint_downside_book.py` | reviewer's fixed-equity audit | None. |
| `two_decision_check.py` | **new for the release** | The recorded two-decision check had no script. This one enumerates the same 27 policies and emits the recorded JSON fields plus `probability_persistent` and `_exact`. |

Known limitation: `gate0_exact.make()` hard-codes the pooled retention at 0.70 (the mean of the recorded 0.90 and
0.50). With other retentions, use the independent solver's pooled arm. Hashes of every file and source are in
the release manifest kept outside Git.
