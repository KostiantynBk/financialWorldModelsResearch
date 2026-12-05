# Sequential Diversification Benchmark (SDB v0): exact gate and N = 256 RL pilot

**Status: closed.** This is a strictly synthetic study. An investor keeps a fixed number of core shares and rotates
a fully invested satellite between two baskets over three decisions. One basket tends to cushion the core, but which
one can change and is never observed. Results:

- **Gate 0** (exact, no learning): no feasible policy can beat the simple count rule by more than **0.3949 bp** per
  episode, so the investment-value question **stops** on this law (the requirement was > 1 bp). The known-law optimum
  beats never trading by 1.2835 bp, which narrowly left room for a learning test.
- **N = 256 pilot** (one training draw, two paired initializations): the RL agent trained with branches from a frozen
  learned transition model **did not pass** the predeclared screen. Branches sampled without any history beat it in
  both initializations, and the cheap count rule beat every learned policy by about 50 bp. Recommendation: **stop
  this configuration**; do not scale it.

Procedure: [PROTOCOL.md](PROTOCOL.md). Pilot specification: [pilot/PROTOCOL.md](pilot/PROTOCOL.md) +
[pilot/PRE_FIT_ADDENDUM.md](pilot/PRE_FIT_ADDENDUM.md).

## Layout and offline invocation

| Path | Contents | Requirements |
|---|---|---|
| `gate0/sdb_v0_gate0.py` | Author's exact rational / 60-digit Decimal gate-0 solver (H, F, C1, M, K, controls). | stdlib |
| `tests/test_gate0_fabricated.py` | 5 tests of the gate-0 solver under a **fabricated** law (module constants patched). | stdlib |
| `pilot/src/` | Pilot library: exact ledger, encoding and seeded streams, numpy MLP/Adam, world model, history-blind model, fitted HMM (C2), RL arms R/I/N/X, direct forecaster D, policies, decision tables, frozen-inference adapter. | numpy |
| `pilot/scripts/` | `generate_tapes.py` → `train_all.py` → `make_tables.py` → `diagnostics.py` → `freeze.py` → `evaluate.py` (exact evaluator; requires `--authorized`, a manifest and the law). | numpy |
| `pilot/tests/` | 41 tests on fabricated inputs and a fabricated law (ledger, causality, gradients, anchors, masks, law separation, guards, end-to-end smoke run in a temp dir). | numpy, pytest |
| `audit/` | Navigator's independent exact solvers and auditors: `verify_sdb_gate0.py`, `verify_sdb_n256.py` (+ `sdb_n256_table_adapter.py`), `audit_sdb_n256_capsules.py`. Hard-coded to the reviewed law; the N = 256 audits need the frozen tables/capsules, which are not released. | numpy |

```bash
cd experiments/sequential-diversification
python -m unittest discover -s tests -v                      # fabricated-law gate-0 tests (~5 s)
cd pilot && python -m pytest tests -q -p no:cacheprovider     # 41 fabricated pilot tests (a few minutes)
```

Reproducing the recorded study (**not done for this release**; only with separate authorization):

```bash
python -I gate0/sdb_v0_gate0.py           # recorded gate-0 cell (exact)
python -I -B audit/verify_sdb_gate0.py    # independent gate-0 solver (JSON)
```

To replay the pilot, copy `pilot/` to a scratch directory **outside Git**. Its scripts write tapes, capsules
(weights), tables, logs, `MANIFEST.json` and `eval/results.json` next to themselves. None of these may be
committed. Create `law/law.json` with the values in PROTOCOL.md §1 (`p_initial_A` 0.5, `p_switch` 0.1,
`p_cushion_equals_identity` 0.8, `p_core_plus` 0.5, `magnitude` 0.1). `scripts/generate_tapes.py` refuses to run
unless a preflight clearance marker file, `PREFLIGHT_CLEARED.txt`, exists in the pilot folder. Create that marker
**only after separate, explicit authorization** of a replay. It records that authorization; it is not a setup step.
It is not shipped in this repository and must never be committed. Likewise, `scripts/evaluate.py` reads the law only
with `--authorized` and a matching `MANIFEST.json`. Then run the scripts in the order of `pilot/PROTOCOL.md` §8. The
seeds are fixed, so this would redraw the same data; it is a rerun of the official study. The original run used
Python 3.14 and numpy on CPU.

## Gate 0 results (exact; 16,384 observable paths)

| Policy | Expected net log growth, bp / episode | Gain over never trading, bp |
|---|---:|---:|
| H — never trade (initial holdings drift) | −37.8371 | 0 |
| F — restore 50/50 at every decision, paying fees | −38.4613 | −0.6242 |
| C1 — count the last four cushions; trade only when worth the fees | −36.9485 | +0.8886 |
| M — known law, infer hidden state, one step at a time | −36.8085 | +1.0286 |
| K — known law, plan all three decisions causally | −36.5536 | +1.2835 |

- **Gate A (economic room) fails:** K − C1 = 0.3949 bp ≤ 1 bp. This is a true-law upper bound, not a failed
  training run. Planning adds 0.2549 bp over the one-step known-law rule.
- **Gate B (learning room) passes narrowly:** K − H = 1.2835 bp ≥ 1 bp.
- At the first decision, after three consecutive identical cushions, K moves from 50% to 75% in that basket;
  otherwise it holds. A better inference does not necessarily mean a more valuable trade.
- The author's solver and an independently written solver (integer sums over all 128 hidden trajectories per
  observable cushion path) agree to within 4.6e−11 bp. The independent backward and forward passes agree to 1.5e−14
  bp over 332 visited decision states. All controls pass.

## N = 256 pilot results (exact scoring over all 16,384 public paths)

Values are expected net log growth in bp per three-decision episode, taken from the independent audit (the author's
scorer and a separately written scorer agree on all 16 policies and references to within 1.5e−12 bp). The upper
reference K knows the law but not future shocks or the current hidden identity.

| Policy | Init 0 | Init 1 |
|---|---:|---:|
| H — never trade | −37.837 | −37.837 |
| C1 — last-four count rule, fee-aware | **−36.949** | **−36.949** |
| C2 — fitted two-state HMM + exact causal planner | −37.138 | −37.138 |
| D — direct forecast of first action + feedback continuation | −78.495 | −76.835 |
| R — RL, recorded replay | −86.873 | −88.497 |
| I — RL, recorded + learned-model branches | −87.070 | −87.531 |
| N — RL, recorded + history-blind branches | −81.245 | −80.187 |
| X — RL, extra recorded replay (approximate operation match) | −86.057 | −88.131 |
| M — known-law one-step rule (reference) | −36.809 | −36.809 |
| K — known-law optimal plan (upper reference) | −36.554 | −36.554 |

| Learned-model branches minus … (positive favors I) | Init 0 | Init 1 | Mean |
|---|---:|---:|---:|
| R, same updates (I − R) | **−0.197** | **+0.966** | +0.385 |
| X, extra recorded replay (I − X) | −1.013 | +0.601 | −0.206 |
| N, history-blind branches (I − N) | **−5.825** | **−7.343** | −6.584 |
| C1, simple rule (I − C1) | −50.122 | −50.582 | −50.352 |
| D, direct forecaster (I − D) | −8.575 | −10.696 | −9.636 |

- **Screen not passed** by I or N. The I − R sign reverses across initializations. The better one removes only
  1.86% of R's 51.94 bp regret (the requirement was ≥ 0.5 bp and ≥ 25% against both R and X in both).
- **Behavior.** On every possible first decision, both I actors (and both R actors) put the entire satellite in one
  basket. The true-law optimum instead holds or makes a partial 75/25 tilt. I and R held different satellite mixes
  on only 4.2% / 9.3% of decisions (weighted by true path probability). All policies were 100% in equities with
  fixed core shares.
- **Fees and risk.** Mean entry/rotation fees for I were 11.51 / 11.82 bp of initial wealth, versus 0 for never
  trading and 1.56 for C1. The log-of-mean minus mean-of-log gap was 75.55 / 75.70 bp for I versus 37.84 for never
  trading. That points to higher compounded risk; it is not a causal attribution to one trade.
- **Transition model.** The world model fit the training histories closely (traded-period next-observation log loss
  0.489 / 0.465) but predicted independent validation worse than ignoring history (2.395 / 2.317, versus 1.387 for
  the blind model and 1.335 for C2). On the full reference law, its mean next-event divergence was 0.959 / 0.942
  nats (blind 0.0627, C2 0.00059). Overfitting is observed; it is not proven to be the sole cause of the RL results.
- **Data and compute accounting.** 256 independent training draws gave 249 distinct complete training strings; the
  256 validation draws gave 253, and 7 strings appear in both. The 192,000 model transitions per I initialization are
  not new histories. R, I and N shared 4,000 updates of batch 96 on identical anchor books. X ran 8,721 updates to
  match a declared operation count; R and X parameters matched exactly at update 4,000. Wall times were **not**
  equal: WM fit plus I took 29.3 / 15.5 s, against 23.0 / 22.6 s for X.

## Conclusions and scope

1. For the investing objective, Gate 0 already ruled this fixture out: the best feasible gain over the count rule is
   0.395 bp.
2. As a methods test, short branches from an overfit learned transition model did not help the RL agent. A
   history-blind generator helped more, and simple or classical rules dominated every learned policy.
3. One training draw and two initializations cannot establish equivalence, general harm or sample-efficiency
   effects. Exact enumeration removes evaluation-path sampling noise on this invented world only, not uncertainty
   over training data, model choices or real markets. **No equity-market claim follows.**
4. A clean follow-up, **not run or authorized**, would give the same actor branches from the well-calibrated fitted
   classical model, compare it with that model's planner, and require predictive validation first.

## Provenance and release differences

- Pilot code and tests (`pilot/src`, `pilot/scripts`, `pilot/tests`) and `pilot/PRE_FIT_ADDENDUM.md` are
  byte-identical copies of the frozen pilot sources. Their hashes appear in the pilot's freeze manifest (combined
  SHA-256 `871b2c26…`, manifest file `88044e14…`). The pilot was run under issued PROTOCOL v1 (`0c96c22f…`) and the
  addendum (`5403bbc4…`).
- `pilot/PROTOCOL.md` differs from v1 only by a release note and the replacement of one private file path with the
  governing plan's hash (`67c981ce…`).
- `gate0/sdb_v0_gate0.py` differs from the author's solver only in the docstring: private file paths are replaced by
  the two governing hashes (SDB v0 law `e749172e…`, frozen clarification `67c981ce…`).
- `audit/*.py` are byte-identical copies of the navigator's independent audit scripts.
- **Not released:** the law file, tapes, capsules/weights, decision tables, training and diagnostic logs, the
  evaluation output, freeze receipts and preflight markers. These are run artifacts. They are referenced by hash in
  the release manifest kept outside Git.
