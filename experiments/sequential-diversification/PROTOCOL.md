# Sequential Diversification Benchmark (SDB v0) — study protocol

Private capability research, separate from the Arena protocol. Invented market only: no market data, network,
Arena rule or real portfolio. There are two stages. **Gate 0** is an exact opportunity check with no learning.
The **N = 256 pilot** is a small learning experiment, run once under a protocol frozen before any data were drawn.
Detailed pilot specifications: [`pilot/PROTOCOL.md`](pilot/PROTOCOL.md) (issued v1) as amended by the binding
[`pilot/PRE_FIT_ADDENDUM.md`](pilot/PRE_FIT_ADDENDUM.md).

## 1. The invented law (frozen before results)

1. Seven periods. Periods 1–4 are public warm-up (no positions); decisions are made at the start of periods 5, 6
   and 7, and filled at the boundary price before that period's draws. The book is marked after period 7.
2. A hidden identity J ∈ {A, B} is equiprobable at period 1 and switches with probability 1/10 between consecutive
   periods.
3. Each period: a fair core sign h = ±1; the **cushion** basket (the one moving opposite the core) equals J with
   probability 4/5.
4. Gross factors: core 1 + h/10, cushion basket 1 − h/10, other basket 1 + h/10. All gross simple returns have
   conditional mean zero.
5. Public observation per period: the core sign and which basket cushioned. J, the next shock and the next cushion
   are never observed.

## 2. Book, actions and costs

1. Endowment at decision 1: core 1, A ½, B ½. The **number of core shares is fixed**; the core is never traded and
   its weight drifts. The satellite is always fully invested in A and B: no cash, leverage or new money. Total
   equity stays at 100%, so no policy can look good by holding cash.
2. Actions: HOLD (drift, no fee) or a target A-fraction of the satellite in {0, ¼, ½, ¾, 1} **after fees**, through a
   self-financing two-leg rotation with fee 1/1000 of each leg's notional. A target equal to the current fraction is
   identified with HOLD.
3. Ties (within 1e−14): HOLD, then lower turnover, then the target nearest ½, then the smaller target.
4. Metric: **10000 · E[log(W_T / 2)]**, i.e. expected terminal net log growth in bp per three-decision episode.
   Higher (less negative) is better. These are log-wealth (risk-management) gains, not mean dollars: in this
   fair-return market, E[W_T] = 2 − E[fees] for every policy.
5. The state must include the core/satellite value ratio as well as the satellite split and public history.

## 3. Gate 0 — exact opportunity check ([`gate0/sdb_v0_gate0.py`](gate0/sdb_v0_gate0.py); independent solver [`audit/verify_sdb_gate0.py`](audit/verify_sdb_gate0.py))

1. Policies: **H** never trade; **F** restore ½ at every decision; **C1** fee-aware count rule, P(next cushion A) =
   (1 + #A in the last four) / 6, exact one-step net log wealth; **M** known-law one-step rule (exact filter);
   **K** known-law three-decision causal plan (backward induction, then forward evaluation).
2. Exact enumeration of all 4⁷ = 16,384 observable paths. The warm-up core signs do not affect positions and are
   integrated out (1,024 payoff-distinct paths).
3. **Gate A (economic room):** K − max(H, F, C1) > 1 bp. **Gate B (learning room):** K − H ≥ 1 bp.
4. Controls: probabilities sum to 1; E[W_T] = 2 − E[fees]; K's DP root equals the forward evaluator; K ≥ every
   comparator; label swap preserves values and fees; symmetric one-step books HOLD; a known-cushion positive control.

## 4. N = 256 learning pilot (run once; [`pilot/`](pilot/))

1. **Question.** With the same 256 invented training histories, does the same actor-critic RL agent get closer to
   the known optimum when half its training transitions use next observations sampled from a frozen learned
   transition model?
2. **Data and seeds (fixed before generation).** Training: 256 tapes from `SeedSequence(2026120211)`. Validation:
   256 tapes from `SeedSequence(2026120222)`, used for diagnostics only, never for selection. Fit streams for
   initialization s ∈ {0, 1}: `SeedSequence(2026120233, spawn_key=(s, k))`, where k identifies actor init, critic
   init, world-model init and minibatches, tape sampler, action sampler, branch sampler, and D init and minibatches.
   One training draw and two paired initializations only.
3. **Features (26).** Seven period slots × [observed, sign, cushion], plus log(core/satellite), A-fraction − ½,
   and a one-hot decision index. Every observed sign is retained, so evaluation uses full 4⁷ prefixes.
4. **Learned transition model WM.** MLP 28→64→64→4, softmax over the four public events, fit on all 1,792 training
   period rows (Adam 1e−3, batch 128, exactly 4,000 updates, L2 1e−4, no early stopping), then frozen.
   **History-blind model:** Laplace-smoothed event frequencies.
5. **RL arms (identical actor 26→32→32→6 and critic 26→32→32→1, all-action actor-critic, batch 96).** Each update
   uses 96 anchor states from a fixed, policy-independent uniform behavior rule on 32 recorded tapes, shared by
   every arm.
   - **R:** recorded next events; 4,000 updates.
   - **I:** the same anchors; on half of them (tapes 17–32) only the next event is replaced by a draw from the
     frozen WM.
   - **N:** as I, but the replacement comes from the history-blind model.
   - **X:** R continued to 8,721 updates, to approximately match I's operation count including WM fitting. This is
     a FLOP proxy, not equal wall time.
6. **Comparators.** **C1** count rule; **C2** fitted two-state HMM (EM on training cushions, no hidden labels) with
   an exact causal planner; **D** direct forecaster that predicts realized remaining log growth for each first action
   under two predeclared causal continuations (HOLD, C1), chooses by predicted value and re-decides each period.
   **H** and **F** are passive controls. **K** and **M** are evaluator-only references.
7. **Separation.** Trainers never import the generator or evaluator and never read the law (enforced by a static
   test). Tables are built from frozen capsules. A SHA-256 manifest is written before evaluation. The evaluator reads
   the law only with explicit authorization, once.
8. **Predeclared screen.** A promising signal requires, in **both** initializations, I − R ≥ 0.5 bp and ≥ 25% of R's
   regret (K − R), and I − X ≥ 0.5 bp and ≥ 25% of X's regret; and N must not pass the same screen. Two
   initializations and one data draw give no statistical claim. Economic comparisons with C1, C2 and D are reported
   separately; differences ≤ 1 bp are not material.
9. **Independent audit (read-only, after freeze).** Verify the pre-fit and frozen file hashes. Reconstruct every
   greedy decision from the frozen weights. Score all policies with a separately written exact scorer
   ([`audit/verify_sdb_n256.py`](audit/verify_sdb_n256.py)). Decompose terminal wealth into fees and the
   log-of-mean minus mean-of-log gap. No refit, extra seed or larger grid.

## 5. Stop rules

Gate A failing closes the investment-value question on this law. Gate B passing only permits a small methods pilot;
it is not evidence that an agent can learn the optimum. Neither the pilot nor its outcome authorizes a larger
grid, a market run or an Arena change. Any follow-up (for example, branches from the fitted classical model) needs
its own protocol and approval.
