# SDB learning pilot — PROTOCOL v1 (pre-generation, 2 Dec 2026)

> **Release copy.** Issued PROTOCOL v1 of the pilot (original SHA-256 `0c96c22fe2780c8ae383d9dadac88fe4aa49867f709c81eb1d0277a1f07073ff`). The only changes are this note and the replacement of a private file path with the governing plan's hash in the first paragraph, so this file's hash differs. `PRE_FIT_ADDENDUM.md` (unchanged) governs where the two conflict.

Private synthetic pilot. Invented market only. One data draw (N=256 train), two paired initializations. No market/tournament data, network, Git, installs, grids, early stopping or model selection on any result. Governing law/ledger: the frozen SDB gate-0 plan (SHA-256 `67c981ce023c02bc88d12167dfef7c44f10f360b477bed32c0e288ee66423fec`; summarized in `../PROTOCOL.md`); this file adds only learning-pilot details. Stop and report rather than expand scope.

## 1. Law, ledger, observations (as read from the frozen plan — **preflight item: please confirm §1.1**)

1.1 **Generator equations** (true parameters live only in `law/law.json`, read only by `scripts/generate_tapes.py` and `scripts/evaluate.py`). Periods t=1..7 (1–4 public warm-up, 5–7 traded). Hidden identity h_1 ∈{A,B} equiprobable; h_t = h_{t−1} w.p. 1−0.1 else switch. Cushion c_t = h_t w.p. 0.8 else the other. Core sign s_t ∈{−1,+1} fair, independent. Returns: core = 0.1·s_t, cushion basket = −0.1·s_t, other basket = +0.1·s_t. Draw order per tape: u[t,0] (h_1 / switch), u[t,1] (cushion), u[t,2] (sign), uniforms from one `(N,7,3)` block. Hidden h is never written to disk.
1.2 **Public tape** per period: event code `e = 2·[c=B] + [s=+1]` (0=(−,A), 1=(+,A), 2=(−,B), 3=(+,B)) and the three realized returns. Return magnitude is public (read from tapes; asserted constant).
1.3 **Ledger** (dollar values, `src/ledger.py`): book (core, A, B) at decision 1 = (1, 0.5, 0.5). Core never trades. Actions: 0=HOLD (drift, no fee), k=1..5 → target A-fraction f∈{0,¼,½,¾,1} of the satellite **after fees**; fee 0.001 per leg notional, two-leg self-financed (closed form, exact-Fraction tested). Target masked if it equals the current A fraction (|a−fS| ≤ 1e−12·S) — duplicate-HOLD masking. No leverage, cash or new money. After decision 3 and period 7 returns: terminal mark W_T; score 10000·log(W_T/2).
1.4 **Ties** (all greedy/planning choices): values within 1e−14 → HOLD, then lower actual turnover (equal within 1e−12), then |f−½| smaller, then smaller f.
1.5 **Information**: at decision d∈{1,2,3} every actor sees only the public prefix of 3+d events (with returns) and its own book. Signs are **retained** (no warm-up sign discarding): features include every observed sign, so evaluation must use full 4^7 paths and decision tables keyed by full prefixes.

## 2. Data and seeds (prespecified before generation)

- Train: N=256 tapes, `np.random.default_rng(SeedSequence(2026120211))`. Validation: 256 tapes, `SeedSequence(2026120222)`. Validation is **diagnostic only** (held-out next-observation log-loss); no selection, no policy returns before audit.
- Fit streams for init s∈{0,1}: `SeedSequence(2026120233, spawn_key=(s,k))`, k: 0 actor init, 1 critic init, 2 world-model init, 3 WM minibatch, 4 tape-index sampler, 5 action sampler, 6 branch-observation sampler, 7 D init, 8 D minibatch. Arms R/I/N/X at the same s share base actor/critic weights and streams 4, 5; I and N share stream 6.
- Report unique full tapes, unique cushion patterns, event frequencies. Branch rows are never counted as histories.

## 3. Features (shared by actor, critic, D: 26 inputs)

Seven period slots × [observed flag, sign (±1, 0 if unobserved), cushion (+1=A, −1=B, 0)] = 21; book: log(core/satellite), A-fraction − ½; decision one-hot (3). World model input: the 21 slot features of the prefix + one-hot (7) of the target period = 28.

## 4. Learned models (fit once, then frozen)

- **World model WM (I arm)**: MLP 28→64→64→4 (tanh), softmax over the 4 events = p(e_t | public prefix through t−1). Training rows: all 7 periods of all 256 train tapes (1,792). Adam lr 1e−3, batch 128 (with replacement, stream 3), exactly 4,000 updates, L2 1e−4 on weights, final layer zero-init, global grad-norm clip 5 (all networks in §4–§6). No early stopping. One WM per init s.
- **History-blind model (N arm)**: p(e) = (count_e+1)/(1,792+4) over the same rows.
- **C2 fitted HMM**: two hidden states, symmetric: switch q, emission error ε, P(h_1)=½ fixed; signs i.i.d. with p̂ = MLE frequency on train. EM (tied Baum–Welch) on the 256 cushion sequences from (q,ε)=(0.25,0.25) until |Δloglik|<1e−12 or 10,000 iterations; reflect to ε≤½. Policy: exact causal expectimax over the remaining decisions maximizing E log W_T under fitted probabilities (filtered belief updated on then-observed cushions). No hidden labels/oracle parameters.

## 5. RL arms (same actor + critic, same update definition)

- Actor 26→32→32→6 logits (tanh, final layer zero ⇒ uniform start), masked; critic 26→32→32→1 (final zero). Adam lr 1e−3 both, β=(0.9,0.999), global grad-norm clip 5. Reward units: 100·log growth per interval (log-%), net of fees; V(terminal)=0; γ=1.
- **Update (all-action actor-critic)**, minibatch M=96 rows. Row = (visited state s, next event o). For every feasible action a: next state s′_a via exact ledger; q_a = r(s,a,o) + V(s′_a). Critic target ȳ = Σπ_a q_a (stop-grad); critic loss ½(V(s)−ȳ)². Actor loss −Σ_a π_a (q_a−ȳ) − 0.01·H(π) (q stop-grad). Means over rows; one Adam step per network.
- **Visited states**: each update draws 32 train tape indices (stream 4) and a (32,3) block of action uniforms (stream 5); the current stochastic actor is rolled along the recorded tapes (inverse-CDF action sampling), giving 3 states per tape. The policy decides before seeing o.
  - **R**: 32 tapes → 96 recorded rows; 4,000 updates.
  - **I**: first 16 of the same 32 tapes → 48 recorded rows + 48 branch rows anchored at the **same 48 visited states**, o ~ frozen WM (inverse CDF on stream 6); 4,000 updates.
  - **N**: identical to I but o ~ history-blind p(e).
  - **X**: as R, **8,721** updates (continuing streams 4–5; its first 4,000 updates are bit-identical to R, so X = R trained further). Rule: FLOPs ≈ 2P per forward row, 4P per backward row; per AC row 6P_a+18P_c=47,862 (P_a=2,118, P_c=1,953, P_wm=6,276); I = 4,000·(96·47,862 + 48·2·6,276) + WM fit 4,000·128·6·6,276 = 4.0069e10; U_X = ⌈I/(96·47,862)⌉ = 8,721.
- Final weights = after last update; no checkpoint choice. Greedy evaluation policy = masked argmax logits with §1.4 ties. 8 RL fits = {R,I,N,X}×{s0,s1}.

## 6. D — equally informed direct forecaster (2 fits, s0/s1)

Three stage networks 26→32→32→6 (masked Q per action, log-%), backward: stage 3 on all train-tape books reachable by any feasible decisions 1–2 (deduplicated per tape), target q_a = realized r(s,a,o_7); stage 2 target r + max_b Q̂_3(s′_a,b) (D's own frozen later forecast at the then-observed state = predeclared feedback continuation, never per-path hindsight); stage 1 analogous. Each stage: Adam lr 1e−3, clip 5, batch 96 (stream 8), 2,000 updates, masked MSE. Greedy argmax, §1.4 ties. No generative model.

## 7. Fixed controls

H (never trade), F (rebalance to ½ each decision), C1 (count rule `(1+#A in last four)/6`, fair sign, public magnitude, exact one-step net log wealth). K and M are **evaluator-only** references computed after freeze.

## 8. Freeze, separation, evaluation

- Process order: (1) tests on fabricated inputs/fabricated laws only (never the true law values or real seeds); (2) **only after explicit preflight clearance** (marker `PREFLIGHT_CLEARED.txt`, created only on that instruction): generate tapes once (generator refuses to overwrite); (3) one training process (`scripts/train_all.py`, no law/validation access, refuses to refit; `--*-updates` overrides exist for fabricated smoke tests only and are logged — none in the real run); (4) decision tables from frozen capsules (`scripts/make_tables.py`, no law); (5) SHA-256 manifest of code, tapes, weights, tables; (6) report, await audit; (7) `scripts/evaluate.py` (reads law) only after authorization. Trainer modules never import the generator/evaluator or read `law/`; a static test enforces this.
- Capsules: `capsules/<arm>_s<seed>/{config.json, weights.npz}`; `src/policies.py: load_policy(dir) → choose(events, returns, book, d) / choose_batch`. Encoding per §1.2–1.3. Tables: `tables/<policy>.npz`, `d1[256]`, `d2[256,4]`, `d3[256,4,4]` action codes indexed by warm-up index Σe_k·4^(3−k).
- Evaluation (exact, all 4^7 paths): 10000·E log(W_T/2) per policy; paired differences I−R, I−N, I−X, R−X, I−D, I−C2, and each vs H/C1, per seed and seed-mean; fraction of K−H recovered; splits by warm-up cushion pattern; WM next-event KL vs true predictive.
- **Pre-declared reading**: a branch-learning signal requires I−R, I−N and I−X all > 0 in **both** seeds; two seeds/one draw give no statistical claim. Economic comparison vs C1/C2/D reported separately; ≤1 bp is not material. Negative results kept.

## 9. Diagnostics reported at freeze (no true law, no policy returns)

Data counts/uniques; WM, blind and C2 next-event log-loss (train, validation), WM calibration bins; HMM (q̂, ε̂, loglik, iterations); per arm: rows (recorded/branch), updates, wall time, FLOP estimate, final entropy, training action frequencies, distinct books visited, satellite A-fraction distribution; greedy table action counts over the 5,376 decision nodes. Stopping: fixed counts; any non-finite value aborts and is reported — no rerun with changes. Reproducibility: second identical-seed replay check of hashes.
