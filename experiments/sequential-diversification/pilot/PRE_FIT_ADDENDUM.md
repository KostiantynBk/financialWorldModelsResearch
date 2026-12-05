# PRE_FIT_ADDENDUM — binding corrections to PROTOCOL v1 (2 Dec 2026, before any data draw)

`PROTOCOL.md` v1 (sha256 `0c96c22fe2780c8ae383d9dadac88fe4aa49867f709c81eb1d0277a1f07073ff`) is preserved unchanged. Where they conflict, this addendum governs. Navigator confirmed v1 §1.1 (generator equations) and retention of all signs. Written before tapes exist; no outcome has been seen.

## A1. Matched anchors (replaces v1 §5 "Visited states" and the R/I/N row bullets)
- Each update draws 32 train tape indices (stream 4) and a (32,3) uniform block (stream 5). A **fixed, policy-independent behaviour rule — uniform over feasible deduplicated actions** (inverse CDF) — is rolled along those recorded tapes with the **actual recorded events**, giving the same **96 distinct anchor rows** (32 tapes × 3 decisions, decision-major) for R, I, N and X. The learner's actor never chooses visited books.
- **R, X**: all 96 rows use the recorded next event.
- **I, N**: rows of the first 16 tapes (48) keep the recorded next event; at the 48 anchors of tapes 17–32 **only the next event is replaced** by one draw from the frozen WM (I) or the history-blind p (N), inverse CDF on shared stream-6 uniforms (48 per update). The replaced actual outcome is never used for those rows' targets. Later anchors on tapes 17–32 are still reached via actual past events (valid). No duplicated states.
- Every row prices all feasible actions counterfactually with the exact ledger (unchanged all-action update). Rows per update: R/X 96 recorded; I/N 48 recorded + 48 branch.
- X = R for the first 4,000 updates (same anchors, streams, init), then continues to 8,721.

## A2. Actor gradient
Surrogate per row −Σ_a π_a (q_a − ȳ) − 0.01·H(π) with **both q and ȳ = Σ π q detached** (constants); gradient −π_j (A_j − Σ π A) + entropy term. Critic ½(V(s) − ȳ)², V(terminal)=0. Gates (fabricated): numeric gradient of the detached surrogate matches; one step from a uniform actor raises the probability of the favoured action; terminal rows do not bootstrap; masked actions keep π=0 and are never chosen.

## A3. D (replaces v1 §6)
Direct feedback-continuation forecaster. At each stage d∈{1,2,3}, on every train-tape book reachable by feasible decisions (dedup per tape), targets are **realised remaining net log wealth** 100·log(W_T/W_now) for each feasible first action a under **two predeclared causal continuations**: c=HOLD thereafter, c=C1 (public fee-aware count rule, which sees only then-public events) thereafter — computed with the ledger on the recorded train path. Same 26 inputs; 12 outputs (column c·6+a); stage-wise nets 26→32→32→12, Adam lr 1e−3, clip 5, batch 96 (stream 8), 2,000 updates, masked MSE; init stream 7 in stage order 3,2,1. D chooses the action maximising the larger of its two **predicted** expectations (never a hindsight max over realised continuations) and re-decides next period. No later-stage fitted labels enter targets. No alternative D implementations are fitted or selected.

## A4. Reading, compute and reproducibility (amends v1 §8–§9)
- **Navigator screen (pre-declared):** a promising pilot signal requires, for **both** paired seeds, I − R ≥ 0.5 bp and ≥ 25% of R's regret (K − R), and I − X ≥ 0.5 bp and ≥ 25% of X's regret; and N must not produce the same gain, **operationalised as N not passing the same screen** (I − N reported). Signs/paired differences still reported. No expanded study on any outcome.
- X's 8,721 updates are **approximate compute matching by an operation-count proxy** (v1 §5 formula), not a wall-clock guarantee. Report full formula, actual update counts, and wall time of I **including WM fit** vs X.
- At update 4,000 record array-content digests: R final params = X params at 4,000; anchor digest equal for R/I/N/X; recorded next-event digest R = X. Array-content hashes are distinguished from `.npz` container bytes (which embed zip timestamps).
- Reproducibility: deterministic fabricated array/anchor/hash tests plus **inference replay** (rebuild all tables from frozen capsules, compare content digests). **No second full fit**, no extra seed or control fit.
- Clearance: after this addendum, runnable code, seeds/hashes and passing fabricated gates (ledger, causality, gradient/terminal/anchor/mask), generate train/validation exactly once and execute the specified fits. If any gate fails, fix before fitting; never relax a gate. Do not evaluate against the true-law scorer before freeze.
