# Sequential allocation — study protocol (exact opportunity checks, no training)

Private capability research, separate from the Arena protocol. The question: **when the value of entering a
position depends on being able to exit cheaply later, is there enough headroom for a learned market model (or RL
agent) to beat simple, equally informed rules?** These steps test whether such headroom *exists* under a known,
invented law, before any model is trained. Every number below is exact arithmetic on an invented law. None comes
from market data, fitting, sampling or an Arena run.

## 1. Design rules fixed before any calculation

1. Compare policies that see the same information and have the same actions and costs. Hold the choices fixed when
   comparing a direct forecast with sampled paths. Hold the learner fixed when testing added simulated practice.
2. "Adaptive" means **non-anticipative**: a decision may depend only on what is observable at that time. A
   schedule chosen path by path with hindsight is a clairvoyant bound. It is never a comparator or a "planner".
3. One terminal boundary convention (forced liquidation, charged once) applies to every arm.
4. Ties: smaller turnover first, then lower position (six-decision check). The fixed-equity check has no ties.
5. **Gate before training:** proceed to any learned arm only if the best causal policy that knows the law beats
   the best simple comparator by more than a predeclared margin. If the gate fails, stop. Do not change the world,
   costs or actions to make it pass.

## 2. Step A — two-decision hand check (illustration; [`two_decision_check.py`](two_decision_check.py))

1. One equity sleeve plus cash, additive percentage points of a fixed notional, risk-neutral.
2. t=0: in cash, s₀ = +1, choose w₀ ∈ {0, ½, 1}. Period-1 expected return +1 in both regimes.
3. t=1: s₁ reveals the hidden regime (Persistent with probability q = ½, else Fading); choose w₁ for that regime.
   Period-2 expected return +1 (Persistent) or −1 (Fading). Liquidate at t=2. Cost c per unit per side,
   c ∈ {0.6, 0.8}.
4. Enumerate all 3 × 3 × 3 = 27 non-anticipative policies. Report the best precommitted schedule, the best
   feedback policy, the fixed threshold rule "enter, exit if fading", and the clairvoyant bound.

## 3. Step B — six-decision fixed-notional gate ([`gate0_exact.py`](gate0_exact.py); independent solver [`verify_sequential_allocation_gate0.py`](verify_sequential_allocation_gate0.py))

1. Decisions at t = 0..5. One equity moves ±40 bp per interval per unit of **fixed initial notional**.
2. P(+40 | sign +) = 0.65, P(+40 | sign −) = 0.35, so the expected return is ±12 bp per unit position.
3. s₀ = ±1 with probability ½. A hidden type, persistent or fading with probability ½ each and fixed per episode,
   sets the sign retention (0.90 or 0.50). Past returns carry no type information.
4. Timing: observe the signs, choose a target in {0, ½, 1}, pay 10 bp × |Δw| (starting from cash), earn the return,
   then see the next sign. Terminal liquidation at t=6 is charged once.
5. Arms: (a) Bayes belief-state DP (knows the law, not the type or next sign); (b) pooled-law planner (retention
   0.70 at every node); (c) sign-following (1 on +, 0 on −); (d) cash. All are scored by exact expectation under the
   true mixture, over all 2⁶ sign paths.
6. **Gate:** (a) minus the best of (b, c, d) must be strictly greater than 1 bp per episode.
7. Controls: indistinguishable types (both 0.70) ⇒ (a) = (b); no directional signal ⇒ (a) = cash = 0.

## 4. Step C — fixed-equity structural check ([`verify_joint_downside_book.py`](verify_joint_downside_book.py))

This is a one-period bookkeeping and symmetry check. It motivated the sequential-diversification benchmark in
`../sequential-diversification/`.

1. Freeze the **number of core shares**, not the core weight. The non-core satellite stays fully invested in two
   baskets A and B. HOLD changes no share counts; restoring 50/50 after drift is a trade.
2. With fee k per leg and η = (1−k)/(1+k), selling amount s of one basket buys sη of the other, and exactly
   W − H = s(ηR_bought − R_sold) relative to HOLD.
3. Negative control: if swapping A and B leaves the joint law with the core unchanged, no tilt from 50/50 improves
   expected one-period log growth.
4. Positive control (illustrative, not calibrated): one fair shock moves the core and A by ±10%, and B moves the
   opposite way; fee 0.30% per leg; one terminal mark, no restoration trade. Small tilt helps iff u² > 2k; a full
   switch helps iff u²(1+2k) > k(4+3k).
5. The exact rational audit covers 120 starting-book/trade combinations, 6,480 terminal marks, 3,456 break-even
   sign checks, 1,296 mirrored-state checks and 100 two-outcome factorization checks.

## 5. What was never run here

There was no fitted model, RL agent, Monte Carlo, market data or alternative cell. A five-arm daily design (cost-
aware band rule B, direct forecast D, learned joint-transition model P, model-free RL R, and R plus imagined
branches) was drafted as a design note, but it is **not** part of this release and was not run. Step B's gate
failure closed that line on this fixture.
