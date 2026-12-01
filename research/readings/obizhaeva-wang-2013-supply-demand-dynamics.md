# Obizhaeva & Wang (2013): Optimal Trading Strategy and Supply/Demand Dynamics

**Reference:** Anna A. Obizhaeva and Jiang Wang, *Journal of Financial Markets* 16(1), 1–32. [Journal DOI](https://doi.org/10.1016/j.finmar.2012.09.001) · [Source](https://doi.org/10.1016/j.finmar.2012.09.001) · [Wang's MIT-hosted journal copy](https://web.mit.edu/wangj/www/pap/ObizhaevaWang13.pdf). **Edition read:** the 32-page published paper, not the 2005 NBER draft; includes the risk-aversion extension and proof appendix. Read 29 November 2026. A theoretical model, with computed examples rather than observed execution outcomes.

## What is being modeled?

If a trader buys now, the next child order can face a different book. **How quickly liquidity comes back**, not just the displayed spread or current depth, can determine the cheapest timing. This is an action-conditioned economic mechanism specified by hand; it makes a useful benchmark for a learned simulator.

In §§2–3, a fixed parent order must be bought by a deadline. A block consumes a uniform density of resting asks: buying `x` shares in a book with `q` shares per price unit immediately raises the best ask by `x/q`, but the average fill price moves by only `x/(2q)`. There is a permanent price shift. The **additional ask displacement above the new steady state** decays exponentially at rate `ρ` (half-life `log(2)/ρ`). It is not the full observed price that mean-reverts: the fundamental price remains a martingale. The evolving displacement and the inventory left to buy are separate state variables. Liquidity response is imposed by the model, not identified by observation of a hypothetical trade.

## The solvable schedule and its magnitude

With positive transient impact, constant coefficients and no inventory-risk penalty, §§5–6 (Propositions 1–3) solve the discrete grid problem and its continuous-time limit. For parent size `X` and horizon `T`, the optimal schedule has:

- an initial block of `X/(2+ρT)`;
- intermediate purchases at rate `ρX/(2+ρT)`;
- a final block of `X/(2+ρT)`.

The first block displaces the book, the continuing purchases offset its replenishment, and the terminal block avoids paying for recovery that occurs after the deadline. The flow keeps the **transient displacement**, not the absolute price, constant. With no recovery, different schedules become cost-indifferent; with rapid recovery, the regular flow dominates. These boundary behaviors are useful controls, not advice to place endpoint blocks on every real order.

**Tables 1–2 and Fig. 4:** In the 100,000-share, one-trading-day example with `ρ = 2` per day, the liquidity half-life is about **135 minutes**. The allocation is **25,000 / 50,000 / 25,000** at the start / during the day / at the end. Against uniform flow evaluated under the *same* finite-resilience book, the paper reports a **4.32% reduction in expected net execution cost** when permanent impact is half of instantaneous marginal impact; it is **11.92%** when permanent impact is zero. Net cost excludes the purchase at the reference ask. Neither number is a percentage change in total purchase expenditure or an empirical return.

**Extensions and limits (§8, Fig. 5, Appendix A):** Deterministic intraday changes in resilience need not imply a constant interior rate. Adding inventory risk generally front-loads trades; the equal-block, constant-rate formula is the risk-neutral special case. The appendix verifies the solution allowing both smooth flow and discrete trades. A nonuniform book, queue priority, participant adaptation, and uncertain or state-dependent replenishment do not automatically inherit this solution.

**Proposed project test:** Inject paired buy/sell orders of known sizes into a controlled book and first verify immediate fill cost, marginal ask displacement and *post-trade relaxation* separately. Include the no-order arm and evaluate candidate schedules in a common independent environment. A learned model that reproduces passive price statistics but misses the known recovery rate should fail this test even if its internal planner likes its predictions. [LOB-Impact implementation of this kind of control](nigmatulin-et-al-2026-lob-impact-benchmark.md) · [Library index](execution-papers-reading-guide.md).
