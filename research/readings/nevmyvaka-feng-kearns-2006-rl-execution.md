# Nevmyvaka, Feng & Kearns (2006): Reinforcement Learning for Optimized Trade Execution

**Reference:** Yuriy Nevmyvaka, Yi Feng and Michael Kearns, *Proceedings of the 23rd International Conference on Machine Learning*, 673–680. [Conference DOI](https://doi.org/10.1145/1143844.1143929) · [Source](https://doi.org/10.1145/1143844.1143929) · [author-hosted PDF](https://www.cis.upenn.edu/~mkearns/papers/rlexec.pdf). **Edition read:** all eight pages of the author-hosted conference paper, including the figures on the final pages. Read 29 November 2026. Results are the authors' historical-replay estimates, not an independent reproduction.

## Predicting cost is not enough

Figure 7 is the most useful result for our project. Displayed bid–ask volume imbalance shifts the expected cost of different orders, but in the example the **same action remains cheapest** in all three imbalance bins. Knowing a feature can therefore improve a cost forecast while doing almost nothing for execution. The spread and the immediate cost of sweeping the book changed the preferred action more often.

## State, action and evaluation (§§2–3; Figs. 1–2)

- The data are millisecond-scale INET order-book records for AMZN, QCOM and NVDA. The authors separate 12 months of training from six months of testing and study 5,000- and 10,000-share orders over two- and eight-minute horizons. The policy sees private state (time and shares remaining) and coarse market variables (such as spread, displayed sizes and recent signed trades).
- The decision is **where to price the remaining shares**, not how many shares to submit in a market order each minute. At a decision time the policy can cancel and repost at an offset to the best bid or ask; partial fills change inventory. The deadline forces all remaining shares to cross the opposing book. Costs are measured against the arrival midpoint for the *whole* parent order. Optimized **submit-and-leave** posts at one chosen price and crosses the remainder at the same deadline.
- Training works backwards from mandatory completion. A low-impact assumption lets the algorithm try different inventory/time states on the same historical interval: the fill changes the policy's private state but the next public book during training is taken from the path without that order. **Testing is different:** replay retains the mechanical effects on the order book, including consumed liquidity and resting priority. The historical traders still do not strategically react to the policy. Training independence, mechanical impact and behavioral response are three distinct claims.

## What improved, and versus what? (§4, Figs. 3–7)

Private-state-only policies reduced simulated cost **27.16–35.50% versus optimized submit-and-leave** across the reported resolution comparisons. Table 1 asks a *different* question: what did market variables add **relative to the private-state RL policy**, on average over stocks, sizes, horizons and resolutions?

| Added input | Additional relative cost reduction |
|---|---:|
| Bid–ask spread | 7.97% |
| Displayed bid–ask volume imbalance | 0.13% |
| Cost of an immediate market order | 4.26% |
| Signed transaction volume over the last 15 seconds | 2.81% |
| Spread + immediate cost + signed volume | 12.85% |

These are percentage reductions in **benchmark cost**, not basis points or percentages of order notional. Do not add numbers with different denominators. Figures 4–6 show how urgency and inventory affect the chosen offset. Reported improvements depend on the comparison policy, stock liquidity and size. Three stocks on one historical venue, no modeled order-arrival latency, and negligible assumed exchange fees are material limitations.

**Proposed project test:** At identical parent orders, completion rules, fee/latency assumptions and decision times, compare (i) inventory/time only, (ii) the same policy class plus spread/depth, and (iii) a simple rule using those same observations. Report how frequently a new feature actually switches the preferred action and whether paired net shortfall falls. This tests the value of information without requiring a learned market-impact claim. [Cont et al. measure a different sort of imbalance](cont-kukanov-stoikov-2014-order-book-events.md) · [existing HRT note](hrt-2026-rl-optimal-execution.md) · [Library index](execution-papers-reading-guide.md).
