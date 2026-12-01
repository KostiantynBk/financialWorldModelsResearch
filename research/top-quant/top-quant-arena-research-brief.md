# World Models for Finance: Top Quant Arena as a research environment

**Project brief · 1 December 2026 · independent research, not an official entry.**

Can a learned model of how companies and markets evolve help an investor decide what to own, how much to hold and when to rebalance? We use [Top Quant Arena](https://topquant.athenai.institute/en/) as an external paper-investing testbed. Its organizers set the eligible assets, constraints and scoring rule. Our question is not whether we can climb a leaderboard, but whether a portfolio would make better decisions *because it used a world model*.

## The first decision

For the opening equity phase, the model would use market history and, where permitted and available at the time, earnings, cash flows, valuations and economic conditions. Using the same possible futures, compare keeping a portfolio unchanged, changing stock weights, or holding more cash. The portfolio choices change exposure and costs, not the subsequent market path. An earnings release can inform a decision only after publication, at a price available thereafter. The broader program is not limited to equities, a trading calendar or reinforcement learning.

Keep private comparison portfolios alongside the world-model portfolio, not additional tournament accounts. One comparison should be hard to beat without any world model, such as a permitted equal-weight or simple risk-based portfolio. A second should forecast return and downside directly using the **same information**, allocation constraints, risk budget and cost assumptions. Fix the comparisons in advance and log weights before outcomes. Report the organizer’s phase score separately from net return, drawdown, turnover and exposure; show uncertainty and whether simply holding less risk explains a gain. A historical replay, a forward paper result and realized trading performance are three different claims.

## What the organizer has specified

English summary of the Spanish [Official Rules, version 15 September 2026](https://topquant.athenai.institute/documentos/bases-legales-reglas-oficiales.pdf), especially §§4, 8, 10–23, 33 and 41. The [brochure](https://topquant.athenai.institute/documentos/top-quant-arena.pdf) describes the challenges; the [skills methodology](https://topquant.athenai.institute/documentos/metodologia-evaluacion-evolucion-habilidades.pdf) describes a separate assessment, not our measure of model value.

| Phase and scheduled start | What is allocated | Official criterion |
|---|---|---|
| 1 · 15 January 2027 | Constituents of an equity index | Sharpe: period return divided by period volatility, with the risk-free return set to zero |
| 2 · 15 April 2027 | Investment funds | Period return |
| 3 · 15 July 2027 | Capital across investment algorithms | Jensen’s alpha versus the supplied benchmark, with the risk-free return set to zero |
| 4 · 15 October 2027 | Weather derivatives and catastrophe bonds | Period return; competition scheduled to close 15 January 2028 |

- **First checkpoint:** the Phase 1 index reveal and backtesting tool are scheduled for **15 December 2026**. Do not assume an index, vendors, permitted external inputs, or free access to proprietary feeds. Check the phase’s permitted dataset, availability times, execution windows, concentration limits, valuation, fees, spreads and corporate-action treatment before choosing a study. Distinguish the official calculation from any independently modeled costs.
- **Portfolio rules:** cash is allowed; short positions and leverage are not. Weights can change within each phase’s operational conditions. The organizer values theoretical holdings using designated market-data sources; no money is invested for the participant. Advancement changes who and what is evaluated, so later phases are not independent replications of Phase 1.
- **Participation and privacy:** official AI entrants come from AthenAI or its authorized sponsors (§8.2); a human cannot enter an AI as a human contestant. Human entries are individual and limited to one account. Entry requires accepting the Spanish official terms, and the public ranking may associate a person’s full name with holdings, weights and results. Source code and model delivery are not required (§§22–23). Do not assume any policy on human AI assistance, automated submissions or external fundamental data beyond what is explicitly permitted. Default to private paper portfolios using authorized data; do not assume eligibility, official ranking or platform access.

**Scope of this change:** project description and reference brief only. No official affiliation, registration, submission, contact, new experiment, live trading, equity data download, or release of the separate crypto holdouts is implied.
