# World Models for Finance

This repository explores where world models are useful in finance. Quantitative development is the first research focus; risk management, investment and asset management, and other financial applications are also in scope. The goal is to share clear explanations, reproducible experiments, and lessons that others can build on.

The central question: **When does a world model improve a financial decision or analysis compared with a simpler baseline?**

## An action-conditioned planning loop

A world model represents how a system might evolve. In the planning setup below, the **Predictor** estimates what would happen under a candidate sequence of actions. The **Planner** compares those hypothetical outcomes against an objective, then selects the next action to apply. New observations inform the next planning round.

```mermaid
flowchart TD
    Observe(["START: Observe the environment"]) --> State["Build current state"]
    State --> Planner["Planner: propose and score candidate plans"]
    Goal["Goal and scoring rule"] --> Planner
    Planner -.->|Starting state + candidate action sequence| Predictor["Predictor: simulate the sequence"]
    Predictor -->|Predicted outcome| Planner
    Planner -->|When search stops: best plan found| Execute["Execute the next action or actions"]
    Execute -->|Observe again| Observe
```

This is one use of a world model, not a template for every application. A stress test might simulate adverse scenarios to estimate losses without using a planner or choosing an action.

## Where it might help

- **Quantitative development:** Build and test models of market, portfolio, or execution dynamics in a controlled simulation.
- **Risk management:** Explore how exposures and losses evolve under adverse scenarios.
- **Investment and asset management:** Compare allocation or rebalancing decisions under uncertainty.

For example, a portfolio planner could compare rebalancing now, rebalancing gradually, and doing nothing. It could score each choice on risk and transaction costs across the same simulated market paths, without assuming that its own trades move the market. This is an illustration, not an empirical result.

## How the research will be evaluated

Start with a simple baseline, use data that would have been available at the time, and evaluate on later periods. Report simulation quality separately from whether it improves decisions. Where trading is involved, account for transaction costs and slippage. Document assumptions and limitations, including when the simpler baseline wins.

## Experiments

- **[Execution planning with a market model](experiments/execution-planning/README.md):** buying a fixed quantity before a deadline in a synthetic market. Stages 1–3 are complete. In Stage 2, a small learned world model plus a planner beat the best simple rule, capturing 80–98% of the available gain depending on training data; a classical model with the simulator's exact form was slightly better still. In Stage 3, where the market broke the classical model's assumptions, the learned model beat the misspecified classical model in two of three prespecified scenarios, by small margins, while a classical model with the correct structure beat both. A calibration on real crypto data found that the public one-minute signals tested carry essentially no predictive power, so planning would have little to gain from them. In Stage 4, on real prices, volatility forecasts did improve risk-aware execution (a classical HAR model cut the risk-adjusted cost by 14–15%), but the learned volatility model did not beat it. In Stage 4b, with stable training and on fresh markets, the learned model beat HAR consistently but by under 1%. In Stage 4c, adding order-book depth data helped neither the learned nor the classical model. In Stage 5a, where our own trades move the price in a simulation, even a planner that knew the true impact law beat TWAP by under 2%, and a simple fitted rule matched it within 0.3%, so the stage stopped before training a learned impact model. See the [research plan](experiments/execution-planning/PLAN.md).
