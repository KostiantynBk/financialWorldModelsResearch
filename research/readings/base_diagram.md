# Base diagram: World-model planning loop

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
