# Yann LeCun lecture notes: World models, JEPA, and planning

Saved 2026-11-24. Based on the [lecture link](https://youtu.be/72Xj8k5WQX4) and the slide screenshots supplied in the session. Implementation details were checked against the [LeWorldModel paper](https://arxiv.org/html/2603.19312v1) and its [official repository](https://github.com/lucas-maes/le-wm). The hierarchical architecture in the lecture is a proposal; it is not the planner implemented in that paper.

## What the parts actually do

| Part | Input → output |
| --- | --- |
| **Encoder / perception** | Observation → state representation (a vector). If raw observations don't reveal the state, the system can also use recent history, other sensors, or a separate state estimator. A separate estimator isn't mandatory. |
| **Predictor / world-model dynamics** | Encoded state history + actions → predicted next state vector. Repeat with predicted states to simulate a sequence. |
| **Task objective** | Predicted outcome + goal → a score or cost. It says whether an outcome is desirable, not whether the prediction is accurate. |
| **Planner** | Uses the current state, task objective, and planning horizon to set up the search; uses the optimizer's result to decide what to execute. |
| **Optimizer** | Searches candidate action sequences using the predictor and objective → best sequence found. LeWorldModel uses CEM for this role. |

**Terminology trap:** The lecture labels the dynamics box “World Model.” In that diagram the box is the **predictor** that consumes an already encoded state. In the broader sense, the learned world model includes perception/encoding and prediction. The planner is separate. The lecture's “System 1” labels direct action prediction (state → action); “System 2” labels explicit search over actions using a world model. These are two decision mechanisms, not two kinds of Transformer.

## What the predictor is mathematically

A predictor is a family of functions with learned parameters, not the name of a particular architecture. In the [LeWorldModel implementation, §3.1](https://arxiv.org/html/2603.19312v1#S3.SS1), it is a **six-layer causal Transformer with 16 attention heads**, followed by a projection into the target representation space. Actions condition each Transformer layer via **Adaptive Layer Normalization (AdaLN)**. Causal masking prevents attention to future inputs during training. The paper's shorthand is:

$$
\hat z_{t+1} = f_\phi(z_t, a_t),\qquad z_t = \operatorname{Enc}_\theta(o_t).
$$

The implementation takes a recent history of encoded observations and corresponding actions. Its output is a **continuous next-state embedding**, not an image, a text token, or a decision. The action-conditioned Transformer architecture can also be trained on non-image sequences, such as joint angles and motor commands. The image-trained weights do not automatically transfer to that setting. See [`ARPredictor` in `module.py`](https://github.com/lucas-maes/le-wm/blob/main/module.py) and [`jepa.py`](https://github.com/lucas-maes/le-wm/blob/main/jepa.py) for the implementation.

## Training: change the weights, not the recorded actions

1. Take a recorded transition: what was observed, what action was actually taken, and what was observed next.
2. Encode the current observation. Give its representation and the recorded action to the predictor.
3. Encode the **actual next observation** to obtain the target vector. Compare that vector with the predicted vector using squared error. There is no need to reconstruct the next image or supply a reward.
4. Backpropagate the training objective through the encoder and predictor. LeWorldModel trains them jointly, adding **SIGReg** to the prediction loss.

**Why SIGReg?** Without a safeguard, the encoder could map every observation to the same vector and the predictor could output that constant. The prediction error would be small, but the representation would carry no useful information. SIGReg encourages the embeddings to look like an isotropic Gaussian across data by testing random one-dimensional projections, discouraging collapse. The lecture also contrasts regularization with contrastive training: contrastive approaches give incompatible examples higher energy, while regularizers constrain the learned representation or energy surface without explicitly generating those negatives. The training slides' target is **what actually happened**, not the agent's goal.

## Planning: change the proposed actions, not the weights

[LeWorldModel §3.2](https://arxiv.org/html/2603.19312v1#S3.SS2) implements **single-level model predictive control (MPC)**. The same encoder processes the current observation and a provided goal image. The predictor rolls a proposed action sequence forward in representation space. The paper's planning cost is the **squared distance between the predicted final state and the encoded goal**; it does not score each intermediate state by goal distance. A different task objective could use explicit coordinates or a success check instead of encoding a goal image.

The diagram shows the recurring control loop. The optimizer is the planner's search routine: it searches for an action sequence that minimizes a cost or maximizes a score. Calls to the predictor are part of that search; returning a plan for execution happens only after the search stops. The task objective is the scoring rule, not necessarily a separate component. Goal encoding and how much of a plan to execute before replanning are implementation choices.

```mermaid
sequenceDiagram
    participant E as Environment
    participant C as Controller
    participant O as Optimizer
    participant P as Predictor
    loop Each planning cycle
        E-->>C: Latest observation
        Note over C: Encode or estimate state if needed
        C->>O: Current state, goal, and scoring rule
        loop While searching
            O->>P: Current state + candidate action sequence
            Note over P: Simulate the sequence
            P-->>O: Predicted outcome
            O->>O: Score the outcome against the goal
        end
        O-->>C: Best plan found
        C->>E: Execute next action(s) from that plan
    end
```

**How the planner picks what to feed back:** LeWorldModel uses the **Cross-Entropy Method (CEM)**. It samples batches of *whole* action sequences, rolls each one out, keeps the best-scoring candidates, and refits the sampling distribution to them before sampling again. Within any one rollout, the next predictor input is the predicted state plus the next action **already listed in that candidate sequence**. It is not selected greedily from the intermediate prediction. After optimization, the controller executes only the first part of the selected sequence, reads a fresh observation, and replans.

CEM avoids exhaustive search but does not guarantee the best plan. If a maze detour is never sampled, or if the horizon ends before the detour pays off, the planner can miss it. Longer rollouts also compound model errors. The lecture says the world model should preferably be differentiable; the paper's CEM planner does **not** need gradients with respect to the actions.

## What hierarchical planning is meant to add

The lecture's **Hierarchical Planning** slide uses models at different levels of abstraction and time scales:

- **Coarse level (WM2):** Predict farther ahead using abstract states and actions. An intermediate predicted abstract state becomes a **subgoal** for the level below (e.g. “get through the gap”).
- **Fine level (WM1):** Predict shorter, concrete steps. Encode their predicted outcome into the coarse representation and score it against the subgoal. This is how the fine planner can aim for the gap without requiring every low-level move to look good against the final exit.

The aim is to search over meaningful stages rather than long strings of primitive actions. It does not remove the need for a useful abstraction, reliable predictions, or a workable search budget. The paper identifies hierarchy as future work for short planning horizons.

## Distinctions to keep straight

- **Training loss:** Was the prediction close to what really happened? It updates model weights.
- **Planning objective:** Would this candidate sequence produce what I want? It guides the search over actions with fixed model weights.
- **Energy-based model (lecture framing):** A learned compatibility score can assign low energy to plausible outcomes and higher energy to implausible ones. Plausible is not the same as desirable. The lecture writes inference in an implicit model as minimizing energy over the outcome; LeWorldModel's Transformer explicitly predicts the next vector, and its planner separately minimizes a task cost over actions.

The lecture proposes **action-conditioned prediction in an abstract representation space**, rather than treating a world model as a photorealistic video generator or full digital twin. LeWorldModel illustrates one concrete way to train and use such a model; it is not a universal training blueprint.
