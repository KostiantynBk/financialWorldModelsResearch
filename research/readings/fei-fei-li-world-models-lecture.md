# Fei-Fei Li’s world models: from Marble to Atlas

Notes on the 42:51 [Welch Labs explainer and interviews](https://www.youtube.com/watch?v=hORDMRY_bZ0), saved 2026-11-24. This is a video about Fei-Fei Li and World Labs, not a standalone lecture by Li. The English auto-generated transcript (not redistributed) covers all 17 chapters; names and technical terms in it are not corrected. The transcript and stills are not included.

## The three decisions behind Atlas

1. **Change the prediction target.** [Marble](https://worldlabs.ai/blog/marble-world-model) builds a reusable 3D scene and renders views through it. Gaussian splats describe the scene as many translucent primitives in 3D. The interview describes rendering through splats as a quality bottleneck for some views. Atlas can instead generate the requested image and depth directly. It can still turn those outputs into point clouds or splats when an explicit 3D asset is needed.
2. **Make the architecture autoregressive and multimodal.** [Atlas](https://worldlabs.ai/blog/atlas#model-architecture) encodes reference images, their camera poses, and other inputs into a shared spatial context. It generates successive elements conditioned on that context, using diffusion (rectified flow) to generate continuous outputs. Generated views can be added to the context for subsequent requests. A camera **pose** specifies where the camera is and how it is oriented; unlike “move left” in a prompt, it is a geometric input.
3. **Pretrain from scratch.** The team wanted control of the data, architecture, and training stack rather than retrofitting an existing bidirectional video generator. World Labs reports improved results with more training compute, and the interview describes compute as the current bottleneck for Atlas. That is a report about their experiments, not proof of indefinite scaling or a contradiction of Li’s earlier point that real robot experience is scarce.

## Why predict a new view?

[05:23](https://youtu.be/hORDMRY_bZ0?t=323) contrasts classic **NeRF**, which fits a representation of one captured scene and renders it from new angles, with models trained on broad datasets that can fill in what was never captured. [06:43](https://youtu.be/hORDMRY_bZ0?t=403) compares Sora’s video generation, Genie’s interactive environments, and V-JEPA’s representation prediction. They are different answers to what a world model should predict, not variations of the same model.

At [10:58](https://youtu.be/hORDMRY_bZ0?t=658), Li’s analogy is that the **next view is the next token**. To predict what a room looks like from the other side, a model needs to account for layout, occlusion, what surfaces look like from a different angle, and what might be outside the original frame. “Next” means the view requested next; the viewpoint may change without any time elapsing in the scene. What the camera never observed is a plausible completion, not a measurement. Multiple real views can constrain those guesses.



## The forcing methods: what changes between them?

| Method | Training or generation setup | Why it matters |
| --- | --- | --- |
| **Bidirectional clip diffusion** ([17:15](https://youtu.be/hORDMRY_bZ0?t=1035)) | The example jointly denoises a block of frames. Earlier and later positions can attend to one another. | Useful for consistency inside a clip. [CameraCtrl](https://arxiv.org/abs/2404.02101) can condition a video model on a supplied camera path; that is not the same as choosing each move *after* seeing the previous result. |
| **Teacher forcing** ([21:38](https://youtu.be/hORDMRY_bZ0?t=1298)) | Train the causal next-frame model with real past frames. During rollout, feed back generated frames instead. | The train–inference mismatch is **exposure bias**: predictions become inputs, so errors can compound. A causal mask prevents looking ahead, but does not solve this mismatch. |
| **Diffusion forcing** ([25:14](https://youtu.be/hORDMRY_bZ0?t=1514)) | Train a causal model to denoise sequence elements with independently sampled, explicitly encoded noise levels. | A rollout can keep clean history while denoising one or more future elements. The [paper](https://arxiv.org/abs/2407.01392) reports more stable long rollouts on its tested sequences, not a general guarantee against drift. The video’s schedule diagrams compare noise patterns; matching noise levels alone does not turn a causal model into a bidirectional one. |
| **Modality forcing** ([28:56](https://youtu.be/hORDMRY_bZ0?t=1736)) | Assign separate noise levels to data types, not just time positions. In the [paper](https://arxiv.org/abs/2606.13676v1), one model can condition on RGB to estimate depth, condition on depth to generate RGB, or generate them together. | The explainer connects this research to Atlas, but the modality-forcing paper describes a post-training method, not a complete recipe for the separately pretrained Atlas. |



## Robotics and the LeCun comparison

- **Robot experience, not just prettier footage.** Li ties World Labs to ImageNet and Stanford’s [BEHAVIOR project](https://behavior.stanford.edu/): trying to train robots exposed a shortage of varied, useful interactions. In the [real-to-sim-to-real segment](https://youtu.be/hORDMRY_bZ0?t=1970), real recordings help reconstruct the environment, a separate physics simulator handles interactions and policy training, and policies return to real hardware for validation. [World Labs’ demonstration](https://worldlabs.ai/blog/real-to-sim-to-real) is evidence for this hybrid setup on tested tasks, not evidence that Atlas itself is a robot policy, general-purpose physics simulator, or proof of safe transfer.
- **Atlas vs. LeCun’s JEPA.** Atlas predicts requested observations such as RGB and depth from posed context. The LeWorldModel example (not redistributed) predicts how an encoded state changes under candidate robot actions; a separate planner scores those predictions to choose an action sequence. Camera pose control is not equivalent to modeling a physical action like picking up a cup, and generating realistic views is not the same as choosing what a robot should do.
- **Trading analogy, not a result.** The [HRT sponsor segment](https://youtu.be/hORDMRY_bZ0?t=918) describes order-book replay with hypothetical interventions and simulations of how other participants might respond. The useful distinction is recorded replay versus a response model that changes its simulated outcome when your order changes. The segment does not disclose an architecture or establish that Atlas, diffusion forcing, or JEPA improves trading results.
