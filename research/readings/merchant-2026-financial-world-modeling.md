# Merchant et al. (2026): Towards Financial World Modeling

**Reference:** Humzah Merchant, Alec Guthrie, Simon Mahns, Randall Balestriero, and Bradford Levy, *Towards Financial World Modeling*, arXiv:2610.09048v2, revised 13 October 2026. [Versioned paper](https://arxiv.org/html/2610.09048v2) · [arXiv record](https://arxiv.org/abs/2610.09048v2) · [DOI](https://doi.org/10.48550/arXiv.2610.09048). Read 25 November 2026. Results below are reported by the authors, not independently reproduced.

## Main takeaway for World Models for Finance

**A good short-horizon forecast does not tell you whether the encoder has learned a useful market state.** Encoders with similar forecast scores organize observations differently: some emphasize firm identity, others shared market conditions or cross-asset comovement. Forecasting and latent-organization rankings had a Spearman correlation of only −0.19. Evaluate both, against strong simple baselines and across market regimes, before choosing an encoder for a downstream application.

This is evidence about the **observation encoder**, not a complete world model. The encoder observes recent single-stock quote and trade aggregates; frozen linear probes predict cross-sectional ranks of 15-minute returns, realized-volatility changes, and quoted-spread changes. Separate probes test the structure of the embeddings. There is no candidate action, inventory, or execution state in the encoder, and the paper does not validate multi-step scenarios, action-conditioned dynamics, counterfactual fills or market impact, or a planner. The spread target is a proxy for trading costs, not realized execution cost.

## Data and protocol (§§3–4)

- **Market-1T:** Nearly one trillion one-second aggregates from consolidated U.S. equity quote and trade feeds (SIP/CTA/UTP via Massive), covering the evolving U.S.-traded equity universe from 2008 through 2025. Each record contains 11 features: end-of-interval national best bid/ask prices and sizes, trade OHLC and VWAP, traded volume, and trade count. This is top-of-book and trade-bar data, not full-depth LOB, queue position, or event sequencing within a second.
- **Benchmark universe:** A liquid subset, recomputed monthly using the preceding month only. Common stocks must have average VWAP above $5, average daily dollar volume of at least $20M, and trades in more than 20% of regular-session seconds. Normalization statistics are fitted on training data only. Do not generalize the results to illiquid securities, other asset classes, or longer horizons without testing.
- **Splits and comparisons:** 18 training strategies (4 supervised, 14 self-supervised), plus an untrained random ViT floor; conventional finance and frozen time-series foundation model baselines are reported separately. The paper reports 32 sampled evaluation months, six preceding months for training (except externally pretrained foundation models), and five separate months for tuning. The paper describes the benchmark against the 2008–2025 corpus; the [code README](https://github.com/fin-ai-lab/tfwm) gives 2008–2023 as the actual span of the 32 scored months. Use the released evaluation artifacts to establish exact dates for replication.
- **Scoring:** Ridge probes on frozen embeddings use the full probe-training pool; probe fit size materially changes scores. Forecast rank IC is the cross-sectional Spearman correlation between scores and realized outcomes, averaged over decision times and evaluation months. The return target compares VWAP over the minute just after the input ends with VWAP over the minute beginning 15 minutes later. Latent assessments include effective rank, retrieval by firm/day/industry, and recovery of factor loadings and factor subspaces from realized returns. The factor labels are estimated from evaluation-month returns; cross-validation holds out firms, so this is a retrospective structural probe, not a forward covariance forecast.

## Selected reported results

| Frozen encoder + ridge (Table 2) | Return IC | Volatility-change IC | Spread-change IC |
| --- | ---: | ---: | ---: |
| Supervised multihead | **0.0311** | **0.0941** | 0.2455 |
| Supervised spread-only | 0.0178 | 0.0762 | **0.2517** |
| TS2Vec | 0.0205 | 0.0719 | 0.1500 |
| LeJEPA, time warping | 0.0204 | 0.0721 | 0.1691 |
| TimeMAE | 0.0199 | 0.0706 | 0.1408 |
| Untrained random ViT | 0.0170 | 0.0694 | 0.1692 |

- **Forecasting (§4.1):** Multihead supervision led the return and volatility probes; spread-only supervision led on spread change. The best self-supervised arms modestly improved on the random ViT for returns and volatility; none exceeded it on spread change. A random encoder still has a fitted readout and is not a no-information baseline.
- **Regime, scale, and decay (Figures 5–7):** Evaluation month explained 97.2%, 98.9%, and 99.9% of measured variance in the authors’ month-versus-seed comparison for returns, volatility, and spreads, respectively. In their default supervised scaling experiment, ViT-Tiny beat ViT-Base on all three targets even when Base used 10× the training FLOPs. Compared with matched models trained closer to evaluation, five years of age cost about 20% of baseline volatility IC and 10% of spread IC; returns were more persistent. These are findings within the tested setup, not universal model-size or retraining rules.
- **Latent geometry (§4.2):** Same-stock positive pairs emphasized persistent firm identity, with bid/ask sizes a salient feature; cross-stock views at the same time better emphasized common market conditions. TimeMAE and supervised multihead formed the frontier on the authors’ composite forecasting/organization rankings. A feature being decodable or useful for retrieval does not show that it is sufficient for future dynamics or decisions.
- **Decision value (Appendix D):** Across 2,448 portfolio implementations, universe selection, construction, risk modeling, rebalancing, and execution assumptions moved backtested Sharpe more than encoder choice; IC was strongly associated with Sharpe after averaging over implementations. An IC improvement is not evidence of live profitability or better execution.

## How to use this reference (proposals, not reported results)

1. **Reproduce an encoder benchmark before comparing architectures.** Start with the documented January 2020 evaluation month (train July–December 2019) as a smoke test. Compare a ridge on simple lagged features (e.g., recent returns, realized volatility, quoted spread, and activity), a frozen random ViT plus ridge, and a supervised multihead encoder; add one self-supervised arm if useful. Fit preprocessing and probes on training only, give the probes matched training pools, and compare paired monthly IC differences over multiple chronological periods. Add day/firm retrieval and a cross-asset diagnostic; if the trained encoder does not improve on simple baselines out of time, report that before investing in rollouts.
2. **Test the intended application separately.** For risk, test whether cross-asset embeddings improve forward covariance or scenario calibration versus rolling/shrinkage baselines; retrospective factor recovery is not sufficient. For execution, separate external market state from inventory and order state, then compare with a simple policy after modeled costs/slippage. State a no-impact assumption explicitly or validate an intervention-aware simulator before claiming impact or counterfactual effects.

**Connection to [Acero (2026)](acero-2026-market-microstructure.md):** Merchant et al. benchmark what a latent state preserves on a broad real-market corpus of time bars; Acero tests next-event dynamics and passive rollouts in controlled order-book simulators, with limited real-stream transfer. They address different stages and data resolutions. Neither validates action-conditioned financial planning. No dataset, architecture, or application has been selected by this note.

## Reproducibility links

- [Benchmark code and released result files](https://github.com/fin-ai-lab/tfwm) (MIT code). The README documents table regeneration from checked-in results and single-month training examples for spread supervision and time-warped LeJEPA. Regenerating published tables from stored outputs is not an independent rerun.
- [Released encoder checkpoints](https://huggingface.co/collections/fin-ai-lab/tfwm-pre-trained-encoders-6ab871e942535b9c6041698d) · [Market-1T sample](https://huggingface.co/fin-ai-lab). The code README reports July 2019–December 2020 (230,025 ticker-days), with five months of checkpoints and four retrainable from the sample. Check the dataset/weight cards for terms. Full-corpus access was not verified.
- [Full-dataset assembly code](https://github.com/fin-ai-lab/market-1t). The paper and repository say Massive was working to host a complete open release. No data or weights were copied or redistributed for this note.
