# Execution research: nine primary papers

**World Models for Finance · full-text reading library · 29 November 2026.** This is the set cited in the execution research review: the three linked in the reply (Almgren & Chriss, Nevmyvaka et al., Nigmatulin et al.) and all six additional papers in the written assessment. Each entry links an original research note and the edition read (see the source and fingerprint manifest). The nine archived editions total **215 pages**. Notes distinguish analytical results, empirical associations, replay and controlled simulator interventions from proposed project tests. Published results were read, not independently reproduced as part of this literature task.

## Where to start

- **For the execution objective:** start with **Almgren & Chriss**. A schedule can be preferable because it carries less inventory risk even if its mean execution price is worse. **Almgren (2012)** explains when forecast-dependent impact makes an additive inventory-risk penalty different from the variance of total shortfall.
- **For the next observation or feature:** read **Nevmyvaka et al.** alongside **Cont et al.** A variable may explain a price change without predicting the next one, or predict execution cost without changing the action that minimizes it.
- **For an action-conditioned world model:** read **Obizhaeva & Wang**, then **Nigmatulin et al.** The former gives a known response that can be recovered in simulation; the latter separates mechanical fills from learned reaction and tests whether impact decays after the order stops.

## Execution objectives and decisions

| Paper and note | What to use it for | Source for the edition read |
|---|---|---|
| [Almgren & Chriss (2001)](almgren-chriss-2001-optimal-execution.md) | Cost–risk frontier; when a static schedule is a serious benchmark | [December 2000 manuscript · 42 pp.](https://doi.org/10.21314/JOR.2001.041) |
| [Almgren (2012)](almgren-2012-stochastic-liquidity-volatility.md) | Fixed-coefficient, rolling and stochastic-control schedules under changing liquidity | [Journal · 19 pp.](https://doi.org/10.1137/090763470) |
| [Nevmyvaka, Feng & Kearns (2006)](nevmyvaka-feng-kearns-2006-rl-execution.md) | Variable selection by whether it changes execution decisions; train/test replay assumptions | [ICML author copy · 8 pp.](https://doi.org/10.1145/1143844.1143929) |

## Forecasts and how to score them

| Paper and note | What to use it for | Source for the edition read |
|---|---|---|
| [Corsi (2009)](corsi-2009-har-realized-volatility.md) | Why a three-horizon realized-volatility model is hard to beat | [Journal · 23 pp.](https://doi.org/10.1093/jjfinec/nbp001) |
| [Patton (2011)](patton-2011-volatility-proxy-loss.md) | When QLIKE can rank variance forecasts with noisy observations, and when it cannot | [Journal · 11 pp.](https://doi.org/10.1016/j.jeconom.2010.03.034) |
| [Zhang et al. (2024)](zhang-et-al-2024-intraday-volatility-commonality.md) | Separate extra market information, cross-stock pooling and model nonlinearity | [arXiv v2, with appendices · 45 pp.](https://doi.org/10.1093/jjfinec/nbad005) |

## Order flow, market impact and resilience

| Paper and note | What to use it for | Source for the edition read |
|---|---|---|
| [Cont, Kukanov & Stoikov (2014)](cont-kukanov-stoikov-2014-order-book-events.md) | Event-based OFI versus trade imbalance; contemporaneous impact versus forecasts | [arXiv v3 · 26 pp.](https://doi.org/10.1093/jjfinec/nbt003) |
| [Obizhaeva & Wang (2013)](obizhaeva-wang-2013-supply-demand-dynamics.md) | Structural benchmark for replenishment, transient impact and optimal slicing | [Journal · 32 pp.](https://doi.org/10.1016/j.finmar.2012.09.001) |
| [Nigmatulin et al. (2026)](nigmatulin-et-al-2026-lob-impact-benchmark.md) | Visible vs. mechanics-only injections and post-execution relaxation | [arXiv v1 / ICAIF · 9 pp.](https://doi.org/10.1145/3858063.3858909) |

**Editions and provenance:** Years in the left column are publication years; PDF labels identify the actual edition. For Zhang et al. the note also links and cross-checks the published Oxford copy. The [archive manifest](editions.json) records each source URL, journal or proceedings DOI, page count, size and SHA-256. [Download the nine citations as BibTeX](references.bib). PDFs are kept in the private project library for reading, outside the public Git checkout; no market data or pretrained weights are included.

**Previously filed, not duplicated:** [HRT's industry write-up](hrt-2026-rl-optimal-execution.md), [Merchant et al. on market representations](merchant-2026-financial-world-modeling.md), [Acero on synthetic order books](acero-2026-market-microstructure.md) and [Lambda's industry study](lambda-2026-market-microstructure-world-model.md).
