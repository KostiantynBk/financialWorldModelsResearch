# Zhang, Zhang, Cucuringu & Qian (2024): Volatility Forecasting with Machine Learning and Intraday Commonality

**Reference:** Chao Zhang, Yihuang Zhang, Mihai Cucuringu and Zhongmin Qian, *Journal of Financial Econometrics* 22(2), 492–530 (online 2023; issue 2024). [Journal DOI](https://doi.org/10.1093/jjfinec/nbad005) · [Oxford journal PDF](https://ora.ox.ac.uk/objects/uuid:09619aca-a61b-465a-931f-feaacf50e880/files/rh415pb63b) · [arXiv v2](https://arxiv.org/abs/2202.08962v2) · [Source](https://doi.org/10.1093/jjfinec/nbad005). **Editions read:** the complete 45-page arXiv v2, including Appendices A–D, and the 39-page Oxford-hosted published version. The archived copy is v2. The main comparisons below match Table 3 in both editions; section numbering differs. Read 29 November 2026. Results are author-reported.

## What information pooling adds

The question is whether other stocks' recent volatility improves a **forecast**, not whether a large network can discover the effect of a trader's own order. The authors distinguish three information sets: **Single**, fit one model per stock; **Universal**, fit shared parameters across stocks while forecasting from the target stock's history; and **Augmented**, also supply lagged market-wide volatility. Pooling training cases is not the same intervention as adding a market feature. A strong baseline should get the latter too.

## Design and results (journal §§2, 4–6; Tables 1–6)

- The input data are NASDAQ order-book records via [LOBSTER](https://lobsterdata.com/). The main sample retains **93 of 100** liquid S&P 500 stocks with full coverage from July 2011 to June 2021. One-minute midquote returns are squared and summed within the target bucket, then logged. **The modeled quantity is log realized variance**, not the square root of realized variance. A daily target is the regular trading session, excluding the overnight return.
- Training starts with July 2011–June 2014, validation uses the next year, and testing initially uses July 2015–June 2016. Annual expanding splits give six test years through June 2021. Inputs use the prior 21 trading days. The model set includes seasonal/ordinary ARIMA, an intraday HAR extension, OLS, LASSO, XGBoost, MLP and LSTM; neural outputs are ensembled over initializations. The main results do not include a separately trained neural model for every stock. The 16 additional stocks in Table 4 are held out by **ticker**, as well as evaluated out of time; they are not part of the 93-stock training universe.

**Table 3, Panel A** (journal p. 509; archived PDF p. 21), QLIKE, lower is better. All entries use the **Augmented** information set:

| Model | 10-minute | 30-minute | 65-minute | 1-day, daily predictors |
|---|---:|---:|---:|---:|
| OLS | 0.430 | 0.204 | 0.171 | **0.178** |
| LSTM | **0.376** | **0.171** | **0.160** | 0.182 |

The horizon reversal matters: the nonlinear model wins this intraday comparison, not the daily-only one. The paper's **Intraday2Daily** experiment is separate: it predicts *next-session* variance using within-day observations; a 10-minute column there means 10-minute **inputs**, not a 10-minute target. Table 5 reports next-session QLIKE as low as 0.171 for a pooled MLP. Appendices A–D examine contemporaneous commonality and macro variables, architecture/tuning, pairwise forecast-loss tests, and sensitivity of HAR-D to update frequency. Contemporaneous commonality itself is not the out-of-sample forecast.

**What not to infer.** The economic exercise is a volatility-managed allocation between a risky asset and cash with an assumed Sharpe ratio, risk aversion and modeled spread costs. It is not a fixed-quantity execution test or evidence about realized fills. Full-period coverage selects the main universe; a replication should explicitly freeze the universe, winsorization thresholds and scaling at each training cutoff. Results on US equity commonality do not establish the same effect on a single crypto venue.

**Proposed project test:** Cross two choices on a new chronological sample: single-asset versus pooled training, and own-history versus own-history-plus-market-volatility inputs. Give HAR or a direct linear model and a neural predictor the same features and history. Score variance forecasts and then compare their schedules under one frozen planner. This would separate a benefit of cross-asset information from a benefit of learning latent dynamics. [Corsi](corsi-2009-har-realized-volatility.md) · [Patton](patton-2011-volatility-proxy-loss.md) · [Library index](execution-papers-reading-guide.md).
