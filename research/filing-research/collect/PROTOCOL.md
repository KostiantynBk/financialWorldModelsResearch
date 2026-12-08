# Automated early-commercialization case collection — protocol v1 (frozen before extraction)

**Owner:** Claude (Opus 5.5, session `261207-fresh-dune`), taking over from navigator `261129-frosty-jasmine` at the user's request (7 Dec 2026). Collection only: no prices, returns, models, trades, Arena, Git or publication.

## Question this dataset serves
Find, without supplied names, dated public moments when a small operating company announced **early external commercial validation of a product before it shows up as established revenue** — the situations where a price may or may not already reflect the prospect. Cases are kept regardless of what happened next.

## Discovery (name-free)
- Source: SEC EDGAR full-text search (efts.sec.gov, public), forms 8-K (incl. exhibits), file dates **2018-01-01 → 2022-12-31** (≥4 years of follow-up available).
- Fixed phrase family (28 phrases, see `out/efts_hits_raw.json`): lane **C** customer commitment (first/initial purchase/commercial/production order, first design win, first commercial customer/contract…), lane **P** production/deployment (first commercial-scale, first production run, first commercial deployment/shipment/units…).
- Generic app User-Agent, no personal contact; ≤4 req/s; no names, tickers, product terms or later outcomes as inputs.

## Prefilter (deterministic, `code/prefilter.py`)
Drop blank-check SIC 6770; keep only primary 8-K and EX-99.* (issuer releases/presentations); drop contract/charter/underwriting exhibits; drop matches whose ±160-char neighbourhood is definitional/consumer/contract boilerplate.

## Extraction (LLM reader, verbatim-quote verified)
For each kept match, a reader using **only the supplied text** records: event type, status (completed/received vs expected), whether the filer (or subsidiary) is the supplier, product, customer (as named), stated value, verbatim quote. Outside knowledge and later outcomes are prohibited. Every quote must be an exact substring of the source window (whitespace-normalized) or the record is rejected.

Event types: `first_order_new_product` · `first_order_new_customer` · `first_order_new_market` · `first_production_scale_run` · `first_commercial_deployment_or_delivery` · `design_win` · `planned_or_expected` · `third_party_event` · `boilerplate_or_irrelevant`.

## Admission to the case register (decided before any outcome lookup)
1. Event type in {first_order_new_product, first_production_scale_run, first_commercial_deployment_or_delivery, design_win, first_order_new_customer, first_order_new_market}; status completed/received; filer is supplier.
2. **One trigger per issuer:** earliest qualifying event in window (later ones kept as prehistory/follow-up evidence, not new cases).
3. **Point-in-time eligibility** from filings dated **on/before** the event: not a shell (latest 10-Q/10-K `dei:EntityShellCompany`), operating SIC, common stock listed on Nasdaq/NYSE/NYSE American per the as-filed cover page (OTC kept in the log, flagged non-investable), as-filed financial context (revenue, cash, shares, operating cash flow) taken by **filed date ≤ event date**.
4. **Early-stage flag** (not a gate): latest as-filed annual revenue < $50M or absent.
5. Primary reference class = lane C first commercial commitment (`first_order_new_product` + `design_win` + `first_commercial_deployment_or_delivery` for precommercial products). Other types reported as separate strata, never pooled silently.

## Outcomes (separate pass, after cohort freeze)
Business follow-up within 24 months from later filings of the same CIK only (repeat/follow-on orders, revenue path as-filed, financing/dilution, Form 25/15 delisting, Item 1.03 bankruptcy, Item 2.01 M&A). Silence ≠ failure. **Shareholder returns need a licensed/permitted price history and are not computed here.**

## Known limitations (stated up front)
EDGAR 8-K only: companies announcing via newswire without an 8-K are missed, and the EDGAR date can be later than the first public release (conservative clock). Phrase vocabulary bounds recall. EFTS `display_names` show **current** tickers; as-of identity comes from the filing itself.
