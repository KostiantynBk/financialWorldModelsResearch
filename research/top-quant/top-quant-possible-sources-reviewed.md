# Top Quant — possible data sources and permissions (reviewed)

**Private · 1 Dec 2026 · supersedes `top-quant-possible-sources.md` (kept for the record).** This list documents what primary provider and regulator documentation says. It **does not authorize any data access, account, purchase, terms acceptance or contact**, and it is not a legal opinion. "Unknown" means the primary documents read so far do not answer the question.

## 1. Three separate permission questions, per source
Each question must be answered from the **licence or entitlement that would actually govern our use**. A product page or a website disclaimer does not answer it.
- **Q1:** may we store the data privately and train models on it?
- **Q2:** may we derive weights, scores and private reports from it?
- **Q3:** may we redistribute anything externally, including data, derived data or results?

| Source (primary documentation) | Q1 store/train | Q2 derive | Q3 redistribute |
|---|---|---|---|
| **STOXX:** Conditions of Use §§3.1, 3.4, https://stoxx.com/legal/stoxx-conditions-of-use/. Access page: https://www.stoxx.com/help | Without a licence: view-only, internal, non-commercial (§3.1). Restricted Data, which includes composition lists, may not be stored "to create historical databases" (§3.4). Full history "requires a historical license" (help page). | §3.1 bars creating a derivative "index, benchmark, model or product" without a licence. | Derived works may not be provided to third parties (§3.4). |
| **MSCI:** Index Terms, https://www.msci.com/legal/index-terms; Constituents Disclaimer, https://www.msci.com/legal/index-constituents-disclaimer; product page (not a licence), https://www.msci.com/www/product-documentation/msci-constituent-history/0163808536 | Website data: "informational, non-commercial purposes only". No automated extraction. The licence for the Constituent History product is unknown. | Website data may not be used to create "any other data or index" or derivative works. Product licence unknown. | Needs prior written consent. |
| **S&P DJI:** https://www.spglobal.com/en/terms-of-use and https://www.spglobal.com/spdji/en/disclaimers/ | Unknown. The pages were not readable here. | Unknown | Unknown |
| **FTSE Russell (LSEG):** access page, https://www.lseg.com/en/ftse-russell/index-resources/indices-subscribe-data | History exists "for a selection of indices", for subscribers. Licence unknown. | Unknown | Unknown |
| **Deutsche Börse:** Non-Display GTC v5_1 §§1, 3.4, https://mds.deutsche-boerse.com/resource/blob/5353332/70941005adce9e355b05f00d01d683b4/data/NonDisplay_GTC_5_1.pdf | Unknown for historical data: the terms define *Real-time* data. | Derived data still counts as "Information" if it can be recalculated back to the source or used as a substitute (§1). | Onward dissemination needs a separate agreement. No publication to third parties (§3.4). |
| **LSEG Datastream / Worldscope:** UP https://product.datastream.com/Navigator/HelpFiles/DatatypeDefinitions/en/0/UP.htm; RI https://product.datastream.com/Navigator/HelpFiles/DatatypeDefinitions/en/0/RI.htm; product page https://www.lseg.com/en/data-analytics/financial-data/company-data/fundamentals-data/worldscope-fundamentals | Unknown. These are field definitions and a product page, not a licence. | Unknown | Unknown |
| **SEC EDGAR:** Website Dissemination, https://www.sec.gov/privacy; access policy, https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data | The SEC page says information *presented on sec.gov* "may be copied or further distributed … without the SEC's permission". Whether that covers every item inside every filing (for example, third-party material) is **unknown**. Automated access requires a declared User-Agent, which identifies the requester; that is the owner's decision. | Unknown, beyond the statement above. | Unknown, beyond the statement above. |
| **Japan EDINET:** FAQ, https://disclosure2dl.edinet-fsa.go.jp/guide/static/disclosure/WZEK0090_001.html | The FAQ points to separate terms of use, which were not read: unknown. API access requires registration. | Unknown | Unknown |
| **EU (ESMA):** ESEF, https://www.esma.europa.eu/issuer-disclosure/enforcement-corporate-reporting; OAM directory, https://www.esma.europa.eu/access-regulated-information; ESAP, https://www.esma.europa.eu/esmas-activities/data/european-single-access-point-esap | Depends on each national OAM: unknown. ESAP public access is scheduled from July 2027, and coverage of earlier filings is unknown. | Unknown | Unknown |

## 2. Distinctions the study's data must keep
- **When a membership change took effect vs when it was knowable.**
  - Providers announce changes before they take effect. The universe used for a decision should follow the *effective* date. Anticipating a change requires an announcement timestamp that we have documented.
  - If only effective dates exist, do not anticipate changes.
  - Deletions and delistings must be in the history, never inferred from today's list.
- **Raw quote vs executable fill.**
  - An unadjusted close is a valuation reference. It does not show that an order would have filled at that price.
  - Datastream's UP is "padded" (carried over non-trading days), so a padded value is not a trade.
  - RI reinvests dividends at the ex-date close, which is a reinvestment convention, not a cash ledger.
  - The Arena's official valuation price governs the shadow score. Our fill rule stays a labeled assumption.
- **Filing time vs first-public time.**
  - EDGAR shows an acceptance time to the second. Dissemination can be later and depends on filing type (https://www.sec.gov/about/webmaster-frequently-asked-questions; access page above).
  - Use the first-public time where it is verified. Otherwise apply a conservative lag after acceptance, and state it.
- **First-published vs current values.**
  - The SEC Financial Statement Data Sets were reprocessed in December 2024 (https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets).
  - The XBRL "frames" API returns the value last filed for each entity (https://www.sec.gov/search-filings/edgar-application-programming-interfaces).
  - EDINET gives corrected reports a new document ID and keeps documents only for their public-inspection period (FAQ above).
  - None of these alone is a first-published vintage history. That must be reconstructed from the original filings and their amendments.

## 3. Official cost and score no-go (separate from data rights)
There is **no Arena-replicating shadow score**, only our own labeled metrics, if the organizer's published documents, readable **without registration or accepting terms**, do not give any one of these:
- the fee and spread model;
- the valuation and execution price and window;
- dividend and corporate-action treatment;
- cash return;
- the exact score: period definition and observation frequency of the volatility.

Never guess, infer from the leaderboard, or enter an account to find out.

## 4. Data no-go (study level)
Stop and report the gap if any of these holds:
- point-in-time membership including deletions cannot be obtained under terms that answer Q1 and Q2;
- delisting outcomes are unknown;
- first-published fundamentals with first-public times cannot be reconstructed. In that case only the market-data-only variant, labeled narrower, may proceed, and only if its own data pass.

Never substitute today's constituents, adjusted-only histories that are revised after the fact, or restated values.

## 5. Questions to answer on reveal day (from published documents only; no contact)
1. Which index? Does the organizer supply point-in-time constituents (effective dates, announcement dates, deletions), raw prices, corporate actions and dividends? Under what Q1–Q3 terms?
2. Are external data, including fundamentals, permitted?
3. The §3 cost and score items.
4. Is the backtesting tool usable without registration? If not, it is not used without the owner's approval.
5. Which regulator covers the index's issuers, and does its documentation give first-public times and amendment history?
