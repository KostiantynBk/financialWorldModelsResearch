# Protocol amendment 2 — 7 Dec 2026 ~21:25 GMT+1, after the v1 register build, before any outcome lookup

No outcome, price or later-filing information has been read. The v1 register and seal are kept unchanged as `out/register-v1.json` and `out/SEAL-cohort-v1.json` (158 cases, 79 admitted).

Two deterministic parsing defects in the point-in-time listing gate (`code/enrich.py`) were found by inspecting the v1 gate inputs (not outcomes):

1. **Exchange display text in inline XBRL.** For 35 cases, `dei:SecurityExchangeName` on the as-filed cover carried display text ("The Nasdaq Stock Market LLC", "New York Stock Exchange", "NYSE American LLC") instead of a code. The gate compared against {Nasdaq, NYSE, NYSE American} literally and left these unknown, so they weren't admitted. Fix: normalise the display text with the same exchange patterns used for cover text (NYSE Arca kept separate, not a major listing).
2. **Pre-2019 covers that omit the exchange.** For 8 cases, the event 8-K and the latest periodic cover named the 12(b) security but no exchange. Fix: if the cover still gives no exchange, read the as-filed statement in the body of the latest 10-K (else latest 10-Q) filed on/before the event date ("our common stock is listed/traded/quoted on …"). Source recorded as `periodic_body_<form>_<date>` with the matched sentence in `exchange_evidence`. If nothing matches, the listing stays unknown and the case is not admitted.

The admission rule is unchanged: a case must have major-US-exchange listing evidence dated on/before the event, and must not be an as-filed shell.
