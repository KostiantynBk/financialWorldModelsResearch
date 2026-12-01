# Top Quant synthetic ledger (Stage 2, private)

An invented-company portfolio ledger for the private Top Quant equity study design (contract v2 plus the navigator's
binding clarifications). **Synthetic only**: fictitious ids (`ZZQ-*`), a fictitious year (9001), an invented
calendar and invented prices. No market data, network, official parameters or official score are used. Outputs are
mechanics checks, not evidence about any strategy. Keep this folder and its outputs private.

Python 3.10+ standard library only; runs offline.

```bash
cd experiments/top-quant-synthetic
python run_fixtures.py                       # 133 hand-calculated checks vs the ledger; exit 1 on mismatch
python -m unittest discover -s tests -v      # 61 tests: fixtures, fail-closed validation, invariants, audit regressions
```

## API (package `synthledger`)

| Object | Role |
|---|---|
| `make_calendar(n, holidays=...)` / `Calendar` | Invented sessions with aware open/close times (`FICT+01`, fixed offset). |
| `MarketData(calendar, quotes, membership, filings, actions)` | Common, immutable exogenous snapshots shared by every arm. Validates everything on construction. |
| `Quote(price, tradable)` | Raw (unadjusted) close used as mark and fill price; `tradable=False` = halted with stale mark. |
| `MembershipEvent(sec, "ADD"/"EXIT", announced_ts, effective_session)` | Point-in-time constituents. |
| `Filing(company, period_end, revision, release_ts, values)` | Fundamentals as first published (`revision 0`); restatements are stored, never served. |
| `Split`, `CashDividend`, `StockDistribution`, `CashAcquisition` | Supported corporate actions. |
| `market.as_of(t)` → `AsOfView` | Everything knowable at the close of `t`: `quote`, `eligible_for_next_fill`, `filings`, `announced_actions`, `total_returns`. Asking for later data raises `LookAheadError`. |
| `Ledger(market, arm, Assumptions(), start_session)` | One self-financing book per arm, starting 100% cash with NAV 1 at the start close. |
| `Decision.hold(arm, t)` / `Decision.weights(arm, t, label, {sec: w})` | Announced at the close of `t`, filled at the close of `t+1`. Cash = 1 − Σw. |
| `PolicyContext` (`ledger.policy_context(lookback)`) | The **only** object a policy receives in `run`: a frozen, materialized copy of what is known at the close of t (quote history ≤ t, own holdings/cash/receivable schedule, members, names eligible for the next fill, announced events/actions, usable first-published filings, fee inputs). No `MarketData`, `Ledger`, execution methods or mutable references; `quote(s>t)` raises `LookAheadError`; `fingerprint()` hashes the content. A discipline boundary for honest code, not a Python security sandbox. |
| `ctx.prefill()`, `ctx.projection(target)`, `ctx.projected_fee_fraction(target)` | f̂ from t-only inputs (see below). The ledger records exactly this value in the decision. |
| `ledger.submit`, `advance`, `run(policy, until)`, `finish()` | Decision record (with SHA-256, f̂ and `projected_unquoted_notional`), session processing, terminal mark. |
| `ledger.daily` (`Day` rows), `ledger.events`, `ledger.decisions` | NAV, equity, cash, receivable, fees, traded value; event log; timestamped decisions. |
| `plan_rebalance`, `apply_caps` | Pure trade arithmetic; cap helper with pro-rata redistribution and cash fallback. |
| `metrics`: `log_returns`, `max_drawdown`, `annualized_mean_log_diff`, `shadow_score`, `summarize` | Research metrics and an unranked, unofficial shadow score. |

## What happens in session s

1. **Start of s.** Cash remuneration (placeholder 0). Corporate actions apply to the holdings at the close of s−1: split → share count × ratio; cash dividend → receivable (paid at its pay session); stock distribution → new shares. **Every entitlement is computed from one snapshot of the holdings at the close of s−1 and the changes are applied afterwards, so results do not depend on input order** (e.g. shares distributed into B on B's ex-date earn no B dividend). Receivables due are paid. No fees.
2. **Close of s: compulsory events, for every arm including HOLD, charged once.** Cash acquisition → receivable (no fee). Index exit effective at s and distributed non-members → sold at this close (fee k on the traded value) if tradable, otherwise kept, marked at the stale price and sold at the first tradable close.
3. **Close of s: the fill** of the decision announced at the close of s−1, computed from the arm's **own drifted** holdings at s prices. HOLD sends no order.
4. **NAV(s)** = positions at marks + cash + receivables, net of all fees.

**Fill arithmetic** (`plan_rebalance`). NAV includes receivables. Target weight on names that are not members at the fill stays in **cash** (no reselection). Halted names are frozen; with frozen value fraction φ and frozen target weight w_H, the rest of the target is scaled by min(1, (1−φ)/(1−w_H)), so unfilled weight stays in cash rather than moving to other names. Sells go to target and receive p(1−h)(1−k). Buys cost p(1+h)(1+k) and are scaled by λ = min(1, cash after sells / cost of all buys), so receivables cannot be spent and the book is never levered. Fee = k × equity traded value at execution prices; spread cost is reported separately. Each fill asserts NAV_after = NAV_before − fee − spread.

**Projected cost f̂** (`prefill_state` + `project_plan`, used by both the policy and the ledger record). From t-only inputs, valued at t marks, in the ledger's own order: cash remuneration; receivables due by the fill session become cash; held names cash-acquired at the fill session leave for their consideration (a receivable, cash only if paid that session, no fee); other compulsory sales known at t of names tradable at t become cash **net** of their fee and spread. Only cash is spendable; later receivables are NAV but not spendable. Then the fill arithmetic runs at t prices. Compulsory costs are common to every action and are not part of f̂. An eligible name with **no quote at t** (e.g. a preannounced addition first quoted at t+1) is bought by its target value: fees and spread depend only on traded value, so no price is invented; such names are assumed tradable and listed in `projected_unquoted_notional`. With t+1 prices equal to t prices and no ex-date at t+1, f̂ equals the realized fill cost / pre-fill NAV (tested on 48 combinations). Approximation: entitlements whose ex-date is the fill session are not projected (their value stays in the cum price at t).

## Conventions and placeholders

Nothing below is an official Arena setting (`OFFICIAL_PARAMETERS` is empty; `UNKNOWN_PRE_REVEAL` lists the gaps).

| Item | Value here | Status |
|---|---|---|
| Fee k on equity traded value | 10 bps | Placeholder (contract App. D) |
| Half-spread h, separate from k | 0 (fixture F18 uses 5 bps) | Placeholder |
| Fill/valuation price | close of t+1 | Placeholder; the only supported mode |
| Cash return | 0 per session | Placeholder |
| Weight cap | none (ledger rejects targets above a set cap) | Placeholder |
| Filing usable | at the close of the first session that opened at/after release (`filing_min_full_sessions=1`) | Study convention |
| Entitlement | holdings at the close before the ex session | Study convention |
| Distributed non-member | sold at the close of the ex session | Study convention |
| Terminal | mark to market, no liquidation, no fee | Contract v2 App. A |
| Shadow score | (V_end/V_start − 1) / sample stdev of session simple returns; undefined if the stdev ≤ 1e-12 | Placeholder shape, **unofficial**, never ranked |

## Fixtures (`run_fixtures.py`, all hand-calculated in `synthledger/fixtures.py`)

F01 entry from cash with buy scaling · F02 fee from own drift, cross-stock, same label ≠ same trade · F03 HOLD no order/no fee · F04 split · F05 dividend once, entitlement timing · F06 mandatory exit once under HOLD and rebalance · F07 future addition · F08 exit announced between decision and fill · F09 halted name at fill · F10 mandatory exit while halted · F11 filing release time, timezone, restatement · F12 shadow score undefined at zero denominator · F13 terminal without phantom fee · F14 caps and cash fallback · F15 distributed non-member · F16 cash acquisition · F17 receivable not spendable · F18 spread placeholder · F19 no reselection after a t+1 shock · F20 preannounced addition with no quote at t costed by notional · F21 compulsory consideration is NAV but spendable only once paid.

## Unsupported or fail-closed (raises `InputError` / `LedgerError`)

- Non-`ZZQ-*` ids, years before 9000, naive timestamps, non-finite or non-positive prices, a member without a quote.
- Membership not alternating ADD/EXIT, two changes in one session, or announcement after the effective close.
- Corporate actions not announced by the close before they take effect; two actions for one security in one session (ordering ambiguous); a stock distribution **into** a security that is split or cash-acquired the same session (pre- or post-split ratio? converted?); dividend paid before ex; a cash acquisition without an index exit the same session; distributions without a quote. Other action types (rights issues, stock-for-stock mergers, tender offers, etc.) are **unsupported** and rejected.
- Filings without a first-published revision, restatements not released after the original, or periods ending after release; filing values that are not (non-empty field, finite number) pairs or repeat a field. Values are copied into immutable tuples at construction, so later mutation of the caller's objects cannot rewrite history.
- **Halted until re-added** is not modeled and is rejected for every arm alike: re-adding a name whose previous exit session is untradable, or distributing a halted non-member that is added later (a deferred compulsory sale would straddle the addition). The ledger also refuses a pending compulsory sale of a current member.
- Decisions for another arm or another session than the ledger's current close, a second pending decision, short or levered weights, duplicates, ineligible or future constituents, weights above a configured cap, HOLD with a target.
- A held position without a mark; the ledger closes itself after any error inside a session.
- A decision still pending at `finish()` (its fill would fall outside the window).
- Not modeled: market impact (our trades never move prices), lot sizes (fractional shares allowed), DST, intraday fills, taxes, borrowing, multiple currencies. Twenty-session schedule enforcement and allocator rules (menu, ties, missing-beta medians, risk budget) belong to the next stage.
