# Auditor observations (Opus, verbatim summaries of each auditor's final message)

## audit_2 (E13–E19; 7 events)
- All 7 material, all types correct; one item (E14) with real errors.
- E14: clinical-trial data presentation marked reported_result (should be achieved); quote is a fragment ("6 month data at a late breaking trial session …") that does not support the outcomes in the summary.
- E18: quote is the company's plan to request a hearing rather than the delisting-notice sentence; indirect support; stockholders'-equity shortfall in summary unsupported by quote.
- E13: results summaries pack several figures while the quote supports one; figures correct but mostly uncheckable from the quote alone.
- Good: separate operational items from earnings releases recorded as own events (E16); amounts/counterparties consistently right on financing and listing events.

## audit_1 (E01–E12; 12 events)
- All types, statuses and summaries correct; 2 events judged not material (E03 vague trade-show product plan; E10 "looks to ramp up capacity"); 2 quotes do not support the event alone (E06 "includes a $3.4 million"; E01 covers only the amended inventory price, not the settlement/$327,113 payment).
- Auditor worried the main news of E03/E10 filings went unrecorded. **Coordinator check (events.jsonl): not missed.** E03 filing also has preliminary Q1 revenue $6.0–6.2M (results updated) and slipped headend orders (delay); E10 filing also has 229-system delivery and COO appointment. Only the extra vague plan events are noise.
- Earnings-release operational items split out correctly with sensible first-of-kind flags (E04, E06, E08, E09); E09 thin ("additional orders", no amount/customer).
- Accepted calls: director retirement effective later as achieved (E05); backlog under results (E11); project handover under delivery (E12).

## audit_3 (E20–E27; 8 events)
- 7/8 material (E23 advisory panel not material; E24 shock test borderline); 3 wrong types, 0 wrong statuses, quotes all judged supporting, summaries all accurate.
- Forcing into specific types instead of other_material: advisory panel → partnership (E23), third-party shock reliability test → regulatory (E24), R&D materials-testing lab → production_or_capacity (E21, borderline).
- Auditor could not see whether bigger items in the same filings were recorded. **Coordinator check: they were.** E23 filing also has results + product deployment + planned deployment readiness; E24 filing also has results + prototype shipments to partners + strategic supply agreement + planned launch.
- Quotes cut at source line wraps (E22, E24, E25) drop details the summary relies on; still support the core event.
- E26 quotes the exercise-price line rather than the sentence with the $10M drawdown and warrant counts. Amounts, share counts and timing tokens always matched; counterparty occasionally stretched ("partner" for advisory-panel members).

## audit_4 (E28–E38; 11 events)
- 6 fully correct; 2 not material (E32 routine quarterly shipment counts vs prior year; E35 employee option exchange); 4 quotes fail to support (E29 cut at "received marketing" dropping "approval in Japan"; E32; E33 two releases merged, quote covers one; E35); 2 wrong types (E32, E36 approval+launch target typed launch, should be regulatory); 1 wrong status (E32); 1 inaccurate summary (E30 reader linked two masked parties: calls the Japanese lender the "Tier-1 partner" — not stated).
- Auditor flags E32 / E30 as strict-reading calls; past-period recaps in E29/E33 kept as material because they occurred in the reporting period.

## audit_5 (E39–E40, D01–D15)
- E39, E40 fully correct. Documents: 24 extracted, 3 invalid, 3 missed (2 docs with any miss); empty filings D05, D08 handled correctly.
- Invalid: routine pay changes as management_or_board_change (D03 $5,000 officer raise; D10 division head pay/severance/retention); rights-plan amendment that only exempts a disclosed placement as other_material (D07, borderline).
- Missed: D09 order book ~$6M in a shareholder-meeting release (results_or_guidance); D12 $111.8M offering and $70.8M acquisition from a Q3 accomplishments list.
- **Coordinator check (not blind): D12's two "missed" items were already recorded in the same case's stream from their own earlier filings** (offering: 2006-04-03 planned, 04-14/04-18 achieved, 04-24 over-allotment; acquisition: 2005-11-09 agreement … 2006-05-02 completed). In the Q3 release they are period recaps; recording them again would create duplicates. Excluding them, 1 genuinely new miss in 15 filings.
- Quotes often cut mid-phrase but still supporting; D14 one quote swaps curly for straight quotation marks (validator normalises quotes).
