# Spot-check of `same_amount_120d` duplicate flags (coordinator, 11 Dec 2026 ~21:45 GMT+1)

20 of 121 flags, `random.Random(202612112).sample`, judged from the two event summaries and dates only (not re-read in the filing).

| Verdict | n | Items |
|---|---|---|
| Pure repeat: same fact re-reported (preliminary vs final quarter, same deal re-announced) | 6 | 4, 5, 6, 7, 13, 16 |
| Status chain: same transaction moving planned/LOI/signing → approval/closing | 6 | 2, 10, 11, 12, 18, 20 |
| Distinct events that share an amount (different quarters, different loans, later amendment of a facility) | 7 | 1, 3, 8, 9, 14, 15, 19 |
| Unclear (facility amended in July, again "extended and amended" in August) | 1 | 17 |

Reading: ~12/20 flags point at the same underlying transaction, but half of those are legitimate status progressions, not errors. The rule's false positives come mostly from `results_or_guidance` (coincidentally equal quarterly revenue) and facility amendments.
Implication for modelling: events need a transaction link (same deal across filings) so a planned → achieved chain is one evolving fact, not two independent shocks. Flags stay as candidates; no event was deleted.
