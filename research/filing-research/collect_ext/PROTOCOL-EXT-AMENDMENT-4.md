# Extension amendment 4 — post-seal: outcome-run error handling and auditor relaunch (10 Dec 2026 ~01:10 GMT+1)

Written after the seal (`out/SEAL-combined.json`, 9 Dec 2026 19:12:13 UTC). It changes neither the register nor any gate,
and it does not hash into the seal. No outcome values were read before these changes: the crashed run wrote no output file.

## A. Outcome signals: persistent search errors become "unknown", not a crash or a zero
- The first `outcomes_combined.py` run (launched 9 Dec ~20:15 GMT+1) stopped at about case 250 of 709. One EDGAR full-text
  query (phrase "reorder", one issuer, 2008-06-20 to 2010-06-19) returned HTTP 500 on all three attempts (the client makes
  two bounded retries on 5xx). The run's log shows 31 EDGAR full-text 5xx responses; all the others recovered on retry.
  Crash log: `out/outcomes.crash1.log`.
- Change (`code/outcomes_combined.py`, backup `code/outcomes_combined.v1.py.bak`): a query still failing with 5xx after the
  retries is recorded per case (`followon_query_errors`, or `product_mentions_24m.error`). A follow-on count with any failed
  phrase and no hits is `None` (unknown), not zero; a positive count stays, and is a lower bound. The output file records the
  total `efts_query_errors`. Other outcome logic is unchanged. `code/summarize_combined.py` reports unknowns separately
  (backup `code/summarize_combined.v1.py.bak`).
- Rerun from the start (10 Dec ~01:05 GMT+1) with the same declared User-Agent. Responses already fetched come from the
  shared cache, so earlier cases are not re-requested.

## B. Auditor relaunch
- The three Opus auditors launched 9 Dec ~20:15 GMT+1 stopped at the usage pause, having written classify 15/45,
  gates 0/21 and fin 6/12 records. All were valid under `code/validate_audit.py`.
- Relaunched 10 Dec ~01:10 GMT+1. Each new auditor received its prompt file verbatim (`AUDIT_CLASSIFY_PROMPT.md`,
  `AUDIT_GATES_PROMPT.md`, `AUDIT_FIN_PROMPT.md`) and a resume addendum: list missing items with `--missing`, audit only
  those, write new part files after the existing ones, and do not open the existing parts or any register/output file.
  The gates auditor started from part 1. The audit keys and seeds are unchanged (amendment 2, D).
- Consequence: the classify and fin samples are each judged by two auditor instances. Both are blind to the register.
