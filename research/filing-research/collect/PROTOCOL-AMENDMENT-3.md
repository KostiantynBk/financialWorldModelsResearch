# Protocol amendment 3 — 8 Dec 2026 ~08:35 GMT+1, parsing fixes to the point-in-time enrichment

The v2 register and seal (158 cases, 115 admitted; register sha256 7a4ea231…) are kept as `out/register-v2.json` / `out/SEAL-cohort-v2.json`.

**Disclosure:** the outcome pass on v2 had started when these defects were found by reading the register's gate fields (core early-stage list). Its progress log had printed two numbers each for EC-001 and EC-016 (follow-on document count, revenue ratio). No other outcome values were viewed. Both fixes below are mechanical parser corrections, and neither depends on any outcome.

1. **Shell flag in inline XBRL.** 50 cases had `dei:EntityShellCompany` encoded through a transformation format (`ixt:booleanfalse`, `ixt:fixed-false`, `ixt-sec:boolballotbox`), with display text such as "No" or a ballot-box character, so the flag was read as unknown. The parser now uses the format attribute (and the ballot-box character). The admission rule is unchanged: an as-filed shell is excluded and unknown is not a failure.
2. **Revenue tag tie-break.** When alternative revenue tags had the same period end and filing date, the first tag in the list won, even when it was a zero fact. The larger magnitude is now preferred. This changes two cases (Cooper-Standard 0 → $3.63B; Advent $3.13M → $7.07M), which affects only the early-stage flag (not a gate).

Outcomes are recomputed against the re-sealed register.

## 3b — added ~08:50 GMT+1, before the gate auditor reported (v3 kept as `out/register-v3.json` / `out/SEAL-cohort-v3.json`, sha d58150ac…)
3. **Cover-text shell checkbox layout.** The text parser assumed label-before-box ("Yes ☐ No ☒"). Many covers use box-before-label ("☐ Yes ☒ No", "¨ Yes þ No", "[ ] YES [X] NO"), which it misread as "shell = Yes". Inspecting the 17 shell = True cases found at least 14 marked **No** on the filing. The parser now recognises both layouts (12 layout unit tests pass), and the reverse error (a real "Yes" read as No) is corrected by the same change. The genuine "Yes" cases seen are de-SPAC issuers whose latest periodic report before the event was the blank-check company's pre-merger 10-Q. They stay excluded under the unchanged rule (as-filed shell per the latest periodic report on/before the event), and this is listed as a limitation.
