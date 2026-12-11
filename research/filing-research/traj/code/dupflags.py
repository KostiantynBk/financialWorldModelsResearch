"""Flag likely double-counted events in out/events.jsonl (run from traj base dir after merge.py events).

  python -I code/dupflags.py  -> out/event_flags.json

Flags only; never edits or deletes events. Each flag points at (adsh, event index) and the earlier event it may repeat.
Rules (same case only, earlier filing = reference):
  same_filing_text       identical event list (type, status, amount, quote) to an earlier filing of the same case
  same_quote             same type and identical verbatim quote as an earlier event (any gap)
  same_amount_120d       same type and same non-null amount_usd as an earlier event within 120 days
  same_amount_in_filing  same type and same non-null amount_usd twice inside one filing
Reported counts are by rule; one event can carry several flags.
"""
import json, pathlib

BASE = pathlib.Path(__file__).resolve().parents[1]
OUT = BASE / "out"


def key(e):
    return (e["type"], e["status"], e.get("amount_usd"), (e.get("quote") or "").strip())


def main():
    rows = [json.loads(l) for l in open(OUT / "events.jsonl", encoding="utf-8") if l.strip()]
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case_id"], []).append(r)
    flags = []
    for case, fs in by_case.items():
        fs.sort(key=lambda r: (r["rel_trigger_days"], r["adsh"]))
        seen_lists, seen_ev = {}, []
        for r in fs:
            evs = r["events"]
            sig = tuple(sorted(map(repr, (key(e) for e in evs))))
            if evs and sig in seen_lists:
                for i in range(len(evs)):
                    flags.append({"case_id": case, "adsh": r["adsh"], "i": i, "rule": "same_filing_text", "ref": seen_lists[sig]})
            for i, e in enumerate(evs):
                q = (e.get("quote") or "").strip()
                for (ra, ri, rd, re_) in seen_ev:
                    if e["type"] != re_["type"]:
                        continue
                    if q and ra != r["adsh"] and q == (re_.get("quote") or "").strip():
                        flags.append({"case_id": case, "adsh": r["adsh"], "i": i, "rule": "same_quote", "ref": [ra, ri]})
                    a = e.get("amount_usd")
                    if a is not None and a == re_.get("amount_usd") and 0 <= r["rel_trigger_days"] - rd <= 120:
                        flags.append({"case_id": case, "adsh": r["adsh"], "i": i,
                                      "rule": "same_amount_in_filing" if ra == r["adsh"] else "same_amount_120d", "ref": [ra, ri]})
                seen_ev.append((r["adsh"], i, r["rel_trigger_days"], e))
            if evs:
                seen_lists.setdefault(sig, [r["adsh"]])
    uniq = {}                                            # one flag per (event, rule): keep the earliest reference
    for f in flags:
        uniq.setdefault((f["adsh"], f["i"], f["rule"]), f)
    flags = sorted(uniq.values(), key=lambda f: (f["case_id"], f["adsh"], f["i"], f["rule"]))
    n_ev = sum(len(r["events"]) for r in rows)
    flagged = {(f["adsh"], f["i"]) for f in flags}
    by_rule = {}
    for f in flags:
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + 1
    summary = {"events": n_ev, "flagged_events": len(flagged), "by_rule": by_rule}
    with open(OUT / "event_flags.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"summary": summary, "flags": flags}, fh, indent=1)
    print(summary)


if __name__ == "__main__":
    main()
