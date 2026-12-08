"""Compare blinded auditor output with the pipeline's labels (run after both auditors finish).
Classification: audit/aud_classify*.jsonl vs out/audit_key.json
Gates:          audit/aud_gates.jsonl     vs out/gate_key.json
Writes out/audit_comparison.json and prints a summary.
"""
import json, glob, pathlib, collections
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
MILESTONE = {"first_order_new_product", "first_order_new_customer", "first_order_new_market", "first_production_scale_run",
             "first_commercial_deployment_or_delivery", "design_win"}

def load_jsonl(pattern):
    rows = []
    for f in sorted(glob.glob(str(ROOT / pattern))):
        rows += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    return rows

res = {}
key = {k["aid"]: k for k in json.load(open(OUT / "audit_key.json"))}
aud = {a["aid"]: a for a in load_jsonl("audit/aud_classify*.jsonl")}
if aud:
    rows = []
    for aid, k in key.items():
        a = aud.get(aid)
        if not a:
            rows.append({"aid": aid, "missing": True}); continue
        ours_q = k["group"] == "A"
        rows.append({"aid": aid, "group": k["group"], "case_id": k["case_id"],
                     "ours_type": k["event_type"], "aud_type": a["event_type"], "type_agree": k["event_type"] == a["event_type"],
                     "milestone_agree": (k["event_type"] in MILESTONE) == (a["event_type"] in MILESTONE),
                     "ours_qualifies": ours_q, "aud_qualifies": a["qualifies"], "qual_agree": ours_q == bool(a["qualifies"]),
                     "aud_timing": a["event_timing"], "ours_timing": k.get("timing_flag"), "comment": a.get("comment")})
    A = [r for r in rows if r.get("group") == "A"]
    N = [r for r in rows if r.get("group") == "N"]
    res["classification"] = {
        "n_items": len(rows), "missing": sum(1 for r in rows if r.get("missing")),
        "admitted_confirmed_by_auditor": f"{sum(bool(r['aud_qualifies']) for r in A)}/{len(A)}",
        "nonqualifying_auditor_would_admit": f"{sum(bool(r['aud_qualifies']) for r in N)}/{len(N)}",
        "event_type_exact_agreement": f"{sum(r['type_agree'] for r in rows if 'type_agree' in r)}/{len(A) + len(N)}",
        "milestone_vs_not_agreement": f"{sum(r['milestone_agree'] for r in rows if 'milestone_agree' in r)}/{len(A) + len(N)}",
        "admitted_auditor_timing": dict(collections.Counter(r["aud_timing"] for r in A)),
        "disagreements": [r for r in rows if not r.get("qual_agree", True)],
    }
gkey = {g["gid"]: g for g in json.load(open(OUT / "gate_key.json"))}
gaud = {g["gid"]: g for g in load_jsonl("audit/aud_gates.jsonl")}
if gaud:
    MAJOR = {"Nasdaq", "NYSE", "NYSE American"}
    grows = []
    for gid, k in gkey.items():
        a = gaud.get(gid)
        if not a:
            grows.append({"gid": gid, "missing": True}); continue
        ours_ex = k["exchange_asof"] if k["exchange_asof"] in MAJOR | {"none", "OTC"} else ("unknown" if k["exchange_asof"] is None else k["exchange_asof"])
        aud_shell = a["shell"] if isinstance(a["shell"], bool) else None
        grows.append({"gid": gid, "case_id": k["case_id"], "admitted": k["admitted"],
                      "ours_exchange": ours_ex, "aud_exchange": a["exchange"], "exchange_agree": ours_ex == a["exchange"],
                      "major_agree": (ours_ex in MAJOR) == (a["exchange"] in MAJOR),
                      "ours_shell": k["shell_asof"], "aud_shell": a["shell"],
                      "shell_agree": (k["shell_asof"] == aud_shell) if (k["shell_asof"] is not None and aud_shell is not None) else None,
                      "aud_admit": (a["exchange"] in MAJOR) and a["shell"] is not True,
                      "note": a.get("note")})
    for g in grows:
        if not g.get("missing"):
            g["admit_agree"] = g["aud_admit"] == g["admitted"]
    res["gates"] = {
        "n_items": len(grows), "missing": sum(1 for g in grows if g.get("missing")),
        "exchange_exact_agreement": f"{sum(g['exchange_agree'] for g in grows if 'exchange_agree' in g)}/{len(grows)}",
        "major_listing_agreement": f"{sum(g['major_agree'] for g in grows if 'major_agree' in g)}/{len(grows)}",
        "shell_agreement_where_both_known": f"{sum(1 for g in grows if g.get('shell_agree') is True)}/{sum(1 for g in grows if g.get('shell_agree') is not None)}",
        "ours_shell_unknown_auditor_resolved": sum(1 for g in grows if g.get("ours_shell") is None and isinstance(g.get("aud_shell"), bool)),
        "admission_agreement": f"{sum(g['admit_agree'] for g in grows if 'admit_agree' in g)}/{len(grows)}",
        "disagreements": [g for g in grows if not g.get("missing") and (not g["major_agree"] or g.get("shell_agree") is False or not g["admit_agree"])],
    }
json.dump(res, open(OUT / "audit_comparison.json", "w"), indent=1)
for part, r in res.items():
    print("==", part)
    for k, v in r.items():
        if k != "disagreements":
            print(" ", k, v)
    for d in r["disagreements"]:
        print("  DISAGREE", json.dumps(d)[:400])
