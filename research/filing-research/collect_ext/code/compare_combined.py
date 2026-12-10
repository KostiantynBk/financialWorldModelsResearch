"""Compare the blind extension audits with the pipeline's values (run after all three auditors finish and validate).

  python -I code/compare_combined.py

classify: audit/aud_classify_part*.jsonl vs out/audit_key.json   (overall + per period)
gates:    audit/aud_gates_part*.jsonl    vs out/gate_key.json    (overall + per period)
fin:      audit/aud_fin_part*.jsonl      vs out/fin_key.json     (status, revenue, cash, early-stage hint)
Writes out/audit_comparison_combined.json and prints a summary. Reads no SEC data.
"""
import json, glob, pathlib, collections

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
MILESTONE = {"first_order_new_product", "first_order_new_customer", "first_order_new_market", "first_production_scale_run",
             "first_commercial_deployment_or_delivery", "design_win"}
MAJOR = {"Nasdaq", "NYSE", "NYSE American"}
PERIODS = ("P1_2001-09", "P2_2010-17", "P3_2023-24")


def load_jsonl(pattern):
    rows = []
    for f in sorted(glob.glob(str(ROOT / pattern))):
        rows += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    return rows


def frac(rows, f):
    rows = [r for r in rows if not r.get("missing")]
    return f"{sum(1 for r in rows if f(r))}/{len(rows)}"


def close(a, b, tol=0.01):
    if a is None or b is None:
        return a is None and b is None
    if a == 0 or b == 0:
        return a == b
    return abs(a - b) / max(abs(a), abs(b)) <= tol


def classify():
    key = {k["aid"]: k for k in json.load(open(OUT / "audit_key.json"))["items"]}
    aud = {a["aid"]: a for a in load_jsonl("audit/aud_classify_part*.jsonl")}
    if not aud:
        return None
    rows = []
    for aid, k in key.items():
        a = aud.get(aid)
        if not a:
            rows.append({"aid": aid, "period": k["period"], "missing": True}); continue
        ours_q = k["group"] == "A"
        rows.append({"aid": aid, "group": k["group"], "period": k["period"], "case_id": k["case_id"],
                     "ours_type": k["event_type"], "aud_type": a["event_type"], "type_agree": k["event_type"] == a["event_type"],
                     "milestone_agree": (k["event_type"] in MILESTONE) == (a["event_type"] in MILESTONE),
                     "ours_qualifies": ours_q, "aud_qualifies": a["qualifies"], "qual_agree": ours_q == bool(a["qualifies"]),
                     "aud_timing": a["event_timing"], "ours_timing": k.get("timing_flag"), "comment": a.get("comment")})

    def block(rs):
        A = [r for r in rs if r.get("group") == "A"]
        N = [r for r in rs if r.get("group") == "N"]
        return {"n": len(rs), "missing": sum(1 for r in rs if r.get("missing")),
                "admitted_confirmed_by_auditor": frac(A, lambda r: r["aud_qualifies"]),
                "nonqualifying_auditor_would_admit": frac(N, lambda r: r["aud_qualifies"]),
                "event_type_exact": frac(rs, lambda r: r["type_agree"]),
                "milestone_vs_not": frac(rs, lambda r: r["milestone_agree"]),
                "admitted_auditor_timing": dict(collections.Counter(r["aud_timing"] for r in A if not r.get("missing")))}
    res = {"overall": block(rows), **{p: block([r for r in rows if r["period"] == p]) for p in PERIODS}}
    res["disagreements"] = [r for r in rows if not r.get("missing") and not r["qual_agree"]]
    return res


def gates():
    key = {g["gid"]: g for g in json.load(open(OUT / "gate_key.json"))["items"]}
    aud = {g["gid"]: g for g in load_jsonl("audit/aud_gates_part*.jsonl")}
    if not aud:
        return None
    rows = []
    for gid, k in key.items():
        a = aud.get(gid)
        if not a:
            rows.append({"gid": gid, "period": k["period"], "missing": True}); continue
        ex = k["exchange_asof"]
        ours_ex = "unknown" if ex is None else ex
        aud_shell = a["shell"] if isinstance(a["shell"], bool) else None
        aud_admit = a["exchange"] in MAJOR and a["shell"] is not True and a["operating"] is True
        rows.append({"gid": gid, "period": k["period"], "case_id": k["case_id"], "admitted": k["admitted"],
                     "ours_exchange": ours_ex, "ours_exchange_src": k["exchange_src"], "aud_exchange": a["exchange"],
                     "exchange_agree": ours_ex == a["exchange"], "major_agree": (ours_ex in MAJOR) == (a["exchange"] in MAJOR),
                     "ours_shell": k["shell_asof"], "aud_shell": a["shell"],
                     "shell_agree": (k["shell_asof"] == aud_shell) if (k["shell_asof"] is not None and aud_shell is not None) else None,
                     "aud_operating": a["operating"], "aud_admit": aud_admit, "admit_agree": aud_admit == k["admitted"],
                     "note": a.get("note")})

    def block(rs):
        return {"n": len(rs), "missing": sum(1 for r in rs if r.get("missing")),
                "exchange_exact": frac(rs, lambda r: r["exchange_agree"]),
                "major_listing": frac(rs, lambda r: r["major_agree"]),
                "shell_where_both_known": f"{sum(1 for r in rs if r.get('shell_agree') is True)}/{sum(1 for r in rs if r.get('shell_agree') is not None)}",
                "ours_shell_unknown_auditor_resolved": sum(1 for r in rs if r.get("ours_shell") is None and isinstance(r.get("aud_shell"), bool)),
                "admission": frac(rs, lambda r: r["admit_agree"])}
    res = {"overall": block(rows), **{p: block([r for r in rows if r["period"] == p]) for p in PERIODS}}
    res["disagreements"] = [r for r in rows if not r.get("missing") and (not r["major_agree"] or r["shell_agree"] is False or not r["admit_agree"])]
    return res


def fin():
    p = OUT / "fin_key.json"
    if not p.exists():
        return None
    key = {f["fid"]: f for f in json.load(open(p))["items"]}
    aud = {f["fid"]: f for f in load_jsonl("audit/aud_fin_part*.jsonl")}
    if not aud:
        return None
    rows = []
    for fid, k in key.items():
        a = aud.get(fid)
        if not a:
            rows.append({"fid": fid, "missing": True}); continue
        ours_rev = k["rev_fy"] if k["rev_fy"] is not None else k["rev_partial"]
        mo = a["rev_period_months"]
        aud_early = (a["revenue_usd"] < 50_000_000) if (a["rev_status"] == "zero_or_none" or (a["revenue_usd"] is not None and mo == 12)) \
            else (False if (a["revenue_usd"] or 0) >= 50_000_000 else None)
        rows.append({"fid": fid, "case_id": k["case_id"], "period": k["period"],
                     "ours_status": k["rev_status"], "aud_status": a["rev_status"], "status_agree": k["rev_status"] == a["rev_status"],
                     "ours_rev": ours_rev, "aud_rev": a["revenue_usd"], "ours_months": k["rev_period_months"], "aud_months": mo,
                     "rev_agree": close(ours_rev, a["revenue_usd"]) and k["rev_period_months"] == mo,
                     "ours_cash": k["cash"], "aud_cash": a["cash_usd"], "cash_agree": close(k["cash"], a["cash_usd"]),
                     "ours_early_hint": k["early_hint"], "aud_early": aud_early,
                     "early_agree": (k["early_hint"] == aud_early) if (k["early_hint"] is not None and aud_early is not None) else None,
                     "note": a.get("note")})
    res = {"n": len(rows), "missing": sum(1 for r in rows if r.get("missing")),
           "status": frac(rows, lambda r: r["status_agree"]),
           "revenue_within_1pct_same_period": frac(rows, lambda r: r["rev_agree"]),
           "cash_within_1pct": frac(rows, lambda r: r["cash_agree"]),
           "early_where_both_known": f"{sum(1 for r in rows if r.get('early_agree') is True)}/{sum(1 for r in rows if r.get('early_agree') is not None)}",
           "disagreements": [r for r in rows if not r.get("missing") and not (r["status_agree"] and r["rev_agree"] and r["cash_agree"])]}
    return res


def main():
    res = {k: v for k, v in (("classification", classify()), ("gates", gates()), ("fin", fin())) if v is not None}
    json.dump(res, open(OUT / "audit_comparison_combined.json", "w"), indent=1)
    for part, r in res.items():
        print("==", part)
        for k, v in r.items():
            if k != "disagreements":
                print(" ", k, v)
        for d in r["disagreements"]:
            print("  DISAGREE", json.dumps(d)[:400])


if __name__ == "__main__":
    main()
