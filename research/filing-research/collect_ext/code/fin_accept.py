"""Pre-XBRL text financials, step 3: accepted values -> out/prexbrl_accepted.json (read by build_combined.py).

  python -I code/fin_accept.py

Every reader record is re-checked with validate_fin.check (verbatim quote containing the number). Failing records are
kept as status "rejected" with no values. Cases with no usable report (fin/nodoc.json) get status "no_document".
rev_fy  = 12-month revenue as printed x multiplier; 0 for zero_or_none; otherwise null (no annualising).
early_hint (used only when rev_fy is null): False if an interim (3/6/9-month) revenue alone is already >= $50M, else null.
"""
import json, glob, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import validate_fin as vf

ROOT = vf.ROOT
FIN = vf.FIN
EARLY_MAX = 50_000_000


def main():
    W = vf.load_windows()
    nodoc = json.load(open(FIN / "nodoc.json", encoding="utf-8")) if (FIN / "nodoc.json").exists() else []
    out = {}
    for x in nodoc:
        out[x["doc_id"]] = {"status": "no_document", "reason": x.get("reason"), "form": x.get("form"), "filed": x.get("filed"),
                            "rev_status": None, "rev_fy": None, "rev_period_months": None, "rev_period_end": None,
                            "rev_partial": None, "cash": None, "cash_date": None, "early_hint": None, "confidence": None,
                            "errors": []}
    n_rec = 0
    for f in sorted(glob.glob(str(FIN / "*_part*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            if not l.strip():
                continue
            x = json.loads(l)
            d = x.get("doc_id")
            assert d in W, f"{f}: {d} has no windows"
            assert d not in out, f"duplicate financial record {d}"
            n_rec += 1
            w = W[d]
            errs = vf.check(x, [t["text"] for t in w["windows"]])
            base = {"form": w["form"], "filed": w["filed"], "url": w["url"], "errors": errs, "confidence": x.get("confidence")}
            if errs:
                out[d] = dict(base, status="rejected", rev_status=None, rev_fy=None, rev_period_months=None, rev_period_end=None,
                              rev_partial=None, cash=None, cash_date=None, early_hint=None)
                continue
            st, rv, mo = x["rev_status"], x["revenue_usd"], x["rev_period_months"]
            rev_fy = rv if (st == "reported" and mo == 12) else (0 if st == "zero_or_none" else None)
            partial = rv if (st == "reported" and mo in (3, 6, 9)) else None
            # amendment 3 (units): multiplier 1 with no unit statement and low reader confidence -> the magnitude is
            # unresolved (as printed vs thousands). Revenue is not used as a number; the early hint is kept only when both
            # readings fall on the same side of the $50M line, else unknown.
            amb = (x["multiplier"] == 1 and not x["units_quote"] and x.get("confidence") == "low"
                   and rev_fy is not None and rev_fy > 0)
            if amb:
                lo, hi = rev_fy < EARLY_MAX, rev_fy * 1000 < EARLY_MAX
                rev_fy = None
                hint = lo if lo == hi else None
            elif rev_fy is not None:
                hint = rev_fy < EARLY_MAX
            elif partial is not None and partial >= EARLY_MAX:
                hint = False
            else:
                hint = None
            out[d] = dict(base, status="read", units_ambiguous=amb, rev_status=st, rev_fy=rev_fy, rev_period_months=mo,
                          rev_period_end=x["rev_period_end"], rev_partial=partial, cash=x["cash_usd"], cash_date=x["cash_date"],
                          early_hint=hint)
    need_p = ROOT / "out" / "prexbrl_needed.json"
    need = [c["doc_id"] for c in json.load(open(need_p, encoding="utf-8"))] if need_p.exists() else []
    missing = [d for d in need if d not in out]
    json.dump(out, open(ROOT / "out" / "prexbrl_accepted.json", "w", encoding="utf-8"), indent=1)
    cnt = lambda k, v: sum(1 for r in out.values() if r.get(k) == v)
    print(f"records {n_rec}  read {cnt('status', 'read')}  rejected {cnt('status', 'rejected')}  no_document {cnt('status', 'no_document')}"
          f"  | reported {cnt('rev_status', 'reported')} zero_or_none {cnt('rev_status', 'zero_or_none')} not_found {cnt('rev_status', 'not_found')}"
          f"  | early True {cnt('early_hint', True)} False {cnt('early_hint', False)} None {cnt('early_hint', None)}"
          f"  | units_ambiguous {cnt('units_ambiguous', True)}  | needed {len(need)} still missing {len(missing)}")
    if missing:
        print("  first missing:", missing[:8])


if __name__ == "__main__":
    main()
