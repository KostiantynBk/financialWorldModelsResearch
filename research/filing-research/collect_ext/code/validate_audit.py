"""Validator for the blind auditors' output (AUDIT_CLASSIFY_PROMPT.md / AUDIT_GATES_PROMPT.md / AUDIT_FIN_PROMPT.md).

  python -I code/validate_audit.py classify|gates|fin [--missing]

classify: audit/aud_classify_part*.jsonl vs items in audit/audit_pack.txt (schema, enums, qualifies rule, verbatim quote).
gates:    audit/aud_gates_part*.jsonl    vs lines in audit/gate_pack.txt  (schema, enums, snippet lengths).
fin:      audit/aud_fin_part*.jsonl      vs lines in audit/fin_pack.txt   (schema, status/value consistency, dates).
Reads only those files; writes nothing. Also flags any string containing the run-time SEC agent value (if set in env).
"""
import json, glob, re, sys, os, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
AUD = ROOT / "audit"
MILESTONE = ["first_order_new_product", "first_order_new_customer", "first_order_new_market", "first_production_scale_run",
             "first_commercial_deployment_or_delivery", "design_win"]
TYPES = MILESTONE + ["planned_or_expected", "third_party_event", "boilerplate_or_irrelevant"]
EXCH = ["Nasdaq", "NYSE", "NYSE American", "OTC", "none", "unknown"]
KEYS = {
    "classify": ["aid", "event_type", "status", "filer_is_supplier", "event_timing", "qualifies", "quote", "comment"],
    "gates": ["gid", "exchange", "exchange_source", "exchange_snippet", "shell", "shell_source", "shell_snippet", "operating", "note"],
    "fin": ["fid", "rev_status", "revenue_usd", "rev_period_months", "rev_period_end", "rev_snippet", "cash_usd", "cash_date",
            "cash_snippet", "note"],
}
ID = {"classify": "aid", "gates": "gid", "fin": "fid"}
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def norm(s):
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace(" ", " ")
    return " ".join(s.split())


def expected(mode):
    """{id: window_text_or_line} in pack order."""
    if mode == "classify":
        items, cur = {}, None
        for line in open(AUD / "audit_pack.txt", encoding="utf-8"):
            m = re.match(r"^=== (AUD-\d+) \|", line)
            if m:
                cur = m.group(1); items[cur] = []
            elif cur is not None and line.strip():
                items[cur].append(line.rstrip("\n"))
        return {k: " ".join(v) for k, v in items.items()}
    pack = {"gates": "gate_pack.txt", "fin": "fin_pack.txt"}[mode]
    pre = {"gates": "GATE-", "fin": "FIN-"}[mode]
    out = {}
    for line in open(AUD / pack, encoding="utf-8"):
        if line.startswith(pre):
            out[line.split("|")[0].strip()] = line.strip()
    return out


def words(s):
    return len((s or "").split())


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check(mode, x, ctx):
    e = []
    if list(x.keys()) != KEYS[mode]:
        e.append(f"keys/order {list(x.keys())}")
        return e
    if mode == "classify":
        if x["event_type"] not in TYPES: e.append(f"event_type {x['event_type']!r}")
        if x["status"] not in ("completed", "expected", "unclear"): e.append(f"status {x['status']!r}")
        if x["filer_is_supplier"] not in (True, False, None): e.append("filer_is_supplier not true/false/null")
        if x["event_timing"] not in ("announced_now", "historical", "unclear"): e.append(f"event_timing {x['event_timing']!r}")
        if not isinstance(x["qualifies"], bool): e.append("qualifies not bool")
        rule = (x["event_type"] in MILESTONE and x["status"] == "completed" and x["filer_is_supplier"] is True
                and x["event_timing"] != "historical")
        if isinstance(x["qualifies"], bool) and x["qualifies"] != rule: e.append(f"qualifies={x['qualifies']} contradicts rule ({rule})")
        q = x["quote"] if isinstance(x["quote"], str) else ""
        if not 30 <= len(q) <= 300: e.append(f"quote length {len(q)} (30-300)")
        if "..." in q or "…" in q: e.append("quote has ellipsis")
        if q and norm(q) not in norm(ctx): e.append("quote not verbatim in window")
        if not isinstance(x["comment"], str) or words(x["comment"]) > 30: e.append("comment missing or > 30 words")
    elif mode == "gates":
        if x["exchange"] not in EXCH: e.append(f"exchange {x['exchange']!r}")
        for k in ("exchange_source", "shell_source"):
            if not isinstance(x[k], str) or not x[k].strip(): e.append(f"{k} empty")
        if not isinstance(x["exchange_snippet"], str) or not 1 <= len(x["exchange_snippet"]) <= 300: e.append("exchange_snippet missing or > 300 chars")
        if x["shell"] not in (True, False, "unknown"): e.append(f"shell {x['shell']!r}")
        if x["shell_snippet"] is not None and (not isinstance(x["shell_snippet"], str) or len(x["shell_snippet"]) > 300): e.append("shell_snippet > 300 chars")
        if isinstance(x["shell"], bool) and not x["shell_snippet"]: e.append("shell true/false without shell_snippet")
        if not isinstance(x["operating"], bool): e.append("operating not bool")
        if not isinstance(x["note"], str) or words(x["note"]) > 40: e.append("note missing or > 40 words")
    else:
        st = x["rev_status"]
        if st not in ("reported", "zero_or_none", "not_found"): e.append(f"rev_status {st!r}")
        rv = x["revenue_usd"]
        if st == "reported" and not (is_num(rv) and rv > 0): e.append("reported revenue must be a positive number")
        if st == "zero_or_none" and rv != 0: e.append("zero_or_none needs revenue_usd 0")
        if st == "not_found" and rv is not None: e.append("not_found needs revenue_usd null")
        if x["rev_period_months"] not in (3, 6, 9, 12, None): e.append(f"rev_period_months {x['rev_period_months']!r}")
        for k in ("rev_period_end", "cash_date"):
            if x[k] is not None and not (isinstance(x[k], str) and DATE.match(x[k])): e.append(f"{k} not YYYY-MM-DD")
        if x["cash_usd"] is not None and not (is_num(x["cash_usd"]) and x["cash_usd"] >= 0): e.append("cash_usd not a non-negative number")
        if st == "reported" and not (isinstance(x["rev_snippet"], str) and 1 <= len(x["rev_snippet"]) <= 250): e.append("rev_snippet missing or > 250 chars")
        if x["rev_snippet"] is not None and (not isinstance(x["rev_snippet"], str) or len(x["rev_snippet"]) > 250): e.append("rev_snippet > 250 chars")
        if x["cash_usd"] is not None and not (isinstance(x["cash_snippet"], str) and 1 <= len(x["cash_snippet"]) <= 250): e.append("cash_snippet missing or > 250 chars")
        if x["cash_usd"] is None and x["cash_snippet"] is not None: e.append("cash_snippet must be null when cash_usd is null")
        if x["cash_usd"] is not None and x["cash_date"] is None: e.append("cash_date missing")
        if not isinstance(x["note"], str) or words(x["note"]) > 30: e.append("note missing or > 30 words")
    ua = os.environ.get("SEC_UA_DECLARED")
    if ua and any(isinstance(v, str) and ua in v for v in x.values()): e.append("contains the SEC agent value")
    return e


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in KEYS:
        sys.exit("usage: validate_audit.py classify|gates|fin [--missing]")
    exp = expected(mode)
    got, errs = {}, []
    for f in sorted(glob.glob(str(AUD / f"aud_{mode}_part*.jsonl"))):
        name = pathlib.Path(f).name
        for n, l in enumerate(open(f, encoding="utf-8"), 1):
            if not l.strip():
                continue
            try:
                x = json.loads(l)
            except Exception as ex:
                errs.append(f"{name}:{n} bad JSON {ex}"); continue
            i = x.get(ID[mode]) if isinstance(x, dict) else None
            if i not in exp:
                errs.append(f"{name}:{n} unknown id {i!r}"); continue
            if i in got:
                errs.append(f"{name}:{n} duplicate {i}"); continue
            got[i] = x
            errs += [f"{name}:{n} {i}: {m}" for m in check(mode, x, exp[i])]
    missing = [i for i in exp if i not in got]
    print(f"{mode}: expected {len(exp)} done {len(got)} missing {len(missing)} errors {len(errs)}")
    for m in errs[:30]:
        print(" ", m)
    if missing:
        print("  missing:" if "--missing" in sys.argv else "  first missing:", missing if "--missing" in sys.argv else missing[:10])


if __name__ == "__main__":
    main()
