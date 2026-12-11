"""Validators for the trajectory pilot (schema, enums, verbatim quotes). Std-lib only; run from the traj base dir.

  python -I code/validate.py events   <pack.txt> <out_prefix> [--missing]
  python -I code/validate.py profiles <pack.txt> <out_prefix> [--missing]
  python -I code/validate.py leak     <pack.txt> <out_file>
  python -I code/validate.py adj      <pack.txt> <out_prefix> [--missing]
Out files are <out_prefix>_part*.jsonl (leak: one file). Last printed line: "<label>: expected N done M missing K errors E".
"""
import glob, json, re, sys

TYPES = {"order_or_contract", "delivery_or_shipment", "product_launch_or_availability", "production_or_capacity",
         "regulatory_or_certification", "partnership_or_licensing", "financing_equity", "financing_debt", "results_or_guidance",
         "delay_setback_or_loss", "management_or_board_change", "listing_or_compliance", "accounting_or_auditor",
         "legal_or_investigation", "m_and_a_or_asset_sale", "restructuring_or_cost_cut", "bankruptcy_or_going_concern", "other_material"}
STATUS = {"achieved", "planned", "updated", "cancelled_or_delayed", "reported_result"}
COUNTER = {"customer", "partner", "investor", "lender", "regulator", "exchange", "government", "supplier", "acquirer", "target", "none", "other"}
CONF = {"high", "medium", "low"}
STAGE = {"pre_revenue", "early_revenue", "scaling", "mature"}
EV_KEYS = ["type", "status", "summary", "amount_usd", "counterparty", "first_of_kind", "target_timing", "quote", "confidence"]


def norm(s):
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", s).strip()


def words(s):
    return len(s.split())


def blocks(pack, tag):
    txt = open(pack, encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"=== " + tag + r" (\S+)(.*?)\n(.*?)\n=== END " + tag + " ===", txt, flags=re.S):
        out[m.group(1)] = m.group(3)
    return out


def load(prefix):
    rows = []
    for f in sorted(glob.glob(prefix + "_part*.jsonl")):
        for i, l in enumerate(open(f, encoding="utf-8"), 1):
            if l.strip():
                try:
                    rows.append((f, i, json.loads(l)))
                except json.JSONDecodeError as e:
                    rows.append((f, i, {"__bad__": str(e)}))
    return rows


def quote_ok(q, text, maxlen=300):
    return isinstance(q, str) and 1 <= len(q) <= maxlen and norm(q) in norm(text)


def check_event(e, text, errs, where):
    if not isinstance(e, dict) or list(e.keys()) != EV_KEYS:
        errs.append(f"{where}: event keys {list(e.keys()) if isinstance(e, dict) else type(e).__name__} != {EV_KEYS}")
        return
    if e["type"] not in TYPES: errs.append(f"{where}: bad type {e['type']!r}")
    if e["status"] not in STATUS: errs.append(f"{where}: bad status {e['status']!r}")
    if not isinstance(e["summary"], str) or not 1 <= words(e["summary"]) <= 25: errs.append(f"{where}: summary missing or > 25 words")
    if e["amount_usd"] is not None and (isinstance(e["amount_usd"], bool) or not isinstance(e["amount_usd"], (int, float))): errs.append(f"{where}: amount_usd not number/null")
    if e["counterparty"] not in COUNTER: errs.append(f"{where}: bad counterparty {e['counterparty']!r}")
    if e["first_of_kind"] not in (True, False, None): errs.append(f"{where}: first_of_kind not bool/null")
    if e["target_timing"] is not None and not isinstance(e["target_timing"], str): errs.append(f"{where}: target_timing not str/null")
    if not quote_ok(e["quote"], text): errs.append(f"{where}: quote not verbatim in filing (or empty/> 300 chars): {str(e['quote'])[:80]!r}")
    if e["confidence"] not in CONF: errs.append(f"{where}: bad confidence {e['confidence']!r}")


def run_events(pack, prefix, missing_flag):
    texts = blocks(pack, "FILING")
    errs, seen = [], {}
    for f, i, r in load(prefix):
        where = f"{f.split('/')[-1]}:{i}"
        if "__bad__" in r or list(r.keys()) != ["filing", "events"]:
            errs.append(f"{where}: record keys must be ['filing', 'events']"); continue
        a = r["filing"]
        if a not in texts: errs.append(f"{where}: unknown filing {a}"); continue
        if a in seen: errs.append(f"{where}: duplicate filing {a} (also {seen[a]})"); continue
        seen[a] = where
        if not isinstance(r["events"], list): errs.append(f"{where}: events not a list"); continue
        for j, e in enumerate(r["events"], 1):
            check_event(e, texts[a], errs, f"{where} {a} e{j}")
    report(pack, texts, seen, errs, missing_flag)


def run_profiles(pack, prefix, missing_flag):
    texts = blocks(pack, "CASE")
    keys = ["case_id", "business", "stage", "achieved", "planned", "guidance", "cash", "customers", "risks", "confidence"]
    errs, seen = [], {}
    for f, i, r in load(prefix):
        where = f"{f.split('/')[-1]}:{i}"
        if "__bad__" in r or list(r.keys()) != keys:
            errs.append(f"{where}: keys must be {keys}"); continue
        c = r["case_id"]
        if c not in texts: errs.append(f"{where}: unknown case {c}"); continue
        if c in seen: errs.append(f"{where}: duplicate case {c}"); continue
        seen[c] = where
        t = texts[c]
        if not isinstance(r["business"], str) or not 1 <= words(r["business"]) <= 60: errs.append(f"{where}: business missing or > 60 words")
        if r["stage"] not in STAGE: errs.append(f"{where}: bad stage")
        for fld, sub, lim, tkey in (("achieved", ["what", "when", "quote"], 8, "when"), ("planned", ["what", "target", "quote"], 8, "target")):
            v = r[fld]
            if not isinstance(v, list) or len(v) > lim: errs.append(f"{where}: {fld} not a list of <= {lim}"); continue
            for j, x in enumerate(v, 1):
                if not isinstance(x, dict) or list(x.keys()) != sub: errs.append(f"{where}: {fld}[{j}] keys != {sub}"); continue
                if not isinstance(x["what"], str) or not 1 <= words(x["what"]) <= 20: errs.append(f"{where}: {fld}[{j}].what > 20 words")
                if x[tkey] is not None and not isinstance(x[tkey], str): errs.append(f"{where}: {fld}[{j}].{tkey} not str/null")
                if not quote_ok(x["quote"], t): errs.append(f"{where}: {fld}[{j}] quote not verbatim: {str(x['quote'])[:80]!r}")
        g = r["guidance"]
        if not isinstance(g, list) or len(g) > 5: errs.append(f"{where}: guidance not list <= 5")
        else:
            for j, x in enumerate(g, 1):
                if not isinstance(x, dict) or list(x.keys()) != ["metric", "value", "period", "quote"]: errs.append(f"{where}: guidance[{j}] keys"); continue
                if not quote_ok(x["quote"], t): errs.append(f"{where}: guidance[{j}] quote not verbatim")
        cash = r["cash"]
        if not isinstance(cash, dict) or list(cash.keys()) != ["statement", "runway_months_stated"]: errs.append(f"{where}: cash keys")
        else:
            if cash["statement"] is not None and not quote_ok(cash["statement"], t): errs.append(f"{where}: cash.statement not verbatim")
            if cash["runway_months_stated"] is not None and not isinstance(cash["runway_months_stated"], (int, float)): errs.append(f"{where}: runway not number/null")
        cu = r["customers"]
        if not isinstance(cu, dict) or list(cu.keys()) != ["concentration_quote", "top_customer_share_pct"]: errs.append(f"{where}: customers keys")
        else:
            if cu["concentration_quote"] is not None and not quote_ok(cu["concentration_quote"], t): errs.append(f"{where}: concentration_quote not verbatim")
            if cu["top_customer_share_pct"] is not None and not isinstance(cu["top_customer_share_pct"], (int, float)): errs.append(f"{where}: top share not number/null")
        if not isinstance(r["risks"], list) or len(r["risks"]) > 5 or any(not isinstance(x, str) or words(x) > 12 for x in r["risks"]): errs.append(f"{where}: risks")
        if r["confidence"] not in CONF: errs.append(f"{where}: bad confidence")
    report(pack, texts, seen, errs, missing_flag)


def run_leak(pack, outfile):
    items = list(blocks(pack.replace("leak_pack.txt", "leak_pack.txt"), "ITEM").keys()) or re.findall(r"=== ITEM (\S+) ===", open(pack, encoding="utf-8").read())
    keys = ["item", "company_guess", "ticker_guess", "year_guess", "industry_guess", "confidence", "clues"]
    errs, seen = [], {}
    try:
        lines = [l for l in open(outfile, encoding="utf-8") if l.strip()]
    except FileNotFoundError:
        lines = []
    for i, l in enumerate(lines, 1):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            errs.append(f"line {i}: bad JSON"); continue
        if list(r.keys()) != keys: errs.append(f"line {i}: keys != {keys}"); continue
        if r["item"] not in items or r["item"] in seen: errs.append(f"line {i}: unknown/duplicate item"); continue
        seen[r["item"]] = i
        if r["year_guess"] is not None and not isinstance(r["year_guess"], int): errs.append(f"line {i}: year_guess not int/null")
        if r["confidence"] not in CONF: errs.append(f"line {i}: bad confidence")
    miss = [x for x in items if x not in seen]
    for e in errs[:10]: print(" ", e)
    print(f"leak: expected {len(items)} done {len(seen)} missing {len(miss)} errors {len(errs)}")


def run_adj(pack, prefix, missing_flag):
    raw = open(pack, encoding="utf-8").read()
    texts, ids = {}, {}
    for m in re.finditer(r"=== FILING (\S+).*?\n(.*?)\n=== END FILING ===", raw, flags=re.S):
        body = m.group(2)
        ftxt = body.split("\n--- READER A ---")[0]
        texts[m.group(1)] = ftxt
        ra = body.split("--- READER A ---")[1].split("--- READER B ---")[0] if "--- READER A ---" in body else ""
        rb = body.split("--- READER B ---")[1] if "--- READER B ---" in body else ""
        ids[m.group(1)] = (set(re.findall(r"^\s*(A\d+)\b", ra, flags=re.M)), set(re.findall(r"^\s*(B\d+)\b", rb, flags=re.M)))
    errs, seen = [], {}
    for f, i, r in load(prefix):
        where = f"{f.split('/')[-1]}:{i}"
        if "__bad__" in r or list(r.keys()) != ["filing", "reference", "invalid_A", "invalid_B", "note"]:
            errs.append(f"{where}: keys must be ['filing', 'reference', 'invalid_A', 'invalid_B', 'note']"); continue
        a = r["filing"]
        if a not in texts or a in seen: errs.append(f"{where}: unknown/duplicate filing {a}"); continue
        seen[a] = where
        A, B = ids[a]
        for j, x in enumerate(r["reference"], 1):
            if not isinstance(x, dict) or list(x.keys()) != ["ref", "type", "status", "quote", "matched_A", "matched_B"]: errs.append(f"{where} R{j}: keys"); continue
            if x["type"] not in TYPES or x["status"] not in STATUS: errs.append(f"{where} R{j}: bad type/status")
            if not quote_ok(x["quote"], texts[a]): errs.append(f"{where} R{j}: quote not verbatim in filing text")
            if not set(x["matched_A"]) <= A or not set(x["matched_B"]) <= B: errs.append(f"{where} R{j}: unknown matched ids")
        if not set(r["invalid_A"]) <= A or not set(r["invalid_B"]) <= B: errs.append(f"{where}: unknown invalid ids")
        if not isinstance(r["note"], str) or words(r["note"]) > 30: errs.append(f"{where}: note > 30 words")
    report(pack, texts, seen, errs, missing_flag)


def report(pack, texts, seen, errs, missing_flag):
    miss = [k for k in texts if k not in seen]
    for e in errs[:15]:
        print(" ", e)
    if missing_flag:
        print("  missing:", miss)
    elif miss:
        print("  first missing:", miss[:5])
    print(f"{pack.split('/')[-1]}: expected {len(texts)} done {len(seen)} missing {len(miss)} errors {len(errs)}")


if __name__ == "__main__":
    mode = sys.argv[1]
    flag = "--missing" in sys.argv
    args = [a for a in sys.argv[2:] if a != "--missing"]
    {"events": lambda: run_events(args[0], args[1], flag), "profiles": lambda: run_profiles(args[0], args[1], flag),
     "leak": lambda: run_leak(args[0], args[1]), "adj": lambda: run_adj(args[0], args[1], flag)}[mode]()
