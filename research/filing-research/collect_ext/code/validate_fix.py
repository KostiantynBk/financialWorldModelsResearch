"""Validate reader output for one fix batch: python -I code/validate_fix.py N
Reports records, missing (doc_id,k) pairs, schema errors and quote misses (quote must be a substring of the source window after whitespace/quote normalisation)."""
import json, re, sys, glob, unicodedata, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
N = sys.argv[1]
def norm(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = s.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "•": " ", "●": " ", "■": " "}))
    s = re.sub(r"[^\w$%.,;:'\"()/&-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()
want = {}
cur = None
txt = open(ROOT / "batches" / f"fix{N}.txt", encoding="utf-8").read()
cands = {}
for l in open(ROOT / "out" / "candidates.jsonl", encoding="utf-8"):
    d = json.loads(l)
    for m in d["matches"]:
        cands[(d["doc_id"], m["k"])] = m["text"]
for m in re.finditer(r"^=== DOC (\S+) \|.*?(?=^=== DOC |\Z)", txt, re.M | re.S):
    for k in re.findall(r"^--- match k=(\d+)", m.group(0), re.M):
        want[(m.group(1), int(k))] = cands[(m.group(1), int(k))]
TYPES = {"first_order_new_product", "first_order_new_customer", "first_order_new_market", "first_production_scale_run",
         "first_commercial_deployment_or_delivery", "design_win", "planned_or_expected", "third_party_event", "boilerplate_or_irrelevant"}
KEYS = ["doc_id", "k", "event_type", "status", "filer_is_supplier", "product", "customer", "order_value_usd",
        "first_ever_for_product", "prior_development_stage_text", "quote", "confidence", "note"]
got, errs = {}, []
for f in sorted(glob.glob(str(ROOT / "extract" / f"fix{N}_part*.jsonl"))):
    for i, l in enumerate(open(f, encoding="utf-8")):
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except Exception as e:
            errs.append(f"{f}:{i} JSON {e}"); continue
        key = (r.get("doc_id"), r.get("k"))
        if key not in want:
            errs.append(f"{f}:{i} not in this batch {key}"); continue
        if key in got:
            errs.append(f"{f}:{i} duplicate {key}")
        got[key] = r
        if list(r.keys()) != KEYS:
            errs.append(f"{f}:{i} keys {list(r.keys())}")
        if r.get("event_type") not in TYPES:
            errs.append(f"{f}:{i} event_type {r.get('event_type')}")
        if r.get("status") not in ("completed", "expected", "unclear"):
            errs.append(f"{f}:{i} status {r.get('status')}")
        if r.get("confidence") not in ("high", "medium", "low"):
            errs.append(f"{f}:{i} confidence {r.get('confidence')}")
        q = r.get("quote") or ""
        if len(q) < 20 or norm(q) not in norm(want[key]):
            errs.append(f"{f}:{i} QUOTE-MISS {key} {q[:90]!r}")
missing = [k for k in want if k not in got]
print(f"batch fix{N}: expected {len(want)} records {len(got)} missing {len(missing)} errors {len(errs)}")
for e in errs[:40]:
    print(" ", e)
if missing:
    print("  first missing:", missing[:8])
if missing and "--missing" in sys.argv:
    lines = txt.split("\n")
    pos, doc = {}, None
    for i, l in enumerate(lines, 1):
        if l.startswith("=== DOC "):
            doc = l.split()[2]
        m2 = re.match(r"^--- match k=(\d+)", l)
        if m2:
            pos[(doc, int(m2.group(1)))] = i
    print("  ALL MISSING (doc_id, k, line in batches/fix%s.txt):" % N)
    for k in sorted(missing, key=lambda x: pos.get(x, 0)):
        print("   ", k[0], k[1], "line", pos.get(k))
