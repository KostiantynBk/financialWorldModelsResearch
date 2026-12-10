"""Validate timing labels for one pack: python -I code/validate_fresh.py TAGi"""
import json, re, sys, glob, unicodedata, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
P = sys.argv[1]
def norm(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = s.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
    s = re.sub(r"[^\w$%.,;:'\"()/&-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()
cands = {}
for l in open(ROOT / "out" / "candidates.jsonl", encoding="utf-8"):
    d = json.loads(l)
    for m in d["matches"]:
        cands[(d["doc_id"], m["k"])] = m["text"]
want, line_of = [], {}
for ln, l in enumerate(open(ROOT / "fresh" / f"pack_{P}.txt", encoding="utf-8"), 1):
    if l.startswith("=== REC "):
        p = l.split("|")[0].split()
        want.append((p[2], int(p[3].split("=")[1])))
        line_of[want[-1]] = ln
got, errs = {}, []
for f in sorted(glob.glob(str(ROOT / "fresh" / f"{P}_part*.jsonl"))):
    for i, l in enumerate(open(f, encoding="utf-8")):
        if not l.strip():
            continue
        try:
            x = json.loads(l)
        except Exception as e:
            errs.append(f"{f}:{i} JSON {e}"); continue
        key = (x.get("doc_id"), x.get("k"))
        if key not in want:
            errs.append(f"{f}:{i} not in pack {key}"); continue
        if key in got:
            errs.append(f"{f}:{i} duplicate")
        got[key] = x
        if list(x.keys()) != ["doc_id", "k", "event_timing", "evidence", "reason"]:
            errs.append(f"{f}:{i} keys {list(x.keys())}")
        if x.get("event_timing") not in ("announced_now", "historical", "unclear"):
            errs.append(f"{f}:{i} event_timing {x.get('event_timing')}")
        ev = x.get("evidence") or ""
        if len(ev) < 15 or norm(ev) not in norm(cands[key]):
            errs.append(f"{f}:{i} EVIDENCE-MISS {key} {ev[:80]!r}")
missing = [k for k in want if k not in got]
print(f"pack {P}: expected {len(want)} labelled {len(got)} missing {len(missing)} errors {len(errs)}")
for e in errs[:30]:
    print(" ", e)
if missing:
    print("  first missing:", missing[:8])
    if "--missing" in sys.argv:
        print(f"  ALL MISSING (doc_id, k, line in fresh/pack_{P}.txt):")
        for k in missing:
            print(f"    {k[0]} {k[1]} line {line_of[k]}")
