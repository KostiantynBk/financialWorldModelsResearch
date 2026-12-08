"""Split candidate matches into reader batches batches/fix{N}.txt (~SIZE matches each, documents kept whole).
Usage: python -I code/make_batches.py SIZE   (only matches without an extraction record yet are batched; existing fix files are never overwritten)"""
import json, glob, sys, textwrap, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
SIZE = int(sys.argv[1])
done = set()
for f in glob.glob(str(ROOT / "extract" / "*.jsonl")):
    for l in open(f, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); done.add((r["doc_id"], int(r["k"])))
queued = set()
existing = sorted(glob.glob(str(ROOT / "batches" / "fix*.txt")))
for f in existing:
    doc = None
    for l in open(f, encoding="utf-8"):
        if l.startswith("=== DOC "):
            doc = l.split()[2]
        elif l.startswith("--- match k="):
            queued.add((doc, int(l.strip().split("=")[1])))
items = []
for l in open(ROOT / "out" / "candidates.jsonl", encoding="utf-8"):
    d = json.loads(l)
    ms = [m for m in d["matches"] if (d["doc_id"], m["k"]) not in done and (d["doc_id"], m["k"]) not in queued]
    if ms:
        items.append((d, ms))
n0 = len(existing)
groups, cur, cnt = [], [], 0
for d, ms in items:
    if cnt and cnt + len(ms) > SIZE:
        groups.append(cur); cur, cnt = [], 0
    cur.append((d, ms)); cnt += len(ms)
if cur:
    groups.append(cur)
for gi, g in enumerate(groups, n0 + 1):
    p = ROOT / "batches" / f"fix{gi}.txt"
    assert not p.exists()
    with open(p, "w", encoding="utf-8") as f:
        for d, ms in g:
            f.write(f"=== DOC {d['doc_id']} | company: {d['name']} | filed: {d['file_date']} | {d['file_type']}\n")
            if d.get("headline"):
                f.write("HEADLINE: " + " ".join(d["headline"].split())[:300] + "\n")
            for m in ms:
                f.write(f"--- match k={m['k']}\n")
                f.write("\n".join(textwrap.wrap(" ".join(m["text"].split()), 160)) + "\n")
            f.write("\n")
    print(p.name, len(g), "docs", sum(len(ms) for _, ms in g), "matches")
