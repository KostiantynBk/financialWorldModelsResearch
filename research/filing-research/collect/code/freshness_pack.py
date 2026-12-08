"""Amendment 1 B: build timing-label packs for qualifying records not yet labelled.
Usage: python -I code/freshness_pack.py TAG NPACKS   -> fresh/pack_TAG{i}.txt
"""
import json, sys, glob, textwrap, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
tag, n = sys.argv[1], int(sys.argv[2])
done = set()
for f in glob.glob(str(ROOT / "fresh" / "*.jsonl")):
    for l in open(f, encoding="utf-8"):
        if l.strip():
            x = json.loads(l); done.add((x["doc_id"], int(x["k"])))
queued = set()
for f in glob.glob(str(ROOT / "fresh" / "pack_*.txt")):
    for l in open(f, encoding="utf-8"):
        if l.startswith("=== REC "):
            p = l.split("|")[0].split()
            queued.add((p[2], int(p[3].split("=")[1])))
cands = {}
for l in open(ROOT / "out" / "candidates.jsonl", encoding="utf-8"):
    d = json.loads(l)
    for m in d["matches"]:
        cands[(d["doc_id"], m["k"])] = m["text"]
todo = []
for l in open(ROOT / "out" / "qualifying.jsonl", encoding="utf-8"):
    r = json.loads(l)
    key = (r["doc_id"], r["k"])
    if key not in done and key not in queued:
        todo.append(r)
chunks = [todo[i::n] for i in range(n)]
for i, ch in enumerate(chunks, 1):
    out = []
    for r in ch:
        out.append(f"=== REC {r['doc_id']} k={r['k']} | company: {r['company']} | filing date: {r['file_date']} | {r['file_type']}")
        out.append(f"EVENT (as extracted): {r['event_type']} — product: {r.get('product')} — customer: {r.get('customer')}")
        out.append(f"EVENT QUOTE: {r['quote']}")
        out.append("WINDOW:")
        out.extend(textwrap.wrap(" ".join(cands[(r['doc_id'], r['k'])].split()), 160))
        out.append("")
    (ROOT / "fresh" / f"pack_{tag}{i}.txt").write_text("\n".join(out), encoding="utf-8")
    print(f"pack_{tag}{i}.txt", len(ch))
