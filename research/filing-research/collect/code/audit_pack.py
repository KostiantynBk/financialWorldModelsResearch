"""Build a blinded audit pack: 30 random admitted triggers + 15 random non-qualifying records (false-negative check).
Auditor sees company/date/excerpt only (no labels). Key with our labels kept separately in out/audit_key.json.
"""
import json, random, textwrap, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc

reg = json.load(open(sc.OUT / "register.json", encoding="utf-8"))["cases"]
ver = [json.loads(l) for l in open(sc.OUT / "extraction_verified.jsonl", encoding="utf-8")]
cands = {}
for l in open(sc.OUT / "candidates.jsonl", encoding="utf-8"):
    d = json.loads(l)
    for m in d["matches"]:
        cands[(d["doc_id"], m["k"])] = m["text"]
rng = random.Random(20261207)
adm = [c for c in reg if c["admitted_investable"]]
pos = rng.sample(adm, min(30, len(adm)))
# map register case back to its record
recidx = {(r["cik"], r["file_date"], r["quote"]): r for r in ver}
items = []
for c in pos:
    r = recidx.get((c["cik"], c["event_date"], c["quote"]))
    items.append(("A", c["case_id"], r))
neg_pool = [r for r in ver if not (r["stratum"] and r.get("status") == "completed" and r.get("filer_is_supplier") is True)]
for r in rng.sample(neg_pool, min(15, len(neg_pool))):
    items.append(("N", None, r))
rng.shuffle(items)
lines, key = [], []
for j, (grp, cid, r) in enumerate(items):
    aid = f"AUD-{j+1:02d}"
    txt = cands[(r["doc_id"], r["k"])]
    lines.append(f"=== {aid} | company: {r['company']} | filed: {r['file_date']} | {r['file_type']}")
    lines.extend(textwrap.wrap(" ".join(txt.split()), 160))
    lines.append("")
    key.append({"aid": aid, "group": grp, "case_id": cid, "doc_id": r["doc_id"], "k": r["k"], "event_type": r["event_type"],
                "status": r["status"], "filer_is_supplier": r["filer_is_supplier"], "product": r.get("product"),
                "timing_flag": next((c["timing_flag"] for c in reg if c["case_id"] == cid), None)})
(sc.ROOT / "audit").mkdir(exist_ok=True)
(sc.ROOT / "audit" / "audit_pack.txt").write_text("\n".join(lines), encoding="utf-8")
json.dump(key, open(sc.OUT / "audit_key.json", "w"), indent=1)
print(len(items), "items;", sum(1 for i in items if i[0] == "A"), "admitted;", sum(1 for i in items if i[0] == "N"), "non-qualifying")

# Gate audit: 15 random admitted + 5 random non-admitted register cases; auditor re-reads original filings.
rng2 = random.Random(202612071)
nonadm = [c for c in reg if not c["admitted_investable"]]
gsel = rng2.sample(adm, min(15, len(adm))) + rng2.sample(nonadm, min(5, len(nonadm)))
rng2.shuffle(gsel)
gl, gk = [], []
for j, c in enumerate(gsel):
    gid = f"GATE-{j+1:02d}"
    gl.append(f"{gid} | CIK {c['cik']} | event filing date {c['event_date']} | accession {c['source_url'].split('/')[-2] if '/' in c['source_url'] else ''} | {c['source_url']}")
    gk.append({"gid": gid, "case_id": c["case_id"], "exchange_asof": c["exchange_asof"], "symbol_asof": c["symbol_asof"],
               "shell_asof": c["shell_asof"], "sic": c["sic"], "admitted": c["admitted_investable"], "periodic_asof": c.get("periodic_asof")})
(sc.ROOT / "audit" / "gate_pack.txt").write_text("\n".join(gl) + "\n", encoding="utf-8")
json.dump(gk, open(sc.OUT / "gate_key.json", "w"), indent=1)
print(len(gsel), "gate-audit cases")
