"""Reading packs for the trajectory pilot (PROTOCOL-TRAJ.md). Reads out/masked_index.jsonl and masked texts only.

  python -X utf8 packs.py leak        -> packs/leak_pack.txt, out/leak_key.json         (40 items, seed 202612102)
  python -X utf8 packs.py bakeoff     -> packs/bake_s{1,2,3}.txt, out/bake_sample.json  (60 filings, seed 202612103)
  python -X utf8 packs.py events      -> packs/events_NN.txt (all other 8-K filings, ~200k chars per pack)
  python -X utf8 packs.py profiles    -> packs/profiles_NN.txt (4 cases per pack)
"""
import json, random, re, sys, collections
from common import OUT, TRAJ, register

PACKS = TRAJ / "packs"
PACKS.mkdir(exist_ok=True)


def index():
    rows = [json.loads(l) for l in open(OUT / "masked_index.jsonl", encoding="utf-8")]
    for r in rows:
        r["text"] = (OUT / r["path"]).read_text(encoding="utf-8")
    return rows


def sample_roles():
    return {c["case_id"]: c["role"] for c in json.load(open(OUT / "pilot_sample.json"))["cases"]}


def filings(rows):
    f = collections.OrderedDict()
    for r in sorted(rows, key=lambda r: (r["case_id"], r["filing_date"], r["adsh"], r["doc_id"])):
        if r["kind"] == "8k":
            f.setdefault(r["adsh"], []).append(r)
    return f


PURE_NUM = re.compile(r"^[\s$()\-–—,.%\d*]*$")
FILING_CAP = 40000  # amendment 1B


def filing_block(adsh, docs):
    d0 = docs[0]
    body, used, cut = [], 0, False
    for d in docs:
        txt = "\n".join(l for l in d["text"].split("\n") if not l.strip() or not PURE_NUM.match(l))
        room = FILING_CAP - used
        if room <= 500:
            cut = True
            break
        if len(txt) > room:
            txt, cut = txt[:room], True
        body.append(f"--- DOC {d['doc_id']} | type={d['file_type']} ---\n{txt}")
        used += len(txt)
    head = (f"=== FILING {adsh} | case={d0['case_id']} | items={d0['items'] or 'n/a'} | filed=T{d0['rel_trigger_days']:+d} days"
            + (" | truncated" if cut else "") + " ===")
    return head + "\n" + "\n\n".join(body) + "\n=== END FILING ===\n"


def write_packs(blocks, prefix, target=200_000):
    packs, cur, size = [], [], 0
    for b in blocks:
        if cur and size + len(b) > target:
            packs.append(cur)
            cur, size = [], 0
        cur.append(b)
        size += len(b)
    if cur:
        packs.append(cur)
    for i, p in enumerate(packs, 1):
        (PACKS / f"{prefix}{i:02d}.txt").write_text("\n".join(p), encoding="utf-8")
    return len(packs)


def leak(rows):
    reg = {c["case_id"]: c for c in register()}
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 202612102  # amendment 2: re-test uses seed + 1
    rng = random.Random(seed)
    k8 =[r for r in rows if r["kind"] == "8k" and len(r["text"]) >= 400]
    pr = [r for r in rows if r["kind"] != "8k" and len(r["text"]) >= 400]
    pick = rng.sample(k8, 28) + rng.sample(pr, 12)
    rng.shuffle(pick)
    key, out = [], []
    for i, r in enumerate(pick, 1):
        iid = f"L{i:02d}"
        c = reg[r["case_id"]]
        key.append({"item": iid, "doc_id": r["doc_id"], "case_id": r["case_id"], "kind": r["kind"], "name": c["name_asof"],
                    "symbol": c.get("symbol_asof"), "filing_year": int(r["filing_date"][:4])})
        out.append(f"=== ITEM {iid} ===\n{r['text'][:4000]}\n")
    (PACKS / "leak_pack.txt").write_text("\n".join(out), encoding="utf-8")
    json.dump({"seed": seed, "items": key}, open(OUT / "leak_key.json", "w"), indent=1)
    print("leak items", len(key))


def bakeoff(rows):
    roles = sample_roles()
    f = filings([r for r in rows if roles.get(r["case_id"]) == "trajectory"])
    strata = {"s1": [a for a, d in f.items() if d[0]["filing_date"] < "2004-08-23"],
              "s2": [a for a, d in f.items() if "2004-08-23" <= d[0]["filing_date"] < "2010-01-01"],
              "s3": [a for a, d in f.items() if "2010-01-01" <= d[0]["filing_date"] < "2020-01-01"]}
    rng = random.Random(202612103)
    chosen = {s: sorted(rng.sample(v, min(20, len(v)))) for s, v in strata.items()}
    for s, ad in chosen.items():
        (PACKS / f"bake_{s}.txt").write_text("\n".join(filing_block(a, f[a]) for a in ad), encoding="utf-8")
    json.dump({"seed": 202612103, "strata_sizes": {s: len(v) for s, v in strata.items()}, "filings": chosen},
              open(OUT / "bake_sample.json", "w"), indent=1)
    print({s: len(v) for s, v in strata.items()}, {s: len(v) for s, v in chosen.items()},
          {s: sum(len(filing_block(a, f[a])) for a in v) for s, v in chosen.items()})


def events(rows):
    bake = {a for v in json.load(open(OUT / "bake_sample.json"))["filings"].values() for a in v}
    f = filings(rows)
    blocks = [filing_block(a, d) for a, d in f.items() if a not in bake]
    n = write_packs(blocks, "events_")
    json.dump({"filings_total": len(f), "bakeoff": len(bake), "bulk_filings": len(blocks), "packs": n,
               "bulk_chars": sum(map(len, blocks))}, open(OUT / "events_packs.json", "w"), indent=1)
    print("bulk filings", len(blocks), "packs", n, "chars", sum(map(len, blocks)))


def profiles(rows):
    by = collections.OrderedDict()
    for r in sorted(rows, key=lambda r: (r["case_id"], r["kind"])):
        if r["kind"] in ("annual", "quarterly"):
            by.setdefault(r["case_id"], []).append(r)
    blocks = []
    for cid, ds in by.items():
        body = [f"--- DOC {d['doc_id']} | kind={d['kind']} | filed=T{d['rel_trigger_days']:+d} days ---\n{d['text']}" for d in ds]
        blocks.append(f"=== CASE {cid} ===\n" + "\n\n".join(body) + "\n=== END CASE ===\n")
    cases = list(by)
    for i in range(0, len(blocks), 4):
        (PACKS / f"profiles_{i // 4 + 1:02d}.txt").write_text("\n".join(blocks[i:i + 4]), encoding="utf-8")
    json.dump({"cases": cases, "packs": (len(blocks) + 3) // 4}, open(OUT / "profile_packs.json", "w"), indent=1)
    print("profile cases", len(cases), "packs", (len(blocks) + 3) // 4, "chars", sum(map(len, blocks)))


if __name__ == "__main__":
    {"leak": leak, "bakeoff": bakeoff, "events": events, "profiles": profiles}[sys.argv[1]](index())
