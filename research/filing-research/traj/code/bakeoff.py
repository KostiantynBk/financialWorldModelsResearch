"""Bake-off tooling (PROTOCOL-TRAJ.md, Reader assignment).

  python -X utf8 code/bakeoff.py adjpack s1|s2|s3   -> packs/adj_sN.txt, out/bake/adj_key_sN.json (blind, shuffled A/B per filing)
  python -X utf8 code/bakeoff.py score              -> out/bakeoff.json + decision per the frozen rule
"""
import json, random, re, sys, glob, pathlib
TRAJ = pathlib.Path(__file__).resolve().parent.parent
OUT, PACKS, BAKE = TRAJ / "out", TRAJ / "packs", TRAJ / "out" / "bake"
BAKE.mkdir(parents=True, exist_ok=True)
SEEDS = {"s1": 2026121041, "s2": 2026121042, "s3": 2026121043}


def load(prefix):
    rows = {}
    for f in sorted(glob.glob(str(prefix) + "_part*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                rows[r["filing"]] = r["events"]
    return rows


def filings(s):
    raw = (PACKS / f"bake_{s}.txt").read_text(encoding="utf-8")
    return [(m.group(1), m.group(0)) for m in re.finditer(r"=== FILING (\S+).*?\n=== END FILING ===", raw, flags=re.S)]


def fmt(tag, evs):
    if not evs:
        return "(no events)"
    return "\n".join(f"{tag}{i} | {e['type']} | {e['status']} | {e['summary']} | quote: {e['quote']}" for i, e in enumerate(evs, 1))


def adjpack(s):
    hk, sn = load(BAKE / f"haiku_{s}"), load(BAKE / f"sonnet_{s}")
    rng = random.Random(SEEDS[s])
    out, key = [], {}
    for a, block in filings(s):
        assert a in hk and a in sn, f"missing reader output for {a}"
        swap = rng.random() < 0.5
        A, B = (sn[a], hk[a]) if swap else (hk[a], sn[a])
        key[a] = {"A": "sonnet" if swap else "haiku", "B": "haiku" if swap else "sonnet", "nA": len(A), "nB": len(B)}
        body = block.replace("\n=== END FILING ===", "")
        out.append(f"{body}\n--- READER A ---\n{fmt('A', A)}\n--- READER B ---\n{fmt('B', B)}\n=== END FILING ===\n")
    (PACKS / f"adj_{s}.txt").write_text("\n".join(out), encoding="utf-8")
    json.dump(key, open(BAKE / f"adj_key_{s}.json", "w"), indent=1)
    print(s, "filings", len(key), "haiku events", sum(len(v) for v in hk.values()), "sonnet events", sum(len(v) for v in sn.values()))


def score():
    res = {"haiku": {"ref": 0, "found": 0, "type_ok": 0, "status_ok": 0, "events": 0, "invalid": 0},
           "sonnet": {"ref": 0, "found": 0, "type_ok": 0, "status_ok": 0, "events": 0, "invalid": 0}}
    per = {}
    for s in ("s1", "s2", "s3"):
        key = json.load(open(BAKE / f"adj_key_{s}.json"))
        hk, sn = load(BAKE / f"haiku_{s}"), load(BAKE / f"sonnet_{s}")
        adj = load_adj(BAKE / f"adj_{s}")
        per[s] = {"filings": len(adj), "reference_events": sum(len(r["reference"]) for r in adj.values())}
        for a, r in adj.items():
            k = key[a]
            evs = {"A": sn[a] if k["A"] == "sonnet" else hk[a], "B": sn[a] if k["B"] == "sonnet" else hk[a]}
            for side in ("A", "B"):
                m = res[k[side]]
                m["events"] += len(evs[side])
                m["invalid"] += len(r["invalid_" + side])
                for ref in r["reference"]:
                    m["ref"] += 1
                    hit = ref["matched_" + side]
                    if hit:
                        m["found"] += 1
                        e = evs[side][int(hit[0][1:]) - 1]
                        m["type_ok"] += e["type"] == ref["type"]
                        m["status_ok"] += e["status"] == ref["status"]
    for m in res.values():
        m["recall"] = m["found"] / m["ref"] if m["ref"] else None
        m["type_agree"] = m["type_ok"] / m["found"] if m["found"] else None
        m["status_agree"] = m["status_ok"] / m["found"] if m["found"] else None
        m["precision"] = 1 - m["invalid"] / m["events"] if m["events"] else None
    h, so = res["haiku"], res["sonnet"]
    gaps = {"recall_gap_pp": 100 * (so["recall"] - h["recall"]), "type_gap_pp": 100 * (so["type_agree"] - h["type_agree"]),
            "status_gap_pp": 100 * (so["status_agree"] - h["status_agree"])}
    haiku_ok = all(v <= 3.0 for v in gaps.values())
    out = {"rule": "Haiku if recall, type and status agreement each <= 3 pp below Sonnet and quote validity >= 98% (validator-enforced)",
           "per_stratum": per, "metrics": res, "gaps": gaps, "decision": "haiku" if haiku_ok else "sonnet"}
    json.dump(out, open(OUT / "bakeoff.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def load_adj(prefix):
    rows = {}
    for f in sorted(glob.glob(str(prefix) + "_part*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                rows[r["filing"]] = r
    return rows


if __name__ == "__main__":
    {"adjpack": lambda: adjpack(sys.argv[2]), "score": score}[sys.argv[1]]()
