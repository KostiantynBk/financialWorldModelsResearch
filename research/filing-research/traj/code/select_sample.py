"""Seeded pilot sample (PROTOCOL-TRAJ.md, Sample). Writes out/pilot_sample.json."""
import json, random, hashlib
from common import register, OUT, EXT, add

def main():
    reg = sorted(register(), key=lambda c: c["case_id"])
    core = [c for c in reg if c["core"]]
    p1 = [c["case_id"] for c in core if c["split"] == "development" and c["event_date"] < "2010-01-01"]
    p2 = [c["case_id"] for c in core if c["split"] == "development" and c["event_date"] >= "2010-01-01"]
    ev = [c["case_id"] for c in core if c["split"] == "evaluation"]
    rng = random.Random(20261210)
    traj = rng.sample(p1, 15) + rng.sample(p2, 15)
    fmt = random.Random(202612101).sample(ev, 6)
    by = {c["case_id"]: c for c in reg}
    rows = []
    for cid in traj + fmt:
        c = by[cid]; full = cid in traj
        rows.append({"case_id": cid, "cik": c["cik"], "split": c["split"], "role": "trajectory" if full else "format_check_pre_trigger_only",
                     "trigger_date": c["event_date"], "window_start": add(c["event_date"], -730),
                     "window_end": add(c["event_date"], 730) if full else add(c["event_date"], -1)})
    reg_sha = hashlib.sha256((EXT / "out" / "register_combined.json").read_text(encoding="utf-8").encode()).hexdigest()
    json.dump({"register_sha256": reg_sha, "frames": {"dev_2001_09": len(p1), "dev_2010_17": len(p2), "eval": len(ev)},
               "seeds": {"trajectory": 20261210, "format_check": 202612101}, "cases": rows},
              open(OUT / "pilot_sample.json", "w"), indent=1)
    print(len(rows), "cases;", sum(r["role"] == "trajectory" for r in rows), "trajectory;", reg_sha[:12])

if __name__ == "__main__":
    main()
