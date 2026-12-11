"""Merge validated reader outputs into the protocol output files (run from traj base dir).

  python -I code/merge.py profiles            -> out/profiles.jsonl
  python -I code/merge.py events <model>      -> out/events.jsonl  (bake-off outputs of <model> + bulk out/events/<model>_NN
                                                 + escalation re-reads out/events/esc_NN, which replace whole filings)
Each output row carries case_id, split and real dates from local indexes; readers never saw those dates.
"""
import glob, json, pathlib, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
OUT = BASE / "out"


def rows(pattern):
    for f in sorted(glob.glob(str(OUT / pattern))):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def cases():
    return {c["case_id"]: c for c in json.load(open(OUT / "pilot_sample.json", encoding="utf-8"))["cases"]}


def profiles():
    cs, seen, out = cases(), set(), []
    for r in rows("profiles/profiles_*_part*.jsonl"):
        assert r["case_id"] not in seen, f"duplicate profile {r['case_id']}"
        seen.add(r["case_id"])
        c = cs[r["case_id"]]
        out.append({"case_id": r["case_id"], "split": c["split"], "as_of": c["trigger_date"], **{k: v for k, v in r.items() if k != "case_id"}})
    out.sort(key=lambda r: r["case_id"])
    with open(OUT / "profiles.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stages = {}
    for r in out:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    print({"profiles": len(out), "expected": len(json.load(open(OUT / "profile_packs.json"))["cases"]), "stages": stages})


def events(model):
    meta = {}
    for d in rows("docs_index.jsonl"):
        if d.get("kind") == "8k":
            meta.setdefault(d["adsh"], {"case_id": d["case_id"], "filing_date": d["filing_date"], "items": d["items"],
                                        "rel_trigger_days": d["rel_trigger_days"], "form": d["form"]})
    cs = cases()
    got, src = {}, {}
    for tag, pat in (("bakeoff", f"bake/{model}_s*_part*.jsonl"), ("bulk", f"events/{model}_*_part*.jsonl")):
        for r in rows(pat):
            assert r["filing"] not in got, f"duplicate filing {r['filing']}"
            got[r["filing"]], src[r["filing"]] = r["events"], tag
    for r in rows("events/esc_*_part*.jsonl"):       # escalated re-reads replace the original filing record
        assert r["filing"] in got, f"escalated filing not in base set {r['filing']}"
        got[r["filing"]], src[r["filing"]] = r["events"], "escalated"
    exp = json.load(open(OUT / "events_packs.json"))["filings_total"]
    out = []
    for adsh, evs in got.items():
        m = meta[adsh]
        out.append({"case_id": m["case_id"], "split": cs[m["case_id"]]["split"], "adsh": adsh, "filing_date": m["filing_date"],
                    "rel_trigger_days": m["rel_trigger_days"], "items": m["items"], "source": src[adsh], "events": evs})
    out.sort(key=lambda r: (r["case_id"], r["filing_date"], r["adsh"]))
    with open(OUT / "events.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ev = sum(len(r["events"]) for r in out)
    by_src = {}
    for r in out:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    print({"filings": len(out), "expected": exp, "events": n_ev, "by_source": by_src})


if __name__ == "__main__":
    {"profiles": lambda: profiles(), "events": lambda: events(sys.argv[2])}[sys.argv[1]]()
