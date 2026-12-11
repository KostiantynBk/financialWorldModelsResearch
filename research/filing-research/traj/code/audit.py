"""Bulk-reading audit (PROTOCOL-TRAJ.md 'Audit'): 40 random final events + 15 random filings, judged by Opus.

Seed fixed 11 Dec 2026 01:35 GMT+1, before bulk reading finished and before any bulk output was inspected.
Run from the traj base dir, after `python -I code/merge.py events sonnet` has written out/events.jsonl.

  python -X utf8 -I code/audit.py pack                      -> packs/audit_N.txt + out/audit_key.json
  python -X utf8 -I code/audit.py check <pack> <out_prefix> [--missing]
  python -X utf8 -I code/audit.py score                     -> out/audit.json
Auditors see only the masked filing text and the reader's output; not the model, case, split or real dates.
"""
import glob, json, math, pathlib, random, re, sys

BASE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import validate as v  # noqa: E402

SEED = 202612111
N_EVENTS, N_DOCS = 40, 15
PACK_CHARS = 150_000
OUT = BASE / "out"
E_KEYS = ["item", "material", "type_ok", "correct_type", "status_ok", "correct_status", "quote_supports", "summary_accurate", "note"]
D_KEYS = ["item", "missed", "invalid_extracted", "note"]
M_KEYS = ["type", "status", "quote", "why"]


def filing_texts():
    t = {}
    for p in sorted(glob.glob(str(BASE / "packs" / "events_*.txt"))) + sorted(glob.glob(str(BASE / "packs" / "bake_s*.txt"))):
        t.update(v.blocks(p, "FILING"))
    return t


def final_rows():
    rows = [json.loads(l) for l in open(OUT / "events.jsonl", encoding="utf-8") if l.strip()]
    exp = json.load(open(OUT / "events_packs.json"))["filings_total"]
    assert len(rows) == exp, f"events.jsonl has {len(rows)} filings, expected {exp}: finish bulk reading and merge first"
    return rows


def pack():
    rows, texts = final_rows(), filing_texts()
    rows.sort(key=lambda r: r["adsh"])
    evs = [(r["adsh"], j, e) for r in rows for j, e in enumerate(r["events"])]
    rng = random.Random(SEED)
    ev_pick = rng.sample(evs, N_EVENTS)
    doc_pick = rng.sample(rows, N_DOCS)
    items, key = [], {}
    for i, (adsh, j, e) in enumerate(ev_pick, 1):
        iid = f"E{i:02d}"
        items.append((iid, adsh, f"--- EVENT ---\n{json.dumps(e, ensure_ascii=False, indent=1)}"))
        key[iid] = {"kind": "event", "adsh": adsh, "event_index": j, "event": e}
    for i, r in enumerate(doc_pick, 1):
        iid = f"D{i:02d}"
        lines = [f"{k}. {json.dumps(e, ensure_ascii=False)}" for k, e in enumerate(r["events"], 1)] or ["(none)"]
        items.append((iid, r["adsh"], "--- EXTRACTED EVENTS ---\n" + "\n".join(lines)))
        key[iid] = {"kind": "doc", "adsh": r["adsh"], "n_events": len(r["events"]), "events": r["events"]}
    for f in glob.glob(str(BASE / "packs" / "audit_*.txt")):
        pathlib.Path(f).unlink()
    packs, cur, size = [], [], 0
    for iid, adsh, tail in items:
        block = f"=== ITEM {iid} | filing {adsh} ===\n{texts[adsh]}\n{tail}\n=== END ITEM ===\n"
        if cur and size + len(block) > PACK_CHARS:
            packs.append(cur); cur, size = [], 0
        cur.append((iid, block)); size += len(block)
    if cur:
        packs.append(cur)
    for n, p in enumerate(packs, 1):
        (BASE / "packs" / f"audit_{n}.txt").write_text("".join(b for _, b in p), encoding="utf-8", newline="\n")
        for iid, _ in p:
            key[iid]["pack"] = n
    json.dump({"seed": SEED, "n_events_pool": len(evs), "n_filings_pool": len(rows), "items": key},
              open(OUT / "audit_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print({"packs": [(n, len(p), sum(len(b) for _, b in p)) for n, p in enumerate(packs, 1)], "events_pool": len(evs), "filings_pool": len(rows)})


def items_in(pack_path):
    raw = open(pack_path, encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"=== ITEM (\S+) \| filing (\S+) ===\n(.*?)\n=== END ITEM ===", raw, flags=re.S):
        body = m.group(3)
        sep = "\n--- EVENT ---\n" if m.group(1).startswith("E") else "\n--- EXTRACTED EVENTS ---\n"
        text, tail = body.split(sep, 1)
        n = len([l for l in tail.splitlines() if re.match(r"^\d+\. ", l)])
        out[m.group(1)] = (text, n)
    return out


def check(pack_path, prefix, missing_flag):
    items, errs, seen = items_in(pack_path), [], {}
    for f, i, r in v.load(prefix):
        where = f"{f.split('/')[-1].split(chr(92))[-1]}:{i}"
        iid = r.get("item") if isinstance(r, dict) else None
        if iid not in items or iid in seen:
            errs.append(f"{where}: unknown/duplicate item {iid}"); continue
        seen[iid] = where
        text, n = items[iid]
        if iid.startswith("E"):
            if list(r.keys()) != E_KEYS: errs.append(f"{where}: keys != {E_KEYS}"); continue
            for b in ("material", "type_ok", "status_ok", "quote_supports", "summary_accurate"):
                if not isinstance(r[b], bool): errs.append(f"{where}: {b} not bool")
            if (r["correct_type"] is None) != bool(r["type_ok"]) or (r["correct_type"] is not None and r["correct_type"] not in v.TYPES):
                errs.append(f"{where}: correct_type must be null iff type_ok, else an allowed type")
            if (r["correct_status"] is None) != bool(r["status_ok"]) or (r["correct_status"] is not None and r["correct_status"] not in v.STATUS):
                errs.append(f"{where}: correct_status must be null iff status_ok, else an allowed status")
        else:
            if list(r.keys()) != D_KEYS: errs.append(f"{where}: keys != {D_KEYS}"); continue
            if not isinstance(r["missed"], list): errs.append(f"{where}: missed not a list"); continue
            for j, x in enumerate(r["missed"], 1):
                if not isinstance(x, dict) or list(x.keys()) != M_KEYS: errs.append(f"{where} m{j}: keys != {M_KEYS}"); continue
                if x["type"] not in v.TYPES or x["status"] not in v.STATUS: errs.append(f"{where} m{j}: bad type/status")
                if not v.quote_ok(x["quote"], text): errs.append(f"{where} m{j}: quote not verbatim in filing text: {str(x['quote'])[:80]!r}")
                if not isinstance(x["why"], str) or v.words(x["why"]) > 20: errs.append(f"{where} m{j}: why > 20 words")
            inv = r["invalid_extracted"]
            if not isinstance(inv, list) or any(not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= n for k in inv):
                errs.append(f"{where}: invalid_extracted must list event numbers 1..{n}")
        if not isinstance(r["note"], str) or v.words(r["note"]) > 30: errs.append(f"{where}: note > 30 words")
    v.report(pack_path, items, seen, errs, missing_flag)


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(k / n, 3), round(c - h, 3), round(c + h, 3)]


def score():
    key = json.load(open(OUT / "audit_key.json", encoding="utf-8"))["items"]
    res = {}
    for f in sorted(glob.glob(str(OUT / "audit" / "audit_*_part*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                assert r["item"] not in res, f"duplicate audit item {r['item']}"
                res[r["item"]] = r
    missing = sorted(k for k in key if k not in res)
    assert not missing, f"audit incomplete: {missing}"
    E = [res[k] for k in sorted(key) if k.startswith("E")]
    D = [(res[k], key[k]) for k in sorted(key) if k.startswith("D")]
    mat = [r for r in E if r["material"]]
    ev = {"n": len(E), "material": wilson(len(mat), len(E))}
    for b in ("type_ok", "status_ok", "quote_supports", "summary_accurate"):
        ev[b] = wilson(sum(r[b] for r in E), len(E))
        ev[b + "_among_material"] = wilson(sum(r[b] for r in mat), len(mat))
    ev["all_ok"] = wilson(sum(r["material"] and r["type_ok"] and r["status_ok"] and r["quote_supports"] and r["summary_accurate"] for r in E), len(E))
    ev["type_corrections"] = sorted(f"{key[r['item']]['event']['type']}->{r['correct_type']}" for r in E if not r["type_ok"])
    ev["status_corrections"] = sorted(f"{key[r['item']]['event']['status']}->{r['correct_status']}" for r in E if not r["status_ok"])
    n_ext = sum(k["n_events"] for _, k in D)
    n_inv = sum(len(r["invalid_extracted"]) for r, _ in D)
    n_miss = sum(len(r["missed"]) for r, _ in D)
    valid = n_ext - n_inv
    miss_types = {}
    for r, _ in D:
        for x in r["missed"]:
            miss_types[x["type"]] = miss_types.get(x["type"], 0) + 1
    docs = {"n": len(D), "extracted": n_ext, "invalid_extracted": n_inv, "missed": n_miss,
            "docs_with_any_miss": sum(bool(r["missed"]) for r, _ in D),
            "recall_vs_audited_reference": wilson(valid, valid + n_miss) if valid + n_miss else None,
            "missed_by_type": dict(sorted(miss_types.items(), key=lambda kv: -kv[1]))}
    out = {"seed": SEED, "events": ev, "documents": docs,
           "note": "Rates are [point, Wilson 95% low, high]. Recall counts audited-reference events in 15 filings; filings are clustered by company."}
    json.dump(out, open(OUT / "audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    flag = "--missing" in sys.argv
    args = [a for a in sys.argv[2:] if a != "--missing"]
    {"pack": pack, "check": lambda: check(args[0], args[1], flag), "score": score}[mode]()
