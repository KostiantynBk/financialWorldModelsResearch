"""Blinded audit packs for the extension (PROTOCOL-EXT.md "Audits"), built only after out/SEAL-combined.json exists.

  python -X utf8 code/audit_pack_combined.py

Extension cases/records only (the 2018-22 pilot was audited separately), stratified by period of the event filing date:
  P1 2001-09 | P2 2010-17 | P3 2023-24
classify: per period 10 random admitted extension cases (their trigger window) + 5 random non-qualifying extension records
          -> audit/audit_pack.txt (blind: company/date/form + window only), key out/audit_key.json
gates:    per period 5 admitted + 2 non-admitted extension cases -> audit/gate_pack.txt, key out/gate_key.json
fin:      12 random admitted cases whose revenue/cash came from text-read pre-XBRL reports (status "read")
          -> audit/fin_pack.txt, key out/fin_key.json
Fixed seeds (below). If a stratum has fewer items than requested, all are taken and the shortfall is printed.
No outcomes, prices or later filings are read.
"""
import json, random, textwrap, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc
from build_combined import ext_verified, qualifies

SEEDS = {"classify": 20261209, "gates": 202612091, "fin": 202612092}
N_CLASSIFY_ADM, N_CLASSIFY_NEG, N_GATE_ADM, N_GATE_NON, N_FIN = 10, 5, 5, 2, 12
PERIODS = ("P1_2001-09", "P2_2010-17", "P3_2023-24")


def period(date):
    y = int(date[:4])
    if y <= 2009:
        return PERIODS[0]
    if y <= 2017:
        return PERIODS[1]
    if y >= 2023:
        return PERIODS[2]
    return None  # 2018-22 = pilot window


def take(rng, pool, n, label):
    if len(pool) < n:
        print(f"  shortfall {label}: wanted {n}, have {len(pool)}")
    return rng.sample(pool, min(n, len(pool)))


def main():
    seal = sc.OUT / "SEAL-combined.json"
    assert seal.exists(), "seal the combined register first"
    body = json.load(open(sc.OUT / "register_combined.json", encoding="utf-8"))
    reg = [c for c in body["cases"] if c["source"] == "ext"]
    ver, missing = ext_verified()
    assert not missing
    cands = {}
    for l in open(sc.OUT / "candidates.jsonl", encoding="utf-8"):
        d = json.loads(l)
        for m in d["matches"]:
            cands[(d["doc_id"], m["k"])] = (d, m["text"])
    vidx = {(r["doc_id"], int(r["k"])): r for r in ver}
    (sc.ROOT / "audit").mkdir(exist_ok=True)

    # classification
    rng = random.Random(SEEDS["classify"])
    items = []
    for p in PERIODS:
        adm = [c for c in reg if c["admitted_investable"] and period(c["event_date"]) == p]
        neg = [r for r in ver if not qualifies(r) and period(r["file_date"]) == p]
        for c in take(rng, adm, N_CLASSIFY_ADM, f"classify admitted {p}"):
            items.append(("A", p, c, vidx[(c["trigger_doc_id"], int(c["trigger_k"]))]))
        for r in take(rng, neg, N_CLASSIFY_NEG, f"classify non-qualifying {p}"):
            items.append(("N", p, None, r))
    rng.shuffle(items)
    lines, key = [], []
    for j, (grp, p, c, r) in enumerate(items):
        aid = f"AUD-{j + 1:02d}"
        d, txt = cands[(r["doc_id"], int(r["k"]))]
        lines.append(f"=== {aid} | company: {d['name']} | filed: {d['file_date']} | {d['file_type']}")
        lines.extend(textwrap.wrap(" ".join(txt.split()), 160))
        lines.append("")
        key.append({"aid": aid, "group": grp, "period": p, "case_id": c["case_id"] if c else None, "doc_id": r["doc_id"],
                    "k": int(r["k"]), "event_type": r["event_type"], "status": r.get("status"),
                    "filer_is_supplier": r.get("filer_is_supplier"), "stratum": r["stratum"], "product": r.get("product"),
                    "timing_flag": c["timing_flag"] if c else None})
    (sc.ROOT / "audit" / "audit_pack.txt").write_text("\n".join(lines), encoding="utf-8")
    json.dump({"seed": SEEDS["classify"], "items": key}, open(sc.OUT / "audit_key.json", "w"), indent=1)
    print(len(items), "classify items;", sum(i[0] == "A" for i in items), "admitted;", sum(i[0] == "N" for i in items), "non-qualifying")

    # gates
    rng = random.Random(SEEDS["gates"])
    gsel = []
    for p in PERIODS:
        inp = [c for c in reg if period(c["event_date"]) == p]
        gsel += [(p, c) for c in take(rng, [c for c in inp if c["admitted_investable"]], N_GATE_ADM, f"gates admitted {p}")]
        gsel += [(p, c) for c in take(rng, [c for c in inp if not c["admitted_investable"]], N_GATE_NON, f"gates non-admitted {p}")]
    rng.shuffle(gsel)
    gl, gk = [], []
    for j, (p, c) in enumerate(gsel):
        gid = f"GATE-{j + 1:02d}"
        adsh = c["trigger_doc_id"].split(":")[0]
        gl.append(f"{gid} | CIK {c['cik']} | event filing date {c['event_date']} | accession {adsh} | {c['source_url']}")
        gk.append({"gid": gid, "period": p, "case_id": c["case_id"], "exchange_asof": c["exchange_asof"],
                   "exchange_src": c["exchange_src"], "symbol_asof": c["symbol_asof"], "shell_asof": c["shell_asof"],
                   "shell_src": c["shell_src"], "sic": c["sic"], "gates": c["gates"], "admitted": c["admitted_investable"],
                   "periodic_asof": c.get("periodic_asof")})
    (sc.ROOT / "audit" / "gate_pack.txt").write_text("\n".join(gl) + "\n", encoding="utf-8")
    json.dump({"seed": SEEDS["gates"], "items": gk}, open(sc.OUT / "gate_key.json", "w"), indent=1)
    print(len(gsel), "gate cases")

    # text-read financials
    rng = random.Random(SEEDS["fin"])
    acc_p = sc.OUT / "prexbrl_accepted.json"
    acc = json.load(open(acc_p, encoding="utf-8")) if acc_p.exists() else {}
    fpool = [c for c in body["cases"] if c["admitted_investable"] and (acc.get(c["trigger_doc_id"]) or {}).get("status") == "read"]
    fl, fk = [], []
    for j, c in enumerate(take(rng, fpool, N_FIN, "fin read cases")):
        fid = f"FIN-{j + 1:02d}"
        a = acc[c["trigger_doc_id"]]
        fl.append(f"{fid} | {c['name_asof']} | event date {c['event_date']} | report {a['form']} filed {a['filed']} | {a['url']}")
        fk.append({"fid": fid, "case_id": c["case_id"], "doc_id": c["trigger_doc_id"], "period": period(c["event_date"]),
                   **{k: a.get(k) for k in ("form", "filed", "url", "rev_status", "rev_fy", "rev_partial", "rev_period_months",
                                            "rev_period_end", "cash", "cash_date", "early_hint")}})
    (sc.ROOT / "audit" / "fin_pack.txt").write_text("\n".join(fl) + "\n", encoding="utf-8")
    json.dump({"seed": SEEDS["fin"], "items": fk}, open(sc.OUT / "fin_key.json", "w"), indent=1)
    print(len(fl), "fin cases (pool", len(fpool), ")")


if __name__ == "__main__":
    main()
