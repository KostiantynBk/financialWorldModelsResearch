"""Combined register 2001–2024 (PROTOCOL-EXT.md + PROTOCOL-EXT-AMENDMENT-1.md).

Pools the pilot's verified records + timing labels (../collect, 2018–2022, reused unchanged) with the extension's
(2001–2017, 2023–2024), picks one trigger per issuer (earliest announced_now, C1 preferred; else earliest unclear),
assigns the issuer-level split (development: trigger <= 2017-12-31; evaluation: >= 2018-01-01), enriches point-in-time.

  python -X utf8 code/build_combined.py --draft   -> out/combined_draft.json, out/prexbrl_needed.json   (no seal)
  python -X utf8 code/build_combined.py --seal    -> out/register_combined.json/.csv, out/SEAL-combined.json
Run with SEC_UA_DECLARED set (older covers/periodic reports are legacy .txt). No outcome or price is read here.
"""
import json, sys, csv, glob, hashlib, pathlib, collections, datetime as dt
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc
import enrich as en
from build_register import norm, stratum, LISTED

EXT = sc.ROOT
PIL = EXT.parent / "collect"
SPLIT = "2017-12-31"

def qualifies(r):
    return r["stratum"] and r.get("status") == "completed" and r.get("filer_is_supplier") is True and r["quote_check"] in ("exact", "loose")

def load_labels(d):
    lab = {}
    for f in sorted(glob.glob(str(d / "fresh" / "*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                x = json.loads(l)
                lab[(x["doc_id"], int(x["k"]))] = x
    return lab

def ext_verified():
    """Same verification as build_register.py (quote check against the candidate window)."""
    cands = {}
    for l in open(EXT / "out" / "candidates.jsonl", encoding="utf-8"):
        d = json.loads(l)
        for m in d["matches"]:
            cands[(d["doc_id"], m["k"])] = (d, m)
    recs = {}
    for f in sorted(glob.glob(str(EXT / "extract" / "*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                key = (r["doc_id"], int(r["k"]))
                assert key not in recs, f"duplicate extraction {key}"
                recs[key] = r
    missing = [k for k in cands if k not in recs]
    ver = []
    for key, (d, m) in cands.items():
        if key not in recs:
            continue
        r = recs[key]
        q = r.get("quote") or ""
        qc = "exact" if q and norm(q) in norm(m["text"]) else ("loose" if q and norm(q, True) in norm(m["text"], True) else "fail")
        ver.append(dict(r, quote_check=qc, cik=d["cik"], company=d["name"], file_date=d["file_date"], url=d["url"],
                        file_type=d["file_type"], adsh=d["doc_id"].split(":")[0], stratum=stratum(r)))
    return ver, missing

def pooled():
    ver, missing = ext_verified()
    assert not missing, f"{len(missing)} extension extractions missing"
    pil = [json.loads(l) for l in open(PIL / "out" / "extraction_verified.jsonl", encoding="utf-8")]
    lab_e, lab_p = load_labels(EXT), load_labels(PIL)
    qual = []
    for src, rows, lab in (("ext", ver, lab_e), ("pilot", pil, lab_p)):
        for r in rows:
            if not qualifies(r):
                continue
            x = lab.get((r["doc_id"], int(r["k"])))
            assert x, f"timing label missing for {src} {r['doc_id']} k={r['k']}"
            qual.append(dict(r, source=src, event_timing=x["event_timing"], timing_evidence=x.get("evidence")))
    ids_e = {r["doc_id"] for r in qual if r["source"] == "ext"}
    assert not ids_e & {r["doc_id"] for r in qual if r["source"] == "pilot"}, "pilot/extension document overlap"
    return ver, qual

def triggers(qual):
    by = collections.defaultdict(list)
    for r in qual:
        by[r["cik"]].append(r)
    out, dropped = [], []
    for cik, rs in by.items():
        rs.sort(key=lambda r: (r["file_date"], r["doc_id"], r["k"]))
        pick = None
        for timing in ("announced_now", "unclear"):
            pool = [r for r in rs if r["event_timing"] == timing]
            prim = [r for r in pool if r["stratum"].startswith("C1")]
            if pool:
                pick = prim[0] if prim else pool[0]
                break
        if pick is None:
            dropped.append({"cik": cik, "company": rs[0]["company"],
                            "records": [{k: r[k] for k in ("doc_id", "k", "file_date", "event_type", "timing_evidence", "source")} for r in rs]})
            continue
        out.append(dict(pick, timing_flag=pick["event_timing"],
                        other_qualifying_events=[{k: r[k] for k in ("file_date", "event_type", "product", "doc_id", "event_timing", "source")}
                                                 for r in rs if r is not pick]))
    return out, dropped

def text_financials():
    """Accepted pre-XBRL text financials (validated by code/validate_fin.py) keyed by trigger doc_id."""
    p = EXT / "out" / "prexbrl_accepted.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}

def early_flag(rev, admitted, txt):
    """rev < $50M (XBRL or accepted 12-month text revenue; 0 = text shows no revenue). For admitted cases without any
    revenue figure the accepted text hint decides (False only if an interim revenue alone is >= $50M), else unknown."""
    if rev is not None:
        return rev < 50_000_000
    if not admitted:
        return True  # pilot semantics; not used for core
    return None if txt is None else txt.get("early_hint")

def main():
    seal = "--seal" in sys.argv
    ver, qual = pooled()
    trig, dropped = triggers(qual)
    pil_reg = {c["cik"]: c for c in json.load(open(PIL / "out" / "register.json", encoding="utf-8"))["cases"]}
    tf = text_financials()
    reg, need = [], []
    for i, t in enumerate(sorted(trig, key=lambda r: (r["file_date"], r["cik"]))):
        e, meta, rows = en.enrich(t["cik"], t["adsh"], t["file_date"])
        fi = en.financials(t["cik"], t["file_date"])
        g = lambda k: (fi.get(k) or {}).get("val") if fi.get("xbrl") else None
        rev, cash, ocf, pf = g("rev_fy"), g("cash"), g("ocf_fy"), g("public_float")
        rev_src = "xbrl" if rev is not None else None
        rev_end = (fi.get("rev_fy") or {}).get("end") if rev is not None else None
        cash_src = "xbrl" if cash is not None else None
        listed = e["exchange_asof"] in LISTED
        gates = {"not_shell": {True: False, False: True}.get(e["shell_asof"]),
                 "listed_major_us": True if listed else (False if e["exchange_asof"] == "none" else None),
                 "operating_sic": (meta.get("sic") or "") not in ("6770", "6221", "6798", "6726")}
        admitted = gates["not_shell"] is not False and gates["listed_major_us"] is True and gates["operating_sic"]
        txt = tf.get(t["doc_id"])
        if admitted and rev is None:
            if txt is None:
                need.append({"doc_id": t["doc_id"], "cik": t["cik"], "event_date": t["file_date"], "name": e["name_asof"]})
            elif txt.get("status") == "read":
                if txt.get("rev_fy") is not None:
                    rev, rev_src, rev_end = txt["rev_fy"], "text_" + txt["form"] + "_" + txt["filed"], txt.get("rev_period_end")
                if cash is None and txt.get("cash") is not None:
                    cash, cash_src = txt["cash"], "text_" + txt["form"] + "_" + txt["filed"]
        runway = round(cash / (-ocf) * 12, 1) if cash is not None and ocf is not None and ocf < 0 else None
        ov = t.get("order_value_usd")
        p = pil_reg.get(t["cik"])
        reg.append({
            "case_id": None, "split": "development" if t["file_date"] <= SPLIT else "evaluation", "source": t["source"],
            "pilot_case_id": p["case_id"] if p else None,
            "pilot_trigger_changed": (p["source_url"] != t["url"]) if p else None,
            "cik": t["cik"], "name_asof": e["name_asof"], "symbol_asof": e["symbol_asof"],
            "exchange_asof": e["exchange_asof"], "exchange_src": e["exchange_src"], "exchange_evidence": e.get("exchange_evidence"),
            "sic": e["sic"], "sic_desc": e["sic_desc"],
            "event_date": t["file_date"], "edgar_acceptance_utc": e["acceptance"], "event_form": e["event_form"],
            "stratum": t["stratum"], "event_type": t["event_type"], "product": t.get("product"), "customer": t.get("customer"),
            "order_value_usd": ov, "first_ever_for_product": t.get("first_ever_for_product"),
            "prior_development_stage_text": t.get("prior_development_stage_text"), "quote": t.get("quote"),
            "quote_check": t["quote_check"], "extract_confidence": t.get("confidence"), "timing_flag": t["timing_flag"],
            "timing_evidence": t.get("timing_evidence"), "source_url": t["url"], "trigger_doc_id": t["doc_id"], "trigger_k": t["k"],
            "source_file_type": t["file_type"], "shell_asof": e["shell_asof"], "shell_src": e["shell_src"],
            "periodic_asof": e["periodic_asof"],
            "rev_fy_asof": rev, "rev_src": rev_src, "rev_fy_period_end": rev_end,
            "cash_asof": cash, "cash_src": cash_src, "ocf_fy_asof": ocf, "runway_months_est": runway,
            "shares_out_asof": g("shares_out"), "public_float_asof": pf,
            "public_float_date": (fi.get("public_float") or {}).get("end") if fi.get("xbrl") else None,
            "order_to_rev": round(ov / rev, 3) if ov and rev else None,
            "order_to_float": round(ov / pf, 4) if ov and pf else None,
            "early_stage_flag": early_flag(rev, admitted, txt),
            "text_fin_status": (txt or {}).get("status") if (admitted and rev_src != "xbrl") else None,
            "prior24m_financing_filings": e["prior24m_financing_filings"],
            "prior24m_unreg_equity_8k": e["prior24m_unreg_equity_8k"],
            "prior24m_listing_notice_8k": e["prior24m_listing_notice_8k"],
            "edgar_history_start": e["first_filing_date"],
            "other_qualifying_events": t["other_qualifying_events"],
            "gates": gates, "admitted_investable": admitted,
        })
        if i % 50 == 0:
            print(i, t["file_date"], e["name_asof"][:40], e["exchange_asof"], e["shell_asof"], flush=True)
    for j, r in enumerate(reg, 1):
        r["case_id"] = f"XC-{j:04d}"
        r["core"] = bool(r["admitted_investable"] and r["early_stage_flag"] and r["stratum"].startswith("C1"))
    summary = {"cases": len(reg), "admitted": sum(r["admitted_investable"] for r in reg), "core": sum(r["core"] for r in reg),
               "by_split": {s: {"cases": sum(r["split"] == s for r in reg), "admitted": sum(r["split"] == s and r["admitted_investable"] for r in reg),
                                "core": sum(r["split"] == s and r["core"] for r in reg)} for s in ("development", "evaluation")},
               "freshness_dropped_issuers": len(dropped), "prexbrl_needed": len(need),
               "pilot_issuers_moved_to_development": [r["pilot_case_id"] for r in reg if r["pilot_case_id"] and r["split"] == "development"],
               "pilot_triggers_changed": [r["pilot_case_id"] for r in reg if r["pilot_trigger_changed"]]}
    print(json.dumps(summary, indent=1))
    json.dump(dropped, open(EXT / "out" / "freshness_dropped_combined.json", "w"), indent=1)
    if not seal:
        (EXT / "out" / "combined_draft.json").write_text(json.dumps({"summary": summary, "cases": reg}, indent=1), encoding="utf-8")
        json.dump(need, open(EXT / "out" / "prexbrl_needed.json", "w"), indent=1)
        return
    assert not need, f"{len(need)} admitted cases still need pre-XBRL text financials"
    sealed = dt.datetime.now(dt.timezone.utc).isoformat()
    hh = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    body = json.dumps({"sealed_at_utc": sealed,
                       "protocol_ext_sha256": hh(EXT / "PROTOCOL-EXT.md"),
                       "ext_amendment1_sha256": hh(EXT / "PROTOCOL-EXT-AMENDMENT-1.md"),
                       "ext_amendment2_sha256": hh(EXT / "PROTOCOL-EXT-AMENDMENT-2.md"),
                       "ext_amendment3_sha256": hh(EXT / "PROTOCOL-EXT-AMENDMENT-3.md"),
                       "extract_prompt_sha256": hh(EXT / "EXTRACT_PROMPT.md"), "timing_prompt_sha256": hh(EXT / "TIMING_PROMPT.md"),
                       "pilot_seal_sha256": hh(PIL / "out" / "SEAL-cohort.json"),
                       "fin_prompt_sha256": hh(EXT / "FIN_PROMPT.md"),
                       "prexbrl_accepted_sha256": hh(EXT / "out" / "prexbrl_accepted.json") if (EXT / "out" / "prexbrl_accepted.json").exists() else None,
                       "summary": summary, "cases": reg}, indent=1)
    (EXT / "out" / "register_combined.json").write_text(body, encoding="utf-8")
    cols = [k for k in reg[0] if k not in ("other_qualifying_events", "gates", "periodic_asof")]
    with open(EXT / "out" / "register_combined.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["n_other_events"], extrasaction="ignore")
        w.writeheader()
        for r in reg:
            w.writerow(dict(r, n_other_events=len(r["other_qualifying_events"])))
    json.dump({"sealed_at_utc": sealed, "register_sha256": hashlib.sha256(body.encode()).hexdigest(), **summary},
              open(EXT / "out" / "SEAL-combined.json", "w"), indent=1)

if __name__ == "__main__":
    main()
