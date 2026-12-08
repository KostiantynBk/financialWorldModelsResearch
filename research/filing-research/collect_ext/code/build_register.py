"""Stage 3: verify extraction, admit one trigger per issuer, enrich point-in-time, freeze the cohort.

Inputs : out/candidates.jsonl, extract/*.jsonl (LLM reader output)
Outputs: out/extraction_verified.jsonl (every record + quote_check)
         out/register.json / out/register.csv (frozen cohort, no outcomes)
         out/SEAL-cohort.json (sha256 of register before outcome lookup)
"""
import json, re, sys, csv, glob, hashlib, pathlib, collections, datetime as dt, unicodedata
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc
import enrich as en

ROOT = sc.ROOT
PRIMARY = {"first_order_new_product", "design_win", "first_commercial_deployment_or_delivery"}
SECONDARY = {"first_order_new_customer", "first_order_new_market"}
PROD = {"first_production_scale_run"}
LISTED = {"Nasdaq", "NYSE", "NYSE American"}

def norm(s, loose=False):
    s = unicodedata.normalize("NFKC", s or "")
    if loose:
        s = s.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "•": " ", "●": " ", "■": " "}))
        s = re.sub(r"[^\w$%.,;:'\"()/&-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()

def stratum(r):
    et = r["event_type"]
    if et == "first_order_new_product":
        return "C1_first_order_new_product"
    if et == "design_win":
        return "C1_design_win"
    if et == "first_commercial_deployment_or_delivery":
        return "C1_first_commercial_delivery" if (r.get("first_ever_for_product") or r.get("prior_development_stage_text")) else "C2_delivery_existing_or_unclear"
    if et in SECONDARY:
        return "C2_" + et
    if et in PROD:
        return "P_first_production_scale_run"
    return None

def main():
    cands = {}
    for l in open(sc.OUT / "candidates.jsonl", encoding="utf-8"):
        d = json.loads(l)
        for m in d["matches"]:
            cands[(d["doc_id"], m["k"])] = (d, m)
    recs, bad = {}, []
    for f in sorted(glob.glob(str(ROOT / "extract" / "*.jsonl"))):
        for i, l in enumerate(open(f, encoding="utf-8")):
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except Exception as e:
                bad.append((f, i, str(e)))
                continue
            key = (r.get("doc_id"), int(r.get("k", -1)))
            if key in recs:
                bad.append((f, i, "duplicate"))
            recs[key] = r
    missing = [k for k in cands if k not in recs]
    extra = [k for k in recs if k not in cands]
    ver = []
    for key, r in recs.items():
        if key not in cands:
            continue
        d, m = cands[key]
        q = r.get("quote") or ""
        if q and norm(q) in norm(m["text"]):
            qc = "exact"
        elif q and norm(q, True) in norm(m["text"], True):
            qc = "loose"
        else:
            qc = "fail"
        r2 = dict(r, quote_check=qc, cik=d["cik"], company=d["name"], file_date=d["file_date"], url=d["url"],
                  file_type=d["file_type"], adsh=d["doc_id"].split(":")[0], stratum=stratum(r))
        ver.append(r2)
    ver.sort(key=lambda r: (r["cik"], r["file_date"], r["doc_id"], r["k"]))
    with open(sc.OUT / "extraction_verified.jsonl", "w", encoding="utf-8") as f:
        for r in ver:
            f.write(json.dumps(r) + "\n")
    qual = [r for r in ver if r["stratum"] and r.get("status") == "completed" and r.get("filer_is_supplier") is True
            and r["quote_check"] in ("exact", "loose")]
    with open(sc.OUT / "qualifying.jsonl", "w", encoding="utf-8") as f:
        for r in qual:
            f.write(json.dumps(r) + "\n")
    if "--verify-only" in sys.argv:
        print("records", len(recs), "verified", len(ver), "missing", len(missing), "extra", len(extra), "bad", len(bad),
              "quote", collections.Counter(r["quote_check"] for r in ver), "qualifying", len(qual),
              "issuers", len({r["cik"] for r in qual}))
        print("event types", collections.Counter(r["event_type"] for r in ver))
        return
    # Amendment 1 B: freshness labels (text-only, decided before seal)
    fresh = {}
    for f in sorted(glob.glob(str(ROOT / "fresh" / "*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                x = json.loads(l)
                fresh[(x["doc_id"], int(x["k"]))] = x
    nolab = [(r["doc_id"], r["k"]) for r in qual if (r["doc_id"], r["k"]) not in fresh]
    assert not nolab, f"freshness labels missing for {len(nolab)} qualifying records, e.g. {nolab[:3]}"
    for r in qual:
        x = fresh[(r["doc_id"], r["k"])]
        r["event_timing"], r["timing_evidence"] = x["event_timing"], x.get("evidence")
    by = collections.defaultdict(list)
    for r in qual:
        by[r["cik"]].append(r)
    triggers, dropped = [], []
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
            dropped.append({"cik": cik, "company": rs[0]["company"], "records": [{k: r[k] for k in ("doc_id", "k", "file_date", "event_type", "timing_evidence")} for r in rs]})
            continue
        trig = dict(pick, timing_flag=pick["event_timing"],
                    other_qualifying_events=[{k: r[k] for k in ("file_date", "event_type", "product", "doc_id", "event_timing")} for r in rs if r is not pick])
        triggers.append(trig)
    json.dump(dropped, open(sc.OUT / "freshness_dropped.json", "w"), indent=1)
    print("freshness: labels", collections.Counter(r["event_timing"] for r in qual), "issuers dropped (historical only)", len(dropped))
    print("records", len(recs), "verified", len(ver), "missing", len(missing), "extra", len(extra), "bad", len(bad),
          "quote", collections.Counter(r["quote_check"] for r in ver), "qualifying", len(qual), "issuers", len(triggers))
    assert not missing, f"{len(missing)} extractions missing; finish extraction before sealing"
    reg = []
    for i, t in enumerate(sorted(triggers, key=lambda r: (r["file_date"], r["cik"]))):
        e, meta, rows = en.enrich(t["cik"], t["adsh"], t["file_date"])
        fi = en.financials(t["cik"], t["file_date"])
        g = lambda k: (fi.get(k) or {}).get("val") if fi.get("xbrl") else None
        rev, cash, ocf, pf = g("rev_fy"), g("cash"), g("ocf_fy"), g("public_float")
        runway = round(cash / (-ocf) * 12, 1) if cash is not None and ocf is not None and ocf < 0 else None
        ov = t.get("order_value_usd")
        listed = e["exchange_asof"] in LISTED
        gates = {
            "not_shell": {True: False, False: True}.get(e["shell_asof"]),
            "listed_major_us": True if listed else (False if e["exchange_asof"] == "none" else None),
            "operating_sic": (meta.get("sic") or "") not in ("6770", "6221", "6798", "6726"),
        }
        admitted = gates["not_shell"] is not False and gates["listed_major_us"] is True and gates["operating_sic"]
        reg.append({
            "case_id": f"EC-{i+1:03d}", "cik": t["cik"], "name_asof": e["name_asof"], "symbol_asof": e["symbol_asof"],
            "exchange_asof": e["exchange_asof"], "exchange_src": e["exchange_src"], "exchange_evidence": e.get("exchange_evidence"),
            "sic": e["sic"], "sic_desc": e["sic_desc"],
            "event_date": t["file_date"], "edgar_acceptance_utc": e["acceptance"], "event_form": e["event_form"],
            "stratum": t["stratum"], "event_type": t["event_type"], "product": t.get("product"), "customer": t.get("customer"),
            "order_value_usd": ov, "first_ever_for_product": t.get("first_ever_for_product"),
            "prior_development_stage_text": t.get("prior_development_stage_text"), "quote": t.get("quote"),
            "quote_check": t["quote_check"], "extract_confidence": t.get("confidence"), "timing_flag": t["timing_flag"],
            "timing_evidence": t.get("timing_evidence"), "source_url": t["url"],
            "source_file_type": t["file_type"], "shell_asof": e["shell_asof"], "shell_src": e["shell_src"],
            "periodic_asof": e["periodic_asof"],
            "rev_fy_asof": rev, "rev_fy_period_end": (fi.get("rev_fy") or {}).get("end") if fi.get("xbrl") else None,
            "cash_asof": cash, "ocf_fy_asof": ocf, "runway_months_est": runway,
            "shares_out_asof": g("shares_out"), "public_float_asof": pf,
            "public_float_date": (fi.get("public_float") or {}).get("end") if fi.get("xbrl") else None,
            "order_to_rev": round(ov / rev, 3) if ov and rev else None,
            "order_to_float": round(ov / pf, 4) if ov and pf else None,
            "early_stage_flag": (rev is None) or (rev < 50_000_000),
            "prior24m_financing_filings": e["prior24m_financing_filings"],
            "prior24m_unreg_equity_8k": e["prior24m_unreg_equity_8k"],
            "prior24m_listing_notice_8k": e["prior24m_listing_notice_8k"],
            "edgar_history_start": e["first_filing_date"],
            "other_qualifying_events": t["other_qualifying_events"],
            "gates": gates, "admitted_investable": admitted,
        })
        if i % 20 == 0:
            print(i, t["file_date"], e["name_asof"][:40], e["exchange_asof"], e["shell_asof"], flush=True)
    sealed = dt.datetime.now(dt.timezone.utc).isoformat()
    body = json.dumps({"sealed_at_utc": sealed, "protocol_sha256": hashlib.sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest(),
                       "amendment1_sha256": hashlib.sha256((ROOT / "PROTOCOL-AMENDMENT-1.md").read_bytes()).hexdigest(),
                       "amendment2_sha256": hashlib.sha256((ROOT / "PROTOCOL-AMENDMENT-2.md").read_bytes()).hexdigest(),
                       "amendment3_sha256": hashlib.sha256((ROOT / "PROTOCOL-AMENDMENT-3.md").read_bytes()).hexdigest(),
                       "cases": reg}, indent=1)
    (sc.OUT / "register.json").write_text(body, encoding="utf-8")
    cols = [k for k in reg[0] if k not in ("other_qualifying_events", "gates", "periodic_asof")]
    with open(sc.OUT / "register.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["n_other_events"], extrasaction="ignore")
        w.writeheader()
        for r in reg:
            w.writerow(dict(r, n_other_events=len(r["other_qualifying_events"])))
    json.dump({"sealed_at_utc": sealed, "register_sha256": hashlib.sha256(body.encode()).hexdigest(),
               "n_cases": len(reg), "n_admitted_investable": sum(r["admitted_investable"] for r in reg),
               "missing_extractions": len(missing), "bad_lines": bad[:20], "freshness_dropped_issuers": len(dropped)},
              open(sc.OUT / "SEAL-cohort.json", "w"), indent=1)
    print("register", len(reg), "admitted", sum(r["admitted_investable"] for r in reg),
          collections.Counter(r["stratum"] for r in reg))

if __name__ == "__main__":
    main()
