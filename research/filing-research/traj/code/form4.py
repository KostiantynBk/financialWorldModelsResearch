"""Parse cached Form 4 XML (cache only, no requests) -> out/form4.jsonl (one row per transaction, owners anonymised)
and out/local_owner_names.json (case -> owner names; LOCAL ONLY, used by mask.py, never exported)."""
import json, hashlib, re, xml.etree.ElementTree as ET
from common import sc, OUT

def v(node, path):
    x = node.find(path)
    return (x.text or "").strip() if x is not None and x.text else None

def num(s):
    try:
        return float(s.replace(",", "")) if s else None
    except ValueError:
        return None

def main():
    rows = [json.loads(l) for l in open(OUT / "form4_index.jsonl", encoding="utf-8")]
    out = open(OUT / "form4.jsonl", "w", encoding="utf-8"); names = {}; n_tx = n_bad = 0
    for r in rows:
        if r["status"] != "ok":
            continue
        p = sc._key(r["url"])
        if not p.exists():
            n_bad += 1; continue
        try:
            root = ET.fromstring(re.sub(rb"^\s+", b"", p.read_bytes()))
        except ET.ParseError:
            n_bad += 1; continue
        owners = []
        for ro in root.findall("reportingOwner"):
            nm = v(ro, "reportingOwnerId/rptOwnerName"); ocik = v(ro, "reportingOwnerId/rptOwnerCik")
            rel = ro.find("reportingOwnerRelationship")
            flag = lambda t: (v(rel, t) or "").lower() in ("1", "true") if rel is not None else False
            owners.append({"owner_key": hashlib.sha256((ocik or nm or "").encode()).hexdigest()[:12],
                           "director": flag("isDirector"), "officer": flag("isOfficer"), "ten_pct": flag("isTenPercentOwner"),
                           "officer_title": v(rel, "officerTitle") if rel is not None else None})
            if nm:
                names.setdefault(r["case_id"], set()).add(nm)
        for tbl, kind in (("nonDerivativeTable/nonDerivativeTransaction", "nonderivative"), ("derivativeTable/derivativeTransaction", "derivative")):
            for t in root.findall(tbl):
                out.write(json.dumps({"case_id": r["case_id"], "adsh": r["adsh"], "filing_date": r["filing_date"],
                    "rel_trigger_days": r["rel_trigger_days"], "kind": kind, "owners": owners,
                    "tx_date": v(t, "transactionDate/value"), "code": v(t, "transactionCoding/transactionCode"),
                    "shares": num(v(t, "transactionAmounts/transactionShares/value")),
                    "price": num(v(t, "transactionAmounts/transactionPricePerShare/value")),
                    "acq_disp": v(t, "transactionAmounts/transactionAcquiredDisposedCode/value"),
                    "shares_after": num(v(t, "postTransactionAmounts/sharesOwnedFollowingTransaction/value"))}) + "\n")
                n_tx += 1
    json.dump({k: sorted(s) for k, s in names.items()}, open(OUT / "local_owner_names.json", "w"), indent=1)
    print("form4 filings", len(rows), "transactions", n_tx, "unparsed", n_bad, "cases with names", len(names))

if __name__ == "__main__":
    main()
