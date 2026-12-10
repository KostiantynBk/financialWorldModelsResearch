"""Stage 2: deterministic prefilter + crop to tight evidence windows for extraction.

Keeps only primary 8-K/8-K/A documents and EX-99.* exhibits (issuer releases/presentations).
Drops a match when its +/-160-char neighbourhood contains definition/consumer/contract boilerplate cues.
Output: out/candidates.jsonl  {"doc_id","cik","name","file_date","file_type","sic","url","headline","matches":[{"k":0,"text":"..."}]}
        out/prefilter_log.json  counts by reason
"""
import json, os, re, sys, collections, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc
from discover import phrase_regex

CROP = 650
BOILER = re.compile(r"\bmeans\b|defined as|we define|\bdefinitions?\b|your first order|on your first|first order of business|"
                    r"free [^.]{0,40} first order|prior to the first shipment|commencing from the placing|"
                    r"subscriber|subscribers may|first order on our|completed their first order|"
                    r"first shipment occurring|upon receiving their first shipment|price of the first order and the repeat order", re.I)
KEEP_FT = re.compile(r"^(8-K(/A)?|EX-99(\.\d+)?|EX-99\.\d+[A-Z]?|EX-99\.0\d)$", re.I)

def main():
    raw = json.load(open(sc.OUT / "efts_hits_raw.json", encoding="utf-8"))
    rx = phrase_regex([p for ps in raw["phrases"].values() for p in ps])
    log = collections.Counter()
    out = []
    for l in open(sc.OUT / "snippets.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["status"] != "ok":
            log["drop:" + d["status"].split(":")[0] + ":" + (d["status"].split(":")[1] if ":" in d["status"] else "")] += 1
            continue
        if not KEEP_FT.match(d["file_type"] or ""):
            log["drop:filetype_" + re.sub(r"\.\d+.*", "", d["file_type"] or "?")] += 1
            continue
        ms, seen = [], set()
        for w in d["windows"]:
            t = w["text"]
            for m in rx.finditer(t):
                a, b = max(0, m.start() - CROP), min(len(t), m.end() + CROP)
                nb = t[max(0, m.start() - 160): m.end() + 160]
                if BOILER.search(nb):
                    log["match_drop:boilerplate"] += 1
                    continue
                key = (w["start"] + a) // 400
                if key in seen:
                    continue
                seen.add(key)
                ms.append({"k": len(ms), "abs_start": w["start"] + a, "text": t[a:b]})
        if not ms:
            log["drop:all_matches_boilerplate"] += 1
            continue
        head = d["windows"][0]["text"][:300] if d["windows"][0]["start"] == 0 else ""
        out.append({"doc_id": d["id"], "cik": d["cik"], "name": d["name"], "file_date": d["file_date"],
                    "file_type": d["file_type"], "sic": d["sic"], "items": d["items"],
                    "url": sc.doc_url(d["cik"], d["adsh"], d["file"]), "doc_sha256": d["doc_sha256"],
                    "headline": head, "matches": ms[:4]})
        log["keep_docs"] += 1
        log["keep_matches"] += len(ms[:4])
    out.sort(key=lambda r: (r["cik"], r["file_date"], r["doc_id"]))
    tmp = sc.OUT / "candidates.jsonl.tmp"  # atomic replace: reader validators read candidates.jsonl concurrently
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, sc.OUT / "candidates.jsonl")
    json.dump(dict(log), open(sc.OUT / "prefilter_log.json", "w"), indent=1)
    print(dict(log), "unique ciks", len({r["cik"] for r in out}))

if __name__ == "__main__":
    main()
