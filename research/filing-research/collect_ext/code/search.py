"""Stage 0 (extension): name-free EDGAR full-text search for the pilot's 28 fixed phrases over new periods.

Phrases are read verbatim from the pilot (../collect/out/efts_hits_raw.json). Form 8-K only (EFTS forms=8-K), as in the pilot.
Output: out/efts_hits_raw.json  {"window": [[start, end], ...], "phrases": {"C": [...], "P": [...]}, "failed": [...],
                                 "per_phrase_totals": {...}, "hits": [{"id": "<adsh>:<file>", "src": {...}, "phrases": [...], "lanes": [...]}]}
Usage: python -X utf8 code/search.py
"""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc

WINDOWS = [("2001-01-01", "2017-12-31"), ("2023-01-01", "2024-12-31")]
CAP = 5000  # per phrase per window; the count probe showed max 534 for any phrase/period, so nothing is truncated


def main():
    pilot = json.load(open(sc.ROOT.parent / "collect" / "out" / "efts_hits_raw.json", encoding="utf-8"))
    phrases = pilot["phrases"]
    hits, failed, totals = {}, [], {}
    for lane, ps in phrases.items():
        for p in ps:
            for a, b in WINDOWS:
                key = f"{p}|{a}|{b}"
                try:
                    hs = sc.efts_all(p, a, b, forms="8-K", cap=CAP)
                except Exception as e:  # noqa: BLE001
                    failed.append({"phrase": p, "window": [a, b], "error": f"{type(e).__name__}:{e}"[:200]})
                    print("FAILED", key, e, flush=True)
                    continue
                totals[key] = len(hs)
                for h in hs:
                    r = hits.setdefault(h["_id"], {"id": h["_id"], "src": h["_source"], "phrases": [], "lanes": []})
                    if p not in r["phrases"]:
                        r["phrases"].append(p)
                    if lane not in r["lanes"]:
                        r["lanes"].append(lane)
                print(key, len(hs), "unique so far", len(hits), flush=True)
    out = {"window": WINDOWS, "phrases": phrases, "failed": failed, "per_phrase_totals": totals,
           "hits": sorted(hits.values(), key=lambda r: r["id"])}
    json.dump(out, open(sc.OUT / "efts_hits_raw.json", "w", encoding="utf-8"))
    print("DONE unique docs", len(hits), "failed", len(failed))


if __name__ == "__main__":
    main()
