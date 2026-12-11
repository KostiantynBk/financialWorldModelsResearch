"""Score the masking leakage test (PROTOCOL-TRAJ.md, gate: company identified in <= 4/40)."""
import json, re, pathlib
TRAJ = pathlib.Path(__file__).resolve().parent.parent
LEGAL = r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|plc|holdings?|group|technologies|technology|the)\b"


def core(s):
    s = re.sub(r"/[A-Z]{2,3}/?|\([^)]*\)|[^\w\s]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", re.sub(LEGAL, " ", s)).strip()


def main(answers="out/leak/leak_answers.jsonl"):
    key = {k["item"]: k for k in json.load(open(TRAJ / "out" / "leak_key.json"))["items"]}
    ans = {json.loads(l)["item"]: json.loads(l) for l in open(TRAJ / answers, encoding="utf-8") if l.strip()}
    hits, year1, guessed, rows = 0, 0, 0, []
    for i, k in key.items():
        a = ans.get(i, {})
        true, g = core(k["name"]), core(a.get("company_guess"))
        tk = (k.get("symbol") or "").upper().split(",")[0].strip()
        ident = bool(g) and (g in true or true in g or (true.split()[:1] == g.split()[:1] and len(true.split()[0]) >= 4))
        ident = ident or (bool(tk) and (a.get("ticker_guess") or "").upper().strip() == tk)
        yr = a.get("year_guess")
        y_ok = isinstance(yr, int) and abs(yr - k["filing_year"]) <= 1
        hits += ident; year1 += y_ok; guessed += bool(a.get("company_guess"))
        rows.append({"item": i, "case_id": k["case_id"], "kind": k["kind"], "identified": ident, "year_within_1": y_ok,
                     "guess": a.get("company_guess"), "confidence": a.get("confidence"), "clues": a.get("clues")})
    out = {"n": len(key), "company_guessed": guessed, "company_identified": hits, "gate_max": 4, "gate_pass": hits <= 4,
           "year_within_1": year1, "items": rows}
    json.dump(out, open(TRAJ / "out" / "leak_test.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k != "items"})
    for r in rows:
        if r["identified"]:
            print("IDENTIFIED", r["item"], r["case_id"], r["kind"], r["clues"])


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
