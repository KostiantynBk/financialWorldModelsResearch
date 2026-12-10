"""Validate pre-XBRL text financials for one pack (FIN_PROMPT.md): python -I code/validate_fin.py TAGi

A value is accepted only if its quote is verbatim in that case's windows (fin/windows.jsonl) AND the quote contains a
printed number that equals the value / multiplier. A multiplier other than 1 needs a verbatim units statement.
Importable: check(rec, windows) -> list of error strings.
"""
import json, re, sys, glob, unicodedata, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
FIN = ROOT / "fin"
KEYS = ["doc_id", "rev_status", "revenue_usd", "rev_period_months", "rev_period_end", "rev_quote", "cash_usd", "cash_date",
        "cash_quote", "multiplier", "units_quote", "confidence", "note"]
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NUMRX = re.compile(r"\d[\d,]*(?:\.\d+)?")


def norm(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = s.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
    s = re.sub(r"[^\w$%.,;:'\"()/&-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def nums(q):
    out = []
    for m in NUMRX.findall(q or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def in_windows(q, wins):
    nq = norm(q)
    return bool(nq) and any(nq in norm(w) for w in wins)


def value_ok(val, q, mult):
    return any(abs(n * mult - val) <= max(0.5, 1e-9 * abs(val)) for n in nums(q))


def check(x, wins):
    e = []
    if list(x.keys()) != KEYS:
        return [f"keys {list(x.keys())}"]
    st, mult = x["rev_status"], x["multiplier"]
    if st not in ("reported", "zero_or_none", "not_found"):
        e.append(f"rev_status {st}")
    if mult not in (1, 1000, 1000000):
        e.append(f"multiplier {mult}")
        mult = 1
    if x["confidence"] not in ("high", "medium", "low"):
        e.append(f"confidence {x['confidence']}")
    for k in ("rev_period_end", "cash_date"):
        if x[k] is not None and not (isinstance(x[k], str) and DATE.match(x[k])):
            e.append(f"{k} format {x[k]!r}")
    if x["rev_period_months"] not in (None, 3, 6, 9, 12):
        e.append(f"rev_period_months {x['rev_period_months']}")
    rv, rq = x["revenue_usd"], x["rev_quote"]
    if st == "reported":
        if not isinstance(rv, (int, float)) or rv <= 0:
            e.append(f"revenue_usd {rv!r} for reported")
        elif not rq or not in_windows(rq, wins):
            e.append(f"REV-QUOTE-MISS {str(rq)[:80]!r}")
        elif not value_ok(rv, rq, mult):
            e.append(f"REV-NUMBER-MISS {rv} not in quote x{mult}: {rq[:80]!r}")
    elif st == "zero_or_none":
        if rv != 0:
            e.append(f"revenue_usd must be 0 for zero_or_none, got {rv!r}")
        if not rq or not in_windows(rq, wins):
            e.append(f"REV-QUOTE-MISS {str(rq)[:80]!r}")
    elif st == "not_found":
        if rv is not None or rq is not None:
            e.append("not_found needs revenue_usd null and rev_quote null")
    cv, cq = x["cash_usd"], x["cash_quote"]
    if cv is not None:
        if not isinstance(cv, (int, float)) or cv < 0:
            e.append(f"cash_usd {cv!r}")
        elif not cq or not in_windows(cq, wins):
            e.append(f"CASH-QUOTE-MISS {str(cq)[:80]!r}")
        elif not value_ok(cv, cq, mult):
            e.append(f"CASH-NUMBER-MISS {cv} not in quote x{mult}: {cq[:80]!r}")
    elif cq is not None:
        e.append("cash_quote without cash_usd")
    if mult != 1:
        uq = x["units_quote"] or ""
        word = "thousand" if mult == 1000 else "million"
        # older filers' convention: "(add 000)" = thousands, "(add 000,000)" = millions
        add = re.search(r"add\s+000(,000)?\b", uq.lower())
        add_ok = bool(add) and (mult == 1000000) == bool(add.group(1))
        if (word not in uq.lower() and not add_ok) or not in_windows(uq, wins):
            e.append(f"UNITS-MISS x{mult} {uq[:60]!r}")
    return e


def load_windows():
    out = {}
    for l in open(FIN / "windows.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            out[r["doc_id"]] = r
    return out


def main():
    P = sys.argv[1]
    W = load_windows()
    want = []
    for l in open(FIN / f"pack_{P}.txt", encoding="utf-8"):
        if l.startswith("=== CASE "):
            want.append(l[len("=== CASE "):].split(" | ")[0].strip())
    got, errs = {}, []
    for f in sorted(glob.glob(str(FIN / f"{P}_part*.jsonl"))):
        for i, l in enumerate(open(f, encoding="utf-8")):
            if not l.strip():
                continue
            try:
                x = json.loads(l)
            except Exception as ex:
                errs.append(f"{f}:{i} JSON {ex}"); continue
            d = x.get("doc_id")
            if d not in want:
                errs.append(f"{f}:{i} not in pack {d}"); continue
            if d in got:
                errs.append(f"{f}:{i} duplicate {d}")
            got[d] = x
            errs += [f"{pathlib.Path(f).name}:{i} {d} {m}" for m in check(x, [w["text"] for w in W[d]["windows"]])]
    missing = [d for d in want if d not in got]
    print(f"pack {P}: expected {len(want)} labelled {len(got)} missing {len(missing)} errors {len(errs)}")
    for m in errs[:30]:
        print(" ", m)
    if missing:
        print("  first missing:", missing[:8])
        if "--missing" in sys.argv:
            pos = {}
            for n, l in enumerate(open(FIN / f"pack_{P}.txt", encoding="utf-8"), 1):
                if l.startswith("=== CASE "):
                    pos[l[len("=== CASE "):].split(" | ")[0].strip()] = (n, l.rstrip())
            print("  ALL MISSING (pack line: CASE header):")
            for d in missing:
                n, h = pos[d]
                print(f"  line {n}: {h}")


if __name__ == "__main__":
    main()
