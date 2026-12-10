"""Pre-XBRL text financials, step 1: fetch the latest periodic report filed on/before the event and cut windows.

PROTOCOL-EXT.md "Pre-XBRL financial context": for admitted cases without an as-filed XBRL revenue, use the latest annual
report (10-K, 10-K405, 10-KSB, 10-KT, 20-F, 40-F) filed on/before the event date (<= 550 days old); else the latest
quarterly report (10-Q, 10-QSB) filed on/before the event (<= 200 days old). Windows around the statement of
operations, balance sheet and selected financial data go to a text-only reader (FIN_PROMPT.md).

  SEC_UA_DECLARED=... python -X utf8 code/fin_pack.py TAG [needed.json] [cases_per_pack]
    -> fin/pack_TAG<i>.txt (reader input), fin/windows.jsonl (validator copy), fin/nodoc.json (no usable report)
Only cases not already in fin/windows.jsonl or fin/nodoc.json are packed. No outcome or price is read here.
"""
import json, re, sys, html, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc
import filings as fl

EXT = sc.ROOT
FIN = EXT / "fin"
ANNUAL = re.compile(r"^(10-K|10-K405|10-KSB|10-KT|10-KT405|10-KSB40|20-F|40-F)$")
QUARTER = re.compile(r"^(10-Q|10-QSB|10-QT)$")
canon = lambda f: re.sub(r"^10(K|Q)", r"10-\1", f or "")  # ext amendment 3: EDGAR lists 10KSB/10QSB/10KSB40 without hyphen
NUM = re.compile(r"\(?\$?\s?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?|\b\d{4,}\b")
OPS = re.compile(r"statements?\s+of\s+(consolidated\s+)?(operations|income|earnings|loss|comprehensive\s+(loss|income)|operations\s+and\s+comprehensive)", re.I)
BS = re.compile(r"balance\s+sheets?|statements?\s+of\s+financial\s+(position|condition)", re.I)
SEL = re.compile(r"selected\s+(consolidated\s+)?financial\s+data|summary\s+(consolidated\s+)?financial\s+(data|information)", re.I)
CASH = re.compile(r"cash\s+(and|&)\s+(cash\s+)?equivalents|^\s*cash\b", re.I | re.M)
NEED = {"ops": re.compile(r"revenue|sales", re.I), "bs": CASH, "sel": re.compile(r"revenue|sales", re.I)}
MAX_WIN_LINES, MAX_WIN_CHARS = 55, 4200


def days(a, b):
    import datetime as dt
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days


def pick_report(rows, event_date):
    ann = [r for r in rows if r["filingDate"] and r["filingDate"] <= event_date and ANNUAL.match(canon(r["form"]))]
    if ann and days(ann[-1]["filingDate"], event_date) <= 550:
        return ann[-1]
    q = [r for r in rows if r["filingDate"] and r["filingDate"] <= event_date and QUARTER.match(canon(r["form"]))]
    if q and days(q[-1]["filingDate"], event_date) <= 200:
        return q[-1]
    return None


def _row(inner: str) -> str:
    """One HTML table row -> one text line, cells joined by ' | ' ("$" and ")" cells merged into neighbours)."""
    out = []
    for c in re.split(r"(?i)</t[dh]>", inner):
        c = html.unescape(re.sub(r"<[^>]+>", " ", c)).replace("\xa0", " ")
        c = re.sub(r"\s+", " ", c).strip()
        if c:
            out.append(c)
    r = " | ".join(out)
    r = r.replace("$ | ", "$").replace(" | )", ")").replace(" | %", "%")
    return "\n" + r + "\n"


def to_lines(raw: bytes) -> list[str]:
    try:
        t = raw.decode("utf-8")
    except UnicodeDecodeError:  # pre-2010 filings are often Windows-1252 (em-dash 0x97 = "no amount")
        t = raw.decode("cp1252", "replace")
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I)
    t = re.sub(r"(?is)<tr[^>]*>(.*?)</tr>", lambda m: _row(m.group(1)), t)
    t = re.sub(r"(?i)<br\s*/?>|</(p|div|h\d|li|table)>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ").replace("\r", "")
    out = []
    for ln in t.split("\n"):
        ln = re.sub(r"[ \t]{2,}", "  ", ln).strip()
        if ln:
            out.append(ln)
    return out


def windows(lines):
    """Heading lines only: the caption starts within the first 30 characters of a line of <= 100 characters
    that does not start lower-case."""
    found = {"ops": [], "bs": [], "sel": []}
    caps = {"ops": 2, "bs": 1, "sel": 1}
    for i, ln in enumerate(lines):
        if len(ln) > 100 or ln[0].islower():  # prose continuation lines start lower-case
            continue
        for kind, rx in (("ops", OPS), ("bs", BS), ("sel", SEL)):
            m = rx.search(ln)
            if len(found[kind]) >= caps[kind] or not m or m.start() > 30:
                continue
            body, n = [], 0
            for x in lines[max(0, i - 2): i + MAX_WIN_LINES]:
                if n + len(x) > MAX_WIN_CHARS:
                    break
                body.append(x)
                n += len(x) + 1
            txt = "\n".join(body)
            if len(NUM.findall(txt[:2500])) >= 8 and NEED[kind].search(txt):
                if not any(abs(i - j) < 20 for j, _ in found[kind]):
                    found[kind].append((i, txt))
    return [(k, t) for k in ("sel", "ops", "bs") for _, t in found[k]]


def fetch_windows(cik, rep):
    adsh = rep["accessionNumber"]
    tried, urls = [], []
    if rep.get("primaryDocument"):
        urls.append(sc.doc_url(cik, adsh, rep["primaryDocument"]))
    urls.append(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{adsh}.txt")
    for u in urls:
        try:
            raw = sc.get(u)
        except (sc.Refused, sc.urllib.error.HTTPError) as e:
            tried.append(f"{u} -> {e}"[:200])
            continue
        w = windows(to_lines(raw))
        tried.append(f"{u} -> {len(w)} windows")
        if any(k in ("ops", "sel") for k, _ in w):
            return u, w, tried
    return None, [], tried


def main():
    tag = sys.argv[1]
    needed_p = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else EXT / "out" / "prexbrl_needed.json"
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    FIN.mkdir(exist_ok=True)
    wpath, npath = FIN / "windows.jsonl", FIN / "nodoc.json"
    done = set()
    if wpath.exists():
        done |= {json.loads(l)["doc_id"] for l in open(wpath, encoding="utf-8") if l.strip()}
    nodoc = json.load(open(npath, encoding="utf-8")) if npath.exists() else []
    done |= {x["doc_id"] for x in nodoc}
    todo = [c for c in json.load(open(needed_p, encoding="utf-8")) if c["doc_id"] not in done]
    blocks = []
    for c in todo:
        meta, rows = fl.load(c["cik"])
        rep = pick_report(rows, c["event_date"])
        if rep is None:
            nodoc.append(dict(c, reason="no annual report <=550d or quarterly <=200d on/before event"))
            continue
        url, w, tried = fetch_windows(c["cik"], rep)
        if not w:
            nodoc.append(dict(c, reason="no statement windows", form=rep["form"], filed=rep["filingDate"], tried=tried))
            continue
        rec = {"doc_id": c["doc_id"], "cik": c["cik"], "name": c["name"], "event_date": c["event_date"], "form": rep["form"],
               "filed": rep["filingDate"], "report_date": rep.get("reportDate"), "url": url,
               "windows": [{"w": i, "kind": k, "text": t} for i, (k, t) in enumerate(w)]}
        with open(wpath, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        blocks.append(rec)
        print(c["event_date"], rep["form"], rep["filingDate"], len(w), c["name"][:40], flush=True)
    json.dump(nodoc, open(npath, "w", encoding="utf-8"), indent=1)
    for p in range(0, len(blocks), per):
        name = FIN / f"pack_{tag}{p // per + 1}.txt"
        assert not name.exists(), f"{name} exists"
        with open(name, "w", encoding="utf-8") as f:
            for r in blocks[p:p + per]:
                f.write(f"=== CASE {r['doc_id']} | {r['name']} | event date: {r['event_date']} | source: {r['form']} filed {r['filed']}"
                        f" | period of report: {r['report_date']}\n")
                for w in r["windows"]:
                    f.write(f"--- window w={w['w']} kind={w['kind']}\n{w['text']}\n")
                f.write("\n")
        print("wrote", name, min(per, len(blocks) - p), "cases")
    print("packed", len(blocks), "no-doc total", len(nodoc))


if __name__ == "__main__":
    main()
