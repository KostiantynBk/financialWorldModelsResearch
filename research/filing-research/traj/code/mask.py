"""Deterministic masking (PROTOCOL-TRAJ.md, Masking). Cache only: reads fetched bytes, makes no SEC request.

  python -X utf8 mask.py            # writes out/masked/<case>/<doc>.txt and out/masked_index.jsonl
Run form4.py first (person names from Form 4 owners). Masked text and the local name lists stay local.
"""
import json, re, html, datetime as dt, collections
from common import sc, OUT, register

CAP_8K, CAP_BUS, CAP_MDNA, CAP_Q = 30000, 35000, 45000, 30000
COMMON = set("""american national general international advanced applied digital global united first new pacific atlantic
energy power systems system technologies technology medical solar active micro data network networks communications
universal standard premier capital financial bio health care healthcare life sciences science pharma pharmaceuticals
therapeutics industries industrial resources environmental green clean water air electric electronics electronic
software solutions services service products product security secure smart mobile wireless cellular optical
precision north south east west central western eastern great royal century future intelligent integrated
interactive innovative creative quantum strategic dynamic dynamics alpha beta omega delta sigma gamma vision visual
image imaging sensor sensors home house ocean sun star stars point pointe bay river lake mountain valley
pioneer frontier liberty patriot eagle phoenix titan atlas apex summit vertex nexus core prime true pure natural
organic genetic genomics cell silicon semiconductor devices device instruments instrument motors motor
auto automotive aerospace defense marine materials metals mining minerals gold silver copper oil gas petroleum
transportation logistics media entertainment games gaming sports food foods beverage brands retail stores holdings
group company corporation partners ventures enterprises development research laboratories labs biotech""".split())
UPPER_STOP = set("""USA US UK EU CEO CFO COO CTO FDA SEC LLC INC THE AND NOT ALL FOR NYSE AMEX OTC GAAP EBITDA IPO ISO
FAA DOD DOE NASA NIH EPA FCC USD ITEM PAGE LED LCD GPS RFID DNA RNA PCR MRI CT TV PC IT IR PR AI VP SVP EVP NA NM""".split())
LEGAL = r"(,?\s*(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|plc|lp|l\.p|holdings?|group|s\.a|n\.v|ag)\.?)+$"
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
MON = r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
QW = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}


C1 = {i: bytes([i]).decode("cp1252", "replace") for i in range(0x80, 0xA0)}
EXCH = (r"(?:NASDAQ|Nasdaq|NYSE|AMEX|Amex|OTCBB|OTC\s?BB|OTC|Nasdaq\s+(?:National|Global|Capital|SmallCap)\s+Market|"
        r"NYSE\s+(?:Amex|MKT|American|Arca)|American\s+Stock\s+Exchange|TSX(?:-V)?|TSXV|AIM|LSE|ASX)")


def mon(s):
    return MONTHS[s.lower()[:3]]


def to_text(b, url):
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        t = b.decode("cp1252", "replace")
    if url.lower().endswith((".htm", ".html", ".xml")) or "<html" in t[:5000].lower():
        t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I)
        t = re.sub(r"<(br|/p|/div|/tr|/li|/h\d|/table|p|div|tr)\b[^>]*>", "\n", t, flags=re.I)
        t = re.sub(r"<(/?td|/?th)\b[^>]*>", " ", t, flags=re.I)
        t = re.sub(r"<[^>]+>", "", t)  # amendment 2: inline tags joined without a space ("201<font>7" -> "2017")
        t = html.unescape(t)
    else:
        t = re.sub(r"</?(PAGE|DOCUMENT|TYPE|SEQUENCE|FILENAME|DESCRIPTION|TEXT)[^>]*>", "\n", t, flags=re.I)
    t = t.translate(C1).replace("\xa0", " ").replace("​", "")
    lines =[re.sub(r"[ \t\r\f\v]+", " ", x).strip() for x in t.split("\n")]
    # amendment 2: drop EDGAR document-header lines that carry the file name (e.g. "cytori_exhibit991.htm")
    lines = [x for x in lines if not re.fullmatch(r"[\w\-.]+\.(htm|html|txt|xml|jpg|gif)", x, flags=re.I)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def strip_8k_cover(t):
    head = t[:10000]
    marks = [m.end() for m in re.finditer(r"check the appropriate box below|former name or former address", head, flags=re.I)]
    start = max(marks) if marks else 0
    m = re.search(r"\bItem\s+\d+(\.\d+)?\b", t[start:start + 12000], flags=re.I)
    return t[start + m.start():] if m else t[start:]


def longest_span(t, start_pat, end_pat, cap):
    best = None
    for s in re.finditer(start_pat, t, flags=re.I):
        e = re.search(end_pat, t[s.end():], flags=re.I)
        stop = s.end() + e.start() if e else min(len(t), s.end() + cap)
        if best is None or stop - s.start() > best[1] - best[0]:
            best = (s.start(), stop)
    return t[best[0]:best[1]][:cap + 5000] if best and best[1] - best[0] > 1500 else None


def sections(t, kind):
    sep = r"\s*[.:\-–—]?\s*"
    out = []
    if kind == "annual":
        b = longest_span(t, r"item\s*1" + sep + r"(description\s+of\s+)?business\b",
                         r"item\s*(1\s*a|2)" + sep + r"(risk|description\s+of\s+propert|propert)", CAP_BUS)
        m = longest_span(t, r"item\s*[67]" + sep + r"management'?’?s\s+discussion",
                         r"item\s*(7\s*a|8|7)" + sep + r"(quantitative|financial\s+statements|controls)", CAP_MDNA)
        if b:
            out.append(("BUSINESS", b))
        if m:
            out.append(("MD&A", m))
    else:
        m = longest_span(t, r"item\s*2" + sep + r"management'?’?s\s+discussion", r"item\s*[34]" + sep + r"(quantitative|controls)", CAP_Q)
        if m:
            out.append(("MD&A", m))
    return out


class Masker:
    def __init__(self, case, sub_meta, owner_names, tm_words, sig_persons, seen_tickers=()):
        names = {case["name_asof"], sub_meta.get("name") or ""} | {n["name"] for n in (sub_meta.get("formerNames") or [])}
        variants, self_acr = set(), set()
        for n in names:
            n = re.sub(r"\s+", " ", re.sub(r"/[A-Z]{2,3}/?|\([^)]*\)|,", " ", n or "")).strip()
            if not n:
                continue
            variants.add(n)
            core = re.sub(LEGAL, "", n, flags=re.I).strip(" .,")
            if len(core) >= 3:
                variants.add(core)
            toks = [x for x in re.split(r"[\s\-]+", core) if x]
            if toks and toks[0].isalpha() and len(toks[0]) >= 4 and toks[0].lower() not in COMMON:
                variants.add(toks[0])
            # amendment 3: 3-letter first token of a multi-word name ("Tut Systems" -> "Tut"), capitalised use only
            if len(toks) >= 2 and toks[0].isalpha() and len(toks[0]) == 3 and toks[0].lower() not in COMMON:
                variants.add(toks[0].title())
            # amendment 2: short all-caps first token ("GSE Systems") and initials of a multi-word name ("OPT")
            if toks and toks[0].isalpha() and toks[0].isupper() and len(toks[0]) == 3 and toks[0] not in UPPER_STOP:
                self_acr.add(toks[0])
            words_ = [x for x in toks if x[:1].isalpha()]
            if len(words_) >= 2:
                acr = "".join(x[0] for x in words_).upper()
                if len(acr) >= 3 and acr not in UPPER_STOP:
                    self_acr.add(acr)
            if len(toks) >= 2:
                variants.add(" ".join(toks[:2]))
        self.multi = sorted([v for v in variants if " " in v], key=len, reverse=True)
        self.single = sorted([v for v in variants if " " not in v and len(v) >= 3], key=len, reverse=True)
        tick = {t for t in (sub_meta.get("tickers") or []) if t}
        tick |= {s for s in re.split(r"[,\s]+", case.get("symbol_asof") or "") if s}
        tick |= {s for s in seen_tickers if s}
        self.tickers = sorted(tick, key=len, reverse=True)
        self.acr = sorted(self_acr - set(self.tickers), key=len, reverse=True)
        prod = set()
        for field in ("product", "customer"):
            raw = (case.get(field) or "").strip()
            if not raw or raw.lower() in ("none", "unnamed", "undisclosed", "not named", "n/a"):
                continue
            v = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", raw)).strip()
            if 1 <= len(v.split()) <= 6:
                prod.add((field, v))
            for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-.]+", raw):
                tok = tok.strip(".")
                if re.search(r"[a-z][A-Z]|\d", tok) or (tok.isupper() and len(tok) >= 3 and tok not in UPPER_STOP):
                    prod.add((field, tok))
                elif field == "customer" and tok[:1].isupper() and len(tok) >= 4 and tok.lower() not in COMMON:
                    prod.add((field, tok))
        self.prod = sorted(prod, key=lambda x: len(x[1]), reverse=True)
        self.tm = sorted(tm_words, key=len, reverse=True)
        persons = set(sig_persons)
        for raw in owner_names:
            tk = [x for x in re.split(r"\s+", raw.replace(",", " ")) if x]
            if len(tk) >= 2 and all(re.match(r"^[A-Za-z.'\-]+$", x) for x in tk[:3]):
                last, first = tk[0], tk[1]
                persons.add(f"{first} {last}")
                if len(tk) >= 3:
                    persons.add(f"{first} {tk[2]} {last}")
                    persons.add(f"{first} {tk[2][0]}. {last}")
        self.persons = sorted({p for p in persons if len(p) >= 5}, key=len, reverse=True)
        self.surnames = sorted({p.split()[-1] for p in self.persons if len(p.split()[-1]) >= 3}, key=len, reverse=True)
        self.counts = collections.Counter()

    def sub(self, pat, rep, t, key, flags=0):
        t2, n = re.subn(pat, rep, t, flags=flags)
        self.counts[key] += n
        return t2

    def apply(self, t, filed):
        t = self.sub(r"(https?://|www\.)\S+", " ", t, "url", re.I)
        t = self.sub(r"[\w.\-+]+@[\w\-]+\.[\w.\-]+", " ", t, "email")
        t = self.sub(r"\b[\w\-]+\.(com|net|org|biz|io|us|info)\b", " ", t, "domain", re.I)
        t = self.sub(r"(\+?1[\s.\-]?)?\(?\b\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}\b", " ", t, "phone")
        t = self.sub(r"\b0\d{2}-\d{4,6}\b", "[FILE-NO]", t, "fileno")
        t = self.sub(r"\b\d{2}-\d{7}\b", "[EIN]", t, "ein")
        t = self.sub(r"\b[A-Z]{2}\s+\d{5}(-\d{4})?\b", "[ADDRESS]", t, "zip")
        # amendment 3 (hygiene): street addresses and social-media handles
        t = self.sub(r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?(?:[A-Z0-9][A-Za-z0-9'\-]*\s+){1,4}(?:Street|St\.|Avenue|Ave\.?|Road|Rd\.?|Drive|Dr\.|Boulevard|Blvd\.?|"
                     r"Parkway|Pkwy\.?|Way|Lane|Ln\.|Court|Ct\.|Place|Pl\.|Circle|Highway|Hwy\.?|Plaza|Square|Terrace|Trail)\b", "[ADDRESS]", t, "street")
        t = self.sub(r"(?<![\w.])@[A-Za-z_][A-Za-z0-9_]{2,}", " ", t, "handle")
        for p in self.persons:
            t = self.sub(r"(?<![\w])" + re.escape(p).replace(r"\ ", r"\s+") + r"(?![\w])", "[PERSON]", t, "person", re.I)
        for s in self.surnames:
            t = self.sub(r"\b(Mr|Ms|Mrs|Dr|Messrs)\.?\s+" + re.escape(s) + r"\b", "[PERSON]", t, "person")
            if len(s) >= 4 and s.lower() not in COMMON:  # amendment 2: standalone surname of a known person ("Kirby added")
                t = self.sub(r"(?<![\w\[])" + re.escape(s) + r"(?:['’]s)?(?![\w\]])", "[PERSON]", t, "person")
        t = self.sub(r"\b(Mr|Ms|Mrs|Dr)\.\s+[A-Z][a-zA-Z'\-]{2,}", "[PERSON]", t, "person")  # amendment 2: any honorific + surname
        for v in self.multi:
            t = self.sub(r"(?<![\w])" + re.escape(v).replace(r"\ ", r"[\s\-]+") + r"(?:['’]s)?(?![\w])", "[COMPANY]", t, "company", re.I)
        for v in self.single:
            pat = r"(?<![\w])" + re.escape(v) + r"(?:['’]s)?(?![\w])"
            # amendment 3: stems of >= 5 letters in any case ("inspiremd", "inTEST"); shorter ones only when capitalised
            t = self.sub(pat, lambda m: "[COMPANY]" if (len(v) >= 5 or m.group(0)[0].isupper()) else m.group(0), t, "company", re.I)
        for k in self.tickers:
            t = self.sub(r"((?:Nasdaq|NASDAQ|NYSE|AMEX|OTCBB|OTC|ticker|symbol|Symbol)[^A-Za-z0-9\[]{1,25})" + re.escape(k) + r"\b",
                         r"\1[TICKER]", t, "ticker")
            if len(k) >= 3 and k not in UPPER_STOP:
                # amendment 2: also suffixed variants (delinquency/class suffix, e.g. "TRKNE")
                t = self.sub(r"(?<![\w\[])" + re.escape(k) + r"[A-Z]?(?![\w\]])", "[TICKER]", t, "ticker")
        for a in self.acr:  # amendment 2: company initials / short all-caps name ("OPT", "GSE")
            t = self.sub(r"(?<![\w\[])" + re.escape(a) + r"[A-Z]?(?:['’]s)?(?![\w\]])", "[COMPANY]", t, "company")
        t = self.sub(r"((?:ticker|trading)\s+symbol\W{1,6})([A-Z]{1,6})\b", r"\1[TICKER]", t, "ticker", re.I)
        t = self.sub(r"(" + EXCH + r"[A-Za-z ]{0,20}?\s*[:\-]\s*)([A-Z][A-Z.\-]{0,6})(?![a-z])", r"\1[TICKER]", t, "ticker")
        for field, v in self.prod:
            tok ="[PRODUCT]" if field == "product" else "[CUSTOMER]"
            t = self.sub(r"(?<![\w\[])" + re.escape(v).replace(r"\ ", r"\s+") + r"(?![\w\]])", tok, t, field, re.I if " " in v else 0)
        t = self.sub(r"\b((?:[A-Z][\w\-.]*\s){0,2}[A-Z][\w\-.]*)\s?(?:™|®|℠|\((?:TM|R|SM|tm|r)\))", "[PRODUCT]", t, "tm")
        for w in self.tm:
            t = self.sub(r"(?<![\w\[])" + re.escape(w) + r"(?![\w\]])", "[PRODUCT]", t, "tm_repeat")
        return self.dates(t, filed)

    def dates(self, t, filed):
        F = dt.date.fromisoformat(filed)

        # amendment 2: offsets beyond 3 years become coarse past/future tokens, so known anchors (e.g. "Act of 1995")
        # cannot be used to recover the calendar year by arithmetic.
        def far(n, lim):
            return abs(n) > lim

        def dd(y, m, d):
            try:
                n = (dt.date(y, m, d) - F).days
                return ("[DATE-PAST]" if n < 0 else "[DATE-FUTURE]") if far(n, 1095) else f"[D{n:+d}]"
            except ValueError:
                return mm(y, m)

        def mm(y, m):
            n = (y * 12 + m) - (F.year * 12 + F.month)
            return ("[MONTH-PAST]" if n < 0 else "[MONTH-FUTURE]") if far(n, 36) else f"[M{n:+d}]"

        def ys(n, fmt):
            return ("[YEAR-PAST]" if n < 0 else "[YEAR-FUTURE]") if far(n, 3) else fmt.format(n)

        def yy(s):
            y = int(s)
            return (y + (2000 if y < 50 else 1900)) if y < 100 else y

        t = self.sub(r"\b" + MON + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{2})\b",
                     lambda m: dd(int(m.group(3)), mon(m.group(1)), int(m.group(2))), t, "date", re.I)
        t = self.sub(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)?\d{2})\b",
                     lambda m: dd(yy(m.group(3)), int(m.group(1)), int(m.group(2))) if 1 <= int(m.group(1)) <= 12 else m.group(0), t, "date")
        t = self.sub(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b", lambda m: dd(int(m.group(1)), int(m.group(2)), int(m.group(3))), t, "date")
        t = self.sub(r"\b" + MON + r"\.?,?\s+((?:19|20)\d{2})\b", lambda m: mm(int(m.group(2)), mon(m.group(1))), t, "month", re.I)
        t = self.sub(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:fiscal\s+)?quarter\s+(?:of\s+)?(?:fiscal\s+|calendar\s+)?(?:year\s+)?((?:19|20)\d{2})\b",
                     lambda m: ys(int(m.group(2)) - F.year, "[Q" + str(QW[m.group(1).lower()]) + " Y{:+d}]"), t, "quarter", re.I)
        t = self.sub(r"\bQ([1-4])\s*['’]?\s*((?:19|20)?\d{2})\b", lambda m: ys(yy(m.group(2)) - F.year, "[Q" + m.group(1) + " Y{:+d}]"), t, "quarter")
        t = self.sub(r"\b(fiscal\s+(?:year\s+)?|FY\s?)['’]?((?:19|20)?\d{2})\b", lambda m: ys(yy(m.group(2)) - F.year, "[FY{:+d}]"), t, "fiscal", re.I)
        t = self.sub(r"(?<![\d$.,\[])\b((?:19[5-9]|20[0-4])\d)\b(?![\d,.%]\d)", lambda m: ys(int(m.group(1)) - F.year, "[Y{:+d}]"), t, "year")
        # amendment 2: weekday and/or month-day without a year ("Monday May 19", "on May 19")
        t = self.sub(r"\b(?:(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+)?" + MON + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?\b(?!\s*,?\s*(?:19|20)\d{2})",
                     "[DATE]", t, "date_noyear")
        city = r"(?m)^\s*([A-Z][A-Za-z.'\-]+(?:[ \n][A-Z][A-Za-z.'\-]+){0,3}),\s*([A-Z][A-Za-z.]{1,15})\.?,?\s*"
        t = self.sub(city + r"(?=[-–—]{0,2}\s*\[D[+\-]\d+\])", "[LOCATION], ", t, "location")
        t = self.sub(city + r"(?=[-–—(]{1,3}\s*\(?\s*(?:BUSINESS\s+WIRE|Business\s+Wire|PR\s?Newswire|PRNewswire|GLOBE\s+NEWSWIRE|"
                     r"Globe\s+Newswire|MARKET\s+WIRE|Marketwire|ACCESSWIRE))", "[LOCATION], ", t, "location")
        return t


def safe(doc_id):
    return re.sub(r"[^A-Za-z0-9._-]", "_", doc_id)


def main():
    sample = {c["case_id"]: c for c in json.load(open(OUT / "pilot_sample.json"))["cases"]}
    reg = {c["case_id"]: c for c in register() if c["case_id"] in sample}
    docs = [json.loads(l) for l in open(OUT / "docs_index.jsonl", encoding="utf-8")]
    owners = json.load(open(OUT / "local_owner_names.json")) if (OUT / "local_owner_names.json").exists() else {}
    by_case = collections.defaultdict(list)
    for d in docs:
        if d.get("status") == "ok":
            by_case[d["case_id"]].append(d)
    idx = open(OUT / "masked_index.jsonl", "w", encoding="utf-8")
    for cid, ds in by_case.items():
        case = reg[cid]
        sub = json.loads(sc._key(f"https://data.sec.gov/submissions/CIK{int(case['cik']):010d}.json").read_bytes())
        raw, tm, sig, seen_tickers = {}, set(), set(), set()
        for d in ds:
            t = to_text(sc._key(d["url"]).read_bytes(), d["url"])
            raw[d["doc_id"]] = t
            for m in re.finditer(r"\b((?:[A-Z][\w\-.]*\s){0,2}[A-Z][\w\-.]*)\s?(?:™|®|℠|\((?:TM|R|SM)\))", t):
                w = m.group(1).strip()
                if len(w) >= 4 and w.lower() not in COMMON:
                    tm.add(w)
            for m in re.finditer(r"(" + EXCH + r"[A-Za-z ]{0,20}?\s*[:\-]\s*)([A-Z][A-Z.\-]{1,6})(?![a-z])", t):
                if m.group(2) not in UPPER_STOP:
                    seen_tickers.add(m.group(2).rstrip(".-"))
            for m in re.finditer(r"/s/\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){1,3})", t):
                sig.add(m.group(1).strip())
            for m in re.finditer(r"([A-Z][a-z]+(?:\s+[A-Z]\.)?\s+[A-Z][a-zA-Z'\-]{2,}),\s+(?:the\s+)?(?:[A-Z][a-z]+'s\s+|our\s+)?"
                                 r"(?:President|Chief|CEO|CFO|COO|Chairman|Vice President|Founder|General Counsel)", t):
                sig.add(m.group(1))
            for m in re.finditer(r"(?:said|according to)\s+([A-Z][a-z]+(?:\s+[A-Z]\.)?\s+[A-Z][a-zA-Z'\-]{2,})", t):
                sig.add(m.group(1))
        mk = Masker(case, sub, owners.get(cid, []), tm, sig, seen_tickers)
        (OUT / "masked" / cid).mkdir(parents=True, exist_ok=True)
        for d in ds:
            t = raw[d["doc_id"]]
            if d["kind"] == "8k":
                parts = [("TEXT", strip_8k_cover(t) if (d.get("file_type") or "").startswith("8-K") else t)]
            else:
                parts = sections(t, d["kind"]) or [("FALLBACK", t[:40000])]
            before = collections.Counter(mk.counts)
            out, trunc = [], False
            for name, txt in parts:
                m = mk.apply(txt, d["filing_date"])
                cap = CAP_8K if d["kind"] == "8k" else (CAP_BUS if name == "BUSINESS" else (CAP_Q if d["kind"] == "quarterly" else CAP_MDNA))
                trunc = trunc or len(m) > cap
                out.append(("" if d["kind"] == "8k" else f"[{name}]\n") + m[:cap])
            text = "\n\n".join(out)
            p = OUT / "masked" / cid / (safe(d["doc_id"]) + ".txt")
            p.write_text(text, encoding="utf-8")
            idx.write(json.dumps({"doc_id": d["doc_id"], "case_id": cid, "adsh": d["adsh"], "kind": d["kind"], "file_type": d.get("file_type"),
                                  "form": d["form"], "items": d["items"], "filing_date": d["filing_date"],
                                  "rel_trigger_days": d["rel_trigger_days"], "path": str(p.relative_to(OUT)).replace("\\", "/"),
                                  "chars_raw": len(t), "chars_masked": len(text), "truncated": trunc,
                                  "sections": [n for n, _ in parts], "mask_counts": dict(mk.counts - before)}) + "\n")
        print(cid, len(ds), "docs", dict(mk.counts), flush=True)
    print("mask exit ok")


if __name__ == "__main__":
    main()
