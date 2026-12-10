"""Point-in-time enrichment for one event: clock, as-filed listing, shell flag, financial context, financing history.

All facts use filings with filingDate <= event filing date (as-filed values; no later restatements).
"""
import re, sys, json, html, pathlib, datetime as dt
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sec_client as sc
import filings as fl

EXCH = [("NYSE American", r"NYSE\s*American|NYSE\s*MKT|NYSE\s*Amex|American Stock Exchange|\bAMEX\b"),
        ("NYSE", r"New York Stock Exchange|\bNYSE\b(?!\s*(American|MKT|Amex|Arca))"),
        ("Nasdaq", r"NASDAQ|Nasdaq")]
# ext amendment 3: EDGAR's submissions data lists older small-business forms without the hyphen (10KSB, 10QSB, 10KSB40,
# 10KT405); canon_form() restores it so they count as periodic reports. Small-business / short-form registration
# statements of the period (SB-2, S-2, SB-1) count as financing filings.
PERIODIC = re.compile(r"^(10-K|10-Q|10-KT|10-QT|10-K405|10-KT405|10-KSB|10-KSB40|10-QSB|20-F|40-F)$")
ANNUAL = ("10-K", "10-K405", "10-KSB", "10-KSB40", "10-KT", "10-KT405", "20-F", "40-F")
FIN_FORMS = re.compile(r"^(S-1|S-3|F-1|F-3|424B\d|S-1/A|S-3/A|S-3ASR|F-3/A|F-1/A|SB-2|SB-2/A|S-2|S-2/A|SB-1|SB-1/A)$")


def canon_form(f):
    return re.sub(r"^10(K|Q)", r"10-\1", f or "")


def is_periodic(r):
    return bool(PERIODIC.match(canon_form(r["form"])))


def is_annual(r):
    return canon_form(r["form"]) in ANNUAL


def fetch_doc(cik, r, n=None):
    """ext amendment 3: the listed primary document, else (no name listed, or HTTP 404) the filing's full plain-text
    submission in the same folder. Returns (bytes, url)."""
    urls = [sc.doc_url(cik, r["accessionNumber"], r["primaryDocument"])] if r.get("primaryDocument") else []
    urls.append(sc.doc_url(cik, r["accessionNumber"], r["accessionNumber"] + ".txt"))
    for i, u in enumerate(urls):
        try:
            return (sc.get_head(u, n) if n else sc.get(u)), u
        except sc.urllib.error.HTTPError as e:
            if e.code != 404 or i == len(urls) - 1:
                raise

def _text(b, n=None):
    t = b.decode("utf-8", "replace")
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    return re.sub(r"\s+", " ", t)

def ix(raw, name):
    m = re.search(r'name="' + re.escape(name) + r'"[^>]*>(.*?)</ix:', raw, re.S | re.I)
    if not m:
        return None
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))).strip()

NASDAQ_EXCHANGE_FROM = "2006-08-01"  # Nasdaq became a registered national securities exchange on 1 Aug 2006

def exch_from_text(t, filed=None):
    i = t.find("12(b)")
    if i < 0:
        return None, "no_12b_section"
    seg = t[i:i + 1600]
    j = seg.find("12(g)")
    if j > 0:
        seg = seg[:j]
    for lab, rx in EXCH:
        if re.search(rx, seg):
            return lab, "cover_text"
    if re.search(r"\bNone\b|\bN/A\b|Not applicable", seg, re.I):
        # ext amendment 1: before Aug 2006 Nasdaq-quoted stock was registered under 12(g), so "12(b): None" does not
        # mean unlisted. Leave unresolved; the periodic-body market statement decides (Nasdaq / OTC / missing).
        if filed and filed < NASDAQ_EXCHANGE_FROM:
            return None, "cover_text_12b_none_pre_nasdaq_exchange"
        return "none", "cover_text_none"
    return None, "cover_text_unparsed"

def exch_from_ix(raw):
    v = ix(raw, "dei:SecurityExchangeName")
    sym = ix(raw, "dei:TradingSymbol")
    if v:
        lab = {"NASDAQ": "Nasdaq", "NYSE": "NYSE", "NYSEAMER": "NYSE American", "NYSEArca": "NYSE Arca"}.get(v.strip())
        if lab is None:  # display text (ixt-sec:exchnameen), e.g. "The Nasdaq Stock Market LLC" -> normalise (amendment 2)
            if re.search(r"Arca", v):
                lab = "NYSE Arca"
            else:
                lab = next((l for l, rx in EXCH if re.search(rx, v)), v.strip())
        return lab, sym, "ixbrl"
    if sym or re.search(r'name="dei:Security12bTitle"', raw):
        return None, sym, "ixbrl_partial"
    return None, None, None

def shell_from(raw, t):
    v = ix(raw, "dei:EntityShellCompany")
    if v is not None:
        b = {"true": True, "false": False}.get(v.lower())
        if b is None:  # amendment 3: value carried by the transformation format (ixt:booleanfalse, ixt:fixed-false, boolballotbox)
            tag = re.search(r'<ix:nonNumeric[^>]*name="dei:EntityShellCompany"[^>]*>', raw, re.I)
            fmt = (re.search(r'format="([^"]+)"', tag.group(0)) or [None, ""])[1].lower() if tag else ""
            if "false" in fmt:
                b = False
            elif "true" in fmt:
                b = True
            elif "ballotbox" in fmt:
                b = True if v.strip() in ("☒", "☑", "x", "X") else (False if v.strip() == "☐" else None)
        if b is not None:
            return b, "ixbrl"
        return None, "ixbrl_unparsed"
    # amendment 3b: support both layouts — box-before-label ("☐ Yes ☒ No") and label-before-box ("Yes ☐ No ☒")
    i = re.search(r"shell company", t, re.I)
    if i:
        seg = t[i.start(): i.start() + 320]
        BOX = r"(\[\s*[xX]?\s*\]|(?<!\w)[☐☑☒◻□■▪þýxXp¨oó✓✔](?!\w))"
        m = re.search(BOX + r"\s*Yes\b:?\s*" + BOX + r"\s*No\b", seg, re.I)
        if not m:
            m = re.search(r"\bYes\b:?\s*" + BOX + r"\s*No\b:?\s*" + BOX, seg, re.I)
        if m:
            ys, ns = m.group(1), m.group(2)
            checked = lambda s: s in ("☒", "x", "X", "þ", "ý", "■", "▪", "☑", "✓", "✔") or bool(re.fullmatch(r"\[\s*[xX]\s*\]", s))
            if checked(ys) and not checked(ns):
                return True, "cover_text"
            if checked(ns) and not checked(ys):
                return False, "cover_text"
    return None, "unparsed"

def last_before(rows, date, pred):
    c = [r for r in rows if r["filingDate"] and r["filingDate"] <= date and pred(r)]
    return c[-1] if c else None

def fact_asof(facts, tag_list, date, unit="USD", duration=None):
    """Latest value filed on/before date. duration: 'FY' (330-400d), 'Q' (80-100d), None (instant)."""
    best = None
    for ns in ("us-gaap", "dei"):
        for tag in tag_list:
            node = facts.get("facts", {}).get(ns, {}).get(tag)
            if not node:
                continue
            for u, vals in node.get("units", {}).items():
                if u != unit:
                    continue
                for v in vals:
                    if not v.get("filed") or v["filed"] > date:
                        continue
                    if duration:
                        if "start" not in v:
                            continue
                        d = (dt.date.fromisoformat(v["end"]) - dt.date.fromisoformat(v["start"])).days
                        if duration == "FY" and not 330 <= d <= 400:
                            continue
                        if duration == "Q" and not 80 <= d <= 100:
                            continue
                    elif "start" in v:
                        continue
                    # amendment 3: on equal (end, filed) across alternative tags prefer the larger magnitude
                    # (e.g. a zero "Revenues" fact alongside consolidated RevenueFromContractWithCustomer...)
                    key = (v["end"], v["filed"], abs(v["val"]) if isinstance(v.get("val"), (int, float)) else 0)
                    if best is None or key > best[0]:
                        best = (key, {"tag": tag, "val": v["val"], "end": v["end"], "filed": v["filed"], "accn": v.get("accn"), "form": v.get("form")})
    return best[1] if best else None

REV = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"]

def enrich(cik, adsh, file_date):
    meta, rows = fl.load(cik)
    ev = next((r for r in rows if r["accessionNumber"] == adsh), None)
    out = {"cik": cik, "adsh": adsh, "file_date": file_date,
           "acceptance": ev["acceptanceDateTime"] if ev else None,
           "event_form": ev["form"] if ev else None, "event_items": ev["items"] if ev else None,
           "sic": meta["sic"], "sic_desc": meta["sicDescription"]}
    # name as of event
    nm = meta["name"]
    for f in meta.get("formerNames") or []:
        if f.get("from", "")[:10] <= file_date <= f.get("to", "9999")[:10]:
            nm = f["name"]
    out["name_asof"] = nm
    # listing as filed: event 8-K cover first, then latest periodic report cover
    ex, sym, src = None, None, None
    if ev and ev["primaryDocument"]:
        try:
            raw = sc.get_head(sc.doc_url(cik, adsh, ev["primaryDocument"]), 150_000).decode("utf-8", "replace")
            ex, sym, src = exch_from_ix(raw)
            if ex is None:
                e2, s2 = exch_from_text(_text(raw.encode()), file_date)
                if e2:
                    ex, src = e2, "8k_" + s2
        except (sc.Refused, sc.urllib.error.HTTPError) as e:
            src = f"event_cover_unavailable:{e}"[:120]
    per = last_before(rows, file_date, is_periodic)
    out["periodic_asof"] = {k: per[k] for k in ("accessionNumber", "form", "filingDate")} if per else None
    shell, shell_src, so = None, None, None
    cover_none = None  # ext amendment 3: a periodic cover's "12(b): None" defers to the body market statement
    if per:
        try:
            raw = fetch_doc(cik, per, 250_000)[0].decode("utf-8", "replace")
            t = _text(raw.encode())
            shell, shell_src = shell_from(raw, t)
            so = ix(raw, "dei:EntityCommonStockSharesOutstanding")
            if ex is None:
                e3, sym3, s3 = exch_from_ix(raw)
                if e3:
                    ex, sym, src = e3, sym or sym3, "periodic_ixbrl"
                else:
                    e4, s4 = exch_from_text(t, per["filingDate"])
                    if e4 == "none":
                        cover_none = "periodic_" + s4
                    elif e4:
                        ex, src = e4, "periodic_" + s4
        except (sc.Refused, sc.urllib.error.HTTPError) as e:
            shell_src = f"unavailable:{e}"[:120]
    k10 = last_before(rows, file_date, is_annual)
    if ex is None:
        if k10:
            try:
                raw = fetch_doc(cik, k10, 150_000)[0].decode("utf-8", "replace")
                e5, sym5, s5 = exch_from_ix(raw)
                if e5:
                    ex, sym, src = e5, sym or sym5, "10k_ixbrl"
                else:
                    e6, s6 = exch_from_text(_text(raw.encode()), k10["filingDate"])
                    if e6 == "none":
                        cover_none = cover_none or ("10k_" + s6 + "_" + k10["filingDate"])
                    elif e6:
                        ex, src = e6, "10k_" + s6 + "_" + k10["filingDate"]
            except (sc.Refused, sc.urllib.error.HTTPError) as e:
                src = f"10k_unavailable:{e}"[:120]
    if ex is None:  # amendment 2: as-filed market statement in the latest periodic report body (pre-2019 covers often omit the exchange)
        for pr in (k10, per):
            if ex is not None or not pr:
                continue
            try:
                t = _text(fetch_doc(cik, pr)[0])
            except (sc.Refused, sc.urllib.error.HTTPError):
                continue
            # ext amendment 1: also "<stock> trades on ..." and "American Stock Exchange"/"AMEX" (older filings)
            # ext amendment 3: skip negated statements ("is not listed on ...", "no longer traded on ..."); allow decimal
            # points inside the sentence ("$0.01 par value") and "through"/"via" ("traded publicly through the Nasdaq ...")
            m = next((x for x in re.finditer(
                r"\b(common stock|ordinary shares|our shares)\b(?:[^.]|\.(?=\d)){0,160}?\b(?:(?:is|are|has been|have been|began|commenced)\b(?:[^.]|\.(?=\d)){0,40}?"
                r"\b(?:listed|traded|quoted|trading)|trades)\b(?:[^.]|\.(?=\d)){0,40}?\b(?:on|through|via)\b[^.]{0,20}?(?:the\s+)?"
                r"(?P<ex>NYSE\s*American|NYSE\s*MKT|NYSE\s*Amex|American Stock Exchange|AMEX|New York Stock Exchange|NYSE|Nasdaq|OTC\w*|Over-the-Counter|over the counter|pink)",
                t, re.I) if not re.search(r"\bnot\b|\bno longer\b|n't\b|\bnever\b", x.group(0), re.I)), None)
            if m:
                word = m.group("ex")
                lab = next((l for l, rx in EXCH if re.search(rx, word, re.I)), None) or "OTC"
                # ext amendment 3: "NASDAQ OTC Bulletin Board" / "Nasdaq's over-the-counter bulletin board" is the OTCBB
                if re.match(r"(?i)nasdaq\W+(?:\w+\W+)?(otc|bulletin|over.the.counter)", t[m.start("ex"): m.start("ex") + 60]):
                    lab = "OTC"
                ex, src = lab, f"periodic_body_{pr['form']}_{pr['filingDate']}"
                out["exchange_evidence"] = t[m.start():m.end() + 60][:300]
    if ex is None and cover_none:  # cover said "12(b): None" and the body has no market statement
        ex, src = "none", cover_none
    out.update(exchange_asof=ex, symbol_asof=sym, exchange_src=src, shell_asof=shell, shell_src=shell_src,
               cover_shares_text=so)
    # financing / distress history (24 months before)
    d0 = (dt.date.fromisoformat(file_date) - dt.timedelta(days=730)).isoformat()
    prior = [r for r in rows if d0 <= (r["filingDate"] or "") < file_date]
    out["prior24m_financing_filings"] = sum(1 for r in prior if FIN_FORMS.match(r["form"] or ""))
    out["prior24m_unreg_equity_8k"] = sum(1 for r in prior if r["form"] == "8-K" and "3.02" in (r["items"] or ""))
    out["prior24m_listing_notice_8k"] = sum(1 for r in prior if r["form"] == "8-K" and "3.01" in (r["items"] or ""))
    out["first_filing_date"] = rows[0]["filingDate"] if rows else None
    return out, meta, rows

def financials(cik, file_date):
    f = sc.companyfacts(cik)
    if not f:
        return {"xbrl": False}
    o = {"xbrl": True}
    o["rev_fy"] = fact_asof(f, REV, file_date, duration="FY")
    o["rev_q"] = fact_asof(f, REV, file_date, duration="Q")
    o["cash"] = fact_asof(f, ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"], file_date)
    o["ocf_fy"] = fact_asof(f, ["NetCashProvidedByUsedInOperatingActivities"], file_date, duration="FY")
    o["net_income_fy"] = fact_asof(f, ["NetIncomeLoss"], file_date, duration="FY")
    o["shares_out"] = fact_asof(f, ["EntityCommonStockSharesOutstanding"], file_date, unit="shares")
    o["public_float"] = fact_asof(f, ["EntityPublicFloat"], file_date)
    o["equity"] = fact_asof(f, ["StockholdersEquity"], file_date)
    return o
