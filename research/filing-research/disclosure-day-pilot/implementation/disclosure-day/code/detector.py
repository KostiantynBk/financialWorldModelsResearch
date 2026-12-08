"""Name-free, deterministic milestone detector for SEC 8-K text (sealed v1).

Generic event families only. No company names, tickers, product terms, URLs, accessions or CIKs.
Filing text is treated as untrusted evidence; nothing in it is executed or followed.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from html.parser import HTMLParser

RULES_VERSION = "disclosure-day-detector-v1"

I = "i"   # case-insensitive
C = "c"   # case-sensitive

# ---------------------------------------------------------------- trigger rules
# (rule_id, family, flags, pattern)
TRIGGERS = [
    ("P01_first_output", "PROD", I,
     r"\b(?:first|initial|inaugural|maiden)(?:[\s-]+(?:ever|commercial|full|production|pilot|scale|commercial-scale|"
     r"pilot-scale|full-scale|large-scale|small-scale|batch|engineering|qualified|customer|gmp|cgmp|volume|serial))*"
     r"[\s-]+(?:production|manufacturing|batch(?:es)?|lots?|runs?|wafers?|ingots?|units?|pours?|shipments?|"
     r"deliver(?:y|ies)|silicon|output|systems?|cells?|modules?|vehicles?|products?|tons?|tonnes?|concentrate|"
     r"cathodes?|plant|facility)\b"),
    ("P02_scale", "PROD", I,
     r"\b(?:pilot|demonstration|demo|pre-?commercial|commercial|industrial)[\s-]scale\b"),
    ("P03_pilot_facility", "PROD", I,
     r"\bpilot[\s-](?:plant|line|facility|production|run|batch|manufacturing|unit|reactor|fab)s?\b"),
    ("P04_start_production", "PROD", I,
     r"\b(?:commenc\w*|begin|began|begun|beginning|start(?:s|ed|ing)?|initiat(?:e|es|ed|ing)|launch(?:es|ed|ing)?)"
     r"\s+(?:\w+\s+){0,2}?(?:commercial\s+|initial\s+|serial\s+|volume\s+|mass\s+|pilot\s+|trial\s+|full\s+|"
     r"first\s+)?(?:production|manufacturing)\b|\b(?:achiev(?:e|es|ed|ing)|declar(?:e|es|ed|ing)|reach(?:es|ed|ing)?)"
     r"\s+(?:\w+\s+){0,2}?(?:commercial|first|initial|nameplate|full|serial|volume)\s+(?:production|manufacturing)\b"),
    ("P05_start_of_production", "PROD", I,
     r"\bstart(?:-|\s+)of(?:-|\s+)(?:commercial\s+|serial\s+|volume\s+|mass\s+)?production\b|"
     r"\bproduction\s+(?:start|start-up|startup|launch|commencement)\b"),
    ("P06_named_runs", "PROD", I,
     r"\b(?:engineering|validation|registration|conformance|ppq|qualification|gmp|cgmp|demonstration|trial|test|"
     r"pilot|scale-up|clinical\s+supply|commercial)\s+(?:production\s+|manufacturing\s+)?(?:runs?|batch(?:es)?|lots?)\b"),
    ("P07_process_qualification", "PROD", I, r"\bprocess\s+performance\s+qualification\b"),
    ("P07b_ppq", "PROD", C, r"\bPPQ\b"),
    ("P08_tapeout", "PROD", I, r"\btape[\s-]?outs?\b|\btaped[\s-]?out\b"),
    ("P09_first_resource", "PROD", I,
     r"\bfirst\s+(?:gold|silver|copper|oil|gas|lithium|uranium|ore|metal|dor[eé]|steel|power|electricity|"
     r"hydrogen|ammonia|fuel)\b"),
    ("P10_commissioning", "PROD", I, r"\b(?:re-?)?commission(?:ing|ed)\b"),
    ("P11_lrip", "PROD", I, r"\blow[\s-]rate\s+initial\s+production\b"),
    ("P11b_lrip", "PROD", C, r"\bLRIP\b"),
    ("P12_mech_completion", "PROD", I, r"\bmechanical\s+completion\b"),

    ("Q01_qualification", "QUAL", I, r"\b(?:re-?)?qualif(?:y|ies|ied|ying|ication|ications)\b"),
    ("Q02_acceptance", "QUAL", I,
     r"\b(?:acceptance\s+(?:test\w*|review|criteria)|factory\s+acceptance|site\s+acceptance|customer\s+acceptance|"
     r"final\s+acceptance|provisional\s+acceptance|operational\s+acceptance|formal\s+acceptance)\b"),
    ("Q02b_fat_sat", "QUAL", C, r"\b(?:FAT|SAT|FAI)\b"),
    ("Q03_first_article", "QUAL", I, r"\bfirst[\s-]article\b"),
    ("Q04_named_tests", "QUAL", I,
     r"\b(?:qualification|validation|verification|reliability|environmental|certification|acceptance|flight|"
     r"ground|hot[\s-]fire|static[\s-]fire|integrated|system[\s-]level|endurance|durability|field|vibration|"
     r"thermal[\s-]vacuum|thermal|burn-in|interoperability|compliance|type|conformity|crash|drop|pressure|load|"
     r"captive[\s-]carry|sea|road|fleet|beta|alpha|pilot|demonstration)\s+(?:test|tests|testing|trial|trials|"
     r"campaign|flights?)\b"),
    ("Q04b_test_objects", "QUAL", I,
     r"\b(?:test|testing)\s+(?:flight|campaign|article|unit|vehicle|stand|launch|fire|firing)s?\b"),
    ("Q05_first_events", "QUAL", I,
     r"\b(?:first|maiden|inaugural|initial)\s+(?:flight|launch|firing|test|tests|demonstration|deployment|"
     r"installation|customer|pilot|trial|field\s+trial|orbit)\b"),
    ("Q06_design_win", "QUAL", I,
     r"\bdesign[\s-](?:wins?|ins?|award)\b|\bselected\s+(?:as|for)\s+(?:the\s+|a\s+|an\s+)?"
     r"(?:qualified\s+|preferred\s+|primary\s+|sole\s+)?(?:supplier|vendor|source|provider|platform)\b"),
    ("Q07_samples", "QUAL", I,
     r"\b(?:engineering|evaluation|customer|prototype|alpha|beta)\s+(?:samples?|units?|kits?|systems?|prototypes?)\b"),
    ("Q08_sampling", "QUAL", I,
     r"\bsample\s+shipments?\b|\bshipped\s+(?:\w+\s+){0,2}samples?\b|\bsampling\s+(?:to|with)\s+(?:\w+\s+){0,2}"
     r"customers?\b|\b(?:began|begun|commenced|started)\s+sampling\b"),
    ("Q09_customer_pilot", "QUAL", I,
     r"\bpilot\s+(?:program|project|deployment|installation|order|agreement|phase|customer|site)s?\b|"
     r"\bproof[\s-]of[\s-](?:concept|principle|technology|value)\b|\bpaid\s+pilot\b|"
     r"\bevaluation\s+(?:agreement|program|phase|period)\b"),
    ("Q10_certification", "QUAL", I,
     r"\b(?:type|airworthiness|production|supplemental\s+type)\s+certificat\w*\b"),
    ("Q10b_standards", "QUAL", C,
     r"\b(?:AS\s?9100|IATF\s?16949|AEC-Q\d+|MIL-(?:STD|PRF|SPEC)-?\w*|DO-\d{3}\w?)\b"),
    ("Q11_success", "QUAL", I,
     r"\b(?:successfully|has\s+passed|have\s+passed|passed)\s+(?:\w+\s+){0,4}?(?:test\w*|qualification|validation|"
     r"verification|certification|demonstration|inspection|milestone|trial)\b"),
    ("Q12_external_eval", "QUAL", I,
     r"\b(?:customer|third[\s-]party|independent)\s+(?:validation|verification|testing|evaluation|qualification|"
     r"certification|inspection)\b"),
    ("Q13_tech_milestone", "QUAL", I,
     r"\b(?:technical|engineering|development|production|manufacturing|testing|qualification|certification|"
     r"hardware)\s+milestones?\b"),
]

# Q01 needs a hardware/customer/process context noun within +/- 10 words.
Q01_CONTEXT = (I,
    r"\b(?:customers?|suppliers?|vendors?|products?|components?|hardware|process|platforms?|designs?|devices?|"
    r"systems?|units?|samples?|tools?|line|lines|facility|facilities|plant|equipment|flight|space|automotive|"
    r"aec-q\d+|mil-\w+|military|defen[cs]e|wafers?|chips?|modules?|batter(?:y|ies)|cells?|materials?|engines?|"
    r"vehicles?|aircraft|satellites?|launch|reactors?|fuel|sensors?|semiconductors?|node|test|testing|lots?|"
    r"batch(?:es)?|manufactur\w*|production|oem|tier[\s-]?1|grid|utility|prototypes?|motors?|drones?|robot\w*|"
    r"servers?)\b")

# Sentence-level suppressions: (id, applies_to (families or rule-id prefixes), flags, pattern)
SUPPRESSIONS = [
    ("S01_forward_looking_boilerplate", ["PROD", "QUAL"], I,
     r"forward-looking\s+statements?|private\s+securities\s+litigation\s+reform|could\s+cause\s+(?:our\s+|its\s+)?"
     r"actual\s+results|risk\s+factors|safe\s+harbor|undue\s+reliance|undertakes?\s+no\s+obligation|"
     r"no\s+obligation\s+to\s+(?:publicly\s+)?update|there\s+can\s+be\s+no\s+assurance|cannot\s+(?:assure|guarantee)|"
     r"actual\s+results\s+(?:may|could|might)\s+differ|words\s+such\s+as|"
     r"these\s+(?:forward-looking\s+)?statements\s+(?:include|are\s+based|involve)|"
     r"include,?\s+(?:but\s+are\s+not\s+limited\s+to|among\s+others),?\s+statements"),
    ("S02_financial_legal_qualification", ["Q01_qualification", "Q12_external_eval"], I,
     r"\bqualified\s+(?:opinion|institutional|plan|plans|retirement|stock|small|investors?|purchasers?|persons?|"
     r"directors?|candidates?|individuals?|majority|electors?|offering|dividends?|business|opportunity|zone|matching|"
     r"nonelective|domestic|charitable|leave|immigrant|personnel|staff|professionals?|employees?|buyers?|financing|"
     r"ipo|in\s+its\s+entirety|by\s+reference)|\bnon-?qualified|\bqualifying\s+(?:event|events|transactions?|"
     r"termination|disposition|offering|period|financing|sale|change|relative|shares|capital|assets?|income|ipo|"
     r"acquisition|business)|\bqualif\w*\s+(?:to\s+do\s+business|as\s+a\s+reit|for\s+listing|for\s+quotation|"
     r"for\s+(?:the\s+)?exemption|for\s+trading|for\s+continued\s+listing|under\s+section|for\s+tax|"
     r"as\s+(?:a|an)\s+(?:emerging|smaller|accelerated|large))|\breit\s+qualification|\bqualification\s+(?:of\s+"
     r"the\s+indenture|as\s+a\s+reit|requirements?\s+for\s+(?:continued\s+)?listing)|\btax[\s-]qualified|"
     r"\bin\s+its\s+entirety\s+by\s+reference|\binternal\s+control|\bindependent\s+registered|"
     r"\bqualified\s+(?:by|in)\s+(?:reference|its)"),
    ("S03_financial_tests", ["QUAL"], I,
     r"\b(?:impairment|stress|covenant|coverage|ratio|leverage|fixed\s+charge|solvency|goodwill|recoverability|"
     r"means|asset|liquidity|reverse\s+stress)\s+test\w*\b|\bmilestones?\s+payments?\b|\bmilestone-based\b|"
     r"\bmilestone\s+(?:fees?|consideration|bonus|awards?|shares|options|rsus?|psus?|vesting)\b"),
    ("S04_clinical_context", ["QUAL"], I,
     r"\b(?:clinical|patients?|phase\s+(?:1|2|3|i|ii|iii|1b|2a|2b|1/2|2/3)\b|topline|top-line|placebo|dos(?:e|ed|es|ing)\b|"
     r"enroll\w*|endpoints?|efficacy|randomi[sz]ed|cohorts?)\b"),
    ("S05_commissioned_non_event", ["P10_commissioning"], I,
     r"\bcommissioned\s+(?:by|a|an|the)\s+(?:\w+\s+){0,2}?(?:study|report|survey|appraisal|valuation|analysis|"
     r"review|opinion|poll|research|artwork)\b|\bcommissioned\s+by\b|\bnon-?commissioned\b|"
     r"\bcommissioned\s+officers?\b|\bcommissioning\s+(?:fees?|agent|editor)\b"),
]

NUMERIC_SHARE_MAX = 0.30    # sentences with >30% digit characters (min length 40) are table rows
MAX_SENTENCE_FOR_MATCH = 4000

# ---------------------------------------------------------------- stage cues
STAGE_CUES = {
    "NOTYET": (I, r"\b(?:not\s+yet|yet\s+to|has\s+yet|have\s+yet)\b"),
    "NEG": (I,
        r"\b(?:failed|fails\s+to|failure\s+to|failure\s+of|did\s+not\s+(?:pass|meet|achieve|complete|succeed|qualify)|"
        r"does\s+not\s+(?:pass|meet|qualify)|unsuccessful(?:ly)?|anomal(?:y|ies)|terminated|cancel(?:l)?ed|rejected|"
        r"not\s+(?:passed|accepted|qualified|met)|has\s+not\s+(?:passed|been\s+(?:accepted|qualified))|scrapped|"
        r"abandon(?:ed|s|ing)?|discontinu(?:ed|es|ing))\b"),
    "DELAY": (I,
        r"\b(?:delay(?:s|ed|ing)?|postpon\w*|push(?:ed)?\s+(?:out|back)|slip(?:s|ped|page)?|reschedul\w*|"
        r"paus(?:e|es|ed|ing)|halt(?:s|ed|ing)?|suspend(?:s|ed|ing)?|suspension|behind\s+schedule|"
        r"later\s+than\s+(?:expected|planned|anticipated|originally)|revised\s+(?:timeline|schedule)|"
        r"defer(?:red|ral|ring|s)?\b(?!\s+(?:revenue|tax|taxes|compensation|income|financing|consideration|stock|"
        r"shares|payments?|costs?|charges?|underwriting)))"),
    "INDEP": (I,
        r"\b(?:accepted|approved|certified|qualified|validated|verified|selected|awarded|signed\s+off|issued|granted)"
        r"\s+by\b(?!\s+(?:the\s+|our\s+|its\s+|a\s+)?(?:board|stockholders|shareholders|compensation|audit|nominating|"
        r"committee|directors|management|holders|majority|vote|reference|company|registrant|issuer|us|we))|"
        r"\b(?:received|obtained|secured|earned|achieved|was\s+granted|was\s+issued|was\s+awarded)\s+(?:\w+\s+){0,3}?"
        r"(?:acceptance|qualification|certification|certificate|approval|validation|sign-?off|design\s+win)\b|"
        r"\b(?:customer|customers|government|agency|regulator|authority|third[\s-]party|independent|oem|"
        r"prime\s+contractor)\s+(?:\w+\s+){0,2}?(?:accepted|approved|certified|qualified|validated|verified|signed\s+off)\b"),
    "COMPLETE": (I,
        r"\b(?:completed|completes|achieved|achieves|produced|commenced|commences|began|begun|started|starts|delivered|"
        r"delivers|shipped|ships|passed|passes|demonstrated|demonstrates|successfully|conducted|finished|reached|"
        r"attained|initiated|poured|installed|has\s+been\s+(?:qualified|commissioned|completed|installed)|"
        r"have\s+been\s+(?:qualified|commissioned|completed|installed)|was\s+(?:qualified|commissioned|completed|"
        r"installed|produced|achieved)|were\s+(?:qualified|commissioned|completed|installed|produced)|"
        r"announced\s+(?:the\s+)?(?:completion|start|commencement|successful)|is\s+now\s+(?:qualified|producing|"
        r"operational|in\s+production)|now\s+(?:producing|operational|qualified)|"
        r"has\s+(?:qualified|commissioned|produced|achieved|completed|begun|started|commenced))\b"),
    "INPROG": (I,
        r"\b(?:on\s+track|remains?\s+on\s+(?:track|schedule)|scheduled|slated|underway|under\s+way|ongoing|"
        r"in\s+progress|in\s+process|is\s+(?:conducting|undergoing|performing|preparing|completing|qualifying|testing)|"
        r"are\s+(?:conducting|undergoing|performing|preparing|completing|qualifying|testing)|currently\s+"
        r"(?:conducting|undergoing|in|being)|pending)\b"),
    "PLAN": (I,
        r"\b(?:expects?|expected|anticipat(?:e|es|ed|ing)|plans?|planned|planning|intends?|intended|aims?|seeks?|"
        r"will|would|may(?!\s+\d)|could|potential(?:ly)?|goal|future|upcoming|next\s+step|proposed|contemplat\w*|targets?|"
        r"targeted|targeting)\b"),
    "TIMING": (I,
        r"\b(?:by|in|during|before|within)\s+(?:the\s+)?(?:end\s+of|mid-?|early|late|first|second|third|fourth|"
        r"1st|2nd|3rd|4th|next|coming)\b|\b(?:Q[1-4]|[12]H|H[12])\s*(?:20\d\d|'?\d\d)\b|"
        r"\b(?:in|by|during|before)\s+(?:calendar\s+|fiscal\s+)?20\d\d\b|\bnext\s+(?:year|quarter|month|week)s?\b|"
        r"\bcoming\s+(?:months|weeks|quarters)\b|\bwithin\s+\w+\s+(?:months|weeks|days)\b"),
}

STAGE_PRIORITY = ["negated_or_failed", "delayed", "independent_acceptance", "company_reported_complete",
                  "pending", "planned_only", "unsupported"]

MONTHS = (r"January|February|March|April|May|June|July|August|September|October|November|December|"
          r"Jan\.|Feb\.|Mar\.|Apr\.|Aug\.|Sept\.|Sep\.|Oct\.|Nov\.|Dec\.")
DATELINE_RE = re.compile(r"(?<![A-Za-z])(" + MONTHS + r")\s+(\d{1,2}),\s+(20\d\d)\b")
MONTH_NUM = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], start=1)}
MONTH_ABBR = {"jan.": 1, "feb.": 2, "mar.": 3, "apr.": 4, "aug.": 8, "sept.": 9, "sep.": 9, "oct.": 10,
              "nov.": 11, "dec.": 12}


def _compile(flags, pat):
    return re.compile(pat, re.IGNORECASE if flags == I else 0)


_TRIG = [(rid, fam, _compile(f, p)) for rid, fam, f, p in TRIGGERS]
_Q01_CTX = _compile(*Q01_CONTEXT)
_SUPP = [(sid, applies, _compile(f, p)) for sid, applies, f, p in SUPPRESSIONS]
_CUES = {k: _compile(f, p) for k, (f, p) in STAGE_CUES.items()}


def rule_digest() -> str:
    payload = {
        "version": RULES_VERSION, "triggers": TRIGGERS, "q01_context": Q01_CONTEXT,
        "suppressions": SUPPRESSIONS, "numeric_share_max": NUMERIC_SHARE_MAX,
        "stage_cues": STAGE_CUES, "stage_priority": STAGE_PRIORITY, "dateline": DATELINE_RE.pattern,
        "max_sentence": MAX_SENTENCE_FOR_MATCH,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------- HTML -> text
_BLOCK = {"p", "div", "br", "li", "tr", "td", "th", "table", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol",
          "section", "article", "header", "footer", "blockquote", "pre", "hr", "dt", "dd", "center", "title"}
_DROP = {"script", "style", "head", "ix:header", "noscript", "template"}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.drop_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in _DROP:
            self.drop_depth += 1
            return
        if tag in _BLOCK:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag.lower() in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in _DROP:
            self.drop_depth = max(0, self.drop_depth - 1)
            return
        if tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.drop_depth == 0:
            self.parts.append(re.sub(r"[\r\n]+", " ", data))   # source newlines are HTML whitespace


_WS = re.compile(r"[ \t\r\f\v  -​  　]+")


def html_to_text(raw: str) -> str:
    p = _TextExtractor()
    p.feed(raw)
    p.close()
    return normalize_text("".join(p.parts))


def normalize_text(t: str) -> str:
    t = html.unescape(t)
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("–", "-").replace("—", " - ").replace("‑", "-")
    t = _WS.sub(" ", t)
    lines = [ln.strip() for ln in t.split("\n")]
    out, blank = [], False
    for ln in lines:
        if ln:
            out.append(ln)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return "\n".join(out).strip()


def plain_to_text(raw: str) -> str:
    """Plain-text exhibit: blank lines are paragraph breaks, single newlines are wrapping."""
    raw = re.sub(r"</?PAGE>", "\n\n", raw, flags=re.IGNORECASE)
    paras = re.split(r"\r?\n[ \t]*\r?\n", raw)
    return normalize_text("\n".join(re.sub(r"\s*\r?\n\s*", " ", p) for p in paras))


def looks_html(raw: str, filename: str) -> bool:
    head = raw[:4000].lower()
    return (filename.lower().endswith((".htm", ".html")) or "<html" in head or "<div" in head
            or "<p>" in head or "<p " in head)


# ---------------------------------------------------------------- sentences
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"(\[])")


def split_sentences(text: str):
    """Yield (start, end, sentence) with offsets into text. Lines are paragraph boundaries."""
    pos = 0
    for line in text.split("\n"):
        line_start = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        last = 0
        for m in _SENT_SPLIT.finditer(line):
            seg = line[last:m.end()].rstrip()
            if seg.strip():
                yield (line_start + last, line_start + last + len(seg), seg)
            last = m.end()
        seg = line[last:].rstrip()
        if seg.strip():
            yield (line_start + last, line_start + last + len(seg), seg)


def _numeric_share(s: str) -> float:
    chars = [c for c in s if not c.isspace()]
    if not chars:
        return 0.0
    return sum(c.isdigit() for c in chars) / len(chars)


def _word_window(s: str, a: int, b: int, n: int = 12):
    """Character span covering n words before a and n words after b."""
    lw = list(re.finditer(r"\S+", s[:a]))
    start = lw[-n].start() if len(lw) >= n else 0
    rw = list(re.finditer(r"\S+", s[b:]))
    end = b + (rw[n - 1].end() if len(rw) >= n else len(s) - b)
    return start, end


def _cue_hits(text: str, key: str, anchor: int):
    rx = _CUES[key]
    out = []
    for m in rx.finditer(text):
        if key == "NEG":
            before = text[max(0, m.start() - 14):m.start()].lower()
            if re.search(r"\b(?:no|without|zero)\s+$", before):
                continue
        d = 0 if m.start() <= anchor <= m.end() else min(abs(m.start() - anchor), abs(m.end() - anchor))
        out.append((d, m.group(0)))
    return out


def classify_stage(text: str, anchor: int):
    """Return (stage, cue_text) or None if no cue at all in text."""
    h = _cue_hits(text, "NOTYET", anchor)
    if h:
        return "pending", min(h)[1]
    h = _cue_hits(text, "NEG", anchor)
    if h:
        return "negated_or_failed", min(h)[1]
    h = _cue_hits(text, "DELAY", anchor)
    if h:
        return "delayed", min(h)[1]
    h = _cue_hits(text, "INDEP", anchor)
    if h:
        return "independent_acceptance", min(h)[1]
    comp = _cue_hits(text, "COMPLETE", anchor)
    inprog = _cue_hits(text, "INPROG", anchor)
    plan = _cue_hits(text, "PLAN", anchor)
    timing = _cue_hits(text, "TIMING", anchor)
    pend = list(inprog)
    if plan and timing:
        pend += plan + timing
    if comp and pend:
        c, p = min(comp), min(pend)
        return ("company_reported_complete", c[1]) if c[0] < p[0] else ("pending", p[1])
    if comp:
        return "company_reported_complete", min(comp)[1]
    if pend:
        return "pending", min(pend)[1]
    if plan:
        return "planned_only", min(plan)[1]
    return None


def _excerpt(s: str, a: int, b: int, width: int = 240) -> str:
    mid = (a + b) // 2
    lo = max(0, mid - width // 2)
    hi = min(len(s), lo + width)
    lo = max(0, hi - width)
    return ("…" if lo > 0 else "") + s[lo:hi] + ("…" if hi < len(s) else "")


def scan_text(text: str):
    """Scan normalized text. Returns (flags, suppressed, stats).

    One flag per (sentence, family); all rule ids/terms that fired are kept on it.
    """
    sents = list(split_sentences(text))
    flags, suppressed = [], []
    stats = {"sentences": len(sents), "trigger_hits": 0, "suppressed_hits": 0, "numeric_suppressed": 0}
    for idx, (s0, s1, s) in enumerate(sents):
        s_scan = s[:MAX_SENTENCE_FOR_MATCH]
        raw_hits = []
        for rid, fam, rx in _TRIG:
            for m in rx.finditer(s_scan):
                if rid == "Q01_qualification":
                    w0, w1 = _word_window(s_scan, m.start(), m.end(), 10)
                    ctx = s_scan[w0:m.start()] + " " + s_scan[m.end():w1]
                    if not _Q01_CTX.search(ctx):
                        raw_hits.append((rid, fam, m, "S00_q01_no_context"))
                        continue
                raw_hits.append((rid, fam, m, None))
        if not raw_hits:
            continue
        stats["trigger_hits"] += len(raw_hits)
        numeric = len(s_scan) >= 40 and _numeric_share(s_scan) > NUMERIC_SHARE_MAX
        active_supp = [(sid, applies) for sid, applies, rx in _SUPP if rx.search(s_scan)]
        by_fam: dict[str, list] = {}
        for rid, fam, m, pre in raw_hits:
            reason = pre
            if reason is None and numeric:
                reason = "S06_numeric_table"
            if reason is None:
                for sid, applies in active_supp:
                    if fam in applies or any(rid.startswith(a) for a in applies):
                        reason = sid
                        break
            if reason is not None:
                stats["suppressed_hits"] += 1
                if reason == "S06_numeric_table":
                    stats["numeric_suppressed"] += 1
                suppressed.append({
                    "sentence_index": idx, "sentence_start": s0, "sentence_end": s1, "family": fam,
                    "rule_id": rid, "term": m.group(0)[:80], "reason": reason,
                    "sentence_sha256": hashlib.sha256(s.encode()).hexdigest(),
                    "excerpt": _excerpt(s, m.start(), m.end(), 160),
                })
                continue
            by_fam.setdefault(fam, []).append((rid, m))
        for fam, hits in by_fam.items():
            hits.sort(key=lambda h: h[1].start())
            rid0, m0 = hits[0]
            w0, w1 = _word_window(s_scan, m0.start(), m0.end(), 12)
            st = classify_stage(s_scan[w0:w1], m0.start() - w0)
            source = "window"
            if st is None:
                st = classify_stage(s_scan, m0.start())
                source = "sentence"
            if st is None:
                prev_s = sents[idx - 1][2] if idx > 0 else ""
                next_s = sents[idx + 1][2] if idx + 1 < len(sents) else ""
                st = classify_stage(prev_s + " ‖ " + next_s, len(prev_s))
                source = "adjacent"
            if st is None:
                st = ("unsupported", None)
                source = "none"
            flags.append({
                "sentence_index": idx, "sentence_start": s0, "sentence_end": s1, "family": fam,
                "rule_ids": sorted({r for r, _ in hits}),
                "terms": sorted({m.group(0)[:80] for _, m in hits}),
                "trigger_offset": s0 + m0.start(),
                "stage": st[0], "stage_cue": st[1], "stage_source": source,
                "sentence_sha256": hashlib.sha256(s.encode()).hexdigest(),
                "excerpt": _excerpt(s, m0.start(), m0.end(), 240),
                "_context": ((sents[idx - 1][2] if idx > 0 else "")[-300:] + " ‖ " + s[:300] + " ‖ "
                             + (sents[idx + 1][2] if idx + 1 < len(sents) else "")[:300]),
            })
    return flags, suppressed, stats


def best_stage(stages):
    for s in STAGE_PRIORITY:
        if s in stages:
            return s
    return None


def find_dateline(text: str, limit: int = 600):
    m = DATELINE_RE.search(text[:limit])
    if not m:
        return None
    mon = m.group(1).lower()
    mnum = MONTH_NUM.get(mon) or MONTH_ABBR.get(mon)
    day = int(m.group(2))
    if not (1 <= day <= 31) or not mnum:
        return None
    return {"text": m.group(0), "date": f"{m.group(3)}{mnum:02d}{day:02d}", "offset": m.start()}
