"""Conservative original 10-Q spot check: SGML clock and visible primary iXBRL. No network."""
from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal, localcontext
from html.parser import HTMLParser
import re

from independent_bulk import METRICS, ends


DEI = {'dei:entityregistrantname', 'dei:security12btitle', 'dei:tradingsymbol', 'dei:securityexchangename'}
FACT_TAGS = {'us-gaap:' + tag for tags in METRICS.values() for tag in tags}
EXCHANGES = re.compile(r'(?:NYSE(?: American(?: LLC)?)?|New York Stock Exchange(?: LLC)?|NASDAQ(?: Stock Market(?: LLC)?| (?:Capital|Global(?: Select)?) Market)?|The Nasdaq Stock Market(?: LLC)?)', re.I)
COMMON = re.compile(r'\b(?:common (?:stock|shares?)|ordinary shares?)\b', re.I)
OTHER = re.compile(r'\b(?:warrants?|rights?|units?|preferred|preference|depositary)\b', re.I)
PRIMARY = re.compile(rb'(?m)^<DOCUMENT>[ \t]*\r?\n<TYPE>10-Q[ \t]*\r?$')


def text(s):
    return ' '.join(s.split())


def date_iso(s):
    return date.fromisoformat(s) if re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', s) else None


class Inline(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ctx, self.unit, self.hidden = None, None, 0
        self.contexts, self.units = defaultdict(list), defaultdict(list)
        self.fields, self.values, self.open = defaultdict(set), [], []

    def handle_starttag(self, tag, attrs):
        a = {k: v or '' for k, v in attrs}
        local = tag.lower()
        if local == 'ix:hidden':
            self.hidden += 1
        elif local == 'xbrli:context':
            self.ctx = {'id': a.get('id', ''), 'dimensional': False}
        elif self.ctx is not None and local in {'xbrli:segment', 'xbrli:scenario', 'xbrldi:explicitmember', 'xbrldi:typedmember'}:
            self.ctx['dimensional'] = True
        elif local == 'xbrli:unit':
            self.unit = {'id': a.get('id', ''), 'content': [], 'is_divide': False}
        elif local == 'xbrli:divide' and self.unit is not None:
            self.unit['is_divide'] = True
        take = ((self.ctx is not None and local in {'xbrli:identifier', 'xbrli:startdate', 'xbrli:enddate', 'xbrli:instant'})
                or (self.unit is not None and local == 'xbrli:measure')
                or (not self.hidden and local == 'ix:nonfraction' and a.get('name', '') in FACT_TAGS and not a.get('continuedat'))
                or (local == 'ix:nonnumeric' and a.get('name', '').lower() in DEI and not a.get('continuedat')))
        if take and len(self.open) < 16:
            self.open.append([local, a, ''])

    def handle_data(self, data):
        for entry in self.open:
            entry[2] += data[:161 - len(entry[2])]

    def handle_endtag(self, tag):
        if tag == 'ix:hidden':
            self.hidden = max(0, self.hidden - 1)
        if tag == 'xbrli:context' and self.ctx is not None:
            self.contexts[self.ctx['id']].append(self.ctx)
            self.ctx = None
        if tag == 'xbrli:unit' and self.unit is not None:
            self.units[self.unit['id']].append(self.unit)
            self.unit = None
        for i in range(len(self.open) - 1, -1, -1):
            t, a, raw = self.open[i]
            if t != tag:
                continue
            self.open.pop(i)
            if len(raw) >= 161:
                break
            if t == 'ix:nonfraction':
                val = numeric(raw, a)
                if val is not None:
                    self.values.append((a['name'][8:], a.get('contextref', ''), a.get('unitref', ''), val))
            elif t == 'ix:nonnumeric':
                clean = text(raw)
                if clean and '@' not in clean:
                    self.fields[a['name'].lower(), a.get('contextref', '')].add(clean)
            elif t == 'xbrli:measure' and self.unit is not None:
                self.unit['content'].append(text(raw))
            elif self.ctx is not None:
                self.ctx[tag[6:]] = text(raw) if tag[6:] not in self.ctx else ''
            break


def numeric(raw, a):
    fmt, sign, scale, s = a.get('format', '').lower(), a.get('sign', ''), a.get('scale', '0'), raw.strip()
    if a.get('xsi:nil', '').lower() in ('true', '1') or sign not in ('', '-') or not re.fullmatch(r'-?[0-9]', scale):
        return None
    if fmt in ('ixt:fixed-zero', 'ixt:zerodash', 'ixt-sec:numdash') and s in ('-', '–', '—', '0'):
        return Decimal(0)
    if fmt and fmt not in ('ixt:num-dot-decimal', 'ixt:numdotdecimal', 'ixt-sec:numdotdecimal'):
        return None
    if not re.fullmatch(r'(?:[0-9]{1,28}|[0-9]{1,3}(?:,[0-9]{3}){1,9})(?:[.][0-9]{1,8})?', s):
        return None
    with localcontext() as ctx:
        ctx.prec = 60
        return Decimal(sign + s.replace(',', '')).scaleb(int(scale))


def own_context(x, ref, cik):
    c = x.contexts[ref]
    if len(c) != 1 or not re.fullmatch(r'[0-9]{1,10}', c[0].get('identifier', '')) or int(c[0]['identifier']) != int(cik):
        return None
    return c[0]


def listing(x, cik):
    listing_fields, issuers = defaultdict(dict), set()
    for (field, ref), vals in x.fields.items():
        if not own_context(x, ref, cik) or len(vals) != 1:
            continue
        val = next(iter(vals))
        name = field.split(':')[1]
        if name == 'entityregistrantname':
            issuers.add(val)
        else:
            listing_fields[ref][name] = val
    covers = [rec for rec in listing_fields.values() if all(key in rec for key in ('security12btitle', 'tradingsymbol', 'securityexchangename'))]
    qualifying = [r for r in covers if COMMON.search(r['security12btitle']) and not OTHER.search(r['security12btitle'])
                  and EXCHANGES.fullmatch(r['securityexchangename']) and re.fullmatch(r'[A-Z0-9][A-Z0-9.-]{0,15}', r['tradingsymbol'])]
    return {'as_filed_company_name': next(iter(issuers)) if len(issuers) == 1 else None,
            'status': 'cover_common_major_us' if qualifying else 'cover_no_qualified_class_found' if covers else 'cover_unresolved',
            'common_equity_cover_rows': sorted(qualifying, key=lambda val: tuple(sorted(val.items())))}


def find_values(x, row, report, metric):
    candidates = defaultdict(set)
    q = int(row['fiscal_period'][-1]) if metric == 'operating_cash_flow' else 1
    for tag, ref, unit, value in x.values:
        if tag not in METRICS[metric]:
            continue
        c, u = own_context(x, ref, row['cik']), x.units[unit]
        if not c or c['dimensional'] or len(u) != 1 or u[0]['content'] != ['iso4217:USD'] or u[0]['is_divide']:
            continue
        try:
            a, b = (date_iso(c.get(s, '')) for s in ('startdate', 'enddate'))
        except ValueError:
            continue
        if not a or not b or abs((b-a).days + 1 - 91*q) > 15:
            continue
        if b == report:
            side = 'current'
        elif ends(b)[0] is not None and ends(b)[0].isoformat() == row['prior_month_end']:
            side = 'prior'
        else:
            continue
        candidates[tag, side].add((a, b, value))
    return candidates


def compare(x, row, report, metric):
    pair = (row['ytd_cash'] if metric == 'operating_cash_flow' else row['quarterly_pnl'])[metric]
    c = find_values(x, row, report, metric)
    counts = {s: sum(len(v) for (_, d), v in c.items() if s == d) for s in ('current', 'prior')}
    if pair['status'] != 'usable':
        return {'status': 'bulk_unresolved', 'original_target_candidate_counts': counts}
    tag = pair['current']['tag']
    if any(len(c[tag, s]) != 1 for s in counts):
        return {'status': 'original_missing_or_ambiguous', 'original_target_candidate_counts': counts}
    left, right = (next(iter(c[tag, s])) for s in counts)
    cards = {s: {'period_start': a.isoformat(), 'period_end': b.isoformat(), 'value_usd': format(v, 'f')}
             for s, (a, b, v) in zip(counts, (left, right))}
    years_aligned = all(abs((left[i] - right[i]).days - 365) <= 8 for i in (0, 1))
    if not years_aligned or abs((left[1]-left[0]).days - (right[1]-right[0]).days) > 8:
        status = 'original_period_mismatch'
    elif all(v == Decimal(pair[s]['value']) for s, (_, _, v) in zip(counts, (left, right))):
        status = 'values_and_dates_match'
    else:
        status = 'original_value_mismatch'
    return dict(status=status, tag=tag, **cards)


def check(raw, row):
    """Only complete submission text for this accession; do not retain raw bodies."""
    head = raw[:512*1024]
    end = head.find(b'</SEC-HEADER>')
    if not raw.startswith(b'<SEC-DOCUMENT>') or b'</SEC-DOCUMENT>' not in raw[-128:] or end < 0:
        return dict(status='unrecognized_complete_submission')
    head = head[:end]
    def value(label, rx):
        m = re.findall(rb'(?m)^[\t ]*' + re.escape(label) + rb'[\t ]*(' + rx + rb')[\t \r]*$', head)
        return m[0].decode('ascii') if len(m) == 1 else None
    a = value(b'ACCESSION NUMBER:', rb'[0-9]{10}-[0-9]{2}-[0-9]{6}')
    form = value(b'CONFORMED SUBMISSION TYPE:', rb'10-Q')
    ciks = re.findall(rb'(?m)^[\t ]*CENTRAL INDEX KEY:[\t ]+([0-9]{1,10})[\t \r]*$', head)
    if (a, form) != (row['accession'], '10-Q') or int(row['cik']) not in {int(x) for x in ciks}:
        return dict(status='wrong_original_identity')
    stamp = value(b'<ACCEPTANCE-DATETIME>', rb'[0-9]{14}')
    filed = value(b'FILED AS OF DATE:', rb'[0-9]{8}')
    report = value(b'CONFORMED PERIOD OF REPORT:', rb'[0-9]{8}')
    try:
        at = datetime.strptime(stamp, '%Y%m%d%H%M%S').isoformat(sep=' ')
        fd = datetime.strptime(filed, '%Y%m%d').date()
        rd = datetime.strptime(report, '%Y%m%d').date()
    except (TypeError, ValueError):
        return dict(status='original_header_dates_unresolved')
    out = dict(status='header_checked', original_accepted_et_second=at, original_filed_et=fd.isoformat(),
               original_report_period=rd.isoformat(),
               archive_clock_matches=(at == row['accepted_et'][:19] and fd.isoformat() == row['filed_et']),
               archive_period_matches=((ends(rd)[0].isoformat() if ends(rd)[0] else None) == row['current_month_end']))
    main = list(PRIMARY.finditer(raw, end))
    if len(main) != 1:
        return dict(out, status='primary_document_unresolved')
    i = main[0].end()
    j = raw.find(b'</DOCUMENT>', i)
    k = raw.find(b'<TEXT>', i, min(j, i + 8192)) if j > i else -1
    stop = raw.rfind(b'</TEXT>', k, j) if k >= 0 else -1
    if k < 0 or stop <= k:
        return dict(out, status='primary_text_unresolved')
    parser = Inline()
    try:
        parser.feed(raw[k + 6:stop].decode('utf-8-sig'))
        parser.close()
    except (UnicodeError, ValueError):
        return dict(out, status='primary_encoding_or_format_unresolved')
    checks = {m: compare(parser, row, rd, m) for m in METRICS}
    return dict(out, status='original_checked', listing=listing(parser, row['cik']), metrics=checks,
                all_pairs_and_dates_match=out['archive_clock_matches'] and out['archive_period_matches']
                          and all(pair['status'] == 'values_and_dates_match' for pair in checks.values()))
