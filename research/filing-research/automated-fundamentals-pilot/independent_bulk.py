"""Independent read-only standard ZIP/CSV/Decimal cross-check. No I/O beyond a byte buffer."""
from calendar import monthrange
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import re
from zipfile import ZipFile


METRICS = {'sales': {'RevenueFromContractWithCustomerExcludingAssessedTax', 'SalesRevenueNet', 'Revenues'},
           'gross_profit': {'GrossProfit'}, 'operating_cash_flow': {'NetCashProvidedByUsedInOperatingActivities'}}


def need(ok, what):
    if not ok:
        raise ValueError(f'independent_bulk_{what}')


def within_period(text, fmt):
    return datetime.strptime(text, fmt).date()


def records(z, name):
    with TextIOWrapper(z.open(name), encoding='utf-8', newline='') as stream:
        yield from enumerate(csv.DictReader(stream, delimiter='\t', quoting=csv.QUOTE_NONE), 2)


def compute_frame(z):
    seen, dup, first, source_cik = {}, set(), {}, set()
    count = 0
    for line, r in records(z, 'sub.txt'):
        count += 1
        a, c, sic = r['adsh'], r['cik'], r['sic']
        cik = str(int(c)).zfill(10) if re.fullmatch('[0-9]{1,10}', c) and int(c) else ''
        if cik:
            source_cik.add(cik)
        if not re.fullmatch('[0-9]{10}-[0-9]{2}-[0-9]{6}', a):
            continue
        if a in seen:
            dup.add(a)
            continue
        seen[a] = None
        if not (cik and re.fullmatch('28[0-2][0-9]', sic) and r['form'] == '10-Q' and r['fp'] in ('Q1', 'Q2', 'Q3')):
            continue
        f, t, e = (r[k] for k in ('filed', 'accepted', 'period'))
        if not (re.fullmatch('[0-9]{8}', f) and re.fullmatch('[0-9]{8}', e) and
                re.fullmatch('[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}(?:[.][0-9]{1,6})?', t)):
            continue
        try:
            point = datetime.strptime(t, '%Y-%m-%d %H:%M:%S' + ('.%f' if '.' in t else ''))
            filed, period = within_period(f, '%Y%m%d'), within_period(e, '%Y%m%d')
        except ValueError:
            continue
        lo, hi = sorted((filed, point.date()))
        if period <= lo and date(2024, 4, 1) <= lo and hi < date(2024, 7, 1):
            seen[a] = ((hi, point, a), cik, line, period, t, r['fp'])
    originals = 0
    for a, record in seen.items():
        if record is None or a in dup:
            continue
        originals += 1
        key, cik, *_ = record
        if cik not in first or key < first[cik][0]:
            first[cik] = record
    hashed = sorted((sha256(f'fundamentals-audit-v1|{cik}|{rec[0][2]}'.encode()).hexdigest(), cik, rec)
                    for cik, rec in first.items())[:30]
    return hashed, (count, len(source_cik), originals, len(first))


def ends(d):
    last = d.replace(day=monthrange(d.year, d.month)[1])
    first = d.replace(day=1)
    prev = first - timedelta(days=1) if first > date.min else None
    eligible = [end for end in (prev, last) if end and abs((d - end).days) <= 7]
    if len(eligible) != 1 or eligible[0].year < 2:
        return None, None
    e = eligible[0]
    return e, e.replace(year=e.year - 1, day=monthrange(e.year - 1, e.month)[1])


def pair_result(sides, aligned):
    cs, ps = sides
    c, p = ({k[:4] for k in side} for side in sides)
    both = c & p
    if not aligned:
        return 'unresolved_period', None
    if any(len({k[-1] for k in side}) > 1 for side in sides):
        return 'conflicting_values', None
    if not c or not p:
        return ('missing_both' if not (c or p) else 'missing_current' if not c else 'missing_prior'), None
    if len(both) != 1:
        return ('no_comparable_context' if not both else 'ambiguous_context'), None
    tag, tax, q, unit = next(iter(both))
    return 'usable', (next(iter(cs))[-1], next(iter(ps))[-1], tax, tag, q, unit)


def audit(raw, result):
    cov, rows = result['coverage'], result['rows']
    sample, counts, cells = {}, {}, Counter()
    with ZipFile(BytesIO(raw)) as z:
        frame, nums = compute_frame(z)
        need(nums == tuple(cov[k] for k in ('sub_rows', 'sub_identifiable_ciks', 'eligible_original_sub_rows', 'eligible_distinct_ciks')), 'source_counts')
        need(len(frame) == len(rows) == cov['sampled_rows'], 'sample_size')
        for (h, cik, rec), row in zip(frame, rows):
            (cutoff, _, a), _, line, period, t, fp = rec
            need((h, cik, a, line, cutoff.isoformat(), t, fp) == tuple(row[k] for k in ('sample_sha256', 'cik', 'accession', 'sub_line', 'cutoff_day_et', 'accepted_et', 'fiscal_period')), 'selection')
            e = ends(period)
            need([x.isoformat() if x else None for x in e] == [row['current_month_end'], row['prior_month_end']], 'month_bounds')
            sample[a] = (e, fp)
        counters = defaultdict(Counter)
        num_count = 0
        for line, r in records(z, 'num.txt'):
            num_count += 1
            a, tag = r['adsh'], r['tag']
            if a not in sample:
                continue
            metric = next((name for name, tags in METRICS.items() if tag in tags), None)
            if not metric:
                continue
            e, fp = sample[a]
            tax, q, dday, usd, value = (r[k] for k in ('version', 'qtrs', 'ddate', 'uom', 'value'))
            if not (e[0] and re.fullmatch('us-gaap/20[0-9]{2}', tax) and 2008 <= int(tax[-4:]) <= 2024 and usd == 'USD' and not (r['segments'] or r['coreg'])
                    and q == (fp[-1] if metric == 'operating_cash_flow' else '1') and re.fullmatch('[+-]?[0-9]{1,24}(?:[.][0-9]{1,4})?', value)):
                continue
            for i, d in enumerate(e):
                if dday == d.isoformat().replace('-', ''):
                    counters[a, metric, i][tag, tax, q, usd, dday, Decimal(value)] += 1
        need(num_count == cov['num'].get('rows', 0), 'num_count')
    facts = 0
    records_verified = 0
    directions = Counter()
    for row in rows:
        a = row['accession']
        pairs = {}
        for metric in METRICS:
            pair = (row['ytd_cash'] if metric == 'operating_cash_flow' else row['quarterly_pnl'])[metric]
            sides = [counters[a, metric, i] for i in range(2)]
            for i, s in enumerate(('current', 'prior')):
                evidence = pair['candidates'][s]
                observed = {(f['tag'], f['version'], str(f['qtrs']), f['uom'], f['ddate'], Decimal(f['value'])): f['occurrences'] for f in evidence}
                need(len(observed) == len(evidence) and observed == dict(sides[i]), 'candidates')
                facts += len(observed)
            status, pred = pair_result(sides, sample[a][0][0] is not None)
            need(status == pair['status'], 'pair_status')
            if pred:
                for i, s in enumerate(('current', 'prior')):
                    f = pair[s]
                    need(f and (Decimal(f['value']), f['version'], f['tag'], str(f['qtrs']), f['uom']) == (pred[i], *pred[2:]), 'pair_value')
                pairs[metric] = pred
            else:
                need(pair['current'] is None and pair['prior'] is None, 'no_assumption')
        margin = row['quarterly_pnl']['gross_margin']
        sales, gp = pairs.get('sales'), pairs.get('gross_profit')
        if not sales or not gp:
            status = 'missing_pnl_pair'
        elif sales[2] != gp[2]:
            status = 'pnl_taxonomy_mismatch'
        elif min(sales[:2]) <= 0:
            status = 'nonpositive_sales'
        else:
            status = 'usable'
            with localcontext() as ctx:
                ctx.prec = 130
                now, before = (100 * gp[i] / sales[i] for i in range(2))
                expected = tuple(x.quantize(Decimal('0.000001'), ROUND_HALF_EVEN) for x in (now, before, now - before))
                need(expected == tuple(Decimal(margin[k]) for k in ('current_percent', 'prior_percent', 'change_percentage_points')), 'margin_values')
                s = (sales[0] > sales[1]) - (sales[0] < sales[1])
                m = (now > before) - (now < before)
                directions[('down', 'flat', 'up')[s + 1] + '_sales__' + ('down', 'flat', 'up')[m + 1] + '_margin'] += 1
        need(status == margin['status'], 'margin_status')
        if status != 'usable':
            need(all(v is None for k, v in margin.items() if k != 'status'), 'uncomputed_margin')
        full = status == 'usable' and len(pairs) == 3
        need(full == row['usable_all'], 'full_status')
        records_verified += full
    need(records_verified == cov['usable_all_rows'], 'full_total')
    return dict(sample_rows=len(rows), source_facts_matched=facts, usable_all_rows=records_verified,
                sales_margin_direction_counts=dict(sorted(directions.items())), num_rows=num_count)
