"""Pure, offline, one-archive FSDS feasibility extractor. See SPEC.md."""
from calendar import monthrange
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from heapq import nsmallest
from struct import Struct
import re
import zlib


MiB = 1024**2
ARCHIVE_CAP = 192 * MiB
MEMBER_CAP = {'sub.txt': 48 * MiB, 'num.txt': 768 * MiB}
CENTRAL_CAP, MEMBER_COUNT_CAP = 64 * 1024, 64
BLOCK, LINE_CAP = 64 * 1024, 16 * 1024
SUB_ROW_CAP, FACT_CAP = 200_000, 128
START, END = date(2024, 4, 1), date(2024, 7, 1)
ARCHIVE_NAME = '2024q2.zip'
SALT = 'fundamentals-audit-v1'
AUDIT_POSITIONS = (1, 6, 11, 16, 21, 26)
SUB_FIELDS = tuple(('adsh cik name sic countryba stprba cityba zipba bas1 bas2 baph '
                    'countryma stprma cityma zipma mas1 mas2 countryinc stprinc ein '
                    'former changed afs wksi fye form period fy fp filed accepted '
                    'prevrpt detail instance nciks aciks').split())
NUM_FIELDS = tuple('adsh tag version ddate qtrs uom segments coreg value footnote'.split())
# v3: NUM data rows may quote only these free-text columns; a quoted key/value column is fatal.
NUM_QUOTABLE = frozenset(('segments', 'coreg', 'footnote'))
NUM_GRAMMAR = ('single physical line; TAB separator; a field is quoted only if its first character is '
               'a double quote; inside, a doubled quote is one literal quote and TAB is literal; the '
               'closing quote must be followed by TAB or end of line; quotes elsewhere are literal; '
               'quoted fields allowed only in segments/coreg/footnote; header and SUB unquoted as in v2')
SALES = ('RevenueFromContractWithCustomerExcludingAssessedTax', 'SalesRevenueNet', 'Revenues')
METRICS = {'sales': SALES, 'gross_profit': ('GrossProfit',),
           'operating_cash_flow_ytd': ('NetCashProvidedByUsedInOperatingActivities',)}
TAGS = {tag: metric for metric, tags in METRICS.items() for tag in tags}
EOCD = Struct('<4s4H2LH')
CENTRAL = Struct('<4s6H3L5H2L')
LOCAL = Struct('<4s5H3L2H')
DESCRIPTOR = Struct('<3L')
ASCII_NAME = re.compile(rb'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')
LOOKALIKE = re.compile(rb'(?:sub|num)[_.-]*txt', re.ASCII | re.IGNORECASE)
ADSH = re.compile(r'[0-9]{10}-[0-9]{2}-[0-9]{6}')
CIK = re.compile(r'[0-9]{1,10}')
DAY = re.compile(r'[0-9]{8}')
ACCEPTED = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.([0-9]{1,6}))?')
GAAP = re.compile(r'us-gaap/(20[0-9]{2})')
# NUMERIC(28,4), plain decimal only; no exponent, commas, whitespace or sign-only tokens.
NUMBER = re.compile(r'[+-]?[0-9]{1,24}(?:\.[0-9]{1,4})?')


class ExtractError(ValueError):
    """Fatal envelope/schema/limit error; no partial result is returned."""


def _fail(code, member=None, line=None):
    # Only controlled labels and physical line numbers; never echo source text.
    raise ExtractError(':'.join(str(x) for x in (code, member, line) if x is not None)) from None


def _inventory(data):
    """Read bounded central metadata only. Never open an unrelated member."""
    base = max(0, len(data) - EOCD.size - 65535)
    tail = data[base:]
    # Limit work even if the bounded comment contains many fake signatures.
    end = tail.rfind(b'PK\x05\x06', 0, len(tail) - EOCD.size + 4)
    if end < 0 or end + EOCD.size > len(tail):
        _fail('zip_end')
    _, disk, central_disk, local_count, count, size, offset, comment = EOCD.unpack_from(tail, end)
    if (end + EOCD.size + comment != len(tail) or disk or central_disk or local_count != count
            or not 2 <= count <= MEMBER_COUNT_CAP or size > CENTRAL_CAP
            or offset + size != base + end):
        _fail('zip_inventory_bounds')
    out, folded, offsets = {}, set(), set()
    cursor = offset
    for _ in range(count):
        if cursor + CENTRAL.size > offset + size:
            _fail('zip_central_shape')
        (sig, _, needed, flags, method, _, _, crc, packed, unpacked, nlen, xlen, clen,
         start_disk, _, attrs, start) = CENTRAL.unpack_from(data, cursor)
        nstart = cursor + CENTRAL.size
        cursor = nstart + nlen + xlen + clen
        if sig != b'PK\x01\x02' or cursor > offset + size:
            _fail('zip_central_shape')
        raw = data[nstart:nstart + nlen]
        if (not ASCII_NAME.fullmatch(raw) or raw.endswith(b'.') or raw.lower() in folded
                or attrs & 0x10 or ((attrs >> 16) & 0o170000) not in (0, 0o100000)):
            _fail('zip_member_name_or_type')
        name = raw.decode('ascii')
        if LOOKALIKE.match(raw) and name not in MEMBER_CAP:
            _fail('zip_member_name_or_type')
        folded.add(raw.lower())
        if (start_disk or flags & ~0x080E or start in offsets or start + LOCAL.size > offset
                or packed == 0xffffffff or unpacked == 0xffffffff):
            _fail('zip_member_flags_or_bounds')
        offsets.add(start)
        if name in MEMBER_CAP:
            if (needed > 20 or method not in (0, 8) or (method == 0 and flags & 6)
                    or unpacked > MEMBER_CAP[name] or packed > ARCHIVE_CAP
                    or start + LOCAL.size + packed > offset):
                _fail('zip_selected_size_or_method', name)
            out[name] = (raw, needed, flags, method, crc, packed, unpacked, start)
    if cursor != offset + size or set(out) != set(MEMBER_CAP) or min(offsets) != 0:
        _fail('zip_required_members')
    ordered = sorted(offsets)
    bounds = dict(zip(ordered, ordered[1:] + [offset]))
    return {name: meta + (bounds[meta[-1]],) for name, meta in out.items()}


def _payload(data, name, meta):
    raw, needed, flags, method, crc, packed, size, start, bound = meta
    if start + LOCAL.size > bound:
        _fail('zip_local_shape', name)
    (sig, local_needed, local_flags, local_method, _, _, local_crc, local_packed,
     local_size, nlen, xlen) = LOCAL.unpack_from(data, start)
    nstart = start + LOCAL.size
    begin = nstart + nlen + xlen
    finish = begin + packed
    if (sig != b'PK\x03\x04' or (local_needed, local_flags, local_method) != (needed, flags, method)
            or nlen != len(raw) or data[nstart:nstart + nlen] != raw or finish > bound):
        _fail('zip_local_shape', name)
    if flags & 8:
        if (local_crc, local_packed, local_size) not in ((0, 0, 0), (crc, packed, size)):
            _fail('zip_local_descriptor', name)
        remainder = bound - finish
        if remainder == DESCRIPTOR.size + 4 and data[finish:finish + 4] == b'PK\x07\x08':
            finish_descriptor = finish + 4
        elif remainder == DESCRIPTOR.size:
            finish_descriptor = finish
        else:
            _fail('zip_local_descriptor', name)
        if DESCRIPTOR.unpack_from(data, finish_descriptor) != (crc, packed, size):
            _fail('zip_local_descriptor', name)
    elif finish != bound or (local_crc, local_packed, local_size) != (crc, packed, size):
        _fail('zip_local_sizes', name)
    if method == 0 and packed != size:
        _fail('zip_stored_sizes', name)

    total, check, pos = 0, 0, begin
    decoder = zlib.decompressobj(-15) if method == 8 else None
    pending = b''
    drain = False
    while pos < finish or pending or drain:
        if not pending and pos < finish:
            stop = min(pos + BLOCK, finish)
            pending, pos = data[pos:stop], stop
        if decoder is None:
            block, pending = pending, b''
        else:
            try:
                # Ask for one extra byte at the declared limit, to catch forged sizes.
                block = decoder.decompress(pending, min(BLOCK, size - total + 1))
            except zlib.error:
                _fail('zip_deflate', name)
            pending = decoder.unconsumed_tail
            drain = bool(block) and not decoder.eof
            if decoder.unused_data or (decoder.eof and (pending or pos != finish)):
                _fail('zip_deflate_trailing_data', name)
        total += len(block)
        if total > size or total > MEMBER_CAP[name]:
            _fail('zip_inflated_size', name)
        check = zlib.crc32(block, check)
        if block:
            yield block
    if (decoder is not None and not decoder.eof) or total != size or check != crc:
        _fail('zip_crc_size_or_truncation', name)


def _split_quoted(text, name, line):
    """One physical line -> (fields, quoted flags). Never reads past this line (no stitching)."""
    fields, quoted, i, n = [], [], 0, len(text)
    while True:
        if text.startswith('"', i):
            parts, j = [], i + 1
            while True:
                k = text.find('"', j)
                if k < 0:
                    # Unclosed quote, including a field that would continue on a later line.
                    _fail('tsv_quote_unclosed', name, line)
                parts.append(text[j:k])
                if not text.startswith('"', k + 1):
                    break
                parts.append('"')  # Doubled quote is one literal quote.
                j = k + 2
            fields.append(''.join(parts))
            quoted.append(True)
            i = k + 1
            if i == n:
                return fields, quoted
            if text[i] != '\t':
                _fail('tsv_quote_trailing', name, line)
            i += 1
        else:
            k = text.find('\t', i)
            fields.append(text[i:] if k < 0 else text[i:k])
            quoted.append(False)
            if k < 0:
                return fields, quoted
            i = k + 1


def _records(data, name, meta, schema, quotable=None):
    """Strict UTF-8 physical TSV, one record per physical line, no multiline fields.

    quotable=None (SUB): exactly v2, no quote interpretation; yields (line, row).
    quotable=set (NUM): data rows containing a double quote use _split_quoted; yields
    (line, row, names of quoted columns). Headers are never quote-decoded.
    """
    carry, line, order = b'', 0, None
    for block in _payload(data, name, meta):
        lines = (carry + block).split(b'\n')
        carry = lines.pop()
        for raw in lines:
            line += 1
            if len(raw) > LINE_CAP:
                _fail('tsv_line_cap', name, line)
            if raw.endswith(b'\r'):
                raw = raw[:-1]
            if b'\x00' in raw or b'\r' in raw:
                _fail('tsv_control_character', name, line)
            try:
                text = raw.decode('utf-8')
            except UnicodeDecodeError:
                _fail('tsv_utf8', name, line)
            flags = None
            if order is None or quotable is None or '"' not in text:
                fields = text.split('\t')
            else:
                fields, flags = _split_quoted(text, name, line)
            if order is None:
                if len(fields) != len(schema) or set(fields) != set(schema):
                    _fail('tsv_schema', name, line)
                order = tuple(fields.index(key) for key in schema)
            elif len(fields) != len(schema):
                _fail('tsv_width', name, line)
            elif quotable is None:
                yield line, tuple(fields[i] for i in order)
            else:
                names = frozenset(key for key, i in zip(schema, order) if flags and flags[i])
                if names - quotable:
                    _fail('tsv_quoted_key_field', name, line)
                yield line, tuple(fields[i] for i in order), names
        if len(carry) > LINE_CAP:
            _fail('tsv_line_cap', name, line + 1)
    if carry or order is None:
        _fail('tsv_unterminated_or_missing_header', name, line + 1)


def _date(text):
    if DAY.fullmatch(text):
        try:
            return date(int(text[:4]), int(text[4:6]), int(text[6:]))
        except ValueError:
            pass
    return None


def _accepted(text):
    match = ACCEPTED.fullmatch(text)
    if match is not None:
        try:
            # Pad exactly to microseconds; don't depend on fromisoformat's fraction grammar.
            fraction = (match[1] or '').ljust(6, '0')
            return datetime.fromisoformat(text[:19]).replace(microsecond=int(fraction))
        except ValueError:
            pass
    return None


def _month_end(year, month):
    return date(year, month, monthrange(year, month)[1])


def _periods(period):
    current_end = _month_end(period.year, period.month)
    previous_end = period.replace(day=1) - timedelta(days=1) if period.year > 1 or period.month > 1 else None
    a, b = (current_end - period).days, (period - previous_end).days if previous_end else 99
    if a == b:
        return 'rounding_tie', None, None
    if min(a, b) > 7:
        return 'rounding_outside_7_days', None, None
    target = current_end if a < b else previous_end
    if target.year == 1:
        return 'prior_month_end_unavailable', None, None
    return 'matched_month_end', target, _month_end(target.year - 1, target.month)


def _freeze(records):
    exclusions, seen, by_accession, source_ciks = Counter(), {}, {}, set()
    total = 0
    for line, row in records:
        total += 1
        if total > SUB_ROW_CAP:
            _fail('sub_row_cap', 'sub.txt', line)
        adsh, cik, _, sic = row[:4]
        form, raw_period, _, fp, raw_filed, raw_accepted = row[25:31]
        valid_adsh = ADSH.fullmatch(adsh) is not None
        valid_cik = CIK.fullmatch(cik) is not None and int(cik) > 0
        if valid_cik:
            cik = cik.zfill(10)
            source_ciks.add(cik)
        # Any duplicate valid accession poisons that join, including otherwise-ineligible rows.
        if valid_adsh and adsh in seen:
            first_reason = seen[adsh]
            if first_reason != 'duplicate_accession':
                if first_reason is not None:
                    exclusions[first_reason] -= 1
                by_accession.pop(adsh, None)
                exclusions['duplicate_accession'] += 1
                seen[adsh] = 'duplicate_accession'
            exclusions['duplicate_accession'] += 1
            continue
        if not valid_adsh or not valid_cik:
            reason = 'invalid_identifier'
        elif re.fullmatch(r'[0-9]{4}', sic) is None:
            reason = 'missing_or_invalid_sic'
        elif not 2800 <= int(sic) <= 2829:
            reason = 'outside_sic'
        elif form != '10-Q':
            reason = 'not_original_10q'
        else:
            filed, accepted, period = _date(raw_filed), _accepted(raw_accepted), _date(raw_period)
            if filed is None or accepted is None:
                reason = 'invalid_filed_or_accepted'
            elif not (START <= filed < END and START <= accepted.date() < END):
                reason = 'outside_window'
            elif period is None or period > min(filed, accepted.date()):
                reason = 'invalid_period'
            elif fp not in ('Q1', 'Q2', 'Q3'):
                reason = 'invalid_fiscal_quarter'
            else:
                cutoff = max(filed, accepted.date())
                seen[adsh] = None
                by_accession[adsh] = ((cutoff, accepted, adsh), cik, sic, fp, period, filed, line, raw_accepted)
                continue
        if valid_adsh:
            seen[adsh] = reason
        exclusions[reason] += 1

    earliest = {}
    for entry in by_accession.values():
        key, cik = entry[:2]
        if cik not in earliest or key < earliest[cik][0]:
            earliest[cik] = entry
    exclusions['later_eligible_same_cik'] = len(by_accession) - len(earliest)
    def ranked():
        for cik, entry in earliest.items():
            adsh = entry[0][2]
            digest = sha256(f'{SALT}|{cik}|{adsh}'.encode('utf-8')).hexdigest()
            yield digest, cik, adsh, entry

    sample = {}
    for pos, (digest, cik, adsh, entry) in enumerate(nsmallest(30, ranked()), 1):
        (cutoff, _, _), _, sic, fp, period, filed, line, accepted_text = entry
        rounding, current, prior = _periods(period)
        row = dict(sample_position=pos, sample_sha256=digest, cik=cik, accession=adsh,
                   form='10-Q', sic=sic, fiscal_period=fp, filed_et=filed.isoformat(),
                   accepted_et=accepted_text, cutoff_day_et=cutoff.isoformat(), period=period.isoformat(),
                   period_alignment=rounding, current_month_end=current.isoformat() if current else None,
                   prior_month_end=prior.isoformat() if prior else None, listing_status='unknown',
                   sub_line=line, original_filing_directory_unverified=(
                       f"/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/"))
        dates = {} if current is None else {_compact(current): 'current', _compact(prior): 'prior'}
        sample[adsh] = (row, dates, {}, {metric: Counter() for metric in METRICS})
    return sample, dict(sub_rows=total, sub_identifiable_ciks=len(source_ciks),
                        eligible_original_sub_rows=len(by_accession), eligible_distinct_ciks=len(earliest),
                        eligible_ciks_outside_sample=max(0, len(earliest) - 30),
                        sub_exclusions=dict(sorted((key, n) for key, n in exclusions.items() if n)))


def _compact(d):
    return d.isoformat().replace('-', '')


def _num(records, sample, framing):
    counts = Counter()
    for line, fields, quoted in records:
        adsh, tag, version, ddate, qtrs, uom, segments, coreg, value, _ = fields
        counts['rows'] += 1
        if quoted:
            # Framing receipt only (reported in provenance); does not alter any row decision.
            framing['rows_with_quoted_fields'] += 1
            for key in sorted(quoted):
                text = fields[NUM_FIELDS.index(key)]
                framing[f'quoted_{key}'] += 1
                framing['quoted_fields_with_tab'] += '\t' in text
                framing['quoted_fields_with_literal_quote'] += '"' in text
                framing['quoted_empty_fields'] += not text
        if adsh not in sample:
            counts['not_sampled'] += 1
            continue
        metric = TAGS.get(tag)
        if metric is None:
            counts['non_target_tag'] += 1
            continue
        row, dates, facts, rejected = sample[adsh]
        year = GAAP.fullmatch(version)
        expected = row['fiscal_period'][1] if metric == 'operating_cash_flow_ytd' else '1'
        if year is None or not 2008 <= int(year[1]) <= 2024:
            reason = 'non_accepted_taxonomy'
        elif uom != 'USD':
            reason = 'non_usd'
        elif segments or coreg or 'segments' in quoted or 'coreg' in quoted:
            # A quoted context column, even quoted-empty "", is never treated as blank context.
            reason = 'not_consolidated_context'
        elif qtrs != expected:
            reason = 'wrong_duration'
        elif ddate not in dates:
            parsed = _date(ddate)
            if parsed is None:
                reason = 'invalid_ddate'
            elif parsed != _month_end(parsed.year, parsed.month):
                reason = 'not_month_end_ddate'
            else:
                reason = 'other_ddate' if dates else 'unresolved_target_dates'
        elif not value:
            reason = f'{dates[ddate]}_blank_value'
        elif NUMBER.fullmatch(value) is None:
            reason = f'{dates[ddate]}_invalid_value'
        else:
            parsed_value = Decimal(value)
            if not parsed_value.is_finite():
                _fail('internal_nonfinite', 'num.txt', line)
            key = (tag, version, ddate, qtrs, uom, parsed_value)
            receipt = facts.get(key)
            if receipt is None:
                if len(facts) >= FACT_CAP:
                    _fail('num_distinct_fact_cap', 'num.txt', line)
                facts[key] = [line, 1]
                counts['unique_eligible_facts'] += 1
            else:
                receipt[1] += 1
                counts['identical_fact_repeat'] += 1
            continue
        counts[reason] += 1
        rejected[metric][reason] += 1
    return dict(sorted(counts.items()))


def _decimal(value):
    if not value:
        return '0'
    text = format(value, 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


def _pair(metric, dates, facts, rejected):
    evidence = {'current': [], 'prior': []}
    groups = {'current': {}, 'prior': {}}
    for (tag, version, ddate, qtrs, uom, number), (line, occurrences) in sorted(facts.items()):
        if TAGS[tag] != metric:
            continue
        side = dates[ddate]
        context = (tag, version, qtrs, uom)
        candidate = dict(tag=tag, version=version, ddate=ddate, qtrs=int(qtrs), uom=uom,
                         segments='', coreg='', value=_decimal(number), first_num_line=line,
                         occurrences=occurrences)
        groups[side].setdefault(context, []).append(candidate)
        evidence[side].append(candidate)
    current, prior = groups['current'], groups['prior']
    shared = current.keys() & prior.keys()
    c_values = {item['value'] for item in evidence['current']}
    p_values = {item['value'] for item in evidence['prior']}
    c = p = None
    if not dates:
        status = 'unresolved_period'
    elif len(c_values) > 1 or len(p_values) > 1:
        status = 'conflicting_values'
    elif not current or not prior:
        status = 'missing_both' if not (current or prior) else ('missing_current' if not current else 'missing_prior')
    elif not shared:
        status = 'no_comparable_context'
    elif len(shared) > 1:
        status = 'ambiguous_context'
    else:
        status = 'usable'
        context = next(iter(shared))
        c, p = current[context][0], prior[context][0]
    return dict(status=status, current=c, prior=p, candidates=evidence,
                rejected_num_rows=dict(sorted(rejected.items())))


def _rounded_pp(value):
    # Exact rational rounding, half-even, independent of caller Decimal context.
    units = round(value * 10**6)
    whole, frac = divmod(abs(units), 10**6)
    return f"{'-' if units < 0 else ''}{whole}.{frac:06d}"


def _margin(sales, gross):
    fields = dict(current_percent=None, prior_percent=None, change_percentage_points=None)
    if sales['status'] != 'usable' or gross['status'] != 'usable':
        return dict(status='missing_pnl_pair', **fields)
    if any(sales[side]['version'] != gross[side]['version'] for side in ('current', 'prior')):
        return dict(status='pnl_taxonomy_mismatch', **fields)
    rc, rp = (Fraction(sales[side]['value']) for side in ('current', 'prior'))
    if min(rc, rp) <= 0:
        return dict(status='nonpositive_sales', **fields)
    gc, gp = (Fraction(gross[side]['value']) for side in ('current', 'prior'))
    mc, mp = 100 * gc / rc, 100 * gp / rp
    return dict(status='usable', current_percent=_rounded_pp(mc), prior_percent=_rounded_pp(mp),
                change_percentage_points=_rounded_pp(mc - mp))


def extract(archive_bytes):
    """Return a JSON-compatible {rows, coverage, provenance}; no I/O or transport."""
    if type(archive_bytes) is not bytes:
        raise TypeError('archive_bytes must be bytes')
    if not EOCD.size <= len(archive_bytes) <= ARCHIVE_CAP:
        _fail('archive_size')
    members = _inventory(archive_bytes)
    sample, coverage = _freeze(_records(archive_bytes, 'sub.txt', members['sub.txt'], SUB_FIELDS))
    # Freeze is complete before even opening the NUM local header or payload.
    framing = Counter()
    coverage['num'] = _num(_records(archive_bytes, 'num.txt', members['num.txt'], NUM_FIELDS, NUM_QUOTABLE),
                           sample, framing)
    rows = []
    per_metric = {metric: Counter() for metric in (*METRICS, 'gross_margin')}
    for row, dates, facts, rejected in sample.values():
        pairs = {metric: _pair(metric, dates, facts, rejected[metric]) for metric in METRICS}
        margin = _margin(pairs['sales'], pairs['gross_profit'])
        for metric, pair in (*pairs.items(), ('gross_margin', margin)):
            per_metric[metric][pair['status']] += 1
        row['quarterly_pnl'] = dict(sales=pairs['sales'], gross_profit=pairs['gross_profit'], gross_margin=margin)
        row['ytd_cash'] = dict(operating_cash_flow=pairs['operating_cash_flow_ytd'])
        row['usable_all'] = all(pair['status'] == 'usable' for pair in (*pairs.values(), margin))
        rows.append(row)
    usable = sum(row['usable_all'] for row in rows)
    coverage.update(sampled_rows=len(rows), usable_all_rows=usable,
                    metric_status_counts={metric: dict(sorted(counts.items())) for metric, counts in per_metric.items()},
                    usable_all_over_sample={'numerator': usable, 'denominator': len(rows)},
                    usable_all_over_source_eligible_ciks={'numerator': usable, 'denominator': coverage['eligible_distinct_ciks']},
                    sample_over_source_sub_rows={'numerator': len(rows), 'denominator': coverage['sub_rows']},
                    original_audit_positions=[dict(position=pos, accession=(rows[pos - 1]['accession'] if pos <= len(rows) else None))
                                              for pos in AUDIT_POSITIONS])
    framing_keys = ('rows_with_quoted_fields', 'quoted_segments', 'quoted_coreg', 'quoted_footnote',
                    'quoted_fields_with_tab', 'quoted_fields_with_literal_quote', 'quoted_empty_fields')
    provenance = dict(spec_version='filings-offline-v3', expected_archive=ARCHIVE_NAME,
                      num_quoting=dict(grammar=NUM_GRAMMAR, **{key: framing[key] for key in framing_keys}),
                      archive_identity='not_authenticated_by_extractor', archive_bytes=len(archive_bytes),
                      archive_sha256=sha256(archive_bytes).hexdigest(),
                      opened_members=['sub.txt', 'num.txt'],
                      source_columns={'sub.txt': ['adsh', 'cik', 'sic', 'form', 'period', 'fp', 'filed', 'accepted'],
                                      'num.txt': list(NUM_FIELDS[:-1])},
                      sample_seed=SALT, timezone_assumption='America/New_York',
                      listing_evidence='not_checked', original_filings='not_checked')
    return dict(rows=rows, coverage=coverage, provenance=provenance)
