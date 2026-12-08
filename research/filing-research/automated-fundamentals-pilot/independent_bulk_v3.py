"""Independent quote-aware NUM audit. Consumes an existing buffer, never downloads.

Uses the reviewed v2 standard ZIP/CSV/Decimal audit for SUB and economics. For NUM,
physical framing/quote flags are checked by a regex and values decoded by stdlib CSV,
not by the v3 extractor or its tests. The original v2 audit file is never edited.
"""
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re


CELL = re.compile(r'"(?:[^\"]|"")*"(?=\t|\Z)|(?!")[^\t]*')
ALLOWED = {'segments', 'coreg', 'footnote'}
COLS = set('adsh tag version ddate qtrs uom segments coreg value footnote'.split())
STATS = ('rows_with_quoted_fields', 'quoted_segments', 'quoted_coreg', 'quoted_footnote',
         'quoted_fields_with_tab', 'quoted_fields_with_literal_quote', 'quoted_empty_fields')
BASE_SHA = '4055efd7649f496fe3480ad73c3d24ea431096868dd18cb19c8f77ccf776a046'
HERE = Path(__file__).resolve().parent


def need(ok, section):
    if not ok:
        raise ValueError(f'independent_v3_{section}')


def physical(raw):
    need(raw.endswith(b'\n') and len(raw) - 1 <= 16 * 1024, 'line_end_or_cap')
    line = raw[:-2] if raw.endswith(b'\r\n') else raw[:-1]
    need(b'\r' not in line and b'\x00' not in line, 'characters')
    return line.decode('utf-8', errors='strict')


def decode_num(line, names):
    if '"' not in line:
        fields = line.split('\t')
        need(len(fields) == len(names), 'row_width')
        return dict(zip(names, fields)), set()
    pos, quoted = 0, set()
    for i, name in enumerate(names):
        m = CELL.match(line, pos)
        need(m is not None, 'quote_framing')
        if m[0].startswith('"'):
            quoted.add(name)
        pos = m.end()
        if i == len(names) - 1:
            need(pos == len(line), 'row_end')
        else:
            need(line[pos:pos+1] == '\t', 'row_width')
            pos += 1
    need(quoted <= ALLOWED, 'quoted_key')
    values = next(csv.reader([line], delimiter='\t', strict=True))
    need(len(values) == len(names), 'csv_row_width')
    return dict(zip(names, values)), quoted


def fact_locators(result):
    out = {}
    for row in result['rows']:
        q = row['quarterly_pnl']
        for p in (q['sales'], q['gross_profit'], row['ytd_cash']['operating_cash_flow']):
            for side in ('current', 'prior'):
                for f in p['candidates'][side]:
                    key = (row['accession'], f['tag'], f['version'], f['ddate'], str(f['qtrs']), f['uom'], Decimal(f['value']))
                    need(key not in out, 'duplicate_locator')
                    out[key] = f['first_num_line']
    return out


def audit(raw, result, frozen_company_list=None):
    source = HERE/'independent_bulk.py'
    data = source.read_bytes()
    need(sha256(data).hexdigest() == BASE_SHA, 'base_hash')
    spec = spec_from_file_location('_private_base_comparison_v3', source)
    base = module_from_spec(spec)
    exec(compile(data, str(source), 'exec'), base.__dict__)
    prior_records = base.records
    prior = result['provenance']
    need(prior['spec_version'] == 'filings-offline-v3' and prior['archive_sha256'] == sha256(raw).hexdigest(), 'archive_identity')
    if frozen_company_list is not None:
        fields = ('cik', 'accession', 'sample_sha256', 'cutoff_day_et')
        keep = lambda rows: [tuple(r[k] for k in fields) for r in rows]
        need(frozen_company_list['archive_sha256'] == prior['archive_sha256'], 'frozen_archive')
        need(keep(frozen_company_list['rows']) == keep(result['rows']), 'frozen_sample')
    counts, surplus = Counter(), Counter()
    observed_first = {}
    expected_first = fact_locators(result)
    targets = {(k[0], k[1]) for k in expected_first}

    def records(z, name):
        if name != 'num.txt':
            yield from prior_records(z, name)
            return
        cap = 16 * 1024 + 2
        with z.open(name) as stream:
            cols = physical(stream.readline(cap)).split('\t')
            need(len(cols) == len(COLS) and set(cols) == COLS, 'header')
            i = 1
            while raw_line := stream.readline(cap):
                i += 1
                row, flags = decode_num(physical(raw_line), cols)
                surplus[raw_line.count(b'\t') - (len(cols) - 1)] += 1
                if flags:
                    counts['rows_with_quoted_fields'] += 1
                    for name in flags:
                        s = row[name]
                        counts[f'quoted_{name}'] += 1
                        counts['quoted_fields_with_tab'] += '\t' in s
                        counts['quoted_fields_with_literal_quote'] += '"' in s
                        counts['quoted_empty_fields'] += not s
                        if name != 'footnote' and s == '':
                            # No quoted empty context participates in v2 independent matching.
                            row[name] = '""'
                if (row['adsh'], row['tag']) in targets and not (row['coreg'] or row['segments']):
                    if re.fullmatch(r'[+-]?[0-9]{1,24}(?:[.][0-9]{1,4})?', row['value']):
                        key = tuple(row[k] for k in ('adsh', 'tag', 'version', 'ddate', 'qtrs', 'uom')) + (Decimal(row['value']),)
                        if key in expected_first:
                            observed_first.setdefault(key, i)
                yield i, row

    base.records = records  # This is a new, private in-memory instance, not a file or shared import.
    checked = base.audit(raw, result)
    need(observed_first == expected_first, 'first_locators')
    installed = prior['num_quoting']
    need({k: counts[k] for k in STATS} == {k: installed[k] for k in STATS}, 'quoting_counts')
    need(sum(surplus.values()) == checked['num_rows'], 'physical_row_count')
    return dict(checked, first_num_lines_verified=len(observed_first),
                num_raw_field_count_deltas=dict(sorted(surplus.items())),
                independently_counted_quoting={k: counts[k] for k in STATS},
                frozen_sample_checked=frozen_company_list is not None)
