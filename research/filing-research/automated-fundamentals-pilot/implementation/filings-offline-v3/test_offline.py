"""Offline tests / deterministic invented archive generator; run with -I -B."""
from collections import Counter
from decimal import localcontext
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
from struct import pack_into
from unittest import TestCase, main, mock
import json
import sys
import warnings
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED


ROOT = Path(__file__).resolve().parent
SPEC = spec_from_file_location('offline_extractor_under_test', ROOT / 'extractor.py')
X = module_from_spec(SPEC)
SPEC.loader.exec_module(X)
# Byte-identical copy of immutable v2 (SHA-256 2a62be21...), used only as a parity/regression oracle.
BASE_SPEC = spec_from_file_location('baseline_v2_extractor', ROOT / 'baseline_v2_extractor.py')
B = module_from_spec(BASE_SPEC)
BASE_SPEC.loader.exec_module(B)
V2_SHA256 = '2a62be21fa6dc190874421e5b7839f6cd24136d97de55047c0f4ff527f252d6b'
SH = ('adsh cik name sic countryba stprba cityba zipba bas1 bas2 baph countryma stprma '
      'cityma zipma mas1 mas2 countryinc stprinc ein former changed afs wksi fye form period '
      'fy fp filed accepted prevrpt detail instance nciks aciks').split()
NH = 'adsh tag version ddate qtrs uom segments coreg value footnote'.split()
SALES, ALT, GP, CF = ('RevenueFromContractWithCustomerExcludingAssessedTax', 'SalesRevenueNet',
                      'GrossProfit', 'NetCashProvidedByUsedInOperatingActivities')


def adsh(i, serial=1):
    return f'{9900000000 + i}-24-{serial:06d}'


def sub(i=1, serial=1, **fields):
    return dict(dict(adsh=adsh(i, serial), cik=str(9900000000+i), name='INVENTED ONLY',
                     sic='2800', form='10-Q', period='20240330', filed='20240401',
                     accepted='2024-04-01 11:17:00', fp='Q2', fy='2024'), **fields)


def num(i=1, tag=SALES, side='current', value='10', **fields):
    return dict(dict(adsh=adsh(i), tag=tag, ddate='20240331' if side == 'current' else '20230331',
                     version='us-gaap/2024', qtrs='2' if tag == CF else '1', uom='USD', value=value), **fields)


def pair(i, tag, c, p, **fields):
    return [num(i, tag, 'current', c, **fields), num(i, tag, 'prior', p, **fields)]


def tsv(headers, rows, sep='\n'):
    return (sep.join(['\t'.join(headers), *('\t'.join(row.get(h, '') for h in headers) for row in rows)]) + sep).encode('utf-8')


class NonSeekable(BytesIO):
    def seekable(self):
        return False

    def seek(self, *args):
        raise OSError('fixture: not seekable')


def zipped(entries, method=ZIP_STORED, descriptor=False):
    data = NonSeekable() if descriptor else BytesIO()
    with warnings.catch_warnings(), ZipFile(data, 'w') as archive:
        warnings.simplefilter('ignore', UserWarning)
        for name, body in entries:
            info = ZipInfo(name, (2024, 7, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, body, compress_type=method)
    return data.getvalue()


def tables(subs, nums):
    return [('sub.txt', tsv(SH, subs)), ('num.txt', tsv(NH, nums))]


def source():
    # 35 eligible issuers; first one has a later duplicate-CIK filing, not a duplicate accession.
    subs = [sub(i) for i in range(1, 36)] + [sub(1, 2, filed='20240402')]
    subs += [sub(51, sic='2830'), sub(52, sic='2799'), sub(53, form='10-Q/A'),
             sub(54, filed='20240701'), sub(55, accepted='2024-07-01 00:00:00'),
             sub(56, filed='20240331'), sub(57, accepted='2024-03-31 23:59:59'),
             sub(58, period='20240230'), sub(59, fp='Q4'), sub(60, sic=''),
             sub(61, filed='20240630', accepted='2024-06-30 23:59:59', sic='2829'),
             sub(62, filed='20240631'), sub(63), sub(63, form='10-K'), sub(64, cik='0')]
    # Only one issuer is usable, irrespective of how many other issuers lack NUM.
    nums = pair(1, SALES, '20', '10') + pair(1, GP, '3', '2') + pair(1, CF, '-2', '-2')
    nums += [num(1, value='20.0000'), num(52), num(1, CF, value='10000', qtrs='1'),
             num(1, tag='UnrelatedInventedTag')]
    return subs, nums


def ambiguities():
    subs = [sub(i) for i in range(1, 8)]
    subs[4] = sub(5, period='20240315')  # leap-Feb end and March end: 15 vs 16, too far
    subs[5] = sub(6, period='20240301')  # nearest is Feb 29, prior Feb 28
    subs[6] = sub(7, period='20240415', filed='20240501', accepted='2024-05-01 00:00:03')  # tie
    nums = pair(1, SALES, '10', '7') + [num(1, value='100', tag=ALT)]
    nums += pair(2, SALES, '10', '7') + pair(2, ALT, '10', '7')
    nums += [num(3, value='10'), num(3, side='prior', value='6', version='us-gaap/2023')]
    nums += pair(4, SALES, '0', '-1') + pair(4, GP, '1', '1')
    nums += [num(6, ddate='20240229'), num(6, side='prior', ddate='20230228', value='4')]
    return subs, nums


def fractional():
    day = '2024-06-30 '
    def filing(i, serial, stamp):
        return sub(i, serial, filed='20240630', accepted=stamp)
    return [filing(1, 1, day + '12:00:00.09'), filing(1, 2, day + '12:00:00.009'),
            filing(2, 2, day + '12:00:00.100000'), filing(2, 1, day + '12:00:00.1'),
            filing(3, 1, day + '23:59:59.999999'), filing(4, 1, '2024-07-01 00:00:00.000000'),
            filing(5, 1, day + '23:59:59.9999999'), filing(6, 1, day + '23:59:59.')]


QSEG = '"ProductAxis=InventedOnly\tMember;"'  # quoted segments with an embedded TAB


def quoted_target():
    """Invented analogue of the observed shape: unquoted segment row, then a quoted-TAB segment row."""
    nums = [num(1, SALES, 'current', '555', segments='ProductAxis=InventedOnly;'),  # line 2
            num(1, SALES, 'current', '777', segments=QSEG),  # line 3: v2 width failure
            num(1, SALES, 'current', '20'),  # line 4: adjacent consolidated neighbour
            num(1, SALES, 'prior', '10'),
            num(1, GP, 'current', '3'),
            num(1, GP, 'prior', '2', footnote='"Invented\tnote with ""quotes"""'),
            num(1, CF, 'current', '-2'), num(1, CF, 'prior', '-2'),
            num(1, SALES, 'prior', '888', segments='""'),  # quoted empty: must not become consolidated
            num(1, GP, 'current', '666', segments='"A""B"'),
            num(1, GP, 'prior', '444', coreg='"Invented Guarantor\tLLC"'),
            num(1, CF, 'current', '333', coreg='""'),
            num(1, SALES, 'current', '20', footnote='""'),  # identical repeat, quoted empty footnote
            num(2, SALES, 'current', '5', segments=QSEG), num(2, SALES, 'current', '5'),
            num(2, SALES, 'prior', '4'),
            num(77, 'UnrelatedInventedTag', footnote='"x\ty"')]
    return [sub(1), sub(2)], nums


def malformed(raw_line):
    """Valid rows, then one raw invented NUM line (already TSV-encoded), then a valid row."""
    good = tsv(NH, pair(1, SALES, '20', '10')).decode('utf-8')
    tail = tsv(NH, [num(1, GP, 'current', '3')]).decode('utf-8').split('\n', 1)[1]
    return zipped([('sub.txt', tsv(SH, [sub()])), ('num.txt', (good + raw_line + '\n' + tail).encode('utf-8'))])


def raw_num(**fields):
    row = dict(num(1, GP, 'prior', '2'), **fields)
    return '\t'.join(row.get(h, '') for h in NH)


BAD_LINES = {  # fixture name -> (raw line at physical line 4, expected error)
    'invented-quote-unclosed.zip': (raw_num(segments='"Axis=A\tB'), 'tsv_quote_unclosed:num.txt:4'),
    'invented-quote-multiline.zip': (raw_num(segments='"Axis=A\nB"'), 'tsv_quote_unclosed:num.txt:4'),
    'invented-quote-trailing-text.zip': (raw_num(segments='"Axis=A"B'), 'tsv_quote_trailing:num.txt:4'),
    'invented-quote-extra-trailing-field.zip': (raw_num(segments=QSEG) + '\t', 'tsv_width:num.txt:4'),
    'invented-quoted-key-field.zip': (raw_num(value='"2"'), 'tsv_quoted_key_field:num.txt:4'),
}


def fixtures():
    out = {'invented-coverage.zip': zipped(tables(*source()) + [('tag.txt', b'NOT A TABLE; DO NOT OPEN')]),
           'invented-ambiguity.zip': zipped(tables(*ambiguities())),
           'invented-fractional-acceptance.zip': zipped(tables(fractional(), [])),
           'invented-wrong-num-schema.zip': zipped([('sub.txt', tsv(SH, [sub()])),
                                                   ('num.txt', tsv([h for h in NH if h != 'segments'], []))]),
           'invented-quoted-segments-tab.zip': zipped(tables(*quoted_target()))}
    out.update((name, malformed(line)) for name, (line, _) in BAD_LINES.items())
    return out


def row_map(result):
    return {r['accession']: r for r in result['rows']}


class Extraction(TestCase):
    def test_frozen_hash_sample_and_no_replacement(self):
        blob = (ROOT / 'invented-coverage.zip').read_bytes()
        result = X.extract(blob)
        expected = sorted((sha256(f'fundamentals-audit-v1|{9900000000+i}|{adsh(i)}'.encode()).hexdigest(), adsh(i))
                          for i in (*range(1, 36), 61))[:30]
        self.assertEqual([(r['sample_sha256'], r['accession']) for r in result['rows']], expected)
        cov = result['coverage']
        self.assertEqual((cov['sub_rows'], cov['eligible_original_sub_rows'], cov['eligible_distinct_ciks'],
                          cov['eligible_ciks_outside_sample'], cov['sampled_rows']), (51, 37, 36, 6, 30))
        self.assertEqual(cov['usable_all_over_source_eligible_ciks'], {'numerator': 1, 'denominator': 36})
        self.assertEqual(cov['sub_exclusions'], dict(outside_sic=2, not_original_10q=1, outside_window=4,
                         invalid_period=1, invalid_fiscal_quarter=1, missing_or_invalid_sic=1,
                         invalid_filed_or_accepted=1, duplicate_accession=2, invalid_identifier=1,
                         later_eligible_same_cik=1))
        self.assertEqual([x['accession'] for x in cov['original_audit_positions']],
                         [expected[i-1][1] for i in (1, 6, 11, 16, 21, 26)])
        r = row_map(result)[adsh(1)]
        self.assertEqual(r['listing_status'], 'unknown')
        self.assertEqual(r['original_filing_directory_unverified'], '/Archives/edgar/data/9900000001/990000000124000001/')
        self.assertEqual(r['quarterly_pnl']['sales']['current']['occurrences'], 2)
        self.assertEqual(r['quarterly_pnl']['sales']['current']['first_num_line'], 2)
        self.assertEqual(r['quarterly_pnl']['gross_margin'], dict(status='usable', current_percent='15.000000',
                          prior_percent='20.000000', change_percentage_points='-5.000000'))
        self.assertEqual(r['ytd_cash']['operating_cash_flow']['current']['value'], '-2')
        self.assertEqual(r['ytd_cash']['operating_cash_flow']['prior']['value'], '-2')
        self.assertEqual(r['ytd_cash']['operating_cash_flow']['rejected_num_rows'], {'wrong_duration': 1})
        self.assertEqual(result['provenance']['archive_sha256'], sha256(blob).hexdigest())
        self.assertNotIn('INVENTED ONLY', json.dumps(result))
        self.assertEqual(X.extract(blob), result)

    def test_temporal_order_window_and_cik_padding(self):
        subs = [sub(1, 2, filed='20240404', accepted='2024-04-01 00:00:00', cik='7'),
                sub(1, 3, filed='20240401', accepted='2024-04-03 00:00:00', cik='0000000007'),
                sub(1, 4, filed='20240403', accepted='2024-04-01 14:00:00', cik='7', prevrpt='1'),
                sub(1, 5, filed='20240403', accepted='2024-04-01 14:00:00', cik='7'),
                sub(2, filed='20240630', accepted='2024-06-30 23:59:59', sic='2829'),
                sub(3, accepted='2024-04-01 12:00:00Z'), sub(4, period='20240402')]
        rows = row_map(X.extract(zipped(tables(subs, []))))
        self.assertEqual(set(rows), {adsh(1, 4), adsh(2)})
        self.assertEqual(rows[adsh(1, 4)]['cik'], '0000000007')
        self.assertEqual(rows[adsh(1, 4)]['cutoff_day_et'], '2024-04-03')
        self.assertEqual(rows[adsh(2)]['cutoff_day_et'], '2024-06-30')

    def test_fractional_same_second_rank_and_raw_stamp(self):
        result = X.extract((ROOT / 'invented-fractional-acceptance.zip').read_bytes())
        self.assertEqual(result['provenance']['spec_version'], 'filings-offline-v3')
        rows = row_map(result)
        self.assertIn(adsh(1, 2), rows)  # .009 is earlier than .09 despite the larger accession.
        self.assertNotIn(adsh(1, 1), rows)
        self.assertEqual(rows[adsh(1, 2)]['accepted_et'], '2024-06-30 12:00:00.009')
        self.assertIn(adsh(2, 1), rows)  # .1 and .100000 are the same instant; use accession.
        self.assertNotIn(adsh(2, 2), rows)
        self.assertEqual(rows[adsh(2, 1)]['accepted_et'], '2024-06-30 12:00:00.1')
        self.assertEqual(result['coverage']['sub_exclusions']['later_eligible_same_cik'], 2)

    def test_fractional_quarter_end_is_exclusive_at_july_midnight(self):
        result = X.extract((ROOT / 'invented-fractional-acceptance.zip').read_bytes())
        rows = row_map(result)
        self.assertEqual(rows[adsh(3)]['accepted_et'], '2024-06-30 23:59:59.999999')
        self.assertEqual(rows[adsh(3)]['cutoff_day_et'], '2024-06-30')
        self.assertNotIn(adsh(4), rows)
        self.assertNotIn(adsh(5), rows)
        self.assertNotIn(adsh(6), rows)
        self.assertEqual(result['coverage']['sub_exclusions']['outside_window'], 1)
        self.assertEqual(result['coverage']['sub_exclusions']['invalid_filed_or_accepted'], 2)

    def test_acceptance_fraction_widths_and_no_timezone(self):
        start = '2024-04-01 00:00:00'
        self.assertEqual(X._accepted(start).microsecond, 0)
        for width in range(1, 7):
            fragment = '123456'[:width]
            self.assertEqual(X._accepted(start + '.' + fragment).microsecond, int(fragment.ljust(6, '0')))
        for suffix in ('.', '.1234567', ',12', '.123Z', '.123-04:00', '.123 ', '.１２'):
            self.assertIsNone(X._accepted(start + suffix))

    def test_ambiguity_february_and_unresolved_rounding(self):
        result = X.extract((ROOT / 'invented-ambiguity.zip').read_bytes())
        rows = row_map(result)
        sales = [rows[adsh(i)]['quarterly_pnl']['sales'] for i in range(1, 8)]
        self.assertEqual([s['status'] for s in sales], ['conflicting_values', 'ambiguous_context',
                         'no_comparable_context', 'usable', 'unresolved_period', 'usable', 'unresolved_period'])
        self.assertEqual({x['value'] for x in sales[0]['candidates']['current']}, {'10', '100'})
        self.assertIsNone(sales[0]['current'])
        self.assertEqual(rows[adsh(4)]['quarterly_pnl']['gross_margin']['status'], 'nonpositive_sales')
        self.assertEqual(rows[adsh(5)]['period_alignment'], 'rounding_outside_7_days')
        self.assertEqual(rows[adsh(6)]['prior_month_end'], '2023-02-28')
        self.assertEqual(rows[adsh(7)]['period_alignment'], 'rounding_tie')
        self.assertEqual([x['position'] for x in result['coverage']['original_audit_positions'] if x['accession']], [1, 6])

    def test_policy_rejections_and_same_accession(self):
        rejects = [num(value='NaN'), num(value='1e2'), num(value='Infinity'), num(value=' '), num(value=''),
                   num(uom='USD '), num(uom='EUR'), num(segments='A:B'), num(coreg=' '),
                   num(qtrs='01'), num(version=adsh(1)), num(version='us-gaap/2025'), num(version='ifrs-full/2024'),
                   num(ddate='20240330'), num(ddate='20240230'), num(ddate='20240430'), num(ddate='20230330'),
                   num(side='prior', adsh=adsh(1, 2)), num(side='prior', adsh=adsh(2)), num(value='1.00001')]
        nums = [num(value='-0.00'), num(value='0'), *rejects]
        result = X.extract(zipped(tables([sub(), sub(1, 2, filed='20240501')], nums)))
        sales = result['rows'][0]['quarterly_pnl']['sales']
        self.assertEqual(sales['status'], 'missing_prior')
        self.assertEqual(sales['candidates']['current'][0]['value'], '0')
        self.assertEqual(sales['candidates']['current'][0]['occurrences'], 2)
        self.assertEqual(sales['rejected_num_rows'], dict(current_invalid_value=5, current_blank_value=1,
                         non_usd=2, not_consolidated_context=2, wrong_duration=1, non_accepted_taxonomy=3,
                         not_month_end_ddate=2, invalid_ddate=1, other_ddate=1))
        self.assertEqual(result['coverage']['num']['not_sampled'], 2)
        self.assertEqual(result['rows'][0]['ytd_cash']['operating_cash_flow']['status'], 'missing_both')

    def test_exact_margin_rounds_once_without_decimal_context(self):
        nums = pair(1, SALES, '3', '7') + pair(1, GP, '1', '2')
        nums += pair(2, SALES, '40000000', '40000000') + pair(2, GP, '1', '3')
        nums += pair(3, SALES, '20', '20') + pair(3, GP, '3', '3', version='us-gaap/2023')
        with localcontext() as context:
            context.prec = 1
            rows = row_map(X.extract(zipped(tables([sub(1), sub(2), sub(3)], nums))))
        a, b, c = [rows[adsh(i)]['quarterly_pnl']['gross_margin'] for i in (1, 2, 3)]
        self.assertEqual(a['change_percentage_points'], '4.761905')
        self.assertEqual([b[k] for k in ('current_percent', 'prior_percent', 'change_percentage_points')],
                         ['0.000002', '0.000008', '-0.000005'])
        self.assertEqual(c['status'], 'pnl_taxonomy_mismatch')

    def test_durations_q1_q2_q3_separate_pnl_and_ytd(self):
        subs = [sub(i, fp=f'Q{i}') for i in (1, 2, 3)]
        nums = [n for i in (1, 2, 3) for n in pair(i, CF, '7', '7', qtrs=str(i)) + pair(i, SALES, '9', '9')]
        nums += pair(3, CF, '999', '999', qtrs='1') + pair(3, SALES, '999', '999', qtrs='3')
        rows = row_map(X.extract(zipped(tables(subs, nums))))
        for i in (1, 2, 3):
            cash = rows[adsh(i)]['ytd_cash']['operating_cash_flow']
            pnl = rows[adsh(i)]['quarterly_pnl']['sales']
            self.assertEqual((cash['status'], cash['current']['value'], cash['current']['qtrs']), ('usable', '7', i))
            self.assertEqual((pnl['status'], pnl['current']['value'], pnl['current']['qtrs']), ('usable', '9', 1))

    def test_order_does_not_change_frozen_membership_or_duplicate_exclusions(self):
        subs, nums = source()
        a = X.extract(zipped(tables(subs, nums)))
        b = X.extract(zipped(tables(subs[::-1], nums[::-1])))
        self.assertEqual(a['coverage'], b['coverage'])
        self.assertEqual([r['accession'] for r in a['rows']], [r['accession'] for r in b['rows']])

    def test_member_and_record_order_reordered_headers_and_crlf(self):
        entries = [('num.txt', tsv(NH[::-1], pair(1, SALES, '3', '4'), '\r\n')),
                   ('sub.txt', tsv(SH[::-1], [sub()], '\r\n'))]
        r = X.extract(zipped(entries, ZIP_DEFLATED, True))['rows'][0]
        self.assertEqual(r['quarterly_pnl']['sales']['status'], 'usable')
        self.assertEqual(r['sub_line'], 2)

    def test_empty_source_is_not_a_success_yield(self):
        cov = X.extract(zipped(tables([], [])))['coverage']
        self.assertEqual(cov['usable_all_over_sample'], {'numerator': 0, 'denominator': 0})
        self.assertEqual(cov['eligible_distinct_ciks'], 0)
        self.assertEqual([entry['accession'] for entry in cov['original_audit_positions']], [None] * 6)

    def test_sample_is_frozen_before_num_is_opened(self):
        events = []
        orig_freeze, orig_payload = X._freeze, X._payload
        def freeze(*args):
            result = orig_freeze(*args)
            events.append(('frozen', len(result[0])))
            return result
        def payload(data, name, meta):
            events.append(('open', name))
            return orig_payload(data, name, meta)
        with mock.patch.object(X, '_freeze', freeze), mock.patch.object(X, '_payload', payload):
            X.extract((ROOT / 'invented-coverage.zip').read_bytes())
        self.assertEqual(events, [('open', 'sub.txt'), ('frozen', 30), ('open', 'num.txt')])


class Guards(TestCase):
    def error(self, entries, regex):
        with self.assertRaisesRegex(X.ExtractError, regex):
            X.extract(zipped(entries))

    def test_schema_column_merge_is_not_guessed(self):
        with self.assertRaisesRegex(X.ExtractError, 'tsv_schema:num.txt:1'):
            X.extract((ROOT / 'invented-wrong-num-schema.zip').read_bytes())
        for header in (NH + ['new'], NH[:-1] + ['adsh'], [h for h in NH if h != 'coreg']):
            with self.subTest(header=header):
                self.error([tables([], [])[0], ('num.txt', tsv(header, []))], 'tsv_schema')

    def test_tsv_truncation_width_utf8_and_cap(self):
        prefix = tsv(NH, [])
        for data, error in [(prefix[:-1], 'tsv_unterminated'), (prefix+b'x', 'tsv_unterminated'),
                            (prefix+b'\n', 'tsv_width'), (prefix+b'\xff\n', 'tsv_utf8'),
                            (prefix+b'\0\n', 'tsv_control'), (prefix+b'A' * (16 * 1024 + 1)+b'\n', 'tsv_line_cap')]:
            with self.subTest(error=error):
                self.error([tables([], [])[0], ('num.txt', data)], error)

    def test_path_lookalike_and_duplicate_central_names(self):
        for name in ('SUB.TXT', 'num.TXT', 'dir/num.txt', 'dir\\num.txt', './sub.txt', '../other.txt',
                     'Readme ', 'sub.txt.', 'ѕub.txt', 'sub.txt', 'tag.txt/', 'num.txt.bak', 'num_txt'):
            with self.subTest(name=name):
                self.error(tables([], []) + [(name, b'invented')], 'zip_member_name_or_type')
        self.error([tables([], [])[0], ('tag.txt', b'not the member')], 'zip_required_members')

    def test_zip_corruption_local_mismatch_encrypted_crc_truncated(self):
        blob = zipped(tables([sub()], []))
        central = blob.index(b'PK\x01\x02')
        name_in_body = blob.index(b'INVENTED ONLY')
        for offset, byte, error in [(30, 0, 'zip_local_shape'), (6, 1, 'zip_local_shape'),
                                    (central+8, 1, 'zip_member_flags_or_bounds'), (name_in_body, 90, 'zip_crc_size')]:
            with self.subTest(offset=offset):
                changed = bytearray(blob)
                changed[offset] = byte
                with self.assertRaisesRegex(X.ExtractError, error):
                    X.extract(bytes(changed))
        with self.assertRaisesRegex(X.ExtractError, 'zip_end|zip_inventory_bounds'):
            X.extract(blob[:-1])

    def test_unrelated_payload_is_never_opened_or_checked(self):
        blob = zipped(tables([sub()], []) + [('not-read.txt', b'opaque invented sibling')])
        changed = blob.replace(b'opaque invented sibling', b'OPAQUE INVENTED SIBLING')
        self.assertNotEqual(blob, changed)
        a, b = X.extract(blob), X.extract(changed)
        self.assertEqual(a['rows'], b['rows'])
        self.assertEqual(a['coverage'], b['coverage'])
        self.assertNotEqual(a['provenance']['archive_sha256'], b['provenance']['archive_sha256'])

    def test_deflate_declared_underflow_and_trailing(self):
        blob = bytearray(zipped(tables([sub()], []), ZIP_DEFLATED))
        central = blob.index(b'PK\x01\x02')
        pack_into('<L', blob, central+24, 5)
        pack_into('<L', blob, 22, 5)
        with self.assertRaisesRegex(X.ExtractError, 'zip_inflated_size'):
            X.extract(bytes(blob))
        # Insert a byte after the first real deflate stream and update all affected offsets/sizes.
        blob = bytearray(zipped(tables([], []), ZIP_DEFLATED))
        second = blob.index(b'PK\x03\x04', 4)
        central = blob.index(b'PK\x01\x02')
        blob[second:second] = b'Z'
        central += 1
        second_central = blob.index(b'PK\x01\x02', central+4)
        pack_into('<L', blob, 18, second-37+1)
        pack_into('<L', blob, central+20, second-37+1)
        pack_into('<L', blob, second_central+42, second+1)
        pack_into('<L', blob, len(blob)-6, central)
        with self.assertRaisesRegex(X.ExtractError, 'zip_deflate_trailing_data'):
            X.extract(bytes(blob))

    def test_truncated_deflate_and_descriptor_field_mismatch(self):
        blob = bytearray(zipped(tables([], []), ZIP_DEFLATED, True))
        desc = blob.index(b'PK\x07\x08')
        blob[desc+4] ^= 0xff
        with self.assertRaisesRegex(X.ExtractError, 'zip_local_descriptor'):
            X.extract(bytes(blob))
        blob = bytearray(zipped(tables([], []), ZIP_DEFLATED))
        second = blob.index(b'PK\x03\x04', 4)
        del blob[second-1]
        central = blob.index(b'PK\x01\x02')
        second_central = blob.index(b'PK\x01\x02', central+4)
        pack_into('<L', blob, 18, second-37-1)
        pack_into('<L', blob, central+20, second-37-1)
        pack_into('<L', blob, second_central+42, second-1)
        pack_into('<L', blob, len(blob)-6, central)
        with self.assertRaisesRegex(X.ExtractError, 'zip_crc_size_or_truncation'):
            X.extract(bytes(blob))

    def test_deflate_multiple_blocks_does_not_drop_records(self):
        records = [num(value='10', footnote='invented' * 50) for _ in range(2000)]
        result = X.extract(zipped(tables([sub()], records), ZIP_DEFLATED))
        self.assertEqual(result['coverage']['num']['rows'], 2000)
        self.assertEqual(result['rows'][0]['quarterly_pnl']['sales']['candidates']['current'][0]['occurrences'], 2000)

    def test_memory_caps_fail_without_silent_trimming(self):
        blob = zipped(tables([sub()], [num()]))
        with mock.patch.object(X, 'ARCHIVE_CAP', len(blob)-1), self.assertRaisesRegex(X.ExtractError, 'archive_size'):
            X.extract(blob)
        with mock.patch.dict(X.MEMBER_CAP, {'sub.txt': 10}), self.assertRaisesRegex(X.ExtractError, 'zip_selected_size'):
            X.extract(blob)
        with mock.patch.object(X, 'SUB_ROW_CAP', 0), self.assertRaisesRegex(X.ExtractError, 'sub_row_cap'):
            X.extract(blob)
        with mock.patch.object(X, 'FACT_CAP', 0), self.assertRaisesRegex(X.ExtractError, 'num_distinct_fact_cap'):
            X.extract(blob)
        with mock.patch.object(X, 'CENTRAL_CAP', 32), self.assertRaisesRegex(X.ExtractError, 'zip_inventory_bounds'):
            X.extract(blob)
        with self.assertRaisesRegex(TypeError, 'must be bytes'):
            X.extract(memoryview(blob))

    def test_fixture_files_match_generator(self):
        for filename, blob in fixtures().items():
            self.assertEqual((ROOT / filename).read_bytes(), blob, filename)


def without_v3_provenance(result):
    out = json.loads(json.dumps(result))
    out['provenance'].pop('num_quoting')
    out['provenance']['spec_version'] = 'filings-offline-v2'
    return out


def oracle_facts(blob, accession, target_tags):
    """Independent read: zipfile + csv excel-tab strict + QUOTE_NOTNULL (None = unquoted empty)."""
    import csv
    with ZipFile(BytesIO(blob)) as archive:
        text = archive.read('num.txt').decode('utf-8')
    lines = text.split('\n')
    assert lines.pop() == ''
    header = lines[0].split('\t')
    facts = Counter()
    first = {}
    for number, line in enumerate(lines[1:], 2):
        (cells,) = list(csv.reader([line], dialect='excel-tab', strict=True, quoting=csv.QUOTE_NOTNULL))
        assert len(cells) == len(header)
        r = dict(zip(header, cells))
        if (r['adsh'] == accession and r['tag'] in target_tags and r['uom'] == 'USD'
                and r['segments'] is None and r['coreg'] is None and r['version'] == 'us-gaap/2024'):
            key = (r['tag'], r['ddate'], r['qtrs'], r['value'])
            facts[key] += 1
            first.setdefault(key, number)
    return {key: (first[key], n) for key, n in facts.items()}


class Quoting(TestCase):
    TARGET = 'invented-quoted-segments-tab.zip'

    def test_baseline_copy_is_byte_identical_to_immutable_v2(self):
        self.assertEqual(sha256((ROOT / 'baseline_v2_extractor.py').read_bytes()).hexdigest(), V2_SHA256)

    def test_target_fixture_fails_in_v2_at_quoted_tab_row(self):
        with self.assertRaisesRegex(B.ExtractError, r'^tsv_width:num\.txt:3$'):
            B.extract((ROOT / self.TARGET).read_bytes())

    def test_target_fixture_v3_excludes_segmented_fact_and_keeps_neighbours(self):
        blob = (ROOT / self.TARGET).read_bytes()
        result = X.extract(blob)
        rows = row_map(result)
        r = rows[adsh(1)]
        sales, gp = r['quarterly_pnl']['sales'], r['quarterly_pnl']['gross_profit']
        cash = r['ytd_cash']['operating_cash_flow']
        self.assertEqual((sales['status'], sales['current']['value'], sales['prior']['value']), ('usable', '20', '10'))
        self.assertEqual((sales['current']['first_num_line'], sales['current']['occurrences']), (4, 2))
        self.assertEqual(sales['current']['segments'], '')
        self.assertEqual([c['value'] for c in sales['candidates']['current']], ['20'])
        self.assertEqual([c['value'] for c in sales['candidates']['prior']], ['10'])
        self.assertEqual((gp['status'], gp['current']['value'], gp['prior']['value']), ('usable', '3', '2'))
        self.assertEqual((cash['status'], cash['current']['value'], cash['prior']['value']), ('usable', '-2', '-2'))
        self.assertEqual(r['quarterly_pnl']['gross_margin'], dict(status='usable', current_percent='15.000000',
                         prior_percent='20.000000', change_percentage_points='-5.000000'))
        self.assertTrue(r['usable_all'])
        self.assertEqual(sales['rejected_num_rows'], {'not_consolidated_context': 3})
        self.assertEqual(gp['rejected_num_rows'], {'not_consolidated_context': 2})
        self.assertEqual(cash['rejected_num_rows'], {'not_consolidated_context': 1})
        two = rows[adsh(2)]['quarterly_pnl']['sales']
        self.assertEqual((two['status'], two['current']['value'], two['prior']['value'], two['current']['first_num_line']),
                         ('usable', '5', '4', 16))
        self.assertEqual(result['coverage']['num'], dict(rows=17, not_sampled=1, not_consolidated_context=7,
                                                         unique_eligible_facts=8, identical_fact_repeat=1))
        q = result['provenance']['num_quoting']
        self.assertEqual({k: v for k, v in q.items() if k != 'grammar'},
                         dict(rows_with_quoted_fields=9, quoted_segments=4, quoted_coreg=2, quoted_footnote=3,
                              quoted_fields_with_tab=5, quoted_fields_with_literal_quote=2, quoted_empty_fields=3))
        dumped = json.dumps(result)
        for text in ('InventedOnly', 'Guarantor', 'note with', 'Invented\\tnote', 'x\\ty'):
            self.assertNotIn(text, dumped)
        self.assertEqual(X.extract(blob), result)

    def test_target_fixture_matches_independent_csv_oracle(self):
        blob = (ROOT / self.TARGET).read_bytes()
        result = X.extract(blob)
        for i in (1, 2):
            r = row_map(result)[adsh(i)]
            got = {}
            for pair_result in (r['quarterly_pnl']['sales'], r['quarterly_pnl']['gross_profit'],
                                r['ytd_cash']['operating_cash_flow']):
                for side in ('current', 'prior'):
                    for c in pair_result['candidates'][side]:
                        got[(c['tag'], c['ddate'], str(c['qtrs']), c['value'])] = (c['first_num_line'], c['occurrences'])
            self.assertEqual(got, oracle_facts(blob, adsh(i), {SALES, GP, CF}))

    def test_v2_parity_on_v2_fixtures_and_quote_free_archives(self):
        archives = [(ROOT / name).read_bytes() for name in ('invented-coverage.zip', 'invented-ambiguity.zip',
                                                            'invented-fractional-acceptance.zip')]
        archives.append(zipped(tables(*source()), ZIP_DEFLATED, True))
        archives.append(zipped([('num.txt', tsv(NH[::-1], pair(1, SALES, '3', '4'), '\r\n')),
                                ('sub.txt', tsv(SH[::-1], [sub()], '\r\n'))]))
        for blob in archives:
            with self.subTest(size=len(blob)):
                v3 = X.extract(blob)
                self.assertEqual(without_v3_provenance(v3), B.extract(blob))
                self.assertEqual(v3['provenance']['num_quoting']['rows_with_quoted_fields'], 0)
        for name in ('invented-wrong-num-schema.zip',):
            with self.assertRaisesRegex(X.ExtractError, 'tsv_schema:num.txt:1'):
                X.extract((ROOT / name).read_bytes())

    def test_v2_parity_when_quotes_do_not_change_width(self):
        # v2 reads these literally; v3 decodes, but every row decision and output is identical.
        nums = pair(1, SALES, '20', '10') + [
            num(1, SALES, value='9', segments='"A:B"'), num(1, SALES, value='8', segments='""'),
            num(1, SALES, value='7', coreg='""'), num(1, SALES, value='6', segments='"A""B"'),
            num(1, SALES, value='5', segments='A"B'), num(1, SALES, value='1"0'),
            num(1, SALES, side='prior', value='10', footnote='"quoted note"'),
            num(1, SALES, side='prior', value='10', footnote='mid "literal" quote')]
        blob = zipped(tables([sub()], nums))
        v3 = X.extract(blob)
        self.assertEqual(without_v3_provenance(v3), B.extract(blob))
        sales = v3['rows'][0]['quarterly_pnl']['sales']
        self.assertEqual((sales['status'], sales['current']['value'], sales['prior']['occurrences']), ('usable', '20', 3))
        self.assertEqual(sales['rejected_num_rows'], {'not_consolidated_context': 5, 'current_invalid_value': 1})

    def test_explicit_divergence_quoted_key_or_value_column_is_fatal(self):
        for field in ('adsh', 'tag', 'version', 'ddate', 'qtrs', 'uom', 'value'):
            with self.subTest(field=field):
                row = num()
                row[field] = '"' + row[field] + '"'
                blob = zipped(tables([sub()], [num(), row]))
                B.extract(blob)  # v2 treated the quote as literal text and did not stop.
                with self.assertRaisesRegex(X.ExtractError, r'^tsv_quoted_key_field:num\.txt:3$'):
                    X.extract(blob)

    def test_malformed_fixture_files_fail_closed_at_exact_line(self):
        for name, (_, error) in BAD_LINES.items():
            with self.subTest(name=name), self.assertRaises(X.ExtractError) as caught:
                X.extract((ROOT / name).read_bytes())
            self.assertEqual(str(caught.exception), error)

    def test_more_malformed_and_width_cases(self):
        cases = [(raw_num(segments='"'), 'tsv_quote_unclosed'), (raw_num(segments='"""'), 'tsv_quote_unclosed'),
                 (raw_num(segments='"A" '), 'tsv_quote_trailing'), (raw_num(segments='"A""'), 'tsv_quote_unclosed'),
                 (raw_num(footnote='"tail'), 'tsv_quote_unclosed'), (raw_num(footnote='"x"y'), 'tsv_quote_trailing'),
                 (raw_num(segments='"A\tB"').rsplit('\t', 1)[0], 'tsv_width'),  # footnote column missing
                 (raw_num(segments='"A"') + '\t\t', 'tsv_width'), (raw_num(coreg='"A\tB"') + '\t""', 'tsv_width'),
                 (raw_num(segments='"A\rB"'), 'tsv_control_character'),
                 (raw_num(segments='"A\x00B"'), 'tsv_control_character')]
        for line, error in cases:
            with self.subTest(error=error, n=len(line)), self.assertRaises(X.ExtractError) as caught:
                X.extract(malformed(line))
            self.assertEqual(str(caught.exception), f'{error}:num.txt:4')

    def test_exact_trailing_cells_crlf_and_last_quoted_field(self):
        for line_end in ('\n', '\r\n'):
            rows = [num(1, SALES, 'current', '20', footnote='"last\tfield"'),
                    num(1, SALES, 'prior', '10', footnote='""'), num(1, GP, 'current', '3'),
                    num(1, GP, 'prior', '2', footnote='')]
            blob = zipped(tables([sub()], []) [:1] + [('num.txt', tsv(NH, rows, line_end))])
            sales = X.extract(blob)['rows'][0]['quarterly_pnl']
            self.assertEqual(sales['gross_margin']['status'], 'usable')
            self.assertEqual(sales['sales']['current']['first_num_line'], 2)

    def test_header_and_sub_are_not_quote_decoded(self):
        header = [('"' + h + '"') if h == 'footnote' else h for h in NH]
        self.error_entries([tables([], [])[0], ('num.txt', tsv(header, []))], 'tsv_schema:num.txt:1')
        self.error_entries([('sub.txt', tsv(SH, [sub(name='"INVENTED\tONLY"')])), ('num.txt', tsv(NH, []))],
                           'tsv_width:sub.txt:2')
        # A quoted-looking SUB field stays literal: SIC '"2800"' is invalid, exactly as in v2.
        blob = zipped(tables([sub(sic='"2800"')], []))
        self.assertEqual(X.extract(blob)['coverage']['sub_exclusions'], {'missing_or_invalid_sic': 1})
        self.assertEqual(without_v3_provenance(X.extract(blob)), B.extract(blob))

    def error_entries(self, entries, message):
        with self.assertRaises(X.ExtractError) as caught:
            X.extract(zipped(entries))
        self.assertEqual(str(caught.exception), message)

    def test_line_cap_and_deflate_blocks_with_quoted_rows(self):
        long_quoted = '"' + 'A\t' * (8 * 1024) + '"'
        self.error_entries([tables([sub()], [])[0], ('num.txt', tsv(NH, [num(segments=long_quoted)]))],
                           'tsv_line_cap:num.txt:2')
        records = []
        for i in range(3000):
            records.append(num(value='10', footnote='"invented\t' + 'n' * (i % 97) + '"'))
            records.append(num(value='99', segments=QSEG))
        result = X.extract(zipped(tables([sub()], records), ZIP_DEFLATED))
        self.assertEqual(result['coverage']['num'], dict(rows=6000, unique_eligible_facts=1,
                         identical_fact_repeat=2999, not_consolidated_context=3000))
        self.assertEqual(result['provenance']['num_quoting']['quoted_fields_with_tab'], 6000)

    def test_split_matches_csv_on_encoded_and_random_lines(self):
        import csv
        import io
        import random
        rng = random.Random(20261206)
        alphabet = 'a"\t ;'
        for _ in range(4000):
            fields = [''.join(rng.choice(alphabet) for _ in range(rng.randrange(7))) for _ in range(10)]
            out = io.StringIO()
            csv.writer(out, dialect='excel-tab', lineterminator='').writerow(fields)
            self.assertEqual(X._split_quoted(out.getvalue(), 'num.txt', 1)[0], fields)
        checked = rejected = 0
        for _ in range(20000):
            text = ''.join(rng.choice('a"\t') for _ in range(rng.randrange(1, 11)))
            try:
                expected = list(csv.reader([text], dialect='excel-tab', strict=True, quoting=csv.QUOTE_NOTNULL))[0]
            except csv.Error:
                expected = None
            try:
                fields, flags = X._split_quoted(text, 'num.txt', 1)
            except X.ExtractError:
                fields = None
            if expected is None:
                self.assertIsNone(fields, text)
                rejected += 1
                continue
            self.assertEqual(fields, ['' if e is None else e for e in expected], text)
            # csv reports unquoted empty as None and quoted empty as ''.
            self.assertEqual([f == '' and not q for f, q in zip(fields, flags)], [e is None for e in expected], text)
            checked += 1
        self.assertGreater(checked, 5000)
        self.assertGreater(rejected, 2000)


if __name__ == '__main__':
    if sys.argv[1:] == ['--build-fixtures']:
        for name, blob in fixtures().items():
            (ROOT / name).write_bytes(blob)
    else:
        main()
