"""Offline tests / deterministic invented archive generator; run with -I -B."""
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


def fixtures():
    return {'invented-coverage.zip': zipped(tables(*source()) + [('tag.txt', b'NOT A TABLE; DO NOT OPEN')]),
            'invented-ambiguity.zip': zipped(tables(*ambiguities())),
            'invented-fractional-acceptance.zip': zipped(tables(fractional(), [])),
            'invented-wrong-num-schema.zip': zipped([('sub.txt', tsv(SH, [sub()])),
                                                    ('num.txt', tsv([h for h in NH if h != 'segments'], []))])}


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
        self.assertEqual(result['provenance']['spec_version'], 'filings-offline-v2')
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


if __name__ == '__main__':
    if sys.argv[1:] == ['--build-fixtures']:
        for name, blob in fixtures().items():
            (ROOT / name).write_bytes(blob)
    else:
        main()
