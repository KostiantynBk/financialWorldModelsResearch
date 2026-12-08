"""Navigator-only preflight. Built on invented fixtures. No journal read and no connection."""
from io import BytesIO
from pathlib import Path
import json
import socket
import ssl
import sys
import unittest
from unittest.mock import patch


S = sys.modules['__main__']
B = S.load('independent_bulk', S.HERE/'independent_bulk.py')
O = S.load('check_original', S.HERE/'check_original.py')
X = S.load('filings_locked_v2', S.BUILDER/'extractor.py')
CONTACT = 'placeholder-no-delivery@gmail.com'


def deny(*a, **k):
    raise AssertionError('Network is forbidden in fixture tests')


class FakeHTTP:
    def __init__(self, *, code=200, raw=b'PK\x03\x04invented', headers=None):
        self.status, self.body = code, BytesIO(raw)
        self.headers = headers if headers is not None else [('Content-Length', str(len(raw)))]
        self.sent, self.closed, self.reads = [], False, 0

    def request(self, method, path, headers):
        self.sent.append((method, path, headers))

    def getresponse(self):
        return self

    def getheaders(self):
        return self.headers

    def read(self, size):
        self.reads += 1
        return self.body.read(size)

    def close(self):
        self.closed = True


def ready(f):
    events = []
    return S.Client(CONTACT, events.append, lambda: f), events


def fixture(name):
    return (S.BUILDER/f'invented-{name}.zip').read_bytes()


def income_record():
    return next(row for row in X.extract(fixture('coverage'))['rows'] if row['usable_all'])


def original_fixture(row):
    c, a = row['cik'], row['accession']
    out = f'''<SEC-DOCUMENT>archive fixture
<SEC-HEADER>fictional
<ACCEPTANCE-DATETIME>20240401111700
ACCESSION NUMBER:\t{a}
CONFORMED SUBMISSION TYPE:\t10-Q
CONFORMED PERIOD OF REPORT:\t20240330
FILED AS OF DATE:\t20240401
CENTRAL INDEX KEY:\t{c}
</SEC-HEADER>
<DOCUMENT>
<TYPE>10-Q
<SEQUENCE>1
<FILENAME>invented.htm
<TEXT>
<html><body>'''
    for ref, start, end in (('recent','2024-01-01','2024-03-30'),('previous','2023-01-01','2023-03-31'),
                            ('ytd','2023-10-01','2024-03-30'),('prev-ytd','2022-10-01','2023-03-31')):
        out += f'''<xbrli:context id="{ref}"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">{c}</xbrli:identifier></xbrli:entity><xbrli:period><xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate></xbrli:period></xbrli:context>'''
    out += '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
    for tag, ref, val in (('RevenueFromContractWithCustomerExcludingAssessedTax','recent','20'),
                          ('RevenueFromContractWithCustomerExcludingAssessedTax','previous','10'),
                          ('GrossProfit','recent','3'),('GrossProfit','previous','2'),
                          ('NetCashProvidedByUsedInOperatingActivities','ytd','-2'),
                          ('NetCashProvidedByUsedInOperatingActivities','prev-ytd','-2')):
        out += f'''<ix:nonFraction name="us-gaap:{tag}" unitRef="usd" contextRef="{ref}" scale="0" {'sign="-"' if val.startswith('-') else ''}>{val.lstrip('-')}</ix:nonFraction>'''
    for name,val in [('EntityRegistrantName','Invented Filer'),('Security12bTitle','Class A Common Stock'),
                     ('TradingSymbol','FIXT'),('SecurityExchangeName','The Nasdaq Stock Market LLC')]:
        out += f'<ix:nonNumeric name="dei:{name}" contextRef="recent">{val}</ix:nonNumeric>'
    return (out + '\n</body></html>\n</TEXT>\n</DOCUMENT>\n</SEC-DOCUMENT>\n').encode()


class Tests(unittest.TestCase):
    def test_bulk_cross_checks_full_and_ambiguous_fixtures(self):
        for name, count in (('coverage', 30), ('ambiguity', 7), ('fractional-acceptance', 3)):
            raw = fixture(name)
            result = B.audit(raw, X.extract(raw))
            self.assertEqual(result['sample_rows'], count)
        self.assertEqual(B.audit(fixture('coverage'),X.extract(fixture('coverage')))['sales_margin_direction_counts'], {'up_sales__down_margin': 1})

    def test_bulk_blocks_forged_candidates(self):
        raw = fixture('coverage')
        result = X.extract(raw)
        next(row for row in result['rows'] if row['usable_all'])['quarterly_pnl']['sales']['current']['value'] = '999'
        with self.assertRaisesRegex(ValueError, 'independent_bulk_candidates|independent_bulk_pair_value'):
            B.audit(raw, result)

    def test_fixed_original_slots_no_substitutes(self):
        plan = S.plan_originals(X.extract(fixture('fractional-acceptance')))
        self.assertEqual([x['position'] for x in plan], [1,6,11,16,21,26])
        self.assertEqual(sum(bool(x['path']) for x in plan), 1)

    def test_no_other_host_path_or_retry(self):
        f = FakeHTTP(); c, events = ready(f)
        for path in ('https://evil.invalid/', '/archives/data', S.ZIP_PATH+'?other=1'):
            with self.assertRaisesRegex(S.Stop,'ROUTE_OR_REPEAT_REFUSED'):
                c.fetch(path)
        self.assertEqual(c.count,0)
        c.fetch(S.ZIP_PATH)
        self.assertEqual(f.sent, [('GET', S.ZIP_PATH, {'User-Agent':'Independent Filings Research '+CONTACT,'Accept-Encoding':'identity','Connection':'close'})])
        self.assertNotIn(CONTACT,json.dumps(events)); self.assertTrue(f.closed)
        self.assertEqual([e['event'] for e in events], ['request_start','request_end'])
        with self.assertRaisesRegex(S.Stop,'ROUTE_OR_REPEAT_REFUSED'):
            c.fetch(S.ZIP_PATH)

    def test_tls_verifies_and_never_uses_proxy(self):
        with patch.object(S.http.client, 'HTTPSConnection') as conn:
            S.connection()
            self.assertEqual(conn.call_args.args, ('www.sec.gov',443))
            ctx = conn.call_args.kwargs['context']
            self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(ctx.check_hostname)
            self.assertGreaterEqual(ctx.minimum_version, ssl.TLSVersion.TLSv1_2)
            self.assertIsNone(ctx.keylog_filename)

    def test_denial_redirect_and_temporary_status_abort_before_body(self):
        for status in (301,403,429,503):
            f = FakeHTTP(code=status)
            c, events = ready(f)
            with self.assertRaises(S.Stop): c.fetch(S.ZIP_PATH)
            self.assertEqual(f.reads,0)
            self.assertEqual(events[-1]['status'],status)
            self.assertTrue(f.closed)
            with self.assertRaisesRegex(S.Stop,'ROUTE_OR_REPEAT_REFUSED'): c.fetch(S.ZIP_PATH)

    def test_cap_short_body_and_fake_zip(self):
        for raw, h, expected in ((b'PK\x03\x04test', [('Content-Length',str(S.ZIP_CAP+1))], 'DECLARED_SIZE_REFUSED'),
                                 (b'', [], 'BODY_INCOMPLETE'),
                                 (b'PK\x03\x04test', [('Content-Length','100')], 'BODY_INCOMPLETE'),
                                 (b'<html>Access Denied</html>', [], 'SOURCE_SIGNATURE_REFUSED')):
            f = FakeHTTP(raw=raw, headers=h); c,e = ready(f)
            with self.assertRaisesRegex(S.Stop,expected): c.fetch(S.ZIP_PATH)
            self.assertEqual(e[-1]['result'],expected)

    def test_no_following_original_after_failure(self):
        f = FakeHTTP()
        c,e = ready(f); c.fetch(S.ZIP_PATH)
        plan = S.plan_originals(X.extract(fixture('coverage')))
        self.assertEqual(len(plan), 6)
        c.freeze(plan)
        f.status = 403
        with patch.object(S.time,'sleep'):
            with self.assertRaisesRegex(S.Stop,'ACCESS_OR_RATE_STOP'): c.fetch(plan[0]['path'])
            with self.assertRaisesRegex(S.Stop,'ROUTE_OR_REPEAT_REFUSED'): c.fetch(plan[1]['path'])
        self.assertEqual(c.count,2)

    def test_attempt_cannot_run_without_exact_release(self):
        with self.assertRaisesRegex(S.Stop,'RELEASE_REQUIRED|RELEASE_HASH'):
            S.verify_release('0'*64)

    def test_original_clocks_scaled_numbers_and_exact_durations(self):
        row = income_record(); pkt = original_fixture(row)
        result = O.check(pkt,row)
        self.assertTrue(result['all_pairs_and_dates_match'], result)
        self.assertEqual(result['listing']['status'], 'cover_common_major_us')
        self.assertEqual(result['metrics']['operating_cash_flow']['current']['period_start'],'2023-10-01')
        self.assertEqual(result['metrics']['sales']['current']['period_start'],'2024-01-01')
        self.assertEqual(O.numeric('1,234.5',{'sign':'-','scale':'3','format':'ixt:num-dot-decimal'}),-1234500)

    def test_original_does_not_accept_posted_clock_or_mixed_period(self):
        row = income_record(); pkt = original_fixture(row)
        result = O.check(pkt.replace(b'20240401111700',b'20240401111701'),row)
        self.assertFalse(result['all_pairs_and_dates_match'])
        result = O.check(pkt.replace(b'2023-10-01',b'2024-02-01'),row)
        self.assertEqual(result['metrics']['operating_cash_flow']['status'],'original_missing_or_ambiguous')
        result = O.check(pkt.replace(b'Class A Common Stock',b'Class A Preferred Stock'),row)
        self.assertEqual(result['listing']['status'],'cover_no_qualified_class_found')


def run():
    with patch.object(socket.socket,'connect',deny),patch.object(socket,'create_connection',deny),patch.object(socket,'getaddrinfo',deny):
        r = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not r.wasSuccessful():
        raise SystemExit(1)
