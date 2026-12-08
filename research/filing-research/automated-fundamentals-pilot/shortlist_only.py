"""One follow-up for public issuer names. Never reads the user journal or contact.

Uses the prior archive hash and exact SUB rule; commits verified metadata first.
Only a structure-only NUM diagnostic follows; no factual NUM records emitted.
"""
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import http.client
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import re
import ssl
import sys
import time
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent.parent
BUILDER = STUDY / '261206-fleet-gold' / 'data' / 'filings-offline-v2'
OUT = HERE / 'company-list-2026-12-06'
HOST = 'www.sec.gov'
ROUTE = '/files/dera/data/financial-statement-data-sets/2024q2.zip'
ZIP_SHA = '698796e9f0946501d3dc74e7696a6c8c71cf32b66026e053722a784236b37761'
ZIP_SIZE = 119119954
CAP = 192 * 1024**2
UA = 'Craft Agent (single public financial archive download; https://thecraftagents.com/docs)'
REQUESTED_AT = '2026-12-06T16:39:39.866Z'
PARSE_FAILURE_LINE = 325969


def now():
    return datetime.now(timezone.utc).isoformat()


def save(name, value):
    with (OUT/name).open('x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + '\n')


def load(label, path, digest=None):
    data = path.read_bytes()
    if digest and sha256(data).hexdigest() != digest:
        raise ValueError('reviewed_source_changed')
    spec = importlib.util.spec_from_file_location(label, path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(data, str(path), 'exec'), mod.__dict__)
    return mod


def get_exact(ledger, key):
    """One direct request with honest application identification, no user information."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_default_certs(ssl.Purpose.SERVER_AUTH)
    if not ctx.check_hostname or ctx.verify_mode != ssl.CERT_REQUIRED or ctx.keylog_filename is not None:
        raise ValueError('TLS_policy')
    c = http.client.HTTPSConnection(HOST, 443, timeout=40, context=ctx)
    ledger.update(at_start=now(), host=HOST, path=ROUTE, method='GET', consent_reference=REQUESTED_AT,
                  user_contact_sent=False, release_sha256=key, calls=1, retries=0, status=None, received_bytes=0)
    save('attempt.json', ledger)
    clock = time.monotonic()
    try:
        c.request('GET', ROUTE, headers={'User-Agent': UA, 'Accept-Encoding': 'identity', 'Connection': 'close'})
        r = c.getresponse()
        ledger['status'] = r.status
        if r.status != 200:
            raise ValueError('SEC_http_stop')
        types = r.headers.get_all('Content-Type', [])
        enc = r.headers.get_all('Content-Encoding', [])
        sizes = r.headers.get_all('Content-Length', [])
        if len(types)>1 or len(enc)>1 or len(sizes)>1:
            raise ValueError('ambiguous_header')
        if types and types[0].lower().split(';')[0].strip() not in ('application/zip','application/x-zip-compressed','application/octet-stream'):
            raise ValueError('unexpected_media')
        if enc and enc[0].strip().lower() != 'identity':
            raise ValueError('encoding_stop')
        if sizes and (not re.fullmatch(r'[0-9]{1,10}', sizes[0]) or int(sizes[0]) != ZIP_SIZE):
            raise ValueError('prior_archive_size_mismatch')
        chunks = []
        n = 0
        while time.monotonic() - clock < 180:
            chunk = r.read(min(65536, CAP-n))
            if not chunk:
                break
            n += len(chunk)
            ledger['received_bytes'] = n
            if not chunks and not chunk.startswith(b'PK\x03\x04'):
                raise ValueError('archive_signature_stop')
            if n > ZIP_SIZE:
                raise ValueError('prior_archive_size_mismatch')
            chunks.append(chunk)
        else:
            raise ValueError('response_deadline')
        body = b''.join(chunks)
        ledger['body_sha256'] = sha256(body).hexdigest()
        if n != ZIP_SIZE or ledger['body_sha256'] != ZIP_SHA:
            raise ValueError('prior_archive_digest_mismatch')
        return body
    finally:
        c.close()
        ledger['at_end'] = now()
        save('request.json', ledger)


def select(raw, x, b):
    members = x._inventory(raw)
    selected, cov = x._freeze(x._records(raw, 'sub.txt', members['sub.txt'], x.SUB_FIELDS))
    with ZipFile(BytesIO(raw)) as z:
        frame, counts = b.compute_frame(z)
        if counts != tuple(cov[k] for k in ('sub_rows','sub_identifiable_ciks','eligible_original_sub_rows','eligible_distinct_ciks')):
            raise ValueError('independent_counts_differ')
        proof = [(h, cik, rec[0][2], rec[2], rec[0][0].isoformat()) for h, cik, rec in frame]
        got = [(r['sample_sha256'], r['cik'], r['accession'], r['sub_line'],r['cutoff_day_et']) for r, *_ in selected.values()]
        if proof != got:
            raise ValueError('independent_sample_differs')
        names = {}
        for line, r in b.records(z,'sub.txt'):
            adsh = r['adsh']
            if adsh in selected:
                if adsh in names or line != selected[adsh][0]['sub_line']:
                    raise ValueError('independent_origin_differs')
                name = ' '.join(r['name'].split())
                if len(name)>150 or '@' in name:
                    name = ''
                names[adsh] = name or None
    if set(names) != set(selected):
        raise ValueError('missing_name_rows')
    rows = [dict(rank=r['sample_position'], company=names[r['accession']], cik=r['cik'], sic=r['sic'],
                 accession=r['accession'], filed_et=r['filed_et'], accepted_et=r['accepted_et'],
                 report_period=r['period'], fiscal_period=r['fiscal_period'], cutoff_day_et=r['cutoff_day_et'],
                 source_sub_line=r['sub_line'], sample_sha256=r['sample_sha256'],
                 source='https://www.sec.gov'+r['original_filing_directory_unverified']+r['accession']+'-index.html',
                 listing='Unverified', financial_values='Not extracted') for r, *_ in selected.values()]
    return dict(coverage=dict(cov, sampled_rows=len(rows)), rows=rows,
                source='https://'+HOST+ROUTE, archive_sha256=sha256(raw).hexdigest())


def diagnostic(raw):
    # Structure only: never copy fields/footnotes, rows or excerpts into the result.
    deltas, target, total = Counter(), [], 0
    with ZipFile(BytesIO(raw)) as z:
        info = z.getinfo('num.txt')
        if info.file_size > 768 * 1024**2:
            raise ValueError('NUM_diagnostic_cap')
        with z.open(info) as s:
            head = s.readline(16385)
            tabs = head.count(b'\t')
            for i, line in enumerate(iter(partial(s.readline, 16385), b''), 2):
                if len(line)>16384 or not line.endswith(b'\n'):
                    raise ValueError('NUM_diagnostic_line_cap_or_end')
                total += 1
                d = line.count(b'\t') - tabs
                deltas[str(d)] += 1
                if abs(i - PARSE_FAILURE_LINE) <= 1:
                    cells = line.rstrip(b'\r\n').split(b'\t')
                    # No data beyond structural classifications.
                    target.append(dict(physical_line=i, width=len(cells), byte_length=len(line),
                                       begins_accession=bool(re.fullmatch(rb'[0-9]{10}-[0-9]{2}-[0-9]{6}', cells[0])),
                                       empty_fields=[j for j,c in enumerate(cells,1) if not c],
                                       quote_at_field_start=[j for j,c in enumerate(cells,1) if c.startswith(b'"')],
                                       quote_at_field_end=[j for j,c in enumerate(cells,1) if c.endswith(b'"')]))
    return dict(header_fields=tabs+1, num_physical_rows=total, field_count_delta=dict(deltas), around_prior_stop=target)


def run(key):
    r = HERE/'SHORTLIST-RELEASE.json'
    data = r.read_bytes()
    if sha256(data).hexdigest() != key:
        raise ValueError('release_sha')
    release = json.loads(data)
    if (release['scope'], release['source_sha256'], release['approved_at']) != ('same_archive_public_metadata_only', ZIP_SHA, REQUESTED_AT):
        raise ValueError('release_scope')
    if sha256(Path(__file__).read_bytes()).hexdigest() != release['runner_sha256']:
        raise ValueError('runner_changed')
    x = load('strict_v2', BUILDER/'extractor.py', '2a62be21fa6dc190874421e5b7839f6cd24136d97de55047c0f4ff527f252d6b')
    b = load('independent_meta', HERE/'independent_bulk.py', '4055efd7649f496fe3480ad73c3d24ea431096868dd18cb19c8f77ccf776a046')
    OUT.mkdir(exist_ok=False)
    ledger = {}
    state = 'request'
    try:
        raw = get_exact(ledger, key)
        state = 'SUB_metadata'
        result = select(raw, x, b)
        save('companies.json', result)
        print('Company list saved:',len(result['rows']),'from',result['coverage']['eligible_distinct_ciks'],'eligible filers',flush=True)
        state = 'NUM_structure_only'
        save('structure.json', diagnostic(raw))
        save('completion.json', dict(at=now(), status='metadata_and_structure_complete'))
    except (ValueError, OSError, http.client.HTTPException) as e:
        # Do not print arbitrary error text, body, request or header.
        label = e.args[0] if type(e) is ValueError and e.args and isinstance(e.args[0],str) and re.fullmatch('[a-zA-Z0-9_]{1,60}',e.args[0]) else type(e).__name__
        save('completion.json', dict(at=now(), status='stop', phase=state, code=label))
        print('Stopped at',state,label,'HTTP',ledger.get('status'))
        return 1
    return 0


if __name__ == '__main__':
    try:
        if len(sys.argv)!=3 or sys.argv[1]!='--run' or not re.fullmatch('[a-f0-9]{64}',sys.argv[2]):
            raise ValueError('explicit_release_required')
        sys.exit(run(sys.argv[2]))
    except Exception as e:
        sys.exit('Stop before request or unclassified stop: '+type(e).__name__)
