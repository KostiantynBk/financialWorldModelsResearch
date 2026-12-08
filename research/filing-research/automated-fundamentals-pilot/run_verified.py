"""One navigator-owned SEC run. Default does nothing. --check is offline; --run requires a hashed release."""
from datetime import datetime, timezone
import hashlib
import http.client
import importlib.util
import json
from pathlib import Path
import re
import ssl
import sys
import time


HERE = Path(__file__).resolve().parent
NAV = HERE.parent.parent
BUILDER = NAV.parent / '261206-fleet-gold' / 'data' / 'filings-offline-v2'
OUT = HERE / 'live-2026-12-06'
HOST = 'www.sec.gov'
ZIP_PATH = '/files/dera/data/financial-statement-data-sets/2024q2.zip'
ZIP_CAP, ORIGINAL_CAP = 192 * 1024**2, 32 * 1024**2
APPROVAL = '2026-12-06T16:06:11.508Z'
ADDRESS_MS, QUESTION_MS, APPROVAL_MS = 1796547192933, 1796572297289, 1796573171208
QUESTION = 'May I reuse the same email address only in the SEC request header for the Q2 2024 archive and up to six filing checks?'
POSITIONS = (1, 6, 11, 16, 21, 26)
PATHS = {p.name: p for p in (HERE/'PROTOCOL.md', HERE/'LIVE-SCOPE.md', HERE/'OFFLINE-AUDIT-v2.md',
                             HERE/'run_verified.py', HERE/'independent_bulk.py', HERE/'check_original.py',
                             HERE/'test_navigator.py', BUILDER/'extractor.py', BUILDER/'SPEC.md')}
PINNED = {'extractor.py': '2a62be21fa6dc190874421e5b7839f6cd24136d97de55047c0f4ff527f252d6b',
          'SPEC.md': '076a834e398d2a9143fdd978844544aa128aef4898dc5d4bf16d9d588e250a31'}


class Stop(Exception):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, obj):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(obj, ensure_ascii=True, sort_keys=True, indent=2) + '\n')


def approved_contact(journal):
    wanted = {ADDRESS_MS: 'user', QUESTION_MS: 'assistant', APPROVAL_MS: 'user'}
    seen = {}
    with journal.open(encoding='utf-8-sig') as f:
        for line in f:
            if not any(str(n) in line for n in wanted):
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            stamp = rec.get('timestamp')
            if stamp not in wanted or wanted[stamp] != rec.get('type'):
                continue
            content = rec.get('content')
            if stamp in seen or not isinstance(content, str):
                raise Stop('CONSENT_UNVERIFIED')
            seen[stamp] = content.strip().splitlines()
    if (set(seen) != set(wanted) or QUESTION not in '\n'.join(seen[QUESTION_MS]) or
            not seen[APPROVAL_MS] or seen[APPROVAL_MS][-1].strip() != 'Proceed'):
        raise Stop('CONSENT_UNVERIFIED')
    contact = [m.group(1) for s in seen[ADDRESS_MS] if (m := re.fullmatch(r'Are you going to send ([A-Za-z0-9._%+-]{1,64}@gmail\.com)', s.strip()))]
    if len(contact) != 1:
        raise Stop('CONTACT_UNVERIFIED')
    return contact[0]


def exact_path(row):
    a, c = row['accession'], row['cik']
    if not re.fullmatch(r'[0-9]{10}-[0-9]{2}-[0-9]{6}', a) or not re.fullmatch(r'[0-9]{10}', c) or not int(c):
        raise Stop('ORIGINAL_IDENTITY')
    return f"/Archives/edgar/data/{int(c)}/{a.replace('-', '')}/{a}.txt"


def plan_originals(result):
    rows = result['rows']
    out = []
    for pos, frozen in zip(POSITIONS, result['coverage']['original_audit_positions'], strict=True):
        row = rows[pos - 1] if pos <= len(rows) else None
        if (pos, row['accession'] if row else None) != (frozen['position'], frozen['accession']):
            raise Stop('ORIGINAL_POSITION')
        out.append(dict(position=pos, accession=row['accession'] if row else None, path=exact_path(row) if row else None))
    if len({r['path'] for r in out if r['path']}) != sum(r['path'] is not None for r in out):
        raise Stop('ORIGINAL_DUPLICATE')
    return out


def connection():
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_default_certs(ssl.Purpose.SERVER_AUTH)
    if not ctx.check_hostname or ctx.verify_mode != ssl.CERT_REQUIRED or ctx.keylog_filename is not None:
        raise Stop('TLS_CONFIG')
    return http.client.HTTPSConnection(HOST, 443, timeout=40, context=ctx)


class Client:
    def __init__(self, contact, emit, connect=connection):
        if not re.fullmatch(r'[A-Za-z0-9._%+-]{1,64}@gmail\.com', contact):
            raise Stop('CONTACT_UNVERIFIED')
        self._agent = 'Independent Filings Research ' + contact
        self.emit, self.connect = emit, connect
        self.routes, self.count, self.last = [ZIP_PATH], 0, None
        self.archive_ok = self.frozen = self.failed = False

    def freeze(self, plan):
        if self.frozen or self.count != 1 or not self.archive_ok or [r['position'] for r in plan] != list(POSITIONS):
            raise Stop('AUDIT_ROUTE_FREEZE')
        queue = []
        for r in plan:
            p, a = r['path'], r['accession']
            if p is None and a is None:
                continue
            m = re.fullmatch(r'/Archives/edgar/data/([1-9][0-9]{0,9})/([0-9]{18})/([0-9]{10}-[0-9]{2}-[0-9]{6})\.txt', p or '')
            if not m or m[3] != a or m[2] != a.replace('-', ''):
                raise Stop('AUDIT_ROUTE_SHAPE')
            queue.append(p)
        if len(set(queue)) != len(queue):
            raise Stop('AUDIT_ROUTE_DUPLICATE')
        self.routes.extend(queue)
        self.frozen = True

    def fetch(self, path):
        if self.failed or self.count >= len(self.routes) or path != self.routes[self.count] or self.count >= 7:
            raise Stop('ROUTE_OR_REPEAT_REFUSED')
        if self.last is not None:
            time.sleep(max(0, .55 - (time.monotonic() - self.last)))
        self.last = time.monotonic()
        self.count += 1
        archive = path == ZIP_PATH
        cap = ZIP_CAP if archive else ORIGINAL_CAP
        receipt = dict(ordinal=self.count, method='GET', host=HOST, path=path, status=None, received_bytes=0)
        self.emit(dict(event='request_start', at=utc(), **receipt))
        ended = 'INCOMPLETE'
        conn = None
        try:
            conn = self.connect()
            conn.request('GET', path, headers={'User-Agent': self._agent, 'Accept-Encoding': 'identity', 'Connection': 'close'})
            r = conn.getresponse()
            receipt['status'] = r.status
            if r.status != 200:
                if r.status in (401, 403, 429):
                    raise Stop('ACCESS_OR_RATE_STOP')
                if 300 <= r.status < 400:
                    raise Stop('REDIRECT_REFUSED')
                raise Stop('NON_200_STOP')
            hdr = {}
            for k, v in r.getheaders():
                k = k.lower()
                if k in ('content-length', 'content-type', 'content-encoding'):
                    if k in hdr:
                        raise Stop('AMBIGUOUS_RESPONSE_HEADERS')
                    hdr[k] = v.strip()
            length, ctype = hdr.get('content-length'), hdr.get('content-type', '').split(';', 1)[0].strip().lower()
            accepted = ('application/zip', 'application/x-zip-compressed', 'application/octet-stream') if archive else ('text/plain', 'text/html', 'application/octet-stream')
            if hdr.get('content-encoding', 'identity').lower() not in ('identity', '') or (ctype and ctype not in accepted):
                raise Stop('ENCODING_OR_MEDIA_REFUSED')
            if length is not None and (not re.fullmatch('[0-9]{1,12}', length) or not 1 <= int(length) <= cap):
                raise Stop('DECLARED_SIZE_REFUSED')
            length = int(length) if length is not None else None
            blocks, received = [], 0
            while received != cap:
                if time.monotonic() - self.last >= 180:
                    raise Stop('RESPONSE_DEADLINE')
                data = r.read(min(65536, cap - received))
                if not data:
                    break
                received += len(data)
                receipt['received_bytes'] = received
                if not blocks and not data.startswith(b'PK\x03\x04' if archive else b'<SEC-DOCUMENT>'):
                    raise Stop('SOURCE_SIGNATURE_REFUSED')
                blocks.append(data)
            if time.monotonic() - self.last >= 180:
                raise Stop('RESPONSE_DEADLINE')
            if received == cap and length != cap:
                raise Stop('BODY_CAP_STOP')
            if received == 0 or (length is not None and received != length):
                raise Stop('BODY_INCOMPLETE')
            raw = b''.join(blocks)
            receipt['sha256'] = sha(raw)
            self.archive_ok |= archive
            ended = 'OK'
            return raw
        except Stop as e:
            ended = e.args[0]
            raise
        except ssl.SSLError:
            ended = 'TLS_STOP'
            raise Stop(ended) from None
        except (OSError, http.client.HTTPException):
            ended = 'CONNECTION_OR_BODY_STOP'
            raise Stop(ended) from None
        finally:
            self.failed = ended != 'OK'
            if conn is not None:
                conn.close()
            self.emit(dict(event='request_end', at=utc(), result=ended, **receipt))


def verify_release(expected):
    p = HERE / 'LIVE-RELEASE.json'
    if not re.fullmatch('[0-9a-f]{64}', expected) or not p.is_file():
        raise Stop('RELEASE_REQUIRED')
    raw = p.read_bytes()
    if sha(raw) != expected:
        raise Stop('RELEASE_HASH')
    rec = json.loads(raw)
    if (rec.get('label'), rec.get('user_approval'), rec.get('host'), rec.get('archive_path'), rec.get('max_gets'), rec.get('original_positions')) != ('ONE_USE_SEC_Q2_2024', APPROVAL, HOST, ZIP_PATH, 7, list(POSITIONS)):
        raise Stop('RELEASE_SCOPE')
    hashes = rec.get('hashes')
    if not isinstance(hashes, dict) or set(hashes) != set(PATHS) or any(sha(p.read_bytes()) != hashes[n] for n, p in PATHS.items()) or any(hashes.get(n) != d for n, d in PINNED.items()):
        raise Stop('RELEASE_FILE_CHANGED')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_live(expected):
    verify_release(expected)
    if OUT.exists():
        raise Stop('ONE_USE_ALREADY_CLAIMED')
    # The only contact read. Never use an inherited key/header or persist the address.
    contact = approved_contact(NAV / 'session.jsonl')
    prep = load('filings_locked_v2', BUILDER / 'extractor.py')
    bulk = load('independent_bulk', HERE / 'independent_bulk.py')
    original = load('check_original', HERE / 'check_original.py')
    OUT.mkdir(exist_ok=False)
    ledger = OUT / 'requests.jsonl'
    def emit(event):
        with ledger.open('a', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(event, sort_keys=True) + '\n')
    dump(OUT/'attempt.json', dict(at=utc(), release_sha256=expected, user_approval=APPROVAL, status='single_use_consumed'))
    client = Client(contact, emit)
    del contact
    state = dict(status='INCOMPLETE', stage='archive_fetch', at=None)
    try:
        source = client.fetch(ZIP_PATH)
        state['stage'] = 'archive_extract'
        try:
            result = prep.extract(source)
        except prep.ExtractError as e:
            raise Stop('EXTRACT_' + str(e)) from None  # controlled labels only from reviewed pure extractor
        state['stage'] = 'local_cross_check'
        verified = bulk.audit(source, result)
        del source
        plan = plan_originals(result)
        dump(OUT/'extracted.json', result)
        dump(OUT/'independent.json', verified)
        dump(OUT/'original-plan.json', plan)
        client.freeze(plan)
        state['stage'] = 'original_checks'
        for item in plan:
            if not item['path']:
                continue
            raw = client.fetch(item['path'])
            card = original.check(raw, result['rows'][item['position'] - 1])
            dump(OUT/f"original-{item['position']:02d}.json", dict(item, sha256=sha(raw), **card))
            del raw
        state['status'] = 'COMPLETED'
    except Stop as e:
        state['status'] = e.args[0]
    except Exception as e:
        state['status'] = 'LOCAL_STOP_' + type(e).__name__
    finally:
        dump(OUT/'completion.json', dict(state, request_attempts=client.count, at=utc()))
    print(state['status'], state['stage'], 'GET attempts:', client.count)
    return 0 if state['status'] == 'COMPLETED' else 1


def cli(args):
    if args == ['--check']:
        load('offline_navigator_tests', HERE/'test_navigator.py').run()
        return 0
    if len(args) == 2 and args[0] == '--run':
        return run_live(args[1])
    print('No action. Use --check for offline fixtures. Live requires one exact release.')
    return 2


if __name__ == '__main__':
    try:
        sys.exit(cli(sys.argv[1:]))
    except Stop as e:
        sys.exit(e.args[0])
    except Exception as e:
        # Never print a request object, raw response, header, or journal text.
        sys.exit('STOP_' + type(e).__name__)
