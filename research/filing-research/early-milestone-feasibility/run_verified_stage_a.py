"""One navigator-owned, one-time Stage A launch. No literal contact in code/logs.

Use only with exact STAGE-A-RELEASE.json after the owner approved the header.
No network in --check mode. Any live path is single-use, with a durable attempt claim.
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
NAV = HERE.parent.parent
COLLECTOR = NAV.parent / '261205-refined-garnet' / 'data' / 'stage-a-v2'
RUNNER = COLLECTOR / 'stage_a_runner_v2.py'
SPEC = COLLECTOR / 'STAGE-A-SPEC-v2.md'
SCOPE = HERE / 'ARCHIVE-PILOT-SCOPE-v2.md'
OUT = HERE / 'stage-a-live-2026-12-06'
YEAR_BANDS = ((2800, 2829), (2840, 2899), (3330, 3399), (3670, 3679))
YEARS = (2018, 2021, 2024)
EXPECTED_ROUTES = tuple((y, f'/files/dera/data/financial-statement-data-sets/{y}q1.zip') for y in YEARS)
# Only these two user-authored records from the current chat are used, privately.
ADDRESS_RECORD_MS = 1796547192933
CONSENT_RECORD_MS = 1796547889476
ADDRESS_LINE = re.compile(r'^Are you going to send ([A-Za-z0-9._%+-]{1,64}@gmail\.com)$')
CONSENT_LINE = 'Just send my personal one, it is fine, proceed'


def approved_contact() -> str:
    found = {}
    with (NAV / 'session.jsonl').open(encoding='utf-8-sig') as journal:
        for raw in journal:
            if not (str(ADDRESS_RECORD_MS) in raw or str(CONSENT_RECORD_MS) in raw):
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            stamp = rec.get('timestamp')
            if rec.get('type') != 'user' or stamp not in (ADDRESS_RECORD_MS, CONSENT_RECORD_MS):
                continue
            if stamp in found or not isinstance(rec.get('content'), str):
                raise RuntimeError('Unverifiable approval record')
            found[stamp] = rec['content'].splitlines()
    if set(found) != {ADDRESS_RECORD_MS, CONSENT_RECORD_MS} or CONSENT_LINE not in found[CONSENT_RECORD_MS]:
        raise RuntimeError('Exact contact approval not found')
    matches = [m.group(1) for line in found[ADDRESS_RECORD_MS] if (m := ADDRESS_LINE.fullmatch(line.strip()))]
    if len(matches) != 1:
        raise RuntimeError('Exactly one approved contact required')
    return matches[0]


def digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def independent_frame(sub: bytes, year: int) -> list[dict]:
    # Relational-style reconstruction, separate from the author's selector. No name fields read.
    raw_lines = sub.decode('utf-8').split('\n')
    header = raw_lines[0].removesuffix('\r').split('\t')
    need = ['adsh', 'cik', 'form', 'filed', 'accepted', 'sic']
    cols = [header.index(k) for k in need]
    records = []
    for raw in raw_lines[1:]:
        if not raw:
            continue
        row = raw.removesuffix('\r').split('\t')
        if len(row) != len(header):
            continue
        a, c, form, filed, accepted, sic = (row[i] for i in cols)
        if re.fullmatch(r'\d{10}-\d{2}-\d{6}', a) and re.fullmatch(r'\d{1,10}', c):
            records.append((a, c.zfill(10), form, filed, accepted, sic))
    counts = collections.Counter(row[0] for row in records)
    eligible = []
    for a, c, form, filed, accepted, sic in records:
        if counts[a] != 1 or form not in ('10-K', '10-Q'):
            continue
        if not re.fullmatch(r'\d{8}', filed) or not re.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(\.\d{1,6})?', accepted):
            continue
        try:
            date_filed = dt.date(int(filed[:4]), int(filed[4:6]), int(filed[6:]))
            stamp = dt.datetime.fromisoformat(accepted)
        except ValueError:
            continue
        if dt.date(year, 1, 1) <= date_filed < dt.date(year, 4, 1) and stamp < dt.datetime(year, 4, 1):
            eligible.append((c, date_filed, stamp, a, form, filed, accepted, sic))
    latest = {}
    for row in sorted(eligible, key=lambda x:x[:4]):
        latest[row[0]] = row
    result = []
    for lo, hi in YEAR_BANDS:
        tag = f'{lo}-{hi}'
        choices = []
        for c, _, _, a, form, filed, accepted, sic in latest.values():
            if re.fullmatch(r'\d{4}', sic) and lo <= int(sic) <= hi:
                rank = digest(f'archive-milestone-v1|{year:04d}|{tag}|{c}'.encode('utf-8'))
                choices.append(dict(cik=c, accession=a, form=form, filed=filed, accepted_et=accepted, sic=sic, rank_sha256=rank))
        choices.sort(key=lambda t:(t['rank_sha256'], t['cik']))
        result.append(dict(band=tag, denominator_ciks=len(choices), selected=choices[:2], unfilled_slots=max(0, 2-len(choices))))
    return result


def main(check_only: bool) -> int:
    release = json.loads((HERE / 'STAGE-A-RELEASE.json').read_text(encoding='utf-8'))
    if release['label'] != 'STAGE_A_RELEASE' or release['purpose'] != 'one read-only official SEC metadata run':
        raise RuntimeError('No matching Stage A release')
    code = RUNNER.read_bytes()
    checks = {'runner_sha256': digest(code), 'spec_sha256': digest(SPEC.read_bytes()),
              'scope_sha256': digest(SCOPE.read_bytes()), 'launcher_sha256': digest(pathlib.Path(__file__).read_bytes())}
    if any(v != release.get(k) for k,v in checks.items()):
        raise RuntimeError('Frozen launch artifacts do not match the release')
    runner = types.ModuleType('stage_a_reviewed')
    runner.__file__ = str(RUNNER)
    exec(compile(code, str(RUNNER), 'exec'), runner.__dict__)
    if (runner.HOST, runner.PACKAGES, runner.UA_LABEL) != ('www.sec.gov', EXPECTED_ROUTES, 'Independent Filings Research'):
        raise RuntimeError('Host, package routes or label mismatch')
    if (runner.MAX_PLANNED_GETS, runner.MAX_TOTAL_RETRIES, runner.MAX_ARCHIVE_BODY_READS,
        runner.MAX_COMPRESSED_BYTES, runner.MAX_SUB_BYTES, runner.MIN_START_INTERVAL_S) != (3, 3, 3, 128*2**20, 48*2**20, 0.55):
        raise RuntimeError('Reviewed transport bounds mismatch')
    contact = approved_contact()
    ua = runner.validate_user_agent(runner.UA_LABEL + ' ' + contact)
    if check_only:
        print('Local approval matched; review hashes and bounds verified; no network used.')
        return 0
    if OUT.exists():
        raise RuntimeError('A live output directory exists; do not retry')
    with (HERE / 'STAGE-A-ATTEMPT.json').open('x', encoding='utf-8') as out:
        json.dump({'authorization_utc': release['authorization_utc'], 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                   'release_sha256': digest((HERE / 'STAGE-A-RELEASE.json').read_bytes())}, out)
    # No key logging (process-local only); no pre-existing files removed or global config changed.
    os.environ.pop('SSLKEYLOGFILE', None)
    matched = []
    select = runner.select_frame
    def compare_in_memory(sub_bytes, year):
        v = select(sub_bytes, year)
        if v['bands'] != independent_frame(sub_bytes, year):
            raise runner.StageAStop('INDEPENDENT_DRAW_MISMATCH', f'year {year}')
        matched.append(year)
        return v
    runner.select_frame = compare_in_memory
    result = runner.run_stage_a(approved_user_agent=ua, reviewed_release=release, out_dir=str(OUT))
    for target in ('stage-a-result.json', 'stage-a-ledger.jsonl'):
        data = (OUT / target).read_bytes()
        if contact.encode('ascii') in data or ua.encode('ascii') in data:
            raise RuntimeError('Unexpected sensitive material: no output')
    if result['completed_years'] != matched:
        raise RuntimeError('Offline draw receipt count mismatch')
    receipt = {'run_status':result['run_status'], 'stop_code':result['stop_code'], 'requests':result['requests'],
               'completed_years':matched, 'blocks_selected':result['blocks_selected'],
               'verified_draws':len(matched), 'release_sha256':digest((HERE / 'STAGE-A-RELEASE.json').read_bytes()),
               'result_sha256':digest((OUT / 'stage-a-result.json').read_bytes()),
               'ledger_sha256':digest((OUT / 'stage-a-ledger.jsonl').read_bytes())}
    with (OUT / 'navigator-verified.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if result['run_status'] == 'COMPLETE' else 2


if __name__ == '__main__':
    if sys.argv[1:] not in (['--check'], ['--run']):
        raise SystemExit('Specify --check or --run (no contact arguments).')
    try:
        sys.exit(main(sys.argv[1:] == ['--check']))
    except Exception as e:
        # Avoid echoing provider content, request headers, or the user's contact in a tool trace.
        print(json.dumps({'run_status':'LAUNCH_ERROR', 'error_class':type(e).__name__}))
        sys.exit(3)
