"""One audit-gated, private local metadata retrieval. No email literal/output.
--check is offline. --run uses frozen B1 code and the owner's prior Stage A contact consent.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import os
import pathlib
import re
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
NAV = HERE.parent.parent
COLLECTOR = NAV.parent / '261205-refined-garnet' / 'data' / 'stage-b1'
OUT = HERE / 'stage-b1-live-2026-12-06'
MARKER = HERE / 'STAGE-B1-ATTEMPT.json'
REL = HERE / 'STAGE-B1-RELEASE.json'
NAME = 'Independent Filings Research'
YEARS = (2018,2021,2024)
MIB = 2**20
PATH = re.compile(r'/submissions/CIK([0-9]{10})(?:-submissions-[0-9]{3,6})?\.json')


def digest(b):
    return hashlib.sha256(b).hexdigest()


def module(p, expected):
    b = p.read_bytes()
    if digest(b) != expected:
        raise RuntimeError('Reviewed digest mismatch')
    m = types.ModuleType('reviewed_' + p.stem)
    m.__file__ = str(p)
    exec(compile(b,str(p),'exec'),m.__dict__)
    return m


def independently_check_queue(result, blocks):
    queue = result['queue']
    sk = lambda row:(row['filing_date'], int(row['cik']), row['accession'])
    year_queues = [sorted([r for r in queue if r['year']==y],key=sk) for y in YEARS]
    rr = [item for chunk in itertools.zip_longest(*year_queues) for item in chunk if item is not None]
    if rr != queue or len({(r['year'], r['cik'], r['accession']) for r in queue}) != len(queue):
        raise RuntimeError('Frozen queue order or uniqueness differs')
    used, rows = set(), []
    for i,r in enumerate(queue,1):
        y = r['year']; c = r['cik']; a = r['accession']
        if r['seq'] != i or (y,c) not in blocks or r['form'] not in ('8-K','10-Q','10-K'):
            raise RuntimeError('Unexpected row')
        if set(r) != {'seq','year','cik','accession','form','filing_date','acceptance_raw','acceptance_basis','as_of',
                      'primary_document','flags','sources','in_b2_prefix'}:
            raise RuntimeError('Unexpected data retained')
        start,end = dt.date(y,4,1),dt.date(y,9,30)
        filed = dt.date.fromisoformat(r['filing_date']); accepted = dt.datetime.fromisoformat(r['acceptance_raw'].replace('Z','+00:00'))
        if not (start <= filed <= end and start <= accepted.date() <= end and start <= (accepted-dt.timedelta(hours=4)).date() <= end):
            raise RuntimeError('Historical-window check failed')
        prefix = len(used)<150 and a not in used
        if prefix:
            used.add(a)
        if r['in_b2_prefix'] is not prefix:
            raise RuntimeError('Prefix differs')
        rows.append([i,y,c,a,prefix])
    if digest(json.dumps(rows, separators=(',',':')).encode()) != result['queue_sha256']:
        raise RuntimeError('Queue hash mismatch')
    if result['b2_prefix']['size'] != len(used):
        raise RuntimeError('Prefix count mismatch')
    return len(queue), len(used)


def main(check=False):
    rel = json.loads(REL.read_text(encoding='utf-8'))
    if rel.get('label') != 'STAGE_B1_RELEASE' or rel.get('attempt_marker_path') != str(MARKER) or rel.get('launcher_sha256') != digest(pathlib.Path(__file__).read_bytes()):
        raise RuntimeError('No matching exact release')
    p = HERE / 'stage-a-live-2026-12-06' / 'stage-a-result.json'
    for path,key in ((COLLECTOR/'STAGE-B1-SPEC.md','spec_sha256'),(HERE/'ARCHIVE-STAGE-B-SCOPE.md','scope_sha256'),(p,'input_sha256')):
        if digest(path.read_bytes()) != rel[key]:
            raise RuntimeError('Frozen input or rule file mismatch')
    a = json.loads(p.read_bytes())
    blocks = {(pkg['year'],r['cik']) for pkg in a['packages'] for b in pkg['bands'] for r in b['selected']}
    allowed = {c for _,c in blocks}
    if len(blocks) != 24 or len(allowed) != 23 or a['run_status'] != 'COMPLETE':
        raise RuntimeError('Unexpected source cohort')
    r = module(COLLECTOR/'stage_b1_runner.py',rel['runner_sha256'])
    if (r.HOST, r.UA_LABEL, r.MAX_PLANNED_GETS, r.MAX_TOTAL_RETRIES, r.MAX_PAGES_PER_BLOCK, r.MAX_RESPONSE_BYTES,
        r.MAX_TOTAL_BODY_BYTES, r.B2_PREFIX_CAP, r.MIN_START_INTERVAL_S) != ('data.sec.gov',NAME,72,6,2,8*MIB,128*MIB,150,0.55):
        raise RuntimeError('Reviewed limits mismatch')
    a_release = json.loads((HERE/'STAGE-A-RELEASE.json').read_text(encoding='utf-8'))
    secret_source = module(HERE/'run_verified_stage_a.py',a_release['launcher_sha256'])
    contact = secret_source.approved_contact()
    ua = r.validate_user_agent(NAME + ' ' + contact)
    if check:
        print('B1 hash, consent and scope checks passed locally; no network used.')
        return 0
    if OUT.exists() or MARKER.exists():
        raise RuntimeError('Prior attempt exists; no rerun')
    os.environ.pop('SSLKEYLOGFILE',None)
    calls = []
    metered = 0
    original_get = r.https_get
    original_classify = r.classify
    def extra_bounds(path, supplied):
        nonlocal metered
        match = PATH.fullmatch(path)
        if not match or match[1] not in allowed or supplied != ua or len(calls)>=78 or metered+8*MIB+1>128*MIB:
            raise r.StageBStop('NAVIGATOR_SCOPE_STOP','audit transport bounds')
        calls.append(path)
        ans = original_get(path,supplied)
        metered += len(ans.body) + int(bool(ans.truncated))
        return ans
    def stricter_classifier(ans):
        decision = original_classify(ans)
        if decision=='OK':
            try:
                data=r.decode_body(ans.body,ans.headers.get('content-encoding')).lstrip()
            except r.SchemaGap:
                return decision  # fail closed via the author's parse/schema handling
            if data.startswith(b'<') or (not data.startswith((b'{',b'[')) and r.DENIAL_PATTERNS.search(data[:65536])):
                return 'DENIED'
        return decision
    r.https_get = extra_bounds
    r.classify = stricter_classifier
    result=r.run_stage_b1(approved_user_agent=ua,reviewed_release=rel,out_dir=str(OUT))
    observed = {}
    for name in ('b1-result.json', 'b1-ledger.jsonl'):
        data=(OUT/name).read_bytes()
        if contact.encode('ascii') in data or NAME.encode('ascii') in data:
            raise RuntimeError('Sensitive material unexpectedly retained')
        observed[name]=digest(data)
    metadata_count,prefix=independently_check_queue(result,blocks)
    ledger=[json.loads(line) for line in (OUT/'b1-ledger.jsonl').read_text(encoding='utf-8').splitlines()]
    if [x['route'] for x in ledger] != calls:
        raise RuntimeError('Request receipt mismatch')
    summary={'run_status':result['run_status'],'stop_code':result['stop_code'],'requests':result['requests'],
             'metadata_count':metadata_count,'b2_prefix_count':prefix,'coverage_summary':result['coverage_summary'],
             'excluded_receipt_count':len(result['excluded_receipts']),'queue_sha256':result['queue_sha256'],
             'blocks_total':result['blocks_total'],'blocks_not_reached':result['blocks_not_reached'],'result_hashes':observed,
             'release_sha256':digest(REL.read_bytes()),'http_status_counts':{str(k):sum(e.get('status')==k for e in ledger) for k in set(e.get('status') for e in ledger)}}
    with (OUT/'navigator-verified.json').open('x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2,sort_keys=True)
    print(json.dumps(summary,indent=2,sort_keys=True))
    return 0 if result['run_status']=='COMPLETE' else 2


if __name__=='__main__':
    if sys.argv[1:] not in (['--check'],['--run']):
        raise SystemExit('Specify --check or --run; no address arguments.')
    try:
        sys.exit(main(sys.argv[1:] == ['--check']))
    except Exception as e:
        print(json.dumps({'run_status':'LAUNCH_ERROR','error_class':type(e).__name__}))
        sys.exit(3)
