"""One read-only run on the frozen B1 prefix. Contact is injected in process only.
Local audit rechecks phrase hits; retain literal phrase/offset/count but no surrounding text.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import sys
import types

HERE=pathlib.Path(__file__).resolve().parent
NAV=HERE.parent.parent
COLLECTOR=NAV.parent/'261205-refined-garnet'/'data'/'stage-b2'
OUT=HERE/'stage-b2-live-2026-12-06'
MARKER=HERE/'STAGE-B2-ATTEMPT.json'
REL=HERE/'STAGE-B2-RELEASE.json'
MIB=2**20
PATH=re.compile(r'(/Archives/edgar/data/[0-9]{1,10}/[0-9]{18}/)([A-Za-z0-9][A-Za-z0-9._-]{0,119})')
PHRASES=['first production-scale batch','first production scale batch','first commercial-scale batch','first commercial scale batch',
         'first commercial-sized batch','first full-scale batch','first industrial-scale batch','first commercial batch','first commercial lot',
         'first commercial-scale production run','first commercial production run','first production batch','first commercial-scale production',
         'first commercial production','first production run','first batch','first commercial quantities']


def digest(b):
    return hashlib.sha256(b).hexdigest()


def module(p,expected):
    b=p.read_bytes()
    if digest(b)!=expected:
        raise RuntimeError('Reviewed digest mismatch')
    m=types.ModuleType('reviewed_'+p.stem);m.__file__=str(p)
    exec(compile(b,str(p),'exec'),m.__dict__)
    return m


def counts_on_text(text):
    allowed='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    expected={}
    for tag in PHRASES:
        word=tag.replace('-',' ')
        offsets=[];p=0
        while (i:=text.find(word,p))>=0:
            j=i+len(word);p=i+1
            if (i==0 or text[i-1] not in allowed) and (j==len(text) or text[j] not in allowed):
                offsets.append(i)
                p=j
        if offsets:
            expected[tag]=(len(offsets),offsets[:3])
    return expected


def main(check=False):
    rel=json.loads(REL.read_text(encoding='utf-8'))
    if rel.get('label')!='STAGE_B2_RELEASE' or rel.get('attempt_marker_path')!=str(MARKER) or rel.get('launcher_sha256')!=digest(pathlib.Path(__file__).read_bytes()):
        raise RuntimeError('No matching exact release')
    inp=HERE/'stage-b1-live-2026-12-06'/'b1-result.json'
    for path,key in ((COLLECTOR/'STAGE-B2-SPEC.md','spec_sha256'),(HERE/'ARCHIVE-STAGE-B-SCOPE.md','scope_sha256'),(inp,'input_sha256')):
        if digest(path.read_bytes())!=rel[key]:
            raise RuntimeError('Frozen input or rule file mismatch')
    b1=json.loads(inp.read_bytes())
    prefix=[x for x in b1['queue'] if x['in_b2_prefix']]
    if b1['run_status']!='COMPLETE' or b1['queue_sha256']!=rel['queue_sha256'] or len(prefix)!=150:
        raise RuntimeError('Frozen inventory inconsistent')
    by_accession={x['accession']:x for x in prefix}
    allowed={f"/Archives/edgar/data/{int(x['cik'])}/{x['accession'].replace('-','')}/":x for x in prefix}
    r=module(COLLECTOR/'stage_b2_runner.py',rel['runner_sha256'])
    if (r.HOST,r.UA_LABEL,r.MAX_PLANNED_GETS,r.MAX_TOTAL_RETRIES,r.MAX_INDEX_BYTES,r.MAX_DOC_BYTES,r.MAX_TOTAL_BODY_BYTES,
        r.MIN_START_INTERVAL_S,[x[1] for x in r.PHRASES])!=('www.sec.gov','Independent Filings Research',600,12,1*MIB,8*MIB,256*MIB,0.55,PHRASES):
        raise RuntimeError('Scope differs')
    ar=json.loads((HERE/'STAGE-A-RELEASE.json').read_text(encoding='utf-8'))
    contact=module(HERE/'run_verified_stage_a.py',ar['launcher_sha256']).approved_contact()
    ua=r.validate_user_agent(r.UA_LABEL+' '+contact)
    if check:
        sample='first batch, second batch, first commercial scale batch; first batches; first commercial lot.'
        assert counts_on_text(sample)=={h['phrase']:(h['count'],[v['offset'] for v in h['locators']]) for h in r.screen(sample)}
        print('B2 scope, exact input, consent and independent clue checks passed; offline.')
        return 0
    if OUT.exists() or MARKER.exists():
        raise RuntimeError('Prior attempt exists; no rerun')
    os.environ.pop('SSLKEYLOGFILE',None)
    calls=[];metered=0;n_screened=0;clock_skips=[]
    get=r.https_get;parse=r.parse_index;screen=r.screen
    def bounds(path,supplied,limit):
        nonlocal metered
        m=PATH.fullmatch(path)
        if not m or m[1] not in allowed or supplied!=ua or len(calls)>=612 or limit not in (1*MIB,8*MIB) or metered+limit+1>256*MIB:
            raise r.StageBStop('NAVIGATOR_SCOPE_STOP','audit transport bounds')
        if limit==1*MIB and m[2]!=allowed[m[1]]['accession']+'-index.htm':
            raise r.StageBStop('NAVIGATOR_SCOPE_STOP','archive index mismatch')
        calls.append(path)
        ans=get(path,supplied,limit)
        metered+=len(ans.body)+int(bool(ans.truncated))
        return ans
    def temporal(body,adsh):
        idx=parse(body,adsh)
        q=by_accession[adsh]
        at=idx['accepted_et']
        # For this pilot, without verified index clock do not fetch or retain the document.
        try:
            dt.datetime.fromisoformat(at)
        except (TypeError,ValueError):
            clock_skips.append(adsh)
            idx['docs']=[]
        idx['docs']=[d for d in idx['docs'] if d['link_cik'].zfill(10)==q['cik']]
        return idx
    def audit_screen(norm):
        nonlocal n_screened
        v=screen(norm)
        actual={h['phrase']:(h['count'],[q['offset'] for q in h['locators']]) for h in v}
        if counts_on_text(norm)!=actual:
            raise r.StageBStop('INDEPENDENT_SCREEN_MISMATCH','literal phrase counts')
        for h in v:
            for q in h['locators']:
                q.pop('snippet',None)
        n_screened+=1
        return v
    r.https_get=bounds;r.parse_index=temporal;r.screen=audit_screen
    result=r.run_stage_b2(approved_user_agent=ua,reviewed_release=rel,out_dir=str(OUT))
    observed={}
    for f in ('b2-result.json','b2-ledger.jsonl'):
        raw=(OUT/f).read_bytes()
        if contact.encode('ascii') in raw or ua.encode('ascii') in raw or b'"snippet"' in raw:
            raise RuntimeError('Unexpected sensitive material: no output')
        observed[f]=digest(raw)
    ledger=[json.loads(line) for line in (OUT/'b2-ledger.jsonl').read_text(encoding='utf-8').splitlines()]
    if [v['route'] for v in ledger]!=calls:
        raise RuntimeError('Request receipt mismatch')
    s=result['summary']
    if [v['accession'] for v in result['accessions']]!=[p['accession'] for p in prefix[:s['accessions_attempted']]]:
        raise RuntimeError('Unexpected retrieval order')
    if s['documents_screened']!=n_screened:
        raise RuntimeError('Screen ledger mismatch')
    report={'run_status':result['run_status'],'stop_code':result['stop_code'],'requests':result['requests'],'summary':s,
            'clock_skips_without_doc_read':len(clock_skips),'independently_checked_documents':n_screened,'result_hashes':observed,
            'release_sha256':digest(REL.read_bytes()),'http_status_counts':{str(k):sum(e.get('status')==k for e in ledger) for k in set(e.get('status') for e in ledger)}}
    with (OUT/'navigator-verified.json').open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,sort_keys=True)
    report['summary']={k:v for k,v in s.items() if k!='phrase_totals'}
    print(json.dumps(report,indent=2,sort_keys=True))
    return 0 if result['run_status']=='COMPLETE' else 2


if __name__=='__main__':
    if sys.argv[1:] not in (['--check'],['--run']):
        raise SystemExit('Specify --check or --run; no address arguments.')
    try:
        sys.exit(main(sys.argv[1:]==['--check']))
    except Exception as e:
        print(json.dumps({'run_status':'LAUNCH_ERROR','error_class':type(e).__name__}))
        sys.exit(3)
