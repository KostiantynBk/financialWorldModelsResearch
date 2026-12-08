"""One fixed, contact-free public archive replay and six preset original checks."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import http.client
import importlib.util
import json
from pathlib import Path
import re
import sys
import time


HERE = Path(__file__).resolve().parent
V3 = HERE.parent.parent.parent/'261206-long-island'/'data'/'filings-offline-v3'
OUT = HERE/'numeric-v3-live-2026-12-06'
NOW = '2026-12-06T18:09:42.112Z'
ZIP_SHA = '698796e9f0946501d3dc74e7696a6c8c71cf32b66026e053722a784236b37761'
HOST = 'www.sec.gov'
CAP = 32 * 1024**2
SRC = {
    'extractor': (V3/'extractor.py','f1073ac55950ee7a9e2ec630e5e5cc0677c50824d8ae42301f9f8d92dd9f8d9e'),
    'independent_bulk_v3': (HERE/'independent_bulk_v3.py','621a95110bcddf76824c3f538980fe71f11b7c02332148c14a9158789ec28529'),
    'independent_bulk': (HERE/'independent_bulk.py','4055efd7649f496fe3480ad73c3d24ea431096868dd18cb19c8f77ccf776a046'),
    'check_original': (HERE/'check_original.py','1fdcd3524412fa0c4870189fe96e45bee44eb8748b58bd89a9ff1e7a96bb7d49'),
    'shortlist_only': (HERE/'shortlist_only.py','ce2163da85a1d0c7a0a58b8d039e72a3066f72710578fa7a001b5378ac726af2'),
    'original_runner_helpers': (HERE/'run_verified.py','f23998d4ef830000a6107243ebde2f1a39630fdf8947c7dbf68f98200635e86d'),
}
SEALED = HERE/'company-list-2026-12-06'/'companies.json'
STRUCT = HERE/'company-list-2026-12-06'/'structure.json'
SEALED_SHA = '85c8033c039c74e0eac55b14eb4e95130d2143fca8284e0fae25d72662662581'
STRUCT_SHA = 'a02d70498e57453ddd6f870743faa40e11ac85bf8185276e678f8cf51efc1570'


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def get_exact(path, sha):
    b = path.read_bytes()
    need(digest(b)==sha, 'pinned_input_changed')
    return b


def modules():
    out = {}
    for key, (p, sha) in SRC.items():
        raw = get_exact(p,sha)
        mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location(key,p))
        sys.modules[key] = mod
        exec(compile(raw,str(p),'exec'),mod.__dict__)
        out[key] = mod
    return out


def save(name, value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(value,ensure_ascii=True,sort_keys=True,indent=2)+'\n')


def value(pair, side):
    return pair[side]['value'] if pair['status']=='usable' else None


def direction(x):
    return 'up' if x>0 else 'down' if x<0 else 'flat'


def cards(result, frozen, verify):
    counts, records = Counter(), []
    for row, identity in zip(result['rows'],frozen['rows'],strict=True):
        need((row['cik'],row['accession'])==(identity['cik'],identity['accession']), 'identity_before_join')
        s,g,m,c = row['quarterly_pnl']['sales'],row['quarterly_pnl']['gross_profit'],row['quarterly_pnl']['gross_margin'],row['ytd_cash']['operating_cash_flow']
        sc,sp,gc,gp,cc,cp = [value(p,side) for p in (s,g,c) for side in ('current','prior')]
        if m['status']=='usable':
            ds = direction(Fraction(sc)-Fraction(sp))
            dm = direction(Fraction(gc)/Fraction(sc)-Fraction(gp)/Fraction(sp))
            group = f'{ds}_sales__{dm}_margin'
        else:
            ds = dm = None
            group = 'unresolved_sales_margin'
        counts[group]+=1
        records.append(dict(position=row['sample_position'],company=identity['company'],cik=row['cik'],
            accession=row['accession'],filed_et=row['filed_et'],report_period=row['period'],fiscal_period=row['fiscal_period'],
            source=identity['source'],sic=row['sic'],sales_current_usd=sc,sales_prior_usd=sp,
            gross_profit_current_usd=gc,gross_profit_prior_usd=gp,
            margin_current_percent=m['current_percent'],margin_prior_percent=m['prior_percent'],margin_change_pp=m['change_percentage_points'],
            cash_ytd_current_usd=cc,cash_ytd_prior_usd=cp,sales_status=s['status'],gross_profit_status=g['status'],
            margin_status=m['status'],cash_ytd_status=c['status'],usable_all=row['usable_all'],
            sales_direction=ds,margin_direction=dm,group=group,
            cash_ytd_direction=direction(Fraction(cc)-Fraction(cp)) if cc is not None and cp is not None else None))
    need({k:n for k,n in counts.items() if k!='unresolved_sales_margin'}==verify['sales_margin_direction_counts'],'direction_audit')
    return dict(records=records,count=dict(counts),both_higher=counts['up_sales__up_margin'],
                comparable_sales_margin=len(records)-counts['unresolved_sales_margin'])


def fetch_original(route, ordinal, agent, connect, receipt):
    c = connect()  # reviewed TLS context, no proxy/redirects
    mark=time.monotonic()
    try:
        c.request('GET',route,headers={'User-Agent':agent,'Accept-Encoding':'identity','Connection':'close'})
        r=c.getresponse();receipt['status']=r.status
        need(r.status==200,'original_http_stop')
        enc=r.headers.get_all('Content-Encoding',[])
        length=r.headers.get_all('Content-Length',[])
        ctype=r.headers.get_all('Content-Type',[])
        need(not enc or [x.lower() for x in enc]==['identity'],'original_encoding')
        need(len(ctype)<=1 and (not ctype or ctype[0].lower().split(';')[0].strip() in ('text/plain','text/html','application/octet-stream')),'original_media')
        need(len(length)<=1 and (not length or (re.fullmatch(r'[0-9]{1,10}',length[0]) and 0<int(length[0])<=CAP)), 'original_length')
        buf=bytearray()
        for chunk in iter(lambda:r.read(min(65536,CAP+1-len(buf))),b''):
            buf.extend(chunk);receipt['bytes']=len(buf)
            need(len(buf)<=CAP and time.monotonic()-mark<180,'original_body_cap_or_deadline')
            need(len(buf)<14 or buf.startswith(b'<SEC-DOCUMENT>'),'original_signature')
        need(buf.startswith(b'<SEC-DOCUMENT>') and (not length or len(buf)==int(length[0])),'original_body_incomplete')
        body=bytes(buf);receipt['body_sha256']=digest(body)
        return body
    finally:
        c.close()
        receipt['end']=stamp()
        save(f'original-request-{ordinal}.json',receipt)


def run(key):
    raw_release=get_exact(HERE/'LIVE-NUMERIC-v3-RELEASE.json',key)
    r=json.loads(raw_release)
    need((r['archive'],r['user_request'],r['scope'],r['max_originals'])==(ZIP_SHA,NOW,'unchanged_30_public_filings',6),'release_scope')
    get_exact(Path(__file__),r['runner_sha256']);get_exact(HERE/'LIVE-NUMERIC-v3-SCOPE.md',r['scope_sha256'])
    mods=modules()
    frozen=json.loads(get_exact(SEALED,SEALED_SHA))
    struct=json.loads(get_exact(STRUCT,STRUCT_SHA))
    need(len(frozen['rows'])==30 and frozen['archive_sha256']==ZIP_SHA,'frozen_scope')
    api=mods['shortlist_only']; tools=mods['original_runner_helpers']; x=mods['extractor']; q=mods['independent_bulk_v3']; o=mods['check_original']
    need(api.HOST==HOST and api.ZIP_SHA==ZIP_SHA,'archive_transport')
    OUT.mkdir(exist_ok=False)
    save('claim.json',{'at':stamp(),'release_sha256':key,'user_request':NOW,'status':'consumed','personal_contact':False})
    api.OUT=OUT;api.REQUESTED_AT=NOW  # Use only the earlier reviewed generic-agent archive transport.
    raw=None
    original_attempts=0
    phase='archive'; verified=False
    try:
        raw=api.get_exact({},key)
        phase='extract'
        result=x.extract(raw)
        phase='independent'
        check=q.audit(raw,result,frozen)
        need(check['num_rows']==struct['num_physical_rows'] and {str(k):v for k,v in check['num_raw_field_count_deltas'].items()}==struct['field_count_delta'],'archive_structure_agreement')
        del raw; raw=None
        overview=cards(result,frozen,check)
        plan=tools.plan_originals(result)
        save('financial-evidence.json',result)
        save('independent-check.json',check)
        save('company-financials.json',overview)
        save('original-plan.json',plan)
        verified=True
        print('Saved',len(overview['records']),'financial cards;',overview['comparable_sales_margin'],'sales/margin comparable;',overview['both_higher'],'both higher',flush=True)
        phase='original_checks'
        for item in plan:
            if item['path'] is None:continue
            original_attempts+=1
            need(original_attempts<=6 and item['path']==tools.exact_path(result['rows'][item['position']-1]),'original_route')
            time.sleep(.55)
            receipt=dict(at=stamp(),host=HOST,path=item['path'],position=item['position'],method='GET',status=None,bytes=0,personal_contact=False)
            save(f'original-start-{original_attempts}.json',receipt)
            body=fetch_original(item['path'],original_attempts,api.UA,tools.connection,receipt)
            report=o.check(body,result['rows'][item['position']-1]);del body
            save(f"original-{item['position']:02d}.json",dict(item,**report))
        save('completion.json',dict(at=stamp(),status='complete',numeric_verified=True,original_attempts=original_attempts))
        return 0
    except Exception as e:
        safe=str(e) if isinstance(e,(ValueError,x.ExtractError)) and re.fullmatch(r'[a-zA-Z0-9_:.]{1,90}',str(e)) else type(e).__name__
        # Preserve numeric files already independently verified; if the known archive reached a parser stop,
        # use its in-memory structure-level checks without a new request or raw-data retention.
        if raw is not None and phase in ('extract','independent'):
            try:save('framing-diagnostic.json',api.diagnostic(raw))
            except Exception:pass
        save('completion.json',dict(at=stamp(),status='stopped',phase=phase,reason=safe,
                                   numeric_verified=verified,original_attempts=original_attempts))
        print(phase,safe,'numeric verified:',verified,'original requests:',original_attempts,flush=True)
        return 1


if __name__=='__main__':
    try:
        need(len(sys.argv)==3 and sys.argv[1]=='--run' and re.fullmatch('[a-f0-9]{64}',sys.argv[2]),'exact_release_required')
        sys.exit(run(sys.argv[2]))
    except Exception as e:
        sys.exit('Unreleased run or startup failure: '+type(e).__name__)
