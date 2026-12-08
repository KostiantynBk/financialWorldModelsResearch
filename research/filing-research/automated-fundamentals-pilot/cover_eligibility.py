"""One read-only eligibility pass on the sealed 30 names. Only original cover prefixes.
No price, output changes to the pilot, milestone crawl, contact, proxy or retries.
"""
import codecs
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from html.parser import HTMLParser
import http.client
import importlib.util
import json
from pathlib import Path
import re
import ssl
import sys
import time

HERE = Path(__file__).resolve().parent
OUT = HERE/'eligibility-2026-12-07'
HOST = 'www.sec.gov'
APP = 'Craft Agent (one-off public filing cover verification; https://thecraftagents.com/docs)'
CAP = 1024**2
REQUEST = '2026-12-07T09:04:39.098Z'
PIN = {
    'company-list-2026-12-06/companies.json': '85c8033c039c74e0eac55b14eb4e95130d2143fca8284e0fae25d72662662581',
    'numeric-v3-live-2026-12-06/company-financials.json': 'c15229ba9486aef2923d8ef6ce7fcb9b4c05643f35ac7c6dbe7b722e41ddd923',
    'independent_bulk.py': '4055efd7649f496fe3480ad73c3d24ea431096868dd18cb19c8f77ccf776a046',
    'check_original.py': '1fdcd3524412fa0c4870189fe96e45bee44eb8748b58bd89a9ff1e7a96bb7d49',
}
CHECKED_RX = r'(?:[☑☒✓✔]|\[\s*[xX]\s*\])'
EMPTY_RX = r'(?:☐|□|\[\s*\])'
CHECKBOX = re.compile(r'\b(?:is|was) a shell company\s*\(\s*as defined in [^)]{1,100}\)\s*\.?\s*Yes\s*(' + CHECKED_RX + '|' + EMPTY_RX + r')\s*No\s*(' + CHECKED_RX + '|' + EMPTY_RX + r')',re.I)
SEC_ID = re.compile(r'[0-9]{10}-[0-9]{2}-[0-9]{6}')


def need(ok, label):
    if not ok: raise ValueError(label)


def stamp(): return datetime.now(timezone.utc).isoformat()


def signed(rel):
    b = (HERE/rel).read_bytes()
    need(sha256(b).hexdigest()==PIN[rel],'pinned_input_changed')
    return b


def module(key):
    rel = key+'.py'
    data = signed(rel)
    sp = importlib.util.spec_from_file_location(key,HERE/rel)
    o = importlib.util.module_from_spec(sp)
    sys.modules[key]=o
    exec(compile(data,str(HERE/rel),'exec'),o.__dict__)
    return o


def save(name, value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as s:
        s.write(json.dumps(value,ensure_ascii=True,sort_keys=True,indent=2)+'\n')


class ShellSignals(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.candidates = [], []
        self.current = None
        self.hidden = 0

    def handle_starttag(self,k,atts):
        a = {n:v or '' for n,v in atts}
        if k in ('script','style','ix:header','ix:hidden'):
            self.hidden += 1
        if k=='ix:nonnumeric' and a.get('name','').lower()=='dei:entityshellcompany':
            self.current = (a,[])
        if not self.hidden and k in ('div','p','td','br','tr','li'):
            self.parts.append(' ')

    def handle_endtag(self,k):
        if k in ('script','style','ix:header','ix:hidden'):
            self.hidden=max(0,self.hidden-1)
        if k=='ix:nonnumeric' and self.current is not None:
            a, chunks = self.current
            s,f=' '.join(''.join(chunks).split()),a.get('format','').lower()
            val=None
            if f in ('ixt:fixed-true','ixt:fixed-false','ixt:booleantrue','ixt:booleanfalse'):
                val=f in ('ixt:fixed-true','ixt:booleantrue')
            elif not f and s in ('true','false','0','1'):
                val=s in ('true','1')
            elif f in ('ixt-sec:boolballotbox','ixt:boolballotbox') and (re.fullmatch(CHECKED_RX,s) or re.fullmatch(EMPTY_RX,s)):
                val=bool(re.fullmatch(CHECKED_RX,s))
            if a.get('xsi:nil','').lower() not in ('true','1') and not a.get('continuedat'):
                self.candidates.append((a.get('contextref',''),val))
            self.current=None
        if not self.hidden and k in ('div','p','td','li','tr'): self.parts.append(' ')

    def handle_data(self,d):
        if len(self.parts)<100000 and not self.hidden:self.parts.append(d)
        if self.current is not None:self.current[1].append(d)

    def checked(self):
        content=' '.join(''.join(self.parts).split())
        states=set()
        for m in CHECKBOX.finditer(content):
            yes,no=[bool(re.fullmatch(CHECKED_RX,x)) for x in m.groups()]
            if yes and no:states.update((True,False))
            elif yes!=no:states.add(yes)
        return states


def route(row):
    a,c=row['accession'],row['cik']
    need(SEC_ID.fullmatch(a) and re.fullmatch('[0-9]{10}',c) and int(c)>0,'identity_scope')
    return f'/Archives/edgar/data/{int(c)}/{a.replace("-","")}/{a}.txt'


def decode_cover(prefix,row,o):
    head, sep, docs = prefix.partition(b'</SEC-HEADER>')
    if not (prefix.startswith(b'<SEC-DOCUMENT>') and sep):return {'shell':'unknown','note':'header_not_in_prefix'}
    def header(k, pattern):
        return re.findall(rb'(?m)^\s*'+re.escape(k)+rb'\s*('+pattern+rb')[ \t\r]*$',head)
    ids=header(b'CENTRAL INDEX KEY:',rb'[0-9]{1,10}')
    try:
        typ=header(b'CONFORMED SUBMISSION TYPE:',rb'10-Q')
        filed=header(b'FILED AS OF DATE:',rb'[0-9]{8}')
        clock=header(b'<ACCEPTANCE-DATETIME>',rb'[0-9]{14}')
        a=header(b'ACCESSION NUMBER:',rb'[0-9]{10}-[0-9]{2}-[0-9]{6}')
        need(len(ids)>0 and str(int(row['cik'])).encode() in [str(int(z)).encode() for z in ids] and typ==[b'10-Q'] and a==[row['accession'].encode()] and len(filed)==len(clock)==1,'header_identity')
        actual_filed=datetime.strptime(filed[0].decode(),'%Y%m%d').date().isoformat()
        actual_at=datetime.strptime(clock[0].decode(),'%Y%m%d%H%M%S').isoformat(sep=' ')
        need(actual_filed==row['filed_et'] and max(actual_filed,actual_at[:10])==row['cutoff_day_et'],'filing_day_different')
    except (ValueError,TypeError):return {'shell':'unknown','note':'original_identity_or_day_not_reconciled'}
    primary=o.PRIMARY.search(docs)
    if not primary:return {'shell':'unknown','note':'primary_not_in_prefix'}
    start=docs.find(b'<TEXT>',primary.end(),primary.end()+8192)
    if start==-1:return {'shell':'unknown','note':'primary_start_not_in_prefix'}
    part, marker, _=docs[start+6:].partition(b'</TEXT>')
    part=codecs.getincrementaldecoder('utf-8-sig')('strict').decode(part,final=bool(marker))
    pars=o.Inline();pars.feed(part);pars.close()
    plain=ShellSignals();plain.feed(part);plain.close()
    visible=plain.checked() if len({int(i) for i in ids})==1 else set()
    structured={v for ref,v in plain.candidates if v is not None and o.own_context(pars,ref,row['cik'])}
    evidence=visible|structured
    cvr=o.listing(pars,row['cik'])
    return dict(shell=('yes' if evidence=={True} else 'no' if evidence=={False} else 'unknown'),
                visible_checkbox=sorted(visible), structured_dei=sorted(structured),
                note=('conflicting_shell_signals' if len(evidence)>1 else 'shell_flag_not_found' if not evidence else 'dated_cover_flag'),
                listing=cvr, actual_filed=actual_filed, accepted_et_second=actual_at)


def read_prefix(path, ctx, receipt):
    c=http.client.HTTPSConnection(HOST,443,timeout=27,context=ctx)
    try:
        c.request('GET',path,headers={'User-Agent':APP,'Accept-Encoding':'identity','Connection':'close'})
        r=c.getresponse();receipt['status']=r.status
        need(r.status==200,'http_stop')
        need((r.getheader('Content-Encoding') or 'identity').strip().lower()=='identity','response_encoding')
        v=r.read(CAP);receipt['prefix_bytes']=len(v);receipt['prefix_sha256']=sha256(v).hexdigest()
        need(v.startswith(b'<SEC-DOCUMENT>'),'unexpected_signature')
        return v
    finally:c.close()


def card(row, fin, cov):
    shell=cov['shell'];listed=cov.get('listing',{}).get('status')=='cover_common_major_us'
    passed=shell=='no' and listed
    rule='Excluded: reported shell' if shell=='yes' else 'Non-shell and exchange common' if passed else 'Needs cover verification'
    s=fin['sales_current_usd']; activity='Positive reported sales' if s is not None and Decimal(s)>0 else 'Operations/R&D not established here'
    return dict(position=row['rank'],company=row['company'],cik=row['cik'],accession=row['accession'],
                filed_et=row['filed_et'],source=row['source'],shell=shell,listing_checked=listed,
                structural=rule,positive_reported_sales=activity,liquidity='Not verified',old_financial_flag=fin['group'],cover_evidence=cov)


def run(key):
    release=(HERE/'ELIGIBILITY-RELEASE.json').read_bytes();need(sha256(release).hexdigest()==key,'release_hash')
    p=json.loads(release)
    need((p['request'],p['max_gets'],p['prefix_cap'],p['scope'])==(REQUEST,29,CAP,'sealed_30_structural_cover_only'),'release_scope')
    need(p['runner_sha256']==sha256(Path(__file__).read_bytes()).hexdigest(),'runner_changed')
    need(p['scope_sha256']==sha256((HERE/'ELIGIBILITY-SCOPE.md').read_bytes()).hexdigest(),'scope_changed')
    prior=json.loads(signed('company-list-2026-12-06/companies.json')); financial=json.loads(signed('numeric-v3-live-2026-12-06/company-financials.json'))
    rows=prior['rows']; fs=financial['records'];need(len(rows)==len(fs)==30 and len({route(r) for r in rows})==30,'sample_scope')
    need(all((b['cik'],b['accession'])==(f['cik'],f['accession'])for b,f in zip(rows,fs,strict=True)),'frozen_ids')
    need([r['rank'] for r in rows if r['cik']=='0001817232' and r['accession']=='0001213900-24-042535']==[5],'existing_evidence')
    module('independent_bulk');o=module('check_original')
    context=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT);context.minimum_version=ssl.TLSVersion.TLSv1_2;context.load_default_certs(ssl.Purpose.SERVER_AUTH)
    need(context.check_hostname and context.verify_mode==ssl.CERT_REQUIRED and context.keylog_filename is None,'tls_config')
    OUT.mkdir(exist_ok=False);save('claim.json',{'at':stamp(),'release':key,'max_gets':29,'contact_sent':False})
    records,tries,last,halt=[],0,0.,None
    for row,fin in zip(rows,fs,strict=True):
        if row['rank']==5:
            cov=dict(shell='yes',note='reused_original_visible_checkbox',listing={'status':'cover_common_major_us','common_equity_cover_rows':[{'tradingsymbol':'HGAS','security12btitle':'Class A common stock','securityexchangename':'The Nasdaq Stock Market LLC'}]},actual_filed='2024-05-14',accepted_et_second='2024-05-13 21:30:47')
        elif halt:cov={'shell':'unknown','note':'unattempted_after_transport_stop'}
        else:
            need(tries<29,'GET_cap');tries+=1
            path=route(row);time.sleep(max(0,.55-(time.monotonic()-last)));last=time.monotonic()
            rec=dict(at=stamp(),path=path,method='GET',host=HOST,status=None,prefix_bytes=0,position=row['rank'])
            save(f'get-start-{tries:02}.json',rec)
            try:
                prefix=read_prefix(path,context,rec)
            except Exception as e:
                halt=e.args[0] if type(e) is ValueError and e.args and e.args[0] in ('http_stop','response_encoding','unexpected_signature') else type(e).__name__
                cov={'shell':'unknown','note':'request_stopped'}
            else:
                try:cov=decode_cover(prefix,row,o)
                except (ValueError,TypeError,KeyError):cov={'shell':'unknown','note':'unresolved_cover_encoding_or_layout'}
                del prefix
            finally:save(f'get-end-{tries:02}.json',dict(rec,end=stamp()))
        item=card(row,fin,cov);records.append(item);save(f"card-{row['rank']:02}.json",item)
    save('summary.json',dict(at=stamp(),records=records,requests=tries,stop=halt,scope=p['scope'],
          shell_counts=dict(Counter(r['shell'] for r in records)),categories=dict(Counter(r['structural'] for r in records)),
          fully_investable_verified=0,no_price_or_liquidity_data=True))
    print('30 cards;',tries,'requests;',dict(Counter(r['structural'] for r in records)),'transport stop',halt)
    return 0


if __name__=='__main__':
    try:
        need(len(sys.argv)==3 and sys.argv[1]=='--run' and re.fullmatch('[a-f0-9]{64}',sys.argv[2]),'release_required')
        sys.exit(run(sys.argv[2]))
    except Exception as e:sys.exit('Eligibility stop: '+type(e).__name__)
