"""One fixed-month original issue scan, in-memory PDFs, no prices or personal fields."""
from datetime import datetime, timezone
from hashlib import sha256
import http.client
import json
from pathlib import Path
import re
import ssl
from io import BytesIO
from pypdf import PdfReader
import time
import unicodedata

import pymupdf as fitz

HERE=Path(__file__).resolve().parent
OUT=HERE/'print-run-v3'
HOST='www.nyc.gov'
PATH='/assets/dcas/downloads/pdf/cityrecord/2024/cityrecord-06-{day:02d}-24.pdf'
DAYS=(3,4,5,6,7,10,11,12,13,14,17,18,20,21,24,25,26,27,28)
ALIASES={'TECHNOLOGY AND INNOVATION','OFFICE OF TECHNOLOGY AND INNOVATION',
         'INFORMATION TECHNOLOGY AND TELECOMMUNICATIONS','DEPARTMENT OF INFORMATION TECHNOLOGY AND TELECOMMUNICATIONS'}
NOTICE=re.compile(r'^(AWARDS?|SOLICITATIONS?|INTENT TO AWARD|PUBLIC HEARING|CANCELLATION|PROPOSED CONTRACT AWARDS?)\s*$',re.I)
PIN=re.compile(r'\bPIN\s*(?:#|:)?\s*([0-9A-Z][0-9A-Z-]{5,38})\b',re.I)
TO=re.compile(r'(?:\bAWARDED\s+TO\s*:|(?:^|[\s\-–—])TO\s*:)',re.I)
CORP=re.compile(r"^\s*([A-Za-z0-9][\w &,.'()/-]{1,125}?\b(?:Incorporated|Inc\.?|Corporation|Corp\.?|LLC|L\.L\.C\.?|LTD\.?|Limited|Company|Co\.?|LLP|L\.P\.?))(?=\s*(?:,|[-:;]|\d|$))",re.I)
AMT=re.compile(r'\b(?:AMT|AMOUNT)\s*:?\s*\$\s*([\d,]+(?:\.\d{2})?)',re.I)
RESTRICTED=re.compile(r'\b(?:defense|weapons?|firearms?|NYPD|correctional|exploit|penetration test|vulnerability|classified)\b',re.I)


def need(ok,reason):
    if not ok: raise ValueError(reason)


def now():return datetime.now(timezone.utc).isoformat()


def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8',newline='\n')as f:f.write(json.dumps(obj,ensure_ascii=True,sort_keys=True,indent=2)+'\n')


def tidy(s):return ' '.join(unicodedata.normalize('NFKC',s).split())

def agency(s):return tidy(s).replace('&','AND').upper() in ALIASES

def notice_marker(s):
    n=re.sub(r'^[^\w]*','',s).rstrip(' :.')
    m=NOTICE.fullmatch(n)
    return m[1].upper() if m else None


def classify_award(s):
    if RESTRICTED.search(s):return 'sensitive_scope_exclusion'
    if re.search(r'\b(?:renewal|extension|option year|maintenance|subscription renewal)\b',s,re.I):return 'routine_or_renewal_wording'
    return 'new_deployment_not_yet_established'


def find_awards(lines,day):
    """Layout/font anchored. Preserve only bounded derived strings inside the target agency."""
    found=[]; header_reports=[]
    for i,rec in enumerate(lines):
        page,s,font,size=rec
        if not (agency(s) and s.isupper()):continue
        # When content order is verified, equal-type agency headings terminate a block.
        end=len(lines)
        for j in range(i+1,min(i+175,len(lines))):
            pg,x,f,z=lines[j]
            if pg>page+2 or (x.isupper() and len(x)>4 and f==font and z>=size-.05 and not notice_marker(x) and not re.search('THE CITY RECORD|JUNE [0-9]',x)):end=j;break
        if end>i+175:end=i+175
        markers=[(j,notice_marker(lines[j][1])) for j in range(i+1,end) if notice_marker(lines[j][1])]
        header_reports.append({'page':page,'markers':[t for _,t in markers],'font':font,'font_size':size})
        for k,(begin,typ) in enumerate(markers):
            if typ not in ('AWARD','AWARDS'):continue
            stop=markers[k+1][0] if k+1<len(markers) else end
            txt=' '.join(s for _,s,_,_ in lines[begin+1:stop])
            if RESTRICTED.search(txt):
                found.append({'posted':f'2024-06-{day:02d}','page':lines[begin][0],
                              'status':'sensitive_scope_exclusion','vendors':[]});continue
            p=list(PIN.finditer(txt)); t=list(TO.finditer(txt))
            if not t:
                found.append({'posted':f'2024-06-{day:02d}','page':lines[begin][0],'pins':[v[1] for v in p],
                              'status':'award_heading_no_verified_to_field','vendors':[]});continue
            for j,m in enumerate(t):
                n=CORP.search(txt[m.end():m.end()+155]); prev=t[j-1].end()if j else 0; pre=txt[prev:m.start()]; pin=list(PIN.finditer(pre)); amt=list(AMT.finditer(pre));
                # No contact/addresses are retained. The candidate must be corporate-shaped.
                leader=pre.split('PIN',1)[0].strip(' -–—')
                head=re.split(r'\s+[-–—]\s+',leader,1)[0][:135]
                safe_title=(head if re.fullmatch(r"[A-Z0-9 &/.,()–—\-']{4,135}",head) and '@' not in head else None)
                found.append({'posted':f'2024-06-{day:02d}','page':lines[begin][0], 'pin':pin[-1][1] if pin else None,
                              'headline':safe_title,'reported_amount':amt[-1][1].replace(',','') if amt else None,
                              'vendors':[n[1].strip()] if n else [],'status':classify_award(pre),
                              'locator':f'https://{HOST}'+PATH.format(day=day)+f'#page={lines[begin][0]}'})
    return header_reports,found


def get(path,ctx,remaining,expected,receipt):
    c=http.client.HTTPSConnection(HOST,443,timeout=22,context=ctx)
    cap=min(remaining,16*1024**2,expected)
    try:
        c.request('GET',path,headers={'User-Agent':'Craft Agent (one bounded public City Record edition review; https://thecraftagents.com/docs)','Accept-Encoding':'identity','Connection':'close'})
        r=c.getresponse();receipt['status']=r.status
        need(r.status==200,'http_stop');need((r.getheader('Content-Encoding')or'identity').lower()=='identity','encoding')
        h=r.getheader('Content-Length'); receipt['declared_bytes']=int(h) if h and h.isdigit() else None
        need(receipt['declared_bytes']==expected==cap,'size_or_source_changed')
        raw=bytearray()
        for b in iter(lambda:r.read(min(65536,cap-len(raw))),b''):raw.extend(b)
        receipt['bytes']=len(raw)
        need(raw.startswith(b'%PDF-') and (len(raw)<cap or (h and int(h)==len(raw))) and (not h or int(h)==len(raw)),'pdf_format_or_cap')
        return bytes(raw)
    finally:c.close();receipt['end']=now()


def scan(raw,day):
    d=fitz.open(stream=raw,filetype='pdf'); z=[]; n=d.page_count
    try:
        cover=tidy(d[0].get_text('text'))
        need(len(cover)>100 and re.search(r'JUNE\s+0?'+str(day)+r',?\s+2024\b',cover,re.I),'printed_day_unverified')
        for pi,page in enumerate(d,1):
            for b in page.get_text('dict',flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES).get('blocks',[]):
                for line in b.get('lines',[]):
                    spans=line['spans']; s=tidy(''.join(sp['text'] for sp in spans))
                    if spans and s:
                        mark=max(spans,key=lambda t:len(t['text']))
                        z.append((pi,s,mark['font'],round(mark['size'],2)))
    finally:d.close()
    headers,rows=find_awards(z,day)
    # Independent decoder supplies a page-range/text check, not content storage.
    alt_reader=PdfReader(BytesIO(raw),strict=False)
    need(len(alt_reader.pages)==n,'independent_page_count')
    alt_texts=[p.extract_text() for p in alt_reader.pages]
    need(re.search(r'JUNE\s+0?'+str(day)+r',?\s+2024\b',tidy(alt_texts[0]),re.I),'independent_printed_day')
    alt_pages=[i for i,t in enumerate(alt_texts,1) for s in t.splitlines() if agency(s) and tidy(s).isupper()]
    for r in rows:
        if 'locator' not in r:continue
        joined=tidy(' '.join(alt_texts[r['page']-1:r['page']+1])).casefold()
        tight=re.sub(r'[^a-z0-9.]','',joined)
        facts=[r.get('pin'),r.get('reported_amount'),*r['vendors']]
        keys=['pin','amount']+['awardee']*len(r['vendors'])
        r['independent_facts_same_or_next_page']={k:bool(v and re.sub(r'[^a-z0-9.]','',v.casefold()) in tight) for k,v in zip(keys,facts)}
    return dict(pages=n,agency_headers=headers,alternate_oti_headers=len(alt_pages),alternate_oti_pages=alt_pages,awards=rows,
                pdf_sha256=sha256(raw).hexdigest())


def run():
    m=(HERE/'PRINT-SIZES.json').read_bytes(); need(sha256(m).hexdigest()=='00520cb2151502126fe56662ae33850c9c968a978a3ce1ddfb56a6a4fc34d381','size_receipt_hash')
    q=json.loads(m)['items']; need(tuple(x['day'] for x in q)==DAYS,'dated_index')
    sizes={r['day']:r['length'] for r in q}
    need(all(r['status']==200 and r['media']=='application/pdf' and r['href']=='https://'+HOST+PATH.format(day=r['day']) and 0<r['length']<=16*1024**2 for r in q),'headers')
    need(sum(sizes.values())==103156676<=100*1024**2,'month_size')
    OUT.mkdir(exist_ok=False)
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT);ctx.minimum_version=ssl.TLSVersion.TLSv1_2;ctx.load_default_certs(ssl.Purpose.SERVER_AUTH)
    need(ctx.check_hostname and ctx.verify_mode==ssl.CERT_REQUIRED and ctx.keylog_filename is None,'tls')
    save('claim.json',{'at':now(),'dates':DAYS,'scope_sha256':sha256((HERE/'PRINT-SCOPE-v2.md').read_bytes()).hexdigest(),'script_sha256':sha256(Path(__file__).read_bytes()).hexdigest()})
    remain=103156676; records=[]; err=None
    for day in DAYS:
        time.sleep(.55)
        path=PATH.format(day=day); r=dict(at=now(),path=path,status=None,bytes=0)
        try:
            raw=get(path,ctx,remain,sizes[day],r);remain-=len(raw);r['evidence']=scan(raw,day);del raw
        except Exception as e:
            err=e.args[0] if type(e) is ValueError and e.args and re.fullmatch(r'[a-z_]+',str(e.args[0])) else type(e).__name__
            r['stop']=err
        records.append(r);save(f'issue-{day:02d}.json',r)
        if err:break
        if sum(len(x['evidence']['awards']) for x in records)>150:err='award_count_cap';break
    save('summary.json',dict(at=now(),scope='June 2024 OTI, dated edition notices',days_returned=len(records),stop=err,issues=records))
    print('Issues read',sum('evidence'in x for x in records),'stop',err,'prefix/whole public bytes',sum(x['bytes'] for x in records));
    for x in records:
        if e:=x.get('evidence'):
            if e['agency_headers'] or e['alternate_oti_headers'] or e['awards']:
                print(x['path'].rsplit('/',1)[1],len(e['agency_headers']),e['alternate_oti_headers'],len(e['awards']))


if __name__=='__main__':run()
