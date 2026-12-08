"""Read-only coordinator audit of frozen disclosure-day receipts, no source rerun."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent.parent/'261207-soft-moor'/'data'/'disclosure-day'
EXPECTED_MANIFEST='22b31da32d183a136e5639e1d3775b4521cbcb537ead149258433a8ea8c16bbc'
EXPECTED_KEY='70e641c801c575fd63ea080385487d54533e87a90324a454196c9640c33acd42'
SUPPLIED_NOW=datetime.fromisoformat('2026-12-07T10:28:32.843Z')

def check(ok,label):
    if not ok: raise ValueError(label)

def hash_(p):return sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_bytes())
def jl(p):return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l]
def time(s):return datetime.fromisoformat(s)


def verify():
    root=ROOT
    check(hash_(root/'MANIFEST.json')==EXPECTED_MANIFEST,'handoff_manifest')
    m=obj(root/'MANIFEST.json')['files']
    for loc, f in m.items():
        name=PurePosixPath(loc)
        check(not name.is_absolute() and '..' not in name.parts,'manifest_path')
        byte=(root/loc).read_bytes()
        check((len(byte),sha256(byte).hexdigest())==(f['bytes'],f['sha256']),f'manifest:{loc}')
    s=obj(root/'seal/SEAL.json')
    check(m['seal/SEAL.json']['sha256']=='87c81c0d8618bfcf608aef7d6ab5bb6cede425469671e23bf8477cdbbc541182','seal')
    check(s['assignment_sha256']==hash_(HERE/'ASSIGNMENT.md'),'assignment')
    check(all(m[f]['sha256']==h for f,h in s['files'].items()),'source_hashes')
    key=HERE.parent/'disclosure-day-coordinator-key-2026-12-07.json'
    check(hash_(key)==EXPECTED_KEY,'coordinator_key')
    target=obj(key)['expected_test']; aid=target['accession']
    blocked=[aid,target['issuer'],'silicon-28','aspi-ex99',target['cik'].lstrip('0'),'blackberry','rocket lab','sandisk']
    for f in ('code/detector.py','code/runner.py','code/test_offline.py','PROTOCOL.md'):
        text=(root/f).read_text(encoding='utf-8').lower()
        check(not any(term.lower() in text for term in blocked) and not re.search(r'\baspi\b',text),'input_identity_strings')
    live=root/'live'
    idx=obj(live/'index-receipt.json'); q=obj(live/'queue.json'); cov=obj(live/'coverage.json'); stop=obj(live/'stop-log.json')
    rows=q['rows']; gets=jl(live/'requests.jsonl'); identity=jl(live/'identity.jsonl'); docs=jl(live/'documents.jsonl'); flags=jl(live/'flags.jsonl'); ctx=jl(live/'audit-context.jsonl')
    check(idx['status']==200 and idx['url']==q['index_url']=='https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/master.20261204.idx','exact_route')
    check(idx['rows_total']==3637 and idx['eligible_rows']==197 and idx['duplicate_rows_same_accession']==2 and not idx['malformed_rows'] and q['date']=='20261204','index_totals')
    check(idx['index_sha256']==q['index_sha256'] and idx['queue_sha256']==m['live/queue.json']['sha256']==stop['queue_sha256'] and stop['coverage_sha256']==m['live/coverage.json']['sha256'] and cov['flag_summary_sha256']==m['live/flag-summary.json']['sha256'],'locked_receipt_links')
    check(time(s['sealed_utc'])<time(idx['t_start_utc'])<time(idx['queue_frozen_utc'])<time(gets[0]['t_start_utc']) and time(stop['ended_utc'])<SUPPLIED_NOW,'recorded_order')
    check(len(rows)==len(gets)==195 and stop['outcome']=='COMPLETED' and stop['stop'] is None,'completed_queue')
    ids=[r['accession'] for r in rows]
    check(ids==sorted(set(ids)) and sum(len(r['index_lines']) for r in rows)==197,'sorted_unique_queue')
    cap=8*1024**2
    cap_exceptions=[]
    for r,t in zip(rows,gets,strict=True):
        a=r['accession']; pth=f"edgar/data/{r['rep_cik']}/{a}.txt"
        check(r['rep_cik']==min(r['ciks']) and r['path']==pth and t['path']=='/Archives/'+pth,'exact_original_path')
        check((r['form'],r['date_filed'],t['accession'],t['status'])==('8-K','20261204',a,200) and 0<=t['wire_bytes'],'response_scope')
        if t['wire_bytes']>cap:
            # Record, don't erase, a finite cap violation in the actual sealed code.
            check(t['disposition']=='oversized' and t['wire_bytes']==cap+65536,'unexpected_cap_exception')
            cap_exceptions.append({'accession':a,'wire_bytes_over_cap':t['wire_bytes']-cap})
        if t['disposition']=='fetched':check(t['error'] is None and 0<t['decoded_bytes']<=cap,'fetched_error')
    check(len(cap_exceptions)==3,'observed_cap_exceptions')
    starts=[time(x['t_start_utc']) for x in gets]; ends=[time(x['t_end_utc']) for x in gets]; gaps=[(b-a).total_seconds() for a,b in zip(starts,starts[1:])]
    check(min(gaps)>=.549 and all(end<=nex for end,nex in zip(ends,starts[1:])),'one_paced_stream')
    wire=sum(t['wire_bytes'] for t in gets)+idx['wire_bytes']; decode=sum(t['decoded_bytes'] or 0 for t in gets)
    check(wire-idx['wire_bytes']==cov['wire_bytes_total']==60985487 and decode==cov['decoded_bytes_total']==91241934 and wire<=512*1024**2,'byte_totals')
    parsed={r['accession'] for r in identity}; overs=Counter(t['disposition'] for t in gets)
    check(len(parsed)==len(identity)==191 and all(not r['mismatches'] for r in identity),'parsed_originals')
    check(overs=={'fetched':191,'oversized':4} and set(ids)-parsed=={t['accession'] for t in gets if t['disposition']=='oversized'},'unscanned')
    counts=Counter(r['role'] for r in docs if r['disposition']=='screened'); check(counts=={'primary_8k':191,'ex99':64},'screened_documents')
    check(len(flags)==8 and len({f['accession'] for f in flags})==5 and len(jl(live/'suppressed.jsonl'))==219,'flag_totals')
    matches=[f for f in flags if f['accession']==aid]; context={x['locator']:x['context'] for x in ctx if x['accession']==aid}
    check(len(context)==len(matches)==2 and aid in parsed and aid in ids and key is not None,'target_chain')
    row=rows[ids.index(aid)]; check(str(row['rep_cik'])==target['cik'].lstrip('0') and matches[0]['acceptance_datetime_et']=='20261204080756','target_identity')
    doc_keys={(d['accession'],d['sequence'],d['type'],d['filename']) for d in docs if d['disposition']=='screened'}
    for f in flags:check((f['accession'],f['doc_sequence'],f['doc_type'],f['doc_filename']) in doc_keys,'flag_in_screened_original')
    for f in matches:
        central=context[f['locator']].split(' ‖ ')[1]
        check(len(central)==f['sentence_end']-f['sentence_start'] and sha256(central.encode()).hexdigest()==f['sentence_sha256'],'target_context_hash_and_offset')
        check((f['family'],f['stage'],f['doc_role'])==('PROD','company_reported_complete','ex99'),'target_flag_stage')
        check(not re.search(r'\bbatch\b',context[f['locator']],re.I),'expected_exact_batch_absence')
    check({tuple(f['rule_ids']) for f in matches}=={('P02_scale',),('P10_commissioning',)},'target_rules')
    check(any('construction and commissioning' in v for v in context.values()),'related_actual_evidence')
    al=time(obj(live/'audit-labels.json')['labelled_utc'])
    return {'manifest_files_verified':len(m),'scope':q['index_url'],'sealed_rules_digest':s['rule_digest'],
            'get_count_including_index':len(gets)+1,'wire_bytes_including_index':wire,'minimum_receipt_gap_s':min(gaps),
            'unique_originals':len(rows),'screened':dict(counts),'unscanned_oversize':4,'wire_cap_exceptions':cap_exceptions,
            'raw_flags':len(flags),'flagged_accessions':5,
            'target_accession':aid,'document_retrieval_hit':True,'related_production_flag':True,'exact_batch_flag':False,
            'other_examples_tested':False,'target_stage':'commissioning/commercial scale claim; not the explicit first batch',
            'target_saved_locators':[x['locator'] for x in matches],'target_header_acceptance_et':matches[0]['acceptance_datetime_et'],
            'builder_audit_label_clock_later_than_supplied_turn':al>SUPPLIED_NOW,'used_manual_label_time_to_order_automatic_flags':False}

if __name__=='__main__':print(json.dumps(verify(),indent=2,sort_keys=True))
