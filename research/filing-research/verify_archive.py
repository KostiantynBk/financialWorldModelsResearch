"""Check this archival snapshot offline; never import or run a collector."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISED_AFTER_PRESTAGE = {'code/prefilter.py', 'code/enrich.py', 'code/validate_fix.py', 'code/validate_fresh.py'}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def load(name):
    return json.loads((ROOT / name).read_bytes())


def rows(name):
    return [json.loads(line) for line in (ROOT / name).read_bytes().splitlines() if line.strip()]


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def verify_pilot():
    out = 'collect/out/'
    counts = {'-v1': 79, '-v2': 115, '-v3': 114, '': 123}
    for suffix, admitted in counts.items():
        register = out + f'register{suffix}.json'
        seal = load(out + f'SEAL-cohort{suffix}.json')
        require(digest(register) == seal['register_sha256'], f'Cohort checksum {suffix or "v4"}')
        cases = load(register)['cases']
        require(len(cases) == seal['n_cases'] == len({row['cik'] for row in cases}) == 158, 'Issuer count')
        require(sum(row['admitted_investable'] for row in cases) == seal['n_admitted_investable'] == admitted,
                'Admission count')
    followups = load(out + 'outcomes.json')
    require(followups['register_sha256'] == digest(out + 'register.json'), 'Follow-ups must use v4')
    ids = {row['case_id'] for row in cases}
    require(followups['outcomes'].keys() == ids, 'Follow-up case IDs')
    companies = load('collect/collected_companies.json')['rows']
    require({row['case'] for row in companies} == ids and len(companies) == len(ids), 'Company case IDs')
    require(Counter(row['group'] for row in companies) == {'Core': 35, 'Admitted': 88, 'Not admitted': 35},
            'Company group counts')
    require(len(rows(out + 'extraction_verified.jsonl')) == 566, 'Extraction count')
    require(len(rows(out + 'qualifying.jsonl')) == 352, 'Qualifying count')


def verify_extension():
    out = 'collect_ext/out/'
    seal = load(out + 'SEAL-combined.json')
    # Search and fetch indexes.
    search = load(out + 'efts_hits_raw.json')
    hit_ids = {row['id'] for row in search['hits']}
    require(len(search['hits']) == len(hit_ids) == 2775 and not search['failed'], 'Unique search hits')
    index = rows(out + 'snippets-index.jsonl')
    require(len(index) == len(hit_ids) and {row['id'] for row in index} == hit_ids, 'Fetch index coverage')
    statuses = Counter(row['status'].split(':')[0] for row in index)
    require(statuses == {'ok': 2614, 'skipped': 153, 'error': 6, 'unavailable': 2}, 'Fetch status counts')
    # Candidates, reader records and qualifying set.
    candidates = rows(out + 'candidates-index.jsonl')
    keys = {(row['doc_id'], m['k']) for row in candidates for m in row['matches']}
    require(len(candidates) == len({row['doc_id'] for row in candidates}) == 2025 and len(keys) == 2365,
            'Candidate keys')
    verified = rows(out + 'extraction_verified.jsonl')
    require(len(verified) == 2365 and {(row['doc_id'], row['k']) for row in verified} == keys,
            'Verified extraction keys')
    qualifying = rows(out + 'qualifying.jsonl')
    qualifying_keys = {(row['doc_id'], row['k']) for row in qualifying}
    require(len(qualifying) == len(qualifying_keys) == 1272 and qualifying_keys <= keys, 'Qualifying keys')
    timing = [json.loads(line) for path in sorted((ROOT / 'collect_ext/fresh').glob('*_part*.jsonl'))
              for line in path.read_bytes().splitlines() if line.strip()]
    timing_keys = {(row['doc_id'], row['k']) for row in timing}
    require(len(timing_keys) == 1272 and timing_keys == qualifying_keys, 'Timing label keys')
    # Sealed combined register.
    register_path = out + 'register_combined.json'
    require(digest(register_path) == seal['register_sha256'], 'Combined register checksum')
    register = load(register_path)
    cases = register['cases']
    ids = {row['case_id'] for row in cases}
    require(len(cases) == len(ids) == len({row['cik'] for row in cases}) == seal['cases'] == 709, 'Combined cases')
    admitted = [row for row in cases if row['admitted_investable']] if 'admitted_investable' in cases[0] else None
    summary = register['summary']
    for field in ('cases', 'admitted', 'core', 'by_split', 'prexbrl_needed'):
        require(summary[field] == seal[field], f'Seal summary: {field}')
    require((seal['cases'], seal['admitted'], seal['core']) == (709, 467, 112), 'Seal totals')
    require(seal['by_split'] == {'development': {'cases': 505, 'admitted': 303, 'core': 70},
                                 'evaluation': {'cases': 204, 'admitted': 164, 'core': 42}}, 'Seal splits')
    if admitted is not None:
        require(len(admitted) == 467, 'Admitted cases')
    follow = load(out + 'outcomes_combined.json')
    require(follow['register_sha256'] == seal['register_sha256'], 'Follow-ups must use sealed register')
    require(set(follow['outcomes']) == ids and follow['efts_query_errors'] == 0, 'Follow-up case IDs')
    # Blind audits.
    for name, field, prefix, count in (('audit', 'aid', 'AUD-', 45), ('gate', 'gid', 'GATE-', 21),
                                       ('fin', 'fid', 'FIN-', 12)):
        key = load(out + f'{name}_key.json')['items']
        pattern = {'audit': 'classify', 'gate': 'gates', 'fin': 'fin'}[name]
        records = [json.loads(line) for path in sorted((ROOT / 'collect_ext/audit').glob(f'aud_{pattern}_part*.jsonl'))
                   for line in path.read_bytes().splitlines() if line.strip()]
        found = {row[field] for row in records}
        expected = {row[field] for row in key}
        require(len(key) == len(expected) == len(found) == count and found == expected
                and all(i.startswith(prefix) for i in found), f'Audit records: {name}')
    # Pre-XBRL financial acceptance: all needed documents were resolved by the seal.
    needed = load(out + 'prexbrl_needed.json')
    accepted = load(out + 'prexbrl_accepted.json')
    require(seal['prexbrl_needed'] == 0 and {row['doc_id'] for row in needed} == set(accepted),
            'Pre-XBRL acceptance')
    require(digest(out + 'prexbrl_accepted.json') == register['prexbrl_accepted_sha256'], 'Pre-XBRL digest')
    require(not list((ROOT / 'collect_ext/code').glob('*.bak')), 'Superseded code backups stay local')


def verify_traj():
    out = 'traj/out/'
    sample = load(out + 'pilot_sample.json')
    cases = sample['cases']
    case_ids = {row['case_id'] for row in cases}
    require(len(cases) == len(case_ids) == 36, 'Trajectory pilot cases')
    require(Counter(row['split'] for row in cases) == {'development': 30, 'evaluation': 6}, 'Trajectory pilot splits')
    seal = load('collect_ext/out/SEAL-combined.json')
    require(sample['register_sha256'] == seal['register_sha256'], 'Pilot sample must use the sealed register')
    register_ids = {row['case_id'] for row in load('collect_ext/out/register_combined.json')['cases']}
    require(case_ids <= register_ids, 'Pilot cases must exist in the sealed register')
    # Merged event stream.
    events = rows(out + 'events.jsonl')
    require(len(events) == len({row['adsh'] for row in events}) == 1430, 'Event filings')
    require(sum(len(row['events']) for row in events) == 2712, 'Event total')
    require(load(out + 'events_packs.json')['filings_total'] == 1430, 'Event pack filing total')
    require({row['case_id'] for row in events} <= case_ids, 'Event case IDs in pilot sample')
    require(Counter(row['source'] for row in events) == {'bulk': 1370, 'bakeoff': 60}, 'Event sources')
    keys = ['type', 'status', 'summary', 'amount_usd', 'counterparty', 'first_of_kind', 'target_timing', 'quote',
            'confidence']
    for row in events:
        for event in row['events']:
            require(list(event) == keys, f'Event keys: {row["adsh"]}')
            require(len(event['quote']) <= 300, f'Quote length: {row["adsh"]}')
    # Reader part files reproduce the bulk rows.
    parts = [json.loads(line) for path in sorted((ROOT / out / 'events').glob('sonnet_*_part*.jsonl'))
             for line in path.read_bytes().splitlines() if line.strip()]
    part_filings = [row['filing'] for row in parts]
    bulk = {row['adsh']: row['events'] for row in events if row['source'] == 'bulk'}
    require(len(part_filings) == len(set(part_filings)) and set(part_filings) == bulk.keys(), 'Reader part filings')
    require(all(row['events'] == bulk[row['filing']] for row in parts), 'Reader part events match merged rows')
    # As-of profiles and structured ownership/financial rows.
    profiles = rows(out + 'profiles.jsonl')
    require(len(profiles) == len({row['case_id'] for row in profiles}) == 33
            and {row['case_id'] for row in profiles} <= case_ids, 'Profiles')
    require(len(rows(out + 'form4.jsonl')) == 6326, 'Form 4 rows')
    require(len(rows(out + 'holders13.jsonl')) == 560, '13D/G rows')
    require(len(rows(out + 'xbrl_quarterly.jsonl')) == 4917, 'Quarterly XBRL rows')
    # Blind audit.
    key = load(out + 'audit_key.json')['items']
    records = [json.loads(line) for path in sorted((ROOT / out / 'audit').glob('audit_*_part*.jsonl'))
               for line in path.read_bytes().splitlines() if line.strip()]
    found = [row['item'] for row in records]
    expected = {f'E{i:02d}' for i in range(1, 41)} | {f'D{i:02d}' for i in range(1, 16)}
    require(len(found) == len(set(found)) == 55 and set(found) == set(key) == expected, 'Audit items')
    audit = load(out + 'audit.json')
    require(audit['events']['n'] == 40 and audit['documents']['n'] == 15, 'Audit counts')
    # Bake-off and leakage gate.
    require(load(out + 'bakeoff.json')['decision'] == 'sonnet', 'Bake-off decision')
    for name, identified in (('leak_test_r1.json', 28), ('leak_test_r2.json', 37)):
        leak = load(out + name)
        require(leak['n'] == 40 and leak['company_identified'] == identified and not leak['gate_pass'],
                f'Leakage test: {name}')


def main():
    for path, hashes in load('archive-transformations.json').items():
        require(digest(path) == hashes['archive_sha256'], f'Export checksum: {path}')
    for folder in ('collect', 'collect_ext'):
        for path, row in load(f'{folder}/out/prestage-archive-check.json').items():
            if not row['archived_sha256']:
                continue
            # collect_ext/out/prestage-archive-check.json records the 8 December checkpoint. Only these four
            # collector files were revised afterwards (PROTOCOL-EXT amendments 1D and 3, validator updates);
            # every other recorded file must still match exactly.
            if folder == 'collect_ext' and path in REVISED_AFTER_PRESTAGE:
                require(digest(f'{folder}/{path}') != row['archived_sha256'], f'Expected revision: {folder}/{path}')
                continue
            require(digest(f'{folder}/{path}') == row['archived_sha256'], f'Prestage archive: {folder}/{path}')
    verify_pilot()
    verify_extension()
    verify_traj()
    print('Archive validated: four pilot seals, v4 outcomes and counts, sealed 709-case extension register, audits, follow-ups, trajectory pilot sample, event streams, profiles, ownership rows, blind audit, leakage gate and export digests.')


if __name__ == '__main__':
    main()
