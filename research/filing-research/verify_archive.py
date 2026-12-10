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
    print('Archive validated: four pilot seals, v4 outcomes and counts, sealed 709-case extension register, audits, follow-ups and export digests.')


if __name__ == '__main__':
    main()
