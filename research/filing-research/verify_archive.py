"""Check this archival snapshot offline; never import or run a collector."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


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
    search = load(out + 'efts_hits_raw.json')
    hit_ids = {row['id'] for row in search['hits']}
    require(len(search['hits']) == len(hit_ids) == 2775 and not search['failed'], 'Unique search hits')
    index = rows(out + 'snippets-index.jsonl')
    require(len(index) == len(hit_ids) and {row['id'] for row in index} == hit_ids, 'Fetch index coverage')
    require(sum(row['status'] == 'deferred:legacy_txt_requires_declared_ua' for row in index) == 344,
            'Deferred legacy files')
    candidates = rows(out + 'candidates-index.jsonl')
    keys = {(row['doc_id'], m['k']) for row in candidates for m in row['matches']}
    require(len(candidates) == 1803 and len(keys) == 2118, 'Candidate keys')
    batches = load(out + 'batch-index.json')
    require([len(batches[f'fix{n}']['matches']) for n in range(1, 6)] == [75, 75, 75, 75, 25], 'Queued matches')
    for n, count in enumerate([17, 21, 21, 20, 15], start=1):
        queued = set(map(tuple, batches[f'fix{n}']['matches']))
        raw = rows(f'collect_ext/extract/fix{n}_part1.jsonl')
        read = {(row['doc_id'], row['k']) for row in raw}
        require(len(raw) == len(read) == count and read <= queued, f'Partial reader records, batch {n}')
    require(not list((ROOT / out).glob('SEAL-cohort*.json')), 'An extension cohort was not sealed')


def main():
    for path, hashes in load('archive-transformations.json').items():
        require(digest(path) == hashes['archive_sha256'], f'Export checksum: {path}')
    for folder in ('collect', 'collect_ext'):
        for path, row in load(f'{folder}/out/prestage-archive-check.json').items():
            if row['archived_sha256']:
                require(digest(f'{folder}/{path}') == row['archived_sha256'], f'Prestage archive: {folder}/{path}')
    verify_pilot()
    verify_extension()
    print('Archive validated: four pilot seals, v4 outcomes and counts, incomplete extension and export digests.')


if __name__ == '__main__':
    main()
