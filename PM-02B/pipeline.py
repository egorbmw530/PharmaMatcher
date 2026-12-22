"""Локальный кандидатный корпус PM-02B. Python 3.10, OpenCC, curl."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
INBOX = Path.home() / 'PharmaMatcher_DataInbox'
CACHE = OUT / 'cache'
BUDGET = 2 * 1024**3
FDA_SIZE = 353357144
FDA_RECORDS = 177121
FDA_SHA256 = '98f71f91fba42e487a0a2339237a4fb3f8ab362035b15be062e231b17b938092'
FDA_URL = 'https://download.open.fda.gov/other/substance/other-substance-0001-of-0001.json.zip'
WDQS = 'https://query.wikidata.org/sparql'
LANGS = ('ru', 'zh-hans', 'zh-cn', 'zh-hant', 'zh-tw', 'zh')
KEY = re.compile(r'[A-Z]{14}-[A-Z]{10}-[A-Z]')
LIMIT = 16 * 1024**2

spec = importlib.util.spec_from_file_location('pm02a', ROOT / 'PM-02A/audit.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def atomic(path, data):
    part = path.with_suffix(path.suffix + '.tmp')
    part.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
    part.replace(path)


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def records(stream):
    """Читает results[] непосредственно из ZIP, по одной JSON-записи."""
    decoder = json.JSONDecoder()
    buf = stream.read(65536)
    header = re.match(r'\s*\{\s*"meta"\s*:\s*', buf)
    if not header:
        raise ValueError('Неожиданный заголовок JSON FDA')
    _, pos = decoder.raw_decode(buf, header.end())
    start = re.match(r'\s*,\s*"results"\s*:\s*\[', buf[pos:])
    if not start:
        raise ValueError('Не найдена FDA results[]')
    buf = buf[pos + start.end():]
    comma = False
    after_comma = False
    while True:
        buf = buf.lstrip()
        if not buf:
            buf = stream.read(65536)
            if not buf:
                raise ValueError('Неполный массив FDA')
            continue
        if buf[0] == ']':
            if after_comma:
                raise ValueError('Лишняя запятая в FDA results')
            if (buf[1:] + stream.read(65536)).strip() != '}':
                raise ValueError('Повреждён конец JSON FDA')
            if stream.read(1):
                raise ValueError('Лишние данные после JSON FDA')
            return
        if comma:
            if buf[0] != ',':
                raise ValueError('Нет разделителя записей')
            buf = buf[1:]
            comma = False
            after_comma = True
            continue
        try:
            row, pos = decoder.raw_decode(buf)
        except json.JSONDecodeError:
            more = stream.read(65536)
            if not more or len(buf) > LIMIT:
                raise
            buf += more
            continue
        if not isinstance(row, dict):
            raise ValueError('FDA results должен содержать объекты')
        yield row
        buf = buf[pos:]
        comma = True
        after_comma = False


def budget(extra=0):
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    if size + extra > BUDGET:
        raise RuntimeError('Превышение общего лимита 2 ГиБ')


def request_json(url, params, accept, tag):
    digest = hashlib.sha256(urlencode(params).encode()).hexdigest()[:20]
    path = CACHE / f'{tag}_{digest}.json'
    if path.exists():
        return json.loads(path.read_bytes())
    address = url + '?' + urlencode(params)
    for attempt in range(3):
        budget(LIMIT)
        time.sleep(2 + attempt * 5)
        proc = subprocess.run(
            ['curl.exe', '--fail', '--silent', '--show-error', '--max-time', '22',
             '--max-filesize', str(LIMIT), '--user-agent',
             'PharmaMatcher-PM02B/1.0 (pharmaceutical identifier research; Wikidata and openFDA)',
             '-H', 'Accept: ' + accept, address], capture_output=True)
        detail = proc.stderr.decode(errors='replace').strip()
        if proc.returncode == 0:
            payload = json.loads(proc.stdout)
            if 'error' not in payload:
                data = {'url': url, 'params': params, 'retrieved_utc': datetime.now(timezone.utc).isoformat(),
                        'response_sha256': hashlib.sha256(proc.stdout).hexdigest(),
                        'response': payload}
                atomic(path, data)
                return data
        if '403' in detail or '429' in detail:
            raise RuntimeError(detail)
    raise RuntimeError(f'{tag}: {detail or "API error"}')


class Registry:
    def __init__(self):
        self.m = {r['molecule_id']: r for r in a.read_lines(a.DATA / 'molecules.jsonl')}
        self.n = {r['name_id']: r for r in a.read_lines(a.DATA / 'names.jsonl')}
        self.idx = defaultdict(set)
        self.literal = defaultdict(set)
        self.en = defaultdict(list)
        self.group_members = defaultdict(list)
        for mid, row in self.m.items():
            self.group_members[row['group_id']].append(mid)
            if row.get('full_inchikey'):
                self.idx['P235', row['full_inchikey']].add(mid)
            for value in row['chembl_ids']:
                self.idx['P592', value].add(mid)
            for value in row['pubchem_cids']:
                self.idx['CID', str(value)].add(mid)
        for r in self.n.values():
            self.literal[a.norm(r['original_name'])].add(r['molecule_id'])
            if r['language'] == 'en' and r['split'] == 'Train' and r['supervision_eligible'] and not r['synthetic']:
                self.en[r['molecule_id']].append(r)
        for names in self.en.values():
            names.sort(key=lambda r: (r['name_type'] not in {'INN', 'PREFERRED_NAME'}, r['name_id']))

    def train(self, mid):
        r = self.m[mid]
        return (r['split'] == 'Train' and r['entity_type'] == 'molecular_substance'
                and r['independent_group_verified'] and not r['known_conflicts']
                and all(self.m[m]['split'] == 'Train' for m in self.group_members[r['group_id']]))

    def dc(self):
        bindings = {}
        for r in table(ROOT / 'PM-02A/confirmed_candidates.csv'):
            if r['status'] == 'structural_anchor':
                proof = json.loads(r['proof'])
                bindings[proof['DrugCentral_ID']] = (proof['InChIKey'], r['molecule_id'], r['evidence_id'])
        return bindings


def fda_scan(reg, archive, mode):
    license_url = 'https://open.fda.gov/terms/'
    dc = reg.dc()
    compact = []
    stats, language_counts = Counter(), Counter()
    with zipfile.ZipFile(archive) as book:
        member, = book.infolist()
        with book.open(member) as raw:
            for i, row in enumerate(records(io.TextIOWrapper(raw, encoding='utf8'))):
                stats['records'] += 1
                if row.get('substance_class') != 'chemical':
                    continue
                stats['chemical'] += 1
                language_counts.update(tag for name in row.get('names', []) for tag in name.get('languages') or [])
                claims = defaultdict(set)
                for code in row.get('codes', []):
                    if code.get('type') == 'PRIMARY':
                        claims[code.get('code_system', '').upper()].add(str(code['code']).strip())
                uid = row.get('unii')
                if not uid or not a.UNII.fullmatch(uid):
                    continue
                chembl = claims['CHEMBL']
                direct = set().union(*(reg.idx['P592', v] for v in chembl))
                cids = set().union(*(reg.idx['CID', v] for v in claims['PUBCHEM']))
                dc_links = [dc[v] for v in sorted(claims['DRUG CENTRAL']) if v in dc]
                matched = direct | cids | {link[1] for link in dc_links}
                structure = row.get('structure') or {}
                keys = {v for v in claims['INCHIKEY'] | claims['INCHI KEY'] |
                        {structure.get('inchiKey') or structure.get('inchikey') or ''} if KEY.fullmatch(v)}
                matched.update(set().union(*(reg.idx['P235', v] for v in keys)))
                if not matched:
                    continue
                mid = next(iter(matched)) if len(matched) == 1 else ''
                m = reg.m.get(mid, {})
                key = m.get('full_inchikey')
                structure_agrees = bool(key) and (keys == {key} or any(d[0] == key for d in dc_links))
                conflict = (len(matched) != 1 or len(keys) > 1 or bool(keys and keys != {key})
                            or bool(chembl - set(m.get('chembl_ids', []))) or
                            bool(m.get('known_conflicts')) or m.get('entity_type') != 'molecular_substance')
                # Для строгого мостика требуются структурная опора и согласующийся ChEMBL.
                status = 'review' if conflict else ('confirmed' if structure_agrees and direct == {mid} else 'weak')
                compact.append({'unii': uid, 'uuid': row.get('uuid'), 'record': i, 'mid': mid,
                                'matches': sorted(matched), 'status': status, 'key': key,
                                'claims': {k: sorted(v) for k, v in claims.items() if v and k in
                                           {'CHEMBL', 'PUBCHEM', 'DRUG CENTRAL', 'INCHIKEY', 'INCHI KEY'}},
                                'dc_proofs': dc_links, 'gsrs_keys': sorted(keys),
                                'definition_type': row.get('definition_type'),
                                'names': [{k: n.get(k) for k in ('uuid','name','type','languages','references')}
                                          for n in row.get('names', []) if set(n.get('languages') or []) & set(LANGS)],
                                'relations': [{'type': r['type'], 'unii': r['related_substance'].get('unii')}
                                              for r in row.get('relationships', []) if r.get('related_substance')]})
        stats['uncompressed_bytes'] = member.file_size
        stats['crc32'] = f'{member.CRC:08x}'
    if mode == 'full' and stats['records'] != FDA_RECORDS:
        raise ValueError('Число записей не совпало с манифестом FDA')
    counts = defaultdict(set)
    for row in compact:
        counts[row['unii']].update(row['matches'])
    for row in compact:
        if len(counts[row['unii']]) > 1:
            row['status'] = 'review'
    stats.update({f'status_{k}': v for k, v in Counter(x['status'] for x in compact).items()})
    return {'mode': mode, 'url': FDA_URL, 'license': license_url,
            'sha256': a.sha(archive), 'stats': dict(stats), 'chemical_name_language_tags': dict(language_counts),
            'records': compact}


def fetch(reg, gs, maximum):
    targets = sorted(mid for mid in reg.en if reg.train(mid) and
                     KEY.fullmatch(reg.m[mid].get('full_inchikey') or ''))
    ru = {r['molecule_id'] for r in table(ROOT / 'PM-02A/ru_pair_audit.csv')}
    dc = {mid for _, mid, _ in reg.dc().values()}
    priority = sorted(targets, key=lambda mid: (mid not in ru, mid not in dc,
                      hashlib.sha256(f'567:{mid}'.encode()).hexdigest()))[:maximum]
    gs_map = defaultdict(set)
    for r in gs['records']:
        if r['status'] == 'confirmed':
            gs_map[r['mid']].add(r['unii'])
    hits = defaultdict(set)
    batches = []
    errors = []
    for start in range(0, len(priority), 16):
        members = priority[start:start+16]
        groups = {'P235': set(), 'P592': set(), 'P652': set()}
        for mid in members:
            groups['P235'].add(reg.m[mid]['full_inchikey'])
            groups['P592'].update(reg.m[mid]['chembl_ids'])
            groups['P652'].update(gs_map[mid])
        clauses = ['{ VALUES ?identifier { ' + ' '.join(map(json.dumps, sorted(vals))) +
                   f' }} ?item wdt:{prop} ?identifier . BIND("{prop}" AS ?property) }}'
                   for prop, vals in groups.items() if vals]
        query = 'SELECT DISTINCT ?item ?property ?identifier WHERE { ' + ' UNION '.join(clauses) + ' }'
        try:
            response = request_json(WDQS, {'query': query, 'format': 'json'}, 'application/sparql-results+json', 'wdqs')
        except (RuntimeError, ValueError) as error:
            errors.append(str(error))
            break
        batches.append({'mids': members, 'sha256': response['response_sha256']})
        for binding in response['response']['results']['bindings']:
            qid = binding['item']['value'].rsplit('/', 1)[-1]
            if re.fullmatch(r'Q\d+', qid):
                hits[qid].add((binding['property']['value'], binding['identifier']['value']))
    entities = {}
    ordered = sorted(hits)
    for start in range(0, len(ordered), 12):
        try:
            response = request_json('https://www.wikidata.org/w/api.php',
                                    {'action': 'wbgetentities', 'format': 'json', 'props': 'info|labels|aliases|claims',
                                     'ids': '|'.join(ordered[start:start+12]), 'languages': '|'.join(LANGS),
                                     'maxlag': '5'}, 'application/json', 'wdentity')
        except (RuntimeError, ValueError) as error:
            errors.append(str(error))
            break
        for qid, entity in response['response']['entities'].items():
            entity['claims'] = {k: v for k, v in entity.get('claims', {}).items()
                                if k in {'P235', 'P592', 'P652'}}
            entities[qid] = {'entity': entity, 'sha256': response['response_sha256'],
                             'retrieved_utc': response['retrieved_utc'], 'hits': sorted(hits.get(qid, []))}
    return {'planned': priority, 'eligible_target_total': len(targets), 'batches': batches,
            'qid_count': len(hits), 'hit_qids': sorted(hits), 'entities': entities, 'errors': errors}


def wikidata_claims(entity):
    claims = defaultdict(set)
    proofs = []
    for prop in ('P235', 'P592', 'P652'):
        for claim in entity.get('claims', {}).get(prop, []):
            snak = claim['mainsnak']
            value = snak.get('datavalue', {}).get('value')
            if claim.get('rank') == 'deprecated' or not isinstance(value, str):
                continue
            claims[prop].add(value)
            proofs.append({'property': prop, 'value': value, 'statement': claim.get('id'),
                           'rank': claim.get('rank'), 'references': claim.get('references', []),
                           'qualifiers': claim.get('qualifiers', {})})
    return claims, proofs


def build(reg, gs, wd):
    bundle = OUT / 'candidate_v1'
    bundle.mkdir(exist_ok=True)
    by_unii = defaultdict(set)
    gs_names = defaultdict(list)
    for r in gs['records']:
        if r['status'] != 'confirmed':
            continue
        by_unii[r['unii']].add(r['mid'])
        for n in r['names']:
            gs_names[r['mid'], a.norm(n['name'])].append((r, n))
    crosswalk, candidates = [], []
    def add(mid, value, lang, tier, proof, source):
        language = 'zh' if lang.startswith('zh') else lang
        if language == 'ru' and not a.CYR.search(value) or language == 'zh' and not a.HAN.search(value):
            tier = 'review'
        normalized = a.norm(value)
        if not mid or not normalized or reg.literal[normalized] - {mid} or a.FORMS.search(value):
            tier = 'review'
        candidates.append({'molecule_id': mid, 'name': value, 'language': language, 'source_tag': lang,
                           'script': a.language(value, lang), 'normalized': normalized, 'status': tier,
                           'source': source, 'proof': proof, 'split': reg.m.get(mid, {}).get('split'),
                           'group_id': reg.m.get(mid, {}).get('group_id'), 'training_eligible': False})
    for r in gs['records']:
        mid = r['mid']
        row = {k: v for k, v in r.items() if k not in {'names', 'relations'}}
        crosswalk.append({**row, 'source': 'FDA GSRS', 'license': gs['license'], 'sha256': gs['sha256']})
        for n in r['names']:
            for tag in sorted(set(n['languages']) & set(LANGS)):
                strong = (r['status'] == 'confirmed' and n.get('type') in {'of', 'sys', 'cn'}
                          and n.get('references') and r.get('definition_type') == 'PRIMARY')
                add(mid, n['name'], tag, 'confirmed' if strong else 'review',
                    {'UNII': r['unii'], 'uuid': r['uuid'], 'record': r['record'], 'name': n,
                     'license': gs['license'], 'sha256': gs['sha256']}, 'FDA GSRS')
    for qid, data in wd['entities'].items():
        entity = data['entity']
        claims, proofs = wikidata_claims(entity)
        by_prop = {prop: set().union(*(by_unii.get(v, set()) if prop == 'P652' else reg.idx[prop, v]
                                       for v in values)) for prop, values in claims.items()}
        matches = set().union(*by_prop.values())
        mid = next(iter(matches)) if len(matches) == 1 else ''
        m = reg.m.get(mid, {})
        agrees = bool(mid) and claims['P235'] == {m.get('full_inchikey')} and (
            by_prop.get('P592') == {mid} or by_prop.get('P652') == {mid})
        extra_claim = len(claims['P235']) > 1 or len(claims['P652']) > 1 or bool(
            claims['P592'] - set(m.get('chembl_ids', [])))
        qualified_ids = any(p['qualifiers'] for p in proofs)
        conflict = len(matches) != 1 or extra_claim or qualified_ids or (
            claims['P235'] and claims['P235'] != {m.get('full_inchikey')})
        status = 'review' if conflict else ('confirmed' if agrees else 'weak')
        crosswalk.append({'source': 'Wikidata', 'unii': sorted(claims['P652']), 'qid': qid,
                          'mid': mid, 'matches': sorted(matches), 'key': m.get('full_inchikey'),
                          'revision': entity.get('lastrevid'), 'claims': proofs,
                          'query_hits': data['hits'], 'status': status, 'license': 'CC0-1.0',
                          'sha256': data['sha256'], 'retrieved_utc': data['retrieved_utc']})
        for tag in LANGS:
            label = entity.get('labels', {}).get(tag)
            labels = ([('label', label)] if label else []) + [
                ('alias', r) for r in entity.get('aliases', {}).get(tag, [])]
            for kind, r in labels:
                # Согласие нескольких ID подтверждает объект QID. Для имени требуется первичная аттестация.
                add(mid, r['value'], tag, 'review' if status == 'review' else 'weak',
                    {'qid': qid, 'revision': entity.get('lastrevid'), 'field': kind,
                     'license': 'CC0-1.0', 'sha256': data['sha256'], 'entity_status': status,
                     'gsrs_literal_attestation': [x[1] for x in gs_names.get((mid, a.norm(r['value'])), [])]},
                    'Wikidata')
    # Локальный пилот PM-02A сохраняется как отдельный слой слабых утверждений.
    for r in table(ROOT / 'PM-02A/disputed_matches.csv'):
        if r['method'] != 'Wikidata_ID_claim' or not r['molecule_id']:
            continue
        add(r['molecule_id'], r['value'], r['language_tag'],
            'review' if r['status'] == 'conflict' else 'weak',
            {'pm02a_evidence_id': r['evidence_id'], 'locator': r['locator'], 'sha256': r['sha256'],
             'license': r['license'], 'claims': json.loads(r['proof'])}, 'Wikidata PM-02A')
    existing = {(r['molecule_id'], r['language'], a.norm(r['original_name'])) for r in reg.n.values()
                if r['supervision_eligible']}
    by_key = defaultdict(list)
    by_literal = defaultdict(set)
    for r in candidates:
        by_key[r['molecule_id'], r['language'], r['normalized']].append(r)
        if r['molecule_id']:
            by_literal[r['normalized']].add(r['molecule_id'])
    positives = []
    for key, rows in sorted(by_key.items()):
        mid, lang, literal = key
        conflicting = len(by_literal[literal]) > 1
        if conflicting:
            for r in rows:
                r['status'] = 'review'
                r['reason'] = 'candidate_literal_multiple_entities'
        preferred = next((r for r in rows if r['status'] == 'confirmed'), None)
        if preferred and reg.train(mid) and reg.en.get(mid) and key not in existing:
            preferred['training_eligible'] = True
            en = reg.en[mid][0]
            positives.append({'label': 1, 'direction': f'en_{lang}', 'source_tag': preferred['source_tag'],
                              'molecule_id': mid, 'group_id': en['group_id'], 'split': 'Train',
                              'en_name_id': en['name_id'], 'local_name': preferred['name'],
                              'proof': preferred['proof'], 'training_eligible': True})

    overlaps = []
    for dataset, filename, field in [('ru', 'ru_pair_audit.csv', 'ru'), ('zh', 'zh_source_overlap.csv', 'value')]:
        for r in table(ROOT / 'PM-02A' / filename):
            mids = [r['molecule_id']] if dataset == 'ru' else json.loads(r['existing_ids'])
            if not mids:
                continue
            hits = [v for mid in mids for v in by_key[mid, dataset, a.norm(r[field])]]
            if hits:
                overlaps.append({'dataset': dataset, 'id': r.get('pair_id', r.get('existing_record_id')),
                                 'existing_source': r.get('existing_source', 'E2.2 reference-only EN–RU'),
                                 'name': r[field], 'existing_rights': r.get('rights_status'),
                                 'matched_candidates': [{'mid': h['molecule_id'], 'status': h['status'],
                                                         'source': h['source'], 'proof': h['proof']} for h in hits],
                                 'primary_attestation': any(h['status'] == 'confirmed' for h in hits)})

    negatives = hard_negatives(reg, gs)
    tables = [('crosswalk', crosswalk), ('names', candidates), ('positive_pairs', positives),
              ('hard_negatives', negatives), ('legacy_overlap', overlaps)]
    tables.extend((f'names_{tag if tag != "zh" else "zh_undetermined"}',
                   [r for r in candidates if r['source_tag'] == tag]) for tag in LANGS)
    tables.extend((f'names_status_{status}', [r for r in candidates if r['status'] == status])
                  for status in ('confirmed', 'weak', 'review'))
    for file, rows in tables:
        path = bundle / (file + '.jsonl')
        with path.with_suffix('.tmp').open('w', encoding='utf8') as handle:
            for r in rows:
                handle.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
        path.with_suffix('.tmp').replace(path)
    summary = {'fda': {k: v for k, v in gs.items() if k != 'records'},
               'input_sha256': {str(p.relative_to(ROOT)): a.sha(p) for p in [
                   a.DATA / 'molecules.jsonl', a.DATA / 'names.jsonl',
                   ROOT / 'PM-02A/confirmed_candidates.csv', ROOT / 'PM-02A/disputed_matches.csv',
                   ROOT / 'PM-02A/ru_pair_audit.csv', ROOT / 'PM-02A/zh_source_overlap.csv',
                   ROOT / 'PM-02A/potential_hard_negatives.csv']},
               'wikidata': {'planned': len(wd['planned']), 'eligible_target_total': wd.get('eligible_target_total'),
                            'queried': len({mid for b in wd['batches'] for mid in b['mids']}),
                            'batches': wd['batches'], 'discovered_qids': wd['qid_count'],
                            'entity_records': len(wd['entities']), 'errors': wd['errors']},
               'candidate_names_by_source_tag_and_status': dict(Counter(
                   '|'.join((r['source'], r['source_tag'], r['status'])) for r in candidates)),
               'crosswalk_by_source_and_status': dict(Counter(
                   '|'.join((r['source'], r['status'])) for r in crosswalk)),
               'confirmed_crosswalk_unique_entities': {
                   source: len({r['mid'] for r in crosswalk if r['source'] == source and r['status'] == 'confirmed'})
                   for source in ('FDA GSRS', 'Wikidata')},
               'weak_local_candidates': {
                   lang: {'distinct_name_entity_pairs': len({(r['molecule_id'], r['normalized']) for r in candidates
                                                           if r['language'] == lang and r['status'] == 'weak' and r['molecule_id']}),
                          'new_train_name_entity_pairs': len({
                              (r['molecule_id'], r['normalized']) for r in candidates
                              if r['language'] == lang and r['status'] == 'weak' and r['molecule_id']
                              and reg.train(r['molecule_id']) and reg.en.get(r['molecule_id'])
                              and (r['molecule_id'], lang, r['normalized']) not in existing})}
                   for lang in ('ru', 'zh')},
               'new_names_and_positive_pairs': dict(Counter(r['direction'] for r in positives)),
               'additional_train_groups_by_language': {
                   lang: len({r['group_id'] for r in positives if r['direction'] == 'en_' + lang}
                             - {r['group_id'] for r in reg.n.values() if r['language'] == lang
                                and r['split'] == 'Train' and r['supervision_eligible']}) for lang in ('ru', 'zh')},
               'new_registry_entities': 0, 'legacy_overlap': dict(Counter(r['existing_source'] for r in overlaps)),
               'legacy_primary_attestations': sum(r['primary_attestation'] for r in overlaps),
               'hard_candidates': len(negatives), 'hard_admitted': sum(r['training_eligible'] for r in negatives)}
    summary['output_sha256'] = {file + '.jsonl': a.sha(bundle / (file + '.jsonl')) for file, _ in tables}
    for r in positives + [r for r in negatives if r['training_eligible']]:
        assert r['split'] == 'Train'
    atomic(bundle / 'summary.json', summary)
    budget()
    return summary


def hard_negatives(reg, gs):
    path = INBOX / 'drugcentral_structures_2021-09-01.tsv'
    expected = next(r for r in table(ROOT / 'PM-02A/manifest_verified.csv') if Path(r['path']).name == path.name)
    if a.sha(path) != expected['verified_sha256']:
        raise ValueError('DrugCentral file changed since PM-02A')
    with path.open(encoding='utf-8-sig', newline='') as handle:
        structures = {r['InChIKey']: r['InChI'] for r in csv.DictReader(handle, delimiter='\t')}
    gs_ids = {r['unii']: r for r in gs['records'] if r['status'] == 'confirmed'}
    relationships = defaultdict(list)
    for uid, r in gs_ids.items():
        for rel in r['relations']:
            other = gs_ids.get(rel['unii'])
            if other and rel['type'] in {'RACEMATE->ENANTIOMER', 'DIASTEREOISOMER->DIASTEREOISOMER',
                                        'SALT/SOLVATE->PARENT', 'PARENT->SALT/SOLVATE'}:
                relationships[tuple(sorted((r['mid'], other['mid'])))].append(
                    {'from_UNII': uid, **rel, 'gsrs_sha256': gs['sha256']})
    def layers(inchi):
        fields = inchi.split('/')
        # Отдельно от стереослоёв сравниваем формулу, связность, изотопы и заряд.
        stereo = tuple(p for p in fields[2:] if p[:1] in 'btms')
        other = tuple(fields[:2] + [p for p in fields[2:] if p[:1] not in 'btms'])
        absolute = bool(stereo) and 's2' not in stereo and 's3' not in stereo
        return other, stereo, absolute
    result = []
    for r in table(ROOT / 'PM-02A/potential_hard_negatives.csv'):
        left, right = r['left_id'], r['right_id']
        k1, k2 = reg.m[left]['full_inchikey'], reg.m[right]['full_inchikey']
        st1, st2 = layers(structures.get(k1, '')), layers(structures.get(k2, ''))
        stereo = bool(k1 != k2 and st1[2] and st2[2] and st1[0] == st2[0] and st1[1] != st2[1])
        relation = relationships.get(tuple(sorted((left, right))), [])
        valid = reg.train(left) and reg.train(right) and k1 != k2 and (stereo or bool(relation))
        pair = None
        if valid:
            pair = next(((x, y) for x in reg.en[left] for y in reg.en[right]
                         if a.norm(x['original_name']) != a.norm(y['original_name'])
                         and reg.literal[a.norm(x['original_name'])] == {left}
                         and reg.literal[a.norm(y['original_name'])] == {right}), None)
        result.append({'left_id': left, 'right_id': right, 'left_key': k1, 'right_key': k2,
                       'split': 'Train' if pair else None, 'left_group': reg.m[left]['group_id'],
                       'right_group': reg.m[right]['group_id'], 'label': 0 if pair else None,
                       'left_name_id': pair[0]['name_id'] if pair else None,
                       'right_name_id': pair[1]['name_id'] if pair else None,
                       'training_eligible': bool(pair), 'pm02a_evidence_id': r['evidence_id'],
                       'stereo_only_inchi_difference': stereo, 'gsrs_relations': relation,
                       'left_inchi': structures.get(k1), 'right_inchi': structures.get(k2),
                       'license': expected['license'], 'drugcentral_sha256': expected['verified_sha256']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['download-fda', 'fda', 'wikidata', 'build'])
    parser.add_argument('--max-entities', type=int, default=192)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    if args.stage == 'download-fda':
        path = CACHE / 'fda.zip.part'
        size = path.stat().st_size if path.exists() else 0
        if size == FDA_SIZE:
            print('Архив с ожидаемым размером уже имеется. Выполните fda для проверки.')
            return
        if size > FDA_SIZE:
            raise ValueError('Неожиданный размер существующего ZIP')
        budget(FDA_SIZE - size)
        subprocess.run(['curl.exe', '--fail', '--silent', '--show-error', '--retry', '2',
                        '--max-time', '240', '--max-filesize', str(FDA_SIZE), '--continue-at', '-',
                        '--dump-header', str(CACHE / 'fda.headers.txt'), '--output', str(path),
                        FDA_URL], check=True)
        return
    reg = Registry()
    gs_file, wd_file = CACHE / 'gsrs_compact.json', CACHE / 'wd.json'
    gs = json.loads(gs_file.read_bytes()) if gs_file.exists() else {'mode': 'missing', 'records': []}
    if args.stage == 'fda':
        path = CACHE / 'fda.zip.part'
        if path.stat().st_size != FDA_SIZE:
            raise ValueError('ZIP FDA не полностью загружен или размер отличается')
        headers = (CACHE / 'fda.headers.txt').read_text(encoding='ascii')
        if '1cb59ec575909475027beb3745e2d889-43' not in headers.lower():
            raise ValueError('Версия ответа FDA отличается от проверенного HEAD')
        if a.sha(path) != FDA_SHA256:
            raise ValueError('SHA-256 отличается от локально зафиксированного снимка FDA')
        gs = fda_scan(reg, path, 'full')
        gs['etag'] = '1cb59ec575909475027beb3745e2d889-43'
        gs['archive_size'] = FDA_SIZE
        atomic(gs_file, gs)
        print(gs['stats'])
    elif args.stage == 'wikidata':
        wd = fetch(reg, gs, args.max_entities)
        atomic(wd_file, wd)
        print(len(wd['batches']), len(wd['entities']), wd['errors'])
    else:
        wd = {'planned': [], 'batches': [], 'qid_count': 0, 'entities': {}, 'errors': []}
        hit_ids = set()
        for source in (CACHE / 'wd_initial.json', wd_file):
            if not source.exists():
                continue
            snapshot = json.loads(source.read_bytes())
            wd['planned'] = sorted(set(wd['planned']) | set(snapshot['planned']))
            wd['batches'].extend(snapshot['batches'])
            wd['entities'].update(snapshot['entities'])
            wd['errors'].extend(snapshot['errors'])
            wd['eligible_target_total'] = snapshot['eligible_target_total']
            hit_ids.update(snapshot.get('hit_qids', snapshot['entities']))
            wd['qid_count'] = max(wd['qid_count'], snapshot['qid_count'], len(hit_ids))
        print(json.dumps(build(reg, gs, wd), ensure_ascii=False))


if __name__ == '__main__':
    main()
