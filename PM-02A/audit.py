"""Аудит локальных источников. Python 3.10+, OpenCC; сеть не используется."""
import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from opencc import OpenCC


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/external/multilingual_e2_2_v1/processed'
SEED = 567
KEY = re.compile(r'[A-Z]{14}-[A-Z]{10}-[A-Z]')
UNII = re.compile(r'[A-Z0-9]{10}')
HAN = re.compile(r'[\u3400-\u9fff\U00020000-\U000323af]')
CYR = re.compile(r'[\u0400-\u052f]')
FORMS = re.compile(r'\b(sodium|potassium|hydrochloride|acetate|hydrate|sulfate|maleate|besylate|phosphate|isomer|racemate|tablets?|capsules?|injection|mixture)\b|复方|複方|盐酸|鹽酸|片$|胶囊|膠囊|注射|\s\+\s', re.I)
T2S, S2T = OpenCC('t2s'), OpenCC('s2t')
FILES = (
    'openfda_unii.json.zip', 'drugcentral_structures_2021-09-01.tsv',
    'ocvdae_2017_supplement_f1.xlsx', 'openfda_gsrs_chemical_sample_rel.json',
    'wikidata_unii_labels_ru.json', 'wikidata_unii_labels_zh.json',
    'wikidata_drugcentral_inchikey_label_pilot.json',
)


def sha(path):
    with path.open('rb') as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def norm(value):
    value = unicodedata.normalize('NFKC', value).casefold()
    value = ' '.join(re.sub('[‐‑‒–—−]', '-', value).split())
    return re.sub(r'[\s-]+', '', value) if re.fullmatch(r'[a-z]{1,10}[\s-]*\d+[a-z]?', value) else value


def language(value, tag):
    if tag.startswith('zh') or HAN.search(value):
        if not HAN.search(value):
            return 'zh_undetermined'
        simplified = S2T.convert(value) != value
        traditional = T2S.convert(value) != value
        if simplified != traditional:
            return 'zh_simplified' if simplified else 'zh_traditional'
        return 'zh_undetermined'
    if tag == 'ru' or CYR.search(value):
        return 'ru' if CYR.search(value) else 'undetermined'
    if tag == 'en':
        return 'en'
    return tag or 'undetermined'


def read_lines(path):
    with path.open(encoding='utf-8-sig') as handle:
        yield from map(json.loads, handle)


def workbook(path):
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with zipfile.ZipFile(path) as book:
        if book.testzip():
            raise ValueError('XLSX CRC failed')
        shared = [''.join(t.text or '' for t in entry.iter(ns + 't'))
                  for entry in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        for i in (1, 2):
            sheet = ET.fromstring(book.read(f'xl/worksheets/sheet{i}.xml'))
            for row in sheet.iter(ns + 'row'):
                cells = {}
                for cell in row:
                    value = cell.findtext(ns + 'v', '')
                    column = re.sub(r'\d+', '', cell.attrib['r'])
                    cells[column] = shared[int(value)] if cell.get('t') == 's' else value
                yield i, int(row.attrib['r']), cells


def cell(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def write_table(path, records, fields=()):
    columns = list(dict.fromkeys([*fields, *(key for row in records for key in row)]))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: cell(v) for k, v in row.items()} for row in records)


def main(inbox, output):
    manifest_path = inbox / 'manifest.csv'
    with manifest_path.open(encoding='utf-8-sig', newline='') as handle:
        manifest = list(csv.DictReader(handle))
    refs = {Path(row['path']).name: row for row in manifest if row['path']}
    verified = {}
    for file in FILES:
        row, path = refs[file], inbox / file
        digest = sha(path)
        if digest != row['sha256'].lower() or path.stat().st_size != int(row['size_bytes']):
            raise ValueError(f'Размер или SHA-256 не совпадает: {file}')
        verified[file] = {**row, 'verified_sha256': digest, 'verified': True}

    input_names = ['molecules', 'names', 'RU_reference_only_positive_pairs',
                   'patsnap_alias_resolution', 'glossary_pharmaceutical_review']
    input_hashes = {name: sha(DATA / (name + '.jsonl')) for name in input_names}
    molecules = {r['molecule_id']: r for r in read_lines(DATA / 'molecules.jsonl')}
    names = {r['name_id']: r for r in read_lines(DATA / 'names.jsonl')}
    indexes = defaultdict(lambda: defaultdict(set))
    connectivity = defaultdict(set)
    aliases = defaultdict(set)
    for mid, r in molecules.items():
        key = r.get('full_inchikey') or ''
        if KEY.fullmatch(key):
            indexes['InChIKey'][key].add(mid)
            connectivity[key[:14]].add(mid)
        for field, namespace in [('chembl_ids', 'ChEMBL'), ('pubchem_cids', 'CID')]:
            for value in r[field]:
                indexes[namespace][str(value)].add(mid)
        for token in r['source_identifiers']:
            if token.startswith(('UNII:', 'FDA UNII:')):
                indexes['UNII'][token.split(':', 1)[1]].add(mid)
    for r in names.values():
        aliases[norm(r['original_name'])].add(r['molecule_id'])

    def lookup(kind, key):
        return indexes[kind].get(str(key), set())

    def anchor_ok(mid):
        row = molecules[mid]
        return row['entity_type'] == 'molecular_substance' and not row['known_conflicts']

    def eligible_entity(mid):
        row = molecules[mid]
        return anchor_ok(mid) and row['independent_group_verified'] and row['split'] == 'Train'

    evidence, relations, stats = [], [], {}

    def emit(file, locator, value, tag, method, ids=(), level='review', proof=None):
        lang = language(value, tag)
        candidates = sorted(ids)
        mid = candidates[0] if len(candidates) == 1 else ''
        exact = aliases.get(norm(value), set())
        contrary = exact - {mid} if mid else set()
        reasons = []
        if level == 'conflict':
            reasons.append('multiple_source_claims')
        if len(candidates) > 1:
            reasons.append('multiple_E22_identity_targets')
        if mid and not anchor_ok(mid):
            reasons.append('E22_target_ineligible_type_or_conflict')
        if mid and contrary:
            reasons.append('literal_also_used_by_other_E22_entities')
        if reasons:
            level = 'conflict'
        group = molecules.get(mid, {})
        evidence.append({
            'evidence_id': hashlib.sha256(f'{file}|{locator}|{value}'.encode()).hexdigest()[:20],
            'source_file': file, 'locator': locator, 'value': value, 'language': lang,
            'language_tag': tag, 'method': method, 'status': level, 'molecule_id': mid,
            'possible_molecule_ids': candidates, 'text_overlap_ids': sorted(exact),
            'conflict_reasons': reasons,
            'group_id': group.get('group_id', ''), 'split': group.get('split', ''),
            'independent_group_verified': group.get('independent_group_verified', False),
            'form_hint': bool(FORMS.search(value)), 'training_eligible': False,
            'license': refs[file]['license'], 'source_url': refs[file]['url'],
            'source_version': refs[file]['version'], 'sha256': verified[file]['sha256'],
            'proof': proof or {},
        })

    unii_file, dc_file, oc_file, gs_file, *wd_files = FILES
    with zipfile.ZipFile(inbox / unii_file) as book:
        member, = book.namelist()
        data = json.loads(book.read(member))
    unii_rows = data.pop('results')
    unii_values = defaultdict(set)
    seed_unii = defaultdict(set)
    for at, row in enumerate(unii_rows, 1):
        uid, value = row['unii'], row['substance_name']
        unii_values[uid].add(norm(value))
        seed_unii[uid].update(aliases.get(norm(value), set()))
        if aliases.get(norm(value)):
            emit(unii_file, f'{member} results[{at - 1}]', value, '', 'text_lookup_only',
                 proof={'UNII': uid})
    stats[unii_file] = {
        'rows': len(unii_rows), 'fields': sorted(unii_rows[0]), 'unique_unii': len(unii_values),
        'distinct_literals': len({r['substance_name'] for r in unii_rows}),
        'unii_with_multiple_normalized_names': sum(len(v) > 1 for v in unii_values.values()),
        'invalid_unii': sum(not UNII.fullmatch(r['unii']) for r in unii_rows),
        'unii_with_text_overlap': sum(bool(v) for v in seed_unii.values()),
        'zip_member': member, 'meta': data['meta'],
    }
    del unii_rows

    dc = defaultdict(list)
    dc_keys = Counter()
    dc_stats = Counter()
    dc_ids = set()
    with (inbox / dc_file).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        for at, r in enumerate(reader, 2):
            dc_stats['rows'] += 1
            k, val, did = r['InChIKey'].strip(), r['INN'].strip(), r['ID']
            dc_ids.add(did)
            dc_keys[k] += 1
            if not KEY.fullmatch(k):
                dc_stats['invalid_or_missing_key'] += 1
                continue
            ids = lookup('InChIKey', k)
            dc_stats['exact_key_rows'] += bool(ids)
            dc_stats['connectivity_only_rows'] += not ids and bool(connectivity.get(k[:14]))
            dc[k].append({'DrugCentral_ID': did, 'row': at, 'CAS_RN': r['CAS_RN']})
            if ids or connectivity.get(k[:14]):
                emit(dc_file, f'TSV line {at}', val, 'en', 'full_InChIKey' if ids else 'connectivity_only',
                     ids, 'structural_anchor' if ids else 'review',
                     {'InChIKey': k, 'DrugCentral_ID': did, 'CAS_RN': r['CAS_RN'],
                      'multicomponent_SMILES_hint': '.' in r['SMILES'],
                      'connectivity_only_ids': sorted(connectivity.get(k[:14], set()) - ids)})
        stats[dc_file] = {**dc_stats, 'fields': reader.fieldnames, 'unique_ids': len(dc_ids),
                          'unique_valid_keys': len(dc), 'repeated_valid_keys': sum(dc_keys[k] > 1 for k in dc)}

    gs = json.loads((inbox / gs_file).read_bytes())
    gs_bindings = defaultdict(set)
    gs_candidates = {}
    for at, r in enumerate(gs['results']):
        by_code = defaultdict(set)
        codes = []
        for code in r['codes']:
            kind = {'chembl': 'ChEMBL', 'pubchem': 'CID'}.get(code['code_system'].casefold())
            if kind and code['type'] == 'PRIMARY':
                ids = lookup(kind, code['code'])
                by_code[kind].update(ids)
                codes.append({'type': kind, 'code': code['code'], 'matches': sorted(ids),
                              'references': code.get('references', []), 'url': code.get('url')})
        ids = set().union(*by_code.values())
        # A conflicting explicit ChEMBL code is not rescued by a matched CID.
        mapped = len(ids) == 1 and len(by_code['ChEMBL']) == 1
        if mapped:
            mid = next(iter(ids))
            chembl = set(molecules[mid]['chembl_ids'])
            mapped = anchor_ok(mid) and all(c['code'] in chembl for c in codes if c['type'] == 'ChEMBL')
        if mapped:
            gs_bindings[r['unii']].update(ids)
        gs_candidates[r['unii']] = sorted(ids)
        proof = {'UNII': r['unii'], 'uuid': r['uuid'], 'codes': codes,
                 'stereochemistry': r['structure'].get('stereochemistry'),
                 'moieties': len(r.get('moieties', [])), 'definition_type': r.get('definition_type')}
        for ni, name in enumerate(r['names']):
            tag = (name.get('languages') or [''])[0]
            emit(gs_file, f'results[{at}].names[{ni}]', name['name'], tag, 'GSRS_primary_codes',
                 ids, 'provider_id_anchor' if mapped and name['type'] in {'sys', 'of', 'cn'} else 'review',
                 {**proof, 'name_type': name['type'], 'name_references': name.get('references', [])})
        for ri, relation in enumerate(r['relationships']):
            target = relation['related_substance']
            relations.append({'source_file': gs_file, 'locator': f'results[{at}].relationships[{ri}]',
                              'unii': r['unii'], 'type': relation['type'], 'related_unii': target.get('unii'),
                              'related_uuid': target.get('refuuid'), 'related_name': target.get('name'),
                              'license': refs[gs_file]['license'], 'sha256': verified[gs_file]['sha256'],
                              'training_eligible': False})
    stats[gs_file] = {'records': len(gs['results']), 'meta': gs['meta'],
                      'classes': Counter(r['substance_class'] for r in gs['results']),
                      'names': sum(len(r['names']) for r in gs['results']),
                      'relationships': Counter(r['type'] for r in relations),
                      'unii_bridges': len(gs_bindings), 'candidate_entities_by_unii': gs_candidates}

    wd_rows = []
    qrefs = defaultdict(lambda: defaultdict(set))
    for file in wd_files:
        obj = json.loads((inbox / file).read_bytes())
        bindings = obj.get('source_response', obj)['results']['bindings']
        for at, r in enumerate(bindings):
            wd_rows.append((file, at, r))
            for field in ('unii', 'ik'):
                if field in r:
                    qrefs[r['item']['value']][field].add(r[field]['value'])
        stats[file] = {'rows': len(bindings), 'fields': obj.get('source_response', obj)['head']['vars'],
                       'qids': len({r['item']['value'] for r in bindings}),
                       'labels': len({r['local']['value'] for r in bindings}),
                       'anchor_count': len({r.get('ik', r.get('unii'))['value'] for r in bindings}),
                       'requested_keys': obj.get('sample_keys'),
                       'language_tags': Counter(r['local']['xml:lang'] for r in bindings)}
    reverse_wd = defaultdict(set)
    for qid, identifiers in qrefs.items():
        for field, values in identifiers.items():
            for value in values:
                reverse_wd[field, value].add(qid)
    for file, at, r in wd_rows:
        qid = r['item']['value']
        label = r['local']
        keys, uniis = qrefs[qid]['ik'], qrefs[qid]['unii']
        ids = set().union(*(lookup('InChIKey', key) for key in keys),
                          *(lookup('UNII', uid) | gs_bindings.get(uid, set()) for uid in uniis))
        ambiguous = any(len(v) > 1 for v in (keys, uniis)) or any(
            len(reverse_wd[kind, v]) > 1 for kind, values in [('ik', keys), ('unii', uniis)] for v in values)
        emit(file, f'bindings[{at}] {qid}', label['value'], label['xml:lang'],
             'Wikidata_ID_claim', ids, 'conflict' if ambiguous else 'review',
             {'qid': qid, 'en_claim': r.get('en', {}).get('value'), 'InChIKey_claims': sorted(keys),
              'UNII_claims': sorted(uniis), 'UNII_in_FDA': sorted(uniis & unii_values.keys()),
              'DrugCentral_rows': [link for key in sorted(keys) for link in dc[key]],
              'GSRS_UNII_entities': {u: sorted(gs_bindings.get(u, set())) for u in sorted(uniis)},
              'UNII_name_only_entities': sorted(set().union(*(seed_unii.get(u, set()) for u in uniis)))})

    oc_counts = Counter()
    oc_rows = defaultdict(list)
    oc_products = set()
    oc_pairs = defaultdict(set)
    for sheet, row, r in workbook(inbox / oc_file):
        if row == 1:
            stats.setdefault(oc_file, {})[f'sheet_{sheet}_headers'] = r
            continue
        if not any(v.strip() for v in r.values()):
            continue
        oc_counts[f'sheet_{sheet}_nonempty_rows'] += 1
        if sheet == 1:
            zh, en, ndf = (r.get(k, '').strip() for k in ('H', 'I', 'J'))
            if zh and en:
                oc_rows[zh, en, ndf].append(row)
                oc_pairs[zh].add(norm(en))
            if ndf:
                oc_products.add(ndf)
        elif r.get('A', '').strip():
            oc_counts['insert_source_rows_with_id'] += 1
    for (zh, en, ndf), rows in sorted(oc_rows.items()):
        emit(oc_file, f'Ontology_related_data!H{rows[0]}', zh, 'zh', 'product_name_or_ingredient_review',
             level='conflict' if len(oc_pairs[zh]) > 1 else 'review',
             proof={'English_product_name': en, 'NDF_RT': ndf, 'all_sheet_rows': rows,
                    'English_text_overlap_ids': sorted(aliases.get(norm(en), set()))})
    stats[oc_file].update(oc_counts, unique_zh_en_ndf=len(oc_rows),
                          unique_zh=len(oc_pairs), distinct_ndf_ids=len(oc_products))

    # Локальные строки нужны для поиска доказательств, а не для создания положительных меток.
    by_label = defaultdict(list)
    anchors_by_entity = defaultdict(list)
    for row in evidence:
        if row['status'] in {'structural_anchor', 'provider_id_anchor'}:
            anchors_by_entity[row['molecule_id']].append(row['evidence_id'])
        if row['language'] == 'ru' or row['language'].startswith('zh_'):
            by_label[norm(row['value'])].append(row)

    def local_overlap(label, target_ids):
        hits = by_label.get(norm(label), [])
        id_hits = [e for e in hits if e['molecule_id'] in target_ids and e['status'] != 'conflict']
        return {'overlap_evidence_ids': sorted({e['evidence_id'] for e in hits}),
                'id_agreement_evidence_ids': sorted({e['evidence_id'] for e in id_hits}),
                'confirmed_local_label': False}

    ru_rows, zh_rows = [], []
    for r in read_lines(DATA / 'RU_reference_only_positive_pairs.jsonl'):
        if r['direction'] != 'en_ru':
            continue
        left, right = (names[r[k]] for k in ('left_name_id', 'right_name_id'))
        ru = left if left['language'] == 'ru' else right
        en = right if ru is left else left
        ru_rows.append({'pair_id': r['pair_id'], 'ru_name_id': ru['name_id'],
                        'ru': ru['original_name'], 'en_name_id': en['name_id'], 'en': en['original_name'],
                        'molecule_id': ru['molecule_id'], 'original_split': r['original_identity_split'],
                        'entity_only_evidence_ids': anchors_by_entity.get(ru['molecule_id'], []),
                        'existing_evidence_links': ru['evidence_links'], 'rights_status': r['rights_status'],
                        **local_overlap(ru['original_name'], {ru['molecule_id']})})
    for fname in ('patsnap_alias_resolution', 'glossary_pharmaceutical_review'):
        for at, r in enumerate(read_lines(DATA / (fname + '.jsonl')), 1):
            label = r['name'] if fname.startswith('patsnap') else r['Chinese']
            existing = ({m['molecule_id'] for m in r.get('reference_matches', []) if m.get('molecule_id')}
                        | aliases.get(norm(label), set()))
            ids = r.get('identifiers') or {}
            for field in ('full_inchikey', 'InChIKey'):
                if isinstance(ids.get(field), str):
                    existing = existing | lookup('InChIKey', ids[field])
            zh_rows.append({'existing_source': fname, 'line': at, 'value': label, 'language': language(label, 'zh'),
                            'existing_record_id': r.get('record_id', r.get('source_record_id')),
                            'existing_status': r.get('new_status', r.get('license_status')),
                            'existing_ids': sorted(existing),
                            **local_overlap(label, existing)})
    for r in names.values():
        if r['language'] == 'zh':
            zh_rows.append({'existing_source': 'E2.2 names', 'value': r['original_name'],
                            'language': language(r['original_name'], 'zh'), 'existing_record_id': r['name_id'],
                            'existing_status': r['supervision_eligible'], 'existing_ids': [r['molecule_id']],
                            **local_overlap(r['original_name'], {r['molecule_id']})})

    hard = []
    pairs = set()
    for row in evidence:
        mid = row['molecule_id']
        key = row['proof'].get('InChIKey', '')
        if row['status'] != 'structural_anchor' or not mid or not KEY.fullmatch(key):
            continue
        for other in sorted(connectivity[key[:14]] - {mid}):
            if molecules[other]['full_inchikey'] == key:
                continue
            pair = tuple(sorted((mid, other)))
            if pair in pairs:
                continue
            pairs.add(pair)
            hard.append({'left_id': mid, 'right_id': other, 'left_key': key,
                         'right_key': molecules[other]['full_inchikey'],
                         'left_group': molecules[mid]['group_id'], 'right_group': molecules[other]['group_id'],
                         'both_verified_train': eligible_entity(mid) and eligible_entity(other),
                         'same_group': molecules[mid]['group_id'] == molecules[other]['group_id'],
                         'relation': 'shared_connectivity_distinct_full_key_possible_stereo_or_protonation',
                         'evidence_id': row['evidence_id'], 'source_file': row['source_file'],
                         'locator': row['locator'], 'license': row['license'],
                         'training_eligible': False, 'label': ''})

    assert len(ru_rows) == 839
    assert input_hashes == {name: sha(DATA / (name + '.jsonl')) for name in input_names}
    output.mkdir(parents=True, exist_ok=True)
    confirmed = [r for r in evidence if r['status'] in {'structural_anchor', 'provider_id_anchor'}]
    disputed = [r for r in evidence if r['status'] in {'conflict', 'review'}]
    write_table(output / 'confirmed_candidates.csv', confirmed)
    write_table(output / 'disputed_matches.csv', disputed)
    write_table(output / 'potential_hard_negatives.csv', hard, ('left_id', 'right_id'))
    write_table(output / 'gsrs_relations.csv', relations)
    write_table(output / 'ru_pair_audit.csv', ru_rows)
    write_table(output / 'zh_source_overlap.csv', zh_rows)
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for r in evidence:
        eligible_sample = r['molecule_id'] or r['status'] == 'conflict' or r['language'] in {'ru', 'zh_simplified', 'zh_traditional', 'zh_undetermined'}
        if eligible_sample:
            strata[r['source_file'], r['language'], r['status']].append(r)
    review = []
    for stratum, population in sorted(strata.items()):
        for r in rng.sample(population, min(5, len(population))):
            review.append({**r, 'stratum': stratum, 'stratum_size': len(population),
                           'review_label': '', 'review_identity_scope': '', 'review_reference': '',
                           'review_rights': '', 'reviewer': ''})
    write_table(output / 'manual_review.csv', review)
    write_table(output / 'hard_negative_review.csv', rng.sample(hard, min(len(hard), 25)),
                ('left_id', 'right_id'))

    def label_key(value, lang, mid):
        return mid, 'zh' if lang.startswith('zh_') else lang, norm(value)

    existing_names = {label_key(r['original_name'], r['language'], r['molecule_id']) for r in names.values()}
    eligible_names = {label_key(r['original_name'], r['language'], r['molecule_id'])
                      for r in names.values() if r['supervision_eligible']}
    eligible_groups = defaultdict(set)
    for mid, lang, _ in eligible_names:
        if eligible_entity(mid):
            eligible_groups[lang].add(molecules[mid]['group_id'])
    potential = defaultdict(dict)
    for r in evidence:
        mid, lang = r['molecule_id'], r['language']
        if not mid or r['status'] == 'conflict':
            continue
        if r['status'] == 'review' and r['method'] != 'Wikidata_ID_claim':
            continue
        if not r['value'].strip() or lang not in {'en', 'ru', 'zh_simplified', 'zh_traditional', 'zh_undetermined'}:
            continue
        k = label_key(r['value'], lang, mid)
        potential[lang][k] = r
    by_language = []
    projected_zh_groups = set()
    for lang in ('en', 'ja', 'ru', 'zh_simplified', 'zh_traditional', 'zh_undetermined'):
        pool = potential[lang]
        ceiling = {k: v for k, v in pool.items() if k not in eligible_names and eligible_entity(k[0])}
        aggregate_lang = 'zh' if lang.startswith('zh_') else lang
        groups = {r['group_id'] for r in ceiling.values()}
        additional_groups = groups - eligible_groups[aggregate_lang]
        if aggregate_lang == 'zh':
            projected_zh_groups.update(additional_groups)
        by_language.append({'language': lang, 'anchored_name_candidates': len(pool),
                            'anchored_entities': len({k[0] for k in pool}),
                            'novel_to_E22': sum(k not in existing_names for k in pool),
                            'verified_train_review_ceiling': len(ceiling),
                            'train_review_entities': len({k[0] for k in ceiling}),
                            'additional_independent_language_groups_ceiling': len(additional_groups),
                            'committed_new_ml_names': 0, 'committed_new_groups': 0})

    source_summary = []
    for file in FILES:
        records = [r for r in evidence if r['source_file'] == file]
        for lang in sorted({r['language'] for r in records}):
            subset = [r for r in records if r['language'] == lang]
            ids = {r['molecule_id'] for r in subset if r['molecule_id']}
            source_summary.append({'source_file': file, 'language': lang,
                                   'evidence_rows': len(subset), 'distinct_normalized_labels': len({norm(r['value']) for r in subset}),
                                   'anchored_rows': sum(r['status'] in {'structural_anchor', 'provider_id_anchor'} for r in subset),
                                   'possible_E22_entities': len(ids), 'conflicts': sum(r['status'] == 'conflict' for r in subset),
                                   'lexical_overlap_rows': sum(bool(r['text_overlap_ids']) for r in subset)})
    write_table(output / 'source_language_summary.csv', source_summary)
    write_table(output / 'language_potential.csv', by_language)
    write_table(output / 'manifest_verified.csv', list(verified.values()))
    summary = {
        'seed': SEED, 'manifest_rows': len(manifest), 'manifest_status': Counter(r['status'] for r in manifest),
        'manifest_sha256': sha(manifest_path), 'files': stats,
        'e22_input_hashes_before_and_after': input_hashes, 'evidence_status': Counter(r['status'] for r in evidence),
        'conflict_reasons': Counter(reason for r in evidence for reason in r['conflict_reasons']),
        'e22_eligible_names': Counter(r['language'] for r in names.values() if r['supervision_eligible']),
        'e22_verified_train_groups_by_language': {k: len(v) for k, v in eligible_groups.items()},
        'hard_negative_candidates': len(hard), 'hard_both_verified_train_distinct_groups': sum(
            r['both_verified_train'] and not r['same_group'] for r in hard),
        'manual_review_rows': len(review), 'manual_review_strata': len(strata),
        'zh_additional_independent_language_groups_union_ceiling': len(projected_zh_groups),
        'ru_overlap': {'pairs': len(ru_rows), 'unique_ru_names': len({r['ru_name_id'] for r in ru_rows}),
                       'entities': len({r['molecule_id'] for r in ru_rows}),
                       'text_hits': sum(bool(r['overlap_evidence_ids']) for r in ru_rows),
                       'entity_only_anchor_pairs': sum(bool(r['entity_only_evidence_ids']) for r in ru_rows),
                       'entity_only_anchored_entities': len({r['molecule_id'] for r in ru_rows if r['entity_only_evidence_ids']}),
                       'id_agreement_hits': sum(bool(r['id_agreement_evidence_ids']) for r in ru_rows),
                       'confirmed_local_labels': 0},
        'zh_overlap': {source: {'rows': len(rows), 'text_hits': sum(bool(r['overlap_evidence_ids']) for r in rows),
                                'id_agreement_hits': sum(bool(r['id_agreement_evidence_ids']) for r in rows)}
                       for source in sorted({r['existing_source'] for r in zh_rows})
                       for rows in [[r for r in zh_rows if r['existing_source'] == source]]},
    }
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inbox', type=Path, default=Path.home() / 'PharmaMatcher_DataInbox')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    main(args.inbox, args.output)
