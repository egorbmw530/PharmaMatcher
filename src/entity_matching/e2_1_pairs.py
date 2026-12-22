"""Bounded incremental pair construction; no model, network or fitted vocabulary."""
from collections import Counter, defaultdict
from itertools import combinations, product

from .e2_dataset import LANGUAGES, TRAIN_SPLITS, pair_row, safe_negative


def pair_key(row):
    return tuple(sorted((row['left_name_id'], row['right_name_id'])))


def pair_valid(row, registry, left, right):
    a = registry.names.get(row['left_name_id'])
    b = registry.names.get(row['right_name_id'])
    if not a or not b:
        return False
    if (a['language'], b['language']) != (left, right):
        return False
    if not a['supervision_eligible'] or not b['supervision_eligible']:
        return False
    if a['split'] != b['split'] or a['split'] not in TRAIN_SPLITS:
        return False
    if a['normalized_name'] == b['normalized_name']:
        return False
    if row['label'] == 1:
        return a['molecule_id'] == b['molecule_id']
    return safe_negative(registry.entities[a['molecule_id']], registry.entities[b['molecule_id']])


def refresh_pair(row, registry):
    a, b = (registry.names[row[k]] for k in ('left_name_id', 'right_name_id'))
    return pair_row(a, b, row['label'], row['evidence_policy'], row.get('lexical_similarity', 0))


def incremental_positives(registry, left, right, retained):
    """Keep valid old pairs, then fill each identity's remaining fixed quota."""
    seen = set()
    counts = Counter()
    for row in retained:
        key = pair_key(row)
        if key in seen:
            continue
        seen.add(key)
        counts[row['left_molecule_id']] += 1
        yield row
    by_mid = defaultdict(lambda: defaultdict(list))
    for n in registry.names.values():
        if n['supervision_eligible']:
            by_mid[n['molecule_id']][n['language']].append(n)
    cap = registry.config['positive_cap_per_entity_direction']
    for mid, langs in sorted(by_mid.items()):
        if counts[mid] >= cap:
            continue
        a = sorted(langs[left], key=lambda n: n['name_id'])
        b = sorted(langs[right], key=lambda n: n['name_id'])
        for x, y in (combinations(a, 2) if left == right else product(a, b)):
            if x['normalized_name'] == y['normalized_name']:
                continue
            row = pair_row(x, y, 1, 'same_full_identity_source_reference', 0)
            key = pair_key(row)
            if key in seen:
                continue
            seen.add(key)
            counts[mid] += 1
            yield row
            if counts[mid] >= cap:
                break


def reference_only_ru_pairs(registry):
    """CAS-supported RU names only; rights pending, excluded from every ML split."""
    tiers = {'official_RU_header_CAS_exact_KGG_reference',
             'official_RU_chemical_definition_same_header_CAS',
             'GRLS_RU_name_plus_prior_monograph_CAS_reference'}
    by_mid = defaultdict(lambda: defaultdict(list))
    for n in registry.names.values():
        if n['known_conflicts']:
            continue
        if n['language'] == 'ru' and tiers.intersection(n['confirmation_levels']):
            by_mid[n['molecule_id']]['ru'].append(n)
        elif n['language'] == 'en' and registry.entities[n['molecule_id']]['full_inchikey']:
            # A reference alias must have primary/reference attestation, even
            # if its historical split excludes it from training.
            if any(t in n['confirmation_levels'] for t in (
                'reference_alias', 'exact_dictionary_preferred_name_full_structure',
                'JST_D_number_parallel_names_exact_reference_binding')):
                by_mid[n['molecule_id']]['en'].append(n)
    for mid, langs in sorted(by_mid.items()):
        for left, right in [('ru', 'ru'), ('en', 'ru')]:
            a = sorted(langs[left], key=lambda n: n['name_id'])
            b = sorted(langs[right], key=lambda n: n['name_id'])
            count = 0
            for x, y in (combinations(a, 2) if left == right else product(a, b)):
                if x['normalized_name'] == y['normalized_name']:
                    continue
                row = pair_row(x, y, 1, 'primary_RU_header_CAS_unique_reference_identity', 0)
                row.update(direction=left+'_'+right, split='ReferenceAuditOnly',
                           training_eligible=False, rights_status='commercial_reuse_pending',
                           original_identity_split=x['split'])
                yield row
                count += 1
                if count >= registry.config['positive_cap_per_entity_direction']:
                    break
