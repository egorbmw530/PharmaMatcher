"""Resume one direction at a time; preserve E2 and validate all emitted pairs."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key, '2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.entity_matching.e2_dataset import (DIRECTIONS, LANGUAGES, read_json,
    read_jsonl, write_jsonl, negative_pairs, write_csv)
from src.entity_matching.e2_1_pairs import (pair_key, pair_valid, refresh_pair,
    incremental_positives, reference_only_ru_pairs)
from src.entity_matching.integrity import sha256_file
from src.entity_matching.storage import atomic_json, digest_json


def main():
    cfg = read_json(ROOT/'configs/multilingual_e2_2.json')
    out, base, report = (ROOT/cfg[k] for k in ('output', 'base_dataset', 'report'))
    processed = out/'processed'
    pair_dir = processed/'pairs'
    pair_dir.mkdir(exist_ok=True)
    names = {r['name_id']: r for r in read_jsonl(processed/'names.jsonl')}
    entities = {r['molecule_id']: r for r in read_jsonl(processed/'molecules.jsonl')}
    base_names = {r['name_id']: r for r in read_jsonl(base/'processed/names.jsonl')}
    base_entities = {r['molecule_id']: r for r in read_jsonl(base/'processed/molecules.jsonl')}
    old_eligible = {k for k, n in base_names.items() if n['supervision_eligible']}
    newly_eligible = {k for k, n in names.items() if n['supervision_eligible']} - old_eligible
    registry = SimpleNamespace(names=names, entities=entities, config=cfg)
    signature = digest_json([sha256_file(out/'registry_manifest.json'),
        sha256_file(Path(__file__)), sha256_file(ROOT/'src/entity_matching/e2_1_pairs.py')])
    stats = []
    for left, right in DIRECTIONS:
        direction = left+'_'+right
        checkpoint = out/'cache'/('pairs_'+direction+'.json')
        if checkpoint.exists():
            prior = read_json(checkpoint)
            if prior['signature'] == signature and all(
                sha256_file(out/k) == v for k, v in prior['files'].items()):
                stats.append(prior['statistics'])
                print(direction, 'checkpoint', flush=True)
                continue
        summary = dict(direction=direction)
        used_names, groups, positive_groups, negative_groups = set(), set(), set(), set()
        verified_groups, old_verified_groups = set(), set()
        splits = Counter()
        for label, kind in [(1, 'positive'), (0, 'negative')]:
            original = list(read_jsonl(base/'processed/pairs'/(direction+'_'+kind+'.jsonl')))
            for p in original:
                for side in ['left', 'right']:
                    e=base_entities[p[side+'_molecule_id']]
                    if e['independent_group_verified']:old_verified_groups.add(e['group_id'])
            retained = [refresh_pair(p, registry) for p in original if pair_valid(p, registry, left, right)]
            seen = set()
            def rows():
                candidates = incremental_positives(registry, left, right, retained) if label else iter(retained)
                for p in candidates:
                    key = pair_key(p)
                    if key not in seen:
                        seen.add(key)
                        yield p
                if label == 0:
                    for p in negative_pairs(registry, left, right):
                        if not newly_eligible.intersection(pair_key(p)):
                            continue
                        key = pair_key(p)
                        if key not in seen:
                            seen.add(key)
                            yield p
            count = 0
            def checked_rows():
                nonlocal count
                for p in rows():
                    assert pair_valid(p, registry, left, right), p['pair_id']
                    count += 1
                    used_names.update((p['left_name_id'], p['right_name_id']))
                    g = {p['left_group_id'], p['right_group_id']}
                    groups.update(g)
                    for side in ['left', 'right']:
                        e=entities[p[side+'_molecule_id']]
                        if e['independent_group_verified']:verified_groups.add(e['group_id'])
                    (positive_groups if label else negative_groups).update(g)
                    splits[p['split']+'_'+kind] += 1
                    yield p
            path = pair_dir/(direction+'_'+kind+'.jsonl')
            write_jsonl(path, checked_rows())
            summary.update({kind+'_before': len(original), kind+'_retained': len(retained),
                kind+'_removed': len(original)-len(retained), kind+'_pairs': count,
                kind+'_added': count-len(retained), kind+'_delta': count-len(original)})
        summary.update(unique_name_records=len(used_names), all_source_groups=len(groups),
                       independent_groups=len(verified_groups),before_independent_groups=len(old_verified_groups),
                       independent_group_delta=len(verified_groups)-len(old_verified_groups),
                       positive_groups=len(positive_groups), negative_groups=len(negative_groups),
                       **dict(splits))
        files = {p.relative_to(out).as_posix(): sha256_file(p) for p in pair_dir.glob(direction+'_*.jsonl')}
        atomic_json(checkpoint, dict(signature=signature, files=files, statistics=summary))
        (report/('status_04_'+direction+'.md')).write_text(
            '# Пары '+direction+' сохранены — 01.12.2026\n\n'+
            'Проверены identity, global split, права и отрицательные пары; модели не вызывались.\n\n'+
            '```json\n'+json.dumps(summary, ensure_ascii=False, indent=2)+'\n```\n', encoding='utf-8')
        stats.append(summary)
        print(direction, summary['positive_pairs'], summary['negative_pairs'], flush=True)
    write_jsonl(processed/'RU_reference_only_positive_pairs.jsonl', reference_only_ru_pairs(registry))
    conditional = Counter(r['direction'] for r in read_jsonl(processed/'RU_reference_only_positive_pairs.jsonl'))
    atomic_json(out/'pair_summary.json', dict(directions=stats, conditional_RU_positive=dict(conditional),
        conditional_RU_in_training=False, model_calls=0, test_evaluations=0))
    write_csv(processed/'direction_statistics.csv', stats, sorted(set().union(*(s.keys() for s in stats))))
    language_stats = []
    for lang in LANGUAGES:
        before = [n for n in base_names.values() if n['language'] == lang]
        after = [n for n in names.values() if n['language'] == lang]
        eligible_before = [n for n in before if n['supervision_eligible']]
        eligible = [n for n in after if n['supervision_eligible']]
        old_groups = {n['group_id'] for n in eligible_before}
        new_groups = {n['group_id'] for n in eligible}
        old_verified={n['group_id'] for n in eligible_before if base_entities[n['molecule_id']]['independent_group_verified']}
        new_verified={n['group_id'] for n in eligible if entities[n['molecule_id']]['independent_group_verified']}
        row = dict(language=lang, before_name_records=len(before), after_name_records=len(after),
            added_name_records=len(after)-len(before),
            before_distinct_strings=len({n['normalized_name'] for n in before}),
            after_distinct_strings=len({n['normalized_name'] for n in after}),
            before_eligible_names=len(eligible_before), after_eligible_names=len(eligible),
            eligible_name_delta=len(eligible)-len(eligible_before),
            eligible_names_added=len({n['name_id'] for n in eligible}-old_eligible),
            eligible_names_removed=len({n['name_id'] for n in eligible_before}-{n['name_id'] for n in eligible}),
            before_eligible_groups=len(old_groups), after_eligible_groups=len(new_groups),
            eligible_group_delta=len(new_groups)-len(old_groups),
            before_verified_eligible_groups=len(old_verified),after_verified_eligible_groups=len(new_verified),
            verified_eligible_group_delta=len(new_verified)-len(old_verified),
            chinese_forms=dict(Counter(n['chinese_script'] for n in eligible)) if lang=='zh' else {},
            split_counts=dict(Counter(n['split'] for n in eligible)))
        language_stats.append(row)
    atomic_json(out/'language_summary.json', language_stats)
    write_csv(processed/'language_statistics.csv', language_stats, list(language_stats[0]))
    atomic_json(out/'pair_manifest.json', dict(signature=signature,
        registry_manifest_sha256=sha256_file(out/'registry_manifest.json'),
        files={p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(pair_dir.glob('*.jsonl'))},
        conditional_RU_sha256=sha256_file(processed/'RU_reference_only_positive_pairs.jsonl')))
    (report/'status_04_pairs.md').write_text(
        '# Все десять направлений сохранены — 01.12.2026\n\n'+
        'Фактические числа: pair_summary.json, language_summary.json. RU reference-only: '+
        json.dumps(dict(conditional), ensure_ascii=False)+'. В ML эти пары не включены.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
