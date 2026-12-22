"""Проверки входов без сети и без пересчёта эмбеддингов."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 567
SAP_REVISION = '090663c3ae57bf35ffe4d0d468a2a88d03051a4d'


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def normalize_name(name):
    """Тот же алгоритм, что в 01; пустое имя представлено пустой строкой."""
    name = unicodedata.normalize('NFKC', name).casefold()
    name = re.sub(r'[‐‑‒–—−]', '-', name)
    name = re.sub(r'\s+', ' ', name).strip()
    if re.fullmatch(r'[a-z]{1,10}[\s-]*\d+[a-z]?', name):
        name = re.sub(r'[\s-]+', '', name)
    return name


def load_frames(root):
    root = Path(root)
    split_table = pd.read_csv(root/'data/training/siamese_splits.csv', dtype=str, keep_default_na=False)
    split_table['split'] = split_table['split'].replace({'validation': 'val'})
    if split_table.molecule_id.duplicated().any() or split_table.groupby('group_id').split.nunique().max() != 1:
        raise ValueError('Повреждён исходный group-aware split')
    reference = split_table.set_index('molecule_id')
    frames = {}
    summary = {}
    for split in ('train', 'val', 'test'):
        pairs = pd.read_csv(root/f'data/training/siamese_{split}.csv', dtype=str, keep_default_na=False)
        required = {'name_1', 'name_2', 'molecule_id_1', 'molecule_id_2', 'group_id_1', 'group_id_2', 'label', 'pair_type'}
        if not required <= set(pairs) or not pairs[list(required)].ne('').all().all():
            raise ValueError(f'{split}: неполная схема/пустые поля')
        pos = pairs.label.eq('1')
        if not pairs.label.isin(['0', '1']).all():
            raise ValueError('Неизвестная метка пары')
        if not pairs.loc[pos, 'molecule_id_1'].eq(pairs.loc[pos, 'molecule_id_2']).all():
            raise ValueError('Positive с разными ID')
        if pairs.loc[~pos, 'group_id_1'].eq(pairs.loc[~pos, 'group_id_2']).any():
            raise ValueError('Negative внутри связанной группы')
        keys = [tuple(sorted(p)) for p in zip(pairs.name_1, pairs.name_2)]
        if len(set(keys)) != len(keys) or pairs.name_1.eq(pairs.name_2).any():
            raise ValueError(f'{split}: дубли/самопары')
        parts = [pairs[[f'name_{i}', f'molecule_id_{i}', f'group_id_{i}']].set_axis(['name', 'mol', 'group'], axis=1) for i in (1, 2)]
        d = pd.concat(parts).drop_duplicates().sort_values(['name', 'mol']).reset_index(drop=True)
        d['normalized'] = d.name.map(normalize_name)
        if d.groupby('normalized').mol.nunique().max() != 1 or d.groupby('mol').group.nunique().max() != 1:
            raise ValueError(f'{split}: неоднозначное имя/группа')
        if not d.mol.map(reference.split).eq(split).all() or not d.mol.map(reference.group_id).eq(d.group).all():
            raise ValueError(f'{split}: расхождение с siamese_splits.csv')
        frames[split] = d
        summary[split] = dict(pairs=len(pairs), positives=int(pos.sum()), names=len(d), molecules=d.mol.nunique(), groups=d.group.nunique())
    for i, a in enumerate(frames):
        for b in list(frames)[i+1:]:
            for col in ('normalized', 'mol', 'group'):
                if set(frames[a][col]) & set(frames[b][col]):
                    raise ValueError(f'Утечка {col}: {a}/{b}')
    return frames, summary


def check_matrix(path, count, dimension=768):
    x = np.load(path, mmap_mode='r', allow_pickle=False)
    if x.shape != (count, dimension) or x.dtype != np.float32:
        raise ValueError(f'Несовместимая матрица: {path}, {x.shape}, {x.dtype}')
    low, high = float('inf'), 0.
    for start in range(0, len(x), 1024):
        block = x[start:start+1024]
        if not np.isfinite(block).all():
            raise ValueError(f'Неконечный кеш: {path}')
        norms = np.linalg.norm(block, axis=1)
        low, high = min(low, float(norms.min())), max(high, float(norms.max()))
        if not np.allclose(norms, 1., atol=1e-3):
            raise ValueError(f'Не L2-кеш: {path}')
    return x, dict(shape=list(x.shape), dtype=str(x.dtype), norm_min=low, norm_max=high)


def load_embedding_cache(root, frames):
    folder = Path(root)/'data/embeddings'
    names = json.loads((folder/'unique_names.json').read_text(encoding='utf-8'))
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
        raise ValueError('Некорректный unique_names.json')
    metadata = json.loads((folder/'sapbert_checkpoint.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256(json.dumps(names, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    expected = dict(model_name='cambridgeltl/SapBERT-from-PubMedBERT-fulltext', names_sha256=digest,
                    count=len(names), dimension=768, pooling='cls', normalization='L2', max_length=64,
                    revision=SAP_REVISION, completed=len(names))
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError('SapBERT: метаданные/порядок/ревизия несовместимы')
    x, stats = check_matrix(folder/'sapbert_embeddings.npy', len(names))
    mapping = {n: i for i, n in enumerate(names)}
    for split, d in frames.items():
        missing = set(d.name) - mapping.keys()
        if missing:
            raise ValueError(f'{split}: отсутствуют эмбеддинги {len(missing)} имён')
        d['row'] = d.name.map(mapping).astype(int)
    return names, x, {**stats, **metadata}
