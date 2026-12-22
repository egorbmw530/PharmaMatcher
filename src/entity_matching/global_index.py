"""Полный локальный очищенный ChEMBL-справочник; только transform, без fit."""
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from .integrity import normalize_name,sha256_file,load_embedding_cache
from .preparation import unit
from .sapbert_local import LocalSapBERT,EmbeddingBank
from .storage import ArtifactStore,digest_json,atomic_json


def build_global_index(root,artifact_dir,cache_dir,snapshot_path=None):
    root,artifact_dir,cache_dir=Path(root),Path(artifact_dir),Path(cache_dir)
    manifest=json.loads((artifact_dir/'manifest.json').read_text(encoding='utf-8'))
    for name in ('pca.joblib','tfidf.joblib','feature_scaler.joblib','features_best.pt','config.json'):
        if sha256_file(artifact_dir/name)!=manifest['artifacts'][name]:raise ValueError('Повреждён B artifact '+name)
    frame=pd.read_csv(root/'data/processed/aliases_clean.csv',dtype=str,keep_default_na=False)
    frame=frame.rename(columns={'normalized_name':'name','molecule_id':'mol'}).sort_values(['name','mol']).reset_index(drop=True)
    if frame.name.duplicated().any():raise ValueError('Неоднозначный очищенный справочник')
    encoder=LocalSapBERT(snapshot_path)
    names,emb,metadata=load_embedding_cache(root,{})
    bank=EmbeddingBank(names,emb,encoder,cache_dir/'new_name_embeddings')
    pca=joblib.load(artifact_dir/'pca.joblib');vectorizer=joblib.load(artifact_dir/'tfidf.joblib')
    fp=digest_json(dict(aliases=sha256_file(root/'data/processed/aliases_clean.csv'),
                       embeddings=sha256_file(root/'data/embeddings/sapbert_embeddings.npy'),encoder=encoder.signature,
                       pca=sha256_file(artifact_dir/'pca.joblib'),tfidf=sha256_file(artifact_dir/'tfidf.joblib'),
                       code=sha256_file(__file__)))
    folder=cache_dir/'global'/fp;folder.mkdir(parents=True,exist_ok=True)
    matrix_path=folder/'sapbert768.npy';meta_path=folder/'matrix.json'
    if meta_path.exists():
        meta=json.loads(meta_path.read_text())
        if meta['fingerprint']!=fp or sha256_file(matrix_path)!=meta['sha256']:raise ValueError('Повреждён глобальный index')
    else:
        missing=sorted(set(frame.name)-bank.mapping.keys())
        print('Глобальный справочник:',len(frame),'имён;',len(missing),'без сохранённого embedding',flush=True)
        if missing:bank.get(missing)
        tmp=matrix_path.with_suffix('.pending.npy')
        target=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(frame),768))
        for start in range(0,len(frame),512):target[start:start+512]=bank.get(frame.name.iloc[start:start+512].tolist())
        target.flush();del target;tmp.replace(matrix_path)
        atomic_json(meta_path,dict(fingerprint=fp,sha256=sha256_file(matrix_path),shape=[len(frame),768],
                                  source_existing_rows=len(frame)-len(missing),new_rows=len(missing),revision=metadata['revision']))
    raw=np.load(matrix_path,mmap_mode='r')
    if raw.shape!=(len(frame),768):raise ValueError('Некорректная форма глобального index')
    for start in range(0,len(raw),1024):
        if not np.isfinite(raw[start:start+1024]).all() or not np.allclose(np.linalg.norm(raw[start:start+1024],axis=1),1.,atol=1e-3):
            raise ValueError('Некорректные глобальные векторы')
    store=ArtifactStore(folder)
    if store.has('transformed'):
        a=store.load_arrays('transformed',fp)
        dense=a['dense'];tf=sparse.csr_matrix((a['data'],a['indices'],a['indptr']),shape=tuple(a['shape']))
    else:
        dense=np.concatenate([unit(pca.transform(unit(raw[s:s+512]))) for s in range(0,len(raw),512)])
        tf=vectorizer.transform(frame.name).tocsr()
        store.save_arrays('transformed',fp,dict(dense=dense,data=tf.data,indices=tf.indices,indptr=tf.indptr,shape=np.array(tf.shape)))
    encoder.close()
    frame['normalized']=frame.name
    result=dict(frame=frame,raw=raw,dense=dense,sparse=tf,pca=pca,vectorizer=vectorizer,bank=bank,
                fingerprint=fp,folder=folder,source_embedding_metadata=metadata)
    atomic_json(folder/'registry_manifest.json',dict(fingerprint=fp,names=len(frame),molecules=int(frame.mol.nunique()),
                names_sha256=digest_json(frame.name.tolist()),encoder_manifest=encoder.manifest,
                existing_cache_rows=len(names),new_vectors_encoded_this_session=bank.new_encoded,revision=metadata['revision']))
    return result
