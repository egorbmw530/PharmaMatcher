"""Pinned local ONNX mean-pooling encoder; separate atomic, resumable caches."""
import gc
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from .integrity import sha256_file
from .storage import ArtifactStore, atomic_json, digest_json


class MultilingualEncoder:
    """CPU-only public pretrained model. Never downloads or trains during inference."""
    def __init__(self,folder):
        self.folder=Path(folder)
        self.manifest=json.loads((self.folder/'encoder_manifest.json').read_text(encoding='utf-8'))
        for name,meta in self.manifest['files'].items():
            path=self.folder/('model.onnx' if name.endswith('.onnx') else name)
            if sha256_file(path)!=meta['sha256']:raise ValueError('Corrupt encoder file '+name)
        options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(self.folder/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        self.tokenizer=AutoTokenizer.from_pretrained(self.folder,local_files_only=True,trust_remote_code=False)
        self.input_names={x.name for x in self.session.get_inputs()}
        self.signature=digest_json(dict(manifest=self.manifest,ort=ort.__version__,code=sha256_file(__file__)))

    def encode(self,names,batch_size=32,reference=False):
        prefix=self.manifest['reference_prefix' if reference else 'query_prefix'];values=[]
        for start in range(0,len(names),batch_size):
            batch=self.tokenizer([prefix+n for n in names[start:start+batch_size]],padding=True,truncation=True,
                                 max_length=self.manifest['max_length'],return_tensors='np')
            feed={k:v.astype(np.int64) for k,v in batch.items() if k in self.input_names}
            if 'token_type_ids' in self.input_names and 'token_type_ids' not in feed:
                feed['token_type_ids']=np.zeros_like(feed['input_ids'])
            output=self.session.run(None,feed)[0]
            if output.ndim!=3:raise ValueError('Expected token-level hidden states')
            mask=batch['attention_mask'][...,None].astype(np.float32)
            pooled=(output*mask).sum(1)/mask.sum(1).clip(1)
            pooled=pooled/np.linalg.norm(pooled,axis=1,keepdims=True).clip(1e-12)
            if not np.isfinite(pooled).all():raise ValueError('Non-finite embeddings')
            values.append(pooled.astype(np.float32))
        return np.concatenate(values) if values else np.empty((0,384),np.float32)

    def close(self):
        self.session=None;self.tokenizer=None;gc.collect()


def cached_embeddings(encoder,names,cache_dir,reference=False,chunk_size=256):
    """Each completed chunk survives interruption; final mmap is atomically published."""
    fp=digest_json(dict(encoder=encoder.signature,names=names,reference=reference,seed=567))
    folder=Path(cache_dir)/fp;folder.mkdir(parents=True,exist_ok=True)
    meta_path=folder/'manifest.json';target=folder/'embeddings.npy'
    if meta_path.exists():
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        if sha256_file(target)!=meta['sha256']:raise ValueError('Corrupt multilingual cache')
        return np.load(target,mmap_mode='r'),meta
    store=ArtifactStore(folder/'chunks');start_time=time.perf_counter();encoded=0
    for start in range(0,len(names),chunk_size):
        chunk=names[start:start+chunk_size];key=f'chunk_{start:08}'
        chunk_fp=digest_json([fp,start,chunk])
        if not store.has(key):
            values=encoder.encode(chunk,reference=reference)
            store.save_arrays(key,chunk_fp,dict(embeddings=values));encoded+=len(chunk)
        if start%(chunk_size*10)==0:print(encoder.manifest['key'],'embeddings',start,'/',len(names),'seconds',round(time.perf_counter()-start_time,1),flush=True)
    pending=target.with_suffix('.pending.npy')
    matrix=np.lib.format.open_memmap(pending,mode='w+',dtype=np.float32,shape=(len(names),384))
    for start in range(0,len(names),chunk_size):
        key=f'chunk_{start:08}';chunk=names[start:start+chunk_size]
        matrix[start:start+len(chunk)]=store.load_arrays(key,digest_json([fp,start,chunk]))['embeddings']
    matrix.flush();del matrix;pending.replace(target)
    meta=dict(fingerprint=fp,encoder=encoder.manifest,rows=len(names),dimension=384,dtype='float32',
        names_sha256=digest_json(names),sha256=sha256_file(target),new_encoded_this_run=encoded,
        seconds=time.perf_counter()-start_time,reference=reference,seed=567)
    atomic_json(meta_path,meta)
    return np.load(target,mmap_mode='r'),meta
