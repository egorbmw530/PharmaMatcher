"""Кеш PCA/TF-IDF и тензоров. Все обучаемые преобразования fit только на Train."""
from pathlib import Path
import json

import joblib
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset

from .integrity import SEED, sha256_file
from .storage import ArtifactStore, digest_json
from .resources import ensure_memory


def unit(x):
    x=np.asarray(x,dtype=np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def prepare_indexes(frames,emb,pca_dim,cache_dir,input_fingerprint,out):
    signature=digest_json(dict(input=input_fingerprint,pca_dim=pca_dim,seed=SEED,
                               code=sha256_file(__file__),version='unit-pca-char24-trainfit-v1'))
    store=ArtifactStore(Path(cache_dir)/'preprocessing'/signature)
    if store.has('fitted'):
        fitted=store.load_joblib('fitted',signature)
        pca,vectorizer=fitted['pca'],fitted['tfidf']
        print('PCA/TF-IDF загружены из проверенного кеша',flush=True)
    else:
        train_rows=frames['train'].row.to_numpy()
        ensure_memory(max(512*1024**2,4*len(train_rows)*emb.shape[1]*4),'PCA fit')
        train_x=unit(emb[train_rows])
        pca=PCA(n_components=pca_dim,svd_solver='randomized',random_state=SEED).fit(train_x)
        vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(2,4),dtype=np.float32,lowercase=False).fit(frames['train'].name)
        store.save_joblib('fitted',signature,dict(pca=pca,tfidf=vectorizer))
        del train_x
    for split,d in frames.items():
        if store.has(split):
            a=store.load_arrays(split,signature)
            if a['dense'].shape!=(len(d),pca_dim) or not np.isfinite(a['dense']).all():
                raise ValueError('Повреждён dense index')
            mat=sparse.csr_matrix((a['data'],a['indices'],a['indptr']),shape=tuple(a['shape']))
            if mat.shape!=(len(d),len(vectorizer.vocabulary_)) or not np.isfinite(mat.data).all():
                raise ValueError('Повреждён sparse index')
            d.attrs['dense'],d.attrs['sparse']=a['dense'],mat
        else:
            d.attrs['dense']=unit(pca.transform(unit(emb[d.row.to_numpy()])))
            mat=vectorizer.transform(d.name).tocsr()
            d.attrs['sparse']=mat
            store.save_arrays(split,signature,dict(dense=d.attrs['dense'],data=mat.data,indices=mat.indices,indptr=mat.indptr,shape=np.array(mat.shape)))
    joblib.dump(pca,Path(out)/'pca.joblib')
    joblib.dump(vectorizer,Path(out)/'tfidf.joblib')
    return pca,vectorizer,signature


def encode_names(names,vocab,max_len):
    result=np.zeros((len(names),max_len),np.int64)
    for i,name in enumerate(names):
        ids=[vocab.get(c,1) for c in name[:max_len]]
        result[i,:len(ids)]=ids
    return result


class RankingDataset(Dataset):
    def __init__(self,frame,a,scaler,vocab,max_len):
        self.q=torch.from_numpy(a['q'])
        self.c=torch.from_numpy(np.maximum(a['c'],0))
        self.y=torch.from_numpy(a['y'])
        self.mask=torch.from_numpy(a['mask'])
        self.valid=torch.from_numpy(a['valid'])
        self.tokens=torch.from_numpy(encode_names(frame.name.tolist(),vocab,max_len))
        self.dense=torch.from_numpy(frame.attrs['dense'])
        self.x=torch.from_numpy(scaler.transform(a['x'].reshape(-1,a['x'].shape[-1])).reshape(a['x'].shape).astype(np.float32))

    def __len__(self):
        return len(self.q)

    def batch(self,indices):
        indices=torch.as_tensor(indices,dtype=torch.long)
        q,c=self.q[indices],self.c[indices]
        valid=self.valid[indices]
        return (self.tokens[q],self.tokens[c]*valid[:,:,None],self.dense[q],self.dense[c]*valid[:,:,None],
                self.x[indices],self.y[indices],self.mask[indices],valid)

    def __getitem__(self,i):
        return tuple(a[0] for a in self.batch([i]))


def prepare_datasets(frames,sets,max_len,out):
    # Создаётся один раз за запуск, повторные epochs/evaluations не кодируют имена заново.
    alphabet=sorted(set(''.join(frames['train'].name)))
    vocab={c:i+2 for i,c in enumerate(alphabet)}
    scaler=StandardScaler().fit(sets['train']['x'][sets['train']['valid']])
    joblib.dump(scaler,Path(out)/'feature_scaler.joblib')
    (Path(out)/'vocab.json').write_text(json.dumps(vocab,ensure_ascii=False),encoding='utf-8')
    datasets={split:RankingDataset(frames[split],a,scaler,vocab,max_len) for split,a in sets.items()}
    return vocab,scaler,datasets
