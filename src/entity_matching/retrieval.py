"""Top-K различных сущностей и RRF; разметка вызывается отдельно от retrieval."""
import hashlib
import json
from pathlib import Path
import re
import time
import importlib.metadata

import numpy as np

from .integrity import SEED, normalize_name, sha256_file
from .storage import ArtifactStore, atomic_json

FEATURE_NAMES = ['sap_cos','tfidf_cos','edit','ratio','length_ratio','prefix','suffix',
                 'bigram_jaccard','trigram_jaccard','digit_equal','both_digits','substring']

try:
    from rapidfuzz import fuzz, distance
    FEATURE_BACKEND = 'rapidfuzz'
except ImportError:
    FEATURE_BACKEND = 'python_exact'


def edit_similarity(a, b, substitution=1):
    """Точная DP: Levenshtein либо Indel (substitution=2), O(min(n,m)) памяти."""
    if len(a) < len(b):
        a,b = b,a
    row = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        new = [i]
        for j, cb in enumerate(b, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+(0 if ca==cb else substitution)))
        row = new
    denom = max(len(a), len(b)) if substitution==1 else len(a)+len(b)
    return 1.-row[-1]/denom if denom else 1.


def grams(s,n):
    return set(s[i:i+n] for i in range(max(0,len(s)-n+1)))


def jac(a,b):
    return len(a&b)/max(1,len(a|b))


def prefix(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))/max(1,len(a),len(b))


def lexical_stats(name):
    return re.findall(r'\d+',name),grams(name,2),grams(name,3)


def features(a,b,ds,ts,a_stats=None,b_stats=None):
    da,ga2,ga3 = lexical_stats(a) if a_stats is None else a_stats
    db,gb2,gb3 = lexical_stats(b) if b_stats is None else b_stats
    edit = distance.Levenshtein.normalized_similarity(a,b) if FEATURE_BACKEND=='rapidfuzz' else edit_similarity(a,b)
    ratio = fuzz.ratio(a,b)/100 if FEATURE_BACKEND=='rapidfuzz' else edit_similarity(a,b,2)
    return [ds,ts,edit,ratio,min(len(a),len(b))/max(1,len(a),len(b)),prefix(a,b),prefix(a[::-1],b[::-1]),
            jac(ga2,gb2),jac(ga3,gb3),float(bool(da) and da==db),
            float(bool(da) and bool(db)),float(bool(a and b) and (a in b or b in a))]


def ranks(scores):
    order = np.argsort(-scores,kind='stable')
    r = np.empty(len(order),np.int32)
    r[order] = np.arange(1,len(order)+1)
    return r


class PreparedIndex:
    """Нормализация/лексические характеристики вычисляются один раз на индекс."""
    def __init__(self,names,mol_codes):
        self.names=names
        self.mol_codes=mol_codes
        self.m=int(np.max(mol_codes))+1
        self.normalized={}
        for i,n in enumerate(names):
            self.normalized.setdefault(normalize_name(n),[]).append(i)
        self.lexical=[lexical_stats(n) for n in names]


def retrieve_candidates(query_name, names, mol_codes, ds, ts, k,prepared=None):
    """Не принимает истинный ID запроса или его группу. -1 означает padding.

    Сначала K сущностей каждого канала, потом union/RRF, максимум K на выходе.
    Результаты ветвей возвращаются для отдельной оценки retrieval.
    """
    ds,ts = ds.copy(),ts.copy()
    normalized_query=normalize_name(query_name)
    if prepared is None:
        hidden=np.array([normalize_name(n)==normalized_query for n in names])
    else:
        hidden=np.zeros(len(names),dtype=bool)
        hidden[prepared.normalized.get(normalized_query,[])]=True
    ds[hidden] = ts[hidden] = -np.inf
    m = prepared.m if prepared is not None else int(np.max(mol_codes))+1
    dm,tm = np.full(m,-np.inf),np.full(m,-np.inf)
    np.maximum.at(dm,mol_codes,ds)
    np.maximum.at(tm,mol_codes,ts)
    bd = np.argsort(-dm,kind='stable')
    bt = np.argsort(-tm,kind='stable')
    rd,rt=np.empty(m,np.int32),np.empty(m,np.int32)
    rd[bd]=np.arange(1,m+1); rt[bt]=np.arange(1,m+1)
    bd,bt = bd[np.isfinite(dm[bd])][:k],bt[np.isfinite(tm[bt])][:k]
    fusion = np.zeros(m)
    fusion[bd] += 1/(60+rd[bd])
    fusion[bt] += 1/(60+rt[bt])
    chosen = np.argsort(-fusion,kind='stable')
    chosen = chosen[fusion[chosen]>0][:k]
    ar = 1/(60+ranks(ds))+1/(60+ranks(ts))
    ar[hidden] = -np.inf
    best = np.full(m,-np.inf)
    np.maximum.at(best,mol_codes,ar)
    ix = np.full(m,len(names),np.int64)
    valid = np.isfinite(ar) & (ar==best[mol_codes])
    np.minimum.at(ix,mol_codes[valid],np.flatnonzero(valid))
    cs = np.full(k,-1,np.int64)
    cs[:len(chosen)] = ix[chosen]
    assert np.all(cs[:len(chosen)]<len(names))
    assert not hidden[cs[cs>=0]].any()
    return cs,(bd,bt,chosen),ds,ts


def fingerprint(d, split, k, limit):
    h = hashlib.sha256()
    h.update(d[['name','mol','group','row']].to_csv(index=False).encode())
    h.update(np.ascontiguousarray(d.attrs['dense']).tobytes())
    sparse = d.attrs['sparse'].tocsr()
    for a in (sparse.data,sparse.indices,sparse.indptr):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(str(sparse.shape).encode())
    h.update(sha256_file(__file__).encode())
    h.update(sha256_file(Path(__file__).with_name('integrity.py')).encode())
    versions={name:importlib.metadata.version(name) for name in ('numpy','pandas','scipy','scikit-learn')}
    if FEATURE_BACKEND=='rapidfuzz': versions['rapidfuzz']=importlib.metadata.version('rapidfuzz')
    h.update(json.dumps([split,SEED,k,limit,FEATURE_NAMES,FEATURE_BACKEND,versions,'topk_union_v3']).encode())
    return h.hexdigest()


def validate_candidates(a,d,k):
    n = len(a['q'])
    if a['c'].shape!=(n,k) or a['x'].shape!=(n,k,len(FEATURE_NAMES)) or a['y'].shape!=(n,):
        raise ValueError('Несовместимые формы кандидатного кеша')
    if a['valid'].shape!=(n,k) or a['mask'].shape!=(n,k) or a['base'].shape!=(n,3):
        raise ValueError('Несовместимые маски кандидатного кеша')
    if not np.isfinite(a['x']).all() or not ((a['y']>=0)&(a['y']<=k)).all():
        raise ValueError('Неконечные признаки/повреждённые метки')
    if not ((a['q']>=0)&(a['q']<len(d))).all() or not ((a['c']>=-1)&(a['c']<len(d))).all():
        raise ValueError('Индекс кандидата вне диапазона')
    if not np.array_equal(a['valid'],a['c']>=0):
        raise ValueError('Некорректная маска padding')
    for i,q in enumerate(a['q']):
        cs = a['c'][i,a['valid'][i]]
        if len(set(d.mol.iloc[cs]))!=len(cs) or d.normalized.iloc[cs].eq(d.normalized.iloc[q]).any():
            raise ValueError('Повтор сущности/скрытый запрос в кандидатах')
        truth = np.flatnonzero(d.mol.iloc[cs].to_numpy()==d.mol.iloc[q])
        expected = int(truth[0]) if len(truth) else k
        if a['y'][i]!=expected:
            raise ValueError('Неверная метка кеша')
        mask = a['valid'][i].copy()
        mask[a['valid'][i]] = (d.group.iloc[cs].to_numpy()!=d.group.iloc[q]) | (d.mol.iloc[cs].to_numpy()==d.mol.iloc[q])
        if not np.array_equal(mask,a['mask'][i]):
            raise ValueError('Неверная related-ID маска')


def build_candidates(split,d,out,k,limit,chunk_size=128):
    import pandas as pd
    digest = fingerprint(d,split,k,limit)
    store=ArtifactStore(out)
    name=f'candidates_{split}_{digest[:20]}'
    if store.has(name):
        result=store.load_arrays(name,digest)
        validate_candidates(result,d,k)
        print(split,'кандидаты загружены из кеша',len(result['q']),flush=True)
        return result
    names = d.name.to_numpy()
    groups = d.group.to_numpy()
    mol_codes,_ = pd.factorize(d.mol,sort=True)
    distinct = d.groupby('mol').normalized.nunique()
    eligible = np.flatnonzero(d.mol.map(distinct).to_numpy()>=2)
    if not len(eligible):
        raise ValueError('Нет hidden-alias запросов')
    queries = np.random.default_rng(SEED).choice(eligible,min(limit,len(eligible)),replace=False)
    prepared=PreparedIndex(names,mol_codes)
    chunks=[]
    cached_chunks=0
    sparse_transpose=d.attrs['sparse'].T.tocsc()
    start_all=time.perf_counter()
    # Матрица только одного запроса к индексу; никаких всех пар.
    for start_chunk in range(0,len(queries),chunk_size):
        chunk_name=name+f'_chunk_{start_chunk}'
        chunk_queries=queries[start_chunk:start_chunk+chunk_size]
        if store.has(chunk_name):
            chunk=store.load_arrays(chunk_name,digest)
            if not np.array_equal(chunk['q'],chunk_queries): raise ValueError('Порядок запросов кеша изменён')
            validate_candidates(chunk,d,k)
            chunks.append(chunk); cached_chunks+=1
            continue
        C,X,Y,MASK,BASE,VALID,LATENCY,FEATURE_TIME,SIMILARITY_TIME=[],[],[],[],[],[],[],[],[]
        branch_score=[]; branch_top=[]; retrieval_only=[]
        for q in chunk_queries:
            start=time.perf_counter()
            ds=d.attrs['dense'][q]@d.attrs['dense'].T
            ts=(d.attrs['sparse'][q]@sparse_transpose).toarray().ravel()
            similarity_ms=(time.perf_counter()-start)*1000
            rank_start=time.perf_counter()
            cs,branches,ds,ts=retrieve_candidates(names[q],names,mol_codes,ds,ts,k,prepared)
            rank_ms=(time.perf_counter()-rank_start)*1000
            elapsed=similarity_ms+rank_ms
            valid=cs>=0
            # Разметка только ПОСЛЕ поиска; истина не участвует в ранжировании.
            truths=np.flatnonzero(mol_codes[cs[valid]]==mol_codes[q])
            target=int(truths[0]) if len(truths) else k
            mask=valid.copy()
            mask[valid]=(groups[cs[valid]]!=groups[q]) | (mol_codes[cs[valid]]==mol_codes[q])
            x=np.zeros((k,len(FEATURE_NAMES)),np.float32)
            feature_start=time.perf_counter()
            for j,c in enumerate(cs[valid]):
                x[j]=features(names[q],names[c],ds[c],ts[c],prepared.lexical[q],prepared.lexical[c])
            feature_ms=(time.perf_counter()-feature_start)*1000
            base=[]; scores=[]; tops=[]
            for j,branch in enumerate(branches):
                hit=np.flatnonzero(branch==mol_codes[q])
                base.append(int(hit[0])+1 if len(hit) else 0)
                tops.append(int(branch[0]) if len(branch) else -1)
                if j<2:
                    entity_scores=np.full(prepared.m,-np.inf)
                    np.maximum.at(entity_scores,mol_codes,ds if j==0 else ts)
                    scores.append(float(entity_scores[branch[0]]) if len(branch) else -np.inf)
                else:
                    # RRF уже упорядочен; его естественный score вычислим по top-K каналам.
                    bd,bt=branches[:2]
                    top=branch[0] if len(branch) else -1
                    a=np.flatnonzero(bd==top); b=np.flatnonzero(bt==top)
                    scores.append((1/(61+int(a[0])) if len(a) else 0.)+(1/(61+int(b[0])) if len(b) else 0.))
            C.append(cs); X.append(x); Y.append(target); MASK.append(mask); BASE.append(base); VALID.append(valid)
            LATENCY.append(elapsed); FEATURE_TIME.append(feature_ms); SIMILARITY_TIME.append(similarity_ms)
            branch_score.append(scores); branch_top.append(tops); retrieval_only.append(rank_ms)
        chunk=dict(q=chunk_queries,c=np.asarray(C),x=np.asarray(X),y=np.asarray(Y,np.int64),mask=np.asarray(MASK),
                   valid=np.asarray(VALID),base=np.asarray(BASE,np.int32),retrieval_ms=np.asarray(LATENCY),
                   features_ms=np.asarray(FEATURE_TIME),similarity_ms=np.asarray(SIMILARITY_TIME),
                   ranking_ms=np.asarray(retrieval_only),base_score=np.asarray(branch_score),base_top=np.asarray(branch_top))
        validate_candidates(chunk,d,k)
        store.save_arrays(chunk_name,digest,chunk)
        chunks.append(chunk)
        print(split,min(start_chunk+chunk_size,len(queries)),'/',len(queries),'sec',round(time.perf_counter()-start_all,1),flush=True)
    result={key:np.concatenate([c[key] for c in chunks],axis=0) for key in chunks[0]}
    validate_candidates(result,d,k)
    store.save_arrays(name,digest,result)
    atomic_json(Path(out)/(name+'_timing.json'),dict(seconds=time.perf_counter()-start_all,cached_chunks=cached_chunks,
                queries=len(queries),similarity_seconds=float(result['similarity_ms'].sum()/1000),
                ranking_seconds=float(result['ranking_ms'].sum()/1000),features_seconds=float(result['features_ms'].sum()/1000)))
    return result
