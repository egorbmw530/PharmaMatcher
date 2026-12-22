"""Train/Development-only experiment data and identical name-only retrieval universes."""
import json,time,math,re
from collections import defaultdict,Counter
from multiencoder_common import *
import numpy as np
import torch
from src.entity_matching.international_normalization import search_keys
from src.entity_matching.multiencoder import MultiEncoder,masks,multi_positive_infonce

KEY=re.compile(r'^[A-Z]{14}-[A-Z]{10}-[A-Z]$')

class Experiment:
 def __init__(self,complete=True):
  self.entities,self.names=load_data();self.ids=sorted(self.names);self.n=[self.names[i] for i in self.ids]
  self.index={v:i for i,v in enumerate(self.ids)}
  self.inputs=json.loads((OUT/'embeddings/sapbert/inputs.json').read_text());self.rows={s:i for i,s in enumerate(self.inputs)}
  self.vectors={e:np.load(OUT/f'embeddings/{e}/vectors.npy',mmap_mode='r') for e in ['sapbert','e5']}
  self.done={e:np.load(OUT/f'embeddings/{e}/done.npy',mmap_mode='r') for e in self.vectors}
  if complete:assert all(d.all() for d in self.done.values())
  self.input_rows=np.array([self.rows[n['normalized_name']] for n in self.n])
  path=REPORT/'equivalence_keys.json';fp=digest_json({i:[self.names[i]['normalized_name'],self.names[i]['language']] for i in self.ids})
  if path.exists():
   c=json.loads(path.read_text(encoding='utf8'));assert c['fingerprint']==fp;self.keys={i:set(v) for i,v in c['keys'].items()}
  else:
   self.keys={i:set(search_keys(self.names[i]['original_name'],self.names[i]['language'])) for i in self.ids}
   atomic_json(path,dict(fingerprint=fp,keys={i:sorted(v) for i,v in self.keys.items()}))
  aliases=defaultdict(set)
  for i,n in self.names.items():
   for k in self.keys[i]:aliases[(n['split'],k)].add(n['molecule_id'])
  self.ambiguous={i for i in self.ids if any(len(aliases[(self.names[i]['split'],k)])>1 for k in self.keys[i])}
  self.pairs={};self.pair_counts={}
  for task in ['en_en','en_ja','ja_ja']:
   p=[];reasons=Counter()
   for r in td_rows(DATA/f'processed/pairs/{task}_positive.jsonl'):
    if r['split']!='Train':continue
    a,b=r['left_name_id'],r['right_name_id']
    if a not in self.names or b not in self.names:reasons['ineligible_name']+=1;continue
    e=self.entities[r['left_molecule_id']]
    if not e['independent_group_verified'] or e['entity_type']!='molecular_substance' or not KEY.fullmatch(e.get('full_inchikey') or ''):reasons['unverified_structure']+=1;continue
    if self.keys[a]&self.keys[b]:reasons['equivalent']+=1;continue
    if a in self.ambiguous or b in self.ambiguous:reasons['ambiguous_alias']+=1;continue
    assert r['left_molecule_id']==r['right_molecule_id'] and r['left_group_id']==r['right_group_id']
    assert self.names[a]['split']==self.names[b]['split']=='Train'
    p.append(r)
   self.pairs[task]=p;self.pair_counts[task]=dict(pairs=len(p),groups=len({r['left_group_id'] for r in p}),excluded=dict(reasons))
  dev=[r for r in td_rows(DATA/'processed/scenarios/hidden_alias.jsonl') if r['split']=='Development' and r['query_name_id'] in self.names]
  # Same-language and cross-language eligible query populations fixed before retrieval.
  self.queries={}
  for ql,tl in [('en','en'),('ja','ja'),('en','ja'),('ja','en'),('en','mixed'),('ja','mixed')]:
   target={n['molecule_id'] for n in self.n if n['split']=='Development' and (tl=='mixed' or n['language']==tl)}
   self.queries[ql+'_'+tl]=[r for r in dev if r['query_language']==ql and r['gold_molecule_id'] in target]
  splitgroups={s:{n['group_id'] for n in self.n if n['split']==s} for s in ['Train','Development']}
  assert not splitgroups['Train']&splitgroups['Development']

 def embedding(self,name_ids,encoder):
  rows=[self.rows[self.names[i]['normalized_name']] for i in name_ids]
  assert self.done[encoder][rows].all()
  return torch.from_numpy(np.array(self.vectors[encoder][rows],dtype='float32'))

 def batch(self,pairs,model):
  ids=[p[side+'_name_id'] for p in pairs for side in ['left','right']]
  languages=[self.names[i]['language'] for i in ids];parts={}
  for lang in sorted(set(languages)):
   loc=[j for j,l in enumerate(languages) if l==lang]
   z=model(self.embedding([ids[j] for j in loc],'sapbert' if lang=='en' else 'e5'),lang,allow_training=True)
   parts.update(zip(loc,z))
  z=torch.stack([parts[j] for j in range(len(ids))]);mid=[self.names[i]['molecule_id'] for i in ids]
  positive,negative=masks(mid,[self.names[i]['group_id'] for i in ids],[self.entities[m]['full_inchikey'] for m in mid])
  loss,stats=multi_positive_infonce(z,positive,negative);return loss,stats

 def dense(self,method,model=None):
  if method in ['sapbert','e5']:return np.array(self.vectors[method][self.input_rows],dtype='float32')
  if method=='multiencoder':
   out=np.empty((len(self.n),768),dtype='float32')
   with torch.no_grad():
    for l in ['en','ja']:
     ids=[j for j,n in enumerate(self.n) if n['language']==l]
     for at in range(0,len(ids),512):
      ix=ids[at:at+512];x=self.embedding([self.ids[j] for j in ix],'sapbert' if l=='en' else 'e5')
      out[ix]=model(x,l,allow_training=True).numpy()
   return out
  if method=='pca':
   import joblib
   cfg=json.loads((ROOT/'configs/entity_matching_research.json').read_text());pca=joblib.load(ROOT/cfg['artifact_dir']/'pca.joblib')
   x=pca.transform(self.dense('sapbert'));return (x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)).astype('float32')
  raise ValueError(method)

 def evaluate(self,method,model=None,directions=None,scope='split_local',hidden=True,save=False):
  from threadpoolctl import threadpool_limits
  directions=directions or list(self.queries);result=[]
  matrix=self.dense(method,model) if method not in ['tfidf','hybrid'] else None
  if method in ['tfidf','hybrid']:
   import joblib
   cfg=json.loads((ROOT/'configs/entity_matching_research.json').read_text());tfidf=joblib.load(ROOT/cfg['artifact_dir']/'tfidf.joblib')
   sparse=tfidf.transform([n['normalized_name'] for n in self.n])
   if method=='hybrid':matrix=self.dense('pca')
  with threadpool_limits(limits=2):
   for direction in directions:
    ql,tl=direction.split('_');refs=np.array([j for j,n in enumerate(self.n) if (scope=='global_td' or n['split']=='Development') and (tl=='mixed' or n['language']==tl)])
    mids,inv=np.unique([self.n[j]['molecule_id'] for j in refs],return_inverse=True);lookup={m:i for i,m in enumerate(mids)}
    keyrefs=defaultdict(list)
    for j,k in enumerate(refs):
     for key in self.keys[self.ids[k]]:keyrefs[key].append(j)
    queries=self.queries[direction]
    for at in range(0,len(queries),16):
     chunk=queries[at:at+16];qi=np.array([self.index[q['query_name_id']] for q in chunk]);t=time.perf_counter()
     sims=matrix[qi]@matrix[refs].T if matrix is not None else (sparse[qi]@sparse[refs].T).toarray()
     if method=='hybrid':lex=(sparse[qi]@sparse[refs].T).toarray()
     for k,q in enumerate(chunk):
      score=sims[k].copy();excluded=set()
      if hidden:
       for key in self.keys[q['query_name_id']]:excluded.update(keyrefs.get(key,[]))
      if excluded:score[list(excluded)]=-np.inf
      fusion=None
      if method=='hybrid':
       ls=lex[k].copy()
       if excluded:ls[list(excluded)]=-np.inf
       # Existing two-channel bounded RRF, preserving text-only retrieval.
       fusion=np.zeros(len(mids),dtype='float32')
       for values in [score,ls]:
        entity_scores=np.full(len(mids),-np.inf,dtype='float32');np.maximum.at(entity_scores,inv,values)
        order=np.argsort(-entity_scores,kind='stable')[:200];valid=order[np.isfinite(entity_scores[order])]
        fusion[valid]+=1/(60+np.arange(1,len(valid)+1))
       fusion[fusion==0]=-np.inf
      molecular=np.full(len(mids),-np.inf,dtype='float32');np.maximum.at(molecular,inv,score)
      if fusion is not None:molecular=fusion
      visible=np.ones(len(refs),dtype=bool)
      if excluded:visible[list(excluded)]=False
      true=lookup.get(q['gold_molecule_id']);available=true is not None and bool(np.any(inv[visible]==true));rank=0
      if available and np.isfinite(molecular[true]):
       rank=1+int(np.sum(molecular>molecular[true]))+int(np.sum((molecular==molecular[true])&(mids<q['gold_molecule_id'])))
      top=np.argsort(-molecular,kind='stable')[:50];top=top[np.isfinite(molecular[top])]
      correct=bool(len(top) and mids[top[0]]==q['gold_molecule_id'])
      r=dict(method=method,scope=scope,scenario='Hidden Alias' if hidden else 'Full Reference',direction=direction,
       query_name_id=q['query_name_id'],query=self.names[q['query_name_id']]['original_name'],group_id=q['group_id'],gold_molecule_id=q['gold_molecule_id'],
       rank=rank,reciprocal_rank=1/rank if rank else 0.,target_available_after_exclusion=bool(available),correct=correct,
       score=float(molecular[top[0]]) if len(top) else -1e30,top1_molecule_id=str(mids[top[0]]) if len(top) else '',
       top5=list(mids[top[:5]]),reference_names=len(refs),reference_molecules=len(mids),excluded_aliases=len(excluded))
      result.append(r)
     elapsed=time.perf_counter()-t
     for r in result[-len(chunk):]:r['cached_search_ms']=elapsed*1000/len(chunk)
  return result

def metrics(rows):
 groups=defaultdict(list)
 for r in rows:groups[r['group_id']].append(r['reciprocal_rank'])
 return dict(queries=len(rows),groups=len(groups),MRR=float(np.mean([r['reciprocal_rank'] for r in rows])) if rows else 0,
  group_macro_MRR=float(np.mean([np.mean(v) for v in groups.values()])) if groups else 0,
  **{f'Recall@{k}':float(np.mean([0<r['rank']<=k for r in rows])) if rows else 0 for k in [1,5,10,50]},
  unavailable=sum(not r['target_available_after_exclusion'] for r in rows),retrieval_misses_at50=sum(not 0<r['rank']<=50 for r in rows),
  false_matches=sum(not r['correct'] for r in rows),conditional_MRR=float(np.mean([r['reciprocal_rank'] for r in rows if r['target_available_after_exclusion']])) if any(r['target_available_after_exclusion'] for r in rows) else 0)

def paired_bootstrap(a,b,reps=3000):
 assert [r['query_name_id'] for r in a]==[r['query_name_id'] for r in b]
 groups=defaultdict(list)
 for x,y in zip(a,b):groups[x['group_id']].append(x['reciprocal_rank']-y['reciprocal_rank'])
 values=np.array([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(567)
 boot=[np.mean(rng.choice(values,len(values))) for _ in range(reps)]
 return dict(delta=float(values.mean()),lower=float(np.quantile(boot,.025)),upper=float(np.quantile(boot,.975)),groups=len(values),replicates=reps)
