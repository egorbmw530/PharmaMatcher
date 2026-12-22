"""Frozen Development evaluation, cluster intervals and complete precision/coverage curves."""
import argparse,time,platform,importlib.metadata
from collections import defaultdict
from multiencoder_common import *
import numpy as np
import pandas as pd
import torch,psutil
from src.entity_matching.multiencoder import MultiEncoder,seed_all
from multiencoder_experiment import Experiment,metrics,paired_bootstrap

def cluster_ci(rows,numerator,denominator=None,reps=1000):
 by=defaultdict(lambda:[0.,0.])
 for r in rows:
  by[r['group_id']][0]+=numerator(r);by[r['group_id']][1]+=1 if denominator is None else denominator(r)
 values=np.array(list(by.values()));rng=np.random.default_rng(567);out=[]
 for _ in range(reps):
  s=values[rng.integers(len(values),size=len(values))].sum(0)
  if s[1]:out.append(s[0]/s[1])
 return (float(np.quantile(out,.025)),float(np.quantile(out,.975))) if out else (None,None)

def curve(rows):
 output=[];values=np.array([r['score'] for r in rows]);correct=np.array([r['correct'] for r in rows]);n=len(rows)
 for threshold in np.r_[np.inf,np.unique(values)[::-1]]:
  mask=values>=threshold;accepted=int(mask.sum());right=int(correct[mask].sum())
  output.append(dict(threshold=float(threshold),accepted=accepted,correct=right,incorrect=accepted-right,refusals=n-accepted,
   precision=right/accepted if accepted else None,coverage=accepted/n,correct_coverage=right/n,false_suggestions=(accepted-right)/n,queries=n))
 return output

def main():
 seed_all();start=time.perf_counter();e=Experiment();state=torch.load(OUT/'ja/inference.pt',map_location='cpu',weights_only=False)
 model=MultiEncoder();model.load_state_dict(state['model']);model.enabled=set(state['enabled']);model.freeze('en');model.freeze('ja')
 paths=[];query_manifest={d:[q['query_name_id'] for q in v] for d,v in e.queries.items()}
 indexes={scope:[i for i in e.ids if scope=='global_td' or e.names[i]['split']=='Development'] for scope in ['split_local','global_td']}
 manifest=dict(queries=query_manifest,indexes=indexes,dataset='multilingual_e2_2_v1',names_metadata_sha256=digest_json({i:e.names[i] for i in e.ids}),Test_inference=False)
 atomic_json(REPORT/'evaluation_universes.json',manifest)
 for scope in ['split_local','global_td']:
  for hidden in [True,False]:
   for method in ['sapbert','pca','e5','tfidf','hybrid','multiencoder']:
    path=REPORT/f'queries_{scope}_{"hidden" if hidden else "full"}_{method}.json';paths.append(path)
    if path.exists():continue
    rows=e.evaluate(method,model,scope=scope,hidden=hidden);atomic_json(path,rows)
    status('evaluation',f'Сохранено: {path.name}. Все направления EN/JA; Test исключён.');print(path.name,len(rows),flush=True)
 summaries=[];curves=[];targets=[];errors=[];deltas=[];allrows=[]
 for path in paths:
  rows=json.loads(path.read_text(encoding='utf8'));allrows.extend(rows)
  for direction in e.queries:
   part=[r for r in rows if r['direction']==direction]
   if not part:continue
   meta={k:part[0][k] for k in ['method','scope','scenario','direction']};m=metrics(part)
   m['median_cached_search_ms']=float(np.median([r['cached_search_ms'] for r in part]));m['p95_cached_search_ms']=float(np.quantile([r['cached_search_ms'] for r in part],.95))
   for label,fn in [('MRR',lambda r:r['reciprocal_rank']),('Recall@1',lambda r:r['correct']),('Recall@5',lambda r:0<r['rank']<=5)]:
    lo,hi=cluster_ci(part,fn);m[label+'_CI_lower']=lo;m[label+'_CI_upper']=hi
   summaries.append(dict(**meta,**m));cv=curve(part);curves.extend(dict(**meta,**c) for c in cv)
   for target in [.9,.95,.99]:
    eligible=[c for c in cv if c['accepted']>=20 and c['precision']>=target]
    chosen=max(eligible,key=lambda c:c['coverage']) if eligible else cv[0]
    threshold=chosen['threshold'];accepted=[r for r in part if r['score']>=threshold]
    lo,hi=cluster_ci(part,lambda r:r['correct'] and r['score']>=threshold,lambda r:r['score']>=threshold)
    clo,chi=cluster_ci(part,lambda r:r['score']>=threshold)
    targets.append(dict(**meta,target_precision=target,**chosen,accepted_groups=len({r['group_id'] for r in accepted}),precision_CI_lower=lo,precision_CI_upper=hi,
     coverage_CI_lower=clo,coverage_CI_upper=chi,zero_observed_errors=bool(accepted and all(r['correct'] for r in accepted)),estimate='exploratory_Development_not_independent_Test'))
   if part[0]['method']=='multiencoder':
    for r in part:
     if not r['correct']:
      n=e.names[r['query_name_id']];kind='no_gold_alias_after_exclusion' if not r['target_available_after_exclusion'] else 'retrieval_miss_at50' if not 0<r['rank']<=50 else 'ranking_error'
      errors.append(dict(**meta,query_name_id=r['query_name_id'],query=r['query'],name_type=n['name_type'],gold_molecule_id=r['gold_molecule_id'],predicted=r['top1_molecule_id'],rank=r['rank'],score=r['score'],error_type=kind,group_id=r['group_id']))
   if part[0]['method']=='multiencoder':
    baseline_path=path.with_name(path.name.replace('_multiencoder.json','_e5.json'));baseline=[r for r in json.loads(baseline_path.read_text()) if r['direction']==direction]
    deltas.append(dict(**meta,baseline='e5',**paired_bootstrap(part,baseline)))
 pd.DataFrame(summaries).to_csv(REPORT/'per_language_metrics.csv',index=False)
 pd.DataFrame(summaries).to_csv(REPORT/'model_comparison.csv',index=False)
 pd.DataFrame(curves).to_csv(REPORT/'precision_coverage.csv',index=False)
 pd.DataFrame(targets).to_csv(REPORT/'precision_targets.csv',index=False)
 pd.DataFrame(errors).to_csv(REPORT/'error_analysis.csv',index=False)
 pd.DataFrame(deltas).to_csv(REPORT/'paired_deltas.csv',index=False)
 histories=[pd.read_csv(REPORT/f'training_history_{l}.csv') for l in ['en','ja']];pd.concat(histories,ignore_index=True).to_csv(REPORT/'training_history.csv',index=False)
 # Dictionary knows only aliases in this exact index; hidden queries are excluded here too.
 products=[]
 for scope in ['split_local','global_td']:
  refs=[e.names[i] for i in indexes[scope]];exact=defaultdict(set)
  for n in refs:exact[n['normalized_name']].add(n['molecule_id'])
  for scenario in ['Hidden Alias','Full Reference']:
   part=[r for r in allrows if r['method']=='multiencoder' and r['scope']==scope and r['scenario']==scenario and r['direction'] in ['en_mixed','ja_mixed']]
   # One joint EN/JA operational threshold, not per-query labels.
   cv=curve(part);eligible=[c for c in cv if c['accepted']>=20 and c['precision']>=.95];threshold=max(eligible,key=lambda c:c['coverage'])['threshold'] if eligible else np.inf
   for mode in ['dictionary','neural','combined']:
    accepted=[];useful=[]
    for r in part:
     ids=exact[e.names[r['query_name_id']]['normalized_name']] if scenario=='Full Reference' else set()
     dictionary=next(iter(ids)) if len(ids)==1 else None
     if mode in ['dictionary','combined'] and dictionary:
      accepted.append(dictionary==r['gold_molecule_id']);useful.append(dictionary==r['gold_molecule_id'])
     elif mode in ['neural','combined']:
      if r['score']>=threshold:accepted.append(r['correct'])
      useful.append(0<r['rank']<=5)
     else:useful.append(False)
    products.append(dict(scope=scope,scenario=scenario,mode=mode,queries=len(part),accepted=len(accepted),correct=sum(accepted),incorrect=len(accepted)-sum(accepted),refusals=len(part)-len(accepted),
     precision=float(np.mean(accepted)) if accepted else None,coverage=len(accepted)/len(part),correct_coverage=sum(accepted)/len(part),useful_top5=sum(useful),threshold=float(threshold),
     cached_search_median_ms=float(np.median([r['cached_search_ms'] for r in part])) if mode!='dictionary' else None,automatic_merges=0))
 pd.DataFrame(products).to_csv(REPORT/'product_modes.csv',index=False)
 resource=dict(evaluation_seconds=time.perf_counter()-start,evaluation_peak_RSS=psutil.Process().memory_info().peak_wset,cpu_threads=2,
  python=platform.python_version(),versions={p:importlib.metadata.version(p) for p in ['torch','numpy','onnxruntime','transformers','scikit-learn','pandas']},
  encoders={enc:{k:json.loads((OUT/f'embeddings/{enc}/{k}_resources.json').read_text()) for k in ['smoke','full']} for enc in ['sapbert','e5']},
  training={l:json.loads((OUT/f'{l}/complete.json').read_text()) for l in ['en','ja']},Test_inference=False,holdout_opened=False)
 atomic_json(REPORT/'resource_usage.json',resource);status('evaluation',f'Завершено {len(summaries)} строк метрик; {len(curves)} точек precision–coverage; {len(errors)} ошибок. Все оценки Development.');print('evaluation complete',flush=True)

if __name__=='__main__':main()
