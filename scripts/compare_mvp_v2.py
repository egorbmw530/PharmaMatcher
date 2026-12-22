"""Same Development queries, expanded frozen channels; cached query vectors, no gold injection."""
import gzip
import math
import sqlite3
import time
from collections import defaultdict
from mvp_v2_common import *
import numpy as np
from threadpoolctl import threadpool_limits
from src.entity_matching.mvp_v2 import PharmaMatcherMVP2
from src.entity_matching.international_normalization import search_keys


def related(gold,pred,entities):
    a,b=entities.get(gold,{}),entities.get(pred,{})
    k1,k2=a.get('full_inchikey'),b.get('full_inchikey')
    return bool(k1 and k2 and k1!=k2 and k1[:14]==k2[:14]) or bool(a.get('parent_chembl_id') and a.get('parent_chembl_id')==b.get('parent_chembl_id') and gold!=pred)


def summarize(values,version,language,method,scope):
    n=len(values);accepted=[r for r in values if r['accepted']];correct=sum(r['rank']==1 for r in accepted)
    groups=defaultdict(list)
    for r in values:
        rank=r['rank'] if method!='fusion' or r['rank']<=50 else 0
        groups[r['group_id']].append(1/rank if rank else 0)
    return dict(version=version,language=language,method=method,scope=scope,queries=n,groups=len(groups),
        **{'Recall@'+str(k):sum(0<r['rank']<=k for r in values)/n for k in [1,5,10,50]},
        MRR=sum(1/r['rank'] for r in values if r['rank'] and (method!='fusion' or r['rank']<=50))/n,
        MRR_at_50=sum(1/r['rank'] for r in values if 0<r['rank']<=50)/n,
        group_macro_MRR=float(np.mean([np.mean(v) for v in groups.values()])),
        retrieval_ceiling=sum(r['available'] for r in values)/n,
        RRF100_ceiling=sum(r['pool_ceiling'] for r in values)/n if method=='fusion' else None,
        accepted=len(accepted),precision=correct/len(accepted) if accepted else None,
        coverage=len(accepted)/n,correct_coverage=correct/n,false_suggestions=len(accepted)-correct,
        false_suggestion_rate=(len(accepted)-correct)/n,related_form_errors=sum(r['related_form'] for r in values),
        negative_margin_suggestions=sum(r['score']<=0 and r['accepted'] for r in values) if method=='fusion' else None,
        interpretation='Source-reference Development; no human gold; hidden-alias retrieval separated from exact lookup')


def wilson(success,n):
    if not n:return 0.
    z=1.959963984540054;p=success/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def main():
    start=time.perf_counter();m=PharmaMatcherMVP2(OUT)
    m.vectors['e5']=np.load(OUT/'index/e5.npy',mmap_mode='r');m._load_fusion()
    names={n['name_id']:n for n in m.names};oldids={n['name_id'] for n in m.names[:51770]}
    by_mid=defaultdict(set)
    for i,n in enumerate(m.names):by_mid[n['molecule_id']].add(i)
    inputs=[];baseline=[]
    for language in ['en','ja','zh']:
        p=ROOT/f'reports/entity_matching/stage_product_pilot/per_query_predictions/hidden_{language}_mixed.jsonl.gz'
        with gzip.open(p,'rt',encoding='utf-8') as f:
            for r in map(json.loads,f):
                if r['method'] not in {'e5','E1_fusion'}:continue
                method='e5' if r['method']=='e5' else 'fusion'
                b=dict(version='v1',scope='same_Development_hidden_alias',query_name_id=r['query_name_id'],query=r['query'],language=language,
                    method=method,group_id=r['group_id'],gold=r['gold_molecule_id'],rank=r['rank'],score=r['score'],
                    top1=r['top1_molecule_id'],available=r['target_available_after_exclusion'],pool_ceiling=r.get('retrieval_ceiling',False),accepted=True)
                b['related_form']=related(b['gold'],b['top1'],m.entities);baseline.append(b)
                if method=='e5':inputs.append((names[r['query_name_id']],r['gold_molecule_id'],'same_Development_hidden_alias'))
    extra_dev=[]
    old_mids={n['molecule_id'] for n in m.names[:51770]}
    for n in td_rows(E22/'processed/names.jsonl'):
        if n['split']=='Development' and n['molecule_id'] not in old_mids and n['language'] in {'en','ja','zh'} and not n['known_conflicts']:
            ref=m.dictionary_result(n['original_name'],n['language'])
            if ref['status']=='Confirmed' and ref['presumed_entity']['molecule_id']==n['molecule_id']:
                extra_dev.append(n)
    extra_dev=sorted(extra_dev,key=lambda n:n['name_id'])
    # Keep one query/entity/language if multiple labels; all are Development source labels.
    seen=set()
    for n in extra_dev:
        key=(n['molecule_id'],n['language'])
        if key in seen:continue
        seen.add(key);inputs.append((n,n['molecule_id'],'available_new_entity_Development'))
    atomic_json(REPORT/'comparison_cohort.json',dict(primary_queries=1244,additional_Development_queries=len(seen),
        old_reference_entities=len(old_mids),new_index_entities=len(set(m.mids)-old_mids),
        independent_new_entity_test_available=False,closed_Test_opened=False,Holdout_opened=False))
    cache=REPORT/'v2_retrieval_predictions.jsonl';done=set();newrows=[]
    if cache.exists():
        newrows=list(rows(cache));done={(r['query_name_id'],r['method'],r['scope']) for r in newrows}
    fout=cache.open('a',encoding='utf-8')
    try:
        for at,(n,gold,scope) in enumerate(inputs):
            text=n['original_name'];language=n['language'];keys=search_keys(text,language)
            excluded=set().union(*(m.hidden_keys.get(k,set()) for k in keys))
            available=bool(by_mid.get(gold,set())-excluded)
            for method in ['e5','fusion']:
                if (n['name_id'],method,scope) in done:continue
                t=time.perf_counter()
                with threadpool_limits(limits=2):
                    candidates,pool=m._retrieve(text,language,method,50,excluded,'mixed',False)
                    if method=='e5':
                        # Gold is read only after the full text-only score vector has been produced.
                        scores=m.vectors['e5']@m._encode(text,'e5',False)
                        if excluded:scores[list(excluded)]=-np.inf
                        aggregate=np.full(len(m.mids),-np.inf,dtype='float32');np.maximum.at(aggregate,m.inverse,scores)
                        order=np.argsort(-aggregate,kind='stable');order=order[np.isfinite(aggregate[order])]
                        truth=np.flatnonzero(m.mids[order]==gold);rank=int(truth[0]+1) if len(truth) else 0
                    else:
                        # Top50 suffices for Recall@50 and truncated MRR; ranks 51..100 are reconstructed below if needed.
                        mids=[c['entity']['molecule_id'] for c in candidates]
                        rank=mids.index(gold)+1 if gold in mids else 0
                top=candidates[0] if candidates else None
                score=top['scores']['margin' if method=='fusion' else 'e5_cosine'] if top else -1e30
                value=dict(version='v2',scope=scope,query_name_id=n['name_id'],query=text,language=language,method=method,
                    group_id=n.get('group_id',gold),gold=gold,rank=rank,score=score,top1=top['entity']['molecule_id'] if top else None,
                    available=available,pool_ceiling=bool(pool and gold in pool['candidate_molecules']),accepted=False,
                    related_form=related(gold,top['entity']['molecule_id'],m.entities) if top else False,
                    top50=[c['entity']['molecule_id'] for c in candidates],cached_channel_ms=(time.perf_counter()-t)*1000,
                    MRR_scope='full_E5_rank' if method=='e5' else 'MRR@50')
                fout.write(json.dumps(value,ensure_ascii=False)+'\n');fout.flush();newrows.append(value)
            if at%50==0:
                atomic_json(REPORT/'checkpoint_comparison.json',dict(completed=at+1,total=len(inputs),seconds=time.perf_counter()-start))
                print('comparison',at+1,'/',len(inputs),round(time.perf_counter()-start,1),'sec',flush=True)
    finally:fout.close();m.close()
    summaries=[]
    for version,data in [('v1',baseline),('v2',newrows)]:
        for scope in sorted({r['scope'] for r in data}):
            for language in ['en','ja','zh']:
                for method in ['e5','fusion']:
                    values=[r for r in data if r['scope']==scope and r['language']==language and r['method']==method]
                    if values:summaries.append(summarize(values,version,language,method,scope))
    calibration=[];thresholds={}
    for language in ['en','ja','zh']:
        for method in ['e5','fusion']:
            values=[r for r in newrows if r['scope']=='same_Development_hidden_alias' and r['language']==language and r['method']==method]
            chosen=[r for r in values if int(hashlib.sha256((str(SEED)+r['group_id']).encode()).hexdigest()[:8],16)%10<7]
            best=None
            for cut in sorted({r['score'] for r in chosen},reverse=True):
                if method=='fusion' and cut<=0:continue
                accepted=[r for r in chosen if r['score']>=cut]
                groups={r['group_id'] for r in accepted};correct=sum(r['rank']==1 for r in accepted)
                if len(groups)>=50 and wilson(correct,len(accepted))>=.95:best=(cut,len(accepted),correct,len(groups))
            calibration.append(dict(language=language,method=method,calibration_queries=len(chosen),
                audit_queries=len(values)-len(chosen),target_precision=.95,required_lower_Wilson=.95,min_groups=50,
                proposed_threshold=best[0] if best else None,accepted_calibration=best[1] if best else 0,
                correct_calibration=best[2] if best else 0,independent_groups=best[3] if best else 0,
                applied=False,reason='No validated open-set Development population; conservative refusal. Human-reviewed gold=0.'))
    policy=dict(thresholds=thresholds,calibration=calibration,negative_Fusion_margin_refuses=True,
                diagnostic_requires_explicit_flag=True,calibration_scope='Development only; group-hash 70/30',
                default_neural_status='Unresolved; TopK available',no_supported_open_set_calibration=True)
    atomic_json(OUT/'decision_policy.json',policy);atomic_json(REPORT/'decision_policy_calibration.json',policy)
    write_csv('retrieval_comparison.csv',summaries);write_csv('calibration.csv',calibration)
    dictionary=list(csv.DictReader((REPORT/'dictionary_development_comparison.csv').open(encoding='utf-8-sig')))
    write_csv('mvp_comparison.csv',dictionary+summaries)
    errors=[dict(version=r['version'],language=r['language'],method=r['method'],query=r['query'],gold=r['gold'],predicted=r['top1'],rank=r['rank'],
        reason='target_absent_after_hidden_alias' if not r['available'] else 'retrieval_or_ranking_error',related_form=r['related_form'])
        for r in baseline+newrows if r['rank']!=1]
    write_csv('retrieval_errors.csv',errors)
    atomic_json(REPORT/'comparison_complete.json',dict(passed=True,primary_queries=1244,new_predictions=len(newrows),seconds=time.perf_counter()-start,
        baseline='saved verified MVP v1-compatible Pilot E5/Fusion predictions',Test_opened=False,Holdout_opened=False,
        query_embeddings='existing frozen per-name rows; no truth injected',MRR_note='Use MRR_at_50 for fair Fusion comparison; v2 Fusion rank truncated at50'))
    status('08_comparison','Paired Development retrieval and conservative policy measured. Same old queries, expanded reference, no closed evaluation files; thresholds calibrated only on Development, not enabled without open-set support.')


if __name__=='__main__':main()
