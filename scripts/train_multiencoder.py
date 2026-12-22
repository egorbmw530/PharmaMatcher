"""One preregistered EN/JA run; explicit full training, resumable optimizer boundaries."""
import argparse,copy,time,math
from collections import Counter,defaultdict
from multiencoder_common import *
import numpy as np
import pandas as pd
import torch,psutil
from src.entity_matching.multiencoder import *
from multiencoder_experiment import Experiment,metrics,paired_bootstrap

def weight_hash(model,lang):return digest_json({k:v.detach().tolist() for k,v in model.projections[lang].state_dict().items()})

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['en','ja','all'],default='all');ap.add_argument('--resume',action='store_true');ap.add_argument('--stop-after-steps',type=int);a=ap.parse_args()
 seed_all();torch.use_deterministic_algorithms(True);torch.set_num_interop_threads(1)
 assert json.loads((REPORT/'smoke.json').read_text())['passed']
 config=json.loads((ROOT/'configs/multiencoder_e4_e5.json').read_text());e=Experiment();atomic_json(REPORT/'actual_training_denominators.json',e.pair_counts)
 contract=dict(config=config,dataset_fingerprint=json.loads((DATA/'release_freeze.json').read_text())['fingerprint'],
  sources={str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/'scripts/multiencoder_experiment.py',ROOT/'src/entity_matching/multiencoder.py']},
  caches={enc:json.loads((OUT/f'embeddings/{enc}/manifest.json').read_text())['sha256'] for enc in ['sapbert','e5']})
 signature=digest_json(contract);atomic_json(OUT/'run_contract.json',dict(**contract,signature=signature))
 # Frozen methods on exactly the primary EN query/index universe, before any training.
 for baseline in ['sapbert','pca','e5','tfidf','hybrid']:
  path=REPORT/f'baseline_en_{baseline}.json'
  if not path.exists():
   rows=e.evaluate(baseline,directions=['en_en']);atomic_json(path,rows);print('baseline',baseline,metrics(rows),flush=True)
 for lang in (['en','ja'] if a.phase=='all' else [a.phase]):
  folder=OUT/lang;folder.mkdir(exist_ok=True)
  if (folder/'complete.json').exists():
   print(lang,'already complete; preserved',flush=True);continue
  seed_all();model=MultiEncoder();fixed=None;control=None;controlids=[]
  if lang=='ja':
   state=torch.load(OUT/'en/anchor.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model']);model.freeze('en')
   fixed=weight_hash(model,'en');controlids=e.ids[:32];control=model(e.embedding(controlids,'sapbert'),'en').detach().clone()
   atomic_json(folder/'english_freeze.json',dict(weights_sha256=fixed,control_ids=controlids,control_forward_sha256=digest_json(control.tolist())))
  tasks=['en_en'] if lang=='en' else ['en_ja','ja_ja'];samplers={t:UniformGroupSampler(e.pairs[t],567+j) for j,t in enumerate(tasks)}
  opt=torch.optim.AdamW(model.projections[lang].parameters(),lr=config[lang+'_lr'],weight_decay=config['weight_decay'])
  dirs=['en_en'] if lang=='en' else ['ja_ja','ja_en','en_ja']
  base={d:e.evaluate('e5' if lang=='ja' else 'sapbert',directions=[d]) for d in dirs}
  basem={d:metrics(r) for d,r in base.items()};atomic_json(folder/'baseline.json',basem)
  epoch=0;block=0;steps=0;best=-1.;best_guard=-1.;stale=0;history=[];accum=[];start=time.perf_counter()
  if (folder/'last.pt').exists():
   if not a.resume:raise RuntimeError('Existing last checkpoint: use --resume')
   saved=restore(folder/'last.pt',model,opt,samplers);assert saved['signature']==signature
   epoch=saved['epoch'];block=saved['next_block'];steps=saved['steps'];best=saved['best'];best_guard=saved['best_guard'];stale=saved['stale'];history=saved['history'];accum=saved['accum']
  def save(path,next_epoch,next_block,**extra):
   checkpoint(path,model,opt,samplers,signature=signature,epoch=next_epoch,next_block=next_block,steps=steps,best=best,best_guard=best_guard,stale=stale,history=history,accum=accum,**extra)
  while epoch<config['max_epochs'] and stale<config['patience']:
   if block==0:
    for s in samplers.values():s.start_epoch(epoch)
    accum=[]
   counts={t:math.ceil(len(s.groups)/32) for t,s in samplers.items()}
   nblocks=counts[tasks[0]] if lang=='en' else counts['ja_ja']
   while block<nblocks:
    opt.zero_grad(set_to_none=True);stepinfo=[]
    for t in tasks:
     n=1 if lang=='en' or t=='ja_ja' else (counts[t]*(block+1)//nblocks-counts[t]*block//nblocks)
     for _ in range(n):
      batch=samplers[t].next_batch(32)
      if len(batch)<2:raise ValueError('Contrastive final batch requires >=2 groups')
      loss,stats=e.batch(batch,model)
      (loss*(1. if lang=='en' else .5)/n).backward()
      row=dict(task=t,loss=float(loss.detach()),used_groups=len(batch),**stats);stepinfo.append(row)
    norm=float(torch.nn.utils.clip_grad_norm_(model.projections[lang].parameters(),float('inf')))
    assert math.isfinite(norm) and all(math.isfinite(r['loss']) for r in stepinfo)
    opt.step();steps+=1;block+=1
    for row in stepinfo:row['gradient_norm']=norm
    accum.extend(stepinfo)
    if steps%10==0 or block==nblocks:save(folder/'last.pt',epoch,block)
    if a.stop_after_steps and steps>=a.stop_after_steps:
     save(folder/'last.pt',epoch,block);status('training_'+lang,'Остановлено по явному --stop-after-steps; --resume восстановит следующий optimizer step.');return
   model.eval();evaluated=e.evaluate('multiencoder',model,directions=dirs)
   per={d:metrics([r for r in evaluated if r['direction']==d]) for d in dirs};score=float(np.mean([m['group_macro_MRR'] for m in per.values()]))
   guard=all(per[d]['group_macro_MRR']>=basem[d]['group_macro_MRR']-.02 for d in dirs)
   if lang=='ja':
    assert weight_hash(model,'en')==fixed and torch.equal(control,model(e.embedding(controlids,'sapbert'),'en'))
   row=dict(phase=lang,epoch=epoch+1,steps=steps,selection_score=score,guard_passed=guard,english_unchanged=lang=='ja',seconds=time.perf_counter()-start)
   for d,m in per.items():
    for k in ['group_macro_MRR','MRR','Recall@1','Recall@5','Recall@10','Recall@50']:row[d+'_'+k]=m[k]
   for t in tasks:
    part=[r for r in accum if r['task']==t]
    for k in ['anchors','used_anchors','positives','valid_negatives','masked_negatives','skipped_anchors','used_groups']:row[t+'_'+k]=sum(r[k] for r in part)
    row[t+'_loss']=float(np.mean([r['loss'] for r in part]));row[t+'_gradient_norm']=float(np.mean([r['gradient_norm'] for r in part]))
   history.append(row);improved=score>best+1e-8
   if improved:best=score;stale=0
   else:stale+=1
   if improved:save(folder/'best.pt',epoch+1,0,validation=per)
   if guard and score>best_guard:
    best_guard=score;save(folder/'best_guard.pt',epoch+1,0,validation=per)
   epoch+=1;block=0;accum=[];save(folder/'last.pt',epoch,0)
   pd.DataFrame(history).to_csv(REPORT/f'training_history_{lang}.csv',index=False)
   status('training_'+lang,f'Завершено эпох: {epoch}; optimizer steps: {steps}; best Dev MRR: {best:.6f}; patience: {stale}/5. Test не использовался.')
   print(lang,'epoch',epoch,'score',round(score,6),'guard',guard,'patience',stale,flush=True)
  chosen=folder/'best.pt' if lang=='en' or not (folder/'best_guard.pt').exists() else folder/'best_guard.pt'
  selected=torch.load(chosen,map_location='cpu',weights_only=False);model.load_state_dict(selected['model'])
  if lang=='en':
   rows=e.evaluate('multiencoder',model,directions=['en_en']);comparison=paired_bootstrap(rows,base['en_en']);m=metrics(rows)
   accepted=comparison['delta']>=.01 and comparison['lower']>0 and m['Recall@1']>=basem['en_en']['Recall@1']-.005
   if not accepted:
    with torch.no_grad():model.projections['en'].weight.copy_(torch.eye(768));model.projections['en'].bias.zero_()
   model.freeze('en');anchor=dict(model=model.state_dict(),enabled=['en'],selected='learned' if accepted else 'raw_sapbert',weights_sha256=weight_hash(model,'en'),comparison=comparison,learned_metrics=m,baseline_metrics=basem['en_en'],contract_signature=signature)
   tmp=folder/'anchor.pending';torch.save(anchor,tmp);tmp.replace(folder/'anchor.pt');atomic_json(folder/'selection.json',{k:v for k,v in anchor.items() if k!='model'})
   status('english_anchor_selection',json.dumps({k:v for k,v in anchor.items() if k!='model'},ensure_ascii=False,indent=2))
  else:
   model.freeze('en');model.freeze('ja');assert weight_hash(model,'en')==fixed
   inference=dict(model=model.state_dict(),enabled=['en','ja'],english_weights_sha256=fixed,guard_passed=(folder/'best_guard.pt').exists(),signature=signature)
   torch.save(inference,folder/'inference.pt');atomic_json(folder/'selection.json',dict(checkpoint=str(chosen.relative_to(ROOT)),guard_passed=inference['guard_passed'],english_unchanged=True,validation=selected['validation']))
  atomic_json(folder/'complete.json',dict(epochs=epoch,steps=steps,seconds=time.perf_counter()-start,peak_RSS=psutil.Process().memory_info().peak_wset,checkpoint_sha256=sha256_file(chosen),Test_inference=False))
  status('training_'+lang,json.dumps(json.loads((folder/'complete.json').read_text()),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
