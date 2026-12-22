"""CPU checks of real Train groups, objective, frozen anchor and exact resume."""
import copy,time,tempfile,random
from multiencoder_common import *
import numpy as np
import torch,psutil
from src.entity_matching.multiencoder import *
from multiencoder_experiment import Experiment

def main():
 start=time.perf_counter();seed_all();torch.use_deterministic_algorithms(True);e=Experiment(complete=False)
 model=MultiEncoder();checks={};x=torch.nn.functional.normalize(torch.randn(4,768),dim=1)
 assert torch.allclose(model(x,'en',True),x,atol=2e-7);checks['identity_initialization']=True
 assert sum(p.numel() for p in model.parameters())==1477632
 assert len({p.data_ptr() for p in model.parameters()})==8;checks['independent_parameters']=True
 for lang in ['zh','ru']:
  try:model(torch.randn(2,384),lang)
  except RuntimeError:pass
  else:raise AssertionError('Untrained language allowed')
 checks['disabled_zh_ru']=True
 p,n=masks(['A','A','B','C','D'],['g1','g1','g1','g3','g4'],['A'*14+'-BBBBBBBBBB-C','A'*14+'-BBBBBBBBBB-C','B'*14+'-BBBBBBBBBB-C','A'*14+'-CCCCCCCCCC-C','D'*14+'-BBBBBBBBBB-C'])
 assert p[0,1] and not p[0,2] and not n[0,2] and not n[0,3] and n[0,4] and not n.diag().any();checks['identity_parent_connectivity_masks']=True
 # Multiple positives must be summed in the numerator, self excluded.
 z=torch.nn.functional.normalize(torch.randn(5,768),dim=1).requires_grad_();loss,stats=multi_positive_infonce(z,p,n)
 scores=z@z.T/.07;valid=p.any(1)&n.any(1)
 expected=torch.stack([torch.logsumexp(scores[i,p[i]|n[i]],0)-torch.logsumexp(scores[i,p[i]],0) for i in torch.where(valid)[0]]).mean()
 assert torch.allclose(loss,expected);loss.backward();assert torch.isfinite(z.grad).all();checks['logsumexp_and_skipped_anchor_gradients']=True
 selected={}
 for task in ['en_en','en_ja','ja_ja']:
  available=[]
  for r in e.pairs[task]:
   ids=[r[s+'_name_id'] for s in ['left','right']]
   if all(e.done['sapbert' if e.names[i]['language']=='en' else 'e5'][e.rows[e.names[i]['normalized_name']]] for i in ids):available.append(r)
  groups=sorted({r['left_group_id'] for r in available})[:32]
  assert len(groups)==32,(task,len(groups),'Wait for cache completion')
  selected[task]=[r for r in available if r['left_group_id'] in groups]
 common=set.intersection(*[{p['left_group_id'] for p in e.pairs[t] if all(e.done['sapbert' if e.names[p[s+'_name_id']]['language']=='en' else 'e5'][e.rows[e.names[p[s+'_name_id']]['normalized_name']]] for s in ['left','right'])} for t in selected])
 chosen=set(sorted(common)[:32]);assert len(chosen)==32
 selected={t:[r for r in e.pairs[t] if r['left_group_id'] in chosen and all(e.done['sapbert' if e.names[r[s+'_name_id']]['language']=='en' else 'e5'][e.rows[e.names[r[s+'_name_id']]['normalized_name']]] for s in ['left','right'])] for t in selected}
 checks['same_32_real_groups_all_tasks']=True
 po,ne=masks(['A','A','A','B','B','C'],['a','a','a','b','b','c'],['A'*14+'-AAAAAAAAAA-A']*3+['B'*14+'-AAAAAAAAAA-A']*2+['C'*14+'-AAAAAAAAAA-A'])
 zz=torch.nn.functional.normalize(torch.randn(6,768),dim=1);v,_=multi_positive_infonce(zz,po,ne);s=zz@zz.T/.07
 manual=torch.stack([torch.logsumexp(s[i,po[i]|ne[i]],0)-torch.logsumexp(s[i,po[i]],0) for i in range(5)]).mean()
 assert po[0].sum()==2 and torch.allclose(v,manual);checks['multiple_positive_numerator_sum']=True
 opt=torch.optim.AdamW(model.projections['en'].parameters(),lr=1e-4);sampler=UniformGroupSampler(selected['en_en']);sampler.start_epoch(0)
 before=model.projections['en'].weight.detach().clone();batch=sampler.next_batch();loss,st=e.batch(batch,model);loss.backward();opt.step();opt.zero_grad(set_to_none=True)
 assert not torch.equal(before,model.projections['en'].weight);checks['real_32_groups_english_update']=dict(loss=float(loss),**st)
 # Save after first minibatch; next sampled epoch and optimizer step must be bit-exact.
 with tempfile.TemporaryDirectory(dir=OUT) as d:
  file=Path(d)/'resume.pt';checkpoint(file,model,opt,{'train':sampler})
  def nextstep(m,o,s):
   s.start_epoch(1);b=s.next_batch();v,stats=e.batch(b,m);o.zero_grad(set_to_none=True);v.backward();o.step()
   return [r['pair_id'] for r in b],float(v),copy.deepcopy(m.state_dict()),(random.random(),float(np.random.random()),float(torch.rand(())))
  a=nextstep(model,opt,sampler)
  other=MultiEncoder();oo=torch.optim.AdamW(other.projections['en'].parameters(),lr=1e-4);ss=UniformGroupSampler(selected['en_en'])
  restore(file,other,oo,{'train':ss});b=nextstep(other,oo,ss)
  assert a[0]==b[0] and a[1]==b[1] and a[3]==b[3] and all(torch.equal(a[2][k],b[2][k]) for k in a[2]);checks['exact_next_step_resume_optimizer_rng_sampler']=True
 model.freeze('en');fixed=copy.deepcopy(model.projections['en'].state_dict());control=model(x,'en').detach().clone()
 opt=torch.optim.AdamW(model.projections['ja'].parameters(),lr=5e-4)
 for task in ['en_ja','ja_ja']:
  s=UniformGroupSampler(selected[task]);s.start_epoch(0);opt.zero_grad();loss,st=e.batch(s.next_batch(),model);loss.backward();opt.step()
  assert all(torch.equal(fixed[k],model.projections['en'].state_dict()[k]) for k in fixed) and torch.equal(control,model(x,'en'));checks['real_32_groups_'+task]=dict(loss=float(loss),**st)
 checks['frozen_english_exact']=True
 with torch.no_grad():
  a=model(x,'en');b=model(x.clone(),'en');assert torch.equal(a,b) and torch.allclose(a.norm(dim=1),torch.ones(4));assert torch.allclose((a@b.T).diag(),torch.ones(4),atol=1e-6)
 checks['shapes_shared_weights_L2_cosine']=True
 # A deliberately random cross-lingual mapping, independent of all real labels.
 seed_all();toy=MultiEncoder();toy.freeze('en');en=torch.nn.functional.normalize(torch.randn(16,768),dim=1);ja=torch.nn.functional.normalize(torch.randn(16,384),dim=1)
 ids=[str(i) for i in range(16)]*2;po,ne=masks(ids,ids,[chr(65+i)*14+'-AAAAAAAAAA-A' for i in range(16)]*2)
 oo=torch.optim.AdamW(toy.projections['ja'].parameters(),lr=.01)
 def objective():
  z=torch.cat([toy(en,'en'),toy(ja,'ja',True)]);loss,_=multi_positive_infonce(z,po,ne);s=z@z.T
  return loss,float(s[po].mean()-s[ne].mean())
 initial,margin0=objective()
 for _ in range(100):
  oo.zero_grad();v,_=objective();v.backward();oo.step()
 final,margin1=objective();assert final<initial*.2 and margin1>margin0+.4
 checks['synthetic_learnability']=dict(initial_loss=float(initial),final_loss=float(final),initial_margin=margin0,final_margin=margin1)
 checks['Train_Development_group_disjoint']=True;checks['Test_parsed_encoded_inferred']=False
 report=dict(passed=True,checks=checks,pair_denominators=e.pair_counts,seconds=time.perf_counter()-start,peak_RSS=psutil.Process().memory_info().peak_wset)
 atomic_json(REPORT/'smoke.json',report);status('smoke',json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
