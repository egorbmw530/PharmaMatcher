"""Independent language projections and explicit, guarded name-only retrieval."""
import copy
import random
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def seed_all(seed=567):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)


class MultiEncoder(nn.Module):
 def __init__(self):
  super().__init__()
  self.projections=nn.ModuleDict({l:nn.Linear(d,768) for l,d in [('en',768),('ja',384),('zh',384),('ru',384)]})
  with torch.no_grad():self.projections['en'].weight.copy_(torch.eye(768));self.projections['en'].bias.zero_()
  self.enabled=set()

 def forward(self,x,language,allow_training=False):
  if language not in self.projections:raise ValueError('Explicit supported language required; Han is ambiguous')
  if language not in self.enabled and not allow_training:raise RuntimeError('Projection not trained/selected: '+language)
  if x.ndim!=2 or x.shape[1]!=self.projections[language].in_features:raise ValueError('Wrong backbone dimensions')
  y=self.projections[language](x)
  if not torch.isfinite(y).all() or torch.any(y.norm(dim=1)<1e-12):raise ValueError('Invalid projection vector')
  return F.normalize(y,dim=-1,eps=1e-12)

 def freeze(self,language):
  self.projections[language].requires_grad_(False);self.enabled.add(language)


def masks(identities,groups,keys):
 n=len(identities);positive=torch.zeros((n,n),dtype=torch.bool);negative=positive.clone()
 for i in range(n):
  for j in range(n):
   if i==j:continue
   positive[i,j]=identities[i]==identities[j]
   negative[i,j]=bool(keys[i] and keys[j] and groups[i]!=groups[j] and keys[i][:14]!=keys[j][:14])
 return positive,negative


def multi_positive_infonce(z,positive,negative,temperature=.07):
 scores=z@z.T/temperature
 valid=positive.any(1)&negative.any(1)
 if not valid.any():raise ValueError('No valid contrastive anchors')
 scores=scores[valid];p=positive[valid];a=(positive|negative)[valid]
 numerator=torch.logsumexp(scores.masked_fill(~p,-torch.inf),dim=1)
 denominator=torch.logsumexp(scores.masked_fill(~a,-torch.inf),dim=1)
 loss=(denominator-numerator).mean()
 return loss,dict(anchors=len(z),used_anchors=int(valid.sum()),positives=int(positive.sum()),
  valid_negatives=int(negative.sum()),masked_negatives=int((~(positive|negative)).sum()-len(z)),skipped_anchors=int((~valid).sum()))


class UniformGroupSampler:
 def __init__(self,pairs,seed=567):
  self.groups=defaultdict(list)
  for p in pairs:self.groups[p['left_group_id']].append(p)
  self.seed=seed;self.rng=random.Random(seed);self.order=[];self.position=0;self.epoch=-1

 def start_epoch(self,epoch):
  self.epoch=epoch;self.order=sorted(self.groups);self.rng.shuffle(self.order);self.position=0

 def next_batch(self,size=32):
  ids=self.order[self.position:self.position+size];self.position+=len(ids)
  return [self.rng.choice(self.groups[g]) for g in ids]

 def state_dict(self):return dict(epoch=self.epoch,order=self.order,position=self.position,rng=self.rng.getstate())
 def load_state_dict(self,s):self.epoch=s['epoch'];self.order=s['order'];self.position=s['position'];self.rng.setstate(s['rng'])


def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state())
def restore_rng(s):random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'])


def checkpoint(path,model,optimizer,samplers,**metadata):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.pending')
 torch.save(dict(model=model.state_dict(),enabled=sorted(model.enabled),optimizer=optimizer.state_dict(),
  samplers={k:v.state_dict() for k,v in samplers.items()},rng=rng_state(),**metadata),temp)
 for attempt in range(20):
  try:temp.replace(path);break
  except PermissionError:
   if attempt==19:raise
   time.sleep(.05*(attempt+1))


def restore(path,model,optimizer,samplers):
 state=torch.load(path,map_location='cpu',weights_only=False)
 model.load_state_dict(state['model']);model.enabled=set(state['enabled']);optimizer.load_state_dict(state['optimizer'])
 for k,s in state['samplers'].items():samplers[k].load_state_dict(s)
 restore_rng(state['rng']);return state


def identity_topk(scores,molecule_ids,k=50,excluded=None):
 """Aggregate all aliases before Top-K; labels are never candidate hints."""
 best={};excluded=excluded or set()
 for i,score in enumerate(scores):
  if i in excluded:continue
  mid=molecule_ids[i]
  if mid not in best or score>best[mid][0]:best[mid]=(float(score),i)
 return [(mid,score,index) for mid,(score,index) in sorted(best.items(),key=lambda x:(-x[1][0],x[0]))[:k]]
