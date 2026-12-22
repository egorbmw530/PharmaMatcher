"""Offline backbone adapters and explicit language name-only suggestions. No merging."""
import json,gc
from pathlib import Path
import numpy as np
import torch
from .integrity import normalize_name,sha256_file
from .international_normalization import search_keys
from .multiencoder import MultiEncoder,identity_topk

class FrozenBackbones:
 """One resident frozen backbone maximum; all files are local and pinned."""
 def __init__(self,root):self.root=Path(root);self.kind=None;self.encoder=None
 def close(self):
  if self.kind=='sapbert':self.encoder.close()
  self.encoder=None;self.kind=None;gc.collect()
 def encode(self,names,language):
  if language not in {'en','ja'}:raise ValueError('Only explicit EN/JA supported; Han language must be supplied')
  kind='sapbert' if language=='en' else 'e5'
  if self.kind!=kind:
   self.close()
   if kind=='sapbert':
    from .sapbert_local import LocalSapBERT
    self.encoder=LocalSapBERT();self.encoder._load();assert not any(p.requires_grad for p in self.encoder.model.parameters())
   else:
    import onnxruntime as ort
    from transformers import AutoTokenizer
    folder=self.root/'models/embeddings/multilingual/e5/614241f622f53c4eeff9890bdc4f31cfecc418b3'
    m=json.loads((folder/'encoder_manifest.json').read_text())
    assert m['query_prefix']==m['reference_prefix']=='query: ' and m['max_length']==64
    for name,meta in m['files'].items():assert sha256_file(folder/('model.onnx' if name.endswith('.onnx') else name))==meta['sha256']
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    self.encoder=ort.InferenceSession(str(folder/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    self.tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
   self.kind=kind
  names=[normalize_name(n) for n in names]
  if kind=='sapbert':return self.encoder.encode(names,batch_size=8)
  output=[];input_names={i.name for i in self.encoder.get_inputs()}
  for at in range(0,len(names),8):
   b=self.tokenizer(['query: '+n for n in names[at:at+8]],padding=True,truncation=True,max_length=64,return_tensors='np')
   feed={k:v.astype('int64') for k,v in b.items() if k in input_names}
   if 'token_type_ids' in input_names and 'token_type_ids' not in feed:feed['token_type_ids']=np.zeros_like(feed['input_ids'])
   h=self.encoder.run(None,feed)[0];mask=b['attention_mask'][...,None].astype('float32');x=(h*mask).sum(1)/mask.sum(1).clip(1)
   output.append(x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-12))
  return np.concatenate(output).astype('float32') if output else np.empty((0,384),'float32')

class NameOnlyIndex:
 def __init__(self,model,names,vectors,encode,experimental=False,guard_passed=True):
  if not guard_passed and not experimental:raise RuntimeError('JA validation guard failed; explicit experimental=True required')
  self.model=model.eval();self.names=names;self.vectors=np.asarray(vectors);self.encode=encode
  if self.vectors.shape!=(len(names),768) or not np.isfinite(self.vectors).all():raise ValueError('Invalid index shape or nonfinite vectors')
  if len(names) and not np.allclose(np.linalg.norm(self.vectors,axis=1),1,atol=1e-3):raise ValueError('Index vectors must be L2 normalized')
  self.keys=[set(search_keys(n['original_name'],n['language'])) for n in names]
  self.molecules=[n['molecule_id'] for n in names]
 def search(self,name,language,k=5,mode='combined',hidden=False,threshold=None):
  if language not in {'en','ja'}:raise ValueError('Explicit EN/JA required; no Han-only guessing')
  if mode not in {'dictionary','neural','combined'}:raise ValueError(mode)
  norm=normalize_name(name);keys=set(search_keys(name,language));excluded={i for i,v in enumerate(self.keys) if v&keys} if hidden else set()
  exact={self.molecules[i] for i,n in enumerate(self.names) if i not in excluded and n['normalized_name']==norm}
  if mode in {'dictionary','combined'} and len(exact)==1:
   mid=next(iter(exact));evidence=[dict(name=n['original_name'],evidence_links=n.get('evidence_links',[]),name_id=n.get('name_id')) for n in self.names if n['normalized_name']==norm and n['molecule_id']==mid]
   return dict(status='reference_evidence_requires_scope_check',molecule_id=mid,accepted=True,suggestions=[dict(molecule_id=mid,score=None)],evidence=evidence,automatic_merge=False)
  if mode=='dictionary':return dict(status='conflict' if len(exact)>1 else 'abstain',accepted=False,suggestions=[],automatic_merge=False)
  # Text and explicit language are the only query inputs. Gold identity cannot be passed.
  with torch.inference_mode():z=self.model(torch.as_tensor(self.encode([norm],language),dtype=torch.float32),language).numpy()[0]
  top=identity_topk(self.vectors@z,self.molecules,k,excluded)
  accepted=bool(top and threshold is not None and top[0][1]>=threshold)
  return dict(status='candidate_for_review' if accepted else 'abstain_with_suggestions',accepted=accepted,
   suggestions=[dict(molecule_id=m,score=s,alias=self.names[i]['original_name']) for m,s,i in top],automatic_merge=False)
