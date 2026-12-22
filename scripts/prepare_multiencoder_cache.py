"""Verified cache reuse then sequential frozen encoders; no independent Test inputs."""
import argparse,json,time,threading
from collections import Counter
from multiencoder_common import *
import numpy as np
import pandas as pd
import psutil
import torch
from src.entity_matching.integrity import load_embedding_cache
from src.entity_matching.multiencoder import seed_all

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--encoder',choices=['sapbert','e5'],required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 seed_all();entities,names=load_data();inputs=sorted({n['normalized_name'] for n in names.values()})
 source_languages={s:sorted({n['language'] for n in names.values() if n['normalized_name']==s}) for s in []}
 # Build once, rather than a quadratic name-to-language lookup.
 source_languages={}
 for n in names.values():source_languages.setdefault(n['normalized_name'],set()).add(n['language'])
 aliases=pd.read_csv(ROOT/'data/processed/aliases_clean.csv',dtype=str).sort_values(['normalized_name','molecule_id']).normalized_name.tolist()
 audit=json.loads((ROOT/'reports/entity_matching/stage_e3/embedding_reuse_audit.json').read_text(encoding='utf8'))
 dim=768 if args.encoder=='sapbert' else 384;folder=OUT/'embeddings'/args.encoder;folder.mkdir(parents=True,exist_ok=True)
 old_maps=[];encoder_manifest={}
 if args.encoder=='sapbert':
  old_names,old,meta=load_embedding_cache(ROOT,{});old_maps.append(({s:i for i,s in enumerate(old_names)},old))
  extended=ROOT/audit['SapBERT_extended_global_caches'][0]['path'];m=json.loads((extended/'registry_manifest.json').read_text(encoding='utf8'))
  assert m['names_sha256']==digest_json(aliases)
  mm=json.loads((extended/'matrix.json').read_text());assert sha256_file(extended/'sapbert768.npy')==mm['sha256']
  old_maps.insert(0,({s:i for i,s in enumerate(aliases)},np.load(extended/'sapbert768.npy',mmap_mode='r')))
  encoder_manifest=dict(meta=meta,global_matrix=mm,encoder=m['encoder_manifest'])
 else:
  extended=ROOT/audit['E5_reconstructible_caches'][0]['path'];m=json.loads((extended/'manifest.json').read_text(encoding='utf8'))
  assert m['names_sha256']==digest_json(aliases) and sha256_file(extended/'embeddings.npy')==m['sha256']
  old_maps.append(({s:i for i,s in enumerate(aliases)},np.load(extended/'embeddings.npy',mmap_mode='r')))
  encoder_manifest=m['encoder']
 fingerprint=digest_json(dict(inputs=inputs,encoder=args.encoder,manifest=encoder_manifest,normalization='normalize_name',seed=567))
 meta_path=folder/'checkpoint.json'
 if meta_path.exists():
  cp=json.loads(meta_path.read_text());assert cp['fingerprint']==fingerprint
  matrix=np.load(folder/'vectors.npy',mmap_mode='r+');done=np.load(folder/'done.npy',mmap_mode='r+')
  cp['encoded']=int(done.sum())-cp['reused']
 else:
  matrix=np.lib.format.open_memmap(folder/'vectors.npy',mode='w+',dtype='float32',shape=(len(inputs),dim))
  done=np.lib.format.open_memmap(folder/'done.npy',mode='w+',dtype='bool',shape=(len(inputs),));done[:]=False
  cp=dict(fingerprint=fingerprint,reused=0,encoded=0)
  for j,s in enumerate(inputs):
   for mapping,old in old_maps:
    if s in mapping:matrix[j]=old[mapping[s]];done[j]=True;cp['reused']+=1;break
  matrix.flush();done.flush();atomic_json(meta_path,cp)
 remaining=np.flatnonzero(~done);selected=remaining.tolist()
 if args.smoke:
  en=[i for i in selected if 'en' in source_languages[inputs[i]]][:256]
  ja=[i for i in selected if 'ja' in source_languages[inputs[i]]][:256]
  selected=sorted(set(en+ja))
 if not selected:
  print(args.encoder,'cache_complete_or_smoke_already_done',flush=True)
  if done.all():atomic_json(folder/'manifest.json',dict(**cp,rows=len(inputs),dimension=dim,names=inputs,encoder=encoder_manifest,sha256=sha256_file(folder/'vectors.npy'),Test_encoded=False))
  return
 atomic_json(folder/'inputs.json',inputs)
 start=time.perf_counter();peak=[psutil.Process().memory_info().rss];stop=threading.Event()
 def monitor():
  while not stop.wait(.1):peak[0]=max(peak[0],psutil.Process().memory_info().rss)
 t=threading.Thread(target=monitor,daemon=True);t.start()
 if args.encoder=='sapbert':
  from src.entity_matching.sapbert_local import LocalSapBERT
  encoder=LocalSapBERT();encoder._load();backbone_before={k:sha256_file(encoder.snapshot/k) for k in encoder.manifest}
  assert not any(p.requires_grad for p in encoder.model.parameters())
  encode=lambda texts:encoder.encode(texts,batch_size=8)
 else:
  import onnxruntime as ort
  from transformers import AutoTokenizer
  path=ROOT/audit['E5_manifest'];em=json.loads(path.read_text());base=path.parent
  assert em['query_prefix']==em['reference_prefix']=='query: ' and em['dimension']==384
  for name,meta in em['files'].items():assert sha256_file(base/('model.onnx' if name.endswith('.onnx') else name))==meta['sha256']
  options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
  encoder=ort.InferenceSession(str(base/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
  tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
  input_names={x.name for x in encoder.get_inputs()}
  def encode(texts):
   batch=tokenizer(['query: '+s for s in texts],padding=True,truncation=True,max_length=64,return_tensors='np')
   feed={k:v.astype(np.int64) for k,v in batch.items() if k in input_names}
   if 'token_type_ids' in input_names and 'token_type_ids' not in feed:feed['token_type_ids']=np.zeros_like(feed['input_ids'])
   h=encoder.run(None,feed)[0];mask=batch['attention_mask'][...,None].astype('float32');x=(h*mask).sum(1)/mask.sum(1).clip(1)
   return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-12)
 count=0
 for at in range(0,len(selected),8):
  ids=selected[at:at+8];values=encode([inputs[i] for i in ids])
  assert values.shape==(len(ids),dim) and np.isfinite(values).all() and np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-3)
  matrix[ids]=values;matrix.flush();done[ids]=True;done.flush();cp['encoded']+=len(ids);count+=len(ids)
  atomic_json(meta_path,cp)
  if count%128==0:print(args.encoder,count,'/',len(selected),'seconds',round(time.perf_counter()-start,1),flush=True)
 if args.encoder=='sapbert':
  assert backbone_before=={k:sha256_file(encoder.snapshot/k) for k in encoder.manifest};encoder.close()
 stop.set();t.join();elapsed=time.perf_counter()-start
 resource=dict(encoder=args.encoder,smoke=args.smoke,encoded=count,seconds=elapsed,names_per_second=count/max(elapsed,1e-9),peak_RSS=peak[0],cpu_threads=2,Test_encoded=False)
 atomic_json(folder/('smoke_resources.json' if args.smoke else 'full_resources.json'),resource)
 if done.all():atomic_json(folder/'manifest.json',dict(**cp,rows=len(inputs),dimension=dim,names=inputs,encoder=encoder_manifest,sha256=sha256_file(folder/'vectors.npy'),Test_encoded=False))
 status('cache_'+args.encoder+('_smoke' if args.smoke else '_full'),json.dumps(resource,ensure_ascii=False,indent=2))
 print(json.dumps(resource),flush=True)

if __name__=='__main__':main()
