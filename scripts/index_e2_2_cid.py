"""Checkpointed one-pass CID TSV census with disk hash partitions and sparse offsets.

No bulk RAM load; ~128*64KB write buffers and bounded per-CID evidence. Hash-based
distinct counts use the full SHA-256 digest (not truncated/probabilistic sketches).
SQLite stores only pharm anchors/non-Latin candidates, not 4.8GB of duplicate text.
"""
from collections import Counter
import argparse,hashlib,json,os,re,sqlite3,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.entity_matching.storage import atomic_json
from src.entity_matching.integrity import normalize_name
from src.entity_matching.team_audit_io import script_flags


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--max-lines',type=int);args=parser.parse_args()
 cfg=json.loads((ROOT/'configs/multilingual_e2_2.json').read_text(encoding='utf8'))
 out=ROOT/cfg['output'];report=ROOT/cfg['report'];source=ROOT/cfg['cid_source']
 stage=out/'cache'/('cid_smoke' if args.max_lines else 'cid_index');stage.mkdir(parents=True,exist_ok=True)
 inventory=json.loads((out/'source_inventory.json').read_text(encoding='utf8'))
 item=next(r for r in inventory['files'] if r['path']==cfg['cid_source'])
 assert source.stat().st_size==item['bytes'] and source.stat().st_mtime_ns==item['mtime_ns']
 anchor_path=out/'cache/exact_anchors.json'
 anchor_json=json.loads(anchor_path.read_text(encoding='utf8'))
 anchors={k.encode('utf8'):v for k,v in anchor_json.items()};del anchor_json
 anchor_hash=hashlib.sha256(anchor_path.read_bytes()).hexdigest()
 db=sqlite3.connect(stage/'index.sqlite');db.execute('PRAGMA cache_size=-8192');db.execute('PRAGMA journal_mode=WAL')
 db.executescript('''CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT);
 CREATE TABLE IF NOT EXISTS groups (cid INTEGER PRIMARY KEY,start INTEGER,end INTEGER,names INTEGER,anchors TEXT,nonlatin TEXT,xrefs TEXT);
 CREATE TABLE IF NOT EXISTS alias_hits (name TEXT,cid INTEGER,original TEXT,line INTEGER,offset INTEGER,PRIMARY KEY(name,cid,offset));
 CREATE INDEX IF NOT EXISTS hit_name ON alias_hits(name);
 CREATE TABLE IF NOT EXISTS sparse_offsets (start INTEGER PRIMARY KEY,end INTEGER,first_cid INTEGER,last_cid INTEGER);''')
 saved=db.execute("SELECT value FROM metadata WHERE key='checkpoint'").fetchone()
 if saved:
  state=json.loads(saved[0]);assert state['input_sha256']==item['sha256'] and state['anchor_sha256']==anchor_hash
 else:
  state=dict(input_sha256=item['sha256'],anchor_sha256=anchor_hash,offset=0,counts={},
   group=None,bucket_sizes=[0]*cfg['hash_partitions'],elapsed_seconds=0,complete=False)
 if state['complete'] and (stage/'summary.json').exists():
  print('CID census checkpoint complete',flush=True);db.close();return
 buckets=[]
 for i,size in enumerate(state['bucket_sizes']):
  path=stage/f'names_{i:03}.bin'
  f=path.open('r+b' if path.exists() else 'w+b',buffering=65536)
  assert path.stat().st_size>=size,'Truncated hash partition'
  f.truncate(size);f.seek(size);buckets.append(f)
 counts=Counter(state['counts']);group=state['group'];start_time=time.perf_counter();last_save=state['offset'];sparse_first=None
 def finish_group(end):
  if group and (group['anchors'] or group['nonlatin']):
   db.execute('INSERT OR REPLACE INTO groups VALUES (?,?,?,?,?,?,?)',
    (group['cid'],group['start'],end,group['names'],json.dumps(group['anchors'],ensure_ascii=False),
     json.dumps(group['nonlatin'],ensure_ascii=False),json.dumps(group['xrefs'])))
   counts['candidate_ID_groups']+=1
 def checkpoint(offset,complete=False):
  for f in buckets:f.flush()
  state.update(offset=offset,counts=dict(counts),group=group,bucket_sizes=[f.tell() for f in buckets],
   elapsed_seconds=state['elapsed_seconds']+time.perf_counter()-checkpoint.timer,complete=complete)
  checkpoint.timer=time.perf_counter()
  db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('checkpoint',json.dumps(state,ensure_ascii=False)))
  db.commit();atomic_json(stage/'checkpoint.json',state)
  print('CID_progress',offset,'/',item['bytes'],'rows',counts['records'],'IDs',counts['ID_transitions'],
    'candidates',counts['candidate_ID_groups'],'seconds',round(state['elapsed_seconds'],1),flush=True)
 checkpoint.timer=start_time
 with source.open('rb',buffering=4*1024*1024) as f:
  f.seek(state['offset'])
  while True:
   at=f.tell();raw=f.readline()
   if not raw:
    finish_group(at);group=None;checkpoint(at,True);break
   counts['lines']+=1
   raw=raw.rstrip(b'\r\n')
   if b'\t' not in raw:counts['malformed']+=1;continue
   numeric,text=raw.split(b'\t',1)
   if not numeric.isdigit() or not text:counts['malformed']+=1;continue
   cid=int(numeric)
   if not cid:counts['invalid_zero_ID']+=1;continue
   if sparse_first is None:sparse_first=cid
   if group is None or group['cid']!=cid:
    if group:
     if cid<group['cid']:counts['ID_order_decreases']+=1
     finish_group(at)
    counts['ID_transitions']+=1
    group=dict(cid=cid,start=at,names=0,anchors=[],nonlatin=[],xrefs=[])
   counts['records']+=1;group['names']+=1
   digest=hashlib.sha256(text).digest();buckets[digest[0]%len(buckets)].write(digest)
   if text.isascii():
    key=b' '.join(text.lower().split());original=None
    counts['ascii_latin' if re.search(b'[A-Za-z]',text) else 'ascii_without_latin']+=1
   else:
    try:original=text.decode('utf8')
    except UnicodeDecodeError:
     counts['invalid_UTF8']+=1;original=text.decode('utf8',errors='replace')
    key=normalize_name(original).encode('utf8');flags=script_flags(original)
    counts['non_ASCII']+=1
    for flag in flags:counts['script:'+flag]+=1
    if set(flags).intersection({'han','katakana','hiragana','cyrillic'}):
     if len(group['nonlatin'])<10000:
      group['nonlatin'].append(dict(name=original,scripts=flags,line=counts['lines'],offset=at))
     else:counts['per_CID_nonlatin_evidence_cap']+=1
   if key in anchors:
    original=original if original is not None else text.decode('ascii')
    if len(group['anchors'])<10000:group['anchors'].append(dict(name=original,key=key.decode('utf8'),line=counts['lines'],offset=at))
    else:counts['per_CID_anchor_cap']+=1
    db.execute('INSERT OR IGNORE INTO alias_hits VALUES (?,?,?,?,?)',(key.decode('utf8'),cid,original,counts['lines'],at))
    counts['anchor_assertions']+=1
   if re.fullmatch(b'CHEMBL[0-9]+',text):group['xrefs'].append(text.decode('ascii'));counts['embedded_ChEMBL_ID_assertions']+=1
   if re.fullmatch(b'[A-Za-z]{1,10}[- ]?[0-9][A-Za-z0-9-]*',text):counts['code_like_not_verified_research_code']+=1
   end=f.tell()
   if end-last_save>=cfg['checkpoint_bytes']:
    db.execute('INSERT OR REPLACE INTO sparse_offsets VALUES (?,?,?,?)',(last_save,end,sparse_first,cid))
    checkpoint(end);last_save=end;sparse_first=None
   if args.max_lines and counts['lines']>=args.max_lines:
    finish_group(end);group=None;checkpoint(end,True);break
 for f in buckets:f.close()
 # Exact equality of full SHA256 digests, with bounded partition RAM.
 import numpy as np
 distinct=0;parts=[];unique_file=stage/'unique_counts.json'
 existing=json.loads(unique_file.read_text()) if unique_file.exists() else {}
 for i in range(len(buckets)):
  p=stage/f'names_{i:03}.bin';assert p.stat().st_size%32==0
  if str(i) not in existing:
   arr=np.fromfile(p,dtype='V32');existing[str(i)]=int(len(np.unique(arr)));del arr
   atomic_json(unique_file,existing)
  distinct+=existing[str(i)];parts.append(p.stat().st_size)
 summary=dict(input=item,encoding='UTF-8; validated all names',format='numeric ID TAB synonym LF, no header',
  counts=dict(counts),unique_identifiers=counts['ID_transitions'] if not counts['ID_order_decreases'] else None,
  unique_exact_synonym_strings=distinct,unique_method='full SHA-256 digest, 128 disjoint disk partitions; collision risk not mathematically zero',
  hash_partition_bytes=sum(parts),elapsed_seconds=state['elapsed_seconds'],full_scan=not bool(args.max_lines),
  source_language_metadata=False,structure_columns=False,namespace_status='provisional until primary provenance/record corroboration')
 atomic_json(stage/'summary.json',summary)
 if not args.max_lines:
  atomic_json(out/'cid_summary.json',summary)
  (report/'status_02_cid.md').write_text('# CID файл обработан — 01.12.2026\n\n```json\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n```\n\n'+
   'Числовой ID/синоним — source claim, не автоматически структура или разрешённое для ML имя. '+
   'Han-only остаётся language-unresolved без внешнего attestation. Дисковый индекс: cache/cid_index/index.sqlite.\n',encoding='utf8')
 print(json.dumps(summary,ensure_ascii=False),flush=True);db.close()


if __name__=='__main__':main()
