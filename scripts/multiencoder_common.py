"""E4/E5 paths and leakage guards; Test rows are skipped before JSON decoding."""
import json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
from src.entity_matching.storage import atomic_json as _atomic_json,digest_json
from src.entity_matching.integrity import normalize_name,sha256_file
DATA=ROOT/'data/external/multilingual_e2_2_v1'
OUT=ROOT/'models/pharmamatcher/multiencoder_e4_e5_v1'
REPORT=ROOT/'reports/entity_matching/stage_e4_e5'
OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)

def atomic_json(path,value):
 for attempt in range(20):
  try:return _atomic_json(path,value)
  except PermissionError:
   if attempt==19:raise
   time.sleep(.05*(attempt+1))

def td_rows(path):
 with path.open('rb') as f:
  for raw in f:
   if b'"split": "Train"' not in raw and b'"split": "Development"' not in raw:continue
   r=json.loads(raw);assert r['split'] in {'Train','Development'};yield r

def load_data():
 entities={r['molecule_id']:r for r in td_rows(DATA/'processed/molecules.jsonl')}
 names={r['name_id']:r for r in td_rows(DATA/'processed/names.jsonl') if r['supervision_eligible'] and r['language'] in {'en','ja'}}
 return entities,names

def status(name,text):
 (REPORT/('status_'+name+'.md')).write_text('# '+name+' — 01.12.2026\n\n'+text+'\n',encoding='utf8')
