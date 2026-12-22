from pathlib import Path
import json,os,sys
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(k,'2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.entity_matching.e2_2_dataset import E22Registry
from src.entity_matching.team_audit_io import sha_file
from src.entity_matching.storage import atomic_json
cfg=json.loads((ROOT/'configs/multilingual_e2_2.json').read_text(encoding='utf8'));out=ROOT/cfg['output'];report=ROOT/cfg['report']
owned=['glossary_records.jsonl','cid_candidate_groups.jsonl']
atomic_json(out/'normalization_manifest.json',dict(seed=567,source_inventory_sha256=sha_file(out/'source_inventory.json'),
 files={'normalized/'+p:sha_file(out/'normalized'/p) for p in owned}))
r=E22Registry(ROOT,cfg);r.extend_structural_reference();print('structural_reference_extended',len(r.names),flush=True)
r.save_registry();print('registry_saved',len(r.names),flush=True)
(report/'status_06_registry.md').write_text('# Реестр E2.2 сохранён — 01.12.2026\n\n'+
 '```json\n'+(out/'registry_summary.json').read_text(encoding='utf8')+'\n```\n\n'+
 'Добавляются только literal licensed reference aliases; glossary/неатрибутированные bulk synonym claims не попадают в Train. '+
 'Проверены нормализованные и script/romanization equivalents; ambiguous aliases исключены, identities не сливались по строкам.\n',encoding='utf8')
