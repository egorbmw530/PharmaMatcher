"""Small glossary audit plus exact-name anchors across cached E2.1 sources."""
from collections import defaultdict,Counter
import csv,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.entity_matching.e2_dataset import read_json,read_jsonl,write_jsonl
from src.entity_matching.integrity import normalize_name
from src.entity_matching.storage import atomic_json,digest_json
from src.entity_matching.team_audit_io import sha_file
cfg=read_json(ROOT/'configs/multilingual_e2_2.json');out=ROOT/cfg['output'];base=ROOT/cfg['base_dataset'];report=ROOT/cfg['report']
anchors=defaultdict(list)
def add(name,source,sid,language,mid=None):
 if isinstance(name,str) and 1<len(name)<=512:
  anchors[normalize_name(name)].append(dict(source=source,source_id=sid,language=language,molecule_id=mid))
for n in read_jsonl(base/'processed/names.jsonl'):
 add(n['original_name'],'E21_registry',n['name_id'],n['language'],n['molecule_id'])
for r in read_jsonl(base/'normalized/patsnap_local_name_claims.jsonl'):
 if r['language'] in {'en','zh'}:add(r['name'],'PatSnap',r['source_record_id'],r['language'])
for r in read_jsonl(base/'normalized/kegg_names.jsonl'):
 if r['molecular_candidate']:add(r['name'],'KEGG',r['entry_id'],r['language'])
for r in read_jsonl(base/'normalized/yuanyanyao_records.jsonl'):
 add(r['metadata']['genericName'],'yuanyanyao',r['source_id'],'zh')
 if r['explicit_english_inn']:add(r['explicit_english_inn'],'yuanyanyao',r['source_id'],'en')
for r in read_jsonl(base/'normalized/tfda_current_permits.jsonl'):
 if r['kind']=='原料藥':
  add(r['zh'],'TFDA_raw',r['source_id'],'zh');add(r['en'],'TFDA_raw',r['source_id'],'en')
glossary=[];counter=Counter();seen_en=set();seen_zh=set();seen_pair=set()
rx=re.compile(r'\b(reaction|apparatus|constant|spectromet|polymer|group|method|theory|acid group|compound class|equipment|synthesis|equilibrium)\b|反应|仪|装置|常数|理论|基团|聚合|学说|化合物类',re.I)
with (ROOT/cfg['glossary_source']).open(encoding='utf-8-sig',newline='') as f:
 reader=csv.DictReader(f);assert reader.fieldnames==['English','Chinese']
 for row,r in enumerate(reader,2):
  en,zh=r['English'],r['Chinese'];key=normalize_name(en)
  matches=list(anchors.get(key,[]))
  categorical=bool(rx.search(en+' '+zh));related=bool(matches) and not categorical
  typ='pharmaceutical_anchor_candidate' if related else 'class_reaction_equipment_or_general_term' if categorical else 'general_chemical_or_unresolved'
  record=dict(record_id='GL-'+digest_json([en,zh])[:24],source_row=row,English=en,Chinese=zh,
    category=typ,explicit_language_metadata=['en','zh'],reference_matches=matches,
    molecular_identity_confirmed=False,training_eligible=False,license_status='publisher_rights_pending',
    source_path=cfg['glossary_source'])
  glossary.append(record);counter[typ]+=1;seen_en.add(en);seen_zh.add(zh);seen_pair.add((en,zh))
  # A definition is a literal whole field, never automatically split into aliases.
  if related:
   add(en,'glossary',record['record_id'],'en');add(zh,'glossary',record['record_id'],'zh')
write_jsonl(out/'normalized/glossary_records.jsonl',glossary)
atomic_json(out/'cache/exact_anchors.json',dict(anchors))
stats=dict(records=len(glossary),unique_English=len(seen_en),unique_Chinese_fields=len(seen_zh),unique_pairs=len(seen_pair),
 categories=dict(counter),identifier_columns=[],explicit_categories_in_CSV=False,languages=['en','zh'],
 original_file_sha256=sha_file(ROOT/cfg['glossary_source']),anchor_keys=len(anchors),
 primary_origin_verification='pending byte comparison',full_dictionary_is_pharma_corpus=False)
atomic_json(out/'glossary_summary.json',stats)
(report/'status_01_glossary.md').write_text('# Glossary обработан — 01.12.2026\n\n```json\n'+json.dumps(stats,ensure_ascii=False,indent=2)+'\n```\n\n'+
 'Сохранены определения целиком, без автоматического превращения частей в molecule aliases. '+
 'Отдельно выделены точные фармацевтические anchor candidates; права на книжный первоисточник требуют проверки.\n',encoding='utf8')
print(json.dumps(stats),flush=True)
