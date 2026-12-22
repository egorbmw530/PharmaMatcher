"""E2.2 overlay: full-structure identities, inherited groups, new alias evidence."""
from collections import Counter,defaultdict
import csv,json,re
from .e2_1_dataset import E21Registry
from .e2_dataset import read_json,read_jsonl,write_jsonl,valid_cas,declared_other_language
from .international_normalization import search_keys
from .integrity import normalize_name,sha256_file
from .storage import atomic_json
from .team_audit_io import digest


class E22Registry(E21Registry):
 def __init__(self,root,cfg):
  self.root=root;self.cfg=cfg;self.config=cfg;self.out=root/cfg['output'];self.normal=self.out/'normalized'
  self.processed=self.out/'processed';self.processed.mkdir(exist_ok=True)
  self.base=root/cfg['base_dataset'];self.base_manifest=read_json(self.base/'manifest.json')
  self.entities={r['molecule_id']:r for r in read_jsonl(self.base/'processed/molecules.jsonl')}
  self.names={r['name_id']:r for r in read_jsonl(self.base/'processed/names.jsonl')}
  self.base_names=set(self.names);self.base_entities=set(self.entities)
  self.links=[];self.xrefs=list(read_jsonl(self.base/'processed/source_crosswalks.jsonl'))
  self.relations=list(read_jsonl(self.base/'processed/non_identity_product_relations.jsonl'))
  self.source_conflicts=[];self.stats=Counter()
  self.by_key=defaultdict(set);self.chembl={};self.by_english=defaultdict(set);self.by_cas=defaultdict(set)
  self.parent_ids=read_json(self.base/'cache/reference_context.json')['parents']
  self.identity_redirects={};self.original_splits={m:e['split'] for m,e in self.entities.items()}
  self.legacy_conflicts=set(read_json(root/'data/external/international_v2/processed/conflicts.json'))
  self.historical_record_ids=set();self.new_source_counts=Counter()
  self.protected={c for e in self.entities.values() if e['split'] in {'ProtectedHistorical','HistoricalTest'} for c in e['chembl_ids']}
  for mid,e in self.entities.items():
   if e['full_inchikey']:self.by_key[e['full_inchikey']].add(mid)
   for cid in e['chembl_ids']:self.chembl[cid]=mid
  for r in read_jsonl(self.base/'processed/explicit_identifier_redirects.jsonl'):
   self.identity_redirects[r['source_molecule_id']]=r['canonical_molecule_id']
  self.ru_support=list(read_jsonl(self.base/'processed/RU_CAS_identity_supported_license_pending.jsonl'))

 def exposure_hashes(self):
  saved=read_json(self.base/'cache/historical_name_exposure.json')
  return set(saved['hashes'])|{digest(n['normalized_name']) for n in self.names.values() if n['name_id'] in self.base_names}

 def extend_structural_reference(self):
  records=read_json(self.out/'cache/new_chembl_reference_records.json')
  for r in records:
   parent_mid=self.chembl.get(r['parent_chembl_id']);parent=self.entities.get(parent_mid)
   mid=self.entity('ChEMBL',r['chembl_id'],r['full_inchikey'],r['chembl_id'],
     group=parent['group_id'] if parent else 'ChEMBL_parent:'+r['parent_chembl_id'])
   e=self.entities[mid];self.parent_ids[mid]=r['parent_chembl_id']
   if mid not in self.base_entities:
    e['split']=None;e['historical_exposure']='not_in_E21_project_reference'
   e['independent_group_verified']=True;e['molecule_type']=r['molecule_type']
   e['pubchem_cids']=sorted(set(str(c) for c in e['pubchem_cids'])|{str(r['CID'])})
   ev=dict(url='https://www.ebi.ac.uk/chembl/explore/compound/'+r['chembl_id'],
    field='PubChem computed full InChIKey + indexed ChEMBL structure, phase and parent',
    quote={k:r[k] for k in ['CID','chembl_id','preferred_name','full_inchikey','parent_chembl_id','max_phase']},
    raw_path='data/chembl_37.db',property_assets='data/external/multilingual_e2_2_v1/identifier_crosswalk_assets.json',
    bulk_name_is_not_identity_proof=True)
   aliases=[dict(name=r['preferred_name'],type='PREFERRED_NAME',id=r['chembl_id'])]+r['synonyms']
   for a in aliases:
    name=a['name']
    if not name or declared_other_language(a['type']) or valid_cas(name):continue
    if re.search(r'[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]',name):continue
    if re.fullmatch(r'(?:CHEMBL\d+|CHEBI:\d+|CID\d+|SID\d+)',name):continue
    self.add_claim(mid,name,'en','ChEMBL37_E22_structure_crosswalk',str(a['id']),
      dict(ev,field='literal ChEMBL preferred name/synonym after full-structure crosswalk',quote=name),
      'reference_alias','ChEMBL_CC_BY_SA_3',True,a['type'])
   self.stats['indexed_pharmaceutical_reference_rows']+=1
  for r in read_jsonl(self.out/'processed/identifier_crosswalks.jsonl'):
   mid=r['existing_molecule_id']
   if mid:self.entities[mid]['pubchem_cids']=sorted(set(str(c) for c in self.entities[mid]['pubchem_cids'])|{str(r['PubChem_CID'])})
   self.xrefs.append(dict(source='PubChem_computed_full_structure',source_id=str(r['PubChem_CID']),
    molecule_id=mid,full_inchikey=r['full_inchikey'],confirmation_level=r['status'],
    names_automatically_confirmed=False))
  for r in read_jsonl(self.out/'processed/patsnap_alias_resolution.jsonl'):
   if not r['training_eligible']:continue
   mid=r['identifiers']['molecule_id']
   self.add_claim(mid,r['name'],'zh','PatSnap_individually_structurally_corroborated',r['source_record_id'],
    dict(url='https://huggingface.co/datasets/PatSnap/drug',field=r['source_field'],quote=r['name'],
      identifiers=r['identifiers'],evidence=r['provenance']),
    'individually_attested_same_CID_full_structure','PatSnap_CC_BY_4',True)

 def finalize_groups(self):
  super().finalize_groups()
  # Derived equivalents are exclusion keys, never new labels or identity merges.
  equivalents=defaultdict(set);name_keys={}
  for n in self.names.values():
   if not n['supervision_eligible']:continue
   keys=search_keys(n['original_name'],n['language']);name_keys[n['name_id']]=keys
   for key in keys:
    if len(key)>1:equivalents[key].add(n['molecule_id'])
  ambiguous={key:mids for key,mids in equivalents.items() if len(mids)>1}
  cross_split={key:mids for key,mids in ambiguous.items() if len({self.entities[m]['split'] for m in mids})>1}
  historical_keys=set()
  with (self.root/'data/processed/aliases_clean.csv').open(encoding='utf-8-sig',newline='') as f:
   for r in csv.DictReader(f):historical_keys.update(search_keys(r['synonym']))
  oldmeta=self.root/'data/external/international_v2/processed/records.jsonl'
  with oldmeta.open('rb') as f:
   for raw in f:
    if b'"split": "holdout"' in raw:continue
    r=json.loads(raw);historical_keys.update(search_keys(r['original_name'],r['language']))
  quarantine=set()
  for n in self.names.values():
   keys=name_keys.get(n['name_id'],())
   if n['split']=='Test' and historical_keys.intersection(keys):quarantine.add(n['group_id'])
   if any(key in cross_split for key in keys):
    n['known_conflicts']=sorted(set(n['known_conflicts']+['E22_equivalent_alias_across_identity_splits']))
    n['supervision_eligible']=False;self.stats['aliases_quarantined_equivalent_cross_split']+=1
  for e in self.entities.values():
   if e['group_id'] in quarantine:e['split']='Quarantine'
  for n in self.names.values():
   n['split']=self.entities[n['molecule_id']]['split']
   if n['split']=='Quarantine':n['supervision_eligible']=False
  for link in self.links:link['supervision_eligible'] &= self.names[link['name_id']]['supervision_eligible']
  self.stats['Test_groups_quarantined_equivalent_historical_exposure']=len(quarantine)
  write_jsonl(self.processed/'equivalence_conflicts.jsonl',(dict(exclusion_key=k,molecule_ids=sorted(v),
    splits=sorted({self.entities[m]['split'] for m in v}),identity_merge=False) for k,v in sorted(cross_split.items())))
  atomic_json(self.out/'equivalence_audit.json',dict(keys=len(equivalents),cross_split_equivalent_keys=len(cross_split),
    quarantined_Test_groups=sorted(quarantine),historical_equivalence_keys=len(historical_keys),
    frozen_holdout_labels_opened=False,transformations_are_gold_aliases=False))

 def save_registry(self):
  super().save_registry()
  path=self.out/'registry_manifest.json';m=read_json(path)
  m['code']['src/entity_matching/e2_2_dataset.py']=sha256_file(self.root/'src/entity_matching/e2_2_dataset.py')
  m['code']['src/entity_matching/e2_2_identity.py']=sha256_file(self.root/'src/entity_matching/e2_2_identity.py')
  m['files']['processed/equivalence_conflicts.jsonl']=sha256_file(self.processed/'equivalence_conflicts.jsonl')
  atomic_json(path,m)
