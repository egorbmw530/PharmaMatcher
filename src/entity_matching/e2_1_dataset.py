"""E2.1 evidence registry, exact identifiers, conservative split/identity gates.

Reuses immutable E2 processing primitives, never edits E2 inputs or trains models.
Products, herbal preparations and community assertions retain their own scopes.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import sqlite3
import time
import zipfile
import io
import inspect

from .e2_dataset import (Registry, UnionFind, KEY_RE, LANGUAGES, TRAIN_SPLITS,
    read_json, read_jsonl, write_jsonl, write_csv, exact_key, new_split,
    valid_cas, declared_other_language, tfda_identity_candidate, is_research_code)
from .integrity import normalize_name, sha256_file
from .storage import atomic_json, digest_json
from .team_audit_io import norm, digest


def definition_name(html):
    """Literal first chemical definition only, not impurities or a prose mixture."""
    from bs4 import BeautifulSoup, SoupStrainer
    soup=BeautifulSoup(html,'html.parser',parse_only=SoupStrainer('div',id='news-detail-to-print'))
    found=False;answer=None
    for p in soup.find_all('p'):
        text=re.sub(r'\s+',' ',p.get_text(' ',strip=True)).strip()
        if not text:continue
        if 'ОПРЕДЕЛЕНИЕ' in text:
            found=True;text=text.split('ОПРЕДЕЛЕНИЕ',1)[1].strip()
            if not text:continue
        elif not found:continue
        if text:
            if 8<=len(text)<=400 and re.search(r'[А-Яа-я]',text) and not re.search(r'содерж|смесь|получ|представля|изготавли|должн|менее|более|примес|субстанци|испытан|растворим|описание|свойства|м\.м\.|%',text,re.I):
                answer=text.rstrip(' .;:')
            break
    soup.decompose()
    return answer


class E21Registry(Registry):
    def __init__(self,root,cfg):
        self.root=Path(root);self.cfg=cfg;self.config=cfg
        self.out=self.root/cfg['output'];self.normal=self.out/'normalized';self.processed=self.out/'processed'
        self.processed.mkdir(parents=True,exist_ok=True);(self.out/'cache').mkdir(exist_ok=True)
        self.base=self.root/cfg['base_dataset'];self.base_manifest=read_json(self.base/'manifest.json')
        self.entities={x['molecule_id']:x for x in read_jsonl(self.base/'processed/molecules.jsonl')}
        self.names={x['name_id']:x for x in read_jsonl(self.base/'processed/names.jsonl')}
        self.base_entities=set(self.entities);self.base_names=set(self.names)
        self.links=[];self.xrefs=[];self.relations=[];self.source_conflicts=[];self.stats=Counter()
        self.by_key=defaultdict(set);self.chembl={};self.by_english=defaultdict(set);self.by_cas=defaultdict(set)
        self.parent_ids={};self.historical_record_ids=set();self.new_source_counts=Counter()
        self.original_splits={m:e['split'] for m,e in self.entities.items()}
        self.identity_redirects={}
        self.protected={c for e in self.entities.values() if e['split'] in {'ProtectedHistorical','HistoricalTest'} for c in e['chembl_ids']}
        for mid,e in self.entities.items():
            if e['full_inchikey']:self.by_key[e['full_inchikey']].add(mid)
            for cid in e['chembl_ids']:self.chembl[cid]=mid
        tiers={'reference_alias','exact_dictionary_preferred_name_full_structure','primary_reference_binding','official_single_substance_exact_reference'}
        for n in self.names.values():
            if n['language']=='en' and not n['known_conflicts'] and tiers.intersection(n['confirmation_levels']):
                self.by_english[exact_key(n['original_name'])].add(n['molecule_id'])
        self.legacy_conflicts=set(read_json(self.root/'data/external/international_v2/processed/conflicts.json'))
        self.kegg={x['entry_id']:x for x in read_jsonl(self.normal/'kegg_entities.jsonl')}
        self.kegg_names=list(read_jsonl(self.normal/'kegg_names.jsonl'))
        self.licenses=read_json(self.root/cfg['audit_cache']/'source_policies.json')

    def add_claim(self,mid,name,lang,source,sid,ev,tier,license_id,eligible=False,name_type='ingredient_name',reason=''):
        nid=self.add_name(mid,name,lang,source,sid,ev,tier,license_id,eligible,name_type,reason)
        if nid:self.stats['new_source_name_assertions:'+source]+=1
        return nid

    def load_context_index(self):
        path=self.root/'data/extended/stage_d_v1/chembl_context.jsonl'
        signature=self.base_manifest['inputs'][path.relative_to(self.root).as_posix()]
        cache=self.out/'cache/reference_context.json'
        if cache.exists():
            saved=read_json(cache)
            if saved['input_sha256']==signature:
                self.parent_ids=saved['parents'];self.by_cas.update({k:set(v) for k,v in saved['cas'].items()});return
        h=hashlib.sha256()
        with path.open('rb') as f:
            for line in f:
                h.update(line);r=json.loads(line);mid=self.chembl.get(r['chembl_id'])
                if not mid:continue
                self.parent_ids[mid]=r['identity_metadata'].get('parent_id') or r['chembl_id']
                for alias in r['synonyms']:
                    name=alias['synonyms']
                    if valid_cas(name):self.by_cas[name].add(mid)
        assert h.hexdigest()==signature,'Historical reference context changed'
        atomic_json(cache,dict(input_sha256=signature,parents=self.parent_ids,cas={k:sorted(v) for k,v in self.by_cas.items()}))

    def extend_local_reference(self):
        """Indexed preferred-name lookup; structure/parent from read-only ChEMBL37.

        All labels used for discovery are source-provided English ingredient
        names, never synthesized translations or dose-form-stripped product names.
        """
        self.load_context_index()
        query_names=set()
        for n in self.kegg_names:
            if n['language']=='en' and n['molecular_candidate']:
                query_names.add(n['name'])
        for r in read_jsonl(self.normal/'tfda_current_permits.jsonl'):
            if r['kind']=='原料藥':
                for text in [r['en'],r['ingredients']]:
                    if text and ';;' not in text:query_names.add(text)
        for r in read_jsonl(self.normal/'yuanyanyao_records.jsonl'):
            if r['explicit_english_inn']:query_names.add(r['explicit_english_inn'])
        query_names={variant for text in query_names if 1<len(text)<=255 for variant in (text,text.upper(),text.lower(),text.title())}
        db=self.root/'data/chembl_37.db';stat=db.stat();db_meta=dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        signature=digest_json([sorted(query_names),db_meta,self.base_manifest['fingerprint']])
        cache=self.out/'cache/chembl_extension.json'
        if cache.exists() and read_json(cache)['signature']==signature:
            saved=read_json(cache);rows=saved['records'];qmeta=saved['query_audit']
        else:
            conn=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
            conn.execute('PRAGMA query_only=ON');conn.execute('PRAGMA cache_size=-8192')
            rows=[];names=sorted(query_names);start=time.perf_counter()
            plan=conn.execute('EXPLAIN QUERY PLAN SELECT molregno FROM molecule_dictionary WHERE pref_name IN (?)',(names[0],)).fetchall()
            smoke=conn.execute('SELECT chembl_id,pref_name FROM molecule_dictionary WHERE pref_name=?',(names[0],)).fetchall()
            smoke_seconds=time.perf_counter()-start
            sql='''SELECT md.chembl_id,md.pref_name,cs.standard_inchi_key,
                   COALESCE(parent.chembl_id,md.chembl_id),md.molecule_type,md.molregno
                   FROM molecule_dictionary md JOIN compound_structures cs ON cs.molregno=md.molregno
                   LEFT JOIN molecule_hierarchy mh ON mh.molregno=md.molregno
                   LEFT JOIN molecule_dictionary parent ON parent.molregno=mh.parent_molregno
                   WHERE md.pref_name IN ('''
            found=set()
            try:
                for at in range(0,len(names),400):
                    batch=names[at:at+400]
                    found.update(conn.execute(sql+','.join('?' for _ in batch)+')',batch).fetchall())
                for cid,name,key,parent,kind,molregno in sorted(found):
                    if not KEY_RE.fullmatch(key):continue
                    aliases=[]
                    if cid not in self.chembl:
                        aliases=[dict(name=n,type=t,id=sid) for n,t,sid in conn.execute('SELECT synonyms,syn_type,molsyn_id FROM molecule_synonyms WHERE molregno=? ORDER BY molsyn_id',(molregno,))]
                    rows.append(dict(cid=cid,name=name,key=key,parent=parent,kind=kind,molregno=molregno,aliases=aliases))
            finally:conn.close()
            qmeta=dict(query_plan=plan,smoke_rows=len(smoke),smoke_seconds=smoke_seconds,queries=len(names),
                full_seconds=time.perf_counter()-start,sqlite_read_only=True,sqlite=db_meta)
            atomic_json(cache,dict(signature=signature,records=rows,query_audit=qmeta))
        self.stats['new_ChEMBL_IDs']=0
        for r in rows:
            if r['cid'] in self.chembl:continue
            parent_mid=self.chembl.get(r['parent']);parent_entity=self.entities.get(parent_mid)
            mid=self.entity('ChEMBL',r['cid'],r['key'],r['cid'],group=parent_entity['group_id'] if parent_entity else 'ChEMBL_parent:'+r['parent'])
            e=self.entities[mid];self.parent_ids[mid]=r['parent']
            if mid not in self.base_entities:
                e['historical_exposure']='not_in_E2_project_reference';e['split']=None
            e['identity_status']='identified_reference';e['independent_group_verified']=True;e['molecule_type']=r['kind']
            ev=dict(url='https://www.ebi.ac.uk/chembl/explore/compound/'+r['cid'],field='indexed pref_name + full InChIKey + parent',
                quote=dict(chembl_id=r['cid'],name=r['name'],full_inchikey=r['key'],parent_id=r['parent']),
                raw_path='data/chembl_37.db',database_stat=qmeta['sqlite'],full_28GB_hash_not_computed=True)
            self.add_claim(mid,r['name'],'en','ChEMBL37_E21_indexed',r['cid'],ev,'exact_preferred_name_full_structure','ChEMBL_CC_BY_SA_3',True,'PREFERRED_NAME')
            for a in r['aliases']:
                if declared_other_language(a['type']) or re.search(r'[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]',a['name']):continue
                self.add_claim(mid,a['name'],'en','ChEMBL37_E21_indexed',str(a['id']),dict(ev,field='molecule_synonyms',quote=a['name']),
                    'reference_alias','ChEMBL_CC_BY_SA_3',True,a['type'])
                if valid_cas(a['name']):self.by_cas[a['name']].add(mid)
            self.stats['new_ChEMBL_IDs']+=1
        atomic_json(self.out/'local_reference_query_audit.json',qmeta)

    def map_kegg(self):
        self.kegg_mid={};conflicts=[]
        names_by_id=defaultdict(list)
        for n in self.kegg_names:names_by_id[n['entry_id']].append(n)
        license_ready=self.licenses['local_equals_official_archive'] and self.licenses.get('local_en_equals_official_archive',False)
        for did,r in self.kegg.items():
            if r['scope']!='single_substance_source_record' or r['version_disagreements']:
                self.stats['KEGG_non_molecular_or_conflicting_entries']+=1;continue
            cas_ids=set().union(*(self.by_cas.get(c,set()) for c in r['xrefs']['CAS'])) if r['xrefs']['CAS'] else set()
            en_ids=set()
            for n in names_by_id[did]:
                if n['language']=='en' and n['molecular_candidate']:
                    m=self.unique_english(n['name'])
                    if m:en_ids.add(m)
            candidates=cas_ids|en_ids
            if len(candidates)==1:
                mid=next(iter(candidates));eligible=license_ready
                tier='JST_D_number_parallel_names_exact_reference_binding'
                self.stats['KEGG_resolved_entries']+=1
            else:
                mid=self.entity('KEGG_DRUG',did,status='source_attested_no_full_structure',split='ReviewOnly')
                eligible=False;tier='provider_D_number_unresolved_project_identity'
                if candidates:
                    self.source_conflicts.append(dict(source='KEGG',source_id=did,cas_mids=sorted(cas_ids),english_mids=sorted(en_ids),action='exclude_from_supervision'))
                self.stats['KEGG_unresolved_entries']+=1
            self.kegg_mid[did]=mid
            if eligible:
                for cas in r['xrefs']['CAS']:
                    if valid_cas(cas):self.by_cas[cas].add(mid)
            self.xrefs.append(dict(source='JST_NBDC_KEGG_archive',source_id=did,molecule_id=mid,
                identifiers=r['xrefs'],evidence=r['evidence'],confirmation_level=tier,
                reference_identity_unambiguous=eligible,pubchem_SID_is_CID=False))
            for n in names_by_id[did]:
                if n['language'] not in {'en','ja','zh','ru'} or not n['molecular_candidate']:continue
                ev=dict(url='https://dbarchive.biosciencedbc.jp/jp/kegg-medicus/data-1.html',
                    local_name_evidence=n['evidence'],D_number=did,field='same D-number / original name',quote=n['original_name'],
                    international_identifiers=r['xrefs'],parallel_versions=r['language_versions'])
                self.add_claim(mid,n['name'],n['language'],'JST_NBDC_KEGG_archive',did,ev,tier,'JST_NBDC_CC_BY_SA_4',eligible,
                    'official_nomenclature_name' if n['annotation'] else 'provider_generic_alias',
                    reason='' if eligible else 'identity_or_license_not_confirmed')

    def map_tfda(self):
        extra=read_json(self.root/'data/external/multilingual_e2_v1/additional_assets.json')['tfda_ingredients_zip']
        old_ingredients=defaultdict(set)
        with zipfile.ZipFile(self.root/extra['path']) as z:
            with z.open(z.namelist()[0]) as f:
                for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')):old_ingredients[r['許可證字號']].add(r['成分名稱'])
        seen=set()
        for r in read_jsonl(self.normal/'tfda_current_permits.jsonl'):
            parts=set(p.strip() for p in r['ingredients'].split(';;') if p.strip())
            ingredients=parts or old_ingredients[r['source_id']]
            row={'許可證種類':r['kind'],'中文品名':r['zh'],'英文品名':r['en']}
            english,reason=tfda_identity_candidate(row,ingredients)
            if not english:continue
            mid=self.unique_english(english)
            if not mid:continue
            key=(r['source_id'],r['zh'],english)
            if key in seen:continue
            seen.add(key)
            ev=dict(url='https://data.gov.tw/dataset/9122',raw_path=r['source_path'],raw_sha256=r['source_sha256'],
                field='raw substance single declared ingredient',quote=r['evidence_quote'],row=r['source_row'],
                ingredient_source='current declared main ingredient' if parts else extra['provenance']['url'],
                inherited_ingredient_snapshot_sha256=None if parts else extra['provenance']['sha256'])
            for name,lang in [(r['zh'],'zh'),(english,'en')]:
                self.add_claim(mid,name,lang,'TFDA_E21_current_permits',r['source_id'],ev,
                    'official_single_substance_exact_reference','Taiwan_OGDL_1',True)
            self.stats['TFDA_current_bound_claims']+=1

    def map_team_and_ru(self):
        definition_path=self.out/'cache/ru_chemical_definitions.json'
        definitions=read_json(definition_path) if definition_path.exists() else {}
        extractor_version=digest(inspect.getsource(definition_name))
        self.ru_canonical=defaultdict(set)
        for n in self.names.values():
            if n['language']=='ru' and 'official_header_CAS_reference' in n['confirmation_levels'] and self.entities[n['molecule_id']]['chembl_ids']:
                self.ru_canonical[normalize_name(n['original_name'])].add(n['molecule_id'])
        self.ru_support=[]
        for r in read_jsonl(self.base/'processed/source_crosswalks.jsonl'):
            if r['source']!='RU_pharmacopoeia_monograph':continue
            cas=r['evidence'].get('cas_header_only',[])
            candidates=self.by_cas.get(cas[0],set()) if len(cas)==1 else set()
            if len(candidates)!=1:continue
            mid=next(iter(candidates));old_mid=r['molecule_id']
            if old_mid!=mid and self.entities[old_mid]['identity_namespace']=='RU_pharmacopoeia_XV':
                self.identity_redirects[old_mid]=mid
                self.entities[old_mid]['canonical_molecule_id']=mid
                self.entities[old_mid]['entity_type']='resolved_source_alias'
            prior=[n for n in self.names.values() if n['molecule_id']==old_mid and n['language']=='ru']
            for n in prior:
                self.ru_canonical[normalize_name(n['original_name'])].add(mid)
                ev=dict(url=r['source_id'],field='monograph heading CAS + literal Russian title',quote=n['original_name'],
                    original_monograph_evidence=r['evidence'],CAS=cas,reference_binding='unique KEGG CAS + exact English reference identity')
                self.add_claim(mid,n['original_name'],'ru','RU_monograph_E21_CAS',r['source_id'],ev,
                    'official_RU_header_CAS_exact_KGG_reference','RU_pharmacopoeia_reuse_pending',False,
                    reason='commercial_reuse_pending')
            raw=r['evidence'].get('raw_path')
            if raw:
                cache_key=digest([r['evidence']['raw_sha256'],extractor_version])
                if cache_key not in definitions:
                    definitions[cache_key]=definition_name((self.root/raw).read_bytes())
                chemical=definitions[cache_key]
                if chemical and normalize_name(chemical) not in {normalize_name(n['original_name']) for n in prior}:
                    self.add_claim(mid,chemical,'ru','RU_monograph_E21_CAS',r['source_id'],
                        dict(url=r['source_id'],field='first chemical definition paragraph',quote=chemical,CAS=cas,
                             raw_path=raw,raw_sha256=r['evidence']['raw_sha256']),
                        'official_RU_chemical_definition_same_header_CAS','RU_pharmacopoeia_reuse_pending',False,
                        'official_chemical_definition_name',reason='commercial_reuse_pending')
                    self.stats['RU_literal_chemical_definition_names']+=1
            self.ru_support.append(dict(name=prior[0]['original_name'] if prior else '',molecule_id=mid,CAS=cas,
                evidence=r['evidence'],confirmation='primary_RU_CAS_and_KEGG_reference_bridge'))
        atomic_json(definition_path,definitions)
        team_targets={}
        for r in read_jsonl(self.normal/'team_name_claims.jsonl'):
            if r['is_synthetic']:continue
            preferred=r['preferred_name'];mid=self.unique_english(preferred)
            # Do not erase the explicit source warning present in another copy.
            name=r['name'];flagged=r['flags'] or 'SMT112' in name or 'протокол' in name.lower()
            if flagged:
                self.relations.append(dict(relation='unconfirmed_code_protocol_or_related_form',name=name,
                    preferred_name=preferred,flags=r['flags'],evidence=r['evidence'],identity_label=None));continue
            if r['name_type']=='brand_product' or r['language']=='zh_claim' or name in {'Hernexeos','Zegfrovy','Ibtrozi','Emrelis','Datroway','Датровэй'}:
                self.relations.append(dict(relation='brand_product_to_ingredient_claim',molecule_id=mid,
                    original_name=name,preferred_name=preferred,evidence=r['evidence'],identity_label=None));continue
            if not mid:continue
            lang='en' if r['language']=='en_reference_convention' else r['language']
            if lang not in LANGUAGES:continue
            name_ref=self.unique_english(name) if lang=='en' else None
            eligible=lang=='en' and name_ref==mid and not flagged
            tier='team_alias_already_attested_in_reference' if eligible else 'team_molecular_name_claim_unverified'
            self.add_claim(mid,name,lang,'project_team_materials',r['claim_id'],dict(url='local://'+r['evidence']['local_source'],**r['evidence']),
                tier,'project_internal_claims_no_external_rights_grant',eligible,r['name_type'],
                reason='' if eligible else 'primary_identity_or_language_attestation_pending')
            if lang=='ru':team_targets[normalize_name(name)]=mid
        for r in read_jsonl(self.normal/'grls_inn_names.jsonl'):
            matches=self.ru_canonical.get(normalize_name(r['name']),set())
            if len(matches)==1:
                mid=next(iter(matches));tier='GRLS_RU_name_plus_prior_monograph_CAS_reference';self.stats['RU_primary_name_with_CAS_bridge']+=1
                self.ru_support.append(dict(name=r['name'],molecule_id=mid,evidence=r['evidence_samples'],confirmation=tier))
            elif normalize_name(r['name']) in team_targets:
                mid=team_targets[normalize_name(r['name'])];tier='GRLS_RU_name_plus_team_English_claim';self.stats['RU_team_corroboration_only']+=1
            else:
                mid=self.entity('GRLS_INN_label',normalize_name(r['name']),kind='source_INN_scope_unverified',
                    status='official_INN_label_no_international_identity',split='ReviewOnly');tier='official_RU_INN_label_identity_unresolved'
            self.add_claim(mid,r['name'],'ru','GRLS_2026_11_30',digest(r['normalized_name'])[:20],
                dict(url='https://grls.rosminzdrav.ru/',field='explicit INN field J',quote=r['name'],
                    evidence_samples=r['evidence_samples'],registration_ids=r['registration_ids']),
                tier,'GRLS_commercial_reuse_pending',False,'INN_source_name',reason='commercial_rights_and_identity_gates')
        # Community original Chinese generic strings are retained as claims,
        # never inferred by stripping English dosage forms or by brand matching.
        for r in read_jsonl(self.normal/'yuanyanyao_records.jsonl'):
            inn=r['explicit_english_inn'];cn=r['metadata'].get('genericName')
            mid=self.unique_english(inn) if inn else None
            if not mid:mid=self.entity('yuanyanyao_generic_claim',str(r['source_id']),status='community_product_generic_claim',split='ReviewOnly')
            if cn:
                self.add_claim(mid,cn,'zh','yuanyanyao_community',r['source_id'],
                    dict(url='https://github.com/dongzhenye/yuanyanyao',field='genericName / explicit WHO INN only',
                        quote=dict(genericName=cn,explicit_INN=inn),source_member=r['source_path'],
                        member_sha256=r['member_sha256'],registration_conflict=r['registration_conflict']),
                    'community_generic_name_claim_not_primary_verified','yuanyanyao_CC_BY_SA_4',False,
                    reason='no_independent_primary_identity_confirmation')
            self.relations.append(dict(relation='community_product_and_generic_claim',source_id=r['source_id'],
                genericName=cn,productName=r['metadata'].get('productName'),brandName=r['metadata'].get('brandName'),
                productNameEn=r['metadata'].get('productNameEn'),molecule_id=mid,identity_label=None,
                source_member=r['source_path'],registration_conflict=r['registration_conflict']))

    def exposure_hashes(self):
        corpus=self.root/'data/external/international_v2/processed/records.jsonl'
        expected=self.base_manifest['inputs'][corpus.relative_to(self.root).as_posix()]
        path=self.out/'cache/historical_name_exposure.json'
        alias_expected=self.base_manifest['inputs']['data/processed/aliases_clean.csv']
        if path.exists() and read_json(path).get('aliases_sha256')==alias_expected and read_json(path)['source_sha256']==expected:
            return set(read_json(path)['hashes'])
        hashes={digest(normalize_name(n['original_name'])) for n in self.names.values() if n['name_id'] in self.base_names}
        h=hashlib.sha256()
        with corpus.open('rb') as f:
            for raw in f:
                h.update(raw)
                if b'"split": "holdout"' in raw:continue
                r=json.loads(raw);hashes.add(digest(normalize_name(r['original_name'])))
        assert h.hexdigest()==expected,'Historical corpus changed'
        alias_path=self.root/'data/processed/aliases_clean.csv'
        with alias_path.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):hashes.add(digest(normalize_name(r['synonym'])))
        assert sha256_file(alias_path)==alias_expected
        atomic_json(path,dict(source_sha256=expected,aliases_sha256=alias_expected,hashes=sorted(hashes),holdout_names_used=False))
        return hashes

    def finalize_groups(self):
        exposed=self.exposure_hashes();u=UnionFind(self.entities)
        groups={};connectivity={};parents={}
        for mid,e in self.entities.items():
            for index,key in [(groups,e['group_id']),
                (connectivity,e['full_inchikey'][:14] if e['full_inchikey'] else None),
                (parents,self.parent_ids.get(mid))]:
                if not key:continue
                if key in index:u.union(mid,index[key])
                else:index[key]=mid
        for old,new in self.identity_redirects.items():u.union(old,new)
        comps=defaultdict(list)
        for mid in self.entities:comps[u.find(mid)].append(mid)
        known_exposed_mids={n['molecule_id'] for n in self.names.values() if digest(normalize_name(n['original_name'])) in exposed}
        new_alias_exposed_mids={n['molecule_id'] for n in self.names.values()
            if n['name_id'] not in self.base_names and digest(normalize_name(n['original_name'])) in exposed}
        for mids in comps.values():
            old={self.original_splits[m] for m in mids if m in self.original_splits and self.original_splits[m] not in {'ReviewOnly'}}
            old_groups={self.entities[m]['group_id'] for m in mids if m in self.base_entities}
            gid=next(iter(old_groups)) if len(old_groups)==1 else 'G21-'+digest(sorted(mids))[:24]
            if 'ProtectedHistorical' in old:split='ProtectedHistorical'
            elif 'HistoricalTest' in old:split='HistoricalTest'
            elif len(old)>1 or 'Quarantine' in old:split='Quarantine'
            elif old:split=next(iter(old))
            elif all(self.entities[m]['independent_group_verified'] and self.entities[m]['entity_type']=='molecular_substance' for m in mids):split=new_split(gid)
            else:split='ReviewOnly'
            if split=='Test' and not set(mids).intersection(self.base_entities) and set(mids).intersection(known_exposed_mids):split='Quarantine'
            # A frozen E2 group can gain an alias already seen by historical
            # training. Quarantine the E2.1 overlay group as well; do not assume
            # a new source/language makes this old Test identity independent.
            if split=='Test' and set(mids).intersection(new_alias_exposed_mids):
                split='Quarantine';self.stats['Test_groups_quarantined_new_alias_exposure']+=1
            for m in mids:self.entities[m]['group_id']=gid;self.entities[m]['split']=split
        alias_mids=defaultdict(set)
        for n in self.names.values():alias_mids[n['normalized_name']].add(self.identity_redirects.get(n['molecule_id'],n['molecule_id']))
        conflicts={k:sorted(v) for k,v in alias_mids.items() if len(v)>1}
        for n in self.names.values():
            e=self.entities[n['molecule_id']];n['group_id']=e['group_id'];n['split']=e['split']
            if n['normalized_name'] in conflicts:n['known_conflicts']=sorted(set(n['known_conflicts']+['E21_normalized_name_multiple_entities']))
            if n['normalized_name'] in self.legacy_conflicts:n['known_conflicts']=sorted(set(n['known_conflicts']+['historical_D8_conflict_not_adjudicated']))
            if n['known_conflicts'] or n['split'] not in TRAIN_SPLITS:n['supervision_eligible']=False
            n['evidence_links']=sorted(set(n['evidence_links']));n['confirmation_levels']=sorted(set(n['confirmation_levels']))
        for link in self.links:
            link['source_supervision_eligible']=link['supervision_eligible'];link['supervision_eligible'] &= self.names[link['name_id']]['supervision_eligible']
        write_jsonl(self.processed/'conflicts.jsonl',(dict(normalized_name=k,molecule_ids=v) for k,v in sorted(conflicts.items())))

    def save_registry(self):
        self.finalize_groups()
        by_entity=defaultdict(lambda:defaultdict(list))
        for n in self.names.values():by_entity[n['molecule_id']][n['language']].append(n['name_id'])
        for mid,e in self.entities.items():
            e['names_by_language']={l:sorted(by_entity[mid][l]) for l in LANGUAGES}
            e['research_code_name_ids']=sorted(n for l in LANGUAGES for n in by_entity[mid][l] if is_research_code(self.names[n]))
            for k in ['chembl_ids','pubchem_cids','rxnorm_cuis','source_identifiers','known_conflicts']:e[k]=sorted(set(e[k]))
        write_jsonl(self.processed/'molecules.jsonl',(self.entities[k] for k in sorted(self.entities)))
        write_jsonl(self.processed/'names.jsonl',(self.names[k] for k in sorted(self.names)))
        overlay={l['link_id']:l for l in self.links}
        def all_links():
            seen=set()
            for link in read_jsonl(self.base/'processed/name_identity_links.jsonl'):
                if link['link_id'] in overlay:continue
                link['source_supervision_eligible']=link.get('source_supervision_eligible',link['supervision_eligible'])
                link['supervision_eligible'] &= self.names[link['name_id']]['supervision_eligible']
                seen.add(link['link_id']);yield link
            for k in sorted(overlay):yield overlay[k]
        write_jsonl(self.processed/'name_identity_links.jsonl',all_links())
        write_jsonl(self.processed/'source_crosswalks.jsonl',self.xrefs)
        write_jsonl(self.processed/'non_identity_product_relations.jsonl',self.relations)
        write_jsonl(self.processed/'source_identity_conflicts.jsonl',self.source_conflicts)
        write_jsonl(self.processed/'explicit_identifier_redirects.jsonl',(dict(source_molecule_id=k,canonical_molecule_id=v,evidence='primary monograph header CAS matched a unique KEGG/reference molecular identity') for k,v in sorted(self.identity_redirects.items())))
        write_jsonl(self.processed/'RU_CAS_identity_supported_license_pending.jsonl',self.ru_support)
        atomic_json(self.out/'registry_summary.json',dict(entities=len(self.entities),names=len(self.names),
            base_entities=len(self.base_entities),base_names=len(self.base_names),new_entity_records=len(set(self.entities)-self.base_entities),
            new_name_records=len(set(self.names)-self.base_names),statistics=dict(self.stats),source_conflicts=len(self.source_conflicts),
            project_human_gold=0,model_calls=0,test_evaluations=0))
        # Only files owned by this stage: later pairs/audit layers must not
        # change the registry manifest on a subsequent identical build.
        owned={'molecules','names','name_identity_links','source_crosswalks',
            'non_identity_product_relations','source_identity_conflicts',
            'explicit_identifier_redirects','RU_CAS_identity_supported_license_pending','conflicts'}
        files={p.relative_to(self.out).as_posix():sha256_file(p) for p in sorted(self.processed.glob('*.jsonl')) if p.stem in owned}
        atomic_json(self.out/'registry_manifest.json',dict(seed=567,files=files,parent_fingerprint=self.base_manifest['fingerprint'],
            config=self.cfg,code={p.relative_to(self.root).as_posix():sha256_file(p) for p in [self.root/'src/entity_matching/e2_1_dataset.py',self.root/'src/entity_matching/team_audit_io.py']},
            normalization_manifest_sha256=sha256_file(self.out/'normalization_manifest.json')))
