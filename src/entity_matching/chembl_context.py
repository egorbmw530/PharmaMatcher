"""Потоковый read-only аудит ChEMBL; контекст молекулы не есть контекст запроса."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import pandas as pd
from .integrity import sha256_file
from .storage import atomic_json

TABLES = ('molecule_dictionary', 'molecule_synonyms', 'compound_structures', 'molecule_hierarchy',
          'drug_mechanism', 'drug_indication', 'target_dictionary', 'target_components',
          'component_sequences', 'mechanism_refs', 'indication_refs', 'version')


def readonly_connection(path):
    connection = sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA query_only=ON')
    connection.execute('PRAGMA cache_size=-32768')
    connection.execute('PRAGMA temp_store=FILE')
    return connection


def rows(connection, sql, parameters=()):
    return [dict(row) for row in connection.execute(sql, parameters)]


def grouped(connection, sql, key):
    output = defaultdict(list)
    for row in connection.execute(sql):
        value = dict(row); output[value[key]].append(value)
    return output


def export_context(root, out):
    root, out = Path(root), Path(out); out.mkdir(parents=True, exist_ok=True)
    if (out/'freeze_manifest.json').exists():
        raise FileExistsError('Датасет заморожен: используйте новый --output для новой версии')
    db = root/'data/chembl_37.db'; before = db.stat()
    c = readonly_connection(db)
    schema = {table:dict(columns=rows(c, 'PRAGMA table_info('+table+')'),
                        foreign_keys=rows(c, 'PRAGMA foreign_key_list('+table+')'),
                        indexes=rows(c, 'PRAGMA index_list('+table+')')) for table in TABLES}
    atomic_json(out/'chembl_schema.json', schema)
    version = rows(c, 'SELECT * FROM version')
    total = c.execute('SELECT COUNT(*) FROM molecule_dictionary').fetchone()[0]
    totals = dict(total_molecules=total)
    for name, sql in {
        'mechanism_text_molecules': "SELECT COUNT(DISTINCT molregno) FROM drug_mechanism WHERE trim(coalesce(mechanism_of_action,''))<>''",
        'mechanism_rows_molecules': 'SELECT COUNT(DISTINCT molregno) FROM drug_mechanism',
        'target_molecules': 'SELECT COUNT(DISTINCT d.molregno) FROM drug_mechanism d JOIN target_dictionary t ON t.tid=d.tid',
        'indication_molecules': 'SELECT COUNT(DISTINCT molregno) FROM drug_indication',
        'multiple_targets_molecules': 'SELECT COUNT(*) FROM (SELECT molregno FROM drug_mechanism WHERE tid IS NOT NULL GROUP BY molregno HAVING COUNT(DISTINCT tid)>1)',
        'multiple_indications_molecules': 'SELECT COUNT(*) FROM (SELECT molregno FROM drug_indication GROUP BY molregno HAVING COUNT(DISTINCT mesh_id)>1)',
        'synonym_molecules': "SELECT COUNT(DISTINCT molregno) FROM molecule_synonyms WHERE trim(coalesce(synonyms,''))<>''",
        'structure_molecules': 'SELECT COUNT(*) FROM compound_structures',
        'hierarchy_molecules': 'SELECT COUNT(*) FROM molecule_hierarchy',
        'typed_molecules': "SELECT COUNT(*) FROM molecule_dictionary WHERE trim(coalesce(molecule_type,''))<>''",
        'preferred_name_molecules': "SELECT COUNT(*) FROM molecule_dictionary WHERE trim(coalesce(pref_name,''))<>''",
        'target_dictionary_records': 'SELECT COUNT(*) FROM target_dictionary',
        'target_component_links': 'SELECT COUNT(*) FROM target_components',
        'sequence_components': "SELECT COUNT(*) FROM component_sequences WHERE trim(coalesce(sequence,''))<>''",
        'accession_components': "SELECT COUNT(*) FROM component_sequences WHERE trim(coalesce(accession,''))<>''",
    }.items():
        print('D2 count', name, flush=True)
        totals[name] = c.execute(sql).fetchone()[0]
    # Небольшие контекстные таблицы; activities и assay data не читаются.
    mechanisms = grouped(c, 'SELECT * FROM drug_mechanism', 'molregno')
    indications = grouped(c, 'SELECT * FROM drug_indication', 'molregno')
    targets = {r['tid']:r for r in rows(c, 'SELECT * FROM target_dictionary')}
    components = grouped(c, '''SELECT tc.*,cs.component_type,cs.accession,cs.description,cs.organism,
        cs.db_source,cs.db_version,cs.sequence_md5sum,length(cs.sequence) AS sequence_length FROM target_components tc
        LEFT JOIN component_sequences cs ON cs.component_id=tc.component_id''', 'tid')
    mrefs = grouped(c, 'SELECT * FROM mechanism_refs', 'mec_id')
    irefs = grouped(c, 'SELECT * FROM indication_refs', 'drugind_id')
    clean = json.loads((root/'data/processed/molecules_clean.json').read_text(encoding='utf-8'))
    split = pd.read_csv(root/'data/training/siamese_splits.csv', dtype=str).set_index('molecule_id')
    selected_ids = sorted(set(x['molecule_id'] for x in clean)|set(split.index))
    data = []; stats = []
    export_path = out/'chembl_context.jsonl'
    with export_path.with_suffix('.pending').open('w', encoding='utf-8') as stream:
        for start in range(0, len(selected_ids), 400):
            ids = selected_ids[start:start+400]; placeholders = ','.join('?' for _ in ids)
            batch = rows(c, f'''SELECT m.molregno,m.chembl_id,m.pref_name,m.molecule_type,m.max_phase,
                p.chembl_id AS parent_id,s.standard_inchi_key,s.canonical_smiles
                FROM molecule_dictionary m LEFT JOIN molecule_hierarchy h ON h.molregno=m.molregno
                LEFT JOIN molecule_dictionary p ON p.molregno=h.parent_molregno
                LEFT JOIN compound_structures s ON s.molregno=m.molregno
                WHERE m.chembl_id IN ({placeholders}) ORDER BY m.chembl_id''', ids)
            regnos = [x['molregno'] for x in batch]
            syn = grouped(c, 'SELECT * FROM molecule_synonyms WHERE molregno IN ('+','.join(str(int(x)) for x in regnos)+')', 'molregno') if regnos else {}
            for m in batch:
                mr = m['molregno']; cid = m['chembl_id']; mecs = mechanisms.get(mr, []); inds = indications.get(mr, [])
                ts = sorted({x['tid'] for x in mecs if x['tid'] in targets})
                for x in mecs: x['references'] = mrefs.get(x['mec_id'], [])
                for x in inds: x['references'] = irefs.get(x['drugind_id'], [])
                context = dict(mechanism=[x for x in mecs if x['mechanism_of_action']],
                    targets=[dict(**targets[t], components=components.get(t, [])) for t in ts],
                    indications=inds, molecule_type=m['molecule_type'], developer=None, sponsor=None)
                group = str(split.loc[cid,'group_id']) if cid in split.index else None
                split_name = str(split.loc[cid,'split']) if cid in split.index else 'outside_original_split'
                value = dict(chembl_id=cid, preferred_name=m['pref_name'], synonyms=syn.get(mr, []),
                    context=context, missing={k:(v is None or v==[]) for k,v in context.items()},
                    identity_metadata=dict(parent_id=m['parent_id'], full_inchikey=m['standard_inchi_key'],
                        smiles=m['canonical_smiles'], group_id=group, split=split_name),
                    provenance=dict(source='local ChEMBL37 SQLite', tables=TABLES, record_id=cid,
                        molregno=mr, publication_date=None, release_creation_date=next(v['creation_date'] for v in version if v['name']=='ChEMBL_37'),
                        retrieved_at=datetime.now(timezone.utc).isoformat(), temporal_status='current_snapshot_not_strict_as_of',
                        context_role='canonical_candidate_only'))
                stream.write(json.dumps(value, ensure_ascii=False)+'\n')
                data.append(value)
                stats.append(dict(chembl_id=cid, split=split_name, group_id=group,
                    **{k:not v for k,v in value['missing'].items()}, synonyms=bool(syn.get(mr)),
                    structure=bool(m['standard_inchi_key']), parent=bool(m['parent_id']),
                    n_targets=len(ts), n_indications=len({x['mesh_id'] for x in inds})))
    export_path.with_suffix('.pending').replace(export_path)
    frame=pd.DataFrame(stats); frame.to_csv(out/'chembl_completeness_per_molecule.csv', index=False)
    flags=['mechanism','targets','indications','molecule_type','developer','sponsor','synonyms','structure','parent']
    summary=[]
    for name,g in frame.groupby('split'):
        summary.append(dict(split=name, molecules=len(g), independent_original_groups=int(g.group_id.nunique()),
            multiple_targets=int(g.n_targets.gt(1).sum()),multiple_indications=int(g.n_indications.gt(1).sum()),
            **{key:int(g[key].sum()) for key in flags}))
    pd.DataFrame(summary).to_csv(out/'chembl_completeness_by_split.csv', index=False)
    # Связные компоненты parent и полного InChIKey в экспортированном справочнике.
    parent={x:x for x in selected_ids}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    inchikeys={}
    for x in data:
        cid=x['chembl_id']; meta=x['identity_metadata']
        if meta['parent_id']: union(cid,meta['parent_id'])
        key=meta['full_inchikey']
        if key:
            if key in inchikeys: union(cid,inchikeys[key])
            else: inchikeys[key]=cid
    for x in data: x['identity_metadata']['extended_group_id']=find(x['chembl_id'])
    group_table=pd.DataFrame([dict(chembl_id=x['chembl_id'],extended_group_id=find(x['chembl_id']),
        original_split=x['identity_metadata']['split']) for x in data])
    group_table.to_csv(out/'chembl_groups.csv', index=False)
    known=group_table[group_table.original_split.ne('outside_original_split')]
    assert known.groupby('extended_group_id').original_split.nunique().max()==1, 'Обнаружена утечка расширенных групп'
    c.close(); after=db.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    manifest=dict(seed=567, read_only=True, database=dict(path='data/chembl_37.db', bytes=before.st_size,
        mtime_ns=before.st_mtime_ns, hash_policy='size_mtime_schema_version_not_full_30GB_sha256'),
        version=version, global_counts=totals, exported_molecules=len(data), exported_independent_groups=group_table.extended_group_id.nunique(),
        group_scope='exported_reference_parent_and_full_inchikey; full_database_group_count_not_computed',
        source_code_sha256=sha256_file(__file__), split_sha256=sha256_file(root/'data/training/siamese_splits.csv'),
        artifacts={p.name:sha256_file(p) for p in out.glob('chembl_*') if p.suffix in ('.jsonl','.csv')})
    atomic_json(out/'chembl_audit.json',manifest)
    return manifest
