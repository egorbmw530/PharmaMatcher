"""Offline typed reference lookup, frozen E5 retrieval and optional frozen E1 Fusion."""
import difflib
import json
import re
import sqlite3
import time
from collections import defaultdict, OrderedDict
from pathlib import Path
import numpy as np
from opencc import OpenCC
from threadpoolctl import threadpool_limits
from .integrity import normalize_name, sha256_file
from .international_normalization import search_keys
from .retrieval import FEATURE_NAMES, features
from .mvp_encoders import OfflineEncoders

FUSION_FEATURES = ['e5_cosine', 'sapbert768_cosine', *FEATURE_NAMES, 'transliteration',
                   'in_sapbert_pca_top50', 'in_tfidf_top50', 'in_e5_top50',
                   'non_ascii', 'kana', 'han', 'ascii_latin']
MODES = ('dictionary', 'e5', 'fusion')

def code_key(text):
    normalized = normalize_name(text)
    return re.sub(r'[\s-]+', '', normalized) if re.fullmatch(r'[a-z]{1,10}[\s-]*\d+[a-z]?', normalized) else None

class PharmaMatcherMVP:
    def __init__(self, bundle, verify=True):
        self.bundle = Path(bundle).resolve()
        manifest = json.loads((self.bundle / 'manifest.json').read_text(encoding='utf8'))
        self.artifact_errors = []
        if verify:
            for name, checksum in manifest['files'].items():
                path=self.bundle/name
                if not path.is_file() or sha256_file(path) != checksum:
                    if name.startswith(('reference/','app/')):raise ValueError('Corrupt required bundle artifact: '+name)
                    self.artifact_errors.append(name)
        self.names = json.loads((self.bundle / 'reference/names.json').read_text(encoding='utf8'))
        self.entities = json.loads((self.bundle / 'reference/entities.json').read_text(encoding='utf8'))
        self.preferred_names = {}
        for n in sorted(self.names,key=lambda n:(n['language']!='en',n['name_type']!='PREFERRED_NAME',n['name_id'])):
            self.preferred_names.setdefault(n['molecule_id'],n['original_name'])
        self.evidence = sqlite3.connect((self.bundle / 'reference/evidence.sqlite').as_uri() + '?mode=ro', uri=True)
        self.exact, self.codes, self.scripts, self.identifiers = [defaultdict(set) for _ in range(4)]
        self.hidden_keys = defaultdict(set)
        self.simple, self.traditional = OpenCC('t2s'), OpenCC('s2t')
        for i, n in enumerate(self.names):
            norm = n['normalized_name']
            self.exact[norm].add(i)
            key = code_key(norm)
            if key:
                self.codes[key].add(i)
            for s in {norm, self.simple.convert(norm), self.traditional.convert(norm)}:
                self.scripts[s].add(i)
            for s in search_keys(n['original_name'], n['language']):
                self.hidden_keys[s].add(i)
        for mid, e in self.entities.items():
            for identifier in e.get('chembl_ids', []):
                self.identifiers[identifier.casefold()].add(mid)
            if e.get('full_inchikey'):
                self.identifiers['inchikey:' + e['full_inchikey'].casefold()].add(mid)
            for cid in e.get('pubchem_cids', []):
                self.identifiers['cid:' + str(cid)].add(mid)
        self.relations = defaultdict(list)
        for r in json.loads((self.bundle / 'reference/product_relations.json').read_text(encoding='utf8')):
            for alias in r['product_aliases']:
                self.relations[normalize_name(alias)].append(r)
        self.mids, self.inverse = np.unique([n['molecule_id'] for n in self.names], return_inverse=True)
        self.vectors = {}
        self.by_string = {n['normalized_name']: i for i, n in enumerate(self.names)}
        self.encoders = OfflineEncoders(self.bundle)
        self.query_cache = OrderedDict()
        self.fusion = None

    def close(self):
        self.encoders.close()
        self.evidence.close()
        for array in self.vectors.values():
            mapped = getattr(array, '_mmap', None)
            if mapped is not None:
                mapped.close()
        self.vectors.clear()
        if hasattr(self, 'preprocessing'):
            self.preprocessing.close()
        self.query_cache.clear()

    def _encode(self, text, kind, fresh=False):
        norm = normalize_name(text)
        key = (kind, norm)
        if not fresh:
            if norm in self.by_string:
                return np.array(self.vectors[kind][self.by_string[norm]])
            if key in self.query_cache:
                return self.query_cache[key]
        vector = self.encoders.encode([norm], kind)[0]
        self.query_cache[key] = vector
        while len(self.query_cache) > 128:
            self.query_cache.popitem(last=False)
        return vector

    def _entity(self, mid):
        e = self.entities.get(mid, {})
        return dict(molecule_id=mid, preferred_name=self.preferred_names.get(mid), entity_type=e.get('entity_type'), molecule_type=e.get('molecule_type'),
                    international_identifiers={k: e.get(k) for k in ['chembl_ids', 'full_inchikey', 'pubchem_cids', 'rxnorm_cuis', 'source_identifiers']},
                    identity_namespace=e.get('identity_namespace'), identity_value=e.get('identity_value'))

    def _proof(self, name):
        result = []
        for link in name.get('evidence_links', []):
            row = self.evidence.execute('SELECT value FROM evidence WHERE link_id=?', (link,)).fetchone()
            if row:
                result.append(json.loads(row[0]))
        return result

    def _candidate(self, mid, index, scores, relation='name_similarity'):
        n = self.names[index]
        return dict(entity=self._entity(mid), matched_name=n['original_name'], name_id=n['name_id'],
                    scores=scores, evidence=self._proof(n), relation_type=relation,
                    evidence_scope='candidate_alias_to_identity; query_identity_not_proven' if relation=='name_similarity' else 'reference_alias_or_typed_claim')

    def _lookup(self, text, excluded):
        norm = normalize_name(text)
        rows = self.exact.get(norm, set()) - excluded
        kind = 'normalized_reference_alias'
        if not rows and code_key(norm):
            rows = self.codes.get(code_key(norm), set()) - excluded
            kind = 'research_code_reference'
        if not rows:
            rows = set().union(*(self.scripts.get(k, set()) for k in {norm, self.simple.convert(norm), self.traditional.convert(norm)})) - excluded
            kind = 'OpenCC_search_key'
        matches = defaultdict(list)
        for i in sorted(rows):
            matches[self.names[i]['molecule_id']].append(i)
        return matches, kind

    def _load_fusion(self):
        if self.fusion is not None:
            return
        if any(p.startswith(('fusion/','index/sapbert','index/pca','index/tfidf','encoders/sapbert')) for p in self.artifact_errors):
            raise RuntimeError('Fusion dependency failed integrity check; no feature substitution: '+str(self.artifact_errors))
        import torch, joblib
        from .multilingual_v1 import MultilingualRanker
        torch.set_num_threads(2)
        model = MultilingualRanker('fusion').eval()
        model.load_state_dict(torch.load(self.bundle / 'fusion/best.pt', map_location='cpu', weights_only=False)['model'], strict=True)
        self.fusion = model
        self.pca = joblib.load(self.bundle / 'fusion/pca.joblib')
        self.tfidf = joblib.load(self.bundle / 'fusion/tfidf.joblib')
        self.preprocessing = np.load(self.bundle / 'fusion/preprocessing.npz')
        for key in ['sapbert', 'pca']:
            self.vectors[key] = np.load(self.bundle / f'index/{key}.npy', mmap_mode='r')
        from scipy.sparse import load_npz
        self.sparse = load_npz(self.bundle / 'index/tfidf.npz')

    def _retrieve(self, text, language, mode, k, excluded, target_language, fresh, same_pool_e5=False):
        if any(p.startswith(('index/e5','encoders/e5')) for p in self.artifact_errors):
            raise RuntimeError('E5 dependency failed integrity check: '+str(self.artifact_errors))
        if 'e5' not in self.vectors:self.vectors['e5']=np.load(self.bundle/'index/e5.npy',mmap_mode='r')
        q = self._encode(text, 'e5', fresh)
        e5 = self.vectors['e5'] @ q
        hidden = np.zeros(len(self.names), dtype=bool)
        if excluded:
            hidden[list(excluded)] = True
        if target_language != 'mixed':
            hidden |= np.array([n['language'] != target_language for n in self.names])
        e5[hidden] = -np.inf
        def aggregate(scores):
            out = np.full(len(self.mids), -np.inf, dtype='float32')
            np.maximum.at(out, self.inverse, scores)
            return out
        entity_e5 = aggregate(e5)
        best_alias = np.full(len(self.mids), len(self.names), dtype=int)
        valid = np.isfinite(e5) & (e5 == entity_e5[self.inverse])
        np.minimum.at(best_alias, self.inverse[valid], np.flatnonzero(valid))
        order = np.argsort(-entity_e5, kind='stable')
        order = order[np.isfinite(entity_e5[order])]
        if not len(order):
            return [], None
        if mode == 'e5':
            return [self._candidate(str(self.mids[c]), best_alias[c], {'e5_cosine': float(entity_e5[c])}) for c in order[:k]], None
        self._load_fusion()
        raw = self._encode(text, 'sapbert', fresh)
        self.encoders.close()  # optional SapBERT never remains co-loaded with E5
        pca = self.pca.transform(raw[None]).astype('float32')[0]
        pca /= max(np.linalg.norm(pca), 1e-12)
        ds = self.vectors['pca'] @ pca
        raw_scores = self.vectors['sapbert'] @ raw
        ts = (self.tfidf.transform([normalize_name(text)]) @ self.sparse.T).toarray().ravel()
        ds[hidden] = ts[hidden] = -np.inf
        channel = [aggregate(ds), aggregate(ts), entity_e5]
        orders = [np.argsort(-s, kind='stable')[np.isfinite(s[np.argsort(-s, kind='stable')])] for s in channel]
        rrf = np.zeros(len(self.mids), dtype='float32')
        for o in orders:
            o = o[:100]
            rrf[o] += 1 / (61 + np.arange(len(o)))
        pool = np.argsort(-rrf, kind='stable')[:100]
        pool = pool[rrf[pool] > 0]
        ix = best_alias[pool]
        pool_info = dict(candidate_molecules=list(map(str,self.mids[pool])), e5_ranking_on_same_pool=list(map(str,self.mids[pool[np.argsort(-entity_e5[pool],kind='stable')]])))
        if same_pool_e5:
            ranked=pool[np.argsort(-entity_e5[pool],kind='stable')][:k]
            return [self._candidate(str(self.mids[c]),best_alias[c],dict(e5_cosine=float(entity_e5[c]),rrf=float(rrf[c]))) for c in ranked],pool_info
        legacy = np.array([features(normalize_name(text), self.names[i]['normalized_name'], ds[i], ts[i]) for i in ix], dtype='float32')
        qkeys = search_keys(normalize_name(text))
        trans = [max((difflib.SequenceMatcher(None, a, b).ratio() for a in qkeys for b in search_keys(self.names[i]['normalized_name'])), default=0) for i in ix]
        flags = np.stack([[int(c) in set(o[:50]) for c in pool] for o in orders], 1)
        from .e1_protocol import script_profile
        profile, _, _ = script_profile(text)
        x = np.concatenate([np.stack([e5[ix], raw_scores[ix]], 1), legacy, np.array(trans)[:, None], flags, np.tile(profile, (len(pool), 1))], 1).astype('float32')
        if x.shape[1] != 22 or not np.isfinite(x).all():
            raise ValueError('Invalid Fusion contract')
        import torch
        with torch.inference_mode():
            logits = self.fusion(torch.from_numpy(((x-self.preprocessing['mean'])/self.preprocessing['std'])[None]), torch.ones((1,len(pool)), dtype=torch.bool))[0].numpy()
        ranked = np.argsort(-logits[:-1], kind='stable')
        result = []
        for j in ranked[:k]:
            c, i = pool[j], ix[j]
            scores = dict(e5_cosine=float(e5[i]), sapbert768_cosine=float(raw_scores[i]), pca_cosine=float(ds[i]), tfidf_cosine=float(ts[i]), rrf=float(rrf[c]),
                          fusion_logit=float(logits[j]), none_logit=float(logits[-1]), margin=float(logits[j]-logits[-1]))
            candidate = self._candidate(str(self.mids[c]), i, scores)
            candidate['fusion_raw_features'] = dict(zip(FUSION_FEATURES, map(float, x[j])))
            result.append(candidate)
        pool_info = dict(candidate_molecules=list(map(str, self.mids[pool])), e5_ranking_on_same_pool=list(map(str, self.mids[pool[np.argsort(-entity_e5[pool], kind='stable')]])))
        return result, pool_info

    def search(self, text, language, mode='e5', top_k=5, threshold=None, hidden_alias=False, target_language='mixed', fresh_encoding=False, same_pool_e5=False):
        if mode not in MODES or language not in {'en','ja','zh','ru'} or target_language not in {'en','ja','zh','mixed'}:
            raise ValueError('Explicit supported language/mode required; Han-only language is not guessed')
        if not isinstance(text, str) or not text.strip() or not 1 <= top_k <= 100:
            raise ValueError('Nonempty text and top_k in 1..100 required')
        if same_pool_e5 and mode!='fusion':raise ValueError('same_pool_e5 is an evaluation baseline for the Fusion retrieval pool')
        start = time.perf_counter()
        result = dict(original_name=text, normalized_name=normalize_name(text), language=language, mode=mode, status='Unresolved', presumed_entity=None,
                      international_identifiers={}, candidates=[], evidence=[], relation_type=None, automatic_merge=False,
                      warnings=['RU_direction_unvalidated'] if language == 'ru' else [])
        excluded = set().union(*(self.hidden_keys.get(key,set()) for key in search_keys(text,language))) if hidden_alias else set()
        matches, kind = self._lookup(text, excluded)
        direct = self.identifiers.get(normalize_name(text), set()) if not hidden_alias else set()
        if direct:
            matches = {mid:[i for i,n in enumerate(self.names) if n['molecule_id']==mid][:1] for mid in sorted(direct)}
            kind = 'explicit_identifier_reference'
        relation_claims = self.relations.get(normalize_name(text), []) if not hidden_alias else []
        ambiguous = len(matches) > 1 or any(self.names[i]['known_conflicts'] or self.entities[mid]['known_conflicts'] for mid,ids in matches.items() for i in ids)
        if matches:
            for mid, ids in matches.items():
                result['candidates'].append(self._candidate(mid,ids[0],{},kind))
            if len(matches)==1 and not ambiguous:
                mid, ids = next(iter(matches.items()))
                n, e = self.names[ids[0]], self.entities[mid]
                strict = kind != 'OpenCC_search_key' and n['name_type'] not in {'TRADE_NAME','ATC','BNF','source_label','unclassified_alias'} and not relation_claims and bool(result['candidates'][0]['evidence']) and e['entity_type']=='molecular_substance'
                result.update(status='Confirmed' if strict else 'Suggested', presumed_entity=self._entity(mid), evidence=result['candidates'][0]['evidence'], relation_type='molecular_identity' if strict else ('brand_product_to_ingredient_claim' if n['name_type']=='TRADE_NAME' else kind))
                if n['name_type'] in {'ATC','BNF'}:
                    result.update(presumed_entity=None,relation_type='classification_to_member_reference')
                    result['candidates'][0]['relation_type']='classification_to_member_reference'
            else:
                result['warnings'].append('ambiguous_reference_name')
        if relation_claims:
            conflict=ambiguous or any(r.get('registration_conflict') for r in relation_claims) or len({r.get('molecule_id') for r in relation_claims})>1
            result.update(status='Unresolved' if conflict else 'Suggested', relation_type='product_to_ingredient_claim', evidence=[r['evidence'] for r in relation_claims])
            result['typed_relations'] = relation_claims
            result['presumed_entity'] = None  # product is not the ingredient identity
            if not result['candidates']:
                unique={r.get('molecule_id'):r for r in relation_claims}
                result['candidates']=[dict(entity=self._entity(mid),matched_name=text,scores={},evidence=[r['evidence'] for r in relation_claims if r.get('molecule_id')==mid],relation_type='product_to_ingredient_claim',evidence_scope='unreviewed_product_to_ingredient_claim') for mid in unique][:top_k]
            if conflict:result['warnings'].append('conflicting_product_reference_claim')
        if (len(matches)==1 and not ambiguous) or mode=='dictionary' or relation_claims:
            result['candidates']=result['candidates'][:top_k]
            result['international_identifiers']=(result['presumed_entity'] or {}).get('international_identifiers',{})
            result['end_to_end_ms']=(time.perf_counter()-start)*1000
            return result
        try:
            with threadpool_limits(limits=2):
                candidates, pool = self._retrieve(text,language,mode,top_k,excluded,target_language,fresh_encoding,same_pool_e5)
            result['candidates']=candidates
            result['shared_pool']=pool
            if candidates and not ambiguous:
                score=candidates[0]['scores']['margin' if mode=='fusion' and not same_pool_e5 else 'e5_cosine']
                if threshold is None or score >= threshold:
                    result.update(status='Suggested',presumed_entity=candidates[0]['entity'],evidence=candidates[0]['evidence'],relation_type='name_similarity')
                else:
                    result['warnings'].append('decision_threshold_abstention; TopK retained')
            elif ambiguous:
                result['reference_conflicts']=[self._entity(mid) for mid in matches]
        except Exception as error:
            result['warnings'].append('neural_unavailable: '+type(error).__name__+': '+str(error))
        result['international_identifiers']=(result['presumed_entity'] or {}).get('international_identifiers',{})
        result['end_to_end_ms']=(time.perf_counter()-start)*1000
        return result

    def compare(self, text, language, thresholds=None, **kwargs):
        if 'threshold' in kwargs:
            raise ValueError('Use thresholds per mode: cosine and Fusion margin have different scales')
        return {mode:self.search(text,language,mode=mode,threshold=(thresholds or {}).get(mode),**kwargs) for mode in MODES}
