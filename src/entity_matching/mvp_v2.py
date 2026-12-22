"""Layered product reference and conservative decision policy over unchanged frozen channels."""
import json
import re
import sqlite3
import time
from pathlib import Path
from .mvp import PharmaMatcherMVP
from .integrity import normalize_name


class PharmaMatcherMVP2(PharmaMatcherMVP):
    def __init__(self, bundle, verify=True, reference_only=False):
        self.reference_only=reference_only
        if not reference_only:
            super().__init__(bundle, verify=verify)
            if 'reference.sqlite' in self.artifact_errors:
                super().close()
                raise ValueError('Corrupt required product reference: reference.sqlite')
        else:
            from opencc import OpenCC
            self.bundle=Path(bundle).resolve()
            self.entities=json.loads((self.bundle/'reference/entities.json').read_text(encoding='utf-8'))
            self.preferred_names={m:e.get('preferred_name') for m,e in self.entities.items()}
            self.simple,self.traditional=OpenCC('t2s'),OpenCC('s2t')
        self.product = sqlite3.connect((Path(bundle).resolve() / 'reference.sqlite').as_uri() + '?mode=ro', uri=True)
        self.product.row_factory = sqlite3.Row
        policy = Path(bundle) / 'decision_policy.json'
        self.policy = json.loads(policy.read_text(encoding='utf-8')) if policy.exists() else {'thresholds': {}}
        if not reference_only and 'decision_policy.json' in self.artifact_errors:
            self.policy={'thresholds':{},'invalid_policy_manifest':True}
        # All deterministic lookup belongs to the layered product dictionary.
        self.identifiers = {}
        self._active_retrieval_scope='expanded'
        self.legacy_prefix_rows=json.loads((Path(bundle)/'manifest.json').read_text(encoding='utf-8')).get('historical_prefix_rows',51770)
        self.review_by_key={}
        review=Path(bundle)/'review/Chinese_glossary_rights_pending.jsonl'
        if review.exists():
            for line in review.open(encoding='utf-8'):
                claim=json.loads(line);literal=claim.get('Chinese','')
                keys={normalize_name(literal),normalize_name(re.sub(r'[（(]药[）)]\s*$','',literal))}
                for key in list(keys):keys.update({self.simple.convert(key),self.traditional.convert(key)})
                for key in keys:
                    if key:self.review_by_key.setdefault(key,[]).append(claim)

    def close(self):
        if hasattr(self, 'product'):
            self.product.close()
        if not self.reference_only:
            super().close()

    def _proof(self, name):
        return name['inline_evidence'] if 'inline_evidence' in name else super()._proof(name)

    def _entity(self, mid):
        result = super()._entity(mid)
        e = self.entities.get(mid, {})
        result['preferred_name']=e.get('preferred_name') or result['preferred_name']
        result['international_identifiers']['kegg_identifiers'] = e.get('kegg_identifiers', {})
        return result

    def _lookup(self, text, excluded):
        return {}, 'product_reference_lookup_is_separate'

    def _retrieve(self,text,language,mode,k,excluded,target_language,fresh,same_pool_e5=False):
        if self._active_retrieval_scope=='stable':
            excluded=set(excluded)|set(range(self.legacy_prefix_rows,len(self.names)))
        return super()._retrieve(text,language,mode,k,excluded,target_language,fresh,same_pool_e5)

    def dictionary_result(self, text, language, top_k=5):
        started = time.perf_counter()
        if not isinstance(text, str) or not text.strip() or language not in {'en','ja','zh','ru'} or not 1<=top_k<=100:
            raise ValueError('Nonempty text, explicit supported language and top_k 1..100 required')
        norm = normalize_name(text)
        result = dict(original_name=text, normalized_name=norm, language=language, mode='dictionary',
                      status='Unresolved', presumed_entity=None, international_identifiers={}, candidates=[],
                      evidence=[], relation_type=None, automatic_merge=False,
                      warnings=['RU_direction_unvalidated'] if language=='ru' else [],
                      policy_mode='product_reference', reference_match=False)
        ids = [r[0] for r in self.product.execute('SELECT mid FROM identifiers WHERE identifier=?', (norm,))]
        if ids and not norm.startswith('cas:'):
            for mid in sorted(set(ids))[:top_k]:
                result['candidates'].append(dict(entity=self._entity(mid), matched_name=text, scores={},
                    evidence=[dict(source='typed_source_identifier', identifier=norm, molecule_id=mid)],
                    relation_type='typed_identifier_to_reference_entity', evidence_scope='explicit_identifier_namespace'))
            if len(set(ids))==1:
                result.update(status='Confirmed', presumed_entity=self._entity(ids[0]), evidence=result['candidates'][0]['evidence'],
                              relation_type='typed_identifier_to_reference_entity', reference_match=True)
            else:
                result['warnings'].append('ambiguous_reference_identifier')
            result['end_to_end_ms']=(time.perf_counter()-started)*1000
            result['international_identifiers']=(result['presumed_entity'] or {}).get('international_identifiers',{})
            return result
        rows = list(self.product.execute('''SELECT a.*,k.kind FROM search_keys k JOIN aliases a ON a.aid=k.aid
                   WHERE k.key=? ORDER BY CASE a.layer WHEN 'strict' THEN 0 WHEN 'candidate' THEN 1 ELSE 2 END,
                   CASE k.kind WHEN 'exact' THEN 0 ELSE 1 END,a.mid,a.aid''', (norm,)))
        if ids and norm.startswith('cas:'):
            result['warnings'].append('CAS_is_candidate_identifier_not_automatic_full_structure_identity')
            for mid in sorted(set(ids))[:top_k]:
                result['candidates'].append(dict(entity=self._entity(mid),matched_name=text,scores={},
                    evidence=[dict(source='CAS_source_cross_reference',identifier=norm)],relation_type='CAS_to_source_record_claim',
                    evidence_scope='CAS_does_not_replace_full_structure_check'))
            result['reference_match']=True
        if rows:
            verified = {r['mid'] for r in rows if r['layer']!='review'}
            all_mids = sorted({r['mid'] for r in rows}, key=lambda m:(not any(r['mid']==m and r['layer']=='strict' for r in rows),m))
            result['reference_match']=True
            for mid in all_mids[:top_k]:
                choices=[r for r in rows if r['mid']==mid]
                chosen=choices[0]
                result['candidates'].append(dict(entity=self._entity(mid), matched_name=chosen['name'],
                    name_id=chosen['aid'],scores={},evidence=[json.loads(r['proof']) for r in choices[:3]],
                    relation_type=chosen['relation'],evidence_scope=chosen['layer']+'_reference_claim',
                    reference_layer=chosen['layer'],search_key_type=chosen['kind']))
            if len(verified)>1:
                result['warnings'].append('ambiguous_reference_name')
                result['reference_conflicts']=[self._entity(mid) for mid in sorted(verified)]
            elif len(verified)==1:
                mid=next(iter(verified)); choices=[r for r in rows if r['mid']==mid]
                strict=next((r for r in choices if r['layer']=='strict' and r['kind']=='exact'),None)
                if strict and self.entities[mid].get('entity_type')=='molecular_substance':
                    result.update(status='Confirmed',presumed_entity=self._entity(mid),evidence=[json.loads(strict['proof'])],relation_type='molecular_identity')
                else:
                    chosen=choices[0]
                    result.update(status='Suggested',evidence=[json.loads(chosen['proof'])],relation_type=chosen['relation'])
                    if chosen['layer']=='strict' and chosen['kind']=='OpenCC':
                        result.update(presumed_entity=self._entity(mid),relation_type='OpenCC_search_key')
                    result['warnings'].append('reference_candidate_requires_type_and_identity_review')
            else:
                result['warnings'].append('review_only_or_license_pending_reference')
                result['relation_type']='review_required'
        if not rows and not ids and norm in self.review_by_key:
            claims=self.review_by_key[norm];suggestions={}
            for claim in claims:
                for match in claim.get('reference_matches',[]):
                    mid=match.get('molecule_id')
                    if mid in self.entities:
                        suggestions.setdefault(mid,[]).append(claim)
            result.update(reference_match=True,relation_type='review_bilingual_claim',evidence=claims)
            result['warnings'].append('review_only_glossary; publisher_rights_pending; English_CID_not_Chinese_identity_proof')
            result['candidates']=[dict(entity=self._entity(mid),matched_name=claims[0]['Chinese'],scores={},evidence=claims,
                relation_type='review_bilingual_claim',reference_layer='review',search_key_type='derived_review_key',
                evidence_scope='unconfirmed_bilingual_source_claim_not_identity') for mid,claims in sorted(suggestions.items())[:top_k]]
        result['international_identifiers']=(result['presumed_entity'] or {}).get('international_identifiers',{})
        result['end_to_end_ms']=(time.perf_counter()-started)*1000
        return result

    def search(self, text, language, mode='e5', top_k=5, threshold=None, hidden_alias=False,
               target_language='mixed', fresh_encoding=False, same_pool_e5=False,
               diagnostic_unthresholded=False,retrieval_scope='stable'):
        if mode not in {'dictionary','e5','fusion'}:
            raise ValueError('Explicit supported mode required')
        if retrieval_scope not in {'stable','expanded'}:
            raise ValueError('retrieval_scope must be stable or expanded')
        if self.reference_only and mode!='dictionary':
            raise RuntimeError('Reference-only instance; use dictionary mode or load the complete frozen indexes')
        started=time.perf_counter()
        reference=self.dictionary_result(text,language,top_k)
        if not hidden_alias and (mode=='dictionary' or reference['reference_match']):
            reference['mode']=mode
            return reference
        if mode=='dictionary':
            reference.update(status='Unresolved',presumed_entity=None,international_identifiers={},candidates=[],evidence=[],
                             relation_type=None,reference_match=False,policy_mode='hidden_alias_dictionary')
            return reference
        previous=self._active_retrieval_scope
        self._active_retrieval_scope=retrieval_scope
        try:
            result=super().search(text,language,mode=mode,top_k=top_k,threshold=None,hidden_alias=hidden_alias,
                target_language=target_language,fresh_encoding=fresh_encoding,same_pool_e5=same_pool_e5)
        finally:self._active_retrieval_scope=previous
        result['retrieval_scope']=retrieval_scope
        result['policy_mode']='diagnostic_unthresholded' if diagnostic_unthresholded else 'conservative_product'
        if self.policy.get('invalid_policy_manifest'):
            result['warnings'].append('policy_integrity_failed; neural recommendation disabled')
        if result.get('relation_type')=='name_similarity':
            if diagnostic_unthresholded:
                result['warnings'].append('diagnostic_only; score_does_not_prove_identity')
            else:
                score=result['candidates'][0]['scores'].get('margin' if mode=='fusion' and not same_pool_e5 else 'e5_cosine')
                calibrated=self.policy.get('thresholds',{}).get(language,{}).get(mode)
                # Caller may tighten a calibrated threshold; cannot bypass absent calibration.
                cut=max(calibrated,threshold) if calibrated is not None and threshold is not None else calibrated
                accepted=cut is not None and score>=cut and not (mode=='fusion' and score<=0)
                if not accepted:
                    result.update(status='Unresolved',presumed_entity=None,international_identifiers={},evidence=[],relation_type='retrieval_candidates_only')
                    result['warnings'].append('Fusion_NONE_wins_or_ties' if mode=='fusion' and score<=0 else 'no_supported_calibrated_recommendation; TopK retained')
        result['end_to_end_ms']=(time.perf_counter()-started)*1000
        return result

    def compare(self,text,language,include_fusion=False,**kwargs):
        if 'threshold' in kwargs:
            raise ValueError('Compare uses per-mode calibrated policy; a shared threshold is not valid across score scales')
        return {mode:self.search(text,language,mode=mode,**kwargs) for mode in
                (['dictionary','e5','fusion'] if include_fusion else ['dictionary','e5'])}
