"""Per-alias structural evidence gates; no translation, fuzzy matching or ML."""
import re

KEY=re.compile(r'^[A-Z]{14}-[A-Z]{10}-[A-Z]$')
PRODUCT=re.compile(r'biosimilar|injection|tablets?|capsules?|suspension|vaccine|combination|\+|生物类似|注射液|胶囊|片剂|联合|口服液',re.I)


def sid_cid_crosswalk(response,sid):
    """Only a response explicitly carrying this SID can establish its CID list."""
    matches=[r for r in response.get('InformationList',{}).get('Information',[]) if str(r.get('SID'))==str(sid)]
    if len(matches)!=1:return None,'missing_or_ambiguous_SID_response'
    cids=sorted(set(matches[0].get('CID',[])))
    return (cids[0],'single_CID_attested') if len(cids)==1 else (None,'multiple_or_missing_CIDs')


def full_structure_binding(property_record,reference_keys):
    key=property_record.get('InChIKey','')
    if not KEY.fullmatch(key):return None,'full_InChIKey_missing'
    candidates=reference_keys.get(key,set())
    if len(candidates)==1:return next(iter(candidates)),'exact_full_InChIKey'
    return None,'ambiguous_full_identity' if candidates else 'confirmed_PubChem_structure_no_ChEMBL_binding'


def alias_resolution(name,language,own_cids,english_record_cids,properties,reference_keys):
    if PRODUCT.search(name):return dict(status='review_product_or_non_single_substance',reason='scope_gate')
    if not own_cids:return dict(status='unresolved',reason='no_exact_attestation_for_this_alias')
    if len(own_cids)!=1:return dict(status='conflict',reason='alias_attested_under_multiple_CIDs',CIDs=sorted(own_cids))
    cid=next(iter(own_cids))
    if cid not in english_record_cids:return dict(status='unresolved',reason='no_independent_English_same_CID',CID=cid)
    prop=properties.get(cid)
    if not prop:return dict(status='review_reference_structure_pending',reason='bounded_identifier_budget',CID=cid)
    mid,reason=full_structure_binding(prop,reference_keys)
    if not mid:return dict(status='review_reference_identity_pending',reason=reason,CID=cid,InChIKey=prop.get('InChIKey'))
    return dict(status='structurally_corroborated_alias',reason='this_alias_and_English_exact_CID_plus_full_structure',
                CID=cid,InChIKey=prop['InChIKey'],molecule_id=mid,language=language,human_reviewed=False)
