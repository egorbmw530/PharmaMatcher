"""D4/D5: проверяемая разметка отдельно от разрешённых входов Context."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
from .integrity import normalize_name, sha256_file
from .storage import atomic_json

CONTEXT_FIELDS = (
    "developer",
    "sponsor",
    "mechanism",
    "targets",
    "indications",
    "molecule_type",
)
FEATURE_FIELDS = ("original_name", "name_type", "script", *CONTEXT_FIELDS, "missing")


def stable_id(*parts):
    return hashlib.sha256(
        json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()[:24]


def script_of(name):
    scripts = []
    for script, pattern in [
        ("cyrillic", r"[\u0400-\u04ff]"),
        ("han", r"[\u4e00-\u9fff]"),
        ("kana", r"[\u3040-\u30ff]"),
        ("latin", r"[A-Za-z]"),
    ]:
        if re.search(pattern, name):
            scripts.append(script)
    return scripts or ["other"]


def model_inputs(record):
    """Явный allowlist, не передаёт labels/IDs/provenance модели."""
    value = {k: record[k] for k in FEATURE_FIELDS}
    if set(value["missing"]) != set(CONTEXT_FIELDS):
        raise ValueError("Неверные missing masks")
    for k in CONTEXT_FIELDS:
        if value["missing"][k] != (value[k] is None or value[k] == []):
            raise ValueError("Missing mask mismatch")
    return value


def external_partition(group):
    return "holdout" if int(stable_id("567", group), 16) % 5 == 0 else "development"


def prepare_dataset(root, out):
    root, out = Path(root), Path(out)
    pilot = out / "pilot"
    if (out / "freeze_manifest.json").exists():
        raise FileExistsError(
            "Датасет заморожен: используйте новый --output для новой версии"
        )
    context = {
        x["chembl_id"]: x
        for x in (
            json.loads(line)
            for line in (out / "chembl_context.jsonl").open(encoding="utf-8")
        )
    }
    groups = (
        pd.read_csv(out / "chembl_groups.csv", dtype=str)
        .set_index("chembl_id")
        .extended_group_id.to_dict()
    )
    aliases = pd.read_csv(root / "data/processed/aliases_clean.csv", dtype=str)
    name_ids = (
        aliases.groupby("normalized_name")
        .molecule_id.agg(lambda x: sorted(set(x)))
        .to_dict()
    )
    ambiguous_names = set(
        pd.read_csv(
            root / "data/processed/ambiguous_names.csv", dtype=str
        ).ambiguous_name
    )
    split = pd.read_csv(root / "data/training/siamese_splits.csv", dtype=str).set_index(
        "molecule_id"
    )
    exposures = {}
    for s in ("train", "val", "test"):
        pairs = pd.read_csv(root / f"data/training/siamese_{s}.csv", dtype=str)
        exposures[s] = set(pairs.name_1.map(normalize_name)) | set(
            pairs.name_2.map(normalize_name)
        )
    c_queries = json.loads(
        (root / "reports/entity_matching/stage_c/queries_frozen.json").read_text(
            encoding="utf-8"
        )
    )
    c_names = {q["normalized_name"] for q in c_queries}
    c_entities = json.loads(
        (root / "reports/entity_matching/stage_c/entity_overlaps.json").read_text(
            encoding="utf-8"
        )
    )
    c_ids = {
        x["provisional_reference_id"]
        for x in c_entities
        if x.get("provisional_reference_id")
    }
    c_groups = {groups[cid] for cid in c_ids if cid in groups}
    products = json.loads((pilot / "fda_products.json").read_text(encoding="utf-8"))
    crosswalk = json.loads(
        (pilot / "structure_crosswalk.json").read_text(encoding="utf-8")
    )
    verified = {x["ingredient"]: x for x in crosswalk if x["verified"]}
    # Даже торговая марка однокомпонентного продукта может обозначать другие продукты.
    brand_ingredients = defaultdict(set)
    for p in products:
        brand = normalize_name(p["product"].get("brand_name", ""))
        ingredients = tuple(
            sorted(
                normalize_name(a["name"])
                for a in p["product"].get("active_ingredients", [])
                if a.get("name")
            )
        )
        brand_ingredients[brand].add(ingredients)
    label_values = (
        json.loads((pilot / "fda_label_records.json").read_text(encoding="utf-8"))
        if (pilot / "fda_label_records.json").exists()
        else []
    )
    labels = {}
    for item in label_values:
        label = item["label"]
        substances = label.get("openfda", {}).get("substance_name", [])
        if len(substances) == 1 and normalize_name(substances[0]) == normalize_name(
            item["ingredient"]
        ):
            labels[item["ingredient"]] = item
    queries = []
    review = []
    seen = set()
    for p in products:
        ais = p["product"].get("active_ingredients", [])
        brand = p["product"].get("brand_name", "")
        if len(ais) != 1:
            if len(ais) > 1:
                review.append(
                    dict(
                        raw_name=brand,
                        case_type="combination_product",
                        expected_status="unresolved_component_relations_only",
                        ingredients=ais,
                        gold_chembl_id=None,
                        review_status="source_product_components_confirmed_no_molecule_union",
                        provenance=p["provenance"],
                    )
                )
            continue
        ingredient = ais[0].get("name", "")
        link = verified.get(ingredient)
        if not link:
            review.append(
                dict(
                    raw_name=brand,
                    ingredient=ingredient,
                    case_type="unverified_crosswalk",
                    gold_chembl_id=None,
                    review_status="needs_identity_review",
                    provenance=p["provenance"],
                )
            )
            continue
        cid = link["chembl_id"]
        group = groups[cid]
        original_split = str(split.loc[cid, "split"]) if cid in split.index else None
        for name, name_type in (
            (ingredient, "ingredient_name"),
            (brand, "trade_product_name"),
        ):
            if not name:
                continue
            norm = normalize_name(name)
            if (norm, cid) in seen:
                continue
            seen.add((norm, cid))
            ambiguous = name_type == "trade_product_name" and (
                len(brand_ingredients[norm]) > 1
                or norm in ambiguous_names
                or bool(set(name_ids.get(norm, [])) - {cid})
            )
            if ambiguous:
                review.append(
                    dict(
                        raw_name=name,
                        case_type="ambiguous_trade_name",
                        gold_chembl_id=None,
                        review_status="needs_product_scope",
                        provenance=p["provenance"],
                    )
                )
                continue
            label = labels.get(ingredient)
            source_context = {k: None for k in CONTEXT_FIELDS}
            provenance = [
                {
                    **p["provenance"],
                    "source_record_id": p["source_record_id"],
                    "quote": dict(brand_name=brand, active_ingredients=ais),
                },
                link["provenance"],
            ]
            if label:
                raw = label["label"]
                source_context["mechanism"] = raw.get("mechanism_of_action") or None
                source_context["indications"] = raw.get("indications_and_usage") or None
                provenance.append(
                    {
                        **label["provenance"],
                        "source_record_id": raw.get("id"),
                        "evidence_field": [
                            "openfda.substance_name",
                            "mechanism_of_action",
                            "indications_and_usage",
                        ],
                        "source_effective_time": raw.get("effective_time"),
                    }
                )
            record = dict(
                record_id=stable_id("FDA", norm, cid),
                original_name=name,
                name_type=name_type,
                script=script_of(name),
                **source_context,
                missing={k: (v is None or v == []) for k, v in source_context.items()},
                context_role="independent_source_record",
                confirmed_identifiers=dict(
                    chembl_id=cid, pubchem_cid=link["observed"][0]["CID"]
                ),
                identity_metadata=dict(
                    group_id=group,
                    original_split=original_split,
                    external_split=external_partition(group),
                    full_inchikey=link["expected_full_inchikey"],
                ),
                provenance=provenance,
                annotation=dict(
                    gold_chembl_id=cid,
                    label_status="verified_reference_chain",
                    human_review_status="not_independently_adjudicated",
                    entity_scope="single_ingredient_of_specified_product",
                    source_role="FDA_application_holder_not_trial_sponsor_or_developer",
                    relation="product_to_single_ingredient"
                    if name_type == "trade_product_name"
                    else "ingredient_identity",
                    temporal_status="current_snapshot_not_strict_as_of",
                    limitations=[
                        "PubChem_name_resolution_is_aggregated_assertion",
                        "brand_scope_limited_to_saved_FDA_page",
                        "SapBERT_pretraining_overlap_unknown",
                    ],
                ),
            )
            record["overlap"] = dict(
                name_in_original_splits=[
                    s for s, names in exposures.items() if norm in names
                ],
                entity_original_split=original_split,
                chembl_exact_ids=name_ids.get(norm, []),
                chembl_entity_present=cid in set(aliases.molecule_id),
                stage_c_name_overlap=norm in c_names,
                stage_c_entity_overlap=cid in c_ids,
                stage_c_group_overlap=group in c_groups,
                sapbert_pretraining="unknown",
            )
            model_inputs(record)
            queries.append(record)
    # Явные otherNames одного intervention — отдельное первичное утверждение,
    # а не объединение всех препаратов исследования/когорты.
    trials = json.loads((pilot / "ctgov_records.json").read_text(encoding="utf-8"))
    for item in trials:
        protocol = item["study"]["protocolSection"]
        nct = protocol["identificationModule"]["nctId"]
        interventions = protocol.get("armsInterventionsModule", {}).get(
            "interventions", []
        )
        for ii, intervention in enumerate(interventions):
            names = [intervention.get("name", ""), *intervention.get("otherNames", [])]
            ids = {
                cid for name in names for cid in name_ids.get(normalize_name(name), [])
            }
            if (
                len(names) < 2
                or len(ids) != 1
                or intervention.get("type") not in ("DRUG", "BIOLOGICAL")
            ):
                continue
            cid = next(iter(ids))
            group = groups[cid]
            if any(
                re.search(r"\+|\b(?:and|with|plus)\b", normalize_name(name))
                for name in names
            ):
                continue
            sponsor = (
                protocol.get("sponsorCollaboratorsModule", {})
                .get("leadSponsor", {})
                .get("name")
                or None
            )
            for ni, name in enumerate(names):
                norm = normalize_name(name)
                if not norm or (norm, cid) in seen:
                    continue
                seen.add((norm, cid))
                original_split = (
                    str(split.loc[cid, "split"]) if cid in split.index else None
                )
                features = {k: None for k in CONTEXT_FIELDS}
                features["sponsor"] = sponsor
                q = dict(
                    record_id=stable_id("CTgov", nct, ii, norm),
                    original_name=name,
                    name_type="development_code"
                    if re.fullmatch(r"[a-z]{1,10}\d+[a-z]?", norm)
                    else "intervention_alias",
                    script=script_of(name),
                    **features,
                    missing={k: v is None for k, v in features.items()},
                    context_role="independent_source_record",
                    confirmed_identifiers=dict(chembl_id=cid),
                    identity_metadata=dict(
                        group_id=group,
                        original_split=original_split,
                        external_split=external_partition(group),
                        full_inchikey=context[cid]["identity_metadata"][
                            "full_inchikey"
                        ],
                    ),
                    provenance=[
                        {
                            **item["provenance"],
                            "source_record_id": nct,
                            "publication_date": protocol.get("statusModule", {})
                            .get("lastUpdatePostDateStruct", {})
                            .get("date"),
                            "evidence_field": f"protocolSection.armsInterventionsModule.interventions[{ii}].name/otherNames",
                            "quote": intervention,
                            "study_first_post_date": protocol.get("statusModule", {})
                            .get("studyFirstPostDateStruct", {})
                            .get("date"),
                            "sponsor_field": "protocolSection.sponsorCollaboratorsModule.leadSponsor.name",
                        }
                    ],
                    annotation=dict(
                        gold_chembl_id=cid,
                        label_status="primary_intervention_alias_relation_reference_crosswalk",
                        human_review_status="not_independently_adjudicated",
                        entity_scope="one_intervention_not_whole_trial",
                        temporal_status="current_snapshot_not_strict_as_of",
                        limitations=[
                            "registrant_asserted_alias_relation",
                            "SapBERT_pretraining_overlap_unknown",
                        ],
                    ),
                )
                q["overlap"] = dict(
                    name_in_original_splits=[
                        s for s, ns in exposures.items() if norm in ns
                    ],
                    entity_original_split=original_split,
                    chembl_exact_ids=name_ids.get(norm, []),
                    chembl_entity_present=True,
                    stage_c_name_overlap=norm in c_names,
                    stage_c_entity_overlap=cid in c_ids,
                    stage_c_group_overlap=group in c_groups,
                    sapbert_pretraining="unknown",
                )
                model_inputs(q)
                queries.append(q)
    # Secondary synonyms не становятся gold. Коды и межъязыковые имена идут на первичную проверку.
    claims = json.loads(
        (pilot / "pubchem_alias_claims.json").read_text(encoding="utf-8")
    )
    for claim in claims:
        info = (
            (claim.get("response") or {})
            .get("InformationList", {})
            .get("Information", [])
        )
        names = info[0].get("Synonym", []) if len(info) == 1 else []
        picked = []
        for name in names:
            norm = normalize_name(name)
            is_code = bool(re.fullmatch(r"[a-z]{1,10}\d+[a-z]?", norm))
            if is_code or any(
                x in script_of(name) for x in ("cyrillic", "han", "kana")
            ):
                picked.append(
                    dict(
                        raw_name=name,
                        case_type="development_code"
                        if is_code
                        else "multilingual_alias",
                        script=script_of(name),
                        proposed_chembl_id=claim["chembl_id"],
                        gold_chembl_id=None,
                        review_status="secondary_alias_claim_requires_primary_evidence",
                        provenance=claim["provenance"],
                    )
                )
        review.extend(picked[:12])
    queries.sort(key=lambda x: x["record_id"])
    atomic_json(out / "external_queries_v1.json", queries)
    atomic_json(out / "external_review_queue.json", review)
    overlap = pd.DataFrame(
        [
            dict(
                record_id=q["record_id"],
                raw_name=q["original_name"],
                chembl_id=q["annotation"]["gold_chembl_id"],
                group_id=q["identity_metadata"]["group_id"],
                external_split=q["identity_metadata"]["external_split"],
                **q["overlap"],
            )
            for q in queries
        ]
    )
    overlap.to_csv(out / "external_overlaps.csv", index=False)
    completeness = pd.DataFrame(
        [
            dict(
                record_id=q["record_id"],
                external_split=q["identity_metadata"]["external_split"],
                original_split=q["identity_metadata"]["original_split"],
                **{k: not v for k, v in q["missing"].items()},
            )
            for q in queries
        ]
    )
    completeness.to_csv(out / "external_completeness.csv", index=False)
    assert overlap.groupby("group_id").external_split.nunique().max() == 1
    # Candidates: только текстовый canonical context. Идентификаторы остаются metadata.
    canonical = {}
    for cid, value in context.items():
        c = value["context"]
        features = dict(
            original_name=value["preferred_name"] or "",
            name_type="reference_name",
            script=script_of(value["preferred_name"] or ""),
            developer=None,
            sponsor=None,
            mechanism=[x["mechanism_of_action"] for x in c["mechanism"]] or None,
            targets=[x["pref_name"] for x in c["targets"]] or None,
            indications=sorted({x["mesh_heading"] for x in c["indications"]}) or None,
            molecule_type=c["molecule_type"],
        )
        features["missing"] = {
            k: (features[k] is None or features[k] == []) for k in CONTEXT_FIELDS
        }
        canonical[cid] = model_inputs(features)
    # Пары только external-development, original-Train, не из frozen C.
    train_ids = {
        cid
        for cid in context
        if cid in split.index
        and split.loc[cid, "split"] == "train"
        and groups[cid] not in c_groups
    }
    target_to_ids = defaultdict(set)
    ind_to_ids = defaultdict(set)
    for cid in train_ids:
        for t in context[cid]["context"]["targets"]:
            target_to_ids[t["tid"]].add(cid)
        for ind in context[cid]["context"]["indications"]:
            ind_to_ids[ind["mesh_id"]].add(cid)
    pairs = []
    for q in queries:
        cid = q["annotation"]["gold_chembl_id"]
        if (
            q["identity_metadata"]["external_split"] != "development"
            or cid not in train_ids
        ):
            continue
        if all(q["missing"].values()):
            continue  # name-only не выдаётся за contextual training.
        pairs.append(
            dict(
                pair_id=stable_id(q["record_id"], cid),
                query_record_id=q["record_id"],
                candidate_id=cid,
                label=1,
                split="train",
                label_evidence="verified_reference_chain_same_identity",
                query_features=model_inputs(q),
                candidate_features=canonical[cid],
            )
        )
        possible = defaultdict(set)
        for t in context[cid]["context"]["targets"]:
            for other in target_to_ids[t["tid"]]:
                possible[other].add("same_canonical_target")
        for ind in context[cid]["context"]["indications"]:
            for other in ind_to_ids[ind["mesh_id"]]:
                possible[other].add("same_canonical_indication")
        key = context[cid]["identity_metadata"]["full_inchikey"]
        negatives = 0
        for other in sorted(possible):
            okey = context[other]["identity_metadata"]["full_inchikey"]
            if (
                other == cid
                or groups[other] == groups[cid]
                or not key
                or not okey
                or key[:14] == okey[:14]
            ):
                continue
            if external_partition(groups[other]) == "holdout":
                continue
            pairs.append(
                dict(
                    pair_id=stable_id(q["record_id"], other),
                    query_record_id=q["record_id"],
                    candidate_id=other,
                    label=0,
                    split="train",
                    label_evidence="distinct_parent_full_structure_connectivity_and_original_group",
                    mining_reason=sorted(possible[other]),
                    query_features=model_inputs(q),
                    candidate_features=canonical[other],
                )
            )
            negatives += 1
            if negatives >= 3:
                break
    atomic_json(out / "context_train_pairs_v1.json", pairs)
    atomic_json(
        out / "context_schema.json",
        dict(
            version=1,
            seed=567,
            model_feature_allowlist=FEATURE_FIELDS,
            context_fields=CONTEXT_FIELDS,
            metadata_only=[
                "confirmed_identifiers",
                "identity_metadata",
                "annotation",
                "provenance",
                "record_id",
                "overlap",
            ],
            query_context_policy="independent_source_only_never_joined_from_gold_candidate",
            candidate_context_policy="canonical_ChEMBL_text_no_IDs",
            pair_policy="external_dev_original_train_only_distinct_parent_and_connectivity",
            training_performed=False,
        ),
    )
    summary = dict(
        seed=567,
        queries=len(queries),
        verified_reference_chain=sum(
            q["annotation"]["label_status"] == "verified_reference_chain"
            for q in queries
        ),
        primary_intervention_alias_queries=sum(
            q["annotation"]["label_status"]
            == "primary_intervention_alias_relation_reference_crosswalk"
            for q in queries
        ),
        independently_human_adjudicated_gold=0,
        molecular_groups=overlap.group_id.nunique(),
        external_partition=overlap.external_split.value_counts().to_dict(),
        original_entity_splits=overlap.entity_original_split.value_counts().to_dict(),
        stage_c_entity_overlaps=int(overlap.stage_c_entity_overlap.sum()),
        stage_c_name_overlaps=int(overlap.stage_c_name_overlap.sum()),
        review_queue=len(review),
        contextual_queries=int(
            (~completeness[list(CONTEXT_FIELDS)].eq(False)).any(axis=1).sum()
        ),
        train_positive_pairs=sum(p["label"] == 1 for p in pairs),
        train_hard_negative_pairs=sum(p["label"] == 0 for p in pairs),
        training_ready=False,
        reason="small_selected_page_pilot_no_human_adjudication_limited_independent_query_context",
        confirmed_index_absence_queries=0,
        holdout_model_evaluations=0,
        independence="external_source_not_necessarily_unseen_entities",
        hashes={
            p.name: sha256_file(p)
            for p in [
                out / "external_queries_v1.json",
                out / "context_train_pairs_v1.json",
                out / "external_review_queue.json",
            ]
        },
    )
    atomic_json(out / "dataset_manifest.json", summary)
    return summary
