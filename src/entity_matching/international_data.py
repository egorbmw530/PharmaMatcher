"""International source records, evidence tiers, group splits and sealed benchmarks."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3

import pandas as pd

from .context_dataset import script_of, stable_id
from .integrity import normalize_name, sha256_file
from .storage import atomic_json, digest_json

CONTEXT_KEYS = (
    "developer",
    "sponsor",
    "mechanism",
    "targets",
    "indications",
    "molecule_type",
)
TRUSTED_TIERS = {"primary_reference_binding", "publisher_curated_reference_crosswalk"}


def source_entity_type(names, types=()):
    text = " ".join(names) + " " + " ".join(types)
    if re.search(r"biosimilar|生物类似|バイオシミラー", text, re.I):
        return "biosimilar"
    if re.search(r"[/+]|配合|复方", " ".join(names)):
        return "combination"
    return "active_ingredient"


def ingredient_prefix(value, lookup):
    """Resolve a curated single-ingredient clinical name without dropping salt words."""
    name = normalize_name(value)
    if re.search(r"\s/\s|\+", name):
        return None
    matches = []
    for end in [len(name), *[m.start() for m in re.finditer(" ", name)]]:
        prefix = name[:end]
        ids = lookup.get(prefix, [])
        if len(ids) != 1:
            continue
        tail = name[end:].strip()
        if not tail or re.match(
            r"^(?:\d|oral\b|injectable\b|injection\b|ophthalmic\b|topical\b|transdermal\b|inhalant\b|rectal\b|nasal\b|vaginal\b)",
            tail,
        ):
            matches.append((len(prefix), ids[0], prefix))
    return max(matches)[1:] if matches else None


def evidence(meta, field, quote):
    return dict(
        url=meta["url"],
        field=field,
        quote=quote,
        checksum=meta.get("sha256"),
        retrieved_at=meta["retrieved_at"],
        raw_file=meta.get("raw_file"),
    )


def record(source, sid, name, language, meta, context=None, **extra):
    context = {k: (context or {}).get(k) for k in CONTEXT_KEYS}
    return dict(
        record_id=stable_id(source, sid, name),
        source=source,
        source_record_id=str(sid),
        source_url=meta["url"],
        source_version=meta.get("source_version"),
        original_name=name,
        normalized_name=normalize_name(name),
        name_type="research_code"
        if re.fullmatch(r"[a-z]{1,10}\d+[a-z]?", normalize_name(name))
        else "ingredient_name",
        language=language,
        script=script_of(name),
        entity_type="active_ingredient",
        preferred_name=name,
        reference_ids={},
        chembl_id=None,
        molecular_group_id=source + ":" + str(sid),
        **context,
        missing_fields=[k for k, v in context.items() if v is None or v == []],
        evidence=[],
        evidence_type="extracted_claim",
        verification_status="unverified",
        human_reviewed=False,
        retrieved_at=meta["retrieved_at"],
        publication_date=None,
        source_checksum=meta.get("sha256"),
        **extra,
    )


def context_features(value):
    """Context model inputs exclude every reference identifier and annotation."""
    return dict(
        original_name=value["original_name"],
        name_type=value["name_type"],
        language=value["language"],
        script=value["script"],
        **{k: value[k] for k in CONTEXT_KEYS},
        missing_fields=value["missing_fields"],
    )


def source_context_scope(value):
    """Count trial sponsor context once per source NCT, across intervention fields."""
    if value["source"] == "ClinicalTrials.gov":
        return value["source"], value["source_record_id"].split(":")[0]
    return value["source"], value.get(
        "context_source_record_id",
        value.get("source_record_group", value["source_record_id"]),
    )


def clean_vocabulary_fit_names(original_train, train_records, name_splits):
    """Reject new control-overlap documents while retaining historical Train scope."""
    allowed = []
    excluded = Counter()
    for row in train_records:
        if set(row["overlap"]["original_name_splits"]) & {"val", "test"}:
            excluded["old_validation_or_test_name"] += 1
        elif len(name_splits[row["normalized_name"]]) > 1:
            excluded["cross_new_split_name"] += 1
        elif row["verification_status"] in {
            "conflicting",
            "unverified",
            "aggregator_alias_claim",
            "product_to_ingredient_relation_only",
        }:
            excluded["unconfirmed_or_wrong_scope"] += 1
        else:
            allowed.append(row["original_name"])
    return sorted(set(original_train + allowed)), dict(excluded)


def split_group(group, original_split=None, protected=False, old_development=False):
    if protected or original_split == "test":
        return "holdout"
    if original_split == "validation" or old_development:
        return "development"
    bucket = int(stable_id("567", group), 16) % 100
    return "train" if bucket < 70 else "development" if bucket < 85 else "holdout"


def write_jsonl(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    with tmp.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare_international_dataset(root):
    root = Path(root)
    settings = json.loads(
        (root / "configs/international_research.json").read_text(encoding="utf-8")
    )
    source = root / settings["raw_source_dir"]
    out = root / settings["dataset_dir"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "freeze_manifest.json").exists():
        raise FileExistsError("International v1 is frozen")
    assets = json.loads((source / "data_assets.json").read_text(encoding="utf-8"))
    registry = pd.read_csv(root / "data/processed/aliases_clean.csv", dtype=str)
    lookup = (
        registry.groupby("normalized_name")
        .molecule_id.agg(lambda x: sorted(set(x)))
        .to_dict()
    )
    index_ids = set(registry.molecule_id)
    groups = (
        pd.read_csv(root / "data/extended/stage_d_v1/chembl_groups.csv", dtype=str)
        .set_index("chembl_id")
        .extended_group_id.to_dict()
    )
    splits = pd.read_csv(
        root / "data/training/siamese_splits.csv", dtype=str
    ).set_index("molecule_id")
    canonical = {
        x["chembl_id"]: x
        for x in (
            json.loads(l)
            for l in (root / "data/extended/stage_d_v1/chembl_context.jsonl").open(
                encoding="utf-8"
            )
        )
    }
    old_queries = json.loads(
        (root / "data/extended/stage_d_v1/external_queries_v1.json").read_text(
            encoding="utf-8"
        )
    )
    old_holdout = {
        q["identity_metadata"]["group_id"]
        for q in old_queries
        if q["identity_metadata"]["external_split"] == "holdout"
    }
    old_dev = {
        q["identity_metadata"]["group_id"]
        for q in old_queries
        if q["identity_metadata"]["external_split"] == "development"
    }
    c_queries = json.loads(
        (root / "reports/entity_matching/stage_c/queries_frozen.json").read_text(
            encoding="utf-8"
        )
    )
    c_names = {q["normalized_name"] for q in c_queries}
    d_names = {normalize_name(q["original_name"]) for q in old_queries}
    name_exposure = {}
    for s in ("train", "val", "test"):
        pairs = pd.read_csv(root / f"data/training/siamese_{s}.csv", dtype=str)
        name_exposure[s] = set(pairs.name_1.map(normalize_name)) | set(
            pairs.name_2.map(normalize_name)
        )
    records = []
    review = []
    # Small full-DB preferred-name reference, never full SQLite in RAM.
    con = sqlite3.connect(
        (root / "data/chembl_37.db").resolve().as_uri() + "?mode=ro", uri=True
    )
    full_names = defaultdict(list)
    full_meta = {}
    for (
        cid,
        pref,
        parent,
        key,
    ) in con.execute("""SELECT m.chembl_id,m.pref_name,p.chembl_id,s.standard_inchi_key
        FROM molecule_dictionary m LEFT JOIN molecule_hierarchy h ON h.molregno=m.molregno
        LEFT JOIN molecule_dictionary p ON p.molregno=h.parent_molregno
        LEFT JOIN compound_structures s ON s.molregno=m.molregno WHERE m.pref_name IS NOT NULL"""):
        full_names[normalize_name(pref)].append(cid)
        full_meta[cid] = dict(parent_id=parent, full_inchikey=key)
    con.close()
    index_keys = {
        canonical[cid]["identity_metadata"]["full_inchikey"]
        for cid in index_ids
        if canonical[cid]["identity_metadata"]["full_inchikey"]
    }
    index_parents = {
        canonical[cid]["identity_metadata"]["parent_id"] for cid in index_ids
    }

    def bind(value, cid, tier):
        value.update(
            chembl_id=cid,
            molecular_group_id=groups.get(
                cid, (full_meta.get(cid, {}).get("parent_id") or cid)
            ),
            verification_status=tier,
            evidence_type=tier,
        )
        value["reference_ids"]["chembl"] = cid

    # PatSnap: primary names and aliases are deliberately different evidence tiers.
    raw_path = root / assets["patsnap_drug.jsonl"]["path"]
    meta = assets["patsnap_drug.jsonl"]["provenance"]
    patsnap = [json.loads(line) for line in raw_path.open(encoding="utf-8")]
    for row_index, row in enumerate(patsnap):
        primary = row["drug_name"]
        english = [x["name"] for x in primary if x["lang"] == "EN"]
        etype = source_entity_type(english, row.get("drug_type") or [])
        candidates = {
            cid for name in english for cid in lookup.get(normalize_name(name), [])
        }
        full_candidates = {
            cid for name in english for cid in full_names.get(normalize_name(name), [])
        }
        target = (
            next(iter(candidates))
            if len(candidates) == 1 and etype == "active_ingredient"
            else None
        )
        absent = (
            next(iter(full_candidates))
            if not candidates
            and len(full_candidates) == 1
            and etype == "active_ingredient"
            else None
        )
        if absent:
            im = full_meta[absent]
            if (
                absent in index_ids
                or not im["full_inchikey"]
                or im["full_inchikey"] in index_keys
                or im["parent_id"] in index_parents
            ):
                absent = None
        ctx = dict(
            targets=row.get("target") or None,
            indications=row.get("disease") or None,
            molecule_type=row.get("drug_type") or None,
        )
        for field, values in [
            ("drug_name", primary),
            ("alias", row.get("alias") or []),
        ]:
            for ni, item in enumerate(values):
                value = record(
                    "PatSnap",
                    f"{row_index}:{field}:{ni}",
                    item["name"],
                    {"CN": "zh", "EN": "en", "JP": "ja", "KR": "ko"}.get(
                        item["lang"], item["lang"]
                    ),
                    meta,
                    ctx,
                )
                value.update(
                    entity_type=etype,
                    preferred_name=english[0] if english else None,
                    source_record_group=f"PatSnap:{row_index}",
                    source_entity_index=row_index,
                    molecular_group_id=f"PatSnap:{row_index}",
                    evidence=[
                        evidence(meta, f"line[{row_index + 1}].{field}[{ni}]", item)
                    ],
                    source_context_role="independent_aggregator_record",
                    context_source_record_id=f"PatSnap:{row_index}",
                )
                if field == "alias" and value["name_type"] != "research_code":
                    value["name_type"] = "untyped_alias"
                if target:
                    bind(
                        value,
                        target,
                        "aggregator_primary_name_reference_crosswalk"
                        if field == "drug_name"
                        else "aggregator_alias_claim",
                    )
                elif absent:
                    bind(value, absent, "aggregator_full_reference_index_absence_claim")
                    value["index_absence_evidence"] = dict(
                        reference_id=absent,
                        index_ids_sha256=digest_json(sorted(index_ids)),
                        **full_meta[absent],
                        related_parent_or_full_structure_present=False,
                        identity_independently_verified=False,
                    )
                else:
                    value["review_reason"] = (
                        "entity_scope_or_reference_identity_unresolved"
                    )
                records.append(value)
    # Mendeley final curated OSV mapping; MM8w* and DeepL Normalized Name are NOT labels.
    japanese = json.loads(
        (source / "japanese_table_asset.json").read_text(encoding="utf-8")
    )
    meta = japanese["provenance"]
    table = pd.read_csv(
        root / japanese["path"], sep="\t", dtype=str, keep_default_na=False
    )
    for i, row in table.iterrows():
        if row["OSV_ID"] in ("", "N/A"):
            continue
        ingredient = row["Ingredient"]
        mapping = ingredient_prefix(row["OSV_NAME"], lookup)
        value = record(
            "Japanese_RxNorm_mapping", row["NHIDPLC "], ingredient, "ja", meta
        )
        value.update(
            preferred_name=row["OSV_NAME"],
            source_record_group="JP:" + row["NHIDPLC "],
            reference_ids={"OSV_ID": row["OSV_ID"]},
            publication_date="2025-01-20",
            source_context_role="name_and_product_mapping_only",
            provider_reviewed_mapping=True,
            provider_review_scope="published_final_OSV_mapping_not_our_ChEMBL_crosswalk",
            evidence=[
                evidence(
                    meta,
                    f"row[{i + 2}].Ingredient/OSV_ID/OSV_NAME/OSV_CLASS",
                    {
                        k: row[k]
                        for k in (
                            "Ingredient",
                            "Japanse Drug Name",
                            "OSV_ID",
                            "OSV_NAME",
                            "OSV_CLASS",
                            "COMMENT",
                        )
                    },
                )
            ],
        )
        if (
            mapping
            and not row["COMMENT"]
            and source_entity_type([ingredient]) == "active_ingredient"
        ):
            bind(value, mapping[0], "publisher_curated_reference_crosswalk")
            value["reference_ids"]["matched_english_ingredient"] = mapping[1]
            value["evidence_type"] = (
                "curated_product_to_ingredient_mapping_plus_reference_crosswalk"
            )
        else:
            value["review_reason"] = (
                "unresolved_curated_concept_or_multi_ingredient_or_comment"
            )
        records.append(value)
        product = dict(value)
        product.update(
            record_id=stable_id("JP_product", row["NHIDPLC "]),
            original_name=row["Japanse Drug Name"],
            normalized_name=normalize_name(row["Japanse Drug Name"]),
            script=script_of(row["Japanse Drug Name"]),
            name_type="trade_product_name",
            entity_type="drug_product",
            verification_status="product_to_ingredient_relation_only",
            evidence_type="curated_product_mapping_not_molecule_identity",
        )
        records.append(product)
    # Independent trial intervention contexts; trial indications retain trial scope only.
    pages = json.loads(
        (source / "ctgov_context_pages.json").read_text(encoding="utf-8")
    )
    for page in pages:
        for study in (page["response"] or {}).get("studies", []):
            p = study["protocolSection"]
            nct = p["identificationModule"]["nctId"]
            sponsor = (
                p.get("sponsorCollaboratorsModule", {})
                .get("leadSponsor", {})
                .get("name")
            )
            for ii, intervention in enumerate(
                p.get("armsInterventionsModule", {}).get("interventions", [])
            ):
                if intervention.get("type") not in ("DRUG", "BIOLOGICAL"):
                    continue
                name = intervention.get("name", "")
                if not name:
                    continue
                names = [name, *intervention.get("otherNames", [])]
                ids = {cid for n in names for cid in lookup.get(normalize_name(n), [])}
                etype = source_entity_type([name])
                target = (
                    next(iter(ids))
                    if len(ids) == 1 and etype == "active_ingredient"
                    else None
                )
                for ni, alias in enumerate(names):
                    value = record(
                        "ClinicalTrials.gov",
                        f"{nct}:{ii}:{ni}",
                        alias,
                        "en",
                        page["provenance"],
                        dict(sponsor=sponsor),
                    )
                    value.update(
                        entity_type=etype,
                        source_record_group=f"{nct}:{ii}",
                        # Locator only; source_context_scope defines independence by NCT.
                        context_source_record_id=f"{nct}:{ii}",
                        molecular_group_id=f"{nct}:{ii}",
                        source_context_role="trial_sponsor_only_not_developer",
                        preferred_name=name,
                        publication_date=p.get("statusModule", {})
                        .get("lastUpdatePostDateStruct", {})
                        .get("date"),
                        trial_scope_conditions=p.get("conditionsModule", {}).get(
                            "conditions", []
                        ),
                        evidence=[
                            evidence(
                                page["provenance"],
                                f"{nct}.interventions[{ii}]",
                                intervention,
                            )
                        ],
                    )
                    if target:
                        bind(value, target, "primary_reference_binding")
                    else:
                        value["review_reason"] = (
                            "intervention_identity_or_scope_unresolved"
                        )
                    records.append(value)
    # Wikidata is review-only, even when explicit reference identifiers are supplied.
    wikidata = json.loads(
        (source / "wikidata_russian_claims.json").read_text(encoding="utf-8")
    )
    for item in (wikidata["response"] or {}).get("results", {}).get("bindings", []):
        cid = item["chembl"]["value"]
        name = item["ru"]["value"]
        sid = item["item"]["value"]
        value = record("Wikidata", sid, name, "ru", wikidata["provenance"])
        value.update(
            reference_ids={k: v["value"] for k, v in item.items()},
            preferred_name=item["en"]["value"],
            evidence=[evidence(wikidata["provenance"], "SPARQL.binding", item)],
            source_context_role="review_lead_only",
        )
        if cid in index_ids:
            bind(value, cid, "aggregator_identifier_claim_review_only")
        else:
            value["review_reason"] = "aggregator_not_primary_identity"
        records.append(value)
    # Cross-source disagreements are quarantined, never resolved by majority or model score.
    name_targets = defaultdict(set)
    for r in records:
        if r["chembl_id"] and r["entity_type"] == "active_ingredient":
            name_targets[r["normalized_name"]].add(r["chembl_id"])
    conflicts = {n: sorted(ids) for n, ids in name_targets.items() if len(ids) > 1}
    deduplicated = {}
    for r in records:
        if r["normalized_name"] in conflicts:
            r["verification_status"] = "conflicting"
            r["review_reason"] = "normalized_alias_multiple_distinct_IDs"
            r["alternative_candidates"] = conflicts[r["normalized_name"]]
        cid = r["chembl_id"]
        group = r["molecular_group_id"]
        original = splits.loc[cid, "split"] if cid in splits.index else None
        protected = group in old_holdout
        r["split"] = split_group(group, original, protected, group in old_dev)
        r["overlap"] = dict(
            original_entity_split=original,
            original_name_splits=[
                s for s, ns in name_exposure.items() if r["normalized_name"] in ns
            ],
            in_original_reference=cid in index_ids,
            stage_c_name=r["normalized_name"] in c_names,
            stage_d_name=r["normalized_name"] in d_names,
            stage_d_development_group=group in old_dev,
            stage_d_holdout_group=protected,
            pretraining="unknown",
        )
        r["tags"] = [r["language"], r["name_type"]]
        if re.search(
            r"hydrochlor|sodium|sulfate|hydrate|塩|盐|ナトリウム",
            r["original_name"],
            re.I,
        ):
            r["tags"].append("salt_or_derivative_lexical")
        if r["entity_type"] != "active_ingredient":
            r["tags"].append(r["entity_type"])
        deduplicated[r["record_id"]] = r
        if r["verification_status"] not in TRUSTED_TIERS:
            review.append(
                dict(
                    record_id=r["record_id"],
                    name=r["original_name"],
                    proposed_entity=cid,
                    alternatives=r.get("alternative_candidates", []),
                    reason=r.get("review_reason", r["verification_status"]),
                    evidence=r["evidence"],
                )
            )
    records = sorted(deduplicated.values(), key=lambda r: r["record_id"])
    # One molecular group may have only one split, including unresolved source records.
    group_splits = defaultdict(set)
    for r in records:
        group_splits[r["molecular_group_id"]].add(r["split"])
    assert all(len(s) == 1 for s in group_splits.values()), "Group split leakage"
    source_group_splits = defaultdict(set)
    for r in records:
        source_group_splits[r.get("source_record_group", r["source_record_id"])].add(
            r["split"]
        )
    assert all(len(s) == 1 for s in source_group_splits.values()), (
        "Source entity aliases cross splits"
    )
    processed = out / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    write_jsonl(processed / "records.jsonl", records)
    atomic_json(processed / "review_queue.json", review)
    atomic_json(processed / "conflicts.json", conflicts)
    pd.DataFrame(
        [
            dict(
                record_id=r["record_id"],
                source=r["source"],
                language=r["language"],
                entity_type=r["entity_type"],
                chembl_id=r["chembl_id"],
                group_id=r["molecular_group_id"],
                split=r["split"],
                verification_status=r["verification_status"],
                **r["overlap"],
            )
            for r in records
        ]
    ).to_csv(processed / "overlaps.csv", index=False)
    completeness = []
    for (source, language), g in pd.DataFrame(records).groupby(["source", "language"]):
        completeness.append(
            dict(
                source=source,
                language=language,
                records=len(g),
                unique_aliases=g.normalized_name.nunique(),
                entities=g.chembl_id.nunique(),
                groups=g.molecular_group_id.nunique(),
                **{
                    k: int(g[k].map(lambda v: v is not None and v != []).sum())
                    for k in CONTEXT_KEYS
                },
            )
        )
    pd.DataFrame(completeness).to_csv(processed / "completeness.csv", index=False)
    # Benchmark sources use known reference bindings only; aggregator claims stay conditional.
    benchmark = []
    seen = set()
    candidates = [
        r
        for r in records
        if r["split"] == "development"
        and r["chembl_id"] in index_ids
        and not r["overlap"]["stage_d_holdout_group"]
        and r["entity_type"] == "active_ingredient"
        and r["verification_status"]
        in (TRUSTED_TIERS | {"aggregator_primary_name_reference_crosswalk"})
    ]
    candidates.sort(
        key=lambda r: (r["verification_status"] not in TRUSTED_TIERS, r["record_id"])
    )
    counts = Counter()
    for r in candidates:
        key = (r["normalized_name"], r["chembl_id"])
        if key in seen or counts[r["language"]] >= 125:
            continue
        seen.add(key)
        counts[r["language"]] += 1
        benchmark.append(r)
    # Explicit source codes are separate, not fabricated translations.
    for r in candidates:
        key = (r["normalized_name"], r["chembl_id"])
        if (
            key not in seen
            and r["name_type"] == "research_code"
            and counts["code"] < 75
        ):
            seen.add(key)
            counts["code"] += 1
            benchmark.append(r)
    atomic_json(processed / "development_queries.json", benchmark)
    holdout = [r for r in records if r["split"] == "holdout"]
    write_jsonl(processed / "holdout_sealed.jsonl", holdout)
    # Expanded dictionary uses only Train, with primary/curated source evidence.
    expansion = [
        dict(
            name=r["normalized_name"],
            mol=r["chembl_id"],
            source_record_id=r["record_id"],
        )
        for r in records
        if r["split"] == "train"
        and r["chembl_id"] in index_ids
        and r["entity_type"] == "active_ingredient"
        and r["verification_status"] in TRUSTED_TIERS
    ]
    expansion = list({(x["name"], x["mol"]): x for x in expansion}.values())
    atomic_json(processed / "expanded_reference_aliases.json", expansion)
    absence = [
        r
        for r in records
        if r["split"] == "development"
        and r["verification_status"] == "aggregator_full_reference_index_absence_claim"
    ]
    absence = list(
        {(r["normalized_name"], r["chembl_id"]): r for r in absence}.values()
    )[:200]
    atomic_json(processed / "real_index_absence_conditional.json", absence)
    pair_summary = prepare_context_pairs(records, canonical, index_ids, processed)
    summary = dict(
        seed=567,
        records=len(records),
        sources=dict(Counter(r["source"] for r in records)),
        languages=dict(Counter(r["language"] for r in records)),
        unique_aliases=len({r["normalized_name"] for r in records}),
        entities=len({r["chembl_id"] for r in records if r["chembl_id"]}),
        molecular_groups=len(group_splits),
        splits=dict(Counter(r["split"] for r in records)),
        verification_status=dict(Counter(r["verification_status"] for r in records)),
        conflicting_aliases=len(conflicts),
        review_queue=len(review),
        development_queries=len(benchmark),
        development_groups=len({r["molecular_group_id"] for r in benchmark}),
        development_languages=dict(Counter(r["language"] for r in benchmark)),
        expanded_aliases=len(expansion),
        conditional_real_absence=len(absence),
        human_reviewed_by_project=0,
        holdout_evaluations=0,
        raw_patsnap_records=len(patsnap),
        raw_japanese_rows=len(table),
        ctgov_studies=sum(len((p["response"] or {}).get("studies", [])) for p in pages),
        context_pairs=pair_summary,
        context_training_ready=False,
        readiness_reason="Insufficient independent non-name context coverage and primary multilingual adjudication; no matched developer/mechanism fields",
    )
    atomic_json(out / "dataset_manifest.json", summary)
    atomic_json(
        out / "schema.json",
        dict(
            required_fields=list(records[0]),
            context_keys=CONTEXT_KEYS,
            human_reviewed_policy="never_set_by_automation",
            model_input_allowlist=list(context_features(records[0])),
            semantics="preserve_product_salt_parent_biosimilar_combination_trial_and_class_scopes",
        ),
    )
    freeze = dict(
        seed=567,
        holdout_sealed_before_method_tuning=True,
        holdout_evaluations=0,
        files={
            p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(processed.rglob("*"))
            if p.is_file()
        },
    )
    atomic_json(out / "freeze_manifest.json", freeze)
    return summary


def prepare_context_pairs(records, canonical, index_ids, out):
    """Train-only source/source positives and conservative canonical-context hard negatives."""
    eligible = [
        r
        for r in records
        if r["split"] == "train"
        and r["verification_status"] in TRUSTED_TIERS
        and r["chembl_id"] in index_ids
        and r["overlap"]["original_entity_split"] == "train"
        and len(r["missing_fields"]) < len(CONTEXT_KEYS)
    ]
    by_entity = defaultdict(dict)
    for r in eligible:
        by_entity[r["chembl_id"]].setdefault(
            r.get("context_source_record_id", r["source_record_group"]), r
        )
    selected = {cid: list(v.values())[:8] for cid, v in by_entity.items()}
    targets = defaultdict(set)
    indications = defaultdict(set)
    for cid in selected:
        for t in canonical[cid]["context"]["targets"]:
            targets[t["tid"]].add(cid)
        for t in canonical[cid]["context"]["indications"]:
            indications[t["mesh_id"]].add(cid)
    pairs = []
    counts = Counter()
    negative_seen = set()
    for cid, values in sorted(selected.items()):
        for left, right in zip(values, values[1:]):
            pairs.append(
                dict(
                    left_record_id=left["record_id"],
                    right_record_id=right["record_id"],
                    label=1,
                    split="train",
                    evidence="same_reference_identity_distinct_source_intervention_records",
                    context_class="both_independent",
                    left_features=context_features(left),
                    right_features=context_features(right),
                )
            )
            counts["both_independent_positive"] += 1
        possibilities = defaultdict(set)
        for t in canonical[cid]["context"]["targets"]:
            for other in targets[t["tid"]]:
                possibilities[other].add("same_target")
        for t in canonical[cid]["context"]["indications"]:
            for other in indications[t["mesh_id"]]:
                possibilities[other].add("same_indication")
        for other in selected:
            if (
                other != cid
                and normalize_name(values[0]["original_name"])[:4]
                == normalize_name(selected[other][0]["original_name"])[:4]
            ):
                possibilities[other].add("similar_name_or_code")
        meta = canonical[cid]["identity_metadata"]
        key = meta["full_inchikey"]
        made = 0
        for other in sorted(possibilities):
            om = canonical[other]["identity_metadata"]
            okey = om["full_inchikey"]
            if (
                other == cid
                or om["group_id"] == meta["group_id"]
                or not key
                or not okey
                or key[:14] == okey[:14]
            ):
                continue
            pair_key = tuple(sorted([cid, other]))
            if pair_key in negative_seen:
                continue
            negative_seen.add(pair_key)
            left, right = values[0], selected[other][0]
            pairs.append(
                dict(
                    left_record_id=left["record_id"],
                    right_record_id=right["record_id"],
                    label=0,
                    split="train",
                    evidence="different_confirmed_reference_ID_parent_groups_and_structure_connectivity",
                    mining_reason=sorted(possibilities[other]),
                    context_class="both_independent",
                    left_features=context_features(left),
                    right_features=context_features(right),
                )
            )
            counts["both_independent_negative"] += 1
            made += 1
            if made >= 4:
                break
    write_jsonl(out / "context_train_pairs.jsonl", pairs)
    return dict(
        counts,
        train_entities=len(selected),
        train_independent_records=sum(len(v) for v in selected.values()),
        one_independent_one_canonical=0,
        missing_context_pairs=0,
        conflicting_pairs=0,
        training_performed=False,
    )
