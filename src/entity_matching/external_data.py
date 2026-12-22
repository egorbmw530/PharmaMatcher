"""Извлечение локальных утверждений команды. Совпадение имён не подтверждает identity."""

from collections import defaultdict
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd

from .integrity import normalize_name, sha256_file
from .storage import digest_json, atomic_json

MISSING = {
    "",
    "null",
    "none",
    "нет данных",
    "нет",
    "—",
    "н/д",
    "н/п",
    "нет (не зарегистрирован)",
}
URL_RX = re.compile(r'https?://[^\s;\]\)"<>]+')


def present(value):
    return value is not None and str(value).strip().casefold() not in MISSING


def read_xlsx(path):
    """Только чтение OOXML, сохранённые значения. Формулы/эталон не меняются."""
    ns = {
        "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for item in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(
                "s:si", ns
            ):
                shared.append("".join(t.text or "" for t in item.findall(".//s:t", ns)))
        relations = {
            r.attrib["Id"]: r.attrib["Target"]
            for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        }
        for sheet in ET.fromstring(z.read("xl/workbook.xml")).findall(
            "s:sheets/s:sheet", ns
        ):
            target = relations[sheet.attrib["{" + ns["r"] + "}id"]]
            member = target.lstrip("/") if target.startswith("/") else "xl/" + target
            data = ET.fromstring(z.read(member))
            rows = []
            for row in data.findall("s:sheetData/s:row", ns):
                values = []
                for c in row.findall("s:c", ns):
                    letters = re.match(r"[A-Z]+", c.attrib["r"])[0]
                    col = 0
                    for letter in letters:
                        col = col * 26 + ord(letter) - 64
                    while len(values) < col:
                        values.append(None)
                    if c.attrib.get("t") == "inlineStr":
                        value = "".join(t.text or "" for t in c.findall(".//s:t", ns))
                    else:
                        v = c.find("s:v", ns)
                        value = v.text if v is not None else None
                        if c.attrib.get("t") == "s" and value is not None:
                            value = shared[int(value)]
                    values[col - 1] = value
                rows.append((int(row.attrib["r"]), values))
            yield sheet.attrib["name"], rows


def alias_parts(value):
    if not present(value):
        return []
    result = []
    for part in str(value).split(";"):
        part = part.strip()
        if not present(part) or part.lower().startswith("протокол"):
            continue
        note = (
            "не подтвержд" in part.casefold()
            or "уточнить" in part.casefold()
            or "…" in part
        )
        name = re.sub(r"\s*\([^)]*\)", "", part).strip()
        if present(name):
            result.append((name, note, part))
    return result


def extract_team_dataset(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assertions = []
    entities = {}
    aliases = []
    inventory = []
    file_hashes = {}

    def provenance(
        path,
        sheet,
        row,
        column,
        quote,
        urls=(),
        publication_date=None,
        retrieved_at=None,
    ):
        relative = path.relative_to(root).as_posix()
        if relative not in file_hashes:
            file_hashes[relative] = sha256_file(path)
        return dict(
            source_file=relative,
            source_sha256=file_hashes[relative],
            source_sheet=sheet,
            source_row=row,
            source_field=column,
            field_quote=str(quote),
            source_urls=list(urls),
            publication_date=publication_date,
            retrieved_at=retrieved_at,
            external_sources_fetched=False,
        )

    def entity(key, name, origin):
        if key not in entities:
            entities[key] = dict(
                entity_id=key,
                preferred_name=name,
                origin=origin,
                gold_chembl_id=None,
                review_status="unverified_external_identity",
            )

    def add(
        key,
        field,
        value,
        prov,
        relation="context_claim",
        review="team_asserted_unverified",
    ):
        if not present(value):
            return None
        record = dict(
            entity_id=key,
            field=field,
            value=str(value),
            relation=relation,
            review_status=review,
            **prov,
        )
        record["assertion_id"] = "a_" + digest_json(record)[:24]
        assertions.append(record)
        return record["assertion_id"]

    def alias(key, name, kind, prov, uncertain=False):
        if not present(name):
            return
        relation = "product_ingredient_claim" if kind == "trade_name" else "alias_claim"
        if re.search(
            r"\b(adipate|hydrochloride|succinate|sodium|free base)\b", name, re.I
        ):
            relation = "derivative_claim"
        aid = add(
            key,
            "name",
            name,
            prov,
            relation,
            "explicitly_unconfirmed" if uncertain else "team_asserted_unverified",
        )
        aliases.append(
            dict(
                entity_id=key,
                raw_name=name,
                normalized_name=normalize_name(name),
                name_kind=kind,
                relation=relation,
                assertion_id=aid,
                explicitly_unconfirmed=uncertain,
                script="cyrillic"
                if re.search("[А-Яа-яЁё]", name)
                else (
                    "kana"
                    if re.search("[\u3040-\u30ff]", name)
                    else (
                        "han" if re.search("[\u3400-\u9fff]", name) else "latin_or_code"
                    )
                ),
            )
        )

    clinical = root / "teammates/PharmaRadar/data"
    mol_path = clinical / "processed/molecules.csv"
    molecules = pd.read_csv(mol_path, dtype=str, keep_default_na=False)
    trials = pd.read_csv(
        clinical / "processed/clinical_trials.csv", dtype=str, keep_default_na=False
    )
    evidence = pd.read_csv(
        clinical / "manual/clinical_evidence.csv", dtype=str, keep_default_na=False
    )
    links = pd.read_csv(
        clinical / "processed/trial_molecules.csv", dtype=str, keep_default_na=False
    )
    for path in clinical.rglob("*.csv"):
        inventory.append(
            dict(
                path=path.relative_to(root).as_posix(),
                sha256=sha256_file(path),
                use="local_team_claims",
            )
        )
    for i, m in molecules.iterrows():
        key = "team:clinical:" + m.molecule_id
        entity(key, m.preferred_name, "clinical_ten_molecule_smoke")
        for field in ("preferred_name", "synonyms", "development_codes"):
            values = [m[field]] if field == "preferred_name" else json.loads(m[field])
            for name in values:
                prov = provenance(mol_path, "", i + 2, field, m[field])
                alias(
                    key,
                    name,
                    "research_code"
                    if field == "development_codes"
                    else ("preferred_name" if field == "preferred_name" else "synonym"),
                    prov,
                    uncertain=name == "SMT112",
                )
        for field in (
            "molecule_type",
            "mechanism_of_action",
            "chembl_id",
            "pubchem_cid",
            "inchikey",
            "smiles",
        ):
            add(key, field, m[field], provenance(mol_path, "", i + 2, field, m[field]))
        for _, link in links[links.molecule_id == m.molecule_id].iterrows():
            for j, t in trials[trials.trial_id == link.trial_id].iterrows():
                for field in (
                    "source_trial_id",
                    "country",
                    "condition",
                    "indication",
                    "sponsor",
                    "description",
                    "source_url",
                ):
                    add(
                        key,
                        field,
                        t[field],
                        provenance(
                            clinical / "processed/clinical_trials.csv",
                            "",
                            j + 2,
                            field,
                            t[field],
                            URL_RX.findall(t.source_url),
                            t.publication_date if present(t.publication_date) else None,
                            t.retrieved_at if present(t.retrieved_at) else None,
                        ),
                        "trial_context_claim",
                    )
        for j, e in evidence[evidence.molecule_id == m.molecule_id].iterrows():
            urls = (
                json.loads(e.source_url)
                if e.source_url.startswith("[")
                else URL_RX.findall(e.source_url)
            )
            # Результаты/баллы/исходы не извлекаются как признаки идентичности.
            add(
                key,
                "indication",
                e.indication,
                provenance(
                    clinical / "manual/clinical_evidence.csv",
                    "",
                    j + 2,
                    "indication",
                    e.indication,
                    urls,
                    e.publication_date if present(e.publication_date) else None,
                    e.retrieved_at,
                ),
                "trial_context_claim",
            )
    for path in sorted((root / "teammates/molradar_project/examples").glob("*.xlsx")):
        inventory.append(
            dict(
                path=path.relative_to(root).as_posix(),
                sha256=sha256_file(path),
                use="local_team_claims_no_source_fetch",
            )
        )
        sheets = dict(read_xlsx(path))
        if "Синонимы" in sheets:
            for row, values in sheets["Синонимы"][1:]:
                if len(values) < 2 or not present(values[0]):
                    continue
                key = "team:clinical:" + values[0]
                entity(key, values[1], "clinical_ten_molecule_smoke")
                for col, kind in (
                    (1, "preferred_name"),
                    (2, "research_code"),
                    (3, "trade_name"),
                    (4, "synonym"),
                    (5, "russian_name"),
                ):
                    if col >= len(values):
                        continue
                    for name, uncertain, raw in alias_parts(values[col]):
                        p = provenance(path, "Синонимы", row, str(col + 1), values[col])
                        p["source_reference_text"] = (
                            values[6] if len(values) > 6 else None
                        )
                        alias(key, name, kind, p, uncertain)
            # Строки основной таблицы связываются только с явной локальной строкой МНН,
            # не с чужими аналогами по мишени; эта связь остаётся team asserted.
            for sheet, rows in sheets.items():
                if sheet in ("Синонимы", "Исследования") or not rows:
                    continue
                header = rows[0][1]
                if not header or "МНН (код)" not in header:
                    continue
                for row, values in rows[1:]:
                    if not values or not present(values[0]):
                        continue
                    canonical = str(values[0]).split(" (")[0].strip()
                    matching = [
                        k
                        for k, v in entities.items()
                        if k.startswith("team:clinical:")
                        and v["preferred_name"] == canonical
                    ]
                    if len(matching) != 1:
                        continue
                    key = matching[0]
                    for title, field in [
                        ("Оригинатор", "developer"),
                        ("Механизм действия", "mechanism_of_action"),
                        ("Класс", "molecule_type"),
                        ("Целевое показание", "indication"),
                        ("Биомаркер и тест", "biomarker_context"),
                    ]:
                        if title not in header:
                            continue
                        col = header.index(title)
                        if col < len(values):
                            add(
                                key,
                                field,
                                values[col],
                                provenance(path, sheet, row, title, values[col]),
                            )
        if "Сводка" in sheets and "Источники и пробелы" in sheets:
            sources = {
                str(v[0]): str(v[1])
                for _, v in sheets["Источники и пробелы"]
                if len(v) > 1 and present(v[0]) and present(v[1])
            }
            for row, v in sheets["Сводка"]:
                if len(v) < 13 or not str(v[0]).isdigit():
                    continue
                primary = str(v[1]).split(" (")[0].strip()
                key = "team:radar:" + normalize_name(primary)
                entity(key, primary, "ten_development_codes_smoke")
                urls = URL_RX.findall(sources.get(primary, ""))
                p = provenance(
                    path,
                    "Сводка",
                    row,
                    "МНН / код",
                    v[1],
                    urls,
                    retrieved_at="2026-11-28",
                )
                alias(key, primary, "research_code", p)
                for alternate in re.findall(r"\(([^)]+)\)", str(v[1])):
                    alias(key, alternate, "synonym", p)
                for name, uncertain, raw in alias_parts(v[12]):
                    alias(
                        key,
                        name,
                        "synonym",
                        provenance(
                            path,
                            "Сводка",
                            row,
                            "Синонимы / альтернативные названия",
                            v[12],
                            urls,
                            retrieved_at="2026-11-28",
                        ),
                        uncertain,
                    )
                for col, field in (
                    (2, "molecule_type_and_developer"),
                    (3, "mechanism_of_action"),
                    (4, "indication_and_phase"),
                    (5, "source_identifiers"),
                ):
                    add(
                        key,
                        field,
                        v[col],
                        provenance(
                            path,
                            "Сводка",
                            row,
                            str(col + 1),
                            v[col],
                            urls,
                            retrieved_at="2026-11-28",
                        ),
                    )
                for _, v2 in sheets.get("Формат передачи (6 полей)", []):
                    if len(v2) > 7 and str(v2[0]) == str(v[0]):
                        add(
                            key,
                            "developer_context",
                            v2[7],
                            provenance(
                                path,
                                "Формат передачи (6 полей)",
                                int(v2[0]) + 1,
                                "5. Препараты на рынке",
                                v2[7],
                                urls,
                            ),
                            "context_claim_not_identity",
                        )
        for sheet, rows in sheets.items():
            if sheet != "Аналоги (синонимы по классу)":
                continue
            for row, v in rows:
                if len(v) < 7 or row < 5 or not present(v[1]):
                    continue
                # "Синонимы по классу" в заголовке НЕ означает identity/alias исходной молекулы.
                key = "team:analog:" + digest_json([path.name, sheet, v[1]])[:20]
                entity(key, v[1], "class_analog_review_only")
                urls = URL_RX.findall(str(v[6]))
                add(
                    key,
                    "class_analog_of",
                    v[0],
                    provenance(path, sheet, row, "Исходная молекула", v[0], urls),
                    "related_class_not_identity",
                )
                add(
                    key,
                    "name_mention",
                    v[1],
                    provenance(path, sheet, row, "Аналог", v[1], urls),
                    "unverified_name_mention",
                )
                for col, field in (
                    (2, "developer"),
                    (3, "target_or_class"),
                    (6, "source_reference_text"),
                ):
                    add(
                        key,
                        field,
                        v[col],
                        provenance(path, sheet, row, str(col + 1), v[col], urls),
                    )
    # Дополнительные сведения встроенного JSON сохраняются как контекст, не как новые aliases.
    builtin = root / "teammates/molradar_project/molradar/data/builtin_nsclc_v3.json"
    doc = json.loads(builtin.read_text(encoding="utf-8"))
    inventory.append(
        dict(
            path=builtin.relative_to(root).as_posix(),
            sha256=sha256_file(builtin),
            use="context_only",
        )
    )
    for section in ("molecules", "screening"):
        for i, m in enumerate(doc.get(section, [])):
            name = m.get("id", "")
            matches = [
                k
                for k, e in entities.items()
                if normalize_name(e["preferred_name"]) == normalize_name(name)
            ]
            if len(matches) != 1:
                continue
            key = matches[0]
            for field in ("name", "subtype", "screen"):
                if field in m:
                    add(
                        key,
                        "builtin_" + field,
                        json.dumps(m[field], ensure_ascii=False),
                        provenance(builtin, section, i + 1, field, m[field]),
                        "context_only_no_identity_proof",
                    )
    # Формальные target mentions с полярностью. Не считать regex-разметку подтверждёнными targets.
    target_rx = re.compile(
        r"\b(?:HER2|HER3|ERBB2|EGFR|ROS1|TROP-?2|c-Met|PD-?1|PD-?L1|VEGF-A|KRAS|PARP1|BTK|DNA-PK|CDK12/13|NaV1\.8)\b",
        re.I,
    )
    for a in list(assertions):
        if "mechanism" not in a["field"] and a["field"] not in (
            "target_or_class",
            "biomarker_context",
        ):
            continue
        for match in target_rx.finditer(a["value"]):
            negative = bool(
                re.search(
                    r"не действует на\s*$",
                    a["value"][max(0, match.start() - 20) : match.start()],
                    re.I,
                )
            )
            add(
                a["entity_id"],
                "target_mention_negated" if negative else "target_mention",
                match.group(),
                {
                    k: a[k]
                    for k in (
                        "source_file",
                        "source_sha256",
                        "source_sheet",
                        "source_row",
                        "source_field",
                        "field_quote",
                        "source_urls",
                        "publication_date",
                        "retrieved_at",
                        "external_sources_fetched",
                    )
                },
                "derived_mention_not_confirmed_target",
            )
    # Дедупликация запросов не теряет provenance; разные source entity IDs не склеиваются.
    grouped = defaultdict(list)
    for a in aliases:
        grouped[a["entity_id"], a["normalized_name"]].append(a)
    queries = []
    for (key, norm), items in sorted(grouped.items()):
        queries.append(
            dict(
                query_id="q_" + digest_json([key, norm])[:24],
                entity_id=key,
                raw_name=items[0]["raw_name"],
                normalized_name=norm,
                name_kinds=sorted(set(x["name_kind"] for x in items)),
                scripts=sorted(set(x["script"] for x in items)),
                assertion_ids=sorted(set(x["assertion_id"] for x in items)),
                explicitly_unconfirmed=any(x["explicitly_unconfirmed"] for x in items),
                derivative_claim=any(
                    x["relation"] == "derivative_claim" for x in items
                ),
                gold_chembl_id=None,
                review_status="unverified_external_identity",
                split="external_practical_smoke_frozen",
                independence="not_established",
            )
        )
    assertions = list({a["assertion_id"]: a for a in assertions}.values())
    for filename, values in [
        ("assertions.json", assertions),
        ("entities.json", list(entities.values())),
        ("queries_frozen.json", queries),
        ("source_inventory.json", inventory),
    ]:
        atomic_json(out / filename, values)
    atomic_json(
        out / "freeze_manifest.json",
        dict(
            seed=567,
            queries_sha256=sha256_file(out / "queries_frozen.json"),
            assertions_sha256=sha256_file(out / "assertions.json"),
            entities=len(entities),
            queries=len(queries),
            label_policy="no independently verified external identity; no holdout tuning",
            source_fetches=0,
        ),
    )
    return list(entities.values()), queries, assertions


def overlap_audit(root, entities, queries, out):
    root, out = Path(root), Path(out)
    registry = pd.read_csv(
        root / "data/processed/aliases_clean.csv", dtype=str, keep_default_na=False
    )
    splits = pd.read_csv(
        root / "data/training/siamese_splits.csv", dtype=str
    ).set_index("molecule_id")
    name_ids = (
        registry.groupby("normalized_name")
        .molecule_id.agg(lambda x: sorted(set(x)))
        .to_dict()
    )
    exposure = {}
    for split in ("train", "val", "test"):
        pairs = pd.read_csv(root / f"data/training/siamese_{split}.csv", dtype=str)
        exposure[split] = set(pairs.name_1) | set(pairs.name_2)
    by_entity = defaultdict(list)
    rows = []
    for q in queries:
        ids = name_ids.get(q["normalized_name"], [])
        row = dict(
            query_id=q["query_id"],
            entity_id=q["entity_id"],
            raw_name=q["raw_name"],
            name_ids=ids,
            name_splits=[
                s for s, names in exposure.items() if q["normalized_name"] in names
            ],
            explicit_unconfirmed=q["explicitly_unconfirmed"],
            derivative_claim=q["derivative_claim"],
        )
        rows.append(row)
        if (
            not q["explicitly_unconfirmed"]
            and not q["derivative_claim"]
            and len(ids) == 1
        ):
            by_entity[q["entity_id"]].append(ids[0])
    entity_rows = []
    for entity in entities:
        ids = sorted(set(by_entity[entity["entity_id"]]))
        candidate = ids[0] if len(ids) == 1 else None
        partition = (
            splits.loc[candidate, "split"] if candidate in splits.index else None
        )
        if entity["origin"] == "class_analog_review_only" or len(ids) > 1:
            status = "unverified"
        elif candidate and partition == "train":
            status = "known_training_reference_overlap"
        elif candidate:
            status = "not_train_present_in_reference_by_provisional_crosswalk"
        else:
            status = "no_exact_alias_overlap_entity_presence_unverified"
        entity_rows.append(
            dict(
                **entity,
                reference_candidate_ids=ids,
                provisional_reference_id=candidate,
                entity_reference_split=partition,
                exposure_class=status,
                classification_is_identity_proof=False,
                reference_scope="local_phase_ge_1_clean_registry",
            )
        )
    atomic_json(out / "name_overlaps.json", rows)
    atomic_json(out / "entity_overlaps.json", entity_rows)
    pd.DataFrame(
        [
            {
                **r,
                "name_ids": ";".join(r["name_ids"]),
                "name_splits": ";".join(r["name_splits"]),
            }
            for r in rows
        ]
    ).to_csv(out / "name_overlaps.csv", index=False)
    pd.DataFrame(entity_rows).to_csv(out / "entity_overlaps.csv", index=False)
    context = []
    assertions = json.loads((out / "assertions.json").read_text(encoding="utf-8"))
    for e in entities:
        values = [a for a in assertions if a["entity_id"] == e["entity_id"]]
        fields = set(a["field"] for a in values)
        context.append(
            dict(
                entity_id=e["entity_id"],
                origin=e["origin"],
                name=present(e["preferred_name"]),
                retrieval_query_available=bool(
                    [q for q in queries if q["entity_id"] == e["entity_id"]]
                ),
                developer=bool(fields & {"developer", "sponsor"}),
                developer_embedded_in_text=bool(
                    fields & {"molecule_type_and_developer", "developer_context"}
                ),
                mechanism=bool(fields & {"mechanism_of_action"}),
                explicit_target_or_class="target_or_class" in fields,
                target_mentions_derived="target_mention" in fields,
                indication=bool(fields & {"indication", "indication_and_phase"}),
                molecule_type=bool(
                    fields & {"molecule_type", "molecule_type_and_developer"}
                ),
                source_urls=any(a["source_urls"] for a in values),
                verified_identity=False,
            )
        )
    pd.DataFrame(context).to_csv(out / "context_completeness.csv", index=False)
    return entity_rows, rows, context
