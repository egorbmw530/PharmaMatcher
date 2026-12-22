"""E2: офлайн реестр доказательств и групповые выборки, без вызова моделей.

Идентичность (полный InChIKey / однозначное исходное соответствие) отделена
от пригодности имени для supervision и от лицензии. Source assertions не
исчезают при конфликте. Чужие корпуса и замороженные Holdout не изменяются.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import sqlite3
import unicodedata
from urllib.parse import urljoin
import zipfile

from bs4 import BeautifulSoup

from .integrity import normalize_name, sha256_file
from .international_normalization import scripts, chinese_variant
from .storage import atomic_json, digest_json

SEED = 567
LANGUAGES = ("en", "ja", "zh", "ru")
DIRECTIONS = tuple(itertools.combinations_with_replacement(LANGUAGES, 2))
KEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
CAS_RE = re.compile(r"\b\d{2,7}-\d{2}-\d\b")
TRAIN_SPLITS = {"Train", "Development", "Test"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


@contextmanager
def atomic_text(path):
    """Only the E2 output file is replaced; never partially publish a table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def write_jsonl(path, rows):
    with atomic_text(path) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path, rows, fields):
    with atomic_text(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False)
                    if isinstance(v, (list, dict))
                    else v
                    for k, v in row.items()
                    if k in fields
                }
            )


def stable_id(namespace, value):
    """Stable, order-independent, explicitly namespaced; no fabricated ChEMBL."""
    return "PME2-" + hashlib.sha256((namespace + ":" + value).encode()).hexdigest()[:24]


def exact_key(value):
    # Case, whitespace and Unicode width only. No fuzzy, salt deletion or stems.
    return (
        re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value)))
        .strip()
        .casefold()
    )


def valid_cas(value):
    digits = value.replace("-", "")
    return bool(CAS_RE.fullmatch(value)) and sum(
        int(x) * i for i, x in enumerate(reversed(digits[:-1]), 1)
    ) % 10 == int(digits[-1])


def is_research_code(name):
    return "CODE" in name["name_type"].upper() or bool(
        re.fullmatch(r"[A-Za-z]{1,10}[ -]?\d+[A-Za-z]?", name["original_name"])
    )


def declared_other_language(name_type):
    """Latin script alone is not evidence of English: respect dictionary tags."""
    return {
        "INN_FRENCH": "fr",
        "DCF": "fr",
        "INN_SPANISH": "es",
        "INN_LATIN": "la",
    }.get(str(name_type).upper())


def new_split(group):
    value = int(hashlib.sha256(f"{SEED}:{group}".encode()).hexdigest()[:16], 16) / 2**64
    return "Train" if value < 0.70 else "Development" if value < 0.85 else "Test"


def safe_negative(a, b):
    """Different groups and structures; exclude equal connectivity/stereoisomers.

    This is a conservative proposed hard-negative policy, not a claim that
    chemical structure alone establishes every pharmacological distinction.
    """
    ka, kb = a.get("full_inchikey") or "", b.get("full_inchikey") or ""
    return bool(
        KEY_RE.fullmatch(ka)
        and KEY_RE.fullmatch(kb)
        and a["group_id"] != b["group_id"]
        and ka[:14] != kb[:14]
        and a["entity_type"] == b["entity_type"] == "molecular_substance"
    )


def tfda_identity_candidate(row, ingredients):
    """Only raw substance + exactly one declared ingredient, exact English bridge.

    Manufacturer suffixes in quotes are removed ONLY from the matching key,
    never promoted as a new source name. Hydrates/salts/stereo remain intact.
    Products and multiple components always remain source relations.
    """
    if row.get("許可證種類") != "原料藥":
        return None, "product_or_non_substance"
    names = sorted(set(x.strip() for x in ingredients if x.strip()))
    if len(names) != 1:
        return None, "missing_or_multiple_ingredients"
    english = re.sub(
        r'\s*["“〝][^"”〞]*["”〞]\s*$', "", row.get("英文品名", "")
    ).strip()
    if exact_key(english) != exact_key(names[0]):
        return None, "english_substance_ingredient_disagreement"
    name = row.get("中文品名", "").strip()
    if not re.search(r"[\u4e00-\u9fff]", name) or re.search(
        r'["“”〝〞★*\d]|錠|膠囊|注射|溶液|顆粒|粉末|藥用|配方|混合', name
    ):
        return None, "material_label_not_clean_molecular_name"
    if re.search(
        r"\b(solution|mixture|pellets|powder|concentrate|extract|suspension|gel)\b",
        english,
        re.I,
    ):
        return None, "material_form_requires_review"
    return names[0], "official_raw_substance_single_ingredient"


class Registry:
    def __init__(self, root, config):
        self.root = Path(root)
        self.config = config
        self.out = self.root / config["dataset"]
        self.processed = self.out / "processed"
        self.processed.mkdir(parents=True, exist_ok=True)
        self.entities = {}
        self.names = {}
        self.links = []
        self.relations = []
        self.claims = []
        self.xrefs = []
        self.chembl = {}
        self.by_key = defaultdict(set)
        self.by_english = defaultdict(set)
        self.by_cas = defaultdict(set)
        self.protected = self.load_protected_metadata()
        self.historical_names = set()
        self.historical_record_ids = set()
        self.d8_audit = Counter()
        self.new_source_counts = Counter()
        self.excluded_language_names = []
        self.non_target_language_norms = set()

    def load_protected_metadata(self):
        """Exclusion IDs from public split/overlap metadata, never sealed labels.

        Coordinator ACL can differ between execution accounts. Reconstructing
        exclusions from versioned annotation metadata needs no ACL changes.
        """
        groups = {}
        with (self.root / "data/extended/stage_d_v1/chembl_groups.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            groups.update(
                (r["chembl_id"], r["extended_group_id"]) for r in csv.DictReader(f)
            )
        protected_ids, protected_groups = set(), set()
        with (self.root / "data/training/siamese_splits.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            for r in csv.DictReader(f):
                if r["split"] == "test":
                    protected_ids.add(r["molecule_id"])
                    protected_groups.add(groups.get(r["molecule_id"], r["group_id"]))
        with (self.root / "data/external/international_v2/processed/overlaps.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            for r in csv.DictReader(f):
                if r["split"] == "holdout" or r["stage_d_holdout_group"] == "True":
                    protected_groups.add(r["group_id"])
                    if r["chembl_id"]:
                        protected_ids.add(r["chembl_id"])
        # D2 overlaps carry split metadata only, no query/evidence content.
        with (self.root / "data/extended/stage_d_v1/external_overlaps.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            for r in csv.DictReader(f):
                if r.get("external_split") == "holdout":
                    if r.get("group_id"):
                        protected_groups.add(r["group_id"])
                    if r.get("chembl_id"):
                        protected_ids.add(r["chembl_id"])
        protected_ids.update(c for c, g in groups.items() if g in protected_groups)
        return protected_ids

    def entity(
        self,
        namespace,
        identifier,
        key=None,
        chembl_id=None,
        group=None,
        kind="molecular_substance",
        status="identified_reference",
        split=None,
    ):
        # Exact full structure, not just parent/connectivity, can share an entity.
        identity_namespace = "InChIKey" if key and KEY_RE.fullmatch(key) else namespace
        identity_value = key if identity_namespace == "InChIKey" else identifier
        mid = stable_id(identity_namespace, identity_value)
        if mid not in self.entities:
            self.entities[mid] = dict(
                molecule_id=mid,
                identity_namespace=identity_namespace,
                identity_value=identity_value,
                chembl_ids=[],
                pubchem_cids=[],
                rxnorm_cuis=[],
                source_identifiers=[],
                full_inchikey=key,
                group_id=group
                or ("structure:" + key[:14] if key else namespace + ":" + identifier),
                entity_type=kind,
                identity_status=status,
                split=split,
                historical_exposure="none_identified"
                if not chembl_id
                else "historical_reference",
                independent_group_verified=bool(key),
                pretraining_overlap="unknown",
                known_conflicts=[],
            )
        e = self.entities[mid]
        if chembl_id and chembl_id not in e["chembl_ids"]:
            e["chembl_ids"].append(chembl_id)
        sid = namespace + ":" + identifier
        if sid not in e["source_identifiers"]:
            e["source_identifiers"].append(sid)
        if key:
            self.by_key[key].add(mid)
        if chembl_id:
            self.chembl[chembl_id] = mid
        if split and e["split"] and split != e["split"]:
            # Never repair a historical overlap by silently moving an entity.
            e["known_conflicts"].append("historical_split_disagreement")
            e["split"] = "Quarantine"
        elif split and not e["split"]:
            e["split"] = split
        return mid

    def add_name(
        self,
        mid,
        name,
        language,
        source,
        source_id,
        evidence,
        tier,
        license_id,
        eligible=False,
        name_type="ingredient_name",
        reason="",
        prior_record_id=None,
    ):
        name = str(name).strip()
        if not name or language not in LANGUAGES:
            return None
        norm = normalize_name(name)
        nid = "N-" + digest_json([mid, language, norm])[:24]
        if nid not in self.names:
            self.names[nid] = dict(
                name_id=nid,
                molecule_id=mid,
                original_name=name,
                normalized_name=norm,
                language=language,
                scripts=scripts(name),
                chinese_script=chinese_variant(name) if language == "zh" else None,
                name_type=name_type,
                evidence_links=[],
                supervision_eligible=False,
                confirmation_levels=[],
                known_conflicts=[],
                synthetic=False,
            )
        link_id = "L-" + digest_json([nid, source, source_id, evidence, tier])[:24]
        link = dict(
            link_id=link_id,
            name_id=nid,
            molecule_id=mid,
            source=source,
            source_record_id=str(source_id),
            evidence=evidence,
            confirmation_level=tier,
            license_id=license_id,
            supervision_eligible=bool(eligible),
            exclusion_reason=reason,
            project_human_reviewed=False,
            prior_record_id=prior_record_id,
        )
        self.links.append(link)
        n = self.names[nid]
        n["evidence_links"].append(link_id)
        n["confirmation_levels"].append(tier)
        n["supervision_eligible"] |= bool(eligible)
        if language == "en" and eligible:
            self.by_english[exact_key(name)].add(mid)
        if prior_record_id:
            self.historical_record_ids.add(prior_record_id)
        return nid

    def unique_english(self, name):
        matches = self.by_english.get(exact_key(name), set())
        return next(iter(matches)) if len(matches) == 1 else None

    def import_reference(self):
        context = self.root / "data/extended/stage_d_v1/chembl_context.jsonl"
        for r in read_jsonl(context):
            c = r["chembl_id"]
            meta = r["identity_metadata"]
            split = {
                "train": "Train",
                "val": "Development",
                "validation": "Development",
                "test": "HistoricalTest",
            }.get(meta["split"], "Quarantine")
            if c in self.protected:
                split = "ProtectedHistorical"
            mid = self.entity(
                "ChEMBL",
                c,
                meta.get("full_inchikey"),
                c,
                "historical:" + meta["group_id"],
                split=split,
            )
            self.entities[mid]["molecule_type"] = r["context"].get("molecule_type")
            self.entities[mid]["historical_exposure"] = "original_" + meta["split"]
            for syn in r["synonyms"]:
                value = syn["synonyms"]
                if valid_cas(value):
                    self.by_cas[value].add(mid)
        aliases_hash = sha256_file(self.root / "data/processed/aliases_clean.csv")
        with (self.root / "data/processed/aliases_clean.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            for r in csv.DictReader(stream):
                mid = self.chembl.get(r["molecule_id"])
                if not mid:
                    continue
                self.historical_names.add(normalize_name(r["synonym"]))
                foreign = declared_other_language(r["synonym_type"])
                if foreign:
                    self.non_target_language_norms.add(normalize_name(r["synonym"]))
                    self.excluded_language_names.append(
                        dict(
                            molecule_id=mid,
                            chembl_id=r["molecule_id"],
                            original_name=r["synonym"],
                            language=foreign,
                            name_type=r["synonym_type"],
                            source="ChEMBL37",
                            raw_path="data/processed/aliases_clean.csv",
                            raw_sha256=aliases_hash,
                            exclusion_reason="explicit_non_target_language_not_English",
                        )
                    )
                    continue
                language = (
                    "en"
                    if not re.search(
                        r"[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]", r["synonym"]
                    )
                    else None
                )
                if language:
                    self.add_name(
                        mid,
                        r["synonym"],
                        language,
                        "ChEMBL37",
                        r["molecule_id"],
                        dict(
                            url="https://www.ebi.ac.uk/chembl/explore/compound/"
                            + r["molecule_id"],
                            field="molecule_synonyms",
                            quote=r["synonym"],
                            raw_path="data/processed/aliases_clean.csv",
                            raw_sha256=aliases_hash,
                        ),
                        "reference_alias",
                        "ChEMBL_CC_BY_SA_3",
                        True,
                        r["synonym_type"],
                    )

    def import_history(self):
        """Use non-Holdout assertions only; no sealed artifact is opened."""
        corpus = self.root / self.config["historical_corpus"]
        conflicts = read_json(corpus / "conflicts.json")
        self.old_conflict_names = set(conflicts)
        review = read_json(corpus / "review_queue.json")
        review_ids = {r["record_id"] for r in review}
        self.d8_audit["review_queue_total"] = len(review)
        self.d8_audit["conflicting_aliases_total"] = len(conflicts)
        for ids in conflicts.values():
            entities = [self.entities[self.chembl[c]] for c in ids if c in self.chembl]
            if len(entities) != len(ids):
                kind = "some_reference_IDs_unavailable"
            elif len({e["group_id"] for e in entities}) == 1:
                kind = "same_related_group_not_safe_identity_or_negative"
            elif len({e.get("full_inchikey") for e in entities}) == 1 and entities[
                0
            ].get("full_inchikey"):
                kind = "same_full_structure_requires_reference_adjudication"
            else:
                kind = "different_or_unknown_structure_groups"
            self.d8_audit["conflict_class:" + kind] += 1
        # Do not carry sealed case content into E2 queues or the registry.
        for r in read_jsonl(corpus / "records.jsonl"):
            if r["split"] == "holdout":
                self.d8_audit["holdout_metadata_count_only"] += 1
                continue
            self.historical_names.add(normalize_name(r["original_name"]))
            if r["record_id"] in review_ids:
                self.d8_audit[
                    "review_nonholdout:" + r["source"] + ":" + r["verification_status"]
                ] += 1
            self.claims.append(
                {
                    k: r.get(k)
                    for k in (
                        "record_id",
                        "source",
                        "source_record_id",
                        "source_url",
                        "original_name",
                        "preferred_name",
                        "language",
                        "verification_status",
                        "chembl_id",
                        "evidence",
                        "entity_type",
                        "split",
                    )
                }
            )
            tier = r["verification_status"]
            mid = self.chembl.get(r.get("chembl_id"))
            eligible = (
                tier
                in {
                    "publisher_curated_reference_crosswalk",
                    "primary_reference_binding",
                }
                and r["entity_type"] == "active_ingredient"
                and r["normalized_name"] not in conflicts
            )
            if (
                r["language"] == "en"
                and normalize_name(r["original_name"]) in self.non_target_language_norms
                and self.unique_english(r["original_name"]) != mid
            ):
                eligible = False
            if not mid or not eligible:
                continue
            # Development has already selected E1 / D9-10 architectures.
            if r["split"] == "development" and self.entities[mid]["split"] == "Train":
                self.entities[mid]["split"] = "Quarantine"
                self.entities[mid]["known_conflicts"].append(
                    "historical_development_vs_training"
                )
            self.add_name(
                mid,
                r["original_name"],
                r["language"],
                r["source"],
                r["source_record_id"],
                r["evidence"],
                tier,
                "Mendeley_JA_CC_BY_4"
                if r["source"] == "Japanese_RxNorm_mapping"
                else "US_public_trial_data",
                True,
                r["name_type"],
                prior_record_id=r["record_id"],
            )

    def raw_assets(self):
        for path in sorted((self.out / "raw").glob("*.json")):
            m = read_json(path)
            if m["status"] == "received":
                blob = self.out / "raw" / m["raw_file"]
                if sha256_file(blob) != m["sha256"]:
                    raise ValueError("Changed source asset " + str(blob))
                yield m, blob

    @staticmethod
    def evidence(meta, path, root, field, quote):
        return dict(
            url=meta["url"],
            field=field,
            quote=quote,
            retrieved_at=meta["retrieved_at"],
            publication_date=meta.get("publication_date"),
            raw_path=path.relative_to(root).as_posix(),
            raw_sha256=meta["sha256"],
            temporal_status="current_snapshot_not_strict_as_of",
        )

    def import_jan(self):
        for meta, path in self.raw_assets():
            if meta["source"] != "jan_notifications":
                continue
            soup = BeautifulSoup(path.read_bytes(), "html.parser")
            seen = set()
            for i, tr in enumerate(soup.select("tr")):
                cols = tr.find_all("td", recursive=False)
                if len(cols) == 4 and re.fullmatch(
                    r"\d{2,3}-[\w-]+", cols[0].get_text(strip=True)
                ):
                    registration = cols[0].get_text(strip=True)
                    parts = [
                        x.strip()
                        for x in cols[1].get_text("\n", strip=True).split("\n")
                        if x.strip()
                    ]
                    if len(parts) < 2:
                        continue
                    ja, en = parts[0], " ".join(parts[1:])
                    inn = cols[2].get_text(" ", strip=True)
                elif len(cols) == 2:
                    ja, en = [c.get_text(" ", strip=True) for c in cols]
                    if (
                        not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", ja)
                        or not re.search("[A-Za-z]", en)
                        or re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", en)
                    ):
                        continue
                    registration = "listed_name:" + digest_json([ja, en])[:20]
                    inn = None
                else:
                    continue
                pair_key = (registration, ja, en)
                if pair_key in seen:
                    continue
                seen.add(pair_key)
                quoted = dict(registration=registration, ja=ja, en=en, inn_relation=inn)
                ev = self.evidence(meta, path, self.root, f"tr[{i}].JAN", quoted)
                kind = (
                    "biosimilar_source_entity"
                    if re.search("Biosimilar|後続", en + ja, re.I)
                    else "molecular_substance"
                )
                tentative = "*" in en + ja or "※" in en + ja
                matched = (
                    self.unique_english(en)
                    if kind == "molecular_substance" and not tentative
                    else None
                )
                mid = matched or self.entity(
                    "JAN",
                    registration,
                    kind=kind,
                    status="source_attested_no_structure",
                    split="ReviewOnly",
                )
                self.xrefs.append(
                    dict(
                        source="JAN",
                        source_id=registration,
                        molecule_id=mid,
                        relation="exact_english_reference_crosswalk"
                        if matched
                        else "unresolved_source_identity",
                        evidence=ev,
                        training_license_status="pending",
                        inn_is_identity=False,
                    )
                )
                for name, lang in [(ja, "ja"), (en, "en")]:
                    self.add_name(
                        mid,
                        name,
                        lang,
                        "JAN",
                        registration,
                        ev,
                        "official_bilingual_JAN_assertion",
                        "JAN_reuse_pending",
                        False,
                        reason="reuse_rights_unconfirmed"
                        if matched
                        else "structure_and_reuse_pending",
                    )
                self.new_source_counts["JAN_bilingual_rows"] += 1

    @staticmethod
    def zip_rows(path):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".csv")]
            if len(names) != 1:
                raise ValueError("Unexpected TFDA ZIP structure")
            with z.open(names[0]) as f:
                yield from csv.DictReader(
                    io.TextIOWrapper(f, encoding="utf-8-sig", newline="")
                )

    def import_tfda(self):
        assets = read_json(self.out / "tfda_permit_assets.json")
        extra = read_json(self.out / "additional_assets.json")
        if not assets["permits"]["path"] or not extra["tfda_ingredients_zip"]["path"]:
            return
        ingredient_meta = extra["tfda_ingredients_zip"]["provenance"]
        ingredient_path = self.root / extra["tfda_ingredients_zip"]["path"]
        ingredient_map = defaultdict(set)
        for r in self.zip_rows(ingredient_path):
            ingredient_map[r["許可證字號"]].add(r["成分名稱"])
        permit_meta = assets["permits"]["provenance"]
        permit_path = self.root / assets["permits"]["path"]
        # Multiple manufacturers/processing sites repeat permits. Keep one copy
        # of every distinct identity claim, without counting sites as molecules.
        seen = set()
        products = []
        product_batches = []
        for index, r in enumerate(self.zip_rows(permit_path)):
            claim_key = tuple(
                r.get(k, "")
                for k in [
                    "許可證字號",
                    "中文品名",
                    "英文品名",
                    "主成分略述",
                    "許可證種類",
                ]
            )
            if claim_key in seen:
                continue
            seen.add(claim_key)
            self.new_source_counts["TFDA_unique_permit_claims"] += 1
            ingredients = ingredient_map[r["許可證字號"]]
            if not ingredients and r.get("主成分略述"):
                ingredients = set(
                    x.strip() for x in r["主成分略述"].split(";;") if x.strip()
                )
            english, reason = tfda_identity_candidate(r, ingredients)
            ev = self.evidence(
                permit_meta,
                permit_path,
                self.root,
                f"row[{index}]",
                {
                    k: r[k]
                    for k in [
                        "許可證字號",
                        "許可證種類",
                        "中文品名",
                        "英文品名",
                        "主成分略述",
                        "劑型",
                    ]
                },
            )
            ev["ingredient_source"] = dict(
                url=ingredient_meta["url"],
                raw_sha256=ingredient_meta["sha256"],
                permit_id=r["許可證字號"],
                declared_ingredients=sorted(ingredients),
            )
            mid = self.unique_english(english) if english else None
            if english:
                self.new_source_counts["TFDA_clean_single_substance_claims"] += 1
            if mid:
                self.new_source_counts["TFDA_reference_resolved_claims"] += 1
                for name, lang in [(r["中文品名"], "zh"), (english, "en")]:
                    self.add_name(
                        mid,
                        name,
                        lang,
                        "TFDA_raw_substance",
                        r["許可證字號"],
                        ev,
                        "official_single_substance_exact_reference",
                        "Taiwan_OGDL_1",
                        True,
                    )
                self.xrefs.append(
                    dict(
                        source="TFDA_raw_substance",
                        source_id=r["許可證字號"],
                        molecule_id=mid,
                        relation="explicit_single_substance_bilingual_plus_unique_exact_English",
                        evidence=ev,
                        training_license_status="permitted_with_attribution",
                    )
                )
            else:
                products.append(
                    dict(
                        product_id=stable_id("TFDA_permit", r["許可證字號"]),
                        source_id=r["許可證字號"],
                        zh=r["中文品名"],
                        en=r["英文品名"],
                        entity_type="raw_material_unresolved"
                        if r["許可證種類"] == "原料藥"
                        else "product",
                        ingredient_names=sorted(ingredients),
                        molecule_identity_confirmed=False,
                        reason=reason
                        if not english
                        else "english_reference_unresolved",
                        evidence=ev,
                    )
                )
            for ingredient in sorted(ingredients):
                self.relations.append(
                    dict(
                        source="TFDA",
                        source_id=r["許可證字號"],
                        relation="declares_ingredient",
                        ingredient_name=ingredient,
                        molecule_id=self.unique_english(ingredient),
                        relation_is_molecule_identity=False,
                        source_sha256=ingredient_meta["sha256"],
                    )
                )
            if len(products) >= 2000:
                chunk = (
                    self.processed
                    / "product_chunks"
                    / ("part_%04d.jsonl" % len(product_batches))
                )
                write_jsonl(chunk, products)
                product_batches.append(chunk)
                products = []
        if products:
            chunk = (
                self.processed
                / "product_chunks"
                / ("part_%04d.jsonl" % len(product_batches))
            )
            write_jsonl(chunk, products)
            product_batches.append(chunk)
        # Keep bounded chunks as the official product table; no giant in-memory
        # list and no copy of large evidence into every later scenario.
        atomic_json(
            self.processed / "products_manifest.json",
            {
                "chunks": [
                    p.relative_to(self.processed).as_posix() for p in product_batches
                ]
            },
        )

    def extend_chemical_reference(self):
        """Indexed exact preferred-name bridge beyond the old 16k reference.

        Only already collected official SINGLE SUBSTANCE claims supply lookup
        names. SQLite remains read-only; no global scan, no vector regeneration.
        ChEMBL preferred names are evidence of an explicit dictionary crosswalk,
        not proof of independence from pretrained models.
        """
        assets = read_json(self.out / "tfda_permit_assets.json")
        if not assets["permits"]["path"]:
            return
        rows = list(self.zip_rows(self.root / assets["permits"]["path"]))
        lookup = set()
        for r in rows:
            if r["許可證種類"] != "原料藥":
                continue
            # Exact provided primary ingredient, not dose/form-stripped strings.
            for name in (r.get("主成分略述", ""), r.get("英文品名", "")):
                if name and ";;" not in name and not self.unique_english(name):
                    lookup.update([name, name.upper(), name.title(), name.lower()])
        del rows
        db = self.root / "data/chembl_37.db"
        conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
        conn.execute("PRAGMA query_only=ON")
        found = []
        try:
            queries = sorted(lookup)
            for start in range(0, len(queries), 400):
                batch = queries[start : start + 400]
                sql = (
                    """SELECT md.chembl_id, md.pref_name, cs.standard_inchi_key,
                         COALESCE(parent.chembl_id,md.chembl_id), md.molecule_type, md.molregno
                         FROM molecule_dictionary md
                         JOIN compound_structures cs ON cs.molregno=md.molregno
                         LEFT JOIN molecule_hierarchy mh ON mh.molregno=md.molregno
                         LEFT JOIN molecule_dictionary parent ON parent.molregno=mh.parent_molregno
                         WHERE md.pref_name IN ("""
                    + ",".join("?" for _ in batch)
                    + ")"
                )
                found.extend(conn.execute(sql, batch).fetchall())
        finally:
            conn.close()
        by_name = defaultdict(set)
        for cid, name, key, parent, kind, molregno in found:
            by_name[exact_key(name)].add(key)
        new_ids = set()
        molreg_to_cid = {}
        for cid, name, key, parent, kind, molregno in sorted(set(found)):
            if (
                cid in self.chembl
                or len(by_name[exact_key(name)]) != 1
                or not KEY_RE.fullmatch(key)
            ):
                continue
            parent_mid = self.chembl.get(parent)
            parent_entity = self.entities.get(parent_mid)
            group = (
                parent_entity["group_id"]
                if parent_entity
                else "ChEMBL_parent:" + parent
            )
            split = parent_entity["split"] if parent_entity else None
            mid = self.entity("ChEMBL", cid, key, cid, group, split=split)
            if not parent_entity:
                self.entities[mid]["historical_exposure"] = (
                    "not_in_original_project_reference"
                )
            self.entities[mid]["molecule_type"] = kind
            evidence = dict(
                url="https://www.ebi.ac.uk/chembl/explore/compound/" + cid,
                field="molecule_dictionary.pref_name + compound_structures.standard_inchi_key + molecule_hierarchy",
                quote=dict(
                    chembl_id=cid,
                    preferred_name=name,
                    full_inchikey=key,
                    parent_chembl=parent,
                ),
                raw_path="data/chembl_37.db",
                database_hash_policy="size_mtime_historical_baseline_not_full_28GB_hash",
                table_query="indexed_pref_name_IN_readonly",
                temporal_status="current_ChEMBL37_not_strict_as_of",
            )
            self.add_name(
                mid,
                name,
                "en",
                "ChEMBL37_indexed_extension",
                cid,
                evidence,
                "exact_dictionary_preferred_name_full_structure",
                "ChEMBL_CC_BY_SA_3",
                True,
                "PREFERRED_NAME",
            )
            self.xrefs.append(
                dict(
                    source="ChEMBL37_indexed_extension",
                    source_id=cid,
                    molecule_id=mid,
                    relation="indexed_exact_preferred_name",
                    evidence=evidence,
                    training_license_status="share_alike_and_attribution",
                )
            )
            new_ids.add(cid)
            molreg_to_cid[molregno] = cid
        # Indexed per-molecule aliases bring real research codes; no generated
        # typos/translations and no opening historical query sets.
        conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            for molregno, cid in sorted(molreg_to_cid.items()):
                mid = self.chembl[cid]
                for name, syn_type, source_id in conn.execute(
                    "SELECT synonyms,syn_type,molsyn_id FROM molecule_synonyms WHERE molregno=? ORDER BY molsyn_id",
                    (molregno,),
                ):
                    foreign = declared_other_language(syn_type)
                    if foreign:
                        self.non_target_language_norms.add(normalize_name(name))
                        self.excluded_language_names.append(
                            dict(
                                molecule_id=mid,
                                chembl_id=cid,
                                original_name=name,
                                language=foreign,
                                name_type=syn_type,
                                source="ChEMBL37_indexed_extension",
                                source_id=source_id,
                                exclusion_reason="explicit_non_target_language_not_English",
                            )
                        )
                        continue
                    if not name or re.search(
                        r"[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]", name
                    ):
                        continue
                    ev = dict(
                        url="https://www.ebi.ac.uk/chembl/explore/compound/" + cid,
                        field="molecule_synonyms.molsyn_id=" + str(source_id),
                        quote=name,
                        raw_path="data/chembl_37.db",
                        database_hash_policy="size_mtime_historical_baseline_not_full_28GB_hash",
                    )
                    self.add_name(
                        mid,
                        name,
                        "en",
                        "ChEMBL37_indexed_extension",
                        str(source_id),
                        ev,
                        "reference_alias",
                        "ChEMBL_CC_BY_SA_3",
                        True,
                        syn_type,
                    )
        finally:
            conn.close()
        self.new_source_counts["new_ChEMBL_full_structure_IDs"] = len(new_ids)

    def import_ru(self):
        index_rows = {}
        for meta, path in self.raw_assets():
            if (
                meta["source"].startswith("RU_pharmacopoeia_page")
                or meta["source"] == "russian_pharmacopoeia"
            ):
                soup = BeautifulSoup(path.read_bytes(), "html.parser")
                for row in soup.select("table.data-table tr[id]"):
                    a = row.find("a", href=True)
                    if a and (
                        "/izdanie-15/2/2-1/" in a["href"]
                        or "/izdanie-15/2/2-2/" in a["href"]
                    ):
                        url = urljoin(meta["url"], a["href"])
                        index_rows[url] = (
                            a.get_text(" ", strip=True),
                            self.evidence(
                                meta,
                                path,
                                self.root,
                                row.get("id"),
                                row.get_text(" ", strip=True),
                            ),
                        )
                soup.decompose()
        for url, (name, ev) in sorted(index_rows.items()):
            mid = self.entity(
                "RU_pharmacopoeia_XV",
                url,
                status="source_attested_no_structure",
                split="ReviewOnly",
            )
            self.add_name(
                mid,
                name,
                "ru",
                "RU_pharmacopoeia_index",
                url,
                ev,
                "official_substance_monograph_title",
                "RU_pharmacopoeia_reuse_pending",
                False,
                reason="structure_and_reuse_pending",
            )
        for meta, path in self.raw_assets():
            if meta["source"] != "RU_substance_monograph":
                continue
            soup = BeautifulSoup(path.read_bytes(), "html.parser")
            body = soup.select_one("#news-detail-to-print")
            if not body:
                continue
            # Header CAS only. Later CAS numbers describe IMPURITIES and reagents.
            text = re.sub(r"\s+", " ", body.get_text(" ", strip=True))
            header = re.split("ОПРЕДЕЛЕНИЕ|СВОЙСТВА", text, maxsplit=1)[0]
            cas = sorted(set(x for x in CAS_RE.findall(header) if valid_cas(x)))
            name = index_rows.get(
                meta["url"], (meta.get("source_version") or "", None)
            )[0]
            if not name:
                continue
            ev = self.evidence(
                meta,
                path,
                self.root,
                "monograph_header_before_definition",
                header[:1600],
            )
            ev["cas_header_only"] = cas
            ev["latin_pharmacopoeial_name_is_english"] = False
            candidates = self.by_cas.get(cas[0], set()) if len(cas) == 1 else set()
            mid = (
                next(iter(candidates))
                if len(candidates) == 1
                else self.entity(
                    "RU_pharmacopoeia_XV",
                    meta["url"],
                    status="source_attested_no_structure",
                    split="ReviewOnly",
                )
            )
            self.add_name(
                mid,
                name,
                "ru",
                "RU_pharmacopoeia_monograph",
                meta["url"],
                ev,
                "official_header_CAS_reference"
                if len(candidates) == 1
                else "official_header_CAS_unresolved",
                "RU_pharmacopoeia_reuse_pending",
                False,
                reason="reuse_rights_unconfirmed"
                if len(candidates) == 1
                else "CAS_reference_and_reuse_pending",
            )
            self.xrefs.append(
                dict(
                    source="RU_pharmacopoeia_monograph",
                    source_id=meta["url"],
                    molecule_id=mid,
                    relation="header_CAS_unique_reference"
                    if len(candidates) == 1
                    else "unresolved_CAS",
                    evidence=ev,
                    training_license_status="pending",
                )
            )
            self.new_source_counts["RU_monographs_parsed"] += 1
            soup.decompose()

    def import_wikidata(self):
        seen = set()
        for meta, path in self.raw_assets():
            if meta["source"] != "Wikidata_entity_batch":
                continue
            for qid, item in read_json(path).get("entities", {}).items():
                if qid in seen:
                    continue
                seen.add(qid)
                claims = item.get("claims", {})

                def vals(prop):
                    return [
                        r["mainsnak"]["datavalue"]["value"]
                        for r in claims.get(prop, [])
                        if r.get("rank") != "deprecated"
                        and "datavalue" in r.get("mainsnak", {})
                    ]

                keys = sorted(
                    set(
                        x
                        for x in vals("P235")
                        if isinstance(x, str) and KEY_RE.fullmatch(x)
                    )
                )
                if len(keys) != 1:
                    self.new_source_counts["Wikidata_ambiguous_structure"] += 1
                    continue
                key = keys[0]
                mids = self.by_key.get(key, set())
                mid = (
                    next(iter(mids))
                    if len(mids) == 1
                    else self.entity("Wikidata", qid, key)
                )
                entity = self.entities[mid]
                if not entity["chembl_ids"]:
                    entity["identity_status"] = "community_full_structure_claim"
                    entity["independent_group_verified"] = False
                entity["source_identifiers"] = sorted(
                    set(entity["source_identifiers"] + ["Wikidata:" + qid])
                )
                entity["pubchem_cids"] = sorted(
                    set(entity["pubchem_cids"] + [str(x) for x in vals("P662")])
                )
                entity["rxnorm_cuis"] = sorted(
                    set(entity["rxnorm_cuis"] + [str(x) for x in vals("P3345")])
                )
                # Source xref claims are preserved, not silently promoted to our IDs.
                ev = self.evidence(
                    meta,
                    path,
                    self.root,
                    f"entities.{qid}",
                    dict(
                        qid=qid,
                        revision=item.get("lastrevid"),
                        full_inchikey=key,
                        claimed_chembl=vals("P592"),
                        pubchem=vals("P662"),
                    ),
                )
                self.xrefs.append(
                    dict(
                        source="Wikidata",
                        source_id=qid,
                        molecule_id=mid,
                        relation="explicit_full_InChIKey_source_claim",
                        evidence=ev,
                        training_license_status="CC0",
                        chemical_claims=claims.get("P235", []),
                    )
                )
                for cas in vals("P231"):
                    if isinstance(cas, str) and valid_cas(cas):
                        self.by_cas[cas].add(mid)
                # Retain source labels/aliases with no generated transliterations.
                # Community labels remain review-only in the E2 training release.
                for lang, label in item.get("labels", {}).items():
                    language = "zh" if lang.startswith("zh") else lang
                    if language in LANGUAGES:
                        e = dict(ev, label_language=lang, quote=label["value"])
                        self.add_name(
                            mid,
                            label["value"],
                            language,
                            "Wikidata",
                            qid,
                            e,
                            "community_label_full_structure_claim",
                            "Wikidata_CC0",
                            False,
                            name_type="source_label",
                            reason="independent_name_identity_review_pending",
                        )
                for lang, alternatives in item.get("aliases", {}).items():
                    language = "zh" if lang.startswith("zh") else lang
                    if language in LANGUAGES:
                        for label in alternatives:
                            e = dict(ev, label_language=lang, quote=label["value"])
                            self.add_name(
                                mid,
                                label["value"],
                                language,
                                "Wikidata",
                                qid,
                                e,
                                "community_alias_claim",
                                "Wikidata_CC0",
                                False,
                                name_type="unclassified_alias",
                                reason="alias_scope_review_pending",
                            )
                self.new_source_counts["Wikidata_structured_entities"] += 1

    def resolve_conflicts_and_splits(self):
        # Equal name attached to multiple FULL identities => no positive labels.
        norm_entities = defaultdict(set)
        for n in self.names.values():
            norm_entities[n["normalized_name"]].add(n["molecule_id"])
        conflicts = {n: sorted(ids) for n, ids in norm_entities.items() if len(ids) > 1}
        # Source-only pending records may duplicate an identified structure.
        # Their ambiguity still blocks the string until explicitly adjudicated.
        for n in self.names.values():
            if n["normalized_name"] in conflicts:
                n["known_conflicts"].append("normalized_name_multiple_entities")
                n["supervision_eligible"] = False
            if n["normalized_name"] in self.old_conflict_names:
                n["known_conflicts"].append("historical_D8_conflict_not_adjudicated")
                n["supervision_eligible"] = False
            n["confirmation_levels"] = sorted(set(n["confirmation_levels"]))
            n["evidence_links"] = sorted(set(n["evidence_links"]))
        # Close molecular GROUPS across source namespaces. Full key first14
        # groups stereoisomers conservatively for split, but never identity.
        groups = UnionFind(self.entities)
        metadata_groups = {}
        connectivity_groups = {}
        for mid, e in sorted(self.entities.items()):
            g = e["group_id"]
            if g in metadata_groups:
                groups.union(mid, metadata_groups[g])
            metadata_groups[g] = mid
            if e.get("full_inchikey"):
                con = e["full_inchikey"][:14]
                if con in connectivity_groups:
                    groups.union(mid, connectivity_groups[con])
                connectivity_groups[con] = mid
        components = defaultdict(list)
        for mid in self.entities:
            components[groups.find(mid)].append(mid)
        historical_name_mids = {
            n["molecule_id"]
            for n in self.names.values()
            if n["normalized_name"] in self.historical_names
        }
        for ids in components.values():
            entities = [self.entities[mid] for mid in ids]
            canonical_group = (
                "G-"
                + digest_json(
                    sorted(
                        e["identity_namespace"] + ":" + e["identity_value"]
                        for e in entities
                    )
                )[:24]
            )
            old = {
                e["split"]
                for e in entities
                if e["split"]
                in TRAIN_SPLITS
                | {"HistoricalTest", "ProtectedHistorical", "Quarantine"}
            }
            if "ProtectedHistorical" in old:
                split = "ProtectedHistorical"
            elif "HistoricalTest" in old:
                split = "HistoricalTest"
            elif "Quarantine" in old or len(old) > 1:
                split = "Quarantine"
            elif old:
                split = next(iter(old))
            elif all(e["independent_group_verified"] for e in entities):
                split = new_split(canonical_group)
            else:
                split = "ReviewOnly"
            # An unresolved source label matching any historical name is an
            # exposure signal, never evidence for a new independent Test group.
            has_historical_name = bool(set(ids) & historical_name_mids)
            if split == "Test" and has_historical_name:
                split = "Quarantine"
            for e in entities:
                e["group_id"] = canonical_group
                e["split"] = split
        for n in self.names.values():
            e = self.entities[n["molecule_id"]]
            n["split"] = e["split"]
            n["group_id"] = e["group_id"]
            if e["split"] not in TRAIN_SPLITS:
                n["supervision_eligible"] = False
        for link in self.links:
            link["source_supervision_eligible"] = link["supervision_eligible"]
            link["supervision_eligible"] &= self.names[link["name_id"]][
                "supervision_eligible"
            ]
        write_jsonl(
            self.processed / "conflicts.jsonl",
            (
                dict(
                    normalized_name=n,
                    molecule_ids=ids,
                    action="exclude_all_positives_pending_adjudication",
                )
                for n, ids in sorted(conflicts.items())
            ),
        )
        return conflicts


class UnionFind:
    def __init__(self, ids):
        self.parent = {x: x for x in ids}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def positive_pairs(registry, left, right):
    """Bounded diversity, not a Cartesian inflation of every source repetition."""
    by_molecule = defaultdict(lambda: defaultdict(list))
    for n in registry.names.values():
        if n["supervision_eligible"]:
            by_molecule[n["molecule_id"]][n["language"]].append(n)
    for mid, langs in sorted(by_molecule.items()):
        a = sorted(langs[left], key=lambda n: n["name_id"])
        b = sorted(langs[right], key=lambda n: n["name_id"])
        pairs = (
            itertools.combinations(a, 2) if left == right else itertools.product(a, b)
        )
        # One source group may contribute <=12 positives per direction.
        emitted = 0
        for x, y in pairs:
            if x["normalized_name"] == y["normalized_name"]:
                continue
            yield pair_row(x, y, 1, "same_full_identity_source_reference", 0)
            emitted += 1
            if emitted >= registry.config["positive_cap_per_entity_direction"]:
                break


def pair_row(a, b, label, policy, similarity):
    return dict(
        pair_id="P-" + digest_json([a["name_id"], b["name_id"], label])[:24],
        left_name_id=a["name_id"],
        right_name_id=b["name_id"],
        left_molecule_id=a["molecule_id"],
        right_molecule_id=b["molecule_id"],
        left_group_id=a["group_id"],
        right_group_id=b["group_id"],
        split=a["split"],
        label=label,
        evidence_policy=policy,
        lexical_similarity=similarity,
        project_human_reviewed=False,
    )


def trigrams(name):
    text = " " + normalize_name(name) + " "
    return {text[i : i + 3] for i in range(max(1, len(text) - 2))}


def negative_pairs(registry, left, right):
    """Bounded lexical retrieval per split; no dense matrix or fitted test vocab.

    Candidates from lexicographic neighbours of real names. For cross-language
    pairs, retrieve using a documented English alias bridge, then return actual
    original-script names. No score is an identity probability.
    """
    entities = registry.entities
    by_lang = defaultdict(lambda: defaultdict(list))
    english_bridge = defaultdict(list)
    for n in registry.names.values():
        if n["supervision_eligible"]:
            by_lang[n["split"]][n["language"]].append(n)
            if n["language"] == "en":
                english_bridge[n["molecule_id"]].append(n["normalized_name"])
    emitted = set()
    for split, langs in sorted(by_lang.items()):
        left_names = sorted(langs[left], key=lambda n: n["name_id"])
        right_names = langs[right]
        if not left_names or not right_names:
            continue
        # Cap source repetitions, choose <=2 names per molecule per side.
        selected, counts = [], Counter()
        for n in sorted(right_names, key=lambda n: n["name_id"]):
            if counts[n["molecule_id"]] < 2:
                counts[n["molecule_id"]] += 1
                key = (
                    n["normalized_name"]
                    if left == right
                    else min(
                        english_bridge.get(n["molecule_id"], [n["normalized_name"]])
                    )
                )
                selected.append((key, n["name_id"], n))
        selected.sort(key=lambda x: x[:2])
        keys = [k for k, _, _ in selected]
        counts = Counter()
        query_count = 0
        for n in left_names:
            if counts[n["molecule_id"]] >= 2:
                continue
            counts[n["molecule_id"]] += 1
            query_count += 1
            if query_count > registry.config["negative_queries_per_language_split"]:
                break
            key = (
                n["normalized_name"]
                if left == right
                else min(english_bridge.get(n["molecule_id"], [n["normalized_name"]]))
            )
            at = bisect_left(keys, key)
            window = registry.config["lexical_candidate_window"]
            pool = selected[max(0, at - window) : at + window]
            grams = trigrams(key)
            ranked = []
            for other_key, _, other in pool:
                if n["normalized_name"] == other[
                    "normalized_name"
                ] or not safe_negative(
                    entities[n["molecule_id"]], entities[other["molecule_id"]]
                ):
                    continue
                og = trigrams(other_key)
                score = len(grams & og) / max(1, len(grams | og))
                if score > 0:
                    ranked.append((score, other["name_id"], other))
            for score, _, other in sorted(ranked, key=lambda x: (-x[0], x[1]))[
                : registry.config["negative_top_k"]
            ]:
                pair_key = tuple(sorted([n["name_id"], other["name_id"]]))
                if pair_key in emitted:
                    continue
                emitted.add(pair_key)
                yield pair_row(
                    n,
                    other,
                    0,
                    "distinct_groups_full_structure_different_connectivity",
                    round(score, 8),
                )
