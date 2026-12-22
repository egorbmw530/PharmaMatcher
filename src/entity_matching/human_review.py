"""Offline, Development-only independent annotation and immutable gold overlays.

Software validates provenance and reviewer attestations; it cannot establish that a
person is independent or that an evidence quote proves a chemical identity.
"""

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import urlparse

SEED = 567
DECISIONS = {"exact_match", "ambiguous", "wrong_entity_type", "insufficient_evidence"}
MOLECULE_SCOPES = {"molecule", "salt", "stereoisomer"}
SCOPES = MOLECULE_SCOPES | {
    "combination",
    "product",
    "biosimilar",
    "trial",
    "class",
    "unknown",
}


def digest_json(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    value = json.loads(line)
                except ValueError as error:
                    raise ValueError(f"Invalid JSONL {path}:{number}") from error
                if not isinstance(value, dict):
                    raise ValueError(f"Expected object at {path}:{number}")
                yield value


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def require_development(record):
    overlap = record.get("overlap", {})
    if (
        record.get("split") != "development"
        or overlap.get("stage_d_holdout_group")
        or overlap.get("original_entity_split") == "test"
    ):
        raise ValueError("Only unprotected Development records may enter review")


def source_key(record):
    source, sid = record["source"], record["source_record_id"]
    if source == "ClinicalTrials.gov":
        return "ctgov:" + sid.split(":")[0]
    if source == "Japanese_RxNorm_mapping":
        return "mendeley:10.17632/y3756v8237.1"
    return source + ":" + str(record.get("source_record_group", sid))


def blind_case(record):
    require_development(record)
    # Published OSV IDs/names remain source evidence; our inferred ChEMBL crosswalk
    # and all model outputs are outside this allowlist.
    value = {
        key: record.get(key)
        for key in (
            "original_name",
            "language",
            "script",
            "name_type",
            "source",
            "source_record_id",
            "source_url",
            "source_version",
            "source_checksum",
            "publication_date",
            "retrieved_at",
            "evidence",
        )
    }
    value["source_key"] = source_key(record)
    value["task_id"] = record["record_id"]
    text = json.dumps(value, ensure_ascii=False)
    value = json.loads(re.sub(r"CHEMBL\d+", "[reference ID blinded]", text, flags=re.I))
    return value


def review_template(packet_id, task_id):
    return dict(
        packet_id=packet_id,
        task_id=task_id,
        role="reviewer",
        reviewer_id="",
        decision="pending",
        chembl_ids=[],
        entity_scope="unknown",
        rationale="",
        reviewed_at="",
        human_attestation=False,
        independent_review=False,
        model_outputs_used=False,
        evidence=[],
    )


def verify_packet(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha256_file(path) != digest:
            raise ValueError(f"Packet integrity failure: {name}")
    cases = list(read_jsonl(folder / "reviewers/queue.jsonl"))
    audit = list(read_jsonl(folder / "coordinator/audit.jsonl"))
    if (
        len(cases) != manifest["cases"]
        or len({r["task_id"] for r in cases}) != len(cases)
        or {r["task_id"] for r in cases} != {r["task_id"] for r in audit}
        or len(audit) != len(cases)
    ):
        raise ValueError("Packet task inventory mismatch")
    for row in audit:
        require_development(row)
    if (
        manifest.get("holdout_exports") != 0
        or manifest.get("model_outputs_exported") is not False
    ):
        raise ValueError("Protected/unblinded packet is not eligible")
    return manifest


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError) as error:
        raise ValueError("An ISO timestamp with timezone is required") from error
    if parsed.tzinfo is None:
        raise ValueError("Review timestamp needs a timezone")


def document_key(key, url):
    """Equivalent trial URLs/intervention locators cannot create a new source unit."""
    nct = re.search(r"NCT\d{8}", key + " " + url, flags=re.I)
    if nct:
        return "ctgov:" + nct.group().upper()
    if "y3756v8237" in (key + " " + url).lower():
        return "mendeley:10.17632/y3756v8237.1"
    return key.strip().casefold()


def validate_review(row, case, packet_id, reference_ids, proof_root):
    """Reject incomplete/automated submissions and resolve only local proof files."""
    if row.get("packet_id") != packet_id or row.get("task_id") != case["task_id"]:
        raise ValueError("Wrong packet or task")
    if row.get("decision") == "pending":
        if row.get("chembl_ids") or row.get("evidence") or row.get("human_attestation"):
            raise ValueError("Pending review contains a completed decision")
        return None
    if row.get("decision") not in DECISIONS or row.get("role") not in {
        "reviewer",
        "adjudicator",
    }:
        raise ValueError("Unsupported review decision or role")
    if not isinstance(row.get("reviewer_id"), str) or not row["reviewer_id"].strip():
        raise ValueError("Named reviewer required")
    if (
        row.get("human_attestation") is not True
        or row.get("independent_review") is not True
        or row.get("model_outputs_used") is not False
    ):
        raise ValueError("Human, independent, model-blind attestation required")
    timestamp(row.get("reviewed_at"))
    if not isinstance(row.get("rationale"), str) or len(row["rationale"].strip()) < 12:
        raise ValueError("Review needs a concrete rationale")
    ids = row.get("chembl_ids")
    if (
        not isinstance(ids, list)
        or any(not isinstance(cid, str) for cid in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("chembl_ids must be a unique list")
    if any(
        not isinstance(cid, str)
        or not re.fullmatch(r"CHEMBL\d+", cid)
        or cid not in reference_ids
        for cid in ids
    ):
        raise ValueError(
            "Identity must belong to this frozen reference; absence is a separate protocol"
        )
    scope = row.get("entity_scope")
    if scope not in SCOPES:
        raise ValueError("Entity scope required")
    if row["decision"] == "exact_match" and (
        len(ids) != 1 or scope not in MOLECULE_SCOPES
    ):
        raise ValueError(
            "An exact match needs one strictly scoped molecule/salt/stereoisomer"
        )
    if row["decision"] in {"wrong_entity_type", "insufficient_evidence"} and ids:
        raise ValueError("Unresolved/type decisions cannot assign an identity")
    if row["decision"] == "wrong_entity_type" and scope in MOLECULE_SCOPES | {
        "unknown"
    }:
        raise ValueError("Wrong entity type must identify a non-molecule scope")
    evidence = row.get("evidence")
    if not isinstance(evidence, list):
        raise ValueError("Evidence must be a list")
    validated = []
    independent_primary = False
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("Evidence must contain objects")
        for key in (
            "url",
            "field",
            "quote",
            "source_key",
            "source_kind",
            "retrieved_at",
            "proof_file",
        ):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"Evidence missing {key}")
        url = urlparse(item["url"])
        if url.scheme != "https" or not url.hostname or url.username or url.password:
            raise ValueError("Public HTTPS evidence URL required")
        timestamp(item["retrieved_at"])
        if item["source_kind"] not in {"primary", "secondary"}:
            raise ValueError("Evidence source_kind must be primary or secondary")
        if Path(item["proof_file"]).is_absolute():
            raise ValueError("Proof file needs a relative submission path")
        proof = (Path(proof_root) / item["proof_file"]).resolve()
        if not proof.is_relative_to(Path(proof_root).resolve()) or not proof.is_file():
            raise ValueError("Proof file must exist within the submission directory")
        digest = sha256_file(proof)
        if item.get("sha256") != digest:
            raise ValueError("Evidence proof checksum mismatch")
        if item.get("independent_of_packet_source") is True and document_key(
            item["source_key"], item["url"]
        ) != document_key(case["source_key"], case["source_url"]):
            if (
                item["source_kind"] == "primary"
                and item["url"] != case["source_url"]
                and digest != case.get("source_checksum")
            ):
                independent_primary = True
        validated.append(dict(item, proof_file=str(proof), sha256=digest))
    if row["decision"] != "insufficient_evidence" and not independent_primary:
        raise ValueError(
            "An independently sourced primary proof is required; copied source claims are insufficient"
        )
    return dict(
        row,
        reviewer_id=row["reviewer_id"].strip(),
        chembl_ids=sorted(ids),
        evidence=validated,
    )


def decision_key(row):
    return row["decision"], tuple(row["chembl_ids"]), row["entity_scope"]


def reconcile(case, rows, protected_ids=()):
    reviewers = [r for r in rows if r["role"] == "reviewer"]
    adjudications = [r for r in rows if r["role"] == "adjudicator"]
    identities = [r["reviewer_id"].casefold() for r in reviewers]
    if len(set(identities)) != len(identities):
        raise ValueError("Same reviewer submitted a task twice")
    if len(adjudications) > 1:
        raise ValueError("Only one final adjudication per task is accepted")
    keys = {decision_key(r) for r in reviewers}
    if adjudications:
        arbiter = adjudications[0]
        if (
            len(reviewers) < 2
            or len(keys) < 2
            or arbiter["reviewer_id"].casefold() in identities
        ):
            raise ValueError(
                "Adjudication requires a disagreement and a distinct third person"
            )
        final, status = arbiter, "adjudicated"
    elif len(reviewers) < 2:
        final, status = None, "pending" if not reviewers else "single_review"
    elif len(keys) != 1:
        final, status = None, "disputed"
    else:
        final, status = reviewers[0], "consensus"
    partition_conflict = bool(final and set(final["chembl_ids"]) & set(protected_ids))
    if partition_conflict:
        status = "protected_identity_conflict"
    return dict(
        task_id=case["task_id"],
        status=status,
        review_count=len(reviewers),
        decision=final["decision"] if final else None,
        chembl_ids=final["chembl_ids"] if final else [],
        entity_scope=final["entity_scope"] if final else None,
        human_reviewed=final is not None,
        gold_eligible=bool(
            final and final["decision"] == "exact_match" and not partition_conflict
        ),
        partition_conflict=partition_conflict,
        reviewer_ids=[r["reviewer_id"] for r in rows],
    )


def import_reviews(packet, submission_paths, output):
    """Publish a new immutable annotation overlay, never edit the parent corpus."""
    packet, output = Path(packet), Path(output)
    if output.exists():
        raise FileExistsError("Review overlay already exists; choose a new version")
    manifest = verify_packet(packet)
    cases = {r["task_id"]: r for r in read_jsonl(packet / "reviewers/queue.jsonl")}
    reference_ids = set(
        json.loads(
            (packet / "coordinator/reference_ids.json").read_text(encoding="utf-8")
        )
    )
    protected_ids = set(
        json.loads(
            (packet / "coordinator/protected_reference_ids.json").read_text(
                encoding="utf-8"
            )
        )
    )
    rows = {key: [] for key in cases}
    submissions = []
    for path in map(Path, submission_paths):
        submissions.append(dict(name=path.name, sha256=sha256_file(path)))
        for row in read_jsonl(path):
            if row.get("task_id") not in cases:
                raise ValueError(
                    "Unknown task; Holdout/arbitrary records cannot enter this overlay"
                )
            reviewed = validate_review(
                row,
                cases[row["task_id"]],
                manifest["packet_id"],
                reference_ids,
                path.parent,
            )
            if reviewed:
                rows[row["task_id"]].append(reviewed)
    outcomes = [
        reconcile(case, rows[key], protected_ids) for key, case in cases.items()
    ]
    # All validation is complete before creating any published output.
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(
        tempfile.mkdtemp(prefix=output.name + ".pending_", dir=output.parent)
    )
    proofs = pending / "proofs"
    proofs.mkdir()
    saved = []
    for values in rows.values():
        for row in values:
            record = dict(row, evidence=[])
            for item in row["evidence"]:
                target = proofs / item["sha256"]
                if not target.exists():
                    shutil.copyfile(item["proof_file"], target)
                record["evidence"].append(
                    dict(item, proof_file="proofs/" + item["sha256"])
                )
            saved.append(record)
    write_jsonl(pending / "validated_reviews.jsonl", saved)
    write_jsonl(pending / "outcomes.jsonl", outcomes)
    write_jsonl(
        pending / "gold_development.jsonl",
        [
            dict(r, split="development", origin="human_annotation_overlay")
            for r in outcomes
            if r["gold_eligible"]
        ],
    )
    summary = dict(
        packet_id=manifest["packet_id"],
        packet_manifest_sha256=sha256_file(packet / "manifest.json"),
        seed=SEED,
        cases=len(cases),
        valid_human_submissions=len(saved),
        outcomes=dict(Counter(r["status"] for r in outcomes)),
        gold_records=sum(r["gold_eligible"] for r in outcomes),
        parent_corpus_modified=False,
        holdout_exports=0,
        model_evaluations=0,
        full_context_training_ready=False,
        submissions=submissions,
        validation_limit="Reviewer identity, independence and semantic validity of evidence are attestations, not software-proven facts",
    )
    summary["files"] = {
        p.relative_to(pending).as_posix(): sha256_file(p)
        for p in sorted(pending.rglob("*"))
        if p.is_file()
    }
    write_json(pending / "manifest.json", summary)
    pending.rename(output)
    return summary
