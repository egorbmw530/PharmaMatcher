"""E0: strict source crosswalk audit, bounded real pools and diagnostic features."""

import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from src.entity_matching.global_index import build_global_index
from src.entity_matching.inference import FeaturesMatcher
from src.entity_matching.international_data import ingredient_prefix
from src.entity_matching.international_normalization import search_keys
from src.entity_matching.multilingual_encoder import (
    MultilingualEncoder,
    cached_embeddings,
)
from src.entity_matching.retrieval_diagnostics import candidate_features
from src.entity_matching.retrieval import FEATURE_NAMES
from src.entity_matching.sapbert_local import EmbeddingBank
from src.entity_matching.storage import atomic_json, ArtifactStore, digest_json
from src.entity_matching.integrity import sha256_file
from src.entity_matching.resources import ResourceMonitor
from scripts.run_international_benchmark import entity_order, fuse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", default="data/external/multilingual_e0_v1")
    parser.add_argument("--report-dir", default="reports/entity_matching/stage_e0")
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Controlled interruption after N new query checkpoints",
    )
    args = parser.parse_args()
    data = ROOT / args.output
    data.mkdir(parents=True, exist_ok=True)
    if (data / "manifest.json").exists():
        raise FileExistsError("E0 v1 sealed")
    report = ROOT / args.report_dir
    report.mkdir(parents=True, exist_ok=True)
    monitor = ResourceMonitor(report / "experiment_resources.json")
    cfg = json.loads(
        (ROOT / "configs/entity_matching_research.json").read_text(encoding="utf-8")
    )
    registry = pd.read_csv(ROOT / "data/processed/aliases_clean.csv", dtype=str)
    lookup = (
        registry.groupby("normalized_name")
        .molecule_id.agg(lambda x: sorted(set(x)))
        .to_dict()
    )
    canonical = {
        r["chembl_id"]: r
        for r in map(
            json.loads,
            (ROOT / "data/extended/stage_d_v1/chembl_context.jsonl").open(
                encoding="utf-8"
            ),
        )
    }
    records = []
    splits = defaultdict(set)
    protected = set()
    reasons = Counter()
    osv = Counter()
    for line in (ROOT / "data/external/international_v2/processed/records.jsonl").open(
        encoding="utf-8"
    ):
        r = json.loads(line)
        splits[r["normalized_name"]].add(r["split"])
        if r["split"] == "holdout":
            protected.add(r["molecular_group_id"])
            continue
        if r["language"] not in ("en", "ja"):
            continue
        if r["verification_status"] not in (
            "primary_reference_binding",
            "publisher_curated_reference_crosswalk",
        ):
            continue
        if r["language"] == "ja":
            q = r["evidence"][0]["quote"]
            osv[q.get("OSV_CLASS", "unknown")] += 1
            mapping = ingredient_prefix(q.get("OSV_NAME", ""), lookup)
            if (
                q.get("COMMENT")
                or not mapping
                or mapping[0] != r["chembl_id"]
                or mapping[1] != r["reference_ids"].get("matched_english_ingredient")
            ):
                reasons["crosswalk_failed"] += 1
                continue
        records.append(r)
    eligible = []
    seen = set()
    for r in sorted(records, key=lambda r: r["record_id"]):
        if (
            r["molecular_group_id"] in protected
            or len(splits[r["normalized_name"]]) != 1
        ):
            reasons["protected_or_cross_split_name"] += 1
            continue
        if r["split"] == "train" and (
            r["overlap"]["original_entity_split"] in ("test", "validation")
            or set(r["overlap"]["original_name_splits"]) & {"test", "val"}
        ):
            reasons["historical_control_overlap"] += 1
            continue
        key = (r["split"], r["language"], r["molecular_group_id"])
        if key in seen:
            reasons["group_language_cap"] += 1
            continue
        seen.add(key)
        eligible.append(r)
    # Store full eligible query manifest; bounded caches are explicitly a smoke subset.
    with (data / "eligible_queries.jsonl").open("w", encoding="utf-8") as f:
        for r in eligible:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    selected = []
    counts = Counter()
    for r in eligible:
        k = (r["split"], r["language"])
        if args.full or counts[k] < args.limit:
            selected.append(r)
            counts[k] += 1
    dev = json.loads(
        (
            ROOT / "data/external/international_v2/processed/development_queries.json"
        ).read_text(encoding="utf-8")
    )
    selected += [r for r in dev if r["language"] == "zh"][
        : None if args.full else args.limit
    ]
    contract = dict(
        seed=567,
        query_ids=[r["record_id"] for r in selected],
        full=args.full,
        source_sha256=sha256_file(__file__),
        parent_sha256=sha256_file(
            ROOT / "data/external/international_v2/freeze_manifest.json"
        ),
        encoder_sha256=sha256_file(
            ROOT / "reports/entity_matching/stage_d10/e5_index_manifest.json"
        ),
        primary_config_sha256=sha256_file(
            ROOT / "configs/entity_matching_research.json"
        ),
        query_records_sha256=digest_json(selected),
        input_hashes={
            n: sha256_file(ROOT / n)
            for n in (
                "data/processed/aliases_clean.csv",
                "data/training/siamese_splits.csv",
                "data/extended/stage_d_v1/chembl_context.jsonl",
                "src/entity_matching/retrieval_diagnostics.py",
                "src/entity_matching/retrieval.py",
                "src/entity_matching/international_normalization.py",
                "src/entity_matching/models.py",
                "src/entity_matching/multilingual_encoder.py",
            )
        },
    )
    fingerprint = digest_json(contract)
    resume_path = data / "resume_contract.json"
    if (
        resume_path.exists()
        and json.loads(resume_path.read_text(encoding="utf-8")) != contract
    ):
        raise ValueError("Incompatible resume contract; use a new output version")
    atomic_json(resume_path, contract)
    parts = ArtifactStore(data / "parts")
    resumed_queries = 0
    new_queries = 0
    base = build_global_index(
        ROOT, ROOT / cfg["artifact_dir"], ROOT / "models/pharmamatcher/stage_c_cache"
    )
    bank = EmbeddingBank(
        base["frame"].name.tolist(),
        base["raw"],
        base["bank"].encoder,
        ROOT / "models/embeddings/e0_sapbert",
    )
    base["bank"] = bank
    bank.get([r["normalized_name"] for r in selected])
    bank.encoder.close()
    folder = next(
        (ROOT / "models/embeddings/multilingual/e5").glob("*/encoder_manifest.json")
    ).parent
    encoder = MultilingualEncoder(folder)
    qvec, _ = cached_embeddings(
        encoder,
        [r["normalized_name"] for r in selected],
        ROOT / "models/embeddings/e0_e5",
    )
    encoder.close()
    em = json.loads(
        (ROOT / "reports/entity_matching/stage_d10/e5_index_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    ep = (
        ROOT
        / "models/embeddings/multilingual/e5/cache"
        / em["fingerprint"]
        / "embeddings.npy"
    )
    assert sha256_file(ep) == em["sha256"]
    matrix = np.load(ep, mmap_mode="r")
    matcher = FeaturesMatcher(base, ROOT / cfg["artifact_dir"], ROOT)
    ret = matcher.retriever
    keys = defaultdict(list)
    for i, n in enumerate(ret.names):
        for k in search_keys(n):
            keys[k].append(i)
    features = []
    metadata = []
    paircounts = Counter()
    poolmeta = []
    for qi, q in enumerate(selected):
        checkpoint_key = "query_" + q["record_id"]
        fp = digest_json([fingerprint, q["record_id"]])
        if parts.has(checkpoint_key) and parts.has(checkpoint_key + "_meta"):
            saved = json.loads(
                parts.path(checkpoint_key + "_meta", fp).read_text(encoding="utf-8")
            )
            features.append(parts.load_arrays(checkpoint_key, fp)["x"])
            metadata.append(saved["metadata"])
            poolmeta.extend(saved["diagnostics"])
            for row in saved["diagnostics"]:
                paircounts[
                    (
                        row["split"],
                        row["language"],
                        "positive" if row["correct"] else "negative",
                        row["safe_supervision"],
                    )
                ] += 1
            resumed_queries += 1
            continue
        row_start = len(poolmeta)
        name = q["normalized_name"]
        res = ret.search(name, ks=(50,), exclude_normalized=True)
        hide = np.zeros(len(ret.names), bool)
        for key in search_keys(name, q["language"]):
            hide[keys.get(key, [])] = True
        # Train mining only Train reference entities, including source group constraints.
        if q["split"] == "train":
            # authoritative historical split field is read from split CSV below
            ss = pd.read_csv(ROOT / "data/training/siamese_splits.csv", dtype=str)
            allowed = set(ss.loc[ss["split"] == "train", "molecule_id"])
            allowed = {
                cid
                for cid in allowed
                if canonical.get(cid, {}).get("identity_metadata", {}).get("group_id")
                not in protected
            }
            hide |= ~ret.frame.mol.isin(allowed).to_numpy()
        res["ds"][hide] = -np.inf
        res["ts"][hide] = -np.inf
        es = qvec[qi] @ matrix.T
        es[hide] = -np.inf
        channels = [
            entity_order(s, ret.codes, len(ret.entities), 50)
            for s in (res["ds"], res["ts"], es)
        ]
        codes = fuse(channels)[:100]
        # representative is E5-best allowed alias, independent of ground truth
        best = np.full(len(ret.entities), -np.inf)
        np.maximum.at(best, ret.codes, es)
        ar = np.full(len(ret.entities), len(ret.names), int)
        valid = np.isfinite(es) & (es == best[ret.codes])
        np.minimum.at(ar, ret.codes[valid], np.flatnonzero(valid))
        rows = ar[codes]
        good = rows < len(ret.names)
        rows = rows[good]
        codes = codes[good]
        legacy = candidate_features(ret, name, res, rows)
        ranks = []
        for channel in channels:
            rank = {int(c): i + 1 for i, c in enumerate(channel)}
            ranks.append([rank.get(int(c), 0) for c in codes])
        trans = np.array(
            [
                max(
                    (
                        __import__("difflib").SequenceMatcher(None, a, b).ratio()
                        for a in search_keys(name)
                        for b in search_keys(ret.names[row])
                    ),
                    default=0,
                )
                for row in rows
            ]
        )
        script = np.array(
            [
                float(any(ord(c) > 127 for c in name)),
                float(q["language"] == "ja"),
                float(q["language"] == "zh"),
                1.0,
            ],
            np.float32,
        )
        x = np.concatenate(
            [
                np.stack([es[rows], res["query_raw"] @ base["raw"][rows].T], 1),
                legacy,
                np.stack(
                    [
                        trans,
                        np.array(ranks[0]) > 0,
                        np.array(ranks[1]) > 0,
                        np.array(ranks[2]) > 0,
                    ],
                    1,
                ),
                np.tile(script, (len(rows), 1)),
            ],
            1,
        ).astype(np.float32)
        with torch.inference_mode():
            logits = matcher.model(
                torch.zeros(1, 1, dtype=torch.long),
                torch.zeros(1, len(rows), 1, dtype=torch.long),
                torch.from_numpy(res["query_dense"][None]),
                torch.from_numpy(base["dense"][rows][None]),
                torch.from_numpy(
                    matcher.scaler.transform(legacy).astype(np.float32)[None]
                ),
                torch.ones(1, len(rows), dtype=torch.bool),
            )[0].numpy()
        target_ids = ret.entities[codes].tolist()
        target = (
            target_ids.index(q["chembl_id"])
            if q["chembl_id"] in target_ids
            else len(rows)
        )
        # Negatives require distinct parent/full connectivity, not merely different IDs.
        truth = canonical.get(q["chembl_id"], {}).get("identity_metadata", {})
        tk = truth.get("full_inchikey")
        safe = []
        for cid in target_ids:
            cm = canonical.get(cid, {}).get("identity_metadata", {})
            ck = cm.get("full_inchikey")
            safe.append(
                cid == q["chembl_id"]
                or bool(
                    tk
                    and ck
                    and tk[:14] != ck[:14]
                    and truth.get("group_id") != cm.get("group_id")
                )
            )
        features.append(x)
        metadata.append(
            dict(
                query_id=q["record_id"],
                split=q["split"],
                language=q["language"],
                group=q["molecular_group_id"],
                target=target,
                known_index=True,
                retrieval_miss=target == len(rows),
                candidate_ids=target_ids,
                safe_supervision=safe,
            )
        )
        for j, cid in enumerate(target_ids):
            correct = cid == q["chembl_id"]
            paircounts[
                (
                    q["split"],
                    q["language"],
                    "positive" if correct else "negative",
                    safe[j],
                )
            ] += 1
            poolmeta.append(
                dict(
                    query_id=q["record_id"],
                    split=q["split"],
                    language=q["language"],
                    candidate=ret.names[rows[j]],
                    candidate_id=cid,
                    correct=correct,
                    safe_supervision=safe[j],
                    e5_cos=float(es[rows[j]]),
                    sapbert_cos=float(res["query_raw"] @ base["raw"][rows[j]]),
                    features_logit=float(logits[j]),
                    none_logit=float(logits[-1]),
                    margin=float(max(logits[:-1]) - logits[-1]),
                    transliteration=float(trans[j]),
                    **dict(zip(FEATURE_NAMES, map(float, legacy[j]))),
                    rank_sapbert=ranks[0][j],
                    rank_tfidf=ranks[1][j],
                    rank_e5=ranks[2][j],
                )
            )
        if qi % 16 == 0:
            print("E0 pools", qi + 1, "/", len(selected), flush=True)
        parts.save_arrays(checkpoint_key, fp, dict(x=x))
        parts._write(
            checkpoint_key + "_meta",
            fp,
            ".json",
            lambda path: path.write_text(
                json.dumps(
                    dict(metadata=metadata[-1], diagnostics=poolmeta[row_start:]),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            ),
        )
        new_queries += 1
        if args.stop_after and new_queries >= args.stop_after:
            monitor.close()
            print(
                "Controlled stop;",
                new_queries,
                "new queries checkpointed; resumed",
                resumed_queries,
            )
            return
    maxk = max(map(len, features))
    x = np.zeros((len(features), maxk, 22), np.float32)
    mask = np.zeros((len(features), maxk), bool)
    targets = []
    for i, (f, m) in enumerate(zip(features, metadata)):
        x[i, : len(f)] = f
        mask[i, : len(f)] = m["safe_supervision"]
        targets.append(m["target"] if not m["retrieval_miss"] else maxk)
    np.savez_compressed(
        data / "candidate_features.npz",
        x=x,
        mask=mask,
        supervision_mask=mask,
        candidate_mask=np.array(
            [np.arange(maxk) < len(p["candidate_ids"]) for p in metadata]
        ),
        target=np.array(targets),
    )
    atomic_json(data / "pools.json", metadata)
    pd.DataFrame(poolmeta).to_csv(data / "candidate_diagnostics.csv", index=False)
    resource = monitor.close()
    atomic_json(
        data / "manifest.json",
        dict(
            seed=567,
            fingerprint=fingerprint,
            resumed_queries=resumed_queries,
            new_queries=new_queries,
            eligible=dict(Counter(f"{r['split']}/{r['language']}" for r in eligible)),
            selected=dict(Counter(f"{r['split']}/{r['language']}" for r in selected)),
            exclusions=dict(reasons),
            osv_classes=dict(osv),
            pair_counts=[
                dict(split=k[0], language=k[1], label=k[2], safe=k[3], count=v)
                for k, v in paircounts.items()
            ],
            source_sha256=sha256_file(__file__),
            source_freeze_sha256=sha256_file(
                ROOT / "data/external/international_v2/freeze_manifest.json"
            ),
            files={p.name: sha256_file(p) for p in data.iterdir() if p.is_file()},
            resource=resource,
            scope="full eligible EN/JA query cache; Chinese diagnostic only"
            if args.full
            else "bounded smoke candidate cache; Chinese diagnostic only; reference-derived labels",
            gold_injected=False,
            holdout_evaluations=0,
        ),
    )
    print("E0 real cache saved", x.shape)


if __name__ == "__main__":
    main()
