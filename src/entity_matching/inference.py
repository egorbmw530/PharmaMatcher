"""Минимальный офлайн Features inference для C; не автоматическое слияние записей."""

import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import torch

from .integrity import normalize_name, sha256_file
from .models import PharmaMatcher
from .retrieval import FEATURE_NAMES
from .retrieval_diagnostics import GlobalRetriever, candidate_features


class FeaturesMatcher:
    def __init__(self, index, artifact_dir, root, model_factory=None):
        self.retriever = GlobalRetriever(index)
        self.artifact_dir = Path(artifact_dir)
        self.root = Path(root)
        self.config = json.loads(
            (self.artifact_dir / "config.json").read_text(encoding="utf-8")
        )
        manifest = json.loads(
            (self.artifact_dir / "manifest.json").read_text(encoding="utf-8")
        )
        for name in ("features_best.pt", "feature_scaler.joblib", "config.json"):
            if sha256_file(self.artifact_dir / name) != manifest["artifacts"][name]:
                raise ValueError("Повреждён inference artifact " + name)
        self.scaler = joblib.load(self.artifact_dir / "feature_scaler.joblib")
        self.model = (
            model_factory
            or (
                lambda: PharmaMatcher(
                    2, self.config["pca_dim"], len(FEATURE_NAMES), "features"
                )
            )
        )().eval()
        self.model.load_state_dict(
            torch.load(
                self.artifact_dir / "features_best.pt",
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )
        self.threshold = self.config["thresholds"]["features"]
        self.ambiguous = set(
            pd.read_csv(
                self.root / "data/processed/ambiguous_names.csv", dtype=str
            ).ambiguous_name
        )
        self.model_version = (
            "PharmaMatcher Features/stage-B/"
            + sha256_file(self.artifact_dir / "features_best.pt")[:16]
        )

    def rank(self, name, result, k=50, representative="rrf"):
        entities, rows = self.retriever.rerank_inputs(result, k, representative)
        if not len(rows):
            return dict(
                rows=rows,
                entity_codes=entities,
                logits=np.empty(0),
                margin=-np.inf,
                order=np.empty(0, int),
            )
        x = candidate_features(self.retriever, name, result, rows)
        scaled = self.scaler.transform(x).astype(np.float32)
        qd = torch.from_numpy(result["query_dense"][None])
        cd = torch.from_numpy(self.retriever.index["dense"][rows][None])
        # Features mode не использует символы; нулевые dummy tokens не входят в признаки.
        tokens = torch.zeros(1, 1, dtype=torch.long)
        candidates = torch.zeros(1, len(rows), 1, dtype=torch.long)
        with torch.inference_mode():
            logits = self.model(
                tokens,
                candidates,
                qd,
                cd,
                torch.from_numpy(scaled[None]),
                torch.ones(1, len(rows), dtype=torch.bool),
            )[0].numpy()
        order = np.argsort(-logits[:-1], kind="stable")
        margin = float(logits[order[0]] - logits[-1])
        return dict(
            rows=rows, entity_codes=entities, logits=logits, margin=margin, order=order
        )

    def identify(
        self, name, hidden_alias=False, excluded_entities=(), allow_dictionary=True
    ):
        norm = normalize_name(name)
        warnings = [
            "global_index_threshold_not_recalibrated",
            "score_is_not_identity_probability",
            "human_or_reference_record_evidence_required_for_identity",
        ]
        if not norm:
            return dict(
                input_name=name,
                normalized_name=norm,
                status="unresolved",
                entity_id=None,
                chembl_id=None,
                candidates=[],
                warnings=["empty_name"],
                model_version=self.model_version,
            )
        combination = bool(re.search(r"\+|\b(?:and|with|plus)\b", norm))
        if combination:
            return dict(
                input_name=name,
                normalized_name=norm,
                status="unresolved",
                entity_id=None,
                chembl_id=None,
                candidates=[],
                warnings=warnings + ["combination_preserved_no_component_union"],
                model_version=self.model_version,
            )
        result = self.retriever.search(
            norm,
            ks=(50,),
            exclude_normalized=hidden_alias,
            excluded_entities=excluded_entities,
        )
        rank = self.rank(norm, result)
        candidates = []
        for position in rank["order"][:50]:
            row = int(rank["rows"][position])
            entity = str(self.retriever.frame.mol.iloc[row])
            candidates.append(
                dict(
                    rank=len(candidates) + 1,
                    entity_id=entity,
                    chembl_id=entity,
                    matched_alias=self.retriever.names[row],
                    score=float(rank["logits"][position]),
                    evidence=dict(
                        source="local ChEMBL37 aliases_clean.csv",
                        field="normalized_name/molecule_id",
                        record_id=entity,
                        external_record_identity_confirmed=False,
                    ),
                )
            )
        status = "suggested" if rank["margin"] >= self.threshold else "unresolved"
        method = "features_rrf"
        if (
            allow_dictionary
            and not hidden_alias
            and norm in self.retriever.exact
            and norm not in self.ambiguous
        ):
            row = self.retriever.exact[norm]
            entity = self.retriever.frame.mol.iloc[row]
            match = dict(
                rank=1,
                entity_id=entity,
                chembl_id=entity,
                matched_alias=norm,
                score=None,
                evidence=dict(
                    source="local ChEMBL37 aliases_clean.csv",
                    field="normalized_name/molecule_id",
                    record_id=entity,
                    external_record_identity_confirmed=False,
                ),
            )
            candidates = [match] + [c for c in candidates if c["entity_id"] != entity]
            candidates = candidates[:50]
            for i, c in enumerate(candidates):
                c["rank"] = i + 1
            method = "reference_dictionary_proposal"
            status = "suggested"
        if norm in self.ambiguous:
            status = "unresolved"
            warnings.append("ambiguous_reference_alias")
        # Никогда не присваиваем внешний record к ChEMBL по одному score/совпадению строки.
        return dict(
            input_name=name,
            normalized_name=norm,
            status=status,
            entity_id=None,
            chembl_id=None,
            method=method,
            score=rank["margin"],
            candidates=candidates,
            warnings=warnings,
            model_version=self.model_version,
            threshold=self.threshold,
            identity_confirmed=False,
        )
