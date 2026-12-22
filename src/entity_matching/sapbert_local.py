"""SapBERT только локально, закреплённая ревизия, CLS/L2, отдельный кеш новых имён."""

import gc
from pathlib import Path

import numpy as np
import torch

from .integrity import SAP_REVISION, SEED, normalize_name, sha256_file
from .storage import ArtifactStore, digest_json

MODEL_ID = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"


class LocalSapBERT:
    def __init__(self, snapshot_path=None):
        if snapshot_path is None:
            from huggingface_hub import snapshot_download

            try:
                snapshot_path = snapshot_download(
                    MODEL_ID, revision=SAP_REVISION, local_files_only=True
                )
            except Exception as exc:
                raise FileNotFoundError(
                    f"Нет локального {MODEL_ID}@{SAP_REVISION}. Требуется отдельно согласованная загрузка snapshot; другой encoder не подставляется."
                ) from exc
        self.snapshot = Path(snapshot_path)
        if self.snapshot.name != SAP_REVISION:
            raise ValueError("Не подтверждена закреплённая ревизия SapBERT")
        required = (
            "config.json",
            "model.safetensors",
            "tokenizer_config.json",
            "vocab.txt",
        )
        if not all((self.snapshot / n).is_file() for n in required):
            raise FileNotFoundError("Неполный локальный SapBERT snapshot")
        self.manifest = {n: sha256_file(self.snapshot / n) for n in required}
        self.signature = digest_json(
            dict(
                model=MODEL_ID,
                revision=SAP_REVISION,
                files=self.manifest,
                pooling="CLS",
                normalization="L2",
                max_length=64,
            )
        )
        self.model = None
        self.tokenizer = None

    def _load(self):
        if self.model is None:
            from transformers import AutoTokenizer, AutoModel

            torch.manual_seed(SEED)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.snapshot, local_files_only=True
            )
            self.model = (
                AutoModel.from_pretrained(self.snapshot, local_files_only=True)
                .cpu()
                .eval()
            )
            self.model.requires_grad_(False)

    def encode(self, names, batch_size=8):
        self._load()
        names = [normalize_name(n) for n in names]
        values = []
        with torch.inference_mode():
            for start in range(0, len(names), batch_size):
                tokens = self.tokenizer(
                    names[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                )
                hidden = self.model(**tokens).last_hidden_state[:, 0]
                values.append(
                    torch.nn.functional.normalize(hidden, dim=-1)
                    .numpy()
                    .astype(np.float32)
                )
        return np.concatenate(values) if values else np.empty((0, 768), np.float32)

    def close(self):
        self.model = None
        self.tokenizer = None
        gc.collect()


class EmbeddingBank:
    """Готовые 56 607 строк читаются, не пересчитываются. Новые — в другом кеше."""

    def __init__(self, names, embeddings, encoder, cache_dir):
        self.names = names
        self.embeddings = embeddings
        self.mapping = {n: i for i, n in enumerate(names)}
        self.encoder = encoder
        self.store = ArtifactStore(cache_dir)
        self.new_vectors = {}
        self.new_encoded = 0
        self.cache_hits = 0

    def get(self, names):
        names = [normalize_name(n) for n in names]
        missing = list(
            dict.fromkeys(
                n for n in names if n not in self.mapping and n not in self.new_vectors
            )
        )
        for n in missing:
            fingerprint = digest_json([n, self.encoder.signature])
            key = "name_" + fingerprint
            if self.store.has(key):
                a = self.store.load_arrays(key, fingerprint)
                if a["vector"].shape != (768,) or not np.isfinite(a["vector"]).all():
                    raise ValueError("Повреждён embedding нового имени")
                self.new_vectors[n] = a["vector"]
                self.cache_hits += 1
        todo = [n for n in missing if n not in self.new_vectors]
        for start in range(0, len(todo), 8):
            batch = todo[start : start + 8]
            vectors = self.encoder.encode(batch)
            for n, v in zip(batch, vectors):
                fp = digest_json([n, self.encoder.signature])
                self.store.save_arrays("name_" + fp, fp, dict(vector=v))
                self.new_vectors[n] = v
                self.new_encoded += 1
            if start % 128 == 0:
                print(
                    "SapBERT только новые имена:",
                    min(start + 8, len(todo)),
                    "/",
                    len(todo),
                    flush=True,
                )
        return np.stack(
            [
                self.embeddings[self.mapping[n]]
                if n in self.mapping
                else self.new_vectors[n]
                for n in names
            ]
        ).astype(np.float32)
