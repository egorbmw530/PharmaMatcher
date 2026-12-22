"""Атомарные content-addressed артефакты и проверка целостности до загрузки."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .integrity import sha256_file


def digest_json(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class ArtifactStore:
    """Неизменяемый blob + атомарный pointer. Сбой не разрушает прошлый checkpoint."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.blobs = self.folder / "blobs"
        self.blobs.mkdir(exist_ok=True)

    def has(self, name):
        return (self.folder / (name + ".json")).is_file()

    def _write(self, name, fingerprint, suffix, writer):
        fd, tmp = tempfile.mkstemp(prefix="pending_", suffix=suffix, dir=self.blobs)
        os.close(fd)
        tmp = Path(tmp)
        try:
            writer(tmp)
            digest = sha256_file(tmp)
            target = self.blobs / (digest + suffix)
            if not target.exists():
                os.replace(tmp, target)
            meta = dict(
                format=1,
                fingerprint=fingerprint,
                sha256=digest,
                blob=target.name,
                bytes=target.stat().st_size,
            )
            atomic_json(self.folder / (name + ".json"), meta)
            return meta
        finally:
            if tmp.exists():
                tmp.unlink()

    def path(self, name, fingerprint):
        meta = json.loads((self.folder / (name + ".json")).read_text(encoding="utf-8"))
        if meta.get("format") != 1 or meta.get("fingerprint") != fingerprint:
            raise ValueError(f"Несовместимый артефакт: {name}")
        blob = meta.get("blob", "")
        if Path(blob).name != blob or not blob:
            raise ValueError("Небезопасный путь артефакта")
        path = self.blobs / blob
        if (
            not path.is_file()
            or path.stat().st_size != meta["bytes"]
            or sha256_file(path) != meta["sha256"]
        ):
            raise ValueError(f"Повреждён артефакт: {name}")
        return path

    def save_arrays(self, name, fingerprint, arrays):
        return self._write(
            name, fingerprint, ".npz", lambda p: np.savez_compressed(p, **arrays)
        )

    def load_arrays(self, name, fingerprint):
        with np.load(self.path(name, fingerprint), allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    def save_torch(self, name, fingerprint, value):
        import torch

        return self._write(name, fingerprint, ".pt", lambda p: torch.save(value, p))

    def load_torch(self, name, fingerprint):
        import torch

        return torch.load(
            self.path(name, fingerprint), map_location="cpu", weights_only=True
        )

    def save_joblib(self, name, fingerprint, value):
        import joblib

        return self._write(
            name, fingerprint, ".joblib", lambda p: joblib.dump(value, p)
        )

    def load_joblib(self, name, fingerprint):
        import joblib

        return joblib.load(self.path(name, fingerprint))
