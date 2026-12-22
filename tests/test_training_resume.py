"""Resume сверяется с непрерывным обучением вплоть до optimizer/RNG, не только logits."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from src.entity_matching.integrity import SEED
from src.entity_matching.models import PharmaMatcher
from src.entity_matching.retrieval import FEATURE_NAMES, build_candidates, fingerprint
from src.entity_matching.storage import ArtifactStore
from src.entity_matching.training import fit, TrainingInterrupted


class MiniData:
    def __init__(self):
        g = torch.Generator().manual_seed(SEED)
        n, k, length, dim = 8, 3, 8, 8
        self.values = (
            torch.randint(1, 20, (n, length), generator=g),
            torch.randint(1, 20, (n, k, length), generator=g),
            torch.randn(n, dim, generator=g),
            torch.randn(n, k, dim, generator=g),
            torch.randn(n, k, len(FEATURE_NAMES), generator=g),
            torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
            torch.ones(n, k, dtype=torch.bool),
            torch.ones(n, k, dtype=torch.bool),
        )
        self.y = self.values[5]

    def __len__(self):
        return len(self.y)

    def batch(self, ids):
        return tuple(v[ids] for v in self.values)


def assert_nested(test, a, b):
    if torch.is_tensor(a):
        test.assertTrue(torch.equal(a, b))
    elif isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for k in a:
            assert_nested(test, a[k], b[k])
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_nested(test, x, y)
    else:
        test.assertEqual(a, b)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.data = MiniData()
        self.config = dict(
            seed=SEED, lr=0.001, weight_decay=1e-4, batch=2, epochs=3, patience=4
        )
        self.factory = lambda mode: PharmaMatcher(20, 8, len(FEATURE_NAMES), mode)

    def test_exact_mid_epoch_resume_all_three_models(self):
        for mode in ("char", "features", "full"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                direct = Path(tmp) / "direct"
                direct.mkdir()
                resumed = Path(tmp) / "resumed"
                resumed.mkdir()
                a, ha, sa = fit(
                    mode,
                    self.factory,
                    self.data,
                    self.data,
                    self.config,
                    "input-v1",
                    direct,
                    checkpoint_every=2,
                )
                with self.assertRaises(TrainingInterrupted):
                    fit(
                        mode,
                        self.factory,
                        self.data,
                        self.data,
                        self.config,
                        "input-v1",
                        resumed,
                        checkpoint_every=2,
                        stop_after_steps=2,
                    )
                b, hb, sb = fit(
                    mode,
                    self.factory,
                    self.data,
                    self.data,
                    self.config,
                    "input-v1",
                    resumed,
                    checkpoint_every=2,
                )
                assert_nested(self, a.state_dict(), b.state_dict())
                assert_nested(self, sa["model"], sb["model"])
                assert_nested(self, sa["optimizer"], sb["optimizer"])
                assert_nested(self, sa["rng"], sb["rng"])
                for key in (
                    "epoch",
                    "completed_epochs",
                    "optimizer_steps",
                    "stale",
                    "best_mrr",
                    "best_epoch",
                    "finished",
                ):
                    self.assertEqual(sa[key], sb[key], key)
                for key in ("loss", "MRR", "Recall@1", "Recall@50"):
                    np.testing.assert_array_equal(ha[key], hb[key])

    def test_resume_at_epoch_boundary_and_completed_no_retraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(TrainingInterrupted):
                fit(
                    "features",
                    self.factory,
                    self.data,
                    self.data,
                    self.config,
                    "in",
                    out,
                    stop_after_steps=4,
                )
            model, h, s = fit(
                "features", self.factory, self.data, self.data, self.config, "in", out
            )
            model2, h2, s2 = fit(
                "features", self.factory, self.data, self.data, self.config, "in", out
            )
            self.assertEqual(s["optimizer_steps"], s2["optimizer_steps"])
            assert_nested(self, model.state_dict(), model2.state_dict())

    def test_incompatible_configuration_input_or_mode_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(TrainingInterrupted):
                fit(
                    "full",
                    self.factory,
                    self.data,
                    self.data,
                    self.config,
                    "in",
                    out,
                    stop_after_steps=1,
                )
            changed = dict(self.config, lr=0.002)
            for cfg, fp in ((changed, "in"), (self.config, "different-input")):
                with self.assertRaisesRegex(ValueError, "Несовместимый"):
                    fit("full", self.factory, self.data, self.data, cfg, fp, out)

    def test_corrupt_blob_and_wrong_fingerprint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ArtifactStore(tmp)
            store.save_torch("cp", "fp", {"weights": torch.ones(3)})
            with self.assertRaises(ValueError):
                store.load_torch("cp", "other")
            store.path("cp", "fp").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "Повреждён"):
                store.load_torch("cp", "fp")

    def test_early_stopping_state_survives_resume(self):
        config = dict(self.config, epochs=6, patience=1)
        fixed_metrics = {
            "MRR": 0.5,
            "Recall@1": 0.5,
            "Recall@5": 1.0,
            "Recall@10": 1.0,
            "Recall@50": 1.0,
            "n_queries": 8,
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "src.entity_matching.training.evaluate",
                return_value=(fixed_metrics, {}),
            ),
        ):
            a = Path(tmp) / "a"
            a.mkdir()
            b = Path(tmp) / "b"
            b.mkdir()
            _, _, direct = fit(
                "features", self.factory, self.data, self.data, config, "in", a
            )
            with self.assertRaises(TrainingInterrupted):
                fit(
                    "features",
                    self.factory,
                    self.data,
                    self.data,
                    config,
                    "in",
                    b,
                    stop_after_steps=5,
                )
            _, _, resumed = fit(
                "features", self.factory, self.data, self.data, config, "in", b
            )
            self.assertEqual(resumed["completed_epochs"], 2)
            self.assertEqual(resumed["best_epoch"], 1)
            self.assertEqual(resumed["stale"], 1)
            self.assertTrue(resumed["finished"])
            assert_nested(self, direct["model"], resumed["model"])
            assert_nested(self, direct["optimizer"], resumed["optimizer"])

    def test_candidate_cache_resume_does_not_call_retrieval(self):
        d = pd.DataFrame(
            dict(
                name=["aa", "ab", "ba", "bb", "ca", "cb"],
                mol=["a", "a", "b", "b", "c", "c"],
                group=["a", "a", "b", "b", "c", "c"],
                row=range(6),
            )
        )
        d["normalized"] = d.name
        d.attrs["dense"] = np.eye(6, dtype=np.float32)
        d.attrs["sparse"] = sparse.eye(6, dtype=np.float32, format="csr")
        with tempfile.TemporaryDirectory() as tmp:
            a = build_candidates("train", d, tmp, 3, 6, chunk_size=2)
            with patch(
                "src.entity_matching.retrieval.retrieve_candidates",
                side_effect=AssertionError("retrieval called"),
            ):
                b = build_candidates("train", d, tmp, 3, 6, chunk_size=2)
            np.testing.assert_array_equal(a["c"], b["c"])
            # Эмулируем прерывание до commit полного набора: ready chunks должны переиспользоваться.
            name = "candidates_train_" + fingerprint(d, "train", 3, 6)[:20]
            (Path(tmp) / (name + ".json")).unlink()
            with patch(
                "src.entity_matching.retrieval.retrieve_candidates",
                side_effect=AssertionError("retrieval called"),
            ):
                c = build_candidates("train", d, tmp, 3, 6, chunk_size=2)
            np.testing.assert_array_equal(a["c"], c["c"])


if __name__ == "__main__":
    unittest.main()
